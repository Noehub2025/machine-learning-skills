#!/usr/bin/env python3
"""Retrieve one selected page of scholarly metadata without storing research files."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import time
from urllib import error, parse, request
import xml.etree.ElementTree as ET

ORIGINS = {'openalex': 'https://api.openalex.org', 'semantic-scholar': 'https://api.semanticscholar.org', 'arxiv': 'https://export.arxiv.org'}
KEYS = {'openalex': 'OPENALEX_API_KEY', 'semantic-scholar': 'S2_API_KEY'}
INTERVALS = {'openalex': 1.0, 'semantic-scholar': 1.0, 'arxiv': 3.0}
COMMON_FIELDS = ('title', 'authors', 'publication_date', 'source', 'identifiers', 'links', 'version')
FIELDS = set(COMMON_FIELDS) | {'abstract', 'affiliations', 'citation_count', 'type', 'works_count'}
OA_FILTERS = {
    'works': {'authorships.author.id', 'authorships.institutions.id', 'institutions.id', 'primary_location.source.id', 'publication_year', 'from_publication_date', 'to_publication_date', 'type', 'open_access.is_oa', 'cited_by_count', 'doi', 'topics.id'},
    'authors': {'last_known_institutions.id', 'orcid', 'works_count', 'cited_by_count'},
    'institutions': {'country_code', 'type', 'ror', 'works_count', 'cited_by_count'},
    'sources': {'type', 'issn', 'is_oa', 'works_count', 'cited_by_count'},
}
OA_SORTS = {'works': {'relevance_score', 'publication_date', 'cited_by_count'}, 'authors': {'relevance_score', 'works_count', 'cited_by_count'}, 'institutions': {'relevance_score', 'works_count', 'cited_by_count'}, 'sources': {'relevance_score', 'works_count', 'cited_by_count'}}
S2_FILTERS = {'year', 'publicationDateOrYear', 'publicationTypes', 'venue', 'fieldsOfStudy', 'minCitationCount', 'openAccessPdf'}
MAX_RESPONSE = 12 * 1024 * 1024


class AccessError(Exception):
    def __init__(self, code, message, **details):
        super().__init__(message)
        self.result = {'status': 'error', 'error': code, 'message': message, **details}


def fail(code, message, **details):
    raise AccessError(code, message, **details)


def clean(value, key=''):
    """Remove credentials and credential-bearing links from all public results."""
    if isinstance(value, dict):
        return {k: clean(v, key) for k, v in value.items() if k.lower() not in {'api_key', 'authorization', 'x-api-key', 'access_token'}}
    if isinstance(value, (list, tuple)):
        return [clean(v, key) for v in value]
    if isinstance(value, str):
        if key:
            value = value.replace(key, '[redacted]').replace(parse.quote(key, safe=''), '[redacted]')
        value = re.sub(r'(?i)((?:api[_-]?key|access_token|token|signature|credential|authorization)=)[^&\s"<>]+', r'\1[redacted]', value)
        return value
    return value


def public_link(value):
    if not isinstance(value, str):
        return None
    try:
        url = parse.urlsplit(value)
        if url.scheme not in {'http', 'https'} or not url.hostname or url.username or url.password:
            return None
        names = [k.lower() for k, _ in parse.parse_qsl(url.query)]
        if any(any(term in k for term in ('token', 'signature', 'credential', 'api_key', 'apikey', 'password', 'secret')) for k in names):
            return None
        return value
    except ValueError:
        return None


def load_credential(args):
    """Read only the selected key from injection or an explicitly named private file."""
    if args.provider == 'arxiv' or args.anonymous:
        return '', 'anonymous', False
    variable = KEYS[args.provider]
    key = os.environ.get(variable, '').strip()
    free_only = os.environ.get('OPENALEX_FREE_ONLY_ACCOUNT') == 'true'
    origin = 'environment' if key else 'anonymous'
    configured = args.credentials_file or os.environ.get('NH_ML_RESEARCH_CREDENTIALS_FILE')
    if configured and not key:
        path = Path(configured).expanduser()
        try:
            # Open without following a final symlink and verify the opened file.
            if path.is_symlink():
                fail('unsafe_credentials', 'Use an owner-only regular credentials file, not a symlink.')
            resolved = path.resolve()
            boundaries = [Path(__file__).resolve().parents[1]]
            if args.research_root:
                boundaries.append(Path(args.research_root).expanduser().resolve())
            if any(resolved.is_relative_to(root) for root in boundaries):
                fail('unsafe_credentials', 'Keep credentials outside the installed skill and research store.')
            fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
            with os.fdopen(fd) as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode) or (os.name == 'posix' and (info.st_uid != os.getuid() or info.st_mode & 0o077)):
                    fail('unsafe_credentials', 'The credentials file must be owned by this user and readable only by its owner.')
                content = stream.read(16385)
            if len(content) > 16384:
                fail('invalid_credentials', 'The credentials file exceeds its size limit.')
            selected = {}
            for line in content.splitlines():
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                name, sep, value = line.partition('=')
                name = name.strip()
                if name not in {variable, 'OPENALEX_FREE_ONLY_ACCOUNT'}:
                    continue
                if not sep or name in selected:
                    fail('invalid_credentials', 'The credentials file has an invalid or duplicate selected setting.')
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
                    value = value[1:-1]
                selected[name] = value
            key = selected.get(variable, '')
            origin = 'private_file' if key else 'anonymous'
            free_only = selected.get('OPENALEX_FREE_ONLY_ACCOUNT') == 'true'
        except FileNotFoundError:
            fail('credentials_file_missing', 'The explicitly configured credentials file does not exist.')
        except (OSError, UnicodeError):
            fail('credentials_unreadable', 'Cannot safely read the selected credentials file.')
    if key and (len(key) > 4096 or any(ord(c) < 33 or ord(c) > 126 for c in key)):
        fail('invalid_credentials', 'The selected key contains unsupported characters.')
    return key, origin, free_only


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def atomic_json(path, data):
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    try:
        with open(temporary, 'x', encoding='utf-8') as stream:
            os.chmod(temporary, 0o600)
            json.dump(data, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def request_slot(args):
    """Serialize local clients per provider and preserve spacing across processes."""
    root = Path(args.state_dir).expanduser()
    if root.is_symlink():
        fail('unsafe_state', 'Use a private access-state directory, not a symlink.')
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    info = root.stat()
    if os.name == 'posix' and (info.st_uid != os.getuid() or info.st_mode & 0o077):
        fail('unsafe_state', 'The access-state directory must be owned by this user with owner-only permissions.')
    lock = root / (args.provider + '.lock')
    deadline = time.monotonic() + args.max_wait
    while True:
        try:
            lock.mkdir(mode=0o700)
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                fail('busy', 'Another local request is active. Retry after it finishes.')
            time.sleep(min(0.1, max(0, deadline - time.monotonic())))
    state_file = root / (args.provider + '.json')
    try:
        if state_file.is_symlink():
            fail('unsafe_state', 'The access-state file must not be a symlink.')
        try:
            state = json.loads(state_file.read_text()) if state_file.exists() else {}
            next_at = float(state.get('next_at', 0))
            if not math.isfinite(next_at):
                raise ValueError
        except (ValueError, TypeError, AttributeError):
            fail('invalid_state', 'The access-state record is invalid; inspect it before another request.')
        delay = max(0, next_at - time.time())
        if delay > max(0, deadline - time.monotonic()):
            fail('retry_later', 'The provider delay exceeds this call\'s waiting budget.', retry_after_seconds=math.ceil(delay))
        time.sleep(delay)
        # Write before the request so an interrupted process cannot erase spacing.
        atomic_json(state_file, {'next_at': time.time() + INTERVALS[args.provider]})
        yield state_file
    finally:
        lock.rmdir()


def retry_delay(headers, attempt):
    value = headers.get('Retry-After', '')
    try:
        delay = float(value)
    except (TypeError, ValueError):
        try:
            delay = parsedate_to_datetime(value).timestamp() - time.time()
        except (TypeError, ValueError, OverflowError):
            delay = 2 ** attempt
    return max(0, delay) if math.isfinite(delay) else 60


class Client:
    def __init__(self, args, key, origin, free_only, opener=None):
        self.args, self.key, self.origin, self.free_only = args, key, origin, free_only
        self.opener = opener or request.build_opener(NoRedirect())
        self.calls = 0
        self.usage = []
        self.notices = []
        self.auth = 'not_checked'

    def get(self, path, parameters=None, body=None, metered=True):
        if self.args.provider == 'openalex' and self.key and metered and not self.free_only:
            fail('spending_policy_required', 'Authenticated OpenAlex list/search requests need a confirmed free-only account. Use anonymous access or a connector with an enforceable authorized budget; a positive credit balance is insufficient.')
        url = ORIGINS[self.args.provider] + path
        if parameters:
            url += '?' + parse.urlencode(parameters)
        headers = {'Accept': 'application/atom+xml' if self.args.provider == 'arxiv' else 'application/json', 'User-Agent': 'nh-ml-research/1.0 (bounded scholarly retrieval)'}
        if self.key:
            headers['Authorization' if self.args.provider == 'openalex' else 'x-api-key'] = ('Bearer ' if self.args.provider == 'openalex' else '') + self.key
        data = json.dumps(body).encode() if body is not None else None
        if data is not None:
            headers['Content-Type'] = 'application/json'
        started = time.monotonic()
        for attempt in range(self.args.retries + 1):
            try:
                with request_slot(self.args) as state_file:
                    self.calls += 1
                    try:
                        with self.opener.open(request.Request(url, data=data, headers=headers), timeout=self.args.timeout) as response:
                            if parse.urlsplit(response.geturl()).netloc != parse.urlsplit(ORIGINS[self.args.provider]).netloc:
                                fail('redirect_blocked', 'Provider redirects are not followed.')
                            raw = response.read(MAX_RESPONSE + 1)
                            response_headers = response.headers
                    except error.HTTPError as exc:
                        raw_error = exc.read(16384).lower()
                        status = exc.code
                        if status in {301, 302, 303, 307, 308}:
                            fail('redirect_blocked', 'Provider redirects are not followed; confirm the official endpoint.')
                        if status in {401, 403}:
                            if b'key_not_activated' in raw_error or b'activation' in raw_error:
                                fail('key_inactive', 'Activate the selected key through the provider, then repeat the pending request.')
                            if status == 401:
                                fail('authentication_required' if not self.key else 'authentication_rejected', 'The provider did not accept authentication for this operation.')
                            fail('access_denied', 'The provider denied this operation. Check activation, endpoint access, or credential validity before retrying.')
                        if status == 402 or (status == 429 and any(x in raw_error for x in (b'daily', b'budget', b'quota', b'credit'))):
                            fail('allowance_exhausted', 'The available provider allowance is exhausted. Wait for reset or use a permitted alternative.')
                        if status == 429 or 500 <= status <= 599:
                            delay = max(INTERVALS[self.args.provider], retry_delay(exc.headers, attempt))
                            atomic_json(state_file, {'next_at': time.time() + delay})
                            if attempt < self.args.retries and delay <= self.args.max_wait - (time.monotonic() - started):
                                continue
                            fail('rate_limited' if status == 429 else 'service_unavailable', 'The request remains temporarily blocked. Preserve it for later or use a permitted alternative.', retry_after_seconds=math.ceil(delay))
                        if status == 404:
                            fail('not_found', 'The provider did not find the selected record.')
                        fail('request_rejected', 'The provider rejected the operation or its conditions.', http_status=status)
                if len(raw) > MAX_RESPONSE:
                    fail('response_too_large', 'Reduce the result limit or requested fields.')
                self.auth = 'accepted' if self.key else 'anonymous_succeeded'
                usage = {k: response_headers.get(k) for k in ('X-RateLimit-Limit', 'X-RateLimit-Remaining', 'X-RateLimit-Credits-Used', 'X-RateLimit-Reset') if response_headers.get(k) is not None}
                self.usage.append(usage)
                if self.args.provider == 'arxiv':
                    return raw
                try:
                    result = json.loads(raw)
                except (ValueError, UnicodeError):
                    fail('invalid_response', 'The provider did not return valid JSON metadata.')
                if not isinstance(result, dict):
                    fail('invalid_response', 'The provider returned an unexpected response structure.')
                return result
            except (error.URLError, TimeoutError, ConnectionError):
                if attempt >= self.args.retries or time.monotonic() - started >= self.args.max_wait:
                    fail('network_error', 'The provider could not be reached. Preserve the request and use recovery guidance.')
        fail('network_error', 'The request did not complete.')


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('provider', choices=ORIGINS)
    parser.add_argument('operation', choices=('status', 'verify', 'search', 'record', 'references', 'citations', 'related', 'recommend'))
    parser.add_argument('--research-root', help='Consuming project research location; retrieval does not create it.')
    parser.add_argument('--entity', choices=tuple(OA_FILTERS), default=None)
    parser.add_argument('--query')
    parser.add_argument('--id', dest='record_id')
    parser.add_argument('--filter', action='append', default=[], help='Provider-native key=value; repeat for additional conditions.')
    parser.add_argument('--fields', help='Comma-separated normalized result fields; unavailable values remain null.')
    parser.add_argument('--sort')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--page', type=int)
    parser.add_argument('--cursor')
    parser.add_argument('--offset', type=int)
    parser.add_argument('--positive', action='append', default=[])
    parser.add_argument('--negative', action='append', default=[])
    parser.add_argument('--credentials-file', help='Explicit private file; never supply a key value.')
    parser.add_argument('--anonymous', action='store_true')
    parser.add_argument('--state-dir', default=os.environ.get('NH_ML_RESEARCH_ACCESS_STATE', str(Path.home() / '.cache/nh-ml-research/access')))
    parser.add_argument('--timeout', type=float, default=20)
    parser.add_argument('--max-wait', type=float, default=20)
    parser.add_argument('--retries', type=int, choices=range(3), default=2)
    return parser.parse_args(argv)


def validate(args):
    for name in ('timeout', 'max_wait'):
        v = getattr(args, name)
        if not math.isfinite(v) or v <= 0 or v > 60:
            fail('invalid_input', f'{name} must be greater than zero and at most 60 seconds.')
    for name in ('page', 'offset', 'limit'):
        v = getattr(args, name)
        if v is not None and v < (0 if name == 'offset' else 1):
            fail('invalid_input', f'{name} is outside its supported range.')
    if args.limit is not None and args.limit > 100:
        fail('invalid_input', 'The local page limit is 100 records; request one useful page.')
    if args.operation not in {'status', 'verify'} and not args.research_root:
        fail('invalid_input', 'Supply --research-root for the consuming project; retrieval will not create it.')
    allowed = {
        'status': set(), 'verify': set(), 'record': {'entity', 'record_id', 'fields'},
        'search': {'entity', 'query', 'filter', 'fields', 'sort', 'limit', 'page', 'cursor', 'offset'},
        'references': {'record_id', 'filter', 'fields', 'sort', 'limit', 'offset', 'page', 'cursor'},
        'citations': {'record_id', 'filter', 'fields', 'sort', 'limit', 'offset', 'page', 'cursor'},
        'related': {'record_id', 'fields', 'limit', 'offset'},
        'recommend': {'positive', 'negative', 'fields', 'limit'},
    }[args.operation]
    inputs = ('entity', 'query', 'record_id', 'filter', 'fields', 'sort', 'limit', 'page', 'cursor', 'offset', 'positive', 'negative')
    for name in inputs:
        if getattr(args, name) not in (None, []) and name not in allowed:
            fail('unsupported_input', f'{name} does not apply to {args.operation}.')
    if args.operation in {'record', 'references', 'citations', 'related'} and not args.record_id:
        fail('invalid_input', 'This operation needs --id.')
    if args.operation == 'search' and not args.query and not args.filter:
        fail('invalid_input', 'Search needs terms or supported filters.')
    if args.operation == 'recommend' and not args.positive:
        fail('invalid_input', 'Recommendations need at least one --positive seed.')
    if args.provider != 'openalex' and args.entity not in (None, 'works'):
        fail('unsupported_input', 'This provider client supports paper records only.')
    fields = args.fields.split(',') if args.fields else list(COMMON_FIELDS)
    if not set(fields) <= FIELDS or any(not f for f in fields):
        fail('unsupported_field', 'Use the normalized fields listed by the operation reference.')
    return fields


def filters(args, allowed):
    pairs = []
    for item in args.filter:
        name, sep, value = item.partition('=')
        if not sep or name not in allowed or not value or '\n' in value or '\r' in value:
            fail('unsupported_filter', 'A filter name or value is unsupported for this operation.')
        if args.provider == 'openalex' and ',' in value:
            fail('invalid_input', 'Pass separate OpenAlex filters as repeated --filter arguments.')
        pairs.append((name, value))
    if args.provider != 'openalex' and len({k for k, _ in pairs}) != len(pairs):
        fail('unsupported_filter', 'Repeated keys are not supported by this provider operation.')
    return pairs


def oa_id(value, entity='works'):
    value = value.removeprefix('openalex:').removeprefix('https://openalex.org/')
    prefix = {'works': 'W', 'authors': 'A', 'institutions': 'I', 'sources': 'S'}[entity]
    if re.fullmatch(prefix + r'\d+', value, re.I):
        return value.upper()
    if entity == 'works':
        doi = value.removeprefix('doi:').removeprefix('https://doi.org/')
        if re.fullmatch(r'10\.\d{4,9}/[^\s?#]+', doi):
            return 'https://doi.org/' + doi
    fail('invalid_input', 'Use the correct OpenAlex entity identifier, or a DOI for a work.')


def oa_select(fields, entity):
    mapping = {'title': ['display_name'], 'authors': ['authorships'], 'publication_date': ['publication_date'], 'source': ['primary_location'], 'identifiers': ['ids'], 'links': ['locations', 'doi'], 'version': [], 'abstract': ['abstract_inverted_index'], 'affiliations': ['authorships'], 'citation_count': ['cited_by_count'], 'type': ['type'], 'works_count': ['works_count']}
    if entity != 'works':
        mapping.update({'authors': [], 'publication_date': [], 'source': [], 'links': ['homepage_url'] if entity in {'institutions', 'sources'} else [], 'abstract': [], 'affiliations': ['last_known_institutions'] if entity == 'authors' else [], 'type': ['type'] if entity != 'authors' else []})
    else:
        mapping['works_count'] = []
    return ','.join(sorted({'id'} | {v for f in fields for v in mapping[f]}))


def normalize_oa(record, fields):
    authorships = record.get('authorships') or []
    locations = record.get('locations') or []
    primary = record.get('primary_location') or {}
    abstract = record.get('abstract_inverted_index')
    if isinstance(abstract, dict):
        positions = [(pos, word) for word, indexes in abstract.items() for pos in indexes if isinstance(pos, int)]
        abstract = ' '.join(word for _, word in sorted(positions))
    else:
        abstract = None
    values = {'title': record.get('display_name'), 'authors': [x.get('author', {}).get('display_name') for x in authorships] or None,
              'publication_date': record.get('publication_date'), 'source': (primary.get('source') or {}).get('display_name'),
              'identifiers': record.get('ids'), 'links': list(dict.fromkeys(v for v in [public_link(record.get('doi')), public_link(record.get('homepage_url'))] + [public_link(loc.get(k)) for loc in locations for k in ('landing_page_url', 'pdf_url')] if v)) or None,
              'version': None, 'abstract': abstract, 'affiliations': list(dict.fromkeys(i.get('display_name') for a in authorships for i in (a.get('institutions') or []) if i.get('display_name'))) or [i.get('display_name') for i in (record.get('last_known_institutions') or [])] or None,
              'citation_count': record.get('cited_by_count'), 'type': record.get('type'), 'works_count': record.get('works_count')}
    return {'provider_id': record.get('id'), **{f: values[f] for f in fields}}


def openalex(args, client, fields):
    entity = args.entity or 'works'
    if args.operation in {'status', 'recommend'}:
        fail('unsupported_operation', 'OpenAlex uses related-work records, not seed recommendations.')
    if args.operation in {'verify', 'record'}:
        identifier = 'W2741809807' if args.operation == 'verify' else oa_id(args.record_id, entity)
        record = client.get('/' + entity + '/' + parse.quote(identifier, safe=''), {'select': oa_select(fields, entity)}, metered=False)
        return [normalize_oa(record, fields)], None
    if args.operation in {'references', 'related'}:
        if args.filter or args.sort or args.page or args.cursor:
            fail('unsupported_input', 'Linked-ID retrieval supports --offset and --limit, without filtering or sorting. Use a supported connector if those conditions are required.')
        identifier = oa_id(args.record_id)
        link_field = 'referenced_works' if args.operation == 'references' else 'related_works'
        record = client.get('/works/' + parse.quote(identifier, safe=''), {'select': 'id,' + link_field}, metered=False)
        ids = record.get(link_field)
        if not isinstance(ids, list):
            fail('invalid_response', 'The focal record did not supply the requested linked identifiers.')
        offset, limit = args.offset or 0, args.limit or 25
        chosen = ids[offset:offset + limit]
        continuation = {'offset': offset + limit} if offset + limit < len(ids) else None
        if not chosen:
            return [], continuation
        found = client.get('/works', {'filter': 'openalex:' + '|'.join(oa_id(v) for v in chosen), 'per_page': len(chosen), 'select': oa_select(fields, 'works')})
        rows = found['results']
        returned_ids = {r['id'] for r in rows}
        unresolved = [v for v in chosen if v not in returned_ids]
        if unresolved:
            client.notices.append({'linked_ids_without_exact_match': unresolved,
                                 'meaning': 'The batch did not return these exact IDs. Records may have been removed or merged; no identity equivalence is inferred.'})
        # Keep canonical records returned for older IDs instead of silently dropping them.
        return [normalize_oa(r, fields) for r in rows], continuation
    if args.operation not in {'search', 'citations'} or args.offset is not None:
        fail('unsupported_input', 'OpenAlex lists use --page or --cursor; linked-ID retrieval uses --offset.')
    pairs = filters(args, OA_FILTERS[entity])
    if args.operation == 'citations':
        identifier = oa_id(args.record_id)
        if not identifier.startswith('W'):
            identifier = oa_id(client.get('/works/' + parse.quote(identifier, safe=''), {'select': 'id'}, metered=False)['id'])
        pairs.append(('cites', identifier))
    query = {'select': oa_select(fields, entity), 'per_page': args.limit or 25}
    if args.query:
        query['search'] = args.query
    if pairs:
        query['filter'] = ','.join(k + ':' + v for k, v in pairs)
    if args.sort:
        for part in args.sort.split(','):
            name, _, direction = part.partition(':')
            if name not in OA_SORTS[entity] or direction not in {'asc', 'desc'} or (name == 'relevance_score' and not args.query):
                fail('unsupported_sort', 'Use a supported field:asc or field:desc; relevance sorting needs a query.')
        query['sort'] = args.sort
    if args.cursor is not None:
        if args.page is not None:
            fail('unsupported_input', 'Use page or cursor, not both.')
        if args.cursor != '*' and not client.key:
            fail('authentication_required', 'OpenAlex cursor continuation requires a key; preserve this request for setup.')
        query['cursor'] = args.cursor
    else:
        query['page'] = args.page or 1
        if query['page'] * query['per_page'] > 10000:
            fail('invalid_input', 'Use cursor paging beyond 10,000 results.')
    result = client.get('/' + entity, query)
    rows = result['results']; meta = result.get('meta', {})
    if args.cursor is not None:
        continuation = {'cursor': meta['next_cursor']} if meta.get('next_cursor') else None
    else:
        total = meta.get('count')
        continuation = {'page': query['page'] + 1} if rows and (total is None or query['page'] * query['per_page'] < total) else None
    return [normalize_oa(r, fields) for r in rows], continuation


def s2_fields(fields):
    mapping = {'title': 'title', 'authors': 'authors.name', 'publication_date': 'publicationDate,year', 'source': 'venue', 'identifiers': 'externalIds', 'links': 'url,openAccessPdf', 'version': '', 'abstract': 'abstract', 'affiliations': '', 'citation_count': 'citationCount', 'type': 'publicationTypes', 'works_count': ''}
    return ','.join(sorted({'paperId'} | {v for f in fields for v in mapping[f].split(',') if v}))


def s2_id(value):
    if not value or len(value) > 500 or re.search(r'[\s?#]', value):
        fail('invalid_input', 'Use a Semantic Scholar paper ID or supported DOI/arXiv identifier.')
    return value.removeprefix('s2:')


def normalize_s2(record, fields):
    values = {'title': record.get('title'), 'authors': [a.get('name') for a in (record.get('authors') or [])] or None,
              'publication_date': record.get('publicationDate') or record.get('year'), 'source': record.get('venue') or None,
              'identifiers': record.get('externalIds'), 'links': [v for v in (public_link(record.get('url')), public_link((record.get('openAccessPdf') or {}).get('url'))) if v] or None,
              'version': None, 'abstract': record.get('abstract'), 'affiliations': None, 'citation_count': record.get('citationCount'), 'type': record.get('publicationTypes'), 'works_count': None}
    return {'provider_id': record.get('paperId'), **{f: values[f] for f in fields}}


def semantic_scholar(args, client, fields):
    if args.page is not None or args.cursor is not None or args.sort:
        fail('unsupported_input', 'Semantic Scholar relevance search uses --offset without a sort override.')
    query = {'fields': s2_fields(fields)}
    if args.operation in {'verify', 'record'}:
        identifier = 'ARXIV:1706.03762' if args.operation == 'verify' else s2_id(args.record_id)
        result = client.get('/graph/v1/paper/' + parse.quote(identifier, safe=''), query)
        return [normalize_s2(result, fields)], None
    query['limit'] = args.limit or 25
    if args.operation == 'recommend':
        result = client.get('/recommendations/v1/papers/', query, {'positivePaperIds': [s2_id(v) for v in args.positive], 'negativePaperIds': [s2_id(v) for v in args.negative]})
        return [normalize_s2(r, fields) for r in result['recommendedPapers']], None
    query['offset'] = args.offset or 0
    if args.operation == 'search':
        if not args.query:
            fail('invalid_input', 'Semantic Scholar relevance search requires query terms.')
        query['query'] = args.query
        query.update(filters(args, S2_FILTERS))
        path = '/graph/v1/paper/search'
    elif args.operation in {'references', 'citations'}:
        query.update(filters(args, {'publicationDateOrYear'} if args.operation == 'citations' else set()))
        path = '/graph/v1/paper/' + parse.quote(s2_id(args.record_id), safe='') + '/' + args.operation
    else:
        fail('unsupported_operation', 'Use Semantic Scholar recommend with positive seeds for related-paper discovery.')
    result = client.get(path, query)
    rows = result['data']
    if args.operation in {'references', 'citations'}:
        name = 'citedPaper' if args.operation == 'references' else 'citingPaper'
        rows = [r[name] for r in rows if r.get(name)]
    return [normalize_s2(r, fields) for r in rows], {'offset': result['next']} if result.get('next') is not None else None


def arxiv(args, client, fields):
    if args.filter or args.page is not None or args.cursor is not None:
        fail('unsupported_input', 'arXiv conditions belong in --query; paging uses --offset.')
    query = {'start': args.offset or 0, 'max_results': args.limit or 25}
    if args.operation in {'record', 'verify'}:
        identifier = '1706.03762v7' if args.operation == 'verify' else args.record_id.removeprefix('arxiv:').removeprefix('https://arxiv.org/abs/')
        if not re.fullmatch(r'(?:\d{4}\.\d{4,5}|[A-Za-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v\d+)?', identifier):
            fail('invalid_input', 'Use an arXiv identifier, with the version suffix when required.')
        query['id_list'] = identifier; query['max_results'] = 1
    elif args.operation == 'search':
        if not args.query:
            fail('invalid_input', 'arXiv search needs --query.')
        query['search_query'] = args.query
        if args.sort:
            name, _, direction = args.sort.partition(':')
            if name not in {'relevance', 'lastUpdatedDate', 'submittedDate'} or direction not in {'ascending', 'descending'}:
                fail('unsupported_sort', 'Use an arXiv sort field with ascending or descending.')
            query.update(sortBy=name, sortOrder=direction)
    else:
        fail('unsupported_operation', 'arXiv supports search, record, and verify; citation operations use scholarly indexes.')
    raw = client.get('/api/query', query)
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        fail('invalid_response', 'arXiv did not return valid Atom metadata.')
    ns = {'a': 'http://www.w3.org/2005/Atom', 'o': 'http://a9.com/-/spec/opensearch/1.1/', 'x': 'http://arxiv.org/schemas/atom'}
    result = []
    for item in root.findall('a:entry', ns):
        identifier = item.findtext('a:id', '', ns)
        if '/api/errors' in identifier:
            fail('request_rejected', 'arXiv rejected the query; inspect its syntax.')
        identifier = identifier.rsplit('/abs/', 1)[-1]
        if not re.search(r'v\d+$', identifier):
            version = None
        else:
            version = re.search(r'v\d+$', identifier).group()
        links = [public_link(l.get('href')) for l in item.findall('a:link', ns)]
        values = {'title': ' '.join(item.findtext('a:title', '', ns).split()), 'authors': [a.findtext('a:name', '', ns) for a in item.findall('a:author', ns)],
                  'publication_date': item.findtext('a:published', None, ns), 'source': item.findtext('x:journal_ref', None, ns) or 'arXiv',
                  'identifiers': {'arxiv': identifier, 'doi': item.findtext('x:doi', None, ns)}, 'links': [v for v in links if v] or None, 'version': version,
                  'abstract': ' '.join(item.findtext('a:summary', '', ns).split()), 'affiliations': [a.text for a in item.findall('a:author/x:affiliation', ns)] or None,
                  'citation_count': None, 'type': 'preprint', 'works_count': None}
        result.append({'provider_id': identifier, **{f: values[f] for f in fields}})
    total = int(root.findtext('o:totalResults', '0', ns))
    following = (args.offset or 0) + len(result)
    return result, {'offset': following} if args.operation == 'search' and result and following < total else None


def run(args):
    fields = validate(args)
    key, origin, free_only = load_credential(args)
    status = {'provider': args.provider, 'credential': 'configured' if key else 'absent', 'credential_source': origin, 'authentication': 'not_checked', 'openalex_metered_access': 'free_only_account' if free_only else 'not_authorized' if key and args.provider == 'openalex' else 'anonymous', 'minimum_interval_seconds': INTERVALS[args.provider]}
    if args.operation == 'status':
        return {'status': 'ready_to_check', 'operation': 'status', **status}
    client = Client(args, key, origin, free_only)
    try:
        rows, continuation = {'openalex': openalex, 'semantic-scholar': semantic_scholar, 'arxiv': arxiv}[args.provider](args, client, fields)
        applied = {k: getattr(args, k) for k in ('entity', 'query', 'record_id', 'filter', 'sort', 'page', 'cursor', 'offset', 'positive', 'negative') if getattr(args, k) not in (None, [])}
        return clean({'status': 'ok', 'provider': args.provider, 'operation': args.operation, 'applied': applied, 'fields': fields, 'limit': args.limit or (1 if args.operation in {'verify', 'record'} else 25), 'records': rows, 'continuation': continuation, 'notices': client.notices, 'access': {**status, 'authentication': client.auth, 'requests': client.calls, 'usage': client.usage}, 'metadata_only': True}, key)
    except AccessError as exc:
        exc.result.update(provider=args.provider, operation=args.operation, requests=client.calls)
        exc.result = clean(exc.result, key)
        raise
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
        fail('invalid_response', 'The provider returned metadata that does not match the supported schema.', provider=args.provider, operation=args.operation, requests=client.calls)


def main(argv=None):
    try:
        result = run(arguments(argv))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except AccessError as exc:
        print(json.dumps(exc.result, ensure_ascii=False), file=sys.stderr)
        return 2
    except OSError:
        print(json.dumps({'status': 'error', 'error': 'local_io_error', 'message': 'Cannot access the selected local configuration or request-control files.'}), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
