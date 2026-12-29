"""Offline behavior checks for provider requests, private access, and portability."""
import contextlib
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit

SCRIPT = Path(__file__).resolve().parents[2] / 'skills/ml-research/scripts/research_access.py'
SPEC = importlib.util.spec_from_file_location('research_access', SCRIPT)
access = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(access)
KEY = 'synthetic-secret-for-tests'
WORK = {'id': 'https://openalex.org/W1', 'display_name': 'A useful construction', 'publication_date': '2024-01-01', 'ids': {'doi': 'https://doi.org/10.1234/test'}, 'authorships': [{'author': {'display_name': 'Author'}, 'institutions': [{'display_name': 'Institute'}]}], 'abstract_inverted_index': {'useful': [1], 'A': [0]}, 'locations': [{'landing_page_url': 'https://example.org/paper', 'pdf_url': 'https://example.org/paper.pdf'}], 'cited_by_count': 12}
PAPER = {'paperId': 'paper1', 'title': 'A method', 'authors': [{'name': 'Author'}], 'externalIds': {'ArXiv': '1706.03762'}, 'url': 'https://example.org/paper', 'abstract': 'A result.'}
ATOM = b'''<feed xmlns="http://www.w3.org/2005/Atom" xmlns:op="http://a9.com/-/spec/opensearch/1.1/" xmlns:arxiv="http://arxiv.org/schemas/atom"><op:totalResults>2</op:totalResults><entry><id>http://arxiv.org/abs/1706.03762v7</id><title>Attention Is All You Need</title><published>2017-06-12T00:00:00Z</published><summary>A construction.</summary><author><name>Author</name></author><link href="https://arxiv.org/abs/1706.03762v7"/><link href="https://arxiv.org/pdf/1706.03762v7" type="application/pdf"/></entry></feed>'''


class Response(io.BytesIO):
    def __init__(self, value, url, headers=None):
        super().__init__(value if isinstance(value, bytes) else json.dumps(value).encode())
        self.url = url
        self.headers = headers or {}
    def geturl(self):
        return self.url


class Opener:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []
    def open(self, req, timeout):
        self.requests.append(req)
        if not self.responses:
            raise AssertionError('Unexpected request')
        value = self.responses.pop(0)
        if isinstance(value, Exception):
            raise value
        return Response(value, req.full_url, {'X-RateLimit-Remaining': '999'})


class AccessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.env = mock.patch.dict(os.environ, {}, clear=True)
        self.env.start()
        self.spacing = mock.patch.dict(access.INTERVALS, {p: 0.001 for p in access.ORIGINS})
        self.spacing.start()
    def tearDown(self):
        self.spacing.stop(); self.env.stop(); self.temp.cleanup()
    def args(self, provider='openalex', operation='search', *extra):
        defaults = ['--query', 'representation learning'] if operation == 'search' else []
        return access.arguments([provider, operation, '--research-root', str(self.root/'project/nh-ml-research'), '--state-dir', str(self.root/'state'), '--max-wait', '0.05', *defaults, *extra])
    def execute(self, args, *responses):
        opener = Opener(*responses)
        with mock.patch.object(access.request, 'build_opener', return_value=opener):
            result = access.run(args)
        return result, opener
    def assert_error(self, code, args, *responses):
        with self.assertRaises(access.AccessError) as raised:
            self.execute(args, *responses)
        self.assertEqual(code, raised.exception.result['error'])
        return raised.exception.result
    def http_error(self, status, body=b'blocked', headers=None):
        return HTTPError('https://api.openalex.org/works', status, 'error '+KEY, headers or {}, io.BytesIO(body))

    def test_status_neither_reads_network_nor_creates_store_or_state(self):
        result, opener = self.execute(self.args(operation='status'))
        self.assertEqual('absent', result['credential'])
        self.assertEqual('not_checked', result['authentication'])
        self.assertFalse(opener.requests)
        self.assertFalse((self.root/'project').exists())
        self.assertFalse((self.root/'state').exists())

    def test_status_configured_does_not_claim_authenticated(self):
        os.environ['OPENALEX_API_KEY'] = KEY
        result, _ = self.execute(self.args(operation='status'))
        self.assertEqual('configured', result['credential'])
        self.assertEqual('not_checked', result['authentication'])
        self.assertNotIn(KEY, json.dumps(result))

    def test_search_preserves_institution_year_and_optional_fields(self):
        args = self.args('openalex', 'search', '--filter', 'authorships.institutions.id=I1', '--filter', 'publication_year=2023-2024', '--fields', 'title,abstract,affiliations,citation_count,version', '--sort', 'cited_by_count:desc', '--limit', '2')
        result, opener = self.execute(args, {'results': [WORK], 'meta': {'count': 10}})
        q = parse_qs(urlsplit(opener.requests[0].full_url).query)
        self.assertEqual(['authorships.institutions.id:I1,publication_year:2023-2024'], q['filter'])
        self.assertEqual(['cited_by_count:desc'], q['sort'])
        self.assertEqual('A useful', result['records'][0]['abstract'])
        self.assertEqual(['Institute'], result['records'][0]['affiliations'])
        self.assertIsNone(result['records'][0]['version'])
        self.assertEqual({'page': 2}, result['continuation'])
        self.assertEqual(1, len(opener.requests))
        self.assertFalse((self.root/'project').exists())

    def test_entity_search_and_record(self):
        result, opener = self.execute(self.args('openalex', 'search', '--entity', 'institutions', '--filter', 'country_code=US'), {'results': [{'id': 'https://openalex.org/I1', 'display_name': 'Institute'}], 'meta': {'count': 1}})
        self.assertEqual('/institutions', urlsplit(opener.requests[0].full_url).path)
        self.assertEqual('Institute', result['records'][0]['title'])
        _, opener = self.execute(self.args('openalex', 'record', '--entity', 'authors', '--id', 'A123'), {'id': 'https://openalex.org/A123'})
        self.assertEqual('/authors/A123', urlsplit(opener.requests[0].full_url).path)

    def test_references_resolve_linked_records_and_stop_at_one_page(self):
        result, opener = self.execute(self.args('openalex', 'references', '--id', 'W9', '--limit', '1'), {'id': 'https://openalex.org/W9', 'referenced_works': [WORK['id'], 'https://openalex.org/W2']}, {'results': [WORK]})
        self.assertEqual(2, len(opener.requests))
        self.assertIn('openalex:W1', parse_qs(urlsplit(opener.requests[1].full_url).query)['filter'][0])
        self.assertEqual('A useful construction', result['records'][0]['title'])
        self.assertEqual({'offset': 1}, result['continuation'])

    def test_related_resolves_records(self):
        result, _ = self.execute(self.args('openalex', 'related', '--id', 'W9'), {'id': 'https://openalex.org/W9', 'related_works': [WORK['id']]}, {'results': [WORK]})
        self.assertEqual(WORK['id'], result['records'][0]['provider_id'])

    def test_linked_missing_or_merged_ids_do_not_silently_hide_results(self):
        args = self.args('openalex', 'related', '--id', 'W9')
        for rows in ([], [WORK]):
            result, _ = self.execute(args, {'related_works': ['https://openalex.org/W2']}, {'results': rows})
            self.assertEqual(len(rows), len(result['records']))
            self.assertEqual(['https://openalex.org/W2'], result['notices'][0]['linked_ids_without_exact_match'])

    def test_citations_use_incoming_direction_and_preserve_filter(self):
        _, opener = self.execute(self.args('openalex', 'citations', '--id', 'W9', '--filter', 'from_publication_date=2020-01-01'), {'results': [], 'meta': {'count': 0}})
        self.assertEqual(['from_publication_date:2020-01-01,cites:W9'], parse_qs(urlsplit(opener.requests[0].full_url).query)['filter'])

    def test_no_links_is_valid_empty_result(self):
        result, opener = self.execute(self.args('openalex', 'references', '--id', 'W9'), {'referenced_works': []})
        self.assertEqual([], result['records']); self.assertEqual(1, len(opener.requests))

    def test_unsupported_filter_or_sort_is_not_silently_ignored(self):
        self.assert_error('unsupported_filter', self.args('openalex', 'search', '--filter', 'made_up=1'))
        self.assert_error('unsupported_sort', self.args('openalex', 'search', '--sort', 'made_up:desc'))
        self.assert_error('unsupported_input', self.args('openalex', 'references', '--id', 'W9', '--filter', 'publication_year=2024'))
        self.assert_error('unsupported_input', self.args('semantic-scholar', 'search', '--sort', 'citationCount:desc'))
        self.assert_error('unsupported_input', self.args('arxiv', 'search', '--filter', 'year=2024'))

    def test_unsupported_operation_or_unused_arguments_fail(self):
        self.assert_error('unsupported_operation', self.args('arxiv', 'citations', '--id', '1706.03762'))
        self.assert_error('unsupported_operation', self.args('semantic-scholar', 'related', '--id', 'paper1'))
        self.assert_error('unsupported_input', self.args('openalex', 'record', '--id', 'W1', '--query', 'ignored'))
        self.assert_error('unsupported_input', self.args('openalex', 'search', '--offset', '3'))

    def test_cursor_continuation_needs_auth_without_network(self):
        self.assert_error('authentication_required', self.args('openalex', 'search', '--cursor', 'next-token'))

    def test_cursor_is_returned_not_automatically_followed(self):
        result, opener = self.execute(self.args('openalex', 'search', '--cursor', '*'), {'results': [WORK], 'meta': {'next_cursor': 'next-token'}})
        self.assertEqual({'cursor': 'next-token'}, result['continuation']); self.assertEqual(1, len(opener.requests))

    def test_arxiv_record_keeps_exact_version_and_links(self):
        result, opener = self.execute(self.args('arxiv', 'record', '--id', '1706.03762v7'), ATOM)
        self.assertEqual('v7', result['records'][0]['version'])
        self.assertEqual(['1706.03762v7'], parse_qs(urlsplit(opener.requests[0].full_url).query)['id_list'])
        self.assertIsNone(result['continuation'])

    def test_arxiv_query_and_pagination(self):
        result, opener = self.execute(self.args('arxiv', 'search', '--sort', 'submittedDate:descending', '--limit', '1'), ATOM)
        q = parse_qs(urlsplit(opener.requests[0].full_url).query)
        self.assertEqual(['submittedDate'], q['sortBy']); self.assertEqual({'offset': 1}, result['continuation'])

    def test_s2_search_passes_only_native_filters(self):
        result, opener = self.execute(self.args('semantic-scholar', 'search', '--filter', 'year=2024', '--fields', 'title,abstract,affiliations'), {'data': [PAPER], 'next': 25})
        q = parse_qs(urlsplit(opener.requests[0].full_url).query)
        self.assertEqual(['2024'], q['year']); self.assertIsNone(result['records'][0]['affiliations'])
        self.assertEqual({'offset': 25}, result['continuation'])
        self.assert_error('unsupported_filter', self.args('semantic-scholar', 'search', '--filter', 'institutions.id=I1'))

    def test_s2_reference_and_citation_directions(self):
        for operation, field in [('references', 'citedPaper'), ('citations', 'citingPaper')]:
            result, opener = self.execute(self.args('semantic-scholar', operation, '--id', 'ARXIV:1706.03762'), {'data': [{field: PAPER}]})
            self.assertEqual('paper1', result['records'][0]['provider_id'])
            self.assertTrue(urlsplit(opener.requests[0].full_url).path.endswith('/'+operation))

    def test_s2_recommendation_seeds_and_no_other_provider(self):
        result, opener = self.execute(self.args('semantic-scholar', 'recommend', '--positive', 'p1', '--positive', 'p2', '--negative', 'p3'), {'recommendedPapers': [PAPER]})
        self.assertEqual({'positivePaperIds': ['p1', 'p2'], 'negativePaperIds': ['p3']}, json.loads(opener.requests[0].data))
        self.assertEqual('api.semanticscholar.org', urlsplit(opener.requests[0].full_url).hostname)
        self.assertEqual(1, result['access']['requests'])

    def test_anonymous_does_not_read_even_an_explicit_credentials_file(self):
        args = self.args('openalex', 'search', '--anonymous', '--credentials-file', '/does/not/exist')
        result, opener = self.execute(args, {'results': [], 'meta': {'count': 0}})
        self.assertEqual('anonymous_succeeded', result['access']['authentication'])
        self.assertIsNone(opener.requests[0].get_header('Authorization'))

    def test_key_uses_header_and_never_output_or_url(self):
        os.environ['S2_API_KEY'] = KEY
        result, opener = self.execute(self.args('semantic-scholar', 'record', '--id', 'p1'), {**PAPER, 'title': KEY, 'openAccessPdf': {'url': 'https://example.org/pdf?api_key='+KEY}})
        self.assertEqual(KEY, opener.requests[0].get_header('X-api-key'))
        self.assertNotIn(KEY, opener.requests[0].full_url)
        self.assertNotIn(KEY, json.dumps(result))
        self.assertEqual(['https://example.org/paper'], result['records'][0]['links'])

    def test_selected_key_only_and_plain_file_not_executed(self):
        path = self.root/'credentials.env'
        path.write_text('S2_API_KEY='+KEY+'\nUNRELATED=$(touch ignored)\nOPENALEX_API_KEY=another\n')
        path.chmod(0o600)
        result, opener = self.execute(self.args('semantic-scholar', 'verify', '--credentials-file', str(path)), PAPER)
        self.assertEqual(KEY, opener.requests[0].get_header('X-api-key'))
        self.assertEqual('accepted', result['access']['authentication'])
        self.assertFalse((self.root/'ignored').exists())

    def test_insecure_or_duplicate_credentials_rejected(self):
        path = self.root/'credentials.env'; path.write_text('S2_API_KEY='+KEY+'\n'); path.chmod(0o644)
        self.assert_error('unsafe_credentials', self.args('semantic-scholar', 'status', '--credentials-file', str(path)))
        path.chmod(0o600); path.write_text('S2_API_KEY=a\nS2_API_KEY=b\n')
        self.assert_error('invalid_credentials', self.args('semantic-scholar', 'status', '--credentials-file', str(path)))
        link = self.root/'link.env'; link.symlink_to(path)
        self.assert_error('unsafe_credentials', self.args('semantic-scholar', 'status', '--credentials-file', str(link)))

    def test_credential_file_in_research_store_rejected(self):
        path = self.root/'project/nh-ml-research/key'; path.parent.mkdir(parents=True); path.write_text('S2_API_KEY=a'); path.chmod(0o600)
        self.assert_error('unsafe_credentials', self.args('semantic-scholar', 'status', '--credentials-file', str(path)))

    def test_nested_research_store_credential_file_rejected(self):
        root = self.root / 'project' / 'nh-ml' / 'research'
        path = root / 'credentials.env'
        path.parent.mkdir(parents=True)
        path.write_text('S2_API_KEY=' + KEY + '\n')
        path.chmod(0o600)
        args = self.args('semantic-scholar', 'status', '--research-root', str(root), '--credentials-file', str(path))
        self.assert_error('unsafe_credentials', args)

    def test_search_accepts_nested_research_location_without_creating_it(self):
        project = self.root / 'shared-project'
        research = project / 'nh-ml' / 'research'
        project.mkdir()
        guide = project / 'AGENTS.md'
        guide.write_text('Research location: nh-ml/research/.\n')
        args = self.args('openalex', 'search', '--research-root', str(research), '--anonymous')
        result, opener = self.execute(args, {'results': [WORK], 'meta': {'count': 1}})
        self.assertEqual('A useful construction', result['records'][0]['title'])
        self.assertEqual(1, len(opener.requests))
        self.assertEqual(str(research), args.research_root)
        self.assertFalse((project / 'nh-ml').exists())
        self.assertFalse((project / 'nh-ml-research').exists())
        self.assertEqual('Research location: nh-ml/research/.\n', guide.read_text())

    def test_paid_balance_does_not_authorize_search(self):
        os.environ['OPENALEX_API_KEY'] = KEY
        self.assert_error('spending_policy_required', self.args())
        # A free singleton can verify authentication without authorizing searches.
        result, _ = self.execute(self.args(operation='verify'), WORK)
        self.assertEqual('accepted', result['access']['authentication'])
        self.assertEqual('not_authorized', result['access']['openalex_metered_access'])

    def test_free_only_account_can_run_pending_query(self):
        os.environ.update(OPENALEX_API_KEY=KEY, OPENALEX_FREE_ONLY_ACCOUNT='true')
        result, opener = self.execute(self.args('openalex', 'search', '--filter', 'publication_year=2024'), {'results': [WORK], 'meta': {'count': 1}})
        self.assertEqual('accepted', result['access']['authentication'])
        self.assertEqual(['publication_year:2024'], parse_qs(urlsplit(opener.requests[0].full_url).query)['filter'])

    def test_authentication_failure_does_not_retry_or_echo_raw_error(self):
        os.environ['S2_API_KEY'] = KEY
        result = self.assert_error('authentication_rejected', self.args('semantic-scholar', 'record', '--id', 'p1'), self.http_error(401, KEY.encode()))
        self.assertEqual(1, result['requests']); self.assertNotIn(KEY, json.dumps(result))

    def test_activation_and_quota_are_distinct_from_transient_errors(self):
        self.assert_error('key_inactive', self.args(operation='verify'), self.http_error(403, b'key_not_activated'))
        self.assert_error('allowance_exhausted', self.args(), self.http_error(429, b'daily budget exhausted'))
        self.assert_error('rate_limited', self.args(), self.http_error(429, b'too many requests', {'Retry-After': '10'}))

    def test_bounded_retry_preserves_query_and_only_emits_success_records(self):
        error_response = self.http_error(503, headers={'Retry-After': '0'})
        result, opener = self.execute(self.args(), error_response, {'results': [WORK], 'meta': {'count': 1}})
        self.assertEqual(2, len(opener.requests)); self.assertEqual(opener.requests[0].full_url, opener.requests[1].full_url)
        self.assertEqual('ok', result['status'])

    def test_two_retries_maximum(self):
        errors = [self.http_error(503, headers={'Retry-After': '0'}) for _ in range(3)]
        result = self.assert_error('service_unavailable', self.args(), *errors)
        self.assertEqual(3, result['requests'])

    def test_redirect_never_forwarded(self):
        result = self.assert_error('redirect_blocked', self.args(), self.http_error(302, headers={'Location': 'https://attacker.invalid'}))
        self.assertEqual(1, result['requests'])
        self.assertIsNone(access.NoRedirect().redirect_request(None, None, 302, '', {}, 'https://attacker.invalid'))

    def test_network_and_invalid_response_errors(self):
        self.assert_error('network_error', self.args('openalex', 'search', '--retries', '0'), URLError(KEY))
        self.assert_error('invalid_response', self.args(), b'not json')
        self.assert_error('invalid_response', self.args(), {'wrong': []})
        self.assert_error('invalid_response', self.args('arxiv', 'search'), b'<invalid')

    def test_response_size_bound(self):
        with mock.patch.object(access, 'MAX_RESPONSE', 10):
            self.assert_error('response_too_large', self.args(), b'x'*11)

    def test_request_spacing_persists_across_calls(self):
        args = self.args()
        with mock.patch.dict(access.INTERVALS, {'openalex': 0.02}):
            started = time.monotonic()
            for _ in range(2):
                with access.request_slot(args): pass
            self.assertGreaterEqual(time.monotonic()-started, 0.018)
        self.assertFalse((self.root/'state/openalex.lock').exists())

    def test_concurrent_calls_do_not_overlap(self):
        args = self.args(); active = []; overlaps = []
        def use_slot():
            with access.request_slot(args):
                if active: overlaps.append(True)
                active.append(1); time.sleep(0.005); active.pop()
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda _: use_slot(), range(2)))
        self.assertFalse(overlaps)

    def test_private_state_refuses_symlinks(self):
        target = self.root/'other'; target.mkdir(); (self.root/'state').symlink_to(target, target_is_directory=True)
        self.assert_error('unsafe_state', self.args(), {'results': []})

    def test_unwritable_state_recovers_outside_project_without_changing_request(self):
        initial = self.args('openalex', 'search', '--filter', 'publication_year=2023-2024')
        selected_path = Path(initial.state_dir)
        mkdir = Path.mkdir

        def restricted_mkdir(path, *args, **kwargs):
            if path == selected_path:
                raise PermissionError('Test host denies this state location')
            return mkdir(path, *args, **kwargs)

        opener = Opener()
        stderr = io.StringIO()
        with mock.patch.object(access, 'arguments', return_value=initial), mock.patch.object(access.Path, 'mkdir', restricted_mkdir), mock.patch.object(access.request, 'build_opener', return_value=opener), contextlib.redirect_stderr(stderr):
            self.assertEqual(2, access.main([]))
        self.assertEqual('local_io_error', json.loads(stderr.getvalue())['error'])
        self.assertFalse(opener.requests)

        private_parent = self.root/'private'; private_parent.mkdir(mode=0o700)
        fallback = Path(tempfile.mkdtemp(prefix='nh-ml-research-access-', dir=private_parent))
        resumed = self.args('openalex', 'search', '--filter', 'publication_year=2023-2024', '--state-dir', str(fallback))
        for _ in range(2):
            result, sent = self.execute(resumed, {'results': [WORK]})
            self.assertEqual('ok', result['status'])
            self.assertEqual(initial.query, result['applied']['query'])
            self.assertEqual(initial.filter, result['applied']['filter'])
            self.assertEqual(1, len(sent.requests))
        self.assertTrue((fallback/'openalex.json').is_file())
        if os.name == 'posix':
            self.assertEqual(0o700, fallback.stat().st_mode & 0o777)
            self.assertEqual(0o600, (fallback/'openalex.json').stat().st_mode & 0o777)
        self.assertFalse((self.root/'project').exists())
        self.assertFalse(selected_path.exists())

    def test_input_limits_and_missing_inputs(self):
        self.assert_error('invalid_input', self.args('openalex', 'record'))
        self.assert_error('invalid_input', self.args('openalex', 'search', '--limit', '101'))
        self.assert_error('invalid_input', self.args('semantic-scholar', 'recommend'))
        self.assert_error('invalid_input', self.args('openalex', 'search', '--timeout', 'nan'))
        self.assert_error('unsupported_field', self.args('openalex', 'search', '--fields', 'raw_response'))

    def test_copied_skill_status_and_file_reuse_without_repository(self):
        bundle = self.root/'standalone'; shutil.copytree(SCRIPT.parents[1], bundle, ignore=shutil.ignore_patterns('__pycache__'))
        env = {'PATH': os.environ.get('PATH', '/usr/bin:/bin'), 'HOME': str(self.root/'home')}
        status = subprocess.run([sys.executable, str(bundle/'scripts/research_access.py'), 'openalex', 'status', '--anonymous'], env=env, capture_output=True, text=True)
        self.assertEqual(0, status.returncode, status.stderr)
        local = self.root/'original.html'; local.write_text('<!doctype html><html><body>Evidence</body></html>')
        for relative in ('consumer/nh-ml-research', 'shared-consumer/nh-ml/research'):
            with self.subTest(location=relative):
                root = self.root / relative
                command = [sys.executable, str(bundle/'scripts/research_sources.py'), 'register', '--research-root', str(root), '--source-id', 'url:https://example.org/paper', '--version', 'v1', '--title', 'Evidence', '--url', 'https://example.org/paper', '--file', str(local), '--format', 'html']
                first = subprocess.run(command, env=env, capture_output=True, text=True)
                second = subprocess.run(command, env=env, capture_output=True, text=True)
                self.assertEqual(0, first.returncode, first.stderr)
                self.assertEqual(0, second.returncode, second.stderr)
                self.assertEqual('saved', json.loads(first.stdout)['status'])
                self.assertEqual('reused', json.loads(second.stdout)['status'])
                self.assertEqual(json.loads(first.stdout)['file'], json.loads(second.stdout)['file'])
                self.assertTrue(Path(json.loads(first.stdout)['file']).is_relative_to((root / 'sources').resolve()))


if __name__ == '__main__':
    unittest.main()
