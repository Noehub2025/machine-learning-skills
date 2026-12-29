#!/usr/bin/env python3
"""Look up, register, and fetch selected research sources using Python 3.11+."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from urllib import error, parse, request


class SourceError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def fail(code, message):
    raise SourceError(code, message)


def public_url(value):
    """Accept public citation/download URLs, never credentials or signed URLs."""
    try:
        parts = parse.urlsplit(value)
        parts.port
    except ValueError:
        fail("invalid_url", "Use a valid public HTTPS URL.")
    secret = re.compile(r"key|token|secret|signature|credential|authorization|password", re.I)
    if (parts.scheme != "https" or not parts.hostname or parts.username is not None
            or parts.password is not None or any(c.isspace() for c in value)
            or any(secret.search(k) for k, _ in parse.parse_qsl(parts.query))):
        fail("invalid_url", "Use a public HTTPS URL without credentials or signed access parameters.")
    return parse.urlunsplit(parts._replace(fragment=""))


def source_id(value, version):
    value = value.strip()
    value = re.sub(r"^https://(?:dx\.)?doi\.org/", "doi:", value, flags=re.I)
    value = re.sub(r"^https://arxiv\.org/(?:abs|pdf)/", "arxiv:", value, flags=re.I)
    if value.lower().startswith("doi:"):
        identifier = parse.unquote(value[4:]).lower()
        if not re.fullmatch(r"10\.\d{4,9}/\S+", identifier):
            fail("invalid_id", "Supply a DOI beginning with 10. and its publisher suffix.")
        return "doi:" + identifier
    if value.lower().startswith("arxiv:"):
        identifier = value[6:].removesuffix(".pdf")
        match = re.fullmatch(r"(\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(v[1-9]\d*)?", identifier)
        if not match or (match[2] and match[2] != version):
            fail("invalid_id", "Supply an arXiv identifier whose version matches --version.")
        return "arxiv:" + match[1]
    if value.startswith("url:"):
        return "url:" + public_url(value[4:])
    if re.fullmatch(r"openalex:W\d+", value):
        return value
    if re.fullmatch(r"s2:[A-Za-z0-9]+", value):
        return value
    fail("invalid_id", "Use doi:, arxiv:, openalex:W..., s2:, or url:https://... as the identifier.")


def safe_path(root, relative):
    path = root / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts:
        fail("unsafe_path", "A stored path escapes the research directory. Inspect the manifest.")
    current = root
    for part in Path(relative).parts:
        current /= part
        if current.is_symlink():
            fail("unsafe_path", "A managed storage path is a symbolic link. Use a separate research directory.")
    return path


@contextmanager
def storage_lock(root, wait):
    lock = safe_path(root, ".sources.lock")
    deadline = time.monotonic() + wait
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                fail("busy", "Source storage is locked. Wait for the writer; remove a stale lock only after confirming it ended.")
            time.sleep(0.05)
    try:
        yield
    finally:
        lock.rmdir()


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def read_manifest(root):
    def require(condition):
        if not condition:
            raise ValueError("Invalid manifest field")

    path = safe_path(root, "sources.json")
    if not path.exists():
        return {"schema_version": 1, "sources": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
        require(data["schema_version"] == 1 and isinstance(data["sources"], dict))
        seen = set()
        for key, item in data["sources"].items():
            require(re.fullmatch(r"[0-9a-f]{64}", key))
            require(isinstance(item["title"], str) and item["title"].strip())
            require(isinstance(item["identifiers"], list) and item["identifiers"])
            for identifier in item["identifiers"]:
                require(isinstance(identifier, str) and identifier not in seen)
                seen.add(identifier)
            require(isinstance(item["versions"], dict))
            for version, record in item["versions"].items():
                require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", version))
                require(record["status"] in ("metadata", "available"))
                public_url(record["source_url"])
                if record["status"] == "available":
                    require(record["format"] in ("pdf", "html"))
                    require(record["path"] == f"sources/{key}/{version}/original.{record['format']}")
                    require(re.fullmatch(r"[0-9a-f]{64}", record["sha256"]))
                    require(isinstance(record["bytes"], int) and record["bytes"] > 0)
                    require(isinstance(record["acquired_at"], str))
        return data
    except (ValueError, TypeError, KeyError, SourceError):
        fail("invalid_manifest", "sources.json is malformed or uses an unsupported schema. Restore or adapt it before writing; it was not replaced.")


def write_manifest(root, data):
    path = safe_path(root, "sources.json")
    fd, name = tempfile.mkstemp(prefix=".sources-", suffix=".tmp", dir=root)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(data, stream, indent=2, ensure_ascii=False, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def inspect_file(path, file_format, limit):
    """Check transfer size and format markers, not scientific content or readability."""
    size = path.stat().st_size
    if not 0 < size <= limit:
        fail("invalid_file", "The file is empty or exceeds --max-bytes. Inspect the file before changing the limit.")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        first = stream.read(4096)
        digest.update(first)
        for chunk in iter(lambda: stream.read(65536), b""):
            digest.update(chunk)
        stream.seek(max(0, size - 4096))
        last = stream.read()
    if file_format == "pdf":
        valid = first.startswith(b"%PDF-") and b"%%EOF" in last
    else:
        valid = re.search(br"<(?:!doctype\s+html|html)(?:\s|>)", first, re.I) is not None
    if not valid:
        fail("invalid_file", "The content does not match the requested PDF or HTML format. Inspect the response or obtain an accessible original.")
    return {"sha256": digest.hexdigest(), "bytes": size}


def availability(root, record):
    if not record:
        return "missing"
    if record["status"] == "metadata":
        return "metadata"
    path = safe_path(root, record["path"])
    if not path.exists():
        return "missing_file"
    if not path.is_file():
        return "corrupt_file"
    try:
        actual = inspect_file(path, record["format"], record["bytes"])
    except SourceError:
        return "corrupt_file"
    return "available" if all(actual[k] == record[k] for k in actual) else "corrupt_file"


class PublicRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return super().redirect_request(req, fp, code, msg, headers, public_url(newurl))


def download(url, destination, timeout, limit):
    opener = request.build_opener(PublicRedirect())
    req = request.Request(public_url(url), headers={"User-Agent": "ml-research-source-files/1.0"})
    try:
        with opener.open(req, timeout=timeout) as response, destination.open("wb") as stream:
            if response.status != 200:
                fail("download_failed", "The server did not return a complete document. Use an accessible original or register an existing copy.")
            length = response.headers.get("Content-Length")
            expected = int(length) if length and length.isdecimal() else None
            if expected is not None and expected > limit:
                fail("invalid_file", "The response exceeds --max-bytes. Inspect its size before changing the limit.")
            total = 0
            for chunk in iter(lambda: response.read(65536), b""):
                total += len(chunk)
                if total > limit:
                    fail("invalid_file", "The response exceeds --max-bytes. Inspect its size before changing the limit.")
                stream.write(chunk)
            if expected is not None and total != expected:
                fail("download_failed", "The transfer was incomplete. Retry the same source and version.")
    except error.HTTPError as exc:
        code = exc.code
        exc.close()
        fail("download_failed", f"The server returned HTTP {code}. Use an accessible original or register a copy obtained through authorized access.")
    except (error.URLError, TimeoutError, http.client.HTTPException, ConnectionError):
        fail("download_failed", "The connection failed or timed out. Retry later or register an existing copy; no available file was recorded.")


def result(root, key, version, record, status):
    answer = {"status": status, "source_key": key, "version": version}
    if record:
        answer["record"] = record
        if record.get("path"):
            answer["file"] = str(safe_path(root, record["path"]))
    return answer


def run(args):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}", args.version):
        fail("invalid_version", "Use an explicit version or snapshot date with letters, digits, dots, underscores, or hyphens.")
    ids = list(dict.fromkeys(source_id(i, args.version) for i in [args.source_id, *args.alias]))
    if not all(math.isfinite(v) and v > 0 for v in (args.timeout, args.lock_timeout, args.max_bytes)):
        fail("invalid_limit", "Timeouts and the size limit must be finite positive numbers.")
    if args.operation != "lookup":
        if not args.title or not args.title.strip() or not args.url:
            fail("missing_input", "Registration and fetching require --title and a public --url.")
        args.url = public_url(args.url)
        if args.download_url:
            args.download_url = public_url(args.download_url)
        if (args.file or args.operation == "fetch") and not args.format:
            fail("missing_input", "Use --format pdf or --format html when retaining a file.")
        if args.operation == "fetch" and args.file:
            fail("invalid_input", "Use register --file for an existing copy, or fetch for a public URL.")
        if args.operation == "register" and args.download_url:
            fail("invalid_input", "--download-url is only used by fetch.")
        # Exact arXiv locations prevent an unversioned URL from changing underneath a record.
        for url in filter(None, (args.url, args.download_url)):
            parts = parse.urlsplit(url)
            if parts.hostname == "arxiv.org" and re.match(r"/(?:abs|pdf)/", parts.path):
                if not re.search(r"v[1-9]\d*(?:\.pdf)?$", parts.path):
                    fail("invalid_version", "Resolve the required arXiv version and use its versioned URL.")
                location_id = source_id(url, args.version)
                arxiv_ids = [identifier for identifier in ids if identifier.startswith("arxiv:")]
                if arxiv_ids and location_id not in arxiv_ids:
                    fail("invalid_id", "The arXiv URL and source identifier refer to different papers.")
    root = Path(args.research_root).expanduser().resolve()
    if args.operation == "lookup" and not root.exists():
        return {"status": "missing", "version": args.version}
    root.mkdir(parents=True, exist_ok=True)
    with storage_lock(root, args.lock_timeout):
        data = read_manifest(root)
        before = json.dumps(data, sort_keys=True)
        matches = [k for k, item in data["sources"].items() if set(ids) & set(item["identifiers"])]
        if len(matches) > 1:
            fail("alias_conflict", "These identifiers already belong to separate sources. Verify identity before merging records.")
        key = matches[0] if matches else hashlib.sha256(ids[0].encode()).hexdigest()
        item = data["sources"].get(key)
        record = item["versions"].get(args.version) if item else None
        state = availability(root, record)
        if args.operation == "lookup":
            return result(root, key, args.version, record, state)
        if item is None:
            item = {"title": args.title.strip(), "identifiers": ids, "versions": {}}
            data["sources"][key] = item
        else:
            item["identifiers"] = sorted(set(item["identifiers"]) | set(ids))
        if state == "available":
            if args.format and args.format != record["format"]:
                fail("version_conflict", "A different format is already retained for this version. Reuse it or assign the alternate edition a distinct version.")
            if args.file:
                local = inspect_file(Path(args.file), record["format"], args.max_bytes)
                if local["sha256"] != record["sha256"]:
                    fail("version_conflict", "Different content is already retained for this version. Verify the source and use a new version for changed content.")
            if json.dumps(data, sort_keys=True) != before:
                write_manifest(root, data)
            return result(root, key, args.version, record, "reused")
        if args.operation == "register" and not args.file:
            if not record:
                record = {"source_url": args.url, "status": "metadata"}
                item["versions"][args.version] = record
            if json.dumps(data, sort_keys=True) != before:
                write_manifest(root, data)
            return result(root, key, args.version, record, availability(root, record))
        if record and record.get("format") and args.format != record["format"]:
            fail("version_conflict", "Repair this version using its recorded format, or use a distinct version for another edition.")
        relative = f"sources/{key}/{args.version}/original.{args.format}"
        destination = safe_path(root, relative)
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=".download-", suffix=".tmp", dir=destination.parent)
        os.close(fd)
        temporary = Path(name)
        try:
            if args.file:
                with Path(args.file).open("rb") as incoming, temporary.open("wb") as outgoing:
                    total = 0
                    for chunk in iter(lambda: incoming.read(65536), b""):
                        total += len(chunk)
                        if total > args.max_bytes:
                            fail("invalid_file", "The local file exceeds --max-bytes. Inspect its size before changing the limit.")
                        outgoing.write(chunk)
            elif destination.is_file() and state in ("missing", "metadata"):
                # Recover a file published before an interrupted manifest write.
                inspect_file(destination, args.format, args.max_bytes)
                with destination.open("rb") as incoming, temporary.open("wb") as outgoing:
                    for chunk in iter(lambda: incoming.read(65536), b""):
                        outgoing.write(chunk)
            else:
                download(args.download_url or args.url, temporary, args.timeout, args.max_bytes)
            info = inspect_file(temporary, args.format, args.max_bytes)
            if record and record.get("sha256") and info["sha256"] != record["sha256"]:
                fail("version_conflict", "The replacement differs from the recorded copy. Verify the source; preserve changed content under a new version.")
            os.replace(temporary, destination)
            record = {"source_url": args.url, "status": "available", "path": relative,
                      "format": args.format, **info,
                      "acquired_at": datetime.now(timezone.utc).isoformat()}
            item["versions"][args.version] = record
            write_manifest(root, data)
            return result(root, key, args.version, record, "saved")
        finally:
            temporary.unlink(missing_ok=True)


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("lookup", "register", "fetch"))
    cli.add_argument("--research-root", required=True, help="The consuming project's research directory")
    cli.add_argument("--source-id", required=True, help="DOI, arXiv, OpenAlex, Semantic Scholar, or public URL identifier")
    cli.add_argument("--alias", action="append", default=[], help="Another verified identifier for the same work; repeat as needed")
    cli.add_argument("--version", required=True, help="Exact source version or snapshot date")
    cli.add_argument("--title")
    cli.add_argument("--url", help="Public original source URL; no credentials")
    cli.add_argument("--download-url", help="Public file URL if different from --url")
    cli.add_argument("--file", help="Existing PDF or HTML file to copy into managed storage")
    cli.add_argument("--format", choices=("pdf", "html"))
    cli.add_argument("--timeout", type=float, default=30, help="Timeout per network blocking operation in seconds (default: 30)")
    cli.add_argument("--lock-timeout", type=float, default=30, help="Maximum seconds to wait for another writer (default: 30)")
    cli.add_argument("--max-bytes", type=int, default=50 * 1024 * 1024, help="Maximum retained file size (default: 52428800)")
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        print(json.dumps(run(args), ensure_ascii=False))
        return 0
    except SourceError as exc:
        print(json.dumps({"status": "error", "code": exc.code, "message": str(exc)}), file=sys.stderr)
    except OSError as exc:
        print(json.dumps({"status": "error", "code": "file_error", "errno": exc.errno,
                          "message": "A file operation failed. Check the input file, permissions, and free space, then retry the same operation."}), file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
