"""Offline behavior tests for the assembled source-file helper."""

from concurrent.futures import ThreadPoolExecutor
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock
from urllib.error import HTTPError, URLError


SCRIPT = Path(__file__).resolve().parents[2] / "skills" / "ml-research" / "scripts" / "research_sources.py"
SPEC = importlib.util.spec_from_file_location("research_sources", SCRIPT)
sources = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sources)
HTML = b"<!doctype html><html><body>A selected source.</body></html>"
PDF = b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n"


class Response(io.BytesIO):
    status = 200

    def __init__(self, content, length=None):
        super().__init__(content)
        self.headers = {"Content-Length": str(len(content) if length is None else length)}


class SourceFilesTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.root = self.base / "project" / "nh-ml-research"
        self.local = self.base / "source.html"
        self.local.write_bytes(HTML)

    def argv(self, operation="register", **values):
        options = {"research_root": self.root, "source_id": "doi:10.1234/example", "version": "v1"}
        if operation != "lookup":
            options.update(title="Selected source", url="https://example.org/paper")
        options.update(values)
        result = [operation]
        for key, value in options.items():
            if value is not None:
                result.extend(["--" + key.replace("_", "-"), str(value)])
        return result

    def run_helper(self, operation="register", **values):
        return sources.run(sources.parser().parse_args(self.argv(operation, **values)))

    def cli(self, operation="register", **values):
        return subprocess.run([sys.executable, str(SCRIPT), *self.argv(operation, **values)],
                              text=True, capture_output=True, check=False)

    def manifest(self):
        return json.loads((self.root / "sources.json").read_text())

    def assert_no_partial_files(self):
        self.assertFalse(list(self.root.rglob("*.tmp")))
        self.assertFalse((self.root / ".sources.lock").exists())

    def test_lookup_before_first_save_does_not_create_directory(self):
        output = self.cli("lookup")
        self.assertEqual(output.returncode, 0, output.stderr)
        self.assertEqual(json.loads(output.stdout)["status"], "missing")
        self.assertFalse(self.root.exists())

    def test_first_metadata_registration_does_not_create_notes_or_files(self):
        output = self.cli()
        self.assertEqual(output.returncode, 0, output.stderr)
        self.assertEqual(json.loads(output.stdout)["status"], "metadata")
        self.assertEqual(set(p.name for p in self.root.iterdir()), {"sources.json"})

    def test_first_file_registration_and_repeat_are_executable(self):
        output = self.cli(file=self.local, format="html")
        self.assertEqual(output.returncode, 0, output.stderr)
        saved = json.loads(output.stdout)
        self.assertEqual(saved["status"], "saved")
        self.assertEqual(Path(saved["file"]).read_bytes(), HTML)
        self.assertEqual(self.local.read_bytes(), HTML)
        before = (self.root / "sources.json").read_bytes()
        output = self.cli(file=self.local, format="html")
        self.assertEqual(output.returncode, 0, output.stderr)
        self.assertEqual(json.loads(output.stdout)["status"], "reused")
        self.assertEqual((self.root / "sources.json").read_bytes(), before)
        self.assertEqual(self.run_helper("lookup")["status"], "available")
        self.assert_no_partial_files()

    def test_fetch_reuses_intact_file_without_network(self):
        saved = self.run_helper(file=self.local, format="html")
        with mock.patch.object(sources.request, "build_opener", side_effect=AssertionError("Unexpected network access")):
            reused = self.run_helper("fetch", format="html")
        self.assertEqual(reused["status"], "reused")
        self.assertEqual(reused["file"], saved["file"])

    def test_nested_research_root_reuses_files_without_changing_project_records(self):
        project = self.base / "shared-project"
        self.root = project / "nh-ml" / "research"
        self.root.mkdir(parents=True)
        records = {
            self.root.parent / "index.yaml": "records:\n  - path: research/index.yaml\n  - path: decisions/model.md\n",
            self.root / "index.yaml": "notes:\n  - note: scaling.md\n",
            self.root / "scaling.md": "# Scaling\nKeep the supported research finding.\n",
            self.root.parent / "decisions" / "model.md": "# Model\nKeep the project decision.\n",
        }
        for path, content in records.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content)
        before = {path: path.read_bytes() for path in records}
        saved = self.run_helper(file=self.local, format="html")
        manifest_before = (self.root / "sources.json").read_bytes()
        with mock.patch.object(sources.request, "build_opener", side_effect=AssertionError("Unexpected network access")):
            lookup = self.run_helper("lookup")
            reused = self.run_helper("fetch", format="html")
        self.assertEqual(lookup["status"], "available")
        self.assertEqual(reused["status"], "reused")
        self.assertEqual(saved["file"], reused["file"])
        self.assertTrue(Path(reused["file"]).is_relative_to((self.root / "sources").resolve()))
        self.assertEqual(Path(reused["file"]).read_bytes(), HTML)
        self.assertEqual((self.root / "sources.json").read_bytes(), manifest_before)
        self.assertEqual({path: path.read_bytes() for path in records}, before)
        self.assertFalse((self.root.parent / "sources.json").exists())
        self.assertFalse((project / "nh-ml-research").exists())
        self.assert_no_partial_files()

    def test_alias_and_version_reuse(self):
        saved = self.run_helper(file=self.local, format="html", alias="openalex:W123")
        found = self.run_helper("lookup", source_id="openalex:W123")
        self.assertEqual(found["file"], saved["file"])
        other = self.run_helper(file=self.local, format="html", source_id="openalex:W123", version="v2")
        self.assertEqual(other["source_key"], saved["source_key"])
        self.assertNotEqual(other["file"], saved["file"])
        self.assertEqual(len(self.manifest()["sources"]), 1)

    def test_alias_conflict_preserves_both_records(self):
        self.run_helper()
        self.run_helper(source_id="openalex:W123")
        before = (self.root / "sources.json").read_bytes()
        with self.assertRaisesRegex(sources.SourceError, "separate sources"):
            self.run_helper(alias="openalex:W123")
        self.assertEqual((self.root / "sources.json").read_bytes(), before)

    def test_changed_content_cannot_replace_same_version(self):
        saved = self.run_helper(file=self.local, format="html")
        self.local.write_bytes(HTML.replace(b"selected", b"changed"))
        before = (self.root / "sources.json").read_bytes()
        output = self.cli(file=self.local, format="html")
        self.assertEqual(output.returncode, 2)
        self.assertEqual(json.loads(output.stderr)["code"], "version_conflict")
        self.assertEqual(Path(saved["file"]).read_bytes(), HTML)
        self.assertEqual((self.root / "sources.json").read_bytes(), before)

    def test_missing_and_corrupt_copies_are_detected_and_repaired(self):
        saved = self.run_helper(file=self.local, format="html")
        path = Path(saved["file"])
        path.unlink()
        self.assertEqual(self.run_helper("lookup")["status"], "missing_file")
        self.run_helper(file=self.local, format="html")
        path.write_bytes(HTML.replace(b"selected", b"corrupted"))
        self.assertEqual(self.run_helper("lookup")["status"], "corrupt_file")
        self.run_helper(file=self.local, format="html")
        self.assertEqual(self.run_helper("lookup")["status"], "available")
        self.assertEqual(path.read_bytes(), HTML)

    def test_corrupt_copy_requires_the_recorded_content_to_repair(self):
        saved = self.run_helper(file=self.local, format="html")
        Path(saved["file"]).unlink()
        self.local.write_bytes(HTML.replace(b"selected", b"updated"))
        with self.assertRaisesRegex(sources.SourceError, "replacement differs"):
            self.run_helper(file=self.local, format="html")
        self.assertEqual(self.run_helper("lookup")["status"], "missing_file")
        self.assert_no_partial_files()

    def test_invalid_local_file_preserves_existing_manifest(self):
        self.run_helper()
        before = (self.root / "sources.json").read_bytes()
        for content in (b"", HTML, b"%PDF-1.7\ntruncated"):
            with self.subTest(content=content):
                self.local.write_bytes(content)
                with self.assertRaises(sources.SourceError):
                    self.run_helper(file=self.local, format="pdf")
                self.assertEqual((self.root / "sources.json").read_bytes(), before)
                self.assert_no_partial_files()

    def test_fetch_and_reuse_with_mocked_https_transport(self):
        with mock.patch.object(sources.request, "build_opener") as build:
            build.return_value.open.return_value = Response(PDF)
            saved = self.run_helper("fetch", format="pdf", download_url="https://example.org/paper.pdf")
            self.assertEqual(Path(saved["file"]).read_bytes(), PDF)
            reused = self.run_helper("fetch", format="pdf")
            self.assertEqual(reused["status"], "reused")
            build.return_value.open.assert_called_once()
        self.assert_no_partial_files()

    def test_failed_downloads_never_become_available(self):
        self.run_helper()
        before = (self.root / "sources.json").read_bytes()
        failures = (URLError("sensitive details"), TimeoutError(),
                    HTTPError("https://example.org", 403, "Forbidden", {}, None))
        for failure in failures:
            with self.subTest(failure=type(failure).__name__), mock.patch.object(sources.request, "build_opener") as build:
                build.return_value.open.side_effect = failure
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    exit_code = sources.main(self.argv("fetch", format="pdf"))
                self.assertEqual(exit_code, 2)
                self.assertEqual(json.loads(stderr.getvalue())["code"], "download_failed")
                self.assertNotIn("sensitive details", stderr.getvalue())
                self.assertEqual((self.root / "sources.json").read_bytes(), before)
                self.assert_no_partial_files()

    def test_truncated_or_oversized_transfers_are_not_saved(self):
        for length, limit in ((len(PDF) + 10, 1000), (len(PDF), 10)):
            with self.subTest(length=length), mock.patch.object(sources.request, "build_opener") as build:
                build.return_value.open.return_value = Response(PDF, length)
                with self.assertRaises(sources.SourceError):
                    self.run_helper("fetch", format="pdf", max_bytes=limit)
                self.assertFalse((self.root / "sources.json").exists())
                self.assertFalse(list(self.root.rglob("original.*")))
                self.assert_no_partial_files()

    def test_interrupted_manifest_publish_recovers_completed_file_without_network(self):
        with mock.patch.object(sources, "write_manifest", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.run_helper(file=self.local, format="html")
        self.assertFalse((self.root / "sources.json").exists())
        self.assertEqual(len(list(self.root.rglob("original.html"))), 1)
        with mock.patch.object(sources.request, "build_opener", side_effect=AssertionError("Unexpected network access")):
            recovered = self.run_helper("fetch", format="html")
        self.assertEqual(recovered["status"], "saved")
        self.assertEqual(self.run_helper("lookup")["status"], "available")

    def test_invalid_manifest_is_never_overwritten(self):
        self.root.mkdir(parents=True)
        for content in ('{"broken":', '{"schema_version": 99, "sources": {}}',
                        '{"schema_version": 1, "schema_version": 1, "sources": {}}'):
            with self.subTest(content=content):
                path = self.root / "sources.json"
                path.write_text(content)
                output = self.cli()
                self.assertEqual(output.returncode, 2)
                self.assertEqual(json.loads(output.stderr)["code"], "invalid_manifest")
                self.assertEqual(path.read_text(), content)

    def test_metadata_registration_then_interrupted_file_publish_recovers(self):
        self.run_helper()
        with mock.patch.object(sources, "write_manifest", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.run_helper(file=self.local, format="html")
        self.assertEqual(self.run_helper("lookup")["status"], "metadata")
        with mock.patch.object(sources.request, "build_opener", side_effect=AssertionError("Unexpected network access")):
            self.run_helper("fetch", format="html")
        self.assertEqual(self.run_helper("lookup")["status"], "available")

    def test_reject_paths_credentials_and_unversioned_arxiv(self):
        for overrides in ({"version": "../../outside"},
                          {"url": "https://user:secret@example.org/paper"},
                          {"url": "https://example.org/paper?api_key=secret"},
                          {"url": "http://example.org/paper"},
                          {"source_id": "arxiv:1706.03762", "url": "https://arxiv.org/pdf/1706.03762"},
                          {"source_id": "arxiv:1706.03762", "url": "https://arxiv.org/pdf/1810.04805v1"},
                          {"source_id": "arxiv:1706.03762v2"}):
            with self.subTest(overrides=overrides):
                output = self.cli(**overrides)
                self.assertEqual(output.returncode, 2)
                self.assertNotIn("secret", output.stderr)
        self.assertFalse(self.root.exists())

    def test_doi_and_arxiv_identifier_normalization(self):
        saved = self.run_helper(source_id="https://doi.org/10.1234/EXAMPLE", file=self.local, format="html")
        self.assertEqual(self.run_helper("lookup")["file"], saved["file"])
        self.assertEqual(sources.source_id("https://arxiv.org/abs/1706.03762v7", "v7"), "arxiv:1706.03762")

    def test_command_documentation_options_match_the_parser(self):
        documentation = (SCRIPT.parents[1] / "references" / "source-files.md").read_text()
        flags = set(sources.re.findall(r"--[a-z][a-z-]+", documentation))
        supported = {flag for action in sources.parser()._actions for flag in action.option_strings}
        self.assertLessEqual(flags, supported)
        output = subprocess.run([sys.executable, str(SCRIPT), "--help"], text=True, capture_output=True)
        self.assertEqual(output.returncode, 0)
        for operation in ("lookup", "register", "fetch"):
            self.assertIn(operation, output.stdout)

    def test_redirect_cannot_change_to_insecure_or_signed_url(self):
        handler = sources.PublicRedirect()
        for url in ("http://example.org/file", "https://example.org/file?token=secret"):
            with self.subTest(url=url), self.assertRaises(sources.SourceError):
                handler.redirect_request(None, None, 302, "Found", {}, url)

    def test_symlink_storage_and_manifest_paths_are_rejected(self):
        self.root.mkdir(parents=True)
        outside = self.base / "outside"
        outside.mkdir()
        (self.root / "sources").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(sources.SourceError, "symbolic link"):
            self.run_helper(file=self.local, format="html")
        self.assertEqual(list(outside.iterdir()), [])

    def test_busy_lock_does_not_remove_another_writers_lock(self):
        self.root.mkdir(parents=True)
        lock = self.root / ".sources.lock"
        lock.mkdir()
        with self.assertRaisesRegex(sources.SourceError, "locked"):
            self.run_helper(lock_timeout=0.05)
        self.assertTrue(lock.exists())

    def test_concurrent_cli_writers_preserve_both_entries(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            outputs = list(pool.map(lambda identifier: self.cli(source_id=identifier),
                                    ("doi:10.1234/first", "doi:10.1234/second")))
        for output in outputs:
            self.assertEqual(output.returncode, 0, output.stderr)
        self.assertEqual(len(self.manifest()["sources"]), 2)
        self.assert_no_partial_files()

    def test_concurrent_fetches_download_same_version_once(self):
        def fetch(_):
            return self.run_helper("fetch", format="html")

        def delayed_open(*args, **kwargs):
            time.sleep(0.1)
            return Response(HTML)

        with mock.patch.object(sources.request, "build_opener") as build:
            build.return_value.open.side_effect = delayed_open
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(fetch, range(2)))
            build.return_value.open.assert_called_once()
        self.assertEqual(sorted(r["status"] for r in results), ["reused", "saved"])

    def test_script_runs_outside_repository_without_dependencies(self):
        copied = self.base / "research_sources.py"
        shutil.copy2(SCRIPT, copied)
        output = subprocess.run([sys.executable, str(copied), *self.argv(file=self.local, format="html")],
                                cwd=self.base, text=True, capture_output=True, check=False)
        self.assertEqual(output.returncode, 0, output.stderr)
        self.assertEqual(json.loads(output.stdout)["status"], "saved")


if __name__ == "__main__":
    unittest.main()
