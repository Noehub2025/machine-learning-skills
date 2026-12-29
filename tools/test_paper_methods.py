"""Check full rebuilds and the installed library's read-only query interface."""

from contextlib import redirect_stderr
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import yaml

from install_paper_methods import install


class LibraryTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source"
        self.records = self.source / "design-records"
        self.records.mkdir(parents=True)
        self.destination = self.root / "installed"
        self.body = "# Title\n\n## First\nOriginal line.\n### Child\nMore.\n## Second\nOther.\n"
        self.report = self.source / "paper.md"
        self.report.write_text(self.body, encoding="utf-8")
        self.entry = dict(id="one", problem="Goal", purpose="Outcome", section="first",
                          operation="Learn an embedding.", condition="4C",
                          new_field={"aliases": ["novel signal"]})
        self.record = dict(report="../paper.md", choices=[self.entry],
                           report_notes=[dict(self.entry, operation="A conjecture")])
        self.save()

    def save(self):
        (self.records / "paper.yaml").write_text(yaml.safe_dump(self.record), encoding="utf-8")

    def query(self, *args, check=True):
        command = [sys.executable, "-I", self.destination / "query_literature.py", *args]
        result = subprocess.run(command, cwd=self.root, capture_output=True, text=True, check=check)
        return json.loads(result.stdout) if check else result

    def test_search_get_and_read_outside_source(self):
        counts = install(self.source, self.destination)
        self.assertEqual(counts, dict(reports=1, choices=1, report_notes=1, warnings=0))
        shutil.rmtree(self.source)
        key = self.query("search", "novel-signal")[0]["key"]
        self.assertEqual(self.query("search", "4C")[0]["key"], key)
        self.assertEqual(self.query("search", "conjecture"), [])
        self.assertNotEqual(self.query("search", "conjecture", "--collection", "report_notes")[0]["key"], key)
        self.assertEqual(self.query("search", "--phrase", "goal outcome"), [])
        self.assertEqual(self.query("get", key)["entry"], self.entry)
        first = self.query("read", key, "--lines", "2")
        self.assertEqual(first["text"], "## First\nOriginal line.")
        self.assertEqual(first["report_sha256"], sha256(self.body.encode()).hexdigest())
        rest = self.query("read", key, "--start-line", str(first["next_line"]))
        self.assertEqual(rest["text"], "### Child\nMore.")
        self.assertIsNone(rest["next_line"])
        self.assertNotEqual(self.query("read", key, "--start-line", "7", check=False).returncode, 0)

    def test_update_skips_missing_report_then_reinstall_restores_it(self):
        path = self.records / "other.yaml"
        path.write_text(yaml.safe_dump(dict(self.record, report="../other.md")), encoding="utf-8")
        other = self.source / "other.md"
        other.write_text(self.body, encoding="utf-8")
        install(self.source, self.destination)
        self.assertEqual(len(self.query("search", "embedding")), 2)
        other.unlink()
        self.report.write_text(self.body.replace("Original", "Updated"), encoding="utf-8")
        self.entry["operation"] = "replacement"
        self.save()
        diagnostic = StringIO()
        with redirect_stderr(diagnostic):
            counts = install(self.source, self.destination)
        for text in ("design-records/other.yaml", "other.md", "1 choices", "1 report_notes"):
            self.assertIn(text, diagnostic.getvalue())
        self.assertEqual(counts["warnings"], 1)
        self.assertEqual(self.query("search", "embedding"), [])
        key = self.query("search", "replacement")[0]["key"]
        self.assertIn("Updated line.", self.query("read", key)["text"])
        other.write_text(self.body, encoding="utf-8")
        self.assertEqual(install(self.source, self.destination)["reports"], 2)
        self.assertEqual(len(self.query("search", "embedding")), 1)
        path.unlink()
        install(self.source, self.destination)
        self.assertEqual(self.query("search", "embedding"), [])

    def test_explicit_resolution_and_failed_rebuild(self):
        self.report.write_text("~~~\n## First\n~~~\n## First\na\n## First\nb\n", encoding="utf-8")
        self.record["report_notes"][0]["section"] = "absent"
        self.save()
        install(self.source, self.destination)
        key = self.query("search", "embedding")[0]["key"]
        ambiguous = self.query("read", key)
        self.assertEqual(ambiguous["status"], "ambiguous-section")
        self.assertEqual([h["start"] for h in ambiguous["candidates"]], [4, 6])
        self.assertEqual(self.query("read", key, "--heading-line", "6")["text"], "## First\nb")
        note = self.query("search", "conjecture", "--collection", "report_notes")[0]["key"]
        self.assertEqual(self.query("read", note)["status"], "section-not-found")
        self.record["choices"].append(self.entry)
        self.save()
        diagnostic = StringIO()
        with redirect_stderr(diagnostic):
            install(self.source, self.destination)
        self.assertIn("duplicate ID", diagnostic.getvalue())
        self.assertEqual(self.query("search", "embedding"), [])
        self.report.unlink()
        with redirect_stderr(StringIO()), self.assertRaisesRegex(ValueError, "No valid entries"):
            install(self.source, self.destination)
        self.assertEqual(self.query("get", note)["entry"], self.record["report_notes"][0])
        self.assertNotEqual(self.query("search", "?!", check=False).returncode, 0)

    def test_missing_index_is_an_access_error(self):
        install(self.source, self.destination)
        missing = self.root / "missing.db"
        result = self.query("--index", str(missing), "search", "any", check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(missing.exists())
