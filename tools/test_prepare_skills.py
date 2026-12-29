"""Test complete builds and interrupted builds with synthetic input only."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from prepare_skills import READERS, SKILLS, prepare


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.target = self.root / "new bundle"
        (self.root / "LICENSE").write_text("Synthetic license")
        (self.root / "docs").mkdir()
        (self.root / "docs/quickstart.md").write_text("Synthetic guide")
        library = self.root / "research/paper-methods"
        (library / "design-records").mkdir(parents=True)
        (library / "paper.md").write_text("# Example\n## Section\nBody\n")
        (library / "design-records/example.yaml").write_text(
            "report: ../paper.md\nchoices:\n"
            "  - {id: key, problem: Goal, purpose: Purpose, section: section}\n"
        )
        self.entry = self.root / "skills/ml-workflow/SKILL.md"
        for name in SKILLS:
            directory = self.root / "skills" / name
            directory.mkdir(parents=True)
            extra = ""
            if name == "ml-workflow":
                others = " ".join(n for n in SKILLS if n != name)
                extra = f"metadata:\n  requires-skills: {others}\n"
            (directory / "SKILL.md").write_text(
                f"---\nname: {name}\ndescription: Example\n{extra}---\nExample body\n"
            )
            if name in READERS:
                (directory / "scripts").mkdir()
                (directory / "scripts/query_literature.py").write_text("# Synthetic reader")

    def test_all_skills_and_exactly_one_library(self):
        counts = prepare(self.root, self.target)
        self.assertEqual(counts["choices"], 1)
        self.assertEqual(len(list(self.target.rglob("SKILL.md"))), len(SKILLS))
        self.assertEqual(len(list(self.target.rglob("*.sqlite3"))), 1)
        self.assertEqual((self.target / "README.md").read_text(), "Synthetic guide")
        with self.assertRaises(FileExistsError):
            prepare(self.root, self.target)

    def test_refuse_missing_workflow_declaration_and_missing_section(self):
        original = self.entry.read_text()
        self.entry.write_text(original.replace("ml-audit-data ", ""))
        with self.assertRaisesRegex(ValueError, "eight skills"):
            prepare(self.root, self.target)
        self.entry.write_text(original)
        (self.root / "research/paper-methods/paper.md").write_text("# Different heading")
        with self.assertRaisesRegex(ValueError, "Missing or ambiguous"):
            prepare(self.root, self.target)
        self.assertFalse(self.target.exists())

    def test_reject_recursive_destination(self):
        with self.assertRaises(ValueError):
            prepare(self.root, self.root / "skills/ml-research/release")
