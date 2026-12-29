"""Exercise static checks with temporary synthetic bundles, never real skills."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import shutil
import tempfile
import unittest

from validate_skills import main, validate


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        (self.root / "skills").mkdir()

    def skill(self, name="example-task", body="# Synthetic instructions\n", fields=""):
        directory = self.root / "skills" / name
        directory.mkdir(exist_ok=True)
        (directory / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: Synthetic validator fixture.\n"
            f"{fields}---\n{body}", encoding="utf-8"
        )
        return directory

    def errors(self, paths=None):
        return "\n".join(issue.message for issue in validate(self.root, paths).issues
                         if issue.level == "ERROR")

    def test_valid_bundle_and_repository_links(self):
        directory = self.skill(body="Read [notes](references/notes.md).\n")
        (directory / "references").mkdir()
        (directory / "references/notes.md").write_text("# Notes\n", encoding="utf-8")
        (self.root / "README.md").write_text(
            "[Entry](skills/example-task/SKILL.md)\n", encoding="utf-8"
        )
        report = validate(self.root)
        self.assertEqual(report.checked, 1)
        self.assertEqual(report.errors, 0)

    def test_scaffold_reports_zero_skills(self):
        directory = self.root / "skills/example-task"
        directory.mkdir()
        (directory / ".gitkeep").touch()
        output = StringIO()
        with redirect_stdout(output):
            status = main(["--root", str(self.root)])
        self.assertEqual(status, 0)
        self.assertIn("0 skills checked; 1 reserved directories", output.getvalue())
        self.assertIn("not usable skills", output.getvalue())
        self.assertIn("Missing SKILL.md", self.errors([directory]))

    def test_nonempty_directory_is_not_reserved(self):
        directory = self.root / "skills/example-task"
        directory.mkdir()
        (directory / "notes.md").write_text("Unfinished material", encoding="utf-8")
        self.assertIn("Missing SKILL.md", self.errors())

    def test_missing_and_invalid_required_fields(self):
        directory = self.skill()
        for fields, expected in [
            ("name: example-task", "description"),
            ("description: Example", "name"),
            ("name: example-task\ndescription: ''", "description"),
            ("name: example-task\ndescription: 12", "description"),
            ("name: Bad_Name\ndescription: Example", "name"),
        ]:
            with self.subTest(fields=fields):
                (directory / "SKILL.md").write_text(
                    f"---\n{fields}\n---\n# Instructions\n", encoding="utf-8"
                )
                self.assertIn(expected, self.errors())

    def test_yaml_errors_and_duplicate_keys(self):
        directory = self.skill()
        for fields in ["name: [", "name: first\nname: second", "!!python/object:builtins.list {}"]:
            with self.subTest(fields=fields):
                (directory / "SKILL.md").write_text(
                    f"---\n{fields}\n---\n# Instructions\n", encoding="utf-8"
                )
                self.assertIn("Invalid YAML", self.errors())

    def test_empty_body_and_missing_delimiters(self):
        directory = self.skill(body="")
        self.assertIn("Instruction body", self.errors())
        for content in ["# No metadata", "---\nname: example-task\n"]:
            (directory / "SKILL.md").write_text(content, encoding="utf-8")
            self.assertGreater(validate(self.root).errors, 0)

    def test_name_mismatch_and_duplicate_names(self):
        self.skill()
        other = self.skill("other-task")
        content = (other / "SKILL.md").read_text(encoding="utf-8")
        (other / "SKILL.md").write_text(
            content.replace("name: other-task", "name: example-task"), encoding="utf-8"
        )
        self.assertIn("does not match", self.errors())
        self.assertIn("Duplicate skill name", self.errors())

    def test_inline_reference_image_and_table_links(self):
        self.skill(body=(
            "[Inline](missing.md)\n\n[Reference][notes]\n\n"
            "[notes]: notes.md\n\n![Image](missing.png)\n\n"
            "| File |\n| --- |\n| [Table](table.md) |\n"
        ))
        report = validate(self.root)
        self.assertEqual(report.errors, 4)
        self.assertTrue(all(issue.line > 4 for issue in report.issues))

    def test_local_links_with_encoding_fragments_and_parentheses(self):
        directory = self.skill(body="[Read](<a file (1).md#heading>)\n")
        (directory / "a file (1).md").write_text("# Heading\n", encoding="utf-8")
        self.assertEqual(self.errors(), "")

    def test_external_links_and_code_are_not_followed(self):
        self.skill(body=(
            "[External](https://example.invalid/missing) [Mail](mailto:a@example.invalid)\n"
            "[Heading](#missing) `[Not a link](missing.md)`\n\n"
            "```markdown\n[Example](missing.md)\n```\n"
        ))
        self.assertEqual(self.errors(), "")

    def test_escape_links_fail_even_when_target_exists(self):
        (self.root / "outside.md").write_text("Outside", encoding="utf-8")
        self.skill(body="[Outside](../../outside.md)\n[Encoded](%2e%2e/%2e%2e/outside.md)\n")
        self.assertEqual(validate(self.root).errors, 2)
        self.assertIn("escapes", self.errors())

    def test_absolute_link_rejected(self):
        self.skill(body=f"[Absolute]({self.root.as_posix()}/outside.md)\n")
        self.assertIn("relative forward-slash", self.errors())

    def test_symlink_cannot_smuggle_external_resource(self):
        directory = self.skill(body="[Notes](notes.md)\n")
        target = self.root / "outside.md"
        target.write_text("Outside", encoding="utf-8")
        try:
            (directory / "notes.md").symlink_to(target)
        except (OSError, NotImplementedError):
            self.skipTest("Symlinks are unavailable on this platform")
        self.assertIn("Resource escapes", self.errors())
        self.assertIn("Local link escapes", self.errors())

    def test_workflow_dependencies_must_be_implemented(self):
        self.skill("ml-workflow", fields="metadata:\n  requires-skills: example-task\n")
        self.assertIn("Missing workflow dependency", self.errors())
        self.skill()
        self.assertEqual(self.errors(), "")

    def test_workflow_requires_declaration_and_rejects_invalid_dependencies(self):
        self.skill("ml-workflow")
        self.assertIn("must declare", self.errors())
        self.skill("ml-workflow", fields="metadata:\n  requires-skills: '../escape ml-workflow'\n")
        self.assertEqual(validate(self.root).errors, 2)

    def test_task_dependency_rejected(self):
        self.skill(fields="metadata:\n  requires-skills: another-task\n")
        self.assertIn("must be independent", self.errors())

    def test_invalid_metadata_is_reported_without_crash(self):
        self.skill(fields="metadata:\n  requires-skills: [example-task]\n")
        self.assertIn("map strings to strings", self.errors())

    def test_long_body_is_warning_only(self):
        self.skill(body="# Instructions\n" + "Detail\n" * 500)
        report = validate(self.root)
        self.assertEqual(report.errors, 0)
        self.assertEqual(len(report.issues), 1)
        self.assertEqual(report.issues[0].level, "WARNING")

    def test_portable_copy_without_repository(self):
        directory = self.skill(body="[Notes](references/notes.md)\n")
        (directory / "references").mkdir()
        (directory / "references/notes.md").write_text("# Notes\n", encoding="utf-8")
        with tempfile.TemporaryDirectory() as independent:
            copied = Path(independent) / directory.name
            shutil.copytree(directory, copied)
            shutil.rmtree(self.root / "skills")
            report = validate(Path(independent), [copied])
            self.assertEqual(report.checked, 1)
            self.assertEqual(report.errors, 0)

    def test_repository_document_links(self):
        (self.root / "README.md").write_text("[Missing](missing.md)\n", encoding="utf-8")
        self.assertIn("Broken local link", self.errors())

    def test_command_returns_nonzero_on_errors(self):
        self.skill(body="[Missing](missing.md)\n")
        with redirect_stdout(StringIO()):
            self.assertEqual(main(["--root", str(self.root)]), 1)


if __name__ == "__main__":
    unittest.main()
