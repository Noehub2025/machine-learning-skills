"""Build a standalone directory with all nine skills and one searchable library."""

import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory

import yaml

from install_paper_methods import install
from validate_skills import UniqueSafeLoader, validate


ROOT = Path(__file__).resolve().parents[1]
SKILLS = (
    "ml-audit-data", "ml-build-conventional-model", "ml-build-deep-learning",
    "ml-design-approach", "ml-design-validation", "ml-frame-problem",
    "ml-prepare-data", "ml-research", "ml-workflow",
)
READERS = ("ml-design-approach", "ml-build-deep-learning")


def check_index(database):
    """All design choices and notes must identify exactly one report section."""
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ValueError("The library failed the SQLite integrity check")
        headings = {path: Counter(h["anchor"] for h in json.loads(data))
                    for path, data in db.execute("SELECT path, headings FROM reports")}
        for key, report, section in db.execute(
            "SELECT e.key, s.report, e.section FROM entries e LEFT JOIN sources s ON e.source=s.path"
        ):
            if report not in headings or headings[report][section] != 1:
                raise ValueError(f"Missing or ambiguous section for {key}")


def check_skills(root):
    skills = root / "skills"
    paths = [skills / name for name in SKILLS]
    for path in paths:
        if path.is_symlink() or any(p.is_symlink() for p in path.rglob("*")):
            raise ValueError(f"Skill contains a symbolic link: {path}")
    report = validate(root, paths)
    if report.issues:
        raise ValueError("\n".join(f"{i.path}:{i.line}: {i.message}" for i in report.issues))
    entry = (skills / "ml-workflow/SKILL.md").read_text(encoding="utf-8")
    meta = yaml.load(entry.split("---", 2)[1], Loader=UniqueSafeLoader)
    declared = meta["metadata"]["requires-skills"].split()
    if sorted(declared) != sorted(set(SKILLS) - {"ml-workflow"}):
        raise ValueError("The workflow must declare the other eight skills exactly once")
    for name in READERS:
        if not (skills / name / "scripts/query_literature.py").is_file():
            raise ValueError(f"Missing library reader in {name}")


def prepare(root, destination):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Choose a new destination: {destination}")
    output = destination.resolve()
    library = root / "research/paper-methods"
    if any(output.is_relative_to(path.resolve()) for path in (root / "skills", library)):
        raise ValueError("Choose a destination outside the skills and the paper library")
    check_skills(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / "bundle"
        skills = bundle / "skills"
        for name in SKILLS:
            shutil.copytree(root / "skills" / name, skills / name,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"))
        shutil.copyfile(root / "LICENSE", bundle / "LICENSE")
        shutil.copyfile(root / "docs/quickstart.md", bundle / "README.md")
        target = skills / "paper-methods"
        counts = install(library, target)
        if counts["warnings"] or counts["reports"] != len(list((library / "design-records").glob("*.yaml"))):
            raise ValueError("Some library records were skipped or share a report")
        check_index(target / "paper-methods.sqlite3")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Destination already exists: {output}")
        bundle.rename(output)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", required=True, type=Path, help="new local directory")
    args = parser.parse_args()
    try:
        counts = prepare(ROOT, args.destination)
    except (OSError, ValueError, sqlite3.Error, yaml.YAMLError) as error:
        parser.exit(1, f"Build failed: {error}\n")
    print(f"Prepared {len(SKILLS)} skills in {args.destination} with {counts['reports']} reports, "
          f"{counts['choices']} choices and {counts['report_notes']} notes.")


if __name__ == "__main__":
    main()
