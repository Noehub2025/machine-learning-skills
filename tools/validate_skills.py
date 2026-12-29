#!/usr/bin/env python3
"""Check skill structure and local resource links without executing skill code."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit

try:
    import yaml
    from markdown_it import MarkdownIt
except ImportError:
    raise SystemExit("Missing maintenance dependencies. Follow the setup instructions in README.md.")


NAME = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*\Z")
WORKFLOW = "ml-workflow"
PARSER = MarkdownIt("commonmark").enable("table")


class UniqueSafeLoader(yaml.SafeLoader):
    """Reject duplicate YAML keys instead of silently retaining the last value."""

    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    None, None, f"duplicate key: {key!r}", key_node.start_mark
                )
            seen.add(key)
        return mapping


@dataclass
class Issue:
    path: Path
    line: int
    message: str
    level: str = "ERROR"


@dataclass
class Report:
    issues: list[Issue] = field(default_factory=list)
    checked: int = 0
    reserved: int = 0

    @property
    def errors(self) -> int:
        return sum(issue.level == "ERROR" for issue in self.issues)

    def add(self, path: Path, message: str, line: int = 1, level: str = "ERROR"):
        self.issues.append(Issue(path, line, message, level))


def read_text(path: Path, report: Report) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        report.add(path, f"Cannot read UTF-8 text: {error}")
        return None


def valid_name(name: object) -> bool:
    return isinstance(name, str) and len(name) <= 64 and bool(NAME.fullmatch(name))


def check_target(path: Path, target: str, boundary: Path, line: int, report: Report):
    if re.match(r"^[A-Za-z]:[\\/]", target):
        report.add(path, f"Absolute filesystem link is not portable: {target}", line)
        return
    try:
        url = urlsplit(target)
        if url.scheme == "file":
            report.add(path, f"Filesystem URI is not portable: {target}", line)
            return
        if url.scheme or url.netloc or not url.path:
            return
        relative = unquote(url.path)
        if Path(relative).is_absolute() or "\\" in relative:
            report.add(path, f"Use a relative forward-slash path: {target}", line)
            return
        destination = (path.parent / relative).resolve()
        if not destination.is_relative_to(boundary):
            report.add(path, f"Local link escapes its bundle: {target}", line)
        elif not destination.exists():
            report.add(path, f"Broken local link: {target}", line)
    except (OSError, ValueError, RuntimeError) as error:
        report.add(path, f"Invalid link {target!r}: {error}", line)


def check_links(path: Path, content: str, boundary: Path, report: Report, offset=0):
    def visit(tokens, line):
        for token in tokens:
            token_line = offset + token.map[0] + 1 if token.map else line
            attribute = {"link_open": "href", "image": "src"}.get(token.type)
            if attribute:
                target = token.attrGet(attribute)
                if target:
                    check_target(path, target, boundary, token_line, report)
            if token.children:
                visit(token.children, token_line)

    visit(PARSER.parse(content), offset + 1)


def parse_entry(path: Path, content: str, report: Report):
    lines = content.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        report.add(path, "SKILL.md must start with YAML frontmatter delimited by ---.")
        return None
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if end is None:
        report.add(path, "Missing closing frontmatter delimiter.")
        return None
    try:
        metadata = yaml.load("".join(lines[1:end]), Loader=UniqueSafeLoader)
    except yaml.YAMLError as error:
        mark = getattr(error, "problem_mark", None)
        report.add(path, f"Invalid YAML: {error}", mark.line + 2 if mark else 1)
        return None
    if not isinstance(metadata, dict):
        report.add(path, "Frontmatter must be a mapping.")
        return None
    return metadata, "".join(lines[end + 1:]), end + 1


def check_metadata(path: Path, meta: dict, names: dict, report: Report):
    name = meta.get("name")
    if not valid_name(name):
        report.add(path, "name must use 1-64 lowercase letters, digits, and single hyphens.")
    if isinstance(name, str):
        if name != path.parent.name:
            report.add(path, f"name {name!r} does not match directory {path.parent.name!r}.")
        if name in names:
            report.add(path, f"Duplicate skill name {name!r}; also declared in {names[name]}.")
        names[name] = path
    description = meta.get("description")
    if not isinstance(description, str) or not description.strip() or len(description) > 1024:
        report.add(path, "description must be a nonempty string of at most 1024 characters.")
    metadata = meta.get("metadata", {})
    if not isinstance(metadata, dict) or any(
        not isinstance(key, str) or not isinstance(value, str)
        for key, value in metadata.items()
    ):
        report.add(path, "metadata must map strings to strings.")
        return
    dependencies = metadata.get("requires-skills", "").split()
    if path.parent.name == WORKFLOW:
        if not dependencies:
            report.add(path, "Workflow must declare metadata.requires-skills.")
        for dependency in dependencies:
            if not valid_name(dependency) or dependency == WORKFLOW:
                report.add(path, f"Invalid workflow dependency: {dependency!r}.")
                continue
            sibling = path.parent.parent / dependency / "SKILL.md"
            if not sibling.is_file():
                report.add(path, f"Missing workflow dependency: {dependency}.")
    elif dependencies:
        report.add(path, "Task skills must be independent; requires-skills is workflow-only.")


def check_skill(directory: Path, names: dict, report: Report, allow_reserved: bool):
    if not directory.is_dir():
        report.add(directory, "Expected a skill directory.")
        return
    entry = directory / "SKILL.md"
    if not entry.is_file():
        children = list(directory.iterdir())
        reserved = all(item.name == ".gitkeep" and item.is_file() and not item.is_symlink()
                       and item.stat().st_size == 0 for item in children)
        if allow_reserved and reserved:
            report.reserved += 1
        else:
            report.add(entry, "Missing SKILL.md; this directory is not an implemented skill.")
        return
    report.checked += 1
    boundary = directory.resolve()
    safe_files = []
    for resource in sorted(directory.rglob("*")):
        try:
            if not resource.resolve().is_relative_to(boundary):
                report.add(resource, "Resource escapes its skill bundle.")
            elif resource.is_symlink() and not resource.exists():
                report.add(resource, "Broken resource symlink.")
            elif resource.is_file() and resource.suffix.lower() == ".md":
                safe_files.append(resource)
        except (OSError, ValueError, RuntimeError) as error:
            report.add(resource, f"Cannot resolve resource: {error}")
    if entry not in safe_files:
        return
    for path in safe_files:
        content = read_text(path, report)
        if content is None:
            continue
        offset = 0
        if path == entry:
            parsed = parse_entry(path, content, report)
            if parsed is None:
                continue
            metadata, content, offset = parsed
            check_metadata(path, metadata, names, report)
            if not content.strip():
                report.add(path, "Instruction body must not be empty.", offset + 1)
            if len(content.splitlines()) > 500:
                report.add(path, "Instruction body exceeds the recommended 500 lines.",
                           offset + 1, "WARNING")
        check_links(path, content, boundary, report, offset)


def validate(root: Path, paths: list[Path] | None = None) -> Report:
    report = Report()
    names: dict[str, Path] = {}
    root = root.resolve()
    if paths is None:
        skills = root / "skills"
        if not skills.is_dir():
            report.add(skills, "Missing skills directory.")
            return report
        paths_to_check = sorted(item for item in skills.iterdir() if not item.name.startswith("."))
        for path in sorted(root.glob("*.md")):
            if not path.resolve().is_relative_to(root):
                report.add(path, "Document escapes repository.")
                continue
            content = read_text(path, report)
            if content is not None:
                check_links(path, content, root, report)
    else:
        paths_to_check = list(dict.fromkeys(path.absolute() for path in paths))
    for directory in paths_to_check:
        if paths is None and not directory.resolve().is_relative_to(root / "skills"):
            report.add(directory, "Skill directory escapes repository skills directory.")
            continue
        check_skill(directory, names, report, allow_reserved=paths is None)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path, help="Explicit skill directories to check")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Repository root for the default repository-wide check")
    args = parser.parse_args(argv)
    report = validate(args.root, args.paths or None)
    for issue in report.issues:
        print(f"{issue.path}:{issue.line}: {issue.level}: {issue.message}")
    warnings = sum(issue.level == "WARNING" for issue in report.issues)
    print(f"{report.checked} skills checked; {report.reserved} reserved directories; "
          f"{report.errors} errors; {warnings} warnings.")
    if report.checked == 0:
        print("No implemented skills were checked. Reserved directories are not usable skills.")
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
