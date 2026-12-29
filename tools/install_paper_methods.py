"""Install or refresh the paper-methods library from its per-report YAML files."""

import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
from tempfile import TemporaryDirectory
from urllib.parse import quote

import yaml
from markdown_it import MarkdownIt

from validate_skills import UniqueSafeLoader


LIBRARY = Path(__file__).resolve().parents[1] / "research" / "paper-methods"
READER = LIBRARY / "query_literature.py"
COLLECTIONS = ("choices", "report_notes")
MARKDOWN = MarkdownIt("commonmark")


def heading_ranges(body):
    """Use Markdown block locations; a section includes its subheadings."""
    tokens = MARKDOWN.parse(body)
    headings = []
    parents = []
    line_count = len(body.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n").split("\n"))
    for i, token in enumerate(tokens):
        if token.type != "heading_open":
            continue
        level = int(token.tag[1:])
        start = token.map[0] + 1
        title = tokens[i + 1].content
        anchor = re.sub(r"[^\w\s-]", "", title.lower()).replace(" ", "-")
        while parents and parents[-1]["level"] >= level:
            parents.pop()["end"] = start - 1
        item = dict(title=title, anchor=anchor, level=level, start=start, end=line_count)
        headings.append(item)
        parents.append(item)
    return headings


def field_text(value):
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        return "\n".join(field_text(item) for item in value)
    return "" if value is None else str(value)


def read_record_file(root, path):
    data = path.read_bytes()
    record = yaml.load(data, Loader=UniqueSafeLoader)
    if not isinstance(record, dict) or not isinstance(record.get("report"), str):
        raise ValueError("expected a report reference")
    for name in COLLECTIONS:
        if not isinstance(record.get(name, []), list):
            raise ValueError(f"expected a list in {name}")
    ref = Path(record["report"])
    report = (path.parent / ref).resolve()
    if ref.is_absolute() or not report.is_relative_to(root) or report.suffix != ".md":
        raise ValueError(f"expected a relative Markdown report inside the library: {ref}")
    return record, sha256(data).hexdigest(), report


def valid_entries(record, source, warnings):
    for name in COLLECTIONS:
        entries = record.get(name, [])
        ids = Counter(e["id"] for e in entries if isinstance(e, dict) and isinstance(e.get("id"), str))
        for identifier, count in ids.items():
            if count > 1:
                warnings.append(f"{source} {name}: duplicate ID {identifier!r}; skipped all {count} copies")
        for i, entry in enumerate(entries, 1):
            if not isinstance(entry, dict) or not all(
                isinstance(entry.get(k), str) and entry[k].strip()
                for k in ("id", "problem", "purpose", "section")
            ):
                warnings.append(f"{source} {name} item {i}: missing identity or passage fields; skipped")
                continue
            if ids[entry["id"]] == 1:
                key = f"{source}#{name}/{quote(entry['id'], safe='')}"
                yield name, key, entry


def build(db, root):
    db.executescript("""
        CREATE TABLE reports(path TEXT PRIMARY KEY, sha256 TEXT, body TEXT, headings TEXT);
        CREATE TABLE sources(path TEXT PRIMARY KEY, report TEXT, sha256 TEXT);
        CREATE TABLE entries(
            id INTEGER PRIMARY KEY, key TEXT UNIQUE, source TEXT, collection TEXT,
            problem TEXT, purpose TEXT, section TEXT, original TEXT
        );
        PRAGMA user_version = 1;
    """)
    fields = set()
    reports = set()
    warnings = []
    files = sorted((root / "design-records").glob("*.yaml"))
    for path in files:
        source = path.relative_to(root).as_posix()
        try:
            record, record_hash, report_path = read_record_file(root, path)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            warnings.append(f"{source}: {exc}; skipped this record file")
            continue
        entries = list(valid_entries(record, source, warnings))
        if not entries:
            continue
        report = report_path.relative_to(root).as_posix()
        if report not in reports:
            try:
                data = report_path.read_bytes()
                body = data.decode("utf-8")
            except (OSError, UnicodeError) as exc:
                counts = ", ".join(f"{len(record.get(c, []))} {c}" for c in COLLECTIONS)
                warnings.append(f"{source}: cannot read {report_path}: {exc}; skipped {counts}")
                continue
            db.execute("INSERT INTO reports VALUES (?, ?, ?, ?)",
                       (report, sha256(data).hexdigest(), body, json.dumps(heading_ranges(body))))
            reports.add(report)
        db.execute("INSERT INTO sources VALUES (?, ?, ?)", (source, report, record_hash))
        for name, key, entry in entries:
            db.execute("INSERT INTO entries(key,source,collection,problem,purpose,section,original) "
                       "VALUES (?,?,?,?,?,?,?)", (key, source, name, entry["problem"],
                       entry["purpose"], entry["section"], json.dumps(entry, ensure_ascii=False)))
            fields.update(entry)
    for warning in warnings:
        print(f"Warning: {warning}", file=sys.stderr)
    if not fields:
        raise ValueError(f"No valid entries in {root / 'design-records'}; check the source library")

    counts = index_fields(db, sorted(fields))
    return dict(reports=len(reports), **counts, warnings=len(warnings))


def index_fields(db, fields):
    # Generated column names allow future YAML fields to include SQL punctuation.
    fields_by_column = {f"field_{i}": field for i, field in enumerate(fields)}
    columns = ",".join([*fields_by_column, "report_path", "entry_type"])
    db.execute("CREATE TABLE search_fields(fts_column TEXT PRIMARY KEY, record_field TEXT)")
    db.executemany("INSERT INTO search_fields VALUES (?,?)", fields_by_column.items())
    parameters = ",".join("?" for _ in range(len(fields) + 3))
    counts = {}
    for name in COLLECTIONS:
        db.execute(f"CREATE VIRTUAL TABLE {name} USING fts5({columns}, tokenize='unicode61')")
        rows = db.execute("SELECT e.id,e.original,s.report FROM entries e JOIN sources s "
                          "ON e.source=s.path WHERE collection=?", (name,))
        for rowid, original, report in rows:
            entry = json.loads(original)
            values = [field_text(entry.get(field)) for field in fields]
            db.execute(f"INSERT INTO {name}(rowid,{columns}) VALUES ({parameters})",
                       [rowid, *values, report, name])
        db.execute(f"INSERT INTO {name}({name}) VALUES ('integrity-check')")
        counts[name] = db.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
    return counts


def install(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as temp:
        staging = Path(temp)
        database = staging / "paper-methods.sqlite3"
        with closing(sqlite3.connect(database)) as db, db:
            counts = build(db, source.resolve())
        shutil.copyfile(READER, staging / READER.name)
        os.replace(staging / READER.name, destination / READER.name)
        os.replace(database, destination / database.name)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=LIBRARY, help="maintained paper-methods directory")
    parser.add_argument("--destination", type=Path, required=True, help="installed paper-methods directory")
    args = parser.parse_args()
    try:
        result = install(args.source, args.destination)
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.exit(1, f"Installation failed: {exc}\n")
    print(json.dumps(dict(destination=str(args.destination.resolve()), **result)))


if __name__ == "__main__":
    main()
