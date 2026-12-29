"""Search the installed paper-methods index and read its version of a source passage."""

import argparse
from contextlib import closing
from difflib import get_close_matches
import json
from pathlib import Path
import re
import sqlite3


COLLECTIONS = ("choices", "report_notes")
DEFAULT_INDEX = Path(__file__).resolve().with_name("paper-methods.sqlite3")


def open_index(path):
    db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        if db.execute("PRAGMA user_version").fetchone()[0] != 1:
            raise ValueError("Unsupported index version. Reinstall paper-methods with its reader.")
        db.row_factory = sqlite3.Row
        return db
    except (sqlite3.Error, ValueError):
        db.close()
        raise


def search(db, query, collection="choices", limit=10, phrase=False):
    if collection not in COLLECTIONS or limit < 1:
        raise ValueError("Select a valid collection and a positive result limit.")
    words = re.findall(r"[^\W_]+", query.lower())
    if not words:
        raise ValueError("Supply at least one searchable word or number.")
    if phrase:
        expression = '"' + " ".join(words) + '"'
    else:
        expression = " OR ".join(f'"{word}"' for word in dict.fromkeys(words))
    rows = db.execute(f"""
        SELECT e.key, e.problem, e.purpose, s.report, e.section, bm25({collection}) AS score
        FROM {collection} JOIN entries e ON e.id={collection}.rowid
        JOIN sources s ON s.path=e.source
        WHERE {collection} MATCH ? ORDER BY score, e.key LIMIT ?
    """, (expression, limit))
    return [dict(row) for row in rows]


def get_entry(db, key):
    row = db.execute("""
        SELECT e.original,e.collection,e.source,s.sha256 AS record_sha256,
               s.report,r.sha256 AS report_sha256
        FROM entries e JOIN sources s ON s.path=e.source JOIN reports r ON r.path=s.report
        WHERE e.key=?
    """, (key,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown entry: {key}")
    result = dict(row)
    result["entry"] = json.loads(result.pop("original"))
    return dict(key=key, **result)


def read_passage(db, key, start_line=None, lines=40, heading_line=None):
    if not 1 <= lines <= 100:
        raise ValueError("Choose a passage length of 1 to 100 lines.")
    row = db.execute("""
        SELECT e.section,r.path,r.sha256,r.headings,r.body
        FROM entries e JOIN sources s ON s.path=e.source JOIN reports r ON r.path=s.report
        WHERE e.key=?
    """, (key,)).fetchone()
    if row is None:
        raise ValueError(f"Unknown entry: {key}")
    headings = json.loads(row["headings"])
    section = row["section"]
    matches = [h for h in headings if h["anchor"] == section]
    result = dict(key=key, report=row["path"], report_sha256=row["sha256"], section=section)
    if not matches:
        closest = get_close_matches(section, [h["anchor"] for h in headings], n=5, cutoff=0)
        return dict(result, status="section-not-found",
                    candidates=[h for h in headings if h["anchor"] in closest][:5])
    if heading_line is not None:
        matches = [h for h in matches if h["start"] == heading_line]
        if not matches:
            raise ValueError("The selected heading line does not match the indexed section.")
    if len(matches) > 1:
        return dict(result, status="ambiguous-section", candidates=matches)
    heading = matches[0]
    start = heading["start"] if start_line is None else start_line
    if not heading["start"] <= start <= heading["end"]:
        raise ValueError(f"Select a start line between {heading['start']} and {heading['end']}.")
    end = min(heading["end"], start + lines - 1)
    body = row["body"].replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return dict(result, status="ok", heading=heading["title"], section_start=heading["start"],
                section_end=heading["end"], start_line=start, end_line=end,
                next_line=end + 1 if end < heading["end"] else None,
                text="\n".join(body[start - 1:end]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX,
                        help="installed SQLite file (defaults to the copy beside this reader)")
    actions = parser.add_subparsers(dest="action", required=True)
    lookup = actions.add_parser("search", help="rank individual entries")
    lookup.add_argument("query", help="English search terms")
    lookup.add_argument("--collection", choices=COLLECTIONS, default="choices")
    lookup.add_argument("--limit", type=int, default=10)
    lookup.add_argument("--phrase", action="store_true", help="require consecutive terms in one field")
    get = actions.add_parser("get", help="return a complete design entry")
    get.add_argument("key", help="entry key returned by search")
    read = actions.add_parser("read", help="read the cited report section")
    read.add_argument("key")
    read.add_argument("--lines", type=int, default=40)
    read.add_argument("--start-line", type=int, help="absolute report line, e.g. the previous next_line")
    read.add_argument("--heading-line", type=int, help="select a heading from ambiguous candidates")
    args = parser.parse_args()
    try:
        with closing(open_index(args.index)) as db:
            if args.action == "search":
                result = search(db, args.query, args.collection, args.limit, args.phrase)
            elif args.action == "get":
                result = get_entry(db, args.key)
            else:
                result = read_passage(db, args.key, args.start_line, args.lines, args.heading_line)
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.exit(1, f"Query failed ({args.index}): {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
