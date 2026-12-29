# Retain and Reuse Selected Source Files

Use this reference when research needs a local original, an existing copy needs registration or repair, or source identifiers and versions need a reusable record. A source link in a topic note is sufficient for ordinary web reading. Register metadata separately only when later work needs to connect identifiers or versions, or retain a specific source location before a file can be obtained. Return a usable file to source reading, or the registered identity to [note saving](../SKILL.md#save-the-useful-finding-and-return-to-the-task).

## Locate the helper

Use [research_sources.py](../scripts/research_sources.py) with Python 3.11 or later; it needs no additional packages. It retains Portable Document Format (PDF) and Hypertext Markup Language (HTML) files. The commands below run from the directory containing `scripts/`. Set `research_root` to the absolute research location selected from the consuming project's instructions or existing convention. This example assumes `nh-ml/research/`; the helper must receive that directory, not the shared `nh-ml/` parent. From another working directory, use the helper's absolute path too.

```bash
research_root=/absolute/path/to/project/nh-ml/research
python3 scripts/research_sources.py --help
```

## Read a source record

`sources.json` is generated and updated by `register` and `fetch`. Use the records to find sources and saved versions; do not build the manifest by copying this example. `schema_version` identifies the manifest format. Each key in `sources` is a helper-generated source key. Its entry holds the title, verified identifiers, and a separate record for each version.

This synthetic example shows one source with two versions. `v1` has metadata only. `v2` has a saved HTML file. The URL and content are test fixtures, and the timestamp is illustrative:

```json
{
  "schema_version": 1,
  "sources": {
    "f78dccfd4e1ab81de9473baa8c9e2d680669fc4142d111e335a6c6e21a461e17": {
      "identifiers": [
        "url:https://example.org/guide"
      ],
      "title": "Example Technical Guide",
      "versions": {
        "v1": {
          "source_url": "https://example.org/guide",
          "status": "metadata"
        },
        "v2": {
          "acquired_at": "2026-10-24T08:00:00+00:00",
          "bytes": 82,
          "format": "html",
          "path": "sources/f78dccfd4e1ab81de9473baa8c9e2d680669fc4142d111e335a6c6e21a461e17/v2/original.html",
          "sha256": "2d7775452c1b8e726dd1be09a08e4a852aeaea6d6ab09e579a0dc132fef07689",
          "source_url": "https://example.org/guide",
          "status": "available"
        }
      }
    }
  }
}
```

`status: "metadata"` records the source location without a local original. `status: "available"` records a retained file: `path` is relative to the research directory, `format` identifies its file format, `bytes` and `sha256` support integrity checks, and `acquired_at` records acquisition time. The acquisition time does not mean the content was read. Run `lookup` to check that a recorded file is still present and intact before using it. The command can report `missing_file` or `corrupt_file` even when the stored status is `available`.

## Find the saved source and choose its version

Identify the source from the selected record, original page, or existing research note. Supported identifiers use `doi:`, `arxiv:`, `openalex:W...`, `s2:`, or `url:https://...`. Digital Object Identifiers (DOIs) are stored in lowercase; arXiv identifiers are stored without the version suffix. The helper normalizes DOI and arXiv links. Confirm aliases from source metadata rather than matching only titles.

If `sources.json` exists, find the matching entry inside its `sources` object. Each entry has an `identifiers` list and a `versions` object. Match any verified identifier, then inspect that entry's saved version keys and `source_url` values. Use the version required by the question or supporting the finding being revisited. If no particular revision is required, reuse a saved version that supplies the needed material. Check the original site for an update only when the answer depends on current content or a different release.

Pass an identifier from the matched entry and its version key to `lookup` below. Supply a newly confirmed identifier through `--alias` when registering or fetching, so later searches can reach the same source. The current helper requires an explicit version; it does not list saved versions or discover the latest online revision. Reading the matching manifest entry supplies the version before the call.

If no suitable saved version exists, establish the needed revision at the original source. For arXiv, use the explicit version in both `--version` and its URLs. For a new copy of an unversioned web page, use its acquisition date as the version key. Do not substitute today's date when looking up an existing snapshot. A metadata-only record can use the date the source was checked, but it preserves no page content; save a later acquisition under its actual acquisition date. Keep previous snapshots when adding changed content. The commands below use a specific paper version; replace its details with those selected for the current question.

## Look up a saved copy before acquiring one

```bash
python3 scripts/research_sources.py lookup \
  --research-root "$research_root" \
  --source-id arxiv:1706.03762 --version v7
```

`lookup` checks the selected local record and any saved file's size, format markers, and content hash calculated with the 256-bit Secure Hash Algorithm (SHA-256). It makes no network request and does not create a missing research directory. Read the returned status:

| Status | Action |
| --- | --- |
| `available` | Read the returned `file`; reuse this version without downloading it. |
| `missing` or `metadata` | No registered copy is available. Register an existing file, or fetch one if the research needs it. `metadata` means the source is registered without a file. |
| `missing_file` or `corrupt_file` | Recover the recorded version through `register` or `fetch`. A replacement must match its recorded hash. If the source has changed, retain it under a new version and inspect whether the relevant finding changes. |

## Register an existing copy or fetch a public original

If another tool already obtained the document, register that file. The helper copies it into the research directory and leaves the input file unchanged. Set `source_file` to the existing file's absolute path:

```bash
source_file=/absolute/path/to/attention-v7.pdf
python3 scripts/research_sources.py register \
  --research-root "$research_root" \
  --source-id arxiv:1706.03762 --version v7 \
  --title 'Attention Is All You Need' \
  --url https://arxiv.org/abs/1706.03762v7 \
  --file "$source_file" --format pdf
```

When only the source identity and version record are needed, use the same `register` command without `--file` and `--format`. For a new version, it returns `metadata` with no file path. If the version already has an intact copy, it returns `reused` and that path. Use the result to link the source from the note; metadata registration does not require a subsequent download.

When no suitable copy exists and full text is needed, fetch the public original:

```bash
python3 scripts/research_sources.py fetch \
  --research-root "$research_root" \
  --source-id arxiv:1706.03762 --version v7 \
  --title 'Attention Is All You Need' \
  --url https://arxiv.org/abs/1706.03762v7 \
  --download-url https://arxiv.org/pdf/1706.03762v7 --format pdf
```

Set `--url` to the original source page and `--download-url` to its document link. The latter must return the document, not a search response or metadata record. Use `--format html` for a saved web page. Omit `--download-url` when `--url` already returns the document. `fetch` checks for an intact copy before requesting the URL. It supports public documents over Hypertext Transfer Protocol Secure (HTTPS), without login credentials, signed access links, or metered application programming interface (API) access. For restricted content, use existing authorized access and register the obtained file. Read [access setup](source-access.md#configure-access-only-when-needed) only if that access needs configuration, or [access recovery](source-access.md#recover-from-failed-requests) if its request fails.

The first successful registration creates `sources.json`. File acquisition also creates `sources/<source-key>/<version>/original.pdf` or `original.html`. Use the returned path rather than constructing the source key. The helper maintains aliases, versions, public locations, acquisition dates, hashes, and file availability. It does not create or edit topic notes, the project index, or extracted text.

Successful file import or acquisition returns `saved` or `reused` with a `file` path. Open that path and check the needed content: format and hash checks do not establish that every page is readable or that a saved HTML page contains the intended material. Return to the research question and record the finding after reading.

## Reuse extracted text

Save extracted text when it helps repeated reading or searching within an original. Use an available extraction tool and keep its output as `extracted.md` beside that version's original. At the start, record the relative link to the original, its `sha256` value from `sources.json`, the extraction tool and version, and any selected pages or settings affecting the output. The helper does not perform extraction or maintain these details.

Reuse this text when its original hash matches the intact saved file and its coverage includes the needed content. If the original changes, use an extraction from that version. If the extraction omits or misrepresents a needed equation, table, or figure, inspect the original pages or extract the relevant part again. Preserve page or section references so the finding can be traced to the original. Do not treat extraction omissions as missing source evidence. [Text-extraction limits][extraction]

## Handle a failed operation

Commands return JavaScript Object Notation (JSON). Exit code `0` means the requested lookup or storage operation completed; inspect its status before reading a file. Exit code `2` reports an error to standard error. A missing local source is an ordinary lookup result, not a failed request.

| Error | Next action |
| --- | --- |
| `download_failed` | For a temporary connection or service failure, use [request recovery](source-access.md#recover-from-failed-requests). If the original cannot be accessed, return to the [original-access guidance](../SKILL.md#read-enough-to-support-the-answer). No failed transfer is marked available. |
| `invalid_file` | Inspect the original or response: an empty, truncated, wrong-format, or oversized file needs a valid replacement. Increase the size limit only after confirming that the intended source is larger. |
| `version_conflict` or `alias_conflict` | Check source identity and version. Keep different content under a distinct version; do not merge records based only on a similar title. |
| `invalid_manifest` or `unsafe_path` | Preserve the existing record. Restore it from a known good copy or adapt an existing project's record format before writing. The helper does not migrate another manifest format. |
| `busy` | Another writer holds `.sources.lock`. Wait and retry. Remove a leftover lock directory only after confirming that no writer is using it. |
| `file_error` | Check the input path, permissions, and free space. Retry the same operation after correcting the issue. If publication of a file succeeded before a manifest-write failure, the next `fetch` can register that copy without downloading it again. |

The helper serializes writes within the research directory and publishes the manifest by atomic replacement. It does not automatically retry network failures. Defaults are 30 seconds per blocking network operation, 30 seconds to wait for a writer, and 50 mebibytes (MiB) per file. Change `--timeout`, `--lock-timeout`, or `--max-bytes` only for the relevant access or file-size requirement; these are operational limits, not research-quality thresholds.

## Keep source files out of routine publication

Before adding research records to Git, follow the project's source-file policy. With no existing policy, exclude `sources/`, `.sources.lock/`, and `.sources-*.tmp` within the selected research directory. For the declared shared layout, these are `nh-ml/research/sources/`, `nh-ml/research/.sources.lock/`, and `nh-ml/research/.sources-*.tmp`; use the existing research prefix for another location. This excludes both originals and extractions, not the whole shared store. Keep notes, both indexes, and source metadata eligible for version control. The helper does not change Git configuration or redistribute documents. Remove retained originals only under an explicit project retention policy or user request; preserve the source and version records needed to identify cited material.

[extraction]: https://pypdf.readthedocs.io/en/stable/user/extract-text.html#why-text-extraction-is-hard
