# Retrieve Sources With Available Access

Select the shared request guidance and the needed provider section. Read private setup, limits, or recovery only when the corresponding access question arises. [The research procedure](../SKILL.md#find-the-relevant-original-material) selects channels; [screening](../SKILL.md#screen-the-returned-material) decides whether to revise a query or seek a supplement.

## Choose access guidance

Use an available suitable connector or [research_access.py](../scripts/research_access.py). Before the first needed provider operation, check nonsecret status. Sufficient working or anonymous access needs no setup. Keep keys out of conversation, commands, and project files.

For operation help, read [requests](#request-the-operation-that-answers-the-question) plus only the selected provider: [OpenAlex](#query-openalex), [Semantic Scholar](#query-semantic-scholar), or [arXiv](#query-arxiv). Syntax-only questions need that provider section alone. If credentials block the answer, follow [private setup](#configure-access-only-when-needed) and [verification](#verify-access-and-resume-research). Explain the service, blocked operation, configuration variable, private destination, and verification; resume the same query, or continue unaffected research if setup is deferred.

Use permitted free access without adding billing or spending paid credits. Read [limits](#stay-within-permitted-access-limits) when spending or frequency controls are unknown. On failure, read [recovery](#recover-from-failed-requests), adding [local recovery](#restore-local-request-controls) for a local request-control error. An absent client calls for website or targeted web fallback, not credential setup. Ordinary web reading does not need this guidance.

## Request the operation that answers the question

Use [research_access.py](../scripts/research_access.py) for application programming interface (API) access with Python 3.11 or later; it needs only the standard library. The commands below run from the installed skill directory. From elsewhere, use the script's absolute path. Set `research_root` to the absolute research location selected from the consuming project's instructions or existing convention. This example assumes the project declares `nh-ml/research/`; use its actual location, not the shared `nh-ml/` parent:

```bash
research_root=/absolute/path/to/project/nh-ml/research
python3 scripts/research_access.py --help
python3 scripts/research_access.py openalex status
```

`status` checks the selected credential configuration without network access. `configured` does not mean authenticated. Search and record operations require `--research-root` but do not create that directory or any source records. A suitable connector can perform the same operation if it preserves the requested conditions and permitted access.

Supply one provider and operation. `--filter` selects records; `--fields` selects returned information. Defaults return titles, authors, publication dates, publication sources, identifiers, original links, and a version when known. Add `abstract`, `affiliations`, `citation_count`, `type`, or `works_count` when useful and supported. Unavailable values are `null`; do not make extra requests merely to fill screening cues. The provider identifier is always returned. Filters and sorting not supported by this client return an explicit error.

Start with one page, normally 25 records. Use `--limit` to reduce it or increase it to at most 100. The output names the provider, operation, applied conditions, fields, records, continuation, and access usage. Metadata is not full text. A `continuation` supplies a page, cursor, or offset for an explicit next request; keep the other conditions unchanged. No page is followed automatically.

Return search, citation, and recommendation results to screening; return details of a selected source to [original reading](../SKILL.md#read-enough-to-support-the-answer). Read another page only for a specific unanswered question. If a selected source needs a local copy, follow [source-file operations](source-files.md) to match its identifiers and version before acquisition. A note citation alone needs no registration.

## Query OpenAlex

Use OpenAlex independently of Semantic Scholar. A normal discovery call is:

```bash
python3 scripts/research_access.py openalex search \
  --research-root "$research_root" --query 'contrastive learning tabular data' \
  --fields title,authors,publication_date,identifiers,links,abstract,citation_count \
  --limit 25
```

Use `record --id W2741809807` for a known work; Digital Object Identifier (DOI) values also work. `references --id W2741809807`, `citations --id W2741809807`, and `related --id W2741809807` return linked paper records. References and related work first retrieve the focal identifiers, then resolve one selected batch. They support `--offset` and `--limit`, without filters or sorting. Citation lists support work filters and sorting. If a linked ID is missing or merged, `notices` identifies IDs without an exact returned match; use the returned records without assuming an alias relationship. If required conditions exceed these supported operations, use a suitable connector; do not silently omit them. [Citation records][openalex-citations]

For a question targeting an author, institution, or publication source, resolve its name with `search --entity authors`, `institutions`, or `sources` and `--query`. Inspect the returned identity before applying it. Entity details use `record --entity institutions --id I63966007`, for example. Paper searches use `--entity works`, the default.

Combine required conditions as repeated filters:

```bash
python3 scripts/research_access.py openalex search \
  --research-root "$research_root" \
  --filter institutions.id=I63966007 --filter publication_year=2023-2024 \
  --sort cited_by_count:desc --limit 25
```

Work filters include `authorships.author.id`, `institutions.id`, `authorships.institutions.id`, `primary_location.source.id`, `publication_year`, `from_publication_date`, `to_publication_date`, `type`, `open_access.is_oa`, `cited_by_count`, `doi`, and `topics.id`. Authors support `last_known_institutions.id` and `orcid`; institutions support `country_code`, `type`, and the Research Organization Registry identifier (`ror`); sources support `type`, International Standard Serial Number (`issn`), and `is_oa`. All three entity types also support `works_count` and `cited_by_count`. Use these exact names; unknown fields fail instead of becoming keywords. [Filters][filters]

Use `publication_date:desc` or `cited_by_count:desc` for works, or `works_count:desc` for other entities. `relevance_score:desc` requires search terms; `asc` reverses the order. Preserve the topical query and filters when changing the sort. Use available reputation and counts directly; author or institution queries are not a required screening stage.

Queries support uppercase `AND`, `OR`, `NOT`, parentheses, and quoted phrases. For example, `("named entity recognition" OR NER) AND nested` requires the extra condition. Use exclusion only when it reliably removes unwanted work. [Search syntax][openalex-query]

List continuations use `--page` or `--cursor`, not both. `--cursor '*'` starts cursor paging; later cursors require a key. Basic paging stops before page size multiplied by page number exceeds 10,000. Linked-ID batches use the returned offset instead. [Paging][paging]

## Query Semantic Scholar

Use this supplement for the gap selected by the research procedure. Search uses plain text and provider-native filters:

```bash
python3 scripts/research_access.py semantic-scholar search \
  --research-root "$research_root" --query 'contrastive learning tabular' \
  --filter year=2023-2024 --fields title,authors,identifiers,links,abstract --limit 25
```

Supported search filters are `year`, `publicationDateOrYear`, `publicationTypes`, `venue`, `fieldsOfStudy`, `minCitationCount`, and `openAccessPdf`. Relevance search does not support Boolean syntax or a sort override; use an alternative wording in a separate request when needed. The client does not implement bulk search. [Graph operations][semantic-graph]

Use `record --id ARXIV:1706.03762` for details; `references` and `citations` accept the same ID. Citation requests can add `publicationDateOrYear`; reference requests have no filters. Lists return an offset for explicit continuation. These calls do not configure or invoke OpenAlex.

Recommendations accept positive seeds and optional negative seeds:

```bash
python3 scripts/research_access.py semantic-scholar recommend \
  --research-root "$research_root" --positive ARXIV:1706.03762 \
  --limit 10 --fields title,identifiers,links,abstract
```

Repeat `--positive` for other relevant papers; add `--negative` only to exclude a known unwanted direction. This read-only recommendation request uses a POST body containing paper identifiers. It does not create a provider record. Recommendations return one batch without continuation. [Recommendation operations][semantic-recommendations]

## Query arXiv

Use the record page for version history. The client supports search and exact record lookup:

```bash
python3 scripts/research_access.py arxiv record \
  --research-root "$research_root" --id 1706.03762v7
python3 scripts/research_access.py arxiv search \
  --research-root "$research_root" --query 'ti:attention AND cat:cs.CL' \
  --sort submittedDate:descending --limit 10
```

Use `ti:`, `au:`, `cat:`, or `all:` in `--query`, with arXiv's Boolean syntax. Sorting supports `relevance`, `lastUpdatedDate`, or `submittedDate`, followed by `ascending` or `descending`. Continue with the returned `--offset`. Conditions belong in the query, not OpenAlex filters. Returned IDs and links establish the revision when supplied; they are not downloaded documents. Use a scholarly index for citations or related work. [arXiv manual][arxiv-api]

## Find GitHub implementations

Follow a paper or publisher's repository link first. If no suitable implementation is linked, search GitHub through its website or an available client using the method or required function. `org:` and `user:` target a publisher; `in:readme` can find methods inside larger repositories. Displayed stars, `stars:` filtering, and sorting by stars can help order reading without extra repository comparisons. The bundled access client does not implement GitHub search. Return relevant repositories to [candidate assessment](find-candidate-methods.md); inspect the release when the recommendation depends on using it. [Repository search][github-search]

## Configure access only when needed

First use existing access or sufficient anonymous access. Request setup only when a selected operation is blocked and available alternatives cannot answer the question. Explain the provider, blocked operation, reason for the key, official page, configuration variable name, private storage location, and the verification step below. Give the variable name without its value so the user knows what to enter in the private editor. Do not ask the user to paste a key in chat. Do not create accounts, send activation emails, or install connectors.

OpenAlex keys are available through [account settings][openalex-settings]; follow its [authentication instructions][auth] for activation. Semantic Scholar keys use the [official API request page][semantic]. Configure only the needed service.

Prefer host-managed credentials or an operating-system secret store. Inject `OPENALEX_API_KEY` or `S2_API_KEY` into the helper's process; the helper reads only the selected key internally. It does not integrate directly with platform-specific keychains. Never include key values in commands or notes. Environment injection is not encrypted storage.

If managed storage is unavailable, the user can fill an explicitly selected owner-only file outside the project and installed skill, such as `~/.config/nh-ml-research/credentials.env`, in a local editor. On a Portable Operating System Interface (POSIX) host, prepare the location without writing a secret into the conversation:

```bash
mkdir -p "$HOME/.config/nh-ml-research"
chmod 700 "$HOME/.config/nh-ml-research"
touch "$HOME/.config/nh-ml-research/credentials.env"
chmod 600 "$HOME/.config/nh-ml-research/credentials.env"
```

The user enters only the applicable `OPENALEX_API_KEY=...` or `S2_API_KEY=...` assignment privately. Point calls to it with `--credentials-file "$HOME/.config/nh-ml-research/credentials.env"`, or inject its path through `NH_ML_RESEARCH_CREDENTIALS_FILE`. The file is parsed as data, never executed. Injected keys take precedence. Symlinks, nonregular files, and unsafe owner/permission settings are rejected. On a host without owner-only POSIX modes, use its managed credential facility and process injection. [Secret storage][secrets]

OpenAlex authenticated search requires a confirmed free-only account with no prepaid balance or paid access enabled. After confirming that account condition, set the nonsecret `OPENALEX_FREE_ONLY_ACCOUNT=true` beside the key, or inject it alongside the key. Recheck this setting if billing changes. Without it, the client permits free single-record lookup but blocks authenticated list/search calls; `--anonymous` explicitly ignores configured keys. A paid account needs a connector with an enforceable authorized spending limit, which this client does not provide. A local call counter cannot protect credits spent by other clients. [Access costs][pricing]

Keys go only to the fixed provider origin in headers. The client blocks redirects, omits credential-bearing result links, redacts the selected key from public output, and does not print raw provider errors. It does not access metered full-text services. If exposure occurs elsewhere, have the owner revoke or rotate the key; removing one visible copy does not restore secrecy.

## Verify access and resume research

After the user reports private setup, repeat the preserved research request with its original query, filters, identifiers, and useful earlier findings. A successful response both checks access to that operation and supplies its results. Do not restart discovery or download all returned sources.

For a separate minimal check when no research request is ready:

```bash
python3 scripts/research_access.py openalex verify \
  --credentials-file "$HOME/.config/nh-ml-research/credentials.env"
```

Replace `openalex` with `semantic-scholar` for that service. `verify` reads one known paper record. `access.authentication` distinguishes a successful request with the configured key from successful anonymous access. An accepted singleton request does not prove that another endpoint or allowance is available; retry the pending operation next. Keep any useful returned metadata. `status` alone never verifies authentication.

If setup is deferred, continue unaffected work and name the specific missing answer. Use recovery below for unsuccessful verification; a transient service error does not call for a replacement key.

## Stay within permitted access limits

The client uses one page and at most two retries, does not buy credits, and cannot call metered content or paid-only filters. Anonymous OpenAlex access cannot spend account credits. Authenticated list/search access follows the free-account condition above. Use another authorized client when a paid budget must be enforced. Check current provider terms during setup or after a policy change. [OpenAlex authentication][auth], [Pricing][pricing]

Calls through this helper share a private provider lock and delay record at `~/.cache/nh-ml-research/access/`. Set a common `NH_ML_RESEARCH_ACCESS_STATE` or `--state-dir` when several local processes need the same controls. Defaults space OpenAlex and Semantic Scholar calls by at least one second, and arXiv calls by three seconds, with one active request per provider. Separate hosts or other clients need host-level coordination; a local lock cannot govern them. Keep this state outside the entire project and installed skill. [Semantic Scholar access][semantic], [arXiv terms][arxiv-terms]

The defaults allow 20 seconds per network operation, 20 seconds of recovery waiting, and at most two retries. `--timeout`, `--max-wait`, and `--retries` can reduce the cost of recovery; timeout and waiting settings cannot exceed 60 seconds. A longer server delay returns control with `retry_after_seconds` instead of waiting indefinitely. These limits bound retrieval, not research quality.

## Recover from failed requests

This section handles scholarly provider calls through the bundled client. A browser or document tool uses its own recovery options. The client's commands return JavaScript Object Notation (JSON). Exit code zero means the operation returned a result; empty records are not evidence that the literature contains no relevant work. Exit code two supplies a concise error. Read its code before choosing recovery:

| Result | Next action |
| --- | --- |
| `authentication_required`, `authentication_rejected`, or `key_inactive` | Preserve the request; complete private setup or activation for this provider, then retry it. |
| `access_denied` | Check the selected endpoint and provider access notice; a 403 alone does not establish an invalid key. |
| `spending_policy_required` | Use anonymous access if sufficient, confirm the free-account condition, or use an authorized client with enforceable spending controls. |
| `allowance_exhausted` | Wait for reset or use a permitted alternative; do not purchase credits or rotate accounts. |
| `rate_limited`, `service_unavailable`, `network_error`, or `retry_later` | Respect the returned delay. Internal retries are bounded; use a permitted alternative if further waiting would not help the task. |
| `unsupported_*`, `invalid_input`, or `request_rejected` | Correct the operation or conditions using its provider section. Do not discard a required filter to obtain any result. |
| `not_found` | Check the selected identifier or use another suitable source. |
| `unsafe_credentials`, `invalid_credentials`, or `credentials_*` | Correct the chosen file, permissions, or injection privately; do not display its contents. |
| `busy` | Wait for the active request. Remove a stale lock only after confirming no process uses it. |
| `unsafe_state`, `invalid_state`, or `local_io_error` | Use [local recovery](#restore-local-request-controls) to identify the affected path and restore request controls. |
| `redirect_blocked`, `invalid_response`, or `response_too_large` | Check official endpoint changes or reduce requested fields/page size; never forward credentials to a new origin automatically. |

A working index with an inaccessible paper uses the [original-access rule](../SKILL.md#read-enough-to-support-the-answer), not repeated request recovery. Return successful results to screening or original reading. Report an access gap only where it affects the answer.

## Restore local request controls

Inspect the selected state path and its permissions without opening credential files. Correct a mistaken path or unsafe permissions. A `local_io_error` does not establish an invalid API key. If the state directory cannot be created or written, use an owner-only location outside the project and installed skill. Python can create a temporary location:

```bash
access_state="$(python3 -c 'import tempfile; print(tempfile.mkdtemp(prefix="nh-ml-research-access-"))')"
```

Confirm that the returned location is outside both directories. Pass it as `--state-dir "$access_state"` on the original request and subsequent calls. Reuse this location across cooperating processes; do not create a new one for each call. [Temporary directory permissions][temporary-directory]

Before moving existing controls, wait for active calls to finish and retain valid delay records. Respect any provider delay already returned. Do not change state locations to evade a lock or rate limit. If the controls cannot be restored, use a permitted alternative and report the affected access gap. After recovery, repeat the original query with its filters and identifiers unchanged.

[auth]: https://help.openalex.org/api/authentication/
[openalex-settings]: https://openalex.org/settings/api-key
[pricing]: https://help.openalex.org/access/pricing/
[filters]: https://help.openalex.org/api/filtering/
[openalex-query]: https://help.openalex.org/api/searching/
[openalex-citations]: https://help.openalex.org/how-to/api-recipes/#following-citations
[paging]: https://help.openalex.org/api/paging/
[semantic]: https://www.semanticscholar.org/product/api#api-key-form
[semantic-graph]: https://api.semanticscholar.org/graph/v1/swagger.json
[semantic-recommendations]: https://api.semanticscholar.org/recommendations/v1/swagger.json
[arxiv-api]: https://info.arxiv.org/help/api/user-manual.html
[arxiv-terms]: https://info.arxiv.org/help/api/tou.html
[github-search]: https://docs.github.com/en/search-github/searching-on-github/searching-for-repositories
[secrets]: https://cheatsheetseries.owasp.org/cheatsheets/Secrets_Management_Cheat_Sheet.html
[temporary-directory]: https://docs.python.org/3/library/tempfile.html#tempfile.mkdtemp
