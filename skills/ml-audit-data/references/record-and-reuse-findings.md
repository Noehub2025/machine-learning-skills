# Save and Reuse Data Findings

Use this reference to save a reusable audit conclusion, update its applicable scope, or correct a finding. Finish with a discoverable current answer and any affected modeling choices clearly marked. A completed invocation does not require a new note.

## Locate the current answer

Follow the consuming project's declared shared store or adequate existing convention. The normal shared layout is:

```text
nh-ml/
├── index.yaml
├── data/
│   └── <dataset-or-question>.md
└── research/
    ├── index.yaml
    └── <topic>.md
```

Locate the note that answers the current question through the index or, if necessary, its filename and headings. Identify which part of the answer changes with the new data, interpretation, or use. Inspect that part and preserve sufficient unchanged findings with their existing evidence links.

Keep raw data, computation code, and detailed statistics in their established locations. A data note links to them. Research notes retain external evidence; link to those notes instead of copying their source catalog or reasoning. The root index points once to the research index, while individual data notes can cite relevant research topics.

## Reopen only judgments affected by a change

Use the current question and the new material to determine what needs updating:

| Change | Work needed |
| --- | --- |
| More records from the same source | Reuse unchanged meanings and mappings. Inspect the added scope and update affected counts, distributions, and gaps. If the question concerns the current combined dataset, update its summary; a summary of the addition alone cannot answer it. |
| Another source, input, or kind of supervision | Establish the data facts required by its proposed role. Use separate source findings until their definitions and counted units justify a combined comparison. Additional learning material need not pair with existing samples or supply the final prediction target. |
| The same data is proposed for another learning target, component, or prediction procedure | Identify the affected operation and the information it needs during training and prediction. Reuse saved facts; check only its new supervision, correspondence, availability, or coverage requirements. Return the answer to that proposal. |
| New evidence corrects an earlier definition or interpretation | Revise the affected finding and identify saved choices that depend on it. An unchanged data file can still require a corrected conclusion. |

These changes can occur together. Check the affected dependencies once. If an old summary can be updated from retained counts, preserve its definitions and handle overlap. Recompute from the applicable records when merging old summaries would lose information needed by the question. A change in a research recommendation does not by itself change a measured data fact.

## Save what another task needs to use the finding

Use the [data-note outline](../assets/data-finding.md) for a new note, retaining only applicable sections. Put the answer and its consequence for the current work first. Make that explanation usable without reopening the calculations: include the deciding quantities and conditions, then link detailed evidence. Do not repeat those quantities in a second narrative or summary table unless the comparison adds a needed judgment.

Identify the inspected data version or existing manifest, subset, and relevant definitions. For a numerical comparison, preserve the counted unit, denominator, selected groups or ranges, and calculation location. Include the producing procedure and inspected stage for generated or selected material. A saved output describes that output; documentation about a proposed generator does not establish a measured output distribution.

When checking a proposed method, link the shared data facts and state which target, construction rule, or component requirement the new conclusion depends on. Preserve the distinction between recorded material, outputs that can be constructed under that rule, and information a future component must estimate. Changing the method reopens those dependent conclusions; it does not invalidate unchanged observations. Add a scoped section to an existing note or a focused note discoverable by its question, without copying the original audit.

Distinguish a direct observation, an explanation supported by records, a plausible challenge, and a proposed use that remains for modeling. For a consequential unknown, name the affected decision and what would resolve it. A limitation on a later optional use belongs with that use, not among prerequisites for all modeling. Include sufficient calculation instructions or saved code for a consequential summary to be checked when needed, without reconstructing the conversation. Use existing data identifiers; do not introduce per-read hashing or a versioning service.

When new data arrive, preserve source-specific meanings and limitations. Update combined counts or summaries only when the current question requires them and definitions permit that comparison. Do not add counts of overlapping records without accounting for the overlap. A changed definition can require revising an old interpretation even when no record changed.

## Maintain the index and current explanation

Save the substantive note first, then its index entry. For the first useful shared finding, create the root index from the [minimal index template](../assets/project-index.yaml) if no adequate index exists. Replace the example values with the actual question, reading condition, and relative note path. Create no empty task, decision, or research files. Record the shared location in the project's existing instructions or guide when it is not declared.

Preserve existing index formats and unrelated entries. Add older notes as they are used; an index does not require a retrospective project audit. The root's `records` list is separate from the research index's `notes` list. Register an existing research index once when needed, using its actual location. Research maintains its own topics, source records, and saved documents.

Update the existing note when the same question receives additional support or a corrected answer. Keep distinct conditions side by side when both remain useful. Retain a short reason and evidence link for an important replacement; avoid a transcript of each session. Update the index's reading condition or reuse restriction when that changes. If an answer is reused unchanged, leave the note and its investigation date unchanged.

Before saving shared records, reread the affected note and index and merge other completed changes. Concurrent tasks must serialize changes to the same files through the host or project arrangement; if that coordination is unavailable, save the proposed correction separately and report that the shared answer is not yet updated. This procedure does not introduce a locking service.

## Make consequential corrections visible

When narrowing or correcting a finding, follow its links and search the relevant project records for that finding's path or claim. Confirm which saved decisions rely on the changed part. Mark each affected passage with the corrected fact, the choice that needs reconsideration, and a link to the current finding. Update any index entry that still implies unrestricted reuse. Do not invalidate unrelated decisions that merely mention the same dataset.

The task using that plan resolves the marked choice through the relevant modeling or validation guidance. Saving a correction does not automatically change a pipeline, select a model, or rerun an experiment. Return the updated finding and affected record locations with any remaining decision. Ordinary audit conclusions are project records, not additions to the installed skill.
