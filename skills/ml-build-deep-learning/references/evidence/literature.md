# Consult the design-choice index

## Starting point

Identify the question left open by project measurements, prior findings and the engineering guide. If a new constraint changes only the preference among known options, reassess the evidence you have. Repeat a search only for the affected choice when the earlier query could have missed a feasible option or a relevant comparison. In particular, if the index has changed since an inconclusive search, revisit that comparison even when the candidates are unchanged.

For a first choice, look for evidence that distinguishes the leading candidate from its strongest feasible alternative on the outcome that matters. Include any condition that could reverse the preference. For an experimental forecast, seek evidence that distinguishes the plausible outcomes at the requested budget. Record any remaining extrapolation.

[Search the index](#search-get-and-read) for missing evidence. If the relevant material is already available, [apply the finding](#use-the-finding). If an external fact still matters after a focused search, [request research](#request-focused-research).

## Search, get and read

Locate the skill directory from the loaded entry. From any project, invoke its reader using that directory as the base. The installed paper library supplies the search index and report snapshots. The commands below use a shell variable containing the absolute path to the installed skill.

```sh
python3 "$skill_dir/scripts/query_literature.py" search "activation recomputation training memory" --limit 5
python3 "$skill_dir/scripts/query_literature.py" get "$entry_key"
python3 "$skill_dir/scripts/query_literature.py" read "$entry_key" --lines 12
```

Use the exact key returned by search. Formulate the modeling purpose in English and include the known object or operation and its position in the computation. For a named method’s feasibility, include its name. To decide whether it should be preferred, first search for the purpose. Omit the application domain unless an actual property of the data enters the mechanism. For a restriction, search for allowed information or mechanisms and check where the restricted input would enter.

Read the returned problem and purpose. Narrow broad results with a discriminating condition. For an empty or irrelevant search, try a synonym or a different description of the operation. Increase the result limit if a specific query still misses the comparator. Start with one representative record per materially different approach. Use `get` for the operation, condition, origin and evidence. A condition may define feasibility, describe the experiment or bound the claim. Study the comparison and its budget before adopting a reported number.

Use `read` for the passage supporting a change of recommendation or an unclear condition. Continue with `--start-line` at the returned next line if needed. For an ambiguous heading, select the matching `--heading-line` from the returned candidates. If the entry and passage disagree, identify the disputed claim and what the passage supports. If the difference could change the recommendation, check the original paper for the comparison or the authors’ code for the implementation detail. Keep the guide’s starting point or project baseline while that claim remains unresolved.

### If the reader fails

Open the installed sibling file `paper-methods/paper-methods.sqlite3` read-only with another SQLite client. Search the same collection, match its row identifier to `entries.id` and read the full record in `entries.original`. Follow `entries.source` to `sources.path`, then `sources.report` to `reports.path`. Use the entry’s section and the stored report headings to read the cited passage. If only the entry is accessible, identify the claim you could not verify. If the index itself is unavailable, report the access problem and continue with the usable project evidence.

## Use the finding

Prefer a local measurement that directly answers the question. A paper can justify revisiting it when a specific omitted condition changes its interpretation. If a paper establishes only how a mechanism works, use it to decide what to measure. To infer better task performance from an intermediate measure, identify project evidence linking that measure to the outcome.

When a study could change your judgment, compare the assumptions behind your original and revised predictions. Identify which assumption the study tested and whether differences in training conditions or in how the outcome was measured could reverse the conclusion here. Evidence for the direction of an effect can leave its size open. If the caller needs a number or a ranking, give your best estimate and identify the project observation or remaining assumption that favors it over the closest alternative. Change the recommended configuration when the finding changes which feasible option you expect to serve the project's objective best.

Where studies disagree, compare the interventions, controls and evaluation conditions. If the studies leave the leading candidates' relative performance unresolved, use the closest project result or the guide's starting point as the reference. For a requested forecast, explain which remaining assumption favors your pick. For a trial recommendation, choose the comparison most likely to change the decision. For a hard guarantee, verify the property under the project’s assumptions. Passing observed cases supports an empirical claim only.

Check whether proposed mechanisms preserve one another’s preconditions. Search `--collection report_notes` only for an exploratory design or a modification to an approach blocked by project constraints. Attribute deductions to the report author and treat transferred or combined benefits as project hypotheses. Cite the original paper or authors’ implementation when a source is needed.

An inaccessible index leaves its coverage unknown. A search with no relevant match leaves the comparison open. If the resulting gap could change the decision, [request focused research](#request-focused-research).

## Request focused research

Before the first handoff, use the research location declared by the project or an existing collection. If the location is missing, check the project guide and index. For a new project using the shared convention, specify `nh-ml/research/` even if no model plan exists yet. In discussion or read-only mode, pass the restriction on writing.

Give the available `ml-research` skill the question, conditions, prior evidence and sources, research location and decision to resume. Use its host-supplied entry and reuse findings already read. Research maintains the note and its index separately from the paper library. Apply the result to the open decision. If research is unavailable, state the remaining uncertainty. Report any source-access or saving failure separately from the finding.
