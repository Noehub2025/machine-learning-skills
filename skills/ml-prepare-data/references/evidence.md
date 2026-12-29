# Find evidence that can change a feature

## Discover predictive information

For a new design or a limitation in an existing one, trace the outcome and observation processes. Ask which signs can appear in time, under which conditions comparisons are valid and what the current inputs omit. Use [domain guidance](design/evidence.md#2-use-domain-knowledge-to-establish-a-basis-for-comparison) for the relevant part. Check the task, available measurements and project research before looking outside.

If knowledge of the process could change **what to measure, combine, compare or retain**, investigate it actively. An adequate general transformation can still miss an important domain relationship. Start with comparable outcomes, measurements and prediction horizons. Consider adjacent tasks with the same mechanism. Seek the actual definition, calculation, exceptions and supporting comparison. Check whether the observation time, reference population, units and conditions transfer.

If a domain question remains, [use research](#resolve-an-external-question) directly. No paper library is required. A provider's local recording rule needs project evidence. A question about actual gain needs a project comparison.

## Look for a reusable mechanism

When a method could suggest another representation or overcome a limitation, use an available `paper-methods` library if relevant. Skip it for settled procedures. A supplied library or an installed copy beside this skill can provide the reader. Use its directory as `library`. The library is optional. Never install or rebuild it during a query.

Use English terms for the purpose and relationship. Start with `choices`. Try a different term for a poor match. Add a distinguishing condition for broad results. Use a method name to check feasibility. Set `terms` to the search terms. Use a key returned by the reader for `key`.

```sh
python3 "$library/query_literature.py" search "$terms" --limit 5
python3 "$library/query_literature.py" get "$key"
python3 "$library/query_literature.py" read "$key" --lines 15
```

Select a result by its problem and purpose. Compare the operation, conditions and evidence. Read the supporting passage for a consequential or unclear claim. Use the returned next line with `--start-line` to continue. Use `--collection report_notes` on search for adaptations or new ideas. Treat ranking as reading order. Separate published results, report deductions and proposed transfers.

A missing library, a reader failure and a search with no useful match establish different limits. Mention an access problem if it affects the requested work. After any of these outcomes, [investigate an unresolved external question](#resolve-an-external-question) if the answer could change the design. If the choice depends on project performance, specify the comparison.

## Resolve an external question

Reuse the project's research collection and supplied findings. For a remaining external question that could change the design, use the [specialist procedure](cooperation.md#consult-a-specialist) with the `ml-research` skill. Supply the question, applicable conditions, existing evidence, project research location and choice to resume. Use the project's established location or declare `nh-ml/research/` under the shared convention. Research maintains its notes and index. Report any unsaved finding separately.

If that skill is unavailable, consult permitted primary sources where possible. For software behavior, check the actual version and official documentation. Cite original papers, standards or author implementations for material claims.

Return to the family that prompted the question. State the candidate calculation, what the evidence supports, what could invalidate it here and what to check in the project. Stop when the remaining decision depends on local data or measured effects.
