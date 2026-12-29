# Find evidence for a design choice

## Look for alternatives

Search the installed sibling library in English by modeling purpose and permitted inputs. Omit industry and method names for discovery. Add a method for feasibility. Use the loaded skill directory and the returned key with this [reader](../scripts/query_literature.py).

```sh
python3 "$skill_dir/scripts/query_literature.py" search "unlabeled examples" --limit 5
python3 "$skill_dir/scripts/query_literature.py" get "$key"
python3 "$skill_dir/scripts/query_literature.py" read "$key" --lines 15
```

Start with `choices`. Check problem and purpose. Narrow broad hits with distinguishing terms or `--phrase`. Try synonyms for poor matches before increasing the limit. For exploratory changes also search `--collection report_notes`.

Get representative records for different options. Check operation, prerequisites, origin and evidence. Read decisive or ambiguous passages. Continue from `next_line` with `--start-line`. Resolve duplicate titles with `--heading-line`. For useful hits check **Use the evidence**. For remaining external questions go to **External knowledge**.

## Use the evidence

Match comparisons and costs to project conditions. Check when each input must be available and whether combined methods preserve each other's prerequisites. Prefer direct local evidence unless a study reveals a relevant omission. Explain its effect. Separate paper findings, report deductions and proposed transfers. Cite the original paper or authors' implementation.

## Access issues

Check the installation and command. Report an inaccessible library, failed query or unreadable source separately from a knowledge gap. Identify unverified claims. Continue with available records and permitted research.

## Specialist questions

Use the host-supplied entry once for a missing judgment. Pass the specific question, proposed use, known facts and limits, evidence, record paths and decision to resume. Apply the answer only to affected choices.

- **ml-audit-data** establishes a data fact when its meaning, availability or coverage is unresolved.
- **ml-build-deep-learning** checks a neural design detail that could change feasibility or preference.
- **ml-build-conventional-model** resolves an estimator's inputs, settings, fit or output. Keep the decision to combine here. For a selected combiner, supply the target, aligned columns, base versions and agreed splits. Request only the missing score checks or fit. Use the result to assess feasibility, cost and independent evaluation. Revisit the combination only if those conditions change.
- **ml-design-validation** resolves an open comparison rule or interpretation. Supply the fitting and prediction procedure.

If unavailable, use sufficient records or permitted sources. State the remaining limits.

## External knowledge

Reuse project research first. For remaining external questions, use the available **ml-research** entry with the question, constraints, findings, sources and decision to resume. Supply the existing research location or `nh-ml/research/` under the shared convention. Research owns its note and index. Apply the result and report any saving failure. If unavailable, use permitted sources and state limits. For extensive investigations see the next section.

## Extensive external research

Usually continue in the current session. If many sources require independent investigation and the host and user permit it, delegate only that research question with the context above. Assign one writer for the note and index. Request the conclusion, decisive passages or links, conditions, uncertainties and saving status. Check decisive gaps and resume the original choice. Keep the design decision with the caller. Without delegation use the same research procedure directly.
