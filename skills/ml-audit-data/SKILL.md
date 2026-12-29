---
name: ml-audit-data
description: Audit machine-learning data to establish available supervision, input meaning and availability, data composition, and gaps from intended use. Use for a new dataset, a specific modeling data question, additional data, or changed research findings that affect a proposed data use. Reuse and update project findings across calls. Returns data conclusions for modeling and validation; does not select models, repair pipelines, or evaluate performance.
---

# Audit the Data Needed for Modeling

## Start from the task and existing findings

For a focused question, use the supplied prediction, proposed use, findings and paths. Verify only missing, changed, disputed or explicitly requested facts. Return sufficient findings directly. Otherwise locate project instructions and the shared index, normally `nh-ml/index.yaml`. Search note names and headings for missing entries.

For new data, check supervision, information available during training and use, and coverage of the intended cases. Use descriptions and inexpensive summaries first. Select a passage by the fact still needed. Search matching headings if necessary. Include definitions, conditions and exceptions.

Follow access restrictions. Identify the version, inspected subset, counted unit, denominator and unknowns. Describe how generated or filtered material was produced and which stage you saw. Keep calculations separate from pipeline changes. Limit conclusions to the inspected population unless the evidence supports generalization.

## Reopen only judgments affected by a change

For additions, proposed uses and corrections, [identify the affected findings](references/record-and-reuse-findings.md#reopen-only-judgments-affected-by-a-change). Preserve unaffected results.

## Establish the available supervision

Read task and provider definitions. Check [what a label records](references/supervision/meaning-and-scope.md#identify-how-labels-and-feedback-were-defined), [how it relates to a proposed target](references/supervision/meaning-and-scope.md#relate-labels-and-feedback-to-the-learning-target), [which outcomes are known](references/supervision/completeness-and-reliability.md#determine-which-results-are-known) or [whether delayed outcomes are complete](references/supervision/completeness-and-reliability.md#determine-whether-an-outcome-is-complete). Separate supplied labels, results obtainable by a specified rule and values a model must estimate. Missing direct labels leave other learning methods open.

## Establish information for learning and prediction

- Interpret [content, units and axes](references/available-information/measurement-representations.md), a missing [domain concept](references/available-information/domain-understanding.md) or [correspondence between records](references/available-information/correspondence.md).
- Explain [missing observations](references/available-information/values-and-missingness.md) or [bounds and precision](references/available-information/values-and-missingness.md#interpret-unusual-readings-and-measurement-limits).
- Identify [information available at each stage](references/available-information/information-availability.md). For a defined input with uncertain arrival or revision, use [timing and versions](references/available-information/information-availability.md#resolve-timing-and-version-questions-when-needed) directly. Distinguish an available model from outputs already generated.

## Relate data composition to the task

Identify [units, composition and joint coverage](references/coverage/data-quantity-and-distribution.md). With definitions settled, go to [counts and proportions](references/coverage/data-quantity-and-distribution.md#calculate-counts-and-proportions-for-the-selected-comparison). Use [distributions](references/coverage/numerical-distributions.md) for ranges and concentrations or [gaps from intended use](references/coverage/learning-support.md) for relevant shifts. A difference can warrant investigation without proving failure or requiring new data.

## Make a focused comparison when the answer needs one

Check [associated values](references/comparisons/value-relationships.md), [context omitted by totals](references/comparisons/content-and-context.md) or [whether a contrast persists within groups](references/comparisons/conditional-comparisons.md) only when the answer depends on it. Leave new models, interventions and performance evaluation to their owners.

## Obtain a missing result from another capability

Reuse instructions already in context. For a missing fact the user knows, ask directly. When the task itself is disputed, or external evidence, design, repair or evaluation is needed, [select the responsible skill](references/requests.md). Use its host-supplied entry for the gap. Return the finding to this audit.

## Return and save the data conclusion

State what is established for the proposed use. Distinguish observations, interpretations and hypotheses. Link evidence and identify any limitation that changes the next step. Stop when the question is answered or a specific missing fact blocks it. No model test is required.

For discussion or read-only work, return the finding directly. Otherwise [save reusable findings](references/record-and-reuse-findings.md) and repair missing pointers. Read the relevant saving and index sections. For a correction notify affected plans. Return the location and changes. Preserve sufficient records.
