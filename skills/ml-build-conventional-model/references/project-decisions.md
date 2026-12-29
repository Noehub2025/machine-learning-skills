# Continue a model decision

## Resume

Use the supplied decision or the project's shared records. If the location is unclear, check project instructions and the shared index, usually `nh-ml/index.yaml`. Look for an existing plan by question and component before creating a record. Read the current decision, its conditions, the next check and any relevant new result. Follow links to task, audit, features, research, other models and evaluation only where a fact is needed.

A proposal, an adopted choice, an executed procedure and a measured result have different status. Identify the version each result describes. Preserve a project's adopted choice when recommending a replacement until the project accepts the change.

## Revise after a change

For a confirmed change, start at the [first affected dependency](fitting/release.md#111-start-at-the-first-dependency-that-changes) in the saved plan. Trace derived inputs, fitted state, outputs and fallback rules. Revisit [availability](inputs/availability.md#33-check-whether-training-and-prediction-use-the-same-inputs) only for an unresolved field or cutoff. Check each affected target or fit at its method. If the effective date is unknown, distinguish what can be redesigned now from which records can support a comparison.

For a refit, identify which scores, scales or eligibility rules may change. Check the evidence for reusing calibration, thresholds, downstream predictors and validation findings separately. For a change in decision costs alone, start with the action rule. Keep historical results with their original conditions.

Update the model plan and its index entry. Name any affected upstream facts and downstream decisions there. Keep source briefs, audit findings, research notes and other owners’ records intact unless the user has requested changes to them. State which dependent actions must wait and which work can continue. Reopen only affected decisions. Return the implications and checks for the owners of linked records.

## Save and resume later

For work that others will continue, update the established plan in place when permitted. Keep separately fitted or updated components distinguishable. Create a separate model record only for independent reuse or when required by the project. Link it from the overall solution. Record shared interfaces and implications there without copying detailed settings.

Keep the requirements, recommended configuration, adopted choices, strongest alternative, deciding evidence, assumptions and change conditions. Link authoritative feature definitions, configurations, artifacts, research and results. For an interruption, state what remains valid, the missing fact or measurement, the decisions it affects, the next action and where to resume.

Save the plan before its index. If the project has no established location, use `nh-ml/decisions/<question>.md`. Register a new or missing entry in the existing format. For a new `index.yaml`, use a `records` list with `question`, `read_when` (a list) and `path` relative to the index. Include material reuse limits. Preserve unrelated entries. If establishing the convention, identify the shared index and the research location in the existing project guide. Research maintains its own collection, usually `nh-ml/research/`.

In a discussion or read-only task, return the relevant decision and continuation in the answer. If saving failed, distinguish the completed advice from the unsaved changes.
