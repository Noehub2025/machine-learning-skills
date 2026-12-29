---
name: ml-design-validation
description: Design validation and scoring for machine-learning development, check information leakage, and interpret evaluation results. Use when starting a modeling task without an adequate validation plan, changing procedures that affect evaluation, or judging performance and improvements. Includes unfamiliar validation questions and reusable guidance updates. Formatting existing reports alone does not require this skill.
---

# Design Validation and Interpret Evaluation

Reuse the supplied procedure, findings and paths. For one decision, check only missing or changed conditions. For a new plan, follow the sequence below. Find missing records through project instructions or `nh-ml/index.yaml`. Ask only about unresolved facts that affect the answer.

Keep the official score. Resolve measurement here. A corrected fact can invalidate comparisons without changing the task. Recheck only affected procedures. Ask directly if one fact settles the issue. If success itself is disputed, settle what counts as completion before choosing a measure. For disputed or changed obligations, use the host’s `ml-frame-problem` entry for that decision only. Reuse instructions already in context. If unavailable, ask the owner. Resume with the confirmed terms.

Select the matching heading with its prerequisites and exceptions. Stop when more investigation cannot justify its cost.

## Establish what must be predicted

Identify the prediction unit, available inputs, label timing and intended use. Keep copies together. Check [shared groups or sources](references/groups-time-and-unseen-entities/multiple-groups.md), [historical predictions or drift](references/groups-time-and-unseen-entities/time-windows.md) and [known or unseen objects](references/groups-time-and-unseen-entities/seen-unseen-entities.md) as needed. For pairs, start at **Specify both identities**. A timestamp alone does not require a time split. Exclude new objects from training. Retain only permitted history for known ones. Enforce both time and grouping when required. Existing sources cannot test new ones.

## Define the answers and scores

Trace reconstruction to the scored answer. Apply complete rules directly. For [missing scoring rules](references/metrics-and-subgroups/define-and-verify-evaluation.md), resolve the gap. Use a training loss for selection only if its errors match the task. For scoring requests, compute and verify values with counts, denominators or weights. Identify blocked calculations.

Choose by the final answer, even if encoded differently.

- [Class or threshold](references/metrics-and-subgroups/classification-decisions.md), [discrimination](references/metrics-and-subgroups/classification-discrimination.md), [probability and calibration](references/metrics-and-subgroups/probability-scores.md), [operating limit](references/metrics-and-subgroups/classification-operating-limits.md) or [numerical error](references/metrics-and-subgroups/numeric-errors.md).
- [Items and relationships](references/metrics-and-subgroups/item-matching.md), [spatial match](references/metrics-and-subgroups/spatial-scores.md), [ranking](references/metrics-and-subgroups/ranked-lists.md) or [sequence](references/metrics-and-subgroups/sequence-scores.md).
- [Quantile](references/metrics-and-subgroups/quantile-scores.md), [interval](references/metrics-and-subgroups/prediction-intervals.md), [distribution](references/metrics-and-subgroups/distribution-scores.md), [event time](references/metrics-and-subgroups/time-to-event.md) or [deferral](references/metrics-and-subgroups/selective-prediction.md) with scoring for answered cases.

Resolve [aggregation](references/metrics-and-subgroups/aggregation.md), [subgroup requirements](references/metrics-and-subgroups/subgroup-checks.md) or [missing scoring dimensions](references/metrics-and-subgroups/design-scoring-rules.md) separately when open.

## Arrange data and choose validation

[Reserve test data](references/validation-plan/test-allocation-and-coverage.md) before new assignments. Respect group and time boundaries first. For deep learning or roughly 100,000–1,000,000 development examples or more, start with [holdout](references/validation-plan/holdout.md). For small non-neural tasks, prefer affordable [five-fold evaluation](references/validation-plan/cross-validation.md). At intermediate sizes use holdout if training and evaluation coverage suffice. Compare methods or sizes on common assignments. For bootstrap forest settings within one population of unrelated records, consider [out-of-bag estimates](references/validation-plan/random-forest-oob.md).

Resolve open [training limits](references/validation-plan/training-budget-early-stopping-and-checkpoint-selection.md). Even with a fixed budget, check who selects the model state. For a common round across folds use **Select one training round** in the fold guide. Read checkpoint rules only for validation-based selection. For [work to repeat or first comparisons](references/validation-plan/plan-decisions.md), select the relevant section. Check [resource limits](references/validation-plan/large-data-sampling.md) or [how results would guide action](references/result-stability/initial-gain-targets.md) as needed. A baseline alone needs no gain threshold.

### Keep final assessment independent

Freeze the procedure before final evaluation. Data used for decisions remain development evidence. If too few unused examples remain, revisit test allocation. Freeze any feedback rule in advance. [Selection effects][selection]

## Check information used by computations

Inspect actual inputs and timing. Fit [transformations and selection](references/leakage-prevention/fit-transform-and-selection.md) on current training data. Keep random training augmentation there. Fixed per-record conversions need no fitting. Check [label summaries](references/leakage-prevention/label-derived-features.md), [historical features](references/leakage-prevention/historical-features.md) or [outputs fitted on project data](references/leakage-prevention/reused-models-and-predictions.md) when present. [Trace suspicious or unknown uses](references/leakage-prevention/investigate-and-repair-leakage.md) and regenerate affected results only.

## Interpret results for the current question

### Establish what the results represent

Check selection history and subgroup counts. Keep assignments, scoring and seeds comparable unless deliberately varied. Compare final answers under common rules. Internal outputs need matching meanings. Check [pretrained representations](references/result-stability/pretrained-representation-comparison.md) before extrapolating frozen results or pretraining logs.

### Use the assigned evaluation data

If validation controls training, use the selection subset for stopping or checkpoint choice. Compare on the separate comparison subset. Otherwise use full validation. Check [fold results](references/result-stability/cross-validation-results.md) or forest estimates for those designs.

[Retain a candidate](references/result-stability/assess-improvements.md) only after comparison. [Choose a weakness](references/result-stability/choose-improvement-target.md) or [explain a result](references/result-stability/explain-result-changes.md) when needed. Investigate only unresolved [error changes](references/result-stability/prediction-comparison.md), [external disagreement](references/result-stability/local-external-disagreement.md), [simultaneous changes](references/result-stability/training-conditions.md), [training progress](references/result-stability/training-progress.md), [sampled predictions](references/result-stability/prediction-randomness.md) or [affordable repeated fits](references/result-stability/training-randomness.md) that could change the answer.

### Obtain statistical evidence only when required

For required bounds, intervals or tests, use [statistical assessment](references/result-stability/statistical-assessment.md) even during planning. If the required conditions are absent, adapt the assessment. Select [rate acceptance](references/result-stability/performance-acceptance.md), [means](references/result-stability/mean-score-comparison.md), [classification](references/result-stability/classification-comparison.md), [area under the receiver operating characteristic curve](references/result-stability/auroc-comparison.md) or [pooled tests](references/result-stability/paired-resampling-tests.md). For other intervals use [bootstrap](references/result-stability/bootstrap-intervals.md). Check [missing or identical resamples](references/result-stability/bootstrap-diagnostics.md) or [insufficient cases](references/result-stability/additional-evaluation-cases.md) when relevant.

## Resolve new questions and preserve useful learning

For unresolved or conflicting methods, [adapt the procedure](references/adapt-validation-to-new-conditions.md) using available research. For transferable changes, [check quality](references/validation-guidance-quality.md) and [prepare guidance](references/extend-validation-guidance.md) separately for independent review before activation.

Return the finding and limits to the requesting decision. [Record substantive decisions](references/validation-plan/plan-decisions.md#record-a-plan-or-finding) in existing records. Reuse unchanged plans.

[selection]: https://jmlr.org/papers/v11/cawley10a.html
