# Interpret Cross-Validation Results

Use fold results to judge whether a weakness or gain persists across the planned training and evaluation samples. Investigate substantial differences, correct confirmed problems, and relate remaining differences to the predictions and corresponding training data. Compare candidates within matching folds.

When acceptance, an academic paper, or an evaluation report requires a confidence interval or hypothesis test, read [statistical assessment requirements](statistical-assessment.md#define-the-required-statistical-assessment) before choosing the calculation.

## Read the fold results

List each completed fold's score, training and evaluation counts, relevant class or event counts, and independent-object counts. Identify the sources or periods represented. Calculate the overall result using the established aggregation rule. If that rule is undefined, use [fold aggregation](../metrics-and-subgroups/aggregation.md#combine-batches-and-folds-according-to-the-metric), adding [source or period weighting](../metrics-and-subgroups/aggregation.md#weight-sources-and-periods) when their intended contributions are unresolved. If planned folds lack results, report how many are complete out of the total planned and label the summary accordingly.

### Decide whether fold differences need investigation

For random or stratified folds intended to represent the same population, compare each score with the median of the completed fold scores. Use these engineering starting points to trigger inspection of existing records:

| Metric | Initial investigation trigger |
| --- | --- |
| Accuracy, F1, or area under the receiver operating characteristic curve (AUROC), reported on a 0-1 scale | A fold differs from the median by at least 0.03 in either direction. |
| Mean absolute error (MAE), root mean squared error (RMSE), or log loss | A fold differs from the median by at least 20% of that median. Use this relative difference only when the median is positive. |

For scores of 0.81, 0.82, 0.82, 0.83, and 0.76, the median is 0.82. The last fold differs by 0.06 and triggers investigation. These triggers select checks; use the findings below to decide whether to correct or rerun anything.

Lower the trigger when an established task requirement or the current decision depends on a smaller change, especially near a score's upper limit. If the median error is zero, inspect the cases producing nonzero errors. For other metrics, use the score change that would alter the current decision rather than applying these numerical values to a different scale.

When folds deliberately represent different sources or periods, check their planned coverage and boundaries below before interpreting differences. Do not use these numerical triggers to decide that such assignments are wrong. For ordinary folds without a triggered check or a known discrepancy, continue to **Interpret model performance**.

### Check computation, execution, and assignments

Start with the folds furthest from the median in either direction. First inspect saved predictions, scoring settings, and experiment records. Verify that predictions match the correct evaluation records and outcomes, and that scoring includes the intended records under the common metric and weights. Check that the model and data versions belong to the fold. Verify that training, preprocessing, early stopping, and checkpoint selection followed their planned rules. If fold-average metrics selected one common round, verify that every fold result uses that round, rather than each fold's individual best round. If the established procedure selects states separately within folds, check that rule instead of requiring equal round counts. [Experiment and data checks][data-analysis]

Next compare class and source counts and proportions across all folds, in both training and validation. Check independent-object counts as well as record counts. For random or stratified folds, verify that the assignment procedure supplied the intended coverage. For grouped or time-based evaluation, verify the required separation and time order. Resolve unknown boundaries through [group separation](../groups-time-and-unseen-entities/multiple-groups.md) or [time windows](../groups-time-and-unseen-entities/time-windows.md). Revise assignments when they fail those requirements. Different scores alone do not specify how to change the assignments. [Fold design][fold-design]

If a fold lacks a class needed by the metric, or too few independent objects carry an important class, read [fold construction](../validation-plan/cross-validation.md#construct-and-compare-folds). It explains when stratification or fewer folds can supply usable training and validation parts. Preserve required group and time boundaries. If the available data cannot support the assessment of that condition, obtain relevant independent cases before making a decision that depends on it. A narrower fold spread after reassignment does not add those missing cases. [Independent class-bearing images][sparse-folds], [Stratification][fold-design]

### Correct affected results

Use the confirmed finding to determine what must run again:

| Confirmed problem | Required correction and reevaluation |
| --- | --- |
| Saved predictions are correct, but their association with records or the scoring calculation is wrong. | Correct the association or calculation and recalculate the affected scores. Recalculation alone is sufficient when neither training duration nor checkpoint selection depended on these scores. |
| Prediction used the wrong model state, processed inputs, or prediction settings. | Generate the affected predictions again with the intended procedure, then score them. |
| Training used incorrect records, labels, computed features, or execution settings, or did not complete the planned procedure. | Correct the problem and rerun the affected fits, predictions, and scoring. |
| Fold assignments fail the intended coverage or separation requirements. | Correct the assignments and train and evaluate on the revised folds. Use the same revised assignments for candidate and reference. |

Trace corrections through every fold that used the affected information. A record evaluated in one fold usually trains models in other folds. Correcting its label or input can therefore require retraining those models as well as rescoring its validation result.

If affected predictions or scores controlled early stopping or checkpoint selection, recalculate the relevant metrics across training steps and reapply those rules. Reuse valid saved checkpoints when they supply the required result; resume or rerun training when the corrected procedure needs unavailable model states. When fold-average metrics select one common round, recompute that selection and report every fold at the newly selected round. A correction to one fold can therefore change which round is evaluated in the others. Update the aggregate after these dependencies are resolved. [Fold-average stopping][fold-stopping]

### Interpret model performance

Use results after correcting identified problems. If an execution or assignment problem remains unresolved, prediction inspection can help locate it, but the affected score cannot yet establish a model weakness.

Start with existing error and subgroup reports. When these leave the affected predictions or their independent-object support unclear, use [prediction comparison](prediction-comparison.md). Keep the fold identifier with each finding and reuse this analysis in candidate comparison. If folds represent successive periods and their order matters, add [period interpretation](prediction-comparison.md#interpret-results-across-evaluation-periods).

When a fold difference still needs explanation, examine both the affected validation cases and the training portion used for that fold. Check whether difficult input patterns occur more often in its validation data, whether predictions within the same identified conditions are worse, or both. Use the existing subgroup results and the metric's aggregation to judge how these differences contribute to the fold score. Class or source proportions alone do not establish the explanation. [Subgroup comparisons][data-analysis]

For conditions with worse predictions, inspect relevant examples and labels in the corresponding training portions. A condition concentrated in one validation fold can have few examples left for that model to learn from. Also compare original and processed validation inputs: preprocessing fitted separately in each fold can preserve different information even with identical settings. Missing training coverage or information lost in processing provides a specific explanation to examine. Both training and validation data change between folds, so a lower fold score alone does not distinguish these causes. [Fitting within folds][fold-fitting]

Use [training-progress analysis](training-progress.md#interpret-the-training-progress) when recorded metrics used for stopping or checkpoint selection still improve at the training limit, deteriorate during training, or otherwise leave an unexpectedly poor result unexplained. That procedure interprets the recorded trends and decides whether more training or a different training experiment is worthwhile.

When the next action depends on an explanation, take the affected errors, corresponding training coverage, and processing or training findings to [result explanation](explain-result-changes.md). It guides the choice of a remedy or a check that distinguishes remaining causes. When the findings already identify the problem to address, use [improvement-target selection](choose-improvement-target.md). For a candidate comparison, continue below with the same findings.

Keep assignments that meet the evaluation requirements. Test a proposed data or model change across all planned folds; rerun only affected computations when correcting a verified defect. Reuse unaffected reference results for the matching-fold comparison.

## Compare gains within the same folds

Use the results after any required corrections in [Read the fold results](#read-the-fold-results). Show candidate and reference scores and their difference in every completed matching fold, then calculate the overall gain with the established aggregation rule. Use the existing error findings to interpret a pattern that could change the decision; obtain missing prediction details through [prediction comparison](prediction-comparison.md).

Read the pattern of gains as follows:

| Observed comparison | Interpretation and action |
| --- | --- |
| Both models score lower on the same folds, but the candidate still performs better in each fold. | The absolute differences do not reverse the observed advantage. Use the aggregate benefit and regressions for candidate assessment. A weakness shared by both models remains a possible development target. |
| The overall gain comes mainly from one fold. | A condition concentrated in one fold may account for most of the gain. Use its importance to the task, the number of independent objects supporting the improvement, and regressions elsewhere in the development decision. If few objects represent that condition, use [candidate assessment](assess-improvements.md#combine-the-evidence-into-a-development-decision) to decide whether more evidence is worth obtaining before a costly commitment. |
| Some folds favor the candidate and others favor the reference. | If the improved and worsened conditions explain the reversals, use their benefits and losses in the task's tradeoff decision. If differences within the identified conditions remain unexplained and affect the choice, use [fold interpretation](#interpret-model-performance) to examine the corresponding training coverage, processing, and training records. |

An optional check can resolve whether the candidate's advantage depends on an already identified fold. Use it only when that fold supplies most of the gain, the choice depends on the remaining results, and existing reports do not answer the question. Keep models, predictions, and selected rounds fixed. Temporarily omit that fold's evaluation results and recompute the established aggregate for the remaining folds. If the remaining results lack cases needed by that calculation, report the missing coverage. Otherwise record whether the preferred model changes. Retain all completed folds in the reported comparison.

Bring the aggregate gain, important benefits and regressions, their independent-object support, and any unresolved explanation to the [development decision](assess-improvements.md#combine-the-evidence-into-a-development-decision). It determines whether to retain the candidate, accept a tradeoff, or obtain evidence before a costly commitment. Fold disagreement alone does not require new seeds or more folds.

[fold-design]: https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-with-stratification-based-on-class-labels
[sparse-folds]: https://www.kaggle.com/competitions/dstl-satellite-imagery-feature-detection/discussion/29829
[data-analysis]: https://developers.google.com/machine-learning/guides/good-data-analysis
[fold-fitting]: https://scikit-learn.org/stable/modules/cross_validation.html
[fold-stopping]: https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.cv
