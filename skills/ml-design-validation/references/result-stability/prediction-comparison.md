# Identify the Predictions Behind the Result

Use this workflow to connect a reported score to the predictions that improved or failed, the objects and conditions supporting that finding, and its consequences for the task. Start with saved predictions and reports under the established [evaluation and comparison requirements](../../SKILL.md#establish-what-the-results-represent). The workflow applies to holdout, cross-validation, and out-of-bag results. Its findings support candidate selection or identify the problem that needs further explanation.

## 1. Define the question and the results to compare

Identify what the reports leave unresolved: which predictions improved or failed, how widely the pattern appears, or what the errors mean for the task. For candidate retention, carry forward the question from the [initial judgment of benefit and cost](assess-improvements.md#make-an-initial-judgment-of-benefit-and-cost). For a result investigation, start from the score difference or error pattern being explained. Use that question to select the reports and cases to examine.

When training-progress analysis calls this workflow, identify the checkpoints and selection records being examined. Use prediction changes to explain the selection-metric trend and choose the next training action. Keep these findings labeled as selection-data analysis. Candidate retention uses the [established evaluation method](../../SKILL.md#use-the-assigned-evaluation-data), including separate comparison data for a fixed holdout and the existing fold-average procedure when applicable.

Use the established final-answer definition, reference answers, matching rules, and aggregation throughout this analysis. For classification, reuse saved class meanings and label mappings; recover missing ones from the dataset documentation or evaluator. Use subgroup definitions from the evaluation plan or saved evaluator. Resolve undefined final answers through [result definitions](../metrics-and-subgroups/define-and-verify-evaluation.md#define-the-final-result-and-its-errors), and unresolved prediction-to-reference correspondence through [item matching](../metrics-and-subgroups/item-matching.md). If it is unclear whether parts, inputs, or objects should count equally, use [prediction-unit weighting](../metrics-and-subgroups/aggregation.md#score-the-intended-prediction-unit). For sets of returned items, resolve averaging input scores versus pooling item counts through [result-set aggregation](../metrics-and-subgroups/aggregation.md#aggregate-result-sets). Missing subgroup definitions or reports need [subgroup checks](../metrics-and-subgroups/subgroup-checks.md). Preserve fold and condition labels when the comparison spans several folds, periods, or sources.

Different model mechanisms can produce comparable final answers while using different internal outputs, losses, or confidence values. Interpret those internal quantities within each model unless their meanings and prediction conditions match.

## 2. Locate improvements and regressions

Use the existing metric and class or subgroup reports to locate gains and losses relevant to the question. For two models, read candidate and reference results together. Start with the largest differences and errors with serious consequences for the task. Use the applicable metric details below to distinguish benefits and losses combined in the reported score. [Metric reports and model comparison][metric-reports]

For ratios calculated from pooled counts, compare the counts in the numerator and denominator. For precision, recall, and F-scores, examine correctly returned targets, false predictions, and missed targets together. Use the evaluator's class or matching reports to determine whether the gain comes from recovering more targets, making fewer false predictions, or accepting more of one error type to reduce another. Preserve the original pooling and class weighting. [Counts and matched results][matched-results]

For area under the receiver operating characteristic curve (AUROC), compare recall at the same false-positive rate. For area under the precision–recall curve (PR-AUC) or average precision (AP), compare precision at the same recall. These curve comparisons locate ranges where the candidate improved or worsened. [Receiver operating characteristic curves][curve-decisions], [Precision–recall curves][precision-recall]

If use requires a selected decision threshold or error-rate limit, examine performance under that rule alongside the curve. Keep each model's selected threshold fixed when comparing its class decisions. A higher AUROC, PR-AUC, or AP can coexist with worse decisions at that threshold. [Threshold reports][metric-reports]

When the metric scores a ranked result for each input, use the per-input scores to locate gains and losses. Compare which items were returned, their relevance, and their positions within those results. Preserve the original evaluation pool and ranking cutoff. Each model's returned list can differ; evaluate each complete list under the established rule. [Ranking evaluation details][ranking-reports]

For other combined metrics, use the documented calculation to identify which error totals, normalization quantities, penalties, or relationships account for the change.

Use the reports' prediction details to identify corrected errors, newly introduced errors, and increases or decreases in measured error. Recover missing details from saved predictions with the established evaluator. Identify the input and affected answer or scored part for each finding. Include predictions that changed but remain incorrect, because their error types or consequences can differ. For one model, locate the incorrect answers or measured errors behind the reported weakness.

## 3. Check the distribution and support of the findings

Group the errors and changes from step 2 by the relevant class or input condition. For two models, keep corrected or reduced errors separate from introduced or increased errors, so their balance remains visible. Count the affected scored answers or parts and distinct inputs, alongside the total evaluated counts for each group. An input can contain several change types even when its total score is unchanged; count it once in the overall number of affected inputs.

Use the sample relationships in the evaluation plan to count distinct objects or events behind each finding and among all cases evaluated for the same classes or conditions. Check whether the affected records span different objects or mainly belong to the same few. For two models, compare this distribution for corrections and regressions. Keep overlapping subgroup counts separate because the same input can belong to several subgroups. [Field and Welsh, 2007][clusters]

When comparing models with a metric that averages separately calculated scores or errors, aggregate the improvements and regressions by object using the evaluation's original weights. Compare both totals and their net effect. This distinguishes gains spread across objects from many small changes outweighed by a few large ones. For one model, locate the largest weighted errors or low-scoring answers with substantial evaluation weight.

For other metrics, follow how the evaluator combines the results identified in step 2. Use its counts, matches, penalties, or ranking relationships to locate objects whose predictions contribute to the reported errors. For two models, examine where those outcomes improve or worsen. Compare the metric and those underlying results within the relevant classes or conditions. Preserve complete scored answers, candidate pools, and the original aggregation. These reports identify which patterns support the gain without treating every changed prediction as an equal contribution.

Report whether the favorable change extends across the evaluated objects and conditions, is concentrated in a particular condition, or depends mainly on a few objects. Include the regressions that offset it and the relevant evaluation counts. For one model, report the corresponding distribution of its weaknesses.

### Interpret results across evaluation periods

Use this section when the established evaluation reports successive periods and the decision depends on recent performance or whether an improvement persists across periods. Resolve undefined periods, prediction schedules, or label availability through [time-based evaluation](../groups-time-and-unseen-entities/time-windows.md). Read period scores in chronological order with their class, event, and independent-object counts. For candidate comparisons, compare both methods on the same cases within each period, following the planned fitting and update rules. Keep the period results beside the established overall score. [Comparison across evaluation periods][period-comparison]

Use the existing error and subgroup reports to locate weaknesses that recur across periods, appear in recent periods, or occur only in one. Identify the affected error types and input conditions. For each affected condition, compare its share of evaluated cases and the model's errors within it across periods. This shows whether the weakness accompanies a different mix of cases, worse predictions within a condition, or both. When choosing a remedy depends on why that pattern appeared, take the pattern and relevant collection or experiment records to [result explanation](explain-result-changes.md). [Interpreting time patterns][data-analysis]

When the model will be used in the next period, include unresolved recent weaknesses in the development decision even if earlier results improve the overall score. If a required period is missing, use [evaluation coverage](../validation-plan/test-allocation-and-coverage.md#check-the-resulting-evaluation) before judging performance in it.

### Optionally check dependence on an identified object

Use this check only when prediction analysis identifies an object that accounts for much of a holdout gain, the choice depends on whether the gain persists without it, and the existing contribution results do not answer that question.

Keep both models and their saved predictions fixed. Temporarily exclude that object's records from scoring and recompute both scores using the established scoring and weighting rules. Exclude all related records of that object together, preserving complete scored answers. If several objects were identified, check each separately.

If omission removes a class or other cases required to calculate the metric, report what is missing; this check cannot determine the remaining model advantage. Otherwise, record the score difference before and after omission and whether the preferred model changes. Keep the full holdout result as the reported comparison. Take these findings and the supporting object counts to the [development decision](assess-improvements.md#combine-the-evidence-into-a-development-decision). This is an influence check, not an estimate of uncertainty across evaluation samples.

## 4. Inspect complete cases when their consequences remain unclear

Inspect selected cases when the reports do not explain what the model got wrong or how the error affects the task, and that information could change the next action. Also inspect cases when relevant subgroup membership must be identified from the input content.

Select from the errors or prediction changes identified in step 2, within the classes or conditions examined in step 3. When an answer has separately scored parts, select the affected parts. For class decisions, start with fifteen corrected and fifteen newly introduced errors. For each group of fifteen, start with five high-confidence errors, five cases near the decision boundary, and five randomly selected cases. Use the reference model's probabilities for corrected errors and the candidate's probabilities for newly introduced errors. The selections below expose different error patterns for inspection. [Google, example selection][case-sampling]

| Cases | How to select them | What to examine |
| --- | --- | --- |
| High-confidence errors | Select the errors with the highest probability assigned to the incorrect predicted class. | Identify what the model confuses or overlooks despite strongly favoring its wrong answer, and the consequences of that error. |
| Near the decision boundary | For binary or per-label decisions, select cases closest to that model's applied probability threshold, which need not be 0.5. When multiclass decisions select the highest-probability class, use cases with the smallest gap between the two highest class probabilities. | Check how close the correct class is to being selected and what that change would mean for the task. For two models, examine whether small probability changes account for the corrected and introduced errors. |
| Random cases | Randomly select from the remaining cases in each corrected or newly introduced group. Cover the important classes or subgroups identified for the question. | Look for error types missed by selecting only extreme probabilities or boundary cases. |

Use probabilities for the classification decision being inspected. If saved probabilities describe internal steps used to construct the answer, they cannot directly supply the class probabilities for that final decision. Recover suitable probabilities from the same evaluated model and inputs when practical; otherwise use random selection within the relevant classes or subgroups. For one classifier, apply the same selection to an initial fifteen errors. Select each error only once across the three categories, filling any category shortfall with other unselected errors from the same group.

For numerical errors, start with ten of the largest reductions and ten of the largest increases. For other final answers, start with ten changes that correct or reduce an error and ten that introduce or increase an error. For one model, select an initial ten errors within the types or conditions being investigated, prioritizing large errors when their magnitudes are measured.

Add predictions that changed but remain incorrect to the inspection sample when their consequences could affect the choice.

Use all available errors or changes when a group contains fewer than its starting count. Increase the share of cases from error types or boundary decisions that remain unclear. Use smaller batches when each case is expensive to review. Inspect more only when the remaining question could change the decision and answering it would justify the added review cost.

Inspect the selected errors or changes from each input together, alongside the original input, observed outcome or reference answer, and each model's complete prediction. Record what this inspection establishes about the error types or consequences left unclear by the reports. [Google, changed predictions][changed-predictions]

When inspection reveals a new error pattern, define the observable properties that identify it. If existing fields or evaluator results can identify it reliably, count it across the relevant evaluation data and update step 3. Include both corrections and newly introduced errors when judging a candidate.

If recognizing the pattern requires manual judgment, report what was found within the reviewed cases. When its frequency could change the decision, identify which inputs or scored answers that decision concerns, then draw an additional random sample from that set. Record how many were reviewed and how many showed the pattern. Use this sample to estimate frequency within the specified set. Keep that estimate separate from the targeted inspection results: high-confidence and boundary selections deliberately favor particular cases.

## 5. Return the findings to the original question

Summarize the measured benefit or weakness, accompanying regressions, and the distribution established in step 3. Include the supporting counts and any error consequences or unmet task requirements established by inspection. Distinguish findings counted across evaluation data from patterns found only in the reviewed sample.

Return findings to the question that triggered this analysis. A fold investigation uses the errors and supporting conditions with their fold identifiers in [fold interpretation](cross-validation-results.md#interpret-model-performance), where they are related to the corresponding training data. A checkpoint investigation returns to the [training-progress assessment](training-progress.md#interpret-the-training-progress). For a local/external disagreement, use the findings to [check the proposed explanation](local-external-disagreement.md#check-whether-the-differences-explain-the-evaluation-results) within the evaluation being investigated.

For candidate retention, use these findings with recorded costs and priorities to [retain the change, keep the reference, or identify needed evidence](assess-improvements.md#combine-the-evidence-into-a-development-decision). When the task asks what to improve next, use [improvement-target selection](choose-improvement-target.md). No additional cause investigation is needed when the evidence settles that decision.

When choosing the next change depends on why the errors occurred, use [result explanation](explain-result-changes.md). Carry forward the observed error pattern, affected input characteristics or conditions, and any related input, processing, or experiment records already examined. State which unresolved explanation would change the proposed action. Keep suspected causes separate from the prediction changes and data differences actually observed.

[case-sampling]: https://developers.google.com/machine-learning/guides/good-data-analysis#look-at-examples
[changed-predictions]: https://developers.google.com/machine-learning/guides/rules-of-ml#rule_24_measure_the_delta_between_models
[clusters]: https://bemlar.ism.ac.jp/zhuang/Refs/Refs/field2007jrssb.pdf
[metric-reports]: https://www.tensorflow.org/tfx/model_analysis/metrics
[matched-results]: https://docs.voxel51.com/user_guide/evaluation/detections.html
[ranking-reports]: https://www.elastic.co/docs/reference/elasticsearch/rest-apis/search-rank-eval
[curve-decisions]: https://developers.google.com/machine-learning/crash-course/classification/roc-and-auc
[precision-recall]: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html
[period-comparison]: https://www.kaggle.com/c/m5-forecasting-uncertainty/discussion/163219
[data-analysis]: https://developers.google.com/machine-learning/guides/good-data-analysis
