# Choose and Interpret a Statistical Assessment

Use this guidance when performance acceptance explicitly requires statistical evidence, or an academic paper, research report, or evaluation report requires a significance test or confidence interval. It assesses finite-sample uncertainty for selected fitted models. A request to describe observed scores alone does not require these procedures. Follow the [data-use requirements for final assessment](../../SKILL.md#keep-final-assessment-independent).

For a question about retraining, use [training randomness](training-randomness.md) only under its low-cost conditions. For missing populations or changed use conditions, establish [evaluation coverage](../validation-plan/test-allocation-and-coverage.md#check-the-resulting-evaluation); a sample interval cannot supply evidence about an unrepresented population.

## Define the required statistical assessment

For performance acceptance, identify the required metric and minimum score or maximum error. Agree on the confidence level, then use the [acceptance rule](#interpret-an-interval-against-a-task-limit) to choose the bound and judge the result. A performance limit alone does not require a statistical procedure. [Performance acceptance][acceptance]

When an academic paper, research report, or evaluation report requires a significance test or a confidence interval for a model difference, identify the metric, the two selected models, and which outputs the report requires. A test assesses a stated hypothesis, usually equal performance; an interval estimates the difference and its precision. Some methods provide both. For a single research comparison without a specified convention, start with a two-sided test at significance level 0.05 and a 95% interval when one is required. Set the direction and level before examining the result. [Research reporting requirements][research-reporting], [Test selection in applied research][test-selection]

Compare predictions for the same evaluation inputs with the same outcomes and scoring rules. Read the evaluator's calculation to determine whether it averages separate case scores or calculates one score from pooled counts, rankings, or complete outputs. Select the method for that calculation.

Use the sampling plan and object identifiers to establish which cases were sampled independently. The ordinary t, McNemar, and DeLong procedures linked here assume independence between evaluated cases. Obtain relevant evaluation cases when the population required by the claim is missing.

Cross-validation uses models fitted on overlapping training sets. Out-of-bag predictions share trees and training records. The fixed-model tests and bootstrap procedures linked here do not account for this dependence. For an assessment of selected fitted models, use predictions on a holdout that meets the data-use requirements above. If the required statistical conclusion concerns the cross-validation or out-of-bag estimate itself, obtain a procedure that accounts for its shared training data. Keep that conclusion unresolved until a suitable procedure is established; do not apply an ordinary paired t test to overlapping-fold scores or independently resample their pooled predictions. [Bengio and Grandvalet, 2004][cv-variance], [Bates, Hastie, and Tibshirani, 2024][cv-target]

Select the calculation from the requested conclusion and the metric:

| Metric calculation | One model's performance acceptance | Comparison of two models on the same cases |
| --- | --- | --- |
| Accuracy, recall, or an error rate from equally weighted independent cases | [Outcome-count bounds](performance-acceptance.md#check-accuracy-recall-or-an-error-rate-against-a-requirement). | For accuracy, or recall at fixed thresholds on common actual positives, use [McNemar comparison](classification-comparison.md#compare-classification-correctness-on-the-same-cases). |
| Equally weighted average of numerical errors, or scores calculated separately for each input | [Mean-score assessment](mean-score-comparison.md#compare-mean-per-case-scores-or-errors). | [Paired mean-score comparison](mean-score-comparison.md#compare-mean-per-case-scores-or-errors). |
| Full binary area under the receiver operating characteristic curve (AUROC) | [DeLong assessment](auroc-comparison.md#compare-full-binary-auroc). | [Paired DeLong comparison](auroc-comparison.md#compare-full-binary-auroc). |
| Score calculated from pooled counts or complete outputs, such as pooled F1 | [Bootstrap interval](bootstrap-intervals.md#estimate-a-score-or-model-difference-with-bootstrap). | [Complete-result tests](paired-resampling-tests.md#test-a-metric-calculated-from-complete-results); add [bootstrap](bootstrap-intervals.md#estimate-a-score-or-model-difference-with-bootstrap) if a difference interval is required. |

For an interval with unequal weights or related records, read [bootstrap](bootstrap-intervals.md#estimate-a-score-or-model-difference-with-bootstrap) to check how many independent cases or objects support the estimate and establish the sampling arrangement and weighted calculation. Follow the selected method's applicability and output checks before using its acceptance or model-comparison interpretation. Read bootstrap diagnostics only when resamples cannot be scored or all produce the same result.

## Interpret an interval against a task limit

Use this section only when acceptance requires statistical evidence that a model meets a minimum score or maximum error. Choose the bound from that requirement, calculate it at the agreed confidence level, and compare it with the limit:

| Acceptance requirement | Bound to calculate | Condition for statistical acceptance |
| --- | --- | --- |
| Accuracy, recall, or another score must reach a minimum. | A one-sided lower confidence bound, because the concern is that performance may be below the minimum. | The lower bound must be at least the required minimum. |
| An error rate or another error measure must not exceed a maximum. | A one-sided upper confidence bound, because the concern is that error may exceed the maximum. | The upper bound must be no greater than the allowed maximum. |

If the acceptance protocol requires a two-sided interval, calculate that interval at its specified confidence level. Apply the minimum-score rule to its lower endpoint or the maximum-error rule to its upper endpoint. Use strict inequalities when the requirement excludes equality. [NIST engineering statistics handbook][proportions], [Applied performance acceptance][acceptance]

If the bound does not meet the acceptance condition, withhold statistical acceptance even when the observed score meets the limit. Report the observed performance and bound together.

A required two-sided interval can also support a conclusion that performance misses the requirement: its upper endpoint is below the minimum score, or its lower endpoint is above the maximum error. If the interval crosses the limit, it supports neither conclusion.

Use [additional-evaluation guidance](additional-evaluation-cases.md#decide-whether-to-collect-more-evaluation-cases) when deciding whether to collect more cases or improve the model after acceptance was not established.


## Interpret tests and intervals for a model comparison

Report both model scores and their difference in the metric's units. Identify which sign means improvement. For a two-sided test of equal performance, a p-value below the selected significance level supports a difference; use the observed score direction to identify improvement or deterioration. Otherwise, report that the test did not establish a difference. A valid nonsignificant result completes the requested test. Report the observed gain or loss alongside it rather than concluding equal performance.

For a one-sided test specified before the comparison, a p-value below the selected level supports the stated direction. Otherwise, that directional claim remains unestablished. Use the result from the prespecified direction in the report.

For an interval on the difference, an interval wholly on the improvement side of zero supports a gain; one wholly on the deterioration side supports a loss. An interval containing zero leaves the direction unresolved. Report its endpoints so the reader can see the sizes of gain and loss still compatible with the calculation. Use the interval for the paired difference rather than judging overlap between two separate model intervals.

If the report makes several significance claims across models, metrics, or subgroups, define those comparisons together before testing. Use the study's multiple-testing procedure, or Holm's correction as a general starting method for that set of claims. Judge the adjusted p-values at the selected level and report all planned comparisons. Unadjusted pairwise intervals remain estimates for individual comparisons. [Multiple-testing correction](https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html)

Record the method, confidence or significance level, evaluated case and independent-group counts, and any resampling count. State that this assessment concerns the selected models on the represented population. If these results also guide candidate retention, use their observed size and uncertainty with regressions and cost in [candidate assessment](assess-improvements.md#assess-a-candidate-change). Read [additional-evaluation guidance](additional-evaluation-cases.md#decide-whether-to-collect-more-evaluation-cases) only when limited precision or an unsupported calculation still prevents a needed decision.

[cv-variance]: https://www.jmlr.org/papers/v5/grandvalet04a.html
[cv-target]: https://arxiv.org/abs/2104.00673
[acceptance]: https://www.nature.com/articles/s41591-024-03301-2
[research-reporting]: https://neurips.cc/public/guides/PaperChecklist
[test-selection]: https://aclanthology.org/P18-1128/

[proportions]: https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm
