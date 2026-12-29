# Assess Full Binary AUROC

Use this calculation for the required statistical assessment. Establish the data uses, independent cases, comparison direction, and confidence or significance level through [statistical assessment](statistical-assessment.md#define-the-required-statistical-assessment) before interpreting its output.

## Compare full binary AUROC

Use the **paired DeLong method** to compare the area under the receiver operating characteristic curve (AUROC) for two models evaluated on the same independent cases. This route covers the ordinary full curve for one binary outcome, with both classes represented. DeLong accounts for the correlation between the two scores produced for each case. [DeLong et al., 1988][delong]

Supply the common labels and aligned continuous prediction scores to [pROC's paired comparison](https://search.r-project.org/CRAN/refmans/pROC/html/roc.test.html), with the candidate curve first. Specify the same positive class and score direction for both models. Request DeLong with the two-sided alternative by default, or greater for a prespecified claim that the candidate has higher AUROC. It returns the two AUROC values, a p-value, and the candidate-minus-reference interval at the selected confidence level.

For one model's full AUROC acceptance requirement, [pROC's AUROC interval](https://search.r-project.org/CRAN/refmans/pROC/html/ci.auc.html) also supports DeLong estimation. It returns a two-sided interval. For a one-sided 95% bound, request its equal-tailed 90% interval and use the required endpoint. Retain a two-sided 95% interval when that is what the protocol requires.

Inspect the returned warnings and interval before judging the result. When a model's sample AUROC is 1, its DeLong interval is [1, 1]. This reflects perfect ordering in the observed sample; it does not establish perfect ordering in the population. Do not use that interval to confirm acceptance. Ordinary bootstrap repeats the same perfect ordering and does not repair this limitation. [pROC's perfect-AUROC warning][auc-limits]

A comparison with zero estimated variance or an undefined test result also needs investigation before statistical interpretation. Report the observed AUROC values, their difference, and class counts; if both models rank all observed positives ahead of all negatives, report no observed AUROC difference. Keep any required acceptance or significance conclusion unresolved when the calculation cannot support it. Seek a method justified for that observed result and sampling design, or use [additional-evaluation guidance](additional-evaluation-cases.md#decide-whether-to-collect-more-evaluation-cases) when further independent cases could resolve the requirement. For usable outputs, apply [comparison interpretation](statistical-assessment.md#interpret-tests-and-intervals-for-a-model-comparison) or the [acceptance rule](statistical-assessment.md#interpret-an-interval-against-a-task-limit).

For partial curves, smoothed curves, or averages across multiple classes, use an implementation that supports that exact calculation. pROC uses bootstrap for partial or smoothed AUROC comparisons; that test returns a p-value but does not return a difference interval. If an interval is required, use the [paired bootstrap procedure](bootstrap-intervals.md#estimate-a-score-or-model-difference-with-bootstrap) for the specified score. Related records require whole-group sampling as described there.

[auc-limits]: https://search.r-project.org/CRAN/refmans/pROC/html/var.html
[delong]: https://pubmed.ncbi.nlm.nih.gov/3203132/
