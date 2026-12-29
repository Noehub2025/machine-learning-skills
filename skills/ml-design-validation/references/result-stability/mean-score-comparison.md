# Assess Mean Scores and Errors

Use this calculation for the required statistical assessment. Establish the data uses, independent cases, comparison direction, and confidence or significance level through [statistical assessment](statistical-assessment.md#define-the-required-statistical-assessment) before interpreting its output.

## Compare mean per-case scores or errors

Use this section when the comparison metric is the arithmetic mean of equally weighted scores or errors from independent cases. For mean absolute error (MAE), mean squared error (MSE), or log loss, calculate each model's error on each case.

Some metrics first score a set of predictions together, then average these scores across evaluation examples. For example, retrieval mean average precision (MAP) averages the average precision (AP) calculated for each query's ranked list. Use the scores being averaged: one AP value per query in this example. Pair the two models' values for the same evaluation case. [Empirical evaluation of mean-score comparisons][mean-score-practice]

For mean-score comparisons with at least 30 independent evaluation cases, use a **paired t test** as the practical default. This starting recommendation does not require a separate normality test or distribution plot. [Sample-size guidance][t-start], [Practical t-test conditions][t-practice]

For the t procedure, supply the two lists in matching case order to [SciPy's paired t test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_rel.html). Put candidate scores first for a higher-is-better metric, or reference errors first for a lower-is-better metric. The returned difference then measures improvement. Use the two-sided alternative by default; a prespecified one-sided claim that the candidate improves performance uses the first mean greater than the second. Obtain the p-value and request the difference interval at the selected confidence level. Apply [comparison interpretation](statistical-assessment.md#interpret-tests-and-intervals-for-a-model-comparison). [Paired comparisons][paired-t]

If earlier analysis has already established clearly skewed paired differences, use [paired bootstrap](bootstrap-intervals.md#estimate-a-score-or-model-difference-with-bootstrap) to estimate an interval for the same mean difference. [Mean intervals for non-normal data][mean-intervals]

With fewer than 30 pairs, inspect the differences. Use the t procedure only when they are approximately normal without influential extremes. [Practical t-test conditions][t-practice]

If these small-sample conditions cannot be established, or existing error analysis shows that one or two cases account for most of the gain, report the observed scores, mean difference, and which cases support it. Retain genuine extreme cases. State that these data do not support the selected significance procedure. Use [additional-evaluation guidance](additional-evaluation-cases.md#decide-whether-to-collect-more-evaluation-cases) if a statistical conclusion is still needed; more bootstrap repetitions do not supply independent cases. [Small-sample bootstrap limitations][bootstrap-limits]

For acceptance of one model's mean error or score, apply the same default and conditional exceptions to its per-case values rather than paired differences. Use a [one-sample t procedure](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_1samp.html), supplying those values and the required limit. A minimum-score requirement uses the greater alternative and its lower confidence bound; a maximum-error requirement uses the less alternative and its upper bound. Request the selected confidence level, or both endpoints when the protocol requires a two-sided interval, then apply the [acceptance rule](statistical-assessment.md#interpret-an-interval-against-a-task-limit). Unequal weights, related records, or a nonlinear transformation after averaging require [bootstrap](bootstrap-intervals.md#estimate-a-score-or-model-difference-with-bootstrap) or the evaluator's interval method for that calculation and sampling design.

[paired-t]: https://www.itl.nist.gov/div898/handbook/prc/section3/prc311.htm
[mean-score-practice]: https://julian-urbano.info/files/publications/076-statistical-significance-testing-information-retrieval-empirical-analysis-type-i-type-ii-type-iii-errors.pdf
[t-start]: https://openstax.org/books/statistics/pages/10-chapter-review
[t-practice]: https://support.minitab.com/en-us/minitab/help-and-how-to/statistics/basic-statistics/how-to/paired-t/before-you-start/data-considerations/
[mean-intervals]: https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/conflimi.htm
[bootstrap-limits]: https://bootbca.r-forge.r-project.org/manual/BCa.html
