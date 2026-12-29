# Compare Classification Correctness

Use this calculation for the required statistical assessment. Establish the data uses, independent cases, comparison direction, and confidence or significance level through [statistical assessment](statistical-assessment.md#define-the-required-statistical-assessment) before interpreting its output.

## Compare classification correctness on the same cases

When an academic paper or evaluation report compares two fixed classifiers, use **McNemar's test** if it requires a significance test for their classification accuracy. Accuracy is the proportion of evaluation cases predicted correctly; the test assesses whether the difference between the models is statistically significant. To determine whether one model meets a required performance limit, use [one-model acceptance](performance-acceptance.md#check-accuracy-recall-or-an-error-rate-against-a-requirement).

Evaluate both models on the same independent, equally weighted cases. This applies to binary and multiclass classification: record each model's prediction as correct or incorrect. Keep thresholds and other decision rules as selected before this comparison. [Classifier comparisons][classifier-tests]

Build a two-by-two table: both correct, only the candidate correct, only the reference correct, and both incorrect. The two disagreement counts determine the test. For the default two-sided comparison, start with the exact McNemar calculation in [statsmodels](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html); it avoids relying on a large number of disagreements. Report both accuracies, their difference, the disagreement counts, and the p-value. Use [comparison interpretation](statistical-assessment.md#interpret-tests-and-intervals-for-a-model-comparison).

For a prespecified one-sided test or a required difference interval, use [exact2x2's McNemar procedure with a compatible paired-proportion interval](https://search.r-project.org/CRAN/refmans/exact2x2/html/mcnemarExactDP.html). Supply the count only the candidate gets right, the total disagreement count, and the total evaluated count. Specify zero as the difference under the null hypothesis and the selected confidence level. The difference is candidate accuracy minus reference accuracy; a one-sided improvement claim therefore uses the greater alternative. The implementation returns the observed difference, p-value, and interval.

For recall at fixed thresholds, apply the same comparison only to the common set of actual positives. For a false-positive rate, use actual negatives and count false positives as the event instead of correct predictions. The difference then measures candidate minus reference false-positive rate, so a one-sided improvement claim uses the less alternative. Precision has different denominators when the models flag different cases; use the metric's [resampling comparison](paired-resampling-tests.md#test-a-metric-calculated-from-complete-results) instead.

[classifier-tests]: https://rasbt.github.io/mlxtend/user_guide/evaluate/mcnemar/
