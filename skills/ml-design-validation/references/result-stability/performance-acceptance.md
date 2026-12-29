# Assess Accuracy, Recall, or an Error Rate Against a Requirement

Use this procedure when statistical acceptance requires evidence that one fixed model meets a specified performance limit. Follow the [final-assessment data requirements](../../SKILL.md#keep-final-assessment-independent). Agree on the confidence level and required bound before calculating. The count-based method below needs independent, equally weighted outcomes; use the shared statistical guidance to interpret the calculated bound.

## Check accuracy, recall, or an error rate against a requirement

Use this calculation when statistical acceptance requires evidence that one model meets a minimum accuracy or recall, or a maximum error rate. Obtain the counts used by the required metric:

| Required metric | Outcome count \(k\) | Evaluated count \(n\) |
| --- | --- | --- |
| Accuracy | Correct predictions | All evaluated cases |
| Recall | Correctly identified positives | All actual positives |
| Overall error rate | Incorrect predictions | All evaluated cases |

For an error rate restricted to particular cases, count only those cases in \(n\) and the specified errors among them in \(k\). For example, a false-positive rate uses actual negatives as its denominator. The observed value is \(\frac{k}{n}\), with \(n>0\). Each counted case must supply one outcome: correct or incorrect, detected or missed, or the specified error present or absent.

Check the sampling design before choosing a binomial interval. The counted cases must have equal weight and independent outcomes with a common event probability. If the metric gives cases different weights or includes related records from the same object, use the [bootstrap procedure](bootstrap-intervals.md#estimate-a-score-or-model-difference-with-bootstrap), which preserves the applicable weights and sample relationships.

For these count-based checks, start with the **Wilson score confidence interval**. It calculates confidence bounds for accuracy, recall, or an error rate from the observed counts and works well across a wide range of sample sizes and rates. Use a different method when the acceptance protocol names it explicitly. [NIST engineering statistics handbook][proportions]

Choose the lower or upper bound from [the acceptance requirement](statistical-assessment.md#interpret-an-interval-against-a-task-limit). Supply \(k\), \(n\), the selected method, confidence level, and bound type to an implementation such as [statsmodels' function for calculating confidence intervals for proportions](https://www.statsmodels.org/stable/generated/statsmodels.stats.proportion.proportion_confint.html). If it requests a significance level \(\alpha\), use \(\alpha=1-c\), where \(c\) is the confidence level expressed between zero and one. For 95% confidence, \(c=0.95\) and \(\alpha=0.05\).

Apply the linked acceptance rule to the result. Report the counts, observed value, method, confidence level, bound or interval, and acceptance conclusion together.


[proportions]: https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm
[acceptance]: https://www.nature.com/articles/s41591-024-03301-2
