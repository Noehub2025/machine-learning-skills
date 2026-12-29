# Evaluate Prediction Intervals

Use this guidance to evaluate the coverage, width, and errors of predicted ranges for individual outcomes. Observed coverage measures the supplied predictions on the evaluated population. A claimed coverage guarantee under other conditions requires the construction and assumptions that support that guarantee; a confidence interval for observed coverage cannot supply them. When a required construction or its applicability remains unresolved by existing guidance, use [adaptation](../adapt-validation-to-new-conditions.md) to resolve that question before claiming a guarantee.

## Score prediction intervals

Use a prediction interval when planning needs both ends of a plausible range for an individual outcome. For a delivery, a customer needs an arrival window to decide when to be available. A single upper bound answers when the delivery should arrive by, but does not say when the customer should start waiting. A confidence interval for mean travel time describes uncertainty about the mean, not a window for an individual delivery.

Compare intervals on both coverage and width. Coverage is the fraction of observed outcomes inside their predicted ranges; width says how broad those ranges are. Broad arrival windows are easy to satisfy but require long waits. Narrow windows that frequently miss arrivals are unreliable. An interval score combines width with a penalty for how far observations fall outside the interval. [Bracher et al., 2021][intervals]

Report coverage and width alongside the score. If a minimum coverage is mandatory, check that requirement before preferring a narrower interval, and check required populations separately. A better interval score alone does not enforce a coverage minimum.

Set coverage from the acceptable fraction of outcomes outside the range before comparing models; \(\alpha\) is that fraction. For central 90% coverage, set \(\alpha=0.1\) and use the 0.05 and 0.95 quantiles, leaving 5% in each tail. For central 95% coverage, use \(\alpha=0.05\) and the 0.025 and 0.975 quantiles. An upper 90th-percentile prediction alone is a one-sided bound, not a central 90% interval.

For a central \(1-\alpha\) interval \([l,u]\), the lower endpoint \(l\) predicts the \(\frac{\alpha}{2}\) quantile; the upper endpoint \(u\) predicts the \(1-\frac{\alpha}{2}\) quantile. For observed outcome \(y\), calculate

\[
\mathrm{IS}_\alpha(l,u;y)=(u-l)+\frac{2}{\alpha}(l-y)I(y<l)+\frac{2}{\alpha}(y-u)I(y>u).
\]

Here \(0<\alpha<1\), and \(I(A)\) is one if \(A\) is true, zero otherwise. The score always includes interval width. For an outcome outside the interval, add its distance to the nearer endpoint multiplied by \(2/\alpha\). Average over cases; lower is better. Reject reversed endpoints rather than reporting a negative width. For \(n\) cases with intervals \([l_i,u_i]\) and outcomes \(y_i\):

\[
\text{coverage}=\frac{1}{n}\sum_{i=1}^{n} I(l_i\le y_i\le u_i),\qquad
\text{mean width}=\frac{1}{n}\sum_{i=1}^{n}(u_i-l_i).
\]

[intervals]: https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1008618
