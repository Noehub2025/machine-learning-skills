# Evaluate Classification Under Error and Capacity Limits

Use this guidance when the task limits false alerts, missed positives, or the number of cases acted on. Establish the required limit before choosing a cutoff or a curve summary.

## Precision and recall requirements

Use **Recall@Precision** when positive predictions must have a minimum precision and the aim is to find as many actual positives as possible. Use **Precision@Recall** when a minimum fraction of actual positives must be found and the aim is to make positive predictions as reliable as possible.

At threshold \(t\), precision \(P(t)\) is the fraction of positive predictions that are correct; recall \(R(t)\) is the fraction of actual positives found. Let \(\mathcal T\) contain the thresholds to evaluate, \(p_0\) be the required minimum precision, and \(r_0\) the required minimum recall. Calculate

\[
\mathrm{Recall@Precision}(p_0)
=\max_{\substack{t\in\mathcal T\\P(t)\ge p_0}}R(t),
\qquad
\mathrm{Precision@Recall}(r_0)
=\max_{\substack{t\in\mathcal T\\R(t)\ge r_0}}P(t).
\]

Higher is better for both. Set \(p_0\) to one minus the maximum acceptable fraction of false alerts among all alerts. Set \(r_0\) to one minus the maximum acceptable fraction of missed cases among actual positives. For example, Recall@Precision=0.90 keeps thresholds with precision at least 90% and takes the largest recall. Precision@Recall=0.95 keeps thresholds with recall at least 95% and takes the largest precision. The "=" notation names a minimum, not exact equality. Fix the requirement before comparing candidates. [Recall at precision](https://www.tensorflow.org/api_docs/python/tf/keras/metrics/RecallAtPrecision), [Precision at recall](https://www.tensorflow.org/api_docs/python/tf/keras/metrics/PrecisionAtRecall)

Preserve the evaluator's threshold grid, interpolation, and undefined-value rules. Without a prescribed grid, use distinct score values, keeping ties together. Do not treat an empty set of positive predictions as evidence of high precision. If no threshold satisfies the requirement, report that fact alongside any prescribed fallback score. [Precision-recall thresholds and curve endpoints](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html)

The maxima above summarize the precision-recall curve on the scored data. They do not measure performance at a previously fixed cutoff. To assess a cutoff intended for use, select it on tuning data, then report both precision and recall at that fixed cutoff on independent evaluation data, including any failure to meet the requirement.

## Restricted operating ranges

When predictions trigger actions under error or workload limits, compare the results attainable within those limits. A better score across all thresholds can hide poor performance where the system will operate.

At each threshold, count true positives (TP), false positives (FP), false negatives (FN), and true negatives (TN). The false-positive rate (FPR) and other operating measures are

\[
\mathrm{FPR}=\frac{\mathrm{FP}}{\mathrm{FP}+\mathrm{TN}},\qquad
\mathrm{Recall}=\frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}},\qquad
\mathrm{Precision}=\frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FP}}.
\]

A zero denominator needs an explicit convention.

If the cutoff is undecided, use [Choose a classification threshold](classification-decisions.md#choose-a-classification-threshold) on designated tuning data. For a 1% false-positive-rate ceiling, reject thresholds above 1% and choose the highest recall among those remaining. For a minimum recall requirement, choose the lowest false-positive rate among thresholds that meet it. Fix the chosen cutoff, then report recall and false-positive rate on independent evaluation data, including any limit violations.

If use selects a fixed number of highest-ranked cases, score that set. If capacity is only an upper limit, score actual alerts and report violations; do not assume the limit must be filled.

## Partial ROC areas

Use partial area under the receiver operating characteristic (ROC) curve, or partial AUROC, when comparison must cover multiple possible thresholds within a restricted operating range. If use has one fixed cutoff, evaluate errors at that cutoff instead. For a maximum false-positive rate, summarize the curve below that limit. For a minimum recall, use the specified high-recall area. Performance outside the required range should not improve this selection score. Record the axis, bounds, and standardization. [Partial AUROC for low false-positive rates](https://scikit-learn.org/stable/modules/model_evaluation.html#roc-metrics), [High-recall evaluator](https://www.kaggle.com/competitions/isic-2024-challenge/overview/description)

The false-positive rate (FPR) is the fraction of actual negatives predicted positive; recall is the fraction of actual positives predicted positive. For an FPR interval, let \(u_0\) and \(u_1\) be the lowest and highest included rates, with \(0\le u_0<u_1\le1\). If only a maximum rate is specified, set \(u_0=0\) and \(u_1\) to that maximum. Fix these bounds before comparing candidates.

Calculate the area numerically from ROC curve points. With linear interpolation, retain the points within the interval and add a point at either boundary that falls between existing points. Obtain its recall by linear interpolation between those neighboring points. Number the retained and added points \(k=0,\ldots,m\) in curve order from low to high false-positive rate; \(m\) is the number of segments between consecutive points. Let \(f_k\) and \(r_k\) be the false-positive rate and recall at point \(k\), with \(f_0=u_0\) and \(f_m=u_1\). The raw partial area (pAUC) is the trapezoidal sum

\[
\mathrm{pAUC}=\sum_{k=1}^{m}(f_k-f_{k-1})\cdot\frac{r_k+r_{k-1}}{2}.
\]

Each term multiplies the interval width by the mean recall at its two endpoints. Follow any different interpolation required by the evaluator. [Trapezoidal calculation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.auc.html)

For a high-recall area, instead use recall as the horizontal coordinate and \(1-\mathrm{FPR}\) as the vertical coordinate over the specified recall interval. These areas measure different regions. Apply the evaluator's standardization if required; dividing by the interval width does not reproduce every standardization.
