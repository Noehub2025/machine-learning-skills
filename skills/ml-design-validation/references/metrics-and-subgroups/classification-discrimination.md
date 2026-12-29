# Evaluate Classification Discrimination

Use this guidance to compare how well unthresholded scores distinguish positive from negative cases. Add probability evaluation or operating-limit guidance only when the task also requires those results.

## Classification discrimination

Area under the receiver operating characteristic (ROC) curve, or AUROC, measures how well scores distinguish positive from negative cases. It rewards higher scores for positives without requiring a fixed classification cutoff. Use it for classification discrimination. Log loss instead evaluates probability values; use [probability scoring](probability-scores.md) and calculate both on the same validation examples when both properties matter.

If AUROC improves while log loss worsens, ranking has improved but probability quality has declined. Neither metric has automatic priority. When probabilities determine expected costs or benefits, assess their quality. When predictions trigger alerts, compare performance under the required false-alarm and recall limits. Establish which requirements govern selection before comparing candidates. [Choosing a scoring function](https://scikit-learn.org/stable/modules/model_evaluation.html#which-scoring-function-should-i-use)

Use positive-class probabilities or unthresholded decision scores for AUROC, rather than predicted class labels. With probabilities, the same predictions can supply both metrics; log loss cannot be calculated directly from arbitrary decision scores.

Let \(A_+\) and \(A_-\) be the sets of positive and negative samples. The index \(i\) identifies a positive sample, and \(j\) identifies a negative sample. Their scores are \(s_i\) and \(s_j\), with higher scores indicating stronger positive predictions. Let \(I(A)\) equal one when condition \(A\) is true and zero otherwise:

\[
\mathrm{AUROC}=\frac{\sum_{i\in A_+}\sum_{j\in A_-}[I(s_i>s_j)+\frac{1}{2} I(s_i=s_j)]}{|A_+||A_-|}.
\]

The denominator counts all positive-negative pairs. Each pair contributes one if the positive scores higher, one half for tied scores, and zero otherwise. Higher is better; both classes must be present. Changing scores without changing their order or ties leaves AUROC unchanged. [AUROC](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html)

The ROC curve shows recall and false-positive rate at different thresholds. Inspect the curve and its corresponding thresholds to choose a cutoff that meets the task's requirements; AUROC alone cannot identify that cutoff. Use [Restricted operating ranges](classification-operating-limits.md#restricted-operating-ranges) for a cutoff under error or workload limits, or [Partial ROC areas](classification-operating-limits.md#partial-roc-areas) to summarize performance across an allowed range of thresholds.

With rare positives, a small false-positive rate can still produce many false alerts. When finding positives while controlling false alerts matters, inspect the precision-recall curve. Precision is the fraction of positive predictions that are correct; recall is the fraction of actual positives found. Start with average precision (AP) when no summary is prescribed.

Let \(K\) be the number of distinct prediction scores. Use these scores as thresholds from highest to lowest, with steps numbered \(k=1,\ldots,K\). At step \(k\), classify all samples with scores at or above that threshold as positive, including tied scores together. Calculate their precision \(P_k\) and recall \(R_k\). Here, \(k\) identifies a threshold step, not a sample. Set \(R_0=0\) for the starting point before any samples are predicted positive. Then

\[
\mathrm{AP}=\sum_{k=1}^{K}(R_k-R_{k-1})\cdot P_k.
\]

Each term multiplies the recall gained at one step by the precision at that step. Sum these contributions over all \(K\) steps. Higher is better; no actual positives means recall and this AP calculation are undefined. [Davis and Goadrich, 2006](https://ftp.cs.wisc.edu/machine-learning/shavlik-group/davis.icml06.pdf), [AP definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)

The area under a precision-recall curve (PR-AUC) depends on how the curve is integrated. AP and trapezoidal integration are not interchangeable. Check the evaluator instead of treating these names as identical. Preserve the intended class proportions: removing negatives can raise precision without improving the model. Specify per-label scoring and averaging for multiple labels. [AP definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)
