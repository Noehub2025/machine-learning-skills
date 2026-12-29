# Score Class Decisions and Ordered Grades

Use this guidance for class labels, label sets, alerts, and ordered grades. Let \(n\) be the evaluated count and \(I(A)\) be one if \(A\) is true, zero otherwise.

## Class accuracy

Accuracy is the fraction of correct class decisions. For single-label classification (binary or multiclass), use it when all mistakes have equal importance and class proportions represent use. Balanced accuracy averages recall across classes; choose it when each class should matter equally regardless of frequency. With rare positives, ordinary accuracy can remain high while nearly all positives are missed.

For predictions \(\hat y_i\), labels \(y_i\), and \(K\) evaluated classes:

\[
\text{accuracy}=\frac{1}{n}\sum_{i=1}^{n} I(\hat y_i=y_i),\qquad
\text{balanced accuracy}=\frac{1}{K}\sum_{k=1}^{K}\mathrm{Recall}_k.
\]

Here \(\mathrm{Recall}_k\) is the fraction of class \(k\)'s labeled cases predicted correctly. Higher is better. A class with no labeled cases has no recall estimate. [Accuracy and balanced accuracy](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics)

## Binary decisions

For binary decisions, true positives (TP) are positives correctly predicted positive; false positives (FP) are negatives predicted positive; false negatives (FN) are positives predicted negative. Let \(C_{\mathrm{FP}}\) be the cost of one false positive and \(C_{\mathrm{FN}}\) the cost of one false negative, in the same unit. With constant costs per error and zero cost for correct decisions, mean cost is

\[
\text{mean cost}=\frac{C_{\mathrm{FP}}\,\mathrm{FP}+C_{\mathrm{FN}}\,\mathrm{FN}}{n}.
\]

Lower is better. Set costs from the consequences of each error, such as unnecessary review and missed action. If costs vary by case, sum each case's actual error cost before dividing by \(n\).

Precision (P) is the fraction of positive predictions that are correct; recall (R) is the fraction of actual positives found. Use both to assess false positives and missed positives. For alerts, also report their count \(\mathrm{TP}+\mathrm{FP}\):

\[
P=\frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FP}},\qquad
R=\frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}}.
\]

If alert capacity is limited, report violations; the limit need not be filled. Keep cost and workload requirements fixed across candidates. [Hernandez-Orallo, Flach, and Ferri, 2012](https://jmlr.org/papers/v13/hernandez-orallo12a.html)

Keep class averaging; report per-class results. [Choose a threshold](#choose-a-classification-threshold) if unresolved.

## Choose a classification threshold

A threshold converts a score into a class decision. When higher scores indicate the positive class, predict positive for scores at or above the threshold and negative below it. Preserve a specified rule for scores equal to the threshold. For probability outputs, 0.5 is an initial baseline, not necessarily the best choice for the task.

On the same data, lowering the threshold finds at least as many positives but also admits at least as many false positives.

Use predictions on validation data designated for tuning, from a model not fitted on those records. Keep independent comparison and test labels out of threshold selection.

1. Sort the scores and compare thresholds at each distinct value, keeping tied scores together. Include predicting every case positive or every case negative.
2. At each threshold, calculate the task metric and check required limits. Discard thresholds that violate a limit, then choose the best remaining metric value. For example, maximize F1 when it is the selection metric, or minimize expected error cost when costs define the task.
3. If no threshold meets all limits, report that none of the tested thresholds meets the requirements on these validation data. Otherwise, save the threshold and fix it for subsequent evaluation. Resolve equal metric values with a preset rule, such as fewer alerts when the task prefers lower workload. [Threshold selection](https://scikit-learn.org/stable/modules/classification_threshold.html)

## F-scores

Use the counts defined in [Binary decisions](#binary-decisions).

An F-score combines precision and recall through a weighted harmonic mean, which is low when either component is low. Use it when both should influence one selection score. The parameter \(\beta\) controls their relative emphasis. If the task specifies an F-score, keep its \(\beta\). Otherwise, use the following starting choices:

| Required tradeoff | Starting choice |
| --- | --- |
| Give precision and recall equal emphasis. | \(\beta=1\): F1. |
| Finding more actual positives matters more, and additional false alerts are acceptable. | \(\beta=2\): F2, which emphasizes recall. |
| Making positive predictions more reliable matters more, and additional missed positives are acceptable. | \(\beta=0.5\): F0.5, which emphasizes precision. |

For \(\beta>0\),

\[
F_\beta=\frac{(1+\beta^2)\mathrm{TP}}{(1+\beta^2)\mathrm{TP}+\mathrm{FP}+\beta^2\mathrm{FN}}.
\]

Higher is better. Values of \(\beta\) above one emphasize recall; values between zero and one emphasize precision. Preserve the specified treatment of zero denominators. [F-beta](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.fbeta_score.html)

Fix \(\beta\) before comparing models, using the task's acceptable tradeoff rather than whichever value gives the highest score. Report precision and recall alongside the F-score. Increasing \(\beta\) changes which predictions the score rewards; it does not guarantee a required recall or limit the number of alerts. Enforce such requirements separately. F-scores ignore correctly rejected negatives, and \(\beta\) is not a false-negative to false-positive cost ratio. Use explicit error costs when those costs define the decision.

## Multilabel decisions

If the task requires the complete label set to be correct, use subset accuracy: the fraction of samples whose predicted labels exactly match their true labels. Any missing or extra label makes that sample incorrect. For partial credit with equal influence per input, use [Aggregate result sets](aggregation.md#aggregate-result-sets). For per-label errors, use [Binary decisions](#binary-decisions) and [class aggregation](aggregation.md#specify-how-classes-contribute). Complete-set correctness requires all relevant labels to be known. [Decision-score definitions](https://scikit-learn.org/stable/modules/model_evaluation.html#classification-metrics)

## Ordered grades

First determine how the grades will be used. If each grade triggers a different action, evaluate the consequences of choosing the wrong action. Equal grade distances need not have equal costs. Ordinary accuracy is appropriate only when all wrong grades count equally; it treats a one-step error like an error across the entire scale.

If the requirement is closeness to a reference grade and steps represent comparable differences, use absolute grade error to measure the average number of missed steps. Squared grade error gives larger mistakes more weight. A two-step error then contributes four times as much as a one-step error.

When both the model and reference frequently assign the same grades, some agreement is expected even from unrelated assignments. Use quadratic weighted kappa to evaluate how much better their agreement is than this frequency-based reference, with larger grade errors penalized more. The score is one minus the ratio of observed squared disagreement to disagreement expected from independent assignments with the same true and predicted grade frequencies. Changing predicted frequencies therefore changes the reference level too. Use grade error or action costs when the purpose is to measure actual mistakes rather than agreement relative to this reference. Ordered labels alone do not require kappa. [Weighted kappa](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html)

For \(K>1\) grades indexed \(0,\ldots,K-1\), \(O_{jk}\) counts cases with true grade \(j\) and predicted grade \(k\). The row total \(O_{j+}=\sum_k O_{jk}\) counts true grade \(j\); the column total \(O_{+k}=\sum_j O_{jk}\) counts predicted grade \(k\). Let \(E_{jk}\) be the expected count if true and predicted grades were independent. Let \(w_{jk}\) be the squared disagreement weight for grades \(j\) and \(k\). Calculate

\[
E_{jk}=\frac{O_{j+}O_{+k}}{n},\qquad w_{jk}=\frac{(j-k)^2}{(K-1)^2}.
\]

Sum over all true-predicted grade pairs to obtain quadratic weighted kappa:

\[
\kappa=1-\frac{\sum_{j,k}w_{jk}O_{jk}}{\sum_{j,k}w_{jk}E_{jk}}.
\]

Higher is better; zero expected disagreement makes this ratio undefined. Fix the grade order and the rule converting model outputs to grades. Inspect the confusion matrix for large errors that the overall score can hide.
