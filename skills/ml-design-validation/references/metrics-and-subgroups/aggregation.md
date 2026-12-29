# Decide What Contributes to the Overall Score

Decide whose errors the overall score should represent and how much each should contribute.

## Score the intended prediction unit

Score each final answer once. Resolve any combination of outputs through [Define the final result and its errors](define-and-verify-evaluation.md#define-the-final-result-and-its-errors).

When objects have several separately scored predictions, decide whether each prediction or each object should count equally. For example, averaging request errors gives frequent users more influence. Averaging errors within each user, then averaging those user means, gives users equal influence. Records must represent each object's predictions in use. Equal weighting per record also requires their relative counts to represent use.

For \(G\) objects, let \(n_g\) count records for object \(g\), and \(\ell_{gi}\) be its record \(i\)'s error:

\[
L_{\mathrm{objects}}=\frac{1}{G}\sum_{g=1}^{G}\frac{1}{n_g}\sum_{i=1}^{n_g}\ell_{gi},\qquad
L_{\mathrm{records}}=\frac{\sum_{g,i}\ell_{gi}}{\sum_g n_g}.
\]

The first averages object means; the second averages records. Both weight separately scored predictions, without combining them into one decision. [Aggregation pitfalls](https://www.nature.com/articles/s41592-023-02150-0)

## Aggregate result sets

When each input returns a set of labels or items, decide whether the score should describe the quality of each input's answer or item recovery across the whole workload. Use per-input scores when each answer should contribute equally. Pool counts when each correct, extra, or missed item should contribute to the overall precision and recall. These choices apply after the matching rules are fixed.

For input \(i\), let \(T_i\) count correctly returned items, \(F_i\) extra or incorrect items, and \(M_i\) missed items. For \(n\) evaluated inputs, F1 gives the two calculations:

\[
\text{mean per-input F1}=\frac{1}{n}\sum_{i=1}^{n}\frac{2T_i}{2T_i+F_i+M_i},\qquad
\text{pooled F1}=\frac{2\sum_i T_i}{2\sum_i T_i+\sum_i F_i+\sum_i M_i}.
\]

The first gives each input equal weight; the second gives more influence to inputs with larger F1 denominators. In multilabel classification, the first is called sample-averaged F1; pooled counts give micro F1. Neither is macro F1, which averages class scores. If the complete set must be correct, use [subset accuracy](classification-decisions.md#multilabel-decisions) instead of giving partial credit. [Averaging definitions](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html)

Fix zero-denominator treatment before comparison and preserve a prescribed evaluator's convention. Otherwise, when a correctly empty answer counts as success, use one for an empty/empty comparison and zero when only one set is empty. Report the number of target-free inputs. If recovering present items is a separate requirement, also report scores on target-containing inputs and false predictions on target-free inputs. Keep those false predictions in the overall counts.

## Weight sources and periods

When evaluation and expected use contain different source or period proportions, weight contributions by the expected proportions. Evaluation samples must represent each source or period. If mobile requests form half of evaluation but 80% of expected use, weight mobile and desktop mean errors 80/20. If expected shares are unknown, report separate scores; training weights do not establish them.

For sources that do not overlap, \(\pi_s\) is source \(s\)'s expected share of records in use, \(n_s\) is its evaluation record count, and \(\bar\ell_s\) is its mean error. The shares across all sources must add up to one: \(\sum_s\pi_s=1\). Give each record from source \(s\) weight \(\frac{\pi_s}{n_s}\). The overall mean error is \(\sum_s\pi_s\bar\ell_s\).

For precision or recall, weight the underlying counts before calculating the ratio. If every source must meet a minimum, check each separately: a weighted average does not enforce that requirement.

## Specify how classes contribute

For multiple classes or labels, choose how class frequency should affect the score. Content categories, for example, may need equal influence despite different frequencies. For \(K\) classes, let \(m_k\) be class \(k\)'s score and \(n_k\) the number of cases labeled with that class.

| Use requirement | Calculation |
| --- | --- |
| Give rare and common classes equal influence. | Macro average: \(\frac{1}{K}\sum_{k=1}^{K}m_k\). |
| Average class scores with more influence for frequent classes. | Weighted average: \(\frac{\sum_k n_km_k}{\sum_k n_k}\). Use counts representing the intended class mix. |
| Measure correct and incorrect class or label decisions across the workload. | Micro average: treat each class as positive in turn; sum true positives, false positives, and false negatives across classes. Calculate precision, recall, or F1 from these totals, rather than averaging class scores. |

Retain per-class results; even macro averaging can hide a failed critical category. Check required class minima separately. Keep the class list and undefined-score rules fixed; an absent class has not been evaluated. [Averaging definitions](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html)

## Combine batches and folds according to the metric

Scoring fixed predictions in batches must give the same result as scoring them together. For mean errors, accumulate error sums and record counts. For precision and recall, accumulate their counts. For ranking metrics, collect predictions across batches. Averaging batch scores can overweight a small final batch or omit comparisons across batches.

Cross-validation fits a different model for each fold. To summarize performance across these fits, start with the fold scores and their mean. To measure error across all held-out predictions, combine those predictions before scoring. For mean record losses, weighting fold means by record counts gives this pooled result. For root mean squared error, combine squared errors before taking the root. [Fold and pooled scores](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_val_predict.html)

For fold sizes \(n_f\) and root mean squared errors \(r_f\), pooled error is \(\sqrt{\frac{\sum_f n_fr_f^2}{\sum_f n_f}}\), not the mean of \(r_f\). The same identity applies to batches from one model.

For area under the receiver operating characteristic curve, pooling also ranks one fold's predictions against another's. Their models can assign different score scales, so pooled ranking need not describe any one model. Start with within-fold scores unless pooled scoring is required. Retain required period or source results. [Airola et al., 2010](https://proceedings.mlr.press/v8/airola10a/airola10a.pdf)
