# Choose Scores for Numerical Predictions

Choose the metric from the required numerical answer and error consequences.

## Choose the error scale

For \(n\) labels \(y_i\) and predictions \(\hat y_i\), use mean absolute error (MAE) when each additional unit of error has the same cost. Use root mean squared error (RMSE) when large errors deserve extra weight:

\[
\mathrm{MAE}=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat y_i|,\qquad
\mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2}.
\]

Lower is better; both use the target's units. Before the square root, an error of ten units contributes one hundred times as much as an error of one unit. [Error definitions](https://scikit-learn.org/stable/modules/model_evaluation.html#regression-metrics)

These metrics can favor different predictions. For given inputs, expected squared error is smallest at the mean of possible target values. Expected absolute error is smallest at a median. If the task needs an expected quantity, do not switch to MAE merely to reduce the effect of extremes. [Gneiting, 2011, Making and Evaluating Point Forecasts](https://arxiv.org/abs/0912.0902)

When underprediction and overprediction have different costs, use the specified cost function. Constant costs per unit of each error give a quantile target; use [Choose the quantile level](quantile-scores.md#choose-the-quantile-level). Fixed penalties or varying unit costs require their actual cost function.

## Evaluate logarithmic errors

Consider logarithmic errors when target values span a wide range and errors should depend mainly on the ratio between predicted and actual values. Large values then do not dominate solely because their errors are large in original units. A skewed target distribution alone does not justify this choice: if each missed unit has the same cost, use mean absolute error. Preserve a metric specified by the task.

For nonnegative quantities that can include zero, consider root mean squared logarithmic error (RMSLE). For \(n\) actual values \(y_i\) and predictions \(\hat y_i\), both nonnegative, its standard definition is

\[
\mathrm{RMSLE}=\sqrt{\frac{1}{n}\sum_{i=1}^{n}\left[\ln(1+\hat y_i)-\ln(1+y_i)\right]^2}.
\]

Here \(\ln\) is the natural logarithm. Lower is better, and zero means exact predictions. Mean squared logarithmic error (MSLE) omits the square root. For one output and the same evaluated cases, the two give the same candidate ordering. Preserve whichever score the task specifies. [Logarithmic-error definitions](https://scikit-learn.org/stable/modules/model_evaluation.html#mean-squared-log-error)

Adding one permits zero values, but the error compares the ratio \(\frac{1+\hat y_i}{1+y_i}\). It approximates the unshifted ratio only when both values are large relative to one. Near zero, adding one changes the penalty substantially. Keep the task's measurement units and the fixed offset of one; converting units while still adding one changes the metric. Do not tune the offset to improve a candidate's score. If this treatment of small values does not match the required error costs, choose another metric rather than selecting RMSLE just because zeros occur.

For strictly positive quantities, use direct log errors when the same multiplicative error should receive the same penalty at every magnitude. Replace each \(\ln(1+\text{value})\) in the formula with \(\ln(\text{value})\). The difference is then \(\ln\left(\frac{\hat y_i}{y_i}\right)\): predicting twice or half the actual value gives equal squared error. This differs from percentage error, which gives those predictions errors of 100% and 50%. Do not substitute the add-one definition when the task specifies direct logarithms. [Direct-log evaluation](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/overview/citation)

Use natural logarithms unless the evaluator specifies another base; changing the base rescales the score. Direct logarithms require positive actual values and predictions. If zeros are valid outcomes, use a metric that defines their contribution. If negative outcomes are valid, use another error metric. Do not drop invalid predictions or silently clip them to make the score computable; any permitted prediction correction must be fixed and applied consistently before evaluation.

## Evaluate percentage errors

Use mean absolute percentage error (MAPE) when the task values errors relative to each actual value, rather than in original units. For example, predicting 90 when the actual value is 100 and predicting 900 when it is 1,000 both give a 10% error. This can support comparisons across quantities with different magnitudes when the same percentage error should contribute equally. For the same absolute error, a smaller actual value receives a larger penalty. If each missed unit has the same cost, use mean absolute error instead.

Use MAPE for positive targets sufficiently far from zero that small absolute errors do not dominate the score. Zero must also mean an absence of the measured quantity: percentage errors are unsuitable for Celsius or Fahrenheit temperatures because their zero points are arbitrary. [Percentage-error applicability](https://otexts.com/fpp3/toolbox.html#percentage-errors)

For \(n\) nonzero labels \(y_i\) and predictions \(\hat y_i\),

\[
\mathrm{MAPE}=\frac{1}{n}\sum_{i=1}^{n}\frac{|y_i-\hat y_i|}{|y_i|}.
\]

Lower is better; multiply by 100 only when reporting percent. Zero targets make the ratio undefined, and near-zero values can dominate. Prefer errors in original units when these values occur unless the task supplies another rule. Preserve a specified evaluator's denominator rule; scikit-learn uses a small positive floor. Do not remove zero targets to obtain a score. [Percentage-error definition](https://otexts.com/fpp3/toolbox.html#percentage-errors), [scikit-learn denominator](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_percentage_error.html)

## Keep target transformations separate from evaluation

Choose the evaluation metric independently of transformations used during training. If training predicts the logarithm of the target but evaluation requires errors in original units, apply the inverse transformation before scoring. For other target transformations, use their corresponding inverse. Evaluate the final predictions that will be used, rather than changing the metric to match the training scale. [Target transformations](https://scikit-learn.org/stable/modules/compose.html#transforming-target-in-regression)

Converting predictions back restores their units; it does not by itself make them estimates of the mean outcome. If the task needs expected quantities, assess those final predictions with a metric appropriate for that target. [Hyndman and Athanasopoulos, Forecasting: Principles and Practice](https://otexts.com/fpp3/ftransformations.html)

## Distinguish correlation from numerical accuracy

If predictions set quantities, evaluate numerical errors in the required units. If a numerical cutoff determines an action, score the resulting decisions. Correlation can remain high even when every prediction is too large, so it cannot establish that quantities or cutoff decisions are correct.

Use Pearson correlation to assess whether predictions track the variation in observed values when a shared offset or positive scale difference is irrelevant to that assessment. It measures linear association: adding a constant or multiplying all predictions by a positive constant leaves the score unchanged. Use Spearman correlation when only the ordering of values matters, regardless of the numerical gaps between them. It applies Pearson correlation to ranks. [Pearson correlation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.pearsonr.html), [Spearman correlation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html)

If only the highest-ranked cases will be used, evaluate those selected cases with [ranked-list guidance](ranked-lists.md); agreement across the whole ranking can hide errors at the top. When both association and numerical accuracy matter, retain both scores. Keep per-period and per-output calculations fixed: averaging separate correlations differs from pooling all predictions.

For paired predictions \(x_i\) and labels \(y_i\), let \(\bar x\) be the mean prediction and \(\bar y\) the mean label. Sum over the same evaluated cases in every term:

\[
r=\frac{\sum_i(x_i-\bar x)(y_i-\bar y)}{\sqrt{\sum_i(x_i-\bar x)^2\sum_i(y_i-\bar y)^2}}.
\]

For Spearman correlation, assign average ranks to ties before applying this formula to the ranks. Both scores range from \(-1\) to \(1\); a constant input makes the denominator zero. For intended positive agreement, larger is better.
