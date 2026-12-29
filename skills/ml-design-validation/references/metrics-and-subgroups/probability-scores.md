# Evaluate Probability Values and Calibration

Use this guidance when probability values affect the task decision or probability quality is a required evaluation result. Evaluate the same outcomes and class definitions across models.

## Probability values

Log loss penalizes low probability assigned to the observed outcome, with a strong penalty for confident errors. Start with it for probability evaluation. Brier score (B) measures squared probability error; use it when this penalty is required. Preserve a specified metric. For \(n\) equally weighted binary outcomes \(y_i\in\{0,1\}\) and positive-class probabilities \(p_i\), lower is better:

\[
L_{\log}=-\frac{1}{n}\sum_{i=1}^{n}[y_i\log p_i+(1-y_i)\log(1-p_i)],
\qquad B=\frac{1}{n}\sum_{i=1}^{n}(p_i-y_i)^2.
\]

Use natural logarithms and the continuous convention \(0\log0=0\); a zero probability for the observed outcome gives infinite log loss. Preserve any specified numerical clipping. For multilabel outputs, apply the binary definition per label before the required averaging. [Log loss](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.log_loss.html), [Brier score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html)

## Multiclass probabilities

Log loss penalizes low probability for the observed class; Brier sums squared probability errors across classes. Start with log loss. Use Brier when squared probability error is required, and preserve a specified metric.

For \(n\) cases and mutually exclusive classes \(k=1,\ldots,K\), let \(y_{ik}=1\) if case \(i\) belongs to class \(k\), zero otherwise. The predicted probability that case \(i\) belongs to class \(k\) is \(p_{ik}\). For each case, its probabilities across all \(K\) classes must add up to one: \(\sum_{k=1}^{K}p_{ik}=1\). The scores are

\[
L_{\log}=-\frac{1}{n}\sum_{i=1}^{n}\sum_{k=1}^{K}y_{ik}\log p_{ik},\qquad
B=\frac{1}{n}\sum_{i=1}^{n}\sum_{k=1}^{K}(p_{ik}-y_{ik})^2.
\]

Use natural logs and \(0\log0=0\); zero probability for the observed class gives infinite log loss. For two classes, Brier is twice the positive-class squared error. Lower is better. Fix normalization, class order, and numerical clipping. [Brier score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html)

Apply [Check calibration](#check-calibration) to each relevant class versus all others. Checking only the highest probability assesses confidence in the chosen class, not all class probabilities. [Multiclass calibration](https://proceedings.mlr.press/v89/vaicenavicius19a.html)

## Check calibration

Check calibration when probability values affect decisions, such as estimating risk or expected benefit. For predictions near 0.8, about 80% of outcomes should be positive. Ranking alone does not require this check. Better log loss or Brier score alone does not establish better calibration. [Calibration](https://scikit-learn.org/stable/modules/calibration.html)

For a binary event:

1. Sort evaluation samples by predicted probability. Initially divide them into ten groups with roughly equal sample counts, rather than fixed probability intervals.
2. Report each group's sample count, mean predicted probability, and actual positive fraction.
3. Compare the last two values. A mean prediction of 0.8 against a positive fraction of 0.6 suggests overestimation in that group; small groups can also show gaps from random variation.

Use fewer groups if counts are too small to judge frequencies. If positive outcomes remain scarce, report insufficient evidence to assess calibration. [Grouping and sample size](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.calibration_curve.html)
