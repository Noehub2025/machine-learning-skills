# Direct supervision from known outcomes

## Starting point

Use recorded targets when they specify the requested result. Match the loss input, target units, validity and reduction to the delivered prediction. If reweighting changes the population emphasized by training, check the effect on interpretation and calibration.

## 3.1 Direct supervision from known outcomes

Use direct supervision when valid targets correspond reliably to predictions and directly constrain the final output. The purpose is to learn the final task itself.

The network makes predictions from inputs allowed in actual use. Compute losses against valid targets, update the relevant trainable parameters, and retain the task prediction path. For ordinary losses that leave this procedure intact, start with the meaning of the output.

| Intended prediction | Starting point | When to reconsider |
| --- | --- | --- |
| One mutually exclusive class | Categorical cross-entropy | The target distribution or supervision requirements change. |
| Multiple labels that can coexist | Binary cross-entropy on each valid label | Label coverage, reliability, or importance varies. |
| Conditional mean | Squared error | Large deviations should have a different influence, or the required quantity changes. |
| Conditional median or quantile | Absolute error for the median, quantile (pinball) loss for a specified quantile | The required location statistic changes. |
| A specified conditional probability distribution | Negative log-likelihood of the observed target | The distribution or observation error model fails to fit the task. |

A loss gives a numerical form to the training requirement. Squared error penalizes the difference between predicted and observed values. Classification cross-entropy uses the probability assigned to the target class. Numerical distances between class identifiers have no role.

Before changing the error measure, check whether it changes the quantity being estimated. Squared error targets the conditional mean, and absolute error targets a conditional median. Replacing squared with absolute error to reduce the effect of outliers also changes the statistical meaning of the prediction. Revisit the output head if the meaning or parameterization changes.

For Gaussian regression, score the distribution the head is meant to deliver. If the choice is open, [check how the caller will use the predictions](../model-design/output-specification.md#1-define-what-each-prediction-means). An interval for an individual target needs only its marginal distribution. Drawing outcomes that preserve correlations across targets requires their joint distribution. The observed targets supply the supervision for the distribution parameters.

- **Score each target separately** when the task calls for a mean and variance per target. Keep the variance positive, for example with softplus or an exponential. PyTorch's `GaussianNLLLoss` accepts the variance and clamps it to at least `eps` for the loss calculation. The model can increase variance for hard samples, reducing their influence on the fitted mean. If mean estimates suffer, consider a loss variant that adjusts this influence. [PyTorch Gaussian loss][pytorch-2-15-documentation] · [Seitzer et al., 2022][seitzer-et-al-2022]
- **Score the observed vector jointly** when the head must learn correlations between targets. Evaluate its joint negative log-likelihood with the predicted mean vector and covariance. For example, pass a predicted Cholesky factor to `MultivariateNormal` as `scale_tril`. A sum of losses on the individual marginals cannot distinguish two predictions with the same marginal distributions and different correlations. [PyTorch multivariate normal distribution][pytorch-multivariate-normal]

Resolve three practical questions.

- **Which supervision is valid?** Distinguish an unknown label from a negative one and a missing value from zero.
- **Have the costs of false positives and false negatives changed?** For a binary decision, first keep the model fixed and compare thresholds on representative validation scores. If a threshold meets the new requirements, use it with the existing model. If no threshold gives an acceptable trade-off, inspect the positives that score below negatives. Consider retraining when those cases reveal a gap in training coverage, label quality or how training weights their errors. [Decision threshold guidance][decision-threshold]
- **Do the targets cover the required abilities?** If the final task explicitly requires object relationships, geometry, or another ability, consider a corresponding training requirement.

Sampling and weighting change the contribution of different examples. If probabilities must describe the deployment distribution, account for the change. For example, after class-based resampling or weighting, an adjustment to logits can account for the ratio of deployment to effective training class priors when the shift is in the priors. [Section 5](training-objectives-and-stages.md#5-specify-a-learning-procedure-that-can-be-implemented) specifies how to aggregate the losses. [Menon et al., 2021][menon-et-al-2021]

Add or replace a loss for a specific reason. Poor performance alone does not identify the requirement to change. Use [Chapter 8](../diagnosis/diagnose-updates.md#starting-point) to investigate training behavior.

[pytorch-2-15-documentation]: https://docs.pytorch.org/docs/2.15/generated/torch.nn.GaussianNLLLoss.html
[pytorch-multivariate-normal]: https://docs.pytorch.org/docs/2.15/distributions.html#multivariatenormal
[seitzer-et-al-2022]: https://arxiv.org/abs/2203.09168
[menon-et-al-2021]: https://arxiv.org/abs/2007.07314
[decision-threshold]: https://scikit-learn.org/stable/modules/classification_threshold.html
