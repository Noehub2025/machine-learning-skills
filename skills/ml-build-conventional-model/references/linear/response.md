# Estimate continuous responses, counts or rates

Chapter IV · [§1–2](fit.md) · [§3](penalty.md) · **§4** · [§5](classes.md) · [§6](robust.md) · [§7–8](solver.md) · [§9–10](updates.md)

Match the link, offset and exposure weights to the quantity to be predicted. For amounts with zeros compare direct estimation with separate frequency and severity models.

Reported checks used scikit-learn 1.7.1. The ordinal check used a direct SciPy fit. The statsmodels 0.15.0 and Vowpal Wabbit notes use source or documentation.

Generalized linear model (GLM). Compressed sparse row (CSR).

## 4. Fit continuous means, counts, rates and amounts that include zeros

### 4.1 Trace a generalized linear model update through one observation

Define the variance function $V(\mu)$. Under the usual distributional model, $\operatorname{Var}(Y\mid x)=\varphi V(\mu)$ with common dispersion $\varphi>0$. Write $\dot\mu=\mathrm d\mu/\mathrm d\eta$ for the derivative of the inverse link. With half the unit deviance, or a quasi-likelihood loss scaled the same way,

$$
\frac{\partial L_i}{\partial\mu_i}=\frac{\mu_i-y_i}{V(\mu_i)},\qquad
\nabla_\theta F_{\mathrm{data}}
=\frac1W\sum_i w_i d_i\frac{(\mu_i-y_i)\dot\mu_i}{V(\mu_i)} .
$$

The common dispersion factor has been removed. When comparing with a penalized full negative log-likelihood, check whether this constant also affects the relative penalty. A record's influence depends jointly on the external weight, design row, residual, link and variance function. Equal residuals in the original units can produce very different updates.

Evaluate $\mu_i$ and $\dot\mu_i$ at the current parameters. At an interior point where $\dot\mu_i\ne0$ and the variance function is positive, define the working response and weight

$$
u_i=\eta_i+\frac{y_i-\mu_i}{\dot\mu_i},\qquad
h_i=w_i\frac{\dot\mu_i^2}{V(\mu_i)} .
$$

One Fisher scoring step by iteratively reweighted least squares (IRLS) solves

$$
\min_{\theta}\quad
\frac{1}{2W}\sum_i h_i\bigl(u_i-o_i-d_i^\top\theta\bigr)^2+\Omega(\beta).
$$

Hold the working quantities fixed within this subproblem. Keep the original penalty $\Omega$. The offset already enters the current $\eta_i$. Subtract it from the working response when calling a least squares solver without an offset. If the inner regression divides the data term by $\sum_i h_i$, multiply its penalty by $W/\sum_i h_i$ to preserve the relative strength. Otherwise the target may change at every iteration.

| Mean model and link | $V(\mu)$ | Derivative with respect to $\eta$ before weighting | $h_i/w_i$ |
|---|---|---|---|
| Gaussian, identity | $1$ | $\mu-y$ | $1$ |
| Bernoulli, logit | $\mu(1-\mu)$ | $\mu-y$ | $\mu(1-\mu)$ |
| Poisson, log | $\mu$ | $\mu-y$ | $\mu$ |
| Negative binomial with quadratic variance (NB2), log, $\kappa>0$ | $\mu+\kappa\mu^2$ | $(\mu-y)/(1+\kappa\mu)$ | $\mu/(1+\kappa\mu)$ |
| Gamma, log | $\mu^2$ | $(\mu-y)/\mu$ | $1$ |
| Tweedie, log, variance power $v$ | $\mu^v$ | $(\mu-y)\mu^{1-v}$ | $\mu^{2-v}$ |

Working weights describe local curvature. When logistic regression pushes a probability toward 0 or 1, the observation contributes less to the information matrix. If the label contradicts that extreme prediction, the absolute first derivative remains close to 1. A huge working response then coincides with a tiny weight, so forming $u_i$ directly can lose precision. Compute the increment from stable expressions for the score and curvature. Check the step size against the decrease in the original objective.

**Set a first ridge penalty.** If the fit with all penalized slopes fixed at zero has a finite optimum, use the working weights $h_i$ in the curvature calculation of §3.4. With a free intercept as the only unpenalized term, center columns with those weights. For a column $j$, the working curvature after accounting for the intercept is $\sum_i h_i(x_{ij}-\bar x_{j,h})^2/W$. Use the original $W$ in the denominator. Try the range in §3.4 around a representative positive curvature. Recheck shrinkage and validation loss after fitting because the weights can change substantially.

**Fisher scoring and exact Newton steps.** With a log link and $V(\mu)=\mu^v$, the observed second derivative of the unweighted loss for one record is

$$
(2-v)\mu^{2-v}+(v-1)y\mu^{1-v}.
$$

Under a correct mean model, its conditional expectation is $\mu^{2-v}$. For Gamma, the observed curvature is $y/\mu$ and the working curvature is 1. The two methods can take different directions and require different numbers of iterations. Solving weighted least squares subproblems does not imply that their coefficient estimates coincide at each step. Over the valid response domains with $1\le v\le2$ and $y\ge0$, the expression is nonnegative. This permits convex optimality checks for log-link mean fits in this range.

### 4.2 Choose a first model for a continuous response and recognize lack of fit

For a conditional mean that can be negative, begin with the identity link and squared loss. Given $\lambda_2>0$, eliminating the free intercept gives the ridge equations

$$
(X_c^\top S^2X_c+W\lambda_2 I)\hat\beta
=X_c^\top S^2(y-o),\qquad
\hat a=\overline{y-o}_w-\bar x^\top\hat\beta .
$$

Use these identities to check the fit. For large sparse problems compute the vector difference between the two sides without forming the matrix. If the mean must be positive, a log link maps any finite real score to a positive mean. Least squares on the log response targets $\mathbb E[\log Y\mid x]$. Exponentiating that quantity generally fails to recover the arithmetic mean.

When the mean fits reasonably well but residual variance increases with magnitude, distinguish three goals.

- **Estimate the mean more efficiently.** If the conditional mean relationship is credible, try a defensible variance function or estimated precision weights. Compare with the equal-weight fit on the same delivery metric. With a restricted mean model, weights also change the compromise across ranges.
- **Quantify uncertainty in coefficients or means.** Examine heteroscedasticity and dependence within entities and over time. A suitable covariance estimator can change standard errors. A misspecified conditional mean still requires correction.
- **Deliver a prediction interval or tail probability for an individual outcome.** Mean regression and coefficient standard errors alone seldom suffice. Obtain the information needed to estimate the conditional distribution or quantiles.

### 4.3 Model counts with exposure and existing baselines

Let $N_i$ be a count, $e_i>0$ the exposure known at prediction time and $r_i=\exp(a+x_i^\top\beta)$ the rate per unit exposure. The parameter-dependent part of the Poisson negative log-likelihood is

$$
e_i r_i-N_i\log r_i .
$$

Fit the counts with fixed offset $\log e_i$, or fit $N_i/e_i$ with weights $w_i e_i$. If the count objective divides the data term by $W$ and the rate objective divides it by $W_e=\sum_i w_i e_i$, multiply the count model's penalty coefficient by $W/W_e$ for the rate model, keeping the penalty form fixed. [Chapter II §6.3](../targets/scale.md#63-when-a-count-offset-and-a-weighted-rate-are-equivalent) derives the loss identity. What matters for the fit is **the relative penalty after normalization**.

**Intercept check.** For a constant rate and a free unpenalized intercept, the estimate should equal $\sum_i w_i N_i/\sum_i w_i e_i$ provided the numerator is positive. More generally, other parameters may be penalized. With the intercept unpenalized and unconstrained, the log-link Poisson intercept score requires $\sum_i w_i\hat\mu_i=\sum_i w_iN_i$. Retrieve $e_i$ and $w_i$ independently from the raw records. Recompute totals with $\hat\mu_i=e_i\hat r_i$. Using the same erroneous exposure in fitting and checking can still yield matching totals because of the intercept. Also run the proportionality check below and assess periods and exposure ranges separately.

**Interface check.** With the log link, [statsmodels 0.15.0 `GLM`](https://www.statsmodels.org/v0.15.0/generated/statsmodels.genmod.generalized_linear_model.GLM.html) accepts `exposure=e` or `offset=log(e)`. Include each exposure once. Add an explicit constant column if the matrix interface needs an intercept. When supplying a [new prediction matrix](https://www.statsmodels.org/v0.15.0/generated/statsmodels.genmod.generalized_linear_model.GLM.predict.html), supply each applicable offset or exposure once, using the same convention as at fit time. Training values do not carry over automatically. The scikit-learn [`PoissonRegressor`](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.PoissonRegressor.html) supports the weighted rate formulation. Handle zero exposure separately according to the event definition. Neither division by zero nor its logarithm is valid.

**Proportionality check.** Suppose a positive baseline $b$ must satisfy $\hat\mu(Z,b)=b\exp f(Z)$. Multiplying $b$ by $c>0$ should give $\hat\mu(Z,cb)/\hat\mu(Z,b)=c$. Write out the linear predictor and recompute all columns that depend on $b$. A term $\gamma a_0/b$ with fixed raw value $a_0$ multiplies the ratio by a further $\exp\{\gamma a_0(1/c-1)/b\}$. For a hard proportionality constraint, remove the dependence or prove that all such effects cancel. Specify a fallback for a missing baseline and check it in the same units.

**When overdispersion changes point predictions.** Examine independent validation residuals at comparable exposures and predicted means. Check for duplicate counts, within-group dependence, omitted mean structure and exposure errors. Overall variance can exceed the overall mean simply because group means differ. Multiplying the Poisson variance by a common dispersion parameter only rescales the unpenalized estimating equation. With a penalty, check whether the implementation carries this factor into the data term and thereby changes the relative penalty.

For conditional variance that grows approximately quadratically with the mean, compare the NB2 model in §4.1. Set $\operatorname{Var}(N_i\mid x_i,e_i)=\mu_i+\kappa\mu_i^2$ with $\mu_i=e_i r_i$ and fixed $\kappa>0$. Under the log link, the Fisher working weight per unit of sample weight changes from $\mu_i$ to $\mu_i/(1+\kappa\mu_i)$, approaching $1/\kappa$ for large fitted means. This limits curvature growth. An extreme observed count at fixed $\mu_i$ can still produce a large gradient. Even unpenalized slopes can change. For the free unpenalized intercept, check

$$
\sum_i w_i\frac{N_i-\hat\mu_i}{1+\kappa\hat\mu_i}=0 .
$$

**Arithmetic check.** With unit weights, exposures $(1,4)$ and counts $(1,9)$, fit one common rate $r$. Poisson gives $r=2$. NB2 with $\kappa=1$ gives $(1-r)/(1+r)+(9-4r)/(1+4r)=0$, whose positive root is $(1+\sqrt6)/2\approx1.725$. The predicted total is about 8.624. Requiring equality with the observed total of 10, as in the Poisson check, would incorrectly flag a failure to converge.

In statsmodels 0.15.0, the [GLM negative binomial family](https://www.statsmodels.org/v0.15.0/generated/statsmodels.genmod.families.family.NegativeBinomial.html) takes `alpha` ($\kappa$) as given, with default 1. The [discrete negative binomial model](https://www.statsmodels.org/v0.15.0/generated/statsmodels.discrete.discrete_model.NegativeBinomial.html) can estimate it jointly with the coefficients under `loglike_method="nb2"`. Record how the dispersion parameter was obtained. Separately check errors in totals for high-exposure groups.

If dispersion must be supplied, start with the Poisson fit. Check whether excess variation persists within comparable exposure and predictor ranges after correcting systematic mean errors. For a correctly specified mean, $E[(N_i-\mu_i)^2-N_i\mid x_i,e_i]=\kappa\mu_i^2$. A rough trial value is the positive part of $\sum_i w_i[(N_i-\hat\mu_i)^2-N_i]/\sum_i w_i\hat\mu_i^2$ for fixed design weights and a positive denominator. Estimate it within the fitting data. Errors in the fitted mean can distort this ratio. Compare a positive estimate and nearby values with Poisson on held-out totals and the required loss. Keep Poisson if the excess is unstable and the alternative offers no practical gain.

**Excess zeros.** Within exposure ranges, compare the observed zero frequency with the average predicted probability of zero. For full conditional distributions, the zero probabilities are $\exp(-\mu)$ for Poisson and $(1+\kappa\mu)^{-1/\kappa}$ for NB2. A mean and variance function alone cannot identify the zero probability. If different factors govern event occurrence and the subsequent count, compare a [hurdle model](https://www.statsmodels.org/v0.15.0/examples/notebooks/generated/count_hurdle.html). Estimate $P(N>0\mid x,e)$ first, then the conditional mean of positive counts using a zero-truncated count distribution. Their product gives the conditional mean count. Validate the zero probability, positive-count mean and overall total.

### 4.4 Choose and validate Gamma and Tweedie models

For strictly positive continuous values with fairly stable relative variation, consider Gamma regression with a log link. Half the unit deviance is $y/\mu-1-\log(y/\mu)$. This excludes $y=0$. For exact zeros mixed with right-skewed continuous positive values, consider Tweedie mean regression with $1<v<2$. The corresponding compound Poisson–Gamma distribution permits a point mass at zero. See [Jørgensen and de Souza (1994)](https://doi.org/10.1080/03461238.1994.10413930). Using its mean loss alone establishes neither a validated zero probability nor a full predictive distribution.

For $1<v<2$, write half the unit deviance as

$$
D_v(y,\mu)=
\frac{y^{2-v}}{(1-v)(2-v)}
-\frac{y\mu^{1-v}}{1-v}
+\frac{\mu^{2-v}}{2-v}.
$$

With only a free intercept and no offset, setting the weighted sum of the first derivatives in §4.1 to zero gives the common optimum $\bar y_w$ when this mean is positive, regardless of $v$. With features, different powers usually produce different estimates. Start with $v=1.5$ and test sensitivity at 1.2 and 1.8, tuning regularization separately. Use the same evaluation criterion on the original scale throughout. Mean deviances calculated at different powers are not directly comparable. Choosing the power by full likelihood also requires the dispersion and density normalization terms.

**Reported check.** Take $y=(1,3,9)$ and $w=(1,1,3)$. The sole column consisted of ones, with `fit_intercept=False` and `alpha=0`. `PoissonRegressor`, `GammaRegressor` and `TweedieRegressor` (`power=1.5`, `link="log"`) all used `solver="lbfgs"`, `tol=1e-11` and `max_iter=10000`. Dense and CSR inputs both gave constant coefficients close to $\log 6.2$ and means of 6.2 after the inverse link. Median regression in §6.2 gave 9 on the same records. Changing an observation to zero rules out ordinary Gamma likelihood before comparing the other options.

### 4.5 When to change Poisson exposure weights for amounts that include zeros

For $e>0$, applying the preceding formula term by term gives

$$
D_v(y,er)=e^{2-v}D_v(y/e,r).
$$

If the original objective assigns equal weight to each total's half unit deviance and uses $\log e$ as an offset, the equivalent weight for fitting the rate is $e^{2-v}$. A different design assumes independent increments with the same conditional variance per unit of exposure. At a fixed rate, the total variance then scales with exposure and the conditional variance of the rate with $1/e$, supporting rate weights of $e$. The first design, under common dispersion, implies total variance proportional to $e^v$. Both agree in the Poisson case $v=1$. See [Boucher and Coulibaly (2025, revised 2026, §§2.3 and 3)](https://arxiv.org/abs/2502.11788v2).

**Reported check.** With exposures $e=(1,4)$, totals $y=(1,9)$ and rates $(1,2.25)$, the check used the same unpenalized constant Tweedie model as §4.4 with $v=1.5$. Weights $\sqrt e=(1,2)$ gave a fitted rate of $11/6$. Weights $e=(1,4)$ gave 2. In the latter case the predicted total equals the observed total of 10. The former minimizes deviance on the totals at the given power, with no corresponding equality of totals.

A change in response units alone also affects the loss. For $y'=cy$ and all means scaled by $c>0$, $D_v(cy,c\mu)=c^{2-v}D_v(y,\mu)$. In a log-link model with a free unpenalized intercept and penalized slopes, adding $\log c$ to the intercept and multiplying penalty coefficients by $c^{2-v}$ preserves the slopes. The limits for Poisson and Gamma are multiplication by $c$ and no change, respectively. This is a loss conversion. Arbitrarily rescaling event counts does not justify retaining the original count distribution or variance interpretation.

### 4.6 Fit totals directly or separate frequency and severity?

If occurrence and positive amounts require different features or constraints, estimate $P(Y>0\mid x)$ and $\mathbb E[Y\mid Y>0,x]$ separately and multiply them. When each record can contain several events, another decomposition uses the expected count and the average amount per event. The denominators differ.

Let $N$ be the number of events and $Y$ the corresponding total, with $Y=0$ when $N=0$. Given the same $x$, assume $0<\mathbb E[N\mid x]<\infty$ and a finite mean total. Weighting $Y/N$ by $N$ among records with events gives the conditional mean

$$
m_{\mathrm{event}}(x)=
\frac{\mathbb E[N(Y/N)\mathbf1\{N>0\}\mid x]}{\mathbb E[N\mid x]}
=\frac{\mathbb E[Y\mid x]}{\mathbb E[N\mid x]} .
$$

Define the integrand in the numerator as zero at $N=0$. Thus $\mathbb E[N\mid x]m_{\mathrm{event}}(x)$ recovers the conditional mean total without assuming independence between the per-record average amount and count. Equal weighting of $Y/N$ among records with events generally loses this property. With exposure, align the conditioning information and units across stages. Evaluate the final product after fitting restricted models. Check whether errors from the two stages cancel.

**Public data comparison.** The [scikit-learn 1.7 insurance example](https://scikit-learn.org/1.7/auto_examples/linear_model/plot_tweedie_regression_insurance_claims.html) on freMTPL2 compares an exposure-weighted Poisson frequency model times a count-weighted Gamma severity model with a direct exposure-weighted Tweedie fit at $v=1.9$. The test set has 169,504 records, including 6,237 positive amounts. Dividing each predicted test total by the observed total and subtracting one gives overprediction of about 1.06% for the two-stage model and 2.01% for the direct fit. These figures follow the displayed table, whose test totals exceed the observed amount despite the accompanying description of underprediction.

These numbers check only totals on that split. The example capped counts, exposure and amounts and fitted feature transformations on the full table before the random split. For a project decision, estimate transformations within each training subset, repeat the comparison under the required time and entity restrictions and report individual losses on the original scale and tail errors. Agreement in totals alone cannot decide which model to adopt.
