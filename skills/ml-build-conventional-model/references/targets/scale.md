# Choose exposure and response scale

Chapter II · [§1–2](estimand.md) · [§3–4](contributions.md) · [§5](selection.md) · **§6–7** · [§8–10](correction.md)

For a count or rate, specify the denominator and its availability. For transformed targets, derive the quantity to return on the original scale before fitting.

[6. Distinguish counts, rates, and event probabilities](#6-distinguish-counts-rates-and-event-probabilities) · [7. Plan how to recover the original scale before transforming the response](#7-plan-how-to-recover-the-original-scale-before-transforming-the-response)

Mean absolute error (MAE).

## 6. Distinguish counts, rates, and event probabilities

### 6.1 Determine what the denominator represents

Let $Y_{\rm cnt}$ be a nonnegative integer count during an observation period, and let $e$ be its exposure, such as actual hours of equipment operation. Write $Z$ for conditioning information other than exposure. Three common outputs serve distinct purposes.

| Output | Definition | Interpretation |
|---|---|---|
| Expected count | $\mu(z,e)=\mathbb E[Y_{\rm cnt}\mid Z=z,e]$ | How many events do you expect for this exposure? The expectation can be fractional. |
| Rate per unit of exposure | $\mu(z,e)/e$ for $e>0$ | How many events do you expect per unit of exposure? Retain any dependence of this ratio on $e$. |
| Probability of at least one event | $P(Y_{\rm cnt}\ge1\mid Z=z,e)$ | How likely is an event during this period? The mean alone generally cannot tell you. |

Under the additional assumption of a conditional Poisson distribution, the probability of at least one event is $1-\exp[-\mu(z,e)]$. Fitting the mean with Poisson loss alone does not establish that the probability of zero events is $\exp[-\mu(z,e)]$. If the required output is the probability of at least one event, construct the corresponding binary label and fit a direct comparator.

Distinguish exposure from a fixed number of trials. Suppose $m>0$ eligible opportunities allow at most one success each, with $Y_{\rm cnt}$ successes in total. With the same predicted probability for each trial, summing binary cross-entropy over individual successes and failures is equivalent to applying binary cross-entropy to the success proportion $Y_{\rm cnt}/m$ with weight $m$. For a binomial model, the full negative log likelihood also contains a prediction-independent term $-\log\binom{m}{Y_{\rm cnt}}$. Verify the binomial trial assumptions.

**Combining losses does not establish independent replication.** Suppose that conditional on the inputs and trial count, each trial in a group has success probability $p$ and every pair has correlation $\rho$. Then

$$
\operatorname{Var}(Y_{\rm cnt}\mid X,m)
=mp(1-p)\{1+(m-1)\rho\}.
$$

For $m>1$, $0<p<1$, and $\rho>0$, this exceeds the binomial variance with the same $m$ and $p$. The algebraic identity for individual losses still holds. Uncertainty estimates must account for dependence. Aggregating too early can also discard information that varies across opportunities. See [Klar and Donner (2001, Equation 1)](https://doi.org/10.1002/sim.1115) for the variance of a mean under equal correlation, and [Chapter I §3.1](../selection/support.md#31-count-records-independent-sources-and-informative-events-separately) for independent sources and informative events.

### 6.2 When to use exposure as a fixed offset

For positive exposure and a positive rate, if the expected count must be proportional to exposure at fixed other inputs, set

$$
\mu(z,e)=e\,r(z),\qquad
\log\mu(z,e)=\log e+\eta(z),\qquad r(z)=\exp\{\eta(z)\}.
$$

The *offset* $\log e$ enters the linear predictor with coefficient fixed at 1. It varies across observations, whereas the fitted intercept is common to all. Treating $\log e$ as an ordinary feature with an estimated coefficient allows the elasticity of the mean with respect to exposure to differ from 1.

Write $n_i$ for the observed count on record $i$. First group independent predictions by exposure and compare $\sum_i n_i$ with $\sum_i\widehat\mu_i$ within groups. Then compare a model with a freely estimated exposure effect. If bias varies systematically with exposure, check unit conversions, recording rules for short observation periods, how exposure was determined, and the proportionality assumption. If the event itself ends observation, realized exposure may encode outcome information unavailable at prediction time.

**Why can Poisson loss estimate a mean?** For a nonnegative response, omit prediction-independent terms and write $d(y,a)=a-y\log a$ for $a>0$. With conditional mean $\mu$, the conditional risk is $a-\mu\log a$ and its derivative is $1-\mu/a$. For $\mu>0$, the unique minimizer is $\mu$. If $\mu=0$, the loss approaches its infimum as $a\downarrow0$. A finite log-scale predictor cannot produce an exact zero. Because the expression omits terms depending only on the observation, individual losses can be negative. Use the same constants and normalization across models.

The calculation uses only the conditional mean. If the conditional count variance exceeds the mean, review uncertainty estimates and any need for tail predictions separately. When using an exponential mean model, also verify the form of the mean itself. See [Santos Silva and Tenreyro (2006, §III)](https://doi.org/10.1162/rest.88.4.641) on Poisson pseudo-maximum likelihood.

### 6.3 When a count offset and a weighted rate are equivalent

For one record with count $n$, exposure $e>0$, and predicted rate $r>0$, substitution gives

$$
d(n,er)=er-n\log(er)
=e\,d(n/e,r)-n\log e.
$$

The last term is independent of the model parameters. Thus **the Poisson loss data terms differ only by a constant when you fit counts with a log link and offset $\log e$ or fit rates $n/e$ with weight $e$.** Use the same records and rate function class, with equivalent relative regularization. If one implementation divides by record count and the other by total exposure, convert as in §4.3. Rates can be nonintegral. In that case, the same expression serves as a mean loss.

| Implementation | Training inputs | Prediction checks |
|---|---|---|
| [Generalized linear model (GLM) in statsmodels 0.15.0](https://www.statsmodels.org/v0.15.0/generated/statsmodels.genmod.generalized_linear_model.GLM.html), Poisson family and log link | Use counts as the response. Supply either `exposure=e` or `offset=log(e)`. Count the exposure once. | According to [`GLM.predict`](https://www.statsmodels.org/v0.15.0/generated/statsmodels.genmod.generalized_linear_model.GLM.predict.html), passing new `exog` discards the exposure and offset from fitting. Supply the target exposure explicitly and verify the returned scale. |
| [scikit-learn 1.7 insurance claim frequency example](https://scikit-learn.org/1.7/auto_examples/linear_model/plot_tweedie_regression_insurance_claims.html#frequency-model-poisson-distribution) | Fit `PoissonRegressor` to count divided by exposure, with `sample_weight=e`. | The prediction is a rate per unit of exposure. For the expected count in the target period, multiply by that period's exposure. |

Under squared loss, $(n-er)^2=e^2(n/e-r)^2$. Recovering count-scale loss on the rate scale requires weight $e^2$ in place of $e$. **The loss and the scale on which you score predictions determine the power of exposure to use.**

### 6.4 Handle zero exposure and unknown future exposure

- **Zero exposure and zero count.** If there was genuinely no opportunity for an event, the record supplies no direct information about the rate under proportionality. Avoid $0/0$ and $\log 0$. For a request the service must handle, return the count implied by the verified operational conditions and retain the request in evaluation.
- **Zero exposure and a positive count.** Check record boundaries, missing-value codes, exposure units, and event assignment. Replacing zero with a tiny positive value creates an extreme rate and conceals the inconsistent definitions.
- **Unknown future exposure.** If you deliver a count for a specified exposure scenario, label that scenario. To predict the expected count before you know future exposure, average over its conditional distribution. With random exposure $E$ and the proportionality assumption above, $\mathbb E[Y_{\rm cnt}\mid Z]=r(Z)\mathbb E[E\mid Z]$. If the rate also depends on exposure, calculate $\mathbb E[E\,r(Z,E)\mid Z]$ or fit counts directly. Never use subsequently observed exposure as if it had been known at prediction time.

## 7. Plan how to recover the original scale before transforming the response

### 7.1 Separate the response transformation from the choice of link

Fitting a linear function on a log scale can represent very different statistical problems.

| Design | Quantity estimated directly | Result after exponentiation |
|---|---|---|
| Squared loss on $\log Y$, requiring $Y>0$ | $\mathbb E[\log Y\mid X]$ | Conditional geometric mean |
| Quantile loss on $\log Y$, requiring $Y>0$ | Conditional $\tau$ quantile of $\log Y$ | Conditional quantile of $Y$ at the same level |
| Log link for the conditional mean of the original response | The predictor in the mean model represents $\log\mathbb E[Y\mid X]$. | Conditional arithmetic mean on the original scale if the mean model holds |

A log link requires the modeled conditional mean to be positive. Whether individual responses can be zero depends on the family, loss, and implementation. Poisson loss in §6 permits zeros. Taking the logarithm of the response requires strictly positive values. A log link still needs a loss that identifies the desired mean. With squared loss on $\log(1+Y)$, directly inverting the transformation yields the conditional geometric mean of $1+Y$ minus 1.

If $T$ is continuous and strictly increasing on the response range, $Y\le a$ and $T(Y)\le T(a)$ describe the same event, and strict inequalities are preserved as well. Thus applying $T^{-1}$ to a conditional quantile in its domain recovers an original-scale quantile at the same level. If a single value is required, use the lower quantile convention in §2.2. For nonunique medians, choosing the midpoint of the optimal interval on each scale can break this correspondence. When 1 and 9 occur with equal probabilities, the original-scale midpoint is 5. Exponentiating the log-scale midpoint yields 3.

This property concerns ideal conditional quantiles. Fitting a restricted model on the original and log scales assigns different costs to approximation errors on large and small outcomes. After inversion, the actual fits can differ. For original-scale MAE, retain median regression on the original scale as a comparator and compare in the original units.

### 7.2 What else do you need to recover the mean from a log-scale fit?

For $Y>0$, assume $\mathbb E[\lvert\log Y\rvert\mid X=x]$ and the original-scale expectation are finite. Let $m(x)=\mathbb E[\log Y\mid X=x]$ and $\epsilon=\log Y-m(X)$. The identity

$$
\mathbb E[Y\mid X=x]
=\exp\{m(x)\}\underbrace{\mathbb E[\exp(\epsilon)\mid X=x]}_{s(x)}
$$

shows that even with known $m(x)$ you still need a conditional correction factor $s(x)$. Jensen's inequality gives $s(x)\ge1$. Whenever variation remains at fixed $x$, exponentiating the true log mean alone understates the conditional arithmetic mean.

A counterexample shows which information is missing. Suppose $\log Y$ is either identically 0 or equally likely to be $-c$ and $c$. Both distributions have log mean 0. Their original-scale means are 1 and $(e^c+e^{-c})/2$, respectively. For $c>0$, no fixed inverse function receiving only that log mean can give both correct answers.

| Available evidence | Possible recovery method | Evidence against this choice |
|---|---|---|
| Conditional log residuals are normal with mean zero and variance $\sigma^2(x)$. | Use $\exp\{m(x)+\sigma^2(x)/2\}$. | Errors in the tails, skewness, or the variance model lead to systematic errors in the original-scale mean. |
| The expected exponentiated residual is approximately constant across conditions. | Estimate a common multiplier and validate on the original scale. | The multiplier varies systematically by input, period, or prediction level. |
| The expected exponentiated residual clearly depends on $x$ and enough independent data are available. | Estimate a conditional correction factor and retain a comparable original-scale mean model. | Small local samples, extreme observations that dominate estimation, or a changed relationship after refitting undermine the correction. |
| Only the log mean is available, with no residuals, distributional assumptions, or calibration data. | Obtain paired predictions and outcomes again, or directly fit the original-scale mean. | Without further evidence, reporting the exponentiated log mean as the arithmetic mean is unjustified. |

[Duan (1983, §3, Equation 3.1, and §4)](https://doi.org/10.1080/01621459.1983.10478017) proposed *smearing estimation*, which uses the empirical residual distribution for retransformation. For a log response, the common multiplier estimate is

$$
\widehat s=\frac{1}{n}\sum_{i=1}^n\exp\{\log y_i-\widehat m(x_i)\}.
$$

The original derivation assumes a transformed regression model and a common error distribution, among other conditions. In practice, the key question for a common multiplier is whether the conditional expectation of the exponentiated residual is stable. Equal variance alone guarantees neither equal higher moments nor equal exponential moments. [Manning and Mullahy (2001)](https://doi.org/10.1016/S0167-6296(01)00086-8) compare the bias and precision of log transformations and mean models under different data-generating processes.

On independent data, group predictions by level and by known fields that may influence variability. Compare each group's observed mean with its corrected predicted mean on the original scale. Also inspect the group average of $\exp\{\log Y-\widehat m(X)\}$. If log residuals are approximately normal and centered at zero in each group but variances differ substantially, the group with greater variance needs a larger correction factor. A single multiplier between the two required values underpredicts the high-variance group's mean and overpredicts the low-variance group's mean. Even when variance differs, examine the conditional expectation of the exponentiated residual directly.

Flexible models can make training residuals too small. As an engineering check, consider estimating the correction from a separate holdout or from out-of-fold predictions, where the fit excludes the predicted case and respects group and time restrictions. The resulting factor also reflects the upstream model's prediction error at the corresponding training size. Validate the entire retransformation procedure on another set of held-out requests and recheck it after the final refit.

### 7.3 Choose a mean model for genuine zeros and right-skewed continuous positive values

Establish what zero means first. If it indicates genuine nonoccurrence and positive values are continuous and strongly right-skewed, compare fitting the overall mean directly with fitting occurrence probability and the positive conditional mean separately. If zero reflects reporting delay or missing observation, resolve the supervision problem in §5 first. A mean model cannot directly supply a median or other quantile.

**Two-part model.** For $Y\ge0$, where positive outcomes have support, the law of total expectation gives

$$
\mathbb E[Y\mid X=x]
=P(Y>0\mid X=x)\,
\mathbb E[Y\mid Y>0,X=x].
$$

Use all eligible observations to estimate the probability of a positive value. Fit the conditional mean among positive observations only, for example with Gamma regression and a log link. The two parts can use different features and constraints. This is useful when you need both occurrence probability and positive magnitude or have evidence of different mechanisms. With few positive observations, the second fit may be unstable. If you fit on the logarithm of the positive responses, recover the arithmetic mean as in §7.2 before multiplying.

**Direct fit of the original-scale mean.** If you need only the overall mean, start with Tweedie regression and a log link. Write $\xi$ for the variance power, called `power` in the implementation. For $1<\xi<2$, Tweedie deviance allows nonnegative responses and requires strictly positive predicted means. At $\xi=2$, Gamma deviance requires strictly positive observations as well. Avoid adding arbitrary small constants to zeros to force compatibility with Gamma loss.

To see why both losses can estimate a mean, consider half the unit deviance. For a predicted mean $a>0$, define

$$
L_\xi(y,a)=\int_y^a (t-y)t^{-\xi}\,\mathrm dt,
\qquad
\frac{\partial L_\xi(y,a)}{\partial a}=\frac{a-y}{a^\xi}.
$$

For $y=0$ and $1<\xi<2$, the integral equals $a^{2-\xi}/(2-\xi)$. For $\xi=2$ and $y>0$, $L_2(y,a)=y/a-1-\log(y/a)$. If the relevant risks are finite and $\mu(x)=\mathbb E[Y\mid X=x]>0$, the derivative of conditional risk with respect to $a$ is $(a-\mu(x))/a^\xi$. It changes from negative to positive at the true mean. Changing the variance power preserves the conditional mean target but alters how a restricted model trades off errors at different magnitudes. Where the true conditional mean is zero, a finite log-scale predictor can only approach the boundary.

**How the variance power affects fitting.** On the mean scale, conditional risk has curvature $\mu^{-\xi}$ at $a=\mu$. For small absolute errors of equal size, increasing $\xi$ gives low-mean regions more influence relative to high-mean regions. With the log link $\eta=\log\mu$ and variance model $\operatorname{Var}(Y\mid X)=\phi\mu^\xi$, the working weight for the linear predictor in Fisher scoring is

$$
\frac{(\mathrm d\mu/\mathrm d\eta)^2}{\phi\mu^\xi}
=\frac{\mu^{2-\xi}}{\phi}.
$$

At a common dispersion $\phi>0$, the Poisson working weight is proportional to the mean, the Gamma weight is constant, and the intermediate Tweedie weight grows sublinearly with the mean. These are internal working weights. Passing them again as external sample weights (§4.2) further changes the objective. See [Smyth and Jørgensen (2002, §2 and §3.1)](https://doi.org/10.2143/AST.32.1.1020).

If you assume a full compound Poisson–Gamma distribution, the response is the sum of a Poisson number of independent Gamma increments. Fixing the variance power and dispersion links the probability of zero to the mean. Fitting the mean by Tweedie deviance alone gives no guarantee that the implied zero probability is accurate. If you need that probability as a separate output, validate it directly or retain a two-part comparator. See [Yang (2024, §1)](https://doi.org/10.1093/biomtc/ujae007).

**Choosing among models.** With [scikit-learn 1.7 `TweedieRegressor`](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.TweedieRegressor.html), set `link="log"` and explicitly select candidate powers in $1<\xi<2$. As an initial engineering trial, start at `power=1.5`, the midpoint of that range. If errors differ systematically between low- and high-mean regions, compare `1.2` and `1.8` to test the change in relative influence derived above. Retain a change only if the common evaluation score and group totals justify it. These proposed values test sensitivity. The best setting requires evidence from the task.

Hold prediction times and observations fixed. Compare the two-part model, direct Tweedie regression, and an original-scale squared-loss model. Evaluate every candidate on the full independent sample, including zeros, using the same mean-consistent score and checking bias in group totals. If you use [Tweedie deviance](https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.mean_tweedie_deviance.html), keep the evaluation power fixed across candidates within each comparison. Deviances computed at each model's own training power are not directly comparable. For $1<\xi<2$, all predictions must be strictly positive at evaluation. If any method can produce zero or negative values, use a common measure such as original-scale mean squared error. If clipping is necessary, specify the clipping rule in the prediction procedure and repeat the comparison on the delivered outputs.

**Quantile targets.** Let $p_0=P(Y=0\mid X=x)$. Under the lower quantile convention, report 0 when $\tau\le p_0$. When $\tau>p_0$, take the quantile at level $(\tau-p_0)/(1-p_0)$ of the conditional distribution of positive values. Multiplying a positive-value quantile by the probability of a positive value generally fails to recover the overall quantile.
