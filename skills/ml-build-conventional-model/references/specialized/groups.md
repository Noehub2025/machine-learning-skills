# Estimate differences between groups

Chapter VIII · [§1](selection.md) · [§2](additive.md) · [§3](factors.md) · **§4** · [§5](kernels.md) · [§6](rules.md) · [§7](review.md)

Use §4.1 to identify the groups in future requests. Start with a random intercept in §4.2 if offsets vary. For an existing fit, go to §4.5 for prediction. Check the relevant implementation in §4.6 if the fit is singular or the requested quantity is uncertain.

Reported checks used statsmodels 0.14.6 and 0.15.0. The non-Gaussian checks used 0.15.0.

Root mean squared error (RMSE). Restricted maximum likelihood (REML).

## 4. Which differences to retain when group sizes vary widely

### 4.1 Identify the groups that future requests will come from

If a shared model repeatedly overpredicts or underpredicts for a group, check whether **group history available at prediction time** predicts this bias. Splitting training and validation by group can prevent within-group leakage. Modeling group membership exploits dependence among observations within a group. Where future requests originate and what information is admissible at prediction time govern these separate choices. Even when evaluation holds out whole groups, it can sequentially reveal the first few outcomes as they mature and then assess later predictions.

Complete pooling assumes a common relationship across groups. No pooling estimates each group independently. Partial pooling lets group estimates borrow information through a shared distribution. Estimates generally lie closer to the shared prediction when group evidence is sparse. Compare these alternatives on the same requests with the same cutoff for outcomes.

| Method | Evidence used | Conditions to fix or check |
| --- | --- | --- |
| Shared model | Fields available at prediction time independently of group identity | First include fields that directly explain group differences and check for persistent residuals within groups |
| Shared model plus historical statistics | Group counts, smoothed means, event rates, and similar information before the cutoff | Reconstruct training inputs as known at the time. Estimate the smoothing center and strength within training. Check groups with little or no history separately |
| Penalized group indicators | Each group's deviation from the common relationship | Match group encoding, loss denominators, and penalties. A new group has no fitted coefficient to retrieve |
| Local estimation | Similar records as in [Chapter VII §2](../neighbors/reference.md#2-make-distance-reflect-similarity-for-the-task), within or across groups | Determine whether similarity comes from group identity or location in input space. Control the history window, visibility, support, and fallback |
| Mixed-effects model | Joint estimates of shared effects and group offsets or slopes | Justify which groups can share a distribution. Inspect independent group counts, within-group design, and prediction for new groups |

**Group sampling changes the target.** For $G$ groups, let group $g$ have $m_g>0$ requests in the evaluation period with mean loss $\bar L_g$. The mean losses for a uniformly sampled request and for a uniformly sampled group followed by a uniformly sampled request within it are, respectively,

$$
L_{\rm row}=\frac{\sum_g m_g\bar L_g}{\sum_g m_g},
\qquad L_{\rm group}=\frac{1}{G}\sum_g\bar L_g .
$$

Their difference equals the empirical covariance of $m_g$ and $\bar L_g$ across groups, using denominator $G$, divided by the mean number of requests per group. If larger groups are easier to predict, averaging over requests can obscure losses in smaller groups. Calculate results separately for established groups, groups with little history, and new groups, then aggregate for the deployment target. Stratify by eligible history before each request. Final group sizes at the end of evaluation cannot guide routing at the time of prediction.

If group size correlates with unobserved group effects, sampling requests changes the distribution of effects encountered. Giving groups equal weight and then weighting records equally within each group changes the evaluation target without automatically repairing model assumptions. See [Williamson, Datta, and Satten (2003)](https://doi.org/10.1111/1541-0420.00005) on informative cluster size and marginal analysis. If groups reflect distinct generating mechanisms, refine the shared component or fit by stratum before deciding which groups can inform a common variance.

### 4.2 Calculate how much of each group's offset to retain with a random intercept

Start with a continuous response and one grouping factor. Let $x_{gi}^\top\beta$ be the shared component including the intercept. Each group shares a random offset $b_g$. Conditional on the design and group sizes, assume

$$
Y_{gi}=x_{gi}^\top\beta+b_g+\varepsilon_{gi},\qquad
b_g\sim N(0,\tau^2),\qquad
\varepsilon_{gi}\sim N(0,\sigma^2).
$$

Group effects are mutually independent. Errors are independent across rows and independent of the group effects. Initially assume both variances are positive and the common parameters known. After integrating out $b_g$, the covariance conditional on the design and group sizes is $\tau^2$ for distinct observations in one group and zero across groups. Check whether the source of repeated observations supports this assumption. Shocks affecting several groups at the same time or serial correlation between adjacent observations of an entity can cause a random-intercept model to overstate the information in new records. See [Laird and Ware (1982)](https://doi.org/10.2307/2529876) for the foundations of hierarchical modeling of longitudinal data.

Let $r_{gi}=Y_{gi}-x_{gi}^\top\beta$ denote residuals **after subtracting the shared component but before subtracting group effects**. Let $\mathcal H_g$ contain $n_g$ eligible historical observations. Multiply the Gaussian likelihood by the group-effect density, take the negative logarithm, multiply by $2\sigma^2$, and omit terms independent of $b$. Completing the square gives

$$
\sum_{i\in\mathcal H_g}(r_{gi}-b)^2+\kappa b^2
=(n_g+\kappa)(b-\hat b_g)^2+\text{constant},
\qquad \kappa=\frac{\sigma^2}{\tau^2}.
$$

Thus the conditional distribution of $b_g$ is normal with mean $\hat b_g$ and variance $V_g$, where

$$
\hat b_g=\frac{\sum_{i\in\mathcal H_g}r_{gi}}{n_g+\kappa},
\qquad V_g=\frac{\sigma^2}{n_g+\kappa}.
$$

For $n_g>0$, the retained fraction of the group mean residual is $n_g/(n_g+\kappa)$. At $n_g=\kappa$, half remains. Larger $\kappa$ gives the same amount of history less influence. With no history, the estimated offset is zero but the variance of the effect remains $\tau^2$. If the next observation's error in the same group is independent of history, its conditional predictive variance is $\sigma^2+V_g$. Substituting estimated $\beta,\sigma^2,\tau^2$ leaves uncertainty in these shared parameters out of the variance. Take particular care with few independent groups.

**When this reduces to simple smoothing.** With only a known constant $\mu$ as the common component, the prediction is $(\sum_iY_{gi}+\kappa\mu)/(n_g+\kappa)$, identical to a smoothed historical mean with the same pseudocount. With a record-specific common component, shrinkage acts on residuals adjusted for historical input differences. Adding a group's raw mean response to the current common prediction can count historical input effects twice.

**When this coincides with ridge regression.** Fix the variance ratio, use a matrix $Z$ with one indicator per group and an unpenalized common design $X$, and jointly minimize

$$
\|y-X\beta-Zb\|_2^2+\kappa\|b\|_2^2 .
$$

Solving for each $b_g$ gives the expression above. Substitution gives the generalized least squares estimate for $\beta$ under marginal covariance $\sigma^2 I+\tau^2ZZ^\top$. With full-column-rank $X$, project $y$ and $Z$ onto the orthogonal complement of its column space. Fit ridge regression without an intercept to the residualized response and indicators, then recover common coefficients from $y-Z\hat b$. For many groups, use sparse equations or grouped sums to avoid a dense projection matrix. Recheck the objective if dropping a reference group, standardizing indicator columns, or penalizing common slopes. The distribution assumed for group effects can also support variance component and predictive distribution estimates. Equal point predictions under a fixed penalty do not imply identical estimates of these quantities.

**Reported check of the denominator in penalty scaling.** Fix the common component and take one group's residuals $(2,5,8)$ with $\kappa=2$. On a three-row column of ones, scikit-learn 1.7.1's [`Ridge(alpha=2, fit_intercept=False, solver="svd")`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_ridge.py#L1012-L1018) gave $15/(3+2)=3$. Replacing the sum of three squared errors by their mean requires a penalty coefficient of $2/3$. If the loss over **all** $N$ observations is divided by $N$, divide every group's penalty coefficient by $N$. Dividing each group loss by $n_g$ and imposing equal penalties retains the same fraction of every offset and eliminates size-dependent shrinkage.

### 4.3 Where the variances come from and when to estimate them

Many repeated observations in one group improve precision for its offset but provide only one realization of a group effect. Conversely, with one observation per group, the marginal variance is $\sigma^2+\tau^2$ and the data cannot separate the components. Before fitting, document the number of independent groups, the distribution of repetitions per group, and which observations can distinguish within-group and between-group variance.

Assume $X$ has full column rank and $V=\sigma^2 I+\tau^2ZZ^\top$. For given variance parameters let $\hat\beta$ be the generalized least squares estimate and $e=y-X\hat\beta$. Gaussian maximum likelihood (ML) profiles out $\beta$ and minimizes negative twice the log likelihood, $\log\det V+e^\top V^{-1}e$ up to a constant. REML adds $\log\det(X^\top V^{-1}X)$, corresponding to variance estimation from error contrasts that eliminate fixed effects. Start with REML for a fixed common design. Direct differences of REML criteria lack a common basis when common designs differ. For likelihood comparisons, fit by ML on the same observations. Choose predictions using loss on target requests. See [Bates et al. (2015, §3)](https://doi.org/10.18637/jss.v067.i01) and [lme4 1.1-37 on refitting](https://github.com/cran/lme4/blob/1.1-37/man/merMod-class.Rd#L84-L88).

An independent calculation is possible with only a shared intercept and $G\ge2$ independent groups of $m>1$ equally weighted records each. Let $s_W^2$ be the average within-group sample variance and $s_M^2$ the sample variance of the $G$ group means, using denominators $m-1$ and $G-1$, respectively. Assume $s_W^2>0$. If every group's responses are constant within that group, the error variance can approach zero. Inspect duplicates, measurement precision, and variance boundaries first. Orthonormal within-group contrasts have variance $\sigma^2$ and group means have variance $\tau^2+\sigma^2/m$. The two sets of normal contrasts are independent. For $s_M^2>s_W^2/m$, the interior REML estimates are

$$
\hat\sigma^2=s_W^2,\qquad
\hat\tau^2=s_M^2-s_W^2/m .
$$

Otherwise the solution lies on the boundary $\hat\tau^2=0$. Reestimate $\sigma^2$ there by dividing the sum of squared residuals around the common mean over all records by $Gm-1$. With unequal sizes or additional common slopes, solve using the corresponding design and actual covariance.

**Reported check of another preparation in a known batch versus the first prediction for a new batch.** [lme4's Dyestuff data](https://github.com/cran/lme4/blob/1.1-37/man/Dyestuff.Rd#L5-L42) describe six batches of an intermediate product with five preparations per batch. The response is dye yield in grams adjusted to a standard strength. In A–F order from the [public table](https://vincentarelbundock.github.io/Rdatasets/csv/lme4/Dyestuff.csv), group means are $(1505,1528,1564,1498,1600,1470)$. Checking the equations on all 30 rows gave common mean 1527.5, $s_W^2=2451.25$, $s_M^2=2254.30$, and $\hat\tau^2=1764.05$. Each group retained about 78.25% of its deviation. The fitted mean for E was 1584.23. Direct optimization of the REML expression over the two log variances with SciPy `minimize(method="Nelder-Mead")`, initial variances $(\sigma^2,\tau^2)=(2000,1500)$, and `xatol=1e-8, fatol=1e-9` agreed to two decimal places. A six-column group indicator matrix with an unpenalized intercept and `Ridge(alpha=2451.25/1764.05, solver="svd")` gave group offsets within $10^{-10}$ of the closed form in maximum absolute difference.

Number observations 1 through 5 in table order within each batch. Hold out the same number in all six batches each time and reestimate the common mean and both variances from the remaining 24 observations. Separately, hold out each entire batch and fit on the other five. Pool all 30 held-out errors under each scheme, then compute RMSE in grams.

| Prediction case | Shared mean | Separate batch mean | Partial pooling with random intercepts |
| --- | ---: | ---: | ---: |
| Known batch with four other records | 62.64 | 55.35 | 55.26 |
| Entirely unseen batch with no history | 68.31 | No direct prediction | 68.31 |

The retained fraction varied from 0.636 to 0.871 across the five fits for familiar groups. Partial pooling improved on independent batch means by only about 0.09 grams, performing worse on two holdouts. With no group history, the two feasible methods agreed on every prediction in this balanced intercept-only model. This comparison checks only two information conditions. Record numbers have no time interpretation and six batches cannot support generalizing such a small difference. If nearly all requests concern new batches, first seek batch characteristics available for the initial prediction.

### 4.4 Extend random intercepts to slopes, nesting, and crossed effects

If deviations after subtracting the shared component show different slopes across groups for the same input $z$, retain the common slope and consider adding $b_{0g}+b_{1g}z$. Plot each group's observed range. Count groups that supply slope information and check whether an inadequate shared curve over differing input ranges explains the apparent differences. For within-group random-effect design $Z_g$ with columns 1 and $z$,

$$
\det(Z_g^\top Z_g)=n_g\sum_i(z_{gi}-\bar z_g)^2 .
$$

A group observed at a single position cannot distinguish intercept and slope through its likelihood alone. Even if the population covariance supplies two estimates, check sensitivity to assumptions outside the group's range. To distinguish within-group changes from differences in group composition, enter $z_{gi}-\bar z_g$ and $\bar z_g$ separately in the shared component and examine both slopes. See [Mundlak (1978)](https://doi.org/10.2307/1913646) on correlation between group means and random effects. In real time, use only means available then and specify a value for groups without history. A rolling historical mean changes the statistical interpretation relative to a fixed whole-group mean.

**The origin affects simplifying assumptions.** With $z'=z-c$, the same random term has intercept $b_{0g}+cb_{1g}$ and unchanged slope $b_{1g}$. Intercept–slope covariance increases by $c\operatorname{Var}(b_{1g})$. Move the origin to an interpretable, well-supported position before deciding whether to set covariance to zero. Requiring diagonal covariance again after shifting the origin changes the family of distributions the model can fit.

| Group structure | What to estimate | Cases to distinguish during evaluation |
| --- | --- | --- |
| Nested, with each lower-level unit belonging to one parent | Parent effects and lower-level effects within parents. Use joint identities for locally reused unit numbers | New units under a known parent can use its history. An entirely new parent lacks that history too |
| Crossed, with each entity type potentially meeting several members of the other | Effects for each entity type and a pair effect if needed | Evaluate unseen pairs with both endpoints familiar, one unseen endpoint, and both unseen separately. Keep each entity's effect shared across partners |
| Observed pairs with sufficient repetitions | Persistent pair-specific residuals beyond both main effects | With one row per pair, an independent Gaussian pair intercept cannot be separated from independent homoscedastic Gaussian noise. For unseen pairs, examine low-rank sharing in §3 |

Use real identity relationships to distinguish nesting from crossing. Observing each unit under one parent in this sample alone cannot establish future nesting. For high-dimensional crossed structures, count repetitions per endpoint, distinct connected partners, and isolated subgraphs before judging support for additive effects. If the entities always correspond one to one, observations identify only their combined offset and offer little basis for separating variance components.

### 4.5 Predict for established groups, new groups, and groups with fresh history

Distinguish three requests. The first asks for the mean response conditional on a specified group effect. The second asks for a group's next response given its identity and history. The third concerns a group with no usable history and requires prediction over the target distribution of groups. The last two generally require integration. Fix the population parameters. Let $h$ denote the inverse link, $\eta$ the shared linear predictor, and $z$ the new request's random-effect design vector. The mean given history is

$$
\mu(x,\mathcal H_g)=\int h(\eta+z^\top b)\,p(b\mid\mathcal H_g,x)\,db .
$$

Substitute an exactly known $b$ directly. If only $\hat b_g$ is stored, establish whether it represents a conditional mean, a conditional mode, or the solution of a penalized objective. An identity link permits direct substitution of the conditional mean. With a nonlinear link even an exact conditional mean generally leaves integration necessary. Penalized logistic regression coefficients for groups can supply conditional scores for testing but provide no distribution for integration by themselves. See [Pavlou et al. (2015)](https://doi.org/10.1186/s12874-015-0046-6) on marginal probabilities when binary response models ignore random-intercept variation.

**Log link.** For a positive conditional mean $h(u)=\exp(u)$ with $b\sim N(m,V_b)$ given the prediction information, the normal moment-generating function yields

$$
\mu=\exp\!\left(\eta+z^\top m+\tfrac12 z^\top V_bz\right).
$$

If a new group's intercept still follows $N(0,2\log 2)$, integration yields $2\exp(\eta)$ and setting the effect to zero yields only $\exp(\eta)$. If requests sample groups and their counts depend on $b$, determine the distribution encountered conditional on a request. After updating with non-Gaussian history such as Poisson counts, the conditional distribution of group effects is generally no longer Gaussian, so the formula need not apply. A log link describes the response mean. Fitting the expected log response also requires retransformation at the observation level.

**Reported check of how even a little history changes the integral.** Let $s(u)=1/(1+\exp(-u))$ and use only a random intercept with the same normal prior. With no history and $\eta=\log 3$, $s(\eta)=0.75$, whereas $\mathbb E[s(\eta+b)]$ is about 0.704051. Now take three historical records, independent given $b$, with shared predictors zero and two positive outcomes. For a new request with shared predictor zero, let $\phi_\tau$ be the zero-mean normal density with standard deviation $\tau=\sqrt{2\log 2}$. The updated prediction is

$$
\frac{\int s(b)^3[1-s(b)]\,\phi_\tau(b)\,db}
{\int s(b)^2[1-s(b)]\,\phi_\tau(b)\,db}
\approx 0.578255 .
$$

SciPy `quad` used $b=\tau u$ over $u\in[-12,12]$ with absolute and relative tolerances $10^{-12}$. The same posterior had mean intercept about 0.367695. Substitution into $s$ gave 0.590902, measurably different on the delivered probability scale. This integration range applies only to these parameters. Check integration error for extreme base rates, extensive histories, or higher-dimensional effects. If necessary, use adaptive quadrature around the conditional mode or sample from the conditional distribution to check the approximation. Finally assess probability calibration and actual decisions by history size and prediction path.

### 4.6 Identify singular fits and verify prediction interfaces for Gaussian and non-Gaussian models

The following checks use the Gaussian linear mixed model interface in statsmodels 0.15.0. Verify variances and predictions against the independent solution in §4.3, then test the execution path when a group variance reaches the boundary.

| Behavior to verify | Starting point and check |
| --- | --- |
| Random intercepts and slopes | In [`MixedLM.from_formula`](https://github.com/statsmodels/statsmodels/blob/v0.15.0/statsmodels/regression/mixed_linear_model.py#L935-L1025), use common formula `"y ~ z"` with `groups="g"`. Set `re_formula="1"` explicitly for a random intercept and `"1 + z"` to investigate random slopes. Inspect the actual random-effect design columns |
| Lower-level identities | Use `vc_formula={"sub":"0 + C(sub)"}` for nested random intercepts. Each top-level group processes these columns independently. For two crossed sets of independent random intercepts, put all rows in one top-level group, specify two variance components, and check for unintended common random intercepts. See [implementation scope](https://www.statsmodels.org/v0.15.0/mixed_linear.html) |
| Variance estimation | [`fit`](https://www.statsmodels.org/v0.15.0/generated/statsmodels.regression.mixed_linear_model.MixedLM.fit.html) defaults to `reml=True`. Check `scale`, `cov_re`, and `vcomp` on the result for error variance, group-effect covariance, and additional variance components. The optimization vector need not report variances in original units |
| Inclusion of group effects in predictions | [`MixedLM.predict`](https://github.com/statsmodels/statsmodels/blob/v0.15.0/statsmodels/regression/mixed_linear_model.py#L1153-L1183) computes only the shared component. [`fittedvalues`](https://github.com/statsmodels/statsmodels/blob/v0.15.0/statsmodels/regression/mixed_linear_model.py#L2661-L2682) adds group effects for training rows. For a new request with history, retrieve conditional means by group and combine in design column order. Training fits cannot serve directly as predictions for unseen outcomes |

**Reported check against known results.** For Dyestuff in §4.3, specify `MixedLM.from_formula("Yield ~ 1", groups="Batch", re_formula="1", data=DY)` and call `fit(reml=True, method="bfgs", gtol=1e-10, maxiter=2000)`. Version 0.15.0 gave error variance 2,451.25 and random-intercept variance 1,764.05. Group E had conditional offset 56.733188. The result's `predict()` gave 1,527.5 while `fittedvalues` for the corresponding training rows gave 1,584.233188. Version 0.14.6 agreed. Checking only the common prediction would miss a group adjustment of 56.73 grams.

**Distinguish three questions when checking a fit.**

1. **Does the design distinguish the variance components?** Check within-group repetitions, coverage of slope directions, crossings among groups, and rank of the shared design. Switching optimizers cannot separate identical covariance components.
2. **Is the optimum near a boundary?** Inspect each random-effect covariance block's eigenvalues and associated directions. In low dimensions, look for nearly zero variances or correlations near plus or minus one. In higher dimensions, only a linear combination may have variance near zero. Examine profile likelihood and held-out performance along that direction. First try removing unsupported correlations, random slopes, or entire group effects. See [singularity diagnostics in lme4 1.1-37](https://github.com/cran/lme4/blob/1.1-37/man/isSingular.Rd#L19-L44).
3. **Do both numerical fitting and prediction work?** Center and scale in meaningful units. Check objective changes in feasible directions at the boundary. Compare objectives and predictions across starts and optimizers. Substantially different group predictions at similar objective values suggest weak identification. Even a statistically meaningful boundary solution can cause [statsmodels' `random_effects`](https://github.com/statsmodels/statsmodels/blob/v0.15.0/statsmodels/regression/mixed_linear_model.py#L2729-L2747) to fail if the group-effect covariance cannot be inverted. Remove zero-variance directions, refit, and replay familiar and new groups. Record any switch to the shared component after failure.

**Reported check of random-effect retrieval after convergence.** Use four independent groups of three rows each, with $x=(-1,0,1)$ and $y=(0,1,0)$ in each. Fit a common intercept and one random slope. Fix the variance ratio deliberately to reach the boundary exactly. This test leaves open whether free estimation would reach zero.

Specify `MixedLM.from_formula("y ~ 1", groups="g", re_formula="0 + x", data=D)`. Set `mask=MixedLMParams.from_components(fe_params=np.ones(1), cov_re=np.zeros((1,1)))`, rebuild for each $s$, and call `fit(reml=True, method="lbfgs", start_params=np.array([s]), free=mask)`. Under the [default square-root parameterization](https://github.com/statsmodels/statsmodels/blob/v0.15.0/statsmodels/regression/mixed_linear_model.py#L671-L675), the [`free` mask](https://github.com/statsmodels/statsmodels/blob/v0.15.0/statsmodels/regression/mixed_linear_model.py#L2287-L2295) fixes the ratio of slope variance to error variance at $s^2$. Both settings returned `converged=True` and `scale=8/33` with a shared prediction of $1/3$ for every row.

| $s$ | Random slope variance | `random_effects` | `fittedvalues` |
|---|---:|---|---|
| $10^{-4}$ | $(8/33)\times10^{-8}$ | Zero slopes for all four groups | $1/3$ for each row |
| $0$ | 0 | `ValueError` | `ValueError` |

Results agreed in [0.15.0](https://github.com/statsmodels/statsmodels/blob/v0.15.0/statsmodels/regression/mixed_linear_model.py#L2741-L2746) and [0.14.6](https://github.com/statsmodels/statsmodels/blob/v0.14.6/statsmodels/regression/mixed_linear_model.py#L2489-L2505). Both settings triggered boundary warnings. Zero variance also triggered a singularity warning. The within-group inner product of $x$ and common residuals is zero, confirming the first row's zero slopes. The second case reduces statistically to a common-intercept model, yet the full interface still attempts to invert a zero matrix. Call every output required by the service before deployment.

**For binary or count responses.** To model an event probability or count mean conditional on group effects, specify a binomial or Poisson conditional distribution and link in a generalized linear mixed model (GLMM). `MixedLM` still fits a Gaussian linear model when given zeros and ones or counts. Non-Gaussian group models generally require numerical integration or distributional approximation in place of the closed-form normal update in §4.2.

| Requirement | Available method | Differences to check |
| --- | --- | --- |
| Estimate a binomial or Poisson model under specified priors | statsmodels 0.15.0's [`BinomialBayesMixedGLM` and `PoissonBayesMixedGLM`](https://www.statsmodels.org/v0.15.0/mixed_glm.html) | [`fit_map`](https://github.com/statsmodels/statsmodels/blob/v0.15.0/statsmodels/genmod/bayes_mixed_glm.py#L477-L502) builds a Laplace approximation at the posterior mode. `fit_vb` uses variational inference for a factorized approximation. [Random effects are independent Gaussian variables given variance parameters](https://github.com/statsmodels/statsmodels/blob/v0.15.0/statsmodels/genmod/bayes_mixed_glm.py#L124-L141). Sharing a variance cannot encode intercept–slope correlation. Inspect variance priors, design columns, and permitted covariance structures |
| Fit by approximate marginal likelihood | [lme4 1.1-37's `glmer`](https://github.com/cran/lme4/blob/1.1-37/man/glmer.Rd#L62-L72) with `family=binomial()` or `poisson()` as appropriate | `nAGQ=1` uses a Laplace approximation. [Higher-order adaptive Gauss–Hermite quadrature](https://github.com/cran/lme4/blob/1.1-37/man/glmer.Rd#L121-L133) in this version requires a single scalar random-effect term. Increase nodes where applicable and check variances, target predictions, and convergence warnings. [Deviances may be incomparable across quadrature paths](https://github.com/cran/lme4/blob/1.1-37/man/glmer.Rd#L156-L166) |
| The shared linear component leaves reproducible nonlinear residuals | Keep the grouping and compare explicit splines with joint estimation of boosted trees and random effects in GPBoost. See [Sigrist (2023)](https://doi.org/10.1109/TPAMI.2022.3168152) for non-Gaussian models | Keep history cutoffs and group structure fixed. Check familiar and new groups separately. Trees that merely memorize training records through group identifiers may offer little benefit to new groups |

**Identify which parameters the prediction interface uses.** The [shared prediction path](https://github.com/statsmodels/statsmodels/blob/v0.15.0/statsmodels/genmod/bayes_mixed_glm.py#L543-L573) of both Bayesian statsmodels models multiplies the fixed-effect design by the corresponding parameters, applying the inverse link when `linear=False`. It neither adds a group's random effects automatically nor integrates over unknown effects.

**Reported check of three predictions for one group.** Both Bayesian interfaces in statsmodels 0.15.0 fitted four groups of eight rows each. Let $j=0,1,2,3$ index groups and $i=0,\ldots,7$ index rows within each group. Set binary response $Y_{ji}=\mathbf 1\{i<2j+1\}$ and count response $j+Y_{ji}$. This controlled input checks output meaning. Each model used one fixed column of ones and four group indicators with `ident=np.zeros(4, dtype=int), vcp_p=0.5, fe_p=2.0`. All four random intercepts shared one variance parameter. Each fit independently set `rng=42, minim_opts={"gtol":1e-7, "maxiter":1000}` with this version's other defaults. All four optimizations reported success.

Let $a=\beta_0+b_0$ be group 0's linear predictor, with $a\sim N(m,V)$ under the approximate posterior. For inverse link $h$, the table compares the result object's [default `predict()`](https://github.com/statsmodels/statsmodels/blob/v0.15.0/statsmodels/genmod/bayes_mixed_glm.py#L1063-L1081), the plug-in estimate $h(m)$ using fixed and random intercepts, and the mean integrated over that same approximate posterior. The binomial calculation used standard normal quadrature as in §4.5. The Poisson calculation used $\exp(m+V/2)$ and checked it by numerical integration.

| Model and method | Default prediction | $m$ | $V$ | $h(m)$ | $\mathbb E[h(a)]$ |
|---|---:|---:|---:|---:|---:|
| Binomial, `fit_map` | 0.500000 | −0.766851 | 0.523155 | 0.317161 | 0.334437 |
| Binomial, `fit_vb` | 0.500510 | −1.141098 | 0.565788 | 0.242119 | 0.265034 |
| Poisson, `fit_map` | 1.411359 | −1.117464 | 0.396033 | 0.327108 | 0.398739 |
| Poisson, `fit_vb` | 1.322457 | −1.285370 | 0.294983 | 0.276548 | 0.320498 |

**Recover variance according to the fit.** Parameter order is fixed intercept, log group standard deviation, and four group effects. With $d=(1,0,1,0,0,0)^\top$, $m=d^\top\widehat\theta$ and $V=d^\top\Sigma d$. The [Laplace path](https://github.com/statsmodels/statsmodels/blob/v0.15.0/statsmodels/genmod/bayes_mixed_glm.py#L519-L541) centers its Gaussian approximation on the joint posterior mode and estimates $\Sigma$ by inverting the Hessian of the negative log posterior. In the first row $\operatorname{Cov}(\beta_0,b_0)$ was about $-0.11320$. Simply adding the variances overstates $V$ by about 0.22640. The [mean-field variational path](https://github.com/statsmodels/statsmodels/blob/v0.15.0/statsmodels/genmod/bayes_mixed_glm.py#L720-L762) assumes independent components. Interpret the variance vector from `cov_params()` as a diagonal matrix. Zero covariance here follows from the approximation.

For an existing group's next outcome, the default path omits its group information. Averaging over uncertainty in both group effects and shared parameters requires integration beyond substituting $m$. The last column still depends on the accuracy of the posterior approximation. Compare fitting methods on predictions and calibration for eligible future observations. The magnitudes of these four predictions cannot rank the methods.

### 4.7 Can a single group be updated independently?

For §4.2's model, freeze common coefficients, error variance, between-group variance, and input definitions. Storing $n_g$ and $S_g=\sum_i r_{gi}$ per group suffices to recompute the conditional mean and variance. For a new eligible observation, compute its residual $r$ from the shared model. Since $\hat b_g=S_g/(n_g+\kappa)$,

$$
\hat b_g^{\,\rm new}=\hat b_g+\frac{r-\hat b_g}{n_g+\kappa+1}.
$$

Adding residual 9 to the three residuals in §4.2 changes the offset from 3 to 4. Accumulating residual 6 after subtracting the old offset by mistake gives $21/6=3.5$. For corrections, remove the old contribution before adding the new one. Totals alone cannot detect duplicate writes or recover revoked values. Keep stable record identifiers and contribution details or a replayable log.

For Gaussian random slopes in independent groups, let $D$ be a positive definite prior covariance for group effects, with independent errors of equal variance. Let $Z_g$ be the within-group design and $r_g$ the vector of shared-model residuals. Store

$$
A_g=D^{-1}+Z_g^\top Z_g/\sigma^2,\qquad
c_g=Z_g^\top r_g/\sigma^2 .
$$

Solve $A_g\hat b_g=c_g$. For a new observation with random-effect design vector $z$, add $zz^\top/\sigma^2$ and $zr/\sigma^2$ to the two quantities, respectively. For random-effect dimension $q$, each dense matrix needs $O(q^2)$ storage per group and direct refactorization costs $O(q^3)$. If only common coefficients change, retaining $Z_g^\top X_g$ and $Z_g^\top y_g$ allows recomputing $Z_g^\top r_g$ under the same design. After changes to history windows, feature construction, or eligibility, check whether these statistics still suffice.

Crossed and nested effects share parent or partner state. One record may change conditional estimates for several groups. Non-Gaussian models also generally lack the simple update above. At one cutoff compare local updates against a complete conditional solution with population parameters frozen. Then compare against reestimating those parameters. Reassess the population model if residuals drift together across groups, variance ratios keep changing, or new groups come from a different distribution. For a shift in only one group, assess whether a constant within-group offset remains plausible before shortening the window or updating that group.

**Production evidence.** [LinkedIn's Photon ML account](https://www.linkedin.com/blog/engineering/open-source/open-sourcing-photon-ml) describes random effects for members and jobs, allowing job feature coefficients to vary by member. [Zhang et al. (2016, sections 4.2 and 4.3, Figures 6 and 7)](https://doi.org/10.1145/2939672.2939684) used two-stage scoring for job recommendations, generating candidate recommendations offline for online retrieval. During one week in November 2015, GLMix-Full and LR-Cosine each served a randomly selected 2% of members. Daily job application clicks were about 20% to 40% higher for the former. An offline test also reported a decline in area under the receiver operating characteristic curve (AUC) from 0.799 to 0.765 after 20 days without updates. These findings concern a particular recommendation system, its features, and its history coverage. They isolate no single random effect's causal contribution and establish no fixed retraining interval for other projects.

**When to stop.** Retain the cheaper method to maintain if history is scarce, the shared model already captures group differences, or smoothed histories and group indicators achieve the required accuracy with the same information. If gains occur only for groups with substantial history, specify when to enable that path and use an interpretable prediction rule targeting the same quantity for other groups. At release, bind population parameters, group mappings, within-group statistics, and cutoff together for restoration as described in [Chapter X §9.4](../fitting/update.md#94-can-within-group-summaries-support-population-model-updates). Follow [Chapter XI §3.3](../predictions/recover.md#33-use-the-group-history-available-at-the-cutoff) to verify which conditional or marginal quantity each path delivers.
