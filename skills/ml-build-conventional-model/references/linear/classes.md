# Estimate probabilities, margins or ordered outcomes

Chapter IV · [§1–2](fit.md) · [§3](penalty.md) · [§4](response.md) · **§5** · [§6](robust.md) · [§7–8](solver.md) · [§9–10](updates.md)

For a chosen classifier use the first fit in §5.1, §5.2 or §5.3. Check §5.4 for ordered categories. Read the weight correction below §5.1 only if sampling or weighting changes the event probabilities.

Reported checks used scikit-learn 1.7.1. The ordinal check used a direct SciPy fit. The statsmodels 0.15.0 and Vowpal Wabbit notes use source or documentation.

Compressed sparse row (CSR).

## 5. Distinguish class probabilities, margins and ordered categories

### 5.1 Check what the binary logistic score represents

#### First fit for a binary probability

Use the same event, positive class, cutoff and row keys throughout. Fit transformations inside each training split. With representative sampling, start with unit weights and no class balancing. Otherwise establish the effective weights and read **Class weights combined with sampling** below. Check that both classes have positive total weight. Standardize nonconstant continuous columns using the training weights. Preserve sparse storage where necessary. Save the column order, scales, class mapping and model together.

For a free intercept and no offset, start with [scikit-learn 1.7 logistic regression](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LogisticRegression.html), binary log loss, `solver="lbfgs"` and an $L_2$ penalty on slopes. Let $W$ be the sum of effective training weights and $p$ the weighted event fraction. A column with weighted variance one and mean zero has curvature $p(1-p)$ at the intercept-only fit. As an engineering trial, set the mean-loss penalty coefficient to $\lambda_2=0.1p(1-p)$ for the term $\lambda_2\lVert\beta\rVert^2/2$. Set [$C=1/(W\lambda_2)$](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_logistic.py#L450-L458) for this implementation. Recompute the rule inside each fit. Correlation between columns changes curvature along their joint directions. The rule supplies a starting scale only.

Verify convergence, separation, positive-class order and probability quality on independent predictions. Try ten times the penalty for unstable coefficients or extreme predictions and one tenth for excessive shrinkage. Compare on the same eligible requests against the simpler predictor. If the preferred setting is at an improving endpoint, extend the range. For unscaled inputs or different penalties use [§3.4](penalty.md#34-set-the-initial-search-range-from-the-problem-scale). Check [solver restrictions](solver.md#71-exclude-interfaces-that-cannot-express-the-objective) for constraints or implementation changes.

#### Interpret a binary score

Encode the positive class as 1 and let $q_i=\operatorname{expit}(\eta_i)=1/(1+\exp(-\eta_i))$. The log loss for one record is

$$
L_i=\log(1+\exp\eta_i)-y_i\eta_i
=\log(1+\exp(-s_i\eta_i)),\qquad s_i=2y_i-1 .
$$

Compute the second expression directly with `logaddexp(0, -s*eta)`. Converting extreme scores to probabilities before taking logarithms can turn a finite loss into infinity. For a free unpenalized intercept and penalized slopes, stationarity in the intercept requires $\sum_i w_i(q_i-y_i)=0$. With an intercept alone and no offset, the solution is the log odds of the weighted positive rate, provided that both classes have positive effective weights.

**Class weights combined with sampling.** Let $\pi(x)$ be the positive probability in the target population. For class $j$ at input $x$, let $b_j(x)>0$ be its inclusion probability times its subsequent training weight. When $0<\pi(x)<1$ and the score can vary freely at each $x$, log loss is minimized by

$$
\eta^\star(x)=\operatorname{logit}\pi(x)+\log\frac{b_1(x)}{b_0(x)}.
$$

At probability endpoints, the corresponding optimum is a limit at an infinite score. A constant ratio permits subtraction of the constant log shift under the model assumptions. A ratio that varies with features cannot be corrected by a single intercept adjustment. If the shift is known, include it as a fixed training offset so that the free component represents population log odds. Remove the training offset for population predictions. Inverse probability weighting is another option under an appropriate sampling design. Intercept correction, fitting with an offset and reweighting records generally give different results for restricted, regularized models. See [Wang, Zhang and Wang (2021, §§3–4)](https://proceedings.neurips.cc/paper_files/paper/2021/file/a51c896c9cb81ecb5a199d51ac9fc3c5-Paper.pdf) on nonuniform negative sampling.

**Reported check.** Two records with a single column of ones and labels $(0,1)$ were fitted with `LogisticRegression(penalty=None, fit_intercept=False, solver="lbfgs", tol=1e-11, max_iter=10000)`. Weights $(49,1)$ gave a positive probability of 0.02. Multiplying the positive contribution by another 50 gave $50/99\approx0.50505$. Subtracting $\log 50$ from the second score restored 0.02. If weighting has already reconstructed the population or calibration directly targets the population probability, check whether the shift has already been removed.

**Automatic class balancing.** Let $W_j$ denote the sum of sample weights in class $j$ before applying class weights. Assume positive weight in each of $K$ classes. On the binary `lbfgs` path above, the [1.7.1 logistic regression implementation](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_logistic.py#L301-L339) calls [`compute_class_weight`](https://scikit-learn.org/1.7/modules/generated/sklearn.utils.class_weight.compute_class_weight.html). With `class_weight="balanced"`, the class factor is $W/(K W_j)$. For the same weights $(49,1)$, the factors are $25/49$ and 25, giving both records an effective weight of 25. The reported constant probability was 0.5. If existing weights already correct sampling or represent application costs, check whether further balancing serves the objective.

**Acceptance checks.** Verify `classes_` and the direction of the score. Reconstruct each effective weight. Use independent predictions that reflect the target population and time order to check probability levels, log loss and high-cost regions. If probabilities remain reliable and only the relative costs of false positives and false negatives have changed, revisit the decision threshold first. If the probability mapping needs refitting, allocate training and evaluation data according to the calibration procedure in [Chapter XI §6.1](../predictions/calibration.md#61-trace-one-calibration-score-to-its-sources).

### 5.2 Identify estimable contrasts in multinomial logistic regression

**First fit.** For mutually exclusive classes with adequate support, use joint multinomial log loss, free intercepts and quadratic shrinkage. With scikit-learn 1.7, try `LogisticRegression` with `lbfgs`, fixed training-fold feature scales and `C=1` as a reference at fixed weight scale. Compare tenfold changes in either direction. Increase shrinkage if rare classes have unstable scores. Check class order, convergence and the required per-class results. For overlapping labels see Chapter IX §6.1.

For $K$ mutually exclusive classes, let $\eta_k=a_k+x^\top\beta_k$. Multinomial logistic regression gives

$$
q_k=\frac{\exp(\eta_k-m)}{\sum_j\exp(\eta_j-m)},\qquad
m=\max_j\eta_j .
$$

Subtracting the same maximum preserves probabilities and reduces the risk of exponential overflow. The derivative of one observation's cross-entropy with respect to score $k$ is $q_k-\mathbf1\{y=k\}$. Each observation affects every class. For a pair of classes, $\log(q_k/q_j)=\eta_k-\eta_j$.

Adding a common linear function to all scores leaves the probabilities unchanged. Choose a reference class or impose sum-to-zero constraints. For example, with $K\ge3$ and `lbfgs`, [scikit-learn 1.7 multinomial logistic regression](https://scikit-learn.org/1.7/modules/linear_model.html#multinomial-case) retains $K$ parameter vectors. With equal, strictly positive quadratic penalties on class slopes, subtracting their common mean minimizes the sum of squared norms. Thus $\sum_k\beta_k=0$ at the optimum. Unpenalized intercepts retain a common shift. In [statsmodels 0.15.0 `MNLogit`](https://www.statsmodels.org/v0.15.0/generated/statsmodels.discrete.discrete_model.MNLogit.predict.html), the class in column 0 of the predicted probability matrix is the reference. Ordinary `fit` uses unpenalized likelihood.

**Preserve class contrasts when transferring a penalty.** Let $b_k=\beta_k-\beta_0$, $b_0=0$ and $\bar b=K^{-1}\sum_k b_k$. The symmetric quadratic penalty in reference-class coordinates uses

$$
\sum_k\lVert b_k-\bar b\rVert_2^2
=\sum_{k\ne0}\lVert b_k\rVert_2^2-K\lVert\bar b\rVert_2^2 .
$$

Simply summing squared norms over $K-1$ coefficient vectors omits the last term. Probabilities can then differ even with the loss denominators aligned. Match class order first, then compare score differences, probabilities and penalties expressed in the same coordinates.

For requirements on a nonlinear output, inspect the scores jointly. If increasing a raw variable never decreases the score difference between class $k$ and any competitor, then $q_k$ is nondecreasing because $q_k^{-1}=1+\sum_{j\ne k}\exp(\eta_j-\eta_k)$. Restricting the sign of a coefficient for class $k$ alone generally falls short. Recompute derived columns before comparing complete score differences.

**Comparison with one-versus-rest.** This strategy fits $K$ separate binary problems and can use different weights and learners. The outputs need not sum to one. Normalization by the prediction interface still permits different training objectives. For probabilities over mutually exclusive classes, use joint multinomial log loss as the first comparator. If labels can co-occur, identify the actions in [Chapter IX §6.1](../outputs/supervision.md#61-define-the-action-before-the-response-matrix) and check incomplete supervision in [Chapter IX §7.1](../outputs/supervision.md#71-distinguish-unobserved-outcomes-from-confirmed-negatives).

### 5.3 When to choose a linear margin classifier

**First fit.** With fixed features and weights, try a quadratic penalty and squared hinge loss with `LinearSVC`, one classifier per class against the rest for multiclass tasks. Start at $C=1$ and compare tenfold changes. Smaller $C$ increases relative shrinkage. Compare to logistic regression on the same splits. Choose the solver and extend the range as needed in [§7.1](solver.md#71-exclude-interfaces-that-cannot-express-the-objective). Check score direction, class order and convergence before comparing decisions.

For binary labels $s_i\in\{-1,1\}$, define the margin $m_i=s_i\eta_i$. Hinge loss is $(1-m_i)_+$ and squared hinge loss is $(1-m_i)_+^2$. Beyond a margin of 1, neither loss uses the record to move the decision boundary. Under squared hinge loss, the influence of a strongly negative margin grows with its magnitude. If a few possibly mislabeled texts with large feature norms dominate the fit, inspect loss type, row normalization and class weights separately.

A common binary objective with a quadratic penalty is

$$
\frac12\lVert\beta\rVert_2^2+C\sum_i w_i(1-m_i)_+^2 .
$$

A synthetic feature with value $B$ represents the intercept $a$ through coefficient $a/B$, adding $a^2/(2B^2)$ to the penalty. Check `intercept_scaling` in both [`LinearSVC`](https://scikit-learn.org/1.7/modules/generated/sklearn.svm.LinearSVC.html) and [`LogisticRegression`](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LogisticRegression.html) with `liblinear`. Increasing $B$ weakens the relative penalty and changes the design scale. Document this difference when comparing implementations with an unpenalized intercept. See [§7.1](solver.md#71-exclude-interfaces-that-cannot-express-the-objective) for a first comparison of penalty settings with a fixed representation.

**Reported check.** For $x=(-1,1)$, labels $(0,1)$, no intercept and common weight $w$, the objective becomes $\beta^2/2+2Cw(1-\beta)_+^2$, with solution $4Cw/(1+4Cw)$. The check used CSR input and `LinearSVC(dual=False, loss="squared_hinge", fit_intercept=False, tol=1e-11, max_iter=10000, random_state=0)`. With $C=0.5$, the slopes for $w=1$ and $w=4$ were $2/3$ and $8/9$. Changing $C$ to 0.125 in the second case restored $2/3$.

For multiclass prediction, specify one-versus-rest or a joint margin objective. Raw decision scores have no direct posterior probability interpretation. When probabilities are needed, include the labels, time and storage required for independent calibration. See the [original LIBLINEAR paper](https://jmlr.org/papers/v9/fan08a.html) and [scikit-learn 1.7 support vector machine documentation](https://scikit-learn.org/1.7/modules/svm.html) for implementation details.

> **Design review example. Authorship attribution across writing prompts**
>
> **Task and limits.** Identify known authors on unseen prompts. Separate training and evaluation by prompt, macro-average recall over authors and cap total offline time. Use prompt identifiers only for splitting. The following is a proposed comparison.
>
> **Starting point.** Fix a character $n$-gram representation fitted on training data. Compare a linear support vector machine with regularized logistic regression. Start with quadratic penalties and choose $C$ according to each loss normalization. Test class balancing separately. Each author's recall denominator is the number of evaluated texts by that author. Specify how to aggregate results when an author is absent.
>
> **Changed conditions.** For dense frozen embeddings, check dimension, rank and scale, then compare the predictors on the same embeddings. Include encoding, fitting and scoring time. If both change, any measured gain supports the combined design only. Switch only if the design meets the budget and improvement on independent prompts meets the predefined criterion.

### 5.4 Preserve order and probability interpretation for ordinal outcomes

Number the ordered levels $1,\ldots,K$ from lowest to highest. A cumulative logit model is

$$
P(Y\le j\mid x)=F(c_j-\eta),\quad
\eta=o+x^\top\beta,\quad
-\infty=c_0<c_1<\cdots<c_{K-1}<c_K=+\infty ,
$$

where $F$ is the standard logistic distribution function. The probability of level $k$ is $F(c_k-\eta)-F(c_{k-1}-\eta)$. Its logarithm contributes to the log-likelihood. Expanding the label into several binary events and summing the separate losses changes the joint objective. See [McCullagh (1980, §2)](https://doi.org/10.1111/j.2517-6161.1980.tb01109.x).

**Location and order.** Shifting all cutpoints and an intercept together leaves probabilities unchanged. With free cutpoints, remove the intercept and any combination of columns that can reproduce a constant. Fix the error distribution's scale. Set $c_1=\gamma_1$ and $c_j=c_{j-1}+\exp(\gamma_j)$ for later finite cutpoints. Recover the cutpoints by accumulating the transformed increments after optimization. Tiny gaps correspond to very negative log gaps and may produce small gradients. Inspect the actual cutpoints and predicted probabilities for every level.

**Proportional odds.** Holding other coordinates and the offset fixed, a one-unit increase in coordinate $r$ multiplies the odds of $Y>j$ by $\exp(\beta_r)$ for every $j$. Check independent sample counts, separation and range overlap on both sides of each cutpoint. Compare cumulative probability calibration and loss at each cutpoint on the same validation requests. Separate binary fits by cutpoint can reveal slope differences. Formal tests must account for dependence from shared labels. See [Brant (1990)](https://doi.org/10.2307/2532457). For persistent discrepancies in a few variables, compare a [partial proportional odds model](https://doi.org/10.2307/2347760). Check that cumulative probabilities remain ordered over the permitted domain.

**Reproducible likelihood check.** For $x=0,1$, take counts across three levels of $(10,10,10)$ and $(6,9,15)$ respectively. The first two cumulative probabilities are $1/3,2/3$ and $1/5,1/2$ for the two groups. Thus $c_1=-\log 2,\ c_2=\log 2,\ \beta=\log 2$ reproduce both empirical distributions, attaining the upper bound from separate multinomial likelihoods. The reported SciPy check used the Broyden–Fletcher–Goldfarb–Shanno (BFGS) algorithm from $(\beta,c_1,\log(c_2-c_1))=(0,-1,0)$ to minimize frequency-weighted negative log-likelihood directly, with finite-difference gradients, `gtol=1e-5` and `maxiter=1000`. The estimated slope was approximately 0.693147. The largest absolute difference from empirical class proportions across both rows was below $10^{-6}$.

**Interface check.** [statsmodels 0.15.0 `OrderedModel`](https://www.statsmodels.org/v0.15.0/generated/statsmodels.miscmodels.ordinal_model.OrderedModel.html) defaults to probit. Set `distr="logit"` for the link above. Use an ordered categorical type to fix the order. Check for an implicit or explicit constant and verify coverage of all levels in every fold. A missing interior level produces equal adjacent empirical cumulative probabilities. Initialization from empirical quantiles can then yield a zero gap and a log gap of negative infinity. The [0.15.0 source](https://www.statsmodels.org/v0.15.0/_modules/statsmodels/miscmodels/ordinal_model.html) provides `transform_threshold_params` to recover cutpoints, `which="prob"` for class probabilities and `which="cumprob"` for cumulative probabilities. Supply the relevant `offset` with a new matrix. The standard likelihood has no general sample-weight or penalty argument. For noninteger weights or joint constraints, construct the intended objective explicitly and check it independently.

**High dimension or quasi-complete separation.** Let $\ell_i$ be each negative log-likelihood contribution. Minimize $W^{-1}\sum_i w_i\ell_i+\lambda_2\lVert\beta\rVert_2^2/2$ along a path from stronger to weaker regularization. Penalize only slopes. Leave all cutpoints and their transformed coordinates $\gamma_j$ unpenalized. A quadratic penalty on the entire optimization vector pulls the first cutpoint toward 0 and subsequent gaps toward 1. In high dimensions, try limited-memory BFGS (L-BFGS) with warm starts. Choose the strength by out-of-fold ordinal log loss and cumulative probability calibration. Shrinking slopes cannot resolve cutpoint degeneracy from missing levels. See [Wurm, Rathouz and Hanlon (2021)](https://doi.org/10.18637/jss.v099.i06) and their [definition of penalty factors in §3.2 of the preprint](https://arxiv.org/abs/1706.05003).

**Set the first slope penalty.** Fit the cutpoints with slopes fixed at zero in each training fold. If this gives distinct finite cutpoints, hold them fixed for the scale calculation only. For scaled predictors, take a typical positive diagonal entry of the Hessian of the weighted mean negative log-likelihood with respect to the slopes at this fit. Use $0.1$, $1$ and $10$ times that value as trial values of $\lambda_2$ (§3.4). Refit the cutpoints at each setting. Extend the range toward weaker penalties if the held-out loss keeps falling and calibration holds. Try stronger penalties if estimates fluctuate across folds and loss rises as shrinkage weakens. Persistent errors specific to a cutpoint warrant the proportional odds check above.
