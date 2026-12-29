# Choose a linear fit and check identifiability

Chapter IV · **§1–2** · [§3](penalty.md) · [§4](response.md) · [§5](classes.md) · [§6](robust.md) · [§7–8](solver.md) · [§9–10](updates.md)

Start at §1.2 with the required output. If coefficients diverge, check for class separation, collinearity and poor conditioning before changing the solver.

[1. Choose the model form from the required output](#1-choose-the-model-form-from-the-required-output) · [2. Distinguish design defects, numerical problems and lack of a finite solution](#2-distinguish-design-defects-numerical-problems-and-lack-of-a-finite-solution)

Reported checks used scikit-learn 1.7.1. The ordinal check used a direct SciPy fit. The statsmodels 0.15.0 and Vowpal Wabbit notes use source or documentation.

**Given the available features, prediction target and operating limits, how do you express the statistical requirements as an estimation problem a solver can handle? How can you tell whether the delivered model solves that problem?**

Multiplying every training weight by four leaves the relative contributions of the records unchanged. One ridge implementation will shrink the coefficients less. Another, based on a weighted mean loss, will return the same solution as before. Both may report convergence. To decide which result matches the design, check the denominator of the loss, the scale of the penalty and how the solver treats the intercept.

Linear models make these relationships easy to trace. For one record, compute the prediction score and loss, then derive its contribution to the gradient or subgradient. Sum the contributions and compare them with the effects of regularization and constraints. **Specify the relationship to estimate. Check whether the data identify it, whether a finite solution exists, whether the algorithm can find it and whether the prediction procedure preserves it.** Each check usually calls for different evidence.

## 1. Choose the model form from the required output

### 1.1 Write the calculation for one prediction

Let $u$ denote the raw information for one prediction request. Construct $p$ features $x=\phi(u)$ whose coefficients are free to vary. The linear predictor is

$$
\eta(u)=o(u)+a+x^\top\beta .
$$

Here $a$ is the intercept, $\beta$ is the vector of slopes and $o$ is a known **offset**, a term with coefficient fixed at 1. With a free intercept, define $d_i=(1,x_i^\top)^\top$ and $\theta=(a,\beta^\top)^\top$. The design matrix $D$ has rows $d_i^\top$. Write $X$ for the feature matrix without the intercept column. Omit the corresponding coordinate for a model without an intercept. Let $n$ be the number of records used for fitting, $w_i\ge0$ the record weights and $W=\sum_i w_i>0$. Only records with positive weight enter the identifiability analysis.

A generalized linear model (GLM) specifies $g(\mu)=\eta$ for the conditional mean $\mu(u)=\mathbb E[Y\mid u]$. The link $g$ sets the scale on which the relationship is linear. The inverse link $g^{-1}$ maps the score to the model mean. In a standard GLM, the distribution family also specifies the conditional variance structure. Alternatively, specify only the mean and variance function and estimate the mean parameters by quasi-likelihood. These approaches support different likelihood comparisons and probability interpretations. See [Nelder and Wedderburn (1972)](https://doi.org/10.2307/2344614) and [Wedderburn (1974)](https://doi.org/10.1093/biomet/61.3.439).

“Linear” describes how the unknown coefficients enter the predictor. The features $x$ may include splines, threshold indicators, term frequencies, interactions or frozen embeddings. The same linear design can represent a quantile or classify observations using $a+x^\top\beta$. Interpret the result as a quantile or a classification score in those cases. Neither interpretation implies a conditional mean.

**Fix the units and range of the output first.** Consider a rate $r$ per unit time. With known positive exposure $e$ and a required mean count $er$, use the log link and $o=\log e$. Supply the new offset at prediction time. The inverse link then returns the mean total. If the model fits a rate, the inverse link returns that rate. Multiply it by $e$ once to deliver a total. Adding $\log e$ as an ordinary feature allows its coefficient to vary.

### 1.2 Choose a first fit that can be tested

Retain a simple comparator with the same input cutoff and evaluation procedure. It might be an intercept-only estimate, a common rate based on exposure, an existing prediction or a fixed formula that satisfies the constraints. Use it to check whether the more complex model exploits differences between requests.

| Required output | Starting point | First adjustment or check |
|---|---|---|
| Conditional mean of a continuous response | Free intercept, linear main effects, squared loss and a ridge penalty | If errors follow a reproducible curve against one raw variable, add a few justified basis functions. Compare elastic net if fewer active coefficients are desirable. |
| Nonnegative count or rate per unit of exposure | Poisson mean model with a log link and explicit treatment of exposure and weights | Check bias in totals by exposure and separately by predicted value. If the conditional variance is too large, investigate dependence and omitted structure before comparing a negative binomial model (§4.3). |
| Mean of a right-skewed response, positive or with zeros | Gamma with a log link for strictly positive values. For genuine zeros, consider Tweedie with a log link and variance power strictly between 1 and 2. | Compare loss on the original scale, totals and tail errors. Include a two-part model if zeros and positive values arise through different mechanisms. |
| Binary or unordered multiclass probabilities | Binary or multinomial logistic regression with an $L_2$ penalty | Check separation, support for each class, sample selection and calibration. If decision costs explain most errors, revisit the action rule first. |
| Probability distribution over ordered categories | Cumulative link model with common slopes and ordered cutpoints | Check cumulative probabilities at each cutpoint. If common slopes fail, relax the assumption for selected variables or compare an unordered multiclass model. |
| Class decisions, especially for high-dimensional sparse inputs | Linear support vector classifier, compared with logistic regression on the same features | Choose by the final decision metric and training budget. Include calibration costs if probabilities are also required. |
| Conditional median or another conditional quantile | Linear quantile regression at one level first | Check local coverage, tail support and multiple optima. Check for crossing when fitting several levels. |
| A location measure that permits reducing the influence of large residuals | Huber regression with an explicit scale rule | Inspect individual observations whose influence decreases. Retain a mean model for comparison if the population mean is still required. |

These starting points assume that the representation captures the main relationships. If the model must maintain a specified slope beyond the training range, encode that tail behavior and test it separately. Fit within the observed range alone cannot establish the direction of extrapolation.

### 1.3 Decide which terms belong in the design matrix

Begin with the smallest interpretable set of terms. Expand it where errors occur. Retune the penalty after each change on the same eligible samples so that changes in scale do not masquerade as gains from new features.

| Observation | Candidate revision | Check that could change the decision |
|---|---|---|
| Systematic overprediction, underprediction and overprediction in successive low, middle and high ranges of a continuous variable | Compare a piecewise linear term or spline with the linear term. | Choose knots on the training data. Check errors and extrapolation in an independent period. Reduce the number of knots if local support is weak. |
| Slopes for the same variable differ by group | Add specified interactions while retaining main effects. | Check within-group variation in the predictor. With disjoint ranges, differences in slope are hard to distinguish from nonlinearity. |
| Relationships with other variables change when a field is missing | Interact the missingness indicator with the affected predictors. | Check slopes and errors for records with and without the field and review future collection rules. An indicator alone changes only the intercept. |
| Most of a very large number of category combinations occur once | Share main effects and initially keep only interactions required by the application. | If errors persist for new combinations of familiar values, assess the factorization machines in [Chapter VIII §3](../specialized/factors.md#3-can-rare-combinations-borrow-information-from-others). |
| A reliable baseline prediction is available | Fit a correction with a fixed additive offset or an offset on the log scale. | Check availability at prediction time, consistency with the original loss and the fallback when the baseline is missing. |

For a raw continuous variable $t$, the columns $t$ and $(t-c)_+=\max(t-c,0)$ produce a continuous piecewise linear curve. With coefficients $\beta_1,\beta_2$, the slopes on either side of the knot are $\beta_1$ and $\beta_1+\beta_2$. A nondecreasing curve can have a negative second coefficient. Constrain the two slopes as shown in §8.

If the model may use only univariate nonlinearities and a few specified interactions, regression with fixed basis functions offers a straightforward comparator. For adaptive estimation of many curves, consider the additive models in [Chapter VIII §2](../specialized/additive.md#2-nonlinear-effects-and-interaction-constraints). If the main relationships involve conditional splits and explicit interactions make the matrix too large, revisit the comparison in [Chapter I §4.2](../selection/families.md#42-gradient-boosted-decision-trees) and assess the boosted trees in [Chapter V §4.1](../boosting/partitions.md#41-identify-which-distinctions-survive-histogram-construction).

## 2. Distinguish design defects, numerical problems and lack of a finite solution

### 2.1 Which predictions are unique when coefficients are not?

Let $S=\operatorname{diag}(\sqrt{w_i})$. For unpenalized weighted least squares, set $A=SD$ and $b=S(y-o)$. The objective is $\min_\theta\lVert A\theta-b\rVert_2^2$. If $A$ lacks full column rank, any least squares solution $\hat\theta$ belongs to a family of solutions

$$
\hat\theta+v,\qquad Av=0.
$$

All solutions yield the same fitted values on the positive-weight training records. On a new design row $d_*^\top$, they yield the same linear predictor if and only if $d_*^\top v=0$ for every null space direction, or equivalently, $d_*$ lies in the row space of $A$. The same criterion determines whether a linear contrast $c^\top\theta$ is estimable. With additional constraints, check only differences between feasible optima.

**Minimal counterexample.** With no intercept, let both training columns equal $(1,2)^\top$ and the response be $(2,4)^\top$. The coefficients $(2,0)$ and $(0,2)$ both fit the training rows exactly. On the new row $(1,-1)$ they predict 2 and $-2$, respectively. If the same formula produces both columns on every valid request, this row cannot occur. If the columns happened to coincide historically and can diverge in production, predictions are at risk.

| Cause | First check | Possible remedy |
|---|---|---|
| Dependence between an intercept and a full set of one-hot columns | Which contrasts need a unique interpretation? How are unknown values encoded? | Choose a reference level or impose a sum-to-zero constraint. If using a penalty, specify its shrinkage target. |
| A field is an exact sum of other fields | Does the identity hold throughout the prediction domain? | Use independent coordinates. Encode a required relationship as a fixed term or equality constraint. |
| $p$ exceeds the number of effective training rows | Does the signal span many correlated coordinates? Is variable selection necessary? | Compare ridge and elastic net first. Check prediction stability in directions absent from training. |
| A category occurs only in validation, or an interaction has no positive-weight observations | Is the training column identically zero? | Use a shared effect or fallback. A zero coefficient selected by a penalty supplies no evidence that the true effect is zero. |

A singular value decomposition (SVD) can produce the solution of minimum Euclidean norm, as in [the Linear Algebra Package (LAPACK) routine DGELSD](https://netlib.org/lapack/explore-html/d9/d67/group__gelsd_ga0bee7e1b9e7e43f59ecf2419b2759c42.html). That norm depends on the units of the coordinates. A penalty can likewise select a unique solution, but the extra criterion supplies the information about null space directions. Interpreting individual coefficients, identifying contrasts supported by historical data and delivering stable predictions are separate requirements.

### 2.2 Assess conditioning while preserving sparsity

For $A$ of full column rank, the condition number in the Euclidean norm is $\kappa_2(A)=\sigma_{\max}/\sigma_{\min}$. In exact arithmetic, $\kappa_2(A^\top A)=\kappa_2(A)^2$. When two columns point in nearly the same direction, forming the normal equations can discard the digits needed to distinguish them. The condition number measures worst-case sensitivity. Actual prediction error also depends on the residuals, the direction of the perturbation and the projections of future requests onto those directions.

**Arithmetic check.** Consider

$$
A=\begin{pmatrix}1&1\\0&10^{-8}\end{pmatrix},
\qquad
A^\top A=\begin{pmatrix}1&1\\1&1+10^{-16}\end{pmatrix}.
$$

The matrix $A$ still has full rank. Under usual binary double precision with rounding to nearest, $1+10^{-16}$ rounds to 1. Once the product has been formed in that precision, the solver cannot distinguish the two directions. Adding a constant to the diagonal changes the estimation problem. Establish whether the design calls for this shrinkage.

**Choose diagnostics according to available memory.**

1. In the actual training fold, count nonzeros on positive-weight rows. Inspect column norms, constant and duplicate columns, the intercept and categorical expansions. If weights vary widely, inspect both weighted and unweighted matrices. Very small weights can leave a direction effectively supported by only a few rows.
2. For small or moderate matrices that fit in memory, estimate numerical rank by column-pivoted QR factorization (orthogonal $Q$, upper triangular $R$) or SVD. Record the cutoff relative to the largest singular value. Vary it over a plausible range and see which predictions and contrasts change. See [SciPy `lstsq`](https://docs.scipy.org/doc/scipy-1.15.2/reference/generated/scipy.linalg.lstsq.html).
3. For large sparse matrices, estimate storage for fill-in, the new nonzeros created during factorization. Use [rank-revealing sparse QR](https://doi.org/10.1137/S0895479893244353) if feasible. Otherwise implement matrix-vector products as a [linear operator](https://docs.scipy.org/doc/scipy-1.15.2/reference/generated/scipy.sparse.linalg.LinearOperator.html). Use the condition estimate and residuals from the [least squares minimum residual method (LSMR)](https://docs.scipy.org/doc/scipy-1.15.2/reference/generated/scipy.sparse.linalg.lsmr.html) to decide whether to investigate further. When looking for small singular values with a [partial SVD](https://docs.scipy.org/doc/scipy-1.15.2/reference/generated/scipy.sparse.linalg.svds.html), check convergence and the residuals of the singular vector equations. A few large singular values cannot establish full column rank.
4. Holding the available information fixed, change units, try a more stable solver and perturb independent groups or time blocks. Compare coefficients in original units, key linear contrasts and predictions on fixed requests separately. If instability disappears with a different solver or precision, address numerical error first. If several accurate solutions remain sensitive to small data changes, investigate support and regularization.

When a model with an intercept needs centering, define the weighted mean vector $\bar x=X^\top w/W$. There is no need to store $X_c=X-\mathbf1\bar x^\top$. For arbitrary vectors $v,u$, compute

$$
X_cv=Xv-\mathbf1(\bar x^\top v),\qquad
X_c^\top u=X^\top u-\bar x(\mathbf1^\top u).
$$

For the transpose product with $SX_c$, first replace $u$ by $Su$. This preserves the original sparse matrix. For a fixed or penalized intercept, transform the model specification first. Centering changes the feasible intercept values or their penalty.

### 2.3 Detect separation in binary logistic regression

Start with unpenalized binary logistic regression with finite offsets, positive weights and full column rank. Let $s_i=2y_i-1$. For a direction $v$, define the signed increment $m_i=s_i d_i^\top v$. Record $i$ contributes $\log(1+\exp(-s_i\eta_i))$ to the negative log-likelihood before weighting. The objective keeps decreasing along $\theta+tv$ as $t$ grows if all $m_i\ge0$ and at least one is strictly positive.

- **Complete separation.** A direction exists with every $m_i>0$.
- **Quasi-complete separation.** No direction achieves complete separation, but some direction gives nonnegative increments with at least one strictly positive.
- **Rank deficiency.** If the full-rank assumption is relaxed, a nonzero direction with every $m_i=0$ leaves the objective unchanged. This alone cannot establish separation.

In the first two cases, the unpenalized maximum likelihood estimate has no finite solution. Coefficients can keep growing after training accuracy stabilizes and even when the mean gradient becomes very small. See [Albert and Anderson (1984)](https://doi.org/10.1093/biomet/71.1.1) for existence conditions.

**Solve two linear feasibility problems.** First ask whether any $v$ gives $m_i\ge1$ for every row. If infeasible, test $m_i\ge0,\ \sum_i m_i\ge1$. With finitely many observations, a positive rescaling of the direction is possible, so 1 simply fixes a scale or excludes the zero solution. Allow each component of the direction to take any real value. Inspect numerical tolerances and solver status. A timeout or numerical failure leaves the result undetermined. See [Konis's method for detecting separation](https://search.r-project.org/CRAN/refmans/detectseparation/html/detect_separation.html).

| One-dimensional input with intercept | Labels | First test feasible | Second test feasible | Conclusion |
|---|---|---|---|---|
| $(-1,1)$ | $(0,1)$ | Yes | Yes | Complete separation |
| $(-1,0,0,1)$ | $(0,0,1,1)$ | No | Yes | Quasi-complete separation, with opposite labels at zero |
| $(-1,-1,1,1)$ | $(0,1,0,1)$ | No | No | Neither type of separation in this design |

The reported checks used [SciPy `linprog`](https://docs.scipy.org/doc/scipy-1.15.2/reference/generated/scipy.optimize.linprog.html) with a zero objective, `method="highs"` and `bounds=(None,None)`. Default nonnegative bounds can miss directions with negative components. For multinomial logistic regression, compare each true class score with every competing score. Separate one-versus-rest tests cannot decide whether the joint likelihood has a finite optimum.

**Order of intervention.** First rule out label leakage, very rare category combinations and selection rules that remove a class. For prediction with both classes represented at positive weight, a free intercept and a positive ridge penalty on every slope prevent separating slopes from diverging. With only one class, the free intercept can still diverge. If some coefficients are unpenalized, repeat the checks over all feasible unpenalized directions.

If the task also requires finite effect estimates with reduced bias, compare Firth's bias correction. Under the usual conditions for a full-rank binary logit model, maximizing $\ell(\theta)+\tfrac12\log\det I(\theta)$ yields finite estimates, where $\ell$ is the log-likelihood and $I$ is the Fisher information matrix. See [Kosmidis and Firth (2021, Corollary 1)](https://doi.org/10.1093/biomet/asaa052). For $k$ events in $n$ unit-weight binary observations with an intercept alone and no offset, the corrected probability is $(k+1/2)/(n+1)$. With a common frequency weight $c$, the corrected probability is $(ck+1/2)/(cn+1)$. This correction can overpredict rare events. [Puhr et al. (2017)](https://doi.org/10.1002/sim.7273) discuss refitting the intercept with slopes fixed when both classes are observed. Matching the training event rate still leaves probabilities in the target population to be validated.

### 2.4 Check other models for boundary solutions

In a log-link Poisson regression with all positive-weight responses equal to zero, an unpenalized intercept can approach $-\infty$. Even when some counts are positive, the objective can improve indefinitely along an unpenalized direction that preserves all positive-count scores, increases no zero-count score and strictly decreases at least one. Inspect groups with no events, interaction combinations and unpenalized directions. Replacing all zeros by small positive values changes both the target and the total.

An absent ordinal category can drive adjacent cutpoints together. A missing first or last category can send an extreme cutpoint to infinity. In robust regression with joint scale estimation, check whether the scale approaches its lower bound. Establish whether a finite, interpretable optimum exists before allowing more iterations.
