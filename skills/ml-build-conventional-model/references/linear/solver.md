# Select a solver and check constrained solutions

Chapter IV · [§1–2](fit.md) · [§3](penalty.md) · [§4](response.md) · [§5](classes.md) · [§6](robust.md) · **§7–8** · [§9–10](updates.md)

If the family and loss are fixed, use the matching row in §7.1 with its table assumptions. Use the second table for fixed terms or joint constraints. For convergence use §7.3. For separate feasibility and optimality checks use §8.

[7. Match the solver to the objective and resource budget](#7-match-the-solver-to-the-objective-and-resource-budget) · [8. Encode structural requirements and verify the solution independently](#8-encode-structural-requirements-and-verify-the-solution-independently)

Reported checks used scikit-learn 1.7.1. The ordinal check used a direct SciPy fit. The statsmodels 0.15.0 and Vowpal Wabbit notes use source or documentation.

Generalized linear model (GLM). Compressed sparse row (CSR). Singular value decomposition (SVD).

## 7. Match the solver to the objective and resource budget

### 7.1 Exclude interfaces that cannot express the objective

Check the response and output scales, fixed terms, penalties, constraints and matrix storage before comparing speed. Each table row gives a compatible combination. Other solvers for the same estimator may have different restrictions.

**Common scikit-learn 1.7 combinations.** Every row accepts `sample_weight`. None provides a general per-record `offset` argument. Unless specified otherwise, use `fit_intercept=True` with an unpenalized intercept. For compatible additive residual losses, subtract the offset before fitting and add it back at prediction time. Use the equivalent rate formulation where justified above. Otherwise choose an implementation that accepts fixed terms.

| Estimator and response | Output, solver and penalty | Matrix, constraints and first checks |
|---|---|---|
| [`LinearRegression`](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LinearRegression.html), real | Identity link, no penalty. Dense least squares factorization or the iterative sparse least squares algorithm LSQR. | For ordinary dense fits, check `rank_` and `singular_`. For sparse fits, inspect the residuals and the normal equation residuals. `positive=True` requires dense input. |
| [`Ridge`](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.Ridge.html), real | Identity link, quadratic penalty. Try `svd` for an ill-conditioned dense design and `lsqr` for sparse input. | For nonnegative slopes use `positive=True` and `lbfgs`. Check gradient direction at the boundary. For ordinary ridge, see §4.2. |
| [`Lasso`](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.Lasso.html), [`ElasticNet`](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.ElasticNet.html), real | Squared loss and coordinate descent with pure $L_1$ or mixed penalties, respectively. | Single-output fits accept sparse input and support nonnegative slopes. Check `dual_gap_`, iterations and objective on the original scale. |
| [`LogisticRegression`](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LogisticRegression.html), discrete classes | Binary or multinomial log loss. `lbfgs` supports no penalty or $L_2$. `saga` also supports $L_1$ and elastic net. | CSR supported. Check separation, class order, combined weights and stationarity. `liblinear` uses a synthetic intercept feature and needs a multiclass decomposition. |
| [`LinearSVC`](https://scikit-learn.org/1.7/modules/generated/sklearn.svm.LinearSVC.html), discrete classes | Margin scores. Try `penalty="l2"`, `loss="squared_hinge"` and `dual="auto"` first. | CSR supported. `intercept_scaling` affects the intercept penalty. Check the primal or dual formulation selected, iteration limit and actual decisions. |
| [`PoissonRegressor`](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.PoissonRegressor.html), [`GammaRegressor`](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.GammaRegressor.html), [`TweedieRegressor`](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.TweedieRegressor.html) | With a log link, Poisson accepts nonnegative responses, Gamma requires positive responses and Tweedie accepts nonnegative responses for $1<v<2$. Use $L_2$ or `alpha=0`. | Sparse inputs supported. Start with `lbfgs`. For narrow matrices compare `newton-cholesky`. Check means on the original scale, effective rank and the gradient in §4.1. |
| [`HuberRegressor`](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.HuberRegressor.html), real | Linear location and positive scale, bound-constrained L-BFGS (L-BFGS-B), quadratic slope penalty. | CSR supported. Check `scale_`, the threshold, the scale bound and the projected gradient. |
| [`QuantileRegressor`](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.QuantileRegressor.html), real | Specified quantile, $L_1$ or `alpha=0`, `solver="highs"`. | HiGHS uses sparse column storage. Check solver status, subgradients and empirical coverage. Adding a quadratic slope penalty requires a convex quadratic program. |
| [`SGDClassifier`](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.SGDClassifier.html), [`SGDRegressor`](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.SGDRegressor.html) | Stochastic gradient descent (SGD). Select `log_loss` or `hinge` explicitly for classification, squared loss or fixed-threshold Huber loss for regression. Use $L_1$, $L_2$ or elastic net. | CSR and `partial_fit` supported. Multiclass classification uses one-versus-rest. Track record order, cumulative updates, averaged parameters and errors on later periods. |

**Tweedie power and link.** With `link="auto"`, the [`TweedieRegressor` implementation](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_glm/glm.py#L898-L911) uses the identity link for $v\le0$ and the log link for $v>0$. Changing a positive `power` to zero under this default also changes the link. To compare variance functions under the same log-mean structure, specify the link explicitly and check the response domain. No Tweedie distribution exists for $0<v<1$. Nevertheless, the reported 1.7.1 check completed a fit of `TweedieRegressor(power=0.5)` on $x=(-1,1)$, $y=(1,9)$. Exclude this range when a distributional interpretation is required.

**Interfaces for fixed terms, specialized likelihoods or joint constraints**

| Interface | Possible configuration | Required checks |
|---|---|---|
| [statsmodels 0.15.0 `GLM.fit`](https://www.statsmodels.org/v0.15.0/generated/statsmodels.genmod.generalized_linear_model.GLM.fit.html) | Ordinary dense matrix with explicit constant column. Specify the family and link. The model accepts `offset`, `exposure` with the log link, `freq_weights` or `var_weights`. Ordinary `fit` supports iteratively reweighted least squares. | Distinguish replication counts from variance weights. Request the Gamma log link explicitly because the [default is the reciprocal link](https://www.statsmodels.org/v0.15.0/generated/statsmodels.genmod.families.family.Gamma.html). Check convergence, estimating equations and fixed terms on new requests. |
| [statsmodels 0.15.0 `OrderedModel`](https://www.statsmodels.org/v0.15.0/generated/statsmodels.miscmodels.ordinal_model.OrderedModel.html) | Ordered labels, dense design, no constant, optional offset. Select BFGS explicitly for unpenalized likelihood. | Check convergence information, cutpoint gaps and cumulative probabilities. Construct a weighted likelihood as in §5.4 if observation weights are needed. |
| SciPy 1.15.2 [linear constraints](https://docs.scipy.org/doc/scipy-1.15.2/reference/generated/scipy.optimize.LinearConstraint.html) and [linear programming](https://docs.scipy.org/doc/scipy-1.15.2/reference/generated/scipy.optimize.linprog.html) | Specify weights, intercept, offsets and constraints directly. Try sequential least squares programming (SLSQP) for small smooth problems and HiGHS for linear objectives with linear constraints. | Check the objective and derivatives, variable bounds, primal feasibility and optimality. Verify sparse format support and memory requirements before attempting large problems. |

**Starting configuration for high-dimensional classification.** Split the data as in §3.5. Determine feature scales and final weights within each training fold. For binary logistic regression use [the binary fit](classes.md#first-fit-for-a-binary-probability) when its scaling assumptions hold. For `LinearSVC`, where supported, start with the primal when $n$ greatly exceeds $p$ and the dual when $p$ greatly exceeds $n$. In standard binary formulations, dual variables correspond to records and primal variables to coefficients. Sparsity, conditioning and loss also affect cost. With representation and weights fixed, expand the margin comparison to 0.01, 0.1, 1, 10 and 100. Extend the grid if performance continues to improve in one direction. Equal $C$ values across the two classifiers do not imply equal shrinkage because their loss curvature and margin behavior differ.

If an implementation lacks a penalty or joint constraint, clipping unconstrained coefficients defines a different estimation rule. Unless equivalence is established, refit under the constraints or compare with a genuinely constrained solution.

### 7.2 Estimate the dominant costs from matrix structure

Let $m$ denote the number of nonzeros in the input matrix, $q$ the approximate number of free optimization parameters and $r$ the number of vector pairs stored by L-BFGS. For one output, $q$ is usually of order $p$. Joint multiclass fitting can require order $Kp$. The estimates below cover the main linear algebra operations. They exclude loading, encoding, hyperparameter search and distributed communication.

| Algorithm | Conditions and costs | When to switch |
|---|---|---|
| Direct QR or SVD | Dense least squares with $n\ge q$ typically takes $O(nq^2)$ operations. SVD reveals weak directions and rank. | Use an iterative method based on matrix products if data or factorization workspace exceed memory. |
| Cholesky factorization | Dense positive definite systems require about $O(q^3)$ operations and $O(q^2)$ storage. Reuse a factorization for a fixed small matrix with several right-hand sides. | Compare QR, SVD or iterative methods if normal equations amplify ill-conditioning or sparse factorization introduces heavy fill-in. |
| LSQR, LSMR | Each least squares iteration mainly uses one forward product and one transpose product, about $O(m+n+q)$ on sparse data. | If progress stalls, inspect column scales, conditioning and preconditioning. Specify regularization explicitly if the model needs shrinkage. |
| Coordinate descent | Separable $L_1$ or elastic net penalties. With maintained residuals, a full sweep for squared loss typically scales with nonzeros plus column overhead. | If updates repeatedly undo one another on correlated columns, compare mixed penalties, block updates or proximal methods. Confirm that a penalty change fits the goal. |
| Newton or Fisher scoring | Smooth objectives where curvature improves search directions substantially. A dense Hessian takes $O(q^2)$ storage plus construction and factorization costs. | In high dimensions use Hessian-vector products or L-BFGS. Near separation, first check for a finite solution. |
| L-BFGS | For smooth objectives, approximate inverse curvature with limited history. Each full gradient evaluation traverses the data. History takes $O(rq)$ storage. | For frequent line search backtracking, check numerical range, scales and derivatives. Use a compatible algorithm for a nonsmooth $L_1$ term. |
| Proximal gradient | Smooth loss and a penalty with a tractable proximal map. Each step requires a full gradient and a proximal operation. | Check whether the proximal subproblem remains tractable when combining general joint constraints with nonsmooth terms. |
| SGD, averaged SGD, SAGA | SGD permits streaming. SAGA reduces stochastic variation by retaining information about earlier gradients. | Prefer a streaming method if records cannot be revisited or per-record state is excessive. Compare batch refinement for high accuracy. |
| Quantile linear programming | §6.2 uses $2n$ residual variables, $2p$ coefficient variables and an intercept. The constraint matrix contains two signed identity blocks. | Estimate peak memory during construction, elimination and factorization first. Iteration counts and costs depend on the algorithm and problem structure. |

**Sparse inputs can yield dense curvature matrices.** At $q=100\,000$, a full double-precision $q\times q$ array alone takes $8\times10^{10}$ bytes, about 74.5 gibibytes, before factorization and temporary arrays. If memory is insufficient, compute curvature-vector products for one output as

$$
Hv=D^\top\bigl(h\odot(Dv)\bigr)/W+\nabla^2\Omega\,v
$$

Here $h$ contains the working curvature for the algorithm and $\Omega$ denotes the smooth part of the penalty. Approximate solution of a positive definite Newton subproblem by conjugate gradients may require several matrix passes per outer update. Include inner iterations in total cost. See [Lin, Weng and Keerthi (2008)](https://www.jmlr.org/papers/v9/lin08b.html), [Liu and Nocedal (1989)](https://doi.org/10.1007/BF01589116) and [Fong and Saunders (2011)](https://arxiv.org/abs/1006.0758).

**Sparse matrix orientation.** CSR usually suits row-wise stochastic gradients and scoring single requests. Compressed sparse column (CSC) storage suits coordinate descent with frequent column access. Repeating format conversion, weight copying or centering in every fold can make conversion the peak memory stage. Check index width and solver limits for large sparse matrices. For joint multiclass SAGA, include state per sample and per class in addition to the coefficients. See the [original SAGA paper](https://arxiv.org/abs/1407.0202) and [state allocation in version 1.7.1](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_sag.py#L260-L304).

**Estimate prediction costs separately.** For a request with $s$ nonzero coordinates and coefficients accessible by index, one output takes $O(s)$ multiply-adds. Scoring all $K$ classes with a conventional dense coefficient matrix takes about $O(Ks)$ multiply-adds and $O(Kp)$ storage. Normalization also reads every class score. When only the top class matters and all classes share a strictly increasing transformation, compare raw scores directly. If decisions use class-specific calibration, costs or thresholds, establish that this simplification preserves the decision first. Measure feature generation, scoring, output conversion and peak memory for single requests and the intended batch size separately.

### 7.3 Use the stopping signal to choose the next step

**Smooth least squares.** For unpenalized least squares, a large residual $r=b-A\hat\theta$ can still be nearly orthogonal to the design space. Inspect both $\lVert r\rVert$ and $\lVert A^\top r\rVert$. Include the penalty gradient when assessing stationarity under regularization. The first norm measures fit. The second helps determine whether moving in parameter space can still reduce the objective. [LSQR stopping tests](https://docs.scipy.org/doc/scipy-1.15.2/reference/generated/scipy.sparse.linalg.lsqr.html) also use the norms of the matrix, parameters and right-hand side. A condition number limit can also trigger termination.

**Smooth nonquadratic objectives.** Record the original objective, gradient or projected gradient, step size, number of function evaluations and reason for termination. A nearly zero step can reflect a failed line search, rounding or a blocked direction. When scales differ greatly, vary a parameter by a meaningful increment in the application and measure the available improvement. Equal numerical values of `tol` across implementations do not imply equal accuracy.

**Nonsmooth composite objectives.** Let $F=f+g$, with $f$ smooth and convex and $g$ closed, proper and convex. For step size $t>0$, the proximal update is

$$
v^+=\operatorname{prox}_{tg}(v-t\nabla f(v)),\qquad
\operatorname{prox}_{tg}(u)
=\operatorname*{arg\,min}_{z}\left\{g(z)+\frac{\lVert z-u\rVert_2^2}{2t}\right\}.
$$

For $g=\lambda_1\lVert\cdot\rVert_1$, soft-threshold the penalized coordinates at $t\lambda_1$. For the indicator function of a closed convex set, use Euclidean projection. Check stationarity with the norm of $(v-v^+)/t$. For descent, choose a step compatible with the gradient's Lipschitz constant or use backtracking. Soft-thresholding followed by coordinatewise clipping does not generally handle arbitrary joint constraints. See [Parikh and Boyd (2014)](https://doi.org/10.1561/2400000003).

**When the iteration limit is reached**

1. Fix the objective, data, initialization rule and validation set. Save the scores, objective, residuals and active constraints. Rule out nonfinite values, infeasibility and separation first.
2. If the optimality residual is large but steadily decreasing, compare with twice the iteration budget if affordable. If the objective barely changes while the residual remains large, check scaling, derivatives, rounding and algorithm suitability first.
3. If further iterations change coefficients substantially but barely affect predictions, check equivalent solutions, weak directions and the extrapolation range. If the objective converges but independent error remains high, examine the features and model restrictions.
4. If validation quality declines before optimization finishes, treat the stopping point as a configuration choice. Retain the selected parameters and identify the estimate as early-stopped. This does not establish optimality for the penalized objective.

### 7.4 Compare algorithms by elapsed time on the same objective

Align intercept treatment, weights, loss denominator, class decomposition and regularization. Track objective differences, optimality residuals, independent performance, nonzero counts and peak memory against elapsed time. [Yuan et al. (2010, §§8.2–8.3)](https://jmlr.org/papers/v11/yuan10c.html) distinguish models with and without intercepts and track several measures of training progress in large-scale $L_1$ linear classification. A high-accuracy reference objective is useful for comparison curves. Without a valid dual lower bound, that reference alone cannot certify optimality.

**Industry measurements of iteration time and total training time.** [Agarwal et al. (2014, §§3.1.1 and 3.3.1, Table 4)](https://www.jmlr.org/papers/v15/agarwal14a.html) studied large-scale linear learning on Yahoo display advertising data. After negative sampling, the training set had about 2.3 billion records with roughly 125 nonzeros each. An internal logistic regression implementation aggregated gradients with MapReduce or AllReduce. The ratio of mean iteration times for MapReduce to AllReduce was about $1690/670\approx2.52$ on the full dataset and $1322/59\approx22.41$ on a 10% sample. Extrapolating the small-sample ratio to the full dataset would be misleading.

In §3.2.4, Figure 3 of the same paper, each node made one online pass over its local data. A weighted combination of parameters initialized preconditioned L-BFGS. At comparable gaps between the training objective and the reference optimum, this saved about 10–15 iterations relative to starting directly. Include the online pass, parameter aggregation, parsing and communication when assessing project benefits. With a fixed deadline, compare independent prediction quality for what can actually be delivered by that time. With a fixed accuracy requirement, compare total time to reach it.

## 8. Encode structural requirements and verify the solution independently

### 8.1 Derive coefficient constraints from pairs of raw inputs

First define which pairs of raw requests $(u,v)$ to compare. The specified raw quantity is larger in $v$. Other fields stay fixed or change together according to the application. If the delivered value results from applying the same strictly increasing inverse link to the linear score with no further processing, nondecreasing output is equivalent to

$$
\bigl[\phi(v)-\phi(u)\bigr]^\top\beta
\ge o(u)-o(v).
$$

For a final mapping that is only nondecreasing, this condition remains sufficient but may be unnecessary. A minimum absolute increase in original units generally cannot be placed directly on the right side of a score difference under a nonlinear inverse link. If requests use different calibration or fallback rules, compare their actual delivered values as well.

| Requirement | Representation during fitting | Common mistake |
|---|---|---|
| Bound an individual slope | Lower and upper variable bounds | Inferring the direction of a raw variable when the coefficient controls only part of its effect |
| Fix the sum of several effects | Linear equality $E\theta=b$ or elimination of dependent parameters | Failing to transform the intercept, offset and penalty matrix after elimination |
| Require nonnegative segment slopes or restrict interaction slopes | Joint linear inequalities $G\theta\le h$ | Imposing nonnegativity on every coefficient and thereby excluding many valid functions |
| Order outputs on a specified finite set | One score difference for each required comparison | Extending the guarantee to a continuous domain without structural proof or certified bounds |
| Require exact proportionality to a positive baseline | Log offset and a free score invariant to the baseline | Allowing the free score to increase with the baseline, which can violate proportionality |

**Convert original units to solver coordinates.** If the original parameters and solver variables satisfy $\theta=T\gamma+t$, the constraints become $GT\gamma\le h-Gt$ and the penalty becomes $\Omega(T\gamma+t)$. For equalities, find a particular solution $\theta_0$, let the columns of $N$ form a basis for the null space of $E$ and write $\theta=\theta_0+N\gamma$. A separable penalty can become coupled, and multiplying a sparse matrix by $N$ can make it dense. Solvers with direct support for equalities may cost less.

### 8.2 When can variable bounds express joint constraints exactly?

Consider $\eta=a+\beta x+\gamma z+\delta xz$. Require a nondecreasing response to $x$ for each fixed $z\in[l,h]$, with $l<h$ and at least one nontrivial feasible comparison at every $z$. The slope is affine in $z$ and attains its minimum at an endpoint. Both conditions must hold.

$$
\beta+\delta l\ge0,\qquad \beta+\delta h\ge0.
$$

For solvers that accept only individual variable bounds, replace $\beta,\delta$ by endpoint slopes $b_l=\beta+\delta l,\ b_h=\beta+\delta h$. Replace the columns $x$ and $xz$ by

$$
x\frac{h-z}{h-l},\qquad x\frac{z-l}{h-l}.
$$

Their coefficients $b_l,b_h$ must both be nonnegative. Keep $a,\gamma$ free. An interface that enforces nonnegativity on all slopes would also constrain $\gamma$. Use coordinate-specific bounds or impose the two inequalities directly in the original coordinates.

**Preserve the penalty when changing coordinates.** The inverse transformation gives

$$
\beta=\frac{h b_l-l b_h}{h-l},\qquad
\delta=\frac{b_h-b_l}{h-l}.
$$

An original penalty on $\beta^2+\delta^2$ therefore acts on

$$
\frac{(h b_l-l b_h)^2+(b_h-b_l)^2}{(h-l)^2}.
$$

Penalizing $b_l^2+b_h^2$ directly generally selects a different function. If limiting the endpoint slopes is the intended goal, use the new penalty and record its interpretation separately. For a slope that varies nonlinearly with $z$, check interior extrema or establish a bound over the entire domain.

### 8.3 Check feasibility, stationarity and complementarity separately

Consider the convex problem

$$
\min_\theta f(\theta)+g(\theta)
\quad\text{subject to}\quad G\theta\le h,\quad E\theta=b ,
$$

where $f$ is differentiable and $g$ may contain nonsmooth penalties. Let $\nu$ denote the inequality multipliers and $\xi$ the equality multipliers. The Karush–Kuhn–Tucker (KKT) conditions are

$$
\begin{aligned}
G\theta&\le h,\qquad E\theta=b,\\
\nu&\ge0,\qquad \nu_j(G_j\theta-h_j)=0\quad\text{for every }j,\\
0&\in\nabla f(\theta)+\partial g(\theta)+G^\top\nu+E^\top\xi .
\end{aligned}
$$

For this convex problem, primal variables, subgradients and multipliers satisfying these conditions establish global optimality. Under suitable constraint qualifications, such as the applicable form of Slater's condition, an optimum also admits such multipliers. For nonconvex problems, these first-order conditions usually cannot prove global optimality. See [Boyd and Vandenberghe, *Convex Optimization*, §5.5](https://www.cambridge.org/core/books/convex-optimization/E413CEF23D00BD463DCCE0600810D3FA).

| Independent check | Quantity to compute | First checks on failure |
|---|---|---|
| Primal feasibility | Maximum positive violation $\max_j(G_j\theta-h_j)_+$ and $\lVert E\theta-b\rVert_\infty$ | Constraint direction, units, column order, elimination and coefficient recovery |
| Dual feasibility | $\max_j(-\nu_j)_+$ | Sign conventions for bounds and multipliers |
| Complementarity | $\max_j\lvert\nu_j(G_j\theta-h_j)\rvert$ | Nonzero multipliers on constraints with substantial slack |
| Stationarity | Norm of the stationarity residual using valid subgradients, or a reliable upper bound | Loss factors, weight denominator, intercept penalty, active constraints and iteration error |

If the software omits multipliers, solve for sign-compatible multipliers on active constraints that cancel the objective gradient. Set the remaining inequality multipliers to zero. For nonsmooth terms, choose valid subgradients jointly. In a smooth problem with only the lower bound $\theta_j\ge0$, the boundary $\theta_j=0$ requires $\partial_j(f+g)\ge0$. Only an interior solution requires a zero derivative. Report absolute and relative residuals using the original units of each condition and the objective scale. Multiplying the entire objective by $c>0$ scales its gradient and the corresponding multipliers by $c$ while preserving primal optima. Set the maximum acceptable application violation independently of the solver tolerance.

**Reported check of two candidates meeting the same slope bounds.** For $z\in[-1,1]$, minimize

$$
f(\beta,\delta)=\tfrac12[\beta^2+(\delta-2)^2],
\qquad \delta-\beta\le0,\quad -\delta-\beta\le0 .
$$

The reported [SciPy SLSQP](https://docs.scipy.org/doc/scipy-1.15.2/reference/optimize.minimize-slsqp.html) run started at $(1,0)$ with an analytic objective gradient, linear constraints, `ftol=1e-12` and `maxiter=200`. It returned $(1,1)$ with objective approximately 1. Independent calculation gives a gradient of $(1,-1)$ and a first inequality normal of $(-1,1)$. The multipliers $\nu=(1,0)$ satisfy stationarity and complementarity. Strict convexity makes the optimum unique.

Now consider $(2,2)$. The endpoint slopes 0 and 4 satisfy the requirement, but the objective equals 2. The gradient is $(2,0)$. The second constraint has slack, so its multiplier must vanish. Canceling the gradient would require the first multiplier to equal both 2 and 0. Stationarity fails. A test of input direction alone would accept both candidates.

### 8.4 Compute an upper bound on optimization error for a sparse solution

For weighted lasso with an unpenalized intercept and no other constraints, set $b=y-o$, $r=b-a\mathbf1-X\beta$ and $\lambda>0$. The primal objective is

$$
P=\frac{1}{2W}\sum_i w_i r_i^2+\lambda\lVert\beta\rVert_1.
$$

Use positive-weight rows only. For any $u$ satisfying $\mathbf1^\top u=0$ and $\lVert X^\top u\rVert_\infty\le\lambda$, the dual lower bound is

$$
B(u)=b^\top u-\frac W2\sum_i\frac{u_i^2}{w_i}\le P^\star .
$$

Verify it record by record using $w_i r_i^2/(2W)\ge u_i r_i-Wu_i^2/(2w_i)$. Substituting the residuals eliminates the intercept by the zero-sum condition. The slope term obeys $\lvert\beta^\top X^\top u\rvert\le\lambda\lVert\beta\rVert_1$. Thus $P-B(u)$ bounds the candidate's excess objective above the optimum.

**Construct a feasible dual variable.** Set $u_i^0=w_i(r_i-\bar r_w)/W$ with $\bar r_w=\sum_i w_i r_i/W$. If $\lVert X^\top u^0\rVert_\infty>\lambda$, multiply $u^0$ by $\lambda/\lVert X^\top u^0\rVert_\infty$. Otherwise use it as is. Recheck both feasibility conditions before computing the bound. A large gap may reflect a loose lower bound. A small valid gap certifies a near-optimal objective but may say little about proximity to a unique coefficient vector. See [Fercoq, Gramfort and Salmon (2015)](https://proceedings.mlr.press/v37/fercoq15.html) on duality gaps in sparse optimization.

In the two-point lasso example in §3.2, take $w_i=1,\lambda=1$. At $\beta=1,a=0$, the feasible $u=(-1/2,1/2)$ gives $P=B(u)=1.5$. At $\beta=0$ the same dual vector remains feasible, $P=2$ and the gap is 0.5. For elastic net, nonnegative coefficients, a penalized intercept or a different loss, use the corresponding dual problem or the conditions in §8.3.
