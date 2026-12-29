# Fit additive effects and selected interactions

Chapter VIII · [§1](selection.md) · **§2** · [§3](factors.md) · [§4](groups.md) · [§5](kernels.md) · [§6](rules.md) · [§7](review.md)

Choose the additive scale in §2.1. For smooth curves use the first fit in §2.2. For boosted bins start at §2.4. Check §2.5 before allowing interactions and §2.6 for extrapolation.

Reported checks used InterpretML 0.6.9 with the [native library build](https://github.com/interpretml/interpret/blob/v0.6.9/build.sh#L698-L720) on macOS arm64, pandas 3.0.5 and NumPy 2.1.2. A separate check with NumPy 2.3.2 tested the interface error.

Explainable Boosting Machine (EBM). Root mean squared error (RMSE).

## 2. Nonlinear effects and interaction constraints

### 2.1 Establish the scale of additivity

When systematic residuals change direction across the low, middle, and high ranges of a continuous variable, first try spline basis functions for that field or limit each boosted tree to one split. If smoothing needs differ greatly by field or many fields require curves, compare a generalized additive model (GAM) that selects smoothing separately for each term with an EBM. Regression on a fixed spline basis can itself be a GAM. Specify the additional flexibility under review.

Let $\mu(x)=\mathbb E[Y\mid X=x]$, $g$ be the link function, and $\mathcal P$ the permitted field pairs. For example, a mean model with one response takes the form

$$
g(\mu(x))=\eta(x)=\beta_0+\sum_j f_j(x_j)
+\sum_{(j,k)\in\mathcal P}f_{jk}(x_j,x_k).
$$

Start with $\mathcal P$ empty. Holding other fields fixed, changing $x_j$ from $a$ to $b$ adds $f_j(b)-f_j(a)$ on the predictor scale, independently of those fields. An identity link fixes the mean difference. A log link fixes the mean ratio. A binary logit link fixes the odds ratio, so the same score increment produces different probability differences at different starting probabilities. To rule out interaction on the original response scale, check the four-point mixed difference on that scale. Even a logit model containing only univariate terms can fail.

Trace each term back to its raw fields. A curve or stump on a precomputed ratio $x_1/x_2$ still lets both fields jointly determine the output. If a field must enter no interaction, trace derived features when forming candidates and inspect the actual retained terms after fitting. To check constraints after transformations, fallback, and calibration, replay pairs of raw requests that vary in the permitted ways.

| Observed limitation | Feasible starting comparison | When to continue |
| --- | --- | --- |
| A few variables exhibit smooth curvature | Keep the other terms and compare a straight line with a low-dimensional cubic spline for each affected field | Check boundary predictions and held-out residuals. Stop if a fixed basis suffices |
| Curve complexity differs markedly across fields | Keep bases and permitted interactions fixed. Compare a common penalty with separately selected penalties | Require differences in smoothing to improve held-out predictions. Examine sparse regions especially closely |
| Reproducible jumps, missing states, or unordered category effects | Compare piecewise functions with specified cut points, stump boosting, and an EBM with interactions off | Replay cases on both sides of each cut. A nonconstant step function cannot directly satisfy a continuity requirement on a connected interval |
| Main effects are stable but the residual pattern along one field varies with another | Retain main effects, add one approved explicit product, then try a two-dimensional surface | Claim interaction gains only where joint support exists. Identify which errors the surface resolves beyond the product |

### 2.2 Control basis dimension and effective degrees of freedom separately

After fixing the basis functions, remove directions in each term that duplicate the intercept, using the training data. Let $A$ be the design matrix including the intercept and $\theta$ its coefficients. The matrix $D_j$ takes second differences of spline term $j$'s coefficients and has zeros in other columns. For equally spaced knots, consider the difference penalty of [Eilers and Marx (1996)](https://doi.org/10.1214/ss/1038425655). With an identity link, squared loss, and diagonal matrix $W$ of nonnegative weights, minimize

$$
\min_\theta\quad
\|W^{1/2}(y-A\theta)\|_2^2+\theta^\top S\theta,\qquad
S=\sum_j\lambda_jD_j^\top D_j .
$$

For fixed $A,W,S$ and invertible $G=A^\top WA+S$, the normal equations yield fitted values $\hat y=Hy$, where

$$
H=AG^{-1}A^\top W,\qquad
\mathrm{edf}=\operatorname{tr}(H)
=\operatorname{tr}(G^{-1}A^\top WA).
$$

$H_{ii}$ measures how strongly the fitted value responds when only $y_i$ changes. The trace gives this linear smoother's effective degrees of freedom (edf). Solve linear systems in coefficient space and take the trace to avoid explicitly inverting a matrix or forming all observation pairs. For ill-conditioned designs, prefer a factorization of the augmented matrix into orthogonal and upper triangular factors (QR) or a singular value decomposition. The degrees of freedom here condition on the smoothing parameters. If the responses guided their selection, the trace omits some flexibility introduced by the search. For non-Gaussian responses, check the implementation's working weights and [definition of degrees of freedom](https://github.com/cran/mgcv/blob/1.9-3/man/summary.gam.Rd#L38-L46).

With degree and boundary conditions fixed, adding knots while retaining the originals embeds the old spline space in the new one. Redistributing equally spaced knots can increase dimension without nesting the spaces. Increasing $\lambda_j$ suppresses highly variable directions within a space. Second differences leave coefficients affine in their index unpenalized. Removing the constant generally leaves one trend direction. To remove a field, penalize the null space separately, penalize the entire group, or explicitly compare fits with and without the term. Acquisition still costs the same if other terms require the field on every request. With unequally spaced knots, the same second difference spans different distances along the input axis. An integrated derivative penalty can enforce smoothing on a common physical scale.

**Smoothing, term removal, and discontinuing collection are separate decisions.** Uncentered coefficients $(1,2,3)$ have second difference $1-2\times2+3=0$ and Euclidean norm $\sqrt{14}$. A nonzero trend remains after removing the constant direction. No increase in the second-difference penalty directly suppresses that trend.

To remove entire main effects, resolve intercept ambiguity and fix the basis scale. Add the group lasso penalty $\rho\sum_j a_j\lVert\theta_j\rVert_2$ over nonoverlapping coefficient blocks, with $\rho>0$ and prespecified group weights $a_j>0$. Let $F$ denote the remaining differentiable convex objective, including squared loss and quadratic smoothing. Fix the other blocks and impose no further constraint on this one. The zero vector minimizes the objective over block $j$ if and only if

$$
\lVert\nabla_j F(\theta_{-j},0)\rVert_2\le \rho a_j .
$$

The subdifferential of the Euclidean norm at zero is the closed unit ball. This condition checks whether removal agrees with the penalty scale. Changing the basis or rescaling columns changes coefficient norms. The same curve can face different selection penalties in two coordinate systems. See [Yuan and Lin (2006)](https://doi.org/10.1111/j.1467-9868.2005.00532.x) for group penalties and [Meier, van de Geer, and Bühlmann (2009)](https://doi.org/10.1214/09-AOS692) for another way to control sparsity and smoothness jointly.

Disable interactions and test group selection at fixed smoothing settings. Then hold the selected fields fixed and enable approved interactions. If every request still reads a field through an interaction after its main effect disappears, acquisition savings are zero. To stop collecting it, remove all dependent terms and fallback paths, refit, and compare loss.

**Start with a fit that a reviewer can reproduce.** For continuous variables with enough distinct values, try cubic B-splines with six equally spaced knots to check the trend. Increase resolution selectively. Determine knot ranges, centering, smoothing parameters, and term removal within each training fold. With sufficient support in R's mgcv 1.9-3, another starting point is `gam(y ~ s(x1, k=10) + s(x2, k=10), method="REML")`. Here `k` denotes basis dimension. The default smooth uses a different basis from the difference-penalized B-splines above. Explicitly select smoothing parameters by [restricted maximum likelihood (REML)](https://github.com/cran/mgcv/blob/1.9-3/man/gam.Rd#L79-L90). Changing both the basis type and the selection criterion supports conclusions about the complete fitting procedure only. See [Wood (2011)](https://doi.org/10.1111/j.1467-9868.2010.00749.x).

For each field, inspect a smooth of residuals, local counts, and the number of independent sources. If effective degrees of freedom approach the available rank and reproducible residual patterns persist, increase only that field's basis dimension and reselect smoothing parameters. Even below the limit, a larger basis can express previously unavailable shapes at similar effective degrees of freedom. See [mgcv's basis dimension checks](https://github.com/cran/mgcv/blob/1.9-3/man/choose.k.Rd#L30-L55). Strengthen smoothing or merge sparse intervals if new fluctuations disappear across splits or occur only at a few extreme observations. Outside the boundaries, explicitly choose flat continuation, linear extrapolation, abstention, or fallback. A smoothing penalty inside the training range leaves this choice open.

### 2.3 Can each curve be interpreted independently?

Choose a reference distribution. For example, use training records with nonnegative weights $w_i$ of positive total weight and center each main effect to weighted mean zero. If the original curve has weighted mean $m_j$, replacing it with $f_j-m_j$ and adding $m_j$ to the intercept preserves the total score. Recenter versions on the same reference records before comparing them. Otherwise a change in sample composition alone can shift the entire curve. Its zero point reflects a convention and need not signify zero risk or no practical effect.

**Centering leaves some effects unidentified.** Suppose $x_1=x_2$ for all observations. For any function $u$ representable in both terms with mean zero under the reference distribution, replacing the curves by $f_1+u$ and $f_2-u$ preserves the training predictions and both centering constraints. Penalties can favor one decomposition, but the observations supply no evidence as to which is correct off the diagonal. Approximate dependence of this kind is called [concurvity](https://github.com/cran/mgcv/blob/1.9-3/man/concurvity.Rd#L27-L46). In a comparison of GAM algorithms, [Chang et al. (2021)](https://doi.org/10.1145/3447548.3467453) also found that fits of similar accuracy can assign different effects to individual variables.

Repeat fitting by entity or time block. Record each curve's direction, magnitude, and turning points on a grid with common support. Record total scores on the same complete requests. If changes in the curves offset each other across splits while total scores remain stable, retain prediction within the verified range and forgo individual attribution. When separate interpretation is mandatory, obtain data that distinguish the effects or constrain one effect and revalidate. If correlations may change in production, examine historically rare combinations separately from overall loss.

[Airbnb's engineering account of Aerosolve](https://airbnb.tech/opensource/aerosolve/) suggests a way to flag suspect features. Its piecewise linear splines start on a fine grid. At the end of each iteration, the implementation tries projecting onto a lower-dimensional function and retains the fine grid if projection RMSE is too high. Flag curves that resist compression and inspect each segment for unusual values, collection rules, and local support. Projection error measures the difference between representations. Held-out loss on the original task determines whether the detail can be dropped.

### 2.4 EBM binning, updates, and stopping

An EBM stores scores for each permitted term in a table. It discretizes continuous inputs and maps categories to bins. Each training step selects a term, uses current errors to construct an update along the corresponding coordinates, and adds the scaled increment to the table. A term can receive many updates. Prediction sums table entries and applies the inverse link. The number of leaves in each small tree limits the shape of one update and does not determine how many segments the final curve has. The following settings apply to InterpretML 0.6.9's `ExplainableBoostingRegressor` for ordinary single-output regression without external initial scores.

| Decision | First comparison | Details that affect interpretation |
| --- | --- | --- |
| Permitted terms | Explicitly set `interactions=0`, then try a preapproved list such as `[(0, 1)]`. Inspect `term_features_` after fitting | The [constructor](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/glassbox/_ebm/_ebm.py#L3338-L3373) defaults to `interactions=0.9`. It requests 0.9 times the number of fields, [rounded up](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/glassbox/_ebm/_ebm.py#L1144-L1163), subject to the available pairs |
| Binning | Start with limits of 64 bins for main effects and 16 per interaction axis. Double selected limits as support and budget permit | `max_bins` and `max_interaction_bins` are separate. [Term dimension determines the binning level](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/glassbox/_ebm/_bin.py#L78-L96), so the same coordinate can have different bin indices in a main effect and a surface |
| Individual updates | Fix `max_leaves=2` for the main-effect comparison. Start with the regression default `learning_rate=0.04`. When halving the rate, check whether more rounds are necessary | `greedy_ratio` controls greedy gain-based selection relative to cyclic scans. The [update loop](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/glassbox/_ebm/_boost.py#L97-L143) may scan a term just to refresh its gain. Terms can receive different numbers of updates |
| Smoothing and stopping | Check `smoothing_rounds` and `interaction_smoothing_rounds` separately, then the stopping window and `max_rounds` | Initial smoothing rounds use [random splits](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/glassbox/_ebm/_boost.py#L168-L172) for numerical terms and [skip the stopping-window check](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/glassbox/_ebm/_boost.py#L283-L298). Capping total rounds within smoothing also changes which updates are available |

**What internal validation isolates.** This version [constructs bins](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/glassbox/_ebm/_ebm.py#L778-L806) on the matrix passed to `fit` before [creating or reading each fit's partition](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/glassbox/_ebm/_ebm.py#L840-L880). Marking validation rows in `bags` alone cannot establish that binning excluded them. When time or entity separation must extend to validation inputs during preprocessing, split externally by the relevant cutoff or entity. Start with `validation_size=0, outer_bags=1` and omit `bags`. Compare independent fits at fixed round counts on external validation data. With no validation rows the [main-effect stage disables early stopping](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/glassbox/_ebm/_ebm.py#L1055-L1062). If averaging across multiple splits, remeasure stability, time, and loss for that procedure.

**Read the stopping record correctly.** When a stopping window exists, this version of [`boost`](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/glassbox/_ebm/_boost.py#L267-L309) retrieves the best model and passes the count of completed updates, `step_idx`, to the [calling code](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/glassbox/_ebm/_ebm.py#L1125-L1141). That count ultimately appears in [`best_iteration_`](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/glassbox/_ebm/_ebm.py#L1586-L1600).

**Reported check of the returned model and completed updates.** Use one numerical field, `X=np.repeat([-1.,1.,-1.,1.],4)[:,None]`. Train on the first eight rows with $y=x$ and validate on the last eight with $y=x/4$. Pass `bags=np.array([[1]*8+[-1]*8], dtype=np.int8)` to `fit`. Set `outer_bags=1, inner_bags=0, greedy_ratio=0, smoothing_rounds=0, interactions=0, max_leaves=2, learning_rate=0.2, early_stopping_tolerance=0, n_jobs=1, random_state=42`. Retain native splits and updates and record the validation loss returned by every `apply_term_update` call. Then disable early stopping and fit for one, two, and three rounds separately to identify the returned model.

| `max_rounds` | `early_stopping_rounds` | Completed updates | `best_iteration_` | Predictions at $x=\pm1$ | Validation mean squared error of returned model |
|---:|---:|---:|---|---|---:|
| 1 | 0 | 1 | `[[1]]` | $0.2x$ | 0.002500 |
| 2 | 0 | 2 | `[[2]]` | $0.36x$ | 0.012100 |
| 3 | 0 | 3 | `[[3]]` | $0.488x$ | 0.056644 |
| 10 | 2 | 3 | `[[3]]` | $0.2x$ | 0.002500 |

The final fit recorded the losses from the first three rows in order. The expressions apply only at $x=-1,1$. Each step can fit the remaining training error within two leaves. Starting at zero gives $[1-(1-0.2)^t]x$ after step $t$, so the first step comes closest to the validation target. Training stopped after step three and returned step one's model. Each round here has one term. With multiple terms or bags, inspect each stage and bag separately. Save the actual bins, term tables, intercept, and link to restore service. Refitting for the number of steps in `best_iteration_` would deliver a different function here.

**Version limits.** Replacing NumPy 2.1.2 with 2.3.2 in the isolated environment raised `ctypes.ArgumentError` during native dataset construction for the same fit. The [missing-value flag](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/utils/_compressed_dataset.py#L88-L94) `np.count_nonzero(X_col) != len(X_col)` changed from a Python `bool` to a `numpy.bool`. The second argument to the [native interface](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/utils/_native.py#L600-L610) could not accept it directly, even with no missing inputs. Version 0.7.0 [explicitly converts the flag](https://github.com/interpretml/interpret/blob/v0.7.0/python/interpret-core/interpret/utils/_native.py#L664-L674) to a [32-bit integer](https://github.com/interpretml/interpret/blob/v0.7.0/python/interpret-core/interpret/utils/_native.py#L19-L24). Only the source was checked for 0.7.0.

**Account for multiclass costs.** For ordinary multiclass classification with $K>2$, `ExplainableBoostingClassifier` stores [$K$ scores along the final axis of each term table](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/glassbox/_ebm/_ebm.py#L2880-L2891). Binary classification usually stores one. For terms with $m_j$ cells each, the primary score tables require $8K\sum_j m_j$ bytes in double precision. Budget separately for bag copies, intercepts, error tables, and binning. Each lookup retrieves a vector, so addition costs grow with the class count. Binning and scheduling have fixed overheads, so total latency need not grow exactly $K$-fold.

Repeat $(0,0),(0,1),(1,0),(1,1)$ in that order 12 times and set the class to the sum of the columns. Set `outer_bags=1, validation_size=0, n_jobs=1, random_state=42, greedy_ratio=0, smoothing_rounds=0, interaction_smoothing_rounds=0, max_rounds=4`, retaining this version's remaining defaults. With `interactions=0.9`, the [automatic screening branch](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/glassbox/_ebm/_ebm.py#L1147-L1179) warned and skipped interactions. The reported fit retained just two $4\times3$ main-effect tables totaling 192 bytes. Explicitly supplying `[(0,1)]` added a $4\times4\times3$ table of 384 bytes. Inspect `term_features_` and `term_scores_` to determine whether a term contributes to scoring. Its visibility in a global explanation plot is inconclusive.

**Distinguish the two monotonicity interfaces.** Calling [`monotonize`](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/glassbox/_ebm/_ebm.py#L2229-L2239) after fitting the three-class model raised `ValueError`. Training with `monotone_constraints=[1,0]` succeeded, but for multiscore terms with a nonzero constraint the [native update merges the bins into one](https://github.com/interpretml/interpret/blob/v0.6.9/shared/libebm/GenerateTermUpdate.cpp#L1038-L1046). In the explicit-interaction test, the first term and the interaction remained listed. Each had a maximum absolute centered score below $10^{-18}$. If class $k$ must have monotone probability, compare the delivered probabilities directly. Let $s_j$ be the total score for class $j$. Under softmax, it suffices for all differences $s_k-s_j$ to be nondecreasing with the input. Checking $s_k$ alone is insufficient.

### 2.5 Check support and constraints before allowing pairwise interactions

Fix the main-effect representation and fitting rule. Inspect permitted pairs within each training fold. Screen candidates with the FAST interaction detection method of [Lou et al. (2013)](https://doi.org/10.1145/2487575.2487579), for example, and evaluate screening, refitting, and stopping together outside the fold. For splines retaining both main effects, mgcv's [`ti(x1,x2)`](https://github.com/cran/mgcv/blob/1.9-3/man/te.Rd#L100-L119) constructs a tensor product interaction. Also test the simple product of the two standardized variables to determine whether a more flexible surface adds practical value.

**A surface can contain main effects.** Subtract any univariate function $u(a)$ from $f_{jk}(a,b)$ and add it back to $f_j(a)$. Predictions stay unchanged everywhere. A zero weighted mean over the whole table therefore cannot isolate the interaction. On a weighted discrete grid, the functional analysis of variance approach of [Lengerich et al. (2020)](https://proceedings.mlr.press/v108/lengerich20a.html) transfers weighted row and column means to lower-order terms while preserving total scores. Iteratively check the remaining means in both directions. Save the reference weights and verify on a common grid that all terms can represent. Decomposition adds no evidence for unsupported cells. If the fields co-occur only on the diagonal, mean constraints cannot determine the true response off it.

For each proposed surface, record marginal counts along both axes, joint cell weights, independent entity counts, and the share of queries in empty cells. Both margins may be well populated even when specific combinations never occur. If occupancy is low, first reduce interaction bins, try a low-dimensional product, or drop the pair. For an actual $b_j\times b_k$ table with one double-precision score per cell, storage is $8b_jb_k$ bytes. Forty $64\times64$ tables require 1.25 mebibytes (MiB). Storing 16 additional sets of per-bag scores of the same shapes adds 20 MiB. Include weight tables, error statistics, and encodings. Calculate storage from actual `term_scores_` and `bagged_scores_` shapes rather than field counts alone.

**Check the structural requirement.** Suppose the inverse link is strictly increasing, no further transformation follows, and no derived path lies outside the tables. With other raw fields fixed, the prediction is nondecreasing in $x_j$ exactly when the total score is nondecreasing. For step functions, check every pair of adjacent intervals for

$$
\Delta_j\eta=\Delta_j f_j+\sum_{k:\,\{j,k\}\in\mathcal P}\Delta_j f_{jk}\ge0 .
$$

Take the union of cut points from all terms involving $x_j$ and check both sides of each cut. If the other values can vary freely over a Cartesian product, the worst case is the main-effect increment plus the sum of each interaction's minimum increment over its other axis. Under restricted combinations, this sum remains a conservative lower bound. If it is negative, look for a feasible violating pair. Reverse the inequality for a strictly decreasing inverse link. For a merely nondecreasing transformation, a nondecreasing total score is sufficient. For continuous splines, check slopes inside intervals as well.

**Constrain the right coefficients for monotone splines.** For a B-spline main effect $f(x)=\sum_i\beta_i B_{i,d}(x)$ of degree $d\ge1$ with knot vector $(t_i)$, differentiate and combine adjacent terms inside each nonempty knot interval in the base interval to obtain

$$
f'(x)=d\sum_i\frac{\beta_{i+1}-\beta_i}{t_{i+d+1}-t_{i+1}} B_{i+1,d-1}(x).
$$

Sum over indices with adjacent coefficients and positive spans, assuming continuity at interior knots. Lower-degree basis functions are nonnegative, so imposing $\beta_{i+1}-\beta_i\ge0$ for every pair suffices for a nondecreasing curve. With $\beta=R\theta$, impose $D_1R\theta\ge0$, where $D_1$ takes first differences. The linear inequalities in [Chapter IV §8.1](../linear/solver.md#81-derive-coefficient-constraints-from-pairs-of-raw-inputs) apply. If [`SplineTransformer(include_bias=False)`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/preprocessing/_polynomial.py#L631-L636) omits the final column, restore its zero coefficient before differencing. The intercept leaves slopes unchanged. Second-difference penalties control curvature but cannot replace first-difference constraints. See [SciPy 1.15.2's `BSpline`](https://docs.scipy.org/doc/scipy-1.15.2/reference/generated/scipy.interpolate.BSpline.html) for basis definitions and [Pya and Wood (2015)](https://doi.org/10.1007/s11222-013-9448-7) for shape constraints.

**Reported check.** Take a cubic spline with four zeros and four ones as knots. Coefficients $(0,1,0,1)$ violate coefficient monotonicity, yet the derivative is $3(1-2x)^2$ and the curve is nondecreasing. Changing coefficients to $(0,1,-1,0)$ and evaluating `BSpline(t, beta, 3)([0, .5, 1], nu=1)` gave slopes $(3,-1.5,3)$. The first case shows that the coefficient condition excludes some valid curves. The second shows how endpoint checks can miss violations. Check the total prediction whenever interactions, derived fields, or extrapolation remain.

**Inspect actual EBM interactions as well.** In the EBM version above, fields with nonzero monotonicity constraints enter an [exclusion set](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/glassbox/_ebm/_ebm.py#L979-L986). [Automatic screening](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/utils/_rank_interactions.py#L53-L60) skips candidates involving them. The [explicit-list branch](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/glassbox/_ebm/_ebm.py#L1287-L1339) checks duplicates and explicit exclusions, so automatic screening behavior cannot establish that an explicit list will also drop these fields. If a term has two effective split dimensions and receives a nonzero direction, the single-bin update above also applies. Listing a term does not establish that the model learned a nonconstant surface. When such interactions are forbidden, filter the list and inspect the retained terms. When interactions are allowed but total scores must be monotone, check their sum as above and inspect subsequent transformations.

Finally, for ordinary identity-link regression with no external initial score, look up each term for a single request and compare [`eval_terms(X).sum(axis=1) + intercept_`](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/glassbox/_ebm/_ebm.py#L1715-L1743) with the prediction. Check each side of cut points, values beyond training extremes, missing values, and unseen categories separately. For other links, apply the specified inverse link after summing scores.

### 2.6 Separate smoothing, interactions, and extrapolation on the same data

**Reported check of penalized splines with a fixed basis.** The unscaled `bmi` and `s5` columns of scikit-learn 1.7.1's [`load_diabetes`](https://scikit-learn.org/1.7/modules/generated/sklearn.datasets.load_diabetes.html) serve only as a numerical regression check. A fixed permutation assigns 220 rows to fitting, 110 to selection, and 112 to verification. Place six equally spaced knots within each column's fitting range. Cubic [`SplineTransformer`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/preprocessing/_polynomial.py#L576-L636) produces eight basis functions per column. Center each field's basis functions at their training means and use an orthonormal Helmert contrast matrix $R$ to remove the coefficient direction duplicating the constant. If $D$ takes second differences of the original eight coefficients, the transformed operator is $DR$ with quadratic penalty matrix $R^\top D^\top DR$.

Both main effects share $\lambda$. The loss is the residual sum of squares with an unpenalized intercept. For the interaction comparison, standardize each column using the fitting mean and standard deviation with the fitting row count as the variance denominator. Multiply those columns without centering the product again or penalizing it. The comparison uses augmented least squares to obtain the matrix $M$ mapping responses to coefficients in one solve. It checks training effective degrees of freedom with $\operatorname{tr}(A_TM)$. Solving with so many right-hand sides serves only this small reproduction.

The table reports mean squared error (MSE) on each partition.

| Interaction | $\lambda$ | Effective degrees of freedom | Fit MSE | Selection MSE | Verification MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| None | 0 | 15.000 | 3,072.56 | 2,942.67 | 3,525.66 |
| None | 0.1 | 10.348 | 3,094.83 | 2,832.12 | 3,481.68 |
| None | 1 | 7.648 | 3,122.33 | 2,852.61 | 3,485.64 |
| None | $10^5$ | 3.001 | 3,208.27 | 2,894.23 | 3,492.23 |
| Product | 0 | 16.000 | 3,069.14 | 2,993.82 | 3,530.25 |
| Product | 0.1 | 11.339 | 3,091.55 | 2,871.57 | 3,481.88 |
| Product | 1 | 8.603 | 3,119.27 | 2,879.14 | 3,485.62 |
| Product | $10^5$ | 4.000 | 3,198.33 | 2,854.86 | 3,500.56 |

Selection error favored $\lambda=0.1$ for main effects. Adding the product at this strength decreased fitting error and increased selection error. Even with separate tuning, the product's lowest selection error on this grid was 2,854.86. Retain main effects alone for now. The verification column supports reproducing each fit. Reselecting from it would preclude using it as independent confirmation. One split also cannot establish population equivalence.

**Why a fit with nearly three degrees of freedom still differs from linear regression.** With strong smoothing and no interaction, the model retains an intercept and two nearly straight lines. Ordinary least squares on the original fields gave training error 3,208.29, close to 3,208.27 above, but verification error 3,502.25. Three of 112 verification rows lay outside the training range in at least one column. Clipping each column to its training minimum and maximum and predicting with the same linear coefficients reduced error to 3,492.22, close to 3,492.23 above. The main difference came from `extrapolation="constant"`. The product used unclipped standardized inputs. If all terms must remain flat beyond the boundaries, modify the product as well and retest.

**Periodic boundaries also change predictions.** Hours and weekdays suit periodic splines only when the same pattern should continue across the wraparound. The period equals the [difference between the first and last base knots](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/preprocessing/_polynomial.py#L985-L1007). With [knots spaced uniformly over the sample range](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/preprocessing/_polynomial.py#L750-L774), even a column containing every hour can yield the wrong period.

For one column of integers from 0 through 23, `SplineTransformer(n_knots=5, degree=3, extrapolation="periodic", include_bias=True)` gave identical four-dimensional basis vectors at 0 and 23, and identical vectors at 24 and 1. Explicitly passing `knots=np.arange(0., 25., 6.)[:, None]` made the vectors at 0 and 24 identical. The largest component difference between 0 and 23 was then about 0.09491. Fix the phase origin and length to the actual cycle. Replay adjacent times and times one full period apart in every fold. Requiring a nondecreasing function over the entire cycle with equal endpoints forces a constant. Clarify the subinterval subject to the constraint.
