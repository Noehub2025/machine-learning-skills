# Enforce relationships among predictions

Chapter IX · [§1–2](../ranking/objective.md) · [§3](../ranking/observation.md) · [§4–5](../ranking/fit.md) · [§6–7](supervision.md) · [§8](sharing.md) · [§9–10](dependence.md) · **§11–12**

Distinguish input monotonicity, order across outputs and consistency of totals. Validate all requirements together after correction.

[11. Verify structural constraints on the delivered prediction](#11-verify-structural-constraints-on-the-delivered-prediction) · [12. Decide when to switch and what to deliver](#12-decide-when-to-switch-and-what-to-deliver)

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0. LightGBM 4.6.0, CatBoost 1.2.8 and XGBoost 3.4.0 comparisons concern particular source operations.

## 11. Verify structural constraints on the delivered prediction

### 11.1 Distinguish three kinds of order

| Check | Hold fixed | Vary | Acceptance condition |
|---|---|---|---|
| Within-query ranking | Query, eligibility, candidate identities | Compare two candidates or swap positions | Meet the specified preference, priority, or cost rule |
| Output order on one request | Original request and visible history | Quantile level, cumulative event threshold, or nested window | Nondecreasing or nonincreasing as the target requires |
| Monotonicity in a raw input | Output identity, other independent inputs, and allowed conditions | One raw variable, recomputing dependent fields together | Preserve the required direction for the specified output |

Cumulative nonnegative flows cannot decrease along any path as a window expands. With identical conditioning information, their quantiles are also nondecreasing. Demand in different individual weeks generally has no such relationship. A forecast made in week 1 for the next four weeks and a forecast made in week 2 with new data for the next five weeks are not nested comparisons under one conditional distribution. Verify windows and conditions before specifying a relationship.

For $x_1<x_2$, suppose two quantile levels give $(10,12)$ and $(9,13)$ respectively at the two inputs. Both rows are ordered by level, yet the lower quantile decreases as the input increases. Conversely, if each raw component is nondecreasing in the same input, the $k$th smallest value per row is nondecreasing too because order statistics are monotone in each component. If only some components have input constraints, sorting may move an unconstrained component into a protected position.

### 11.2 Specify the domain before requiring a training guarantee

For levels $\tau_1<\cdots<\tau_d$, require $q_{j+1}(x)-q_j(x)\ge0$ throughout the valid domain $\mathcal X$. The check loss for a lower quantile is $\rho_\tau(u)=\tau\max(u,0)+(1-\tau)\max(-u,0)$, with $u=y-q$. Minimize the weighted sum of losses over levels subject to these constraints. For $q_j(x)=b_j+x^\top\beta_j$ on a one-dimensional interval, checking both endpoints suffices. On a box $l_k\le x_k\le h_k$, the minimum difference between adjacent levels, with $\Delta b=b_{j+1}-b_j$, is

$$
\Delta b+\sum_k\min\{\Delta\beta_k l_k,\Delta\beta_k h_k\},
\qquad \Delta\beta=\beta_{j+1}-\beta_j .
$$

A nonnegative minimum guarantees order throughout the box. If all $x\in\mathbb R^p$ are permissible, any nonzero slope difference allows a violation in the opposite direction, forcing parallel slopes. Checks at training points apply only there, extending to their convex hull for affine functions. A box that includes unattainable combinations can overconstrain the fit. Interior extrema of curves or discontinuities in trees require suitable interval checks. See [Bondell, Reich, and Wang (2010)](https://doi.org/10.1093/biomet/asq048).

**Reported check of how the domain changes constraint cost.** At $x=0$, use 25 zeros and 15 tens. At $x=1$, use 25 sixes and 15 sevens. Add one ten at $x=2$. Fit affine quantile functions at 0.5 and 0.9 with equal sample and level weights and no penalty. Use SciPy 1.15.2 `linprog(method="highs")`. Write each residual as $u^+-u^-=y-q$, with nonnegative parts and objective coefficients $\tau,1-\tau$. Allow either sign for intercepts and slopes.

| Required domain of order | Fitted $q_{0.5}(x)$ | Fitted $q_{0.9}(x)$ | Total loss over both levels | At $x=2$ |
|---|---|---|---:|---|
| Unconstrained | $6x$ | $10-3x$ | 116.4 | $(12,4)$ |
| $[0,1]$ | $6x$ | $10-3x$ | 116.4 | $(12,4)$, outside the domain |
| $[0,2]$ | $6x$ | $10+x$ | 127.2 | $(12,12)$ |
| $[0,3]$ | $6x$ | $10+8x/3$ | 134.2 | $(12,46/3)$ |

Moving from no constraints to $[0,2]$ raised the upper quantile at $x=1$ from 7 to 11, increasing that group's loss by 16. At $x=2$, the upper quantile rose from 4 to 12, reducing loss by 5.2. Enforcing the relationship throughout the interval changed estimates elsewhere. If the hard constraint applies only at delivery and affine structure need not survive, compare rowwise postprocessing directly on final loss.

### 11.3 Sorting, projection, and joint fitting yield different answers

For one request, fix the outcome $y$ and let $0<\tau_1<\tau_2<1$. If the lower level predicts $a$ and the higher level predicts $b$ with $a>b$, the indicator terms in pinball loss cancel when the pair is exchanged. Subtract the loss after the swap from the original loss.

$$
[\rho_{\tau_1}(y-a)+\rho_{\tau_2}(y-b)]
-[\rho_{\tau_1}(y-b)+\rho_{\tau_2}(y-a)]
=(\tau_2-\tau_1)(a-b)>0.
$$

Each swap strictly reduces the equally weighted sum. Repeated swaps sort any finite sequence by level. For $(12,10)$ at levels $(0.5,0.9)$ the reduction is 0.8. Among observed inputs in §11.2, the unconstrained fit crosses only at $x=2$. Swapping to $(4,12)$ reduces total loss to $116.4-3.2=113.2$. This beats the unconstrained affine optimum because the delivered functions are now piecewise affine. The property offers no guarantee of improvement for each level, unequal weights, or coverage by stratum. See [Chernozhukov, Fernández-Val, and Galichon (2010)](https://doi.org/10.3982/ECTA7880).

Another rule finds the ordered vector closest to the original predictions $z$ in weighted squared distance. To project onto the nondecreasing cone, pool adjacent blocks that violate order at their weighted average and recheck neighboring blocks. This is isotonic regression. Equal-weight projection of $(12,4)$ gives $(8,8)$. Sorting preserves the multiset of values. Projection minimizes changes to the original predictions. Joint fitting minimizes structured training risk. Crossing-free outputs alone cannot distinguish the three.

**Version check of raw scores and ordinary prediction.** In XGBoost 3.2.0, the [gradient implementation](https://github.com/dmlc/xgboost/blob/v3.2.0/src/objective/quantile_obj.cu#L46-L93) for `reg:quantileerror` computes derivatives for each level against the same response column. Training with two response columns and two levels raised an error. Distinguish multiple quantile levels from multiple target variables. The first check used two boosting rounds at quantile levels 0.5 and 0.9. A zero-round fit with crossing initial margins isolated the output transformation in the second check. Compare `output_margin=True` with ordinary prediction in each case.

In the reported local 3.2.0 check, both outputs of the first fit at $x=7$ were $(16,11)$. With crossing initial scores supplied directly in the second check, both outputs were $(12,10)$. The [3.4.0 `PredTransform` source](https://github.com/dmlc/xgboost/blob/v3.4.0/src/objective/quantile_obj.cu#L176-L196) uses rowwise insertion sort across levels. A separate compilation of that loop with two levels and single-precision rows $(12,10),(16,11),(5,5),(-9,3)$ gave $(10,12),(11,16),(5,5),(-9,3)$. The check used Apple Clang 17.0.0 and C++20 with a harness providing inputs and per-row calls. It verified the transform applied to raw scores without running the 3.4.0 training and prediction interfaces. During migration, check raw scores, ordinary predictions, the export engine, and serving postprocessing separately to locate where order first holds.

### 11.4 Convert cumulative probabilities to actions

For naturally ordered $Y\in\{1,\ldots,d\}$, let $u_j=P(Y>j\mid x)$ with $u_0=1,u_d=0$. Valid outputs require $1=u_0\ge u_1\ge\cdots\ge u_d=0$ and class probabilities $p_j=u_{j-1}-u_j$. Reverse the direction of differencing for lower-tail cumulative probabilities.

The cumulative link model of [McCullagh (1980)](https://doi.org/10.1111/j.2517-6161.1980.tb01109.x) provides a training approach. For example, $u_j=\sigma(\eta(x)-c_j)$ with logistic function $\sigma$ preserves cumulative order for ordered cut points. A common predictor restricts differences in effects across thresholds. Separate binary fits per threshold offer greater flexibility and require renewed checks after calibration. Different monotone calibration functions for each column can also break relations between columns.

**Reported check.** For three grades, independent models give $u=(0.4,0.6)$ and differencing yields $(0.6,-0.2,0.6)$. In scikit-learn 1.7.1, passing these two values by threshold to [`IsotonicRegression(increasing=False)`](https://scikit-learn.org/1.7/modules/generated/sklearn.isotonic.IsotonicRegression.html) and calling `fit_transform` on inputs `[1,2]` with equal weights gave $(0.5,0.5)$, corresponding to $(0.5,0,0.5)$. Sorting in descending order gives $(0.6,0.4)$ and hence $(0.4,0.2,0.4)$. Both are valid but give different probabilities to the middle class. Projection across thresholds within one request differs from fitting a probability calibration curve across independent samples by prediction score.

Let rows of cost matrix $C(a,j)$ represent actions and columns represent **true class identities**. Compute $r_a=\sum_j C(a,j)p_j$ for each action, minimizing risk under the agreed tie rule. With actions matching grades and squared grade differences as costs,

$$
C=\begin{pmatrix}
0&1&4\\
1&0&1\\
4&1&0
\end{pmatrix}.
$$

The two corrections give expected costs $(2,1,2)$ and $(1.8,0.8,1.8)$ respectively. Both select the second action. A review triggered only when middle-class probability exceeds 0.1 would instead yield different decisions. **Agreement on an action cannot verify probabilities.** For $(0.7,0.2,0.1)$ the risks are $(0.6,0.8,3.0)$. If the model changes class order to $(3,2,1)$, failing to realign would incorrectly select the third action. Reordering by label must restore the original risks and action. Include absent classes, extra classes, permuted identities, ties, and both sides of thresholds in acceptance checks.

### 11.5 Satisfy multiple relationships simultaneously

Common joint requirements include ordered quantile levels, nondecreasing cumulative totals of nonnegative quantities over time, class probabilities summing to 1, child event probabilities bounded by parent probabilities, and component means adding to the total mean. Establish that each relationship concerns the same statistic under the same information. Probabilities add for mutually exclusive, exhaustive child events. Overlapping labels generally do not. Additivity of component means also need not hold for quantiles.

When a request's constraints are linear equalities $Az=b$ and inequalities $Cz\le d$, compare a minimum-change correction under a task-specific weight matrix $W\succ0$.

$$
\min_z (z-\widehat z)^\top W(z-\widehat z)
\quad\text{subject to}\quad Az=b,\quad Cz\le d .
$$

A nonempty closed convex feasible set gives a unique optimum. With equalities alone and full row rank for $A$, eliminating the Lagrange multipliers gives

$$
z=\widehat z-W^{-1}A^\top(AW^{-1}A^\top)^{-1}(A\widehat z-b).
$$

In practice solve linear systems after checking redundant constraints and units. Suppose two components and a total have predictions $(4,6,13)$. With equal weights, all entries adjustable, and the first two required to sum to the third, projection gives $(5,7,12)$. If the settled total 13 is fixed, adjusting only components gives $(5.5,7.5,13)$. Fixed values determine where corrections fall.

Applying several rules in sequence can break an earlier relationship. Require $z_1\le z_2$ and $z_1+z_2=z_3$ for $(4,2,6)$. Capping only the first component at the second gives $(2,2,6)$ and breaks the sum. Solve jointly or check every condition after all processing. If the feasible set is empty, report conflicting fixed facts and constraints and follow the predefined failure procedure. Per-request projection addresses only within-request relationships. Check monotonicity across inputs separately.

### 11.6 Choose weights for hierarchical forecast reconciliation

For component and total conditional means at one origin and horizon, compare two approaches first. **Bottom-up forecasting** predicts only the finest components and sums them. It is simple and coherent by construction, appropriate with ample bottom-level observations and no reliable extra information at the total level. **Reconciliation across all levels** allows separate models for totals and components and uses their information jointly to adjust forecasts. It is especially worth comparing when bottom-level data are sparse and totals more stable. If a total already sums the same component predictions, coherence holds and another projection adds no information.

Let $S$ map bottom-level values to all levels by summation, so $y=Sx$. Require $Ay=0$ and $\ker A=\operatorname{col}(S)$. Assume common units across nodes and unbiased base forecast errors $e_h=\widehat y_h-y_h$ with positive definite covariance $\Sigma_h$ at horizon $h$. Setting $b=0$ and $W=\Sigma_h^{-1}$ in §11.5 gives minimum trace reconciliation (MinT).

$$
P_* = I-\Sigma_h A^\top(A\Sigma_h A^\top)^{-1} A,\qquad
\widetilde y_h=P_*\widehat y_h .
$$

Use linearly independent rows of the aggregation equations. The objective uses the precision matrix $W$. Substituting the error covariance itself would penalize changes more heavily in directions with higher variance. See [Wickramasuriya, Athanasopoulos, and Hyndman (2019, Theorem 1)](https://doi.org/10.1080/01621459.2018.1448825).

**Scope of optimality.** Compare all fixed linear maps $P$ that give coherent outputs and preserve every coherent vector, so $AP=0,\ PS=S$. Set $D=P-P_*$. Then $DS=0$, so the rows of $D$ lie in the row space of $A$. Since $P_*\Sigma_h A^\top=0$, the cross terms vanish and

$$
\operatorname{tr}(P\Sigma_h P^\top)
-\operatorname{tr}(P_*\Sigma_h P_*^\top)
=\operatorname{tr}(D\Sigma_h D^\top)\ge0 .
$$

Under unbiasedness, the trace equals the sum of node mean squared errors. Validate again at new origins after substituting an estimated covariance. Systematic base forecast bias, a change to quantile loss, or an added nonnegativity constraint falls outside this guarantee.

**Arithmetic check.** Reuse base forecasts $(4,6,13)$ ordered as two components followed by their total. Let $A=(1,1,-1)$ and take

$$
\Sigma_h=\begin{pmatrix}1&1&0\\1&4&0\\0&0&4\end{pmatrix}.
$$

The same forecasts give the following results. The last column uses the specified true $\Sigma_h$ throughout, independently of the approximations used in fitting each method.

| Method | Error information used | Coherent forecasts | Theoretical error covariance trace |
|---|---|---|---:|
| Bottom-up | Discard the separately fitted forecast for the total | $(4,6,10)$ | 12 |
| Ordinary least squares (OLS) | $W=I$ | $(5,7,12)$ | $16/3$ |
| Variance-weighted least squares (WLS) | $W=\operatorname{diag}(1,1/4,1/4)$ | $(13,22,35)/3$ | $136/27$ |
| MinT | Inverse of full covariance | $(50,81,131)/11$ | $54/11$ |

**Estimation and updates.** Replay several historical origins with information actually available then. For each horizon, collect vectors of mature errors for the same nodes from the same forecast release at each origin. Check node bias and units before estimating covariance. Use forecast error correlations, since correlations between actual sales measure a different relationship. Combining estimates after pairwise deletion can produce a matrix that is not positive semidefinite. When effective origins are fewer than nodes, windows overlap, or nodes are nearly collinear, compare OLS, diagonal WLS, and shrinkage $(1-\alpha)\widehat\Sigma_h+\alpha\operatorname{diag}(\widehat\Sigma_h)$. Here $\operatorname{diag}$ retains diagonal entries and zeros all others. For positive semidefinite sample covariance with positive diagonal and $0<\alpha\le1$, the result is positive definite. [Chapter VII §2.4](../neighbors/reference.md#24-covariance-estimation-and-dimensionality-reduction-before-indexing) covers ill-conditioned covariance. Compare losses by level and the worst node change on later origins excluded from covariance estimation. Assess uncertainty under the relevant time dependence. Reestimate after changing hierarchy membership, base models, or horizons.

**Nonnegative boundary.** Base forecasts $(0,9,3)$ are all nonnegative, yet equal-weight linear reconciliation gives $(-2,7,5)$. Clipping only the negative entry to zero breaks the sum again. Including $z\ge0$ alongside the aggregation equality in the quadratic program of §11.5 gives optimum $(0,6,6)$. Check it on the boundary where the first component is zero by setting both other entries to $t$ and minimizing $(t-9)^2+(t-3)^2$. See [Wickramasuriya, Turlach, and Hyndman (2020)](https://doi.org/10.1007/s11222-020-09930-0). Nonnegativity usually suffices for count means. For actions requiring integer quotas, verify constraints and costs after rounding separately.

## 12. Decide when to switch and what to deliver

### 12.1 Explain one change at a time

| Observation | Hold fixed first | Next comparison to distinguish causes | When to change direction |
|---|---|---|---|
| Expanding candidates raises the ceiling but lowers realized scores | Queries, judgments, and original denominator | Identify incumbents displaced by newcomers. Freeze and recompute within-group features separately and check reordering among existing items | Improve supply if missing candidates limit the ceiling. Change training competitors and scoring features if new negatives outrank positives |
| Within-query order is stable but budget allocation across queries fails | Within-group order | Shift group scores separately and inspect global actions. Check calibration on absolute labels | Restrict use or add observations when supervision cannot establish the needed scale |
| Training scores improve with no operational gain | Actual positions, candidate version, evaluation population, and delays | Compare corrected and uncorrected results on independent judgments. Separate coverage and order | Obtain new judgments or an identifiable policy comparison if exposure lacks support or lists change behavior |
| Column average improves while a critical column deteriorates | Critical column training rows and validation requests | Control denominators, units, capacity per output, total budget, and correction rules in turn | Prefer partial sharing or separate fits for persistent harm concentrated in a few outputs |
| Sequential models look good offline but the whole chain performs poorly | Order and source of prefix predictions | Replay the full chain on held-out requests, substituting true prefixes, eligible predictions, and fallbacks separately | Remove dependencies whose gains require outcomes unavailable at delivery |
| Quantiles of totals are inaccurate while period quantiles look sound | Forecast origin and mature sample | Compare direct total forecasts, identifiable joint models, and sensitivity bounds for dependence | Seek interval total labels when possible actions differ and eligible joint observations are unavailable |
| Delivered order is valid but column loss changes abruptly | Raw scores, model version, column identities | Trace the same request through raw scores, native predictions, calibration, constraints, and fallback | Repair the first step that differs before deciding on retraining |

### 12.2 Assess aggregate gains and individual requirements together

Define improvement for each prespecified metric. Subtract old from new for higher-is-better scores and new from old for losses. Retain paired differences on the same evaluation units, reweighting by target stratum proportions where needed. Specify in advance the minimum primary improvement worth switching for and the allowable deterioration for each critical output.

Let $[L,U]$ be the interval for primary improvement and $\delta$ the gain that must be exceeded. For evidence of superiority, require $L>\delta$. For critical column $j$ with allowable deterioration $\varepsilon_j$, check $L_j>-\varepsilon_j$ in that column's own units. If conclusions must hold across several columns, prespecify the joint decision and coverage procedure. Separate intervals do not automatically yield simultaneous coverage at the same confidence level. For interchangeability, distinguish one-sided noninferiority from two-sided equivalence. If evidence is insufficient, keep the viable comparison and prioritize additional observations on queries or outputs driving the uncertainty.

In query-level evaluation, resample whole queries with identities, ties, and weights intact. Move to user or time-block resampling for dependence at those levels. For multiple outputs, resample all outputs of the same request together, preserving masks and fallbacks. For global allocation of slots across requests, repeat budget-constrained selection in every resample. Reaggregate the specified sufficient counts or predictions for nonadditive metrics. Arbitrarily averaging local ratios can change the result. Include fallbacks, empty results, and unavailable outputs according to the agreed delivery rules. Report availability separately.

### 12.3 Preserve evidence for replay before release

| Stage | Minimum ranking records | Minimum multi-output records |
|---|---|---|
| Decision | Request time, competition and deduplication rules, eligible and supplied identities, initial order, reference sets for group statistics | Request and output identities, target windows, available earlier information, history needed in training and serving |
| Supervision | Display position, whether a judgment was possible, judgment source, sampling probabilities or reasons unavailable | Applicability and visibility masks, annotation protocol, per-column and joint support, maturity times |
| Fitting and selection | Group boundaries, informative pairs and sampling settings, group weights, metric conventions, selected round | Actual row and column weights and denominators, sharing relationships, chain order, source of training predictions at each step |
| Prediction and action | Raw score per item, version, tie key, final list, and displaced items | Original column order, values in restored units, thresholds, reconciliation weights and constraint corrections, fallbacks, final action |
| Evaluation and updates | Ceiling and realized scores on the same denominator, query differences, candidate counts, and scoring cost | Column counts, availability, coverage and losses, joint cost, and paths for missing outputs and timeouts |

Verify that the old design can be replayed on the same inputs first. After a candidate source change, the original ranker may still score each item, but reassess the ceiling, score calibration, and exposure support. After adding labels or changing forecast windows, update eligibility, denominators, and joint observation statistics before checking shared parameters, downstream chains, and constraints. When retraining shared components, preserve a compatible set of prior features, models, output mappings, and fallback rules for restoration.

[Chapter X](../fitting/selection.md) covers state dependencies in fitting, selection, refitting, and updates. [Chapter XI](../predictions/recover.md) covers score reconstruction, calibration, and delivery. [Chapter XII §8](../diagnosis/pipeline.md#8-diagnose-ranking-multi-output-retrieval-and-multistage-prediction-systems) covers ranking and multi-output errors. For a resource bottleneck, see [Chapter XII §11](../diagnosis/resources.md#11-locate-computational-bottlenecks-in-training-and-prediction). Identify the missing evidence when a decision depends on unavailable candidates, an absolute scale, or joint observations. With sufficient evidence, choose the simplest design that meets the primary objective within budget, satisfies individual requirements, and permits replay of the entire decision.
