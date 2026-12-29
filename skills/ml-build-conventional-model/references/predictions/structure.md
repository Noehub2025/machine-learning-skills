# Deliver lists, constrained outputs and uncertainty sets

Chapter XI · [§1–3](recover.md) · **§4** · [§5–6](calibration.md) · [§7–8](actions.md) · [§9–10](replay.md)

Specify which outputs are comparable. Check order, totals and the conditions for coverage after all transformations.

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0.

False positives (FP). False negatives (FN).

## 4. Deliver structured predictions

**Define the required object before choosing a transformation.** A results page orders eligible items. A class probability vector binds each probability to a class. A total requires a definition of the components that can be added. These requirements determine which values can be rearranged or summed and which comparisons require further evidence.

Retain the item, event, forecast origin, horizon and hierarchy or quantile level associated with each value. Record inputs and outputs of operations that can change a required relationship. If only final results are visible, limit implementation claims accordingly. Numerical values here illustrate the checks.

### 4.1 Reproduce the ranking before interpreting scores

Fix the query, candidates and versions, fitted scorer, display limit $K$ and a key that resolves ties uniquely. Trace filtering, within-query feature construction, scoring, deduplication, reranking, truncation and backfilling in their actual order. Identify the candidate set at every step. A hidden item can affect the scores of displayed items.

**Replay the same comparison set.** Use the change of winner in [Chapter X §10.5](../fitting/release.md#105-which-cached-scores-survive-changes-to-the-candidate-set) to check that filtering and scaling occur in the intended order. At fixed scope, require the same winner with the cache enabled and disabled. Distinguish the two scopes in cache keys. Even when scores are independent of the set, recompute eligibility and placement. Test a singleton list for zero range.

Some rankings depend on the selected prefix. [Haldar, He and Abdool (2023, “Diversifying by reducing similarity”)](https://airbnb.tech/ai-ml/learning-to-rank-diversely/) describe how Airbnb selects the first listing by booking probability, then discounts remaining scores by similarity to selected listings. Replay each position with the same ordered prefix. At the first change, freeze the old prefix for a comparison that isolates scoring. Then let the new procedure select freely and identify displaced items.

Compare scores and pairwise orders of shared items, then the winner, top $K$ membership, positions and displaced items. Include duplicates at the cutoff, ties spanning it, fewer than $K$ eligible items and empty sets. Verify shorter lists or fallback as specified. Retain retrieval misses in the evaluation denominator. Give the candidate generator the missing item's identifier and the stage that excluded it.

### 4.2 Align scales and units before comparing or combining scores

A loss based only on within-query differences cannot distinguish $s_{qi}$ from $s_{qi}+c_q$ for any common shift $c_q$ within query $q$. The within-query softmax is also unchanged. See the pairwise loss of [Burges et al. (2005)](https://doi.org/10.1145/1102351.1102363) and [Yan et al. (2022, §3.2)](https://doi.org/10.1145/3534678.3539072). Shared parameters may limit realizable shifts, but ranking information alone cannot identify the absolute level.

For two queries with scores $(2,1)$ and $(1,0)$, adding 2 to the second pair leaves both within-query orders, differences and softmax vectors intact but moves the global maximum. A common threshold requires a common reference, such as an independently estimated probability of the same event under comparable exposure. With sufficient supervision, a softmax over displayed items may describe choice conditional on choosing from that set. Allocating all mass to those items excludes a no-choice outcome. When generation changes, check exposure, position and observed outcomes for retained and new items separately.

Express contributions in the same value units per opportunity. Let $C$ denote a click, $D$ a conversion attributed to it and $V$ the conversion value. Under a common impression context $x$ and sufficient data for each condition, this path contributes expected value per impression of

$$
P(C\mid x)\,P(D\mid C,x)\,E[V\mid D,C,x].
$$

[Ma et al. (2018, Equation 1 and Figure 2)](https://doi.org/10.1145/3209978.3210104) use the first two factors for joint click and conversion probability in Alibaba's entire space multi-task model. The third converts probability to expected value. With click probability $0.2$, conditional conversion probability $0.1$ and conditional value 50, the contribution is 1. The joint probability $0.02$ already includes the click. Account for conversions without a click separately on a mutually exclusive path. Compare the probability product with the observed joint frequency, then compare predicted and realized value per impression. Calibration of each factor within its own bins need not calibrate the product. As [O'Brien et al. (2021, §1)](https://doi.org/10.1145/3460231.3478852) note, an unclicked impression leaves conversion under a hypothetical click unobserved. Estimating incremental value under another display policy requires evidence for that comparison.

**Purchase probability and net value.** Let $p_c,p_o,p_r$ denote click probability, purchase probability given a click and return probability given purchase. Assume that a purchase requires a click, a return requires a purchase, a click has no separate value, a purchase contributes 100 before returns and a return costs an additional 120. For $(0.5,0.2,0.2)$ and $(0.3,0.3,0.1)$, expected net values $p_c p_o(100-120p_r)$ are 7.60 and 7.92 per impression. The first item has the higher purchase probability per impression (0.10 versus 0.09) but ranks second by net value.

Test both shifts and scale changes. Adding $0.2s$ to values $(7.60,7.92)$ with scores $(1,0)$ leaves the second item ahead. Doubling the scores puts the first ahead by $0.08$. A uniform shift with a shared coefficient preserves order but can cross an absolute threshold. Justify the conversion to value or fit a combination and verify it in the target units.

### 4.3 Select multiple labels under the actual loss

For each eligible label $j$, verify the positive event, horizon and population underlying $p_j$. Events may coexist, so probabilities need not sum to one. Retain observation masks and counts of confirmed positives and negatives. With one annotated positive, other labels may also be true. See [Cole et al. (2021, §§3–4)](https://arxiv.org/abs/2106.09708). Identify unsupported labels and address selective observation before extending conclusions to all requests.

Under additive costs, the expected saving from selecting label $j$ is the risk of omitting it minus the risk of selecting it,

$$
d_j=c_{\mathrm{FN},j}p_j-c_{\mathrm{FP},j}(1-p_j),
$$

where the subscripts denote false negatives and false positives. Correct actions cost zero. Conditional probabilities and costs must be comparable. Label independence is unnecessary.

| Requirement | Initial rule | Reconsideration |
|---|---|---|
| Unrestricted | Select positive savings and resolve zero by the tie rule. For a positive sum of error costs, the threshold is $c_{\mathrm{FP},j}/(c_{\mathrm{FP},j}+c_{\mathrm{FN},j})$. | A common cost ratio admits a common threshold. Compare label-specific thresholds if ratios differ or another metric governs selection. |
| At most $K$ | Take up to $K$ positive savings in descending order. | Exactly $K$ can force extra loss. For too few eligible labels, use an approved exception or report infeasibility. Rank by probability only if the order agrees with savings. |
| Nonempty set, exclusions or prerequisites | Maximize total savings over feasible sets. If only nonemptiness is required and all savings are negative, choose the eligible singleton with least total cost. | Check whether abstention is a separate action, account for its consequences and recheck constraints after fallback. |
| Exact match | Under zero loss for the exact set and one otherwise, take the allowed set of highest joint probability. | Marginal probabilities rarely identify that set. Obtain joint evidence or reconsider the loss. |

For one slot with probabilities $(0.8,0.6)$, false positive costs $(1,1)$ and false negative costs $(1,3)$, savings are $(0.6,1.4)$. Choosing the larger probability forgoes $0.8$. Record which label is displaced when eligibility or tie rules change.

For individual versus set losses, see [Dembczyński et al. (2010, Equations 6 and 10 and §3.4)](https://icml.cc/Conferences/2010/papers/589.pdf). In a sequential predictor, feed earlier actual predictions to later steps. Replace one earlier prediction with a missing value and inspect downstream eligibility, scores and actions.

Separate threshold selection from calibration. For $F_1=2TP/(2TP+FP+FN)$, $TP$, $FP$ and $FN$ count true positives, false positives and false negatives. Micro averaging pools counts across labels, so frequent labels can dominate. Macro averaging averages label scores after applying the rule for zero denominators. The preferred action may depend on the metric even at fixed probabilities. [Lipton et al. (2014, §§4–7)](https://doi.org/10.1007/978-3-662-44851-9_15) analyze batch dependence and unstable thresholds for rare labels. Compare proposed thresholds with a common rule on independent requests. Report per-label support, loss and predicted positive rate alongside the agreed aggregate. When rare labels cannot support separate tuning, use a credible shared rule if costs permit. Otherwise follow the specified cost rule or defer action.

### 4.4 Correct quantile and ordinal outputs

**Quantiles.** Fix response, request and horizon. For estimates $q_j$ at levels $0<\tau_1<\cdots<\tau_m<1$, check $q_j\le q_{j+1}$ in response-scale scores, native predictions, wrapper results and final outputs. Observing $(12,10)$ become $(10,12)$ at the native interface establishes that ordering occurred by then. It cannot establish a training constraint.

On a fixed grid, sorting assigns the smallest value to the lowest level and preserves all values and multiplicities. Unweighted isotonic projection minimizes the sum of squared adjustments among ordered vectors and gives $(11,11)$ here. For continuous curves, specify weights over levels and how the grid approximates the monotone rearrangement of [Chernozhukov, Fernández-Val and Galichon (2010, §2.1)](https://doi.org/10.3982/ECTA7880). Equal point weights on a sparse, irregular grid can differ from uniform weighting over the probability interval.

Write pinball loss as $L_\tau(q,y)=(\tau-\mathbf 1\{y<q\})(y-q)$, following [Gneiting (2011)](https://doi.org/10.1198/jasa.2011.r10138) and [§3.3 of the preprint](https://arxiv.org/abs/0912.0902). Apply the swap calculation in [Chapter IX §11.3](../outputs/constraints.md#113-sorting-projection-and-joint-fitting-yield-different-answers). Sorting $(12,10)$ at $(0.1,0.9)$ reduces summed loss by $1.6$. [Fakoor et al. (2023, Proposition 2)](https://www.jmlr.org/papers/volume24/22-0799/22-0799.pdf) show that sorting and unweighted isotonic projection both preserve or reduce the equally weighted sum. Individual losses can increase. At $y=12$, sorting increases the lower loss by $0.2$ and decreases the upper loss by $1.8$. A lower-to-upper weight ratio of $10:1$ reverses the aggregate preference.

Before and after correction, report the share of requests with crossings, maximum positive $q_i-q_j$ over $i<j$, loss and coverage at each level and the agreed aggregate. For discrete outcomes, compare the observed frequencies of $Y<q_j$ and $Y\le q_j$ with $P(Y<q_j\mid x)\le\tau_j\le P(Y\le q_j\mid x)$. Stratify by relevant inputs to expose errors hidden by aggregate coverage. Estimate uncertainty by independent sampling unit. Revisit fitting for frequent changes beyond tolerance in critical tails or unacceptable ties.

Also fix the level and vary only the constrained input. With equal weights and the lower quantile convention, a leaf with nine zeros and one 10 has mean 1 and 0.95 quantile 10. A leaf containing only twos has both mean and quantile 2. Increasing means can coincide with decreasing upper quantiles. For the same statistic, fixed nonnegative averaging preserves a common monotonicity direction across components. Input-dependent weights require a separate argument.

**Ordinal classes.** For classes $1,\ldots,J$, express cumulative predictions as $F_j=P(Y\le j\mid x)$ with $F_0=0$ and $F_J=1$. Complement $P(Y>j\mid x)$. For $P(Y\ge j\mid x)$, the complement gives $F_{j-1}$. Verify endpoints, bounds and nondecreasing order before taking $p_j=F_j-F_{j-1}$.

For three classes and internal cumulative probabilities $(0.7,0.6)$, differencing gives a negative middle probability. If squared changes at the internal cutoffs measure correction cost, bounded equal-weight isotonic projection gives $(0.65,0.65)$ and probabilities $(0.65,0,0.35)$. Investigate the zero if middle outcomes occur frequently there. Following [Edlinger et al. (2022, §3.1.1)](https://doi.org/10.1002/sim.9281), compare reliability for each cumulative event and each class before and after correction where probabilities are valid. Count invalid rows separately. Independent recalibration of cutoffs can reintroduce crossings. After the final change check order, nonnegativity and unit sum, then recompute action risks. Permute labeled columns and realign by true class to the cost matrix. With ties resolved by action identifier, the action must stay unchanged.

### 4.5 Determine which horizon forecasts can be added

For additive components conditioned on the same information, conditional means add. Quantiles of totals generally depend on the joint distribution. Two future periods each have a Bernoulli outcome with probability $1/2$ and lower 0.9 quantile 1. If outcomes always coincide, the total has 0.9 quantile 2. If exactly one event occurs, the quantile is 1. Marginals alone cannot distinguish them.

Fit the total directly if sufficient historical totals have matured. Totals alone may leave components unidentified. Alternatively, sum within each aligned joint scenario and take quantiles across totals. Test the joint model on matched outcomes for the corresponding horizons. Independently shuffling paths changes dependence assumptions. [Rangapuram et al. (2021, §3.1.2)](https://proceedings.mlr.press/v139/rangapuram21a.html) project sampled vectors onto the aggregation constraints. Coherent samples can still yield poorly calibrated marginals or totals. Verify both against their own confirmed outcomes and keep unfinished periods pending.

### 4.6 Recheck constraints after hierarchical reconciliation

For additive point forecasts at horizon $h$, match node identities, units, time boundaries and aggregation definitions. Let the full-column-rank summing matrix $S$ map bottom-level values $b$ to all nodes including the bottom level. Coherent vectors have the form $Sb$. If only bottom-level predictions are credible, use their sums as a baseline. When several levels contribute information, compare with a projection of the base forecasts $f_h$.

For unbiased base forecasts with known positive definite error covariance $W_h$, minimum trace reconciliation (MinT) gives

$$
\widetilde f_h = S(S^\top W_h^{-1}S)^{-1}S^\top W_h^{-1}f_h.
$$

Among linear unbiased reconciliations that leave coherent inputs unchanged, this projection minimizes the sum of error variances across nodes. See [Wickramasuriya, Athanasopoulos and Hyndman (2019)](https://doi.org/10.1080/01621459.2018.1448825). Solve the weighted least squares system numerically. Test that a coherent input remains unchanged. The optimality statement needs reexamination for biased forecasts, estimated weights, other losses or further nonlinear constraints.

**Reconstruct errors by horizon after changes to models, horizons or hierarchy.** Write $e_{t,h}=y_{t+h}-f_{t,h}$. Use common historical origins $t$, recreate predictions with information available then and include only outcomes mature by the estimation cutoff. Map old nodes to new ones and identify missing common histories. Check node biases before estimating covariance by horizon. With $n$ complete origins, the centered sample covariance has rank at most $n-1$. For few origins or ill-conditioning, compare equal weights, a positive diagonal covariance and shrinkage toward that diagonal. If $S$ changes, rebuild and check the projection against the new sums before reusing error weights. Pool horizons only with support for shared covariance. On later reserved origins compare applicable old weights, new estimates and simpler baselines. Inspect losses by node and horizon, particularly for poorly fitted series. See [Wang et al. (2025, §§2–3)](https://doi.org/10.1016/j.ejor.2024.12.004). Retain the simpler supported rule if extra estimation does not improve the decision. Flag nodes or actions that have lost support.

**Solve conflicting constraints jointly.** [Wickramasuriya, Turlach and Hyndman (2020)](https://doi.org/10.1007/s11222-020-09930-0) use quadratic programming for nonnegativity. To check equal weighting, reconcile $(0,9,3)$ to $(a,b,a+b)$ by minimizing

$$
a^2+(b-9)^2+(a+b-3)^2.
$$

Stationarity gives $2a+b=3$ and $a+2b=12$, hence $(-2,7,5)$. Clipping yields the incoherent $(0,7,5)$. Under $a,b\ge0$, setting $a=0$ gives $b=6$. The derivative toward positive $a$ is 6. Strict convexity gives the unique optimum $(0,6,6)$.

Check integer feasibility separately for quotas. Rounding coherent $(0.6,0.6,1.2)$ elementwise yields $(1,1,1)$. With nonnegative integers totaling one, both $(1,0,1)$ and $(0,1,1)$ have squared adjustment $0.56$. Any other integer total contributes at least $0.64$ from the total alone. Apply the agreed tie rule. Keep forecasts unrounded if only allocated slots must be integers.

Replay calibration, reconciliation, clipping, rounding and fallback in actual order. Record changes and check final equality residuals, bound violations, order and per-output losses. Reject an infeasible final vector even if each intermediate operation passed its own test. For a minimum-change requirement, verify optimality analytically, inspect the solver gap or compare with independently solved small cases.

### 4.7 Calibrate intervals and class sets for coverage

Ordered quantiles can still miss too many outcomes. For an interval required to contain the next observation with probability at least $1-\alpha$, consider **split conformal prediction**. For classification a set can cover one true class. This differs from choosing simultaneous labels in §4.3.

**Reserve data before specifying a fixed score.** Isolate conformal calibration observations under §6.1. Complete model selection, fitting, quantile reordering and probability calibration elsewhere. Freeze the full procedure and specify $0<\alpha<1$ and a discrepancy score $s(x,y)$ in advance. Fitting a probability map on the same labels used for conformal scores, or pooling fold residuals for a full refit, generally invalidates the rank argument below.

Sort $n$ calibration scores $s_i=s(x_i,y_i)$ in ascending order and append $+\infty$. Count from one and take

$$
k=\lceil(n+1)(1-\alpha)\rceil,\qquad d=s_{(k)},\qquad C(x)=\{y:s(x,y)\le d\}.
$$

Conditional on the frozen procedure, exchangeability of the $n+1$ calibration and new input–outcome pairs makes the new score's rank uniform after random tie breaking. All ranks through $k$ are covered. Retain all outcomes at the boundary, so $P\{Y_{\mathrm{new}}\in C(X_{\mathrm{new}})\}\ge k/(n+1)\ge1-\alpha$. For $k=n+1$ return the entire outcome space. With nine observations and 95% coverage, substituting the largest finite score forfeits the guarantee. A rank within the calibration sample requires $n\ge\lceil1/\alpha\rceil-1$, or 19 for 95% coverage. This minimum says nothing about useful interval width.

| Existing output | Calibration score $s(x,y)$ | New prediction |
|---|---|---|
| Point prediction $m(x)$ | $\lvert y-m(x)\rvert$ | $[m(x)-d,m(x)+d]$ of constant width. See [Lei et al. (2018, Algorithm 2)](https://doi.org/10.1080/01621459.2017.1307116). |
| Lower and upper quantiles $L(x),U(x)$, for example at $\alpha/2,1-\alpha/2$ | $\max\{L(x)-y,y-U(x)\}$ | $[L(x)-d,U(x)+d]$ with input-dependent width. See [Romano, Patterson and Candès (2019, Equations 6–7 and Theorem 1)](https://proceedings.neurips.cc/paper_files/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html). |
| Probabilities $p_j(x)$ aligned by class | $1-p_y(x)$ from the true class column | $\{j:1-p_j(x)\le d\}$. See [Angelopoulos and Bates (2023)](https://doi.org/10.1561/2200000101). |

The second row gives **conformalized quantile regression (CQR)**. Interior observations yield negative scores and $d<0$ narrows the interval. Reversed endpoints give an empty set. If only widening is permitted, specify $\max(d,0)$ in advance. The larger set preserves the lower bound. In the third row $d=0.6$ and probabilities $(0.45,0.40,0.15)$ give the first two classes. Forcing a single choice can break coverage. Set coverage does not establish probability calibration.

**Reported check of interpolation.** A fixed predictor gives every batch an interval of $[8,12]$ minutes. Eight primary-path batches take 10 through 17 minutes. Two fallback batches take 18 and 19. Randomly permute the ten batches, using the last as the new request and the other nine only for conformal calibration. Enumerate the ten equally likely choices. At 80% target coverage use the eighth smallest score.

The rank rule covered eight requests and interpolation covered seven. With 17 minutes held out, the eighth score is 6 and the interval is $[2,18]$. Linear interpolation of the 80th percentile gives 4.8 and an upper limit of 16.8, missing this case. Rank selection covers eight overall but neither fallback. **Marginal coverage** averages over the calibration sample and new request together. It need not hold for a fixed calibration sample, input or subgroup.

**Acceptance checks.** On independent data report covered and total counts by path, horizon and important group, along with width or set size, empty sets and full sets. For prespecified groups requiring separate guarantees, rank within each group under within-group exchangeability. Check minimum sample sizes separately. For simultaneous coverage across horizons, treat each trajectory as a unit and calibrate the maximum score across horizons after prespecified scaling. Verify exchangeability across trajectories. Recompute scores under a new fit or path using eligible calibration observations.

Temporal drift and covariate shift can break exchangeability. Replay in chronological order and monitor recent coverage. Rolling updates alone cannot establish the guarantee. [Tibshirani et al. (2019, Corollary 1 and Figure 1)](https://proceedings.neurips.cc/paper_files/paper/2019/file/8fb21ee7a2207526da55a679f0332de2-Paper.pdf) shifted the covariate distribution in airfoil noise data. At a 90% target, average ordinary split conformal coverage fell from 90.2% to 82.2%. With an invariant conditional outcome distribution, target covariates absolutely continuous with respect to source covariates and a known density ratio, use their weighted quantile with the new request's mass at $+\infty$. Assess estimation error when substituting an estimated ratio.
