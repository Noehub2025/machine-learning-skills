# Set neighborhood size, weights and fallback

Chapter VII · [§1–2](reference.md) · **§3–4** · [§5–6](local.md) · [§7–8](search.md) · [§9–10](refresh.md)

Use §3.2 to change range or count, §3.3 for repeated sources, §3.4 for rare events and §3.5 for fallback. Under §4 select the row weights and the estimate for the requested outcome.

[3. Choose a neighborhood using local error and independent support](#3-choose-a-neighborhood-using-local-error-and-independent-support) · [4. Recover the delivered quantity from distances and weights](#4-recover-the-delivered-quantity-from-distances-and-weights)

Reported checks used scikit-learn 1.7.1. The search checks used Faiss 1.10.0 and hnswlib 0.8.0.

## 3. Choose a neighborhood using local error and independent support

### 3.1 What changes when one more neighbor enters?

Consider the conditional mean $m(x)=\mathbb E[Y\mid X=x]$. Fix the query, reference inputs, eligibility, and distance. Let $w_i\ge 0$ with $\sum_i w_i=1$ and zero weight outside the neighborhood. Denote the information that determines weights by $\mathcal H$ and assume

$$
Y_i=m(x_i)+\varepsilon_i,\qquad
\mathbb E[\varepsilon_i\mid\mathcal H]=0,\qquad
\operatorname{Cov}(\varepsilon\mid\mathcal H)=\Sigma.
$$

Here $m$ applies to both the current request and the reference population. For $\widehat m=\sum_i w_iY_i$, direct expansion gives

$$
\mathbb E[(\widehat m-m(x))^2\mid\mathcal H]
=\left[\sum_i w_i\{m(x_i)-m(x)\}\right]^2+w^\top\Sigma w.
$$

The left side measures error in estimating the conditional mean. For an independent new response, add the conditional variance at the query point. If selection depends on label arrival, residual size, or a distance learned from the same responses, justify the conditional zero-mean assumption again. If historical relationships are $m_i$, the bias contains an additional term $\sum_iw_i[m_i(x_i)-m(x_i)]$. This difference across periods or populations can persist even as geometric distances approach zero.

If $\lvert m(x_i)-m(x)\rvert\le H d_i$ locally, absolute bias is at most $H\sum_iw_i d_i$ and hence at most $H r_k$, where $r_k$ is the distance to the $k$th neighbor. The first bound better reflects weighting. Under conditional independence and common variance $\sigma^2$, the variance is $\sigma^2\sum_iw_i^2$. With equal weights on $k$ neighbors at mean distance $\bar d_k$, an upper bound on mean squared error is

$$
B_k=H^2\bar d_k^2+\frac{\sigma^2}{k}.
$$

Adding the next neighbor strictly reduces this bound only when

$$
H^2(\bar d_{k+1}^2-\bar d_k^2)<\frac{\sigma^2}{k(k+1)}
$$

The right side falls quickly as $k$ increases. If the first four distances are 1 and the fifth is 6, the mean distance rises from 1 to 2 while the variance term falls by only $\sigma^2/20$. The bound decreases only for $\sigma^2>60H^2$. Actual bias can be much smaller when directions offset one another. Unknown $H$ and $\sigma$ cannot directly set production thresholds. The calculation explains why neighbor counts should be accompanied by distance jumps, mean distances, and weights.

[Anava and Levy (2016, §§2–3)](https://proceedings.neurips.cc/paper_files/paper/2016/file/2c6ae45a3e88aee548c0714fad7f8269-Paper.pdf) jointly optimize neighbor count and weights for an error bound under assumptions including bounded noise. The resulting weights decline linearly with distance and vanish beyond a threshold. Their bound differs from the conditional mean squared error bound above. The transferable design idea is to adapt weights to the local distribution of distances and test the value of that adaptation on independent requests.

### 3.2 Fixed counts, fixed radii, and adaptive bandwidths

| Rule | What stays fixed | Easily overlooked risk | Record alongside the prediction |
|---|---|---|---|
| Take the nearest $k$ | Count when enough records qualify | In sparse regions the neighborhood can cross into a different prediction regime. | $r_k$, mean distance, distance gaps, and number of independent sources |
| Take all records with $d_i\le r$ | Maximum acceptable distance | Some requests find no neighbors. Others read most of the collection. | Empty neighborhood rate, distribution of result lengths, and peak memory per batch |
| Take at most $k$ within radius $r$ | Both maximum distance and contributor count | Boundary ties, truncation, and budget limits can change weights. | True count inside the radius, actual return count, and truncation reason |
| Set bandwidth $h(x)$ from local distances | Kernel decay relative to the neighborhood scale | Sparse neighborhoods can give distant records the influence of nearby ones. A zero bandwidth is undefined. | Bandwidth, actual count of positive weights, concentration, and maximum physical distance |

**Initial settings.** Start with an interpretable distance limit when available. Otherwise, use the development distribution of $r_k$ for queries with enough eligible references. Compare a median limit, a higher quantile, and no radius limit. Count queries with fewer than $k$ eligible records separately and keep them in the denominator for final coverage. When estimating radii by querying training inputs against themselves, exclude the query, related records, and future information as the intended task requires. Reestimate after changing scales, fields, index distance units, or the reference window.

The kernel $K$ here only converts distances to local weights. Check nonnegativity and the normalization denominator. For reuse in a kernel method such as a support vector machine, also check the applicable positive semidefiniteness requirement. With $h(x)=r_k$ and $K(u)=(1-u)_+$, the $k$th record receives exactly zero weight at positive bandwidth. Boundary ties can reduce the contributor count far below $k$. If all first $k$ records lie at the same positive distance, weights even sum to zero. Try the next distinct distance as bandwidth or a kernel that stays positive at the boundary. If no next distance exists, the bandwidth is zero, or it exceeds the permitted limit, invoke an explicit tie rule or fallback. Retrieving only the first $k$ records for a Gaussian kernel also truncates and renormalizes the weights. Hold bandwidth fixed and expand retrieval to measure how much truncation changes the estimate.

**When should $k$ grow?** Under the local mass approximation in §2.5, use equal weights and substitute the radius into the looser squared bias bound. This gives $H^2(k/(nC_x))^{2/q}+\sigma^2/k$. For roughly stable $H,\sigma,C_x>0$ and local dimension $q>0$, balancing the terms gives growth of order $n^{2/(q+2)}$ for $k$. With a small fixed $k$, the constant-variance noise term persists as the collection grows. Conversely, a fixed $k/n$ can keep neighborhoods too wide indefinitely. See [Stone (1977)](https://doi.org/10.1214/aos/1176343886) on consistency of neighbor regression. The familiar conditions $k\to\infty$ and $k/n\to0$ for independent, identically distributed Euclidean samples are asymptotic. They cannot specify a neighborhood for each query in a finite collection.

### 3.3 Trace record weights to entities and sources

Combine contributions from the same record across shards, trees, or retrieval channels before measuring concentration. For disjoint source groups $g$, define

$$
N_w=\frac{1}{\sum_iw_i^2},\qquad
W_g=\sum_{i\in g}w_i,\qquad
G_w=\frac{1}{\sum_gW_g^2}.
$$

With $m$ positive-weight records, $1\le G_w\le N_w\le m$. Squaring sums of nonnegative weights adds cross terms, and equal weights minimize the sum of squares. Suppose nine of ten equally weighted records come from one entity and one from a second. Then $N_w=10$ and $G_w=1/(0.9^2+0.1^2)=50/41$. Even ten distinct entities may share a common shock in one period and therefore provide fewer than ten independent observations.

When do these quantities determine variance? Assume conditional noise variance $\sigma^2$ throughout, uncorrelated groups, and common correlation $\rho\in[0,1]$ between distinct records within a group. Collecting the off-diagonal terms within groups gives

$$
w^\top\Sigma w
=\sigma^2\left[(1-\rho)\sum_iw_i^2+\rho\sum_g W_g^2\right]
=\sigma^2\left(\frac{1-\rho}{N_w}+\frac{\rho}{G_w}\right).
$$

For the nine-plus-one example with $\rho=1/2$, variance is $0.46\sigma^2$, equivalent to about 2.17 independent observations with the same noise variance. With serial dependence, overlapping groups, or input-dependent variance, return to the covariance expression or resample at the actual units of dependence. $N_w$ and $G_w$ remain useful concentration diagnostics.

**Remove one group.** Hold relative weights among the remaining records fixed and admit no new neighbors. For $0<W_g<1$ and group weighted mean $\bar Y_g$,

$$
\widehat m_{-g}-\widehat m
=\frac{W_g}{1-W_g}(\widehat m-\bar Y_g).
$$

Removing a heavily weighted source can have little effect on a particular prediction if its mean happens to match the overall estimate. At $W_g=1$, the remaining records cannot define that estimate. Before release, also repeat the full retrieval procedure with replacements allowed. The difference now includes changes in radius, weights, and fallback. Before equalizing total weight across sources, confirm that the target averages over sources. Switching from an average over records to one over sources changes the population quantity being estimated.

### 3.4 Support for rare classes and the upper tail

For $m$ independent observations in a given neighborhood with common event probability $\pi$, the probability of seeing no event is $(1-\pi)^m$. To keep it at most $\alpha$, for $0<\pi,\alpha<1$, require

$$
m\ge\left\lceil\frac{\log\alpha}{\log(1-\pi)}\right\rceil.
$$

For $\pi=0.01,\alpha=0.05$, a 95% chance of seeing at least one event requires 299 observations (see [Chapter VI §6.4](../forests/quantiles.md#64-check-tail-support-and-monotonicity)). With five observations, about 95.1% of neighborhoods contain none. For unequal probabilities under conditional independence, use $\prod_i(1-\pi_i)$. Neither $N_w$ nor $G_w$ substitutes for the independent trial count. With point masses, the probability of exceeding the target quantile can also be less than $1-\tau$.

In binary classification, conditional on the inputs and weights, independent Bernoulli observations give the score $\widehat p=\sum_iw_iY_i$ variance $\sum_iw_i^2\pi_i(1-\pi_i)\le 1/(4N_w)$. For a conditional standard deviation of at most 0.05 from this source, $N_w\ge100$ suffices under the worst-case variance. This leaves local heterogeneity, selection bias, and calibration error uncontrolled. If widening the neighborhood crosses risk strata, compare shrinkage toward a reliable base rate, a global model, or a more informative representation.

For high quantiles, report total weight and, by source, the weights above and exactly at the predicted quantile. Measure how the quantile changes after removing major sources. If one source persistently determines an extreme order statistic, rereading that source adds no independent tail information. With partially annotated outputs, recompute eligibility, weights, and denominators separately for each output. If both records have the first label but only one has the second, the second local average may have a single contributor. Selecting the same two records and masking missing labels can give different coverage from searching for two eligible records separately for each output.

### 3.5 Measure the benefit of fallback on requests that switch

Let $A$ indicate that local prediction is permitted, $f$ denote the local predictor, and $g$ the fallback. For a common target and loss $\ell$ additive across requests,

$$
R=\Pr(A)\mathbb E[\ell(f,Y)\mid A]
  +\Pr(A^c)\mathbb E[\ell(g,Y)\mid A^c].
$$

Branches with zero probability contribute nothing. If $f$ was available on every request and a set $S$ now switches to $g$, the change in risk is

$$
\Delta R=\Pr(S)\,\mathbb E[\ell(g,Y)-\ell(f,Y)\mid S].
$$

Poor local predictions at large distances identify a region to investigate. Establish that the alternative performs better on **those same distant requests**. Where a local estimate is undefined, compare deliverable fallback paths directly. Never invent scores for nonexistent predictions. Recompute metrics such as area under the receiver operating characteristic curve (AUC) and overall $F_1$ on the combined results.

First remove ineligible or incomparable records. Define $A$ using maximum radius, positive-weight count, $N_w$, source concentration, and target-specific support requirements. Compare prespecified thresholds on development data, reporting coverage, branch losses, total loss, and cost. Eliminate configurations violating hard constraints first. For adjustable thresholds, retain the simpler rule if lower coverage brings no independently verified overall benefit. A configuration cannot serve mandatory requests if it lacks an eligible fallback when one is needed.

## 4. Recover the delivered quantity from distances and weights

### 4.1 Specify where each weight enters

For eligible neighbors already selected for the query, let $a_i$ be a nonnegative observation weight and $K_i$ a nonnegative measure of proximity. Verify that both are finite and have clear interpretations. Define

$$
v_i=a_iK_i,\qquad S=\sum_i v_i,\qquad w_i=v_i/S\quad(S>0).
$$

An observation weight $a_i$ can represent multiplicity, exposure, adjustment for sampling from a target population, or measurement precision. These meanings are distinct. Suppose record $i$ has $N_i$ events in $e_i>0$ opportunities and $Y_i=N_i/e_i$. In the same neighborhood, $a_i=e_i$ gives $\sum_iK_iN_i/\sum_iK_ie_i$, while $a_i=1$ gives the local average of record rates. For two equally close rows with rates $1/1$ and $0/9$, the former gives 0.1 and the latter 0.5. The target unit determines which is appropriate. Replicating each row $e_i$ times before taking the top $k$ also changes candidate membership.

| Distance weight | Effect | Settings to consider together |
|---|---|---|
| $K_i=1$ | Easiest to audit for a fixed neighborhood. Minimizes noise variance with equal observation weights and independent noise of common variance. | Eligibility, radius, and count determine all locality. |
| $K_i=d_i^{-\gamma}$, $\gamma>0$ | Favors nearby records at positive distances. Start by comparing $\gamma=1$ with uniform weights. | Zero-distance rule, smallest resolvable difference, and possible use of squared distances by mistake |
| $K_i=(d_i+\epsilon)^{-\gamma}$, $\epsilon>0$ | Limits the advantage of very small distances while retaining records at nonzero distances. | Choose $\epsilon$ in distance units using measurement resolution and local distance quantiles. Convert it whenever distances are rescaled. |
| $K_i=\exp[-d_i^2/(2h^2)]$, $h>0$ | Controls the scale of weight decay with distance. | Fixed or local bandwidth, truncation, and numerical underflow. Subtract the largest log weight before exponentiating. |

Multiplying all positive distances by $c>0$ preserves normalized inverse-power weights if membership stays fixed and there are no additional thresholds. Gaussian weights require multiplying $h$ by $c$, and a fixed radius needs the same conversion. Applying inverse-distance weighting to squared distances doubles the exponent. For distances 1 and 2, responses 0 and 1, and equal observation weights, the mean changes from $1/3$ to $1/5$ with no change in recall.

If any zero-distance records have positive observation weights, one option is to normalize $a_i$ over those records alone. If all zero-distance records have $a_i=0$, decide in advance whether to exclude noncontributors and search for replacements. Adding a small constant to the denominator alone lowers the sum of normalized weights below 1, preventing reproduction of even a nonzero constant response. For intentional shrinkage, specify the prior and its strength explicitly.

**Truncate by distance or rank by recency-adjusted weight?** To downweight old records, consider

$$
v_i=a_iK_d(d_i)\,2^{-\Delta t_i/H},\qquad
\Delta t_i=t-t_i\ge0,\quad H>0 .
$$

The half-life $H$ has the same units as record age. Use event time for $t_i$ if the underlying process changes over time. Label arrival determines eligibility. Late arrivals should retain their original event ages. Among matches of similar quality, look for an age at which their predictive value starts to decline. Use that age as a trial $H$. If age effects are uncertain and the history spans several updates, one update interval gives a trial scale. Retain no decay when shorter memory offers no useful gain. Compare $H/2$, $H$ and $2H$ against no decay on the same forward validation windows. Shorten $H$ if stale matches still drive errors. Lengthen it if recent matches alone give unstable estimates. Recheck candidate truncation (§7.5) when age affects selection. Examine weight concentration, independent source counts, and prediction loss by stratum as in §3.

Suppose three eligible records have distances $(1,2,3)$, ages $(4H,4H,0)$, and responses $(0,0,1)$. With $a_i=1$ and $K_d(d)=1/d$, raw weights are $(1/16,1/32,1/3)$. Taking the closest two before decay gives 0. Selecting the two largest $v_i$ and normalizing gives $16/19$. Including all three gives $32/41$. For the second objective, even an exact index returning the two closest records omits the largest contributor from $C_q$. Check candidate truncation as in §7.5.

Distinguish relative weights from the age of the collection as a whole. With fixed membership, distances, and observation weights, advancing time by $H$ halves every $v_i$ and leaves normalized weights unchanged. To reduce local influence as the entire set ages, trigger fallback based on the age of the most recent event or use the prior shrinkage in §4.2 while preserving the absolute scale of $S$.

### 4.2 Means, class probabilities, and votes

The mean $\sum_iw_iY_i$ minimizes local weighted squared loss. For mutually exclusive classes, encode each class as a unit vector and compute each component as

$$
\widehat p_c=\sum_iw_i\mathbf 1\{Y_i=c\}.
$$

These are weighted empirical frequencies. When delivering probabilities, check class base rates, calibration by group, and proper scoring rules. Under zero-one loss, choosing the largest component minimizes estimated misclassification risk. For a general cost matrix $C(a,c)$, choose a feasible action minimizing $\sum_c C(a,c)\widehat p_c$ and specify how to resolve ties. Weighted voting with neighbors’ hard labels gives the same result as maximizing the vector above. If neighbors supply probability distributions, converting each distribution to a hard label before voting discards confidence information.

**Accuracy alone cannot establish probability quality.** With $k=5$ and equal weights, a binary frequency can take just six values. Assigning zero probability to the observed class incurs infinite theoretical log loss. Report the fraction of such requests even if the scoring library clips probabilities. Given a probability vector $\pi$ estimated from the training portion and appropriate to the target population, consider

$$
\widehat p_c^{\,\mathrm{shr}}=
\frac{\sum_i v_i\mathbf 1\{Y_i=c\}+\alpha\pi_c}{S+\alpha}.
$$

For unweighted counts, $\alpha$ acts as a total prior count. With general kernel weights, multiplying all weights by 10 preserves the unshrunk frequencies but reduces shrinkage at fixed $\alpha$. Specify weight units or choose $\eta$ directly in $\eta\widehat p+(1-\eta)\pi$. On development requests, group neighborhoods by $S$ and inspect probability loss against the prior alone. For a first comparison, choose a positive weight sum $S_*$ near the point where local frequencies start to improve on the prior. If no such point is clear, use the median positive $S$ as a trial scale. Set $\alpha=S_*$ so that the local share $\eta=S/(S+\alpha)$ equals one half there. Compare with no shrinkage and with the prior alone. Increase $\alpha$ if sparse neighborhoods remain overconfident. Decrease it if well-supported local differences disappear. Check probability loss on independent requests by support range. If $S$ mostly reflects arbitrary weight scaling or repeated records, use independent support (§3.3) to set $\eta$ directly.

**Numerical stability affects shrinkage.** Let $m$ be the largest log weight among positive weights. Computing $v_i'=\exp(\log v_i-m)$ directly from log weights prevents simultaneous underflow to zero. For normalization alone, the common factor cancels. When mixing with $\alpha>0$, rescale the prior strength by the same factor, or recover $\log S=m+\log\sum_i v_i'$ and compute the mixing coefficient on the observations as $\operatorname{logistic}(\log S-\log\alpha)$. If there are no positive weights, invoke the zero-support rule first.

Frequencies computed after upweighting positives for cost generally require correction for the actual sampling and weighting process. Consistent with the target definition in [Chapter II §5.5](../targets/selection.md#55-decide-whether-a-change-in-misclassification-costs-warrants-retraining), leave costs to the final decision step if they affect only the action.

[Samworth (2012, Theorems 1 and 2)](https://doi.org/10.1214/12-AOS1049) studies excess classification risk for rank-based neighbor weights under assumptions involving smoothness and the classification boundary. Optimality applies to the stated classification risk and asymptotic conditions. For probabilities of rare events, reassess the $k$ and weights selected by accuracy using probability loss.

### 4.3 Medians, conditional quantiles, and intervals

For a fixed query, define the local empirical distribution and lower quantile by

$$
\widehat F_x(t)=\sum_i w_i\mathbf 1\{Y_i\le t\},\qquad
\widehat Q_\tau(x)=\inf\{t:\widehat F_x(t)\ge\tau\},\quad 0<\tau<1.
$$

Select records and weights by distance, then sort by **response value**. Combine mass at identical responses and take the first value at which cumulative mass reaches $\tau$. With quantile loss $\rho_\tau(u)=u(\tau-\mathbf 1\{u<0\})$, minimizers of weighted loss satisfy $\widehat F_x(t^-)\le\tau\le\widehat F_x(t)$. If the cumulative mass hits the threshold exactly before a gap, the minimizer need not be unique. Specifying the lower quantile makes replay unambiguous. See [Bhattacharya and Gangopadhyay (1990)](https://doi.org/10.1214/aos/1176347757) on nearest-neighbor conditional quantiles and local smoothing parameter selection.

**Arithmetic check.** Responses $(1,3,9)$ with weights $(0.2,0.3,0.5)$ give a mean of 5.6, a lower median of 3, and a lower 0.9 quantile of 9. Every value in $[3,9]$ minimizes weighted absolute loss. Scaling weights to replication counts $(2,3,5)$ makes 3 and 9 the fifth and sixth order statistics of ten observations. Their average of 6 also minimizes absolute loss but fails the specified lower quantile definition.

**Reported check of cumulative rounding error across a response gap.** Let `y` contain eight zeros followed by two ones. Its lower 0.8 quantile is 0. In NumPy 2.3.2, `c = np.full(10, 0.1).cumsum()` gave `c[7]` equal to `0.7999999999999999`. Directly evaluating `y[np.searchsorted(c, 0.8)]` gave 1. On the same input, `np.quantile(y, 0.8, method="inverted_cdf")` returned 0. For integer counts and level $a/b$, test whether $b$ times the cumulative count has reached $a$ times the total count, guarding against integer overflow. Here $5\times8$ equals $4\times10$, selecting the eighth observation. For arbitrary floating-point weights, fix summation order and precision. Replay queries near a threshold at higher precision. An arbitrary tolerance changes the quantile definition for every query.

When merging shards, choose mixture weights according to the target population and take quantiles of the pooled distribution. Reuse the two equally weighted groups in [Chapter VI §6.2](../forests/quantiles.md#62-how-the-order-of-normalization-changes-the-output). One has 20 zeros and the other 17 zeros and three tens. Their equal mixture has mass $37/40$ at zero and lower 0.9 quantile 0. Averaging the shard quantiles of 0 and 10 gives 5. The shard interface should at least allow reconstruction of the necessary cumulative mass or quantify its approximation error.

Multiple quantiles from one distribution function are ordered automatically. Choosing neighborhoods, bandwidths, or residual versions separately can break this property. On the delivered scale, check ordering, quantile loss at each level, and the frequencies of outcomes strictly below and at or below the predictions. Point masses can make the two frequencies differ substantially. For intervals, also check both tails, widths, and group coverage. Mass within an empirical interval alone cannot establish coverage on new requests.

### 4.4 Check weighting and ties in scikit-learn

In scikit-learn 1.7.1, [`KNeighborsRegressor.fit`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/neighbors/_regression.py#L204-L222) and [`KNeighborsClassifier.fit`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/neighbors/_classification.py#L221-L239) do not accept a per-row `sample_weight`. A custom `weights` callback [receives only the distance array](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/neighbors/_base.py#L102-L124). Different records can share a distance, so distance cannot identify a record. For observation weights, custom tie handling, or quantiles, retrieve distances and stable identifiers first and aggregate explicitly. Evaluation weights in `score` also leave neighbor contributions unchanged.

**Reported check with several zero-distance records.** Fitting `KNeighborsRegressor(3, weights="distance", algorithm="brute")` to one column $(0,0,1)$ and responses $(1,3,99)$ gave 2 at query 0. When a result row contains zero distances, this version assigns 1 to those entries and 0 to the others. For a custom function returning all zeros, the regression path [divides directly by the weight sum](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/neighbors/_regression.py#L248-L265). The check yielded `NaN` and a runtime warning. Using the same three integers as class labels, the classifier’s [`predict_proba`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/neighbors/_classification.py#L380-L408) raised `ValueError`. Check for valid contributions before estimation in either case.

**Ties arise at two stages.** Records at the same distance compete for the last slot, determining which enter the estimate. Classes with equal total mass compete for the final action. An odd neighbor count still allows multiclass ties, weighted ties, and ties at the retrieval boundary.

| Reported input and call | Result | Interpretation |
|---|---|---|
| Coordinates $(-1,1)$, labels $(8,2)$, query 0, `KNeighborsClassifier(1, algorithm="brute")` | Returned label 8. Reversing both coordinates and labels by row gave 2. | Input order affected boundary selection here. Other backends need not choose the first row. |
| Same two rows, two equally weighted neighbors | Both orders gave `classes_` of $(2,8)$, probabilities $(0.5,0.5)$, and prediction 2. | The implementation’s class handling resolved the score tie. Arbitrary class codes should carry no domain priority. |

The [classifier documentation](https://scikit-learn.org/1.7/modules/generated/sklearn.neighbors.KNeighborsClassifier.html) also warns of order dependence when neighbors $k$ and $k+1$ have equal distances and different labels. Establish a total order by distance and stable identifier or include every boundary tie. Starting from equal weights at fixed $k$, suppose $m$ records are strictly closer and $b$ lie at the boundary. Keep weight $1/k$ on each interior point and assign $(k-m)/(kb)$ to each boundary point. This requires retrieving the entire tied group. Reordering only the $k$ returned identifiers cannot recover ties lost to truncation.

### 4.5 Three minimal checks for radii, missing entries, and sparse graphs

**Check 1. An empty radius search may return a finite value.** A scikit-learn 1.7.1 regression check used reference coordinates 0, 0 and 1 with responses 1, 3 and 99. The queries were 0 and 5, and the radius was 0.5. The `RadiusNeighborsRegressor` used exhaustive search (`algorithm="brute"`) with NumPy 2.3.2 on macOS 26.5 (arm64). Only the response type changed from `float64` to `int64`.

Both runs returned neighbor counts $(2,0)$. Floating-point responses yielded $(2,\mathrm{NaN})$ with a warning about missing neighbors. Integer responses yielded $(2,0)$ in this environment with an invalid cast warning. [This implementation](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/neighbors/_regression.py#L477-L508) creates a placeholder with `np.full_like(_y[0], np.nan)`, inheriting the response type. The resulting integer placeholder can vary across platforms. Detect empty neighborhoods before aggregation and cast response arrays to floating point when they need to represent missing values.

With `RadiusNeighborsClassifier(radius=0.5, weights="distance", algorithm="brute")`, labels $(0,0,1)$, and only query 5, the default call raised an error. Setting `outlier_label=0` gave probabilities $(1,0)$. Specifying `-1` outside the training classes yielded prediction $-1$, probabilities $(0,0)$, and a warning. See the [empty neighborhood branch in this version](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/neighbors/_classification.py#L814-L874). If delivery requires valid probabilities, use a qualified probability fallback. Neither an all-zero vector nor a unit vector for the default class measures observed confidence.

**Check 2. The same radius can imply different boundaries.** Query zero against a single reference $1+2^{-26}$ with `NearestNeighbors(radius=1, algorithm="brute").radius_neighbors`, using matching precision on both sides. Double precision excluded the point. Single precision rounded it to 1 and included it. A SciPy 1.15.2 `cKDTree` built on the double-precision reference 1 gave distance $+\infty$ and missing index 1, equal to the tree size, for [`query([0.],k=1,distance_upper_bound=1.)`](https://docs.scipy.org/doc/scipy-1.15.2/reference/generated/scipy.spatial.cKDTree.query.html). In contrast, [`query_ball_point([0.],r=1.)`](https://docs.scipy.org/doc/scipy-1.15.2/reference/generated/scipy.spatial.cKDTree.query_ball_point.html) returned index 0. Check top-$k$ selection with a distance limit separately from closed-ball membership. Mask missing entries before using returned indices to read labels.

**Check 3. Implicit zeros in a sparse distance graph.** For coordinates $(0,2,5)$ and responses $(1,3,99)$, fit `KNeighborsRegressor(1, metric="precomputed", algorithm="brute")` with the matrix of pairwise absolute distances. A new query’s compressed sparse row (CSR) stored only 0 in column 0 and 2 in column 1, leaving column 2 absent. The reported prediction was 1. Calling `eliminate_zeros()` left only column 1 and changed the prediction to 3. Converting this row to a dense array gave $(0,2,0)$, turning both missing edges into shortest edges. The prediction was 1 in this run. Asking for two neighbors with the pruned sparse input raised an error.

The [precomputed sparse graph path](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/neighbors/_base.py#L318-L343) uses row pointers to count stored entries and extracts their distances and column indices. Missing edges do not participate in ranking. Explicit zeros can. A graph storing only a few candidates in advance can pass shape checks yet lose the correct neighbors after fold splitting, self-exclusion, or entity filtering. Check valid edge counts and neighbor identities per row. Rebuild against the fold’s eligible records when necessary.
