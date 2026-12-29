# Estimate quantiles from forest leaves

Chapter VI · [§1–2](fit.md) · [§3](weights.md) · [§4–5](output.md) · **§6** · [§7–8](stability.md) · [§9–10](delivery.md)

Determine which observations and weights survive fitting. Check effective support in the requested tail before using leaf distributions.

Reported checks used scikit-learn 1.7.1, with separate 1.9.0 and XGBoost 3.2.0 comparisons where stated.

## 6. Estimate conditional response quantiles with forests

To estimate the 90th percentile of the next response, first determine which responses each reached leaf retains and how much each record contributes to the final distribution. If every tree's leaf contains equal numbers of 0s and 10s, all tree means are 5 and so is their 90th percentile. Yet the lower 0.1 and 0.9 quantiles of the leaf responses are 0 and 10. Saving more tree means cannot distinguish this distribution from one where every response equals 5.

### 6.1 Recover response weights from the reached leaves

Fix a request $x$. For tree $t$, let $a_{it}(x)$ be the nonnegative weight of original record $i$ in the reached leaf **for distribution estimation**. Set it to zero for records not retained or outside the leaf. Let $A_t(x)=\sum_i a_{it}(x)$ and let $S(x)$ be the trees actually used for prediction with $A_t(x)>0$. If $S(x)$ is empty, use the previously validated fallback. Here $v_i(x)$ denotes a distribution weight, distinct from the presampling $v_i$ in §3.5. For equally weighted trees with nonempty $S(x)$, normalize within each tree and then average across trees. Interchanging the sums gives each response's final weight,

$$
\begin{aligned}
\widehat F_x(z)
&=\frac{1}{|S(x)|}\sum_{t\in S(x)}
\frac{\sum_i a_{it}(x)\mathbf 1\{y_i\le z\}}{A_t(x)}
=\sum_i v_i(x)\mathbf 1\{y_i\le z\},\\
v_i(x)&=\frac{1}{|S(x)|}\sum_{t\in S(x)}
\frac{a_{it}(x)}{A_t(x)}.
\end{aligned}
$$

[Meinshausen (2006, §2–3, Equations 4–6)](https://www.jmlr.org/papers/v7/meinshausen06a.html) uses local weights on observations in the same leaf to extend conditional mean estimation to conditional distribution estimation. For a particular implementation, specify separately which records score splits and which remain available to estimate distributions.

| Sampling rule for distribution estimation | Weight within a reached leaf | What to verify |
|---|---|---|
| Each draw from the tree's in-bag sample has equal weight. | A record selected $M_{it}$ times contributes $M_{it}$ units. | Preserve counts when compressing repeated indices. Use $M_{it}w_i$ only if each draw also carries weight $w_i$. |
| Route all training rows through the fitted tree and weight each row equally. | Count each row reaching the leaf once, including rows excluded from fitting the tree. | A row's own response can enter its prediction even if it did not affect any split. Exclusion from splitting alone cannot establish out-of-bag evaluation. |
| Use an estimation subsample separate from the split selection sample. | Count only estimation records reaching the leaf. | A leaf may contain no estimation records. Verify pruning, tree omission, or fallback rules. |

If mean leaves use the same rows, weights, and trees, with no clipping, $\sum_i v_i(x)y_i$ should reproduce the forest mean. This identity can expose missing multiplicities but misses some distributional errors. Also check the **lower quantile** for $0<\tau<1$,

$$
\widehat q_\tau(x)=\inf\{z:\widehat F_x(z)\ge\tau\}
$$

Combine mass at identical response values, accumulate in ascending order, and return the first value at which the total reaches or exceeds $\tau$. With equally weighted responses 0 and 10, the lower median is 0. Averaging the adjacent values upon reaching exactly half the mass gives 5. Both minimize summed absolute loss but deliver different answers. Include tests with cumulative mass exactly at the target level, just below it, and just above it. For $n$ equally weighted occurrences, take the $\lceil n\tau\rceil$th ordered value. In small tests with rational weights, compare cumulative weights and target levels as fractions to distinguish floating-point rounding effects from interpolation differences.

### 6.2 How the order of normalization changes the output

Let $F_t$ be the normalized response distribution in the reached leaf of tree $t$, and $Q_\tau$ the lower quantile operator. Three common procedures compute, respectively,

$$
Q_\tau\!\left(\frac{1}{|S|}\sum_{t\in S}F_t\right),\qquad
Q_\tau\!\left(\sum_{t\in S}\frac{A_t}{\sum_{s\in S}A_s}F_t\right),\qquad
\frac{1}{|S|}\sum_{t\in S} Q_\tau(F_t).
$$

The second pools records from all leaves, giving greater influence to trees whose reached leaves have more total weight. The third retains each leaf's answer at one level but discards cumulative mass needed to answer questions about the mixture.

| Reached leaves of two trees, equal weight per occurrence | $\tau$ | Quantile of equal tree mixture | Quantile of pooled records | Average of tree quantiles |
|---|---:|---:|---:|---:|
| One 10 in the first leaf, four 0s in the second | 0.75 | 10 | 0 | 5 |
| Four 10s in the first leaf, four 0s in the second | 0.75 | 10 | 10 | 5 |
| Twenty 0s in the first leaf, seventeen 0s and three 10s in the second | 0.90 | 0 | 0 | 5 |

In the first row the first two rules give cumulative masses at 0 of $1/2$ and $4/5$, on opposite sides of the target level. In the second row, increasing only the first leaf's weight to match the second makes the two distributions identical. In the last row the leaf quantiles are 0 and 10, yet the mixture already has mass $37/40$ at 0. **Even equal leaf sizes cannot make averaging tree quantiles a substitute for aggregating distributions.**

### 6.3 Choose the split criterion and response retention rule together

For a fixed parent, the gain from a squared-error split is proportional to the product of the two child weight fractions and the squared difference between their means. When only the conditional scale changes and the means coincide, the population gain for the mean is zero. Retaining all responses recovers distributions within the existing partitions. It cannot recover partitions the search never formed.

[Athey, Tibshirani, and Wager (2019)](https://doi.org/10.1214/18-AOS1709) compared conventional quantile regression forests with generalized random forests in two simulations ([author manuscript v4, §5, Figure 2](https://arxiv.org/pdf/1610.01271v4#page=19)). Each used 2,000 records and 40 inputs, 39 of them noise. Both methods detected a jump in the conditional mean. When the conditional mean stayed at zero and the conditional standard deviation of a normal response jumped from 1 to 2, generalized random forests better detected changes in the lower and upper quantiles. Sample splitting differed too, so the comparison does not isolate the split criterion. In finite samples, perturbations due to sampling, competing features, and treatment of zero gains can all affect the result.

**Splits targeting quantiles.** By default, [`quantile_forest` in `grf` 2.5.0](https://github.com/grf-labs/grf/blob/v2.5.0/r-package/grf/R/quantile_forest.R#L11-L44) uses specified response quantiles within the parent node to form intervals. It merges duplicate cutpoints, [labels responses by interval](https://github.com/grf-labs/grf/blob/v2.5.0/core/src/relabeling/QuantileRelabelingStrategy.cpp#L28-L62), and seeks splits that distinguish these classes. Set `regression.splitting=TRUE` for regression splits. The default `honesty=TRUE` separates observations for split selection from those for leaf distribution estimation. Empty estimation leaves are pruned by default. With `honesty.prune.leaves` disabled, a tree reaching an empty leaf skips that prediction. Prediction still uses [cumulative sample weights](https://github.com/grf-labs/grf/blob/v2.5.0/core/src/prediction/QuantilePredictionStrategy.cpp#L50-L81) for quantiles. If training specified only central levels, verify tail resolution separately even when the prediction interface permits requests at extreme levels.

**Regression splits.** In Zillow's [`quantile-forest` 1.5.0](https://github.com/zillow/quantile-forest/blob/v1.5.0/quantile_forest/_quantile_forest.py#L1690-L1707), `RandomForestQuantileRegressor` defaults to squared-error splits. Its `max_samples_leaf=1` retains only one observation per leaf for prediction. This is independent of `min_samples_leaf`, which controls minimum support for growing leaves. The default [interpolation rule](https://github.com/zillow/quantile-forest/blob/v1.5.0/quantile_forest/_quantile_forest.py#L913-L921) is `averaged_inverted_cdf`. For equally weighted draws and nonempty leaves, reproduce the first formula in §6.2 by setting `max_samples_leaf=None` at training and `interpolation="inverted_cdf"` at prediction, with `weighted_quantile`, `weighted_leaves`, and `aggregate_leaves_first` all `True`. The [aggregation code](https://github.com/zillow/quantile-forest/blob/v1.5.0/quantile_forest/_quantile_forest_fast.pyx#L1033-L1173) adjusts each contribution by the reciprocal of leaf size. Turning off only `weighted_leaves` gives the second formula. Turning off only `aggregate_leaves_first` gives the third. These descriptions of both libraries are based on their versioned source. This Zillow release [requires scikit-learn 1.9 or later](https://github.com/zillow/quantile-forest/blob/v1.5.0/pyproject.toml#L11-L15). The checks below implement aggregation separately on 1.7.1.

### 6.4 Check tail support and monotonicity

For upper quantiles, combine repeated draws and cross-tree contributions by original record first. Then aggregate by entities or time blocks likely to share dependence. Let $V_g=\sum_{i\in g}v_i$. At $q=\widehat q_\tau(x)$, also compute $T_g=\sum_{i\in g}v_i\mathbf 1\{y_i>q\}$. Retain at least the following three sets of diagnostics.

| Diagnostic | Interpretation |
|---|---|
| Number of groups with nonzero weight, $\max_g V_g$, and $1/\sum_g V_g^2$ | Detect neighborhoods dominated by a few groups. The last quantity counts equally weighted groups with the same concentration. It does not establish independence. |
| Mass strictly below, equal to, and strictly above $q$ | Distinguish many tied outcomes from scarce extremes. If mass at the maximum exceeds $1-\tau$, the lower quantile is already at the maximum. |
| Number of groups with $T_g>0$, $(\sum_g T_g)^2/\sum_g T_g^2$, and quantiles recomputed after omitting each group in turn | Check whether one source supplies the exceedances. Report no strict exceedances separately because the ratio is then undefined. Removing group weights with partitions fixed tests aggregation sensitivity alone. |

**How many observations does a tail require?** Suppose $m$ independent observations come directly from one continuous conditional distribution. The probability that none exceeds the true $\tau$ quantile is $\tau^m$. A probability of at least 95% of seeing even one observation above the true 99th percentile requires $m\ge\lceil\log(0.05)/\log(0.99)\rceil=299$. This sets no precision requirement for the quantile itself. Forest neighborhoods generally mix inputs and can adapt to responses. The equivalent number of equally weighted groups above cannot replace $m$ in this independent sampling formula.

One extreme record appearing in a hundred trees still contributes only one source. Group observations by their actual dependencies. During an independent validation period, inspect loss, coverage, and fallback rates by support level before setting a minimum. When many values tie at the quantile, very few strict exceedances can be consistent with the target. That alone need not disqualify a prediction.

**Check two directions of ordering separately.** At fixed $x$, quantiles from one distribution are nondecreasing in the level. At a fixed level, increasing a constrained input can have the opposite effect. Suppose the left leaf contains nine 0s and one 10 while the right contains only 2s. The mean rises from 1 to 2 but the lower 0.95 quantile falls from 10 to 2. If all quantile levels must be nondecreasing, check first-order stochastic dominance for comparable $x\preceq x'$,

$$
\widehat F_{x'}(z)\le \widehat F_x(z)\quad\text{for all }z.
$$

For two finite empirical distributions it suffices to check the union of the observed response values. If every tree satisfies the inequality, a mixture with fixed nonnegative weights does too. Omitting empty leaves, pooling by leaf size, and switching to a fallback can change the mixture weights. Recheck the final outputs. If monotonicity is required only at one level, compare that level directly.

**Should you enlarge leaves or narrow neighborhoods?** Suppose the entire forest estimates the distribution from a common sample independent of the data used to grow the trees. Condition on the request, the forest, the estimation inputs, and weights that do not depend on the estimation responses. Denote these conditions by $\mathcal G$. If responses are conditionally independent across records and still have distribution functions $F_{x_i}$ given these conditions, then at a prespecified threshold $z$,

$$
\begin{aligned}
\mathbb E[\widehat F_x(z)\mid\mathcal G]-F_x(z)
 &=\sum_i v_i(x)[F_{x_i}(z)-F_x(z)],\\
\operatorname{Var}(\widehat F_x(z)\mid\mathcal G)
 &=\sum_i v_i(x)^2 F_{x_i}(z)[1-F_{x_i}(z)]
 \le\frac14\sum_i v_i(x)^2 .
\end{aligned}
$$

The first identity measures bias from mixing different conditional distributions. The second shows why you must combine all contributions from a given record before squaring. Larger leaves can reduce weight concentration while mixing more observations from different distributions. The two groups in §6.6 illustrate the tradeoff. If the conditional distribution is differentiable with very low density near the target quantile, even a small error in the distribution function may imply a large quantile error. These expressions apply to a fixed threshold. Substituting a random quantile estimated from the same data gives no coverage guarantee.

[Honest estimation with per-tree sample splitting (Athey et al., 2019, author manuscript v4, Algorithm 1)](https://arxiv.org/pdf/1610.01271v4#page=10) allows a row to play different roles in different trees. It need not satisfy the common independent estimation sample condition above. The asymptotic result in [Meinshausen (2006, Theorem 1)](https://www.jmlr.org/papers/volume7/meinshausen06a/meinshausen06a.pdf#page=7) imposes assumptions on growth in leaf sample sizes, shrinking leaf proportions, split balance, and conditional distributions. Adding trees to a fixed training set cannot establish these conditions.

### 6.5 Save the fitted state for distribution estimation and verify it after reload

Besides tree structure and input transformations, save the responses, original row and source group identifiers, and a mapping from each tree's leaf indices to retained records and their contributions. Record the rules for normalization, empty leaves, quantile boundaries, and fallback. When reducing the retained sample, freeze the actual indices selected. Even a histogram that combines only identical values without binning error loses the information needed for deduplication across trees and tracing sources.

Suppose all trees store $R$ leaf–row associations and a request reaches $L$ associations. Store each response once. The association table costs an additional $O(R)$ in space. Direct extraction and sorting take $O(L\log L)$ time. Alternatively, sort each leaf by response when building the index, then use a multiway merge at query time and stop upon reaching the highest requested level. Include index reads and merging in request latency when comparing deployment options.

**Reported implementation check.** For the three forests in §6.6, the check expanded each draw using `estimators_samples_`, assigned rows to leaves using each tree's `apply`, and compressed repeated indices into index–count pairs. The forest, responses, indices, counts, and target level were serialized and reloaded with `pickle` in the same environment. After reload, the check distributed unit mass within each reached leaf in proportion to counts, averaged across trees, and accumulated by response. A separate calculation accumulated rational weights directly from the original draw sequences and computed lower quantiles. For both groups under all three configurations, the quantiles agreed, every record weight matched before and after reload, and the maximum absolute difference between the reconstructed weighted mean and the forest's original `predict` output was below $5\times10^{-15}$. This check covers only the custom distribution index described here.

### 6.6 Compare splits and fallback against direct quantile regression

**Controlled experiment.** Suppose two groups are equally likely. For $X=0,1$, let $Y$ be uniform on $[-50,50]$ and $[-200,200]$, respectively. Both conditional means are zero, and the true lower 0.9 quantiles are 40 and 160. To impose exactly zero gain, the training responses used a deterministic grid $-50,-49,\ldots,50$ for the first group and the same grid multiplied by 4 for the second. For validation, NumPy `default_rng(0)` drew 10,000 independent values from each continuous distribution in succession. Group coverage was the proportion satisfying $Y\le\widehat q$. Quantile loss was averaged over all validation rows, with individual loss

$$
\rho_\tau(r)=r(\tau-\mathbf 1\{r<0\}),\qquad r=Y-\widehat q_\tau(X).
$$

The forest used `RandomForestRegressor` with 128 trees, `criterion="squared_error"`, `max_depth=1`, `max_leaf_nodes=2`, `min_samples_leaf=5`, and `max_features=1.0`. Bootstrap runs used 202 draws per tree. Full-data runs used every row once. The direct comparator was [`HistGradientBoostingRegressor`](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html) with `loss="quantile"`, `quantile=0.9`, the same depth and leaf count limits, a minimum leaf size of 5, `learning_rate=1`, `max_iter=1`, `early_stopping=False`, and explicit unit weights. Both used `random_state=0`.

| Reported procedure | Trees that split | Predictions by group | Coverage by group | Mean quantile loss |
|---|---:|---:|---:|---:|
| All rows, `min_impurity_decrease=0` | 128/128 | 40, 160 | 90.20%, 90.20% | 11.1369 |
| All rows, threshold $10^{-6}$ | 0/128 | 120, 120 | 100%, 79.99% | 15.8629 |
| Bootstrap, threshold $10^{-6}$ | 128/128 | 41, 160 | 91.17%, 90.20% | 11.1402 |
| Direct quantile regression | 1/1 | 40, 160 | 90.20%, 90.20% | 11.1369 |

The first row had one available split. This version's [split check](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_tree.pyx#L590-L615) allows zero gain at a zero threshold. The second row lost all group distinctions, yet **overall coverage still reached 89.995%**. In the third row, sampling broke the equality of the two empirical means. Direct quantile regression needed only one split and is a useful low-cost comparator for the single level in this task. The experiment fixed the training grid and the only available splitting feature. Sampling cannot be assumed to recover scale information in other settings.

Check the difference analytically. For a uniform response on $[-a,a]$ and prediction $u\in[-a,a]$, integrating quantile loss separately on either side of $u$ gives

$$
\mathbb E[\rho_{0.9}(Y-u)]
=\frac{0.1(u+a)^2+0.9(a-u)^2}{4a}
=0.09a+\frac{(u-0.8a)^2}{4a}.
$$

Using the true quantile in each group gives average risk $(4.5+18)/2=11.25$. A common prediction of 120 exceeds the first group's upper endpoint. Its risk there is $0.1\,\mathbb E[120-Y]=12$ and the second group's risk is 20, averaging 16. Their true coverage rates are 1 and 0.8, giving exactly 0.9 overall. Increasing the validation sample cannot eliminate the group discrepancies. For discrete responses also report the proportion satisfying $Y<\widehat q$. Verify that the target level falls between strict and inclusive coverage.

**Reported implementation check. Reducing support only in the distribution index.** The check retained the trees from the first row and the quantile regressor fitted separately on the full training grid. In each reached leaf for group two, it retained only the three rows $-200,0,200$. A prespecified rule switched to the direct regressor below 20 distinct original rows. This threshold served only to exercise the fallback. For the 10,000 affected requests, forcing the local distribution gave 200, coverage of 100%, and loss of 19.7677. The fallback gave 160, coverage of 90.20%, and loss of 17.7732. The first group was unchanged. In deployment record the trigger and report performance separately on affected requests. If no path has adequate support, flag the requested level as unavailable.

**Operational example. Extrapolation range.** [Taillardat and Mestre (2020, §2.1–2.3)](https://doi.org/10.5194/npg-27-329-2020) describe how Météo-France calibrated temperature forecasts for more than 2,000 stations in Western Europe. Direct empirical temperature quantiles stay within historical observations. The operational procedure instead learned the distribution of deviations from the mean of the raw ensemble forecast. When that mean $b(x)$ is known at prediction time, $q_\tau(Y\mid x)=b(x)+q_\tau(Y-b(x)\mid x)$. Predictions can then move with current forecast levels, though historical support still limits the range of deviations. Inspect error tails under extreme forecasts and evaluate final temperatures after adding the reference back.
