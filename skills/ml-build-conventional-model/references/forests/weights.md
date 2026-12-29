# Trace sampling and leaf support

Chapter VI · [§1–2](fit.md) · **§3** · [§4–5](output.md) · [§6](quantiles.md) · [§7–8](stability.md) · [§9–10](delivery.md)

Distinguish a row's probability of selection from its weight in a fitted tree. Check the sampling procedure in the actual version before interpreting leaf counts.

Reported checks used scikit-learn 1.7.1, with separate 1.9.0 and XGBoost 3.2.0 comparisons where stated.

Random forest (RF).

## 3. Trace one record's contribution from sampling to the leaf value

### 3.1 Distinguish per-draw probability, realized multiplicity, and fitting weight

If a record is drawn twice, can it satisfy a two-row leaf minimum? If its observation weight is also three, does it count twice or six times in the leaf mean? Reconstruct the row indices the sampler gives the tree, the weights used to score splits, and the denominators of leaf statistics separately.

Suppose the training set has $n$ rows. Tree $t$ makes $m$ independent draws with replacement. Each draw selects original row $i$ with probability $p_i$. Let $M_{it}$ count its selections. Given the sampling distribution,

$$
M_{it}\sim\operatorname{Binomial}(m,p_i),\qquad
\mathbb E[M_{it}]=mp_i,\qquad
\Pr(M_{it}>0)=1-(1-p_i)^m.
$$

These expressions give the marginal distribution of the multiplicity, its expectation, and the probability of at least one selection. For fixed $m$ the multiplicities sum to $m$ across rows and are dependent. To reconstruct a fitted tree, use the realized $M_{it}$ from the implementation. Substituting $mp_i$ lets absent rows influence splits and replaces a ratio with a random denominator by a different statistic.

First consider single-output scikit-learn 1.7.1 forests with nonnegative weights, positive total root weight, and no monotonic constraints. Let $w_i$ be the observation weight and $c_{tk}$ tree $t$'s weight for class $k$. Set the class factor to 1 in regression. This version separates [bootstrap sampling](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_forest.py#L111-L133) and [fitting each tree](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_forest.py#L168-L201).

- With `bootstrap=True`, $p_i=1/n$. The default `max_samples=None` gives $m=n$. An integer specifies a draw count at most $n$, and a floating-point fraction $f$ gives $m=\max\{1,\operatorname{round}(nf)\}$. The tree receives the original matrix and combined weights $a_{it}=M_{it}w_i c_{t,y_i}$. Zero-weight rows can still consume draws. If the total weight after sampling is zero, weighted leaf proportions are undefined. Investigate the weights and sampling design first.
- With `bootstrap=False`, the tree receives every original row once, so $M_{it}=1$. Randomness can still come from feature or threshold selection. Drawing $n$ times with replacement gives a different sample.

**Exactly $m<n$ distinct records per tree.** Uniform sampling without replacement gives $M_{it}\in\{0,1\}$ and inclusion probability $m/n$ for each row. If all selected rows have positive fitting weights, the root has exactly $m$ positive-weight row indices. To approximate the number of distinct rows in a uniform bootstrap sample of size $n$, start with $m=\lfloor0.632n\rfloor$ for sufficiently large $n$. The multiplicity distributions, concentration of weights, and partitions still differ. When entities span several rows, sampling rows without replacement can still repeat an entity.

**Reported implementation check. Separate per-tree row sampling from per-node feature sampling.** In [1.7.1](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_forest.py#L429-L448) and [1.9.0](https://github.com/scikit-learn/scikit-learn/blob/1.9.0/sklearn/ensemble/_forest.py#L411-L428), both regression forests rejected `bootstrap=False, max_samples=4`. The check switched to [`BaggingRegressor`](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.BaggingRegressor.html) with `estimator=DecisionTreeRegressor(max_features=1.0)` and outer settings `bootstrap=False, max_samples=4, max_features=1.0, n_estimators=3, random_state=0, n_jobs=1`. It used the six rows in §3.3 without weights. In both versions the three trees drew $(1,5,0,2)$, $(1,2,4,0)$, and $(4,0,1,2)$, each with four rows at the root. The last two sets coincide. Sampling without replacement restricts draws only within a tree. Both versions rejected fitting with `oob_score=True` added.

The outer `max_features` controls columns assigned to an entire tree. The inner parameter controls the candidates at each node. To let every node draw again from all fields, set the outer value to `1.0` and specify the candidate count on the base tree. If you also need built-in out-of-bag evaluation, unweighted ranger 0.17.0 supports [`replace=FALSE, sample.fraction=0.632, keep.inbag=TRUE`](https://github.com/cran/ranger/blob/0.17.0/src/Tree.cpp#L568-L582), retaining per-tree inclusion information.

**Additional conditions for inference.** [Mentch and Hooker (2016, Theorems 1 and 2)](https://jmlr.org/papers/v17/14-168.html) express ensembles trained on fixed-size subsamples as incomplete U-statistics. Their asymptotic normality results also require independent and identically distributed observations, appropriate moments, nondegeneracy, and limits on subsample growth such as $m/\sqrt n\to0$. A fixed 63.2% sampling fraction violates this condition. For variance estimation using [subsampling without replacement](https://github.com/grf-labs/grf/blob/v2.5.0/core/src/sampling/RandomSampler.cpp#L30-L58) in `grf` 2.5.0, [confidence intervals require `ci.group.size` of at least 2](https://github.com/grf-labs/grf/blob/v2.5.0/r-package/grf/R/regression_forest.R#L45-L47). Preserve the [tree groups](https://github.com/grf-labs/grf/blob/v2.5.0/core/src/forest/ForestTrainer.cpp#L138-L154). Trees in a group share a first-stage subsample, so the conditional independence formula in §8.1 does not apply directly.

### 3.2 Check three counts at each node

Fix one tree and omit $t$. Let $S_A$ be the set of original rows routed to node $A$. Distinguish the number of draws $D_A=\sum_{i\in S_A}M_i$, the number of positive-weight rows $N_A=\sum_{i\in S_A}\mathbf 1\{a_i>0\}$, and total fitting weight $W_A=\sum_{i\in S_A}a_i$. Multiple draws of one original row contribute at most one positive-weight index. Two original records with identical features still have two indices. None of the three counts directly measures independent entities.

| Parameter | Quantity compared in scikit-learn 1.7.1 | Boundary to check |
|---|---|---|
| `min_samples_split` | Parent count $N_A$ | The effective minimum is also at least twice the minimum number of rows per leaf. |
| `min_samples_leaf` | Count $N$ in each child | For either count parameter, a floating-point fraction $f$ first gives $\lceil fn\rceil$ based on the input matrix row count $n$. Sampling does not reset the denominator to $m$ or the positive-weight root count. |
| `min_weight_fraction_leaf` | Each child's $W$ divided by the tree's root weight $W_0$ | The root denominator includes multiplicities and applicable class weights. The parent's weight cannot replace it. |
| `min_impurity_decrease` | Impurity reduction normalized by total root weight | Identical local improvements have more difficulty clearing a fixed threshold in a node with less weight. |

See the [conversion of count and weight minima](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_classes.py#L322-L373), [filter for zero-weight rows](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_splitter.pyx#L161-L185), [child checks](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_splitter.pyx#L421-L451), and [depth-first stopping conditions](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_tree.pyx#L229-L254). If $m<2\lceil fn\rceil$, no difference in responses can produce two children meeting the fractional leaf minimum. Even when $m$ suffices, repeated draws may keep $N_0$ below the required count. Recheck the feasible leaf count when reducing the sampling fraction.

Let $I$ denote impurity for parent $A$ and children $L,R$. A surrogate omitting common terms can rank candidate splits. The final threshold comparison uses the [weighted decrease](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_criterion.pyx#L159-L211)

$$
\Delta=\frac{W_A I_A-W_L I_L-W_R I_R}{W_0}.
$$

For the [squared-error criterion](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_criterion.pyx#L1068-L1088), $\mu_A=\sum_{i\in S_A}a_i y_i/W_A$ and $I_A=\sum_{i\in S_A}a_i(y_i-\mu_A)^2/W_A$. Expanding gives

$$
\Delta=\frac{W_LW_R}{W_0 W_A}(\mu_L-\mu_R)^2.
$$

Changing one observation's weight affects both the difference between child means and the relative weights of the two children. If splitting stops at $A$, the returned [node mean](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_criterion.pyx#L1024-L1034) still uses the same $a_i$. With fixed draws, multiplying all $a_i$ by a common positive constant leaves the means, impurity decrease, and weight fractions unchanged. Rescaling the response alone by $b$ multiplies the decrease by $b^2$. Convert any nonzero decrease threshold accordingly.

### 3.3 Reconstruct splits and leaf values from original row indices

**Reported implementation check. Two uses of the same sampling record.** Take one column $x=(0,0,1,1,1,1)$, responses $y=(1,5,9,9,9,9)$, and weights $w=(1,3,1,1,1,1)$. The check fitted `RandomForestRegressor` and `ExtraTreesRegressor` with `n_estimators=1, bootstrap=True, max_samples=None, max_features=1.0, max_depth=1, criterion="squared_error", random_state=51, n_jobs=1` and all remaining defaults. After saving and reloading in the same environment, both had zero-based indices $(3,0,4,1,0,2)$ in `estimators_samples_[0]`. The property [reconstructs indices from each tree's seed](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_forest.py#L685-L712). Preserve the version and original row order for verification.

The multiplicities were $(2,1,1,1,1,0)$, giving combined weights $a=(2,3,1,1,1,0)$. The respective root thresholds were $0.5$ and approximately $0.730472$, with identical training partitions. Compute draws $D$ per node from the indices. Check the other quantities against `n_node_samples`, `weighted_n_node_samples`, `value[:,0,0]`, and `impurity` on `estimators_[0].tree_`.

| Node | Draws $D$ | Positive-weight rows $N$ | Total weight $W$ | Mean | Impurity |
|---|---:|---:|---:|---:|---:|
| Root | 6 | 5 | 8 | 5.5 | 9.75 |
| Left | 3 | 2 | 5 | 3.4 | 3.84 |
| Right | 3 | 3 | 3 | 9 | 0 |

The root decrease is $9.75-(5/8)\times3.84=7.35$. The two left-leaf responses contribute $2\times1$ and $3\times5$, giving mean $17/5=3.4$. If weights determined draw probabilities alone, **holding these multiplicities fixed** would give a left-leaf mean of $(2\times1+1\times5)/3=7/3$. Removing `sample_weight` from the 1.7.1 RF left sample indices unchanged and recovered $7/3$. This comparison tests only the leaf calculation. A full comparison must rebuild trees under the respective sampling rules and allow partitions to change.

With draws fixed, changing one threshold at a time gave the following results for both forests. At `min_samples_leaf=2` the split succeeded. At 3 the left leaf lacked enough rows, and $0.34$ also stopped the tree at the root because $\lceil0.34\times6\rceil=3$. At `min_samples_split=6` the root had just five rows. Raising `min_weight_fraction_leaf` from $0.375$ to $0.38$ disqualified the right leaf. A `min_impurity_decrease` of $7.3$ allowed the split and $7.4$ rejected it. All trees that rejected the split returned $5.5$.

**Reported implementation check. Replicating rows versus passing multiplicities.** A separate comparison used `DecisionTreeRegressor(max_depth=1, min_samples_leaf=3, random_state=51)`. The original matrix with combined weights $a$ produced a root alone. Replicating rows according to the sampled indices and assigning each copy its original weight $w_i$ gave three rows per child and predictions $(3.4,9)$. The two procedures yield equal weighted means within a fixed partition, but the row minimum changes which partitions are feasible. Retraining a tree on duplicated rows can fail to reproduce even the forest's root split.

### 3.4 Distinguish global class weights, per-tree class weights, and stratified sampling

For single-output classification in 1.7.1, [`balanced`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_forest.py#L829-L880) uses all training rows to set $c_k=n/(K n_k)$, where $K$ counts classes and $n_k$ counts original rows in class $k$. With `bootstrap=True`, [`balanced_subsample`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/utils/class_weight.py#L200-L229) counts the labels actually drawn for the tree. For classes present, $c_{tk}=m/(K_t m_{tk})$, where $m_{tk}$ includes multiplicities and $K_t$ counts only represented classes. Both procedures count frequencies before [multiplying by observation weights](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_forest.py#L418-L438). With additional observation weights, final fitting weights by class can therefore differ even under per-tree balancing. With bootstrap sampling disabled, both settings count all rows.

**Reported implementation check. Vary class weights at fixed multiplicities.** Keep the inputs and sampling parameters of §3.3, switch to `RandomForestClassifier` with `criterion="gini"`, and use labels $(0,1,0,0,0,1)$. Full-data class counts are $(4,2)$ and the tree drew $(5,1)$. Let $W_{Ak}$ be the total fitting weight of class $k$ in node $A$. The table reconstructs the [leaf proportions](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_criterion.pyx#L552-L568) that also enter [Gini impurity](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_criterion.pyx#L701-L725) $I_A=1-\sum_k(W_{Ak}/W_A)^2$.

| `class_weight` | Class weights $(c_{t0},c_{t1})$ | Left-leaf fitting weight by class | Left-leaf class 1 proportion |
|---|---|---|---:|
| `None` | $(1,1)$ | $(2,3)$ | $3/5$ |
| `"balanced"` | $(3/4,3/2)$ | $(1.5,4.5)$ | $3/4$ |
| `"balanced_subsample"` | $(3/5,3)$ | $(1.2,9)$ | $15/17$ |

Now let only the last row have a positive label. The draw omitted that row, so all three settings gave a positive-class output of 0. If the probability of a positive on one draw is $p_+$, the entire tree misses positives with probability $(1-p_+)^m$. To require the minority class in every tree, specify draw counts by class and check coverage of distinct minority-class entities. [Chen, Liaw, and Breiman (2004, §2.2–2.3)](https://statistics.berkeley.edu/tech-reports/666) studied equal draws per class per tree and higher costs for minority-class misclassification. The former changes sample composition and the latter changes fitting decisions. Reweighting observed frequencies cannot supply an absent class. Do not interpret balanced leaf proportions directly as population event rates. Evaluate probability error in the target population.

**When every tree needs specified counts from both classes.** None of the four interfaces in §1.2 has class quotas. Decide whether a quota concerns draws, distinct original rows, or distinct entities before selecting a sampler.

- Ordinary classification in ranger 0.17.0 accepts a [`sample.fraction` vector](https://github.com/cran/ranger/blob/0.17.0/R/ranger.R#L625-L648) in factor-level order. The [draw count for class $k$](https://github.com/cran/ranger/blob/0.17.0/src/TreeClassification.cpp#L1249-L1312) is $\operatorname{round}(n f_k)$, based on the total row count. Without replacement, quotas cannot exceed the available class counts. A stratified fraction vector cannot be combined with `case.weights`. For class sizes 900 and 100, `replace=FALSE, sample.fraction=c(0.1,0.1)` selects 100 rows from each. Every minority row is in the bag, so this class has no out-of-bag predictions. Selecting 80 from each gives per-row exclusion probabilities of $1-80/900$ and $1-80/100$.
- In imbalanced-learn 0.14.2, [`BalancedRandomForestClassifier`](https://github.com/scikit-learn-contrib/imbalanced-learn/blob/0.14.2/imblearn/ensemble/_forest.py#L437-L443) defaults to `sampling_strategy="all", replacement=True, bootstrap=False`. The first stage [sets each quota to the smallest class count](https://github.com/scikit-learn-contrib/imbalanced-learn/blob/0.14.2/imblearn/utils/_validation.py#L189-L203) and [samples with replacement within each class](https://github.com/scikit-learn-contrib/imbalanced-learn/blob/0.14.2/imblearn/under_sampling/_prototype_selection/_random_under_sampler.py#L109-L130). Even minority rows can be duplicated or omitted. Setting `bootstrap=False` disables only the [second sampling step on the balanced array](https://github.com/scikit-learn-contrib/imbalanced-learn/blob/0.14.2/imblearn/ensemble/_forest.py#L59-L83). Restoring that step can unbalance final in-bag class counts again.

When sampling changes relative frequencies solely by binary label and preserves input distributions within classes, the training population's posterior odds equal the target population's odds multiplied by the ratio of class sampling intensities. [Chapter II §5.4](../targets/selection.md#54-when-can-you-recover-binary-probabilities-from-scores-fitted-after-sampling) gives conditions for recovering probabilities after sampling and class weighting. Sampling affects both leaf proportions and partitions in finite forests. §4.3 explains why the order of inverse transformations matters. Check delivered probabilities on independent data preserving the target class proportions. Separately report independent minority entities and out-of-bag coverage.

### 3.5 Check the sampler before migrating between versions

The [1.8.0 forest implementation](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/ensemble/_forest.py#L168-L193) still multiplied observation weights by multiplicities as in §3.1. Change #31529 in the [1.9 release notes](https://scikit-learn.org/1.9/whats_new/v1.9.html) revised sampling for these forests. The relevant code agrees in [1.9.0](https://github.com/scikit-learn/scikit-learn/blob/1.9.0/sklearn/ensemble/_forest.py#L95-L174) and [1.9.1](https://github.com/scikit-learn/scikit-learn/blob/1.9.1/sklearn/ensemble/_forest.py#L95-L174). The upgrade comparison below also includes reported runs in 1.9.0.

Let $v_i$ denote the [combined weight before sampling](https://github.com/scikit-learn/scikit-learn/blob/1.9.0/sklearn/ensemble/_forest.py#L398-L420), incorporating observation weights and applicable global class weights, with 1 for unweighted data. Global [`balanced`](https://github.com/scikit-learn/scikit-learn/blob/1.9.0/sklearn/ensemble/_forest.py#L856-L880) now includes observation weights when computing class frequencies. Under bootstrap sampling, $p_i=v_i/\sum_j v_j$. The tree receives multiplicities $M_{it}$ without a second multiplication by $v_i$. For `balanced_subsample`, per-tree factors based on the drawn frequencies still apply. With bootstrap sampling disabled, the tree receives combined weights directly. Even explicit unit weights can invoke `choice` where omitting weights invokes `randint`. Equal seeds need not select identical indices.

To see whether simple weight rescaling can offset this change, consider a case requiring no tree growth. Two responses $(1,5)$ have weights $(1,3)$, with one draw per tree. When uniform sampling precedes weighting, the sole selected weight cancels in the mean's numerator and denominator, giving an expected tree prediction of $(1+5)/2=3$. Weighted sampling gives $(1+3\times5)/4=4$. The averages differ even as Monte Carlo error vanishes with increasing tree count.

**Reported implementation check. Match multiplicities, then restore each sampler.** Keep the `RandomForestRegressor`, observation weights, and `max_samples=None` from §3.3. The check first searched for a 1.9.0 seed matching all six row multiplicities solely to verify the estimation formula. It then restored the original seed to compare trees actually generated in each version. Each model was saved and reloaded in its own environment.

| Version and `random_state` | Original row indices in draw order | Total fitting weights at root, left, and right | Left-leaf mean |
|---|---|---|---:|
| 1.7.1, 51 | $(3,0,4,1,0,2)$ | $(8,5,3)$ | $3.4$ |
| 1.9.0, 556 | $(0,3,2,4,1,0)$ | $(6,3,3)$ | $7/3$ |
| 1.9.0, 51 | $(3,1,4,1,5,1)$ | $(6,3,3)$ | $5$ |

The middle row matches the first row's multiplicities and gives exactly the left-leaf mean calculated from multiplicities alone. In the last row, all three left-leaf draws select the same response of 5. Even multiplying incorrectly by the original weight again would leave the mean at 5. Only recomputing the left-leaf weight reveals the erroneous increase from 3 to 9. Single-tree checks identify mechanisms. They cannot establish which method predicts more accurately.

Next consider the binary labels in §3.4. Although original class counts are $(4,2)$, both classes have total observation weight 4. Global `balanced` in 1.9.0 therefore assigns equal class weights. With seed 51, all three class weight settings drew the indices in the last row, with two draws of class 0 and four of class 1. Without class weighting or with global balancing, one of three right-leaf draws was positive, giving $1/3$. Per-tree balancing used factors $(3/2,3/4)$, lowering the right-leaf positive proportion to $(3/4)/(2\times3/2+3/4)=1/5$. Per-tree balancing can downweight the minority class in the full training set if it is common in that tree's draw.

Check the [draw count calculation](https://github.com/scikit-learn/scikit-learn/blob/1.9.0/sklearn/ensemble/_bootstrap.py#L44-L69) as well. In 1.9.0, `max_samples=None` still gives $n$, an integer specifies a count directly, and a floating-point fraction $f$ gives $\max\{1,\lfloor f\sum_i v_i\rfloor\}$. With replacement, integers may exceed $n$ and floating-point proportions may exceed 1. Integer 1 and floating-point 1.0 are distinct instructions. The check set `max_samples=0.5, random_state=51` and multiplied all §3.3 weights by 9. Version 1.7.1 made three draws and returned a left-leaf mean of 1 in both cases. In 1.9.0, draws rose from 4 to 36. Multiplicities of the two left-leaf rows changed from $(0,2)$ to $(3,11)$ and the mean changed from 5 to $(3+55)/14=29/7$. Per-draw probabilities were unchanged, yet tree coverage, leaf support, and availability of out-of-bag predictions can all change.

If weights express only relative importance, specify an explicit draw count. For frequency weights representing replicable records, state which unit each draw represents and verify that positive-weight row counts can support the intended splits. During migration, record sample indices, multiplicities, node weight totals, and leaf values separately. After checking each quantity, use multiple seeds to compare inclusion rates by class, leaf support, and independent validation loss.
