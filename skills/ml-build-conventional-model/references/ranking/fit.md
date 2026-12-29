# Configure a ranker and assess the delivered list

Chapter IX · [§1–2](objective.md) · [§3](observation.md) · **§4–5** · [§6–7](../outputs/supervision.md) · [§8](../outputs/sharing.md) · [§9–10](../outputs/dependence.md) · [§11–12](../outputs/constraints.md)

Match groups and weights in §4.1. Start at §4.4 for a top-rank objective, §4.5 for LightGBM or §4.7 for explicit preferences. Check §4.2 for XGBoost pair generation. Reserve the six-row comparison for a discrepancy in pairs, updates or reloads. Use §5 for candidate supply.

[4. Reconstruct one ranker update from query groups](#4-reconstruct-one-ranker-update-from-query-groups) · [5. Compare candidate ceilings and realized reranking gains on the same queries](#5-compare-candidate-ceilings-and-realized-reranking-gains-on-the-same-queries)

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0. LightGBM 4.6.0, CatBoost 1.2.8 and XGBoost 3.4.0 comparisons concern particular source operations.

Central processing unit (CPU). Normalized discounted cumulative gain (NDCG). Discounted cumulative gain (DCG). Universal Binary JavaScript Object Notation (UBJSON).

## 4. Reconstruct one ranker update from query groups

After choosing tree-based ranking, take one short and one long query. Retain initial scores and reconstruct grouping, pairs, row derivatives, leaf values, and validation scores once. **Training depends on which comparisons drive an update. Evaluation depends on which queries enter the denominator and at what weight.** Even the same weight vector can have different meanings for one query in these two calculations.

### 4.1 Which object carries the group and the weight?

Arrange each query's candidates in one contiguous block. Keep original row numbers and candidate identifiers. Apply the same permutation to features, labels, candidate weights, initial scores, and positions. Put query weights in block order. After removal, deduplication, or partitioning, rebuild group sizes, boundaries, and all pairs that refer to row numbers. For display feedback, also retain display order within groups. Sorting by relevance before learning position bias destroys that information.

| Fitting interface | Declare two queries of lengths 2 and 4 | Weights and validation |
|---|---|---|
| [XGBoost 3.2.0 `XGBRanker.fit`](https://github.com/dmlc/xgboost/blob/v3.2.0/python-package/xgboost/sklearn.py#L2219-L2267) | `qid=[11,11,30,30,30,30]` or `group=[2,4]`. `qid` supplies one query identifier per row in nondecreasing order. `group` gives the lengths of the contiguous blocks. | `sample_weight=[1,3]` gives one weight per group. Supply `eval_qid` or `eval_group` and `sample_weight_eval_set` separately for each validation set. Align `base_margin_eval_set` for external initial scores |
| [LightGBM 4.6.0 `LGBMRanker.fit`](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/python-package/lightgbm/sklearn.py#L1737-L1776) | `group=[2,4]`. Six group identifiers would be read as six lengths | `sample_weight` applies per row. Pass `[1,1,3,3,3,3]` to multiply derivatives within each group by a common factor. Supply `eval_group`, `eval_sample_weight`, and if needed `eval_init_score` for validation |
| [CatBoost 1.2.8 `CatBoostRanker.fit`](https://github.com/catboost/catboost/blob/v1.2.8/catboost/python-package/catboost/core.py#L6172-L6178) | Prefer separate training and validation [`Pool` objects](https://catboost.ai/docs/en/concepts/python-reference_pool). Give `group_id` by row with contiguous groups. Explicit `pairs` use zero-based winner and loser row numbers within the current input, both in the same group | Repeat `group_weight=[1.,1.,3.,3.,3.,3.]` across rows, mutually exclusive with object weights. Supply `pairs_weight` by pair. Labeled training matrices also accept arguments directly as described below |

**Two CatBoost training interfaces.** For an in-memory matrix with labels, the 1.2.8 [`fit` argument forwarding](https://github.com/catboost/catboost/blob/v1.2.8/catboost/python-package/catboost/core.py#L6278-L6287) and [training pool construction](https://github.com/catboost/catboost/blob/v1.2.8/catboost/python-package/catboost/core.py#L1495-L1515) accept `group_id`, `group_weight`, `pairs`, and `pairs_weight` directly. Pass grouping arguments by keyword because the [online manual](https://catboost.ai/docs/en/concepts/python-reference_catboostranker_fit) places `group_id` differently from this version's signature. Object weights are `sample_weight` in `fit` and `weight` in `Pool`. They [cannot coexist](https://github.com/catboost/catboost/blob/v1.2.8/catboost/python-package/catboost/_catboost.pyx#L4330-L4335) with `group_weight`. Use floating-point group weights, one per row and constant within a group. Pair endpoints must be distinct and in the same group, with nonnegative pair weights. See [group weight and pair checks](https://github.com/catboost/catboost/blob/v1.2.8/catboost/libs/data/target.cpp#L127-L178).

With preferences alone, a matrix and `y=None` fail before training pool construction. Put comparisons and groups in `Pool(X, group_id=gid, pairs=pairs, pairs_weight=pw)` and pass the pool to a pairwise objective that accepts missing item labels. With a pool, omit labels, grouping, and weights from `fit`. Do not rely on extra `pairs` to override those in the pool. For grouped validation data or explicit validation pairs, use `ranker.fit(train_pool, eval_set=valid_pool)`. The [`(X_valid, y_valid)` branch](https://github.com/catboost/catboost/blob/v1.2.8/catboost/python-package/catboost/core.py#L2328-L2359) inherits only categorical, text, and embedding feature indices from the training pool. Rebuild validation pools and within-group comparisons in each fold using current row numbers.

**Reported check of Python excerpts.** With Python 3.12.9 and NumPy 2.3.2 on macOS arm64, a stand-in recorded arguments passed to `Pool` construction while excerpts from this version handled argument forwarding, training pool selection, [group weight shape checks](https://github.com/catboost/catboost/blob/v1.2.8/catboost/python-package/catboost/core.py#L1033-L1040), and validation dispatch. The floating-point weights in the table passed. An integer list failed because of its first element's type. With a training pool already supplied, an additional `group_id` raised an error, while adding only `pairs` left the original pool's pairs intact. These checks did not call native data construction or tree building.

Each block must contain exactly one original query key and each key must map to its intended block. Checking only that lengths sum to the row count misses a boundary displaced by one row. Excluded comparisons must remain excluded in each fold even when global sort indices or old row numbers exist. A candidate may recur in several requests. Entity and time restrictions still determine whether two occurrences can fall on opposite sides of a validation split. If no candidates remain for a training query, avoid padding it with a fictitious zero label. Keep a separate request table for final scoring under §1.

**Reported fit check.** On the six rows in §4.3, `XGBRanker.fit` rejected descending `qid` and six weights for two groups. Incorrectly declaring two groups of three instead of two and four allowed training to finish. Leaf scores changed from $(0.368626,-0.417299)$ to $(0.064853,-0.114874)$. Yet evaluation on the same six rows with correct group boundaries still gave 1 for NDCG@1 and 0.709860 for NDCG@2. Check original keys and pair endpoints directly. A metric regression test alone can miss this error.

### 4.2 Which pairs does XGBoost actually use?

The following calculations assume XGBoost 3.2.0 on a single CPU host, `rank:ndcg`, position correction off, nonnegative integer grades, and exponential gains. The [maximum grade is 31](https://github.com/dmlc/xgboost/blob/v3.2.0/src/common/ranking_utils.h#L356-L376) under this gain. Setting `ndcg_exp_gain=False` uses grades directly as gains. Check both training and evaluation. Distinguish the delivery cutoff $K$ from the training parameter $m=$ `lambdarank_num_pair_per_sample`.

**`topk`.** Sort by decreasing current score. Compare each of the first $m$ positions with every later position, skipping equal grades. For query length $n$, set $b=\min(m,n)$. The scan visits $bn-b(b+1)/2$ pairs before filtering. If grade $c$ occurs $n_c$ times overall and $b_c$ times in the first $b$ positions, the count of pairs with unequal grades is

$$
N_q=bn-\frac{b(b+1)}2
-\sum_c\left[\binom{n_c}{2}-\binom{n_c-b_c}{2}\right].
$$

The count before filtering determines scanning cost. A query with identical labels may incur many visits and contribute no informative comparisons.

**`mean`.** For each candidate, draw an opponent uniformly from candidates of other grades within the query. Repeat $m$ times. Any group with at least two grades generates $mn$ comparisons, possibly repeating unordered pairs. For two specified items of grades $c,d$ with $c\ne d$, draws in both directions give expected count $m[(n-n_c)^{-1}+(n-n_d)^{-1}]$. A sample need not cover every unequal-grade pair, and expected counts generally vary by pair.

See the [pair construction](https://github.com/dmlc/xgboost/blob/v3.2.0/src/objective/lambdarank_obj.h#L222-L283) and [defaults](https://github.com/dmlc/xgboost/blob/v3.2.0/src/common/ranking_utils.h#L65-L67). Without an explicit $m$, `topk` uses 32 and `mean` uses 1. The CPU sampling path derives its random seed from the iteration, group count, and group index. Repartitioning or reordering groups can change pairs even with a fixed model `seed`. Both strategies first [sort within groups](https://github.com/dmlc/xgboost/blob/v3.2.0/src/common/ranking_utils.cc#L47-L64) using a [stable `ArgSort`](https://github.com/dmlc/xgboost/blob/v3.2.0/src/common/algorithm.h#L80-L86). In particular, with constant initial scores, input order determines which candidates start at the top.

**Training weights for swaps.** Let $i$ have a higher grade than $j$ and let $r_i,r_j$ be their current ranks, starting at 1. Write $G(y)=2^y-1$ and $D(r)=1/\log_2(1+r)$. Let $I_q$ be ideal DCG in descending grade order, truncated at $m$ for `topk` and using the whole group for `mean`. For an informative pair, first compute

$$
\omega_{ij}=\frac{[G(y_{qi})-G(y_{qj})]\,\lvert D(r_i)-D(r_j)\rvert}{I_q}.
$$

A common error is to equate $\omega_{ij}$ with the actual change in a truncated evaluation metric. The [training cache](https://github.com/dmlc/xgboost/blob/v3.2.0/src/common/ranking_utils.cc#L75-L109) uses the cutoff only for the ideal value here. The [swap formula](https://github.com/dmlc/xgboost/blob/v3.2.0/src/objective/lambdarank_obj.h#L40-L58) reads nonzero discounts at both positions. Setting the training discount to zero for $r_i>m$ gives the wrong result. Even when $m=K$, a swap across the cutoff differs from the actual change in the metric at $K$.

**From swap weight to derivatives.** Set $z=s_{qi}-s_{qj}$ and $p=1/(1+\exp(-z))$. The default enables `lambdarank_score_normalization`. When enabled and the group maximum and minimum scores differ, set $\omega'_{ij}=\omega_{ij}/(0.01+\lvert z\rvert)$. Otherwise use $\omega'_{ij}=\omega_{ij}$. Add $g_{ij}$ to the higher-grade item, $-g_{ij}$ to the lower, and the same working curvature $h_{ij}$ to both, where

$$
g_{ij}=(p-1)\omega'_{ij},\qquad h_{ij}=2\max\{p(1-p),10^{-16}\}\omega'_{ij}.
$$

The factor 2 enters the child support threshold and leaf denominator directly. With swap weight fixed, the pairwise logistic loss has a second-order form containing $(u_i-u_j)^2$ for proposed score increments $u_i,u_j$. Replacing it by its upper bound $2(u_i^2+u_j^2)$ gives exactly this row curvature scale. The interpretation concerns a local approximation with fixed weights. It neither differentiates rank-dependent weights nor establishes working curvature as a second derivative of the discrete metric. See the [pair calculation](https://github.com/dmlc/xgboost/blob/v3.2.0/src/objective/lambdarank_obj.h#L98-L133).

**Within-query normalization and between-group weighting.** For $Q$ groups, take $a_q\ge0$ with $\sum_q a_q>0$. Let $\Gamma_q=\sum_{(i,j)}(-2g_{ij})$, counting actual comparisons with multiplicity. With the default `lambdarank_normalization=True`, `topk` sets $c_q=\log_2(1+\Gamma_q)/\Gamma_q$ for $\Gamma_q>0$ and $c_q=1$ for $\Gamma_q=0$, leaving the accumulated result unchanged in the latter case. The `mean` strategy uses $c_q=1/m$. Disabling normalization sets both to 1. Multiply the accumulated first derivatives and curvatures on each row by

$$
c_q\,a_q\,\frac{Q}{\sum_{q'}a_{q'}}.
$$

Compute $\Gamma_q$ before positive and negative terms cancel across rows. The absolute value of the group's signed gradient sum cannot replace it. The $1/m$ in `mean` removes repetition per candidate while retaining dependence on group length. Scaling every group weight by the same positive factor leaves the product of the last two factors unchanged. This result concerns [group weight normalization](https://github.com/dmlc/xgboost/blob/v3.2.0/src/common/ranking_utils.cc#L37-L44) and the [ranking derivative path](https://github.com/dmlc/xgboost/blob/v3.2.0/src/objective/lambdarank_obj.cc#L185-L249). Rules for scaling leaf regularization by total sample weight under other objectives do not transfer automatically.

For [`rank:pairwise`](https://github.com/dmlc/xgboost/blob/v3.2.0/src/objective/lambdarank_obj.cc#L602-L628), the initial $\omega_{ij}$ becomes 1. Pair construction, score-gap adjustment, and within-query normalization can still apply. For a comparison with logistic loss over all unequal-grade pairs without these two normalizations, cover each group with `topk`, turn both switches off separately, and verify query weights and working curvature.

Use [§4.4](#44-which-parameter-should-change-first-when-training-diverges-from-expectations) to configure a first fit. The unit learning rate and zero minimum child weight in §4.3 isolate a single update.

### 4.3 Check comparisons, splitting, and reloading on six rows

Use two groups, one binary feature $x$, and initial scores of 0. Preserve table order for ties. The only positive in the first query is at position 1. The second query has positives at positions 2 and 4. Set $m=1$ for `topk` and retain both default normalizations from §4.2.

| Query | $x$ | Labels | $a_q$ | All unequal-grade pairs | Pairs visited | Comparisons used, by within-group winner and loser positions |
|---|---|---|---:|---:|---:|---|
| A | $(0,0)$ | $(1,0)$ | 1 | 1 | 1 | $(1,2)$ |
| B | $(1,0,0,0)$ | $(0,1,0,1)$ | 3 | 4 | 3 | $(2,1),(4,1)$ |

Both ideal denominators are 1. Write the two swap weights as $d_2=1-D(2)=0.36907025$ and $d_4=1-D(4)=0.56932344$. In B, swapping either positive into first place raises evaluation NDCG@1 by 1. Training gives the swaps different weights $d_2,d_4$. Equal scores throughout each group disable score-gap normalization, $p=1/2$, and working curvature at either endpoint of each pair equals the magnitude of its gradient.

Query A has $\Gamma_A=d_2$ and B has $\Gamma_B=d_2+d_4$. Their $c_q$ values are 1.227941 and 1.017549. Normalized group weights are $1/2$ and $3/2$. Define

$$
u=\tfrac14\log_2(1+d_2)=0.11329912,\qquad
v=\tfrac34\log_2(1+d_2+d_4)=0.71614621.
$$

The two gradients for A are $(-u,u)$. The first row in B loses both comparisons, giving gradient $v$. Rows two and four give $-vd_2/(d_2+d_4)$ and $-vd_4/(d_2+d_4)$, respectively. Row three enters no informative comparison. The row gradients are

$$
g\simeq(-0.113299,\ 0.113299,\ 0.716146,\ -0.281660,\ 0,\ -0.434486).
$$

In this example each participating candidate only wins or only loses, so $h_i=\lvert g_i\rvert$ row by row. This equality generally fails when an item both wins and loses across pairs.

For the only available `hist` split $x<1$, the left leaf has gradient and curvature sums $(-v,2u+v)$ and the right leaf $(v,v)$. With squared leaf penalty coefficient 1, learning rate 1, and no absolute penalty, the leaf values are

$$
w_L=\frac{v}{1+2u+v}=0.368626,\qquad
w_R=-\frac{v}{1+v}=-0.417299.
$$

The parent gradient sum is 0. On XGBoost's exported gain scale, the split gain is $v^2/(1+2u+v)+v^2/(1+v)=0.562837$. The feature cannot improve order within A at all, yet A's curvature enters the left leaf denominator and shrinks the update. This is one way a shared tree transmits an effect from one group to another.

**Reported fit check.** The native XGBoost 3.2.0 check used one depth-one histogram tree. It grouped two and four rows with query weights 1 and 3. Use `rank:ndcg` with `reg_lambda=1`, `reg_alpha=0`, `gamma=0`, `min_child_weight=0`, `base_score=0` and `eta=1`. Use `topk` with `lambdarank_num_pair_per_sample=1`. Enable both normalizations and exponential gain. Disable position correction. Compare `ndcg@1`, `ndcg@1-` and `ndcg@2` before saving, after reloading and after restoring the metric list. These settings isolate the update. Use §4.4 for a first fit and evaluate on separate queries.

The exported left and right curvature sums were 0.94274437 and 0.71614617, with leaf values 0.36862603 and $-0.41729906$ and gain 0.56283724. Scores matched row by row after reloading the Universal Binary JavaScript Object Notation (UBJSON, file extension `.ubj`) model. B's updated order was $(2,3,4,1)$, with the first three tied. Under the specified tie rule, NDCG@2 was 1 for A and $1/(1+D(2))$ for B. Group weights $(1,3)$ gave 0.709860 overall. On identical inputs and equivalent settings, `XGBRanker` with `n_estimators=1` and `learning_rate=1` gave matching row predictions.

**Why did reloading leave only one printed metric?** The three calls reported three metrics, one metric, then three metrics. After saving the UBJSON model alone, the new `Booster` did not inherit the explicit metric list. The [ranking objective builds its default metric from the training cutoff](https://github.com/dmlc/xgboost/blob/v3.2.0/src/objective/lambdarank_obj.cc#L285-L293), so only `ndcg@1` appeared. Restoring the evaluation list explicitly recovered all three original values. Matching row predictions verifies the scoring function alone. Check early stopping criteria, metric order, and handling of groups without positives separately.

### 4.4 Which parameter should change first when training diverges from expectations?

**First fit for a top-$K$ metric.** For fully judged lists with graded relevance, keep queries intact and assign query weights as in §4.1. If the task uses the same gain and discount, start with XGBoost `rank:ndcg`, `topk` and $m=K$ as a reference. Monitor the agreed metric at $K$ on held-out queries. Keep the evaluation cutoff, candidate sets and tie rules fixed when changing the training comparisons (§4.6).

**Choose which pairs to generate.** Inspect list lengths, grade counts, distinct endpoints and informative pairs by query (§4.2). A list with one grade supplies no preference. If $K$ covers a list, a larger cutoff adds no pairs there. On longer lists, check which ranks contribute absolute gradient mass. If few candidates just below the cutoff contribute, try a slightly larger $m$. When useful distinctions extend across the list or the scan costs too much, compare `mean` with one draw per item, then increase draws if distinct informative pairs remain scarce. Recheck the normalization and contribution of each query after a change. The [XGBoost ranking guide](https://xgboost.readthedocs.io/en/release_3.2.0/tutorials/learning_to_rank.html#constructing-pairs) discusses both strategies. Use the held-out metric and measured cost to choose between them.

**Set tree complexity and the training budget.** Keep the ranking objective and group interface. For XGBoost, use [Chapter V §6.1](../boosting/xgboost.md#61-identify-limits-on-growth-from-a-histogram-baseline) for the initial histogram, growth, sampling, penalty and learning rate settings. For LightGBM or CatBoost, combine §§4.5–4.7 with [Chapter V §7.1](../boosting/lightgbm.md#71-decide-which-leaves-warrant-further-splitting) or [§§8.1–8.3](../boosting/catboost.md#81-decide-how-much-category-processing-is-worthwhile) where the ranking mode supports those settings. Use [Chapter V §9.1](../boosting/delivery.md#91-choose-the-learning-rate-round-limit-and-stopping-criterion-together) to set the round limit and stopping rule.

**Check support before increasing depth.** For XGBoost, inspect gradient and curvature sums in proposed children and the number of independent queries contributing to each. If useful splits repeatedly fail the curvature threshold despite broad query support, compare a lower threshold at fixed depth. If a few pairs dominate unstable leaves, examine query weights and compare stronger regularization. If training stalls, disable score-gap and within-query normalization separately. Verify one update before reselecting the learning rate and round count.

#### Diagnose a change in a fitted leaf

**Checks on the six-row fit.** Each row starts afresh from §4.3. Leaf values are increments from the tree itself. If using `base_margin`, add the corresponding margin to each row when reconstructing predictions.

| Single change | Left leaf | Right leaf | Mechanism to check first |
|---|---:|---:|---|
| Query weights $(10,30)$ | 0.368626 | $-0.417299$ | Weight ratios remain fixed. Floating-point arithmetic can still change the last digits of curvature sums |
| Disable `lambdarank_normalization` | 0.372708 | $-0.413075$ | Within-query scaling stops. Between-group weight normalization remains |
| Expand the training cutoff from $m=1$ to $m=2$ | 0.260340 | $-0.323754$ | B adds comparison $(2,3)$ and its ideal denominator becomes $1+D(2)$ |
| Append $x=0,y=0$ to B | 0.368626 | $-0.417299$ | Unequal-grade pairs rise from 4 to 6. The scan visits 4 and uses the same 2 as before |
| Insert that negative at position 2 in B | 0.397587 | $-0.447375$ | Still 2 pairs, with different discounts as positives move to positions 3 and 5 |
| Swap the first two rows of B, including features and labels | 0.125352 | $-0.223236$ | Same candidates, different tie order in the first round and different comparison endpoints |
| Restore only `min_child_weight` to 1 | No split | No split | Both child curvature sums fall below 1. The root leaf is about $-1.1\times10^{-8}$ |

After the update, the negative inserted at position 2 ties both positives and precedes them, reducing overall NDCG@1 from 1 to 0.25. This comparison changes both training and evaluation sets. To isolate the benefit of additional training negatives, evaluate both fits on identical, unchanged queries and candidates. To measure the net effect of changing candidate supply, hold the fitted ranker fixed, compare both supplies, and determine how much loss reranking can recover.

**Recheck counts under sampling.** Keep $m=1$ and switch to `mean`. A has two comparisons, both $(1,2)$. B has four. An independent replay of within-group label sorting, seed construction, and integer sampling with the local C++ standard library, following the released source, gave B's pairs as $(2,1),(4,3),(2,1),(2,3)$. Only three are distinct. B's first row loses twice, within-group normalization is 1, and the ideal denominator uses the entire group. Its curvature is therefore

$$
\frac32\cdot 2\cdot\frac12\cdot\frac{1-D(2)}{1+D(2)}
=0.339442.
$$

The full library reported right-leaf `cover` of 0.33944157 and leaf value $-0.253420$, consistent with the calculation. The pair sequence comes from replaying random draws independently. The check did not record each pair inside the library. Verify the sampler when changing standard libraries before comparing exact endpoints. Four draws alone cannot establish coverage of B's four unequal-grade pairs.

**Why can nearly identical starting scores double the update?** Change only B's starting scores from zero to $(0,0,-10^{-5},-10^{-5})$. Ranks and pairs remain unchanged. The group now has distinct scores, so even the tied pair $(2,1)$ has its swap weight divided by 0.01. Pair $(4,1)$ uses 0.01001. The measured right-leaf curvature sum rose from 0.716146 to 4.924900 and leaf values became $(0.800604,-0.831223)$. With the same starting scores, disabling only `lambdarank_score_normalization` restored values near $(0.368627,-0.417300)$. When an existing ranker supplies initial scores, measure units, rounding, and tie frequency. Identical order alone misses this effect on derivatives.

**When to try position correction.** Section 4.3 uses direct grades with no display or click process, so correction is off. In XGBoost 3.2.0, [`lambdarank_unbiased=True`](https://github.com/dmlc/xgboost/blob/v3.2.0/doc/tutorials/learning_to_rank.rst#L98-L107) enables experimental Unbiased LambdaMART. Across boosting rounds it alternately adjusts ranking derivatives and position factors, updating position statistics from pair losses. With binary click labels, preserve the original displayed list and its order. Pairing uses current model ranks. Position factors use **the input row's position within its group**. Closing gaps after filtering changes the meaning of position.

Both position factor vectors [start at 1](https://github.com/dmlc/xgboost/blob/v3.2.0/src/objective/lambdarank_obj.cc#L309-L324). The `topk` strategy [tracks the first $m$ display positions](https://github.com/dmlc/xgboost/blob/v3.2.0/src/common/ranking_utils.h#L224-L232) and `mean` tracks at most 32. Only if both endpoints fall within that range and both factors are at least $10^{-16}$ does the implementation [divide pair gradient and curvature by the product of the clicked and unclicked factors](https://github.com/dmlc/xgboost/blob/v3.2.0/src/objective/lambdarank_obj.h#L127-L146). Other selected pairs still contribute uncorrected terms. With `topk` and $m=1$, no pair qualifies for correction.

**Reported check.** Starting from §4.3, enable correction and use three equally weighted queries, each with one feature $(0,1)$ and clicks $(1,0),(1,0),(0,1)$ respectively. Set $m=2$. All three pairs have the same first-round cost. The second-to-first position [cumulative cost ratios](https://github.com/dmlc/xgboost/blob/v3.2.0/src/objective/lambdarank_obj.cc#L55-L85) are $1/2$ for the clicked endpoint and 2 for the unclicked endpoint. The [update exponent](https://github.com/dmlc/xgboost/blob/v3.2.0/src/common/ranking_utils.h#L95-L97) is $1/(1+p)$ with $p=$ `lambdarank_bias_norm`. The [manual](https://github.com/dmlc/xgboost/blob/v3.2.0/doc/parameter.rst#L577-L583) gives 2 as the default. The [source](https://github.com/dmlc/xgboost/blob/v3.2.0/src/common/ranking_utils.h#L148-L151) and reported `save_config()` output give 1. After one round the second entries of `ti+` and `tj-` were 0.707107 and 1.414214. Setting the third group's weight to 0 left both unchanged because the CPU path [accumulates position statistics before multiplying tree derivatives by group weights](https://github.com/dmlc/xgboost/blob/v3.2.0/src/objective/lambdarank_obj.cc#L205-L249). Remove the entire group and rebuild boundaries to exclude it from position statistics.

Avoid interpreting these factors as examination probabilities. [Hu et al. (2019, Algorithm 1)](https://doi.org/10.1145/3308558.3313447) rely on restrictive assumptions. [Oosterhuis (2022, Theorem 7.2)](https://doi.org/10.1145/3539813.3545137) shows that when relevance probabilities differ at one position, assuming fixed probability ratios of clicks to relevance and nonclicks to irrelevance already implies that click and relevance probabilities coincide. Check overlap across positions and the examination mechanism in §3.3. Compare correction on and off with identical training groups, pairing settings, and budgets. Track informative click pairs at each position, factor trajectories, and ranking metrics on independent judgments by round. Retain the uncorrected comparison if factors vary sharply across periods or seeds or gains appear only in the original click logs. The switch cannot supply observations for items the old policy never displayed.

### 4.5 Recalculate three quantities when moving to LightGBM

The LightGBM and CatBoost checks here and in §4.7 used Apple Clang 17.0.0 and C++20 to compile calculations from the cited release tags for single-threaded execution. A test harness supplied arrays, group boundaries, types, and serial loops. Neither library's full fit interface ran. LightGBM labels and row derivatives used single precision, while scores and discounts used double precision. These checks reconstruct the objective and metric calculations. Verify tree growth and final model persistence with the deployed version.

**First, check the cutoff and gain table.** LightGBM 4.6.0 `lambdarank` uses `lambdarank_truncation_level`, default 30. The [parameter guide](https://lightgbm.readthedocs.io/en/v4.6.0/Parameters.html#lambdarank_truncation_level) suggests starting slightly beyond the evaluation cutoff, for example $K+3$. Compare that starting point with $K$. Changing only `eval_at` changes validation metrics without changing training pairs. The default [gain table](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/metric/dcg_calculator.cpp#L33-L52) covers grades 0 through 30, a different maximum from XGBoost's default exponential gain. For a custom `label_gain`, check every integer mapping and ensure gain is nondecreasing in grade. The ideal denominator [accumulates in descending label order](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/metric/dcg_calculator.cpp#L54-L75), which need not produce the true optimum for a nonmonotone gain table.

There is also a capacity limit. This version sets [`kMaxPosition` to 10,000](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/metric/dcg_calculator.cpp#L15-L17). Initialization of `lambdarank` calls [group size and label checks](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/metric/dcg_calculator.cpp#L134-L163) that reject oversized groups. Lowering the training cutoff leaves input length unchanged. If candidate reduction is essential, remeasure coverage and the reranking ceiling. Simple chunking removes cross-chunk comparisons, changes the ideal denominator, and turns one request into several.

**Second, check curvature.** The [LightGBM pair loop](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/objective/rank_objective.hpp#L191-L266) also uses stable sorting and retains nonzero discounts at both endpoints. The single switch `lambdarank_norm` controls score-gap adjustment and group scaling together. Write the `sigmoid` parameter as $\sigma>0$ and the logistic weight in the misordered direction as $p_-=(1+\exp(\sigma z))^{-1}$. The implementation [approximates this by table lookup](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/objective/rank_objective.hpp#L268-L294). With matching normalization conditions, before group scaling and row weights, the higher-grade endpoint has $g=-\sigma p_-\omega'$ and $h=\sigma^2p_-(1-p_-)\omega'$. At $\sigma=1$, this curvature lacks the factor 2 in XGBoost's pair formula. Even when row gradients agree, copying leaf regularization and minimum curvature thresholds directly between libraries changes updates.

**Third, locate weight application.** [Row weighting](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/objective/rank_objective.hpp#L59-L83) follows derivative calculation for the entire group. If a pair starts with gradients $(-c,c)$ and endpoint weights $w_i,w_j$, the weighted gradients sum to $c(w_j-w_i)$. Any differentiable loss depending only on the score difference has derivatives summing to zero across its two scores. Unequal endpoint weights therefore generally fail to implement a common pair weight. Setting one row's weight to zero also leaves that row in other candidates' comparisons.

**Reported source excerpt check.** Use the original order from §4.3, cutoff 1, `sigmoid=1`, `lambdarank_norm=true`, no position bias term, and six row weights $(1,1,3,3,3,3)$. The first row of B gave $(g,h)=(1.43229234,0.71614617)$. The gradient is about twice XGBoost's. Equal curvature reflects two offsetting effects. LightGBM omits XGBoost's between-group factor $2/(1+3)=1/2$ but uses half its curvature per pair. Changing row weights to $(0.5,0.5,1.5,1.5,1.5,1.5)$ should approximately align gradients and expose the curvature difference again.

Changing only A's weights to $(3,1)$ returned gradients $(-0.679795,0.226598)$. In the [NDCG group weight calculation](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/io/metadata.cpp#L742-L756), these rows instead give a single mean of 2. With zero initial scores, A hits first place and B misses. NDCG@1 changes from $1/(1+3)=0.25$ to $2/(2+3)=0.4$. Reconstruct the two meanings of the same row weights in training and validation separately.

### 4.6 Check ties, queries without positives, and weighted NDCG independently

Distinguish three cases. Identical positive labels throughout a query give grade-based NDCG of 1 but no unequal-grade pairs. All-zero labels give a zero ideal denominator, so the metric depends on convention. With no observations, even the all-zero condition remains unverified. Report counts, weights, and treatment separately for each case. For requests already missing candidates before reranking, retain the agreed population denominator in final evaluation.

**Reported check.** Use two queries of length 2 with labels $(1,0)$ and $(0,0)$ and zero scores. Use the objective, initial score and metrics from §4.3 with a `DMatrix` whose feature values are all zero, `group=[2,2]`, and the weights below. Set `num_boost_round=0` and call `Booster.eval`. A ranks correctly by input order. Under the [XGBoost 3.2 metric documentation](https://xgboost.readthedocs.io/en/release_3.2.0/parameter.html#learning-task-parameters), a query without positives receives 1 for `ndcg@1` and 0 for `ndcg@1-`. If both groups entered numerator and denominator with their weights, the first convention would always yield 1 and the second $1/4$ for these ratios.

| $(a_A,a_B)$ | XGBoost 3.2.0 CPU `ndcg@1` | Separate `ndcg@1-` | LightGBM 4.6.0 NDCG@1 scoring excerpt |
|---|---:|---:|---:|
| $(1,3)$ | 0.500 | 0.250 | 0.500 |
| $(10,30)$ | 0.275 | 0.250 | 0.275 |
| $(0.1,0.3)$ | Upper-bound check failed at about 2.75 | 0.250 | About 2.750 |

The LightGBM excerpt repeated group weights by row. Extending B to four all-zero rows gave the same results. For zero ideal gain, the relevant branches in both implementations add 1 directly to the numerator without multiplying by the group weight. The denominator remains the sum of weights. The table's default results therefore follow

$$
\frac{a_A+1}{a_A+a_B}.
$$

XGBoost also [checks whether the result exceeds 1 plus a tolerance](https://github.com/dmlc/xgboost/blob/v3.2.0/src/metric/rank_metric.cc#L267-L280). See the [XGBoost 3.2.0 CPU branch](https://github.com/dmlc/xgboost/blob/v3.2.0/src/metric/rank_metric.cc#L368-L400) and [LightGBM 4.6.0 weighted branch](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/metric/rank_metric.hpp#L114-L143). The [corresponding XGBoost 3.4.0 source](https://github.com/dmlc/xgboost/blob/v3.4.0/src/metric/rank_metric.cc#L372-L404) retains this calculation. A separate compilation of that version's CPU group scoring and weighted aggregation used fixed sort indices, reciprocal ideal values $(1,0)$, and first-position discount 1. With single-precision weights and double-precision accumulation, the three default results were 0.5, 0.275, and about 2.75. All three with the minus suffix were about 0.25. The harness supplied boundaries and order and computed values before and after normalization on one host. It did not exercise the 3.4.0 full-library checks, distributed aggregation, or graphics processing unit (GPU) path.

**Assess the impact.** With the same validation set, group weights, and zero-ideal groups, and no error or clipping, this bias adds the same constant across iterations. Maximizing the metric may still select the same round. Absolute acceptance thresholds, relative improvement, and comparisons after a group composition change are affected. The minus suffix implements zero for queries without positives. For a score of 1 or exclusion from scoring, aggregate independently by query in a validation callback or outside the model, specifying the denominator. Check against hand calculations after multiplying all weights by a positive constant, reordering whole groups, or setting one group's weight to zero. In the order check, hold the model and row scores fixed and move only entire groups in the evaluation table.

For queries with positives and tied scores, replay the service's secondary sort key and the library's tie rule separately. If the service breaks ties by ingestion time, price, or identifier, stable input order replicates it only when the two agree. Sorting validation records by grade first would wrongly credit the model for first-place hits caused by preserving that order.

### 4.7 Choose an interface for observed preferences or listwise loss

**Preferences observed for only some pairs.** Preserve the observed directed edges. When automatic pairing is enabled, assigning different grades to two candidates that have never been compared with each other creates an unsupported preference. CatBoost 1.2.8 accepts explicit pairs for `PairLogit`. For B's two pairs alone in the six rows of §4.3, pass `pairs=[[3,2],[5,2]]` using row numbers in the entire table. One-based within-group positions would be wrong. To split a total weight of 3 equally, assign 1.5 to each. Assigning 3 to each gives the query total comparison weight 6.

For [CPU derivatives of `PairLogit`](https://github.com/catboost/catboost/blob/v1.2.8/catboost/private/libs/algo_helpers/error_functions.h#L806-L843), let $i$ win, $j$ lose, and the pair weight be $b_{ij}$. The winner receives negative gradient $b_{ij}/(1+\exp(s_i-s_j))$ and the loser its opposite. This follows CatBoost's sign convention, the reverse of the loss gradients in §4.2. With B's comparisons, weight 3 per pair, and four zero scores, passing four ones as exponentiated scores to the derivative excerpt gave negative gradients $(-3,1.5,0,1.5)$. This first-order calculation reads edge weights without reading endpoint object weights again.

In this version's [grouped data preparation](https://github.com/catboost/catboost/blob/v1.2.8/catboost/private/libs/target/data_providers.cpp#L293-L338), group weights and explicit pair weights are stored separately. Each comparison edge receives the pair weight itself. Given pairs without valid grouping, another path [forms groups from connected components of the comparison graph](https://github.com/catboost/catboost/blob/v1.2.8/catboost/private/libs/target/data_providers.cpp#L855-L883). Two disconnected sets of preferences within a single query may thus become separate groups. Supply query identifiers explicitly to retain original boundaries.

Trace edge weights for automatically generated pairs too. Unless automatic pair weights are forced to 1, the [data preparation branch](https://github.com/catboost/catboost/blob/v1.2.8/catboost/private/libs/target/data_providers.cpp#L832-L853) sends processed weights to the [generator](https://github.com/catboost/catboost/blob/v1.2.8/catboost/private/libs/pairs/util.cpp#L104-L121), which uses a group's first row weight as its group weight when weights exist. This cannot assign distinct pair weights to different candidates within a group. For specific comparisons and contributions, verify explicit pairs, direction, and weight per pair. When switching to `LambdaMart`, check gain too. Its [CPU default](https://github.com/catboost/catboost/blob/v1.2.8/catboost/private/libs/algo_helpers/error_functions.cpp#L590-L603) is `Base`, which [uses grades directly](https://github.com/catboost/catboost/blob/v1.2.8/catboost/private/libs/algo_helpers/error_functions.h#L1334-L1340). This matches exponential gain on binary grades but can change updates at grade 2 or higher.

**Distribute probability according to target mass within a group.** With nonnegative labels $y_i$, nonnegative weights $w_i$, and $T=\sum_i w_i y_i>0$, CatBoost [`QuerySoftMax`](https://github.com/catboost/catboost/blob/v1.2.8/catboost/private/libs/algo_helpers/error_functions.cpp#L531-L576) gives the following negative gradient on positive-weight rows.

$$
\beta\left(w_i y_i-Tp_i\right),\qquad
p_i=\frac{w_i\exp(\beta s_i)}{\sum_jw_j\exp(\beta s_j)}.
$$

Here $\beta$ scales scores. The same $w_i$ enters both target mass and the predicted distribution. To change the contribution of the entire query alone, scale all weights in the group equally, preserving $p_i$. To change target proportions while retaining ordinary softmax, reconsider the labels and weights passed to the interface. This path gives zero derivatives when the group has no positive target mass.

**Reported source excerpt check.** With double-precision scores of 0 and $\beta=1$, the check supplied shifted exponentials of 1 directly and executed the weight and derivative calculations. For labels $(1,0)$ and weights $(1,1)$, the first negative gradient was 0.5. Changing weights to $(3,1)$, $(1,3)$, and $(3,3)$ yielded 0.75, 0.75, and 1.5 respectively. The first two changes give the same first derivative, yet the first row has $p_i$ of $3/4$ and $1/4$ respectively. Equal derivatives at one step need not imply equivalent probability models.

**Too many pairs in long lists.** Compare LightGBM [`rank_xendcg`](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/objective/rank_objective.hpp#L387-L450). It computes group softmax and makes several linear passes without explicit pair enumeration. It normalizes randomized target masses $2^{y_i}-U_i$, where $U_i$ is a random draw for the round. Groups longer than one with identical labels can still have a nonzero update. For two rows with zero labels and scores, fix $U=(1/4,3/4)$. Supplying exact uniform prediction probabilities and executing the remaining objective calculations gave gradients $(-1/4,1/4)$ and curvatures $(1/4,1/4)$. The test fixed the random inputs independently of the library's default seed. If equal grades stand for unknown labels, retaining them may introduce extra updates. The pairwise rule that equal grades yield no derivatives does not carry over.

[Bruch (2021, §5, Table 1)](https://doi.org/10.1145/3442381.3449794) compared three objectives in LightGBM boosted trees over 100 random splits of 60% training, 20% validation, and 20% test data. Validation NDCG@5 selected the round from at most 500 trees. Mean test NDCG@5 changed from 48.08% for LambdaMART to 48.23% for XE_NDCG on Web30K and from 73.00% to 73.37% on Yahoo! Set 1. Evaluation excluded queries without relevant documents, and the LambdaMART comparison disabled normalization. If the project retains such requests, uses another candidate cutoff, or keeps default normalization, repeat the comparison with common groups and denominators. Lower objective complexity supports adoption only when pairing consumes meaningful resources and the replacement maintains or improves delivered quality under the same budget.

## 5. Compare candidate ceilings and realized reranking gains on the same queries

### 5.1 Fix the comparison before changing candidate counts

**Reported check on public ranking data.** The [LightGBM 4.6.0 LambdaRank example directory](https://github.com/lightgbm-org/LightGBM/tree/v4.6.0/examples/lambdarank) contains `rank.train`, `rank.test`, and two corresponding `.query` files with one query length per line. Training had 201 groups and 3,005 rows. Testing had 50 groups and 768 rows. Grades ranged from 0 to 4. Six training groups had constant grades, including three all-zero groups. Each test group had 6 to 24 items and positive gain. Preserve file order and break score ties by ascending original row number within each group. The verifiable universe includes only the file's rows for that group. Documents outside it and the live exposure process were unobserved.

Deliver three items per query. Compute NDCG@3 with the exponential gain and discount in §1.2, always dividing by the ideal value for the full group in the file. Average equally over 50 groups. First fit pointwise ridge regression on the first 30 columns and retain the top $L$ items by predicted gain. Use $L=3,5,10$ or the whole group. The first 30 columns define a reproducible generator without assumptions about real acquisition cost. Train each reranker once on **the same complete training set**, with a dense 300-dimensional representation expanded by full column index. This isolates how fitted scoring functions respond to changing candidates. Training on shortlists would require out-of-fold shortlists for training queries.

Read sparse files with one-based column numbers and explicitly fill absent entries with zeros. Passing a sparse matrix directly to boosted trees may change missing-value handling. Keep original units for all linear models. Unless otherwise stated, use penalty $\lambda\|\beta\|_2^2/2$ with $\lambda=0.01$.

| Scorer | Exact data term or configuration |
|---|---|
| First-stage ridge on 30 columns and pointwise ridge on 300 | Average half squared error within groups against $G(y)$, then average the 201 groups equally. Unpenalized intercept |
| Linear pairwise | Average over unequal-grade pairs within groups, 13,543 pairs overall, then weight the 195 groups with comparisons equally |
| Linear listwise, normalized by total gain | Cross-entropy from §2.4 with $t_i=G_i/\sum_jG_j$, averaged equally across 198 nonzero groups |
| Linear listwise, normalized by ideal gain | Replace the preceding $t_i$ with $G_i/Z_q$, retain actual mass $T$, and leave other settings unchanged |
| Two XGBoost objectives | `rank:pairwise` and `rank:ndcg` on CPU, `hist`, depth 3, learning rate 0.1, 50 rounds, `min_child_weight=1`, `reg_lambda=1`, `topk` with parameter 5, seed 42, one thread, remaining defaults from 3.2.0 |

The pairwise and listwise linear models omitted intercepts. Starting at zero, they used SciPy `minimize(method="L-BFGS-B", jac=True)`, the limited-memory Broyden–Fletcher–Goldfarb–Shanno algorithm with bound support, with analytic derivatives from §2 and `ftol=1e-14`, `gtol=1e-9`, `maxiter=1000`. The three fits took 51, 69, and 118 iterations respectively, all ending with maximum absolute gradient component below $10^{-7}$. Loss and curvature units differ, so equal $\lambda$ need not give equal shrinkage. Trees and linear models also differ in function class. The comparison checks mechanisms and offers no general ordering of objectives.

### 5.2 More candidates can raise the ceiling while lowering the observed score

| Candidates retained per group | 3 | 5 | 10 | All |
|---|---:|---:|---:|---:|
| Rows sent to reranking | 150 | 250 | 490 | 768 |
| Queries unable to reach the full-set ideal | 40 | 26 | 9 | 0 |
| Queries with all-zero supplied sets | 4 | 1 | 0 | 0 |
| Mean attainable ceiling $\overline A$ | 0.66149 | 0.80706 | 0.95274 | 1.00000 |
| Preserve initial order | 0.59882 | 0.59882 | 0.59882 | 0.59882 |
| Pointwise ridge | 0.62375 | 0.62603 | 0.63278 | 0.63084 |
| Linear pairwise | 0.60671 | 0.63751 | 0.57599 | 0.58017 |
| Listwise, normalized by total gain | 0.61046 | 0.63952 | 0.61709 | 0.63120 |
| Listwise, normalized by ideal gain | 0.59856 | 0.63393 | 0.60780 | 0.61119 |
| `rank:pairwise` | 0.61479 | 0.66827 | 0.63324 | 0.65130 |
| `rank:ndcg` | 0.61074 | 0.67112 | 0.63751 | 0.64299 |

All differences use unrounded values. A constant score for the initial order is a necessary implementation check because the candidates form a prefix of that order and the limit is always at least 3. For `rank:ndcg`, expanding from five to all items reduced loss from missing candidates by $0.19294$ and increased ordering loss from $0.13593$ to $0.35701$. The net mean score fell by about 0.02813. The relative order of existing items stayed fixed. Newcomers sometimes displaced better existing items. With within-group standardization or features dependent on the candidate set, also check for reorderings among existing items.

**Two queries to reconstruct item by item.** Query and row numbers start at 1, restarting row numbers in each group. The two largest changes in opposite directions serve only to trace the mechanism.

| Test query | First five identities in initial order | First three and gains after reranking five | First three and gains after reranking all | Fixed ideal value |
|---|---|---|---|---:|
| 1 | 5, 4, 1, 8, 9 | 1, 8, 9 with $(3,0,3)$ | 2, 7, 1 with $(7,3,3)$ | 10.392789 |
| 43 | 9, 2, 16, 10, 18 | 10, 2, 9 with $(1,1,1)$ | 5, 14, 10 with $(0,0,1)$ | 2.130930 |

Query 1 started with numerator $3+3/2=4.5$ and reached full credit after expansion, gaining 0.56701. Query 43 started at full credit and fell to numerator $1/2$, losing 0.76536. For the first, investigate why high-gain items were absent. For the second, investigate why new negatives outranked previously selected positives. Diagnosing both as low recall would prescribe the wrong intervention for one.

Compared with five candidates, the full group improved 11 queries, hurt 18, and left 21 scores unchanged. Treating queries as independent and identically distributed, let $d_q$ denote paired differences. Their sample standard deviation divided by $\sqrt{50}$ is 0.03099. An approximate 95% interval with 49 degrees of freedom is $[-0.0904,0.0341]$. The observed difference establishes neither harm from expansion nor equivalence. Recalculate by the relevant independent unit when queries share users or depend on date. This diagnostic includes no adjustment for selecting among multiple designs.

**Penalty comparison.** Keep the generator fixed with five candidates. Changing only $\lambda$ from 0.01 to 0.1 for the 300-column linear models gave means of 0.64969, 0.63441, 0.64722, and 0.65804 for pointwise, pairwise, total-gain listwise, and ideal-gain listwise models respectively. The two listwise objectives reversed order. Tuning again on these 50 repeatedly inspected queries would preclude an independent gain estimate on them.

### 5.3 Separate scoring time from end-to-end cost

Keep request identifiers, candidate membership, relevance judgments and the order used to break ties. Compute the ceiling, first-stage result and reranked result per request using the same denominator. Reuse scores from an earlier pass only when candidate membership cannot change them. In the reported single-thread check, scoring the actual truncated inputs with `rank:pairwise` preserved the individual scores. Each `inplace_predict` call scored all 50 groups in one contiguous `float32` matrix. The table reports the median of 101 calls after 10 warm-up calls.

| Limit | Rows | Input matrix bytes | Milliseconds per batch |
|---|---:|---:|---:|
| 3 | 150 | 180,000 | 0.113 |
| 5 | 250 | 300,000 | 0.162 |
| 10 | 490 | 588,000 | 0.276 |
| All | 768 | 921,600 | 0.414 |

Only the single-threaded model call was timed. Feature acquisition, truncation and aggregation, final sorting, and queuing are excluded. If required quality exceeds the ceiling at $L=3$, expand supply or improve the initial ranking first. If five items are the current limit, improve order on those five. Expansion to all candidates incurs additional scoring and feature costs and requires selection and verification on the larger competition set. Pay particular attention to queries that already scored perfectly.

### 5.4 Change the reference set for within-group features while holding candidates fixed

**Reported check.** Retain the split, first-stage order, and `rank:ndcg` settings in §5.1. Train another model after rescaling each of 300 columns within each training query by its range, $x_i'=(x_i-\min_S x)/(\max_S x-\min_S x)$, assigning zero to constant columns. The training reference set $S$ always contains all training rows of the query. Both test paths take the original first five items and use the same fitted model and evaluation denominator. The first computes features on the full group before truncation. The second truncates and then recomputes features on five items. Changing only the test inputs deliberately checks the conditions for reusing scores in §5.3.

| Reference set | Candidates evaluated | Mean NDCG@3 | Compared with full-group features |
|---|---:|---:|---|
| All rows per group | 250 | 0.64906 | Reference |
| First five per group from initial ranking | 250 | 0.63046 | 244 scores changed, 37 groups had strict reversals, 8 changed the first item |

NDCG@3 changed for only 18 groups. Order changes may occur beyond the cutoff or exchange only items of the same grade. Compare raw scores, pairwise order, and delivered results when checking reuse. Count a strict reversal when the product of the score differences for the same pair on both paths is negative, excluding changes in tie handling.

With the limit raised to 25 and no test group longer than 24 rows, both paths gave identical scores for every item. This experiment cannot determine the better reference set. If the service sees only five items, construct training inputs under the same generation rule, refit, and compare. If both training and serving can obtain statistics on an earlier fixed set and later truncation leaves those fields unchanged, the corresponding scores remain reusable. See [Chapter X §10.5](../fitting/release.md#105-which-cached-scores-survive-changes-to-the-candidate-set) before reusing scores after a change in membership.
