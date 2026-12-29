# Choose a forest and control randomization

Chapter VI · **§1–2** · [§3](weights.md) · [§4–5](output.md) · [§6](quantiles.md) · [§7–8](stability.md) · [§9–10](delivery.md)

For an initial fit use §1.2 and the target check in §1.3. To compare random forests (RF) with extremely randomized trees (ET), match sampling and feature access before changing the threshold rule. Use §2 for a specific split discrepancy.

[1. Choose initial forest settings from the required output](#1-choose-initial-forest-settings-from-the-required-output) · [2. Control observations, candidate features, and thresholds separately](#2-control-observations-candidate-features-and-thresholds-separately)

Reported checks used scikit-learn 1.7.1, with separate 1.9.0 and XGBoost 3.2.0 comparisons where stated.

Central processing unit (CPU).

**For a fixed prediction budget, should you add trees or change the observations, features, and thresholds available to each tree? The answer depends on how much of each tree's error recurs across trees on the same requests.**

A tree that has seen just two records in a leaf may give an unstable prediction. Raising the minimum leaf size can make individual trees more accurate while causing many trees to miss the same local change. In one experiment reported in §8, raising the minimum from 1 to 3 rows reduced mean multiclass Brier loss per tree from 0.4464 to 0.3922. Yet the Brier loss of the probabilities averaged across 256 trees rose from 0.1033 to 0.1454 on the same validation requests. To explain this result, you need only each tree's outputs and the true class for each request.

Variation across trees can also mislead. Every tree might predict 5 because each leaf contains only 5s, or because half its responses are 0 and half are 10. The means agree exactly, but the upper tails differ. First determine whether the required output is a conditional mean, a vector of class probabilities, an action, or a conditional quantile. That choice determines what to retain in leaves, how to aggregate predictions, and which loss to use for acceptance.

## 1. Choose initial forest settings from the required output

### 1.1 Which errors can averaging reduce?

Write $\mathcal D$ for the training data and $x$ for the request features. The random choices $\Theta_t$ for tree $t$ determine the observations, available features, and, in some implementations, random thresholds. Traverse the tree to leaf $L_t(x)$ and read out a scalar or probability vector $h_t(x)$. An equally weighted forest computes

$$
\bar h_B(x)=\frac{1}{B}\sum_{t=1}^B h_t(x).
$$

Unless stated otherwise, the random choices are independent and identically distributed across trees given $\mathcal D$ and the growth rules. Trees can fit in parallel because later trees do not need predictions from earlier ones to define their training objective. [Breiman's bootstrap aggregation method (1996)](https://doi.org/10.1023/A:1018054314350) exploits the sensitivity of a predictor to small changes in the training sample. [Breiman (2001, §2 and §11)](https://doi.org/10.1023/A:1010933404324) further analyzed tree strength and error correlation in random forests. The original classification results concern voting margins. For averaged probabilities, measure errors on the probability scale. §8 gives a decomposition you can reproduce directly.

For unconstrained mean regression with constant leaves, the prediction is a local weighted average of training responses. Two requests that reach the same leaf in every tree must receive the same prediction. Once a coordinate exceeds all its finite thresholds, increasing it further cannot change any path if other coordinates stay fixed and no dependent transformations change. Before choosing a starting model, ask whether changing local partitions can correct the errors.

| Inputs and task | First comparison | Evidence that would change the choice |
|---|---|---|
| Several numerical fields matter over different ranges and local interactions recur. | Compare RF and ET. Retain a simple baseline that represents the same main effects. | If complex partitions lose their advantage on held-out entities or periods, check repeated entities, support, and when each field becomes available. |
| A few thresholds matter and choosing the wrong side is costly. | Start with a forest that searches thresholds and increase the number of candidate features. | When many trees err in the same direction near a threshold, check numerical precision, leaf support, and representation, or try boosting directly against the target loss. |
| Many weak sparse signals combine approximately additively, or a known trend continues beyond the observed range. | Use a regularized linear model or a reference prediction with a trend. Restrict the forest to local corrections with empirical support. | Keep the trend model if the correction fails to reduce loss consistently in original units. |
| The task requires rare-class probabilities, conditional upper tails, or a decision to abstain. | Inspect independent event counts, tail support, and fallback rules first. Include a baseline that targets the output directly. | If key groups lack coverage, finer partitions and repeated sampling cannot supply new independent events. |

**Distinguishing targets in an industrial application.** In Coach, a study of cloud resource oversubscription at Microsoft, [Reidys et al. (2025, §3.3 and Figure 19)](https://doi.org/10.1145/3669940.3707226) aggregated utilization by virtual machine, resource, and time window. A random forest regressor predicted window utilization statistics in increments of 5 percentage points. Predictions ran in the background. With insufficient information, the system conservatively avoided oversubscription.

The task first takes a percentile of a utilization series and then predicts that summary. If each window's label is its 95th percentile (P95), squared loss targets the conditional mean of that label. A conditional upper bound for the P95 of a future window additionally requires a distribution across windows and a specified risk level. The two quantiles have different observation units. Figure 19 compares scheduling with P95, P90, and P85. Lowering the percentile reduced average overallocation error but raised the proportion of underallocations. Report costs in both directions for acceptance. Other resources, sampling intervals, and costs of underestimation may favor different models.

### 1.2 Give both forests comparable starting conditions

The four scikit-learn 1.7.1 estimators share many parameters but differ in their threshold generation and sampling procedures. The table gives **library defaults**.

| Estimator | Split criterion | Candidate features per node | Training rows | Thresholds for each selected numerical feature |
|---|---|---|---|---|
| [RandomForestClassifier](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.RandomForestClassifier.html) | `gini` | `"sqrt"` | $n$ draws with replacement | Search candidate boundaries |
| [ExtraTreesClassifier](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.ExtraTreesClassifier.html) | `gini` | `"sqrt"` | All $n$ rows once | Propose one random threshold |
| [RandomForestRegressor](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.RandomForestRegressor.html) | `squared_error` | `1.0`, all features | $n$ draws with replacement | Search candidate boundaries |
| [ExtraTreesRegressor](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.ExtraTreesRegressor.html) | `squared_error` | `1.0`, all features | All $n$ rows once | Propose one random threshold |

All four default to 100 trees, `min_samples_split=2`, `min_samples_leaf=1`, and no explicit limit on depth or leaf count. Minimum impurity decrease, minimum leaf weight fraction, and the cost-complexity pruning parameter all default to 0. For $p$ columns, `"sqrt"` selects $\max(1,\lfloor\sqrt p\rfloor)$. Integer `1` specifies one column, whereas floating-point `1.0` specifies all columns. ET still uses labels to compare proposals from different columns. In these four estimators, `bootstrap=False` uses all rows for each tree. Keep `max_samples=None` and turn off built-in out-of-bag scoring in that case. For a subset of rows without repeated indices per tree, see sampling without replacement in §3.1.

**Engineering starting points.** Examine variability and cost at 16, 64, and 256 trees. Quadrupling the tree count approximately halves the theoretical standard deviation due to independent tree randomization. Scale these counts down proportionally if resources require it. Start with a one-row leaf minimum to inspect unsmoothed local predictions. For stable probabilities or tail estimates, compare a larger minimum as in [§10.1](delivery.md#101-locate-the-first-discrepancy). Check independent support in the reached leaves. Start with all features for regression and the square-root rule for classification. Match sampling and nominal growth settings first.

For a controlled comparison, start with a random forest and extra trees fitted on bootstrap samples. Then use extra trees on all rows without resampling. Match the seed, tree count and feature fraction. In scikit-learn set `max_samples=None`, `min_samples_split=2`, `max_depth=None` and both `min_impurity_decrease` and `ccp_alpha` to zero. Use the task-specific criterion above. Start with one worker to isolate the effect of the algorithm.

First separate the training and validation units in the outer split. Refit the vocabulary, imputation, feature selection, reference estimates, and encodings in each training fold. Supervised encoding must also exclude each row's own label within that fold. Respect entity and time restrictions in the encoder's internal splits. Avoid treating arbitrary identifiers as ordered values for nominal categories. One-hot encoding gives one field several columns, changing its chance of selection. If a single split must separate two category sets, check native support in §1.4.

For temporal prediction, reconstruct the features and labels that had arrived by each prediction time. Use the same eligible input matrix, labels, and evaluation weights across comparisons. Check `estimators_samples_` for the two bootstrap forests. Matching seeds does not guarantee that every subsequent node compares identical candidates. See §2 for ways to isolate these effects.

### 1.3 Let the target determine the first check

- **Means and totals.** Determine whether one row represents a request, an independent entity, or an exposure period. With a rate response and exposure weights, the unconstrained weighted leaf mean is total events divided by total exposure, counting sampled multiplicities. For a request's total, multiply by its known exposure. If other inputs derive from exposure, check whether changing exposure also changes the path.
- **Probabilities and actions.** Retain a validation sample without rebalancing from the population you serve, or restore the appropriate evaluation weights. Compare probability losses and reliability by stratum first, then apply cost, capacity, and threshold rules. Training class weights, probability calibration, and decision thresholds affect different quantities.
- **Quantiles.** Before fitting, specify quantile levels, tie conventions, responses and weights to retain, minimum acceptable tail support, and fallback outputs. A deployed model with only leaf means may already have discarded the information needed for a conditional distribution.

### 1.4 When to use native categorical splits or histogram forests

If representing unordered categories is the main difficulty, check whether a node can test membership in a category set $S$ directly. If repeatedly sorting continuous columns dominates cost, check whether you can bin them in advance within the training fold. These choices are independent. The first changes the partitions available in one step. The second restricts numerical thresholds. Both can affect tree depth, leaf support, and shared errors.

| Implementation and use case | First comparator to try | Behavior to verify separately |
|---|---|---|
| ranger 0.17.0, unordered factors with few levels | For ordinary Gini classification, declare an unordered factor and set [`respect.unordered.factors="partition"`](https://github.com/cran/ranger/blob/0.17.0/R/ranger.R#L56-L61). | With $d$ levels present in the node, [enumerating](https://github.com/cran/ranger/blob/0.17.0/src/TreeClassification.cpp#L498-L525) $2^{d-1}-1$ nontrivial bipartitions quickly becomes costly. Ordinary classification counts votes. Set [`probability=TRUE`](https://github.com/cran/ranger/blob/0.17.0/R/ranger.R#L41-L44) to average leaf probabilities. |
| Yggdrasil Decision Forests (YDF) for Python 0.15.0, native categories and out-of-bag diagnostics | Declare categorical semantics and set [`categorical_algorithm="CART"`](https://github.com/google/yggdrasil-decision-forests/blob/pydf_0.15.0/yggdrasil_decision_forests/learner/decision_tree/decision_tree.proto#L535-L551). Test [numerical prebinning](https://github.com/google/yggdrasil-decision-forests/blob/pydf_0.15.0/yggdrasil_decision_forests/port/python/ydf/dataset/dataspec.py#L503-L525) separately with `discretize_numerical_columns=True`. | Multiclass search over category sets is approximate. The default gives [one vote per tree](https://github.com/google/yggdrasil-decision-forests/blob/pydf_0.15.0/yggdrasil_decision_forests/learner/random_forest/random_forest.proto#L39-L53). Use `winner_take_all=False` to combine class distributions. Out-of-bag evidence requires a sampling design that leaves some rows out. |
| XGBoost 3.2.0, existing sparse matrices or histogram training | Try `XGBRFClassifier` or `XGBRFRegressor` with `tree_method="hist"`. For the native interface use [one round, `num_parallel_tree=B`, and `eta=1`](https://github.com/dmlc/xgboost/blob/v3.2.0/doc/tutorials/rf.rst#L22-L47). | [Identify categorical columns](https://xgboost.readthedocs.io/en/release_3.2.0/tutorials/categorical.html) and enable categorical support. Additional rounds fit later groups of trees to updated derivatives. The number of rows selected per tree can vary under uniform CPU sampling. |
| LightGBM 4.6.0, histogram training and category grouping | Set `boosting="rf"`. For standard row sampling, start with `bagging_freq=1, bagging_fraction=0.8`. For feature sampling alone, set `feature_fraction` strictly between 0 and 1. A per-node fraction alone [fails the check](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/boosting/rf.hpp#L26-L54). | Use nonnegative integer codes for [`categorical_feature`](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/include/LightGBM/config.h#L780-L792). Negative values indicate missingness. The categorical column itself cannot take a monotonic constraint. The effective bin count affects whether the algorithm [groups categories](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/treelearner/feature_histogram.cpp#L177-L282) or tests one at a time. |

**Verify category and missing-value semantics first.** If categorical fields must coexist with monotonic constraints on numerical inputs, check category membership, routing of unknown levels, and monotonicity of numerical fields within every key category. Unordered categories usually have no meaningful monotonic direction. For sparse inputs, distinguish explicit zeros, absent entries, and missing values. The implicit-zero rules in §5.1 apply only to the interfaces checked there. XGBoost tree models [treat absent entries as missing](https://xgboost.readthedocs.io/en/release_3.2.0/faq.html). Converting to dense storage can change routing even when shape and nonzero values match exactly.

**Then choose the evaluation procedure.** The XGBoost and LightGBM Python forest interfaces above do not directly supply the per-row out-of-bag predictions and tree counts required in §7. If your procedure relies on those diagnostics, use an independent holdout or outer out-of-fold predictions and verify score aggregation. §4.5 compares the two histogram forests' output rules. §9.1 distinguishes training matrix memory from saved model size.

## 2. Control observations, candidate features, and thresholds separately

### 2.1 When can a tree detect a useful distinction?

**Sampling rows.** For $m$ draws with replacement from $n$ equally likely records, the expected number of distinct selected rows is $n[1-(1-1/n)^m]$. With $m=n$ and large $n$, this is about $0.632n$. If a key subgroup occupies only $r$ rows, a tree misses it entirely with probability $(1-r/n)^m$. Even adequate overall class proportions can leave a branch with only one entity. If every tree must use a certain type of independent event, first check inclusion per tree and coverage per branch. Recheck target weights and conditions for out-of-bag evaluation whenever you increase draws, use all rows, or introduce stratified sampling.

**Sampling features.** Suppose all $p$ columns are available at a node, you draw $k$ columns uniformly without replacement, and exactly $s$ could reveal the key distinction. Then

$$
\Pr(\text{at least one informative column selected})=1-\frac{\binom{p-s}{k}}{\binom pk}.
$$

Take the numerator as zero if $p-s<k$. A single critical column has inclusion probability $k/p$. Expanding one field into several columns may give it more chances to compete. Columns for rare levels may be constant zeros in the current node. For two columns to act jointly, the first must produce a split, the second must appear in a descendant, and both sides must have adequate support. Seeing a column at the root cannot establish that a complete path is feasible.

In scikit-learn 1.7.1, both [best-split search](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_splitter.pyx#L331-L393) and [random-split search](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_splitter.pyx#L601-L677) skip constant columns. If all columns visited so far are constant, the search can exceed the nominal feature count. After a varying column appears, a proposal may still fail the leaf count, weight, or monotonicity checks. Do not rely on the algorithm to exhaust remaining columns or keep redrawing thresholds for the same column. The formula above gives the inclusion probability in the absence of constant columns. An actual split still has to pass the checks.

**Why one field may recur.** A field with many possible thresholds has more chances to produce a large apparent training improvement even if unrelated to the response. [Strobl et al. (2007, simulation study)](https://doi.org/10.1186/1471-2105-8-25) examined how split selection and resampling bias importance measures when variables differ in measurement scale and number of levels. Group columns from the same source. On independent observations, measure the loss change after jointly permuting them or after removing them and refitting. Permutation can create infeasible combinations, whereas refitting allows substitute fields to take over. If the conclusions differ, inspect dependencies and substitutes before dropping columns based on training impurity importance.

### 2.2 How random thresholds favor particular partitions

Let $v_1<\dots<v_J$ be the distinct finite values of a column in a node with no missing values and $J\ge2$. RF compares weighted impurity decreases at feasible boundaries, typically representing each boundary by the midpoint between adjacent values. ET draws one approximately uniform threshold between the minimum and maximum for each selected column. The columns then compete. Ignoring numerical rounding, the probability of landing in gap $j$ is

$$
\Pr(v_j\le T<v_{j+1})=\frac{v_{j+1}-v_j}{v_J-v_1}.
$$

Long gaps have more chances. An extreme value can make almost every threshold isolate the same single observation. If that observation fails the support requirement, the tree may stop at the root. For an indicator column with just two observed values and no missingness, both methods propose the same training partition. Paths can still differ if intermediate values are possible in deployment.

In exact arithmetic a strictly increasing transformation $g$ preserves order. For RF, candidate groupings of training observations stay the same, but mapping a transformed midpoint back to the original scale can shift the boundary. For ET, the gap probability also changes to $[g(v_{j+1})-g(v_j)]/[g(v_J)-g(v_1)]$. A positive-slope affine transformation preserves this ratio. Recheck logarithms, clipping, and binning. Clipping and binning can also merge distinct values. Feature precision and the treatment of nearly constant columns matter in practice (§5).

**Reported implementation check. Isolating threshold generation.** For regression, take $x=(0,1,2,100)$ and $y=(0,0,10,10)$. Set `n_estimators=1, max_depth=1, max_features=1.0, bootstrap=False, criterion="squared_error"`. A single column, all rows, and no missing values eliminate variation in candidate features and sampling. The check read the root threshold and both leaf values after saving and reloading.

| Estimator and `min_samples_leaf` | Root threshold | Left and right values | Prediction at $x=2$ |
|---|---:|---|---:|
| RF, 1 | 1.5 | $0,\ 10$ | 10 |
| ET, 1 | 33.920228 | $10/3,\ 10$ | $10/3$ |
| RF, 2 | 1.5 | $0,\ 10$ | 10 |
| ET, 2 | No split | Root value 5 | 5 |

With a minimum of two rows per leaf, only $[1,2)$ is valid. Its probability is about $1/100$ in the original coordinates. After $\log(1+x)$, the probability is approximately $\log(3/2)/\log(101)\approx0.0879$. Holding all else fixed, the study fitted 4,096 ET trees on each scale. Respectively 52 and 374 split. On the original scale the forest prediction at 2 was $5+5\times52/4096=5.06348$. Even infinitely many trees would yield a theoretical mean of only about 5.05 under this sampling rule. Change threshold generation, coordinates, or leaf support requirements. More trees merely stabilize the prediction near that value.

### 2.3 Split criteria, interactions, and stopping thresholds

Let $\pi_j$ be the weighted fraction of class $j$ in a node. Gini impurity $1-\sum_j\pi_j^2$ equals the weighted average multiclass Brier loss from predicting that proportion vector for the node's labels. Entropy is $-\sum_j\pi_j\log_2\pi_j$, with zero terms interpreted as zero by continuity. [`entropy` and `log_loss` select the same criterion](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_classes.py#L65-L77). Changing the logarithm base changes only the units, but fixed impurity thresholds and pruning penalties have units too. Local reductions in training loss leave the forest's probability loss on independent data sensitive to sampling, averaging, and calibration.

Minimum leaf counts and weights determine split feasibility. `min_impurity_decrease` also requires a large enough improvement relative to the whole tree. `max_depth` limits individual path length. `max_leaf_nodes` allocates the leaf budget to candidates with the largest current improvements first. Cost-complexity pruning with `ccp_alpha` trades leaf impurity against leaf count. In squared-error regression, multiplying the response by $c$ multiplies impurity by $c^2$. To preserve the tradeoff, scale both `min_impurity_decrease` and `ccp_alpha` accordingly. Recheck actual tree structure when constraints, recoding, or rounding can affect it.

**Reported implementation check. Can growth continue after zero gain?** For inputs $(0,0),(0,1),(1,0),(1,1)$ with responses $(0,1,1,0)$, either first split gives both children mean $1/2$ and zero reduction in squared loss. Keep the all-row, all-feature setup above and set `max_depth=2, min_samples_leaf=1`. With `min_impurity_decrease=0` both RF and ET produced seven nodes and recovered all four responses exactly. At $10^{-6}$ both stopped at the root. The [stopping comparison includes a floating-point tolerance](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_tree.pyx#L229-L257). The zero threshold allows zero improvement here. For an interaction-dependent task, check the first split candidates and their eligibility before increasing maximum depth.

### 2.4 Separate algorithm effects from configuration effects

| Purpose | Hold fixed | Vary and report |
|---|---|---|
| Isolate threshold choice | One column or all candidates, identical rows and weights reaching the node, no missing values, same criterion and leaf requirements | Compare root thresholds, split frequency, leaf support, and predictions for new requests beyond the boundary. |
| Compare tree growth | Same sample sequence per tree, candidate feature count, and growth limits | Report the actual fields and partitions in descendants. Random number consumption, tie breaking, and missing-value routing can also differ. |
| Estimate the effect of row sampling | Same ET algorithm, features, and criterion | Switch from the full sample to bootstrap draws. Check distinct row counts, coverage of key groups, and leaf support. |
| Choose a deployment procedure | Same input cutoff, independent validation requests, loss, and resource limits | Select tree count, candidate features, and leaf requirements for each procedure. Compare complete outputs and costs. |

[Geurts, Ernst, and Wehenkel (2006, §2.2 and Table 2)](https://doi.org/10.1007/s10994-006-6226-1) used 100 trees on 12 classification and 12 regression problems, comparing error rates or mean squared errors across repeated splits. Read each column against its row. Default ET recorded 5 wins, 7 comparisons with no detected difference, and 0 losses in classification against RF with the best candidate feature count selected per dataset. The corresponding regression counts were 3, 7, and 2. Classification used majority voting and normalized information gain. Regression had its own minimum node settings. Both sampling and thresholds changed. The comparison cannot isolate threshold choice or establish calibration of the averaged probabilities returned by current libraries.
