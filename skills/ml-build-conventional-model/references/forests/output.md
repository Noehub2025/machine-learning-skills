# Reconstruct leaf predictions and verify constraints

Chapter VI · [§1–2](fit.md) · [§3](weights.md) · **§4–5** · [§6](quantiles.md) · [§7–8](stability.md) · [§9–10](delivery.md)

Align class columns and leaf units before averaging. Check missing routes, precision and constraints at raw field boundaries.

[4. Reconstruct one prediction from saved trees](#4-reconstruct-one-prediction-from-saved-trees) · [5. Verify structural constraints on actual inputs and final outputs](#5-verify-structural-constraints-on-actual-inputs-and-final-outputs)

Reported checks used scikit-learn 1.7.1, with separate 1.9.0 and XGBoost 3.2.0 comparisons where stated.

Random forest (RF). Extremely randomized trees (ET). Central processing unit (CPU).

## 4. Reconstruct one prediction from saved trees

### 4.1 Check paths and leaf values before aggregation

For one raw request, apply the deployed transformations to construct the ordered feature array. In each tree, start at node 0 and record the node, feature, input value, threshold, and chosen child at every step. A finite value goes left if $x_j\le T$ and right otherwise. For missing values, read the dedicated routing flag. Record the index and saved value of the reached leaf. Compare with [actual tree traversal](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_tree.pyx#L968-L999), the forest's `apply` method, and the final prediction in that order. If indices differ, inspect inputs and routing first. If indices agree but leaf values differ, inspect the class axis, weights, leaf clipping, and model version.

For dense inputs and one output in scikit-learn 1.7.1, convert the validated row to `float32`. At each node use the stored missing direction for a missing value. Otherwise go left for a value at or below the stored threshold. Compare each independent leaf identifier with `apply`. Align the class columns, average the leaf proportions and map the maximum back through `classes_`. For regression average the leaf estimates. Compare the reconstructed result with the prediction interface and any converted runtime. Agreement checks the saved values. Verify their training history separately.

**Exporters should identify the units of classification leaf values.** [Version 1.3.2 classification trees](https://github.com/scikit-learn/scikit-learn/blob/1.3.2/sklearn/tree/_criterion.pyx#L523-L535) store weighted class counts. Divide by the positive total weight within each reached leaf before aligning classes and averaging. [Starting in 1.4.0](https://github.com/scikit-learn/scikit-learn/blob/1.4.0/sklearn/tree/_criterion.pyx#L563-L576), trees store weighted proportions. [Version 1.7.1](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_criterion.pyx#L552-L566) follows this convention, and monotonic constraints can also clip leaf values. Avoid dividing an already normalized vector by leaf weight again. Checking row sums detects some format errors, but counts in a single-observation leaf can also sum to 1. Check two mixed-class leaves with different total weights, both above 1. Regression leaves require no class normalization.

For a forest with $K$ classes in this version, check that each internal tree lists the indices 0 through $K-1$ in order in `classes_`. Map the winning index through the forest's own `classes_`. For separately trained or imported classifiers, first map each tree's own class identifiers to the global classes. If a column is missing solely because a tree's sample lacks a class and the outputs are still empirical proportions over the same mutually exclusive classes, fill the missing column with zero. Zero filling cannot recover a probability for a deployment class never defined in training or reconcile incompatible label definitions.

### 4.2 Decide whether to average probabilities or votes

An unconstrained classification leaf returns each class's share of fitting weight. Let $p_t(x)$ be the vector after class alignment. For both forests in 1.7.1, the [probability interface](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_forest.py#L922-L969) and the [label interface](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_forest.py#L882-L917) compute, in order,

$$
\bar p_k(x)=\frac1B\sum_t p_{tk}(x),\qquad
k^\star(x)=\min\{k:\bar p_k(x)=\max_j\bar p_j(x)\}.
$$

The predicted label is the entry of `classes_` at index $k^\star(x)$. Ties go to the first maximum along the class axis. Taking the most probable class in each tree before counting votes retains only one class identifier per tree. With positive probabilities $(0.51,0.51,0.01)$, two trees vote positive, yet the average probability is only $103/300$. At a threshold of $0.5$, averaging gives a negative decision. Replacing probability averaging with hard voting in the serving system changes the decision.

**Reported implementation check. A tree missing one class still contributes.** Use $x=(0,0,0,0,0,1)$ and labels `(a,a,a,z,z,a)`. Both classifiers used `n_estimators=3, bootstrap=True, random_state=78, n_jobs=1` with other defaults. After saving and reloading, forest `classes_` was `[a,z]` and all internal trees had encoded `classes_` of `[0.,1.]`. The table reconstructs predictions at $x=0$ with zero-based training indices.

| Tree | Bootstrap indices | Root thresholds for RF and ET | Reached leaf index | Class counts in leaf | $p_t(z)$ |
|---|---|---|---:|---|---:|
| 1 | $(4,2,3,5,5,5)$ | 0.5 and 0.609433 | 1 | $(1,2)$ | $2/3$ |
| 2 | $(0,2,0,0,5,2)$ | Root only for both | 0 | $(6,0)$ | $0$ |
| 3 | $(2,3,0,4,3,5)$ | 0.5 and 0.568645 | 1 | $(2,3)$ | $3/5$ |

The hard decisions were `z,a,z`. Both forests returned $(26/45,19/45)$ from `predict_proba` and `a` from `predict`. Dropping the tree that never saw `z` incorrectly raises the positive probability to $19/30$. Pooling the three leaves' counts and then normalizing gives $5/14$. The three denominators define different algorithms.

Next use four zero inputs, labels `(a,a,z,z)`, one tree, and seed 0. Both classes had half the mass and both reloaded forests returned `a`. For a rule that acts at positive probability greater than or equal to 0.5, compare the positive probability explicitly, especially with small forests, tied votes, or quantized exports. With a multiclass cost matrix $C(a,k)$, use validated population probabilities to minimize $\sum_k C(a,k)\bar p_k(x)$. Specify how to resolve equal action costs.

### 4.3 What separates fitted proportions from population probabilities?

Fix a leaf and suppose only constant binary class weights $c_0,c_1>0$ apply. If $p$ is the unweighted empirical positive proportion, the weighted proportion is $q=c_1p/[c_1p+c_0(1-p)]$. Its inverse is

$$
g(q)=\frac{c_0 q}{c_1(1-q)+c_0q}.
$$

With $c_1/c_0=4$ and weighted proportions $0.2,0.8$ in two leaves, inverting within each leaf and averaging yields $(1/17+1/2)/2=19/68$. Averaging before inversion gives $1/5$. The order matters even for two fixed leaves. During refitting, class weights also change splits, and per-tree balancing can change $g$ for each tree. Inverting a leaf's empirical proportion cannot reconstruct a separate unweighted forest.

For probability delivery, first check probability loss, calibration curves, and key group event counts on independent predictions from the target population. Keep uncalibrated predictions for comparison. Fit the calibrator on a separate sample or eligible out-of-fold scores, then evaluate on data excluded from both calibration and method selection. See [Niculescu-Mizil and Caruana (2005)](https://doi.org/10.1145/1102351.1102430) and the [forest example in the calibration guide](https://scikit-learn.org/1.7/modules/calibration.html). At probability boundaries, noisy tree estimates can deviate only inward. The magnitude and direction of local bias elsewhere depend on the data, leaf support, and weighting. An unobserved event can receive zero probability, leading to unbounded log loss. If you introduce smoothing, clipping, or calibration, include it in the prediction procedure and recheck loss, decisions at the threshold, and constraints.

### 4.4 Separate the split criterion, leaf estimate, and forest output in regression

Without monotonic constraints and with positive node weights, the leaf statistics below use actual fitting weights. The [prediction method](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_forest.py#L1044-L1086) for both regression forests averages the returned tree values arithmetically.

| Criterion | Split comparison | Leaf statistic | Forest output and use |
|---|---|---|---|
| `squared_error` | Reduction in weighted squared error | Weighted mean | Average of leaf means, suitable for assessing the conditional mean |
| `absolute_error` | Reduction in weighted absolute error about node medians. Check split search time in older releases. | Weighted median. Verify the convention at exactly half the mass. | Average of medians. This need not minimize absolute loss for the pooled distribution. |
| `poisson` | Reduction in Poisson deviance | Weighted arithmetic mean | Average on the response scale. No further exponentiation is needed. Responses must be nonnegative with positive total over the full training set. |

**Estimate training cost before choosing absolute error.** For a node with $u$ rows and a number of candidate boundaries proportional to $u$, [absolute-error splitting in 1.7.1](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_criterion.pyx#L1460-L1508) recomputes absolute deviations about both child medians at candidate boundaries. A single feature search can cost $O(u^2)$. [Change #32100 in 1.8.0](https://scikit-learn.org/1.8/whats_new/v1.8.html) improved complexity and corrected some split results. Version 1.9.0 uses [sorting, Fenwick trees, and scans in both directions](https://github.com/scikit-learn/scikit-learn/blob/1.9.0/sklearn/tree/_criterion.pyx#L1181-L1229) to precompute candidate medians and absolute errors in roughly $O(u\log u)$ per feature. Compare both thresholds and elapsed time when migrating.

**Reported implementation check. Timing the same root split.** At each size, the check used a single-precision feature $x_i=i$ for $i=0,\ldots,n-1$. The response was $\mathbf 1\{i\ge n/2\}$ plus `np.random.default_rng(0).uniform(-0.05, 0.05, n)`. Only `criterion` varied in `RandomForestRegressor(n_estimators=1, bootstrap=False, max_features=1.0, max_depth=1, n_jobs=1, random_state=0)`. After one warm-up per criterion, the check alternated execution order and took the median of 11 complete `fit` times per criterion. Both criteria selected $n/2-0.5$ in both versions.

| Version | Rows | Squared error, milliseconds | Absolute error, milliseconds | Time ratio within version |
|---|---:|---:|---:|---:|
| 1.7.1 | 2,048 | 0.575 | 9.937 | 17.3 |
| 1.7.1 | 8,192 | 1.435 | 157.324 | 109.6 |
| 1.9.0 | 2,048 | 0.576 | 1.546 | 2.7 |
| 1.9.0 | 8,192 | 1.176 | 5.397 | 4.6 |

The ratio divides absolute-error time by squared-error time. The design deliberately gave the root many distinct candidate thresholds. Dependency versions differed between environments. The ratios need fresh measurement for low-cardinality columns, random thresholds, or complete deep trees. For a conditional median, compare squared-error partitions with leaf distributions (§6) against histogram quantile boosting at $\tau=0.5$ ([Chapter V §3.2](../boosting/updates.md#32-inspect-both-stages-for-absolute-and-quantile-losses)) under a common training budget. Decide using absolute error on independent observations and actual resource use.

The Poisson criterion imposes an additional restriction. [Candidate scoring](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_criterion.pyx#L1600-L1638) returns negative infinity for a split if either child's weighted response sum is too small. With $x=(0,0,1,1)$, $y=(0,0,1,1)$, all rows, and one tree, both Poisson regressors stopped at the root and returned 0.5. If occurrence itself matters, test a two-part model for occurrence and positive magnitude, or use a mean criterion that permits an all-zero leaf. Additional depth cannot remove this first-split restriction.

Passing the full training set checks does not guarantee strictly positive predictions from every tree. For $x=(0,1)$, $y=(0,1)$, one tree, and `bootstrap=True, max_samples=2, random_state=1`, both regressors drew indices $(0,0)$. Root impurity was positive infinity, and the prediction at 0 was 0. If acceptance uses [mean Poisson deviance](https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.mean_poisson_deviance.html), which requires strictly positive predictions, check the domain of forest outputs too. Include any smoothing or positive floor in the prediction rule and repeat validation.

**Reported implementation check. Averaging medians.** Four identical zero inputs have responses $(1,2,3,11)$. Both forests used `n_estimators=3, bootstrap=True, random_state=0`. Every tree had only a root. Their sampled indices were $(0,3,2,0),(3,1,3,0),(1,3,2,1)$. Squared error and Poisson both produced leaf values $(4,6.25,4.5)$ and forest output $59/12$. Absolute error gave leaf values $(2,6.5,2.5)$ and forest output $11/3$. The [median calculator](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_utils.pyx#L432-L440) in this example averages the two central values for an even number of equally weighted observations. Pooling all twelve draws gives central values 2 and 3, hence 2.5 by the same convention and 2 by the lower median convention. If the task specifies the lower median, construct the distribution explicitly as in §6 or fit the corresponding quantile separately and verify its tie convention.

### 4.5 Determine the aggregation scale for histogram forests

Probability averaging in §4.2 applies only when trees return class probabilities and the forest aggregates them that way. For a forest trained in a boosting framework, first establish whether each leaf stores a response statistic, an unscaled score, or an already scaled score increment. In binary classification let $\sigma(s)=1/(1+\exp(-s))$. In general $\sigma(\sum_t s_t/B)$ differs from $\sum_t\sigma(s_t)/B$. If exported increments already include division by the number of trees, dividing again pulls the probability toward its initial level.

**XGBoost 3.2.0 stores scaled leaf increments.** [`XGBRFClassifier`](https://github.com/dmlc/xgboost/blob/v3.2.0/python-package/xgboost/sklearn.py#L1942-L1969) maps `n_estimators` to the number of parallel trees and runs a single round. For a single output, the [tree builder divides the learning rate by the parallel tree count](https://github.com/dmlc/xgboost/blob/v3.2.0/src/gbm/gbtree.cc#L353-L360). With `binary:logistic`, let $s_0$ be the initial raw score and $u_t$ the saved leaf increments. The probability is $\sigma(s_0+\sum_t u_t)$. Sum the increments directly. An initial probability of $0.5$ corresponds to $s_0=0$.

**Reported implementation check. Category sets and numerical thresholds.** The four single-precision inputs were $(0,1,2,3)$ with binary labels $(0,1,0,1)$. Disabling row and feature sampling gave all trees the same candidates. Only `feature_types` changed between numerical and categorical. The XGBoost check used depth one, a zero minimum child weight and no leaf penalty. Both fits used `tree_method="hist"`, `enable_categorical=True`, `max_cat_to_onehot=1`, `learning_rate=1` and `base_score=0.5`. The check examined positive probabilities after reloading. Both models used one round with three trees.

| Input declaration | Root partition chosen by each of three trees | Positive probabilities after reload |
|---|---|---|
| `["q"]`, numerical | $x<1$ and $x\ge1$ | $(0.119203,0.660756,0.660756,0.660756)$ |
| `["c"]`, categorical | $\{0,2\}$ and $\{1,3\}$ | $(0.119203,0.880797,0.119203,0.880797)$ |

At initial probability $1/2$, each row's first derivative is $1/2-y_i$ and its second derivative is $1/4$. The categorical split gives two pure leaves with unregularized Newton steps $-2$ and $2$. Each tree stores approximately $\pm2/3$, summing to $\pm2$. The numerical split's right child has two positives and one negative, so its step is only $2/3$. After swapping codes 1 and 2 and retraining, the numerical split also separated the classes. The categorical model gave the same four probabilities in original record order. This checks whether the candidate partitions depend on the codes. Freeze the category dictionary for deployment. Changing codes only at prediction time would invalidate the comparison.

**LightGBM 4.6.0 averages raw scores for ordinary prediction.** Consider `boosting="rf"` on CPU with constant leaves, the built-in `binary` objective, `sigmoid=1`, all $B$ rounds, and prediction early stopping disabled. The [RF implementation](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/boosting/rf.hpp#L90-L113) computes derivatives from a common initialization and can [include the initial bias](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/boosting/rf.hpp#L145-L157) in each stored tree. Let $S$ be the [sum of tree scores returned by `raw_score=True`](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/boosting/gbdt_prediction.cpp#L13-L25). Ordinary prediction [divides by the number of participating rounds](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/boosting/gbdt_prediction.cpp#L55-L65) before the [binary transformation](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/objective/binary_objective.hpp#L175-L177), yielding $\sigma(S/B)$. Computing $\sigma(S)$ directly multiplies the magnitude of the intended raw score by $B$. Check raw scores, probabilities, and contributing round counts together during migration.

## 5. Verify structural constraints on actual inputs and final outputs

### 5.1 Check both sides of a threshold, missing-value routing, and sparse storage

**Numerical precision.** Convert raw values to the precision the model reads before comparing them with the stored double-precision threshold. A one-tree RF fitted to $x=(0,1)$, $y=(0,1)$ with all records and squared error split at $0.5$. After reload, the inputs $0.5-2^{-26},0.5,0.5+2^{-26},0.5+2^{-24}$ yielded $(0,0,0,1)$. The third input strictly exceeds the threshold in double precision but equals it after conversion to single precision. For deployment checks, identify **the largest representable input at or below the threshold and the smallest representable input strictly above it**. Convert a finite threshold to `float32`, compare its double-precision reconstruction with the original threshold, and call `nextafter` in the required direction at the same input precision. Test exact equality separately when the threshold itself is representable.

**Reported implementation check. Two reasons a split may fail.** For inputs $10^8$ and $10^8+1$, adjacent single-precision numbers in this range are 8 units apart. Both trees see only one value. Now consider 0 and $5\times10^{-8}$, which remain distinguishable. With all rows, one tree, depth 1, and responses $(0,1)$, RF and ET in 1.7.1 separated them. Both returned only 0.5 in 1.9.0. Although the [1.7.1 threshold declaration](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_partitioner.pxd#L13) specifies $10^{-7}$, [fix #32259](https://github.com/scikit-learn/scikit-learn/pull/32259) records that the near-constant test failed to take effect as intended at runtime. The [1.8.0 declaration](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/tree/_partitioner.pxd#L15) corrected it. The first problem arises during feature conversion and the second during candidate filtering. To preserve small differences between large values, subtract a well-defined origin at sufficiently high precision before passing the feature to the tree.

**Missing values.** On dense numerical paths supporting missing values in 1.7.1, the node stores its missing direction. Verify cases where training saw missing values separately from cases where missingness first appears at prediction.

| Training input at the current node | RF [search rule](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_splitter.pyx#L378-L505) | ET [random rule](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_splitter.pyx#L649-L748) |
|---|---|---|
| Nonmissing values vary and some entries are missing. | Compare sending all missing values left or right. Also consider all nonmissing values on the left and missing values alone on the right. | Randomly choose a common missing direction for a candidate threshold, subject to support and scoring checks. |
| This feature had no missing values at this node. | Send a missing input to the child with more positive-weight rows. Break ties to the right. | Same as RF |
| All values are missing, or the nonmissing values are deemed constant. | Skip the feature before threshold search. | Same as RF |

**Reported implementation check. Saving the missing direction.** Use $x=(0,1,\mathrm{NaN},\mathrm{NaN})$ and $y=(0,1,3,3)$ with one regression tree, all rows and columns, depth 1, and squared error. Here `NaN` denotes a missing numerical value. The last column gives reloaded predictions in the order $0,1,\mathrm{NaN},4$.

| Estimator and seed | Root threshold | Missing direction | Predictions |
|---|---:|---|---|
| RF, 0 | $+\infty$ | Right | $(1/2,1/2,3,1/2)$ |
| ET, 0 | 0.339202 | Right | $(0,7/3,7/3,7/3)$ |
| ET, 1 | 0.406767 | Left | $(2,1,2,1)$ |

Here $+\infty$ is an internal threshold separating missing and finite values. It says nothing about whether the interface accepts positive infinity as an input. For $x=(0,0,\mathrm{NaN},\mathrm{NaN})$ and $y=(0,0,5,5)$, neither implementation split. If presence itself matters, supply a missingness indicator explicitly and revalidate. Training on $x=(0,1,1)$, $y=(0,1,1)$ with weights $(100,1,1)$ yielded 1 for missing inputs in both forests. The right child had two rows. The left child had greater weight but only one row.

In these sparse matrix interfaces, absent entries represent numerical zeros. Both regression forests accepted compressed sparse row (CSR) input $(0,1,1)$ with an implicit zero for fitting and prediction, but rejected an explicitly stored `NaN` at fit time. Before compressing inputs for deployment, verify whether an absent record really means zero. If it means unknown, define an identifiable state and suitable imputation. Simply omitting the stored value loses the distinction.

### 5.2 Check constrained leaf values and prediction support after fitting

In 1.7.1, `monotonic_cst` assigns $+1,0,-1$ to each transformed column for nondecreasing, unrestricted, and nonincreasing behavior, respectively. It supports single-output regression and the probability of the second class in binary classification. It excludes multiclass and multi-output prediction. Internally binary classification [reverses the constraint sign](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_classes.py#L392-L429) for the first class probability. Check `classes_[1]` to identify the event governed by the supplied sign.

For squared loss with a nondecreasing constraint, a candidate split on the constrained column must order the child means and satisfy existing bounds. After splitting, the algorithm uses the midpoint between the means to bound descendants on the two sides. Splits on other columns inherit those bounds. The implementation may [clip](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_tree.pyx#L266-L302) values when storing them. Consequently a leaf's raw response mean can differ from the delivered value.

**Reported implementation check. Reconstructing clipping by leaf.** The two-feature inputs were $(0,0),(0,1),(1,0),(1,1)$ with $y=(0,10,12,7)$. With one tree, all rows and columns, and `monotonic_cst=[1,0]`, both regressors first split on column one. Child means of 5 and 9.5 gave a midpoint of 7.25. Both children then split on column two, leaving one record per leaf. After reload the leaf indices were $(2,3,5,6)$ and predictions were $(0,7.25,12,7.25)$. With the second column fixed at 1, the raw response fell from 10 to 7 but both predictions were 7.25. Overwriting saved leaf values with recomputed response means would restore the violation.

**Reported implementation check. Identifying the constrained class.** Replace the four labels with `(a,z,z,a)`. Both RF and ET classifiers used 16 trees, all rows and columns, and `monotonic_cst=[1,0]`. Both returned class order `[a,z]` and second-class probabilities $(0,0.5,1,0.5)$ in input order. Holding the second feature at 0, raising the first from 0 to 1 raised the probability of `z` from 0 to 1. With the second feature fixed at 1, both endpoints gave 0.5. For event `a` the same setting constrains the opposite direction.

**Reported implementation check. Missing values across versions.** Both regression interfaces used the four rows with missing values from §5.1 and seed 0. Each row below changes one setting independently.

| Setting | 1.7.1 | 1.9.0 |
|---|---|---|
| Squared error, `monotonic_cst=[1]` | Fit succeeded. Prediction on the original inputs after reload failed. | Fitting, reloading, and prediction succeeded. RF returned $(0.5,0.5,3,3)$ and ET returned $(0,7/3,7/3,7/3)$. |
| Squared error, `monotonic_cst=[0]` | Prediction still rejected missing values. | Same as the row above |
| `absolute_error` without monotonic constraints | Fitting rejected missing values. | RF returned $(0.5,0.5,3,3)$ and ET returned $(0,3,3,3)$. |

In 1.7.1 the [forest's pre-fit check](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_forest.py#L359-L376) constructs a temporary tree from the criterion. The [prediction check](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_forest.py#L628-L645) queries the actual fitted tree, whose missing-value support [requires the constraint parameter to be `None`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_classes.py#L184-L189). Even an all-zero array triggers the discrepancy. The [1.9 release notes](https://scikit-learn.org/1.9/whats_new/v1.9.html) document joint support for dense missing values and monotonicity, support for absolute error with missing values, and a fix to Poisson impurity with missing values. For older versions requiring monotonicity, define imputation and missingness states inside each training fold and verify the complete procedure. Recheck weighting as in §3.5 during upgrades.

### 5.3 Extend tree constraints to operational variables and the forest output

For two inputs $x\preceq x'$ that the task permits comparing, if every tree satisfies $h_t(x')\ge h_t(x)$, then their weighted sum with fixed nonnegative weights $\lambda_t$ is nondecreasing too. If the weights sum to 1, the combination also preserves a common range and normalization of probability vectors. More generally, a convex combination of tree outputs in a common convex set stays in that set. Verify majority votes, inverse transformations, ratios, and conditional quantiles separately under their own aggregation rules.

If the available trees vary by request, give absent trees zero weight. For $h_t$ defined at both inputs,

$$
H(x')-H(x)
=\sum_t\lambda_t(x)[h_t(x')-h_t(x)]
+\sum_t[\lambda_t(x')-\lambda_t(x)]h_t(x').
$$

Even with a nonnegative first term, the second can make the total change negative. For two trees returning constants 8 and 2, reducing the first tree's weight from 0.9 to 0.1 while keeping weights normalized lowers the prediction from 7.4 to 2.6. If a tree has no output at one endpoint, compare the actual predictions from each endpoint's available set. Apply the real fallback rule instead of filling missing leaf values with zeros. Weighting dynamically by leaf support, skipping empty leaves, and switching models at low support all require this check.

**Linked changes in raw inputs.** If a raw field $u$ increases and another input is $a/u$, recompute both columns from the same raw record. Holding the ratio fixed verifies only the first model coordinate. If every linked coordinate moves in its constrained direction and all intermediate inputs remain in the valid domain, coordinatewise comparisons establish the joint ordering. For statistical association without deterministic derivation, the guarantee with other coordinates fixed still holds, yet population averages can move in the opposite direction. Evaluate feasible changes to the inputs and stability across populations separately. In binary classification, a fixed nondecreasing calibration function preserves weak ordering of positive probabilities. Group-specific calibrators and thresholds require additional checks at switching points.

### 5.4 Verify path restrictions on raw fields

The four scikit-learn estimators in §1.2 lack a general parameter for restricting path interactions to arbitrary field groups. If every root-to-leaf path must use fields contained in a single allowed group, identify the set $D_j$ of raw fields behind each model coordinate $j$. Then traverse every tree used in prediction.

1. Start with an empty set. At a split on column $j$, update $U\leftarrow U\cup D_j$. Pass the updated set separately to each child.
2. If no permitted group $G$ satisfies $U\subseteq G$, record the tree, node, path, and newly added fields. You can stop that branch because descendants can only add dependencies.
3. Check category statistics, missingness tests, dynamic tree selection, references, and postprocessing separately. If the restriction concerns the final function, check whether aggregation reintroduces interactions.

For example, with permitted groups $\{A,B\}$ and $\{B,C\}$, a path using $A,B,C$ fails even though each adjacent pair is permissible. A single split on a statistic derived from $A,C$ also fails. To enforce a hard requirement, restrict the entire field group available to each tree in advance, use a tree builder supporting the restriction, or choose a constrained additive model. Still verify every tree before release. Replaying finite queries can reveal violations but cannot prove compliance of unvisited paths.
