# Diagnose forest cost and update behavior

Chapter VI · [§1–2](fit.md) · [§3](weights.md) · [§4–5](output.md) · [§6](quantiles.md) · [§7–8](stability.md) · **§9–10**

Separate the number of fitted trees from the work per prediction. Use §10.1 to choose the next change from the observed failure.

[9. Account for training, serving, and update costs](#9-account-for-training-serving-and-update-costs) · [10. Adjust the forest in response to observed failures and choose a procedure](#10-adjust-the-forest-in-response-to-observed-failures-and-choose-a-procedure)

Reported checks used scikit-learn 1.7.1, with separate 1.9.0 and XGBoost 3.2.0 comparisons where stated.

Random forest (RF). Extremely randomized trees (ET). Out-of-bag (OOB).

## 9. Account for training, serving, and update costs

### 9.1 Estimate memory from the number of possible leaves

For tree $t$, let $N_t$ count rows with positive weight at the root, $l$ denote minimum leaf size in rows, $f$ the minimum leaf weight fraction, $d$ the depth limit, and $L_{\max}$ the explicit limit on leaves. Assume positive total root weight and nonnegative row weights. Each split creates two children, and positive-weight rows belong to disjoint leaves. For a tree with at least one split,

$$
L_t\le\min\left\{\left\lfloor N_t/l\right\rfloor,\,
\left\lfloor 1/f\right\rfloor,\ 2^d,\ L_{\max}\right\},\qquad
J_t=2L_t-1.
$$

Here $L_t$ counts leaves and $J_t$ counts nodes. Omit terms with no limit and the fraction term when $f=0$. A tree with fewer than $l$ rows at its root still has one root leaf. The number of bootstrap draws cannot replace $N_t$ as a measure of actual support. Even when every bound is large, constant features, pure nodes, constraints, and the available split candidates may stop growth early.

For the single-output forests in §1.2, suppose each structural record takes $b_{\mathrm{node}}$ bytes per node and each node retains $K$ double-precision values. The combined node and value arrays take about $\sum_t J_t(b_{\mathrm{node}}+8K)$ bytes. Use $K=1$ for regression and the global class count for classification. Read `dtype.itemsize` and `nbytes` from the arrays in the [serialized state of `Tree`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_tree.pyx#L805-L851) to measure actual storage. Even a pure node retains a dense class axis. Also count estimator objects, input transformations, class mappings, parallel buffers, and the leaf index from §6. If a service holds the old and new versions during a switch, measure peak memory while both are resident.

**How much can storing predictions only at leaves save?** In scikit-learn 1.7.1, even internal nodes retain all $K$ values. In a binary tree with $L$ leaves, a dedicated prediction engine that preserves the structural records and removes only internal node values saves $8K(L-1)$ bytes. The ratio of original value array size to leaf-only size is $2-1/L$. Since the model also retains structural records, the fraction saved relative to both arrays together is

$$
\frac{8K(L-1)}{(2L-1)(b_{\mathrm{node}}+8K)}.
$$

In the ten-class check in §8, structure occupied 64 bytes per node and values occupied 80. For very large leaf counts, the fraction approaches $40/144\approx27.8\%$. Under the original layout, 256 trees with 100,000 leaves each would need about 6.87 gibibytes (GiB) for these two arrays alone. This estimate depends on actual leaf counts, which training row counts alone cannot determine. If conversion changes the structure, precision, or pointer layout, measure the exported model directly. Retain the complete training object for diagnosis.

**Reported implementation check. The cost of smaller trees in predictive quality.** The check used the split, six seeds, and measurement procedures from §8.3 with 256 ET trees and 8 candidate columns per node. It counted all node and value arrays after reload. The table gives median node count and memory and mean $C_B$ and $L_B$ across the six runs. The first six rows use all training rows, changing only the listed parameter relative to the first row. The final pair compares draw counts with replacement.

| Growth or sampling setting | Total nodes | Arrays (MiB) | Shared error $C_B$ | Forest loss $L_B$ |
|---|---:|---:|---:|---:|
| All rows, unlimited depth and leaves, minimum leaf size 1 | 175 420 | 24.09 | 0.10197 | 0.10332 |
| `max_leaf_nodes=213` | 108 800 | 14.94 | 0.12303 | 0.12418 |
| `max_leaf_nodes=128` | 65 280 | 8.96 | 0.15562 | 0.15659 |
| `max_depth=10` | 124 102 | 17.04 | 0.12583 | 0.12699 |
| `ccp_alpha=0.001` | 105 792 | 14.53 | 0.11851 | 0.11962 |
| `min_samples_leaf=3` | 107 654 | 14.78 | 0.14447 | 0.14543 |
| With replacement, `max_samples=None` | 127 745 | 17.54 | 0.12610 | 0.12765 |
| With replacement, `max_samples=0.5` | 88 702 | 12.18 | 0.15356 | 0.15531 |

If $M$ bytes are reserved for these two arrays and all trees share a leaf limit, substitute $J_t=2L_t-1$ into the memory formula. The following cap ensures the arrays fit within budget under the assumed layout.

$$
L_{\max}=\left\lfloor\frac12\left(1+\frac{M}{B(b_{\mathrm{node}}+8K)}\right)\right\rfloor .
$$

In this layout, 15 MiB allows at most 213 leaves per tree. The arrays together occupied 14.94 MiB in the check. A result below 2 leaves no feasible `max_leaf_nodes` setting that allows every tree one split within budget. Reserve memory for other resident objects separately. Cost-complexity pruning and a higher minimum leaf size also reduced storage to about 15 MiB here. Pruning yielded lower shared error. Pruning uses the improvement in loss achieved by existing subtrees, whereas a minimum leaf size eliminates candidates before splitting. If peak training memory is limited, post-pruning may still require a large initial tree. First derive a feasible `max_leaf_nodes` from the budget, then check the cost of long paths using `max_depth`. Fewer draws per tree also change rare-class coverage and leaf support, so repeat the checks in §3 and §7. If candidate counts can change, include the 64-tree alternative in §8.4.

**Training time.** Consider dense numerical inputs, fixed class count, and a criterion supporting incremental statistics. At a node with $u$ active rows and $k'$ nonconstant columns actually examined, RF sorting and candidate scans cost approximately $O(k'u\log u)$. ET typically uses linear scans for extrema and random splits, costing about $O(k'u)$. These estimates cover the main work in the [sorting splitter](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_splitter.pyx#L373-L456) and [random partitioning implementation](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/tree/_splitter.pyx#L644-L737). Sum across nodes and trees, then account for generating sample indices, counting multiplicities, and filtering zero-weight rows per tree. Many constant columns, sparse conversions, repeated weighted median updates, and imbalanced trees can all change runtime. ET can be cheaper per candidate yet produce more nodes. For the two forests in §8.4 with replacement and 8 candidate columns, ET trained faster but needed larger arrays.

**Test histograms separately when sorting dominates.** After mapping continuous values to bins, accumulate statistics for selected rows by bin at each node, then scan candidate boundaries between occupied bins for each column. The total bins scanned cannot exceed the sum of bin counts across candidate columns. Building histograms still requires processing the data reaching the node. Measure the training matrix, concurrent histogram buffers, and saved trees separately. For example, LightGBM 4.6.0 [can store feature bin indices in a single byte with `max_bin=255`](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/include/LightGBM/config.h#L674-L679). Reducing 255 to 127 can shorten histograms while leaving the index at one byte. For highly sparse fields, include sparse indices and peak memory during format conversion. See [Chapter V §4.4](../boosting/partitions.md#44-distinguish-insufficient-bins-insufficient-support-and-active-constraints) on how binning interacts with constraints in histogram-based boosted trees.

**Reported implementation check. Bin count and saved model size.** The check retained the XGBoost 3.2.0 numerical settings in §4.5, changed the input to consecutive integers 0 through 15, used labels $\mathbf 1\{x\ge3\}$, and added `monotone_constraints=(1,)`. For `max_bin` values 2, 4, and 16, all three trees within each setting shared a root threshold, respectively 8, 4, and 3. Raw inputs followed the left branch for $x<T$, with 3, 1, and 0 training errors. All three probability functions were nondecreasing. The underlying model's `save_raw(raw_format="ubj")` returned 3,100 bytes in every case. Fewer bins changed the available boundaries without reducing node counts in these trees. When [monotonicity further restricts candidates](https://xgboost.readthedocs.io/en/release_3.2.0/tutorials/monotonic.html), increase resolution for the key columns and inspect the thresholds before adding trees.

### 9.2 Separate single-request latency from batch throughput

For a request $x$, let $d_t(x)$ be the number of internal nodes visited in tree $t$. Single-output regression takes about $\sum_t d_t(x)$ feature reads and comparisons, plus aggregation of $B$ numbers. Dense multiclass probabilities also require reading and adding about $BK$ components. Forest size determines the number of trees visited for full evaluation, and the depth distribution determines how many nodes are traversed. If Python scheduling or feature reads dominate, reducing leaf count may have little proportional effect on latency. For quantile serving, include response retrieval, weighting, sorting, and fallback time.

**Reported implementation check. Batch and individual calls on the same model design.** The study used ET from §8 on all rows with 16 candidate columns, minimum leaf size 1, and seed 0. It started separate processes for 64 and 256 trees. After fitting, it saved with `pickle` protocol 5 and reloaded the model. It predicted probabilities for the entire batch, warmed up using the first 12 rows, then issued 450 sequential single-row requests, timing the local `predict_proba` call. The study read macOS `ru_maxrss` before fitting and immediately afterward to measure peak process memory. The 95th percentile (P95) below is the empirical quantile of the 450 sequential calls.

| Trees | Peak before fit (MiB) | Peak after fit (MiB) | Serialized size (MiB) | Median per row (milliseconds) | P95 per row (milliseconds) |
|---|---:|---:|---:|---:|---:|
| 64 | 148.48 | 150.27 | 4.64 | 0.792 | 0.836 |
| 256 | 147.22 | 167.08 | 18.36 | 3.069 | 3.249 |

Peak process memory includes the interpreter, dependencies, and data. The difference between two high-water marks cannot establish resident model size. In §8.4 the median batch time over six seeds for 256 trees was about 10.14 milliseconds, or about 0.023 milliseconds per row after division by 450. Each individual request still incurs its own input checks, scheduling, and accumulation costs. The two measurements use different units of repetition. Neither includes production concurrency, queues, remote reads, or network round trips.

Before deployment, measure end-to-end latency quantiles under the intended concurrency, batch size distribution, thread limits, and input mix. Account jointly for outer training parallelism, forest `n_jobs`, and service worker count. If parallelism improves throughput but worsens single-request tail latency, inspect queues, memory bandwidth, and worker contention. Measure P95 on complete requests. Summing stage-specific P95 values cannot recover it in general.

### 9.3 Verify saved, exported, and reloaded models

[Guillame-Bert et al. (2023, §3.7)](https://doi.org/10.1145/3580305.3599933) describe how Google's Yggdrasil Decision Forests separates models from inference engines, selects an engine according to model structure and hardware, and compiles the model. Conversion can be lossy. Even after the original model passes its checks, evaluate the compiled artifact separately. If a target format cannot represent missing-value routing, class order, or the additional distribution index, retain a runtime that can represent that state or release the relevant logic as explicit components.

| Deliverable | Minimum information to retain | Checks after reload or conversion |
|---|---|---|
| Inputs and model | Original units, column order, vocabulary, imputation, precision, tree structure, leaf values, and versions | Trace nodes as in §4.1. Also test the first missing value, unseen levels, implicit zeros, and inputs on both sides of thresholds. |
| Classification and actions | Internal and external class mappings, positive class, probability processing, calibrator, and threshold or cost matrix | Preserve the right columns even when a tree lacks a class. Replay exact ties, near ties, and decisions at boundaries. |
| Conditional distribution | Responses, sources of leaf observations, multiplicities, meaning of sampling and weights, and quantile convention | For unequal leaf sizes, recompute total mass and verify that it is one. Check the mean, quantiles, support, and fallback. |
| Retraining and evaluation | Row identities, training cutoff, label version, sampling records per tree, configuration, and seeds | Check representative in-bag multiplicities, OOB sets, and validation denominators for changes caused by row order or library version. |

When checking tree by tree, locate the first difference in branch direction or leaf index. If the new runtime reorders nodes, compare path conditions and returned values after mapping between layouts. Changes in floating-point accumulation order can introduce small errors. Specify absolute and relative tolerances in advance and separately require agreement on actions and hard constraints. Even a tiny probability difference can push a borderline request across a threshold.

The same-environment save and reload checks in this chapter establish recovery only for the specified objects in that environment. The [scikit-learn persistence guide](https://scikit-learn.org/1.7/model_persistence.html) notes that `pickle`-based loading can execute code. Load only files from trusted sources whose integrity you have verified. Cross-version loading is unsupported. For upgrades, retain reproducible training inputs and procedures. Refit and replay in the respective environments. Successfully opening an old object alone cannot establish compatibility.

### 9.4 Decide separately whether to add trees and whether to update the data

The [`warm_start=True` implementation](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_forest.py#L451-L508) keeps existing trees and grows the additional number requested. When inputs, row order, weights, growth parameters, and integer seed stay fixed, adding trees can test forest size. The reported check used the four input rows and continuous responses from the clipping example in §5.2, removed the monotonicity constraint, and used default growth settings. For both RF and ET, increasing 8 trees to 32 produced the same matrix of training leaf indices and predictions as fitting 32 trees once with the same seed. The check covers only the unchanged training task. It gives no evidence on updating the data.

When $B_0$ old trees come from one training window and $B_1$ new trees from another, equal tree weights yield

$$
\frac{B_0}{B_0+B_1}\bar h_{\mathrm{old}}(x)+
\frac{B_1}{B_0+B_1}\bar h_{\mathrm{new}}(x).
$$

The old trees retain their boundaries, leaf values, classes, and the meanings of fields at training time. If inputs or classes no longer align across the two sets of trees, the expression may lack a common scale. For routine updates, reconstruct the inputs and forest at the new cutoff. Reevaluate calibration, the distribution index, and fallback. If mixing old and new windows is necessary, make each window's weight explicit and validate the entire procedure on subsequent periods. As §7.3 shows, reusing trees after changing sampling parameters can also distort OOB indices.

Measure update time from label availability. Time processing, fitting, index construction, calibration, acceptance checks, and switchover separately. When predictions need recent observations and full retraining exceeds the allowed delay, compare a neighbor method whose reference set can be updated in time. Retain the entire prior version of the input transformations, forest, calibration, and fallback state so that rollback restores all components together.

## 10. Adjust the forest in response to observed failures and choose a procedure

### 10.1 Locate the first discrepancy

Keep a fully reproducible reference procedure before tuning. Each comparison below targets one mechanism at a time. Candidate feature count, sample size, and node size interact. [Probst, Wright, and Boulesteix (2019)](https://doi.org/10.1002/widm.1301) discuss these forest hyperparameters and can help guide the choice of comparisons. The multipliers below limit the size of the trial. The task determines minimum acceptable support and maximum cost.

| Observation | Check first | First comparison | When to change direction |
|---|---|---|---|
| Most trees stop at the root or first level. | Positive-weight rows, constants, feasible thresholds, zero gain, and unit scaling | Hold rows and columns reaching the node fixed. Compare optimized and random thresholds. Separately relax a support or gain threshold if too restrictive. | Revisit data and features if critical groups lack independent observations or have indistinguishable representations. |
| A few strong fields are often absent and individual trees make large errors. | Candidate count, columns per expanded field, and paths near the root | Double $k$ up to $p$. Hold sampling fixed and compare $A_B$, $C_B$, and fitting cost. | If shared error or loss in critical groups increases, restore the smaller candidate set and examine substitute fields. |
| Paths are similar and trees repeatedly fail on the same difficult cases. | Whether errors cluster by entity, period, or proxy variable | In regression, reduce candidates from all columns to about $p/3$. Alternatively change just the sample size or just the threshold method. | If $C_B$ fails to decline while $A_B$ rises, stop increasing randomness. Compare targeted residual correction or boosted trees. |
| Small leaves are common and probabilities jump across seeds. | Distinct original rows, weight concentration, and independent positive examples | Increase minimum leaf size from 1 to 3, then double as support requirements warrant. Hold everything else fixed. | If variation falls but shared error rises substantially, keep the finer partitions and test more trees or probability smoothing separately. |
| Many trees never see the rare class. | Inclusion probabilities, class weights per tree, and distinct entities covered per class | Separate reweighting under fixed sampling from explicit stratified sampling. Reserve a separate set for evaluating probabilities in the target population. | If the training sample itself lacks target events, flag insufficient evidence and use the fallback. |
| The mean is adequate but tail estimates show systematic group differences in error. | Whether partitions capture scale changes, which responses leaves retain, and observations strictly exceeding the estimated quantile | At the same level, compare a distributional forest, a forest splitting for quantiles, and direct quantile regression. | If support is adequate and results still fail to improve, choose by quantile loss, group coverage, and serving budget. |
| OOB performance is good but a temporal holdout is poor. | Label use in encoding or sampling, repeated entities, future information, and previous selection | At the same validation time, refit all upstream steps within each fold and score with the full forest. | If isolation removes the gap, correct the evaluation procedure. Otherwise check period shifts and extrapolation. |
| Fitting times out or the model exceeds memory limits. | Measure binning, splitting, node arrays, and value arrays separately. Check the actual version's absolute-error implementation. | Derive a leaf budget as in §9.1. Compare leaf limits, pruning, and fewer trees at the same budget. | If compression increases shared error and validation quality is inadequate, change partitions or compare other model families. |
| A few actions change after reload. | Near-threshold requests, missing values, precision, class mappings, ties, and calibration | Starting from raw inputs, find the first difference tree by tree. Check leaf values and aggregation order. | Restore the accepted version if hard constraints or action agreement checks fail. |

### 10.2 Record the conclusions of a review

| Decision | Evidence a reviewer should be able to check immediately |
|---|---|
| Required output and alternatives | Explain what one row represents, when its inputs become available, and the delivered unit or positive class. Specify which independently evaluated loss and resource limits determine the choice. |
| Sampling and splitting | Starting from an original row index, recover its draw count, class weight, positive-weight row counts at the nodes, gain, and leaf value. Explain why available thresholds preserve critical distinctions. |
| Aggregation and constraints | Reconstruct a request's path and prediction, including at least one error-prone boundary. Identify where each constraint holds and which transformations and fallbacks still need separate checks. |
| OOB and independent evidence | Show how one uncovered row is handled, list each score's denominator, and explain which components, entities, and future observations were held separate. |
| Tree count and alternatives | Compare adding trees and changing partitions on the same requests. Report loss, stability, critical group results, memory, and measured latency. Identify the evidence for stopping or switching. |
| Release and retraining | Recompute an output from saved state. Explain which updates require rebuilding trees or the distribution index, what triggers fallback, and which objects must be restored together on rollback. |

**Retain the current forest** when you can reconstruct the output, hard constraints pass, quality and stability meet requirements, and evidence for switching at comparable cost is insufficient. **Add trees** when the remaining random variation or expected improvement justifies the extra cost. **Change partitions** when the forest is large enough to give stable predictions but errors still concentrate on the same requests. If available information cannot distinguish those requests, the task needs a trend beyond the training range, or the target requires information the leaves do not retain, change the representation, estimation method, or fallback strategy.

For prediction targets, losses, and corrections after sampling, see [Chapter II](../targets/estimand.md). [Chapter III](../inputs/availability.md) covers model inputs and constraints on raw fields. [Chapter IV](../linear/fit.md) and [Chapter V](../boosting/updates.md) describe regularized linear models and gradient-boosted trees as alternatives. [Chapter VII](../neighbors/reference.md) covers reference sets that satisfy timing and entity requirements. [Chapter X](../fitting/selection.md) covers fitting, selection, refitting, and updates. [Chapter XI](../predictions/recover.md) addresses output transformations, calibration, and actions. [Chapter XII](../diagnosis/triage.md) covers diagnosis of fitted models.
