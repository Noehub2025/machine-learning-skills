# Configure LightGBM

Chapter V · [§1–3](updates.md) · [§4](partitions.md) · [§5](histogram.md) · [§6](xgboost.md) · **§7** · [§8](catboost.md) · [§9–10](delivery.md)

Start with §7.1. Identify which leaves can still split before increasing their number. Check the offset and the saved iteration at prediction.

Central processing unit (CPU).

## 7. Configure leaf-wise growth, support and score reconstruction in LightGBM

### 7.1 Decide which leaves warrant further splitting

This section covers the native Python interface `lightgbm.train` in LightGBM 4.6.0 on a single CPU with `tree_learner="serial"`, `boosting="gbdt"` and floating-point gradient histograms. The evidence comes from that version's source and documentation, with additional C++ function checks of initialization, derivatives and weighted medians in §7.2.

[Leaf-wise growth](https://lightgbm.readthedocs.io/en/v4.6.0/Parameters-Tuning.html#tune-parameters-for-the-leaf-wise-best-first-tree) selects the best candidate in each leaf and then the feasible split with greatest gain across the tree. With $L=31$ leaves, a path can still take 30 comparisons. A depth cap $d$ gives $L\le\min(\texttt{num\_leaves},2^d)$. Depth bounds one path. Leaf count limits distinct regions. Converting depth to the leaf count of a full tree cannot prevent growth from concentrating on a few observations.

**Starting configuration.** For a medium-sized table with approximately uniform weights, start with constant leaves, all rows and columns, and the objective matching the output. Try `num_leaves=31`, `max_depth=8`, `min_data_in_leaf=20`, `min_sum_hessian_in_leaf=0.001`, `max_bin=255` and `learning_rate=0.05`. With a separate stopping set, start with a cap of 1,000 rounds and patience of 50. For small samples try 7 or 15 leaves. For rare outcomes check independent events per leaf before lowering thresholds.

| Observation | First comparison | Interpretation |
|---|---|---|
| Training improves while validation deterioration concentrates on deep paths | Reduce `max_depth` at fixed leaf cap, or raise support requirements separately. | Inspect actual rows, entities, curvature and variability per leaf. Recheck inputs in affected regions if shallower paths do not help. |
| Trees repeatedly reach the cap and training and validation share local residual patterns | Compare 31 and 63 leaves with depth and support fixed. | Keep more leaves only for independent gains at acceptable prediction cost. |
| Splitting stops well below the cap | Check bins, fields, child support, gain thresholds and constraints separately. | More leaves cannot help without a feasible split of positive gain. |

### 7.2 Check how leaves are estimated before changing regularization

Let $F_i$ be the current raw score, $w_i$ the row weight and $G,H$ the weighted derivative sums. The objective determines both histogram contents and leaf updates.

| Objective | Split statistics and leaf estimates | Separate check |
|---|---|---|
| [`regression`](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/objective/regression_objective.hpp#L127-L142) | Accumulates $w_i(F_i-y_i)$ and $w_i$. An unpenalized constant leaf gives the weighted mean residual. | Compare total weight with the penalty scale. |
| [`binary`](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/objective/binary_objective.hpp#L90-L163), `sigmoid=1` | Effective weights multiply $p_i-y_i$ and $p_i(1-p_i)$, with $p_i=1/(1+\exp(-F_i))$. | `scale_pos_weight` multiplies the derivatives for positive-class rows. Automatic initial prevalence uses dataset weights alone. Moving a multiplier into row weights can change the first round. |
| [`multiclass`](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/objective/multiclass_objective.hpp#L86-L128) | $K$ trees per round with diagonal approximation $w_iKp_{ik}(1-p_{ik})/(K-1)$ for class $k$ | Select by round. Check class scores and softmax probabilities. |
| [`regression_l1`](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/objective/regression_objective.hpp#L217-L279) and [`quantile`](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/objective/regression_objective.hpp#L493-L565) | Gradients $w_i\operatorname{sign}(F_i-y_i)$ and $w_i(\mathbf1\{F_i\ge y_i\}-\alpha)$, respectively, with curvature $w_i$. Recompute the median or `alpha` percentile of $y_i-F_i$ after partitioning, then apply shrinkage. | Penalties affect splits. Inspect the percentile routine separately to recover final values. |

**Source-level check of weight placement.** With `sigmoid=1` and labels $(0,1)$, compare row weights $(2,1)$ and `scale_pos_weight=2` with $(2,2)$ and `scale_pos_weight=1`. At identical scores, both use effective weights $(2,2)$. With automatic initialization and no `init_score`, prevalence starts at $1/3$ and $1/2$, hence raw scores $-\log 2$ and 0. First gradient sums are $-2/3$ and 0, curvature sums $8/9$ and 1. Single-machine calls to [`BoostFromScore` and `GetGradients`](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/objective/binary_objective.hpp#L90-L165) matched these values within $10^{-6}$ absolute tolerance. Fix initial scores to compare derivatives. Retain each initialization rule to compare delivered procedures and test population probabilities.

**Gain units.** For ordinary numerical cuts without monotonicity, path smoothing, clipping or additional structural or feature penalties, write $S=\operatorname{sign}(G)\max(\lvert G\rvert-\lambda_1,0)$ with penalties `lambda_l1` and `lambda_l2`. If $H+\lambda_2>0$, the [constant leaf proposal and score](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/treelearner/feature_histogram.hpp#L711-L826) are

$$
u=-\frac{S}{H+\lambda_2},\qquad Q=\frac{S^2}{H+\lambda_2}.
$$

[Split gain](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/treelearner/feature_histogram.hpp#L198-L207) is the sum of child scores less the parent score. It must strictly exceed `min_gain_to_split`. Gain is twice the decrease in a quadratic approximation with factor $1/2$. For weights scaled by $c>0$ with initial scores, bins and sample fixed, scaling both penalties by $c$ preserves $u$ and multiplies $Q$ by $c$. Scale gain and curvature thresholds accordingly.

**Approximate row counts.** In a [numerical histogram scan](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/treelearner/feature_histogram.hpp#L843-L914), a parent with $n$ rows and curvature $H>0$ can assign a bin with curvature $H_b$ the count $\operatorname{round}(nH_b/H)$ before accumulating across bins. With $n=100$ and $H_b/H=0.2$, five high-weight rows can count as 20. A global weight multiplier does not require rescaling `min_data_in_leaf`. For a hard minimum, recount actual training rows in the resulting leaves.

**Source-level check of weighted percentiles.** For $(1,3,9)$ with weights $(2,2,2)$ the unique absolute-loss optimum is 3. In [`WeightedPercentileFun` in 4.6.0](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/objective/regression_objective.hpp#L50-L88), cumulative weights are $(2,4,6)$ with midpoint 3. The branch interpolates to $1+(3-4)(3-1)/(6-4)=0$, below the minimum. The [initial and leaf update functions](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/objective/regression_objective.hpp#L236-L282) for `regression_l1` used these values as single-precision responses and double-precision residuals respectively, with no sampling and the original order within one leaf.

| Common row weight | `BoostFromScore` | `RenewTreeOutput` | Unpenalized optimum |
|---:|---:|---:|---:|
| 0.5 | 3 | 3 | 3 |
| 1 | 0 | 0 | 3 |
| 2 | 0 | 0 | 3 |

At 0.5 the cumulative increment falls below 1 and the function returns the right observation. **Uniform weight scaling can change even the initial value here.** Test initialization with fixed inputs, then leaf values with fixed residuals. A complete run can combine both effects. The project merged a [subsequent correction](https://github.com/lightgbm-org/LightGBM/pull/7224). Check range, interpolation and original loss against the actual build. Remaining within range does not prove optimality. For an exact empirical quantile check the inequalities in §3.2.

### 7.3 Adjust binning, sparse storage and sampling separately

**Rebuild the dataset when required.** Construct bins on eligible training rows within each fold and supply the training data as [`reference`](https://lightgbm.readthedocs.io/en/v4.6.0/pythonapi/lightgbm.Dataset.html) for validation. Rebuild `Dataset` from raw inputs after changes to `max_bin`, `min_data_in_bin`, `bin_construct_sample_cnt` or category declarations. The default [`feature_pre_filter=true`](https://lightgbm.readthedocs.io/en/v4.6.0/Parameters.html#feature_pre_filter) may remove fields under the original `min_data_in_leaf`. To try lower thresholds, rebuild or disable prefiltering before first construction and measure the extra cost.

**Separate construction from scanning.** [Sparse histograms and histogram subtraction](https://lightgbm.readthedocs.io/en/v4.6.0/Features.html) reduce accumulation and reconstruction work. With the parent cached, build the smaller child's histogram and subtract bin by bin for the other. Sparse fields can accumulate nonzero entries and recover the default bin. Candidate search still scans available bins. Fewer sampled rows may save little when numerous sparse columns dominate scans. Compare round time, active fields, total bins and cache use.

Missing thresholds can reflect coarse bins or rare values absent from the binning sample. Enlarge the sample first at fixed bin count, then raise `max_bin_by_feature` selectively. Check available bins, actual cuts and regional error. Revert if cost rises without better accuracy. Account for initial construction separately. Under memory pressure compare [`force_col_wise=true`](https://lightgbm.readthedocs.io/en/v4.6.0/Parameters.html#force_col_wise) with row-wise construction. The `histogram_pool_size` limit in megabytes covers historical histograms. Process peaks also include inputs, bins, gradients and thread buffers.

**Introduce randomness separately.** From all rows and columns, try `bagging_fraction=0.8` with `bagging_freq=1`. At frequency 0 the fraction alone is inactive. For many redundant fields try `feature_fraction=0.8` separately. Use common validation requests and check rare levels and high-weight observations across seeds. Record binning and sampling seeds, threads and build. On CPU, pair `deterministic=true` with a fixed histogram direction for replay.

**Isolate acceleration mechanisms.** Exclusive feature bundling (EFB) combines sparse columns that rarely activate together, reducing separate histogram builds. Rebuild the dataset to compare `enable_bundle` settings. Gradient-based one-side sampling (GOSS) changes which rows enter tree construction. Disable ordinary bagging with `data_sample_strategy="goss"`. The [4.6.0 implementation](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/boosting/goss.hpp#L30-L157) starts with roughly $1/\eta$ rounds without this sampling. Within processing blocks it then ranks by $\sum_k\lvert g_{ik}h_{ik}\rvert$, retains high values and samples the rest with amplified gradients and curvatures for selected rows. Class weights can affect both selection and contributions. Inspect rounds after warm-up and use the actual ranking statistic.

[Ke et al. (2017, §5.1, Tables 1–3)](https://proceedings.neurips.cc/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf) reported 6.07, 0.71 and 0.28 seconds per round without either acceleration, with EFB and with both, on sparse Allstate classification data with about 12 million rows and 4,228 fields using 16 CPU threads. The first and last configurations both achieved about 0.6093 test area under the receiver operating characteristic curve. Measure these gains separately on similar inputs. Time to target quality remains project-specific.

### 7.4 Check categorical partitions, permitted paths and linear leaves

**Group categories within a node.** Use stable nonnegative integers under the [categorical and missing-value conventions](https://lightgbm.readthedocs.io/en/v4.6.0/Advanced-Topics.html). Negative codes denote missing values. Absent sparse entries default to zero. With `zero_as_missing=true`, both explicit and implicit zeros denote missingness. The [Python interface](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/python-package/lightgbm/basic.py#L844-L860) aligns pandas categories to training levels, potentially mapping new levels to missing. Test unseen integer codes separately. At [category subset splits](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/include/LightGBM/tree.h#L374-L390), missing codes and those outside the left set go right.

With at most `max_cat_to_onehot` bins, search can test each level against the rest. In [grouped search](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/treelearner/feature_histogram.cpp#L179-L301), `cat_smooth` affects eligibility and the ordering statistic $G_b/(H_b+\texttt{cat\_smooth})$. Search proceeds from both ends, subject to `max_cat_threshold` and `min_data_per_group` among other limits. The penalty `cat_l2` applies to grouped splits. For unstable grouping of rare levels, check support and ordering first. Global weight scaling can change this ordering, limiting transfer of the numerical split calculation.

**Constraints.** Set `monotone_constraints` in final column order for numerical inputs. If `basic` restricts later splits excessively, compare `intermediate` or `advanced`. Both [revert to `basic`](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/io/config.cpp#L443-L453) with a warning under distributed training or `feature_fraction_bynode` other than 1 in this release. The [training interface rejects nonempty monotonic constraints](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/boosting/gbdt.cpp#L93-L99) for built-in absolute and quantile objectives with leaf reestimation. For two hard requirements select another fit supporting both.

With `interaction_constraints=[[0,1],[1,2]]`, [node generation](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/treelearner/col_sampler.hpp#L92-L126) extends a path only through groups containing all used fields. After $0\to1$, 2 is excluded. The root can use the union of declared groups. Add `[3]` to permit field 3 alone. Verify paths against the raw dependencies of derived features.

Multiclass fitting [builds separate class trees](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/boosting/gbdt.cpp#L386-L404) and [applies softmax](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/objective/multiclass_objective.hpp#L132-L149). Check target-class probability independently of component constraints (§6.3).

**When to test `linear_tree=true`.** Consider piecewise linear models such as those of [Shi, Li and Li (2019, preprint v3)](https://arxiv.org/abs/1802.05640) if continuous trends persist within regions and deeper constant trees are costly. Under the [4.6.0 specification](https://lightgbm.readthedocs.io/en/v4.6.0/Parameters.html#linear_tree), the first tree uses constant leaves and later leaves can use numerical features on their branches. Align scales, check local sample support and collinearity, and tune [`linear_lambda` for local slopes](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/treelearner/linear_tree_learner.cpp#L327-L356) separately. Keep `zero_as_missing=false` and avoid `regression_l1`.

Monotonic settings constrain splits without guaranteeing slope signs. Hold other fields fixed and merge all cuts along the raw variable. Inspect the total slope in each interval and both limits and the actual value at each boundary. Recompute dependent columns and include their effects. [A missing value required by a linear term](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/include/LightGBM/tree.h#L587-L606) triggers the leaf constant instead. Verify this path separately. Retain a structurally guaranteed method if verification cannot cover the full required domain.

### 7.5 Reconstruct offsets, stopping records and saved rounds

**Initialization.** Without per-row scores, training from scratch with `boost_from_average` uses an [objective-specific start](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/boosting/gbdt.cpp#L319-L352). [Constant-leaf storage](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/boosting/gbdt.cpp#L406-L430) incorporates shrinkage and any automatic first-round intercept. Supplying [`init_score`](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/src/boosting/score_updater.hpp#L33-L45) replaces automatic initialization. Supply and align scores separately for each validation set. Shared binning cannot supply offsets.

With per-row offset $o_i$, obtain tree scores $T_i$ via `Booster.predict(X, raw_score=True)` and invert the link at $o_i+T_i$. Under a log link, $o_i=\log 2$ and $T_i=\log 3$ must yield 6. Replay after reload. Adding an automatic intercept again would double count it.

**Rounds.** Specify the cap once. Settings in `params` [override `num_boost_round`](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/python-package/lightgbm/engine.py#L53-L78). Prefer one eligible stopping set in `valid_sets` and one explicit metric. With several metrics, `early_stopping(50, first_metric_only=True)` restricts metrics but [still checks multiple validation sets](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/python-package/lightgbm/callback.py#L410-L437). [This callback does not support `dart`](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/python-package/lightgbm/callback.py#L327-L334).

A positive `best_iteration` from [native training](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/python-package/lightgbm/engine.py#L338-L351) already counts $B$ rounds. With `keep_training_booster=False`, serialization may already restrict the returned model to the best prefix. Check `current_iteration()`. To retain all rounds through stopping, use `keep_training_booster=True` and save separately with `save_model(path, num_iteration=-1)`. Specify `start_iteration=0, num_iteration=B` for both [prediction and saving](https://lightgbm.readthedocs.io/en/v4.6.0/pythonapi/lightgbm.Booster.html). Without a positive best count, use the external selection record. Compare raw and final predictions after reload and save preprocessing, offsets and selected rounds separately.
