# Configure XGBoost

Chapter V · [§1–3](updates.md) · [§4](partitions.md) · [§5](histogram.md) · **§6** · [§7](lightgbm.md) · [§8](catboost.md) · [§9–10](delivery.md)

For input storage or missing markers, use [Chapter III §4.2](../inputs/encoding.md#42-numerically-identical-sparse-matrices-can-convey-different-information). For a new fit use §6.1. For changes in loss or leaf penalties use §6.2. For path restrictions use §6.4. Check margins, rounds and saved state in §6.5.

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0. Checks of XGBoost 3.4.0, LightGBM 4.6.0 and CatBoost 1.2.8 cover selected source computations only.

Central processing unit (CPU). JavaScript Object Notation (JSON). Universal Binary JavaScript Object Notation (UBJSON).

## 6. Configure XGBoost and verify splits, leaves and prediction rounds

### 6.1 Identify limits on growth from a histogram baseline

The following applies to XGBoost 3.2.0 through Python on a single CPU with `booster="gbtree"`, `tree_method="hist"` and `num_parallel_tree=1`. Each round fits one scalar-leaf tree per output. Manual links refer to the 3.2 branch. Source links identify the patch release. Recheck behavior for other execution modes.

**Starting settings.** For conditional means consider `reg:squarederror`, for binary probabilities `binary:logistic` and for mutually exclusive classes `multi:softprob` with explicit class count and column order. See §6.2 for absolute and quantile loss. The following trials assume ordinary tabular data with mean weight near one. Reduce per-tree cost first if even a single round exceeds budget.

| Control | Starting choice | Next comparison |
|---|---|---|
| Growth and size | `grow_policy="depthwise"`, `max_depth=4` for at most 16 leaves and few consecutive conditional splits | For localized underfitting compare `grow_policy="lossguide"`, `max_leaves=16`, `max_depth=8`. This favors the highest gain. Measure path lengths, local support and prediction cost. |
| Binning and sampling | `max_bin=256`, `subsample=1`, `colsample_bytree=1` to inspect all rows and fields | Check missing thresholds under constraints. If validation deteriorates as training improves, try 0.8 separately for uniform row or per-tree column sampling. Level and node sampling further restrict candidates. |
| Support and penalties | `min_child_weight=1`, `reg_lambda=1`, `reg_alpha=0`, `gamma=0` for a baseline with quadratic shrinkage | Check minimum child curvature, rows and sources. Raise minimum support or squared penalty separately for unstable leaves. For many tiny gains at full depth choose `gamma` from observed gain scales. |
| Rate and rounds | `eta=0.1`, up to 500 rounds and 30 rounds without improvement on an eligible validation metric | Extend the cap if still improving within budget. If the optimum passes in a few rounds, try `eta=0.05` with more rounds and reselect the stopping point. |

Under the [3.2 tree parameters](https://xgboost.readthedocs.io/en/release_3.2.0/parameter.html), check thresholds, [child weight on both sides](https://github.com/dmlc/xgboost/blob/v3.2.0/src/tree/hist/evaluate_splits.h#L104-L107), constraints, gain and [depth and leaf limits](https://github.com/dmlc/xgboost/blob/v3.2.0/src/tree/hist/expand_entry.h#L123-L137). If all cuts fail support, gain or constraint checks, raising the depth cap alone cannot help. A root alone can still produce a nonzero update.

For squared loss, unit curvature is 1. For binary cross-entropy the contribution is approximately $wp(1-p)$, where $w$ includes observation weight and positive-class `scale_pos_weight` when applicable. At $p=0.5$ with unit weights, four rows reach 1. More are needed near 0 or 1. The [binary objective](https://github.com/dmlc/xgboost/blob/v3.2.0/src/objective/regression_obj.cu#L174-L193) [floors the curvature](https://github.com/dmlc/xgboost/blob/v3.2.0/src/objective/regression_loss.h#L64-L77) before weighting. The [multiclass objective](https://github.com/dmlc/xgboost/blob/v3.2.0/src/objective/multiclass_obj.cu#L131-L139) uses $\max\{2wp_k(1-p_k),10^{-16}\}$. Identical thresholds exclude different regions across objectives and rounds.

**Reported gain check.** Set `min_child_weight=0.5` in §2.3 and vary `gamma`. Both children meet the threshold exactly. The quadratic decrease before complexity costs in [Chen and Guestrin (2016, Eq. 7)](https://arxiv.org/abs/1603.02754) is $2/3$. With no monotonicity restrictions, `reg_alpha=0` and `max_delta_step=0`, the [node score](https://github.com/dmlc/xgboost/blob/v3.2.0/src/tree/split_evaluator.h#L130-L148) is $G^2/(H+\lambda)$ and the [gain tested](https://github.com/dmlc/xgboost/blob/v3.2.0/src/tree/hist/evaluate_splits.h#L297-L324) is $4/3$. With `gamma=1` the fit split and stored $(-1/3,1/3)$. With 1.5 only the root remained.

**Bound a single update.** For ordinary scalar Newton leaves, `max_delta_step` $d=0$ disables clipping. With $d>0$, [clip the §2.1 value to $[-d,d]$](https://github.com/dmlc/xgboost/blob/v3.2.0/src/tree/param.h#L233-L262) before multiplying by $\eta$. The raw score then changes by at most $\eta d$ per tree. Reevaluate gain at the constrained values. Under extreme imbalance, large gradients in low-curvature leaves warrant comparing update size, log loss and calibration with and without clipping. Check any later leaf rewrite separately.

For `count:poisson`, the [default step limit is 0.7](https://github.com/dmlc/xgboost/blob/v3.2.0/src/learner.cc#L827-L832) and [working curvature](https://github.com/dmlc/xgboost/blob/v3.2.0/src/objective/regression_obj.cu#L436-L445) is $w_i\exp(F_i+d)$. Changing $d$ affects `cover`, eligibility and scores. With §3.1 notation, no penalty and sufficient support, the unclipped update is $(Y-M)/(M\exp d)$. Clipping limits amplification through the exponential link. Still check that cumulative scores remain finite.

**Reported single-leaf Poisson run.** Use $x=0$, `base_score=1` (initial $F=0$), unit weight, depth 1, no penalty, `min_child_weight=0` and one round. At learning rate 1, omitting $d$ matched specifying 0.7.

| $y$ | $d$ | `cover` | Unclipped update | Stored leaf | Predicted mean |
|---:|---:|---:|---:|---:|---:|
| 3 | 0 | 1 | 2 | 2 | 7.389056 |
| 3 | 0.7 | 2.013753 | 0.993171 | 0.7 | 2.013753 |
| 0 | 0 | 1 | $-1$ | $-1$ | 0.367879 |
| 0 | 0.7 | 2.013753 | $-0.496585$ | $-0.496585$ | 0.608605 |

The final row changed through curvature even without clipping. At learning rate 0.5 all stored leaves halved and `cover` stayed fixed. Reload reproduced raw scores and means.

### 6.2 Identify which parameters still control final leaves after a loss change

Let $d=\hat y-y$ now denote prediction error, $w$ observation weight and $\tau$ the quantile level. These single-machine scalar paths in 3.2.0 give the following updates before shrinkage. The squared-loss row assumes no extra constraints, absolute penalty or clipping.

| Objective | Gradient and working curvature for splits | Value after partitioning |
|---|---|---|
| [`reg:squarederror`](https://github.com/dmlc/xgboost/blob/v3.2.0/src/objective/regression_loss.h#L16-L23) | $wd$, $w$ | [Regularized solution](https://github.com/dmlc/xgboost/blob/v3.2.0/src/tree/param.h#L232-L244) $-G/(H+\lambda)$ |
| [`reg:absoluteerror`](https://github.com/dmlc/xgboost/blob/v3.2.0/src/objective/regression_obj.cu#L683-L705) | $w\,\operatorname{sign}(d)$, $w$ | [Median residual $-d$](https://github.com/dmlc/xgboost/blob/v3.2.0/src/objective/regression_obj.cu#L741-L751) |
| [`reg:quantileerror`](https://github.com/dmlc/xgboost/blob/v3.2.0/src/objective/quantile_obj.cu#L80-L94) | $w(\mathbf1\{d\ge0\}-\tau)$, $w$ | [Quantile of $-d$](https://github.com/dmlc/xgboost/blob/v3.2.0/src/objective/quantile_obj.cu#L163-L177) at `quantile_alpha` |

The last two substitute $w$ for the second derivative. At $d=0$, absolute loss uses zero and quantile loss follows the $d\ge0$ branch. Even at $\tau=0.5$, gradient and gain scales can differ. The CPU path [recomputes residual quantiles](https://github.com/dmlc/xgboost/blob/v3.2.0/src/objective/adaptive.cc#L146-L184), then [multiplies by the learning rate and writes leaves](https://github.com/dmlc/xgboost/blob/v3.2.0/src/objective/adaptive.h#L49-L76). Distributed summaries of local quantiles need not match the pooled quantile.

**Reported support and shrinkage checks.** These runs used `xgb.train`, `DMatrix`, one thread, `seed=0` and `float32` features, labels and explicit weights. Unless specified, use one round, depth 1, `max_bin=256`, `base_score=0`, `eta=1`, `min_child_weight=1`, both penalties and `gamma` zero, and full rows and columns. The checks examined trees with statistics and predictions before and after UBJSON reload.

For $x=0,1$, each with three rows, let the respective responses be $(-8,-3,-1)$ and $(1,3,8)$, each with weights $(1,3,1)$. Each child has `cover` 5. Set `min_child_weight=5`.

| Objective | Leaves at $\lambda=0$ | Leaves at $\lambda=5$ | Change in `gain` |
|---|---|---|---|
| Squared | $(-3.6,3.6)$ | $(-1.8,1.8)$ | $129.6\to64.8$ |
| Absolute | $(-3,3)$ | $(-3,3)$ | $10\to5$ |
| Quantile, 0.85 | $(-1,8)$ | $(-1,8)$ | $2.5\to1.04583$ |

At 5.01 no objective split. On the original partition, increasing $\lambda$ reduced the last two gains without shrinking the rewritten leaves. For direct shrinkage, restoring $\lambda=0$ and setting only `eta=0.5` halved stored leaves under all three objectives. Recheck round count after a rate change.

**Reported effect of unit weights.** In one leaf with $x=0$, $y=(1,3,9)$ and $\tau=0.6$, the value was about 5.4 without weights and 3 with $(1,1,1)$. The [3.2.0 quantile routine](https://github.com/dmlc/xgboost/blob/v3.2.0/src/common/stats.h#L37-L106) interpolates at one-based rank $(n+1)\tau=2.4$ without weights and takes the first cumulative weight reaching the threshold with weights. Total quantile losses were 4.88 and 4.40 respectively. Record weight handling and compare loss directly for small leaves.

### 6.3 Distinguish excluded cuts from violations after reestimation

For nondecreasing numerical effects, the [3.2.0 evaluator](https://github.com/dmlc/xgboost/blob/v3.2.0/src/tree/split_evaluator.h#L73-L110) bounds proposals by inherited intervals and rejects a larger left value. The midpoint gives the [left upper bound and right lower bound](https://github.com/dmlc/xgboost/blob/v3.2.0/src/tree/split_evaluator.h#L184-L200). Stored leaves must respect those bounds for the argument to hold.

**Reported comparison of three limits.** Fit $x=(0,1,2,3)$, $y=(0,6,-2,3)$ with squared loss and §6.2 settings. Rebuild bins and refit each time, changing only the listed settings.

| `max_bin` | `min_child_weight` | Nondecreasing | Partition and predictions |
|---|---|---|---|
| 2 | 1 | Yes | Root only, 1.75 |
| 2 | 1 | No | $x<2$, values 3 and 0.5 in violation |
| 4 | 1 | Yes | $x<1$, values 0 and $7/3$ |
| 4 | 2 | Yes | Both singleton extremes fail the support test. Only the root remains. |

Use row two for diagnosis only. More cuts enabled an ordered split in row three, but [finer bins](https://xgboost.readthedocs.io/en/release_3.2.0/tutorials/monotonic.html) cannot overcome poor support in row four. Check stability if one observation determines feasibility.

**Reported counterexample after a feasible split.** Set depth 1, `monotone_constraints="(1)"` and no weights. At $x=0$ take responses $(-1,-1,10,10,10)$ and at $x=1$ take $(-1,1,1,1,1)$. Starting at zero, absolute loss gives gradient sums $-1,-3$ with working curvature 5 on each side. The proposed updates 0.2 and 0.6 satisfy the constraint. Median reestimation gives 10 and 1.

Both absolute and median quantile losses produced $(10,1)$ after reload. Reducing the learning rate to 0.1 still yielded decreasing $(1,0.1)$. With squared loss only the root remained, predicting 3.1 at rate 1. **Exclude a demonstrated implementation and objective combination for a hard monotonicity requirement.** If the target is a median, changing to squared loss changes the target. Choose a procedure constraining final leaves, verify its basis and replay this counterexample.

**Version boundary.** The [XGBoost 3.4.0 release notes](https://github.com/dmlc/xgboost/blob/v3.4.0/doc/changes/v3.4.0.rst#L24-L29) describe revised [absolute](https://github.com/dmlc/xgboost/blob/v3.4.0/src/objective/regression_obj.cu#L855-L927) and [quantile](https://github.com/dmlc/xgboost/blob/v3.4.0/src/objective/quantile_obj.cu#L42-L72) losses with smooth gradients, quadratic bounds updated with residual scale and [no separate leaf rewrite](https://github.com/dmlc/xgboost/commit/894367746460d5efff789b39164fa8d1043d28c5). For absolute loss with residual scale $\delta>0$, working curvature is $w_i\delta/\sqrt{\delta^2+(F_i-y_i)^2}$. At equal weights, larger residuals contribute less support. Interpret `min_child_weight` as a limit on surrogate curvature, no longer the weight sum in §6.2. See the [monotonicity tests](https://github.com/dmlc/xgboost/blob/v3.4.0/tests/python/test_monotone_constraints.py#L55-L75).

**Source-level check isolating derivative changes.** Fix initial scores at zero for those ten observations. The [3.4.0 scale calculation](https://github.com/dmlc/xgboost/blob/v3.4.0/src/objective/quantile_obj.cu#L123-L154) gives $\delta=(\sum_i\sqrt{\lvert F_i-y_i\rvert}/10)^2\approx2.718157$. The compiled [absolute](https://github.com/dmlc/xgboost/blob/v3.4.0/src/objective/regression_obj.cu#L919-L927) and [quantile](https://github.com/dmlc/xgboost/blob/v3.4.0/src/objective/quantile_obj.cu#L156-L173) calculations returned single-precision derivatives. Put $e_i=F_i-y_i$ with unit weights and $\delta>0$.

- For absolute loss, $h_i=\delta/\sqrt{\delta^2+e_i^2}$ and $g_i=e_i h_i$.
- For median loss, $z_i=e_i/(0.04\delta)$, $g_i=\delta\tanh(z_i)/2$ and $h_i=12.5\max\{\tanh(z_i)/z_i,0.0003\}$. Use ratio 1 at zero. These [constants and bounds](https://github.com/dmlc/xgboost/blob/v3.4.0/src/objective/quantile_obj.cu#L32-L70) apply to this release.

Compute $-G/H$ separately by side. The check supplied the derivatives through a custom objective to the **3.2.0** CPU `hist` grower with depth 1, no penalties, `min_child_weight=1`, rate 1, one round, identity output and no separate leaf reestimation.

| Derivatives | Left and right curvature sums | Unconstrained leaves | Constrained predictions after reload |
|---|---|---|---|
| 3.4.0 absolute loss excerpt | 2.663901, 4.692514 | 2.249314, 0.600000 | No split, 1.197249 for both |
| 3.4.0 quantile excerpt at $\tau=0.5$ | 3.125880, 6.795391 | 0.434783, 0.600000 | 0.434783, 0.600000 |

The exact minimizers of absolute and median losses coincide, but smoothing can lead to different splits. This check changed derivatives in a fixed grower. For native 3.4.0 acceptance, train with its own objectives and check first-round `cover`, cuts, leaves and reloaded differences. The table cannot establish native end-to-end behavior.

**Reported multiclass counterexample.** In 3.2.0 `multi:softprob`, use ten observations per $x=0,1$, with counts $(1,2,7)$ and $(2,6,2)$ for classes 0, 1 and 2. Set `num_class=3`, `base_score=0`, `monotone_constraints="(1)"` and otherwise the §6.2 one-round configuration. Scores moved from $(-0.525,-0.300,0.2625)$ to $(-0.300,0.600,0.2625)$. All were nondecreasing, yet class 0 probability fell from 0.224708 to 0.191767 because class 1 gained more. Reload reproduced the result. Verify the probability itself or constrain the relevant score differences (§4.3).

### 6.4 Preserve input identity and check permissible paths

**Binning and missing values.** [`hist`](https://xgboost.readthedocs.io/en/release_3.2.0/treemethod.html) constructs global cuts using supplied weights before training. For less intermediate storage use [`QuantileDMatrix`](https://github.com/dmlc/xgboost/blob/v3.2.0/python-package/xgboost/core.py#L1598-L1612), match `max_bin` across matrix and training and pass the training matrix as `ref` for validation. Tree boosters treat [absent sparse entries](https://xgboost.readthedocs.io/en/release_3.2.0/faq.html) as missing. Replay explicit zeros, absent entries and missing values through individual nodes. Densifying or dropping explicit zeros can change predictions.

[Chen and Guestrin (2016, Fig. 5 and §6)](https://arxiv.org/abs/1603.02754) reported about 50-fold faster training per tree for sparsity-aware traversal than naive traversal on 10,000 one-hot encoded Allstate claims records. Measure actual traversal costs with meaningful sparsity preserved. That comparison gives no speedup estimate for native categories today and no reason to conflate zeros and missing values.

**Categorical splits.** Use a [supported categorical type](https://xgboost.readthedocs.io/en/release_3.2.0/tutorials/categorical.html) and `enable_categorical=True`. Below `max_cat_to_onehot`, splits can test individual levels. Otherwise the search orders categories by node statistics and tests subsets, with `max_cat_threshold` limiting the search. Even with automatic recoding preserve names and types. Check other-level mapping, missing paths or fallback for unseen levels. For manual codes retain the dictionary and column types.

**Reported check of overlapping and omitted groups.** The [3.2.0 CPU implementation](https://github.com/dmlc/xgboost/blob/v3.2.0/src/tree/constraints.cc#L45-L100) allows any root column. To add a different column to a path, an allowed group must contain all previously used columns and the new one. Omitted columns can stand alone. The check used all 32 binary combinations of $x_0,\ldots,x_4$, maximum depth 3, squared loss and otherwise §6.2 settings.

| Response | Unconstrained | `interaction_constraints="[[0,1],[1,2]]"` | Restore original path by allowing |
|---|---|---|---|
| $8x_0+4x_1+2x_2$ | $0\to1\to2$ | $0\to1$ | $\{0,1,2\}$ |
| $8x_3+4x_4$ | $3\to4$ | $3$ | $\{3,4\}$ |

The reloaded path checks agree with [Chapter III §8.2](../inputs/constraints.md#82-apply-restrictions-on-raw-fields-to-tree-paths). The [3.2 tutorial](https://xgboost.readthedocs.io/en/release_3.2.0/tutorials/feature_interaction_constraint.html) explanation of its last example was [subsequently corrected](https://github.com/dmlc/xgboost/commit/de046377d2cc39cc3eef4a3813d4bf3df574ac09). Expand derived columns to their raw dependencies before auditing a path.

**Device changes.** From the [3.2.0 CUDA update](https://github.com/dmlc/xgboost/blob/v3.2.0/src/tree/constraints.cu#L240-L291) and its [call path](https://github.com/dmlc/xgboost/blob/v3.2.0/src/tree/constraints.cu#L293-L330), children inherit allowed columns and include groups containing the split column. For `[[0,1],[1,2]]`, this suggests that 2 can return after 0 then 1. Actual selection also depends on sampling, support and scoring. If the three cannot share a path, replay this test on the intended device and inspect every path.

### 6.5 Specify the starting score, rounds and saved format

1. **Starting score.** Some objectives estimate `base_score` automatically. When supplying it, use the objective's scale. For binary classification 0.5 corresponds to logit zero. A [per-row `base_margin`](https://xgboost.readthedocs.io/en/release_3.2.0/tutorials/intercept.html) replaces this start on the raw scale. Supply it separately to training and validation matrices or through `base_margin` and `base_margin_eval_set` in the wrapper. Supply the applicable offset again at prediction.
2. **Rounds.** [Ordinary `xgb.train` early stopping](https://github.com/dmlc/xgboost/blob/v3.2.0/python-package/xgboost/training.py#L87-L103) uses the last metric on the last evaluation set by default and retains through the stopping round. [`Booster.predict`](https://github.com/dmlc/xgboost/blob/v3.2.0/python-package/xgboost/core.py#L2603-L2614) uses all retained rounds by default. The [scikit-learn wrapper](https://github.com/dmlc/xgboost/blob/v3.2.0/python-package/xgboost/sklearn.py#L1388-L1399) uses the best round when available. For zero-based best index $b$, specify `iteration_range=(0,b+1)`. To discard later trees, consider [`EarlyStopping(rounds=30, save_best=True)`](https://github.com/dmlc/xgboost/blob/v3.2.0/python-package/xgboost/callback.py#L492-L506), with 30 as an illustrative patience.
3. **Reload.** Use [`save_model`](https://xgboost.readthedocs.io/en/release_3.2.0/tutorials/saving_model.html) with JSON or UBJSON. Save category definitions, offset generation and round counts separately. On the same requests fix the rounds and compare `output_margin=True` before comparing transformed predictions. Stored leaves already include shrinkage. If only default calls disagree, check round ranges. For score differences equal to differences in starting values, check per-row offsets first.
