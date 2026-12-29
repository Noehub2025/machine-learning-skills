# Choose rounds and transfer a boosted model

Chapter V · [§1–3](updates.md) · [§4](partitions.md) · [§5](histogram.md) · [§6](xgboost.md) · [§7](lightgbm.md) · [§8](catboost.md) · **§9–10**

Pair the learning rate with a feasible stopping budget. Identify which updates contribute to each prediction. For migration use §10 to locate the first difference.

[9. Select the stopping point and reconstruct the delivered score](#9-select-the-stopping-point-and-reconstruct-the-delivered-score) · [10. Migrate, diagnose and verify a model within its operating budget](#10-migrate-diagnose-and-verify-a-model-within-its-operating-budget)

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0. Checks of XGBoost 3.4.0, LightGBM 4.6.0 and CatBoost 1.2.8 cover selected source computations only.

Central processing unit (CPU). Graphics processing unit (GPU). Universal Binary JavaScript Object Notation (UBJSON).

## 9. Select the stopping point and reconstruct the delivered score

### 9.1 Choose the learning rate, round limit and stopping criterion together

For a fixed partition and update direction, a smaller $\eta$ reduces the change in score at that round. Suppose that squared loss applies without a penalty and every round happens to preserve the partition. In a leaf with initial mean residual $\bar r_0$,

$$
\bar r_t=(1-\eta)^t\bar r_0 .
$$

For $0<\eta<1$, reducing the magnitude of the mean residual to a fraction $0<q<1$ of its original value requires $t\ge\log(q)/\log(1-\eta)$. For $q=0.1$, decreasing the rate from 0.1 to 0.05 raises the minimum from 22 to 45 rounds. Use this calculation to plan an initial increase in the round budget. In practice each round searches for a new partition. Sampling, curvature, regularization and leaf estimation can all change. Equal values of $\eta B$ need not yield the same fit or predictions.

**What early stopping controls.** For a given training procedure, selecting a round means choosing one model from a sequence of fits. Validation loss can start to rise while empirical loss continues to fall. [Zhang and Yu (2005)](https://doi.org/10.1214/009053605000000255) study optimization convergence and stopping rules for consistent estimation under assumptions that include the linear span of base functions and independent, identically distributed samples. Their analysis does not determine a universal patience setting for any library.

**Assign distinct roles to the data.** Use training data to determine bins, eligible category statistics, splits and leaf estimates. Use a stopping set to decide when to stop or which round to keep. Repeatedly using that set across configurations selects both the configuration and the round. Estimate final performance on independent data or repeat the entire selection procedure inside each outer split. For delayed outcomes, check label maturity at the applicable cutoff in every fold. See [Cawley and Talbot (2010)](https://www.jmlr.org/papers/v11/cawley10a.html) on selection bias.

Let $\widehat y_i^{(t)}$ be the delivered prediction at round $t$. For evaluation loss $L$ additive over rows and validation weights $v_i$ with a positive sum, compute

$$
M_t=\frac{\sum_{i\in D_{\mathrm{stop}}}v_i L(y_i,\widehat y_i^{(t)})}
{\sum_{i\in D_{\mathrm{stop}}}v_i}.
$$

Specify the direction of improvement, tie rule, minimum improvement and evaluation frequency. For totals, query-level ranking or macro averages, first assemble complete results for each evaluation unit. Check whether the monitored metric still represents the final objective once the service applies offsets, fallbacks and postprocessing. For discrete action metrics with infrequent changes, monitor a continuous score as well, then select on actual action cost. Changing only the evaluation metric can alter the selected round. Derivatives at rounds common to both runs remain unchanged if the metric does not affect candidates, random choices or the training schedule.

| Curve or tree structure | Next comparison | When to stop pursuing the change |
|---|---|---|
| Best round near the limit and validation still improving | Hold learning rate and tree shape fixed, raise the limit and check total training and prediction costs. | Gains fail to recur, fall below the required improvement or exhaust the budget. |
| Early validation optimum followed by sustained deterioration | Verify which rounds prediction uses. Try shallower trees, higher minimum support and a smaller step separately. | An early model meets requirements and further changes do not improve independent results. |
| Training and validation both plateau | Look for repeated single-leaf trees, nearly zero updates or excluded candidates. | Return to input design if the current representation conceals the relevant distinctions. |
| Validation fluctuations track a few batches or entities | Keep requests fixed, decompose losses and weights by group and replay in other eligible periods. | Seek independent evidence first if a single period determines the conclusion. |
| A smaller step leads to earlier stopping | Check the units of the absolute tolerance, the reference score and the number of actual evaluations. | Extra patience increases training time without sustained validation gains. |

**Adjust the budget to the data volume and metric.** In a Facebook ad click study, [He et al. (2014, Figure 5)](https://doi.org/10.1145/2648584.2648589) trained on one day and tested on the next. They varied the number of trees from 1 to 2,000 with at most 12 leaves per tree. Most of the improvement in normalized cross-entropy came in the first 500 trees. The last 1,000 reduced it by less than 0.1%. One submodel with less data deteriorated after about 1,000 trees. Compare marginal gains separately by sample size. The feature pipeline, submodels and metric in this study limit transfer of the tree counts.

[Koster and Sigrist (2026, preprint, §2.4 and Appendix Figure 11)](https://arxiv.org/abs/2602.05786v4) used tree boosting in GPBoost 1.4.0 on 36 regression and 23 binary classification datasets. They used five outer folds and an inner training and validation split, selecting configurations by root mean squared error for regression and accuracy for classification. The regression results favored early stopping. In classification, three methods including randomized grid search performed well when the round count was a search variable. The comparisons depend on the search budget and scoring rule. Repeat them for delivered probabilities or validation on later periods.

### 9.2 Distinguish the selected, completed and deployed rounds

Record the training limit $T_{\max}$, rounds completed $T_{\mathrm{fit}}$, selected prefix length $B$, rounds retained in the file $T_{\mathrm{file}}$ and rounds actually used for prediction $T_{\mathrm{use}}$. For a selected prefix require $T_{\mathrm{use}}=B\le T_{\mathrm{file}}$. For an index that advances once per round, check where counting starts. If index zero identifies the first fitted round, as in XGBoost and CatBoost, a best index $b$ corresponds to $B=b+1$. In [scikit-learn histogram boosting](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html), `validation_score_[0]` represents the initial predictor, so index $b$ of that array corresponds to $B=b$. In [LightGBM 4.6.0 training](https://lightgbm.readthedocs.io/en/v4.6.0/_modules/lightgbm/engine.html), a positive `best_iteration` from early stopping already gives the round count. For scores recorded only at selected rounds, read the round number attached to the score. For $B=0$, recover the initial prediction separately. A zero count can select the full model, as in [LightGBM `Booster.predict`](https://lightgbm.readthedocs.io/en/v4.6.0/pythonapi/lightgbm.Booster.html#lightgbm.Booster.predict) when no best iteration limits prediction and `num_iteration=0` is specified. For multiclass outputs or parallel trees, use the implementation's mapping from rounds to physical trees.

**Reported check of three outputs from the same training trajectory.** A controlled test used training inputs $x=(-1,1)$ with $y=(-1,1)$ and the same inputs with targets $(-0.5,0.5)$ for stopping. Each side formed a leaf. The initial score was zero, the rate 0.5 and the loss unpenalized squared error. The test allowed six rounds and two consecutive rounds without improvement. At round $t$ the right leaf predicted $1-2^{-t}$. The first three root mean squared errors on the stopping set were $0,0.25,0.375$.

| Interface and settings | Observed state | Prediction on the right |
|---|---|---|
| XGBoost 3.2.0, `xgb.train`, `reg:squarederror`, `base_score=0`, depth 1, `min_child_weight=1`, `reg_lambda=0`, `eval_metric="rmse"`, `early_stopping_rounds=2` | `best_iteration=0`, three rounds completed and all three retained after UBJSON reload | Native `predict` returned 0.875 by default and 0.5 with `iteration_range=(0,1)`. |
| `XGBRegressor` with the same parameters, `n_estimators=6` and the stopping set in `eval_set` | `best_iteration=0` after reload, three rounds in the underlying model | The wrapper returned 0.5 by default and `Booster.predict` returned 0.875 by default. |
| scikit-learn 1.7.1 histogram regression, depth 1, two leaves, one row minimum, `early_stopping=True`, explicit stopping set, `scoring="loss"`, `tol=0`, `n_iter_no_change=2` | `n_iter_=3`. Negative half mean squared errors including the initial score were about $(-0.125,0,-0.03125,-0.0703125)$. | The default was 0.875 and the first `staged_predict` output was 0.5. |

The [scikit-learn 1.7.1 rule](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py#L1188-L1217) compares the most recent $r$ scores with the score immediately before that window plus `tol`, where $r$ is `n_iter_no_change`. It stops if none strictly exceeds that level. On a nonmonotone curve this can differ from counting rounds since improvement over the best score to date. XGBoost also distinguishes the [native and wrapper prediction interfaces](https://xgboost.readthedocs.io/en/release_3.2.0/prediction.html). Set the round range explicitly when changing interfaces before investigating possible file corruption.

### 9.3 Reconstruct offsets and tree contributions after reload

For a positive baseline $b_i$ and required mean $\widehat\mu_i=b_i\exp T(x_i)$, the score before the inverse link must be $\log b_i+T(x_i)$. Feeding $\log b_i$ to the trees as a free feature gives no guarantee of a unit coefficient. Trace all derived inputs to $T$ back to $b_i$. If changing the baseline can alter a path, establish whether proportionality must hold at fixed tree inputs or throughout the procedure when the original baseline changes.

| Stage | Check | Error this can reveal |
|---|---|---|
| Fit | Do row scores replace or supplement the initial constant? Are the units correct? | Supplying a positive mean where its logarithm is required, or a probability in place of a logit |
| Validation | Match row identifiers, cutoffs and stopping offsets. | Omitting validation offsets while including training offsets shifts the selected round. |
| Output | Account for constants, leaves, scale factors and external terms in the score. | Applying shrinkage twice, omitting the reference or exponentiating a returned mean |
| Delivery | Replay raw scores, reconstructed outputs and fallback requests before and after reload. | The file contains only the model. The service uses a different reference source or column order. |

**Reported check with fixed trees and varying offsets.** XGBoost 3.2.0 with `count:poisson` used two rows $(-1,1)$, both with count 6. Both training margins were $\log 2$. Explicit `base_score=1` gave an initial log score of zero when row margins were absent. As in §6.1 the fit specified `max_delta_step=0.7`, `eta=1`, depth 1, `reg_lambda=0` and `min_child_weight=0`. All 30 trees had only a root. Their exported contributions summed to $T\approx1.09861243$, close to $\log 3$. Two evaluation matrices differed only in whether they supplied the correct offset. The last round gave root mean squared errors of approximately $4.77\times10^{-7}$ and 3 in the original units, respectively.

| Prediction `base_margin` | Expected raw score | Observed mean before and after reload |
|---|---|---:|
| $\log 2$ | $\log 2+T$ | 5.9999995 |
| Omitted | $0+T$ | 2.9999993 |
| $\log 4$ | $\log 4+T$ | 11.999997 |

This interface [replaces the global initial score with the row margin](https://xgboost.readthedocs.io/en/release_3.2.0/tutorials/intercept.html). Substituting $T=\log 3$ gives 6, 3 and 12. Multiplying the first result by 2 again also gives 12. Distinguish a genuine baseline change from double counting by retaining the raw score, baseline and reconstruction steps. For zero, missing or late baselines, define what zero means, which requests qualify and which model handles the remainder. Include all such requests in the final evaluation.

### 9.4 Refit or add more trees

**Preserve a traceable selection procedure.** If the stopping set must remain separate, keep the selected fit. Recover it from a prefix only if later updates preserved earlier contributions. Otherwise restore the selected checkpoint or reconstruct its weights as in [Chapter X §5.4](../fitting/stopping.md#54-what-if-later-rounds-change-earlier-tree-weights). To include more mature labels, specify in advance how the fold curves determine a common round count, or reserve a new eligible stopping set in the new window. For a common count, check changes in curvature sums, bins and relative penalties as the sample grows. For a new stop set, account for the smaller fit sample. Equal tree counts need not imply equal complexity across folds.

**Check whether training can continue.** Appending trees usually fixes the old splits and leaves. Reconsider their eligibility if the old window loses records, category dictionaries change, constraints tighten or the target changes. Appending trees generally cannot demonstrate removal of an old record's influence. [scikit-learn `warm_start`](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html) requires the same training data for continuation. For other libraries, verify whether the chosen interface preserves quantization boundaries, category statistics, iteration numbers and the learning rate schedule. Reestimating existing leaves is a separate operation. Check that the original split structure remains usable.

At the same information cutoff, compare freezing the old model, continuing a compatible fit and refitting on the target window. Check errors for old and new groups separately, prediction costs, release delay and rollback conditions. Even with the same round count, refitting requires review of calibrators, thresholds and downstream models that depend on the previous scores. See [Chapter X §11.3](../fitting/release.md#113-which-versions-must-switch-together) for state versions and switching, and [Chapter XI §10.3](../predictions/replay.md#103-change-the-model-with-calibration-fixed-then-the-calibrator-with-the-model-fixed) to test the existing calibration map on changed scores.

## 10. Migrate, diagnose and verify a model within its operating budget

### 10.1 Decide which settings transfer

This comparison covers the ordinary single-machine CPU paths in §§5–8. Fix field identities, eligible records, labels, weight sources, objectives and evaluation requests. To explain a mechanism, start with one round and comparable initial scores. To select a deployment, let each implementation use suitable settings and evaluate complete procedures under the same budget. A single-round comparison cannot settle that choice.

| Decision | scikit-learn 1.7.1 histogram | XGBoost 3.2.0 | LightGBM 4.6.0 | CatBoost 1.2.8 |
|---|---|---|---|---|
| Shape and capacity | Expand the highest-gain leaf first. Both depth and leaf limits can apply. | `depthwise` or `lossguide` | Leaf-wise growth. Check leaf count and deep paths. | Symmetric by default. Check feature support for asymmetric growth. |
| Candidate boundaries | Midpoints or percentiles and a separate missing bin | `hist` quantization and default missing direction | `Dataset` bins, sparse zero handling and feature prefiltering | Numeric borders and missing modes. Category statistics can also be quantized. |
| Row and column sampling | `max_features` limits the column fraction per node. Binning can sample separately. | Ordinary row sampling and column restrictions per tree, level and node | Periodic bagging or gradient-based one-side sampling. Column sampling per tree and node. | Separate weight perturbation from row sampling. `rsm` controls the candidate column fraction. |
| Minimum support | `min_samples_leaf` counts rows. An internal curvature threshold also applies. | `min_child_weight` limits child second-order statistics. | `min_data_in_leaf` can use approximate counts. Check the separate curvature threshold. | `min_data_in_leaf` tests leaves considered for splitting under specific growth policies only. |
| Quadratic penalty | `l2_regularization` enters candidate estimates. | Ordinary Newton leaves add `reg_lambda` to curvature. | Ordinary constant leaves add `lambda_l2`. Linear leaves have a separate setting. | The scalar Newton path in §8.4 scales `l2_leaf_reg` by mean weight. |
| Absolute and quantile losses | Reestimate from residuals after partitioning. Recheck monotonicity. | Reestimate leaves in 3.2.0. See §6.3 for changes in 3.4.0. | Reestimate residual percentiles. Verify interpolation. | Ordinary path uses `Exact`. Check which weights the final leaf estimator reads. |
| Category information | Bin count limits cardinality per field. Check internal order. | Category partitions or single-category tests. Preserve types and identities. | Set splits and node smoothing. Negative codes indicate missing values. | Single-category tests, ordered statistics and combinations. Retain tables needed at prediction time. |
| Monotonicity | Numeric columns only, no multiclass support. Reestimation for absolute and quantile losses can yield violations. | Counterexamples for absolute and quantile losses in 3.2.0. Multiclass constraints apply to class scores. Check probabilities separately. | Built-in absolute and quantile losses reject monotone constraints. Check multiclass probabilities and linear leaf slopes. | Numeric inputs on symmetric CPU trees. No multiclass or `Exact` support. Constrained quantile models switch to gradient leaf estimation by default. |
| Interaction constraints | Omitted features form a group. Check internal order for mixed inputs. | On CPU an omitted feature can split repeatedly on its own path but cannot share that path with another feature. | With nonempty groups only their union is eligible at the root. Give isolated features explicit groups. | No equivalent path grouping interface. Trace all splits and combinations on a path to their original fields. |
| Initial row scores | No general interface | `base_margin` replaces the global initial value. Supply it again for prediction. | Supply `init_score` for each training and validation set. Add it to tree scores in the service. | Ordinary supported `Pool` calls include the baseline. Supply it separately for feature-only calls. |
| First $B$ rounds, $B>0$ | Take the $B$th staged output or refit for $B$ rounds if necessary. | Set `iteration_range=(0,B)`. Check saved rounds. | Specify `num_iteration=B` from zero and check for prior truncation. | Set `ntree_end=B` and check `tree_count_`. |

**Direct conversions.** For a fixed model, replay individual values to verify known category permutations, conversion from a zero-based best index to a round count and changes of offset units under a known link. Confirm that both interfaces use the assumed definitions.

**Conditional conversions.** Relations such as those in §2 for leaf penalties, gain thresholds and curvature limits require a known optimization formula and normalization. After matching scores and leaf estimates for one split, check which split each implementation actually selects next. If row weights and class weights have separate interfaces, compare the weights used in initialization, first-round derivatives and validation. Where weights also affect bins or sampling, restrict any equivalence claim to fixed candidates.

**Settings to reselect.** Compare depths, leaf counts, category statistics, quantile algorithms and early stopping rules anew. If the implementation cannot enforce a hard constraint or the service lacks required row scores, revise the design first. More trials cannot supply a missing capability.

### 10.2 Locate the first discrepancy after migration

Use a constant prediction or single-leaf update to check the loss and scale. Then use one split with known membership on each side to check direction, threshold, comparison operator and leaf outputs. Test points on either side of the threshold, exact equality, missing values and new categories in addition to training points. Check each model before and after saving.

**Reported check with equal training partitions and different deployed predictions.** The test reused the two-row binary models from §2.3. XGBoost used UBJSON. The locally created scikit-learn object was serialized and reloaded in the same version. These raw scores agreed before and after reload within each implementation. The test constructed single-precision inputs. scikit-learn converted them to its internal numeric type.

| $x$ | XGBoost, $x<1$ | scikit-learn, $x\le0.5$ |
|---|---:|---:|
| 0, 0.5 | $-1/3$ | $-1/3$ |
| 0.5001, 0.75, 0.9999 | $-1/3$ | $1/3$ |
| 1 | $1/3$ | $1/3$ |
| Missing | $1/3$ | $1/3$ |

Both implementations happened to send missing values right. Recheck this for other inputs and weights. The first discrepancy involved numeric candidate boundaries and comparison operators. Derivatives, training partitions and leaves agreed. The [scikit-learn predictor](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_hist_gradient_boosting/_predictor.pyx#L56-L86) uses its stored numeric threshold. A domain restricted to 0 and 1 can exclude the discrepancy. If intermediate values are possible, measure traffic and prediction costs in the affected interval.

**Reported check with only the input precision changed.** For the same scikit-learn model, double-precision $x=0.5+2^{-26}$ exceeds 0.5 and gives a raw score of $1/3$. The next representable single-precision number above 0.5 is $0.5+2^{-24}$. Converting $x$ to single precision first rounds it to 0.5 and gives $-1/3$. The file and comparison operator remain unchanged. Tests using only values as far from the cut as 0.5001 would miss the difference.

| First discrepancy | Inspect first | Controlled comparison |
|---|---|---|
| Raw scores before round one | Initial probability, use of positive class weight, offsets, link and class order | Set equal scores explicitly. Compare $g,h$ row by row. |
| Candidate cuts or allowed fields | Precision, binning weights and sampling, sparse semantics, missing direction and constraint mapping | Fix quantization boundaries or use a small input with the same candidates. |
| Gain for the same candidate | Score factors, curvature approximation, thresholds and leaf bounds | Hold parent and child membership fixed. Compare $G,H$ and feasible leaves. |
| Different leaves for the same structure | Residual reestimation, percentile conventions, inner iterations and backtracking | Fix incoming scores. Compare values before shrinkage, then stored values. |
| Agreement during fitting only | Round range, category dictionaries, scale, bias and external references | Compare explicit raw scores and leaf indices with the same file and requests. |
| Equal raw scores but different delivered predictions | Inverse link, calibration, output correction and routing | Enable transformations in sequence. Locate the first difference and verify the final decision. |

Leaf identifiers and internal tree indices are usually comparable only within one model version. Across implementations, compare leaf membership, routing conditions and outputs. Near ties or zero gain, the order of floating-point reductions can change a tree. If structural differences are acceptable, specify output tolerances, mandatory constraints and required independent performance.

### 10.3 Identify training time and memory bottlenecks

Time binning, histogram accumulation, candidate scans, category statistics, per-round validation and saving separately. Suppose a node visits $m$ records and $p'$ numeric columns with $B_j$ bins per column. Direct dense accumulation takes about $O(mp')$ operations. Threshold scans on these statistics take $O(\sum_j B_j)$. If each bin uses $s$ bytes for gradients, curvature, counts and related statistics, one histogram occupies about $s\sum_j B_j$ bytes. Account separately for category sorting, feature bundling and joint scoring across nodes in symmetric trees.

With 1,000 columns, 256 bins including missing values per column and 24 bytes per bin, one histogram occupies about 5.86 mebibytes (MiB). Keeping 64 simultaneously takes about 375 MiB. This excludes the training matrix, gradients, indices, thread buffers and category tables. Measure peak memory to check how many coexist. If every node accumulates from scratch, each level visits each training row at most once. Maximum depth $d$ gives a rough accumulation bound of $O(np'd)$ for $n$ rows and at most $p'$ active columns per node. Histogram subtraction, sparse operations and sampling change the actual work.

| Measured bottleneck | Change to compare | Verify at the same time |
|---|---|---|
| Binning or conversion | Reuse quantization within a training fold and compatible settings. Preserve sparse semantics. | No validation records entered binning. Field identity and zero handling remain intact. |
| Histogram accumulation | Try row or column sampling, sparse processing or fewer candidate columns. | Visibility of small groups and rounds needed for the same quality |
| Scans or cache usage | Remove ineffective bins and redundant fields. Change construction order or cache limits. | Actual cuts, leaf counts, thread usage and peak memory |
| Category combinations and model size | Lower the interaction order, restrict tables or simplify the representation. | Rare combinations, unseen categories and memory at prediction time |
| Concurrent trials slow individual fits | Limit both parallel trials and threads per fit. | Wall time and peak memory under a common total budget, plus the reason each trial stopped |

**Production evidence.** [Uber (2019)](https://www.uber.com/gb/en/blog/productionizing-distributed-xgboost/) distinguished heap space for repartitioning from native training allocations outside the heap in distributed XGBoost called from Spark and the Java Virtual Machine (JVM). The team checked upgrades for regressions using retained representative data and baseline models. If memory exhaustion terminates a process, first locate the failed stage and allocation. Measure each component in its actual environment. Single-machine Python, distributed JVM jobs and GPU computation have different memory limits.

**Separate two GPU comparisons.** First, score the same supported file on both devices. Lock input precision, data transformations and rounds. Compare raw scores, final decisions and latency including transfers. Second, retrain on the GPU. Verify the actual algorithm and constraints, repeat fits with fixed data and seeds and report variation in thresholds, paths, validation error and total training time.

- **Quantization and arithmetic.** In XGBoost 3.2.0, `QuantileDMatrix` [selects the binning path by input device](https://github.com/dmlc/xgboost/blob/v3.2.0/src/data/iterative_dmatrix.cc#L38-L49). Record the device that quantized the data and verify actual boundaries. LightGBM 4.6.0 [`gpu_use_dp`](https://lightgbm.readthedocs.io/en/v4.6.0/Parameters.html#gpu_use_dp) controls accumulation precision only for the Open Computing Language (OpenCL) path. It defaults to single precision. The CUDA path uses double precision.
- **Algorithms and constraints.** In CatBoost, [GPU summation order can vary](https://catboost.ai/docs/en/features/training-on-gpu). In 1.2.8 the boosting method depends on [device](https://github.com/catboost/catboost/blob/v1.2.8/catboost/private/libs/options/catboost_options.cpp#L801-L815), [sample size and iteration limit](https://github.com/catboost/catboost/blob/v1.2.8/catboost/private/libs/options/defaults_helper.h#L33-L42). Verify `boosting_type` and `score_function`. The monotonicity controls in §8.3 are [CPU options](https://github.com/catboost/catboost/blob/v1.2.8/catboost/private/libs/options/oblivious_tree_options.h#L55-L60). Exclude a faster training path if it cannot enforce a hard requirement.

### 10.4 Verify prediction costs and deployment behavior

For ordinary branch traversal, let $d_t(x)$ count internal nodes visited in tree $t$ for request $x$. The number of tests scales with $\sum_t d_t(x)$. For multiclass models count actual trees or vector operations. Symmetric trees can use the test results at successive levels to form a leaf index. Category lookups, batching, cache locality and branch prediction also affect elapsed time. Measure them directly.

[Lucchese et al. (2015, Table 2)](https://doi.org/10.1145/2766462.2767733) scored the same 1,000 trees with 64 leaves each on the MSN-1 ranking data on one Intel Core i7-4770K core. Over ten test set scans, QuickScorer averaged 9.5 microseconds per document and VPred 62.2. Traversal can therefore affect cost at fixed model size. These measurements exclude online queuing and feature services and cannot predict tail latency on a different processor.

**Persistence and upgrades.** Section 10.2 covers only scikit-learn objects in the same environment. Loading serialized histogram boosting objects across versions is unsupported. As the [scikit-learn 1.7 persistence guide](https://scikit-learn.org/1.7/model_persistence.html) explains, loading `pickle` or `joblib` files can execute arbitrary code. Load only trusted files whose integrity has been verified. Record the Python, scikit-learn, NumPy and SciPy versions, feature pipeline, training settings and data snapshot identifier. Rebuild and verify the model in a controlled environment when upgrading.

**Scoring in another runtime.** Before conversion to Open Neural Network Exchange (ONNX) or Treelite, or deployment to a C++ or Java service, verify that the target and converter can express the actual tests and fitted state. The [CatBoost 1.2.8 ONNX-ML exporter](https://github.com/catboost/catboost/blob/v1.2.8/catboost/libs/model/model_export/onnx_helpers.cpp#L391-L422) writes comparison types and missing directions for numeric splits and rejects categorical splits. Keep the verified native scoring path if critical semantics cannot transfer.

| Requests to replay after conversion | Compare with the reloaded native model | Inspect first on disagreement |
|---|---|---|
| Exact critical thresholds, adjacent representable inputs on both sides and inputs that round to a threshold during conversion | Test outcomes, observable paths and raw scores | Input and threshold precision, strict versus inclusive comparisons and reversed branches |
| Missing values, explicit zeros, absent sparse entries and known and unseen categories | Missing directions, category membership and fallback outputs | Missing markers, category dictionaries, set bit masks and feature order |
| Both offsets in §9.3 and the control without an offset | Lock the round range. Compare raw scores, inverse link outputs and decisions. | Global initial value, where `base_margin` replaces or supplements a score and how often reconstruction occurs |

Specify absolute and relative tolerances for raw scores. Check decisions near thresholds and all hard requirements separately. Block the switch if an impermissible decision changes even within numerical tolerance. After agreement, compare end-to-end latency under the same concurrency, batch size and request mix.

**Checks before delivery**

| Requirement | Minimum check | First response to failure |
|---|---|---|
| Target and eligibility | Reconstruct loss, weights, initial score, validation cutoff and original-unit predictions for a few rows. | Correct the definitions of labels, weights or reference values. |
| Effective partition | Reconstruct a candidate split and final leaves. Record actual support, path depth and constraints. | Separate absent candidates, failed thresholds, scoring and leaf reestimation. |
| Output properties | Save the domain, structural justification and test pairs that can expose violations. Recheck every fallback. | Block delivery if a hard requirement fails. |
| Rounds and versions | Replay original requests through the reloaded model. Verify fields, categories, starting values, tree count, model version, converter and runtime. | Fix the file and round range, then restore external state one item at a time. |
| Independent results | Compare matched requests against the strongest feasible alternative. Estimate uncertainty by independent entity or time block. | Retain the current feasible design if gains cannot be distinguished from variation. Identify the missing evidence. |
| Resources and updates | Measure end-to-end latency quantiles, throughput, peak memory and update time on the target hardware under the intended concurrency and batch size. | Change only the costly stage identified, then measure the complete procedure again. |

Match added complexity to the source of the expected gain. **Change the representation or binning when useful cuts are missing. Restrict growth when many candidates have too little support. Adjust update size when stable partitions give erratic steps. Add rounds when validation still improves and the budget permits.** Return to [Chapter I §7.1](../selection/comparison.md#71-identify-the-strongest-feasible-alternative) if splits and updates behave as intended but independent results favor a simpler feasible model. If the first failure remains unclear, retain requests, fitted state and comparison results. Resume at the earliest suspect difference with [Chapter XII §1.3](../diagnosis/triage.md#13-find-the-first-comparison-by-symptom).
