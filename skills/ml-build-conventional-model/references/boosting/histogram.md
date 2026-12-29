# Configure histogram boosting in scikit-learn

Chapter V · [§1–3](updates.md) · [§4](partitions.md) · **§5** · [§6](xgboost.md) · [§7](lightgbm.md) · [§8](catboost.md) · [§9–10](delivery.md)

Use §5.1 for a first fit. Check category limits, constraints and whether the stopping observations actually enter the selected interface.

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0. Checks of XGBoost 3.4.0, LightGBM 4.6.0 and CatBoost 1.2.8 cover selected source computations only.

## 5. Establish a scikit-learn histogram baseline

### 5.1 Start with a reproducible fit

For dense tables that fit in memory, consider [`HistGradientBoostingRegressor`](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html) or [`HistGradientBoostingClassifier`](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html). Start classification with `log_loss`. For regression use `squared_error`, `absolute_error` or `quantile` with an explicit level according to the required output. Both `poisson` and `gamma` use a log link. The former requires nonnegative responses with positive sum and the latter strictly positive responses. Check class coverage per training fold and weighted response totals for positive means.

The binary classification starting point below targets 1.7.1. Use identical column definitions for `X_fit` and `X_stop`, and a Boolean `cat_mask` in input order. Fit external transformations on the fitting subset only. Training contributions `w_fit` and scoring weights `w_stop` can each be `None`. Respect entity, time and label availability constraints before fitting.

For the binary fit use `HistGradientBoostingClassifier` with `loss="log_loss"`, `learning_rate=0.05`, `max_iter=500`, `max_leaf_nodes=15`, `max_depth=6`, `min_samples_leaf=20`, `l2_regularization=1.0`, `max_bins=255` and `max_features=1.0`. Set `categorical_features=cat_mask`. Record a fixed seed for the comparison.

Set `early_stopping=True`, `scoring="loss"`, `n_iter_no_change=30` and `tol=1e-7`. Supply the stopping observations through `X_val` and `y_val`, with `sample_weight_val=w_stop`. Pass `sample_weight=w_fit` separately. Check `do_early_stopping_` and confirm that `validation_score_` has one finite entry for the initial prediction and each completed round. Let `best_round` be the first index with the largest score.

This selects the earliest minimum validation log loss. With `scoring="loss"`, scores are negative losses and index 0 represents the initial prediction. If `best_round=0`, retain the constant comparator and investigate the first update. To verify an intermediate round $B$, take the $B$th output of `staged_predict_proba`, which starts at round 1. For delivery, retrain on identical fitting data with the same transformations, weights and randomness, `max_iter=B`, `early_stopping=False` and no validation arguments. Compare with the staged output. Adding the stopping set to the fit changes the model, so pointwise equality no longer follows. Evaluate quality independently.

| Initial choice | Rationale | Adjustment |
|---|---|---|
| 15 leaves, depth 6 at most | Refine selected branches while bounding individual paths. | When limits bind and conditional error persists, test 31 leaves or deeper paths separately. |
| Minimum 20 rows, squared penalty 1 | Limit tiny partitions and shrink low-curvature leaves at average weight near 1. | Fewer than 40 training rows prevent a split. More rows from just one entity may add little evidence. |
| Learning rate 0.05, cap 500 rounds, window 30 rounds | Observe a useful segment of the learning curve. | Raise the cap if validation keeps improving. Recheck window and tolerance after reducing the rate. |
| All columns and 255 nonmissing bins | Inspect resolution and memory before randomization. | Try `max_features=0.8` for redundant columns and fewer bins when scans dominate. |

### 5.2 Check bins, category limits and unseen values

In 1.7.1, [numerical binning](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_hist_gradient_boosting/binning.py#L25-L72) uses midpoints between distinct values when few occur and percentile boundaries otherwise. By default it [samples at most 200,000 rows](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_hist_gradient_boosting/binning.py#L150-L220). Numerical boundaries ignore sample weights. Upweighting a rare observation can change the gradient in its bin but cannot create a cut inside it.

The nonmissing category count per column cannot exceed `max_bins`, capped at 255, with a separate bin for missing values. Declare categorical columns for arrays. For data frames, check inferred types, training dictionaries and output order. [Categorical preprocessing](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py#L268-L352) sends unknown levels down the missing path. With no training missingness on the field, [child counts](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_hist_gradient_boosting/grower.py#L547-L558) determine routing. The larger child may still predict poorly for new levels.

**Reported run.** Set `categorical_features=[0]` and `max_bins=3`. One column took values 0, 1 and 2 with 32 rows each and response equal to the value. Fit squared loss with one round, learning rate 1, three leaves, minimum size 1 and no early stopping. Predictions for $(0,1,2,3,\mathrm{NaN})$ were $(0,1,2,0,0)$ even after reload. Adding 32 training rows at level 3 exceeded the limit and fitting failed. The first result establishes common routing of unknown and missing values here only. For higher cardinalities, compare pooling rare levels within folds, controlled encoding and implementations supporting that cardinality. Treating codes as continuous imposes an order.

### 5.3 Verify final leaves after constrained split selection

The implementation [selects the next leaf by available gain](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_hist_gradient_boosting/grower.py#L455-L506). In addition to row counts, the grower has an [internal minimum curvature sum](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_hist_gradient_boosting/grower.py#L245-L260) of $10^{-3}$ by default, without a corresponding public constructor argument. A squared penalty affects candidate values. For squared loss, weight scaling follows §2. For absolute or quantile loss, [split derivatives](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/_loss/_loss.pyx.tp#L335-L390) use surrogate curvature before [leaf residual reestimation](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py#L83-L104), which omits the original squared penalty from its formula.

For numerical fields, `monotonic_cst` accepts 1, 0 and $-1$. In binary classification it controls the positive probability. The interface excludes monotonicity for multiclass outputs and unordered categorical fields. On eligible fields, the grower constrains candidates and [descendant ranges](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_hist_gradient_boosting/grower.py#L574-L596). Check subsequent rewrites.

**Reported counterexample.** Use one numerical field, `monotonic_cst=[1]`, `max_leaf_nodes=3`, `min_samples_leaf=1`, `max_iter=1`, `learning_rate=1`, no penalty, no weights and no early stopping.

| $x$ | Responses | Mean negative gradient of absolute loss at zero | Median residual |
|---:|---|---:|---:|
| $-1$ | Five $-2$ and three 0 | $-1/4$ | $-2$ |
| 0 | $-1,-1,10,10,10$ | $1/5$ | 10 |
| 1 | $-1,1,1,1,1$ | $3/5$ | 1 |

The overall median is zero. At equality this version uses a negative gradient of 1 for absolute loss, giving increasing candidate directions. The cuts were $-0.5$ and $0.5$. The [leaf update](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py#L951-L971) then replaced regional values with medians. Both `loss="absolute_error"` and `loss="quantile", quantile=0.5` yielded $(-2,10,1)$ before and after reload. Squared loss alone gave approximately $(-1.25,3.10,3.10)$. With squared penalty 2, both counterexamples persisted.

For a required nondecreasing median, switching to a mean changes the target. Compare quantile regression constrained on the raw variable or another implementation enforcing both conditions. The counterexample rules out an unconditional guarantee for the tested combination. It gives no violation rate for other releases.

### 5.4 Check path constraints after column reordering

`interaction_cst` specifies groups permitted on a path. This version [combines omitted columns in one additional group](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py#L473-L507). Supply singleton groups if those columns must also stay separate. Mixed inputs require a further check of column order.

**Reported run.** Of $(A,B,C)$, the first two fields were numeric and the last categorical. Each of eight binary combinations occurred 32 times with $y=4A+2C$. Fit one squared-loss round with learning rate 1, depth 2, at most four leaves, minimum size 1 and no early stopping. Paths were required to stay within $\{A,B\}$ or $\{C\}$.

| Input and settings | Internal order | Reloaded splits | Training mean squared error |
|---|---|---|---:|
| $(A,B,C)$, `categorical_features=[2]`, `interaction_cst=[[0,1],[2]]` | $(C,A,B)$ | Internal column 1 at root and 0 below, so $A,C$ shared paths. | 0 |
| Explicit $(C,A,B)$, `categorical_features=[0]`, `interaction_cst=[[1,2],[0]]` | $(C,A,B)$ | Only $A$ | 1 |

This version moves categorical columns first. [Monotonic vector reordering and interaction group handling](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py#L612-L629) follow different paths. See the [project discussion](https://github.com/scikit-learn/scikit-learn/pull/35602). Both rows express the same original requirement. The lower-error fit violates it. The response is additive, so a mixed difference alone would miss the violation.

Define groups on raw fields, verify actual transformed coordinates and trace every stored path. For this version, put categorical columns first explicitly and declare constraints in that order. Repeat after upgrades. Private attributes such as `_predictors` and `nodes` apply only to the pinned implementation.

### 5.5 Verify that validation actually activates stopping

The [1.7.1 parameter description](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py#L1636-L1640) says `early_stopping="auto"` activates above 10,000 samples or with supplied validation data. The [implementation](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py#L650-L664) checks only whether training size exceeds 10,000. In §9.2, two training rows with explicit validation still used all six rounds under `"auto"` and left `validation_score_` empty. With `True`, fitting stopped at round 3. A [later fix](https://github.com/scikit-learn/scikit-learn/pull/35176) appears in the [1.10.0 condition](https://github.com/scikit-learn/scikit-learn/blob/1.10.0/sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py#L558-L561), checked in source only.

Supply a compliant stopping set and verify activation for temporal or entity restrictions. If built-in scoring cannot aggregate by query or period, disable it and rescore staged outputs on designated records. Reconsider representation or implementation before tuning if the task requires sparse inputs, per-request raw offsets or unsupported guarantees.
