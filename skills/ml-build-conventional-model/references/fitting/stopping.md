# Identify the state selected by early stopping

Chapter X · [§1–2](selection.md) · [§3](stages.md) · [§4](penalties.md) · **§5–6** · [§7](refit.md) · [§8–9](update.md) · [§10–12](release.md)

Reconstruct the monitored quantity, stopping event, selected state and state used at prediction. Check whether later updates can change earlier terms.

[5. Which state did early stopping select?](#5-which-state-did-early-stopping-select) · [6. How to reconstruct selection evidence and states that a prefix cannot recover](#6-how-to-reconstruct-selection-evidence-and-states-that-a-prefix-cannot-recover)

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0. The LightGBM and CatBoost comparisons use source or documentation.

Central processing unit (CPU).

## 5. Which state did early stopping select?

### 5.1 Why the round count is part of the model

Treat training as generating a sequence of candidate functions $f_0,f_1,\ldots,f_T$. Available computation limits how far training can go. The stopping rule determines when computation ends and the selection rule determines which function to retain. The last two choices have statistical consequences even when every step reduces training loss.

Consider a tractable case. Fix training inputs and write the response vector as $y=\mu+\epsilon$, with conditional noise mean zero and covariance $\sigma^2 I$. Fit residuals with a fixed symmetric linear smoothing matrix $S$, starting at zero.

$$
f_t=f_{t-1}+\eta S(y-f_{t-1}),\qquad
f_t=[I-(I-\eta S)^t]y .
$$

Here $f_t$ is the fitted vector on the training inputs. The second expression follows by iterating the residual update. For a unit eigenvector $u_j$ of $S$ with eigenvalue $s_j$, write $\mu_j=u_j^\top\mu$. When $0\le\eta s_j\le1$, the fraction of the response retained in that direction, $a_{jt}=1-(1-\eta s_j)^t$, is nondecreasing in the round count. At a prespecified round $t$,

$$
\mathbb E[(u_j^\top f_t-\mu_j)^2\mid X]
=(1-a_{jt})^2\mu_j^2+a_{jt}^2\sigma^2 .
$$

The first term decreases as the fit progresses and the second increases with retained noise. For $\sigma^2>0$, minimizing this quadratic over the retention fraction gives $a_{jt}=\mu_j^2/(\mu_j^2+\sigma^2)$. Different directions generally favor different fractions. One common round count imposes a compromise along the same path. Even here, equal values of $\eta t$ need not preserve the function. With $s_j=1$, one step at $\eta=1/2$ retains $1/2$, while two at $\eta=1/4$ retain only $7/16$.

This analysis builds on [Bühlmann and Yu (2003)](https://doi.org/10.1198/016214503000125) on squared-loss boosting. [Raskutti, Wainwright, and Yu (2014, equation 6 and Theorem 1)](https://jmlr.org/papers/v15/raskutti14a.html) use the empirical spectrum and cumulative step size to construct a stopping rule for kernel regression. [Zhang and Yu (2005)](https://doi.org/10.1214/009053605000000255) discuss conditions for convergence and consistency of greedy boosting with independent, identically distributed samples. When tree splits adapt to responses, the fitting operator changes with the responses too. Once validation chooses $t$, substituting that random round into a fixed-round risk expression does not yield post-selection risk. Examine learning rate, capacity per round, and training budget jointly. Evaluate the full selection procedure on independent data.

### 5.2 Distinguish the round limit, stopping round, selected round, and delivered round

Take round zero to mean a model with no trained trees. The five counts below describe a fresh fit. When continuing training, record existing rounds and new rounds separately and specify where each interface starts counting.

| Symbol | Meaning | Check |
|---|---|---|
| $T_{\max}$ | Maximum rounds allowed for this fit | Read the effective configuration and resolve conflicting limits. |
| $T_{\mathrm{fit}}$ | Rounds completed | Inspect round histories and the exit reason. Evaluation count alone is insufficient if evaluation skips rounds. |
| $B$ | Number of selected rounds | Check what entry zero represents in [Chapter V §9.2](../boosting/delivery.md#92-distinguish-the-selected-completed-and-deployed-rounds). With one score per round, the best index $b$ gives $B=b+1$ if entry zero follows the first round, or $B=b$ if it precedes training. For sparse logs, use the recorded round number. A reported round count needs no conversion. |
| $T_{\mathrm{file}}$ | Rounds saved and loadable | Reload the model and check for trimming and the actual contributions available. |
| $T_{\mathrm{use}}$ | Rounds used for one prediction | Log the prediction interface, start, end, and endpoint conventions. Compare explicit ranges with defaults. |

For predictions starting at the first round with immutable earlier contributions, delivery of the selected prefix should satisfy $T_{\mathrm{use}}=B\le T_{\mathrm{file}}\le T_{\mathrm{fit}}\le T_{\max}$. Also fix the initial prediction and external offsets when comparing values. Omitting early rounds can give a different function for the same count. In $K$-class prediction with scalar-leaf trees built separately per class and $P$ parallel trees per class per round, $B$ rounds contain $BKP$ physical trees. Count vector-leaf trees according to their actual structure. XGBoost [`iteration_range`](https://xgboost.readthedocs.io/en/release_3.2.0/prediction.html) counts rounds with an inclusive start and exclusive end. End zero invokes default behavior. Construct and verify the initial prediction separately if that is the required output.

**When training reaches the limit.** If selection falls near the limit, inspect recent training and validation losses, performance in important groups, and actual changes in the latest rounds. If validation loss keeps falling and both training and serving budgets allow it, prespecify a comparison with a larger limit and all else fixed. If selection occurred early and deterioration persisted, first check the rounds used at delivery and the stopping rule. If both losses plateau, check whether useful splits remain possible and whether the step size and numerical precision permit a nonzero update. If a few reordered queries cause abrupt changes, inspect their weights and the number of independent sources. Repeatedly extending patience creates more opportunities to select a chance peak on the same validation set.

### 5.3 Verify prediction interfaces on a trajectory that can be calculated by hand

Use identical training inputs, training responses of 1, stopping-set responses of $7/8$, and initial prediction 0. Under squared loss, an unpenalized single-leaf tree fits the mean current residual. With learning rate $1/2$, round $t$ predicts $1-2^{-t}$. Monitor root mean squared error (RMSE) on the stopping set. Stop after two consecutive rounds without strict improvement, with a ten-round limit. The constructed responses test implementation behavior and provide no generalization estimate.

| Round | Prediction | Stopping-set RMSE | Round selected so far | Consecutive rounds without improvement |
|---:|---:|---:|---:|---:|
| 1 | 0.5 | 0.375 | 1 | 0 |
| 2 | 0.75 | 0.125 | 2 | 0 |
| 3 | 0.875 | 0 | 3 | 0 |
| 4 | 0.9375 | 0.0625 | 3 | 1 |
| 5 | 0.96875 | 0.09375 | 3 | 2 |

**Measured check. Two interfaces read the same file.** The check and §5.4 use XGBoost 3.2.0 on the CPU. Compare the native predictor, the wrapper and the saved state at the best round on identical inputs. Test both the full and trimmed files. After each update, copy the current model bytes before checking for early stopping. Combining these actions in one callback avoids a later callback [being skipped](https://github.com/dmlc/xgboost/blob/v3.2.0/python-package/xgboost/callback.py#L248-L269) when an earlier one has already requested a stop. Create a fresh callback for every fit.

Both ordinary `gbtree` fits completed five rounds with `best_iteration=2`. Without trimming, the five counts were $(10,5,3,5,3)$ or $(10,5,3,5,5)$ depending on the prediction interface. The [wrapper](https://github.com/dmlc/xgboost/blob/v3.2.0/python-package/xgboost/sklearn.py#L1388-L1399) returned 0.875 by default and the [native interface](https://github.com/dmlc/xgboost/blob/v3.2.0/python-package/xgboost/core.py#L2603-L2614) returned 0.96875. Setting `iteration_range=(0,3)` explicitly restored 0.875. With `save_best=True`, the file contained only three rounds and both defaults returned 0.875. A trimmed file alone establishes that three rounds remain. It cannot verify that training continued for another two.

### 5.4 What if later rounds change earlier tree weights?

Suppose the raw prediction after round $t$ is $f_0(x)+\sum_{j=1}^t a_{j,t}h_j(x)$, where tree outputs $h_j$ remain fixed after construction and $a_{j,t}$ are their weights at that time. Selecting the first $B$ rounds after training to $T$ gives the following difference from the prediction at round $B$.

$$
\widetilde f_{B\mid T}(x)-f_B(x)
=\sum_{j=1}^{B}(a_{j,T}-a_{j,B})h_j(x).
$$

Unchanged earlier weights guarantee zero difference. For a single input, cancellation can also yield zero. If leaf values or the initial term can change, version them as well.

Dropouts meet Multiple Additive Regression Trees (DART), introduced by [Korlakai Vinayak and Gilad-Bachrach (2015)](https://proceedings.mlr.press/v38/korlakaivinayak15.html), temporarily drops a random subset of existing trees when adding a tree, then adjusts the weights. Under XGBoost’s [tree normalization](https://xgboost.readthedocs.io/en/release_3.2.0/tutorials/dart.html), dropping $k>0$ trees at learning rate $\eta$ multiplies each dropped tree’s old weight by $k/(k+\eta)$. The new tree receives a factor of $1/(k+\eta)$ on top of leaf values that already include the learning rate. These multipliers apply to different contributions.

**Measured check. The best score is zero but the reloaded model makes an error.** For the `dart` variant of §5.3, the stopping-set response is 0.5. Drop all old trees each round to remove sampling variation. Each new tree fits response 1 from a prediction of zero, giving a single leaf of $1/2$ after shrinkage. The first round has no old trees, so its weight is 1. The table gives the corresponding theoretical predictions and weights.

| Round | Tree weights at round end | Prediction from all trees | First tree alone at that time | Stopping-set RMSE |
|---:|---|---:|---:|---:|
| 1 | $(1)$ | $1/2$ | $1/2$ | 0 |
| 2 | $(2/3,2/3)$ | $2/3$ | $1/3$ | $1/6$ |
| 3 | $(8/15,8/15,2/5)$ | $11/15$ | $4/15$ | $7/30$ |

Round one won and training stopped after round three. In XGBoost 3.2.0 the [`save_best=True` branch](https://github.com/dmlc/xgboost/blob/v3.2.0/python-package/xgboost/callback.py#L492-L508) slices the model after training and writes back the best index and score. The trimmed file reported `best_score=0` and contained one tree, yet the sole `weight_drop` value was 0.53333336 and the reloaded prediction was 0.26666668. Keeping all three trees gave 0.73333335 with the native default and 0.26666668 with either an explicit first-round range or the wrapper default. Only restoring the state saved at round one recovered 0.5 in this replay. In exact arithmetic the full and trimmed files both give absolute error $7/30$ under the native default, with opposite signs of the prediction error. Recomputing a single aggregate loss would miss the difference.

**What to save in practice.** If only the current best predictor is needed, evaluate improvement under the agreed rule in the same callback. On improvement, write the model and associated external state to a fresh location, read them back, verify them, and then redirect the pointer to the best version. Keep the metric history and a separate selection record. To change metrics later, also retain necessary predictions per round or enough state to recover each round. Copying every round above tests a tiny model. With approximately constant growth in bytes per round, retaining every full snapshot requires storage quadratic in the round count. Keeping only the latest best snapshot limits resident storage, but cumulative writes may still grow quadratically if every round improves. Model bytes alone may omit optimization state needed to resume training.

## 6. How to reconstruct selection evidence and states that a prefix cannot recover

### 6.1 Replay stopping decisions from monitoring records

Orient each scalar evaluation as a higher-is-better score $s_t$, such as $s_t=-\mathrm{RMSE}_t$. Determine which evaluation times qualify for selection first. Consider a common rule with evaluation every round, initial selection of round one, minimum improvement $\delta\ge 0$, and positive integer patience $p$. Write $b_t$ for the round selected through round $t$.

$$
b_1=1,\qquad
b_t=
\begin{cases}
t,&s_t>s_{b_{t-1}}+\delta,\\
b_{t-1},&\text{otherwise}.
\end{cases}
$$

Stop at the first $t-b_t\ge p$ or when the round budget runs out, whichever comes first. Ties retain the earlier round and $B=b_{T_{\mathrm{fit}}}$ at termination. To include the initial prediction, initialize $b_0=0$ instead. With less frequent evaluation, specify whether patience counts checks or training rounds. Changing log display frequency alone usually leaves check times unchanged. For nonfinite or missing metrics, identify the failed evaluation unit and halt or exclude invalid fits according to a predefined rule. Treating these values as ordinary failures to improve can disguise numerical failure as normal early stopping.

**Minimum improvement can change both selection and stopping.** XGBoost 3.2.0 [`EarlyStopping`](https://github.com/dmlc/xgboost/blob/v3.2.0/python-package/xgboost/callback.py#L393-L454) updates the best record using strict inequalities. Repeat `replay("gbtree", .875, False, delta)` from §5.3, changing only `min_delta`. Round three can miss selection despite zero error.

| $\delta$ | Does the 0.25 improvement at round two qualify? | Round three versus the incumbent | Observed $B$ | Observed $T_{\mathrm{fit}}$ | Wrapper default |
|---:|---|---|---:|---:|---:|
| 0 | Yes | Improves by 0.125 and qualifies | 3 | 5 | 0.875 |
| 0.125 | Yes | Improves by exactly 0.125 and fails to qualify | 2 | 4 | 0.75 |
| 0.25 | No | Improves over round one by 0.375 and qualifies | 3 | 5 | 0.875 |

Taking the minimum of a recorded curve can therefore select the wrong model. Raising the improvement threshold can even delay stopping. To use a minimum improvement to limit training time while delivering the lowest-loss state actually computed, maintain separate records for patience and delivery, each with its own tie rule. Keep budgets and best states from the same run together.

**Converting monitoring metrics.** With $\delta=0$, applying one fixed strictly increasing transformation to all scores preserves improvements and ties in exact arithmetic. For $s'_t=a s_t+b$, $a>0$, use $a\delta$ to preserve the recurrence. Nonlinear transformations require round-specific checks. If the incumbent RMSE is $r$ and the next RMSE must decrease by strictly more than $\delta$, then for $r>\delta$ the equivalent decrease in mean squared error must exceed

$$
r^2-(r-\delta)^2=2r\delta-\delta^2.
$$

When $r\le\delta$, even zero error cannot qualify. Switching from RMSE to mean squared error with the same positive tolerance or a conversion based only on the initial error can change selection. Averaging square roots across folds may not even be a monotone function of pooled mean squared error. Check aggregation order first.

**The monitored quantity can also change the fit.** This XGBoost release [defaults to the last metric on the last evaluation set](https://github.com/dmlc/xgboost/blob/v3.2.0/python-package/xgboost/callback.py#L456-L490). Use the ordinary trees in §5.3, remove the explicit callback, and set `early_stopping_rounds=2`. Supply two evaluation sets with identical inputs and constant targets 0.5 and 0.875. In that order the observed counts were $(B,T_{\mathrm{fit}})=(3,5)$. Reversing them gave $(1,3)$. Recheck the effective monitor whenever adding a dataset or metric for observation alone. For custom metrics, state the direction and check whether the callback receives raw scores or values after the inverse link.

**When rounded logs identify the selected state.** If each displayed value $\tilde s_t$ differs from the actual comparison value by at most $e$, the error in any score difference is at most $2e$. Replay from the first round. Given the previous incumbent $b$, $\tilde s_t-\tilde s_b>\delta+2e$ confirms improvement, while $\tilde s_t-\tilde s_b\le\delta-2e$ rules it out. Otherwise, recover the full-precision history or propagate both possibilities. If two score sequences compatible with the logs imply different selected or stopping rounds, the records cannot uniquely recover the decision. At exact thresholds, also check floating-point types and the order of subtraction. If stopping reads rounded strings directly, reconstruct what that interface saw at its own precision, then judge whether that precision meets the design.

### 6.2 How implementations count consecutive rounds without improvement

Even on identical validation data, an implementation may compare against the incumbent, the start of a window, or separate best values for multiple metrics. Establish the comparison rule before carrying over patience. The LightGBM and CatBoost entries below draw on release code and interface documentation. The other two entries include reported runtime checks.

| Entry point | Comparison and stopping | Identify the state for delivery |
|---|---|---|
| XGBoost 3.2.0, `EarlyStopping` | Compares each round with the incumbent. Set `data_name`, `metric_name`, and `maximize` for dataset, metric, and direction. | Add one to zero-based `best_iteration`. When earlier contributions can change, verify snapshots as in §5.4. |
| scikit-learn 1.7.1, `HistGradientBoostingRegressor` | [Compares with the start of a window](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py#L1201-L1217). With `scoring="loss"` it records negative loss, including [the initial value at round zero](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py#L769-L805). | `n_iter_` counts completed rounds. To deliver the best state over the entire trajectory, select and verify [staged predictions](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py#L1393-L1404) explicitly. The first corresponds to round one. |
| LightGBM 4.6.0, `train` with `early_stopping` | [Compares each validation set and metric combination separately](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/python-package/lightgbm/callback.py#L410-L437). Even `first_metric_only=True` can check multiple validation sets. [DART disables this callback](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/python-package/lightgbm/callback.py#L327-L334). | [Positive `best_iteration` already counts rounds](https://github.com/lightgbm-org/LightGBM/blob/v4.6.0/python-package/lightgbm/engine.py#L338-L351). Record the combination that triggered stopping. Read `current_iteration()` and verify `num_iteration` at saving and prediction. |
| CatBoost 1.2.8, CPU, `early_stopping_rounds` | Uses the [`Iter` detector](https://github.com/catboost/catboost/blob/v1.2.8/catboost/python-package/catboost/core.py#L2301-L2305). Check the best iteration against the [selection metric on the last validation set](https://github.com/catboost/catboost/blob/v1.2.8/catboost/libs/train_lib/train_model.cpp#L458-L475). | `get_best_iteration()` is zero-based. Check [`use_best_model` and `best_model_min_trees`](https://github.com/catboost/catboost/blob/v1.2.8/catboost/libs/train_lib/train_model.cpp#L523-L534), then read back `tree_count_`. |

**Testing precedence across validation sets.** For LightGBM and CatBoost, use the same controlled comparison in the target environment. Set $y=x$ with four repetitions each of $x=-1,1$ and initialize at zero. Disable sampling and regularization. Update each group by its mean residual once per round at learning rate 0.5. First reduce minimum leaf support enough to allow the split and verify predictions of $(1-2^{-t})x$ at round $t$. Supply two validation sets with targets $0.5x$ and $0.875x$, respectively, and monitor RMSE. The curves should first reach zero in rounds one and three. Use a nine-round limit, patience two, and zero minimum improvement. Swap validation set order. Record the triggering dataset, best round, completed rounds, and reloaded prediction at $x=1$. If the assumed trajectory fails, inspect initialization, minimum leaf support, and leaf updates first. This analytical comparison supplies no measured results for either library.

In scikit-learn 1.7.1, histogram boosting with round zero recorded stops at $t\ge p$ when

$$
\max_{t-p<j\le t} s_j\le s_{t-p}+\mathrm{tol}.
$$

This differs observably from §6.1. Include the initial value in both rules, set $p=2$ and both tolerances to 0.1, and use scores $(0,0.08,0.12,0.15,0.14)$. The window rule stops in round three because $0.15\le0.08+0.1$. With incumbent comparison, round two improves over initialization by 0.12. Round three is the first failure to improve and round four triggers stopping. This arithmetic comparison isolates the rules from the libraries’ training trajectories.

**Measured check. Initialization, staged predictions, and retained rounds.** Use one training feature $x=(-1,1)$ with $y=x$ and the same inputs in the stopping set with target $0.875x$. Set `HistGradientBoostingRegressor` to `max_iter=10, max_depth=1, max_leaf_nodes=2, min_samples_leaf=1, learning_rate=0.5, early_stopping=True, scoring="loss", tol=0, n_iter_no_change=2, random_state=0`. Pass `X_val,y_val` explicitly to `fit`. The observed `validation_score_` values were negative half mean squared errors, with the near-zero term rounded for display.

$$
(-0.3828125,\ -0.0703125,\ -0.0078125,\ 0,\ -0.001953125,\ -0.00439453125).
$$

At $x=1$, the third `staged_predict` output was about 0.875. After local serialization and reloading the trusted object in the same environment, `n_iter_=5` and the default prediction was about 0.96875. Changing only the validation target to zero made round zero best. Training completed two rounds and predicted about 0.75 by default. To deliver round zero, recover the original constant prediction. With `early_stopping="auto"` in the original experiment, `validation_score_` was empty and training ran all ten rounds for the reason in §2.5. Together with the interfaces in [Chapter V §5.5](../boosting/histogram.md#55-verify-that-validation-actually-activates-stopping) and [§9.2](../boosting/delivery.md#92-distinguish-the-selected-completed-and-deployed-rounds), these cases require recovery logic to distinguish missing monitoring records, an optimal initial prediction, and an optimal first round. A single default round number cannot represent all three.

### 6.3 Independently recompute a ranking metric used for stopping

For each query $q$, fix candidates, relevance judgments, tie rules, and cutoff $K$. Let $G_{qt}$ be discounted cumulative gain under the order at round $t$, and $I_q$ the ideal gain under the same evaluation definition. For complete judgments and $I_q=0$, assign score $z$. Let query weights $a_q\ge0$ have positive sum. Query-weighted normalized discounted cumulative gain (NDCG) is

$$
s_t=\frac{\sum_{I_q>0} a_q G_{qt}/I_q+z\sum_{I_q=0}a_q}
{\sum_q a_q}.
$$

The denominator must include all queries assigned a score by the agreed rule. If excluding queries with zero ideal gain, remove them from both numerator and denominator. Unjudged queries do not qualify as zero ideal gain on that basis. Libraries that evaluate only supplied candidates cannot include absent queries and candidates automatically. Retain the query list and external judgments separately when the operational metric covers a broader population. First reconstruct the engine’s actual selection, then determine whether it meets the delivery requirements.

**Arithmetic check. Identical rounds can yield different release decisions.** [Chapter IX §4.3](../ranking/fit.md#43-check-comparisons-splitting-and-reloading-on-six-rows) and [§4.6](../ranking/fit.md#46-check-ties-queries-without-positives-and-weighted-ndcg-independently) check the metric list after reload and scoring for queries with zero ideal gain, respectively. Here, recalculate the selected round, stopping round, and absolute release threshold separately. Two queries have binary labels $(1,0)$ and $(0,0)$ and weights $(1,3)$. Set $K=1$. Query one places the negative item first at rounds one and four and ranks correctly at rounds two and three. Query two never has a positive. With $r_t$ the score for query one, $s_t=(r_t+3z)/4$. Replay §6.1 with strict improvement and patience two.

| Zero ideal gain rule | Four scores | Selected round | Stopping round | Best score at least 0.9? |
|---|---|---:|---:|---|
| $z=1$ | $(3/4,1,1,3/4)$ | 2 | 4 | Yes |
| $z=0$ | $(0,1/4,1/4,0)$ | 2 | 4 | No |

With fixed queries, weights, and judgments, changing $z$ adds a constant and preserves absolute differences. Recheck this conclusion if queries change across rounds, improvement thresholds are relative, or procedures have different coverage. Multiplying all weights by a positive constant should preserve each curve. Hold predictions fixed for this check. Refitting would mix the effects of training weights into the metric audit.

**Measured check. Change only evaluation weights and supplied scores.** In the native XGBoost 3.2.0 CPU interface, set `num_boost_round=0` and control the order of query one with `base_margin`. Break ties by input order in this example. Four independent calls cover two orders and two weight scales. The four-round sequence above was specified separately to replay stopping.

| Group weights | Query one | Independent calculation for $z=1$ | Observed `ndcg@1` | Observed `ndcg@1-` |
|---|---|---:|---:|---:|
| $(1,3)$ | Correct | 1 | 0.500 | 0.250 |
| $(1,3)$ | Incorrect | 0.75 | 0.250 | 0 |
| $(10,30)$ | Correct | 1 | 0.275 | 0.250 |
| $(10,30)$ | Incorrect | 0.75 | 0.025 | 0 |

Under the [metric definition](https://xgboost.readthedocs.io/en/release_3.2.0/parameter.html#learning-task-parameters), the minus suffix specifies $z=0$. Its results agreed with independent calculations here. The default results matched $(a_1 r_t+1)/(a_1+a_2)$. In this release, the [CPU branch](https://github.com/dmlc/xgboost/blob/v3.2.0/src/metric/rank_metric.cc#L372-L400) adds 1 directly to the numerator for zero ideal gain, while [final normalization](https://github.com/dmlc/xgboost/blob/v3.2.0/src/metric/rank_metric.cc#L268-L280) still divides by the sum of group weights. On this fixed sequence, the error again produces only a constant shift. Recompute scores round by round to verify whether selection holds. Reassess any release decision based on an absolute score.

Across all four checks, predictions were identical before and after reloading, while evaluation output changed from three metrics to `ndcg@1` alone. Restoring the ordered metric list restored the original output. The default cutoff here comes from the [ranking objective settings](https://github.com/dmlc/xgboost/blob/v3.2.0/src/objective/lambdarank_obj.cc#L285-L293). When the last metric controls monitoring, reloading can therefore switch continued monitoring from `ndcg@2` to `ndcg@1`. With query one ordered incorrectly and group weights $(1,3)$, the observed scores were 0.40773244 and 0.25, respectively. Even when every group has positives, changing the cutoff changes which positions affect selection.

### 6.4 Recover models fitted in several stages and bags

Consider an additive model with $R$ outer bags. Each bag learns a function from its own training and validation split. Assume shared bins, real scalar scores, and a weighted average over bags. Let $j$ index terms, $b_j(x)$ locate the bin for term $j$, $h_{rj}$ be the retained term table for bag $r$, and $\beta_{0r}$ its intercept. For $w_r\ge0$ and $\sum_r w_r=1$, the aggregated score is

$$
F(x)=\sum_{r=1}^R w_r\left[\beta_{0r}+\sum_j h_{rj}(b_j(x))\right]
=\bar\beta_0+\sum_j \bar h_j(b_j(x)).
$$

If serving needs only this score, align coordinates and save the weighted tables $\bar h_j$, intercept $\bar\beta_0$, and binning rules. More information is necessary to remove a bag, change weights, recover between-bag variation, or review selection within each bag. Two equally weighted bags returning $u+v$ and $u-v$ have mean $u$ for every $v$. Aggregate tables cannot identify the original functions uniquely. If prediction requires an inverse link, check where averaging occurs relative to that transformation.

**Measured check. Which steps did two bags retain after executing three and five?** This check used the Explainable Boosting Machine (EBM) in InterpretML 0.6.9. Apple Clang 17.0.0 compiled the native library following the [v0.6.9 macOS ARM release build](https://github.com/interpretml/interpret/blob/v0.6.9/build.sh#L698-L720), paired with the matching Python implementation. The isolated environment used NumPy 2.1.2, pandas 3.0.5, Python 3.12.9, SciPy 1.15.2 and scikit-learn 1.7.1. Switching to NumPy 2.3.2 on this machine raised `ctypes.ArgumentError` during Boolean argument conversion in [`measure_feature`](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/utils/_native.py#L600-L610). All reported results below come from the former environment.

The only numeric term is $x=\pm1$. Both bags use the same eight training rows with $y=x$. Each also has eight separate validation rows with responses $x/4$ and $x/2$, respectively. Positive and negative inputs are equally frequent and the intercept is zero. Set a ten-round limit, disable initial smoothing and greedy updates, and use learning rate 0.2. Set `early_stopping_rounds=2` and `early_stopping_tolerance=0`. One update per round creates one leaf at each end, giving candidate function $[1-0.8^t]x$ at step $t$. With validation target $cx$, validation mean squared error is $(1-0.8^t-c)^2$.

| Outer bag | $c$ | Validation mean squared errors in execution order | Steps executed | Retained function | Last candidate |
|---|---:|---|---:|---|---|
| 1 | 0.25 | 0.0025, 0.0121, 0.056644 | 3 | $0.2x$ | $0.488x$ |
| 2 | 0.5 | 0.09, 0.0196, 0.000144, 0.00817216, 0.0296941824 | 5 | $0.488x$ | $0.67232x$ |

Compare each bag’s selected update with the stored term tables and the reloaded prediction. In `bags`, positive entries give training multiplicities, the absolute values of negative entries give validation multiplicities, and zero excludes a row from that bag. Reusing training rows deliberately isolates the effect of the validation targets. The bags are not independent generalization trials.

The observed `best_iteration_=[[3,5]]` accompanied bag weights $(8,8)$ and term values $(-0.2,0.2)$ and $(-0.488,0.488)$ in the two occupied bins. With cut point and intercept both zero, the aggregate predicted $0.344x$ on these inputs. Averaging the final steps implied by the counts would give $0.58016x$. Averaging the selected step counts 1 and 3 and refitting both bags for two steps would give $0.36x$. Even identical binning and per-step fitting cannot make these three results interchangeable.

When the early stopping window is active, this release [retrieves the best model and separately returns the executed `step_idx`](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/glassbox/_ebm/_boost.py#L267-L309). The field `best_iteration_` collects counts from the [main effects stage](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/glassbox/_ebm/_ebm.py#L1125-L1141) and, where present, the [interaction stage](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/glassbox/_ebm/_ebm.py#L1401-L1421). Bag terms and intercepts also undergo [centering and weighted aggregation](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/glassbox/_ebm/_utils.py#L199-L220). The known update path in this example lets us infer retained steps from term values. In real models with many terms, an update may affect only one term and several update paths can produce the same table. Final parameters generally cannot recover the history uniquely.

### 6.5 What each verification step establishes

| Judgment | Minimum check | If evidence is missing |
|---|---|---|
| The delivered function matches the selected function | For fixed requests, compare initial terms, raw scores, and final outputs at selection and after reload. For multiple bags, also check bins, term tables, intercepts, and weights. | If only current outputs can be verified, retain those results and their scope. Withdraw claims of identity with the historical selection. |
| The stopping procedure selected according to the rules | Replay the full monitoring sequence with the actual configuration and order. Check initial selection, each update, and exit reason round by round. Independently recompute key rounds from checkpoints or saved validation predictions. | Logs alone support replay of decisions on logged values. Metric computation remains unverified. Repeat selection if discrepancies could change the selected state. |
| Another selection rule would also accept the model | Establish whether all candidate states required by the new rule were observed. Reevaluate using its metrics and data eligibility. | If training stopped before the new rule would have stopped, the history cannot determine later results. Extend the same trajectory or run the full procedure separately. |
| A refit on more data is justified | Specify whether the objective, round budget, stopping rule, or a particular selected state must be preserved. Describe changes in transformations, bins, and available supervision separately. | Record selection and refitting separately. Verify the refitted model as a new predictor. |

If the stopping metric also triggers learning rate decay, sampling changes, or candidate elimination, changing the metric can alter the trajectory as early as the next step after the first differing trigger. Existing predictions per round can answer which step another rule would choose along this fixed path. To assess a new training procedure, refit from the earliest affected state and keep final evaluation data independent.
