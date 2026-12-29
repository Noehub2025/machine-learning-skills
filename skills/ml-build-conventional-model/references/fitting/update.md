# Resume, update or retrain

Chapter X · [§1–2](selection.md) · [§3](stages.md) · [§4](penalties.md) · [§5–6](stopping.md) · [§7](refit.md) · **§8–9** · [§10–12](release.md)

Specify the procedure to reproduce. A matching prediction does not establish that the next update will match. Use §9 for what each type of update must retain.

[8. Resuming training, warm starts, incremental updates, and fresh fits](#8-resuming-training-warm-starts-incremental-updates-and-fresh-fits) · [9. What fitting evidence should you retain behind a prediction?](#9-what-fitting-evidence-should-you-retain-behind-a-prediction)

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0. The LightGBM and CatBoost comparisons use source or documentation.

Follow the regularized leader (FTRL).

## 8. Resuming training, warm starts, incremental updates, and fresh fits

### 8.1 Define the reference procedure first

Continuing training has at least four meanings. Specify whether old data reenter, whether old contributions can change, the time order, and the objective. Even the same `fit` method can serve different purposes under different settings.

| Purpose | Reference procedure | Acceptable differences | Most informative test |
|---|---|---|---|
| Recover after failure | The same procedure runs the remaining steps uninterrupted. | Numerical variation within agreed tolerances | Compare predictions around the interruption, the next update, subsequent trajectory, and stopping decision. |
| Accelerate with a warm start | Solve the new objective from scratch to specified accuracy. | Intermediate trajectory and iteration count | Compare objective values, optimality, feasibility, and time. |
| Learn incrementally | Update continuously in the prescribed order of information arrival. | The result may differ from the batch optimum. | At each time, predict before updating and compare alternatives with the same available history. |
| Reestimate | Fit eligible records in the current window using the specified rule. | The old trajectory may be discarded. | Check independent quality before deployment, key populations, update delay, and downstream compatibility. |

A strictly convex objective with an attained unique solution gives a clear reference for warm starts when both solvers achieve the same accuracy. Under convexity alone, equivalent optima may predict differently beyond training support. With early termination, nonconvexity, or greedy structure construction, the initial state is part of the candidate itself. Adding trees to a forest leaves old partitions fixed. Appending ordinary additive boosting rounds fits corrections under the current objective starting from the old function. Neither operation reselects historical split points in old trees.

**Begin with a controlled comparison.** Pause at $S_t$ and copy the next records, their order, timestamps, weights, and all external inputs. Continue one branch uninterrupted and save and reload the other before updating. Compare responses before the update, then the next raw scores, parameter changes, counts, random draws, and stopping state. If the first step has zero gradient or triggers no periodic operation, continue to the first informative update, learning rate change, bin refresh, or validation call. One match is local evidence. A long-term trajectory guarantee also requires showing that each transition can recover all state needed for the next.

### 8.2 Identical prediction functions can take different next steps

For one feature $x=1$ in every observation, no intercept or regularization, and half squared loss, let the learning rate for update $t$ be $\eta_t=0.5/\sqrt t$. Starting at $t=1,b=0$, use

$$
b^+=b+\eta_t(y-b).
$$

A response of 2 produces $b=1$. Any number of subsequent responses of 1 leave the coefficient unchanged while increasing the update count. Append response 3 to histories with 1 and 4 updates completed. The new slopes are $1+1/\sqrt2$ and $1+1/\sqrt5$. The current slope suffices to reproduce every current prediction but cannot determine the next update size.

**Measured check.** In scikit-learn 1.7.1, the stochastic gradient descent regressor `SGDRegressor` resets `t_` in its [internal `fit` path](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_stochastic_gradient.py#L1537-L1565). Setting `warm_start=True` can retain the starting coefficients. A one-pass update through [`partial_fit`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_stochastic_gradient.py#L1495-L1535) uses [the accumulated count](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_stochastic_gradient.py#L1664-L1749). Both histories below start with `partial_fit`. For each history, both subsequent calls restore from the same trusted byte copy.

| Responses processed | Slope and `t_` before recovery | One more `partial_fit` | One warm-started `fit` |
|---|---|---|---|
| $(2)$ | $(1,2)$ | $(1.707107,3)$ | $(2,2)$ |
| $(2,1,1,1)$ | $(1,5)$ | $(1.447214,6)$ | $(2,2)$ |

Here `t_` is one plus the number of sample updates completed. Both calls run successfully with different meanings. This example disables shuffling and averaging and establishes nothing about retention of schedulers, random data iterators, or batch boundaries. With iterate averaging enabled, distinguish current parameters, cumulative averages, and publicly exposed coefficients. For new classes, check the full class set registered on the incremental classifier’s first call. Align permutations of known classes by identity. A class with no previously allocated parameters generally requires a new output space and training plan.

[McMahan et al. (2013, Algorithm 1)](https://research.google/pubs/ad-click-prediction-a-view-from-the-trenches/) used Follow-the-Regularized-Leader with proximal regularization (FTRL-Proximal) for ad click prediction, accumulating information per coordinate. With cumulative squared gradient $n_j$ and new gradient $g_j$, the adaptive scale increment contains $\sqrt{n_j+g_j^2}-\sqrt{n_j}$. Two coordinates both currently weighted zero may have different $n_j$ and accumulated linear terms. Exporting only nonzero weights suits some sparse scoring procedures. Restoring online learning requires these additional states or enough history to reconstruct them.

### 8.3 Boosting may append trees while restarting the learning rate

In XGBoost 3.2.0’s native interface, `xgb_model` supplies an initial model and `num_boost_round` specifies rounds to append in this call. The [training loop](https://github.com/dmlc/xgboost/blob/v3.2.0/python-package/xgboost/training.py#L183-L211) starts local numbering at zero. [`LearningRateScheduler`](https://github.com/dmlc/xgboost/blob/v3.2.0/python-package/xgboost/callback.py#L272-L310) sets the rate at round end, so the initial parameters must supply the first rate of this call. Saving the final model alone does not preserve the next round’s schedule.

**Measured check.** Use four identical records, squared loss, response 1, initial prediction 0, no leaf penalty, and one leaf per round. The intended learning rates are $1/2,1/4,1/8,1/16$. With $f_t$ the prediction after round $t$, $1-f_t=(1-\eta_t)(1-f_{t-1})$. After two rounds, $s=2$ updates are complete. Treating the first resumed round as the first overall repeats excessively large learning rates for both resumed rounds.

| Trajectory | Round 1 | Round 2 | Round 3 | Round 4 |
|---|---:|---:|---:|---:|
| Uninterrupted | 0.5 | 0.625 | 0.671875 | 0.6923828125 |
| Restore model and restart schedule | 0.5 | 0.625 | 0.8125 | 0.859375 |
| Restore model and schedule position | 0.5 | 0.625 | 0.671875 | 0.6923828125 |

This check removes effects of splitting, subsampling, and data changes. In practice, identify whether the loaded model represents the latest trajectory state or an earlier selection. If training stopped at 80 but only the round-60 model remains, the next step depends on the purpose. Continuing the trajectory after round 80 requires restoring its state. A deliberate branch from round 60 should be recorded as a separate fit starting from that state under new rules. The tree weight conditions in §5.4 also govern whether slicing recovers the function.

Stateful callbacks additionally need best scores and positions, counts since improvement, changed hyperparameters, and evaluation history. A fresh callback of the same name restores only its initial rule. See the [XGBoost 3.2 continuation example](https://xgboost.readthedocs.io/en/release_3.2.0/python/examples/continuation.html) and [model files versus memory snapshots](https://xgboost.readthedocs.io/en/release_3.2.0/tutorials/saving_model.html). A comparison isolates saving and reloading only when random draws and input order are controlled on both paths.

### 8.4 When are exact incremental updates possible?

Coefficients alone generally cannot recover a solution after adding data. Suitable statistics retained during training can sometimes reconstruct **the new batch solution** exactly without the original processing order. Fix feature definitions and imputation rules. Let $x_i\in\mathbb R^p$ include the intercept column, $w_i\ge0$, and $P$ be a fixed positive semidefinite penalty matrix, usually with a zero intercept row and column. For the ridge-type objective

$$
\sum_i w_i(y_i-x_i^\top b)^2+\lambda b^\top P b
$$

retain the unpenalized data statistics

$$
A=\sum_i w_i x_ix_i^\top,\qquad
g=\sum_i w_i x_i y_i,\qquad
W=\sum_i w_i.
$$

If $A+\lambda P$ is positive definite, the solution satisfies $(A+\lambda P)b=g$. Add a batch by adding its three corresponding quantities. For a revision from $(w,x,y)$ to $(w',x',y')$, subtract the old contribution before adding the new one. A label-only revision leaves $A$ unchanged and adds $wx(y'-y)$ to $g$. Appending the revision as a new row counts the record twice. Training residual sum of squares additionally requires $\sum_i w_i y_i^2$. Removing records by time period requires retaining contributions for each removable unit or enough raw data to reconstruct them.

**Handling penalties under time decay.** Suppose each period multiplies past data weights by $\rho\in(0,1]$. With fixed sum-scale $\lambda$, write $H_t=A_t+\lambda P$ and let $A^{\rm new}_t$ denote the cross-product matrix for period $t$ arrivals. Then

$$
H_t=\rho H_{t-1}+A^{\rm new}_t+(1-\rho)\lambda P,\qquad
g_t=\rho g_{t-1}+g^{\rm new}_t .
$$

Omitting the last penalty correction decays the existing penalty too. For fixed mean-loss $\lambda_2$, use $H_t=A_t+\lambda_2 W_tP$ with $W_t=\rho W_{t-1}+W_t^{\rm new}$. The penalty correction to add this period is then $\lambda_2 W_t^{\rm new}P$. Update code must distinguish data contributions from penalty terms. See [Goel, Bruce, and Bernstein (2020)](https://arxiv.org/abs/2003.03523v1) on forgetting and lack of persistent excitation in recursive least squares.

**Arithmetic check.** Set $x=1$ without an intercept, use one old record $(y,w)=(2,1)$, and let $\lambda=P=1$. Initially $H=2,g=2$ and the slope is 1. Halving the old data weight and adding $(4,1)$ gives $A=1.5,g=5$. The fixed total penalty solution is $5/2.5=2$. Halving the entire old $H$ and adding 1 incorrectly gives $5/2=2.5$. A fixed mean-loss penalty $\lambda_2=1$ gives yet another correct result, $5/3$. All three values are finite. Recompute the actual objective to distinguish them.

**Numerical and cost limits.** Dense $A$ takes $O(p^2)$ space. With a fixed total penalty and small batches of revisions, rank-one updates or downdates of a positive definite factorization typically take $O(p^2)$ operations per record. Deleting observations can destroy positive definiteness. Forming normal equations directly on an ill-conditioned design can amplify errors. Periodically compare with a solution from an orthogonal–triangular (QR) factorization or singular value decomposition of the original design, accounting for weights and penalties. Check residuals, minimum eigenvalues, and predictions. If new labels change imputation, target encoding, or tree-leaf features, affected historical $x_i$ also change. The three retained statistics generally no longer suffice.

The logistic regression gradient contains $\sum_i w_i x_i\sigma(x_i^\top b)$, which varies with $b$. Keeping $A,g,W$ alone is generally insufficient. Consider one feature, no intercept, all-negative labels, and equal unit weights with designs $(0,2)$ and $(\sqrt2,\sqrt2)$. Both have $A=4,g=0,W=2$, yet at $b=0$ the gradients of the summed loss are $1$ and $\sqrt2$. With only a few discrete input combinations, retaining weighted positive and negative counts per combination may suffice. Exact compression depends on both the model and the input support.

### 8.5 Decide when to retrain, how much history to use, and how often to update

For a stream of requests, first save the actual scores, versions, candidates, and decisions. Link arriving outcomes back to the original requests and apply the maturity rule before evaluation and updating. Old scores evaluate the service at the time. If an update needs gradients at current parameters, retain eligible inputs for rescoring. Applying residuals from days ago directly to today’s parameters implements a different algorithm with delayed gradients. Record event order, arrival order, and update order. Distinguish duplicate notifications, label revisions, and genuinely new observations.

**When a scheduled task starts, verify that the batch is fit for training.** Freeze the input snapshot before updating scaling statistics, vocabularies, model parameters, or processing offsets. Check each source table, time partition, and critical business group. Separate violations of the training definition from distribution shifts that need explanation. [Breck et al. (2019)](https://research.google/pubs/data-validation-for-machine-learning/) describe validation in production training pipelines. [TensorFlow Data Validation](https://www.tensorflow.org/tfx/guide/tfdv) distinguishes schema checks, training-serving skew, and drift between successive batches. Delayed feedback requires a separate check of label eligibility.

| Before fitting | Denominator or reference | Response to anomalies |
|---|---|---|
| Has all data arrived? | Check completion markers and cutoffs against the list of partitions due upstream. Use an independent request list to compare distinct request counts before and after joins, unmatched rates, and one-to-many expansion. | Quarantine the batch for missing required partitions, duplicate primary keys, or unexpected join cardinality. Similar row counts can conceal omissions and duplicates together. |
| Do fields still mean the same thing? | Check definitions, units, time bases, missing codes, and domains. For the same stable identifiers, compare raw values, derived values, and actual serving inputs. | Block fitting until units and meanings are clear. For a unit change, harmonize historical and incoming data before recomputing derived columns. Relaxing outlier thresholds alone leaves the error in place. |
| Can labels be used? | By request period and observation duration, count outcomes due, available, late, revised, and conflicting. Verify the version replaced by each backfill key. | Exclude immature rows or handle censoring as agreed. For duplicate backfills, version reversals, or unexplained clusters of label flips, pause affected updates and trace the first contaminated snapshot. |
| Does the change exceed known variation? | Compare missingness, unknown category rates, response distributions, and group support for matching weekdays, seasons, and observation durations. Prespecify thresholds and minimum denominators from eligible historical batches. | For distribution alerts alone, inspect upstream changes and traffic mix first. Once a genuine shift is confirmed, train a candidate in isolation and wait for mature outcomes to support activation. |

For label coverage, use the common maturity rule in §1.2 to derive the expected key set $E$ independently from the request table at cutoff $c$. Join to the available outcome keys $O$ and compute $\lvert E\cap O\rvert/\lvert E\rvert$. If both counts use distinct matched keys after an inner join, coverage will equal 1 whenever any record matches. Mark coverage as unevaluable when $\lvert E\rvert=0$. After a failed check, record the input snapshot identifier, affected scope, and last verified processing position. After repairs, replay from uncontaminated state. Meanwhile, continue serving the old model only if it still meets freshness and input requirements. Otherwise apply the predefined fallback.

**Seasonality determines what a short window discards.** Compare three history rules at each historical training cutoff $c$. Define sample age from request time as $a=c-t_i$. A rolling window retains eligible records with $0\le a<L$. An expanding window retains all eligible history and may multiply base weights by $2^{-a/H}$ with half-life $H>0$. A third option combines recent and same-season windows from previous years. Deduplicate by record identity and version before weighting each period. Align moving holidays by phase relative to the event. Check whether historical periods remain comparable after regime changes.

For seasonal period $S$, a window with $L<S$ excludes the same phase of the previous cycle. If maturity requires $h+d$ as in §1.2 and $L\le h+d$, the window contains no complete supervision at all. An expanding window retains older rows, but with $H=S/4$ two records one period apart with equal base weights give the earlier one just $1/16$ of the more recent weight. Compare total weight, independent entity counts, and mature labels per phase. Retained row count alone can overstate support. Use §4 to check penalty changes due to total weight. In [rolling-origin evaluation](https://otexts.com/fpp3/tscv.html), simulate successive label arrivals, fits, and activation times. Match actual forecast horizons and report losses separately for peaks, ordinary periods, and periods after regime changes. Without a full independently testable historical cycle, the benefit of same-season samples remains unconfirmed.

**Choosing an update method.** Establish eligible inputs and comparable windows first. The window determines which records enter the fit. The computation determines whether old state can be reused. A rolling window can also use a fresh fit each time.

| Choice | When to consider it | First comparison within the same window | When to stop or revert |
|---|---|---|---|
| Freeze the current model | Little mature feedback exists and changes in composition can still explain observed error changes. | Compare within the same strata of mature requests. | Conditional error deteriorates repeatedly or a hard constraint fails. |
| Accumulate updates | Representation and objective remain stable with little new data per update. | Replay from the same starting point in the same order and compare with the cumulative batch solution. | Contributions from old state cannot be verified or withdrawals from the window cannot be handled correctly. |
| Roll the window or decay weights | Recent-history approaches consistently outperform longer histories. | Fix cutoffs and update counts and compare across multiple forecast origins. | Short windows lack support for minority classes, entities, or seasons. |
| Refit from scratch | Historical representations must be rebuilt, old samples forgotten, or a contaminated trajectory repaired. | Match cutoffs and label eligibility under an affordable computation budget. | Refitting finishes too late or gains fail to cover extra costs and risks. |

**Valuing the wait.** Suppose two feasible options activate at $a_1,a_2$ with $a_1<a_2$. For requests in $[a_1,a_2)$, the slower option must still use the old model or prescribed fallback. Include those actual losses in the overall comparison. With additive loss, fixed endpoint $H>a_2$, the same previous service, and nonnegative request weights $v_i$, the faster option’s cumulative gain relative to the slower one is

$$
\sum_{a_1\le t_i<a_2} v_i(\ell_{\rm old,i}-\ell_{1,i})
+\sum_{a_2\le t_i<H} v_i(\ell_{2,i}-\ell_{1,i}).
$$

If the faster option saves 0.02 per request on average in the first period and loses an extra 0.005 in the second, four times as many equally weighted requests in the second period exhaust its initial advantage. This comparison assumes both options can be evaluated on the same requests and outcomes. When recommendations, pricing, or other actions affect outcome observability, labels under the old policy cannot directly supply counterfactual outcomes for the new one. For nonadditive metrics, concatenate predictions actually served across periods before recomputing.

[He et al. (2014, §3.2 and Figure 2)](https://ai.meta.com/research/publications/practical-lessons-from-predicting-clicks-on-ads-at-facebook/) trained on one day of Facebook ad logs and evaluated daily for the next six days, comparing boosted trees alone with logistic regression on tree features. Normalized entropy deteriorated with time since training for both methods. The authors estimated that moving from weekly to daily training could reduce normalized entropy by about 1%. The evidence applies to that time span and traffic. Replay the project’s own feedback delays, refit durations, and switchover times before setting a schedule.

When alerts are frequent but evidence is weak, maintain the original model alongside a recent-history candidate until further mature outcomes support a decision. [DriftSurf by Tahmasbi et al. (2021)](https://proceedings.mlr.press/v139/tahmasbi21a.html) separates detection of suspicious changes from the eventual reset. Budget for concurrent fitting and prediction and investigate false alarms due to surges in missingness, delayed feedback, or protocol changes separately.

## 9. What fitting evidence should you retain behind a prediction?

### 9.1 Choose the level of detail according to the question

Section 1.1 gives an information sufficiency criterion. In practice, list the operations the system must support later. For each, try to construct two histories that leave the same file and see whether the answers can differ. The examples below cover sampling history, a compressed kernel mapping, and group-specific parameters. They differ chiefly in whether later computation needs record identities, a coordinate mapping, or the entire training objective.

| Question | Information typically required | What remains possible with less |
|---|---|---|
| Why did this request receive this value? | Original inputs and external state, actual scorer, branches, and transformations back to the output scale | Intermediate scores and downstream rules can verify those transformations. The score’s origin remains unknown. |
| Can a later fit use this value as an independent prediction for a training row? | Data sources, exclusions, and effective weights for every fit that generated it | Keep it as an operational record. Suspend calibration or error estimation that depends on the isolation claim. |
| Can new coefficients reuse the original mapping? | Coordinate definitions, order, landmarks, mapping parameters, and computation conventions | Retain the combined scoring path alone or reconstruct and verify the mapping from independent records. |
| Can the original objective be solved again when new observations arrive? | Statistics sufficient to reconstruct the objective or the raw history, plus constraints and penalty conventions | Freeze the original predictor as a reference and evaluate an approximate update or full refit separately. |

### 9.2 One forest can yield two sets of out-of-bag residuals

Let $M_{it}$ count appearances of record $i$ in the actual sample drawn with replacement for tree $t$. Record identity must include training snapshot and version. For trees drawing from the same original rows, determine out-of-bag (OOB) eligibility from actual draws as in [Chapter VI §7.1](../forests/stability.md#71-recover-each-records-out-of-bag-prediction-from-the-sample-indices) and check uncovered rows in [§7.3](../forests/stability.md#73-check-how-default-scores-treat-uncovered-rows). Write $O_{it}=\mathbf1\{M_{it}=0\}$. For covered rows, the out-of-bag prediction of an equally weighted regression forest is

$$
K_i=\sum_t O_{it},\qquad
\widehat y_i^{\rm OOB}=\frac{1}{K_i}\sum_t O_{it} f_t(x_i),\qquad K_i>0 .
$$

Report a missing prediction when $K_i=0$. If batches of trees use different sampling frames, distinguish records outside a batch’s training population from eligible records that happened to go undrawn. Later arrivals do not automatically qualify for out-of-bag evaluation of earlier batches. Historical inclusion flags suffice to check whether a row was drawn. Explaining leaf values or support, or repeating a fit, requires actual multiplicities, base weights, reweighting rules, final effective weights, and sometimes the order supplied to the algorithm. A drawn row with zero effective weight may still have contributed to earlier encoding or class weight estimation.

**Measured check. Change only the exclusion flags.** During forest fitting, scikit-learn 1.7.1 [multiplies sample weights by bootstrap multiplicities](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_forest.py#L150-L204). Its [`estimators_samples_` property](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_forest.py#L684-L712) regenerates indices using each tree’s seed and the forest’s current row and draw counts. Train three trees on four regression rows and save the samples. Change the draw count for new trees from four to two and append one tree. Hold the resulting four trees and prediction matrix fixed, changing only the sampling history used to compute out-of-bag scores.

| Indices used, zero-based | Sequence by tree | $K_i$ | Out-of-bag predictions | Additive residuals $y_i-\widehat y_i^{\rm OOB}$ |
|---|---|---|---|---|
| Draws at each tree’s fit | $(0,3,2,0)$, $(3,1,3,0)$, $(1,3,2,1)$, $(0,1)$ | $(1,1,2,1)$ | $(2,1,2,2)$ | $(-1,1,1,2)$ |
| Regenerated from current settings | $(0,3)$, $(3,1)$, $(1,3)$, $(0,1)$ | $(2,1,4,1)$ | $(1.5,1,2.5,2)$ | $(-0.5,1,0.5,2)$ |

Full-forest predictions remained $(1.25,1.75,2.5,3.5)$. Only the second and fourth trees missed row index 2. Both predicted 2. Regenerated sequences also admitted two trees that had seen the response, both predicting 3. The four-row out-of-bag mean squared error fell from $7/4$ to $11/8$ entirely because of incorrect flags. Changing the sampling rule deliberately tests history recovery. The mixed forest cannot be treated as four trees fitted under the new rule.

**When to suspend use of out-of-bag results.** After every batch, freeze the mapping from record identities to row positions, sampling parameters, versions, and exclusion flags per tree. If keeping original state in place of flags, compare sampled sequences and multiplicities element by element in the original environment. Mark old batches with seeds but no row order or sampling rules as historically unverifiable. If recomputing on verified trees alone, report the subforest, coverage, and represented population separately. Review parameter selection, calibration, and residual tables that depended on the original scores. Never fill gaps with full-forest fitted values.

If the original sampling records no longer establish which trees excluded a row, mark its residual unavailable in every dependent neighbor table. Rebuild the affected neighborhoods and recompute support and fallback. [Chapter VII §6.4](../neighbors/local.md#64-transfer-from-an-out-of-bag-subforest-to-the-full-forest) gives the residual calculation and the transfer check for a correction applied to the full forest.

Even with correct sampling records, transformations using all labels before sampling can let out-of-bag rows influence trees. [Smith et al. (2024, Figure 5)](https://doi.org/10.7717/peerj-cs.2445) compared two category ordering methods in a classification simulation with no signal. When the full sample’s category response distributions determined order, out-of-bag classification error fell as the number of levels grew, without a corresponding independent test improvement. If a shared encoder is part of the intended procedure, fit the entire procedure inside the outer training set and score the holdout. Correcting exclusion flags alone leaves this dependency intact.

### 9.3 Which updates can combined coefficients support?

For a Nyström kernel approximation, let $Z$ contain ordered landmarks, $K(x,Z)$ be a row of kernel values, $N$ the mapping matrix, and $B$ the slope matrix of a linear model in the mapped space. Without intervening transformations,

$$
\phi(x)^\top=K(x,Z)N^\top,\qquad
f(x)=\phi(x)^\top B+b^\top=K(x,Z)D+b^\top,\quad D=N^\top B .
$$

Once input processing, kernel and parameters, landmark order, and intercept are fixed, the linear part needs only $D$ to serve the model’s own predictions. If another model also uses $\phi(x)$, keep $N$ or verify its reconstruction. Changing the number of landmarks may alter the space of estimators, as discussed by [Rudi, Camoriano, and Rosasco (2015)](https://proceedings.neurips.cc/paper_files/paper/2015/hash/03e0704b5690a2dee1861dc3ad3316c9-Abstract.html). Adding landmarks can therefore affect more than scoring cost.

If new slopes $B'$ are supplied in the original coordinates, compute $N^\top B'$ directly when $N$ is available. Recovering $B$ from $D$ requires solving $N^\top B=D$. Full column rank of $N^\top$ ensures uniqueness when a solution exists. Poor conditioning can still amplify rounding errors. In scikit-learn 1.7.1, [`Nystroem.fit`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/kernel_approximation.py#L1029-L1048) performs a singular value decomposition of the landmark kernel matrix, floors singular values at $10^{-12}$, and takes inverse square roots to produce a square matrix. [Prediction mapping](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/kernel_approximation.py#L1069-L1078) multiplies by its transpose on the right. With this floor, $N$ remains invertible in exact arithmetic even for repeated landmarks. For truncated or reduced-precision implementations, recheck shape, rank, and numerical stability. Verify landmark order and mapped landmark values first. Test new coefficients with additional vectors because the old coefficients may cancel mapping differences.

**Recovering coefficients still does not suffice to append observations.** Fix the mapping and consider single-output ridge regression with no intercept, unit row weights, and the sum of squared errors plus $\alpha\lVert B\rVert_2^2$, $\alpha>0$. For training features in the rows of $\Phi$, write

$$
G=\Phi^\top\Phi+\alpha I,\qquad h=\Phi^\top y,\qquad GB=h.
$$

Appending feature column vector $u$ with response $v$ gives $(G+uu^\top)B_+=h+uv$. Substitution of the original equation verifies

$$
B_+= B+\frac{a(v-u^\top B)}{1+u^\top a},\qquad Ga=u.
$$

Thus identical current coefficients can move different distances for the same residual because training designs differ. For repeated additions, retain and update a factorization of $G$ and maintain $h$. A fixed penalty relative to mean loss also requires a diagonal correction as total weight changes. Changes to landmarks or encoding usually invalidate old cross-products. Reproducing an iterative optimizer’s next step additionally requires its own iteration state.

**Measured check.** Use landmarks 0 and 1 with Gaussian kernel $k(x,z)=\exp[-(\log 2)(x-z)^2]$. Set $B=(1,-1)^\top$ and compare full and combined scoring at $0,1/2,1$. Then fit two histories with identical optimal coefficients separately and append the same zero response.

The observed landmark order was $(1,0)$ and $D$ was approximately $(\sqrt2,-\sqrt2)^\top$. Both the two-stage and combined calculations agreed with $(-1/\sqrt2,0,1/\sqrt2)$ to tolerance $10^{-12}$. The middle score is near zero, so verify hard decisions separately.

In the second check, let $u$ be the mapped input at zero. Fit ridge regression without an intercept with `alpha=1` and the sum of squared residuals. Compare $n=1$ with $n=3$. Here $u^\top u=1$. All $n$ records have input $u$ and response $1+1/n$. Both histories give $B=u$ and hence mathematically identical predictions on every query. Appending one observation with the same input and response zero gives prediction $(n+1)/(n+2)$ at that point. The two full refits changed the prediction from 1 to $2/3$ and $4/5$, respectively. The difference already existed before combining coefficients. Keeping $B$ itself would still lose the amount of historical information in direction $u$.

### 9.4 Can within-group summaries support population model updates?

One current offset per group reveals neither the number of observations behind it nor how it should change with shared coefficients. Which statistics to retain depends on which parameters may change. The following example identifies what is needed to move from conditional updates to recomputing a population likelihood.

Assume independent groups. Within one group, let $n$ be the number of observations, $X$ a fixed-effects design with $p$ columns, and $Z$ a random-effects design with $q$ columns. The model is

$$
y=X\beta+Zb+\epsilon,\qquad b\sim N(0,D),\qquad
\epsilon\sim N(0,\sigma^2I_n).
$$

Assume positive definite $D$, $\sigma^2>0$, independent $b$ and $\epsilon$, and given designs. Here $D$ is the population covariance of group effects. Fix $\beta,D,\sigma^2$ and set $r=y-X\beta$. Collecting terms in the negative log conditional density of $b$ as $\tfrac12 b^\top A b-c^\top b$ gives

$$
A=D^{-1}+Z^\top Z/\sigma^2,\qquad c=Z^\top r/\sigma^2,\qquad
\mathbb E[b\mid y]=A^{-1}c,\quad \operatorname{Var}(b\mid y)=A^{-1}.
$$

For a new eligible observation with random-effects design column vector $z$ and residual $r_i$ after subtracting the shared prediction, add $zz^\top/\sigma^2$ to $A$ and $zr_i/\sigma^2$ to $c$. Solve the linear system to update that group. Corrections and withdrawals require subtracting the old contribution first. Totals alone cannot identify duplicate writes or which record just expired in a sliding window.

| Required operation | Within-group statistics to retain | Effect of the change |
|---|---|---|
| Append records with population parameters fixed | $A,c$ | Refactor the group’s $A$ and update its conditional predictions and caches. |
| Apply supplied new population parameters with unchanged designs | $Z^\top Z,Z^\top X,Z^\top y$ | Recompute using $Z^\top y-Z^\top X\beta_{\rm new}$. Changes in shared parameters can affect every group. |
| Reestimate population parameters on the same designs and history | $n$ and $[X,Z,y]^\top[X,Z,y]$, or the equivalent local and global summaries below | Reoptimize the population objective and recompute groups under the new parameters. A conditional update alone does not refit the population model. |
| Change features or historical eligibility | Check whether old statistics determine the new cross-products. | Known linear recoding permits matrix conversion. New nonlinear features, arbitrary window cuts, or regrouping typically require finer data. |

**Why the third row suffices.** For the Gaussian marginal likelihood, let $V=\sigma^2I_n+ZDZ^\top$. The matrix determinant lemma and block elimination give

$$
\begin{aligned}
\log\det V &= n\log\sigma^2+\log\det D+\log\det A,\\
r^\top V^{-1}r &= r^\top r/\sigma^2-c^\top A^{-1}c.
\end{aligned}
$$

Adding both terms and $n\log(2\pi)$ gives twice the group’s negative log marginal likelihood. Expanding $r^\top r$ requires only $y^\top y,X^\top y,X^\top X$ and $\beta$. With common error variance and only the population objective required, sum these three cross-products once across groups. Keep the remaining cross-products involving $Z$ separately by group. This reduces principal storage per group from $O((p+q)^2)$ to $O(q^2+pq)$ plus one global $O(p^2)$ allocation. Restricted maximum likelihood also requires a fixed-effects determinant term. The marginal likelihood above cannot replace that criterion. See [Bates et al. (2015, §3)](https://doi.org/10.18637/jss.v067.i01) on mixed-model fitting criteria and numerical factorizations.

**Numerical check.** Let the columns of $X$ be all ones and $(0,1,2)^\top$. Let $Z$ contain only ones, $y=(4,8,12)^\top$, and the random intercept variance be 1. For two given parameter settings, direct three-dimensional solves with $V$ and one-dimensional solves using cross-products gave the double-precision results below. This check evaluates the objective and conditional estimates without optimizing population parameters.

| $(\beta,\sigma^2)$ | $A$ | $c$ | Group offset | $\det V$ | $r^\top V^{-1}r$ |
|---|---:|---:|---:|---:|---:|
| $((1,1),2)$ | $5/2$ | 9 | 3.60 | 20 | 30.60 |
| $((1,2),1)$ | 4 | 15 | 3.75 | 4 | 26.75 |

Residuals from the old shared prediction sum to 18. Updating only the variance gives $18/4=4.5$ with the new denominator. The shared slope also increased by 1, so subtract $0+1+2=3$ from the numerator. The old residual sum and row count alone lack the information needed for that correction.

Crossed random effects generally prevent independent elimination by group. Reconsider sufficiency under the actual objective for non-Gaussian responses, correlated within-group errors, singular covariances, or reestimated weights. Explicit cross-products also magnify conditioning problems. For numerically sensitive designs, retain the information needed to reconstruct stable factorizations and periodically compare with direct fits on the original records.

**Industry example.** [Ozcaglar et al. (2019, §4 and Figure 2)](https://doi.org/10.1145/3308558.3313672) describe hierarchical scoring for LinkedIn talent search. Offline computation uses first-stage tree scores and interaction features from a second tree model. Serving reads shared, recruiter-level, and contract-level coefficients. A changed leaf partition in an upstream tree may change the meaning of fields associated with old group coefficients. First check whether historical tree features can be replayed. The Gaussian cross-product result above does not apply directly to that generalized linear mixed model.
