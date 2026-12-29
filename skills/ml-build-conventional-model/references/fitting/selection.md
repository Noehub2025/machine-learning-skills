# Check fit boundaries and select candidates

Chapter X · **§1–2** · [§3](stages.md) · [§4](penalties.md) · [§5–6](stopping.md) · [§7](refit.md) · [§8–9](update.md) · [§10–12](release.md)

Trace the training cutoff and the observations that determine every fitted value. Use §2 for fold isolation, weights, internal splits and elimination under a limited budget.

[1. What makes a fit reproducible?](#1-what-makes-a-fit-reproducible) · [2. How to verify fitting within folds and candidate selection](#2-how-to-verify-fitting-within-folds-and-candidate-selection)

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0. The LightGBM and CatBoost comparisons use source or documentation.

**At the end of a fit, ask three questions.** Given the original prediction request, can you reproduce the prediction the user received? Given the evaluation rules in force at the time, can you explain why this model won? Given the next eligible batch, can you resume the original update procedure from the saved state?

Each capability can fail independently. In the boosting example in §5, the first round predicted 0.5 with zero validation error. After early stopping, keeping only the first tree and reloading the model preserved the reported zero error, yet the prediction became 0.266667. Later rounds had changed the weight of the first tree. In §8, two training histories produced exactly the same linear function. After one more observation, the slopes were 1.707107 and 1.447214. No amount of replay on current requests could recover the missing step counts from the predictions.

**Decide which processes you will need to reproduce before deciding what to save.** A model file sufficient for scoring may lack the evidence needed to reconstruct selection or resume training. An organization can deploy only the components needed for prediction and retain training evidence in a controlled environment. Both must be traceable to the same fit.

This chapter assumes agreement on the target population, sample eligibility, evaluation unit, information available at each step, and operating limits. Chapters IV–IX give the initial model settings and explain how to adjust them. Use this chapter to decide which records may enter each fit, which state to select and save, and what can be reused after an update. If the roles or independent evaluation units are unclear, use `ml-design-validation` to resolve them before assigning records. [Chapter XI](../predictions/recover.md) covers the conversion of scores into probabilities and actions. Use [Chapter XII §1.3](../diagnosis/triage.md#13-find-the-first-comparison-by-symptom) to diagnose a failure of unknown origin.

## 1. What makes a fit reproducible?

### 1.1 Distinguish the training rule, fitted state, and active version

The learning rate, tree depth, or penalty coefficient specifies only part of a training rule. Let $D_c$ comprise the data and versions available for use by cutoff $c$. Let $h$ be a repeatable fitting rule that covers preprocessing, internal splits, stopping, selection, and the final refit strategy. Let $\xi$ include random number generator states and execution conditions that affect the result. Write

$$
S=\mathcal A_h(D_c;\xi),\qquad
\widehat y(q)=\mathcal P(S,q,\mathcal U_q).
$$

Here $S$ is the fitted state, $q$ is a request, and $\mathcal U_q$ is state retrieved separately at prediction time, such as a reference value, an index snapshot, or an upstream prediction. Model selection can choose $h$ or one of several existing states $S$. Applying $h$ to a larger dataset generally produces a different $S$. Even with $S$ fixed, a change in $\mathcal U_q$ can prevent reproduction of the original response.

The same expression distinguishes three engineering goals.

| Requirement | Minimum replay | What the replay alone cannot establish |
|---|---|---|
| Reproduce predictions | Same inputs, external state, version combination, actual prediction range, and result | That selection was sound or results will match on other requests |
| Review selection | Original candidates, partitions, evaluation evidence, exclusion criteria, and decision rule | That training can resume seamlessly from this state |
| Recover the training trajectory | State before the update, next inputs and order, step size and random states, and result of the next update | That the settings explored were optimal or new data still suit the objective |

For all three requirements, let $D$ denote the complete state, including training history, external inputs, and execution records. Let $H(D)$ be the summary retained and $F(D)$ the quantity to recover. Exact recovery of $F$ from the summary is possible if and only if the following holds for every pair of admissible states.

$$
H(D_1)=H(D_2)\ \Longrightarrow\ F(D_1)=F(D_2).
$$

Necessity follows because a single summary must yield a single answer. For sufficiency, map each reachable summary to the common answer for any state that produces it. This criterion establishes information sufficiency alone. Check computational feasibility and numerical accuracy separately. Repeated updates also require a way to compute **the summary of the next state** from the current summary and new inputs, at every subsequent step. Constructing two states with identical summaries and different required results often exposes a gap in the retention plan faster than replaying more requests.

### 1.2 Account for multiple timestamps in historical records

Let $t_i$ denote the time of decision $i$. A fact in a feature source may have several revisions, each with a business effective time and a time when the system could actually read it. To predict the future from historical observations, first identify the facts allowed by the field definition. If the system reads a source before $t_i$, use that earlier read time as its cutoff. Exclude later revisions, then resolve conflicts by version priority. For a future plan announced in advance, use the version already published by the applicable read time. The planned execution date alone cannot establish leakage.

Let $m_{ij}$ be the earliest time target $j$ for request $i$ becomes usable under the current labeling rule. Let $e_{ij}$ indicate whether the target applies and $r_{ij}(c)$ indicate whether a valid, permitted label version was available by $c$. For supervision using complete labels, one training role can use the mask

$$
M_{ij}(c)=
\mathbf 1\{i\ \text{has this role and meets group and time restrictions}\}
\,e_{ij}\,\mathbf 1\{m_{ij}\le c\}\,r_{ij}(c).
$$

Apply the distinctions in [Chapter III §3.2](../inputs/availability.md#32-separate-historical-facts-fitted-state-and-inputs-derived-from-labels). Reconstruct each row from facts available by the applicable read time and select eligible labels at $c$. Fit the candidate's vocabulary and scales on the permitted training partition. For inputs derived from labels, also enforce the exclusion and time rules in §3. To reproduce a historical prediction exactly, restore the versions active at the time (§1.3).

With partially observed labels, $M_{ij}(c)=0$ excludes the cell from the complete-label loss for target $j$. Account separately for contributions from a censored likelihood or partial supervision. Check each horizon separately. Maturity of a short-horizon target does not establish eligibility at longer horizons.

**Arithmetic check.** A request arrives on day 8. A fact from day 6 first enters the system on day 9, so it cannot enter the day 8 features. Suppose the target is an event in the next seven days and the rule requires complete follow-up plus two days for reporting. The row matures on day 17. A fit on day 16 cannot treat it as a confirmed negative. If positives enter as soon as confirmed while negatives wait until day 17, recent inclusion depends on the outcome. Filtering for “labels already available” changes the event rate. Use cohorts with a common maturity rule or model the observation process explicitly. See the delayed conversion model of [Chapelle (2014)](https://doi.org/10.1145/2623330.2623634) and the treatment of delayed feedback and online updates by [Joulani, György, and Szepesvári (2013)](https://proceedings.mlr.press/v28/joulani13.html).

**Bound on the age of the latest eligible request.** With a common window $h$, fixed reporting delay $d$, and results readable exactly at the end of that delay, eligibility requires $t_i+h+d\le c$. Suppose release follows the training cutoff by $b$ and a model goes live every $P$ time units. Under ideal continuous operation, the most recent request with complete supervision is at least $h+d+b$ old at activation. Just before the next release, its age can approach $h+d+b+P$. For a maximum acceptable age $A$, first check

$$
h+d+b+P\le A .
$$

This calculation assumes a continuous supply of records, no backlog, and timely releases. If even $P$ approaching zero cannot meet the requirement, more frequent training alone cannot help. With sparse or filtered data, queues, or late partition updates, recompute the age using the latest request actually included in each partition and report its distribution. This age describes only the newest supervision, not the average age of the full history.

Let $a$ be the time the new state finishes deployment and can serve requests. Even if training used all eligible information through $c$, a backtest cannot use that state for requests in $[c,a)$. Use actual activation times for staggered partitions. To measure how long a new label takes to affect live results, trace at least label maturity, batching delay, fitting and validation, release, and visibility. For parallel steps, follow dependencies and actual completion times. A scheduled run time does not establish activation.

### 1.3 Distinguish historical replay from recomputation after revisions

| Question | Data and model versions | Purpose |
|---|---|---|
| What did the user receive? | Features, index, runtime settings, service route, and response actually used | Verify delivery and locate historical faults. |
| What would strict application of the rules have produced then? | Records eligible at the time, recomputed in the prescribed order with the prescribed versions | Measure omissions, delays, or implementation discrepancies. |
| What would corrected data produce today? | Retain correction and withdrawal records and recompute affected items under the revised definitions. | Repair the current state or evaluate an alternative procedure. |

If the service read stale values and the historical table retains only the latest valid version, the second calculation cannot establish the first result. Record each version read and reasons for missing values. Where retention is permitted, sample requests and save the actual features, raw scores, and execution paths. If raw data retention is prohibited, specify which checks controlled snapshots or summaries support and mark what becomes unrecoverable after deletion or amendment.

[Google’s Rules of Machine Learning, rules 29 and 37](https://developers.google.com/machine-learning/guides/rules-of-ml/), recommend logging serving features and comparing training and serving results. [Uber’s account of Michelangelo (2017)](https://www.uber.com/us/en/blog/michelangelo-machine-learning-platform/) distinguishes batch precomputation from near-real-time aggregation and describes backfilling training features from historical logs. For one request, compare the logged serving value, an offline reconstruction using the version available then, and a recomputation with today’s data. If the first two differ, check timestamps, late arrivals, defaults, and delays in materializing values. If only the third differs, check for legitimate corrections first.

### 1.4 Keep a traceable record of each independent fit

If a transformer was fitted separately in five folds, retain five identifiable states or the means to reproduce each exactly. Fits may share read-only data that contain no learned information. For any shared fitted object, explain why it was already available at every point of use.

| Record | Minimum contents | Question to answer before release |
|---|---|---|
| Task and samples | Target population, request and supervision units, label definitions, applicability and visibility masks, cutoffs, samples and order | Which samples qualified and which participated? |
| Inputs | Source field versions, transformers and fitting rows, column order and units, missing-value rules, upstream score origins | Were the facts visible at the time of use, and was each fitted transformation eligible for this prediction? |
| Objective | Sampling rule, actual weights, loss denominator, regularization, output scale, hard constraints | Which contributions change when one record enters or leaves? |
| Selection | Candidate distribution, actual configurations, inner and outer splits, monitoring history, stopping and decision rules, budget | Which candidate would win under the original data and rules? |
| Search process | Order of proposals, submissions, reports, and decisions, trial identifiers, resource levels, promotions and retries, sampler and scheduler states | Which results could each decision use? Where could an interrupted search resume? |
| State | Fitted parameters, optimizer, sources of randomness, runtime versions, parallelism and partitions, saved range, checkpoints and parent version | Does the state support scoring, diagnosis, or continued training? |
| Activation | Downstream consumers, compatible versions, effective times, fallback and withdrawal conditions | Which requests used this version? When can the old version retire? |

Record selection, final refitting, and deployment separately. Keep each piece of evidence tied to the fit that produced it. Attaching the original validation loss to the refitted model file obscures both the original decision and whether anyone tested the new model.

## 2. How to verify fitting within folds and candidate selection

### 2.1 Reconstruct row roles from a fitting call

**Specify the intended conditions of use for the fold, then reconstruct one fold by original row identifier.** Which inputs are visible at prediction time? Which labels are visible during fitting? Which outcomes remain independent for evaluating the selected candidate? A field may be available for each request even when its distribution across a batch becomes available only after the batch closes.

In fold $f$, let $T_f$ be the rows actually used to estimate parameters, $S_f$ the rows used to select a stopping state, and $V_f$ the rows used to compare configurations. Record calibration and independent evaluation samples separately where applicable. These sets identify records, since positions can change after sorting and resampling. One fit can involve several levels. An outer split may compare two pipelines, an inner split select regularization for each, and a further split select the stopping round. The same row may serve different roles at different levels.

| Fact to establish | Check | First correction |
|---|---|---|
| Which entities and periods can enter the fit? | Compare the training cutoff, availability of each label, and request time. Compute entity overlap between roles under the agreed rules and check whether earlier history for the same entity is allowed. | Construct eligible rows and split indices before each fitting call. Avoid filling in labels from today’s full table after splitting. |
| Which states saw held-out rows? | At each fitting call, log row and column identities, effective weights, and learned state. Independently recompute at least one mean, category count, or candidate parameter. | Refit learned steps at the relevant level. Reuse predefined unit conversions or externally frozen mappings where appropriate. |
| Which information affected selection? | For each candidate, record the stopping set, monitored quantity, selection set, and failed folds. Include any feature or search-range changes made after seeing results. | Move all data-driven selection into development. If $S_f=V_f$, the fold already influenced round selection. Reserve independent evaluation data. |
| Which results remain independent? | Trace every use of evaluation results back from the final decision. Check for reuse in threshold tuning, fallback design, and selection of reporting slices. | Freeze the full procedure and evaluate on records untouched by those choices. With limited data, state which level of comparison remains supportable. |

**Check grouping and timing separately.** For generalization to new entities, exclude their entire history as required by the protocol. For the next request from a known entity, preserve history available then and block duplicate records of the same outcome. In ranking, keep each training pair within one query and preserve the entire competing set when evaluating by query. Grouping by query alone cannot isolate new users who issue several queries. After filtering or reordering, recheck group boundaries, positions, and both endpoints of every comparison pair.

For rolling fits, use the request times $t_i$ and label availability times $m_{ij}$ from §1.2. Let $c_f$ be the training cutoff for fold $f$. If requests must precede the cutoff and outcomes recorded by the cutoff are eligible, each column must at least satisfy

$$
T_{fj}\subseteq\{i:t_i<c_f,\ m_{ij}\le c_f\}.
$$

Rows lacking this label may still contribute to another column. Taking the intersection for convenience can silently change the training population. For fixed windows $h$ and reporting delays $d$, substitute $m_{ij}=t_i+h+d$. Check irregular reports row by row. In scikit-learn 1.7.1, [`TimeSeriesSplit.gap`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/model_selection/_split.py#L1294-L1315) removes a specified **number of rows** from the end of training. With multiple rows per day, gaps in recording, or different target windows, a row count seldom guarantees the desired calendar gap. Construct indices by time and entity, then verify the latest actual label availability time. If fitting and release overlap the next batch of requests, use the previous model still active then.

[Roberts et al. (2017)](https://doi.org/10.1111/ecog.02881) relate blocking strategies to dependence structure. [Bergmeir, Hyndman, and Koo (2018)](https://doi.org/10.1016/j.csda.2017.11.003) examine ordinary cross-validation in purely autoregressive prediction under conditions including uncorrelated errors. A split suitable for estimating average prediction error under a given process may still require historical reconstruction to establish which version could actually have been trained and released. [Google’s rules 31–33](https://developers.google.com/machine-learning/guides/rules-of-ml) cover changing join tables, code reuse across training and serving, and evaluation on later periods. Combining these checks helps distinguish historical backfill from genuine differences between periods.

### 2.2 Where should preprocessing occur?

Let $A(D)$ be an input mapping estimated from data $D$ and $g_\theta$ the learning algorithm for configuration $\theta$. If deployment requires freezing the transformation before future requests arrive, fit and predict in fold $f$ as follows.

$$
A_f=A(T_f),\qquad
\widehat g_{\theta f}=g_\theta\!\left(\{(A_f(x_i),y_i):i\in T_f\}\right),\qquad
\widehat y_i=\widehat g_{\theta f}(A_f(x_i)),\quad i\in V_f .
$$

Even without labels, $A(T_f\cup V_f)$ can change scaling, regularization, or the fields retained. [Moscovich and Rosset (2022)](https://doi.org/10.1111/rssb.12537) analyze variance screening, rare category pooling, and scaling. The direction of bias depends on the conditions. If the task explicitly permits adapting to all unlabeled inputs in a batch before prediction, replay the same batch boundaries and availability conditions in validation.

**Measured check. Equal means do not establish isolation.** Set $x_i=i$, $y_i=i$ for $i=0,\ldots,11$. Search two fixed ridge penalties with three unshuffled folds. Disable pipeline caching, use one process, and record row identities, mean, and variance each time the scaler fits. Feature values deliberately equal the original row numbers here. In practice, retain identifiers separately and keep them out of the predictors.

| Fit | Actual fitting rows, inclusive | Mean | Variance with row count as denominator | Calls |
|---|---|---:|---:|---:|
| Hold out 0–3 | 4–11 | 7.5 | 5.25 | 2 |
| Hold out 4–7 | 0–3, 8–11 | 5.5 | 17.25 | 2 |
| Hold out 8–11 | 0–7 | 3.5 | 5.25 | 2 |
| Refit after selection | 0–11 | 5.5 | $143/12$ | 1 |

The second fold and the full fit have identical means, yet their variances differ by $16/3$. Scaling once on all rows before an internal three-fold split in the final estimator changes the original-scale penalty on the slope in fold two. Here, wrapping the full pipeline in the search lets the scaler refit for each candidate and fold. See the [candidate and fold loop](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/model_selection/_search.py#L984-L1019) and [refit call](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/model_selection/_search.py#L1076-L1093). With caching, identical scaler inputs and parameters in one fold may require only one fit. Verify the data and fitted state behind reuse. Seven calls are specific to this setup.

### 2.3 Which labels determine automatic grids and class weights?

Even with the correct training split, validation labels can change the parameters passed to a solver. Audit candidate construction, weight assignment, and coefficient estimation separately. Both checks fix three folds and perturb the first validation fold while keeping its eight training records unchanged.

**Automatic regularization path.** Consider single-response least absolute shrinkage and selection operator (Lasso) regression with an intercept, equal weights, unstandardized inputs, and objective $\sum_i(y_i-b-x_i^\top\beta)^2/(2n)+\alpha\lVert\beta\rVert_1$. At $\beta=0$ the optimal intercept is $\bar y$. Zero slopes satisfy the optimality conditions if the absolute loss gradient in every coordinate is at most $\alpha$. Thus an upper endpoint for the path is

$$
\alpha_{\max}(T)=\max_j\left|\frac{1}{\#T}
\sum_{i\in T}(x_{ij}-\bar x_{Tj})(y_i-\bar y_T)\right|.
$$

In scikit-learn 1.7.1, `LassoCV(alphas=3)` [constructs a common path](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_coordinate_descent.py#L1756-L1778) before [generating internal folds](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_coordinate_descent.py#L1815-L1849). With the raw $x,y$ of §2.2, the observed `alphas_[0]` was $143/12$. Adding 1 only to the first four responses changed it to $127/12$. Using the other eight rows alone gave $21/4$ both times. The change was exactly $\sum_{i=0}^3(i-5.5)/12=-4/3$.

To compare the same absolute penalties across folds, fix the candidate list in advance. To compare positions relative to the all-zero solution, prescribe ratios $r$ and compute $r\alpha_{\max}(T_f)$ from training rows alone in each fold. After selecting $r$, recompute the endpoint on the refit data. These rules can select different models. Handle the degenerate path separately if the training endpoint is zero.

**Automatic class weights.** In binary classification, let $w_i$ be nonnegative base weights with class totals $W_0,W_1>0$. Balancing within this training set multiplies class $k$ by $(W_0+W_1)/(2W_k)$. In 1.7.1, `LogisticRegressionCV(class_weight="balanced")` [computes class multipliers on all data passed to the fit](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_logistic.py#L2016-L2024) and [passes them to each fold](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_logistic.py#L2035-L2056). The intercept on unchanged training rows can vary with validation labels.

In the reported binary check the training fold had four observations of each class. The four excluded observations all had label `a`, first 0 and then 1. Inputs were constant zero. For one fixed penalty, compare the fitted intercept in the training fold across these two label assignments.

Read the intercept from the internal path. The first fold always trains on four positives and four negatives. At $a=0$, the full-table positive and negative multipliers are $1.5,0.75$, respectively. Effective training weights are $6,3$, giving probability $2/3$. At $a=1$, the weights reverse and the probability becomes $1/3$. Balancing on the training fold alone would give $1/2$ both times. As an alternative, wrap an ordinary `LogisticRegression(class_weight="balanced")` in `GridSearchCV` and check effective weights fold by fold. If external costs fix the multipliers in advance, use that same mapping in every fold.

Independent outer data can evaluate either built-in procedure as a whole. If inner scores also become training features that must exclude all influence from the held-out labels, move these automatic steps outside the held-out fold too.

### 2.4 Check training weights, scoring weights, and fold weights separately

Training may upweight a rare class while evaluation still targets the average cost in the original population. Conversely, unequal selection probabilities in the evaluation sample may call for weighting both fitting and scoring. Decide the purpose of each weight vector and check what each call actually received. Successful fitting establishes only that the call accepted the arguments.

**Measured check. Weight routing alone can change the winner.** Two identical validation folds each have responses $(0,0,10)$ and evaluation weights $(1,1,8)$. The candidates always predict 0 or 10, ignoring inputs entirely to exclude preprocessing and fitted parameter effects. Their weighted mean squared errors are 80 and 20. Their unweighted errors are $100/3$ and $200/3$.

| scikit-learn 1.7.1 `GridSearchCV` call | Weights received by estimator | Validation scoring | Selected constant |
|---|---|---|---:|
| Metadata routing off, search `DummyRegressor` directly with `sample_weight=w` | Training row weights | Weighted | 10 |
| Routing off, search a scaler and the same regressor in a pipeline with only `dummyregressor__sample_weight=w` | Training row weights | Equal weights | 0 |
| Routing on, fitter and scorer request weights separately and both receive `w` | Training row weights | Weighted | 10 |

In the first two calls, the search checks for [top-level `sample_weight`](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/model_selection/_search.py#L894-L912) for scorers that accept weights. A parameter passed only to the final pipeline step never reaches the scorer by this route. Fitting and scoring parameters are then subset by [their respective row indices](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/model_selection/_validation.py#L836-L853). The third configuration uses [metadata routing](https://scikit-learn.org/1.7/metadata_routing.html) with distinct aliases so that a project can supply different weight vectors.

**After weighting within folds, choose the unit of aggregation across folds.** For additive losses $L_i$, let $v_i$ denote validation weights, $D_f=\sum_{i\in V_f}v_i>0$, and $R_f=\sum_{i\in V_f}v_i L_i/D_f$. Two common criteria for $K$ folds are

$$
R_{\rm fold}=\frac1K\sum_f R_f,\qquad
R_{\rm pooled}=\frac{\sum_f D_f R_f}{\sum_f D_f}.
$$

The first gives equal influence to periods when each fold represents one period of equal interest. The second pools requests according to their weights when each request appears in validation exactly once. For repeated splits, first specify the total weight of repeated appearances of the same request. A fold with zero effective denominator has undefined average loss. Apply the agreed eligibility rule and report coverage.

In 1.7.1, `GridSearchCV` [averages fold scores equally](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/model_selection/_search.py#L1177-L1185), and [`LassoCV`](https://scikit-learn.org/1.7/modules/generated/sklearn.linear_model.LassoCV.html) also averages the within-fold weighted mean squared errors equally. Consider constant predictors again. The first validation fold has two zeros and the second ten responses of 10, all with unit weight. Search constants 5 and 10 by negative mean squared error. The losses for 5 are 25 in both folds. For 10 they are 100 and 0. The observed `mean_test_score` was $(-25,-50)$, selecting 5. Pooling twelve rows gives losses $25,100/6$, selecting 10. When the protocol requires pooling, recompute with fold denominators before selecting the winner. Changing the final reported number alone leaves the selection unchanged.

For nonadditive metrics, follow the aggregation order in the definition. Micro-averaged $F_1$ pools confusion counts first. Computing an area under a curve from pooled fold scores can compare scores produced by different fitted models across folds. Such comparisons lack a common scale if only within-fold order is meaningful. Compute query-level ranking metrics on each complete query before aggregating with the agreed query weights.

### 2.5 Inspect the estimator’s internal splits

Once the external split meets the protocol, check whether the estimator reserves more rows and which transformations precede that split. The table identifies the relevant implementation paths in specific releases.

| Entry point | Internal order | Option for strict isolation |
|---|---|---|
| scikit-learn 1.7.1 histogram gradient boosting | [Preprocesses the input](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py#L561-L586) on the supplied training table before splitting off internal validation. The continuous-feature bin mapper [fits on the training inputs after splitting](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py#L655-L722). | Check categorical vocabularies and continuous cut points separately. Pass isolated `X_val,y_val` explicitly and set `early_stopping=True` when required. Check that external transformations fitted on training rows also transform validation inputs. |
| scikit-learn 1.7.1 `SVC(probability=True)` | For each class pair, [shuffles and constructs five internal folds](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/svm/src/libsvm/svm.cpp#L2107-L2130), then [estimates a probability mapping](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/svm/src/libsvm/svm.cpp#L2160-L2201) from out-of-fold scores. | If scores must respect time or group restrictions, disable built-in probability fitting and generate calibration scores using explicit eligible splits. Verify final probabilities and actions separately. |
| InterpretML 0.6.9 Explainable Boosting Machine | [Constructs bins](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/glassbox/_ebm/_ebm.py#L778-L806) before [reading or generating bag assignments](https://github.com/interpretml/interpret/blob/v0.6.9/python/interpret-core/interpret/glassbox/_ebm/_ebm.py#L840-L880). | If held-out inputs must have no influence on bins, split before calling `fit`. Compare fits at prespecified budgets externally and check the stopping step and saved function separately. |

Check whether validation actually ran. The [`"auto"` branch](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_hist_gradient_boosting/gradient_boosting.py#L650-L653) of histogram boosting in 1.7.1 tests only whether the training row count exceeds 10,000. Even explicit validation data can leave `validation_score_` empty for small samples. See [subsequent fix #35176](https://github.com/scikit-learn/scikit-learn/pull/35176). Switching to external selection, explicit grouping, or independent calibration changes the candidate procedure. Rerun it from the first affected selection step.

### 2.6 Why the winning configuration needs independent evaluation

Even if every candidate respects isolation, minimizing loss exploits random variation in observed errors. For a fixed finite candidate set, let $\widehat R_j$ be validation loss, $R_j=\mathbb E[\widehat R_j]$, and $\hat j$ the minimizer under a fixed tie rule. When the expectations exist,

$$
\mathbb E[\widehat R_{\hat j}]
=\mathbb E[\min_j\widehat R_j]
\le \min_j R_j
\le \mathbb E[R_{\hat j}] .
$$

The first inequality follows because the pointwise minimum never exceeds any candidate’s value. It requires no independence between candidates. Interpret $R_j$ directly as the risk of interest only if each $\widehat R_j$ is unbiased for that risk. If the same feedback guides new proposals, independent evaluation should cover the search policy and stopping conditions as well. See [Cawley and Talbot (2010)](https://jmlr.org/papers/v11/cawley10a.html).

[Varma and Simon (2006, Table 1 and Figure 3)](https://doi.org/10.1186/1471-2105-7-91) simulated two classes with identical distributions and selected the tuning parameter of a shrunken centroids classifier by ten-fold cross-validation on 40 samples. Mean cross-validation error for the winner was 37.8%, compared with 50.0% on 20,000 independent samples. Outer leave-one-out evaluation with fresh ten-fold selection inside gave a mean estimate of 54.2%. Both the procedure evaluated and training size changed. None of these differences supplies a universal correction.

With untouched evaluation data, freeze the full selection and delivery rules before evaluation. In nested cross-validation, regenerate candidates, fit, select, refit, and construct downstream corrections inside each outer training set. Produce predictions only for its held-out rows when assessing the procedure. Choosing a procedure from the outer results brings those results into another selection step. Distinguish a learning procedure’s average error across training samples from the conditional error of the particular full-data fit in hand. [Bates, Hastie, and Tibshirani (2024)](https://doi.org/10.1080/01621459.2023.2197686) analyze the difference in settings including linear least squares. Overlapping fold training sets also make the standard deviation across folds divided by $\sqrt K$ an unreliable general estimate of standard error.

### 2.7 Which candidates can smaller training budgets eliminate too early?

Multifidelity hyperparameter search estimates performance at the final budget using fewer samples or fewer training rounds. Reconstruct proposal rules and resource allocation rules separately. Two random searches can sample identical configurations and select different models if one completes all fits and the other eliminates candidates in stages.

| Decision | Mechanism | Evidence needed for review |
|---|---|---|
| Sample configurations in advance | [Random search](https://jmlr.org/papers/v13/bergstra12a.html) allocates trials under a specified distribution. Uniform and log-uniform sampling concentrate effort in different ranges. | Record distributions, conditional branches, draw order, and realized configurations. scikit-learn’s [`RandomizedSearchCV`](https://scikit-learn.org/1.7/modules/generated/sklearn.model_selection.RandomizedSearchCV.html) samples without replacement when every parameter has a list and with replacement when any distribution object is present. |
| Propose configurations using previous results | In Bayesian optimization, the tree-structured Parzen estimator (TPE) separates trials by observed objective quality, estimates configuration densities for the two groups, and uses them to propose parameters. [Bergstra et al. (2011, §4)](https://proceedings.neurips.cc/paper/2011/hash/86e8f7ab32cfd12577bc2619bc635690-Abstract.html) | Recover results visible at proposal time, handling of pending trials, sampler version, and state. Sorting final scores by trial number loses the original information available to the sampler. |
| Increase resources in stages | Successive halving evaluates at a low budget and retains a fraction based on performance. [Hyperband](https://jmlr.org/papers/v18/16-558.html) combines different starting budgets and candidate counts. [Asynchronous successive halving (ASHA)](https://proceedings.mlsys.org/paper_files/paper/2020/file/a06f20b349c6cf09a6b171c71b88bbfc-Paper.pdf) can promote trials using results returned so far. | Record actual consumption per stage, comparison sets, promotion fractions, tie rules, failures and retries, and whether promoted trials restart or resume from checkpoints. |

**Replay asynchronous searches in decision order.** For every proposal, submission, intermediate report, pruning decision, completion, and cancellation, log trial and retry identifiers, resources used, unrounded metrics, scheduler receipt sequence, and results visible at decision time. Worker completion and scheduler acceptance orders can differ. To audit a promotion, give the original rule only the reports then visible at the same resource level. To reproduce the next proposal after interruption, restore the sampler, scheduler, random states, and pending work or replay all events from a deterministic initial state. [Optuna 4.4.0](https://optuna.readthedocs.io/en/v4.4.0/faq.html) also warns that fixing the sampler seed alone rarely suffices for parallel or distributed search.

**Check what a smaller budget actually reduces.** In scikit-learn 1.7.1, `HalvingGridSearchCV(resource="n_samples")` enables validation subsampling when [constructing the splitter for a stage](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/model_selection/_search_successive_halving.py#L335-L350) and [samples rows separately within training and validation indices](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/model_selection/_search_successive_halving.py#L32-L47). Folds can remain isolated even as queries lose candidates or rare classes disappear from validation. To keep the evaluation population fixed, use model rounds as the resource or construct training subsets externally by whole queries, entities, or contiguous periods, keeping validation rows unchanged. Recheck weights and penalties at each stage using §4.

**Measured check. The candidate with the lowest final loss exits at the first stage.** Use 1,347 development records from `load_digits` and the five folds in [§7.3](refit.md#73-measured-check-separating-round-count-from-training-data). Keep that tree configuration and change only the learning rate across candidates. Average multiclass log loss with weights proportional to validation row counts. Lower is better. Train four XGBoost 3.2.0 learning rates for 120 rounds each and replay synchronous halving from the complete histories. Retain two candidates at round 30, one at round 60, and deliver round 120. The check used no evaluation results from the remaining 450 records and ran no asynchronous scheduler.

| Learning rate | Round 30 | Round 60 | Round 120 | Decision using only results then available |
|---:|---:|---:|---:|---|
| 0.1 | 0.386219 | 0.185751 | 0.114906 | Eliminated at 30 |
| 0.2 | 0.182056 | 0.114628 | **0.100834** | Eliminated at 30 |
| 0.4 | **0.117256** | **0.105634** | 0.105003 | Advanced to 120 |
| 0.8 | 0.124602 | 0.122971 | 0.123390 | Eliminated at 60 |

At round 30, loss for learning rate 0.2 exceeded that for 0.8 by about 0.05745. At round 60 it was lower by about 0.00834. Completing eliminated trials revealed that the selected configuration exceeded the minimum round-120 loss among the four by about 0.00417. This quantifies the development loss cost of pruning at this fixed endpoint alone. It cannot predict deployment loss. Per fold, exact resumption of retained trajectories requires $4\times30+2\times30+60=240$ boosting rounds. Restarting at each stage requires $4\times30+2\times60+120=360$. Observing all post-elimination trajectories actually took $4\times120=480$. These counts exclude data construction and scheduling costs.

**Deciding whether to prune.** Reserve some development budget for verification. Stratify by learning rate, regularization, or other relevant factors, sample eliminated candidates at random from each stage, and train them to a common limit. Record how often and by how much they overtake survivors. If small learning rates often catch up, first raise the initial budget or reduce the first elimination fraction. If final training allows validation-based early stopping, apply that same selection rule to the sampled trajectories instead of comparing only the last round. The check describes the sampled population. Unfinished candidates can still do better. Repeatedly changing search spaces or pruning rules based on validation feedback makes new candidates depend on the same validation errors. The fixed-set argument in §2.6 no longer applies directly and cannot establish which search has greater bias in general. [Dwork et al. (2015)](https://doi.org/10.1126/science.aaa9375) analyze adaptive holdout reuse. Freeze proposal, elimination, verification, and stopping rules together before outer evaluation.
