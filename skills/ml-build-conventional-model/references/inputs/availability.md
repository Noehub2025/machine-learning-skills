# Trace fields to a prediction

Chapter III · **§1–3** · [§4–6](encoding.md) · [§7–8](constraints.md) · [§9–10](boundaries.md)

Assign fields by role. For each historical request separate the time of the event, the time the information became usable and the cutoff for fitting a transformation.

[1. Derive the input contract from a prediction request](#1-derive-the-input-contract-from-a-prediction-request) · [2. Separate effects the model may learn from relationships it must preserve](#2-separate-effects-the-model-may-learn-from-relationships-it-must-preserve) · [3. Identify which versions a historical request could use](#3-identify-which-versions-a-historical-request-could-use)

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0. The LightGBM and CatBoost notes use documentation.

Given the information allowed at prediction time, the required statistic and a candidate model, **which raw states must the model inputs distinguish? Which effects may the model learn freely? How can the delivered prediction satisfy the required relationships as the underlying conditions change?**

Suppose a predicted total must be proportional to exposure. A fixed offset equal to the logarithm of exposure addresses only part of the problem. If another input is a ratio with exposure in the denominator, changing exposure may also change the predicted rate. Even a model that applies the offset correctly can deliver a total that violates proportionality.

Trace these dependencies from the raw fields to the final output. **Specify what may vary and what must stay fixed before choosing a representation and constraints that the model can enforce.** Increasing model capacity cannot recover distinctions that the encoding erases. If a constraint holds for an intermediate score, check that conversion back to the required scale, calibration and fallback preserve it.

An **input contract** specifies the field definitions, value rules, versions and exception handling that data providers and the training and prediction systems agree to use. A **raw variable** is a quantity that a task requirement can name directly. An **input coordinate** is one component of the transformed representation that reaches the estimator. A **structural constraint** restricts the prediction functions or computations the system may use. The **delivered prediction** is what the downstream consumer receives after any required conversions or fallback.

**Starting point.** For an existing model, freeze its field mapping, model version and output procedure. Replay a batch of ordinary requests and boundary cases. For a new design, preserve the raw distinctions that matter for the task, list the fields the model may use and write known deterministic relationships as formulas. Before merging states or adding a transformation, identify the problem it solves in the representation, the support available in the sample or the cost of prediction. Design a comparison that tests that rationale.

## 1. Derive the input contract from a prediction request

### 1.1 Map the raw state to the delivered prediction

Let $u$ denote the raw state for a request and $t$ the prediction time. Fix the rules and model version for that request. Let $x=A_t(u)$ be the information the system may and actually can obtain at $t$. It includes observable missingness, timestamps and versions. It excludes true values learned only later.

Let $z=\phi(x)$ denote the feature representation the model receives, $o(x)$ a fixed offset the estimator takes explicitly, $b(x)$ a reference quantity needed to recover the required output and $g(x)$ the rule that selects the prediction path. One common procedure is

$$
H_t(u)=
\begin{cases}
h\!\left(f_\theta(z)+o(x),b(x)\right),&g(x)=1,\\
H_0(x),&g(x)=0.
\end{cases}
$$

Here $f_\theta$ gives the fitted score, $h$ applies any inverse link, unit conversion or calibration, and $H_0$ gives the fallback prediction. Set $o=0$ if there is no offset and omit $b$ if there is no reference quantity. Use the addition in this expression only when the model has the corresponding additive score scale. For neighbor-based predictions or models that return probabilities directly, substitute the actual prediction rule.

Writing the procedure explicitly serves two purposes.

1. **Find missing dependencies.** A reference quantity absent from the feature matrix may still be essential for prediction. A field used only to determine whether the main path can run can still change the final result.
2. **Identify what the constraint governs.** A restriction on a coefficient, a restriction on how a score varies with a coordinate and a restriction on how the delivered prediction varies with a raw variable are three different requirements. Test the one the task specifies.

For training, also specify the response $y$, weight $w$, inclusion criteria and training cutoff. Training may use outcomes that have matured by that cutoff to estimate parameters. The inputs for each historical request must still respect its own input cutoff. Section 3 explains why fitted transformations and historical facts require separate treatment.

### 1.2 Which distinctions are irrecoverable once lost?

Write $R(u)$ for all the information the chosen path can use to distinguish requests. Include the path identifier, actual inputs, offset, conversion parameters and any other state the path reads. For a deterministic prediction procedure at a fixed time and version, $R(u)=R(v)$ implies $H_t(u)=H_t(v)$.

Suppose the task requires an output in the set $\mathcal A(u)$ for state $u$. If

$$
\bigcap_{u:\,R(u)=r}\mathcal A(u)=\varnothing,
$$

then no deterministic procedure using this representation can satisfy the requirement for every state in the group. For exact outputs, check whether two states with the same representation require different values. For tolerance intervals, check whether all the intervals have a common point. Even a nonempty intersection cannot establish feasibility. The model family, ordering constraints across requests or resource limits may still exclude a solution.

**Check the required output or target statistic.** Realized responses can differ for identical inputs because outcomes are random. Conflicting historical labels alone do not invalidate the input contract. Conversely, a conflict-free history cannot rule out an encoding that merges distinct, valid future states.

Suppose $Y$ has finite second moment and the encoding is a deterministic transformation of the available information. The three-term decomposition of squared error in [Chapter I §2.1](../selection/support.md#21-separate-information-loss-from-insufficient-model-capacity) measures the loss from merging states by the within-group variance of the conditional means. Suppose one encoding groups exactly two distinguishable states with shares $\pi$ and $1-\pi$ and conditional means $\mu_1$ and $\mu_2$. The increase in the minimum attainable mean squared error within the group is

$$
\pi(1-\pi)(\mu_1-\mu_2)^2.
$$

Multiply by the probability of the group to obtain its contribution to the increase in overall risk.

Examine rare states separately when errors there are costly. With too few observations to estimate separate effects, preserve the identities for monitoring and fallback while sharing model parameters for now. In finite samples, sharing can reduce estimation variability enough to improve predictions. The expression quantifies information loss. It does not determine which fitted design will predict better.

### 1.3 What to specify for each field

Start with the unique identifier and time of the prediction request. Answer the applicable questions below for fields the model reads, source fields used in derived quantities and states that determine fallback.

| Item | Definition to record | Evidence to check |
|---|---|---|
| Object and source | Entity, event or period represented, data source and how to distinguish fields with the same name but different meanings | Primary keys, join cardinality and rules for choosing among duplicate records |
| Values and units | Physical unit, currency, time zone, precision, denominator, allowable range and endpoint conventions | A manual conversion, boundary values and treatment of out-of-range values |
| Role | Feature with a freely estimated effect, offset, exposure, reference, weight, conversion parameter, path selector or audit-only field | Corresponding training term and prediction formula |
| Availability | When the value arises, becomes readable, changes, takes effect and expires, and how long the request may wait | Record of the actual read, version and input cutoff |
| State semantics | Whether true zero, uncollected, inapplicable, timed out, unknown category and invalid value may share an encoding | Representation and destination of each state in the model |
| Fitting and encoding | Which mappings depend on data, which training subset estimates them and how column names, order and types are fixed | Vocabulary, category mapping, scale parameters, encoder version and output coordinates |
| Structural requirements | What changes, what stays fixed, which derived fields to recompute and the domain and scale of the check | Comparable input pairs, function restrictions and tests for counterexamples |
| Failure handling | Permitted responses to missing or expired data, parsing failures and incompatible versions | Quality, coverage and cost of the main and fallback paths separately |

Record distinct uses of the same field in training, prediction and evaluation separately. For a well-defined upstream transformation, cite its version and state the properties that matter to this model. Focus on distinctions to preserve, approximations the task permits and assumptions to test.

## 2. Separate effects the model may learn from relationships it must preserve

### 2.1 Assign fields by role

Hold the other raw conditions fixed. If this field changes, may the model learn both the direction and magnitude of its effect from data? If so, consider using it as a feature with a freely estimated effect. When units, measurement rules or output requirements determine a relationship, give it an explicit place in the computation. Check whether another path could alter it.

| Role | How the field enters the computation | Conditions and common errors |
|---|---|---|
| Feature with a freely estimated effect | Input to $f_\theta$ | The data must support estimation. Treating an identifier as continuous imposes an order and distances that may have no basis. |
| Fixed offset | Added with coefficient 1 to the specified linear predictor or raw score | Define it on that score scale. Passing it as an ordinary column lets the model estimate its effect. |
| Exposure | Number of opportunities, time at risk or measurement denominator | Depending on the target, use it in an offset, as a weight for a rate or to recover the total. Realized exposure may be unavailable at prediction time. |
| Reference estimate | Ordinary feature or fixed basis for an additive or multiplicative correction | Record the version, applicable population, valid domain and availability time. A fixed reference and a freely estimated effect impose different constraints. |
| Training weight | Determines a record's contribution to loss and may affect sampling, node support or stopping | Specify how the weight arises. A training weight usually need not reach the predictor. An outcome-dependent weight cannot serve directly as a request feature. |
| Conversion parameter | Converts the model output to the final units, total or probability | Check whether the estimator already performs the conversion. Provide a separate output rule if the parameter is missing. |
| Path selector | Chooses a model, triggers fallback or determines when to abstain | Use only states observable at decision time. Switching paths must also respect final output constraints. |

A field may serve several roles. To detect double counting, substitute one record into the full training objective and prediction formula. Account for every factor in both.

### 2.2 Use the same exposure for counts and rates

Let $N$ be a count, $e>0$ a known exposure and $Z$ the remaining inputs. Suppose $\mathbb E[N\mid Z,e]=e\,r(Z)$ is required. [Chapter II §6.3](../targets/scale.md#63-when-a-count-offset-and-a-weighted-rate-are-equivalent) gives two equivalent fits. One uses the count as the response with the fixed offset $\log e$ under a log link. The other fits the per-unit rate using $N/e$ as the response and $e$ as its weight. Under Poisson mean loss, the summed objectives differ only by a constant independent of the parameters. The interfaces must accept the respective response types. Use the same rate function family and other record weights, and align loss normalization and penalty strength.

**Trace exposure through each new request.** For a count model, supply that request's exposure, take its logarithm exactly once as the interface prescribes and read the total directly on the mean scale. For a rate model, multiply the predicted rate by that request's exposure. If the model also learns an effect of exposure or one of its derivatives, check the proportionality condition in §7.4.

**Arithmetic check.** Fix the rate at 3 and use exposures of 2 and 5. The totals should be 6 and 15. If both results are 3, first check for omitted exposure or a rate reported as a total. If they are 12 and 75, look for a second multiplication. Now convert exposure from years to months. For the same period, exposure increases by a factor of 12 and the rate falls by a factor of 12. The total must remain unchanged. Adjust the rate or corresponding intercept when testing unit conversions. Changing a single column is insufficient.

If $e=0$ implies a zero count by definition because there are no opportunities, handle that branch separately and check for contradictory records. If future exposure $E$ is unknown, write $r(Z,E)$ for the conditional rate per unit of exposure given $Z,E$. With only $Z$ available, the required mean total is $\mathbb E[E\,r(Z,E)\mid Z]$. If $r(Z,E)=r(Z)$, this simplifies to $r(Z)\mathbb E[E\mid Z]$. Multiplying mean exposure by the mean rate $\mathbb E[r(Z,E)\mid Z]$ omits the conditional covariance $\operatorname{Cov}(E,r(Z,E)\mid Z)$ whenever the relevant moments exist.

The way the model estimates the mean rate matters. Suppose $E>0$, the relevant means are finite and $\mathbb E[E\mid Z]>0$. Predict $N/E$ as a function of $Z$ alone, minimizing Poisson mean loss weighted by realized historical exposure. When the conditional optimum is positive, setting the derivative of the weighted conditional risk to zero gives

$$
r_w(Z)=\frac{\mathbb E[N\mid Z]}{\mathbb E[E\mid Z]}.
$$

This is the exposure-weighted rate. Multiplying it by mean exposure already recovers the conditional mean total. No covariance adjustment is necessary. This identity describes the unrestricted population optimum. When estimating rate and exposure separately, check their combined prediction error on the total scale.

If recovering the total requires realized exposure available only later, estimate future exposure, predict the total directly or explicitly deliver a conditional result for a specified exposure scenario.

### 2.3 Can a reference value serve as both a baseline and a feature?

Let $b$ be the reference value and $c$ the correction function. Distinguish two design objectives.

- **Preserve a known relationship.** If a change in $b$ must shift the final prediction by the same amount with the other raw inputs $Z$ fixed, start with $H=b+c(Z)$. For direct proportionality with a positive factor, start with $H=b\exp\{c(Z)\}$. In both cases check whether the implementation uses $b$ again when constructing $Z$.
- **Correct systematic errors that depend on the magnitude of the reference.** If $b$ is simply a useful estimate, the correction may depend on it. Check errors across ranges of $b$ and describe this freedom in the model specification.

For $b>0$, suppose the model takes the form

$$
\log H=\log b+\alpha\log b+q(Z),
$$

Then $H=b^{1+\alpha}\exp\{q(Z)\}$. The offset has coefficient 1, yet the elasticity of the final prediction with respect to $b$ is $1+\alpha$ for fixed $Z$. Penalizing $\alpha$ toward zero favors an approximately proportional relationship without guaranteeing exact proportionality. Section 7 examines indirect dependencies even when there is no explicit $b$ column.

If another predictor supplies the reference, establish whether its output is a raw score, a probability or a point prediction in the original units. A probability cannot enter a log-odds offset directly. Probabilities of 0 and 1 have no finite log odds. Clipping upstream predictions changes the baseline and can change the range of attainable corrections. Check this separately. If the reference can arrive late, cover both availability states in the input contract.

### 2.4 Keep weights, labels and audit fields out of the feature set

To decide whether a training field can be a predictor, remove the request's outcome and subsequent processing records. Try to reconstruct the field from sources permitted in production. If this fails, restrict the field to authorized training, evaluation or audit steps.

Passing the entire processed training table to the fitting interface is a common source of leakage. A class weight can reveal the class, an inclusion flag based on the final outcome can disclose the event and the date a label matures can reveal the time to completion. Even a field with an early timestamp may have been revised later. See [Kaufman et al. (2012)](https://doi.org/10.1145/2382577.2382579) on leakage and the separation of learning and prediction.

List the fields the predictor may read and their dependencies. For every target, weight and auxiliary record, specify the steps allowed to read it. Keep new columns out of the model until their roles are clear. If only the training weights change and the model has not been refitted, its prediction for the same request should remain unchanged unless the field has a separate, explicit role in prediction.

## 3. Identify which versions a historical request could use

### 3.1 Distinguish at least two times for each field

When a fact held in the world and when the system could retrieve it are separate questions. Temporal databases distinguish valid time from transaction time. See [Jensen et al. (1994, §§3.1–3.2)](https://doi.org/10.1145/181550.181560). In a prediction system, also track when computations finished, caches refreshed and serving versions changed. An online request may still lack access to a record that the source database can retrieve.

| Time or state | What it establishes | What it cannot establish alone |
|---|---|---|
| Event time or validity interval | Which time the fact describes and whether it falls in an aggregation window | Whether anyone had reported the value by then |
| Creation and revision times | Which computation or correction produced this version | Whether the service had switched to it |
| Actual availability time | When the prediction path could read this version | Whether the fact was still valid |
| Activation and withdrawal times | Which version a service, region or experiment group used | Whether the field arrived within the request's waiting period |
| Request input cutoff | Latest information the decision may use | What was available at the training cutoff or final evaluation |

Let $s$ be the time for which the state is requested, $t$ the input cutoff and $\tau\le t$ the actual time the field was read or its snapshot taken. Suppose version $v$ of a state table has a validity interval $[a_v,b_v)$ and was active on the relevant serving path over $[r_v,d_v)$. A candidate version must satisfy

$$
a_v\le s<b_v,\qquad r_v\le\tau<d_v .
$$

Fields may be read at different times. Set $\tau=t$ only for a read at the cutoff. Check the entity key, permissions, routing, expiration, read result and response deadline. Reconstruct the active intervals from the release records available at the time. If a later correction changed a past validity interval retroactively, use the version of the interval known at the original request. Resolve multiple candidates using the priority and tie rules then in force. With no candidates, follow the missing-value path in effect at the time.

If event times can change, first identify records visible at read time. Resolve versions, corrections and withdrawals by event identifier as of that time. Then use the resolved event time to assign window membership. Filtering by old timestamps first can hide a correction that moved an event out of the window. Early window filtering is safe only when event times are fixed or the query retrieves all relevant versions. Taking the last record may answer a state query. It cannot substitute for a definition of a count, cumulative quantity or number of distinct entities in a window.

> **Point-in-time check with a retroactive correction**
>
> A state takes effect at 09:00. The first version has value 12 and becomes readable and active at 09:03. The second has value 15 and becomes active at 09:20, retroactive to 09:00. Assume no other versions and no waiting beyond the input cutoff. A request at 09:02 should follow the unavailable path. Requests at 09:10 and 09:25 should read 12 and 15, respectively. If replay returns 15 for all three, check whether it selected from the final snapshot by valid time alone. Even if the 09:10 request reads 12, verify that derived ratios and missingness indicators also use the first version.

[Raprolu (2023, “Entity data sources”)](https://airbnb.tech/data/chronon-a-declarative-feature-engineering-framework/) explains why daily snapshots of a mutable entity table alone cannot recover intraday changes in Airbnb's Chronon. Retaining the change stream offline makes historical reconstruction possible. [Azure Machine Learning's point-in-time join documentation, application programming interface (API) v2](https://learn.microsoft.com/en-us/azure/machine-learning/offline-retrieval-point-in-time-join-concepts?view=azureml-api-2) uses the lookback period and source delay to bound opposite ends of the eligible time window. Use a fixed delay when source timeliness supports that assumption. For long delays in the tail or retroactive revisions, verify availability record by record.

### 3.2 Separate historical facts, fitted state and inputs derived from labels

Let $T$ be the fitting cutoff and $t_i<T$ the historical request time for training record $i$. They govern different quantities. Confusing them can bring future information into historical requests or cause parameters that can be estimated jointly to be treated as historical facts specific to each request. For each source, check whether the last permitted read occurred before $t_i$. In that case, apply the earlier cutoff to that source.

| Source | Eligible information | Check |
|---|---|---|
| Raw facts and real-time statistics for the request | Reconstruct the window, routing and availability at the applicable read time. | Delay a source record's arrival. Earlier requests should no longer use it. |
| Training targets for the current fit | For each target and horizon, use the permitted label version available by $T$. Require maturity for complete-label supervision. | A label that arrived after the request may train a later model. Exclude it from the historical inputs. For partial or delayed supervision, check the mask in [Chapter X §1.2](../fitting/selection.md#12-account-for-multiple-timestamps-in-historical-records). |
| Vocabulary, standardization parameters and bin boundaries of the current candidate | Estimate from the training portion allowed for this fit. Apply to requests that use this model. | Hold training data fixed. Changing validation extremes or adding a validation-only word must leave the fitted parameters unchanged. |
| Historical rates and mean outcomes available at request time | Eligible outcomes received by the applicable read time | Check event time and label arrival. An immature outcome in the window is still unknown. |
| Upstream predictions, target encodings and baselines for residuals | Out-of-sample predictions appropriate to the fit or eligible historical versions | Trace the upstream training set, label cutoff and mapping. Keep each outcome out of its own inputs. |
| Exact replay of a historical production prediction | Transformer, model and output processing actually active then | Keep the historical state intact. Current vocabulary or scale estimates would invalidate the replay. |

To assess a candidate refitted at $T$, use the eligible training set to estimate a common scale and apply it to earlier training rows. To assess a continuously updated procedure, fit separately at each historical update and apply the result when it actually took effect. These comparisons answer different questions. See [scikit-learn 1.7, “Common pitfalls,” §§11.1–11.2](https://scikit-learn.org/1.7/common_pitfalls.html) on keeping data separate when fitting preprocessing steps.

**Trace the target's contribution to every supervised encoding.** Suppose a categorical field has only one level in the modeling data, with $n_+$ positive binary labels among $n$ records. Leave out row $i$ and use a fixed prior mean $p$ and smoothing strength $\alpha\ge0$. Its encoding is

$$
z_i=\frac{n_+-y_i+\alpha p}{n-1+\alpha}.
$$

Within one training set containing both classes, positive and negative cases receive two distinct values. A single split perfectly separates them in training. Every new request for that level receives the same constant from the full training set. Leaving out the row removes the direct reference to its outcome but can leave a systematic difference that the model can exploit. See the counterexample in [Prokhorenkova et al. (2018, §3.2)](https://proceedings.neurips.cc/paper_files/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf).

**Isolation check.** Freeze fold membership, the specified set of target classes and the random state. Change only the held-out fold's labels. If the other folds determine the entire encoding rule, the held-out inputs must stay unchanged. If they change, check first for priors, smoothing strength, feature selection or upstream tuning estimated on the full dataset.

Choose the procedure to suit the task.

1. For exchangeable training records that permit random splitting, use cross-fitting. Estimate the encoding for each training subset from the remaining eligible data. Keep external validation data separate throughout. Estimate any outcome-dependent prior mean, smoothing parameter or upstream model setting within the same eligibility limits. Fit the final serving map on the permitted training data.
2. If use requires separating entities or using only the past, generate upstream scores and encodings under that constraint. For temporal tasks, also restrict the actual arrival time of labels. For the earliest batch without history, use a prespecified prior, independent history or the unavailable path.
3. For internal category statistics, check the estimator's permutation, update and validation rules. A prefix in a random permutation has a different meaning from the chronological past. Statistics used as real-time historical facts must respect the actual sequence of events.

[TargetEncoder in scikit-learn 1.7](https://scikit-learn.org/1.7/modules/generated/sklearn.preprocessing.TargetEncoder.html) uses cross-fitting in `fit_transform`. Calling `fit` and then `transform` on the original training set generally gives different results. This version uses stratified $K$-fold splitting for classification and ordinary $K$-fold splitting for continuous responses. For exchangeable observations, a starting comparison can use `cv=5`, `shuffle=True`, `smooth="auto"` and a fixed `random_state`. For integer-valued regression targets, set `target_type="continuous"` explicitly if automatic detection would infer a class label. Even without shuffling, later records can contribute to earlier encodings and the same entity can appear on both sides of a split. Construct the eligible folds explicitly when chronology or entity separation matters.

**Historical rate denominators and cold starts.** Suppose a request at $t$ uses a conversion rate over the past $W$ days. Select opportunities occurring in $[t-W,t)$ and determine outcome availability using the read times in §3.1. With a fixed conversion observation period, one auditable rule admits only whole cohorts whose observation period has ended and whose outcomes are fully recorded. Including early conversions from recent cohorts while excluding the remaining opportunities still under observation inflates the estimate. To keep recent opportunities, estimate their contribution separately under a model of delayed feedback.

Let $n$ be the number of eligible opportunities and $k$ the number of conversions. Initially condition on $n$. Suppose conversion probabilities $p$ for comparable entities come from a common distribution. Conditional on $p$, assume independent opportunities with stable probability. A beta prior with $0<\mu<1$ and $\kappa>0$ gives

$$
\begin{aligned}
p&\sim\operatorname{Beta}(\kappa\mu,\kappa(1-\mu)),\\
k\mid n,p&\sim\operatorname{Binomial}(n,p),\\
\mathbb E[p\mid k,n]&=\frac{k+\kappa\mu}{n+\kappa}.
\end{aligned}
$$

Here $\mu$ is the prior mean for comparable entities and $\kappa$ controls shrinkage. Estimating them from eligible history gives an empirical Bayes approach. Respect time and fold boundaries in that estimation too. For hierarchical information sharing in rare click-through events, see [Wang et al. (2011)](https://doi.org/10.4018/978-1-60960-189-8.ch001).

Take $\mu=0.10,\ \kappa=9$. With $n=0$, the raw rate is undefined and the posterior mean is 0.10. With one opportunity, the estimates are 0.09 without conversion and 0.19 with conversion. Supply the smoothed rate and $n$ together, or retain $(k,n)$ and let the model learn how much to shrink. The latter requires enough comparable entities across denominator sizes. Evaluate entities with no, few and many historical observations separately. If opportunity counts predict conversion propensity, consider size-specific priors. If opportunities are strongly correlated or rates drift, reassess shrinkage. If the denominator itself is subject to a proportionality constraint, trace every path by which it affects the prediction.

Time since the last event also needs a state indicator. Compute elapsed time only when the last event can be identified. Mark the field inapplicable if the event has never occurred. With complete records only for the last $W$ days and no event in that window, any previous event was at least $W$ days ago. If the history source is unavailable, use a separate missing-value path. Filling all three cases with infinity or the same cap hides differences in historical coverage.

### 3.3 Check whether training and prediction use the same inputs

Distinguish two checks. For replay of a historical production version, match each value to what the service actually read. Out-of-fold training encodings and the full training map used in production differ by design. Verify each against its own eligible information, then compare offline and online predictions using the same frozen version.

Where logging is permitted, retain the request identifier, read time, path, versions and necessary observed inputs for requests that can be paired. If full logging is too costly, sample representative production requests and maintain a separate set for rare exceptions. See [Google's *Rules of Machine Learning*, rules 29 and 37](https://developers.google.com/machine-learning/guides/rules-of-ml/). Locate discrepancies in the following order.

| Checkpoint | Quantities to compare | Investigate first |
|---|---|---|
| Request sets | Total requests, successful matches, unmatched cases on each side, one-to-many matches and duplicates | Wrong join keys, unlogged timeouts, retention of displayed results only |
| Raw state | Values, units, reasons for missingness, versions and data age | Mutable tables, time zones, caches, revisions and timeouts |
| Encoded inputs | Column names and order, types, stored positions in sparse arrays, nonzero entries and category codes | Transformer state, column selection, defaults and precision conversions |
| Model and output | Path, raw score, quantities used for conversion and final result | Saving and loading, offsets, class order, calibration and fallback |
| Batch distributions | Coverage and value distributions by period, source and path | Changes in request mix, sampling, label selection or collection rules |

Require exact agreement for discrete states and category identities. For continuous values, agree on absolute and relative tolerances in advance. Near splits or decision thresholds, also check whether the path changed. Even a small numeric difference can cross a discrete boundary. Compare missingness masks before comparing values observed on both sides.

[Airbnb (2024, “Online-offline consistency”)](https://airbnb.tech/data/chronon-airbnbs-ml-feature-platform-is-now-open-source/) describes retrieving primary keys, request times and observed values from online read logs, then recomputing and comparing values for the same keys and times. [Breck et al. (2019, §§4 and 6.2)](https://proceedings.mlsys.org/paper_files/paper/2019/file/928f1160e52192e3e0017fb63ab65391-Paper.pdf) distinguish discrepancies for the same example, distribution shifts and selection differences. Google Play found several recommendation features always present in training and always absent from serving logs. The authors report that removing the discrepancy improved the app install rate on the store's main landing page by 2% in an online controlled experiment. The section gives insufficient sample size and interval information to estimate the benefit elsewhere.

Identical marginal distributions can hide a swap of two people's values. Conversely, perfect agreement on paired requests can arise when both systems use the wrong units or an ineligible state. The first problem needs request-level comparison. The second requires an independent source, a manual calculation or a known invariant of the task. Report pairing coverage alongside the discrepancy rate for matched requests so that unreplayable requests remain visible.
