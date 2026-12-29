# Check reliance, substitutes and joint value

Chapter X · [§§1–2](search.md) · §§3–4 · [§§5–6](compression.md) · [§7](cost.md) · [Sources](cost.md#references)

## 3. Distinguish model reliance from incremental value after refitting

### 3.1 Interpret the comparison underlying each importance score

Before interpreting a ranking, identify the model version, requests, reference and output or loss used to calculate it. Even on the same data, models with similar performance may rely on different inputs (Fisher et al., 2019). Shapley Additive Explanations (SHAP) allocate the difference between a prediction and a reference among inputs (Lundberg & Lee, 2017).

| Evidence | What it describes | What it cannot directly establish |
|---|---|---|
| Linear coefficient and its magnitude | Change in the prediction on the model's linear scale as the coordinate changes, given the other columns, encoding and regularization | Which column is more useful across different units, or which can substitute after refitting |
| Tree split counts and gains in the training objective | Splits selected in this fit and columns credited with gains | Whether an unused column remains unhelpful after competing columns are removed |
| Mean absolute SHAP value | Typical magnitude attributed to a column under the chosen background data, model output scale and attribution rule | Change in task loss after removal or whether a source can be retired |
| Group permutation with a fixed model | Change in current model performance under a specified disruption | How much retraining can recover or whether missing-data procedures work during an outage |
| Removal followed by refitting | Performance difference under specified training rules and remaining inputs | Value for all models or the causal effect of changing an operational process |

Averaging absolute SHAP values discards direction and uses no observed outcomes to assess improvement. Methods differ in how they handle dependencies and interactions, so rankings can differ. A feature can receive zero attribution for every input combination supported by the data distribution even when the model depends on that feature. This can occur when the attribution rule evaluates the model on combinations outside that support (Bhattacharjee et al., 2025, Herbinger et al., 2026).

For loss-based attribution, determine whether the desired quantity is the average value of adding a group to many different sets of inputs. Averaging gains over orders of addition can assign credit to both of two substitutes. Removing each in turn from the current full set may show that either alone suffices (Covert et al., 2020).

### 3.2 Specify how to change inputs to a fixed model

Let $R$ be loss on the designated requests, with lower values preferred. For a fixed fitted model $f$, separate the group $G$ under study from the remaining inputs $S$. Let $\widetilde G$ be the perturbed group. A measure of model reliance is the change in loss (Fisher et al., 2019, Au et al., 2022),

$$
P_G=R\bigl(f(S,\widetilde G)\bigr)-R\bigl(f(S,G)\bigr).
$$

Use identical requests, outcomes and weights in both evaluations. Repeat random perturbations and report their mean loss difference and variability. This variability describes perturbations for the given model and requests only. Estimate uncertainty from resampling and retraining separately.

| Perturbation | What it preserves | Interpretation and limits |
|---|---|---|
| Group permutation | Move all columns of a group under one row permutation to preserve combinations within the group. | Measures the effect of breaking the link with the original request. Also breaks associations with other inputs. |
| Conditional permutation or resampling | Approximate the plausible distribution of the group given remaining inputs. | Examines residual variation in context. Depends on the conditional distribution estimate and actual scope for substitution. |
| Simulated missingness, delay or outage | Use the indicators, cache lookups and fallback rules that the failure would trigger. | Estimates service behavior under that failure. Apply shared failures to all affected fields. |

Independently shuffling a numerator, denominator and ratio creates impossible combinations. Even a common permutation can conflict with time, entity state or derived values outside the group. To simulate a realistic change, alter the source records within feasible conditions and recompute dependent features. Include every affected column in $G$. Replace shared information at the entity or batch level at which it actually changes. If only final inputs can be perturbed, limit the conclusion to that perturbation (Hooker et al., 2021).

Conditional resampling has a complementary limitation. If $S$ determines $G$ exactly, drawing from the true conditional distribution leaves $G$ unchanged. The loss difference is then zero even for a model using only $G$. Coarse conditioning strata can allow implausible replacements. Fine strata may leave no alternatives. When approximating the distribution by groups, report how many requests actually changed (Molnar et al., 2024).

### 3.3 Refit affected components when assessing removal

Let $L(S)$ denote loss on the same requests after refitting under the agreed procedure using only $S$. Let $L(S+G)$ denote loss with $G$ also available, where $+$ combines input sets. Define

$$
V(G\mid S)=L(S)-L(S+G).
$$

A positive value means that adding $G$ reduces loss, or equivalently that removing it from that full design increases loss. A negative value favors the smaller design in this comparison. The two models can learn different parameters and substitutions, whereas $P_G$ holds the model fixed (Au et al., 2022).

1. **Specify what removal entails.** Identify affected inputs and states separately for deleting a column, removing its contribution to all derived features or retiring a source.
2. **Rebuild affected dependencies.** Reestimate imputation, selection, projections, upstream models and downstream parameters that would change. Reselect affected thresholds or calibrators using eligible training data. Reuse unaffected results if fitting eligibility is unchanged.
3. **Compare aligned requests.** Keep output units, input cutoffs and evaluation weights fixed. For additive losses, compute paired differences per request before taking the weighted average. Prefer fitting both designs on the same training requests where feasible. If the new design also changes training coverage, report performance with the data actually available to each.
4. **Evaluate substitution directly.** To replace A with B, compare retaining A with switching to B. Removing A alone cannot measure the gain from adding B.

**For small differences, measure retraining variability first.** Even with the same random seed, changing the column count can change sampled columns or initial parameters. Hold data partitions fixed and refit both designs with several seeds. Record paired loss differences for each. Repeated sign reversals undermine a conclusion from one run. Assess changes in training data separately under [§6.1](compression.md#61-repeat-the-choices-that-can-change) (Bouthillier et al., 2021).

Over the same population and an unrestricted class of predictors, additional inputs can be ignored, so the best attainable loss cannot increase. Finite data, specific algorithms, tuning budgets and fitting errors affect actual comparisons. $V(G\mid S)$ measures the difference between the tested designs. It need not capture the full population predictive value of the information (Williamson et al., 2023).

### 3.4 Resolve disagreement between the two comparisons

| Observation | First interpretation and next action |
|---|---|
| Large loss increase under perturbation, small increase after removal and refitting | Check whether remaining inputs compensate or perturbation created implausible combinations. Consider the smaller refitted model. This evidence alone cannot justify cutting off the input to the existing model. |
| Small increase under perturbation, large increase after removal and refitting | Check how many values actually changed, whether perturbation covered one column while removal affected the whole source and whether refitting budgets were comparable. |
| Both increases small | Examine critical requests, joint removal and resources actually released. For several removals, compare the final combination intended for deployment. |
| Both increases large | Prioritize retention or find a substitute recovering most of the gain. If retirement is mandatory, specify residual loss and mitigation. |

Judge increases relative to the task costs and uncertainty agreed in advance. If perturbation reduces loss, check reproducibility and possible misuse of the input. If removal and refitting reduce loss, assess the smaller design directly on performance and cost.

When random sampling in attribution drives rank variation, increase the relevant sample count and assess whether ranks near the selection boundary are distinguishable (Goldwasser & Hooker, 2025). When training samples drive variation, resample and refit. More permutations of a fixed model reduce only the variation from permutation (Molnar et al., 2023).

## 4. Compare substitutes and complementary inputs jointly

### 4.1 Hold the other inputs fixed

If two groups may substitute for one another or work only together, hold the other inputs $S$ fixed and fit four designs. For overlapping original columns, specify whether the shared part belongs in $S$, comes with either source or requires both. Rebuild all eligible derived quantities under common rules.

| Design | Available inputs | Loss |
|---|---|---|
| Baseline | $S$ alone | $L_0$ |
| Add A alone | $S$ and A | $L_A$ |
| Add B alone | $S$ and B | $L_B$ |
| Add both | $S$, A, B and the agreed joint quantities | $L_{AB}$ |

The gain from B is $L_0-L_B$ without A and $L_A-L_{AB}$ with A. Their difference is

$$
D=(L_A-L_{AB})-(L_0-L_B)
  =L_A+L_B-L_{AB}-L_0.
$$

- $D>0$ indicates a larger gain from B in the presence of A. Check whether the joint design actually outperforms feasible single-group alternatives.
- $D<0$ indicates a smaller gain from B in the presence of A. Both may still merit retention if the remaining gain is sufficient.
- $D=0$ indicates equal gains on the current loss scale. Opposing effects across requests can cancel, leaving local interactions possible.

Estimate the four-loss contrast using paired results on the same requests. If uncertainty leaves the sign of $D$ unresolved, the point estimate alone cannot establish substitution or complementarity.

This comparison concerns four trainable designs. Statistical dependence and interaction can both affect joint gains (König et al., 2025). Model capacity, additional joint features and estimation error also affect $D$. To separate access to both groups from explicit interaction features, compare designs with both groups present, with and without the interaction terms. The loss contrast alone cannot identify the mechanism.

**Either group may be removable alone while joint removal exceeds the limit.** Suppose the four losses in table order are 10, 6, 6 and 5.8. Relative to retaining both, dropping either adds 0.2 to loss. Dropping both adds 4.2. With an allowed increase of 0.3, both individual removals warrant further evaluation on point estimates, whereas joint removal already exceeds the allowance.

### 4.2 Specify what a substitute must achieve

**Use correlation to identify candidates.** With highly correlated columns, the few requests departing from the common trend may determine performance. Near-zero linear correlation can coexist with a predictable nonlinear relationship. Check whether each group is independently obtainable on critical requests, particularly when the other fails. Then assess whether either group alone meets requirements (Guyon & Elisseeff, 2003).

| Required substitution | Comparison |
|---|---|
| Equivalent average performance | Compare losses after refitting under the same task, weights and constraints. |
| Equivalent decisions for individual requests | Compare scores, rankings, threshold crossings and consequences of changed decisions on shared requests. |
| Fallback during outages | Confirm independent access to the substitute when the primary source is late or unavailable. Measure performance after switching. |
| Independent maintenance | Verify that acquisition, fitting, updates and fallback no longer require the retiring input or service. |

Several feature sets may have similar performance. To find alternatives, limit shared columns, groups or sources, or exclude a dependency directly. Reducing column overlap can change the selected list without reducing shared failures. For source independence, include common upstream dependencies in the restrictions (Borboudakis & Tsamardinos, 2021, Bach & Böhm, 2025).

**For restrictions on indirect use, distinguish inferability from influence on decisions.** Little performance change after removal cannot establish whether the model still uses restricted information. Within the authorized audit scope, examine what retained fields can reveal separately or jointly. Trace whether the model forms relevant intermediate results and how they affect outputs (Datta et al., 2017). Remove or redesign prohibited paths, refit and reassess. [Chapter I, §6.2](../design/priorities.md#62-verify-the-conditions-for-use-and-specify-fallbacks) covers the initial proxy checks.

### 4.3 Account for coverage in incremental value

**Separate input eligibility from retrieval and delivery.** For each request, identify the versions eligible at the input cutoff. Record which of those versions the system retrieved, when they arrived, which prediction path ran and whether it met the delivery deadline. An eligible version can arrive after the cutoff and still support an on-time prediction. Waiting cannot make a later publication eligible for the same decision. See [Chapter XI, §1.2](../computation/inputs.md#12-distinguish-the-input-cutoff-the-effective-time-of-state-and-the-actual-read-time) for version timing and [Chapter XI, §7.3](../computation/updates.md#73-specify-permissible-outputs-for-each-failure) for retries and fallbacks.

Under a common acquisition policy, fix the time at which the service stops waiting for inputs ([Chapter III, §3.3](../observations/fallback.md#33-measure-actual-coverage-under-time-and-capacity-constraints)). Group requests by the eligible inputs obtained by that time. For two sources the four possibilities are both A and B, A alone, B alone or neither. Count a confirmed absence as usable when it supplies the required information. Distinguish it from a skipped lookup, a failed query and a late response. A skipped lookup leaves the potential response unknown.

Use the same acquisition records to group results for every design. Within each group, assess the path each design would actually use with its own inputs, processing time and fallback rules. A retired source's status may inform retrospective analysis only. It cannot guide routing after retirement.

**Under a fixed acquisition policy, distinguish gains with available values from gains over all requests.** For a mean per-request loss, let $p_h$ be state $h$'s share of total request weight and $v_h$ the mean loss reduction from adding a group in that state. Overall gain is $\sum_h p_h v_h$. States must be mutually exclusive and exhaustive. Use consistent weights for shares and within-state means. Recompute pooled metrics such as the area under the receiver operating characteristic curve or the F1 score from individual results combined across states. Refitting can affect uncovered requests, so their $v_h$ need not be zero.

**When acquisition changes, reassess what the data support.** Value on covered requests, value over all requests under existing acquisition and potential value after extending acquisition are distinct. If the input has never been collected in the prospective population, covered cases alone cannot establish the value of purchasing it there. Collect a representative sample or state the assumptions required for transfer (Von Kleist et al., 2025).

To stop querying the source, also remove any hit indicators, response codes and wait times available only after a query. Discarding the returned value while continuing to query retains both fees and latency.
