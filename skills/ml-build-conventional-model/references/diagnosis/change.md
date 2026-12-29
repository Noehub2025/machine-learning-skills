# Investigate probabilities or a change after release

Chapter XII · [§1–2](triage.md) · [§3–4](discrepancy.md) · [§5–6](fit.md) · [§7–8](pipeline.md) · **§9–10** · [§11–12](resources.md)

Use §9 for calibration, coverage or policy changes. Use §10 for a new fit, device, checkpoint or rollback.

[9. Diagnose probabilities, intervals, prediction sets and decisions](#9-diagnose-probabilities-intervals-prediction-sets-and-decisions) · [10. Diagnose problems after refitting, updating, migration and recovery](#10-diagnose-problems-after-refitting-updating-migration-and-recovery)

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0.

## 9. Diagnose probabilities, intervals, prediction sets and decisions

### 9.1 What does “worse probabilities” mean?

Fix the probability vectors actually reported. Verify the true class column, label encoding, precision and missing rows. In binary prediction, let $Y\in\{0,1\}$ indicate the event and $P$ denote the delivered positive class probability. Calibration requires $E[Y\mid P]=P$ in the population of interest. If promised by group, check within each group too. Probability loss, calibration, ordering and action cost answer distinct questions.

**Arithmetic check.** Two equally weighted requests have outcomes $(0,1)$ and probabilities changing from $(0.5,0.5)$ to $(0.2,0.8)$. Single-component Brier loss falls from 0.25 to 0.04. Put each distinct score in its own bin and average the absolute differences between mean predictions and event rates, weighted by bin counts. The result rises from 0 to 0.2. With one bin both versions give zero calibration error because the second version's signed deviations cancel. Two records can test the metric implementation but cannot establish population calibration.

Work through each comparison from left to right. Add model complexity only after checking the preceding step and confirming that a discrepancy remains downstream.

| Remaining explanation | Minimal comparison | Result that changes the next step |
|---|---|---|
| Raw field meaning changed. | Fix predictor, requests and visibility time. Restore the old mapping or reconstruct from raw facts. | If replacing the faulty mapping resolves the difference, repair it and recompute affected actions. If affected model inputs already agree, inspect state. |
| Saved state, cache or initial scores are stale. | With identical model inputs, vary external baselines, rounds used, index, cache and associated mapping separately. | Recovery of raw scores locates the problem at or before scoring. If scores agree row by row but probabilities differ, check output transformations. |
| The mapping is inaccurate. | Fix raw scores. Compare original probabilities, a simple intercept correction and a refitted mapping on independent data. | If recurring bias in new windows yields to a simple correction, keep the base model for now. Use [Chapter XI §7.4](../predictions/actions.md#74-decide-whether-evidence-warrants-correction) to decide whether a new map is warranted. A single mapping cannot restore lost distinctions if equal scores carry different risks under observable conditions. |
| Features or capacity are inadequate. | Fix label eligibility. Test whether interactions among current features or a new observation reliably predict residuals after calibration. | If only new information gives independent gains, address inputs first. If neither improves enough, check power, noise and scope of application. |
| Probabilities meet requirements but actions worsen. | Fix probabilities. Recompute costs, tie rules, feasible actions and slots for the full cohort. | If restoring the policy alone resolves the anomaly, check whether its changes also affected targets or training weights before changing the model. |

### 9.2 Find where bias concentrates

**Distinguish changes in traffic from changes in routing.** In [Chapter XI §10.2](../predictions/replay.md#102-determine-whether-poorer-overall-calibration-calls-for-separate-fits), both paths predict 0.5 within a fixed probability bin, but their event rates are 0.4 and 0.6. Increasing the lower-risk path's share from 0.5 to 0.8 reduces the pooled rate to 0.44 (a signed gap of $-0.06$). The composition term in §3 accounts for the entire change. Check the existing bias within each path separately.

For a routing change, replay both rules on identical requests. Compare visible information, probabilities, label eligibility and cost separately for requests that stay on the main path, stay on fallback or switch in either direction. With unchanged scores, labels and weights, reassigning those requests cannot change the pooled event rate. If it changes, check bin membership, omitted records and whether actions affected which outcomes were observable.

**Report tail counts.** Set fixed bin edges using reference-window quantiles and operational thresholds. Merge repeated cutoffs. Report requests, independent sources, predicted events $\sum_i p_i$, actual events $\sum_i y_i$ and their signed difference in each bin. When many requests share a score, examine paths separately. [Roelofs et al. (2022)](https://proceedings.mlr.press/v151/roelofs22a.html) found that equal-frequency bins typically gave less bias than equal-width bins in their calibration error simulations. Changing resolution alone can alter the measured error. Keep fixed boundaries for the main comparison.

Suppose 10,000 independent requests all report $10^{-4}$, implying one expected event, and none occurs. If the probabilities are correct and events independent, this has probability $(1-10^{-4})^{10000}\approx0.368$. The observation gives little reason to lower predictions to zero. For unequal probabilities under conditional independence use $\prod_i(1-p_i)$, computing the sum of $\log(1-p_i)$ first for numerical stability. Preserve batch dependence when shared raw material drives risk. [Riley et al. (2021)](https://doi.org/10.1002/sim.9025) discuss how prevalence and desired precision affect external validation sample size. Their binary outcome design supplies no universal event count threshold.

**Test whether the bias is a common shift.** Recover pre-clipping scores first if clipping caused ties at the extremes. For probabilities strictly between 0 and 1, groups known before action and sufficient score variation, fit $\operatorname{logit} p^*=a+b\operatorname{logit}p+\gamma_g$. Compare an intercept-only adjustment ($b=1$, no group offsets), a common slope with constrained group offsets and group-specific slopes. Use a reference group or a sum-to-zero constraint to distinguish offsets from the intercept. If differences persist, use the support criteria in [Chapter XI §10.2](../predictions/replay.md#102-determine-whether-poorer-overall-calibration-calls-for-separate-fits) before fitting separate curves. Select the mapping on development data and check group losses and actions in an independent window.

### 9.3 Measured check. Can one calibrator comparison determine future refit policy?

Start with the binary example from [Chapter XI §10.5](../predictions/replay.md#105-test-whether-refitting-the-map-reduces-action-costs). On the original 1,000 evaluation requests with initial probability explicitly set to 0.5, mean cost is 0.1734 with the old mapping and 0.1760 after refitting, a difference of $+0.0026$. Which decision does this support? Replacing the mapping for this particular model and replacing it after every future refit require different evidence.

**Separate reproduction from extension.** This section uses XGBoost 3.2.0 throughout. First specify `base_score=0.5` to recover those results, then omit it so training estimates the initial probability. For both rows labeled “Original 1,000,” [Chapter XI §10.5](../predictions/replay.md#105-test-whether-refitting-the-map-reduces-action-costs) reports the number of changed actions, observed cost differences and rounded paired standard errors. The last column uses the known risks calculated here. Automatic estimation gives an initial probability of about 0.493333. Each initialization trains its own model. Only within-model comparisons isolate the calibrator.

**Two further comparisons.** First preserve training and calibration samples and draw another 20,000 evaluation requests. Then fix those 20,000 inputs and replace training and calibration samples 40 times.

The three inputs are independent standard normals. Event probability is $\sigma(1.3x_1-x_2+x_3x_2)$, where $\sigma(z)=1/(1+\exp(-z))$. Train 136 rounds on the first 1,200 rows. On the next 800, fit separate logistic regressions to raw scores from the first 113 rounds and all 136. **Both delivery paths use 136-round scores.** One retains the mapping for 113 rounds and the other uses the refitted mapping. Errors cost 1. Perfect review costs 0.20 with unlimited slots. Refer only when the maximum class probability falls below 0.8. Differences always subtract the retained mapping's cost from the refitted mapping's cost.

Synthetic data reveal each request's true risk $r_i$. Classifying as 0, classifying as 1 and referring have conditional expected costs $r_i,1-r_i,0.2$ respectively. Substituting them for observed losses removes label sampling variation at fixed inputs. A model estimate in a real system cannot stand in for known risk.

**Fix training and calibration records and change only evaluation requests.** Seed 7 generated the original records and independent seed 1701 the new ones. Standard errors refer only to each current pair of fitted procedures. With observed new minus old cost differences $d_i$ for $n$ independent requests and sample standard deviation $s_d$, the paired standard error is $s_d/\sqrt n$.

| Initial probability | Evaluation requests | Changed actions | Observed mean cost difference | Paired standard error | Mean difference from known risks |
|---|---:|---:|---:|---:|---:|
| 0.5 | Original 1,000 | 33 | +0.002600 | 0.001928 | +0.002059 |
| 0.5 | New 20,000 | 613 | +0.001580 | 0.000445 | +0.001450 |
| Estimated | Original 1,000 | 13 | −0.000400 | 0.001524 | −0.000168 |
| Estimated | New 20,000 | 275 | +0.000900 | 0.000288 | +0.000931 |

The 20,000 new requests favor retaining the mapping for both specific fits. Under automatic initialization, the small original advantage of refitting disappears. Even substituting known risks for labels leaves opposite signs across cohorts. **Which near-boundary requests enter the evaluation sample** also matters. Simulating outcomes repeatedly on the same 1,000 rows would miss this variation.

**Fix 20,000 evaluation inputs and change only development data.** Seeds 101 through 140 generate 40 sets of training and calibration records. Each time compute the conditional expected cost difference on the same new inputs. Both initializations use the same seed sequence.

| Initial probability | Mean difference over 40 runs | Sample standard deviation of differences | Runs favoring refitting |
|---|---:|---:|---:|
| 0.5 | +0.000139 | 0.000813 | 17 / 40 |
| Estimated | +0.000134 | 0.000662 | 17 / 40 |

These standard deviations reflect changing development data. Conditional on the evaluation inputs, the Monte Carlo standard errors of the two means over 40 independent development samples are approximately $0.000813/\sqrt{40}=0.000129$ and $0.000662/\sqrt{40}=0.000105$, comparable to the means themselves. The previous table's paired standard errors quantify variation across evaluation requests at fixed fits and cannot substitute for these. The 17 favorable runs in each setting need not involve the same draws. To separate training from calibration variation, hold one tree model fixed, draw several calibration sets, then repeat with different tree models. The shared 20,000 inputs do not provide 40 independent future environments.

**Decision.** For the two seed-7 models under this data-generating process and cost structure, direct comparisons favor keeping the old mapping. The evidence leaves an unconditional rule to refit every time unsupported. Prespecify the minimum gain worth switching for and evaluate over several actual update cycles. If probabilities also determine external quotes, assess the required probability quality separately. Referral cost alone cannot settle that question.

[Berta et al. (2026, CalArena preprint, Table 1 and Figure 1)](https://arxiv.org/abs/2605.30188v3) compare stored predictions from eight models across 104 binary TabRepo datasets, totaling 832 experiments. Comparing mappings on shared scores helps isolate calibration methods. Cross-dataset win rates cannot predict project savings per refit. The two experiments here explicitly differ in which predictions remain fixed.

### 9.4 Why can one path repeatedly miss despite adequate coverage overall?

For a delivered interval or class set $C_i$, define the miss indicator $M_i=1\{Y_i\notin C_i\}$. Retain both endpoints or the full class set before and after delivery adjustments alongside the indicator. Wide intervals or reporting every class can raise coverage. Report covered count, denominator, width or cardinality, empty-set rate and all-class rate.

**Identify whom the guarantee covers.** Of 100 requests, suppose 87 of 90 primary requests and 3 of 10 fallback requests are covered. Overall coverage is exactly 90%. This cohort meets a 90% aggregate target without establishing long-run performance. If each path requires 90%, observed fallback coverage raises a serious concern. A marginal guarantee for the population cannot imply the same coverage at every input. See [Barber et al. (2021)](https://doi.org/10.1093/imaiai/iaaa017).

| Replay on the same requests | Comparison to retain | Next judgment |
|---|---|---|
| Freeze the model and recompute each calibration score. | Sort the $n$ split conformal scores ascending, append $+\infty$ and take the one-based rank $\lceil(n+1)(1-\alpha)\rceil$. Include equality at the boundary. | If only an interpolated quantile or strict inequality introduces misses, repair implementation first. |
| Fix the conformal boundary. | Compare sets before and after clipping, rounding, mandatory top-class-only reporting and fallback. | If misses appear only after one contraction, examine it first. Enlarged sets still need width checks. |
| Fix postprocessing. | For one new model compare the old score cutoff with one recomputed by that model on eligible held-out data. | If recalculation alone restores performance, check for omitted calibration during updates. Exclude recalibration records from this model selection. |
| Fix the complete procedure. | Match source, period, local support and label maturity. Separate upper and lower misses. | When both tails deteriorate, inspect dispersion first. For one tail, inspect location bias. Verify on fresh data. |
| Check paths separately. | Find features predictive of misses on an independent discovery set. Freeze the groups and validate elsewhere. | For persistent subgroup failures, use within-group exchangeability, sample size and allowed width to choose group calibration or limits on use. |

[Romano, Patterson and Candès (2019, Theorem 1)](https://proceedings.neurips.cc/paper_files/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html) establish marginal coverage for conformalized quantile regression. For diagnosis, recompute adjustment $d$ from $s_i=\max(L_i-Y_i,Y_i-U_i)$ and compare delivered intervals with $[L_i-d,U_i+d]$. For class sets using score $1-p_{iy}$, check the true class column and all classes satisfying $1-p_{ij}\le d$. Both require checking exchangeability of calibration examples and new requests under the original method.

[Tibshirani et al. (2019, Figure 1)](https://proceedings.neurips.cc/paper_files/paper/2019/file/8fb21ee7a2207526da55a679f0332de2-Paper.pdf) artificially shift test inputs in airfoil noise data. At a nominal 90%, mean coverage of ordinary split conformal prediction falls from 90.2% to 82.2%. Weighting for covariate shift requires checking conditional distributions, support and density ratios. A changed label definition provides no basis for reweighting alone. [Braun et al. (2026)](https://proceedings.mlr.press/v306/braun26c.html) diagnose conditional coverage by predicting the coverage event. Avoid using the same small set of misses repeatedly to select and validate groups.

### 9.5 Whose outcomes change under a new review policy?

With unlimited slots, costs of 0 and 1 for correct and incorrect decisions, and perfect review costing $c$, the minimum expected automatic risk under class probabilities $p_j$ is $1-\max_j p_j$. Review is worthwhile when that exceeds $c$. Compare [Franc and Průša (2019)](https://proceedings.mlr.press/v97/franc19a.html) on rejection risk. For imperfect review, include expected downstream errors, waiting and timeouts.

**Arithmetic check. A request with unchanged probability can also be affected.** One slot is available per shift. Requests A and B have automatic risks of 0.28 and 0.26 and each review costs 0.10. A originally receives the slot. A new mapping changes only A's risk to 0.24, transferring the slot to B. Both policies refer one request but two actions change. If independent inspection establishes that A would be wrong and B correct, total cost rises from 0.10 to 1.10. Reversing the true outcomes reverses the change. The new mapping's reported risks alone cannot establish realized benefits.

When the full batch has arrived, reviews each consume one slot and costs add without interference, allocate by descending positive savings. Retain the last selected and first excluded requests and recompute the whole batch. For sequential arrivals, replay actual times, remaining slots and queue state. Record entries, exits, displacements and timeouts. Reserving earlier slots for known future high-risk arrivals gives only a reference with advance knowledge.

When actions alter outcomes or only selected cases receive labels, first ask whether outcomes under alternative actions can be estimated. For single decisions let $\mu(a\mid x)$ denote the actual logging policy's action probability, $\pi(a\mid x)$ the candidate's and $C_i$ the observed cost. Suppose the logs capture sufficient decision conditions, action selection is conditionally independent of potential outcomes, outcome definitions are consistent, costs for logged actions are observable and each candidate action has positive logging probability where used. Then estimate mean cost by

$$
\widehat V(\pi)=\frac1n\sum_i\frac{\pi(A_i\mid X_i)}{\mu(A_i\mid X_i)}C_i .
$$

Report the maximum weight and unsupported actions. If the historical policy never referred a type of request, the logs cannot estimate the effect of referring all of them. See [Vlassis et al. (2019)](https://proceedings.mlr.press/v97/vlassis19a.html). With shared slots, per-request probabilities may be insufficient for joint cohort outcomes. Consult [Swaminathan et al. on slate recommendations](https://arxiv.org/abs/1605.04812v3) for structural assumptions. Without sufficient joint support, prioritize an authorized whole-shift comparison or limit conclusions to replayable actions and resource consumption.

## 10. Diagnose problems after refitting, updating, migration and recovery

### 10.1 Which change should be reversed after a release reduces quality?

Separate changes in training records, the procedure producing the predictor and execution of a fitted predictor. First ask **whether the old model reproduces its results in the new environment**. If a fixed fitted state reproduces the fault, inspect inputs, execution and reporting in §4. If only the new fit fails, compare training procedures. When linked states must match, restore a complete compliant combination first and distinguish components in isolation.

Choose an update cutoff and construct three states under actual release rules. Freeze the original model without new records, continue updating from an eligible checkpoint and refit from scratch in the prescribed window. Pair raw outputs, coverage and proposed actions on identical subsequent requests with matched follow-up and weights. Direct paired comparisons of delivered loss and realized cost require observable shared outcomes unaffected by actions and recomputable costs. Otherwise apply §9.5 to determine what is identifiable. A frozen model that no longer qualifies serves only as a diagnostic reference. Continued training can retain influences from outside the window. State whether the target procedure is continuous updating or re-estimation using only the recent window.

If replay confirms that the history window or cadence causes the loss, reconsider [the training window and update schedule](../fitting/update.md#85-decide-when-to-retrain-how-much-history-to-use-and-how-often-to-update). If the old calibration map is in question, isolate its contribution with [Chapter XI §10.3](../predictions/replay.md#103-change-the-model-with-calibration-fixed-then-the-calibrator-with-the-model-fixed).

| Reproducible difference | Remaining explanations | Next comparison that can change the decision |
|---|---|---|
| Continued training deteriorates while a fresh fit works. | Earlier history still matters or update state was restored incorrectly. | Compare uninterrupted and resumed updates with identical history and event order. If equal, check window, forgetting and effective update size. |
| Both updated fits deteriorate while the frozen fit works. | Shared new records are faulty or shared fitting rules changed. | Fix rules and swap recent and seasonally comparable historical windows. Fix records and restore sampling, class weights, penalty scaling and stopping in turn. |
| The new model's raw scores meet requirements while final cost rises. | Score scale no longer matches the old calibrator, or thresholds or allocation changed. | Freeze new scores and then-visible information. Verify reconstruction, replace the mapping, then vary only action rules. Keep evaluation labels out of mapping fits. |
| All three deteriorate for the same new population. | Information is insufficient or the population lies outside historical support. | Recompute on common support. Examine history and fallback for new groups separately. If all three lack information, stop switching among update methods. |

Training samples, randomization and evaluation samples all influence observed differences. For **a completed release**, retain the precise versions that took effect and estimate paired loss differences over independent evaluation units. For **whether to repeat the update rule**, repeat selection and fitting across several eligible cutoffs. Retain pairing. Report seed variation on fixed data separately from changes across periods. Windows sharing training or evaluation records cannot count as independent repetitions.

[Meta's ad ranking team (2024, model robustness section)](https://engineering.fb.com/2024/07/10/data-infrastructure/machine-learning-ml-prediction-robustness-meta/) describes checking new snapshots against held-out data before allowing traffic. This can block abnormal snapshots before complete online labels arrive. If repeated use of those results guides training changes, reserve other data to assess the revised strategy. See [Cawley and Talbot (2010)](https://www.jmlr.org/papers/v11/cawley10a.html) on variability and overfitting of selection criteria.

### 10.2 With the same seed but different selected models, which promotion should be checked first?

Order both searches as the scheduler saw them. Record each candidate's configuration, split, budget, metric report, time visible, retries and resources available then. Find the first differing proposal, promotion or stopping decision. If preceding reports already differ, repeat individual fits with candidates and data fixed. If those reports match, inspect tie handling, random state and scheduling rules. Rankings cannot supply unobserved later results for an eliminated candidate.

**Arithmetic check. What did early elimination cost?** Two candidates have small-budget losses 0.12 and 0.18. Only the first advances, reaching 0.11 at full budget. Elimination cost remains unknown. Only after completing the second at the same budget and obtaining 0.10 can we say early ranking cost 0.01 on these validation requests in this search. If budget levels use different validation subsets, rescore saved intermediate states on common requests first to distinguish progress from sample changes. The 0.01 cannot be extrapolated to deployment. [Li et al. (2018, p. 33)](https://jmlr.org/papers/volume18/16-558/16-558.pdf#page=33) discuss the difficulty of early comparisons when slower configurations ultimately win.

**Fix scores and vary only when reports become visible.** Add a third small-budget loss of 0.25. A simplified asynchronous rule awards the only full-budget slot irrevocably to the better of the first two reports received. Seeing 0.18 and 0.25 first promotes the second candidate. Seeing 0.12 and 0.25 first promotes the first. A synchronous rule waiting for all three always selects the first absent timeouts, ties and failures. This construction isolates order effects. Asynchronous successive halving in [Li et al. (2020, §3.2, Algorithm 2)](https://proceedings.mlsys.org/paper_files/paper/2020/file/a06f20b349c6cf09a6b171c71b88bbfc-Paper.pdf#page=5) also considers completion counts, promotion fractions and prior promotions.

Fix candidate list, results at each budget and total work. Replay only the report order. If promotion still agrees, release candidate generation and time limits and identify reports outstanding at the deadline. To decide whether to change elimination policy, prespecify a sample of eliminated candidates to complete. Record inclusion probabilities at each level and extra costs. Completing only promising reversals can find counterexamples but cannot estimate how frequently the policy misses good configurations. Sampling with known positive inclusion probabilities can estimate the fraction of eliminated candidates meeting a criterion. To estimate the probability of missing the best configuration in a search, sample entire searches and complete all candidates in each at equal final budgets, or use another design identifying that probability.

### 10.3 Did training or scoring cause a device difference?

Let $A,B$ be two environments and $L_{ij}$ the mean loss on common requests after training in $i$ and scoring in $j$. If all four combinations are compatible, compare scoring environments for each fixed fit, then compare fits within each scoring environment. For the total change along one migration path, write

$$
L_{BB}-L_{AA}=(L_{AB}-L_{AA})+(L_{BB}-L_{AB}).
$$

The first term moves the old model to the new scoring environment. The second substitutes the new model there. Reversing the order gives scoring difference $L_{BB}-L_{BA}$. If the two scoring differences disagree, scoring effects depend on the model. For example, let $AA,AB,BA,BB$ give $0.20,0.20,0.18,0.23$. Checking only the old model would show no scoring difference and miss a gap of 0.05 on the new one. Investigate before attributing the entire 0.03 increase to training.

1. **Fix the model.** Align preprocessing, initial scores, rounds used, missing value branches, class columns and postprocessing. Inspect boundary cases and actual affected records, then compare precision, operation order and batch size. [NVIDIA's floating-point guide, chapter 2](https://docs.nvidia.com/cuda/archive/12.8.2/pdf/Floating_Point_on_NVIDIA_GPU.pdf#page=10) uses dot products to illustrate different rounding in serial accumulation, fused multiply-add and grouped reductions of the same mathematical expression. This suggests a mechanism. Locate the first discrepancy and affected actions on the actual target device.
2. **Fix the scoring environment.** Compare device-resolved parameters, bin edges, available splits, support for constraints and stopping rounds. Fix training roles and sample order. Repeat within each environment first, then compare across them using paired splits and multiple seeds. If implementations consume random numbers in different orders, identical seeds cannot guarantee identical samples. Fix sampled records when necessary.
3. **Restore production conditions.** If only $AA$ and $BB$ can run, report whole-procedure differences and narrow the investigation with intermediate inputs both accept. For simultaneous changes to threads, concurrent jobs or time limits, measure fixed-work and fixed-time results separately in §11.

### 10.4 Measured check. Can matching predictions and update counts diverge on the next update?

[Chapter X §8.2](../fitting/update.md#82-identical-prediction-functions-can-take-different-next-steps) shows how update counts affect step size. Here both stay fixed. The check uses scikit-learn 1.7.1's stochastic gradient descent regressor (`SGDRegressor`) with a single constant input of 1, no intercept or penalty, half squared error loss, step size 0.5, zero initialization and iterate averaging. Let $b_t$ be the current iterate, $\bar b_t$ the average used for scoring and $w_t$ the weight on record $t$. Feeding one record at a time gives

$$
b_t=b_{t-1}+0.5w_t(y_t-b_{t-1}),\qquad
\bar b_t=\frac{(t-1)\bar b_{t-1}+b_t}{t}.
$$

Could existing checks detect a mix-up between checkpoints from different histories? Equally weighted response histories $(4,0)$ and $(2,3)$ produce iterates $(2,1)$ and $(1,2)$. Both deliver 1.5 with the same update count. Save and reload each model separately and append response 2 to each original state. Return to each checkpoint and change only this record's weight to 2.

| Earlier responses | Reloaded prediction and `t_` | Internal slope before update | Prediction at new weight 1 | Prediction at new weight 2 |
|---|---|---:|---:|---:|
| $(4,0)$ | $(1.5,3)$ | 1 | 1.5 | $5/3$ |
| $(2,3)$ | $(1.5,3)$ | 2 | $5/3$ | $5/3$ |

With weight 1, each path agrees with its own uninterrupted reference. The difference comes from checkpoint history. The public fitted coefficients match, but the two objects separately maintain [current and averaged coefficients](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_stochastic_gradient.py#L1688-L1698). The [update routine](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_sgd_fast.pyx.tp#L495-L537) changes the current iterate according to record weight before updating the average. [Prediction](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/linear_model/_stochastic_gradient.py#L1733-L1748) uses the latter. The private attribute `_standard_coef` serves to locate differences in this version. Only trusted objects created in the exercise were reloaded.

**Even agreement after one more update can reflect a test record that masks the discrepancy.** With weight 2, $0.5w_t=1$ and the new slope equals the response, erasing the previous slope from the recurrence. Alongside the actual first eligible update, test a separate controlled update from the original checkpoint that preserves the old state's influence. If updated raw scores agree but probabilities diverge, apply both mappings to identical scores. If this reproduces the discrepancy, repair the model–mapping pairing first.

### 10.5 Can reads and writes resume after rollback?

Check what was saved. [XGBoost 3.2 persistence guidance](https://xgboost.readthedocs.io/en/release_3.2.0/tutorials/saving_model.html) promises backward compatibility for model files but makes no such guarantee for memory snapshots. [Scikit-learn 1.7 persistence guidance](https://scikit-learn.org/1.7/model_persistence.html) also leaves direct loading of estimators across versions unsupported. Successful loading alone cannot justify resuming writes.

**Reads differ after reloading the same file.** Fix model, inputs, eligibility time and reference set. Restore effective settings outside the file individually, including prediction rounds, caller-provided offsets, retrieval breadth, thread count and external vocabulary. Verify the effective value and replay after each change. If neighbor identities recover while distances still differ, trace distance computation and precision. If only reenabling the cache reproduces the issue, repair its dependencies first. Establish whether reads are trustworthy before continuing to serve this state.

**Rehearse withdrawal and duplicate delivery.** Suppose a single-partition checkpoint processed through event 100 still contains a valid old record. Event 104 withdraws it, and the target recovery point is 106. Isolate the old snapshot and enforce current exclusions before any external reads. Reconstruct eligible state across 101–106 under the applicable historical rules and inspect derivatives created before withdrawal. Deleting the index entry at 104 alone cannot remove past training contributions. If reprocessing withdrawn content is prohibited, rebuild from eligible data and a compliant starting point.

| Check | Deliberate test | Condition for proceeding |
|---|---|---|
| Restored reads | Query replicas, caches, incremental layers and fallbacks that previously contained the record. Then inspect pending writes. | Allow each read path only after the record is unavailable, required effects have been removed and all necessary paths pass request replay. |
| Training contribution | Compare statistics, encodings, fitted parameters, residuals and calibrators against the prescribed rebuild excluding the record. | Equal predictions on fixed requests cover only those cases. Disable affected state if removal requirements remain unmet. |
| Restored writes | Verify effective changes for 101–106, redeliver 106 with identical identifier and revision, then apply valid event 107. | The second 106 must leave business state unchanged and generate no duplicate external action. Event 107 must match the reference processing 106 once. Otherwise keep writes frozen. |

Suppose the mean uses a running sum and count, $(10,5)$ after event 106, whose value is 2. Accepting it twice produces $(12,6)$ with the same mean of 2. After event 107 with value 8, the correct result is $18/6=3$ versus $20/7$ on the duplicate path. **Checking progress, sum and count catches the error before predictions diverge.**

For multiple partitions, check progress per partition, operator state and required merge order together. Inspect external outputs for duplicates too. [Apache Flink 2.3 fault tolerance guidance](https://nightlies.apache.org/flink/flink-docs-release-2.3/docs/learn-flink/fault_tolerance/) distinguishes repeated processing from a single effect on managed state. End-to-end guarantees also require replayable sources and transactional or idempotent outputs, where repeats have the same effect as one write. Distinguish redelivery from valid correction of an earlier event.

If the project adopts exact deletion under [Ginart et al. (2019, Definition 3.1)](https://proceedings.neurips.cc/paper_files/paper/2019/file/cb79f8fa58b91d3af6c9c991f63962d3-Paper.pdf#page=3), the output distribution after deletion in randomized learning must match retraining without that record. One paired test, a few requests or a deduplication list cannot establish that property. Clarify the required level of assurance. While updates remain paused, continue only services whose reads pass and whose requirements permit a frozen version.
