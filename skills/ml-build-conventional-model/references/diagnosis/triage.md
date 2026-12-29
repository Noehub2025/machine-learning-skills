# Locate the first useful check

Chapter XII · **§1–2** · [§3–4](discrepancy.md) · [§5–6](fit.md) · [§7–8](pipeline.md) · [§9–10](change.md) · [§11–12](resources.md)

Look up the symptom in §1.3. For a latency problem start at §11.1. Verify the request population and label availability in §2 before interpreting a change in performance.

[1. Choose the next check from the observed discrepancy](#1-choose-the-next-check-from-the-observed-discrepancy) · [2. Verify the evaluation, request denominator and label completeness](#2-verify-the-evaluation-request-denominator-and-label-completeness)

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0.

**A diagnosis should identify the next change worth making and the result that would rule it out.** Sometimes correcting a report suffices. Sometimes writes must stop. Evidence may justify switching models while leaving the source of the gain unresolved. This chapter treats those judgments separately.

## 1. Choose the next check from the observed discrepancy

### 1.1 State the difference to explain

Suppose the on-call team hears that “review volume doubled.” Volume could mean requests that qualify for review, unique requests entering the queue, task deliveries or batches whose review is complete. If the queue deduplicates by task key and processes a task once despite two deliveries, only the delivery count rises. With fixed capacity per shift, demand can rise while completions stay flat. The first check depends on which quantity changed.

| Establish first | A record the team can verify |
|---|---|
| Who needs which result and when? | At the first release decision for each shipment, predict the probability that the batch fails inspection using information received by that time. |
| What changed? | For the same requests, compare each version's referral list and the unique tasks it actually issued. |
| Which outcomes must remain acceptable? | Check the fraction of defective batches released, the fraction of requests without predictions, review wait time and shift capacity against their respective operating requirements. |
| How far does the evidence extend? | Request lists, versions, inputs, probabilities and delivery records are available. Inspection labels become final after seven days. Uninspected batches may never have labels. |
| Which decisions are due? | Decide whether automatic release can continue today, whether to freeze updates and which results in seven days will determine recovery or replacement. |

Keep the original request list. Assign identifiers that distinguish repeat requests for one entity, candidates within a query and the slots shared within a shift. If the incident could cause unacceptable loss, follow the existing response plan to restrict affected paths and preserve the preceding versions and records. Mark when the intervention began changing actions. Following [Google's site reliability engineering guidance on incident response](https://sre.google/sre-book/managing-incidents/), document service restoration and investigation separately so that an emergency switch preserves the evidence needed for diagnosis.

### 1.2 Narrow the search with six questions

| Step | Question | When to pause here |
|---|---|---|
| 1. Verify the observation | How much of the difference survives recalculation from an independent list with the same evaluation unit and follow-up? | A reporting error explains the observation. Correct it and revisit every affected conclusion. |
| 2. Reconstruct execution | Which fitted state, input version, fallback rule, calibrator and action policy actually took effect? | The running configuration is unknown. Retrieve records or limit conclusions to the portion that can be replayed. |
| 3. Locate the discrepancy | In dependency order, where is the first difference **capable of producing this symptom**? | The evidence only locates it between two observed points. Keep that interval and plan a targeted observation. |
| 4. Develop competing explanations | Which requests should change or stay fixed under each explanation? In which direction and by how much? | Discard an explanation if it fails even to identify the affected requests. |
| 5. Choose the smallest informative comparison | What stays fixed? Which operation or compatible set of components changes? Which outcome rules out an explanation? | Only complete replacements are possible. Compare alternatives and leave individual contributions open. |
| 6. Decide how to intervene | What changes first? What gain and cost should follow? How will the team verify recovery and decide when to stop? | Evidence already supports action, or the next step depends on fresh labels, a data source, a workload or an operating agreement. |

When several symptoms appear together, check shared dependencies first. A late partition of labels can depress the positive rate in training, the reported event rate and the event count available for calibration. Repeat all three checks on one frozen snapshot with complete follow-up. Investigate separately only what remains unexplained. [Sculley et al. (2015)](https://research.google/pubs/hidden-technical-debt-in-machine-learning-systems/) examine the costs of maintaining data dependencies, undeclared consumers and feedback in machine learning systems. List each shared state alongside every process that reads it.

### 1.3 Find the first comparison by symptom

For prediction latency, go directly to [§11.1](resources.md#111-which-wait-must-shrink) to separate waiting time from processing. For other symptoms, search the symptom column for the affected quantity. Use the last column to locate the first check. Once a comparison identifies the cause, go to the corresponding design decision and verify the repair in §12.2. Skip causes already ruled out. If request identities, units or eligibility still differ, begin with §2.

Search by the observed change. Rows 1–8 cover performance and selection, 9–14 outputs and constraints, 15–21 training and environment changes, 22–27 trees and neighbors, 28–30 recovery, and 31–35 support and generalization. Inspect adjacent rows only when their explanations would lead to different checks.

| No. | Symptom | First comparison | Section |
|---:|---|---|---|
| 1 | The recent event rate fell. | Match follow-up lengths across cohorts, then follow the same requests until their labels become final. | §§[2.3](#23-distinguish-delays-censoring-and-selective-labels)–[2.4](#24-revisit-conclusions-after-label-revisions) |
| 2 | Fewer requests or labels appear and loss falls. | Reconstruct denominators before and after each join from an independent list. Bound the missing losses. | §§[2.1](#21-start-with-the-requests-that-should-appear)–[2.2](#22-what-can-half-the-outcomes-establish) |
| 3 | Loss is stable within groups but rises overall. | Hold group shares fixed and compare within-group losses. If routing changed, inspect requests that switched paths. | §§[3.1](discrepancy.md#31-decompose-loss-first)–[3.2](discrepancy.md#32-which-averages-can-be-recomputed), [9.2](change.md#92-find-where-bias-concentrates) |
| 4 | Training loss falls or offline performance looks strong, but delivered quality suffers. | Retrieve suspect fields as of prediction time and check shadow inputs. Align targets, units, weights and aggregation order in fitting and delivery. | §§[4.1](discrepancy.md#41-start-with-one-failed-request-and-one-normal-request), [5.1](fit.md#51-what-would-perfect-optimization-of-the-current-objective-deliver)–[5.3](fit.md#53-does-optimization-actually-limit-delivery), [7.1](pipeline.md#71-which-decision-could-the-comparison-change) |
| 5 | Expanding the candidate set raises the attainable ceiling but worsens ranking. | Separate displacement by new candidates from reversals among retained candidates. | §[8.1](pipeline.md#81-why-can-more-candidates-lower-the-top-one-hit-rate) |
| 6 | Order within queries holds but priority across queries deteriorates. | Fix the combination rule. Shift and rescale each group's scores separately. | §[8.2](pipeline.md#82-why-can-unchanged-ranks-lead-to-a-different-combined-selection) |
| 7 | Average quality rises while a required output deteriorates. | Fix the column's examples, units and mask. Vary its contribution weight, shared structure and capacity budget in turn. | §[8.6](pipeline.md#86-why-can-average-loss-fall-while-a-required-output-deteriorates) |
| 8 | Stages perform well separately but poorly together. | Freeze the downstream stage. Supply eligible upstream predictions, fallbacks and, for diagnosis alone, true values in turn. | §[8.7](pipeline.md#87-how-can-held-out-labels-reach-a-later-stage-despite-out-of-fold-predictions-at-every-stage) |
| 9 | Outputs meet constraints but loss or action cost rises. | Fix the unadjusted vector. Replay reconciliation, rounding and fallback step by step and compare feasible alternatives. | §[8.8](pipeline.md#88-how-can-reconciliation-be-wrong-when-outputs-satisfy-the-constraints) |
| 10 | A grouped model converged but cannot supply the required prediction. | Request shared and conditional terms separately. Check group history, variance boundaries, solver and interface. | §[5.5](fit.md#55-why-might-a-completed-fit-fail-to-provide-the-required-prediction) |
| 11 | Predicted labels agree but reported paths differ. | For the same input, retrieve the actual leaf, reported path, probability and executed action. | §§[4.1](discrepancy.md#41-start-with-one-failed-request-and-one-normal-request), [4.3](discrepancy.md#43-measured-check-which-errors-can-five-requests-distinguish) |
| 12 | Raw scores agree with expectations but final values or actions differ. | Fix raw scores and restore transformations, calibration, fallback and action rules in turn. | §§[4.1](discrepancy.md#41-start-with-one-failed-request-and-one-normal-request), [9.1](change.md#91-what-does-worse-probabilities-mean) |
| 13 | The model meets a monotonicity requirement internally but violates it on delivery. | Fix the input pair and check routing, mixture weights and final transformations separately. | §[4.4](discrepancy.md#44-trace-structural-violations-when-the-numbers-look-plausible) |
| 14 | Quality falls after an input revision with no model change. | Replay both mappings on the same historical requests using compatible versions. | §§[4.1](discrepancy.md#41-start-with-one-failed-request-and-one-normal-request), [9.1](change.md#91-what-does-worse-probabilities-mean) |
| 15 | Quality falls after a refit or continued training. | Compare a frozen fit, continued training and a fresh fit at the same cutoff. Then hold new scores fixed and inspect the old mapping. | §§[10.1](change.md#101-which-change-should-be-reversed-after-a-release-reduces-quality), [9.3](change.md#93-measured-check-can-one-calibrator-comparison-determine-future-refit-policy) |
| 16 | Search selects different models with the same seed. | Align the order of incoming reports, find the first different proposal or promotion and rerun fixed candidates. | §[10.2](change.md#102-with-the-same-seed-but-different-selected-models-which-promotion-should-be-checked-first) |
| 17 | Exporting the model or changing the scoring device changes results. | Fix the file, round count and external state. Compare encoding, branches and actions in sequence. | §§[4.1](discrepancy.md#41-start-with-one-failed-request-and-one-normal-request), [10.3](change.md#103-did-training-or-scoring-cause-a-device-difference) |
| 18 | Sample weights unexpectedly change tree structure. | Fix sampling and candidate splits. Recalculate support, regularization and gains, then release other dependencies. | §[5.4](fit.md#54-why-do-changes-in-weights-alter-tree-structure) |
| 19 | Constraints fail after a change to the loss or leaf estimation method. | On a violating pair, check candidate values, inherited bounds, final leaf values and aggregation separately. | §§[4.4](discrepancy.md#44-trace-structural-violations-when-the-numbers-look-plausible), [5.4](fit.md#54-why-do-changes-in-weights-alter-tree-structure) |
| 20 | Quality or constraint compliance changes after training on another device. | Score the same fit across devices first. Then train separately and compare on one scoring device. | §[10.3](change.md#103-did-training-or-scoring-cause-a-device-difference) |
| 21 | More concurrency slows training or exhausts memory. | Hold completed work fixed. Cross the number of outer tasks with the inner thread limit. | §[11.3](resources.md#113-measured-check-fit-eight-models-concurrently-or-parallelize-trees-in-one-forest-at-a-time) |
| 22 | More trees yield no further improvement. | In a forest, compare variability across seeds with errors shared by trees. In boosting, compare training and validation curves at the rounds actually used. | §[6.4](fit.md#64-why-does-adding-trees-stop-reducing-error) |
| 23 | Out-of-bag performance is strong but delivered quality is poor. | Compare exclusion by row and by entity. Inspect requests lacking eligible out-of-bag predictions. | §[6.4](fit.md#64-why-does-adding-trees-stop-reducing-error) |
| 24 | New outcomes arrive but neighbor predictions stay fixed. | Check eligibility, index writes and caching. Bypass the cache for exact searches before and after insertion. | §[8.3](pipeline.md#83-when-a-new-record-has-no-effect-check-eligibility-visibility-and-distance) |
| 25 | Recent neighbors have little influence. | Compare direct selection by final time-adjusted weight with truncation by distance before weighting. | §§[8.3](pipeline.md#83-when-a-new-record-has-no-effect-check-eligibility-visibility-and-distance)–[8.4](pipeline.md#84-how-many-actions-change-because-of-membership-or-weighting) |
| 26 | Neighbor recall is high but predictions are poor. | Account for lost weight. If exact retrieval also performs poorly, check whether distance distinguishes target values. | §§[8.4](pipeline.md#84-how-many-actions-change-because-of-membership-or-weighting)–[8.5](pipeline.md#85-can-a-wider-neighborhood-help-when-exhaustive-retrieval-still-fails) |
| 27 | Neighbor identifiers agree but probabilities differ. | Fix identifiers and responses. Recompute distances, normalization and class weights from original vectors. | §[8.4](pipeline.md#84-how-many-actions-change-because-of-membership-or-weighting) |
| 28 | Reloading the same file changes results. | Restore external state, defaults and query settings one at a time. | §§[4.1](discrepancy.md#41-start-with-one-failed-request-and-one-normal-request), [10.5](change.md#105-can-reads-and-writes-resume-after-rollback) |
| 29 | Predictions agree after recovery but the next update diverges. | Replay the same write from the last matching state. Compare counters, order and internal state. | §[10.4](change.md#104-measured-check-can-matching-predictions-and-update-counts-diverge-on-the-next-update) |
| 30 | Rollback revives withdrawn records or their effects. | Check retrieval visibility, queued writes and learned effects relative to the specified retraining reference separately. | §[10.5](change.md#105-can-reads-and-writes-resume-after-rollback) |
| 31 | Estimates remain unstable despite many neighbors. | Combine weights by source. Remove groups in turn and examine local rank, leverage and tail support. | §[8.5](pipeline.md#85-can-a-wider-neighborhood-help-when-exhaustive-retrieval-still-fails) |
| 32 | Fewer requests get local predictions after an index change. | Align the encoder, visible set and filter order. Find the first stage with insufficient support. | §§[8.3](pipeline.md#83-when-a-new-record-has-no-effect-check-eligibility-visibility-and-distance)–[8.5](pipeline.md#85-can-a-wider-neighborhood-help-when-exhaustive-retrieval-still-fails) |
| 33 | Local correction deteriorates after the base model changes. | Fix the new base model and reference set. Compare old residuals, eligible new residuals and no correction. | §[8.5](pipeline.md#85-can-a-wider-neighborhood-help-when-exhaustive-retrieval-still-fails) |
| 34 | Familiar cases work but new groups or combinations fail. | Separate new combinations of known values, entirely new values and groups with different histories. | §§[3.1](discrepancy.md#31-decompose-loss-first), [5.5](fit.md#55-why-might-a-completed-fit-fail-to-provide-the-required-prediction) |
| 35 | Compliance holds with other inputs fixed but the aggregate trend reverses. | Standardize the distribution of related variables over common support and compare with pairwise results. | §§[3.4](discrepancy.md#34-why-can-the-same-constraint-yield-opposite-trends), [4.4](discrepancy.md#44-trace-structural-violations-when-the-numbers-look-plausible) |

For alerts before labels become final, use §12.2 to decide whether to intervene immediately. For explanations or feature importance, see §6.3. Section 9 covers missed intervals, tail probabilities and review capacity. Section 11 covers queues, throughput and memory. For a full model replacement, design the comparison in §7 and decide on adoption in §12.

### 1.4 Evidence and conditions for reproduction

[Chapter X §1.4](../fitting/selection.md#14-keep-a-traceable-record-of-each-independent-fit) traces the records and updates behind the current fit. [Chapter XI §9.1](../predictions/replay.md#91-replay-the-same-requests-through-each-stage) traces the probabilities and actions that fit produces. Join the two records by request identifier and fit version. Reuse adequate validation findings. For example, if the same model already produced identical scores row by row, move to downstream mappings and actions, retaining the request scope and tolerances of that check.

Prefer primary studies with inspectable assumptions, controls and evaluation units. Interpret unpublished work and studies checked only as preprints within the cited version. Industry reports illustrate how particular systems tested changes. Ranking agreement alone cannot quantify a benefit. When a paper and an interface answer different questions, verify the formula and execution separately. The review does not pool gains across tasks into a universal estimate.

The measured checks below report results obtained with the stated configurations. Arithmetic examples test mechanisms. Proposed production checks require separate evidence from actual requests.

**Reproduction environment.** The chapter reports measurements on macOS 26.5 running on Apple Silicon (arm64), using the central processing unit (CPU). Versions were Python 3.12.9, NumPy 2.3.2, SciPy 1.15.2, scikit-learn 1.7.1, XGBoost 3.2.0, faiss-cpu 1.10.0, joblib 1.5.3 and threadpoolctl 3.6.0. The experiment set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS` to 1. Unspecified parameters use the defaults for those versions. Preserve precision, tie rules, seeds and thread settings. Restore only trusted objects. Timing results apply to the stated machine and programs.

## 2. Verify the evaluation, request denominator and label completeness

### 2.1 Start with the requests that should appear

Did every request in the cohort receive the promised service? Logs limited to successful model responses already exclude some of the requests most likely to have failed. Use intake records, an order ledger or independent assignment records to enumerate the period's evaluation population. If the list and the model logs can lose records at the same point, obtain upstream partition totals, sequence ranges or another independent count.

**Identify one request unambiguously.** Use factory, batch and first intake time as a unique key. A request can produce multiple attempts. Count actions under the prespecified rule. For each label revision, preserve event time, receipt time, revision number and effective time. For each join, retain at least the following counts and corresponding request keys.

| Transition | Reconcile | First check if records disagree |
|---|---|---|
| Expected → actual intake | Partitions, unique keys, missing and unexpected keys | Late partition, revised eligibility or shifted time zone boundary |
| Intake → scoring | Successes, failures, timeouts, omitted calls and retries | Distinguish an absent request from one with no usable output. |
| Scoring → execution | Primary path, fallback, abstention, queue entry, completion and overridden actions | Check probability and policy version compatibility, dropped tasks and duplicate deliveries. |
| Execution → labels | Expected, final, still under follow-up, never observable and inapplicable | Can the action affect label availability? Were backfills and withdrawals counted? |
| Labels → metrics | Joined rows, unique keys, total weight, loss numerator and denominator | Check one-to-many duplication, nulls counted as zeros and weight renormalization. |

Check duplicate keys and both set differences. Resolve one-to-many relationships, then left join from the intake list. Two predictions and three label revisions for one batch produce six rows if joined on batch alone. Even six identical outcomes change its evaluation weight. Total row count reveals only net change. Ten duplicates can conceal ten missing rows.

[Microsoft's experimentation platform](https://www.microsoft.com/en-us/research/articles/data-quality-fundamental-building-blocks-for-trustworthy-a-b-testing-analysis/) checks traffic proportions, data loss and join rates separately. In its [MSN image carousel experiment](https://www.microsoft.com/en-us/research/articles/diagnosing-sample-ratio-mismatch-in-a-b-testing/), expanding from 12 to 16 cards caused some highly active users to be classified as bots and excluded. The system logged interactions correctly, yet the final analysis showed lower engagement. Check **whether the alternatives change eligibility for analysis**. With random assignment, test whether actual group counts deviate from planned proportions. This test requires a prespecified allocation ratio, which natural traffic may lack.

### 2.2 What can half the outcomes establish?

Assume a complete target list, known weights $w_i\ge0$ and total weight $W>0$. Let $O$ contain observed losses and $M$ the rest. If each missing loss lies in $[a_i,b_i]$, the weighted mean loss for this cohort satisfies

$$
\frac{\sum_{i\in O}w_i\ell_i+\sum_{i\in M}w_i a_i}{W}
\ \le L\le\
\frac{\sum_{i\in O}w_i\ell_i+\sum_{i\in M}w_i b_i}{W}.
$$

Assigning all missing losses their respective lower or upper limits gives the endpoints. Shared totals or logical constraints can tighten the bounds by restricting feasible assignments. These bounds describe this cohort given current information. They do not quantify sampling error for the next cohort. See [Manski (2005)](https://doi.org/10.1016/j.ijar.2004.10.006) on partial identification with missing data.

**Arithmetic check. A report appears to improve.** Two equally large factories had mean losses of 0.1 and 0.5 last period, for an overall 0.3. This period the first factory reports 0.1 and the second factory's entire partition is missing. With per-request loss in $[0,1]$, overall loss can only be bounded by $[0.05,0.55]$. Restricting the comparison to the first factory, visible in both periods, gives zero change for that factory alone.

Let $u$ be the second factory's current loss. This period improves on the last exactly when $0.05+0.5u<0.3$, or $u<0.5$. Reliable independent evidence that $u\le0.4$ would establish a lower cohort mean before the partition arrived. Otherwise, quarantine the report and pause any automatic promotion or refit premised on this gain. Suppose the recovered partition, with comparable follow-up and seasonal conditions, gives 0.4. Overall loss is 0.25, a 0.05 improvement entirely from the second factory.

| Missing result | Does $[0,1]$ apply directly? | Further analysis |
|---|---|---|
| Error indicator or single-component binary Brier loss | Yes | For a known probability, substitute both possible outcomes to tighten the bounds when possible. |
| Unclipped log loss | No. Zero probability on the true class gives positive infinity. | For a known delivered vector with positive probability on every possible true class, use each request's smallest and largest possible losses. |
| Request with no output | The prediction loss may be undefined. | Count a failure under the delivery agreement or charge the actual fallback cost. Report prediction quality and service coverage separately. |
| Ranking and shift allocation | Row sums may be meaningless. | Recover the complete candidate set or competing cohort and bound the result over feasible labels and actions. |

Two predictors often share the same true outcome. Suppose the old and new binary probabilities are 0.8 and 0.9. New minus old Brier loss is $-0.03$ for outcome 1 and $+0.17$ for outcome 0. Subtracting separate bounds gives $[-0.63,0.77]$ because it allows different outcomes for the same record. **Bound the paired loss difference directly.** Recheck the shared-outcome assumption if actions can change outcomes.

### 2.3 Distinguish delays, censoring and selective labels

Suppose the target is a return within seven days of order submission. The returns system takes up to two more days to report. By Thursday, a Monday order with no recorded return may still be waiting for a return, may already have an unreported return or may never be returned. Group follow-up by order age and record when the report ran. An absent record implies no event in the window only once the window closes and reporting completeness can be verified.

**Take two snapshots of the same orders.** Among 10,000 orders, suppose 80 returns are visible on day three and 150 are final on day nine. Of the additional returns, 20 had occurred by day three but arrived late. Reporting delay explains 0.2 percentage points of the 0.7-point gap between 0.8% and 1.5%. Later events explain the remaining 0.5 points. Separating these components requires event times. Freeze the predictor and label definition. Truncate the older cohort to day three using records visible then, and wait for final results on the newer cohort. A disappearing gap shows sensitivity to follow-up length. It leaves event timing versus reporting delay unresolved and cannot establish equal final rates. For a persistent gap after complete follow-up, inspect request mix in §3 and policy changes in §9.

[Chapelle (2014, §2.3, Figure 1)](https://doi.org/10.1145/2623330.2623634) examines delays from ad clicks to conversions with a 30-day attribution window and shows periodicity in the delay distribution. Shortening that window changes which events qualify. Faster labels would change the target. For **time until the first return**, an order still unreturned after seven days of complete observation tells us only that the wait exceeds seven days. The seven-day binary outcome is known, while the full waiting time is right-censored. Examine how follow-up ends and which time-to-event model applies.

If only referred batches receive a definitive inspection, complete reports still permit direct verification only for those batches. See [Lakkaraju et al. (2017)](https://doi.org/10.1145/3097983.3098066) on selective labels. Where authorized, begin with spot checks independent of the original policy and log each batch's inclusion probability. Report regions with no chance of inspection separately. If reviewers repair products, fewer subsequent returns cannot establish that the original batch met quality standards. Separate pre-action quality, post-action outcomes and the unobserved outcomes under actions never taken.

### 2.4 Revisit conclusions after label revisions

Preserve two timelines. Replay the decision under the original cutoff and rescore it with today's corrected facts. For the same requests, retain original and revised labels, reasons and loss differences side by side. Trace when each label entered fitting, early stopping, mapping selection, a reference store or evaluation. If only evaluation changed, retain the model, recompute metrics and reconsider selections based on them. For labels used in fitting, trace downstream state in §10. A late report cannot justify feeding future records to the historical predictor to claim it could have done better then.

[Breck et al. (2019)](https://research.google/pubs/data-validation-for-machine-learning/) describe input anomaly checks in Google's TensorFlow Extended (TFX) pipelines. Use such checks for complete partitions, field ranges and differences between training and serving inputs. A well-formed record with plausible values can carry the wrong batch identifier. Verify repairs against an independent list and known outcomes.
