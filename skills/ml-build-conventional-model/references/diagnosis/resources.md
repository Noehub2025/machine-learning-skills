# Resolve a bottleneck and decide when to stop

Chapter XII · [§1–2](triage.md) · [§3–4](discrepancy.md) · [§5–6](fit.md) · [§7–8](pipeline.md) · [§9–10](change.md) · **§11–12**

Trace time and memory to a stage on the actual workload. Use §12 for the first intervention, recovery evidence and the next decision.

[11. Locate computational bottlenecks in training and prediction](#11-locate-computational-bottlenecks-in-training-and-prediction) · [12. Choose the first intervention, verify recovery and decide when to stop](#12-choose-the-first-intervention-verify-recovery-and-decide-when-to-stop)

Reported checks used scikit-learn 1.7.1 and XGBoost 3.2.0.

## 11. Locate computational bottlenecks in training and prediction

### 11.1 Which wait must shrink?

“The model is too slow” can mean a long fit, too few completed trials in a search, a first request missing its deadline or repeated retries at peak load. Identify **the time span, request type, percentile and amount of useful completed work** subject to the budget. An offline backfill can wait for a full batch. A live release decision may have no such option.

| Symptom | Measure together | First substitution |
|---|---|---|
| Only the first request is slow. | Process startup, model loading, index mapping, initial cache fill and first response | Fix files and requests. Compare cold start, explicit warm-up and steady operation. |
| The median holds but tail latency rises. | Arrivals, service start, paths, timeouts, retries, queue depth and downstream dependencies | Fix arrivals. In isolated replay remove a remote dependency, retry or wait for batching separately. |
| Fitting speeds up but the full search slows. | Completions per budget level, scheduler waits, worker startup, copying, training and evaluation time | First fix candidates and completed work, then restore the actual deadline. |
| Larger batches abruptly exhaust memory. | Resident models, each worker, distance matrices, sort indices, conversion copies and concurrent peaks | Fix total inputs. Reduce batch size, concurrency and intermediate arrays separately. Locate the peak. |
| New retrieval slows live service. | Encoding, filtering, candidate count, reranking, local fitting, fallback and cache misses | Fix the visible set and returned neighbors. Time retrieval alone, then restore actual filtering and fallback. |
| Less computation accompanies more expired requests. | All completed, timed-out, canceled, retried and degraded requests | Recompute from independent arrivals. Counting successes alone can omit the slowest requests. |

Link stages by request identifier. Add serial durations for the same request. For parallel branches, follow the dependency chain that actually holds up completion and count overlapping time once. Stage-level 99th percentiles can belong to different requests, so their sum cannot recover the service's 99th percentile in general. Identify the slowest end-to-end requests first and locate their waits. [Dean and Barroso (2013)](https://research.google/pubs/the-tail-at-scale/) discuss amplification of tail latency in large services.

**Bound the potential gain.** With serial duration $T$, fraction $f$ eligible for speedup by factor $s$, and unchanged other stages and queues, end-to-end speedup is $1/(1-f+f/s)$. Suppose feature retrieval and encoding consume 85 milliseconds of 100, and prediction only 5. Even a tenfold predictor speedup leaves 95.5 milliseconds. For a 70-millisecond target, check precomputation, redundant encoding and reuse of compatible vectors first. If a neural encoder dominates, investigate that component while checking cache keys, input cutoff and output identities. This uses the fixed-work argument of [Amdahl (1967)](https://doi.org/10.1145/1465482.1465560). Near saturation, small reductions in service time can sharply reduce queues. Measure again in that regime.

### 11.2 Measured check. Optimize distance calculation, neighbor selection or batching first?

Fix 1,024 reference vectors and 4,096 queries with 12 double-precision coordinates. Find the five exact nearest neighbors. A reference label indicates whether its first coordinate is positive. Normalize reciprocal Euclidean distances and predict 1 only when positive class probability strictly exceeds 0.5. All query-to-reference distances in these random data are positive. Define zero-distance handling first if real inputs can match exactly. Exclude approximate indexing, filtering, caching and fallback here to isolate computation.

Compare single queries against batches of 16, each with full sorting and partial selection. See [SciPy 1.15.2 `cdist`](https://docs.scipy.org/doc/scipy-1.15.2/reference/generated/scipy.spatial.distance.cdist.html) for distance calculation. The reference sorts stably by distance, resolving ties by reference row number. Partial selection retains six, checks ties among the first five and between fifth and sixth, and restores full sorting on tied rows. [NumPy 2.3 `argpartition`](https://numpy.org/doc/2.3/reference/generated/numpy.argpartition.html) leaves within-partition order and tied identities unspecified. Sorting after taking only five can already have lost a required record. Include a tie across the cutoff in the check.

Time each stage and the full operation after warm-up. Alternate the order of configurations. Verify neighbor identifiers, probabilities and final decisions. In the reported in-memory check, full sorting took about four fifths of single-query time. Partial selection reduced that cost. Batching then improved processing throughput. Repeat the comparison if lower precision or duplicate inputs increase the frequency of ties.

**Include waiting time separately.** Assume arrivals every 0.20 milliseconds and one worker filling consecutive batches without a wait limit. For the final arrival $A_j$ in batch $j$ and measured processing time $S_j$, completion time is $F_j=\max(F_{j-1},A_j)+S_j$. Each request's latency is $F_j$ minus its own arrival time. Take the 95th percentile of 4,096 simulated latencies per round, then the median over 12 rounds. At batch size 16 the first request waits 3 milliseconds for the last to arrive. This batching rule already makes a 95th percentile below 1 millisecond infeasible for the specified arrivals. Try a smaller batch or maximum wait and recheck with actual arrivals.

This calculation uses simulated arrivals. A load generator waiting for each response before its next request automatically reduces arrivals when service slows, potentially masking queues. See [Schroeder, Wierman and Harchol-Balter (2006)](https://www.usenix.org/legacy/event/nsdi06/tech/full_papers/schroeder/schroeder_html/) for an empirical comparison of open and closed workloads. [Clipper (Crankshaw et al., 2017)](https://www.usenix.org/conference/nsdi17/technical-sessions/presentation/crankshaw) studies combining batching, caching and model selection for online prediction. Restore filtering, reranking, real concurrency, bursts, timeouts and cache invalidations before measuring from arrival to final response. Following [MLPerf Inference scenarios](https://arxiv.org/abs/1911.02549v2), report offline throughput and deadline-constrained serving separately.

### 11.3 Measured check. Fit eight models concurrently or parallelize trees in one forest at a time?

Compare concurrent single-worker fits with sequential fits that distribute the trees across the same worker budget. Keep the data, candidates, stopping conditions and output checks fixed. Include prediction and collection if they consume the same budget. Use a fresh process for each peak-memory measurement. Measure [elapsed time and processor time](https://docs.python.org/3.12/library/time.html) separately. Repeat both orders after warm-up.

The check compared eight concurrent fits using one worker each with eight sequential fits using eight workers each. Even the two runs with reversed order disagreed on which was faster. The host reported 24 processors without an eight-processor quota. Randomly interleave the alternatives under the actual quota. Record background load, completion times and agreement of predictions. Check the units of the memory counter. The [Darwin process peak](https://github.com/apple/darwin-xnu/blob/main/bsd/man/man2/getrusage.2#L705-L707) in this comparison used bytes and included warm-up. Measure concurrent memory use including shared pages. Individual process peaks can occur at different times.

The [scikit-learn forest implementation](https://github.com/scikit-learn/scikit-learn/blob/1.7.1/sklearn/ensemble/_forest.py#L476-L497) prefers threads. A limit on a detected Open Multi-Processing (OpenMP) pool does not measure parallelism across all workers.

**Do eight fits with eight jobs each necessarily use 64 computing threads?** Multiplying settings cannot establish that. Identify available processors and actual quotas. Record the joblib backend, OpenMP and Basic Linear Algebra Subprograms (BLAS) limits in workers, actual threads and runnable tasks, scheduling delays, processor time, copies, peak memory and retries. The [scikit-learn 1.7 parallelism guide](https://scikit-learn.org/1.7/computing/parallelism.html) describes how process backends may limit inner threads automatically and how explicit environment variables and threading backends affect this behavior. With eight logical processors, start with both arrangements under the same quota, then increase and decrease outer and inner parallelism separately. Attribute the problem primarily to contention only after verifying that relaxing limits increases actual competition and restoring limits shortens completion time for identical work.

### 11.4 Is optimization worth the investment?

1. **Size the working set.** A double-precision distance matrix for $B$ queries and $N$ reference vectors needs at least $8BN$ bytes. Keeping same-shaped 64-bit indices requires another $8BN$. For $B=512,N=10^6$, the two total about 7.63 gibibytes (GiB). Even when retaining a few results, `argpartition` can first allocate full-sized indices. Check whether views keep large arrays alive, type conversions copy and processes share memory. Under pressure, try blockwise top $k$ selection and merge. Apply identical filtering and a common total order in every block.
2. **Measure the full workload.** Complete all fits with fixed candidates, data and seeds. Compare outputs, elapsed time, throughput, queues and peaks. If added resources help only a small parallel portion, inspect serial preparation, transfer and evaluation. In retrieval, establish equivalent results first, then introduce approximation through precision, filters or candidate budgets. Recheck predictions, actions and fallback under §8.
3. **Restore the deadline.** Run time-limited selection respecting report visibility and arrival order. If candidates or the selected model change, separately report speedup for the same work and quality under equal time. Count unfinished, late and canceled trials. A changed final model needs renewed delivery checks.
4. **Set a stopping point.** For tail latency, verify the fraction of requests meeting quality requirements without timeout or loss. For scheduled refits, measure from complete data arrival to readiness of a recoverable version. Once within budget, keep the easier implementation to reproduce unless savings cover the new maintenance risk.

## 12. Choose the first intervention, verify recovery and decide when to stop

### 12.1 What should change first?

Contain harm that continued operation would compound. Freeze erroneous writes that could enter the next fit and preserve received but unapplied events. Route a failing path to a verified fallback with spare capacity. A simple rollback fails if the old version would read withdrawn records or cannot serve current requests. Without an eligible alternative, restrict intake as operating rules permit and separately count unserved requests.

Once risk is contained, prefer the smallest reversible change with clear scope that can affect the current decision. State the expected improvement alongside **what should remain unchanged**.

| Verified discrepancy | First intervention and expected result | Cost and evidence against the judgment |
|---|---|---|
| The second factory's whole partition is missing. | Restore the partition and recompute overall loss for the same cohort. Historical actions stay fixed. | Wait for labels and rebuild downstream reports. If the full denominator still shows a large gap, decompose mix and within-group loss. |
| Recoding removed information needed for prediction. | Restore the eligible original field, freeze the fit and inspect errors on recoded requests first. | Reads and maintenance cost more. If actual model inputs recover while group error persists, inspect other inputs and the target. |
| The target is correct but the current structure prevents a verified interaction. | Add a permitted interaction or relax a restriction chosen for convenience. Check permitted paths and downstream operations in [Chapter III §§8.2–8.3](../inputs/constraints.md#82-apply-restrictions-on-raw-fields-to-tree-paths). Verify mandatory guarantees under [§10.2](../inputs/boundaries.md#102-distinguish-mathematical-guarantees-implementation-checks-and-empirical-tests). | Estimation variability and computation can rise. Revert if only training improves. If the interaction is prohibited, consider only compliant alternatives. |
| A new group accounts for more requests while losses for existing groups remain stable. | Separate the change in group shares from loss within each group (§§3.1–3.2). Check comparable cases, inputs and the path each request actually took. Repair routing, the predictor or fallback only where that check identifies a failure. | Without comparable historical cases, report the gap in coverage. Check waits and missing results. Recompute gain at target shares so a smaller group share cannot masquerade as a repair. |
| Identical scores cross the wrong boundary only after mapping. | Restore the matching mapping and reallocate the entire cohort's slots. | Other requests may be displaced. If only average probability recovers, verify the list and costs. |
| Timeouts appear only after changing batch size. | Limit maximum wait or split workloads while preserving candidates and predictions. | Throughput may fall. If queuing begins before batching, inspect upstream arrivals and capacity first. |

**When costs share a unit, calculate the switching threshold.** Let $\Delta=E[C_{\text{new}}-C_{\text{old}}]$ be the operating outcome cost difference per request. Here negative values favor replacement, the reverse of the improvement convention in [Chapter I §7.4](../selection/comparison.md#74-decide-from-practical-differences-and-uncertainty). Add incremental running expense $r$ per request, fixed migration and maintenance expense $F$ and expected requests $N$ over the useful life. Avoid double counting. A minimum net saving of $b$ per request requires

$$
\Delta+r+F/N\le -b.
$$

Prespecify acceptance using a one-sided upper confidence bound $U$ for $\Delta$. Assume the sampling design supports estimating cost, expenses are known and service coverage, required outputs, capacity and recovery have passed separate checks. With $F=1\,200$ yuan, $N=600\,000$, $r=0.001$ yuan and $b=0.002$ yuan, require $U\le-0.005$ yuan. A point estimate of $-0.007$ and upper bound $-0.003$ support lower outcome cost but fall short of switching. A separate planned assessment giving an upper bound of $-0.006$ meets the requirement. With only 200,000 requests over the useful life, the threshold becomes $U\le-0.009$, so the same result again falls short.

If the agreed goal permits a loss increase of less than $\varepsilon$ in return for lower cost, require the upper bound on new minus old prediction loss to be below $\varepsilon$. Use the equivalence or noninferiority criterion agreed in [Chapter I §7.4](../selection/comparison.md#74-decide-from-practical-differences-and-uncertainty). Average savings cannot offset violations of mandatory rules.

### 12.2 How should recovery be verified?

**Replay known failures and look for new ones introduced by the repair.** Fix a set of past failures, nearby boundary cases, normal controls and inputs requiring fallback. Reproduce the original defect, verify that the repair eliminates the discrepancy and explain every other change individually. For updates, test interruption, restoration and a subsequent write. Keep this as a regression suite. Selection for known faults makes its pass rate unsuitable for estimating overall risk. The 28 tests and monitoring checks in [Breck et al. (2017)](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/) can help identify gaps, particularly in data dependencies, infrastructure and operational changes.

**Check current traffic before assigning limited real actions to the candidate.** Isolate side effects, copy requests and inspect outputs, proposed actions, coverage and resource use. When actions affect outcomes, assess comparability under §9.5 and arrange a concurrent randomized comparison if needed. In a shared review queue, one group's slot use changes another's outcomes. Assign separate noncompeting queues or randomize entire shifts while handling cross-shift backlogs. Preserve that assignment unit in both comparisons and uncertainty estimates. See [Microsoft's guidance on choosing a randomization unit](https://www.microsoft.com/en-us/research/articles/patterns-of-trustworthy-experimentation-pre-experiment-stage/).

[Google's site reliability engineering guidance on canary releases](https://sre.google/workbook/canarying-releases/) emphasizes concurrent candidate and control comparisons and signals attributable to the change. If limited traffic includes only routine day-shift cases and no new factories on night shifts, clear only the verified scope. Before expanding, check actual requests handled per group, traffic proportions, timeouts, failures, fallbacks and backlog. Recompute quality by intake cohort after comparable follow-up. Service availability, permission to resume writes and quality acceptance may become clear at three different times.

**What warrants immediately notifying the on-call team before labels are final?** Agree on actionable failures in advance. Record statistical movements, breaches of service requirements and available responses separately. The levels below draw on [Google's monitoring and alerting principles](https://sre.google/sre-book/monitoring-distributed-systems/). Set triggers according to tolerable losses and response capacity for this service.

| Level | Trigger | Immediate action and clearance |
|---|---|---|
| 1. Operations violate requirements or response capacity is nearly exhausted. | Invalid required fields, reads of withdrawn records, invalid probability rows, or missing results, fallback, timeouts or backlog exceeding planned capacity. Include score anomalies confirmed by fixed-request replay as execution errors. | Block invalid results individually and notify the on-call team. Pause expansion or writes within the affected scope. Verify fallback capacity before switching. Replay failed requests and normal controls. Confirm backlog reduction and subsequent writes before restoring each path. |
| 2. Distribution change requires investigation. | Abrupt changes in input or raw score quantiles, missingness or fallback rates departing from comparable periods, or rising population stability index (PSI) or two-sample Kolmogorov–Smirnov (KS) statistic, with no identified execution error or service breach. | Break down by entry point, version, path and time. Compare both inputs for the same requests and sample cases for review. Avoid automatic rollback or refitting on this signal alone. Escalate confirmed violations. Assess quality when labels are final. |

**The same fallback rate can warrant different responses.** Suppose each fallback generates one manual task, capacity is 120 per ten minutes, and there is no other work or initial backlog. At 2% fallback, 4,000 requests per ten minutes produce 80 tasks. Investigate the increase if the baseline is 0.5%. At 8,000 requests the same rate generates 160 tasks, leaving at least 40 queued even at full capacity. Three such periods leave at least 120. This capacity evidence requires no labels. Routing more requests to that queue would worsen the problem. Even at lower average load, inspect bursts and the age of the oldest waiting task.

PSI compares proportions in fixed bins across periods. For positive reference shares $p_j$ and current shares $q_j$, use $\sum_j(q_j-p_j)\log(q_j/p_j)$. Retain a missing-value bin and raw counts. For empty bins, first check for new values or collection failures. Then merge or smooth as prespecified and document the choice. Different bins can change the result. See [Taplin and Hunt (2019)](https://doi.org/10.3390/risks7020053). The two-sample KS statistic is the largest absolute difference between empirical distribution functions. The [standard SciPy 1.15.2 test](https://docs.scipy.org/doc/scipy-1.15.2/reference/generated/scipy.stats.ks_2samp.html) assumes independent samples and continuous distributions. Its significance claims do not transfer directly to paired inputs, repeated entities or many ties. Large samples can detect tiny differences. Section 3.4 shows that unchanged inputs can also accompany reversed risk.

At the alert, freeze the intake list, scores and actions. Mark the intervention boundary. Complete scoring at comparable follow-up under §2.3 and separate mix from within-group loss in §3.1. If the intervention changes which labels become observable, identify incomparable portions under §9.5. **An operational alert can close while quality remains open pending labels.**

### 12.3 What evidence warrants stopping under continuous monitoring?

A single request reading a withdrawn record may justify immediately stopping the corresponding reads under the response plan. Use the monitoring units, review schedule and error limits agreed with `ml-design-validation`. For a sample-based cost reduction claim, repeating an ordinary fixed-sample test daily and declaring success at first significance changes the false-positive probability.

One conservative approach prespecifies inspection times and allocates $\alpha_j=\alpha/[j(j+1)]$ to look $j$. If each test controls its assigned error probability at its scheduled time under the null, the union bound gives

$$
P(\text{at least one false positive})\le\sum_{j=1}^{\infty}\alpha_j
=\alpha\sum_{j=1}^{\infty}\left(\frac1j-\frac1{j+1}\right)=\alpha.
$$

Looks can share observations. The calculation excludes ad hoc selection of the worst subgroup, changed windows and selective reporting among candidates. If these choices can trigger the same conclusion, include them in overall error control or confirm independently. For decisions at arbitrary times, use confidence sequences as in [Howard et al. (2021)](https://doi.org/10.1214/20-AOS1991) when their assumptions hold. With expensive labels, [Zhang et al. (2026)](https://proceedings.mlr.press/v306/zhang26g.html) combine auxiliary predictions and a small number of true labels to lower-bound operational risk and detect harmful changes. A lower bound still below the alert threshold cannot establish that the upper bound is low enough for recovery.

### 12.4 What record should a diagnosis leave?

Return to the opening example. Suppose a report reconstructing referrals from paths causes the anomaly. The measured values in §4.3 illustrate how to close the incident. The delivery list here is an assumption for the example.

| Record | Entry for this example |
|---|---|
| Observation and evidence | Same tree, same five dense inputs. Suppose the unique delivery list contains only row 4. The path report implies rows 4 and 5. |
| Earliest location explaining the difference | Row 5 has a missing input. Its actual leaf is 1 with positive class probability 0.2. The path marks leaf 2, implying $1/3$. |
| Explanations ruled out | Preserving double precision alone adds row 3. Switching to strict inequality alone adds rows 2 and 3. Neither explains adding only row 5. |
| First intervention | Disable faulty path-based reconstruction and rebuild the report from actual tasks. Preserve the original report and identify evaluation, training and review procedures using the inferred results. |
| Verification | Reports match unique tasks by key. The original five probabilities and actual actions remain unchanged. Corrected paths end at the actual leaves. Check both missing directions and numerical boundaries separately. |
| Reopen if | An actual delivery for row 5 emerges or another system acted on the erroneous path. Trace the actual scorer, policy, writes and affected labels. |

If the second factory's labels are also missing, create a separate open issue. Attach the intake list, fitting and scoring versions, cutoff, paths, scores, actions, observed labels and revision numbers. With the values in §2.2, overall loss may still range from 0.05 to 0.55. The data owner verifies partitions and revisions. The evaluation owner recomputes with the original denominator once the second factory's labels are final. Repairing the report cannot by itself establish improved prediction quality.

**When should tuning stop?** Once the evidence points outside the predictor, take the affected requests and the first discrepancy to the relevant decision. Use existing project findings where they settle it.

- Use `ml-audit-data` for disputed source facts, missing partitions or label revisions. Use `ml-prepare-data` when eligible facts were lost during feature construction.
- Use `ml-design-validation` when the comparison cannot support the conclusion. If the current objective targets the wrong quantity for an agreed action, return to [Chapter II §1](../targets/estimand.md#1-specify-the-quantity-to-estimate).
- For a fixed encoder, first verify [extraction and version compatibility](../inputs/encoding.md#54-check-embeddings-of-equal-dimension-for-each-downstream-use). If the project must decide whether to learn a different representation, compare complete procedures with `ml-design-approach`. For a decision to adapt the encoder or train it jointly, give `ml-build-deep-learning` the representation differences on identical inputs and the downstream losses.
- Use `ml-design-approach` if a repair requires a new information source, a different candidate generator, a change in training strategy across stages or a new division of work among predictors. Identify the limitation that local changes cannot resolve. Confirm any change in required service with the project owner.

Record the next evidence that could change the decision and resume at the affected step when it arrives. For the five opening requests, that evidence is a delivery list reconciled by request identifier. Fitting another tree cannot establish whether row 5 actually went to review.
