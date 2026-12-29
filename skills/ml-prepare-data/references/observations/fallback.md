# Choose a fallback and measure actual coverage

Chapter III · [§§1–2](quality.md) · §3 · [§4](missingness.md) · [§§5–6](measurements.md) · [§7](bounds.md) · [§8](imputation.md) · [Sources](imputation.md#references)

## 3. Verify prediction coverage and decide when to fall back

### 3.1 Distinguish coverage, computational dependencies, and changes in predictions

For each feature family $G$, specify the applicable set of required outputs $K$, the full specification, permitted reduced specifications, and minimum requirements before inspecting retrieval results. Use the three availability states in [Chapter I, §1.3](../design/evidence.md#13-measure-availability-across-the-full-population). Full availability supports the intended use. Reduced availability supports an explicitly defined degraded mode. An unavailable family cannot supply the feature even in that mode. A reliable lower bound alone meets the full specification when the required feature is a lower bound. If the specification calls for an exact value, check separately whether a bound meets an approved reduced specification. Degraded operation requires a prediction method that recognizes and uses that state.

Use the following questions in order to decide where to invest effort.

| Question | Check | Decision affected |
|---|---|---|
| Which cases lack what? | Check retrieval, applicability, and minimum requirements for each output. Summarize by source, period, and subgroup | Collect more data, repair the source, or accept limited coverage |
| Which step depends on the source? | Remove the source step by step during identity checks, retrieval, imputation, method selection, and model computation | Change the dependency or add an independent way to predict |
| Could the gap change predictions? | Keep other facts compatible and compare scores, ranks, and actions across plausible values or alternative methods | Determine the need for a finer representation, additional measurement, or review |

A blank column entry may be irrelevant to a particular prediction. Conversely, a source absent from the final input vector may determine the reference group, eligibility for cache reuse, or choice of model. Checking only the final inputs misses these dependencies.

### 3.2 Choose a path that can operate independently when data are insufficient

First ask whether the available evidence directly supports the feature. Confirmed events alone may establish that a count exceeds a threshold. If information is still insufficient, choose among degraded operation, further retrieval, estimation, fallback, and suspension of automatic prediction.

| Path | Conditions for use | Failures to check separately |
|---|---|---|
| Same model with partial inputs | Minimum requirements still hold, the model receives the relevant states, and similar gaps have been validated | Individual missing fields and a whole-source outage may have different effects |
| Earlier reliable version | Same entity, compatible version, no revocation, and within the permitted age | A fresh cache entry contains stale source data, or the source used to verify identity is also down |
| Backup model with fewer inputs | Independent of the failed source, same target, units, and prediction period, and applicable to the cases it receives | Grouping keys, preprocessing, model selection, or calibration still depend indirectly on the failed source |
| Further investigation, referral, or withholding automatic prediction | The task permits the action and it can be taken in time | Waiting exceeds the deadline, human capacity is inadequate, or no one receives exceptional requests |

A **fallback** disables the original feature family and uses other inputs or another method to supply the prediction. If the primary method continues with less evidence under a predefined specification, classify availability as full or reduced according to the criteria for that family. Decide how cache reuse will count before measuring coverage. A successful backup prediction does not restore availability of the original family.

For backup model training, compare all examples with stable inputs against only examples that actually require fallback. The first set usually provides more data. The second more closely represents the cases the backup will handle. Compare both models on the same cases that genuinely require fallback. Check separately for simultaneous failure of primary and backup paths. Consider specialized models for frequent patterns with adequate sample sizes (Mercaldo & Blume, 2020, and Ma et al., 2022).

**Verify whether outputs from different paths can be used together.** The full primary path, degraded path, and backup model may differ both in what they know and in whom they serve. Replay the actual routing rule, assess each path on the cases it receives, then assess the combined delivery.

| Downstream use | Check for each path | Response to inadequate performance |
|---|---|---|
| Shared risk threshold | Fix the event definition and prediction period. Compare mean predicted probabilities with observed frequencies in identical probability bins. Inspect sample sizes, errors, and costs on both sides of the decision threshold | Recalibrate on development data and verify independently. If only an action decision matters, set and validate separate score thresholds by path. Avoid interpreting uncalibrated scores as comparable probabilities |
| Mixed ranking within one request | Fix the candidate roster and tie rule. Rank together using actual routing. Check misorderings between paths, replacements at the selection boundary, and quality near the top | If scores are incomparable, consider one validated scoring method available to every candidate. Separate thresholds cannot establish order across paths |
| Prediction interval or one-sided upper bound | At the same nominal level, compare empirical coverage, interval width, and misses on each side. For upper bounds, also check the frequency and magnitude of exceedances | If coverage is inadequate, reestimate the interval or bound for the cases received and verify it again. If it still falls short, restrict use of the path for tasks requiring that guarantee |

Less information can produce a narrower distribution of predicted probabilities. Narrowing alone does not imply miscalibration. Assess calibration by comparing similar probabilities with observed event frequencies among the corresponding cases (Van Calster et al., 2016). Good overall calibration can conceal bias on individual paths. A shared risk threshold may remain appropriate if probabilities are comparable and decision costs and constraints are the same.

After degradation, the mean signed error may remain near zero while dispersion increases. Examine both coverage and width by path and important subgroup. Avoid retaining intervals that are too narrow or improving coverage solely by widening them (Gneiting & Raftery, 2007). For a predicted $\tau$-quantile, calculate the proportions of outcomes strictly below and at or below the forecast separately. Allowing for sampling error, the first should be at most $\tau$ and the second at least $\tau$. Ties can make the two proportions differ.

Pass along the actual path, the meaning of the output, and available uncertainty information. If outcomes can be verified for only some cases, report label confirmation rates and reasons for nonconfirmation by path. When outcomes are observed only for selected candidates, unselected candidates cannot simply count as negatives in ranking checks.

### 3.3 Measure actual coverage under time and capacity constraints

**Distinguish the input cutoff from the time to stop waiting.** The cutoff determines which data are permitted. The routing deadline must also allow time for downstream computation and delivery. Measure time from the same request origin. Let $D$ be the total time limit, $B$ the time to reserve after selecting a particular path, and $L$ an additional margin. If $t$ has elapsed by the time the path is chosen, the budget requires

$$
t+B+L\le D.
$$

The elapsed time $t$ includes preparation and waiting since the request arrived. For parallel retrieval, use actual completion order and avoid double-counting overlapping durations. To keep multiple options open at a given instant, check the remaining budget for each. Specify priorities and tie rules, including what timestamps count for arrival, completion of verification, and actual availability. Test the budget using end-to-end measurements at the intended concurrency. Summing high percentiles of individual stage durations generally does not yield the same percentile of total latency.

**Simulate an outage lasting through cache expiration.** Measure age from the underlying observation or original snapshot. Copying it again cannot renew it. Check behavior at the expiration boundary, on component replacement, after restart, and upon revocation. Simulate individual timeouts, whole-source outages, shared dependency failures, and simultaneous cache expirations. Compare backup demand, timely completions, backlog, and permitted referral capacity. When arrivals persistently exceed processing capacity during a fault, short replays cannot establish sustainable coverage (Ulrich, “Addressing Cascading Failures”).

**Report four measures separately.** Fix the roster and state the numerator, denominator, reporting period, and data extraction cutoff for each measure. Mark a zero denominator as inapplicable. List cases of uncertain denominator eligibility separately and explain their effect on conclusions.

| Measure | Denominator | Numerator and counting rule |
|---|---|---|
| Feature family availability $C_G$ | All required outputs $K$ to which the family applies | Count outputs meeting the minimum at the input cutoff under [Chapter I, §1.3](../design/evidence.md#13-measure-availability-across-the-full-population). Report full and reduced availability separately. Fallback adds nothing to the count |
| On-time automatic prediction rate | All prediction requests requiring a response | Requests for which the system supplied the required predictions on time. Include qualifying automatic fallback and exclude referrals |
| Request completion rate | All prediction requests requiring a response | Requests satisfying the agreed delivery conditions on time. Count referrals only if authorized in advance and handed over on time. Report their number separately |
| Label confirmation rate | All required outputs to which the prediction target applies | Outputs with the required label by the extraction cutoff. Retain fallback and referred cases. Separate outcomes yet to mature, losses to follow-up, and unresolved attribution |

For a request with multiple required outputs, record each path separately and apply delivery criteria to the entire request. Distinguish partial from complete fallback. Count each request at most once per request-level measure. Paths may cover overlapping cases, so the sum of their potential counts cannot stand in for actual deliveries. Measure label confirmation as of the label extraction cutoff. Outcomes obtained after prediction delivery may count.

### 3.4 Record the evidence used at the time and outcomes obtained later

Where retention is permitted, store source versions, reading and verification times, observation states, rules applied, actual inputs, chosen path, and reasons by result key. When routing affects decisions, retain the version of the calibration or interval estimator, scores, thresholds, and final actions. For mixed rankings, also keep the candidate roster and actual ordering. Defaults may equal real readings, so separately record whether a substitute was used. Where retention of raw content is restricted, keep necessary evidence of versions and states within the permitted scope.

**Separate evidence of the path taken from evidence of eligibility.** If original records were overwritten or deleted, a blank today cannot establish that the input was unavailable, that fallback occurred or that the value was zero. A log can identify the selected path without establishing which other paths were available. Use [Chapter II, §7.7](../examples/coverage.md#77-determine-which-outputs-to-deliver-for-each-use) to bound availability when some states remain unknown. For the limits of replay from incomplete records, see [Chapter XI, §1.4](../computation/inputs.md#14-specify-the-precision-and-limits-of-historical-replay).

**Distinguish changes in the method from changes in the cases served.** Fallback may alter dispatch, inspection, or priority and thereby affect subsequent outcomes (Perdomo et al., 2020). If labels cease to arrive after referral, the set with observable outcomes also changes. Retain actual actions, label confirmation status, and confirmation times for evaluation. Check every branch when predicting outcomes under the current mixture of procedures. For evaluation of a different intervention, first state which cases are comparable and what additional assumptions are needed. Removing fallback records cannot recover the outcomes those requests would have had on the original path.

### 3.5 Test shared rules with paired boundary cases

For each rule set, keep pairs of inputs that should change a decision and pairs designed to yield equivalent results. Write the expectations first, then check them along the actual processing path. Even if the model may merge two states, retain the original distinction in verification records.

| Paired conditions | Expected result |
|---|---|
| No events under full coverage versus no events received after an outage | Count zero in the first case and retain the coverage gap in the second |
| Confirmed inapplicability versus a required measurement that failed | Only the latter has an underlying quantity that should have been measured and could be estimated |
| Identical readings, one measured and one substituted at the source | Statistics on measured values include only qualifying observations. The substitution remains traceable |
| Reports of $x<3$ and $x\le3$ | The first rules out reaching 3. The second bound alone leaves the decision open |
| Unchanged pre-cutoff data with and without a later quality finding | Historical inputs and routing remain unchanged. Retrospective review may change |
| One missing position versus a whole-source outage | Check the minimum conditions separately. Recovery from total loss cannot rely on that same failed source |
| Cache age exactly at expiration versus just beyond it | Apply the designated endpoint convention and specify the path after expiration |
| Same candidates, some moved from the primary to the backup path | Check changes in individual scores, order, and selection. Use [§3.2](#32-choose-a-path-that-can-operate-independently-when-data-are-insufficient) to assess mixed ranking quality. Order need not stay fixed |

### 3.6 Decide which rules are ready for an initial design

Use a group's rules for initial prediction when its inputs can be reconstructed from the source, critical distinctions survive transformation, actual missingness patterns have applicable paths, and every required output is accounted for. Shared rules can coexist with parameters and exceptions recorded at their own scopes.

Pause the affected work when unresolved issues could change a required judgment. If zeros or blanks are ambiguous, trace collection under [§4](missingness.md#4-distinguish-missing-values-inapplicability-and-unresolved-states). For unclear constraints on reports or readings, consult [§§5–6](measurements.md#5-interpret-measurements-limits-and-intervals). When a result varies with unknown components, derive the supported range under [§7](bounds.md#7-determine-what-follows-from-partial-information). If more estimation is genuinely needed, compare methods under [§8](imputation.md#8-decide-whether-and-how-to-impute).

The first design can deliver only verified inputs and state its limitations. If disabling a group still meets the task requirements, retaining that simpler design is a complete conclusion. If any request requiring automatic prediction lacks a reliable path, investigate the sources further, redesign the method, or ask the task owner to redefine the service scope. Shrinking the reporting denominator cannot solve the problem.
