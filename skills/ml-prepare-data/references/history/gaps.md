# Interpret incomplete histories and delayed outcomes

Chapter VI · [§§1–2](cutoffs.md) · [§§3–4](windows.md) · [§5](time-scales.md) · §6 · [§7](reuse.md) · [Sources](reuse.md#references)

## 6. Establish what incomplete histories can support

### 6.1 Define coverage for the quantity of interest

An entity being online, a channel reporting, all events having arrived, a state remaining continuously valid, and historical outcomes being confirmed are five distinct conditions. A heartbeat can establish that a system responded during a period while leaving open whether any alarms were missed. Two cumulative readings may establish the increment over an interval without revealing when individual increments occurred.

For history window $W_k^{\mathrm{hist}}$, let $A$ contain the times when the entity is in service and the calculation applies. Let $C$ contain the times for which evidence available by this cutoff establishes the facts required by the calculation. For coverage measured by duration, write

$$
D_{\mathrm{eligible}}=\operatorname{len}(W_k^{\mathrm{hist}}\cap A),\qquad
D_{\mathrm{known}}=\operatorname{len}(W_k^{\mathrm{hist}}\cap A\cap C).
$$

For known, positive eligible duration, $D_{\mathrm{known}}/D_{\mathrm{eligible}}$ measures how much of the time requiring coverage is known. For a positive window length, $D_{\mathrm{known}}/\operatorname{len}(W_k^{\mathrm{hist}})$ measures the share of the entire window that supplies the required facts. A newly commissioned entity may have complete coverage since startup and still lack a full shift of history. Zero eligible duration leaves the first ratio undefined. When eligibility itself is uncertain, the observed range cannot establish the full range.

Take the union of coverage intervals within a channel first to avoid double counting time. If several channels must jointly support a calculation, then intersect their valid times and check tolerance, synchronization, and pairing conditions. Two channels each covering 90% of the same eligible window can overlap for 80% to 90%. Whether all required synchronized results are available still depends on their actual positions.

| Quantity to deliver | Unit of coverage | Conditions more important than the overall fraction |
|---|---|---|
| Event count, including zero | Expected channels, periods, and entities | Completeness of reports and possibility of retractions, transfers into the window, or reassignment |
| Final state and age of the latest event | Continuous interval from the latest trustworthy evidence to the cutoff | Ability to rule out omissions near the end and continued validity of the latest record |
| Coverage of scheduled measurements | Scheduled positions and eligible actual measurements | Key grid points, actual measurement age, longest gap, and joint channel availability |
| Cumulative duration and time mean | Confirmed valid duration | State carried into the window, resets, validity periods, and long gaps |
| Runs and transitions | Episode boundaries, eligible adjacent pairs, and continuous ranges | Whether a gap could connect two runs or conceal a departure and return |
| Historical outcome rate | Eligible cases, comparable follow-up, and outcome confirmation | Selective early confirmation and consistency of cohorts in the numerator and denominator |

Missing 10% of the time at the end can have different consequences from the same loss spread over short gaps. Retain at least eligible and known amounts, the trailing gap, and the status of key stages. Add the longest gap, proportion unpaired, or evidence of changes before and after disconnection as needed. Inferred positions add no actual measurement coverage.

### 6.2 Use all compatible histories to distinguish exact values, bounds, and unresolved cases

Fix the known records, collection rules, confirmed revisions, and domain constraints. If every compatible complete history gives the same result, deliver that exact value. Otherwise report defensible bounds and check whether they already settle the required decision. If no history is compatible, investigate conflicting evidence first. Represent bounds, inferences, and missing values as in Chapter III, §§[4](../observations/missingness.md#4-distinguish-missing-values-inapplicability-and-unresolved-states), [5](../observations/measurements.md#5-interpret-measurements-limits-and-intervals), [6](../observations/measurements.md#6-assess-whether-readings-are-reliable-enough-for-their-intended-use), [7](../observations/bounds.md#7-determine-what-follows-from-partial-information).

**Existence and counts.** Suppose the final count $N$ has reliable bounds $n_{\min}\le N\le n_{\max}$. To decide whether at least $r$ events occurred, answer yes if $n_{\min}\ge r$ and no if $n_{\max}<r$. Otherwise these bounds leave the decision unresolved. Tighten them with joint constraints if needed. Confirmed eligible occurrences may suffice even without a finite upper bound. Use the observed count directly as a lower bound only if those events cannot be retracted, moved out of the window, or reassigned.

After maintenance ends at 12:00, suppose the question is whether an alarm occurs in $(12{:}00,14{:}00]$. A confirmed alarm at 13:00 permits an early yes. No alarm so far cannot establish a no. An alarm at exactly 14:00 belongs to the window. If first available at 15:00, it cannot enter the inputs delivered at 14:00. The observation period, input cutoff, and confirmation time impose separate conditions.

**Cumulative and continuous duration.** Let $D_1$ be confirmed abnormal duration in the eligible period and $U$ unknown duration. Cumulative abnormal duration lies in $[D_1,D_1+U]$. To obtain conservative bounds on the longest continuous abnormal run, retain interval positions and treat all uncertain intervals first as normal and then as abnormal. Break runs at known resets, changes of entity, and any boundary across which continuity is prohibited in both calculations. Joint constraints such as minimum dwell time may tighten the bounds. Cumulative duration alone generally cannot recover continuity without gap positions.

**Time mean.** Suppose eligible duration is known to be $D>0$, the integral over known time is $I$, and unknown duration is $U$. If true levels during unknown times lie in $[l,u]$ and $I$ can be treated as exact, the mean over the full period satisfies

$$
\frac{I+lU}{D}\le \bar x_{\mathrm{all}}\le\frac{I+uU}{D}.
$$

The mean over known time is a separate quantity, $I/(D-U)$, defined for $D>U$. If the known portion also has measurement error, replace $I$ with the corresponding lower and upper bounds on its integral. Observed extremes alone cannot supply bounds for an entire unknown interval.

**Peaks.** The largest confirmed reading bounds the maximum of the complete set of readings from below, provided the definition stays fixed and the confirmed readings remain in the final set. A measurement that may err upward cannot directly bound the true process peak from below. If the true value at each eligible point is at least $x_i-e_i$, a lower bound is $\max_i(x_i-e_i)$. Ruling out an intervening peak requires continuous coverage or further restrictions such as a bound on the rate of change.

**Time since the latest event.** Let $t_*$ be the time of the latest verified event observed so far that cannot be removed or retracted. The quantity of interest is the age of the latest actual event before the cutoff.

| Established facts | Defensible conclusion |
|---|---|
| $t_*$ is known and subsequent events of that type are complete up to the specified boundary. | Age is exactly $c-t_*$. Earlier gaps do not affect it. |
| $t_*$ is known but later reports may be missing. | Time since the latest observed event is $c-t_*$. The age of the actual latest event is at most this value. |
| No event occurred in the most recent window of length $L$. Earlier history is unknown. | If an event ever occurred, its age is at least $L$. Preserve the possibility that none ever occurred. |
| Coverage extends back to a verified actual start and there have been no events. | No event has ever occurred. Age is undefined. |
| No event has been observed and recent coverage is insufficient. | Neither absence throughout the history nor an exact age equal to the window width can be established. |

The table uses a conservative lower bound. If the window is explicitly $[c-L,c)$ and the cutoff itself is excluded, any earlier event must precede $c-L$, giving an age strictly greater than $L$. Preserve this strict endpoint when deciding whether age is at most $L$.

### 6.3 Distinguish the entity's origin, the start of the archive, and computational warm-up

Records may begin at installation, account opening, or job initiation, or the source may join partway through. Check the entity's actual start, the earliest time covered by the retained archive, the extraction start, and the first prediction cutoff. If the visible histories of all entities grow from the same date, investigate extraction and retention policies before concluding that the entities only then became active.

**Fixed lookback.** Suppose predictions are issued at midnight on 365 consecutive days, each using the preceding 90 complete calendar days. Number the first prediction day 0 and the last 364. The union of all input windows is $[-90,364)$, covering 454 calendar days. Preparing the entire last prediction day as well brings the span to 455 days. Warm-up data establish the first inputs without automatically adding training examples. Calendar days cannot generally be converted to a fixed number of elapsed hours.

**Information carried into a window.** Persistence, differences of cumulative readings, continuous dwell time, and filter state may depend on earlier records. Starting retrieval at the left boundary of the longest window can still miss the state then in effect. Look first for a verifiable earlier record or snapshot. Check entity, episode identifier, time, version, and initialization rule. If uncertainty remains, distinguish the visible quantity within the window from the unknown part preceding it.

**Decay without a fixed endpoint.** Suppose no event occurred in the last $L$ time units and only the unit contribution of the latest event matters. For half-life $\tau$, conservative bounds on that contribution are $[0,2^{-L/\tau}]$, taking the contribution as zero if the event never occurred. These bounds cannot limit the accumulated effect of arbitrarily many earlier events.

For an accumulated quantity with pure exponential decay, suppose the absolute value of the earlier state at the start of warm-up is at most $B$. With the same clock and identical subsequent contributions, starting at zero introduces an absolute error at most $B\,2^{-L/\tau}$. For error tolerance $0<\epsilon<B$, it suffices to choose

$$
L\ge \tau\log_2(B/\epsilon).
$$

This bounds only the initialization error in the accumulated state. A normalized mean also depends on missing weight and the current denominator. Without a credible $B$, waiting several half-lives alone cannot establish adequate warm-up. Reproduce any limits on retained history at deployment when replaying the training data.

**State expiry during inactivity.** Online state may have been evicted while archived records are still retained. For state with a time to live (TTL), record the clock, which reads or writes restart the timer, whether the state is available exactly at expiry, and whether it can be recovered afterward. Physical cleanup and logical expiry may occur at different times (Hueske & Zagrebin, 2019). When an entity returns, distinguish first appearance, an operational reset, state expiry, and read failure.

If prediction relies exclusively on online state, ensure that a prior contribution remains accessible through its last possible use. Check carryover at the window start, warm-up for recurrences, and permitted late reports and revisions in addition to the longest lookback. If the window includes its start and expiry is immediate, a TTL equal to window width may still lose the first record. If early eviction is allowed, rebuild within the deadline from details or snapshots available at the time, or mark the state expired and use reduced inputs or a fallback under [§6.5](#65-choose-the-representation-reduced-inputs-or-fallback-from-the-remaining-evidence).

Reproduce the actual refresh and expiry rules during replay. If reads renew the timer, access evidence is needed. If missing access records prevent determining whether state had expired, mark the replay unverifiable. The value computed from a complete archive can measure the effect of eviction but cannot directly substitute for the inputs served at the time.

### 6.4 Distinguish occurrence, confirmation, and the population underlying historical rates

Define cohorts and outcome observation periods by the initiating activity, then check which outcomes were confirmed by the cutoff. An event can be confirmed early. Nonoccurrence usually requires the period to end and late reports to be ruled out. For returns within 30 days of sale, a returned item may enter the known outcome set on day 5 while other items in the same cohort remain unresolved. Restricting the denominator to known outcomes changes its composition.

Within one eligible cohort, let $Y=1$ denote eventual occurrence and $R=1$ confirmation by the current cutoff. Let $p$ be the eventual event probability. When both outcomes are possible, write $q_y=P(R=1\mid Y=y)$. For a positive probability of confirmation, the probability of occurrence in the confirmed subset is

$$
P(Y=1\mid R=1)=\frac{p q_1}{p q_1+(1-p)q_0}.
$$

When $q_1>q_0$, the probability among confirmed cases exceeds that in the population. Coding every unconfirmed case as a nonevent gives $p q_1$. The overall confirmation fraction alone generally cannot recover $p$. Estimating eventual outcomes from delayed feedback also requires assumptions about occurrence, observation, and reporting delays (Chapelle, 2014).

| Question | Numerator and denominator | Qualifications |
|---|---|---|
| Final event proportion in mature cohorts | Count final occurrences among all cases in cohorts with complete follow-up and reporting. | Include whole cohorts. Selecting individuals confirmed early changes the population. Earlier policies may not represent recent ones. |
| Early event proportion at equal follow-up | Reconstruct each cohort at the same follow-up duration under the same reporting rules. | The horizon has changed. This is an early outcome only. |
| Event proportion among currently confirmed cases | Confirmed occurrences divided by all confirmed outcomes | The denominator may change selectively. A zero denominator leaves the proportion undefined. |
| Known range for the final proportion in the entire cohort | For $N>0$ cases, $n_+$ confirmed occurrences, and $u$ unresolved cases, the bounds are $[n_+/N,(n_++u)/N]$. | Cohort membership must be fixed, confirmed outcomes stable, and each case counted at most once. |
| Recent operational volume | Count by date of occurrence or date of intake. State the definition used. | Earlier cohorts may contribute. Dividing directly by new cases in the same period may be invalid. |

Check the denominators with 100 sales. Of 75 with complete follow-up, 3 resulted in returns. Another 25 have only 5 days of follow-up, with 5 returns and 20 unresolved cases. Assume immediate reporting and irrevocable confirmations. The mature cohort's final proportion is $3/75=4\%$, the recent cohort's five-day proportion is $5/25=20\%$, and the proportion among confirmed cases is $8/80=10\%$. The final proportion across all sales can only be bounded by $[8\%,28\%]$. Comparing the first five days of both cohorts still requires reconstructing the mature cohort's records as of day 5.

**Check what earlier policies changed.** Past predictions may have triggered blocking, rate limits, or preventive maintenance, changing subsequent opportunities, actual outcomes, or the scope of recording (Perdomo et al., 2020). Reconstruct the policy, actual intervention, start and end times, and effective exposure after intervention using versions available at the time. Distinguish an opportunity with no event, a canceled opportunity, and an unobservable outcome. A low event rate after intervention cannot directly establish the risk without it.

Check exposure, confirmation rates, and historical outcome rates by policy version and actual intervention status before evaluating the representation across policy periods. With data from only the earlier policy, identify entities that lack comparable histories. Adding an intervention indicator alone cannot establish what would have happened without treatment.

Confirmation and availability by the input cutoff satisfy only the timing requirement for a historical outcome. For group mappings, shrinkage parameters, or upstream models fitted from these outcomes, apply [Chapter IX, §3](../fitting/exclusions.md#3-generate-out-of-sample-features-within-the-eligible-training-data) to restrict eligible training rows, related entities, and data used for selection. Historical statistics must exclude any path by which an output's own future outcome could enter its inputs.

### 6.5 Choose the representation, reduced inputs, or fallback from the remaining evidence

For each feature family, specify the full requirements, minimum usable conditions, partial results still available, and handling of failure. A reliable lower bound can fully satisfy a task that requires only that bound. If the task calls for an exact age, a lower bound alone can be used only under a permitted substitution rule. Derive minimum conditions directly from the facts needed for prediction and the error tolerance.

| State | Evidence still usable | Treatment to avoid |
|---|---|---|
| A genuinely new entity has just started. | Known initial state, quantities since startup, and actual duration | Treating a short history as a complete long window or recording zero activity before commissioning |
| An existing entity has just been connected. | Current attributes, confirmed intervals, available history length, and uncertainty before the first record | Treating first visibility as first occurrence or resetting cumulative state without evidence |
| Contact was lost partway through or recent reports are missing. | Reliable earlier value, actual age, known range, and bounds | Using an imputed continuous curve to establish that no threshold crossing or interruption occurred |
| Historical outcomes have yet to mature. | Confirmed and pending counts, quantities at equal follow-up, and bounds | Coding pending cases as negatives or retaining only early confirmed positives |
| A narrow reference group lacks support. | A permitted, comparable broader population, reference level, and effective member count | Rewriting a mid-shift reference with reports received at shift end or treating a computation partition as a peer group |
| Even the minimum conditions fail. | Verified alternative feature families, a backup prediction, referral, or explicit inability to predict automatically | Dropping the required output or counting a successful fallback as availability of the original feature family |

For a peer reference, select members genuinely eligible at prediction time. When membership changes, reconstruct it for the applicable period from versions available at the time. See Chapter VII, §§[2](../relationships/members.md#2-reconstruct-eligible-relationships-and-select-members-neighbors-and-paths), [3](../relationships/aggregation.md#3-interpret-repeated-matches-and-assign-final-weights) for membership, reuse, weights, and self-exclusion.

Retain exact values, bounds and their direction, status, and actual support according to the reason for uncertainty. Models requiring dense inputs can use agreed placeholders if they can identify each position's status. Zero age, no previous occurrence, and unknown age need distinguishable representations. If a threshold change frequently sends one group of entities to a fallback, assess that group's error, comparability, and serving capacity separately.
