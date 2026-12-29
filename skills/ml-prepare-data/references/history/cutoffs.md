# Reconstruct what was known at each cutoff

Chapter VI · §§1–2 · [§§3–4](windows.md) · [§5](time-scales.md) · [§6](gaps.md) · [§7](reuse.md) · [Sources](reuse.md#references)

**Establish which part of the history is available for each prediction before deciding how much to compress it.** Two questions help assess a representation. Which underlying processes could leave identical records? Which distinctions visible in those records would disappear after windowing, aggregation, or truncation? The first question sets the limits of the evidence. The second guides the choice of representation.

Two entities last observed in the same state may have spent different amounts of time in it. Two histories with the same sequence of states may have transitions seconds apart in one and months apart in the other. If the target depends on the time spent in a state, even the full sequence of state names is insufficient. When the existing inputs already preserve the necessary distinctions, a sound design may retain the current values, shorten the history, or leave out a new source.

Each occasion that calls for a prediction is a **prediction request**. The smallest unit requiring a separate result is a **required output**, identified by result key $k$. For each output, the **input cutoff** $c_k$ limits the information available and the **target window** $W_k$ specifies the period to predict. Write $W_k^{\mathrm{hist}}$ for the **history window** used to construct inputs. A request can cover several target periods. A new prediction for the same period after new information arrives receives a new result key.

| Decision | Evidence to check | Expected result |
|---|---|---|
| [§1](#1-determine-what-the-recording-process-establishes) What do the records establish? | Collection, triggers, persistence, resets, and how the underlying process works | Interpretation of each group of sources and historical distinctions needed for prediction |
| [§2](#2-reconstruct-the-information-available-at-each-input-cutoff) Which versions are available for this prediction? | Input cutoff, availability time, revisions, attribution, and target period | Reconstructible history, known future inputs, and unresolved questions |
| [§3](windows.md#3-define-sequence-boundaries-windows-and-comparable-positions) Which records form a sequence? | Entity and episode, process order, window endpoints, clocks, and cycles | Members, positions, valid intervals, and initial inputs |
| [§4](windows.md#4-choose-summaries-sequences-or-both) Should the model receive summaries, sequences, or both? | Output scale, counterexamples, model capabilities, and truncation losses | A representation that preserves relevant order, intervals, durations, and changes |
| [§5](time-scales.md#5-choose-time-scales-weights-and-the-order-of-operations) How should window width, weights, and preprocessing be set? | Rate of change, measurement noise, sampling rules, and temporal dependence | Time scales, denominators, initialization, and order of operations |
| [§6](gaps.md#6-establish-what-incomplete-histories-can-support) What can an incomplete history establish? | Scope of applicability, evidence of coverage, bounds, and outcome maturity | Exact quantities, partial evidence, estimates, and conditions for fallback |
| [§7](reuse.md#7-verify-that-historical-features-can-be-reused-reconstructed-and-delivered) Which results can be reused and how should the design be verified? | Versions, updates, boundaries, error budgets, and serving capacity | An initial design that can be recomputed independently and the acceptance record in [§7.5](reuse.md#75-record-and-verify-the-initial-historical-features) |

**Four essential checks for the first iteration**

1. Work through the prediction roster by result key. Reconstruct the information available at the time. Resolve versions and eligibility before windowing, imputation, smoothing, or aggregation. Keep outputs with no history on the roster.
2. For each group, specify what the records establish, where the history begins, what resets it, which clock applies, and whether each endpoint is included. Specify how to handle simultaneous records and the event that triggered the prediction.
3. Construct at least one pair of histories that the representation could easily conflate. Identify results that should agree and those that must differ. For each decision, specify when missing evidence leaves only bounds, requires other inputs, or precludes a prediction.
4. Append late arrivals while holding an earlier request fixed. Then advance the cutoff and check a new request. The first test detects changes to earlier inputs. The second verifies that additions, departures, corrections, and retractions all take effect.

If the model is undecided, start with §§[1](#1-determine-what-the-recording-process-establishes), [2](#2-reconstruct-the-information-available-at-each-input-cutoff), [3](windows.md#3-define-sequence-boundaries-windows-and-comparable-positions) and record a small batch of source records, members, and expected values using [§7.5](reuse.md#75-record-and-verify-the-initial-historical-features). Apply [§6](gaps.md#6-establish-what-incomplete-histories-can-support) as well for incomplete histories, resets, or unconfirmed outcomes. Low-risk trials can share a record. Before adopting a design that depends on long-lived state, approximate statistics, or strict deadlines, complete the relevant error and serving checks.

## 1. Determine what the recording process establishes

### 1.1 Identify the time or period a record represents

Start from the evidence for prediction identified in [Chapter I, §§1–2](../design/evidence.md#1-examine-the-data-available-for-each-prediction-request). Retrieve several contiguous stretches of source records by entity. Include stable periods, bursts of reporting, long gaps, shift changes, and restarts. Check what triggers a record, which instant or interval it represents, and which changes leave no new row. Randomly sampling individual rows can create artificial gaps and change which records appear adjacent.

**Check whether the system writes records when the entity remains unchanged.** A complete event log adds no rows when nothing happens. A change log adds none while a state persists. Scheduled measurements should continue. The same hour without a new row can therefore indicate zero events, persistence of a state, or an interruption in observation.

| What a record represents | Quantities to consider first | Further evidence needed |
|---|---|---|
| One event or operation | Count, order of participation, intervals, and most recent activity | Event identity, rules for duplicates and retractions, channel coverage, and whether multiple events can coincide |
| One state change | Current state, number of entries, dwell time, and cumulative duration | Completeness of change reports, state at the left boundary, validity, expiry, and resets |
| One measurement at an instant | Level at that instant, measurement age, and difference from a comparable measurement | Measurement schedule, time precision, and whether the state between measurements can be inferred |
| Total, mean, or rate over an interval | Activity, intensity, or exposure in that interval | Start and end, denominator, units, overlap, whether the interval can be subdivided, and when the quantity becomes final |
| Cumulative reading since an origin | Net increment between two points within one uninterrupted accumulation period | Origin, resets, counter wraparound, meter replacement, and whether downward corrections are allowed |
| Plan, shift schedule, booking, or forecast | Future arrangements and expectations known by the cutoff | Effective period, issue batch, version received, and whether actual values later overwrite it |
| Confirmation, heartbeat, or reconciliation result | Evidence of source availability, completeness, or persistence | Which channel, interval, and type of fact the evidence covers and when it became available |

An inspection that detects an abnormality establishes its presence at that instant. If the preceding inspection was normal, the first change may have occurred at any point between them, with further changes possible. Equating time since first detection with the duration of the current abnormal episode requires separate evidence of continuity. Likewise, receipt of a record at a given time cannot establish that the event occurred then.

### 1.2 Identify distinctions that matter to the underlying process

Start close to the target and work backward. Check whether the current state and known conditions explain the main variation. Then ask whether earlier history still matters among entities in the same current state. Distinguish memory in the process itself, the value of history for estimating a noisy current state, and signals introduced by collection practices or interventions.

| Mechanism | Histories to distinguish | Initial candidates | Counterexample to seek |
|---|---|---|---|
| Current state dominates | Identical readings taken recently or long ago | Last reliable value, measurement age, and current conditions | Earlier paths still affect outcomes at the same state and measurement age. |
| Effects fade | Equal totals distributed differently over recent and distant periods | Totals by period, recent deviation, or a decayed quantity | Recovery rates vary across operating conditions. |
| Exposure or wear accumulates | Equal latest levels after different amounts of service | Valid exposure since installation and number of operating cycles | Replacement, partial repair, or missing early history breaks the interpretation. |
| Risk depends on time in a state | Recent entry and prolonged occupancy of the same state | Current dwell time and preceding state | Reporting lags entry and only a range of entry times is known. |
| Recurrence and order matter | Equal counts with different orders, spacings, or runs | Transitions, runs, key positions, and ordered inputs | Out-of-order arrivals, concurrent events, or row-based truncation create spurious transitions. |
| Schedules or stages recur | The same clock time at different points in a working day or process | Comparable cycle position, stage, and relative progress | Shift changes, holidays, extended stages, or clock changes break alignment. |

If earlier paths no longer change the conditional distribution of the target given the true current state and external conditions, that state summarizes the relevant history. Recorded states may be coarse categories, noisy measurements, or stale snapshots. Even when this condition holds, history may still improve estimates of an imperfectly observed current state.

### 1.3 Distinguish current state, continuous dwell time, and cumulative duration

The current state describes where the process is now. Continuous dwell time begins at the latest entry into that state. Cumulative duration adds the time spent in the state across visits within a specified range. A process that can leave and return usually requires separate calculations for all three.

Under the same operating conditions, let $D$ denote the total duration of one visit to a state and $S(u)=P(D>u)$ its survival function. Suppose the entry time is known and the visit has lasted $a$ so far. Conditioning only on the visit having continued past $a$, with $S(a)>0$, the probability of remaining in that state throughout the next $h>0$ units of time is

$$
P(D>a+h\mid D>a)=\frac{S(a+h)}{S(a)}.
$$

For exponentially distributed dwell times this ratio is independent of $a$. If interruptions are especially likely soon after entry or departure becomes more likely with time, entities in the same state may warrant different predictions. This motivates retaining current dwell time (Titman & Sharples, 2010). A target defined by occupancy at the end of the period also requires accounting for paths that leave and return.

Distinguish three cases when checking the start time. A known entry time with continuous coverage gives an exact age. If the state was already present when the window opened and continuity is established only within the window, the observed duration gives a lower bound. Two spot checks with the same value and no evidence of persistence between them cannot establish even that lower bound.

### 1.4 Group sources that share time rules

Group sources by entity, recording method, operational clock, episode boundaries, and availability rules. Then determine which quantities in a group can share an index or evidence of coverage. For each group, record the expected and connected entity counts, length of traceable history, age of the latest measurement, arrival delays, and major gaps. Break these down by source, operating condition, and time to check for concentration during high load, failures, or unusual operations.

Several sensors on one controller may share sampling times. Channels that fail independently still need separate checks. An update to a wide table may affect only a few columns. Using the row update time as every column's measurement time makes long-unmeasured values appear fresh.

Start with a few justified ranges per group. Use one to describe the current state and another to cover effects that may persist. Retain the origin of accumulation or a comparable cycle when needed. If time precision establishes only the order of operations, construct order and transition features. If the records cannot establish duration, deliver the identifiable part and state what evidence is missing. Each column needs only the windows that serve its purpose.

## 2. Reconstruct the information available at each input cutoff

### 2.1 Identify the decision to reconstruct

Start with the prediction roster and input mapping in [Chapter II, §2](../examples/requests.md#2-map-prediction-requests-to-examples-and-required-outputs). For each output, list the entity, forecast issue or triggering event, input cutoff, target period, and access permissions. Advance preparation may place the cutoff before issue time. If sources freeze at different times, record the actual cutoff for each. Using the final issue time for all sources could admit information that arrived too late.

| Time reference | What it determines | What it cannot determine on its own |
|---|---|---|
| Occurrence or measurement time | Position of an event or reading in the process | When the predictor could use the record |
| Validity period | When a state, configuration, or schedule applies | Which version was known then |
| Submission, publication, and retraction times | How the source changed its recorded content | When downstream users received each change |
| Availability time at the predictor | When the actual retrieval path could return this version | Eligibility for the entity, window, and use in question |
| Outcome confirmation time | When a historical case met the evidence requirements for its outcome | Eligibility of that outcome for the current fit |
| Input cutoff and target period | Which information the decision may use and the period it concerns | Completeness of each source or eligibility of each record |

The same source records can support different computations. At 10:00, a review of 09:00 to 10:00 may use a 09:30 measurement if it has arrived and the task permits it. Reconstructing the inputs delivered at 09:00 excludes that measurement even if the reconstruction runs after 10:00. When a sequence has multiple outputs issued in real time, determine the information cutoff at each output position.

**Test the boundary by changing future data.** Fix the request, information available at the time, access permissions, mapping version, fitted state, and random choices. Earlier inputs should remain unchanged when only values, revisions, assignments, quality information, or coverage evidence available after the cutoff change. Other possible sources of error include a roster completed later, a finalized calendar, an episode end inferred from future records, and a cause of missingness established afterward.

### 2.2 Reconstruct versions before selecting the history

Keep the stable logical record identifier separate from the entity identifier, occurrence time, and arrival batch. A correction may change the entity, time, and value. A retraction may carry only the original identifier. Selecting by current entity or event time first can exclude the evidence that invalidates an earlier record.

For logical identifier $i$, let $V_i(c)$ contain the versions or changes available under the rules at cutoff $c$. Suppose each version replaces the whole record, the revision order $r(v)$ is authoritative and unique, retractions appear in the same sequence, and versions have no independent expiry conditions. For a nonempty set, select

$$
v_i(c)=\underset{v\in V_i(c)}{\arg\max}\ r(v).
$$

The selected version may itself be a retraction. For partial updates, reconstruct individual fields as shown below. If several writers lack a common revision order, determine who controls each field and how conflicts are resolved before using any sequence number.

Under the rule that a version is eligible when its availability time $a(v)\le c$, a correction available exactly at the cutoff can change the attribution of an earlier event. The window definition separately decides whether events occurring exactly at the cutoff count.

| Source rules | Reconstruction | Error to check |
|---|---|---|
| Full replacement, retraction, and reinstatement | Resolve the effective result in visible revision order, then check whether it is retracted. | Dropping retractions before selecting the highest revision revives an old record. |
| Field-level updates | Start from an eligible snapshot and apply changes in order. Distinguish unchanged, explicitly cleared, and invalidated fields. | A missing stretch of updates leaves a stale value in place, or every field receives the latest row update time. |
| Both validity periods and system revisions | Reconstruct the schedule of validity intervals known by the cutoff, then locate the time in question. | A current configuration appears in earlier history, or a retroactive revision appears before it became available. |
| Corrections and independent reversals | Replace the original fact for a correction. Count an independent reversal as a separate activity in the opposite direction when the process defines it that way. | Changing the original value and posting a reversal for the same change deducts it twice. |
| Mutable identity, attribution, or time | Resolve changes by stable identifier. Determine the new and old assignments and the windows affected by each. | The new entity gains a contribution that was never removed from the old entity. |
| Unusable new content, ties, or divergent versions | Apply documented conflict, expiry, and fallback rules. Preserve unresolved status when evidence falls short. | Arrival order, alphabetical order, or the last usable version is treated as authoritative without support. |

A version identifier establishes identity. Its magnitude implies revision order only when the source explicitly defines that order. If in-place overwrites, deleted history, or missing access records prevent reconstruction, mark the **replay unverifiable**. Only complete version coverage for that time permits the conclusion that an absent identifier was invisible then.

To reduce reads, preselect records using conditions invariant to revision. If the partitions used for preselection can change, retrieve all changes capable of moving records in or out or invalidating them. Test with a correction across windows, a retraction without the original time, and a reassignment across entities. Compare reconstructed members and versions before comparing totals.

### 2.3 Verify availability, completeness, and outcome confirmation separately

Availability of one record establishes access to that record alone. A claim that the entire window is complete requires evidence of temporal coverage, source scope, and submission progress. A recorded outcome may still fall short of the confirmation standard. Retain the time and scope of each kind of evidence for its intended use.

- **Availability to the predictor.** Check the actual retrieval point. Collection, message submission, aggregation, cache refresh, and external availability may occur in different batches. If availability time is known only within an interval, account for whether equality at the cutoff is permitted. Classify the version as definitely available, unavailable so far, or unresolved.
- **Source completeness.** Verify the list of channels, interruptions, and the guarantees for late reports, retractions, and corrections. A watermark in stream processing describes progress in event time. Records can still arrive behind a watermark estimated from the delay distribution. Even with strict upstream guarantees, check when downstream results became available (Akidau et al., 2021).
- **Outcome confirmation.** Determine whether the observation period supplies enough evidence under the task rules, then check when that evidence became available. An irrevocable event may establish an outcome early. Inferring no occurrence throughout a period from the absence of records usually requires the period to end and all expected channels to be complete.

If a safety margin excludes records too close to the cutoff to allow for delays, state which sources, revisions, and periods it protects. Waiting for a historical delay quantile provides only empirical control of risk. If late records remain possible, retain progress and incompleteness indicators. The last successful update alone cannot establish completeness.

### 2.4 Align known future inputs with the target period

Distinguish historical measurements, future arrangements known at the cutoff, estimates of future conditions, and eventual observations. Plans, calendars, and forecasts already received can describe periods after the cutoff (Lim et al., 2021). Their eligibility for a particular output depends on the version known then and the entity, variable, location, and period they describe.

Reconstruct the available content of each issue, match it to the target, then apply the task's version rule. Selecting only the latest issue can give the wrong target. Taking the final version for the correct target can introduce a later revision. Record the forecast reference time at which the forecast starts, issue time, availability time at the predictor, and forecast target time separately. To compute historical forecast errors, verify that both forecasts and observations meet the current requirements (Hieta & Partio, 2025).

| Task | Possible rule | Additional risk to check |
|---|---|---|
| Latest expectation for one target | Select the latest eligible version for each target. | Define priorities among products for the same target and how to handle missing versions. |
| A future trajectory or a sequence of target periods | Use one issue covering the full trajectory or retain the source and revision indicators for each period. | Differences between adjacent values from different issues mix temporal change with forecast revisions. |
| Whether a plan will be fulfilled | Retain the planned amount and plan version known by the cutoff. | Backfilling the plan from final execution records erases genuine deviations. |
| Different time resolutions | Use a daily plan as context for an hourly prediction or allocate it under an approved rule. | A daily total repeated across hours cannot be summed over hours. Equal allocation requires its own assumption. |

At 10:20, an already delivered forecast for 12:00 can be used. If the 10:00 observation becomes available only at 10:25, even the actual 10:00 forecast error cannot yet be computed. Where permitted, substitute an earlier eligible error and keep the actual time gap. Distinguish estimated errors from confirmed ones. See [Chapter V, §8.3](../interactions/reference.md#83-distinguish-a-current-forecast-a-confirmed-error-and-a-correction-to-predict) for reconstructing references and deviations.

### 2.5 Use a common forecast origin and check lags by target

On a regular grid, let $t$ be the last position at which the current prediction may use historical observations. The target is $t+h$, where $h>0$. An observation lagged $\ell$ steps relative to that target must satisfy

$$
t+h-\ell\le t\quad\Longleftrightarrow\quad\ell\ge h.
$$

The grid and operational rules fix $t$ independently of the latest message received. Even at an eligible position, the data may be missing, late, or unconfirmed. If substituting an earlier eligible value, retain its true position and mark the substitution. Lags relative to the cutoff count backward from the same history endpoint. For irregular records, working days, and process stages, first map positions using the actual calendar or order. Position differences alone do not measure elapsed time.

**Include the time needed to observe outcomes in the minimum lag.** Suppose outcomes are indexed by the starting position $j=t+h-\ell$ of each cohort. Observing the entire cohort requires a fixed $M\ge 0$ steps, and cohorts completing observation exactly at $t$ are eligible. The position requirement becomes

$$
j+M\le t\quad\Longleftrightarrow\quad\ell\ge h+M.
$$

The latest eligible starting position is $t-M$. If the index already gives the end of observation, check that position directly without subtracting $M$ again. A strict cutoff requires $j+M<t$. If observation periods differ by entity, check the actual endpoint for each.

Once positions qualify, verify that outcomes have been recorded, confirmed, and made available by the input cutoff. For a rate across cohorts, check every cohort in the denominator, especially the last. Early confirmation for some individuals does not make the whole cohort mature. To preserve recent changes, consider a separate early event rate at the same follow-up duration as in [§6.4](gaps.md#64-distinguish-occurrence-confirmation-and-the-population-underlying-historical-rates).

Suppose a Sunday forecast covers foot traffic for all seven days of the coming week. The seven outputs share one cutoff. Each uses the operating schedule for its target day and comparable historical days. For next Friday, the preceding Thursday has yet to occur. A seven-day lag relative to next Friday gives the Friday just past. Check whether the facility was open and the observations have arrived. A revised Friday forecast issued after closing on Thursday needs a new result key, leaving Sunday's inputs intact.

| Forecasting method | How later targets obtain earlier information | Initial boundary check |
|---|---|---|
| Direct prediction by horizon | Share history up to the cutoff and add information for each target. | Changing future observations must leave the inputs at every horizon unchanged. |
| Recursive prediction from one origin | Feed each prediction into the next step and update dependent differences, windows, and state. | Check at each step whether the value is predicted or observed. Assess error propagation over multiple steps. |
| Reissue after new information arrives | Reconstruct the records available at the new cutoff and select for the new target range. | Replay both issues for the same target independently. |

Training a recursive predictor with actual previous values can produce inputs that differ substantially from those obtained by repeatedly feeding back predictions at deployment (Ben Taieb & Hyndman, 2014). For thresholds, extremes, first occurrences, or runs, computing a feature from mean forecasts generally fails to recover its conditional expectation. When future path uncertainty matters, compute the feature separately on joint trajectories that preserve dependence across periods, then summarize the results of interest.
