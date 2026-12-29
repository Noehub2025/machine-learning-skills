# Define windows and choose summaries or sequences

Chapter VI · [§§1–2](cutoffs.md) · §§3–4 · [§5](time-scales.md) · [§6](gaps.md) · [§7](reuse.md) · [Sources](reuse.md#references)

## 3. Define sequence boundaries, windows, and comparable positions

### 3.1 Determine which effects persist across episodes

The sequence key identifies records that belong to a single history. It may include equipment, component, job, contract, process stage, configuration version, or a combination of these. At each boundary, ask separately for each quantity which earlier information still matters, which cumulative quantities have lost their common origin, and which clocks continue to run.

| Change | Treatment of history | Consequence of an incorrect rule |
|---|---|---|
| Complete reset | Start a new episode from a specified initial value or a new observation. Exclude differences across episodes. | Wear on an old component carries over to its replacement, or meter replacement creates a spurious negative increment. |
| Partial recovery | Retain the accumulated value before intervention, type of intervention, time since intervention, and new increments. | Resetting to zero assumes full recovery. Continuing unchanged ignores the intervention. |
| Pause | Retain states that remain valid. Pause the operating clock as specified while calendar time advances. | Downtime counts as operating exposure, or aging during downtime is missed. |
| Loss of observation | Record the unknown interval separately. Resume where evidence supports it. | The interruption creates an artificial end and restart or an unsupported claim of continuity. |
| Change of identifier alone | Use the mapping visible at the time to determine whether the entity persists. | Later renumbering creates an artificial cold start or brings in history unavailable at the time. |
| Change in operating or measurement rules | Check whether conversion and comparison are possible. Start a separate phase if needed. | A change in statistical definition appears to be a change in the entity. |

Total operating time for a machine can span component replacements. Time in service for the new component starts at installation. The two quantities require different episode rules even though both belong to one machine. If the intervention time is known only within a range, preserve records that could fall on either side and retain the boundary uncertainty. Use only records known to belong to the current episode for direct calculations of change within it.

**Specify when a gap closes an episode.** If a new episode starts only when the gap between adjacent events exceeds $g$, a gap of exactly $g$ keeps both events in the same episode. Distinguish the last event time, the time at which the inactivity requirement is met, and the time at which coverage is established. Using the final duration as soon as the latest activity appears treats an open episode as complete.

A late event can divide a long gap into two short ones and reconnect two episodes (Akidau et al., 2015). Recompute affected episode identifiers, endpoints, adjacent members, and dependent summaries. If the process uses work orders actually closed at the time, check whether reopening is permitted. Activity gaps alone cannot overrule an executed closure.

### 3.2 Specify order, simultaneous events, and the triggering event

Occurrence order describes the actual process, display order describes what operators could see, and processing order describes actions already completed. A late record can change the occurrence order reconstructed today without appearing any earlier on yesterday's display. Choose the order relevant to the task, then determine the precision the source can establish.

A shared timestamp may reflect concurrency, rounding, or batch submission. The evidence may establish only a partial order. A stable sort key can make computation reproducible without establishing the actual order (van der Aalst & Santos, 2021).

| Prediction procedure | Information available within a group | Acceptance check |
|---|---|---|
| Predict before a group of simultaneous activities appears. | All outputs use the same history preceding the group. | Permuting the group or adding other simultaneous members leaves the preceding inputs unchanged. |
| Process events individually in a genuine sequence. | Include preceding events in authoritative order only if completed and available by the cutoff. | Arrange two submissions in one second. Verify that the second sees only eligible predecessors. |
| Decide jointly once the whole group has arrived. | Use the simultaneous set or a group summary. Retain the number of distinct events. | Check actual completeness rules. Reordering stored records must leave set-based results unchanged. |
| The task requires an order that remains unknown. | Retain only established precedence or a range of possibilities. | Compare several admissible orders. If the decision changes, leave it unresolved or use another representation. |

Testing a few permutations can reveal counterexamples. A conclusion required to hold for every admissible order needs a proof of order invariance or bounds on all feasible results.

When the most recent $k$ records would split a simultaneous group, specify whether to keep the group intact, summarize it as a whole, or use a time boundary. An intact group may take the total above $k$, so check model capacity again. A strict cap of $k$ requires a documented selection rule, a record of omitted members, and a stability check.

**Check the triggering event separately.** For activity before the current transaction, exclude it and its copies by stable event identifier and keep only completed predecessors in operational order. A test of occurrence before the cutoff can still admit a transaction that triggered prediction some time after it occurred. An already known transaction amount can enter separately as a current input. If the required cumulative amount includes the transaction, count it once.

For multiple streams, reconstruct available versions separately, then pair records by direction, stage, and time tolerance. Observations in both streams need not share an eligible position. Interpolation can make an unpaired interval look aligned without establishing simultaneous measurements. See [Chapter V, §§7.1–7.3](../interactions/order.md#71-make-time-aligned-comparisons-before-losing-correspondence) for pairing across channels and ordering the calculations.

### 3.3 Choose a time window, an event count, or a process boundary

Specify five conditions for each window. Identify the anchor time, the clock used to look back, the unit of selection, the treatment of endpoints and ties, and whether to continue past an episode start or gap. The anchor can be the cutoff, the target, the latest intervention, or a completed operating cycle. Evidence available by the cutoff must support the anchor itself.

| Range of history | What stays fixed | What else to deliver |
|---|---|---|
| Most recent $k$ eligible events | Desired number of events | Actual count, earliest and latest positions, span, exclusions, and tie handling |
| Last $L$ time units | Lookback duration | Event count, time in service, valid coverage, trailing gap, and state carried into the window |
| Latest completed period | Operational start and end | Whether the period is final, its age, and any incomplete periods skipped |
| Since startup, installation, or task initiation | Process boundary | Certainty of the start time, intervening resets, net operating time, and elapsed time |
| Comparable historical days or stages | Shared timing conditions | Numbers of candidate and eligible cycles, basis for alignment, and offset |
| Portion of the current job already experienced | Progress by the time of the decision | Completed positions, positions yet to come, and the total planned length actually known |

For $W=[a,b)$, a point event qualifies when $a\le t<b$. A state interval or interval record $[s,e)$ overlaps the window for a positive duration when $\max(a,s)<\min(b,e)$. Entry counts depend on change points. Time in a state depends on overlap. A state entered before the window and continuing into it contributes duration without adding an entry.

With $b=c$, this window excludes an event occurring exactly at the cutoff. A version of an earlier event first available at the cutoff can still qualify under inclusive availability rules. To obtain the state immediately before the cutoff, use the state still valid on the left. For the state after changes completed at the cutoff, apply the effective-time and commit rules for that instant separately. One latest value cannot generally represent both.

**Distinguish the range read from the range that contributes.** The opening state may require an earlier change still in effect. The first difference may require the preceding eligible reading. If an estimate requires a supporting point to the right of the window, that point must also satisfy this prediction's information limits. Using outside records to establish boundaries or estimates does not bring their totals, events, or durations into the window.

### 3.4 Align cycles and progress using the process clock

Identify the conditions to hold constant. Elapsed time, local clock time, time since opening, equipment operating hours, working-day number, and process position convey different information. Pauses, longer shifts, and changes to opening hours prevent simple substitution. When several cycles matter, retain justified positions for each and check periods affected by special schedules (De Livera et al., 2011).

- **Elapsed time.** Use unambiguous instants. Check time zone offsets and trusted time sources in cases of clock drift, delayed batch uploads, and repeated local times.
- **Local calendar.** Determine each endpoint in the operational time zone, then convert to comparable instants. Where daylight saving time changes clocks by one hour, a transition day can last 23 or 25 hours. Subtracting 24 hours may miss the same local time on the preceding day. Specify a leap-day rule for matching month and day across years (Internet Assigned Numbers Authority, *Time Zone Database*).
- **Opening hours and shifts.** Define attribution across midnight, breaks, shift changes, temporary closures, and holiday references. If comparable days are unavailable, record how far the comparison was broadened. Later announcements must leave earlier requests unchanged.
- **Process stages.** Express progress using the known stage, completed steps, actual operating volume, or planned length available at the time. Exclude eventual total duration and final step counts from normalization of current progress.

For a shift in progress, compare cumulative values at the same point in historical shifts or supply current accumulation, operating time so far, and the full-shift plan separately. Subtracting the historical full-shift mean from a half-shift total confounds the comparison with time yet to elapse. See [Chapter IV, §6.4](../transforms/bins.md#64-check-adjacency-across-the-cycle-boundary-and-equivalence-across-cycles) for cycle encoding and adjacency across cycle boundaries.

### 3.5 Construct initial historical inputs for a batch of requests

Group retrievals by source, permissions, entity, and time. Resolve each output by result key. Check first whether the underlying members can be shared, then whether order, trigger exclusions, target alignment, and weights can also be shared. Two predictions for one entity within a second can have different predecessors.

1. **List expected outputs.** Retrieve all result keys from the prediction roster. Add source cutoffs, targets, and trigger identifiers. Confirm the required state for an output without history.
2. **Reconstruct available records.** Retrieve all candidates, necessary changes, configurations, and coverage evidence. Report the members and versions used and the reasons for exclusions. Distinguish nonarrival at the time from causes discovered later.
3. **Segment, pair, and apply windows.** Follow the rules for resets, ties, the current event, and information carried across boundaries. Retain positions, actual times, member counts, valid intervals, and trailing gaps.
4. **Build a minimal comparison.** For events, start with observed count, time since the last observed event, and coverage. For states, consider the current state, continuous duration, and evidence for the start. For measurements, consider the latest observation, its age, and change from a comparable position. Keep only quantities supported by the prediction hypothesis.
5. **Check each key.** Compare result key sets before and after feature construction, position counts per key, and output order. For each source type, inspect ordinary cases, first appearances, gaps, ties, and revisions. Check target-specific inputs separately after matching them to targets.

Break down complete, partial, and unverifiable histories by time in service, activity frequency, and source. If the inputs are well defined, assess cost and acceptance in [§7](reuse.md#7-verify-that-historical-features-can-be-reused-reconstructed-and-delivered). If candidate representations still conflate distinct histories or coverage leaves a quantity unidentified, use the relevant guidance in §§[4](#4-choose-summaries-sequences-or-both), [5](time-scales.md#5-choose-time-scales-weights-and-the-order-of-operations), [6](gaps.md#6-establish-what-incomplete-histories-can-support).

## 4. Choose summaries, sequences, or both

### 4.1 Preserve distinctions relevant to the required output

Let $H$ denote the history reconstructed from available information and $Z$ the other known inputs, including forecast horizon and external conditions. Let $S=g(H,Z)$ be a summary. Look for two admissible histories $H_1,H_2$ that produce the same $S$ at a fixed $Z$ but require different judgments about the target. A model receiving only $(S,Z)$ cannot distinguish these histories, however complex the fit.

For prediction of the entire conditional distribution of $Y$, a summary preserves predictive information if, for every relevant outcome set $B$, the following holds almost surely.

$$
P(Y\in B\mid H,Z)=P(Y\in B\mid S,Z).
$$

Given the summary and other inputs, access to the original history no longer changes the conditional distribution of the target. This property is **predictive sufficiency** (Shalizi & Crutchfield, 2001). For a single type of output, a weaker condition specific to its loss may suffice.

| Required output | Quantity to preserve | Easily missed distinction |
|---|---|---|
| Point prediction under squared loss | Conditional mean | Comparing means can miss changes confined to variation and tails. |
| Occurrence in a specified period | Conditional probability under the specified period and event definition | Equal end states can conceal differences in whether an event ever occurred. |
| Quantile or interval | Relevant quantiles or conditional distribution information needed to form the interval | Equal typical levels can conceal different risks of extreme durations or peaks. |
| First passage or remaining duration | Survival probabilities or interval risks under a common origin and comparable conditions for being at risk | Time already spent in the same state can differ, or durations may be censored. |
| Trajectory or cumulative risk over multiple periods | Relevant joint relationships across periods | Equal marginal probabilities can coexist with different distributions of consecutive occurrences, first occurrence, and maxima. |

For squared loss, assume $E[Y^2]<\infty$ and write $m_H=E[Y\mid H,Z]$ and $m_S=E[Y\mid S,Z]$. With the optimal point prediction under each information set,

$$
E[(Y-m_S)^2]-E[(Y-m_H)^2]=E[(m_H-m_S)^2].
$$

Decompose $Y-m_S$ into $Y-m_H$ and $m_H-m_S$. The first term has conditional mean zero given $H,Z$, and the second is determined by $H,Z$. Their cross product therefore has expectation zero. The right side measures the cost of discarding information about the conditional mean. Actual models also face limits from sample size, functional form, and training. A shorter summary can be easier to use with finite data.

For quantile loss, assume finite expected loss and a target level $0<\tau<1$. Suppose the histories sharing a summary admit one prediction $q=q(S,Z)$ such that almost surely

$$
P(Y<q\mid H,Z)\le \tau\le P(Y\le q\mid H,Z).
$$

That prediction still achieves the optimum loss for this quantile under the full history. Check both probabilities when values are discrete or ties are common. A duration useful for an upper quantile may contribute little to prediction of the mean.

### 4.2 Use paired histories to check order, spacing, and duration

Hold the members, other inputs, and known process constraints fixed. Vary one historical relationship at a time. First check whether the representation changes, then whether the actual model can use the change. Finally, evaluate whether the distinction improves prediction on comparable real records.

| Hold fixed | Vary deliberately | Representation that can distinguish the cases |
|---|---|---|
| Final state and latest reading | Recent recovery or uninterrupted stability | Time since recovery, recent abnormal exposure, and state before recovery |
| State order and entry counts | Duration of a given abnormal episode | Change times, adjacent gaps, and episode durations |
| Cumulative abnormal duration and final state | One prolonged episode or several recurrences | Entry count, longest run, and gaps |
| Total members and counts by type | Whether inspection precedes rework | Precedence indicator, transitions, key positions, or an ordered sequence |
| Initial and final states and first-order transition counts | Which path occurs first and whether it immediately follows a key action | Multistep patterns and time since the latest specified path |
| Recent details | Whether a key event occurred early | Summaries by stage, accumulation across windows, or a separate historical indicator |

Check a complete change log over $[0,10)$ minutes. Both histories start normal and become abnormal at minute 1. One returns to normal at minute 9 and the other at minute 2. Their state orders agree, yet their abnormal durations are 8 minutes and 1 minute. If the three records in each history are merely spot checks, the expected result becomes “duration unknown.” A change in what the records mean changes the acceptance criterion.

Across four equal intervals with confirmed states, “abnormal, abnormal, normal, normal” and “abnormal, normal, abnormal, normal” have the same cumulative abnormal duration and final state. They contain one and two abnormal runs, respectively, counting runs that intersect the window. Counting transitions from normal to abnormal within the window also requires the state immediately before the window opens.

### 4.3 Define the unit for counting transitions, runs, and paths

Define adjacency before counting transitions. Let $s_j$ denote the state at position $j$. Let $J$ contain ordered pairs of positions with established adjacency, known order, and permission to connect them. The transition count is

$$
N_{ab}=\sum_{(i,j)\in J}\mathbf 1\{s_i=a,\ s_j=b\}.
$$

Consecutive equal states on a regular grid can contribute self-transitions. In a log recording only changes, self-transitions generally have a different meaning. Specify whether repeat confirmations, heartbeats, and unchanged readings create new positions. For the next change, identify changes under the applicable rules. For the state one hour later, query the state at that time. The two questions can have different answers.

- **Adjacency.** Events that are adjacent after filtering by type may have had intervening events in the original sequence. If the task requires adjacency in the original sequence, retain original positions and intervening members or test adjacency before filtering.
- **Continuity.** Measuring continuous duration requires contiguous intervals of state validity with no intervening mandatory reset. Rapid repeat reports add no actual dwell time. Equal states on either side of a gap cannot establish continuity through it.
- **Paths.** Specify whether intervening activities are allowed, whether all steps must belong to one job, the maximum gap, whether overlaps count, and whether to count starts, ends, or each matching path. A path count need not equal the number of independent events.
- **Denominator.** Destination shares computed only for origins with known successors describe those origins alone. When waiting times vary by destination, short follow-up favors earlier transitions. To estimate transition probabilities within a fixed horizon, include origins with complete follow-up and no transition. Report unresolved origins separately.

When retrieving historical subsequences relevant to a current candidate, restrict versions and times before retrieval. Record original positions, filtered positions, and original gaps. Two retrieved purchases with no other selected items between them may still have intervening purchases.

### 4.4 Define changes and trends in terms of the process

For two comparable measurements, net change is $x_j-x_i$. When $t_j>t_i$, the average change per unit of elapsed time is $(x_j-x_i)/(t_j-t_i)$. If the process changes only during operations or while running, consider a denominator of operation count, effective operating time, or volume processed. This changes the quantity being measured. Check that the denominator is complete, nonzero, and sufficiently accurate.

| Change of interest | Reference position | Further checks |
|---|---|---|
| Change between adjacent observations | Previous eligible observation | Long interval, gap, replacement, or recalibration to zero |
| Change over a fixed time difference | Specified time or comparable observation within tolerance | Actual elapsed time, search direction, and handling of failed matches |
| Deviation from a cycle | Same position on a comparable working day or at the same stage | Progress, holidays, historical support, and available version |
| Local trend | Multiple valid times within a single regime | Effective span, distribution of times, weights, and influence of extremes |
| Recovery or decline | Eligible peak, entry, or intervention | Verify that the peak has occurred and can be confirmed. Future extremes cannot define the current stage retrospectively. |

**Assess absolute level and relative deviation separately.** If entities differ greatly in scale or one entity grows steadily, estimate a baseline $b$ from comparable periods in that entity's history available by the cutoff. Use $x-b$ for an absolute increment. For a multiplicative comparison, consider $x/b$ when both values use the same ratio scale and the baseline is positive and well away from zero. If equal deviations at different levels warrant different predictions, retain the baseline or original value separately. Record the reference period, effective sample size, and substitution rule for short histories.

Consider trees that split on thresholds in individual columns and return constants within leaves, or fixed weighted combinations of such trees. Hold other inputs constant. Once a value exceeds all split points for its column, further increases cannot change the prediction. If predictions need to track a rising baseline, compute a target-period baseline from information available at the cutoff. Predict the deviation, add back the baseline, and check performance in the original units. Relative features alone cannot ensure extrapolation. Use the out-of-range checks in [Chapter IV, §5.3](../transforms/scales.md#53-specify-the-valid-range-fitted-range-and-rules-for-extension-separately) to compare direct prediction with deviation prediction separately for entities whose later levels exceed the training range.

For measurement errors $e_i,e_j$,

$$
\operatorname{Var}(e_j-e_i)=
\operatorname{Var}(e_j)+\operatorname{Var}(e_i)
-2\operatorname{Cov}(e_j,e_i).
$$

A common offset can cancel, whereas independent noise variances add. If the time difference can be treated as exact, divide this variance by $(t_j-t_i)^2$ to obtain the error variance of the rate of change. Denser sampling can make successive rate estimates less stable. When the times themselves are uncertain, examine the denominator and error propagation as in [Chapter V, §7.4](../interactions/order.md#74-specify-the-denominator-its-uncertainty-and-minimum-conditions-for-use) before shortening the interval.

For a phase that can be approximated by a line, use nonnegative weights $w_j$ with positive sum. Let $\bar t_w,\bar x_w$ denote the corresponding weighted means. The weighted least squares slope with an intercept is

$$
\widehat\beta=
\frac{\sum_j w_j(t_j-\bar t_w)(x_j-\bar x_w)}
{\sum_j w_j(t_j-\bar t_w)^2}.
$$

A unique slope requires a positive denominator. Subtract the window start or cutoff from each timestamp at its original precision before converting relative times to floating point. Then compute the centered moments above. Rounding large absolute timestamps first can make adjacent times indistinguishable. Subtracting a mean term from a sum of squares can also lose precision when the terms are large and nearly equal. Adding a common constant to every time while preserving members, units, and weights should leave the slope unchanged within numerical tolerance.

Fitting against row number measures change per record. Even with actual timestamps, equal weight per row gives periods of dense reporting more influence. Check the number of distinct valid times, actual span, observations near both endpoints, and whether the window crosses a regime change. A rise followed by a fall can give a slope near zero. Where peaks and recovery matter, retain peak value, position, and recovery information separately.

### 4.5 Supply sequence positions, times, and missingness together

| Representation | Suitable conditions | Information to supply with it |
|---|---|---|
| Current value and a few summaries | The relevant relationships can be defined directly. Level, accumulation, or duration accounts for the main variation. | Coverage, age, valid denominators, and known boundaries |
| Separate columns by position | Positions align, early and late positions have different roles, and length is manageable. | Alignment end, meaning of each position, timing, and handling of positions outside the range |
| Ordered inputs with parameters shared across positions | Patterns recur at different positions and local relationships remain uncertain. | Event types, actual intervals, positions, observation indicators by channel, and episode boundaries |
| Recent detail and long-term summaries | Both local order and earlier accumulation may matter. | Dividing time, overlap rules, key early events, and long-term coverage |

Tabular models can use position-specific columns and relationship summaries directly. A linear score given only the value at each position usually needs explicit features for runs, joint conditions, or local paths. A tree that splits on individual columns may have to learn the same pattern at multiple positions. Sequence models can share relationships across positions, but position numbers alone make a one-second step indistinguishable from a one-day step. For irregular multichannel data, retain an observation indicator and the interval since the last actual measurement separately for each channel (Che et al., 2018).

**Alignment and truncation.** Align at the end when the process near the cutoff matters. Align at the start or a process stage when subsequent steps matter. When retaining the latest $k$ items of a long sequence, check discarded counts, actual span, lost key stages, and age of the earliest retained position by activity frequency. The last three measurements may span three minutes or three months. Neither span establishes continuous observation in between. Shifting all measurements in time while keeping the cutoff fixed can preserve order and adjacent intervals while changing the age of the latest reading. Keep the interval from the last measurement to the cutoff separately when freshness matters.

**Number positions from the alignment anchor.** Encode proximity to the cutoff in grid steps or elapsed time from the cutoff. Reverse event numbering indicates only how many events follow. Numbering from the start and padding on the right can give different indices to observations one step from the cutoff because their earlier histories differ in length. To express progress through a process stage, use positions relative to its start.

Hold valid records and the cutoff fixed. Change the maximum length in the batch or the padding direction, then renumber from the original anchor. Valid position codes and the last item read should agree, and predictions should match within numerical tolerance. Next, add earlier records. Verify that previously present records retain their encodings of distance to the cutoff. Predictions may now change because the model sees more history.

**Positions and observation states.** Distinguish positions added for padding, missing channel values at real positions, genuine zeros, and inferred values. Reorder or crop times, values, positions, episode boundaries, and indicators at all levels together. Exclude padding from valid lengths, denominators of means, selection of maxima, and retrieval of the last item. Check each parallel sequence separately in addition to checking overall length.

**Comparison and selection.** Fix available history, other inputs, target roster, and training budget. First compare the original summary with representations adding intervals, durations, or order. Then compare sequences alone and sequences combined with summaries (Teinemaa et al., 2019). Report any concurrent increase in history length, change of model, or removal of requests with short histories separately.

This chapter determines which signal interval or source item is available at the cutoff. See Chapter VIII, §§[2](../content/units.md#2-choose-local-units-scales-and-boundaries), [3](../content/extraction.md#3-construct-explicit-features-from-local-structure), [4](../content/extraction.md#4-use-frozen-pretrained-encoders-to-generate-inputs-for-conventional-models) for local segmentation and encoding. Structured content here refers to internal structure, such as time and channels in signals, paragraphs in text, and spatial positions in images. Source items need not be tabular.
