# 6. Update the use and delivery specifications

## 6.1 Add only findings that affect the delivery obligation

Retain the agreed use, deliverables, basis for comparison, and authority. For each critical step, state **what must be available by when, what evidence establishes availability, and how the obligation can still be met if it is unavailable**. Put facts relevant only to a historical comparison with the conditions for that comparison. Cite existing specifications or records directly, with their applicable versions. For each deadline, specify whether finishing exactly at the deadline counts as timely.

| Judgment | Wording to adapt for the existing specification |
|---|---|
| Information | [User] may use [object and source] for [purpose] at [step]. Apply [information cutoff] and obtain [applicable version] through [channel] by [time]. Compare [observation and use times] against [maximum age]. For missing or stale inputs, follow [authorized procedure]. |
| Feedback | For [object and action taken], [observer] verifies [fact within period]. Through [recording and reporting channel], link the evidence to [request, version, or action]. By [answer, update, or evaluation time], [scope] can be determined. [Gap] remains unresolved because of [reason]. [Evidence needed for linkage and later review] remains available until [time]. |
| Timing | [Result] must be usable by [delivery deadline]. Counting [upstream time, queuing, and prerequisites] from [start] leaves [duration] to revise the decision. [Action] must take effect by [completion deadline]. [Verifier] must obtain [evidence] by [deadline]. Specify whether this is a prerequisite for further action. |
| Capacity | During [interval], [resource pool] can supply [quantity and unit] after deducting [other commitments]. Additional capacity becomes available at [substantiated readiness time]. Existing work and new obligations require [quantity, bounds, and evidence], subject to [concurrency, uninterrupted use, or simultaneous availability]. |
| Shared budget | At [decision time], applying [rule version] and deducting [used, pending, and other reserved amounts] leaves [amount] for this request. The new commitment requires [upper bound and basis]. [Responsible party] verifies [control before an overrun] and [evidence of release after partial reservation failure]. |
| Exceptions | Upon [detectable condition], [authorized party] must complete [permitted alternative step] within [remaining time] using [material and capacity still available]. [Responsible party] verifies effects already incurred and provides notice or a remedy by [deadline]. |
| Conclusion and next check | [Evidence] establishes [external requirement]. [Measured condition] covers only [load, version, and period]. Under the original constraints, [current setting] is [adjustable, fixed, or unresolved] based on [record or condition to verify]. First verify [decisive fact]. If it holds, retain [commitment]. Otherwise, revisit [affected step and open choice]. |

## 6.2 Change one condition at a time

Hold the other terms fixed and ask another reader which conclusions should change. When a local change requires several calculations to be repeated, trace the dependencies between them.

| Only change | Recheck | Retain |
|---|---|---|
| A training-only field is now permitted when answering a request. | Can the designated channel supply a usable version in time? Can the existing model use it? | Original training permission and inputs actually used for earlier answers |
| A later correction takes effect retroactively before the original decision. | Retrospective judgments and inputs available for future use | The version visible at the time and the basis for the original decision |
| The source stops refreshing, but the cache remains readable. | Age from the original observation time and any authorized alternative now needed | Published input meaning and permissions |
| The mapping table now expires before feedback returns. | Which requests can still be linked through evidence permitted for retention? Which audit conclusions lose support? | Original request attribution and delivery facts |
| Verified feedback now arrives before the next extraction. | Can that run include it? Which update actually used it? | Judgments made before feedback arrived |
| The complete result arrives earlier, but the reviewer's earliest start on duty is unchanged. | Must processing still wait for the reviewer? Has usable time actually increased? | Deadline for changing the decision and deadline for completing the action |
| Only the latest possible time of upstream result availability moves later. | Do both downstream budgets still fit for every request? Does the overall bound on the probability of a missed deadline still hold? | Agreed revision and action deadlines |
| Evidence of earlier completion, previously verifiable later, must now be obtained and checked before the next action. | Authority to obtain evidence, waiting time, and the new critical path | Agreed action and completion deadline |
| Total workload is unchanged, but arrivals are more concentrated. | Qualified capacity at peak load, backlog, referrals, and time to clear the backlog | Work units and agreed priority rules |
| Additional resources become ready only after the peak. | Capacity actually usable before the deadline and backlog at period end | Existing resource schedules and original delivery deadline |
| The last of several required reservations is denied instead of approved. | Can work start? Should earlier holds be released, and when can the resources be reused? | Holds for unrelated obligations and limits on each budget |
| Formal evidence confirms release of the original obligation. | How much becomes available again and when? Does background use require a separate check? | Consumption already incurred and other commitments still in force |
| The party taking over now shares the original party's budget. | If the shared budget is exhausted, does the alternative still have any independently available share? | Authorized scope of action and responsibility for the original request |

**Which check is most likely to change the decision?** For uncertainty about access to a version at a historical time, start with records of visibility at the designated point of use. For uncertainty about taking over at peak load, start with the backlog and capacity available for reassignment in that interval. If a limit comes solely from the current implementation, ask solution design to compare alternatives that preserve the original terms. If binding requirements may conflict, use [Chapter IX §3](../feasibility/joint.md#3-can-one-plan-meet-all-obligations-at-once) to isolate the conflicting requirements and identify the evidence still needed.
