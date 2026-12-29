# 5. Check whether review and exception handling can work in practice

## 5.1 Can the reviewer still prevent an incorrect action?

[Chapter IV §5.3](../actions/authority.md#53-what-can-a-human-reviewer-change) identifies the step a reviewer can change. Establish **what the reviewer will see, how late they may see it under actual load, and whether a revision can still take effect in time**. The Artificial Intelligence Risk Management Framework addresses operator proficiency and the oversight process separately. Controlled studies suggest that under time pressure, the form and order of advice can affect both how people use it and how well they perform. [52–54] Timing a single confirmation in the interface therefore gives an inadequate estimate of a complete review.

| Capability required | Facts to check | How to limit the claim when evidence is missing |
|---|---|---|
| Detect a problem | Can the reviewer obtain the underlying evidence, constraints, and version under review and recognize conflicts between sources? | If only the automated recommendation and a summary are visible, specify what the reviewer cannot independently verify. |
| Revise the decision | Is the reviewer qualified and authorized to reject, modify, request more information, or pause? | Someone who can only register a disagreement cannot be credited with preventing this action. |
| Make the revision effective | When will the executor accept the new decision? Is the old version still in use? What happens if the reviewer gives no response? | If a late intervention can stop only subsequent steps, limit the claim to those steps. |
| Handle the actual load | How many qualified reviewers are available in the target interval? How much time will the backlog and referrals take? | If only spot checks are feasible, specify their coverage. A promise of prior review for every request would lack support. |

Human referrals also draw on limited capacity. [55] Check when referred cases arrive and how difficult they are. If the system handles the easy requests, those left for reviewers may take longer. Multiplying the referral count by the former average time for all cases would miss this shift. When the main process and review require the same person, combine the demands on that person's time as in [§4](capacity.md#4-check-capacity-when-the-work-must-take-place).

## 5.2 Test alternatives under the conditions that blocked the original route

Retrieve the authorized exceptions from [Chapter III §6.1](../delivery/terms.md#61-add-only-conditions-that-affect-use). Subtract the earliest possible detection time from the deadline to find the **most time that could remain** for notification, handoff, and alternative processing. For an actual incident, use the observed detection time. To guarantee recovery, check how much time remains at the latest guaranteed detection time and whether the remaining steps can finish under the same conditions. Check who can take over, what else they need, where they can obtain it, and when they must finish. If nonresponse becomes detectable only at the original deadline, recovery starting then cannot be assumed to meet that same deadline.

**Can the system still answer if some inputs time out or become stale?** Use the delivery specification to separate required inputs from optional ones. Then check the versions and ages of the remaining inputs under [§1.2](information.md#12-reconstruct-the-version-available-at-the-time).

| Available inputs | What to establish before deciding |
|---|---|
| Only an earlier snapshot | Check the object, version, applicable time, and maximum age. Beyond the normal limit, use the snapshot only under a separately approved rule for reduced service and only for the period it permits. Preserve the original observation time. |
| Some fields missing | Can the system distinguish a timeout, an unknown value, and a genuine zero? Use a default, a missingness indicator, or a simplified rule only where permitted and verified to apply. |
| Essential evidence missing and no adequate substitute | Wait, abstain, or refer as agreed. Identify the missing evidence, who takes responsibility, and the time left. Preserve the original request status. |

For every instance of reduced service, record the trigger, the actual inputs and procedure, and the conclusions the recipient may still rely on. When several sources time out together, check whether the rules cover that combination. Examine the following arrangements as applicable.

- **Waiting or extending a deadline.** Who can supply the missing evidence? Does the wait continue to occupy staff, equipment, slots, or funds? Who can authorize a new deadline? If only delivery receives an extension, do the original decision and action deadlines still apply?
- **Referral or reduced service.** Who can acknowledge receipt and obtain the required material? Does the alternative face the same unavailable source, exhausted shared budget, or team backlog? If many requests arrive together, can the recipient still meet existing obligations?
- **Calling again.** Who can determine whether the previous call took effect? How does the new call identify the original intent? Which operations are protected from duplicate effects and for how long? How much load will this retry add, and could it trigger additional retries downstream?

Retries may increase the load on an already overloaded service. A client can time out after an external effect has occurred. [56–58] Treat retries as dependable recovery only if sufficient evidence, authority, time, and capacity remain under the actual conditions and the consequences of repeated execution are controlled. If these conditions are unresolved, follow the agreed arrangement for pending verification, stopping, or handoff. Identify the missing evidence.

## 5.3 After cancellation, what work continues and what has already taken effect?

Different parties may cancel a request, stop the computation, release resources, withdraw a result, and compensate for effects that have already occurred. Follow each of three questions to resolution.

1. **Execution.** Which steps can still be stopped? Which have already had external effects? Who can verify the actual state and obtain the corresponding evidence by the confirmation deadline?
2. **Resources.** Which background jobs are still running? Which commitments still require settlement? Count a resource as available again only once use has stopped or the release of the obligation is confirmed, as applicable.
3. **Affected parties.** Who has received or used the original result? Who may notify them, issue a correction, or provide compensation? Can those affected be reached in time, and what resources does the remedy itself require?

Compensation can fail or offset only part of the effect. [59] For irreversible parts of the original action, describe the remaining consequences and responsibility for follow-up. Submission of a compensating operation alone cannot establish that the original state has been restored. If several steps need distinct handoffs and responsibilities, consult [Chapter VII §4.3](../tasks/handover.md#43-who-remains-responsible-after-a-handover).

## Sources

[52] National Institute of Standards and Technology (2023). [Artificial Intelligence Risk Management Framework (AI RMF 1.0)](https://doi.org/10.6028/NIST.AI.100-1). NIST AI 100-1, MAP 3.4 and 3.5.

[53] Swaroop S, Buçinca Z, Gajos KZ, Doshi-Velez F (2024). [Accuracy-Time Tradeoffs in AI-Assisted Decision Making under Time Pressure](https://doi.org/10.1145/3640543.3645206). *IUI ’24*, time pressure and forms of assistance.

[54] Rieger T, Manzey D (2022). [Human Performance Consequences of Automated Decision Aids: The Impact of Time Pressure](https://doi.org/10.1177/0018720820965019). *Human Factors*, 64(4), 617–634.

[55] Alves JV, Leitão D, Jesus S, et al. (2024). [Cost-Sensitive Learning to Defer to Multiple Experts with Workload Constraints](https://openreview.net/pdf?id=TAvGZm2Rqb). *Transactions on Machine Learning Research*, expert workload constraints.

[56] Brooker M. [Timeouts, retries, and backoff with jitter](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/). *Amazon Builders’ Library*, side effects and load from repeated calls.

[57] Featonby M. [Making retries safe with idempotent APIs](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/). *Amazon Builders’ Library*, request identifiers, intent, and late retries.

[58] Ulrich M (2016). [Addressing Cascading Failures](https://sre.google/sre-book/addressing-cascading-failures/). *Site Reliability Engineering*, chapter 22, overload, retries, and reduced service.

[59] Microsoft (2026). [Compensating Transaction Pattern](https://learn.microsoft.com/en-us/azure/architecture/patterns/compensating-transaction). *Azure Architecture Center*, compensation failure and manual intervention.
