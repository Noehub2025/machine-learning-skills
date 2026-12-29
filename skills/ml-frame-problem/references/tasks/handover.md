# 4. Distinguish joint acceptance, shared resources, and transfer of responsibility

## 4.1 Can two deliveries proceed separately if they must pass together?

**Distinguish the point of acceptance from the conditions for starting work.** When two results can be prepared independently and need to be compatible only at joint use, check objects, periods, versions, and common constraints at that point. A requirement for simultaneous external visibility adds a duty to coordinate release. Make a step in producing the second result wait for the first only when its content, decision authority, or permission to proceed depends on the first.

| Change to one term | Affected step | What remains possible or in force |
|---|---|---|
| Two separate acceptance decisions become one joint decision. | Confirming joint compliance requires both results and evidence of compatibility. | Independent preparation, individual checks, and existing duties to deliver. |
| The second result must use the first result’s final value. | Calculations or judgments relying on that value must wait for it. | Preparing content and verifying material independent of the value. |
| The second result can take effect only after confirmation of the first. | The action giving the second result effect must await valid confirmation. | Advance preparation of the second result within existing authority. |
| No recipient may see just one of the two results. | Establish what combinations each recipient could actually access during the transition. Withhold separate release until the condition holds. | Separate preparation and internal review unless otherwise restricted. |

Use [Chapter VI §3.2](../success/deadlines.md#32-when-do-separate-rates-establish-joint-compliance) and [Chapter VI §3.3](../success/deadlines.md#33-check-shared-commitments-across-different-routes) for joint compliance rates. Give separate grounds for early work, separate release, separate closure, and evidence of joint compliance. If only two items require joint use, keep the wait confined to those items even when others travel in the same delivery.

## 4.2 Identify competition for resources and consequences to count together

When two deliveries share only review capacity, the first reviewer’s **comments** may be irrelevant to the other delivery while the released **slot** determines when it can begin. The distinction determines which evidence to seek during a delay. Another available, qualified reviewer may resolve a resource constraint. Additional staff may offer little help if a designated role must confirm the earlier result.

**Which actions does a commitment leave open?** Trace each allocation through reservation, use, release, and availability for reassignment under [Chapter V §4.3](../conditions/capacity.md#43-how-much-can-be-committed-as-requests-arrive). When one decision requires several allocations and the last is missing, identify the condition blocking the action. Then check whether the earlier reservations can serve other work. If evidence confirms just one release, restore only the capacity it supports. For allocations specific to shifts, regions, or qualifications, establish who can actually use each released resource.

**Do other people’s actions change this object’s outcome?** Following [Chapter IV §4.4](../actions/allocation.md#44-which-consequences-require-comparisons-across-cases-or-time), hold the object’s own treatment fixed and vary other objects’ treatments. If the outcome can still change, preserve this relationship. Causal inference calls it *interference*. Competition for a common resource alone does not establish such an effect conditional on the object’s own treatment. [31] If a current action also changes later eligibility, choices, or information sources, include the relevant periods and affected people who were not selected.

**What belongs in the joint calculation?** One action responding to several requests may generate separate compliance records. Count the shared consequence described in [Chapter II §2.3](../use/units.md#23-identify-shared-consequences-and-displaced-work) once for the actual objects, action, and period affected. Count each person’s real effort even when they work concurrently. When allocating a shared expense across requests, ensure the shares sum to the original amount and omit the original total from the sum of shares. Retain the joint total if no reliable allocation exists. To compare the net benefit of switching from batch to individual delivery, use a common purpose and period under [Chapter I §4.2](../value/comparison.md#42-establish-the-minimum-worthwhile-improvement) and [Chapter VIII §3](../alternatives/population.md#3-compare-different-delivery-obligations-for-the-same-use).

## 4.3 Who remains responsible after a handover?

A model may answer directly or refer some requests to other decision makers. Research on learning when to defer shows how final performance depends on which requests go to whom and how each decision maker performs on the requests they handle. [32] A referral decision alone leaves acceptance by the other party unconfirmed. Handover research and operational practice distinguish communicating the current state, explicitly transferring responsibility, confirming acceptance, and notifying others. [33, 34] Use established authority to determine which events can coincide and which require separate verification.

| Check | Questions to answer |
|---|---|
| Scope of transfer | Is the party asking for help, seeking an opinion, assigning one step, or transferring the remaining work and responsibility for completion? Who still owes delivery to the original recipient? |
| Effective time | Does the transfer take effect on dispatch, readable receipt, explicit acceptance, registration in a system, or another event? How far does current evidence reach? |
| Material received | Can the successor verify the object, versions used, completed and outstanding work, time left, resources still committed, and operations that may already have taken effect? Can they contact everyone due notice? |
| Authority to act | Before, during, and after handover, who may make or change a decision? If several parties may work concurrently, who can put the final result into effect and how will they recognize the same action? |
| Failed transfer | If the successor does not respond, refuses, lacks authority, or misses the material, who checks status, notifies the requester, and arranges the next step, and when? |

Verify authority and external responsibility under [Chapter IV §5](../actions/authority.md#5-separate-authority-to-advise-decide-and-act). Receipt of material, agreement to advise, acceptance of final decision responsibility, and release of the original party each have their own effective conditions. When explicit acceptance is required, proof of dispatch alone cannot release the original party. If registration makes an assignment effective, verify both its registered scope and the material actually available to the successor. Information may still be insufficient after responsibility transfers.

The terms should prevent two gaps. Outstanding work must have a responsible party throughout. The handover must prevent both parties from believing that each can independently carry out an action that may take effect only once. Handling duties may overlap. Where only one party at a time may put a decision into effect, specify the transition time, treatment of late instructions, and who checks whether execution already occurred. If authority is unclear, preserve pending work and seek clarification from an authorized party before extending anyone’s execution rights. [35]

## 4.4 Check whether a handover works while the original obstacle remains

Assess the proposed alternative under the conditions that caused the failure. Overload in one part of a system can shift work elsewhere. A rarely used fallback can add demand for the same scarce resource. [36, 37] Hold the original cause of failure fixed and ask which condition the handover changes.

- **The same material or authority is missing.** If the successor also needs the unavailable source, referral changes only the person handling the work. If the successor can use another authorized source, identify the step it supports and the remaining gap.
- **The same resource pool is full.** Avoid counting capacity twice if the backup team draws on the same places. Even with separate staff, check whether many simultaneous referrals would displace existing commitments. Under [Chapter V §5.2](../conditions/review.md#52-test-alternatives-under-the-conditions-that-blocked-the-original-route), check how much time remains between discovery of the obstacle and the original deadline.
- **The original operation’s outcome is unknown.** Until duplicate effects can be ruled out, transfer responsibility for inquiry and verification first. Work already started may continue after the original party stops waiting, a parallel process exits, or a cancellation signal is sent. Some implementations require the server to stop processing explicitly. Some external calls can outlive failure of their parent process. [38, 39]
- **Suspension, rollback, or remedy.** Check triggers, authority to act, and evidence for recovery under [Chapter VI §5.1](../success/priorities.md#51-state-binding-constraints-before-acceptable-trade-offs). Specify which new requests the service will stop accepting. For each open request already in progress, identify which work continues, which may stop, and which resources remain committed under [Chapter V §5.3](../conditions/review.md#53-after-cancellation-what-work-continues-and-what-has-already-taken-effect). Even after rollback, verify referral duties and operations already in effect under [Chapter VI §1.2](../success/closure.md#12-assess-exception-handling-separately-from-the-original-delivery) and [Chapter VI §1.3](../success/closure.md#13-identify-what-delegated-execution-must-establish). Compensation can fail or prove unable to restore a state changed by other operations. Retain a record of residual effects. [40]

**How much of the original shortfall does the alternative cover?** Fix the original request population, weights, assessment time, and completion standard. Use nonnegative weights with a positive sum. Probabilities below denote proportions under these terms. Let $A$ denote meeting the original standard on the original route, and $B$ meeting it through actual use of the alternative. Requests that never took the alternative are outside $B$. Final completion is exactly $A\cup B$ only if either route suffices, there are no other routes to completion, and no additional condition such as duplicate execution can disqualify delivery. Then

$$
\Pr(A\cup B)=\Pr(A)+\Pr(A^{\mathrm c}\cap B).
$$

For $\Pr(A^{\mathrm c})>0$, the second term equals $\Pr(A^{\mathrm c})\Pr(B\mid A^{\mathrm c})$. Ask **what fraction of all requests that fell short on the original route met the original standard through the alternative**. Counting only requests that reached the successor misses those never identified, never referred, refused, or lost in transit. If the original route already covers all the weight, additional coverage is zero. Leave the conditional rate for a zero-probability event undefined.

**What if only reduced service qualifies?** Let $D$ denote receipt of an authorized result under a reduced standard. Report the following disjoint proportions for the same original requests.

| Outcome as of the assessment | Share of original requests |
|---|---|
| The original route met the original standard. | $\Pr(A)$ |
| The original route fell short and the alternative met the original standard. | $\Pr(A^{\mathrm c}\cap B)$ |
| Neither route met the original standard and only an authorized reduced result arrived. | $\Pr((A\cup B)^{\mathrm c}\cap D)$ |

Only the first two shares contribute to the completion rate at the original standard. If the alternative can provide only reduced service, the second share is zero. When full completion follows reduced service, count the request once at the common assessment time. Record the period of reduced service separately. If the original standard requires timeliness, late completion can count toward eventual delivery only. Keep the timeliness finding unchanged. If evidence remains incomplete, preserve unresolved cases under [Chapter VI §4.3](../success/rates.md#43-determine-what-incomplete-outcomes-or-denominators-already-establish). Lack of confirmed success alone cannot establish failure.

The decomposition requires no independence between routes. If introducing the alternative changes load, waiting time, or stopping decisions on the original route, the second share cannot establish net improvement relative to removing the alternative. Preserve the original population under each arrangement and include the effects of referral on other work. Validation assesses the comparison.

## Sources

[31] Hudgens MG, Halloran ME (2008). [Toward Causal Inference With Interference](https://doi.org/10.1198/016214508000000292). *Journal of the American Statistical Association*, 103(482), 832–842, §§2 and 3.

[32] Mozannar H, Sontag D (2020). [Consistent Estimators for Learning to Defer to an Expert](https://proceedings.mlr.press/v119/mozannar20b.html). *ICML*, PMLR 119, 7076–7087.

[33] Patterson ES, Roth EM, Woods DD, et al. (2004). [Handoff strategies in settings with high consequences for failure: lessons for health care operations](https://doi.org/10.1093/intqhc/mzh026). *International Journal for Quality in Health Care*, 16(2), 125–132, Table 2.

[34] Stribblehill A (2016). [Managing Incidents](https://sre.google/sre-book/managing-incidents/). *Site Reliability Engineering*, Chapter 14, “Clear, Live Handoff.”

[35] National Institute of Standards and Technology (2023). [Artificial Intelligence Risk Management Framework (AI RMF 1.0)](https://doi.org/10.6028/NIST.AI.100-1). NIST AI 100-1, GOVERN 2.1 and 3.2.

[36] Ulrich M (2016). [Addressing Cascading Failures](https://sre.google/sre-book/addressing-cascading-failures/). *Site Reliability Engineering*, Chapter 22 on overload and load shifting.

[37] Gabrielson J. [Avoiding fallback in distributed systems](https://aws.amazon.com/builders-library/avoiding-fallback-in-distributed-systems/). *Amazon Builders’ Library*, load and failure risks on fallback routes.

[38] gRPC Authors. [Cancellation](https://grpc.io/docs/guides/cancellation/). *gRPC Guides*, server handling and propagation of cancellation.

[39] Amazon Web Services. [Parallel workflow state](https://docs.aws.amazon.com/step-functions/latest/dg/state-parallel.html). *AWS Step Functions Developer Guide*, “Error Handling.”

[40] Microsoft (2026). [Compensating Transaction Pattern](https://learn.microsoft.com/en-us/azure/architecture/patterns/compensating-transaction). *Azure Architecture Center*, concurrent changes and limits of compensation.
