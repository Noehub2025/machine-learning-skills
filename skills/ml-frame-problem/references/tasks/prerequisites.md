# 2. Work back from the next action to its prerequisites

## 2.1 What would happen without the earlier result?

Choose one concrete action, such as starting a check, making a decision, submitting it for execution, confirming effect, or closing an obligation. Retain the original requirements and remove only the earlier result. **If an authorized route still suffices, the missing result limits only some routes. Treat it as necessary for the action only if every qualifying route requires it.** If alternatives remain unexplored, restrict the finding to the routes examined.

Coordination research distinguishes one activity using another’s result, activities competing for a shared resource, and results that must fit together. For the first relationship, establish whether anyone produced the result, whether it reached the person who needs it, and whether it suits the intended use. [3, 4] Several of these relationships can coexist in a machine learning system.

| Relationship | What is lost first if the earlier result changes or disappears? | Response |
|---|---|---|
| Dependence on content | A needed quantity, candidate pool, fact, context, or rationale is missing. | Identify the missing part and acceptable alternatives. Continue independent work. |
| Authorization to proceed | The content may suffice but the decision cannot yet take effect. | Identify who can confirm it, which version is covered, and how long confirmation lasts. Distinguish preparation from permission to execute. |
| Evidence requirement | Current records cannot establish what happened. | Verify actual state and the duty to supply evidence separately. If proof is also a prerequisite for the next action, pause that action. |
| Joint use or acceptance | Independently produced parts may be incompatible, or acceptance of the whole may require every part. | Check shared conditions at use or acceptance. They alone prescribe no production order. |
| Shared resources | Each party has adequate information but may need the same place, equipment, or time slot. | Check prior commitments, scope for reallocation, and release times under [§4](handover.md#4-distinguish-joint-acceptance-shared-resources-and-transfer-of-responsibility). |
| Shared consequences | One party’s action changes another’s circumstances, opportunities, or outcome. | Identify the population and period to assess together. Check separately whether decisions require coordination. |

The same evidence can play different roles. A receipt may serve only to verify an earlier action or may authorize the next one. Without it, the first case leaves the earlier effect unresolved. In the second, wait for confirmation or obtain authorized equivalent evidence even when earlier completion appears very likely.

## 2.2 Establish whether a dependency exists

Distinguish **what the terms require, how current practice organizes the work, and what this particular decision used**. These questions require different evidence and may involve different people when something goes wrong.

1. **Requirements and authority.** Find the governing clause, confirmation from the responsible party, or a necessary relationship implied by the required result. If any result satisfying the constraints will do, a particular intermediate score in the current implementation may be optional. If the terms require independent verification by a specified role, someone else obtaining the same value cannot discharge that duty.
2. **Feasible routes.** Identify what current practice needs to proceed. An alternative must work under the same permissions, material, deadlines, and quality requirements. A substitute adequate only for a preview removes only the wait for that preview. Verify that a technically plausible route was authorized and available at the time.
3. **Actual events.** Link results, handovers, and actions by object, request, round, attempt, and version. Did the recipient obtain the result, read it, adopt it, and use it for a decision? Did the decision take effect? Limit factual findings to the last step supported by records.

Event order can rule out impossible uses. In distributed execution, order within one process and the sending and receipt of messages can establish precedence. Sorting all events by timestamp also orders activities that could have run concurrently. [16] Even with precise clocks, one activity may always finish first simply because the scheduler puts it first. Conversely, an activity that started before receipt of a complete result may have used an early portion, an older cached version, or another authorized source. To distinguish these explanations, find **what the recipient actually obtained and relied on when making the decision**.

## 2.3 Replace “wait for the previous step” with verifiable conditions

Identify the event or state that permits the next step. Workflow research distinguishes an event that has occurred from a state that must continue to permit an action. Process specifications can also represent milestones separately from the work itself. [17, 18] For the same result, distinguish at least four actions.

| Action | What must be established? | Insufficient evidence |
|---|---|---|
| Begin checking | The recipient has an identifiable, interpretable portion and can distinguish provisional from final content. | The sender has started generating the result. |
| Make a judgment | The necessary objects, scope, period, and evidence are known and outstanding material cannot change the judgment, or a provisional judgment is authorized. | A calculation ended but its input version and omitted objects are unknown. |
| Put a decision into effect | The responsible party can execute it, authorization remains valid, prior checks cover the content about to take effect, and all required resources are secured. | Approval for an earlier version or only part of the necessary capacity. |
| Confirm and close | The original operation, actual objects, result version, and agreed evidence of completion can be linked. | Proof of acceptance for processing or an indication that the initiator stopped waiting. |

**Check what the status means for the recipient.** In the Hypertext Transfer Protocol (HTTP), 202 Accepted means a request has been accepted for processing and processing is incomplete. Interfaces for long-running operations may report failure to start separately from errors during execution. In Argo Workflows’ enhanced dependency expressions, a skipped step can satisfy a condition that gives only the step name and omits the status. [19–21] When subsequent work starts, determine whether the trigger required termination, an acceptable result, or a particular status permitting different handling. If valid content was due, verify what the recipient could actually obtain.

**Match the evidence as a set.** Individually satisfactory records may refer to different objects, target periods, candidate sets, or versions of an authorization. After individual checks, establish whether they jointly support the same decision. Combining content from one version with approval for another and a receipt from a different attempt requires both permission and evidence of compatibility. When the next step recognizes only one operation, success on another attempt cannot by itself settle the effects of the original operation.

## 2.4 Combine multiple prerequisites

Fix one request, one action, and the applicable round. List **each complete combination of conditions sufficient for the action** under the terms. For the same round, action, and circumstances, a combination containing an already sufficient subset can be simplified solely for deciding whether to proceed. Preserve the evidence actually used, additional obligations, and routes to check after a change. All conditions within one combination must hold together. Different complete combinations can serve as alternatives. Permission, cost, and time still constrain the choice of route.

Workflow patterns and business process specifications distinguish synchronization of parallel work, exclusive choice, conditional branches, and continuation after a specified count is reached. [17, 22–24] For delivery, establish the counting unit, scope, and remaining duties first.

| Requirement | When does it hold? | Pitfall |
|---|---|---|
| Every named item is mandatory. | Compatible, adequate evidence supports each item. | Repeated replies from one source cannot replace a different required source. |
| Any authorized route suffices. | At least one complete combination holds, with no unresolved condition that could veto all routes. | Permission to use any result gives no right to execute repeatedly and cancels no other commitments automatically. |
| Exactly one route may be chosen. | The authorized party made a valid choice and all requirements of the selected route hold. | First receipt need not constitute a choice. Check permission for parallel preparation separately. |
| A specified count suffices. | Eligible units in the round reach the required count after agreed deduplication. Any mandatory items, source independence, and role requirements also hold. | Two accounts may belong to one responsible party. If one person cannot fill two roles, establish a staffing arrangement that satisfies all roles together. |
| Wait for every branch activated this round. | The scope is known, or evidence rules out outstanding branches adding required results. Every required item is present. | Silence cannot establish inactivity. Apply the terms separately to timeouts, failure to start, cancellation, completion, and failure. |

Suppose one route requires the original result and its approval, while another requires an independent review result and authorization for that review. Either complete pair may suffice. The original result and the authorization covering only independent review supply two of the four items but no usable pair. **Define the combinations before counting what has arrived.**

For a round with no applicable items, distinguish exemption from checking, permission to deliver an empty result, and failure to meet a minimum of one. Once the count reaches its threshold, determine whether outstanding work should continue, be canceled, or remain due for later delivery, and which round receives late results. If acceptable results conflict, check precedence, reconsideration, and suspension rules. When a later objection can override an earlier assent, the first assent alone cannot authorize final action.

**Can steps be added during execution?** An agent may use intermediate results to request more tool calls, seek human approval, or assign work to several people. State who may add which activities, under what conditions, and after which step additions must stop. Distinguish work already dispatched this round from work still possible. Even when no calls remain outstanding, required work may still await initiation. If mandatory items can still arise, wait until no more can arise or establish that additions cannot affect this decision before proceeding.

Keep an additional internal call within the original request. For a new result requiring independent delivery, record the trigger and duty under [§1.3](boundaries.md#13-which-omission-would-leave-a-separate-obligation-outstanding). When revising a plan, identify canceled activities on earlier branches, those that can still have external effects, and results still authorized for the new plan. Preserve the reason for initiation, request, and round to prevent a late response on an old branch from serving as required confirmation for this round.

## Sources

[3] Malone TW, Crowston K (1994). [The Interdisciplinary Study of Coordination](https://doi.org/10.1145/174666.174668). *ACM Computing Surveys*, 26(1), 87–119, Table 1.

[4] Malone TW, Crowston K, Lee J, et al. (1999). [Tools for Inventing Organizations: Toward a Handbook of Organizational Processes](https://doi.org/10.1287/mnsc.45.3.425). *Management Science*, 45(3), 425–443, Table 1 and the discussion of dependencies.

[16] Lamport L (1978). [Time, Clocks, and the Ordering of Events in a Distributed System](https://doi.org/10.1145/359545.359563). *Communications of the ACM*, 21(7), 558–565.

[17] van der Aalst WMP, ter Hofstede AHM, Kiepuszewski B, et al. (2003). [Workflow Patterns](https://doi.org/10.1023/A:1022883727209). *Distributed and Parallel Databases*, 14(1), 5–51, Patterns 3, 13–15, and 18.

[18] OMG (2016). [Case Management Model and Notation](https://www.omg.org/spec/CMMN/1.1/PDF). *CMMN*, v1.1, §§5.4.3 and 5.4.6.

[19] Fielding R, Nottingham M, Reschke J (eds., 2022). [HTTP Semantics](https://www.rfc-editor.org/rfc/rfc9110.html). *RFC 9110*, STD 97, §§13.1.1 and 15.3.3.

[20] Google (2019). [Long-running operations](https://google.aip.dev/151). *API Improvement Proposals*, AIP-151, “Guidance” and “Errors.”

[21] Argo Workflows. [Enhanced Depends Logic](https://argo-workflows.readthedocs.io/en/latest/enhanced-depends-logic/). *Argo Workflows Documentation*, “Depends.”

[22] OMG (2013). [Business Process Model and Notation](https://www.omg.org/spec/BPMN/2.0.2/PDF). *BPMN*, v2.0.2, §§13.4.1–13.4.5.

[23] Russell NC, ter Hofstede AHM, van der Aalst WMP, et al. (2006). [Workflow Control-Flow Patterns: A Revised View](https://pure.tue.nl/ws/files/2456784/710796038377571.pdf). *BPM Center Report*, BPM-06-22, Patterns 30–32 and 37–38.

[24] Wynn MT, van der Aalst WMP, ter Hofstede AHM, et al. (2009). [Synchronization and Cancelation in Workflows Based on Reset Nets](https://doi.org/10.1142/S0218843009002002). *International Journal of Cooperative Information Systems*, 18(1), 63–114.
