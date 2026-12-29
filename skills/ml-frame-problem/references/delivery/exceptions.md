# 5. Specify evidence of execution and responses to exceptions

## 5.1 Distinguish advice, submission and execution

For advice alone, specify the recommended action, conditions and decision authority. For delegated execution specify **which state of which object may change, what must remain intact and who can confirm the change**. If the duty ends at submission, identify the destination, whether dispatch or acceptance counts and who tracks execution.

**Establish reversibility separately for each external effect before execution.** Separate read-only inquiries from actions that change external state. Identify what can be undone by when, what requires compensation and what cannot be remedied. One operation can have several kinds of effect. Even if a record is restored, someone may already have acted on a notification.

Compensation uses a subsequent action to offset some or all of an earlier effect. It requires authorization and evidence of completion and can itself fail. Restoring an old value can overwrite another party's valid intervening change. [35, 36] Agree on who decides to compensate, which effects can be remedied and who manages the remainder.

An acknowledgment establishes only what happened at the corresponding step. A remote operation can finish before its acknowledgment is lost. Hypertext Transfer Protocol (HTTP) status 202 indicates acceptance for processing. Execution may never follow. Long-running operation interfaces can supply a tracking identifier before reporting progress and final status. [33, 37–39]

Use the following evidence requirements as a starting point. Preserve any prescribed authority or proof. Link each record to the operation, object, scope and time through which it holds.

| Claim | Evidence | Responsibility |
|---|---|---|
| Submitted | Valid dispatch record for this operation, plus confirmation from the receiving party if acceptance is required | Sender identifies destination. Receiving party confirms acceptance. |
| In progress | Executor reports work started and unfinished as of the stated time. Mark work still queued as waiting. | Executor reports progress. Delegate follows up as agreed. |
| Succeeded | Authorized executor confirms completion over the required scope, or agreed independent verification establishes the change. | Verifier identifies the resulting state and scope. Delegate informs the recipient. |
| Failed | Terminal record or agreed check establishes termination without completion. Distinguish rejection before start from failure during execution. | Executor identifies the failed step and changes already made. Designated party decides how to proceed. |
| Outcome unverified | Confirmation missing, conflicting or unlinked to this operation | Report the last confirmed step, missing evidence, person responsible for inquiry or review and next notification condition. |

**Unverified describes the evidence and can coexist with known progress.** Submission may be confirmed while execution remains unverified. Even a confirmed failed attempt leaves the overall outcome open if another attempt could still complete the operation.

Observing the current state may suffice if the only question is whether it holds now. To attribute the change to this operation, rule out a preexisting state and other causes. The desired final state alone establishes neither prior authorization nor compliance throughout execution. Research on interactive agents also identifies limits of checking only the final state and response. [40]

## 5.2 Handle missing acknowledgments and partial execution

**Check the original operation before deciding whether to repeat it.** A caller timeout establishes only that confirmation did not arrive in time. Missing acknowledgment leaves execution open, and canceling the wait does not undo earlier effects. [37, 41] Specify who may use the original identifier to verify the outcome with the authority responsible for execution. Specify whether the evidence records submission, execution or current state. If the operation could still take effect, observing no change once cannot rule out duplication on retry.

**Reversibility concerns undoing effects. Idempotency concerns whether repetition has the same intended effect as one submission.** A reversible operation may take effect repeatedly. Check originator, intent, parameters, identifier and validity period against the idempotency guarantee. Identical parameters can represent different intentions. Notifications and downstream actions may lie outside the guarantee. [38, 42]

For external changes, consider an automatic retry within the original authorization only if the first operation had no effect and cannot take effect later, or if a verified idempotency guarantee covers all relevant effects. Suspend automatic retries while evidence is insufficient. For irreversible consequences, agree in advance on a verification deadline, who takes over if uncertainty persists and which dependent actions must pause. Assign retries under [Chapter II §1.2](../use/requests.md#12-distinguish-retries-revisions-and-new-requests).

**Report partial execution at the agreed unit of completion.** For independent items, identify each as unstarted, in progress, complete, failed or unverified. For all-or-nothing execution, seek evidence of a collective commit or rollback. Report externally visible partial changes even after compensation. Restoration alone cannot establish that no partial effect occurred. Batch specifications distinguish atomic updates from partial success and allow failures to be traced to the request. [43] Dependencies in [§2](lists.md#2-specify-how-many-results-to-deliver-and-how-they-relate) determine which completed items can be used alone.

## 5.3 Specify what the recipient receives without a full answer

**What can be asserted about the original question? Who owes the remaining work?** Selective prediction separates the decision to answer from performance on answered cases. Deferral research also considers the next decision maker's judgment. Human handoff research treats explicit transfer of responsibility as a separate coordination requirement. [44–46] Distinguish permission to abstain, initiation of referral and confirmed takeover.

**Identify the response before inferring task status.** For an error, supply a machine-readable type, affected step and possible next action. HTTP problem type identifiers can spare software the need to infer handling from prose. [47]

| Situation | What the recipient can establish | What else to communicate |
|---|---|---|
| Valid empty result | No item is due under the agreed scope and rules. | Evidence of absence. A search confined to supplied candidates supports a conclusion only about that set. |
| Partial completion | An identifiable part is available. | Coverage, gaps, parts usable now and who completes the rest |
| Authorized abstention | Under permitted conditions, the system withholds judgment on a specified question. | Scope, reason and any further handling and responsibility |
| Rejection | The receiving party explicitly declined the submission on grounds such as input, quota or authorization. | Step, basis, possibility of correction and resubmission, need for authorization or referral |
| Explicit technical failure | A party reports a failure at a step, or receiving software detects a parsing or validation error. | Reporter, step, known effects and who restores service or redelivers |
| Awaiting input | Identified information or permission is missing and work can resume once supplied. | Who supplies it, when to resume and what to do if it never arrives |
| Referral | Dispatch or actual takeover is documented. | Which occurred, content transferred, responsibility before and after transfer and destination of the final answer |
| No response | By the cutoff, the specified channel has received no result, status or error. | Observer records the gap. Name who follows up through an existing or alternative channel. Execution may remain unknown. |

Record who reported an error, when and what it covered. An intermediary's error leaves acceptance and execution at the destination to be checked. A parsing error can follow successful execution. The terms determine whether rejection ends the obligation. Count a withheld judgment as authorized abstention only if it meets the agreed conditions.

Several situations can apply at once. After abstention and referral for human review, report whether anyone has taken over, what remains usable during the wait and when or under what condition the recipient will hear more. Until takeover is confirmed, assign follow-up. If the system still owes a final result, referral alone cannot establish timely completion.

**No returned items** describes the observed response. Outstanding pages, incomplete coverage or a receipt without content preclude concluding that the search was exhaustive and found no match. [18, 19, 38]

In a conversation, distinguish the end of a message, conversation termination, execution stopping and task completion. The Agent2Agent protocol permits several tasks per context and separates waiting for input from termination. [48] If only conversation closure is known, preserve the last supported task status. Even when a timeout ends the wait under the terms, record unresolved effects separately.

Use [Chapter V §5](../conditions/review.md#5-check-whether-review-and-exception-handling-can-work-in-practice) to check whether the recipient can wait, supply further information, obtain a review or complete the action. [Chapter VI §1](../success/closure.md#1-determine-whether-a-response-is-valid-and-an-obligation-can-close) distinguishes response validity, closure of each obligation, fulfillment of the purpose and observability of the outcome. If delivery of a complete artifact closes the obligation, preserve delivery and closure while review is pending and mark which items still await a quality judgment.

## Sources

[18] Google. [Unreachable resources](https://google.aip.dev/217). AIP-217, unreachable scopes and partial results.

[19] Google. [Pagination](https://google.aip.dev/158). AIP-158, page size and end of collection.

[33] Saltzer JH, Reed DP, Clark DD (1984). [End-to-End Arguments in System Design](https://web.mit.edu/saltzer/www/publications/endtoend/endtoend.pdf). *ACM Transactions on Computer Systems*, 2(4), 277–288, delivery acknowledgment and duplicate messages.

[35] Garcia-Molina H, Salem K (1987). [Sagas](https://doi.org/10.1145/38713.38742). *ACM SIGMOD*, 249–259, compensating transactions and recovery.

[36] Microsoft (2026). [Compensating Transaction Pattern](https://learn.microsoft.com/en-us/azure/architecture/patterns/compensating-transaction). *Azure Architecture Center*, concurrent changes, failed compensation and human intervention.

[37] Birrell AD, Nelson BJ (1984). [Implementing Remote Procedure Calls](https://www.cs.cmu.edu/afs/cs/academic/class/15712-s19/www/papers/birrell84.pdf). *ACM Transactions on Computer Systems*, 2(1), 39–59, §3.1.

[38] Fielding R, Nottingham M, Reschke J (eds., 2022). [HTTP Semantics](https://www.rfc-editor.org/rfc/rfc9110.html). RFC 9110, §§9.2.2, 15.3.3 and 15.3.5.

[39] Google (2019). [Long-running operations](https://google.aip.dev/151). AIP-151, progress, results and errors.

[40] Yao S, Shinn N, Razavi P, Narasimhan K (2025). [τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains](https://proceedings.iclr.cc/paper_files/paper/2025/hash/1b126cc38b8638e07bef37e7b2bb72bf-Abstract-Conference.html). *ICLR*, §3, success criteria and their limits.

[41] gRPC Authors. [Core concepts, architecture and lifecycle](https://grpc.io/docs/what-is-grpc/core-concepts/). Termination and cancellation of remote procedure calls.

[42] Featonby M. [Making retries safe with idempotent APIs](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/). *Amazon Builders’ Library*, request intent, semantic equivalence and identifier lifetime.

[43] Google. [Batch methods: Update](https://google.aip.dev/234). AIP-234, atomic updates, partial success and identification of failed items.

[44] Geifman Y, El-Yaniv R (2017). [Selective Classification for Deep Neural Networks](https://proceedings.neurips.cc/paper_files/paper/2017/file/4a8423d5e91fda00bb7e46540e2b0cf1-Paper.pdf). *Advances in Neural Information Processing Systems*, 30, §2.

[45] Mozannar H, Sontag D (2020). [Consistent Estimators for Learning to Defer to an Expert](https://proceedings.mlr.press/v119/mozannar20b.html). *ICML*, PMLR 119, 7076–7087, §3.

[46] Patterson ES, Roth EM, Woods DD, et al. (2004). [Handoff strategies in settings with high consequences for failure: lessons for health care operations](https://doi.org/10.1093/intqhc/mzh026). *International Journal for Quality in Health Care*, 16(2), 125–132, Tables 2 and 3.

[47] Nottingham M, Wilde E, Dalal S (2023). [Problem Details for HTTP APIs](https://www.rfc-editor.org/rfc/rfc9457.html). RFC 9457, §§3.1.1 and 3.1.4.

[48] Agent2Agent Project. [Life of a Task](https://a2a-protocol.org/v1.0.1/topics/life-of-a-task/). *A2A Protocol*, v1.0.1, messages, context and task state.
