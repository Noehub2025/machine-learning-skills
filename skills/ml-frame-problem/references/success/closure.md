# 1. Determine whether a response is valid and an obligation can close

**When a request closes, which requirements can we confirm it met?**

Trace the applicable request through delivery, any required action and its consequences. A result may arrive on time but fail a quality check. Even a correct result can arrive too late to help. Judge each obligation separately.

| Question | What establishes the answer? | What still needs separate evidence? |
|---|---|---|
| Is the response valid? | The version the designated recipient received meets the necessary conditions for the authorized use. | Did the original commitment also require further content, another confirmation, or an external action? |
| Whose obligation has closed? | The responsible party has the agreed evidence of completion or meets another condition for closure. | Why did the obligation close? Who takes over which duties? What effects have already occurred? |
| Did the result serve its intended purpose? | The user had enough information to do the work when needed, and the final product met the agreed requirements. | How much effort did the work require in total? Who else experienced consequences? What changed relative to the reference? |
| What can we determine now? | Reliable evidence rules out every possibility that would change this particular judgment. | Can anyone still resolve the other questions? Did each party supply the required evidence on time? |

**State the rule before recording a conclusion as of a particular date.** For each requirement, identify the responsible party, the people or cases it covers, the unit of assessment, and the period. Say who decides, when, and on what evidence. Cite the version, clauses, and scope of any governing specification. Record external requirements, current settings, and observations separately. Measured performance can prompt reconsideration. Only an authorized party can confirm a change. Systems engineering distinguishes verifying individual delivery requirements from validating that the result meets users’ needs. Reassess the scope of earlier quality findings when the context of use changes. [1–3]

## 1.1 Start with the version the recipient actually received

Identify the result the recipient relied on to continue the work. If use had yet to begin, find out what the recipient could access at the time. Match delivery records to the request, the object, the time to which the result applies, and the version. If the content changed, establish when the replacement became available, when the earlier version ceased to be valid, and which decisions already relied on it. Generation, delivery, use, and revision each have their own timing and evidence. [4] Keeping only the latest version can make it impossible to establish whether the original decision had adequate support.

**Express validity as a set of verifiable conditions.** Identify required properties, acceptable differences, and defects that disqualify the result. Explain how to judge equivalence when several forms are acceptable. A commitment to supply one acceptable answer requires no exhaustive list of answers. If only the final state matters, different ways of reaching it may qualify. Restrictions on information sources, approval order, or intermediate external effects require a separate check of the process.

For a program that receives the response, check three things in order.

1. **Receipt.** Did the designated channel deliver a response that the recipient could link to this request? Receipt at an intermediate service establishes arrival only at that service.
2. **Readability.** Can the recipient parse the response under the specified schema, version, and validation settings? Check required fields, types, permitted values, and relationships between fields. Distinguish an absent field, a null value, an unknown value, a failure to detect an item, and a numeric zero. A schema may treat a format declaration as an annotation. Even when format checks are active, establish what they cover. [5]
3. **Meaning.** Can the content support the agreed decision? Check the object, period, units, precision, and permitted uses. If two states that require different decisions can produce the same visible content, the recipient cannot reliably distinguish them from that content alone.

**Can the reported precision support acceptance?** Distinguish the permitted range of the quantity from the rule for accepting it on the basis of a measurement. [6] If the rule applies to the original value, use [Chapter III §1.2](../delivery/meaning.md#12-choose-the-quantity-and-precision-the-next-step-requires) to find the set $\mathcal X$ of values compatible with the response, the rounding convention and other permitted information. If the set is empty, suspend the decision and check the records and rules for inconsistencies.

For a nonempty set and the requirement $x\ge x_0$, accept if every value qualifies, reject if none qualifies and leave the decision open otherwise. An authorized comparison of the original value with the threshold can settle this question if the recipient can verify the result and the applicable rule version. It need not provide enough precision for another calculation. The set describes rounding ambiguity. Display precision alone says nothing about statistical error.

## 1.2 Assess exception handling separately from the original delivery

Receipt alone proves a handoff only if the agreed terms say so. Even then the final result may still be due. Identify the event each recipient accepts, who now owes the result and whether the original clock continues. Ask the authorized owner about any disputed obligation. Until resolved, preserve the agreed duty and track each open request once.

Establish scope from the terms in force when the request arose. An upstream obligation remains on record if a downstream party refuses the request, an input is missing, or a quota runs out. If evidence shows that the request never qualified for inclusion, correct its eligibility under [Chapter II §1.2](../use/requests.md#12-distinguish-retries-revisions-and-new-requests) and retain the basis for the correction.

### Check the applicable event and any subsequent change of status

| What the recipient or handler observes | What would satisfy the requirements at this step? | How to assess the original delivery |
|---|---|---|
| Empty result | The agreed scope and stopping rule provide sufficient grounds to conclude that no required items remain. | An empty result can complete delivery when allowed. One empty page does not rule out results on later pages. |
| Explicit abstention | The conditions for abstention apply. The response states the scope, reason, and next destination as required. | If the terms permit abstention to end this response, record that reason for closure. Continue tracking any duty to reach a final disposition. |
| Explicit refusal to accept the request | Identify who refused, which input or authorization conditions applied, and whom they had to notify. | Determine whether the refusal complied and who still owes a correction, another submission, or a response. |
| Explicit technical failure | A traceable error report arrived, or evidence confirms a failure in parsing, execution, or another step. | Timely notice may satisfy the notification requirement. Check separately whether the result arrived and whether the operation took partial effect. |
| No response by the deadline | Evidence at the agreed observation point confirms that no content, status, or error message arrived in time. | Mark a required response overdue. If observation records are incomplete, record the evidence gap first. Neither finding rules out an external effect. |
| Reduced service, partial completion, or a wait for more information | The terms allowed this handling at the time. The response explains the basis, usable scope, remaining gaps, and next step. | Verify each completed part. A substitute can close the original obligation only when the terms expressly permit substitution. |
| Stop at a resource limit | Work stopped before exceeding the limit. Check consumption still in progress and resources still reserved. | Record compliance with the limit separately. For outstanding duties, check whether any authorized route can finish in time. |
| Referral | Distinguish dispatch, receipt, and acceptance of responsibility by an authorized party. Obtain the agreed evidence of handover. | Close the handover and final response obligations separately. Apply the existing terms to determine whether the original deadline still holds. |
| Explicit cancellation or withdrawal | Verify authority, scope, effective time, and notification recipients. | Report requests closed by cancellation separately. Withdrawing one version may leave the assignment in force. Trace effects that have already occurred. |

A request may pass through several of these states. Preserve the events in order and count each obligation once at the end of the period. After a stop at a resource limit, an authorized referral may lead to timely completion. The original route stopped, the referral complied, and the final delivery succeeded.

**May the system use an input it can still read?** Check the observation time, time of use, and maximum permitted age under [Chapter V §1.2](../conditions/information.md#12-reconstruct-the-version-available-at-the-time), including whether equality at the limit is acceptable. If the input is too old, check the alternatives in [Chapter V §5.2](../conditions/review.md#52-test-alternatives-under-the-conditions-that-blocked-the-original-route). For each missing, late, or stale input, establish which conclusions still have support, which may appear only in a preview, and which uses must stop. Where the terms permit only a preview labeled with the observation time, that label may qualify the preview while the full answer remains due. If a substitute can fulfill the original obligation, check its quality and timeliness against the terms for substitution. Reusing a previous result supplies no evidence of fresh verification.

## 1.3 Identify what delegated execution must establish

Acceptance of a request, completion, and confirmation can each be a separate commitment. In the Hypertext Transfer Protocol (HTTP), a 202 response indicates acceptance for processing. Processing may never occur. An identifier for a long-running operation permits a status check. Once the operation ends, distinguish success from failure. [7, 8]

If the commitment extends only to submitting an application on someone’s behalf, acceptable proof of submission may close that step. A commitment to change an external state requires evidence from the authority that records the state. Check the target, actual scope, and effective time. If the operation may take effect only once, check for duplicate effects. While the outcome is unknown, name the person responsible for verification, the next check, and any operations that must remain on hold to prevent repetition.

**What does the final state establish about the process?** If any permitted final state suffices, acceptance need not require reproducing a reference sequence of actions. Other terms require more evidence.

- For prior approval, match the approved object, version, and scope to the action and verify the order of events.
- If the entire set must take effect at once, obtain a common record of that event or equivalent evidence covering the set.
- If partial states must remain invisible to outsiders, check which versions were visible throughout the interval. If the restriction concerns only the use of unconfirmed partial results, check actual use. Lack of use establishes neither invisibility nor simultaneous execution.

Research on agent evaluation shows how inspecting only the final data state and response can miss actions taken without prior permission. Engineering evaluations also distinguish execution records, the system’s own account, and outcomes that an observer can verify in the environment. [9, 10]

If a prohibited external effect occurred, record the violation and its scope. A compensating action has its own completion criteria and may fail or restore only part of the previous state. [11] Identify who must notify affected parties, correct the problem, address residual effects, and confirm completion of the remedy, and when. If key process records are missing, the final state alone will often leave both compliance and violation unproven. Assess any separate duty to retain or supply records on time.

## Sources

[1] NASA (2017). [NASA Systems Engineering Handbook](https://www.nasa.gov/reference/system-engineering-handbook-appendix/). NASA/SP-2016-6105 Rev 2, Appendices D and E.

[2] ISO/IEC (2023). [Systems and software engineering — Systems and software Quality Requirements and Evaluation (SQuaRE) — Quality-in-use model](https://www.iso.org/standard/78177.html). ISO/IEC 25019:2023, Public abstract and scope.

[3] National Institute of Standards and Technology (2023). [Artificial Intelligence Risk Management Framework (AI RMF 1.0)](https://doi.org/10.6028/NIST.AI.100-1). NIST AI 100-1, MEASURE 2.1, 2.3, and 2.4 and MANAGE 2.4 and 4.1.

[4] W3C (2013). [PROV-DM: The PROV Data Model](https://www.w3.org/TR/prov-dm/). *W3C Recommendation*, Generation, usage, invalidation, and revision.

[5] Wright A, Andrews H, Hutton B (eds., 2022). [JSON Schema Validation: A Vocabulary for Structural Validation of JSON](https://json-schema.org/draft/2020-12/json-schema-validation). *JSON Schema Draft 2020-12*, draft-bhutton-json-schema-validation-01, §§6.5.3, 7.2.1, and 7.2.2.

[6] Joint Committee for Guides in Metrology (2012). [Evaluation of measurement data — The role of measurement uncertainty in conformity assessment](https://doi.org/10.59161/JCGM106-2012). JCGM 106:2012, §§8.1–8.3.

[7] Fielding R, Nottingham M, Reschke J (eds., 2022). [HTTP Semantics](https://www.rfc-editor.org/rfc/rfc9110.html#section-15.3.3). *RFC 9110*, STD 97, §15.3.3.

[8] Google (2019). [Long-running operations](https://google.aip.dev/151). *API Improvement Proposals*, AIP-151, “Guidance,” “Expiration,” and “Errors.”

[9] Yao S, Shinn N, Razavi P, Narasimhan K (2025). [τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains](https://proceedings.iclr.cc/paper_files/paper/2025/hash/1b126cc38b8638e07bef37e7b2bb72bf-Abstract-Conference.html). *ICLR*, §3 on success criteria and their limitations.

[10] Grace M, Hadfield J, Olivares R, De Jonghe J (2026). [Demystifying evals for AI agents](https://www.anthropic.com/research/demystifying-evals-for-ai-agents). *Anthropic Engineering*, “The structure of an evaluation” and “Design the eval harness and graders.”

[11] Microsoft (2026). [Compensating Transaction Pattern](https://learn.microsoft.com/en-us/azure/architecture/patterns/compensating-transaction). *Azure Architecture Center*, “Solution” and “Problems and considerations.”
