# 1. Establish when a request arises

**What event creates a delivery obligation? Who uses the result, when do they use it and who bears the consequences?**

Choose one intended use. Identify the work required by the governing terms and the current process. If the system missed a delivery, what would the recipient lack? Trace that work back to its trigger and forward to the people who use the result or experience its consequences. A scheduled decision or a change of state can require a response even when nobody submits a request. [1, 2]

A **request** is a single delivery obligation that must be fulfilled in its own right. One request can concern several objects and require multiple computations. The obligation can arise even if the system never responds. Distinct requests can be statistically dependent.

| Decision | Question the definition must settle |
|---|---|
| Request boundary | When the same object reappears, is this a new request, an update to an existing request or outside scope? |
| Relationships between units | Which records belong to one request? Which requests contribute to a common decision or outcome? |
| Time | What period does the answer describe? When is the last opportunity to change the work? |
| Scope | Which objects, recipients and settings does the obligation cover? Where is evidence missing? |

Preserve the units and conditions of an existing formal definition. Refine it only where interpretations would change delivery, cost or the judgment of benefit. For a single disputed boundary, use the corresponding section directly.

## 1.1 Derive the trigger from the delivery obligation

Express the intended use in a verifiable statement.

> When [event] occurs and [eligibility conditions] hold, [recipient] must receive a result about [object or set of objects] to perform [work] at [time of use].

A submission, the arrival of a specified time or entry into a state requiring attention can trigger a request. First establish what entitles the recipient to a result. Then identify evidence of that event. Logging only model calls loses work dropped, blocked or referred before invocation. Service reliability practice distinguishes the definition of an indicator from the point of observation because different points expose different failures. [3]

**Distinguish entering a state from remaining in it.** A single response on entry requires rules for exit and renewed eligibility on reentry. If delivery must recur at specified times while the state persists, each eligible time creates a request. Faster internal polling increases only the number of checks under unchanged terms. Studies of repeated prediction and time origins make related distinctions between first, continuing and recurrent eligibility. [4, 5]

Specify **when the facts determining eligibility must hold**. Later verification may establish earlier eligibility. Using facts created only by delivery, action or feedback to decide retrospectively who was owed service can exclude requests affected by the original process. If eligibility must be verified before service begins, distinguish duties during verification from the event that starts the subsequent obligation. [5, 6]

Classify candidate records as confirmed eligible, confirmed ineligible or unresolved. Establish the assumptions for each bound on the request count.

- **Lower bound.** The confirmed count is a lower bound if every included request qualifies and each is counted once. Correct false inclusions and duplicates before recomputing.
- **Upper bound.** Add the unresolved record count if, in addition, records cover all potentially eligible requests, exclusions are correct and each unresolved record can add at most one request. Investigate missing triggers, questionable exclusions and records that may cover several requests before using this bound.

## 1.2 Distinguish retries, revisions and new requests

**Could the first delivery satisfy the later requirement? Would failure to supply the later result leave a separate obligation unmet?** When the old content expires, distinguish replacing it from making an additional delivery. Identical content due at two distinct times may constitute two obligations.

| Change | Retain the original request when | Reconsider when |
|---|---|---|
| Resubmission or retry after timeout | The recipient still awaits the original result. Retain each attempt and its cost. | Count a new request for a separate delivery obligation. Leave intent unresolved if evidence is missing. |
| Revision or supplementary material | A new version supersedes the old and only one delivery is due. | Both versions must be delivered, or the revision triggers another mandatory review. |
| Withdrawal or cancellation | The request already arose. Record when it ends and any remaining duties and costs. | Correct eligibility if the request never qualified. If only a call was canceled, check whether the obligation persists. |
| Repeated access or reuse | Someone retrieves the same result after fulfillment. | Someone must reconfirm validity at a later time, or a different use requires another delivery. |
| Batch submission or subdivision | Only transport or computation changes. Retain the original count. | Count each independently owed item separately. For a single joint commitment, count one request and record its objects. |

Confirm the rules against the terms of use. Interface idempotency constrains the intended server-side effect of a repeated operation. Multiple log entries remain possible. Identical parameters can express different intentions, and canceling a call may leave earlier changes intact. Support for partial batch success helps locate failures. The applicable service terms establish the external obligation. [7–10]

When duplicates are uncertain, look for evidence linking the trigger to fulfillment, such as an identifier confirmed by the originator, revision history and status records. Check who assigns identifiers, where they are unique and whether retries reuse them. Many combinations of first attempts and retries can produce the same call count. Report the known processing volume, the unresolved demand and the missing linkage. Proximity in time and a common object alone do not justify merging requests. [8, 11]

**Conversations and agents.** Determine whether every turn promises an independently acceptable response. For a single final delivery, assign clarifications, additional material, tool calls and retries to the original request. If each turn also carries a duty, report fulfillment by turn and by entire task separately. Never add the two counts into one denominator. Apply agreed withdrawal or timeout rules when the user falls silent. A request awaiting information remains open without grounds for closure. The end of a conversation supplies no evidence of success. One context can contain several tasks. A task can also wait for input without terminating. [37]

## 1.3 Fix the denominator and separate arrivals, processing and closure

For benefit per request, ordinarily assign the obligation to the period when it first arises. Unfinished requests retain their original period. Preserve any official count based on acceptance or delivery period as well. Delivery counts omit requests that never receive a result. [3, 12]

Let $P$ be the accounting period and $N_P$ the number of eligible requests first arising in it. Retain unanswered, referred, pending and subsequently canceled requests in this cohort. Record their later status separately.

For a comparison of the same eligible requests, each with equal weight, use $N_P>0$ as the denominator in [Chapter I §4.2](../value/comparison.md#42-establish-the-minimum-worthwhile-improvement) for the fractions helped and harmed, mean net improvement and the fixed cost difference per request. Include requests with no gain. Compute mean gains and losses within the respective affected groups. An empty group contributes zero. If requests split or merge, or the process changes who requests service, first align the populations and units under [Chapter VIII §§3.1–3.2](../alternatives/population.md#31-map-the-original-obligations-before-choosing-a-unit-of-comparison). For equal weight per object, use [§2.2](units.md#22-decide-whether-requests-or-objects-should-carry-equal-weight). When $N_P=0$, averages per request are undefined. Record fixed expenditures incurred nevertheless.

**Separate workload from cost across periods.** Include work on prior backlogs in staff and computing resources used during the current period. To estimate mean cost for new requests, attribute processing, review and rework to their cohort and assign the cohort its share of fixed costs under the agreed accounting rule. Spread that share over all eligible requests when reporting cost per request. Check that the shares across all cohorts reconcile to the total. Identify future costs as estimates or pending observations. Dividing all current expenditure by new arrivals can import prior costs and omit subsequent expenses for these requests.

**Reconcile counts across periods.** Fix the scope of responsibility. When the system still owes a final result, referral changes the handler without closing or creating a request for the system as a whole. When the obligation ends at handoff, use [Chapter VI §1.2](../success/closure.md#12-assess-exception-handling-separately-from-the-original-delivery) to establish completion.

Classify each request as open or closed at each instant. In the absence of mergers, splits or historical corrections during the period, the transitions must satisfy

$$
B_1=B_0+A_P+R_P-C_P.
$$

Here $B_0$ and $B_1$ count open requests at the beginning and end. $A_P$ counts requests first entering this scope during $P$. For all external obligations grouped by inception, $A_P=N_P$. Count each reopening in $R_P$ and each closure in $C_P$.

Every transition from closed to open counts as a reopening and the reverse as a closure. An immediately completed request has one entry and one exit. A cancellation that ends the obligation counts as an exit with a distinct reason. Closure counts alone cannot establish successful delivery.

Recompute affected periods under the same rule after historical corrections. The identity tests consistency of transitions only. Entirely missing requests can leave it balanced. With response logs alone, seek independent evidence at the trigger and ask data audit to establish the extent of omissions. [3]

## 1.4 Separate a change in response rate from a change in scope

For a fixed eligible cohort, specify a cutoff and the criteria for a direct answer. Divide the number of requests answered directly by the system by the cohort size. Count repeated answers once per request. The rate is undefined for an empty cohort.

Quality among answered requests, the direct response rate and final outcomes including referrals describe different populations or events. Answering easier requests can raise mean quality among those answered while leaving the benefit to the original population uncertain. Mean quality among direct answers is undefined if there are none. [13, 14]

| Observed change | What to retain or reassess |
|---|---|
| Only the choice of whom to answer directly changes. | Retain $N_P$. Reassess referrals, reviews, incomplete work and rework. |
| Only logging location or retry behavior changes. | Check omissions, duplicates and processing volume. Preserve uncertainty about demand where evidence is insufficient. |
| Volume or mix changes under unchanged eligibility rules. | Record counts and composition by period. Recalculate fixed cost allocation and revisit the benefit hypothesis in [Chapter I §4.2](../value/comparison.md#42-establish-the-minimum-worthwhile-improvement). |
| Recipients, eligibility or opportunities to request service change. | In [Chapter VIII §3.2](../alternatives/population.md#32-distinguish-changes-in-answers-eligibility-and-opportunities-to-request-service), trace exclusions, new entrants and displaced work from the original population. Report outcomes under both scopes. |

The process can affect the denominator. If convenience or user experience changes who initiates requests, report what each process actually handles and identify the population originally intended to benefit. Comparing incoming requests alone confounds service effects with changes in composition. Apply the trigger even when a person never asks explicitly. If improving access for people still unserved is part of the outcome, define that population and its opportunities to obtain service separately. [15, 16]

## Sources

[1] National Institute of Standards and Technology (2023). [Artificial Intelligence Risk Management Framework (AI RMF 1.0)](https://doi.org/10.6028/NIST.AI.100-1). NIST AI 100-1, MAP 1.1, 3.3 and 5.1.

[2] Microsoft (2022). [Responsible AI Impact Assessment Template](https://blogs.microsoft.com/wp-content/uploads/prod/sites/5/2022/06/Microsoft-RAI-Impact-Assessment-Template.pdf). Sections 1.6, 1.8 and 2.2–2.4.

[3] Thurgood S, Ferguson D, Hidalgo A, Beyer B (2018). [Implementing SLOs](https://sre.google/workbook/implementing-slos/). *The Site Reliability Workbook*, Chapter 2, indicator specification and implementation.

[4] Davis SE, Matheny ME, Balu S, Sendak MP (2024). [A framework for understanding label leakage in machine learning for health care](https://doi.org/10.1093/jamia/ocad178). *Journal of the American Medical Informatics Association*, 31(1), 274–280, Table 1.

[5] Hernán MA, Robins JM (2016). [Using Big Data to Emulate a Target Trial When a Randomized Trial Is Not Available](https://doi.org/10.1093/aje/kwv254). *American Journal of Epidemiology*, 183(8), 758–764, time zero and repeated eligibility.

[6] Wei D (2021). [Decision-Making Under Selective Labels: Optimal Finite-Domain Policies and Beyond](https://proceedings.mlr.press/v139/wei21a.html). *ICML*, PMLR 139, §2.

[7] Fielding R, Nottingham M, Reschke J (eds., 2022). [HTTP Semantics](https://www.rfc-editor.org/rfc/rfc9110.html#section-9.2.2). RFC 9110, §9.2.2.

[8] Featonby M. [Making retries safe with idempotent APIs](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/). *Amazon Builders’ Library*, request intent, late retries and semantic equivalence.

[9] gRPC Authors. [Core concepts, architecture and lifecycle](https://grpc.io/docs/what-is-grpc/core-concepts/). Termination and cancellation of remote calls.

[10] Google. [Batch methods: Update](https://google.aip.dev/234). AIP-234, atomic updates and partial success.

[11] Ding S, Koole G, van der Mei RD (2015). [On the estimation of the true demand in call centers with redials and reconnects](https://doi.org/10.1016/j.ejor.2015.04.018). *European Journal of Operational Research*, 246(1), 250–262.

[12] Akidau T, Bradshaw R, Chambers C, et al. (2015). [The Dataflow Model: A Practical Approach to Balancing Correctness, Latency, and Cost in Massive-Scale, Unbounded, Out-of-Order Data Processing](https://www.vldb.org/pvldb/vol8/p1792-Akidau.pdf). *Proceedings of the VLDB Endowment*, 8(12), 1792–1803, §§1.3 and 2.3.

[13] Geifman Y, El-Yaniv R (2017). [Selective Classification for Deep Neural Networks](https://proceedings.neurips.cc/paper_files/paper/2017/file/4a8423d5e91fda00bb7e46540e2b0cf1-Paper.pdf). *Advances in Neural Information Processing Systems*, 30, §2.

[14] Mozannar H, Sontag D (2020). [Consistent Estimators for Learning to Defer to an Expert](https://proceedings.mlr.press/v119/mozannar20b.html). *ICML*, PMLR 119, 7076–7087, equation (1).

[15] Dmitriev P, Gupta S, Kim DW, Vaz G (2017). [A Dirty Dozen: Twelve Common Metric Interpretation Pitfalls in Online Controlled Experiments](https://www.microsoft.com/en-us/research/wp-content/uploads/2020/08/2017-08-KDDMetricInterpretationPitfalls.pdf). *KDD*, 1427–1436, §§5.1 and 5.2.

[16] Hashimoto TB, Srivastava M, Namkoong H, Liang P (2018). [Fairness Without Demographics in Repeated Loss Minimization](https://proceedings.mlr.press/v80/hashimoto18a.html). *ICML*, PMLR 80, §2, Definition 1.

[37] Agent2Agent Project. [Life of a Task](https://a2a-protocol.org/v1.0.1/topics/life-of-a-task/). *A2A Protocol*, v1.0.1, conversation context, tasks and state transitions.
