# 1. Distinguish shared task definitions from separate obligations

**When a result is late, what must wait, what can proceed, and who still owes what to whom?**

Two results may be prepared separately and assessed together. A single delivery may require one person to verify the material before another approves the action. When earlier work stalls, identify what the recipient intends to do next. Which missing evidence would prevent completion of that step or leave the recipient without authority to proceed?

A **task** is a class of work governed by the same requirements. Its definition specifies who must deliver what to whom, under what conditions, for what purpose, and what counts as completion. A **request** is one delivery obligation that must be fulfilled separately. A **step** is an activity that helps fulfill an obligation or use a result. One step can serve several requests, and one request may involve several steps. Requirements engineering distinguishes external outcomes, assumptions about the environment of use, and behavior the system can control. Coordination theory further distinguishes the transfer of results, the sharing of resources, and the coordination needed for a joint product. [1–4]

Start with the [use specification in Chapter II §5.1](../use/terms.md#51-specify-six-conditions-for-each-use). If several uses emerge, compare them in §1 before specifying a common result. Where a [delivery specification in Chapter III §6.1](../delivery/terms.md#61-add-only-conditions-that-affect-use) already exists, reuse the settled terms. For a local dispute, find the condition that would change the decision.

| Open question | First check | Finding to retain |
|---|---|---|
| How many tasks need definitions? | Hold the object and time fixed and vary the use. Then fix the use and change the object or request. | Which requirements can be shared and which obligations require separate fulfillment (§1). |
| Is earlier work necessary? | Remove its result and identify any remaining legitimate basis for completing the next step. | Which step depends on which result and which results simply need joint acceptance ([§2](prerequisites.md#2-work-back-from-the-next-action-to-its-prerequisites)). |
| Only part of a result has arrived. | Name the proposed first action. Could the remaining material undermine its basis? | What can start now and when a final decision is permissible ([§3](readiness.md#3-determine-what-can-proceed-with-incomplete-results)). |
| Can another party take over when one is blocked? | Keep the obstacle in place and check the other party’s authority, resources, and existing commitments. | Which duties transfer and which remain with the original party ([§4](handover.md#4-distinguish-joint-acceptance-shared-resources-and-transfer-of-responsibility)). |
| A previous result has been replaced or withdrawn. | Trace work that will use, has used, or may have used the earlier version. | Which findings need review and where the evidence justifies stopping ([§5](impacts.md#5-decide-how-far-to-trace-the-effects-of-a-change)). |

## 1.1 Compare uses before sharing a definition

Ask what each recipient must be able to do and when. If the second use has its own delivery duty even when the first succeeds, define both uses. Otherwise distinguish a different request from an internal step. A new computation alone leaves the commitment unchanged. Use §1.2 only to check whether one output can supply another. [5–7]

**Hold the object, reference time, and available information fixed. Change only the use.** Check the following differences. Separate terms are necessary when a difference affects the question, permitted actions, responsibility for completion, or basis for judgment.

| What to compare | How to identify a consequential difference |
|---|---|
| Quantity or fact requested | Can both parties use one possible result with the same interpretation? Distinguish different target periods, conditions, units, and assumed courses of action even if the numbers coincide. |
| Content sufficient for use | Supply only the common part. If one party still lacks precision, supporting evidence, a complete set, or confirmation of execution, identify what is missing and why it matters. |
| Timing and validity | Check the result at both permitted times of use. Is the earlier content still valid at the later time? Is an update or renewed confirmation due? |
| Authority and responsibility | After delivery, suppose no one acts again. Who still owes a decision, must put it into effect, or must establish that it took effect? |
| Quality and closure | Consider a delivery that just meets one set of requirements. Can the other obligation close on the same grounds? Reverse the check to find conditions sufficient for only one party. |

**Then fix the use and vary the request.** Reuse the task definition if the same rule specifies what is due and when the obligation closes for another object, batch, or reference time. If only an agreed branch changes, specify its trigger, permitted substitute, and conditions for returning to the normal process. A referral that leaves the question unchanged can retain the task definition while recording the duties of the party taking over.

When a different use materially changes the question, the result on which the user acts, or responsibility for completion, define separate tasks and reference shared terms. When two recipients have identical requirements but each has a right to a copy, use one definition and fulfill each obligation separately. When the commitment covers a single result that must meet several conditions, retain that joint commitment and check compatibility. Giving it two task names cannot resolve a conflict.

**The two checks answer different questions.** To share a definition, determine whether the same requirements apply repeatedly. To identify a separate obligation, ask what one party is still owed after another has received the result. If the evidence leaves both interpretations open, ask the authorized party to decide a case that clearly distinguishes them. After receiving only a verified value, for instance, is the commissioning party still entitled to have the corresponding action carried out?

## 1.2 How far can two uses share a forecast?

Start with the meaning of the output in [Chapter III §1](../delivery/meaning.md#1-make-the-result-interpretable). **Can the recipient recover the answer for the second use from the existing result and other information they may hold?** If so, check permissions, timeliness, and delivery obligations. If recovery fails, identify the missing distinction. Two checks help establish sufficiency.

- **Find two situations compatible with the delivery.** Hold the second recipient’s other available information fixed. If the first recipient sees exactly the same result in both situations but the second must give different answers, the result alone cannot guarantee completion of the second task. With error tolerances, check that the two sets of acceptable answers are disjoint.
- **Give an explicit recovery rule.** If recovery is possible in every permitted situation, specify the version, precision, and additional conditions it requires. Agreement on a tested sample supports only a claim about that sample. When several answers can qualify, find for each visible result one answer acceptable in *all* situations compatible with it. Failure to find a contradictory pair cannot replace this check.

A recipient may rank event probabilities for the same event and period if precision and the tie rule permit. To check whether a ranking can also support a probability threshold, use [Chapter III §1.3](../delivery/meaning.md#13-decide-when-to-require-probabilities-intervals-or-a-joint-distribution). For ranking by net benefit of action, check effects and costs under [Chapter IV §4.2](../actions/allocation.md#42-when-can-risk-determine-who-receives-an-action). The probabilities may contain neither.

A conditional mean also leaves conditional quantiles undetermined in general. Given the same information, the conditional mean of a finite sum of integrable quantities equals the sum of their conditional means. If a second use requires a high quantile of an individual component, specify that target separately. Full conditional distributions for the components may support both uses if they have sufficient precision and use the same conditioning information. Keep the quantities and their assessment rules distinct. [8]

**Reuse can work in only one direction.** A richer result may yield a simpler answer even when recovery in reverse is impossible. Check access to the richer result. If the extra content cannot be disclosed to the recipient, identify who will extract the permitted part before delivery. A common source grants no additional access rights.

## 1.3 Which omission would leave a separate obligation outstanding?

Verify the trigger under [Chapter II §1.1](../use/requests.md#11-derive-the-trigger-from-the-delivery-obligation) and [Chapter II §1.2](../use/requests.md#12-distinguish-retries-revisions-and-new-requests). For each possible delivery, ask **if every other commitment were met, who could still require whom to supply this missing item, and what evidence would close the obligation?** Research on service commitments represents the responsible party, counterpart, trigger, and required outcome separately. It also distinguishes creation, delegation, fulfillment, and cancellation of commitments. [9]

If omitting the earlier result would necessarily prevent the later one, the assumption that everything else proceeds normally is untenable. Ask two further questions. Would cancellation of the later obligation leave the earlier delivery due? If the earlier work succeeds and the later work fails, can the earlier obligation close on its own evidence? Use these questions to locate the basis for responsibility. Apply any agreed terms for joint delivery or linked cancellation. If neither separate duties nor joint closure are explicit, retain both interpretations. Specify how they change the compliance judgment and seek confirmation from the responsible party.

| Relationship between activities | How to record requests and tasks |
|---|---|
| The same task requires delivery at several agreed times. | Count separate requests when each has its own trigger and completion requirement. An increase in internal refresh frequency alone calls for a workload check. |
| One result goes to several recipients. | If each must receive it, retain the duty to redeliver to anyone missed. If publication once at a designated shared location suffices, verify that publication and check actual availability to each party separately. |
| Several fields, steps, or deadlines together define a satisfactory delivery. | Check gaps individually and retain the original request. Timely visibility of the first section may simply be one condition. A separate commitment to a usable interim result calls for its own trigger and closure check. |
| A retry, correction, or remedy occurs. | Keep the original request when filling a gap in the original obligation. For a separately triggered decision, correction notice, or remedy, link it to that request and establish each duty. |
| One batch supports forecasting, review, and delegated execution. | Define each question. A judgment used only to produce a final result is an internal means. If the provider separately promises a judgment or execution, specify delivery and authority for each. |

Another system can be the recipient. What counts as internal depends on **the scope of responsibility under discussion**. Providing a separately assessable result to another system may be a formal task for the supplier. From the end user’s perspective, it may remain one internal step in a request. Record how the two levels correspond. Exclude supplier call counts from the end-user request count.

## 1.4 Check learning objectives and execution records for omissions

Multitask learning can use related auxiliary objectives to improve a shared representation. Candidate generation and ranking may also be learned separately to deliver one list. Training signals, model outputs, and external deliveries each have their own units. [10, 11] For every intermediate result, consider a different implementation meeting all external requirements. Would the recipient still be missing that result? If a candidate set, source evidence, or independent review record is still due, restore it to the delivery specification. Solution design determines how to combine the models.

**Start with obligations in a multi-turn interaction too.** A conversation may contain several assignments. Additional input after an interruption may continue the original assignment. The Agent2Agent (A2A) protocol permits several tasks in one context, and a follow-up message can refer to an existing task. A protocol task identifier helps link records. After the protocol interaction ends, separately verify any promised external actions, checks on their results, and notifications. [12]

Trace one request forward to its attempts and one batch operation back to the requests it served. Identical parameters may reflect separate intentions. A repeated message may simply seek the result of the first operation. Check the initiator, intent, scope of the identifier, and original response. Batching, retries, and shared results create many-to-many relationships. Assigning each event to a single object can hide links. Copying a shared event into every request and then summing the copies overcounts it. [13–15]

Keep the original inclusion rule for expected requests with no processing record. For an unlinked record, distinguish possible changes to the number of requests, the amount of processing, and the number of times an external action took effect. Each requires different evidence.

## Sources

[1] Zave P, Jackson M (1997). [Four Dark Corners of Requirements Engineering](https://doi.org/10.1145/237432.237434). *ACM Transactions on Software Engineering and Methodology*, 6(1), 1–30, §3.

[2] NASA (2017). [NASA Systems Engineering Handbook](https://www.nasa.gov/reference/4-0-system-design-processes/). NASA/SP-2016-6105 Rev 2, §§4.1–4.3.

[3] Malone TW, Crowston K (1994). [The Interdisciplinary Study of Coordination](https://doi.org/10.1145/174666.174668). *ACM Computing Surveys*, 26(1), 87–119, Table 1.

[4] Malone TW, Crowston K, Lee J, et al. (1999). [Tools for Inventing Organizations: Toward a Handbook of Organizational Processes](https://doi.org/10.1287/mnsc.45.3.425). *Management Science*, 45(3), 425–443, Table 1 and the discussion of dependencies.

[5] Passi S, Barocas S (2019). [Problem Formulation and Fairness](https://doi.org/10.1145/3287560.3287567). *FAT\* ’19*, problem formulation, goals, and proxies.

[6] Google PAIR. [User Needs + Defining Success](https://pair.withgoogle.com/guidebook-v2/chapter/user-needs/). *People + AI Guidebook*, “Map existing workflows” and “Assess automation vs. augmentation.”

[7] Parasuraman R, Sheridan TB, Wickens CD (2000). [A Model for Types and Levels of Human Interaction with Automation](https://doi.org/10.1109/3468.844354). *IEEE Transactions on Systems, Man, and Cybernetics – Part A: Systems and Humans*, 30(3), 286–297.

[8] Gneiting T (2011). [Making and Evaluating Point Forecasts](https://doi.org/10.1198/jasa.2011.r10138). *Journal of the American Statistical Association*, 106(494), 746–762, §§3.1 and 3.3.

[9] Kalia AK, Motahari-Nezhad HR, Bartolini C, et al. (2013). [Monitoring Commitments in People-Driven Service Engagements](https://doi.org/10.1109/SCC.2013.62). *IEEE SCC*, 160–167, §II.

[10] Caruana R (1997). [Multitask Learning](https://doi.org/10.1023/A:1007379606734). *Machine Learning*, 28, 41–75.

[11] Covington P, Adams J, Sargin E (2016). [Deep Neural Networks for YouTube Recommendations](https://research.google/pubs/deep-neural-networks-for-youtube-recommendations/). *RecSys*, division of work between candidate generation and ranking.

[12] Agent2Agent Project. [Life of a Task](https://a2a-protocol.org/v1.0.1/topics/life-of-a-task/). *A2A Protocol*, v1.0.1, contexts, task identifiers, and follow-up interactions.

[13] Featonby M. [Making retries safe with idempotent APIs](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/). *Amazon Builders’ Library*, late requests and request intent.

[14] van der Aalst WMP (2019). [Object-Centric Process Mining: Dealing with Divergence and Convergence in Event Data](https://doi.org/10.1007/978-3-030-30446-1_1). *Software Engineering and Formal Methods*, 3–25.

[15] OpenTelemetry Authors. [Overview](https://opentelemetry.io/docs/specs/otel/overview/). *OpenTelemetry Specification*, “Links between spans.”
