# 1. Decide which requirements warrant reconsideration

**For the same purpose, whose work could improve if the delivery requirements changed? What would improve, and who would bear the cost?**

Replacing a single recommendation with a list of options leaves the recipient with a choice the system used to make. If the recipient has information that distinguishes the options and time to check them, this division of work may improve the final decision. If the recipient can read only the first item, including the right answer somewhere on the list may do little good. Even when both deliveries meet their respective requirements, compare what the recipient ultimately accomplishes.

A **problem formulation** specifies who must deliver what to whom, under which conditions, how the recipient may use the result, which consequences must be avoided, and what evidence establishes fulfillment. The **current formulation** comprises the requirements still in force. **Current practice** describes what actually happens. The two may differ. An **alternative formulation** identifies which terms would change and which would remain in force.

Start with the intended outcome. Even when a feasible approach exists, it is worth asking whether some work could be eliminated or whether the party with decisive information could make a better choice. Decision analysis uses objectives to generate alternatives. Requirements engineering translates goals into responsibilities that different parties can fulfill. Empirical studies and engineering guides on problem framing in machine learning show how readily available labels, convenient metrics, and existing technical capabilities can influence which question a team chooses to answer. [1–4]

| Decision | First check | Where to reach a judgment |
|---|---|---|
| Should the requirements change? | Apply the current and proposed terms to the same delivery history. | §1 distinguishes a change in practice, measurement, or commitment. |
| Could a different delivery serve the purpose better? | Find a step the recipient still cannot complete. Who has the information, time, and authority to help? | [§2](options.md#2-develop-alternatives-from-the-work-the-recipient-still-has-to-do) develops alternatives worth comparing. |
| How can two formulations be compared when each meets its own standard? | Align obligations, affected parties, observation periods, and criteria. Include people who received no answer or never entered the new process. | [§3](population.md#3-compare-different-delivery-obligations-for-the-same-use) identifies comparable outcomes and remaining gaps. |
| Do old records still apply after a change in waiting, review, or allocation rules? | Reconstruct the choices available at the time, shared resource use, and observable consequences. | [§4](use.md#4-compare-choices-using-the-information-available-at-the-time-and-the-opportunities-that-remain) limits the use of earlier evidence. |
| Is a switch worthwhile, and when should it take effect? | Compare the strongest feasible alternative. Account separately for the work of switching and for outstanding obligations. | [§§5–6](choice.md#5-decide-whether-a-change-is-worthwhile-and-when-to-switch) support a conditional recommendation and identify decisions requiring approval. |

Where available, reuse the benefit hypothesis in [Chapter I §5](../value/hypothesis.md#5-state-a-testable-hypothesis-about-the-benefit), the use specification in [Chapter II §5.1](../use/terms.md#51-specify-six-conditions-for-each-use), and the handoff record in [Chapter VII §6.1](../tasks/terms.md#61-leave-a-record-another-reader-can-use-to-continue). Revisit only the parts affected by the change.

## 1.1 Identify the outcome to preserve and the means that could change

Temporarily set aside model names, database tables, and interface formats in the current requirements. Describe the work the recipient must accomplish. Then restore each restriction in turn and ask **who would lose what if it were removed, or which explicit rule would be violated**. This inquiry identifies the source of a restriction. It grants no authority to remove it. Systems engineering distinguishes mandatory decision criteria from desirable attributes. Change control distinguishes revising a general rule from approving an individual exception. [5, 6]

| Source of the restriction | How to recognize it | How to handle it in the comparison |
|---|---|---|
| Mandatory requirement | A governing specification, authorized decision, or necessary condition of use establishes it. Violation would cause disqualification, prevent use, or cause unacceptable harm. | Identify its scope, the responsible party, and its basis. When no offset is authorized, average gains elsewhere cannot compensate for the harm. |
| Conditional preference | A party prefers a faster, more detailed, or less laborious result and can state when it would accept a compromise. | Record priorities, acceptable trade-offs, and affected parties. Compare consequences separately where no trade-off is agreed. |
| Established habit | Evidence shows what people have done but leaves the need for it unclear. | Identify who now relies on the practice and any undocumented downstream use. Check actual responsibilities even in the absence of a written term. |
| Limit of the current implementation | The restriction arises solely from a choice of data processing, model, service, or staffing schedule. | First check whether a change in practice can solve the problem under the current terms. Propose an alternative formulation if external conditions still need to change. |
| Assumption about the setting | The proposal assumes timely review, accessible material, or continuing permission. | Identify who will verify it, when, and what follows if it fails. An unconfirmed expectation cannot bind another party. |

One condition can have several sources. The precision of an interface may reflect a storage limit, yet a downstream process may already use that precision in a binding verification rule. Even if greater precision becomes technically possible, check whether the old rule permits different input values and which value may trigger action while both versions coexist.

Follow the work through to **the people who ultimately use the result and those affected by it**. A shorter system operation may require the recipient to find other information, reenter data, explain a result, or risk missing a deadline. Include these changes in the comparison. Establish the setting, human oversight, and extent of the effects separately. Even if different teams own each step, follow the process until the intended benefit occurs, its absence is confirmed, or the unresolved part is clearly recorded. [7, 8]

## 1.2 Apply both sets of terms to the same history

Hold fixed one request, the material that existed at the time, arrival times, the version delivered, and actions already taken. Establish each party's authority and obligations under the original terms, then under the proposed terms. Reassess old records only within the permitted scope. The exercise establishes how each set of terms would classify the same history. People might have chosen differently under different authority.

1. Who can require the service to accept the request? Who may inspect, supplement, or correct the material?
2. With the content already received, how far may the recipient proceed with preparation, decision, approval, or execution?
3. Who still owes which delivery? Can the recipient still require completion, review, or a remedy?
4. Who may certify which requirements as met on the available evidence? What would a broader claim require?

One admissible case in which the answers differ establishes a material difference. If the new rule permits a previously impossible request, start the comparison before the request is made. For a change affecting a whole period, a population, or a joint acceptance criterion, ask the same questions of a fixed, complete set of records. **Agreement on the available records does not establish that the requirements are equivalent.**

| Finding | Next step |
|---|---|
| Only the implementation changes. All rights and commitments remain intact. | For model choice or fitting, consult the model specialist. For a change to feature construction, consult `ml-prepare-data`. Take caching, retries, batching or scheduling to the owner of the affected step. Use `ml-design-approach` when the technical route or coordination across components remains open. Ask validation to assess the effect under the original terms. |
| The quantity of interest, acceptance criteria, and mandatory evidence requirements remain fixed. The proposal improves sampling, estimation, or error calculation. | Give validation the original claim and the limitations of the old method. If a specification prescribes the method, verify authority to replace it first. |
| A result once limited to preview can now support a decision. Alternatively, reduced service can now close an obligation that once required full delivery. | State the new authority, what the recipient will lose, who must make the remaining judgment, and when use is prohibited. Compare this as an alternative formulation. |
| A claim about one batch now extends to a future population, or conditions once required jointly for the same request can now pass separately. | Check the scope of the claim, permissible outcomes, and necessary evidence. Retain the original conclusion within its original scope. |

**Check how far a local exception extends.** If the original terms already allow a fallback, refer the case under those terms. Approval of one late delivery cannot authorize all future delays. If reaching a usage limit prevents the creation of further work, use [Chapter VII §3.4](../tasks/readiness.md#34-when-steps-wait-for-each-other-look-for-one-that-can-start) to distinguish normal completion from truncation at the limit. If essential work remains, use [Chapter VII §4.4](../tasks/handover.md#44-check-whether-a-handover-works-while-the-original-obstacle-remains) to check whether another party can meet the original standard within the remaining time and allowance. A proposal to count “stopped” as “complete” must identify who would lose the right to require further work.

## 1.3 Locate the discrepancy when a metric improves but the outcome worsens

Work backward from an outcome the recipient can verify. A stable measurement can capture the wrong property if it omits something essential or includes factors unrelated to the intended use. A proxy that was positively associated with the final outcome historically can improve while that outcome deteriorates after a process change. The change may also affect the outcome through channels the proxy misses. [9, 10]

Narrow down what needs revision in the following order.

1. **Check the records.** Align counting start points, numerators, denominators, versions, and feedback cutoffs. Do failures stay in the count of starts? Were late results mistaken for failures? Did the changed process reduce logging for some requests? Gaps in logging alone can change a ratio. [11] Ask `ml-audit-data` to check disputed records and missing links.
2. **Check the property measured.** Where both are observed, compare how the proxy and the direct outcome rank the same results. Check which requests lack either measure before extending this finding. If the order reverses, identify what the proxy missed. For short-term behavior used to infer long-term benefit, verify whether the relationship holds across practices. [12]
3. **Check the delivery itself.** Suppose the original obligation were met in full every time. If the recipient would still lack essential information, authority, or time, propose changing the corresponding terms. If delivery is useful and measurement is distorted, retain the use and correct the measurement. If the original obligation went unmet, first establish why.

Keep the official score under its original rule. If the measure omits a material consequence, ask validation to assess the intended outcome separately. If the agreed result cannot serve the intended purpose even with perfect delivery, use [§2](options.md#2-develop-alternatives-from-the-work-the-recipient-still-has-to-do) to reconsider the terms. If the requirements conflict, identify the terms that would need to change and who can authorize the change.

**When should work on this prediction stop?** Use [Chapter I §§2.1–2.2](../value/opportunity.md#21-hold-conditions-of-use-fixed-and-examine-what-a-perfect-answer-could-change) to check whether different answers could change the best feasible action or allocation. If a single choice remains optimal across answers, check whether the result could still reduce verification, enable earlier preparation, meet a duty to explain, or supply content of direct value. If none of these uses would improve, preserve essential service and investigate the process that limits action. Reopen the question if a change in timing, authority, or capacity would let the recipient act differently on different answers.

## Sources

[1] Keeney RL (1996). [Value-focused thinking: Identifying decision opportunities and creating alternatives](https://doi.org/10.1016/0377-2217%2896%2900004-5). *European Journal of Operational Research*, 92(3), 537–549.

[2] Dardenne A, van Lamsweerde A, Fickas S (1993). [Goal-directed requirements acquisition](https://doi.org/10.1016/0167-6423%2893%2990021-G). *Science of Computer Programming*, 20(1–2), 3–50.

[3] Passi S, Barocas S (2019). [Problem Formulation and Fairness](https://doi.org/10.1145/3287560.3287567). *FAT\* ’19*, problem formulation, targets, and proxies.

[4] Google for Developers (2025). [Framing an ML problem](https://developers.google.com/machine-learning/problem-framing/ml-framing). *Machine Learning Problem Framing*, ideal outcomes, model objectives, and success metrics.

[5] NASA (2017). [NASA Systems Engineering Handbook](https://www.nasa.gov/reference/6-8-decision-analysis/). NASA/SP-2016-6105 Rev 2, §6.8, alternatives, decision criteria, and uncertainty.

[6] NASA (2017). [NASA Systems Engineering Handbook](https://www.nasa.gov/reference/6-5-configuration-management/). NASA/SP-2016-6105 Rev 2, §6.5, change control, waivers, and status records.

[7] National Institute of Standards and Technology (2023). [Artificial Intelligence Risk Management Framework (AI RMF 1.0)](https://doi.org/10.6028/NIST.AI.100-1). NIST AI 100-1, MAP 1, 3.5, and 5.1.

[8] Government Digital Service (2026). [2. Solve a whole problem for users](https://www.gov.uk/service-manual/service-standard/point-2-solve-a-whole-problem). *Service Standard*.

[9] Jacobs AZ, Wallach H (2021). [Measurement and Fairness](https://doi.org/10.1145/3442188.3445901). *FAccT ’21*, 375–385, §§3 and 4.

[10] VanderWeele TJ (2013). [Surrogate Measures and Consistent Surrogates](https://doi.org/10.1111/biom.12071). *Biometrics*, 69(3), 561–565, §§5 and 6.

[11] Dmitriev P, Gupta S, Kim DW, et al. (2017). [A Dirty Dozen: Twelve Common Metric Interpretation Pitfalls in Online Controlled Experiments](https://doi.org/10.1145/3097983.3098024). *KDD*, 1427–1436, §5.

[12] Pan J, Tang G, Wang H, Basilico J (2024). [Recommending for Long-Term Member Satisfaction at Netflix](https://netflixtechblog.com/recommending-for-long-term-member-satisfaction-at-netflix-ac15cada49ef). *Netflix TechBlog*, “Proxy Rewards.”
