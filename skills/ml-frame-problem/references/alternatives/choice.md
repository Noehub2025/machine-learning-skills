# 5. Decide whether a change is worthwhile and when to switch

## 5.1 Compare current practice, improvements under the current terms, and the strongest alternative

Distinguish continuing current practice from retaining the current formulation. If current practice frequently misses obligations, it remains a reference for estimating consequences but may be unacceptable for continued use. Before changing a requirement, look for a permitted approach that addresses the limitation while preserving existing rights.

Use [Chapter VI §5.1](../success/priorities.md#51-state-binding-constraints-before-acceptable-trade-offs) to fix binding limits and identify who may decide trade-offs before comparing outcomes. Both multicriteria decision analysis and decisions based on industrial experiments distinguish conditions that exclude options, metrics supporting claims of improvement, and metrics used only to detect unacceptable harm. [46, 47]

| Order of comparison | Decision supported | Limits of that decision |
|---|---|---|
| Check mandatory conditions. | Exclude options known to violate current requirements from the choices available now. If a change has merit, list it separately for approval. | The absence of recorded violations cannot establish a prospective guarantee. Lack of verification alone cannot establish impossibility. |
| Check for clearly inferior alternatives. | Under the agreed directions of improvement and evidence standards, prefer a feasible option that is at least as good in every relevant respect and better in one. | Unmeasured effects cannot be assumed equal. Equal overall results do not establish compliance with every protected group requirement. |
| Apply authorized trade-offs. | Where priorities are explicit, work through them in order. Where conversion is permitted, compare net improvements in a common unit. | Unapproved conversion rates, weights, or tolerable losses cannot stand in for a decision by the authorized party. |
| Test the stability of the conclusion. | Vary the uncertain quantities over jointly plausible ranges. Identify the premise or combination of premises that reverses the preference. | The best case alone cannot establish typical performance. A ranking that changes across plausible conditions needs a conditional recommendation. |

**The strongest alternative depends on the decision.** To decide whether the problem must be reformulated, the most informative reference is usually the best feasible practice under the original terms. To decide whether to adopt a particular new formulation, include other credible new formulations as well. If one is faster and another more reliable on difficult requests, both meet the requirements, and current priorities do not settle the choice, retain both. Identify the outstanding trade-off.

For each remaining formulation, describe a feasible way to deliver it. Compare at the same service scale and in the same setting, with comparable opportunities for improvement and the same scope of costs. If waiting time, service scope, or resources are themselves the terms under consideration, preserve the difference and account for its cost. Granting an alternative extra resources silently would distort the comparison. Enforcing superficial equality could erase the very change under study.

**Which option looks best, and which should be investigated first?** Compare the leading option with its strongest feasible alternative on the cases where they would change the work or its consequences. Name the project finding that favors one over the other. Evidence that both address the same problem gives no reason to rank them.

- If both remove the observed limitation, compare how much of the original use each preserves, who must do extra work, and which new failures could offset the gain. Apply the agreed priorities. Identify the specific cost, delay or loss of coverage that would reverse the preference.
- If the decisive fact is missing, state which option leads under each plausible finding. Investigate first a fact that could eliminate an option or change the choice in time. For a proposal to wait for more evidence, first verify that it can arrive while action is still possible. Only then estimate how often it would improve the decision.
- If all credible values of an unknown leave the same option ahead, stop investigating it for this choice. Keep any separate requirement to prove compliance. A quick check of a less promising option can settle a comparison without making that option the preferred design.

**Evidence for selecting a promising option serves a different purpose from evidence for adoption.** After repeated measurement and revision of many alternatives, the largest estimated gain is liable to include favorable estimation error. Research on model selection also shows that repeatedly optimizing a selection criterion can compromise its use for independent evaluation. Tell validation which results informed changes to which terms and preserve separate evidence for confirming the final choice. [48, 49]

## 5.2 Does the work saved justify the cost of change?

Identify work by who performs it and when, then decide what can be combined. Research on implementation costs distinguishes resources needed to establish or change a practice, resources needed to continue providing service, and subsequent effects. Economic evaluation also requires a perspective, the alternative uses of resources, and a distinction between past costs that no remaining choice can change and future costs. [50, 51]

| Stage | What to check for each party | Common accounting errors |
|---|---|---|
| Preparation and launch | Approval, interface changes, notices, training, renewed permissions, and initial verification | Separate past, irrecoverable expenditure from commitments that still require payment. |
| Parallel operation | Running both services, identifying open cases, recomputing, obtaining renewed approval, repeating verification, and waiting longer | Separate one-time migration work from work that varies with the number of open requests. A longer overlap can affect them differently. |
| Continuing operation | Obtaining inputs, processing, review, explanation, updates, appeals, remedies, and maintenance | Work saved by the initiator can shift to the recipient. Freed hours become usable capacity only where they can be reassigned. Expenditure may remain unchanged. |
| Retirement or reversal | Closing the old service, tracing records, restoring the original route, correcting delivered results, and meeting remaining obligations | Stopping a route leaves earlier effects in place. For contingent costs, specify the circumstances and supporting evidence. |

The same transfer is an expense to the payer and income to the recipient. For a combined assessment, identify which amounts simply move between parties and which involve additional resource use. Report conclusions separately for the organization's budget, the recipient's burden, and all parties together. Savings for one party can coexist with no overall saving.

**Use the volume threshold to decide whether further evidence is needed.** Follow the cost convention in [Chapter I §4.2](../value/comparison.md#42-establish-the-minimum-worthwhile-improvement), subtracting the reference from the alternative. First establish the common population and unit under [§3.1](population.md#31-map-the-original-obligations-before-choosing-a-unit-of-comparison). The threshold below compares the same $N>0$ equally weighted requests, matched one to one within the same accounting period, with benefits and costs in a common unit.

- $b$ is the mean increase in outcome value per request, excluding savings or losses already included in the cost difference.
- $\Delta v$ is the mean difference in variable cost per request. Savings are negative.
- $\Delta F$ is the difference in fixed costs for the period, including the share of switching costs attributed to it under the agreed accounting basis. Exclude migration, rework, and remedies already charged per request.
- $m$ is the minimum required net improvement per request.

With the same population, period, and valuation as in [Chapter I §4.2](../value/comparison.md#42-establish-the-minimum-worthwhile-improvement), the difference in outcome value per request is $b=p_+g-p_-\ell$. Here the fractions of requests improved and harmed multiply the corresponding mean gain and loss. Incremental cost per request is $c=\Delta v+\Delta F/N$. Net improvement per request is therefore $\Delta=b-c$. Subtracting $c$ already accounts for fixed costs.

Suppose $b$, $\Delta v$, $\Delta F$, and $m$ are effectively constant across the volumes considered and total consequences are additive. Multiplying $\Delta\ge m$ by $N$ gives

$$
N(b-\Delta v)-\Delta F\ \ge\ Nm.
$$

Let $\eta=b-\Delta v-m$. The request count must be a positive integer. Use the column that matches whether the requirement allows equality. For a positive margin, more requests spread any extra fixed cost over a larger base. For a negative margin, each additional request increases the shortfall, so any fixed savings can cover only a limited volume.

| Condition | Meet the minimum, $N\eta\ge\Delta F$ | Strictly exceed it, $N\eta>\Delta F$ |
|---|---|---|
| $\eta>0$ | Minimum count $\max\{1,\lceil\Delta F/\eta\rceil\}$ | Minimum count $\max\{1,\lfloor\Delta F/\eta\rfloor+1\}$ |
| $\eta=0$ | Any positive integer if $\Delta F\le 0$. Otherwise no solution. | Any positive integer if $\Delta F<0$. Otherwise no solution. |
| $\eta<0$ | Maximum count $\lfloor\Delta F/\eta\rfloor$. No solution if below one. | Maximum count $\lceil\Delta F/\eta\rceil-1$. No solution if below one. |

If $\eta>0$ and $\Delta F\le 0$, both requirements allow a minimum count of one. If $\eta<0$, even a reduction in fixed cost may fall short of the deficit on one request. In particular, when $0<\Delta F/\eta<1$, neither condition admits a positive integer. For this negative margin, a ratio of exactly one admits $N=1$ only when equality is permitted. Intersect the resulting range with the range of volumes supported by evidence before judging adoption.

For $m=0$, the equality $N\eta=\Delta F$ means break-even. For $m>0$, equality means the minimum net improvement is met exactly. If hours, cash, and utility are reported separately, keep them out of a common inequality.

**Which fact is most likely to change the choice?** If the calculation is sensitive only to review time, first check whether net hours saved already deduct supplementary checks and rework by the recipient. If volume may cross a staffing or capacity threshold, calculate separately for each range. If time per request rises with the queue, or benefits realized later cannot be added at face value to earlier costs, compare period by period using actual load and the agreed method for valuing benefits and costs at different dates. If the formulations generate different request counts, first recover a common use under [§3](population.md#3-compare-different-delivery-obligations-for-the-same-use). Compare total consequences and costs for each process separately. A shared $N$ would be misleading.

**Can the initial cost of switching be recovered while the new formulation remains useful?** Identify when benefits begin and which changes in demand, interfaces, or authority could end them. When the useful life is uncertain, examine at least an early exit and operation for the expected duration, with evidence for each. If switching is justified only by extending benefits into an unsupported future, the evidence is insufficient. Include retirement, migration away, remedies, and outstanding obligations in the evaluation period. Costs can continue beyond the last benefit. [51]

| Quantity | How to use it |
|---|---|
| Cost allocation period | Allocate the investment per request according to expected beneficiaries and volume, within the supported useful life. If accounting period $P$ covers only part of it, record the share charged to that period and any unallocated balance. |
| Maximum permitted payback period | Before comparison, the responsible party confirms the start and latest acceptable recovery time. If recovery must come from operating savings, the deadline cannot exceed the supported benefit period. Changing the allocation method does not extend the deadline. |
| Estimated payback period | Record cash flows relative to the reference when they occur. Find when cumulative net savings first cover the initial expenditure. Exclude repeat charges for amounts already included in that investment and later allocated across periods. |

For cash recovery, suppose the switch requires an extra payment $K>0$ at inception. Let $f_j$ be the subsequent net cash flow relative to the reference at the end of each period. Additional receipts and reduced spending are positive, and further payments are negative. Exclude from $f_j$ anything counted in $K$. Agree on a discount rate $r>-1$ per period consistent with period length and the basis for prices. Cumulative discounted net cash flow through the end of period $k$ is

$$
\Pi_k=-K+\sum_{j=1}^{k}\frac{f_j}{(1+r)^j}.
$$

With this end-of-period convention, the first period for which $\Pi_k\ge 0$ gives the discounted payback period. If no such period occurs by the agreed deadline, record that the expenditure was unrecovered within the allowed period. Setting $r=0$ gives the undiscounted calculation. With no additional initial expenditure, compare incremental cash flows over the full period directly. If a subsequent deficit must be recovered, use [Chapter IX §5.3](../feasibility/investment.md#53-are-volume-payback-and-continued-fulfillment-compatible) to determine when recovery can first count. [52]

**First recovery does not guarantee a positive balance over the full period.** Later maintenance, a second migration, or exit costs can make the cumulative balance negative again. Report timely recovery, the balance over the full period including exit costs and residual value, and quality and delivery conditions that cash gains cannot offset. Where only staff time has been freed, record the hours available for reassignment. Without realizable expenditure savings, those hours cannot establish recovery of the cash investment.

## 5.3 What happens to open requests when new ones can use the revised terms?

Start with [Chapter VII §5.1](../tasks/impacts.md#51-establish-the-scope-of-a-change-before-tracing-use). Determine which terms govern each request, then which version of the process can take it. Workflow research offers distinct migration criteria based on compatible states, execution history, and compensation. Some implementations let work continue under the version in force at creation. Others require a mapping for each active step. Technical support for migration alone grants no authority to change responsibilities or reuse approval. [53–55]

| Status when the change takes effect | Facts to preserve | What still needs confirmation |
|---|---|---|
| The request has yet to arise. | Trigger, eligibility, and deadline rules | Which event brings the request under the new terms? Who resolves boundary cases and how will recipients be notified? |
| The request exists and the original work can continue. | Terms at inception, original deadline, current approvals, and resources already claimed | Can the old process continue to closure? Are permissions still valid? Will concurrent versions compete for resources? |
| Some steps are complete and migration is proposed. | Material used, actions taken, deliveries still valid, and the targets and scope of approvals | Where can work resume? What must be recalculated, reverified, or repeated, by whom, and can the original deadline still be met? |
| The request is closed but the result remains in use. | Basis for closure, actual use, and external effects already incurred | Does this trigger separate notification, correction, further review, or a remedy? Changing versions cannot rewrite past fulfillment. |

Before carrying forward an approval tied to one version or action, establish whether it remains valid. If the old version can no longer operate and migration is unconfirmed, record the blocked work, surviving obligations, and routes awaiting approval. Leave the request open unless closure is authorized under applicable terms. Use [Chapter IX §4.4](../feasibility/proof.md#44-check-trials-routine-operation-transitions-and-exit-separately) to examine any remaining uncertainty about compatibility of migration rights, deadlines, or resources. Conclude that requirements conflict within the stated scope only when the evidence rules out all authorized routes.

**Who else uses the same output?** An upstream prediction may inform other models, rules, or human judgments, including uses missing from the register. Use [Chapter VII §5.2](../tasks/impacts.md#52-find-potentially-affected-work-then-establish-actual-dependencies) to identify actual uses, versions and decisions, including those outside documented interfaces. Then use [Chapter VII §5.3](../tasks/impacts.md#53-reassess-values-decisions-and-the-basis-for-evaluation-separately) to check whether the prediction distribution and the relationship between predictions and observed outcomes used for calibration still apply. For lists, also check which requests reach the downstream process and the mix of candidates within each request. Retain external requirements when only downstream components need revision. If a use can no longer obtain an essential answer, return that use to [§2](options.md#2-develop-alternatives-from-the-work-the-recipient-still-has-to-do). [56]

## 5.4 Distinguish a recommendation, approval, and the conditions for continued operation

State what can be done now and the minimum conditions that would change that decision.

- **Retain the current terms.** Identify the improvement within them that solves the problem or the added burden that remains unjustified. Say what observation would make the alternative worth reconsidering.
- **Investigate one alternative first.** State which option currently promises the greatest benefit under the agreed priorities, or why the evidence leaves the order open. Name the check that would most affect the comparison, why it comes first, and what each finding would change.
- **Recommend a change.** Report the outcomes on a common basis that favor the change, harms still uncompensated, the strongest alternative, and the expected scope. Identify who approves, when the terms take effect, treatment of open work, and arrangements for restoring service. Keep the existing terms for each request until the approved change takes effect for that request.
- **Stop a particular investment.** Identify the prediction, additional capability, or redesign to discontinue and the service and follow-up responsibilities that remain.

Record the basis for allowing the change to take effect separately from the conditions for keeping it in operation. Identify observations that require pausing new requests, retaining human takeover, restoring the original arrangement, or reopening comparison. Engineering practice for service objectives records metrics, response rules, and decision authority together. Specify separately what it means to freeze further changes, stop accepting requests, or interrupt work in progress. [57]

**Before approval, identify changes that reverting the software cannot undo.** Even if an earlier version can be restored, check when external terms can end, whether recipients have acted on them, and which commitments remain binding. Engineering guidance distinguishes contractual restrictions on exit from migration difficulties caused by technical dependencies. [58] For each change that is difficult to reverse, establish three facts.

1. **Last opportunity to withdraw.** Identify when notice, approval, first acceptance, or external execution creates a duty that unilateral restoration of the old rules cannot discharge. Who will obtain necessary consent or renewed approval?
2. **Exit cost.** Check notice periods, migration of data and interfaces back to the old process, parallel service, renewed verification, compensation, and irreversible external effects. Include costs at the times they will arise in §5.2. Keep separate limits for harms that cannot be valued reliably.
3. **Responsibility after reversal.** Specify treatment of new requests, work in progress, and actions already in effect separately. If the old route has lost permission, information, or capacity, verify an authorized handoff first. Where no feasible return exists, present the remaining obligations to the party authorized to accept that limitation.

**After approval, what observations should trigger review?** Specify when pilot support ends, when reassessment occurs, who will check independently, and which findings require a wider review, suspension of new authorizations, or restoration of the original review. Use [§4.4](use.md#44-how-far-does-the-original-evidence-carry-over) to examine performance at first use, after gaining experience, and at high load. If delivery depends on additional pilot staff, either make them a continuing condition and recalculate costs or validate again after support is withdrawn.

## Sources

[46] Department for Energy Security and Net Zero, HM Treasury (2024). [Use of Multi-Criteria Decision Analysis in options appraisal of economic cases](https://www.gov.uk/government/publications/green-book-supplementary-guidance-use-of-multi-criteria-decision-analysis/use-of-multi-criteria-decision-analysis-in-options-appraisal-of-economic-cases). *Green Book Supplementary Guidance*, minimum performance requirements, relative weighting in step 4, and sensitivity analysis in step 5.

[47] Schultzberg M, Ankargren S, Frånberg M (2024). [Risk-Aware Product Decisions in A/B Tests with Multiple Metrics](https://engineering.atspotify.com/2024/03/risk-aware-product-decisions-in-a-b-tests-with-multiple-metrics). *Spotify Engineering*, “Aspects that should go into a decision rule.”

[48] Smith JE, Winkler RL (2006). [The Optimizer’s Curse: Skepticism and Postdecision Surprise in Decision Analysis](https://doi.org/10.1287/mnsc.1050.0451). *Management Science*, 52(3), 311–322, §2.3, proposition 1, and §3, proposition 2.

[49] Cawley GC, Talbot NLC (2010). [On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://www.jmlr.org/papers/v11/cawley10a.html). *Journal of Machine Learning Research*, 11(70), 2079–2107, §5.3, table 8.

[50] Gold HT, McDermott C, Hoomans T, et al. (2022). [Cost data in implementation science: categories and approaches to costing](https://doi.org/10.1186/s13012-021-01172-6). *Implementation Science*, 17, 11.

[51] HM Treasury (2026). [The Green Book (2026)](https://www.gov.uk/government/publications/the-green-book--2/the-green-book-2026). Chapters 4–7, business as usual, appraisal period, sensitivity analysis, sunk costs, and distributional effects.

[52] Kneifel J, Webb D (2025). [Life Cycle Costing Manual for the Federal Energy Management Program](https://doi.org/10.6028/NIST.HB.135e2025). NIST Handbook 135e2025, §§6.4 and 6.4.1, equation (6–11).

[53] Rinderle S, Reichert M, Dadam P (2004). [Correctness criteria for dynamic changes in workflow systems — a survey](https://doi.org/10.1016/j.datak.2004.01.002). *Data & Knowledge Engineering*, 50(1), 9–34, §3.

[54] Microsoft (2026). [Versioning challenges and mitigation strategies in Durable Functions](https://learn.microsoft.com/en-us/azure/durable-task/durable-functions/durable-functions-versioning). *Microsoft Learn*, “Orchestration versioning” and “Side-by-side deployments.”

[55] Camunda. [Process instance migration](https://docs.camunda.io/docs/8.9/components/concepts/process-instance-migration/). *Camunda 8 Docs*, v8.9, mapping active steps and restrictions on migration.

[56] Sculley D, Holt G, Golovin D, et al. (2015). [Hidden Technical Debt in Machine Learning Systems](https://proceedings.neurips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html). *NeurIPS*, 28, “Unstable Data Dependencies,” “Undeclared Consumers,” and “Feedback Loops.”

[57] Thurgood S, Ferguson D, Hidalgo A, Beyer B (2018). [Implementing SLOs](https://sre.google/workbook/implementing-slos/). *The Site Reliability Workbook*, chapter 2, service indicators and user experience.

[58] Government Digital Service, Central Digital and Data Office (2026). [Managing technical lock-in in the cloud](https://www.gov.uk/guidance/managing-technical-lock-in-in-the-cloud). *GOV.UK*, “The different types of lock-in” and “Manage your technical lock-in.”
