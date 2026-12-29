# 5. Assess further investment and propose revisions that resolve the conflict

## 5.1 Which upper bound can rule out the expected benefit?

First meet the binding obligations that remain feasible, regardless of the return on new investment. Calculate a dedicated upper bound when it could change whether to continue, which use to pursue, or which evidence to investigate first.

Retrieve the beneficiaries, reference, mechanism of benefit, accounting period, and minimum improvement from [Chapter I §5](../value/hypothesis.md#5-state-a-testable-hypothesis-about-the-benefit). Identify the change that would generate the gain.

- **Better information or better use of existing information.** Apply [Chapter I §2.2](../value/opportunity.md#22-interpret-the-ideal-comparison). If the ideal signal can simulate the candidate under the conditions given there, use $V_Z-V_0$ to bound the extra value of information. Hold prior information, feasible actions, consequences and resources fixed. Even perfect prediction of one quantity may miss other facts revealed by the candidate. To exclude a gain over actual practice, also allow for the scope $V_0-B$ to improve decisions using existing information. If actions or resources change, rebuild the comparison. [54–56]
- **A change in the consequences of an action.** With fixed loss $L_i>0$ per event, risks $r_{0i},r_{1i}$ under the reference and candidate, and known other incremental costs $K_i$, [Chapter IV §4.2](../actions/allocation.md#42-when-can-risk-determine-who-receives-an-action) gives $v_i=L_i(r_{0i}-r_{1i})-K_i\le L_i r_{0i}-K_i$. If severity can also change, assess total avoidable loss. With uncertain $K_i$, use a supported lower bound on cost to bound benefit from above. Include possible savings.

**Before aggregating, check additivity.** Suppose each case can retain the reference, at most $k$ cases may be selected, consequences add without double counting, and all individual bounds hold together. Sum up to the $k$ largest positive upper bounds to bound this component of total gain. This calculation ignores additional constraints that can only shrink the feasible set. If several cases share one avoidable consequence or acting on one changes the benefits of others, redefine the comparison for their joint consequences. Include the maximum saving possible from shared inputs.

Summing the largest point estimates gives no comparable guarantee. Estimation errors influence selection, and confidence bounds valid separately for each case may lack simultaneous coverage after selection. For statistical bounds, ask validation to check the population, simultaneous coverage, and selection procedure. State the resulting confidence level with the conclusion.

For every plan $a$ still under consideration, let $\Delta(a)$ be the net improvement on the same basis and $U(a)$ a reliable upper bound. If one number $U$ bounds all these $U(a)$ from above, apply the following tests.

| Investment requirement | Sufficient condition for exclusion | Otherwise check |
|---|---|---|
| Reach at least $m$ | $U<m$ | Can a single plan reach the threshold? In particular, is equality attainable? |
| Strictly exceed $m$ | $U\le m$ | Can a plan achieve a strict improvement, and what evidence would establish it? |

A bound on one route applies only to that route. For a maximum calculated on a measured sample, justify any inference to the target population. If the gain remains too small even after relaxing constraints, the evidence can justify ending further investment in that claim. If the relaxed bound is high enough, identify which favorable assumptions cannot all be realized in practice.

## 5.2 What proportion of requests must actually benefit?

For a comparison per request, count each eligible request once in the same cohort under both processes, as in [Chapter I §4.2](../value/comparison.md#42-establish-the-minimum-worthwhile-improvement). If requests no longer correspond one to one or carry different weights, use [Chapter VIII §§3.1–3.2](../alternatives/population.md#31-map-the-original-obligations-before-choosing-a-unit-of-comparison) to establish a common unit and weights. Aggregate consequences to that unit before applying the same weights to benefits, harms and costs.

Let $p_+$ and $p_-$ be the proportions of units with better and worse final outcomes and $g$ and $\ell$ the mean gain and mean loss in the respective groups. An empty group contributes zero in total. Express both the mean incremental cost $c$ and the minimum net improvement $m$ per comparison unit. Savings enter as negative costs. With a nonempty benefiting group and $g>0$, the requirement $\Delta=p_+g-p_-\ell-c\ge m$ implies

$$
p_+\ge p_{\mathrm{req}}=\max\!\left(0,\frac{m+p_-\ell+c}{g}\right).
$$

Establish the range of each unknown. If no unit benefits, compare $-p_-\ell-c$ directly with $m$ without assigning a mean gain to an empty group. If no unit suffers a loss, the loss contribution is zero.

If the commitment concerns mean value alone and expected outcomes and costs are known on both sides, compare them directly with the required improvement under [Chapter I §4.2](../value/comparison.md#42-establish-the-minimum-worthwhile-improvement). For a separate minimum fraction who must benefit from preventing a binary event, use [Chapter IV §2.3](../actions/change.md#23-state-the-direction-scale-and-population-of-the-difference). An upper bound below the minimum rules it out. A lower bound at or above the minimum establishes that condition alone. Otherwise seek evidence that can narrow the range. When testing the net requirement, keep $p_+$ and $p_-$ consistent with the same risk difference. Check any separate ceiling on harm as well.

**Compare the necessary fraction with the fraction that could benefit.** For a comparison per request, suppose benefit requires three events, timely access to the result ($E_1$), time remaining to change the decision ($E_2$), and completion of the action on time ($E_3$). Following [Chapter II §3.3](../use/timing.md#33-check-whether-the-decision-can-change-and-the-action-can-finish-in-time) and [Chapter V §3](../conditions/deadlines.md#3-work-backward-from-each-deadline-to-the-latest-time-the-result-must-be-ready), trace the request from its trigger $t_s$ to result availability $t_r$, earliest use by the recipient $t_u$, the latest time $t_d$ at which a change to the decision can take effect, and action deadline $T$. Do not substitute $t_r$ for $t_u$. If the action can affect only the remainder of the target period, count only consequences still open to change.

If all three events are necessary for every improvement,

$$
p_+\le \min\!\left\{1-p_-,\,\Pr(E_1\cap E_2\cap E_3)\right\}.
$$

**The same fraction harmed constrains both ends.** For the same cohort and reference, suppose $\underline p_-\ge0$ is a reliable lower bound on the proportion harmed. Substituting it in the loss term cannot increase the minimum fraction required. Replacing $1-p_-$ by $1-\underline p_-$ cannot decrease the upper bound on the fraction that could benefit. Both substitutions favor meeting the requirement.

Specifically, suppose $0<g\le\bar g$, $c\ge\underline c$, and $\ell\ge\underline\ell\ge0$ whenever the harmed group is nonempty. Let $\bar q$ bound the joint proportion satisfying the three necessary conditions from above. All bounds must hold together over the scope examined. Meeting the target requires

$$
\max\!\left(0,\frac{m+\underline p_-\,\underline\ell+\underline c}{\bar g}\right)
\le p_+\le
\min\!\left(1-\underline p_-,\,\bar q\right).
$$

If the left endpoint still strictly exceeds the right, rule out the improvement. If only a lower bound on $p_-\ell$ is available, use that bound in place of the product on the left. Without a lower bound on the proportion harmed beyond $p_-\ge0$, use the smaller of one and $\bar q$ on the right. A loss in money or points cannot serve as a probability. Compatible endpoints leave the claim open. A single plan may still be unable to achieve all favorable values together.

With individual records, check which requests meet all three conditions. With stage rates and positive probabilities for the conditioning events, the joint probability is $\Pr(E_1)\Pr(E_2\mid E_1)\Pr(E_3\mid E_1\cap E_2)$. If an earlier intersection has probability zero, the joint probability is zero and no conditional probability need be assigned to an empty group. With only marginal rates on a shared denominator, use the upper bound in [Chapter VI §3.2](../success/deadlines.md#32-when-do-separate-rates-establish-joint-compliance). If another route can generate benefits without these three steps, include its contribution first or limit the conclusion to this mechanism.

An upper bound below the required fraction refutes the benefit hypothesis. If actual parameters give $p_{\mathrm{req}}=0$, savings alone may offset harm and meet the minimum even without improved outcomes for any request. A zero **optimistic lower bound** on the required fraction cannot establish that savings suffice. Verify net savings and quality floors directly. When $m=0$, $\Delta=0$ is break-even. Exclude from $g$ any savings already in $c$.

## 5.3 Are volume, payback, and continued fulfillment compatible?

**Which volumes meet both investment and capacity requirements?** First check [Chapter VIII §§3.1–3.2](../alternatives/population.md#31-map-the-original-obligations-before-choosing-a-unit-of-comparison). Use $N=N_P$ only for the same equally weighted requests first arising in period $P$, matched one to one under both processes. If the processes change demand or divide the work differently, compare total consequences and costs over a common unit or period. A shared request count can misstate both benefit and workload.

For a common positive volume, use the integer limits in [Chapter VIII §5.2](../alternatives/choice.md#52-does-the-work-saved-justify-the-cost-of-change). Apply the appropriate strict or inclusive threshold within each range where outcome values, costs and the required improvement meet the assumptions there. When volume becomes known only afterward, separate a finding for the period just completed from a guarantee for future periods.

For each assignment of responsibilities and resources, intersect the economically acceptable volumes with the range of volumes supported by evidence, then check capacity under [§3.2](joint.md#32-identify-the-work-forced-into-the-same-interval). Compare counts directly only for the same population and interval. If one count covers the whole period and the other the peak, use arrivals and deadlines to derive a lower bound on the number of requests that must be handled during the peak. Account separately for opening backlogs and other demands. An empty intersection rules out the configuration under both requirements. With a nonempty intersection, the requests must still fit their individual windows. A single compatible volume cannot establish a guarantee for the full range. Recalculate separately for each range over which scaling, spot-check frequency, and handoff rules imply the same costs and capacity.

**How often are updates needed to maintain quality?** First retain maintenance plans that meet the response deadline in [§4.4](proof.md#44-check-trials-routine-operation-transitions-and-exit-separately). Account for continuing labeling, data checks, retraining, independent validation, running both versions in parallel, and human handoffs. Classify each cost as fixed or variable according to how it arises. Include quality losses while awaiting updates unless already reflected in the mean change in outcome value per request $b$ ([Chapter VIII §5.2](../alternatives/choice.md#52-does-the-work-saved-justify-the-cost-of-change)). If less frequent maintenance would breach the quality floor, its cost cannot be combined with the quality of frequent maintenance. Reassess continued investment when every plan capable of sustained fulfillment falls short of the minimum even at its upper bound on net improvement. [50]

**Then check when the investment is recovered.** Define the evaluation period, the period over which benefits are supported, and consequences of early exit. If fixed cost differences already include allocated transition costs, remove those allocations when switching to cash flows. Deduct the actual payments once when made. Life-cycle costing puts costs and savings at different times on a common basis and distinguishes payback from performance over the full period. [57, 58]

Use the discounted balance $\Pi_k$ in [Chapter VIII §5.2](../alternatives/choice.md#52-does-the-work-saved-justify-the-cost-of-change), with initial outlay $K$, subsequent net cash flows $f_j$ and discount rate $r>-1$ per period. Here $K$ and $r$ refer to cash recovery, separate from the batch acceptance count and target rate in [§4.2](proof.md#42-does-the-known-portion-suffice-for-a-decision). Set the origin at or before the first relevant receipt or payment. Include $K=0$ when payments start later.

Deduct development, data governance, and parallel operation costs incurred before launch from $f_j$ in the periods when paid. Several early flows may be negative. If some payments are discounted to the origin and included in $K$ by agreement, exclude them from subsequent flows. The two conventions can yield the same cumulative present value after all relevant payments yet different balances before then. Use the actual order of payments and receipts to assess when a deficit is recovered.

With $K>0$, start from the initial negative balance and find the first return to a nonnegative balance. With $K=0$, if the question is when a deficit is first recovered, the balance must first turn negative. Look for the first return to a nonnegative balance after that. If it never becomes negative, record that no deficit arose. An opening balance of zero establishes no recovery. If full recovery of initial investments is required, establish which payments count and how early recovery may be recognized.

For a plan with a deficit that must be recovered by a deadline, let $\mathcal D$ be the set of period ends eligible for recognizing recovery after the deficit arises and by the deadline. An empty set leaves no qualifying time. Otherwise timely recovery requires $\Pi_k\ge0$ at least once in that set.

If recognition times differ by plan, check each plan separately first. For a common nonempty $\mathcal D$, let $\overline{\Pi}_k$ bound the cumulative balance of every plan under consideration from above at time $k$. The condition

$$
\max_{k\in\mathcal D}\overline{\Pi}_k<0
$$

rules out timely recovery. If all cash flows after the deficit are nonnegative, the last eligible time suffices to determine whether recovery ever occurred. With additional investments or exit payments, a negative ending balance cannot rule out an earlier recovery. When recognition is allowed within periods, include actual payment and receipt times alongside period ends.

Assess **first recovery by the deadline, the full-period net target, and fulfillment at exit** separately. A commitment to all three requires the same plan to support them all. Taking the best cash flows from different plans at different dates can yield an optimistic bound, but cannot establish the actual payback date of any one plan. For recovery in every covered scenario, check each scenario individually. Expected cash flows do not provide this guarantee. A requirement to remain nonnegative after recovery calls for checking every agreed time through the evaluation horizon. If the dispute concerns whether freed staff hours translate into cash, establish which expenditures can actually be canceled.

## 5.4 Identify the terms that must change

Fix the facts. Distinguish binding obligations, conditions open to an approved change, and limits introduced solely by the current implementation. If another authorized approach could meet the original requirements, ask solution design to verify it first. For a gap in evidence, specify the investigation. Compare new problem definitions when the evidence establishes incompatible conditions or there is a separate reason to reconsider the intended use. If a correction affects only one input or implementation, return the affected options for review. That correction alone does not authorize a revision. Use the conflict analysis below when several binding conditions could jointly prevent fulfillment.

### When several conditions could conflict

**Find a set of conditions sufficient to explain the conflict.** For a finite, explicit set of conditions that must all hold, fix the background facts and immutable terms. Start with a set proved inconsistent. Temporarily remove one condition at a time. If a conflict is still proved, drop that condition from this explanation. If a feasible plan exists for the remainder, keep the condition and record the plan. If the result remains open, retain the uncertainty and withhold any claim of minimality. For a contradiction in the fixed background itself, verify the facts and the sources of the obligations first.

A **minimal unsatisfiable subset** is inconsistent but becomes consistent when any one of its conditions is removed. Minimality here refers to set inclusion. Another conflict may contain fewer terms, and changing a single member of this subset may still leave the full requirements infeasible. [59]

**Next identify changes that make the full set consistent.** If only deletions are allowed, the deleted set must intersect every such conflict set. Otherwise at least one contradiction remains intact. Even after addressing every conflict discovered, recheck all remaining conditions. Minimizing the number of edits, requests affected, losses, and extent of relaxation are different objectives. Compare total costs only with additive costs and accepted weights. [60–62]

### Before accepting a proposed revision

Revisions often introduce obligations. A later decision leaves less time to act. Human handoff uses new resources. Permission to report pending status adds a duty to investigate. Rebuild the timing, resource, and acceptance conditions for such changes. Results for deletion alone cannot be applied directly.

Preserve the original use and unaffected commitments where possible. For each proposed change, explain the following.

1. **Conflict resolved.** State the original term, replacement term, and precise difference that changes the finding. If a trusted determination suffices, limit the request to that determination instead of opening all raw information.
2. **Who bears new costs and risks.** List added waiting, review, proof, authorization, and remedial duties. Identify both affected and unaffected requests. Where options have different advantages, retain them for the authorized party to compare.
3. **Approval and effective date.** Identify who approves the change, when it takes effect, which cases it covers, which version governs open work, and who confirms recovery. Retain current requirements until an approved change takes effect for the request. Record past outcomes under the terms effective at the time. [63, 64]
4. **Reassessment.** Recheck information, timing, capacity, evidence, and benefits under the complete revised terms. Identify reusable facts, quantities to recalculate, and judgments to revisit. For each unresolved premise, explain which decision would change under each possible finding.

If the full revision is demonstrably feasible, every change only relaxes a restriction, and reversing any one change restores inconsistency, the changes are minimal by inclusion. If revisions also add obligations, checking them one at a time establishes at most that none can be reversed alone. Reversing several together might remove both new obligations and their burdens. Without comparing alternative revisions, avoid claiming the smallest impact.

## Sources

[50] Mahadevan A, Mathioudakis M (2024). [Cost-aware retraining for machine learning](https://doi.org/10.1016/j.knosys.2024.111610). *Knowledge-Based Systems*, 293, 111610, §§4.1–4.2.

[54] Rauh J, Banerjee PK, Olbrich E, et al. (2017). [Coarse-Graining and the Blackwell Order](https://doi.org/10.3390/e19100527). *Entropy*, 19(10), 527.

[55] Rothery C, Strong M, Koffijberg H, et al. (2020). [Value of Information Analytical Methods: Report 2 of the ISPOR Value of Information Analysis Emerging Good Practices Task Force](https://doi.org/10.1016/j.jval.2020.01.004). *Value in Health*, 23(3), 277–286.

[56] Fenwick E, Claxton K, Sculpher M (2008). [The Value of Implementation and the Value of Information: Combined and Uneven Development](https://doi.org/10.1177/0272989X07308751). *Medical Decision Making*, 28(1), 21–32.

[57] HM Treasury (2026). [The Green Book (2026)](https://www.gov.uk/government/publications/the-green-book--2/the-green-book-2026). Chapters 4–7, business as usual, appraisal period, sensitivity analysis, sunk costs, and distributional effects.

[58] Kneifel J, Webb D (2025). [Life Cycle Costing Manual for the Federal Energy Management Program](https://doi.org/10.6028/NIST.HB.135e2025). NIST Handbook 135e2025, §2.4.1.3 (page 17), §§6.4–6.4.2 (pages 86–88), and the general payback criterion in Equation (6-11) on page 87.

[59] Liffiton MH, Sakallah KA (2008). [Algorithms for Computing Minimal Unsatisfiable Subsets of Constraints](https://doi.org/10.1007/s10817-007-9084-z). *Journal of Automated Reasoning*, 40(1), 1–33, §§2.4–2.5.

[60] Parker M, Ryan J (1996). [Finding the minimum weight IIS cover of an infeasible system of linear inequalities](https://doi.org/10.1007/BF02284626). *Annals of Mathematics and Artificial Intelligence*, 17(1–2), 107–126.

[61] Pfetsch M. [MinIISC](https://www.scipopt.org/doc-10.0.1/html/MINIISC_MAIN.php). *SCIP Documentation*, 10.0.1, problem definition and solution approach.

[62] Gurobi Optimization. [Infeasibility Analysis](https://docs.gurobi.com/projects/optimizer/en/current/features/infeasibility.html). *Gurobi Optimizer Reference Manual*, irreducible conflicts and costs of relaxation.

[63] NASA (2017). [NASA Systems Engineering Handbook](https://www.nasa.gov/reference/6-2-requirements-management/). NASA/SP-2016-6105 Rev 2, §6.2, bidirectional traceability and effects of changes.

[64] NASA (2017). [NASA Systems Engineering Handbook](https://www.nasa.gov/reference/6-5-configuration-management/). NASA/SP-2016-6105 Rev 2, §6.5, change control, waivers, and status records.
