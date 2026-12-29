# 1. State precisely what the evidence could rule out

A failed route rules out that route under the tested conditions. Missing evidence leaves a specific claim open. A conflict requires evidence that the obligations cannot hold together across the permitted options. A possible change still needs approval. Return the finding at the narrowest supported scope and keep unaffected work in force.

A decision has been carried out, yet the evidence received on time cannot confirm the outcome. A further check might establish what happened, perhaps too late to meet the deadline for proof. Even if the check succeeds this time, a guarantee of timely confirmation next time depends on when the channel becomes available, who can use it, and how much time remains. A blanket finding that the task is infeasible could lead the team to abandon obligations it can meet or to continue making promises it cannot keep.

Assess three questions separately.

| Question | Evidence for a positive conclusion | Scope of a negative conclusion |
|---|---|---|
| Can the result be delivered? | A course of action that works in the circumstances covered by the commitment, uses information available at the time, and can be carried out with the required authority before the deadline | Identify the action that cannot be completed, the standard that cannot be met, or the guarantee that cannot be made. |
| Can fulfillment or benefit be demonstrated? | Evidence that can be obtained, linked, and verified as agreed, together with criteria sufficient to reach the required judgment | Distinguish a pending result, a result that can no longer be determined, and failure to meet a binding obligation to provide proof. |
| Is the investment worthwhile? | A comparison with a feasible alternative that accounts for benefits, harms, and additional investment over the same scope and supports the minimum worthwhile improvement | Identify which further investment is no longer justified. List continuing obligations separately. |

Reuse the current commitments, evidence of performance and open conditions. Check only the disputed claim. Continue to the tests below if another permitted option or an unresolved fact could reverse the conclusion.

**Which check should come first?** Use evidence already available. First check any deadline that could rule out an option and any pending action with irreversible consequences. Of the remaining checks, give priority to those that could rule out a route or distinguish the leading alternatives with the least additional work. State what each finding would change. Defer checks that cannot affect the current decision.

| Open question | First check | Where to continue if it matters |
|---|---|---|
| May the necessary action be taken? | Verify who may act, when authority takes effect, and whether another permitted party could act in time. | §1.2 for an authorization gap, [§3.3](joint.md#33-can-completion-be-guaranteed-within-budgets-and-external-dependencies) for handoff |
| Is essential information available in time? | Identify the distinction the recipient needs. Check every permitted source or equivalent answer before declaring it unavailable. | [§§2.1–2.2](information.md#21-work-backward-from-the-decision-to-the-information-available) for an individual guarantee, [§2.3](information.md#23-how-much-accuracy-does-local-ambiguity-rule-out) for an error target |
| Could capacity suffice? | Compare unavoidable work with the most capacity available in the same interval. | [§§3.1–3.3](joint.md#31-check-each-complete-route-then-find-the-common-window-of-validity) for timing and resources, [§3.4](joint.md#34-can-the-right-choice-be-made-in-time-if-every-scenario-has-a-plan-in-hindsight) for irreversible choices before later arrivals |
| Could the benefit justify the investment? | Compare a credible upper bound on gain with the minimum under the agreed reference. | [§§5.1–5.3](investment.md#51-which-upper-bound-can-rule-out-the-expected-benefit) for benefit, volume and payback |
| Could more evidence change acceptance? | Test the most and least favorable outcomes still consistent with known facts. Check when proof is due. | [§§4.1–4.3](proof.md#41-determine-when-proof-is-due) for whether to seek more records or a different kind of evidence |
| Do individually plausible requirements conflict? | Check that one permitted plan can meet them together under the same conditions. | [§3](joint.md#3-can-one-plan-meet-all-obligations-at-once) for the joint check, [§5.4](investment.md#54-identify-the-terms-that-must-change) for revisions after a conflict is established |

## 1.1 Make the guarantee specific enough to support or refute

Requirements engineering distinguishes facts that already hold in the environment, outcomes sought there, and behavior the system can observe and control. Systems engineering checks whether requirements can be verified and identifies binding conditions before comparing alternatives. [1–3] In machine learning tasks, two questions are easy to overlook. Who turns the prediction into action? Will the assumptions still hold after that action changes the environment?

Complete the statement below from the use specification in [Chapter II §5.1](../use/terms.md#51-specify-six-conditions-for-each-use). If several deadlines apply independently, write a separate statement for each.

> For [requests, versions, and periods in scope], under [conditions the commitment must cover], [responsible party] must complete [action or delivery] by [deadline, including whether equality is allowed], using only [information and resources available and permitted before the decision]. Assess fulfillment by [criterion per case, per batch, or across the population]. In [exceptional circumstances], [alternative response] is allowed and [remaining obligations] still apply.

Specify which conditions can occur together. Separate histories of heavy demand, late inputs, and staff shortages do not establish that all three will coincide. If the commitment covers their coincidence, retain it even if it has never occurred in the records. Where no bound is specified for arrivals, interruption length, or consecutive failures, determine whether the commitment is truly unconditional. Do not introduce a convenient limit without confirmation.

**The evidence needed depends on the scope of the claim.**

| Scope | Evidence needed | What a single failure shows |
|---|---|---|
| A past request or a completed batch | Versions used, actual events, complete denominator, and agreed criteria | Apply the rule for that request or batch and retain the record of any breach. |
| A known batch of pending requests | A plan that can be checked item by item, with any conditions on which it still depends | Exclude the plan shown to fail. Check whether a change of order or route would work. |
| A guarantee covering every permitted scenario | One rule that can be followed in every covered scenario using only information available at each decision | One failure within scope refutes that rule's unconditional guarantee. Ruling out every rule requires further evidence. |
| A probability of meeting a target or a mean improvement in a population | Defined population, operating procedure, statistic, and basis for inference | Count the failure in the statistic as applicable. The criterion and the evidence determine whether it refutes the population claim. |

Specify who may choose and when. If a single configuration must be fixed before requests arrive, picking the best configuration separately for each load is inadmissible. If scheduling can depend on observed load, include observation, switching, and handoff among the steps that must be feasible.

## 1.2 Locate the failure

The same training and selection procedure can produce predictors with similar performance on tests from the training distribution yet different behavior under changed conditions. Data dependencies and undocumented downstream users can also change the practical consequences of a local improvement. [4, 5] Identify which choices the failure directly rules out before assigning the next inquiry.

| Verified finding | Preserve | Most informative next check |
|---|---|---|
| One training run or fitted model missed the target. | Original use and delivery conditions | Ask the model designer to check implementation, fitting, and prediction. Ask validation whether the comparison supports the finding. |
| A step required by one approach cannot be completed. | Other authorized approaches under the same requirements | Ask solution design whether a route can bypass that step and meet the same final standard. |
| Some requests in scope lack reliable records. | Confirmed service coverage | Ask data audit to establish the cause, extent, and recoverability of the gap. If a transformation discarded information, ask data preparation whether it can be recovered. |
| A conclusion is proposed for objects, versions, or periods outside the agreement. | Conclusions that still hold in the original scope | State the added obligations separately and compare the implications of expansion in [Chapter VIII §3.2](../alternatives/population.md#32-distinguish-changes-in-answers-eligibility-and-opportunities-to-request-service). |
| A necessary operation lacks authorization. | Current permissions and valid commitments | Name the decision maker, the open decision, and its deadline. Until approval, the operation cannot be relied on to meet the commitment. |
| Every authorized plan faces the same contradiction. | Unaffected obligations and historical outcomes | State the conflicting terms, evidence, and scope. Propose a revision under [§5.4](investment.md#54-identify-the-terms-that-must-change). |

A step performed on every run of the current implementation may still be avoidable. Establish necessity from the delivery terms or show why changing sources, rearranging steps, or assigning another authorized party cannot bypass the condition. Keep unverified alternatives open. A list of familiar approaches need not exhaust the options.

## 1.3 Apply the same conditions to proposed plans and arguments for infeasibility

**To establish feasibility, give a plan that can be followed.** For a known batch, specify the input version, prerequisites, actor, time interval, resources, and proof of completion for each action. Check the plan against the original requirements for double commitments of capacity and reliance on information learned only later. For a guarantee covering future changes, explain what will guide each choice at the time and how the remaining obligations can still be met afterward.

**To establish infeasibility, allow the most favorable conditions consistent with the claim.** Let $\mathcal F$ be the set of plans meeting the actual requirements. Temporarily remove some restrictions to obtain a larger set $\mathcal F^+$ containing $\mathcal F$. If even $\mathcal F^+$ is empty, the original requirements admit no solution. For a plan that works only after relaxation, identify the concession it depends on. Conversely, when examining only a subset of $\mathcal F$, a verified plan establishes existence, but failure throughout the subset rules out only that subset.

The argument applies to manual checks and to computational results. A weighted sum of linear constraints can sometimes yield a direct contradiction. Where choices must be whole, a solution that permits arbitrary fractions may leave no feasible solution in whole units. Retain evidence for any conclusion that depends on integrality or the elimination of branches. [6, 7]

**When the search stops, determine what it established.** A verified feasible plan establishes existence even if optimality remains open. Distinguish reaching the time limit without a plan, failing a check on the input model, and proving infeasibility. Recheck original units, numerical tolerances, rounding to whole units, and strict inequalities. A solver's tolerance cannot alter an operational deadline or budget. [8, 9]

The following sections emphasize necessary conditions that can be checked without enumerating all plans. Passing one check still leaves the question of whether all conditions can hold together.

## Sources

[1] Zave P, Jackson M (1997). [Four Dark Corners of Requirements Engineering](https://doi.org/10.1145/237432.237434). *ACM Transactions on Software Engineering and Methodology*, 6(1), 1–30, §3.

[2] NASA (2017). [NASA Systems Engineering Handbook](https://www.nasa.gov/reference/system-engineering-handbook-appendix/). NASA/SP-2016-6105 Rev 2, Appendices D and E.

[3] NASA (2017). [NASA Systems Engineering Handbook](https://www.nasa.gov/reference/6-8-decision-analysis/). NASA/SP-2016-6105 Rev 2, §6.8, alternatives, decision criteria, and uncertainty.

[4] D’Amour A, Heller K, Moldovan D, et al. (2022). [Underspecification Presents Challenges for Credibility in Modern Machine Learning](https://www.jmlr.org/papers/v23/20-1335.html). *Journal of Machine Learning Research*, 23(226), 1–61.

[5] Sculley D, Holt G, Golovin D, et al. (2015). [Hidden Technical Debt in Machine Learning Systems](https://proceedings.neurips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html). *NeurIPS*, 28, “Unstable Data Dependencies,” “Undeclared Consumers,” and “Feedback Loops.”

[6] MOSEK ApS. [Linear Optimization](https://docs.mosek.com/modeling-cookbook/linear.html#farkas-lemma). *MOSEK Modeling Cookbook*, 3.4.0, §2.3.1, Lemma 2.1.

[7] Cheung KKH, Gleixner A, Steffy DE (2017). [Verifying Integer Programming Results](https://doi.org/10.1007/978-3-319-59250-3_13). *IPCO*, 148–160.

[8] Google for Developers (2026). [CP-SAT Solver](https://developers.google.com/optimization/cp/cp_solver). *OR-Tools*, table of solver statuses.

[9] Gurobi Optimization. [Tolerances and User-Scaling](https://docs.gurobi.com/projects/optimizer/en/current/concepts/numericguide/tolerances_scaling.html). *Gurobi Optimizer Reference Manual*, feasibility tolerances and boundary cases.
