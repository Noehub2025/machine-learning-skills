# 3. Determine what can proceed with incomplete results

## 3.1 Check whether all conditions can hold at the same time

For staged delivery, first list preparatory activities that can finish independently. For actions that must wait, follow [Chapter V §1.2](../conditions/information.md#12-reconstruct-the-version-available-at-the-time) and [Chapter V §3.1](../conditions/deadlines.md#31-establish-what-must-be-complete-by-each-deadline). Count availability from the time the recipient can actually use a result and exclude results that expired during the wait. Reliable historical evidence may remain sufficient indefinitely when all that matters is whether an event occurred. A condition that must persist requires evidence of continued validity.

Choose one compatible set of prerequisites as in [§2.4](prerequisites.md#24-combine-multiple-prerequisites) and let $J$ be its finite, nonempty index set. Suppose condition $i$ holds on a common time scale over $[a_i,b_i)$. If **all conditions need to hold only at initiation**, the common window is

$$
\bigcap_{i\in J}[a_i,b_i)
=
\left[\max_{i\in J}a_i,\ \min_{i\in J}b_i\right).
$$

Let $a=\max_{i\in J}a_i$ and $b=\min_{i\in J}b_i$. The last condition to become available sets the left endpoint. The first to expire sets the right endpoint. A common instant exists only when $a<b$. At equality, one condition has already expired when the last becomes available.

**How long must validity last?** Suppose an action starts at $s$ and runs continuously for a fixed duration $d>0$. The required duration of validity determines the permissible start times.

| Validity requirement | Constraint on start time | Condition for a feasible start |
|---|---|---|
| At initiation only | $a\le s<b$ | $b-a>0$ |
| Throughout execution over $[s,s+d)$ | $a\le s\le b-d$ | $b-a\ge d$ |
| From initiation through the instant of completion $s+d$ | $a\le s<b-d$ | $b-a>d$ |
| Only at completion $s+d$ | $a\le s+d<b$ | $b-a>0$ before applying other start restrictions |

When the common window lasts exactly as long as the action, validity throughout execution permits only a start at $a$. Requiring validity from the start through the instant of completion permits none. A condition checked only at completion can allow an earlier start. If conditions must persist for different durations, derive the start window for each and intersect them. For variable duration, a guarantee covering the whole execution needs a reliable upper bound under the same load. For a separate action deadline, check whether the cutoff is inclusive under [Chapter VI §3.1](../success/deadlines.md#31-stop-the-clock-at-the-event-named-in-the-commitment). With discrete scheduling, check whether any actual start opportunity falls inside the window.

**Could clock uncertainty consume the slack?** Convert times to a common scale under [Chapter V §1.2](../conditions/information.md#12-reconstruct-the-version-available-at-the-time). Suppose the following bounds hold simultaneously for every condition. The actual start is no later than $\overline a_i$, and the actual end is no earlier than $\underline b_i$. Substitute $\max_i\overline a_i$ for $a$ and $\min_i\underline b_i$ for $b$, then apply the table. If initiation time is also uncertain, every possible start must fit inside the resulting window to establish feasibility from these bounds alone. If this conservative window is empty, check whether tighter clock bounds are possible or a common offset cancels. An empty conservative window alone cannot rule out actual overlap.

For several permitted combinations, derive each start window separately and take their union. If one authorization must cover the entire action, two successive authorizations cannot be joined into one. If a prerequisite can change between verification and execution, identify who will recheck it before the action takes effect or what ensures stability in the interim. Conditional updates that check a resource version before modification illustrate one way of handling this risk. [19]

An insufficient actual window rules out only that arrangement. Even an adequate window still requires staff, authority, and resources to be available together.

## 3.2 Which conclusions can be reached early?

Some work can proceed because later information cannot invalidate its basis. Other work can proceed because provisional results are permitted and can be corrected before formal use. The assurances differ. Research on logical monotonicity in distributed computing explains a related distinction. When facts can only be added, some established conclusions persist. Others remain vulnerable to counterexamples. [25] For a delivery, ask the following question.

> Would the proposed result qualify under every permitted continuation compatible with the evidence? If any continuation could disqualify it, can the unaffected part proceed alone?

**Finding an instance and ruling out exceptions.** One qualifying record that remains valid under later evidence establishes “at least one.” To conclude that no record qualifies, that everyone required to respond has replied, or that no objection remains unresolved, establish the scope of the search and rule out omissions, late arrivals, and outstanding work that could change the answer. If records can be withdrawn, revisit even the positive finding.

**When does the scope become final?** Specify who declares the round complete, what closes collection, and whether late items enter this round, go to the next, or trigger correction. An event occurring before a cutoff, its record arriving before that cutoff, and its becoming visible to the recipient before that cutoff define three possible inclusion rules. Stream processing uses a *watermark* to indicate progress in event time. Late records can fall behind an empirically estimated watermark. [26] Stopping on schedule may satisfy the processing rule while leaving earlier events unobserved.

**Final action and provisional work.** While the decision can still change, check complete fields, prepare alternatives, or generate a permitted preview. Specify what can be cited, who must recheck it before finalization, and how to locate people and systems that received a preview if later material changes the judgment. A provisional label alone provides inadequate grounds for early delivery if the recipient acts directly and erroneous use cannot be prevented before it takes effect.

## 3.3 When is a ranking ready for use?

For a task selecting the top $k$ by score, distinguish completeness of the candidate pool, membership of the selected set, order within it, and readiness of the scores for delivery. Ranked query research uses bounds on unresolved scores to decide whether to retrieve further data. [27] The following sufficient conditions identify which information the recipient may still need.

Suppose a finite pool contains $n$ candidates with eligibility settled. Select exactly $k$ in descending order of final score, where $1\le k<n$, with no group quotas, exclusions, or other combination constraints. For every candidate $i$, the final score lies in $[l_i,u_i]$ under every permitted completion of the missing information. Consider a set $S$ of size $k$. If

$$
\min_{i\in S} l_i > \max_{j\notin S} u_j,
$$

every selected candidate must outscore every candidate outside the set. If delivery requires only membership and all other terms hold, the recipient need not wait for exact scores. This argument requires no independence between scores.

- **Some candidates have yet to arrive.** They too can be excluded if a proven upper bound on all possible additions lies strictly below the selected set’s lower bound and the additions preserve eligibility, available places, and existing bounds. Bounds on retrieved candidates alone cannot exclude unseen ones.
- **Bounds touch or overlap.** At equality, check the tie rule. With overlapping intervals, shared constraints may make the two worst endpoints jointly unattainable. Check whether a reversal can still be ruled out directly. Failure of the inequality means only that this proof is insufficient.
- **Other delivery requirements apply.** Fixed membership leaves open the internal order, exact probabilities, explanations, and group requirements. If the intervals have only statistical coverage guarantees, check joint coverage and the acceptable risk. Statistical guarantees alone cannot establish the selected set with certainty.

The same check applies to a numeric threshold. If the only question is whether a score meets a minimum, an entire compatible interval on the qualifying side settles it. Any separate obligation to supply an exact value remains.

**Do a threshold and a limit on places require more waiting?** Distinguish “return at most $k$ items” from “return the $k$ highest-scoring eligible items, or all eligible items if fewer qualify.” The former leaves the actual count open. The latter fixes it. Keep the candidate pool and score bounds as above, with all eligibility conditions except the score threshold settled. Let equality at the threshold $\theta$ qualify, and use the same score for eligibility and rank. The following checks suffice to confirm a proposed set $S$ early.

| Proposed count | Required of selected items | What must be excluded outside the set? |
|---|---|---|
| Full, $\lvert S\rvert=k$ | Every selected item has $l_i\ge\theta$. | Each unselected item has $u_j<\min_{i\in S}l_i$ and cannot displace a selected item. Check the tie rule separately at equality. |
| Partly filled, $0<\lvert S\rvert<k$ | Every selected item has $l_i\ge\theta$. | Each unselected item has $u_j<\theta$. Even an item ranked below every selected item could fill a vacancy if it could qualify. |
| Empty set | No minimum over the empty set is needed. | Every candidate has $u_j<\theta$, and no future arrival can meet the threshold. |

If a score must **strictly exceed** the threshold, require $l_i>\theta$ for inclusion and use $u_j\le\theta$ for exclusion by threshold. A full set still needs the rank check.

**Can a constrained combination be released now?** The score comparisons above apply to individual ranks under a count limit. For a joint choice, first verify that the proposed set meets all mandatory constraints for every completion of the missing information. Use the objective in [Chapter IV §4.3](../actions/allocation.md#43-how-do-shared-resources-and-outcome-constraints-change-the-choice) and the promise in [Chapter III §2.3](../delivery/lists.md#23-resolve-ties-and-joint-constraints). For maximization, compare sets under the same completion.

| What the recipient requires | What must hold for early delivery |
|---|---|
| Any feasible set | The proposed set satisfies all mandatory constraints under every completion. |
| A maximizing set | It also matches or exceeds every feasible competitor's value under the same completion, with the agreed tie rule applied. |
| A bounded loss relative to the best feasible set | For each completion, the difference between the best feasible value and the proposed value is no greater than the permitted amount on the agreed scale. |
| The best result found within a search budget | The search meets the agreed stopping rule and the result meets the required standard for release. If no feasible set is known, follow the agreed procedure for an unresolved search. Report feasibility, remaining uncertainties, and any verified bound on the gap. Do not claim optimality from elapsed time. |

For a maximization requirement, a lower bound on the proposed value strictly above every competitor's upper bound suffices if feasibility is assured. Overlapping bounds can still permit a decision when values depend on the same unknowns. Check them together. If proof is still missing, identify what could change membership or the permitted gap. Use §3.2 for work that can proceed meanwhile and [Chapter IX §1.3](../feasibility/findings.md#13-apply-the-same-conditions-to-proposed-plans-and-arguments-for-infeasibility) for the limits of a completed search.

## 3.4 When steps wait for each other, look for one that can start

Specify the rounds, versions, and actions in a circular wait. A new round using the previous round’s feedback can have a clear starting point, as can a draft followed by revision after review. Collapsing the rounds into one name can make ordinary rework look like a cycle that cannot start.

For each step in a group that has yet to start, list every authorized starting condition. Include external events such as a deadline that ends a wait or permits another route. Look for a usable earlier version, external supply, or permission to begin part of the work early. After considering all permitted changes, suppose **each step, on every route, first requires a result that can arise only after some step in the group has started**. The group cannot start on its own from the current state. Any step proposed as the first would lack a prerequisite.

If an external starting point exists, verify that it supplies what the next action needs. Permission to check early may leave approval pending. The ability to start one route may still leave some obligations impossible to complete. Workflow research separately examines whether completion remains possible from a reachable state, whether work remains after completion, and whether some steps can never execute. [28] Even with a route to completion, check timeliness under [Chapter V §3](../conditions/deadlines.md#3-work-backward-from-each-deadline-to-the-latest-time-the-result-must-be-ready) and [Chapter V §4](../conditions/capacity.md#4-check-capacity-when-the-work-must-take-place).

**A cycle that can start may still fail to finish under the terms.** Branches spawned per round, cumulative calls, and planning rounds are different quantities. Some implementations limit graph execution rounds while allowing multiple activities to run in parallel within one round. Others distinguish a final response, a wait for approval, another tool call, and a next round that would exceed the limit. [29, 30] To constrain total consumption, use [Chapter V §4.3](../conditions/capacity.md#43-how-much-can-be-committed-as-requests-arrive) to verify separate limits on planning rounds, cumulative work generated, elapsed time, and cost per original request. Specify how subtasks, retries, handovers, and resumptions use the remaining budget and who checks and blocks excess before adding work.

- **Normal completion.** The agreed stopping condition holds and no further work is needed. If the result arrives on the last permissible round, assess it on its merits.
- **Pause pending resumption.** Necessary input or approval is missing and resumption remains permissible. Preserve outstanding work, remaining budget, and the original deadline.
- **Stop at a limit.** Mandatory work remains and continuation would exceed a limit. Stop adding work, verify operations already dispatched and results received, and arrange referral, reduced service, or a remedy under [§4](handover.md#4-distinguish-joint-acceptance-shared-resources-and-transfer-of-responsibility). Retain the original delivery gap unless evidence establishes an acceptable alternative completion.

In a circular wait, first look for an internal sequence mistakenly treated as mandatory. Then examine other arrangements under existing authority. Use [Chapter VIII §2](../alternatives/options.md#2-develop-alternatives-from-the-work-the-recipient-still-has-to-do) if the required result, timing of proof, or responsibilities must change. Use [Chapter IX §3](../feasibility/joint.md#3-can-one-plan-meet-all-obligations-at-once) to examine the guarantee only when the same conflict may constrain all authorized arrangements.

## Sources

[19] Fielding R, Nottingham M, Reschke J (eds., 2022). [HTTP Semantics](https://www.rfc-editor.org/rfc/rfc9110.html). *RFC 9110*, STD 97, §§13.1.1 and 15.3.3.

[25] Hellerstein JM, Alvaro P (2020). [Keeping CALM: When Distributed Consistency Is Easy](https://doi.org/10.1145/3369736). *Communications of the ACM*, 63(9), 72–81.

[26] Akidau T, Bradshaw R, Chambers C, et al. (2015). [The Dataflow Model: A Practical Approach to Balancing Correctness, Latency, and Cost in Massive-Scale, Unbounded, Out-of-Order Data Processing](https://vldb.org/pvldb/vol8/p1792-Akidau.pdf). *Proceedings of the VLDB Endowment*, 8(12), 1792–1803, §§1.3 and 2.3.

[27] Fagin R, Lotem A, Naor M (2003). [Optimal Aggregation Algorithms for Middleware](https://doi.org/10.1016/S0022-0000(03)00026-6). *Journal of Computer and System Sciences*, 66(4), 614–656, §8.

[28] van der Aalst WMP, van Hee KM, ter Hofstede AHM, et al. (2011). [Soundness of Workflow Nets: Classification, Decidability, and Analysis](https://doi.org/10.1007/s00165-010-0161-4). *Formal Aspects of Computing*, 23(3), 333–363, §5.

[29] LangChain. [Graph API overview](https://docs.langchain.com/oss/python/langgraph/graph-api). *LangGraph*, “Super-steps,” “Send,” and “Recursion limit.”

[30] OpenAI. [Running agents](https://openai.github.io/openai-agents-python/running_agents/). *OpenAI Agents SDK*, “The agent loop” and “Inspect completed work after a turn limit.”
