# 3. Can one plan meet all obligations at once?

## 3.1 Check each complete route, then find the common window of validity

Following [Chapter VII §2.4](../tasks/prerequisites.md#24-combine-multiple-prerequisites), give each permitted route a separate row. Record the evidence needed to start, versions, authority, readiness conditions, resources, and latest finish. Intersect conditions that must hold together and check alternative routes separately. Include handoffs for switches partway through. Combining the earliest readiness on one route, shortest duration on another, and authorization on a third can create a route that does not exist.

Check for a way to start under [Chapter VII §3.4](../tasks/readiness.md#34-when-steps-wait-for-each-other-look-for-one-that-can-start) before ruling out a route because its steps appear to depend on one another. A cycle alone proves no deadlock. Distinguish the ability to start, the existence of a path to completion and a guarantee of completion under the prescribed rules. [22]

**When can the same route satisfy every timing condition?** Use [Chapter VII §3.1](../tasks/readiness.md#31-check-whether-all-conditions-can-hold-at-the-same-time) to convert each condition to permissible start times. An approval may be needed only at initiation, a resource throughout execution and a signer's credentials only at completion. Intersect the start times for that route with the limits from predecessors, decision revision and final action. Pass only the remaining time to later steps to avoid spending the same allowance twice. Check the evidence for clock error bounds across systems. [23, 24]

### Account for clock error

Derive inner and outer bounds on the start window. For a finite, nonempty set of conditions required throughout execution, suppose the true start of condition $i$ lies in $[a_i^-,a_i^+]$, its end in $[b_i^-,b_i^+]$, and the duration in $[d^-,d^+]$ with $0<d^-\le d^+$. All times use a common reference. Validity at the instant of completion is unnecessary. Check the two intervals

$$
I_{\mathrm{in}}=\left[\max_i a_i^+,\ \min_i b_i^- -d^+\right],
$$

$$
I_{\mathrm{out}}=\left[\max_i a_i^-,\ \min_i b_i^+ -d^-\right].
$$

Treat an interval as empty if its left endpoint exceeds its right. The inner interval uses the latest starts, earliest ends, and longest duration. Every point in it passes these timing checks. The outer interval uses the earliest starts, latest ends, and shortest duration. It contains every truly feasible start. If conditions must also hold at completion, exclude both right endpoints, so equality of endpoints now gives an empty interval. If scheduling itself introduces uncertainty, include the full range of possible actual starts.

- An empty outer interval rules out this route. Continue with other permitted routes.
- If the inner interval is empty and the outer one is not, check whether the timing errors share a cause, whether their bounds can be tightened, or whether the start can be chosen once readiness is observed. Separate extreme values may never coincide.
- A nonempty inner interval still requires someone authorized to start within it and resources available then. A sample duration percentile cannot stand in for the upper bound required by a guarantee without exceptions.

## 3.2 Identify the work forced into the same interval

When a shortfall is certain, identify which obligation, deadline or authorized capacity would have to change. Keep the current terms until approval. Before a revision, specify [how to notify affected recipients](../delivery/exceptions.md#53-specify-what-the-recipient-receives-without-a-full-answer), who owes each result and when to expect an update. Keep each obligation open until its own completion rule is met.

If resource types, possible substitutions or arrival conditions remain unclear, check [Chapter V §§4.1–4.2](../conditions/capacity.md#41-convert-requests-into-workload-by-period). Every feasible schedule must fit work that cannot move outside an interval into the capacity available within it. Real-time scheduling research provides tests for specific task models. Here we use only the necessary condition. Whether work can be interrupted, how parallelism is limited, and whether resources are interchangeable affect any converse inference. [25, 26]

Choose one permitted scenario, interval $I$, and resource pool $R$. In common units, let $\underline W_R(I)$ bound necessary work from below and $\overline C_R(I)$ bound deliverable capacity from above. If

$$
\underline W_R(I)>\overline C_R(I),
$$

all relevant plans relying on this capacity fail in that scenario. To refute a guarantee for every scenario, show that the commitment covers this case and no other permitted resources or routes can take the required work. Equality alone establishes no capacity conflict.

### How can the lower bound on work be justified?

1. Start with mandatory work that cannot start before the interval and must finish by its end. For work spanning a boundary, count only the portion forced inside under every schedule. If a job needs at least $w$ units and at most $u$ can be completed outside, at least $\max(0,w-u)$ must fall inside.
2. As in [Chapter II §1.3](../use/requests.md#13-fix-the-denominator-and-separate-arrivals-processing-and-closure), $N_P$ counts only eligible requests first arising in accounting period $P$. Check opening balances of unfinished work, reopened cases, and remedies separately. Use [Chapter II §1.1](../use/requests.md#11-derive-the-trigger-from-the-delivery-obligation) to bound the count from confirmed and unresolved records. Check whether missing or duplicate triggers, erroneous exclusions, or records covering several obligations invalidate a bound.
3. Multiply by the request count only for unshareable work required by every request. Count shared preparation by the number of necessary batches. Avoid adding mutually exclusive branches. When several pools can take over, first identify the work that no assignment can avoid.
4. Add only bounds that hold together in the same scenario. Include additional spot checks, scheduled reexaminations, and recovery work in the intervals when they must occur if they are necessary for continued fulfillment.

**How should capacity be bounded from above?** To rule out a plan, count all resources that could genuinely be brought in, using their earliest possible readiness. To support a commitment, check the latest assured readiness, whether resources remain available, and how much time startup and handoff consume. Capacity expressed in requests per second can conceal changes in workload per request due to input length, execution branch, or version. [27]

When the range of required work straddles the capacity limit, investigate the count most likely to settle the issue. If each request requires at least $w>0$ exclusive units, other mandatory work takes at least $W_0$, and the capacity bound is $C\ge W_0$, at most $\lfloor(C-W_0)/w\rfloor$ requests fit. Checking whether confirmed requests already exceed this count can be more informative than estimating mean processing time for all requests. At or below that limit, still check indivisibility, local peaks, skill mismatches, and unfinished prerequisites.

## 3.3 Can completion be guaranteed within budgets and external dependencies?

A process with a hard budget needs two demonstrations. It must be able to prevent a breach at all times and still complete every necessary step within the allowance. Approving capacity before execution, releasing reservations after failure, and accounting for resources already used are distinct operations. Scheduling systems offer concrete examples of how to verify reservation and release, admission, and retry behavior. [28, 29]

- **Several allowances must be available together.** If the last approval fails, can earlier reservations be released, and when can others use them? If the reservations are not secured in one operation, inspect holds and concurrent requests during partial failure. Work that never started can still have outstanding reservations.
- **Execution generates more work.** Identify who may add required steps, which costs can be blocked before they arise, and which external commitments are irreversible. At a step or usage limit, distinguish a satisfied stopping condition from forced interruption with an outstanding delivery. A missing upper bound on individual consumption leaves the basis for a reservation unresolved.
- **Another party must take over.** Under [Chapter VII §4.4](../tasks/handover.md#44-check-whether-a-handover-works-while-the-original-obstacle-remains), establish remaining work, capacity already claimed, handoff time, and which original standards still apply. Two routes competing for the same capacity cannot each assume the entire balance. Record separately any result achievable only under a reduced standard.
- **Duplicate effects must be prevented.** For an operation sent but unconfirmed, check whether its status can be verified, whether a repeated request will be recognized as the same intent, and whether that protection survives until the retry. A timeout establishes only that the waiting party has yet to receive the required response. [30]

If in any covered scenario the minimum use of a required resource exceeds the maximum available balance even with permitted reassignment, delay, and equivalent delivery, the requirements conflict. If each minimum fits separately, check whether one plan can respect all limits together. Different routes may each exceed a different limit. For one failed reservation, first investigate its actual hold and deadline.

**Can the fallback still deliver during an external outage?** For a guarantee on each request, check what external data providers, model interfaces, and hosted resources guarantee individually. Monthly availability alone cannot guarantee recovery within the time remaining on one request. Trace authentication, sources, regions, quotas, and staff along both primary and fallback routes. If one failure can affect both, multiplying failure probabilities requires additional justification. [31]

For continued use of a specific version, distinguish an end to new deployments, an end to calls to the old version, and automatic upgrades. Compare the last original-version call required for in-progress requests, retries, review, recomputation, and rollback with the actual cutoff for such calls. Stored outputs may support retrospective checks without enabling a rerun. If equivalent results suffice, check the qualifying standard for the replacement, migration authority, validation time, and capacity. [32]

When external guarantees and a verified fallback are both missing, record insufficient support for an unconditional promise. Rule it out only when a covered outage or retirement scenario prevents every authorized route from meeting the original standard on time. Before committing to the project, verify an independent alternative that can take over in that scenario or seek approval for specified limits on service.

## 3.4 Can the right choice be made in time if every scenario has a plan in hindsight?

A feasible list for every arrival sequence, drawn up after seeing all requests, does not establish that requests can be handled as they arrive. **Nonanticipativity** in multistage decisions means that choices made with identical information cannot depend on differences yet to be revealed. Adapting to observations differs from both fixing the full schedule in advance and scheduling with complete hindsight. [33–35]

Research on temporal constraints distinguishes separate schedules for known scenarios, dynamic scheduling based on events observed so far, and fixing every controllable time in advance. Even permission to react at the instant an observation arrives can affect feasibility. In practice, allow time to recognize the event, decide, communicate, and act. [36, 37]

For an irreversible decision, look for a conflict sufficient to rule out the guarantee.

1. Fix the current observable history $h$ and decision deadline. Identify permitted scenarios still indistinguishable then, retaining later arrivals, deadlines, and mandatory work for each. If the choice affects later requests or obligations, describe each scenario by external conditions and how they respond to each choice. Count only consequences possible under the choice being checked.
2. For each scenario $\omega$, let $B_\omega(h)$ contain the current choices that preserve at least one acceptable continuation. To make an exclusion robust, one can even grant full foresight of the scenario from the next step onward. An approximate set used for exclusion must contain every potentially successful current choice.
3. Include all permitted options to wait, reserve capacity, request information, decline, commit in stages, or refer. A need to accept immediately in one scenario and refuse immediately in another proves a conflict only after all other options have been ruled out.
4. If $\bigcap_{\omega\in\Omega(h)}B_\omega(h)=\varnothing$, no common choice remains. Any decision based on the available information prevents fulfillment in at least one covered scenario. When each scenario has its own solution, the obstacle is **having to make incompatible choices before the difference is known**. Check whether evidence could arrive earlier or an earlier decision could avoid this state.

For a nonempty intersection, repeat the check at later decisions. A choice now may work only with future foresight. If evidence cannot arrive earlier, consider postponing the irreversible commitment and recheck the remaining time for action and capacity for handoff. A requirement on average population benefit calls for scenario probabilities and losses. An impossibility result for a guarantee in every scenario cannot settle that question.

## Sources

[22] van der Aalst WMP, van Hee KM, ter Hofstede AHM, et al. (2011). [Soundness of Workflow Nets: Classification, Decidability, and Analysis](https://doi.org/10.1007/s00165-010-0161-4). *Formal Aspects of Computing*, 23(3), 333–363, §5.

[23] Corbett JC, Dean J, Epstein M, et al. (2012). [Spanner: Google’s Globally-Distributed Database](https://www.usenix.org/conference/osdi12/technical-sessions/presentation/corbett). *OSDI*, 251–264, §3.

[24] gRPC Authors (2025). [Deadlines](https://grpc.io/docs/guides/deadlines/). *gRPC Guides*, call cancellation and deadline propagation.

[25] Pellizzoni R, Lipari G (2005). [Feasibility Analysis of Real-Time Periodic Tasks with Offsets](https://doi.org/10.1007/s11241-005-0506-x). *Real-Time Systems*, 30, 105–128, §3.

[26] Linux Kernel Development Community. [Deadline Task Scheduling](https://docs.kernel.org/scheduler/sched-deadline.html). *The Linux Kernel Documentation*, §§3.2–3.4.

[27] Forero Cuervo A (2016). [Handling Overload](https://sre.google/sre-book/handling-overload/). *Site Reliability Engineering*, Chapter 21.

[28] Kubernetes Authors (2026). [Scheduling Framework](https://kubernetes.io/docs/concepts/scheduling-eviction/scheduling-framework/). *Kubernetes Documentation*, Reserve, Permit, and Unreserve.

[29] Kueue Authors (2026). [Admission Check](https://kueue.sigs.k8s.io/docs/concepts/admission_check/). *Kueue Documentation*, quota reservation and retries.

[30] Featonby M. [Making retries safe with idempotent APIs](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/). *Amazon Builders’ Library*, late requests and request intent.

[31] van Gent R, Smith C (2018). [Defining SLOs for services with dependencies—CRE life lessons](https://cloud.google.com/blog/products/devops-sre/defining-slos-for-services-with-dependencies-cre-life-lessons). *Google Cloud Blog*, dependencies, shared failures, and reduced service.

[32] Microsoft (2026). [Microsoft Foundry Models lifecycle and support policy](https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/model-retirements). *Microsoft Learn*, deprecation, retirement, automatic upgrades, and migration.

[33] Ben-Tal A, Goryashko A, Guslitzer E, et al. (2004). [Adjustable robust solutions of uncertain linear programs](https://doi.org/10.1007/s10107-003-0454-y). *Mathematical Programming*, 99, 351–376.

[34] Shapiro A, Dentcheva D, Ruszczyński A (2009). [Multistage Problems](https://doi.org/10.1137/1.9780898718751.ch3). *Lectures on Stochastic Programming: Modeling and Theory*. SIAM, 63–85, §3.1.4.

[35] Balseiro S, Lu H, Mirrokni V (2020). [Dual Mirror Descent for Online Allocation Problems](https://proceedings.mlr.press/v119/balseiro20a.html). *ICML*, PMLR 119, 613–628, §2.

[36] Morris PH, Muscettola N, Vidal T (2001). [Dynamic Control of Plans with Temporal Uncertainty](https://ijcai.org/proceedings/2001/69). *IJCAI*, §2.

[37] Cairo M, Hunsberger L, Rizzi R (2018). [Faster Dynamic Controllability Checking for Simple Temporal Networks with Uncertainty](https://doi.org/10.4230/LIPIcs.TIME.2018.8). *TIME*, LIPIcs 120, 8:1–8:16, §2.1.
