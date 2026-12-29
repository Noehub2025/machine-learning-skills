# 4. Check capacity when the work must take place

## 4.1 Convert requests into workload by period

**First establish which resources can substitute for one another.** Treat resources as one *pool* only when they can perform the same work during the required period and the project has authority to reassign them. For people, check skills, permissions, shifts, and location. For computing resources, check device specifications, data access, the operating environment, and authority to allocate them. If one person can do several kinds of work, separate plans cannot each claim exclusive use of the same hours. [36, 37]

| What the limit governs | Measure | What a total can conceal |
|---|---|---|
| Work possible over a period | Available hours of qualified staff or machine hours on specified devices | Earliest start, latest finish, and whether work can be interrupted or divided |
| Work possible at one time | Staff simultaneously on duty, concurrent operations available, or free memory on one device | Resources that a job needs simultaneously and whether it fits on a single device |
| A budget depleted by use | Available slots, calls, or funds for the period | When commitments tie up the budget, when they can be canceled or settled, and whether unused amounts carry over |
| An allowance replenished over time | Current balance, replenishment rate, maximum accumulated balance, and accounting window | How much is available during a burst and whether replenishment will arrive before the deadline |

Count the steps actually taken. Include only unfinished work from the opening backlog. For new requests, distinguish direct answers, additional collection, referrals, review, rework, and retries. Include advance computation, updates, verification, and maintenance that use the same resources during the period. Count each call that consumes resources within one request. When requests share a computation, count its actual use once. Exclude other commitments from demand if they have already been deducted from supply.

Before converting request counts into load, verify the request mix and resource use per type. The same number of requests per second can impose different loads as input length, candidate count, calls required, review difficulty, or software version changes. [38] If only averages are available, identify the mix they describe. Check separately for bursts of requests that consume substantial resources. Average consumption cannot establish a per-request upper bound.

## 4.2 Which interval is most likely to run out of capacity?

Put input availability, staff arrival, equipment readiness, replenishment, and deadlines on one timeline. Start with work that has **little time and few substitutes**. After a peak, check whether the backlog can clear by subsequent deadlines and which resources outstanding obligations will claim in the next period. Workload can peak after arrivals do. [39]

For a particular pool and interval, establish two bounds under the same delivery conditions and in the same units, such as staff hours. If only estimates are available, identify the unresolved fact most likely to change the conclusion.

- **Lower bound on necessary work.** How much work must fall within this interval under any schedule? For work that crosses a boundary, subtract the most that could still be done outside the interval. Count only the amount forced inside. The bound must hold across all permitted alternatives.
- **Upper bound on available capacity.** How much could this pool provide within the interval if every resource were ready as early as possible and fully used, after deducting commitments that cannot be reassigned? If the calculation excludes unconfirmed additional resources, the conclusion applies only without them.

**When does additional capacity become usable?** Record separately when the increase in load is detected, expansion begins, resources arrive, and those resources can actually take work. Computing resources may still need instance startup, model loading, and readiness checks. Requests can fail after scaling begins and before new instances can serve them. [40] For an increase in an external service quota, check its effective time. For additional staff, check arrival, authorization, and completion of required training.

To establish a shortfall, calculate an optimistic upper bound using the **earliest possible readiness time** supported by evidence. Count only the part of the interval after readiness. To promise timely completion, determine **how late readiness could be** under a credible guarantee and how much capacity can be sustained thereafter. Resources arriving after the peak may help clear the backlog but cannot recover a missed deadline.

If the lower bound on necessary work exceeds the upper bound on capacity, the terms conflict within the resource scope examined. Report the interval, units, fixed commitments and bounds. Use [Chapter IX §3.2](../feasibility/joint.md#32-identify-the-work-forced-into-the-same-interval) if the conclusion depends on other routes or disputed bounds. For any backlog, also specify [what the recipient receives while waiting](../delivery/exceptions.md#53-specify-what-the-recipient-receives-without-a-full-answer) and who owes the final answer. If the bounds permit a schedule, still check the need for uninterrupted use, simultaneous availability, and precedence. The comparison tests only a necessary condition for any feasible schedule. [36] Average demand above expected supply signals a risk. The difference between those estimates does not establish a minimum shortfall.

**Why can deadlines be missed despite idle time?** Capacity may be idle before inputs arrive or after the deadline. Even with stationary arrivals, variability in service time affects queues. Consider a stable single-server queue with first-come, first-served processing and no abandonment. Suppose arrivals follow a Poisson process and service times are independent and identically distributed, independent of arrivals, and have a finite second moment. For a fixed positive arrival rate and fixed mean service time, greater variance in service time increases mean waiting time in the queue. [41] This result gives a reason to inspect the distribution of service times. For multiple teams, priority service, or departures on timeout, examine actual waits under those rules. The single-server result provides no universal capacity margin.

## 4.3 How much can be committed as requests arrive?

Apply the approved allocation, reservation, and withdrawal rules identified in [Chapter IV §4.3](../actions/allocation.md#43-how-do-shared-resources-and-outcome-constraints-change-the-choice). Establish how long the decision may wait, which pool and period it may draw on, and which act makes the commitment binding. When reconstructing a decision, exclude later arrivals and settlement results unknown at the time. [42]

For a fixed budget depleted by use within one period, let $Q_{\mathrm{total}}$ denote its total. Immediately before a new commitment takes effect, calculate the amount $Q_{\mathrm{avail}}$ available to this request. All deductions must use the same unit, be mutually exclusive, and together cover every amount that cannot be committed again.

$$
Q_{\mathrm{avail}}=Q_{\mathrm{total}}-Q_{\mathrm{used}}-Q_{\mathrm{pending}}-Q_{\mathrm{reserved}}.
$$

| Deduction | What to include | When to revise it |
|---|---|---|
| Used $Q_{\mathrm{used}}$ | Confirmed consumption chargeable to the period | On settlement, move the corresponding amount from pending to used. Remove the matching pending obligation. |
| Pending $Q_{\mathrm{pending}}$ | Amounts held for existing commitments and still outside confirmed consumption | After partial execution, retain only what the remaining obligation requires. For cancellation, expiry, or lower use, verify that the corresponding obligation has ended. |
| Other reservations $Q_{\mathrm{reserved}}$ | Amounts that must remain available for other recipients or future periods and cannot be used now | Move amounts tied to specific commitments to pending. Exclude from this deduction any amount reserved for this request that it may now use. |

First distinguish fulfilling an existing obligation from making a new one. For an existing obligation, confirm that the original hold remains valid and covers what is left. Deduct only any increase. For a new commitment, compare the additional amount required with the available balance. Move any dedicated reservation used by this request to pending or used. Establish when a refund actually restores spending authority. If the balance is negative, retain the deficit and investigate how much reflects duplicate deductions, excess commitments, or conservative reservations. A deficit caused by reserving upper bounds alone does not establish an actual overspend.

**If the limit must hold at all times, how much should pending commitments count for?** Establish a reliable upper bound on what existing commitments could consume together and allow enough for the new one. Summing individual upper bounds is conservative. Where verified conditions make some uses mutually exclusive, a joint upper bound can cover all pending obligations including the proposal. If this bound already includes the new commitment, count it only once. Expected expenditure may guide how quickly to spend the budget but cannot guarantee compliance at every decision. [43–45]

**Can completion be promised when consumption is unknown in advance?** Determine whether work may stop at the limit. The evidence required depends on whether the project permits approval in stages.

- **The entire job must be completed.** If no upper bound on consumption can be established, first agree on a per-request cap enforceable before excess consumption. Then check whether the original delivery can be completed within it. A cap that simply interrupts work protects the budget while leaving completion uncertain.
- **Each further step can be authorized separately.** Before starting another step, reserve enough for any necessary closeout or handoff. Confirm that the rest can cover the maximum additional commitment for that step. If it cannot, follow the authorized stopping or handoff rule. A per-step cap does not bound the whole job by itself.

Check what the limit actually counts. An output token limit may leave paid external calls unrestricted. A limit on agent iterations may omit lower-level retries. Some implementations check token usage only after receiving the response, too late to prevent that charge. [46] Without a reliable bound or an enforceable way to block additional consumption before an overrun, there is no basis for guaranteeing compliance at all times.

**Can two entry points commit the same balance concurrently?** Check whether another entry point can approve the same funds between approval and deduction. If entry points receive disjoint shares, verify that each commits within its own share. Inspecting approvals one by one may miss concurrent claims on the same balance. Check whether retries reuse the original commitment and whether a stale balance can still support approval. [43, 44] Budget alerts may only notify, and service throttling may operate on a best-effort basis. Rely on the explicit guarantees of the mechanism in use. [47, 48]

**What if only some necessary reservations succeed?** Link all reservations to the same commitment. When several resources are needed simultaneously, confirm before starting that every required share has been obtained and remains valid. If the system offers atomic reservation, meaning all covered reservations succeed or fail together, check exactly which resources it covers. Some schedulers reserve an entire group at once. Others undo individual reservations if a later step fails. [49, 50]

For sequential reservations, record each success and amount. If a later request is denied, specify who may release holds that carry no obligation to deliver. If the only signal is a timeout, first determine which reservations actually took effect. Require evidence of each release and prevent repeated notices from crediting the same amount twice. Assign responsibility for reconciling long-standing holds so that terminated work does not keep consuming the budget. Keep unconfirmed releases unavailable for reallocation.

For a replenishing allowance, count only the balance currently available. Future credits cannot be spent early. For commitments against future intervals, check guaranteed supply and existing obligations in each interval. A sliding limit requires checking every affected window. Totals reset at midnight can conceal a violation across days. If the allowance falls short, inspect the alternatives in [§5](review.md#5-check-whether-review-and-exception-handling-can-work-in-practice). Solution design chooses schedules, optimization procedures, and concurrency controls.

## 4.4 Can time saved become usable capacity or lower expenditure?

Report four quantities separately. **Elapsed time** runs from the start to the end of the same request, including waits. **Staff hours** sum the time each person actually spent, including review and rework. **Reassignable capacity** includes only time actually freed and available when other work needs it, with the necessary qualifications. **Change in expenditure** follows the contract and billing terms. Reserved resources may still incur charges while idle. [51]

For capacity, record work in the period in which it occurs. For benefit, follow [Chapter II §1.3](../use/requests.md#13-fix-the-denominator-and-separate-arrivals-processing-and-closure) and assign later review, settlement, and corrective costs to the corresponding requests. Allocate shared costs consistently. Let $N_P$ count eligible requests initiated in accounting period $P$. If $N_P>0$, use that denominator to recheck the difference in fixed cost per request as in [Chapter I §4.2](../value/comparison.md#42-establish-the-minimum-worthwhile-improvement). Recalculate when scale or scope changes. Count a saving already included as a cost reduction only once. If the only gain is freed staff time, identify which pending work could finish earlier and how to verify that improvement.

## Sources

[36] Baptiste P, Bonifas N (2018). [Redundant cumulative constraints to compute preemptive bounds](https://doi.org/10.1016/j.dam.2017.05.001). *Discrete Applied Mathematics*, 234, 168–177, definitions 1 and 2.

[37] Ghodsi A, Zaharia M, Hindman B, et al. (2011). [Dominant Resource Fairness: Fair Allocation of Multiple Resource Types](https://www.usenix.org/conference/nsdi11/dominant-resource-fairness-fair-allocation-multiple-resource-types). *NSDI ’11*, §2 and figure 1.

[38] Forero Cuervo A (2016). [Handling Overload](https://sre.google/sre-book/handling-overload/). *Site Reliability Engineering*, chapter 21, “The Pitfalls of ‘Queries per Second’.”

[39] Green LV, Kolesar PJ, Whitt W (2007). [Coping with Time-Varying Demand When Setting Staffing Requirements for a Service System](https://doi.org/10.1111/j.1937-5956.2007.tb00164.x). *Production and Operations Management*, 16(1), 13–39, §§3, 4.1, and 5.

[40] Amazon Web Services. [Scale an endpoint to zero instances](https://docs.aws.amazon.com/sagemaker/latest/dg/endpoint-auto-scaling-zero-instances.html). *Amazon SageMaker AI Developer Guide*, wait for service to resume from zero instances.

[41] Bertsekas DP, Gallager RG (1992). [Data Networks](https://faculty.engineering.asu.edu/bertsekas/books/data-networks-2nd-edition). 2nd edition, Prentice Hall, §3.5, equation 3.41.

[42] Balseiro S, Lu H, Mirrokni V (2020). [Dual Mirror Descent for Online Allocation Problems](https://proceedings.mlr.press/v119/balseiro20a.html). *ICML*, PMLR 119, 613–628, §2, equations 2 and 3.

[43] Balegas V, Serra D, Duarte S, et al. (2015). [Extending Eventually Consistent Cloud Databases for Enforcing Numeric Invariants](https://doi.org/10.1109/SRDS.2015.32). *SRDS 2015*, 31–36, figure 1 and discussion of rights allocation.

[44] TigerBeetle. [Two-Phase Transfers](https://docs.tigerbeetle.com/coding/two-phase-transfers/). Provisions for reservation, posting, voiding, and expiration.

[45] Tulasyan R, Aggarwal B (2026). [Beyond Prediction: Solving the Multiple Knapsack Problem at Scale: How Uber Optimizes Incentives](https://www.uber.com/us/en/blog/solving-multiple-knapsack/). *Uber Engineering*, figure 4 and accompanying discussion of budget adjustments.

[46] Pydantic. [pydantic_ai.usage](https://ai.pydantic.dev/api/usage/). *Pydantic AI API Docs*, what `UsageLimits` and `RunUsage.requests` count and when checks occur.

[47] Google Cloud. [Create, edit, or delete budgets and budget alerts](https://docs.cloud.google.com/billing/docs/how-to/budgets). *Cloud Billing*, scope of budgets that trigger alerts only.

[48] Amazon Web Services. [Throttle requests to your REST APIs for better throughput in API Gateway](https://docs.aws.amazon.com/apigateway/latest/developerguide/api-gateway-request-throttling.html). *Amazon API Gateway Developer Guide*, scope of throttling and quota guarantees.

[49] Ray Project. [Placement groups](https://docs.ray.io/en/latest/core/scheduling/placement-group.html). *Ray Core*, atomic reservation of multiple resources.

[50] Kubernetes Authors (2026). [Scheduling Framework](https://kubernetes.io/docs/concepts/scheduling-eviction/scheduling-framework/). *Kubernetes Documentation*, `Reserve` and `Unreserve` phases.

[51] Amazon Web Services. [Capacity Reservation pricing and billing](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/capacity-reservations-pricing-billing.html). *Amazon EC2 User Guide*, “Pricing” and “Billing.”
