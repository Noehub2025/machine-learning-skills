# 3. Work backward from each deadline to the latest time the result must be ready

## 3.1 Establish what must be complete by each deadline

Use the deadline in force. Authority to move it only creates an option. Check the proposed schedule separately and state whose approval would make it effective for the requests in question.

For direct delivery, first determine whether the recipient can obtain the required version at the agreed time and use it as specified. When a person or system must act on it, apply the timing conventions in [Chapter I §3](../value/practical.md#3-assess-practical-value) and [Chapter II §3.3](../use/timing.md#33-check-whether-the-decision-can-change-and-the-action-can-finish-in-time).

| Deadline | Required state | Times that are easy to confuse |
|---|---|---|
| Response and delivery | The agreed response has been made, and the designated recipient can obtain the result required at this step. Check separate deadlines for the first response and complete delivery where applicable. | Acceptance, start of generation, progress notice, end of transmission, and availability to the recipient |
| Decision revision | The authorized decision maker has the evidence and any necessary revision takes effect by $t_d$. | Reading the recommendation, proposing a revision, and the last point when the downstream system can accept it |
| Action completion | The action needed to realize the benefit reaches the agreed state by $T$. | Submission, entry into a queue, start of execution, and actual effect |
| Confirmation | The designated person or system obtains reliable evidence for that action within the confirmation period. | Creation of evidence by the executor, receipt by the recipient, and completion of verification |

Define $t_r$ as the time when the result needed for the work at hand becomes usable. A progress notice leaves the availability of the final result unresolved. If partial content supports an early start, specify what can begin and which decisions must wait. Establish a separate availability time for steps that require the complete result. The interval $\tau$ from the forecast origin to the target period specifies what time the forecast concerns. It does not specify how long the recipient can wait.

**Must confirmation precede the next action?** If a later step cannot start until the preceding step is confirmed, include the time to obtain and verify that evidence among its prerequisites. If confirmation is required only after the action, check independently whether the action took effect on time and whether the evidence arrived on time. Late evidence can confirm earlier completion. Until evidence arrives, leave the completion time unverified.

## 3.2 Check both the revision deadline and the action deadline

Between $t_r$ and the earliest time $t_u$ when the recipient can start processing the result, the recipient may have to wait for staff, supporting material, or prior work. Let $t_d$ be the latest time at which a change to the decision can take effect. Compare $t_d-t_u$ with the time to understand and verify the result, revise the decision, and secure acceptance of that revision. Then check $t_r+d\leq T$, where $T$ is the latest permissible completion time for the action and $d$ covers all time required from $t_r$ along the critical path, the sequence of dependencies that determines completion time.

**When can the two deadlines be combined?** Suppose $t_r$ and $t_u$ concern the same result for the same step, the recipient must wait for it before starting ($t_u\geq t_r$), and decision and execution are strictly sequential. Let $d_{\mathrm{dec}}$ be the time from $t_u$ until the revision takes effect and $d_{\mathrm{exec}}$ the additional time until the action is complete. For given durations, if completion exactly at each deadline is allowed, both constraints reduce to

$$
t_u+d_{\mathrm{dec}}\leq \min\{t_d,\ T-d_{\mathrm{exec}}\}.
$$

The earlier of these two times is the last opportunity to complete the revision. Lengthy execution may make a decision at $t_d$ too late, even if the decision maker still has authority to revise it. Here $d=(t_u-t_r)+d_{\mathrm{dec}}+d_{\mathrm{exec}}$ already includes the recipient's wait. If either deadline requires strictly earlier completion, apply a strict inequality to that constraint separately. If execution can begin only at a shift or batch boundary, missing one start means waiting for the next. Recalculate using actual possible starts. Subtracting a fixed average duration would miss that wait.

**With streaming delivery, verification can overlap generation.** Record availability and processing start times separately for usable portions and for work requiring the whole result. If $t_r$ denotes completion of the entire result, count only unfinished verification and subsequent work from that point. The start of verification for the first portion cannot stand in for $t_u$ for the whole result. Exclude time already spent verifying during generation.

**For parallel work, queues, or repeated calls, follow the dependencies.** Each step must wait for its predecessors to finish, required inputs to become available, and qualified resources to be free. If all branches must finish, the last one determines readiness. If any qualifying result suffices, use the earliest one that qualifies and account separately for resources still occupied by other branches. Critical path analysis captures precedence constraints. Shared resources may also force otherwise parallel steps to run in sequence. [28, 29]

For a downstream call, subtract the time still required after its return from the time remaining to the original deadline. Check how many waits, calls, and retries can fit. Remote calls can propagate the remaining time, but work already launched may continue after the caller stops waiting. [30] If the configured timeout exceeds the available time, establish when work actually stops, when an alternative starts, and when resources become free.

## 3.3 Determine what the timing evidence supports

**When a request can be traced, measure elapsed time directly from its trigger until the required result becomes usable.** Use component records to locate waits. Distributed traces can connect calls and record their start and end times. If traces sample only some calls or end at the server response, investigate both missing requests and the recipient's experience. [31, 32] Keep separate statuses and known durations for unanswered, rejected, canceled, and referred requests. Successful responses alone describe the latency distribution for that subset.

**When only stage statistics exist, limit the claim.** For parallel work that waits for several branches, an occasional long delay in one branch can hold up the whole delivery. In a sequence, different requests may be slowest at different stages. [33, 34] Adding the 99th percentiles of individual stages generally does not yield the 99th percentile of total elapsed time.

Suppose every request passes through the same finite sequence of stages with no overlap and all waiting included. Let $D_j$ be the duration of stage $j$ and $b_j$ its time budget, fixed in advance. If reliable bounds $\Pr(D_j>b_j)\leq\varepsilon_j$ hold for each stage in the same target population of requests, then

$$
\Pr\!\left(\sum_j D_j>\sum_j b_j\right)
\leq \Pr\!\left(\bigcup_j\{D_j>b_j\}\right)
\leq \min\!\left\{1,\sum_j\varepsilon_j\right\}.
$$

If total time exceeds the sum of the budgets, at least one stage must exceed its own budget. This conservative *union bound* requires no independence between stages. If it is too loose to settle the decision, prioritize measuring elapsed time across the entire request. Percentiles from mismatched loads or populations cannot serve directly as probability guarantees here.

**Where should timing start when results arrive at different times?** To bound the probability that a request in the target population misses at least one deadline, start at the request trigger $t_s$ where possible. Include the time until the result becomes usable, $t_r-t_s$, in the first stage and the wait until the recipient is ready, $t_u-t_r$, in the second. Under the sequential assumptions in §3.2, check the cumulative budgets through each deadline.

| Deadline | Budgets to include from the trigger | Maximum sum |
|---|---|---|
| Revision takes effect | Retrieval, inference, delivery, waiting, and all steps to complete the revision | $t_d-t_s$ |
| Action is complete | All preceding stages plus the remaining steps through action completion | $T-t_s$ |

For a strict deadline, the corresponding sum must also be strictly below the available time. If both budget conditions hold for every target request, missing either deadline implies at least one stage exceeded its budget. The same union bound therefore covers both deadlines together. Checking only action completion leaves the revision deadline unprotected.

If timing starts at $t_r$, check the two cumulative downstream budgets for every request against $t_d-t_r$ and $T-t_r$. With fixed deadlines and guaranteed delivery of every result, a supported upper bound on the arrival time can serve for both checks. **Using the mean arrival time conceals risk for late arrivals.** An overrun probability measured only for requests with timely results applies only to that subset.

**How can a conditional bound cover all requests when timely upstream delivery is uncertain?** Let $q$ be the fraction of requests for which the result arrives with time to accommodate both downstream budgets. If $q>0$, use only that group to bound the conditional probability of missing at least one deadline by $\varepsilon_{\mathrm{down}}$. Counting every remaining request, including nondelivery and late arrival, as a possible miss gives the conservative overall bound $(1-q)+q\varepsilon_{\mathrm{down}}$. If $q=0$, this approach yields only the bound 1. Performance among timely arrivals leaves $q$ to be established separately. The calculation leaves each request's actual status intact, including pending verification, cancellation, or referral. Document how sample proportions and observed miss rates were estimated. Neither by itself guarantees future performance.

Distinguish **observed durations, estimates at the expected load, and defensible upper bounds under specified conditions**. Even predictable inference times leave queuing, batching, competition for resources, and admission decisions to determine which requests the service can complete on time. [35] If every request must meet its deadline, check the permitted load range, bounds for all necessary steps, and authorized responses outside that range. For a required proportion, establish the population and weights under [Chapter VI §4.1](../success/rates.md#41-choose-the-unit-of-assessment-and-its-weight). Then [Chapter VI §3](../success/deadlines.md#3-determine-which-deadlines-each-request-must-meet-together) determines which requests count and what constitutes a late delivery.

## Sources

[28] Kelley JE Jr (1961). [Critical-Path Planning and Scheduling: Mathematical Basis](https://doi.org/10.1287/opre.9.3.296). *Operations Research*, 9(3), 296–320.

[29] U.S. Government Accountability Office (2015). [GAO Schedule Assessment Guide: Best Practices for Project Schedules](https://www.gao.gov/assets/gao-16-89g.pdf). GAO-16-89G, best practices 3 and 6.

[30] gRPC Authors (2025). [Deadlines](https://grpc.io/docs/guides/deadlines/). *gRPC Guides*, call cancellation, deadline propagation, and remaining time.

[31] OpenTelemetry Authors. [Traces Data Model](https://opentelemetry.io/docs/specs/otel/trace/data-model/). *OpenTelemetry Specification*, operation start and end times and relationships in traces.

[32] Sigelman BH, Barroso LA, Burrows M, et al. (2010). [Dapper, a Large-Scale Distributed Systems Tracing Infrastructure](https://research.google/pubs/dapper-a-large-scale-distributed-systems-tracing-infrastructure/). Google Research, distributed tracing and sampling.

[33] Dean J, Barroso LA (2013). [The Tail at Scale](https://doi.org/10.1145/2408776.2408794). *Communications of the ACM*, 56(2), 74–80.

[34] Jones C, Wilkes J, Murphy N, Smith C (2016). [Service Level Objectives](https://sre.google/sre-book/service-level-objectives/). *Site Reliability Engineering*, chapter 4, measurement points and latency percentiles.

[35] Gujarati A, Karimi R, Alzayat S, et al. (2020). [Serving DNNs like Clockwork: Performance Predictability from the Bottom Up](https://www.usenix.org/conference/osdi20/presentation/gujarati). *OSDI ’20*, 443–462, inference time, batching, and deadlines.
