# 3. Determine which deadlines each request must meet together

## 3.1 Stop the clock at the event named in the commitment

Use [Chapter V §3](../conditions/deadlines.md#3-work-backward-from-each-deadline-to-the-latest-time-the-result-must-be-ready) to specify the start, required event, observation point, precise cutoff, and records that establish the event time for each deadline. If a time allowance starts at the request trigger $t_s$, it includes any wait before acceptance. With a fixed deadline, queuing, retries, and referral usually reduce the time left. Verify availability of the complete user-facing result at the user’s end. Success reports from every internal stage can still miss a failed final handover. [28, 29]

| Deadline | What must have happened by then? | Insufficient evidence |
|---|---|---|
| First response | The designated recipient received the required type of response. Specify whether progress reports, refusals, and errors each count. | Internal queuing or a message sent to the wrong endpoint. |
| Complete delivery | The recipient can obtain and use the required version as agreed. Check its availability time $t_r$. | Some material arrived, or the server finished sending but the recipient still cannot read the result. |
| Change of decision | Where a change is necessary and permitted, the authorized party made it effective at the designated stage by the applicable cutoff $t_d$. | Someone conveyed a recommendation but the decision remained unchanged. |
| Action | The action reached the agreed state of completion by the applicable cutoff $T$. | Submission, acceptance, or the start of processing. |
| Evidence | The designated verifier can obtain sufficient evidence with clear attribution. | The record shows timely action but has yet to reach the verifier. |

If the only commitment is timely availability of the finished work, use $t_r$ for that version. In [Chapter II §3.3](../use/timing.md#33-check-whether-the-decision-can-change-and-the-action-can-finish-in-time), $t_u$ is the earliest the recipient can begin using the result. It may be later if the recipient must wait for other material or people. If review of the first section can start early, record when it became available and when checking began. Unless the terms say otherwise, the first section cannot stand in for the full manuscript, and the reviewer’s queue adds no time to delivery of the finished manuscript.

**Distinguish “before” from “no later than.”** For a deadline $b$, the former requires an event time strictly less than $b$. The latter allows equality. If timestamp resolution or clock discrepancies place the event only within a closed interval $[a_1,a_2]$, the inclusive rule confirms timeliness for $a_2\le b$ and lateness for $a_1>b$. Under the strict rule the conditions become $a_2<b$ and $a_1\ge b$. In other cases seek reliable evidence of event order. If a relative time limit also has an uncertain start, combine uncertainty at both ends with known event order to bound the possible duration before comparing it with the limit. Different systems’ clocks may be out of sync. [30]

An action and arrival of its record can occur at different times. [31] If a late acknowledgment reliably establishes timely effect, update the finding on the action and retain any missed confirmation deadline. If receipt of confirmation is a prerequisite for the next step, check whether that step can start in time. Where the terms cover only the effect of the action, a late acknowledgment creates no additional breach.

## 3.2 When do separate rates establish joint compliance?

Spell out the timing requirement. Must every request finish on time, must each step meet its own minimum rate, or must a minimum fraction of requests meet every deadline? Some service specifications check all applicable requirements within each time window. Some inference benchmarks check multiple time limits per request and count requests meeting all of them. [32, 33] Dividing that count by measurement duration gives the throughput of qualifying requests. Dividing it by all applicable requests gives the joint compliance rate.

**With only two separate rates, check whether they suffice.** Suppose the batch contains at least one request and every request requires both a timely decision change and timely action. Let $p_1,p_2$ be the respective on-time rates and $p_{12}$ the fraction meeting both deadlines. Compute the rates from complete counts without rounding.

$$
\max(0,p_1+p_2-1)\ \le\ p_{12}\ \le\ \min(p_1,p_2).
$$

Requests meeting both deadlines form a subset of each on-time set, which gives the upper bound. When the two counts sum to more than the batch size, the excess must come from requests counted twice. This gives the lower bound. The lower bound occurs when the two sets of late requests overlap as little as possible. The upper bound occurs when the smaller set of late requests lies entirely within the larger. These patterns have different consequences for the number of requests that complete all the work on time.

For a requirement $p_{12}\ge r$, a lower bound of at least $r$ confirms compliance. An upper bound below $r$ confirms failure. Otherwise, obtain the count meeting both deadlines or missing both. Either count suffices without reconstructing every step. Multiplying the two marginal rates generally gives the wrong joint rate. If the terms instead set separate targets, compare each rate with its own threshold. No further joint test is necessary.

**How do several deadlines combine?** Suppose every equally weighted request in the batch faces the same $k$ deadlines. Let $p_j$ be the on-time rate for deadline $j$, with the entire batch as denominator, and let $p_{\mathrm{all}}$ be the fraction meeting every deadline. The Fréchet bounds are

$$
\max\!\left(0,\,1-\sum_{j=1}^{k}(1-p_j)\right)
\ \le\ p_{\mathrm{all}}\ \le\ \min_{1\le j\le k}p_j.
$$

Count each request that missed any deadline once. The resulting fraction of the batch cannot exceed the sum of the individual miss rates. Subtract that upper bound from one and take zero if the result is negative. This gives the lower bound on joint compliance. The argument uses the same union bound as [Chapter V §3.3](../conditions/deadlines.md#33-determine-what-the-timing-evidence-supports) and requires no independence assumption. If the bounds still straddle the acceptance threshold, obtain the number of distinct requests that missed at least one deadline. For deadlines specific to certain routes, establish applicability under §3.3 first. The bounds apply to any common set of requirements with the same nonnegative weights and positive total weight. Use the share of total weight in place of each count fraction. The weight of the joint successes cannot exceed the weight meeting any one requirement.

**If denominators differ, check whether the second rate is conditional.** A subsequent on-time rate calculated only among requests whose results arrived on time is conditional on timely arrival. If the second denominator contains exactly all first-step successes and their outcomes are known, multiply the first rate by that conditional rate to obtain the joint rate. This identity follows from the counts and requires no independence assumption. With no first-step successes, the joint count is zero and the conditional rate is undefined. If the second denominator also excludes requests with missing feedback, the product no longer has this justification.

## 3.3 Check shared commitments across different routes

List common requirements first, then additional conditions for direct answers, referrals, reduced service, and other routes. Check each request against the rules that apply. A handover deadline triggered only by actual referral does not apply to a request that stayed on its original route. If referral was required but never initiated, assess the duty to initiate it. If that duty is uncertain, verify the trigger first.

For a request that must finish on time throughout, establish whether an authorized route fulfilled the commitment and met every common requirement. After failure on the original route, timely delivery of a permitted substitute can meet the final requirement. Preserve any separate finding on a mandatory response deadline for the original route. Conversely, one confirmed late mandatory step without an equivalent substitute already disproves timely completion, even if other steps remain unresolved.

Keep undelivered, referred, or canceled requests in the denominator whenever the original rule includes them. Confirmed absence of a required delivery by its deadline establishes failure on timeliness even if the eventual duration remains unknown. The time budget in [Chapter V §3.3](../conditions/deadlines.md#33-determine-what-the-timing-evidence-supports) helps assess in advance whether a commitment is supportable. Acceptance after the period depends on which specified events actually occurred together.

## Sources

[28] Thurgood S, Ferguson D, Hidalgo A, Beyer B (2018). [Implementing SLOs](https://sre.google/workbook/implementing-slos/). *The Site Reliability Workbook*, Chapter 2 on service indicators and user experience.

[29] Sodt R, Maravić I, Luo G, O’Connor G, Ward K (2018). [Data Processing Pipelines](https://sre.google/workbook/data-processing/). *The Site Reliability Workbook*, Chapter 13 on end-to-end measurement.

[30] Google Cloud. [TrueTime and external consistency](https://docs.cloud.google.com/spanner/docs/true-time-external-consistency). *Spanner*, Clock uncertainty and commit visibility.

[31] Akidau T, Bradshaw R, Chambers C, et al. (2015). [The Dataflow Model: A Practical Approach to Balancing Correctness, Latency, and Cost in Massive-Scale, Unbounded, Out-of-Order Data Processing](https://vldb.org/pvldb/vol8/p1792-Akidau.pdf). *Proceedings of the VLDB Endowment*, 8(12), 1792–1803, §§1.3 and 2.3.

[32] Mirsky G, Halpern J, Min X, et al. (2024). [Precision Availability Metrics (PAMs) for Services Governed by Service Level Objectives (SLOs)](https://www.rfc-editor.org/rfc/rfc9544.html). *IETF*, RFC 9544 (Informational), §§3.1 and 4.

[33] vLLM Project (2025). [vllm.benchmarks.serve](https://docs.vllm.ai/en/v0.9.0/api/vllm/benchmarks/serve.html). *vLLM v0.9.0*, `calculate_metrics`, specifically `good_completed` and `request_goodput`.
