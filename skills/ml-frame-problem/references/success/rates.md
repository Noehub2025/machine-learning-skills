# 4. Assess overall compliance from individual records

## 4.1 Choose the unit of assessment and its weight

Following [Chapter II §1.3](../use/requests.md#13-fix-the-denominator-and-separate-arrivals-processing-and-closure), let $N_P$ count eligible requests that arose during period $P$. Keep them in their original period even if a response never arrives or the request is later referred, deferred, or canceled. If an official rule also counts by delivery period, retain that calculation and show where later completions and permanent omissions appear.

| Question | Aggregation | What changes the interpretation? |
|---|---|---|
| What does a typical request receive? | Apply the request weights in [Chapter II §2.2](../use/units.md#22-decide-whether-requests-or-objects-should-carry-equal-weight). | Frequent users contribute more. Retries add no weight to a request. |
| What service does an individual object receive? | Use the object weights in [Chapter II §2.2](../use/units.md#22-decide-whether-requests-or-objects-should-carry-equal-weight) for average experience. | If any serious harm disqualifies an object, check that event directly. People who never initiated a request require a separate access criterion. |
| What happens over one allocation cycle? | Include the entire population sharing the available places over the period, both selected and unselected. | Deferral may shift the burden to the next period. When several requests share a consequence, count it once per agreed unit. |
| Can the service sustain performance? | State how fixed periods or rolling windows are defined. Choose the unit to count and decide whether each window must pass. | An average across windows can conceal a breach in one window. Apply the agreed empty-window rule (§4.3). |

**How often should a request count in overlapping windows?** For a typical request, count each distinct request once over the period. For a typical window, give each applicable window's rate equal weight. Pooling the window counts instead weights busier windows more heavily and counts each request once for every window containing it. Use that measure only if repeated appearances are the intended unit. If every window must meet a minimum, check each separately, even when the aggregate meets the target.

**Does incomplete feedback change the result?** With unequal group sizes, a pooled mean and an average of group means can differ. [34, 35] Keep the original weights when checking compliance. If feedback is missing, use §4.3 to bound the result before changing the population or declaring the requirement unresolved.

**Assess a group requirement within that group.** Specify when and how to establish membership and what to do when it is unknown. If the requirement concerns an intersection of attributes, checking each attribute separately cannot establish compliance at the intersection. [36] Several group requirements can apply to one request. Adding counts across overlapping groups double-counts members. If membership is unclear, identify which group denominators or conclusions could change.

## 4.2 Separate direct answers, their quality, and final outcomes

Keep the original population and count each request once across paths. Higher quality among direct answers can reflect changed coverage. Follow referrals to the agreed completion event. For a dispute about that event, settle [which duty closes](closure.md#12-assess-exception-handling-separately-from-the-original-delivery) first. Use validation for the actual scoring procedure.

Define whether a direct answer must be complete or timely and how valid empty results and reduced responses count. Retain incorrect answers in the direct answer count when assessing answer quality. If the terms also specify a rate of valid and correct deliveries, report that joint requirement separately.

Suppose $n$ of the $N_P>0$ requests received direct answers under this definition, $s$ of those answers met the quality requirement, and both facts are known for all relevant requests. The direct answer rate is $n/N_P$. For $n>0$, the fraction meeting the quality requirement among direct answers is $s/n$. Their product $s/N_P$ is the share of all requests receiving a satisfactory direct answer. If $n=0$, there are zero satisfactory direct answers and quality among direct answers is undefined.

Changing the threshold for answering or the scope of referral changes which requests remain for scoring. Research on selective prediction distinguishes coverage from the risk of error among answered requests. Overall performance on answered requests can improve even as performance for a particular group deteriorates. [37, 38] For each relevant group, examine how many requests received direct answers, which followed other routes, and what they ultimately received.

**Trace final outcomes from the original requests.** Review may correct a wrong direct answer. A correct answer may arrive too late to help. A correct result delivered in time after referral can count toward final success. Include the cost of referral. If routes are mutually exclusive and exhaustive, weight comparable final success rates by the fraction of requests on each route. When a request takes several routes, classify it by its final disposition or combine its records first. Multiple attempts cannot count as multiple successes. Use §4.3 to preserve uncertainty about outstanding outcomes.

## 4.3 Determine what incomplete outcomes or denominators already establish

If every eligible request must succeed, one confirmed failure defeats that claim. An unresolved case prevents proof unless the terms already settle its status. Use the relevant bound below only if missing evidence could change acceptance.

For an applicable binary requirement, distinguish confirmed successes, confirmed failures, and unresolved cases. Report separately the cases that evidence establishes as inapplicable. If an official rule denies acceptance when proof is late, apply it and state whether the underlying outcome remains unknown.

### Fixed batch with known eligibility

**Known positive denominator.** Consider a fixed batch of $N>0$ equally weighted applicable units and use unrounded rates. Set $N=N_P$ if the scope covers exactly all eligible requests arising during the period. Let $S$ denote confirmed successes, $F$ confirmed failures, and $U=N-S-F$ unresolved cases. Suppose attribution is correct, the three categories are mutually exclusive and exhaustive, and confirmed findings will stand. The proportion $p$ that would qualify with complete outcomes satisfies

$$
\frac{S}{N}\ \le\ p\ \le\ \frac{S+U}{N}=1-\frac{F}{N}.
$$

The lower end counts only confirmed successes. The upper end allows every unresolved case to succeed. These finite-batch bounds illustrate partial identification with incomplete observations. [39] They assign no outcome to an unresolved case and assume no similarity between cases with and without feedback. Additional constraints such as a shared quota may make one or both endpoints unattainable.

If the rule weights objects equally by their individual request success rates and every object has a known positive request count, calculate the bounds within each object first. Average the lower bounds and the upper bounds separately. Pooling counts would give equal weight to requests.

Return to a binary requirement that counts each applicable unit once. For a minimum rate $0\le r\le 1$, set $K=\lceil rN\rceil$.

- If $S\ge K$, the requirement holds. Delivery and evidence obligations for the remaining requests still apply.
- If $S+U<K$, even success on every remaining unit cannot meet the requirement. Record failure and continue any work still due.
- If $S<K\le S+U$, the counts alone leave the decision open. Use [Chapter IX §4.2](../feasibility/proof.md#42-does-the-known-portion-suffice-for-a-decision) to check whether other constraints settle it and how many additional outcomes could do so.

For a rate strictly greater than $r$, the required count becomes $\lfloor rN\rfloor+1$. If every unit must qualify, one confirmed failure suffices to reject the batch.

### Bounded scores, open periods or uncertain eligibility

**Bounded scores can also support early decisions.** Suppose acceptance depends on the arithmetic mean and each applicable unit has a score within known limits $[L_{\min},L_{\max}]$. Let $A$ be the sum of verified scores and $U$ the number still unknown. For these $N$ equally weighted units the complete mean $\bar L$ satisfies

$$
\frac{A+U L_{\min}}{N}\ \le\ \bar L\ \le\ \frac{A+U L_{\max}}{N}.
$$

For a minimum mean score, accept if the lower bound meets the threshold and reject if the upper bound falls short. For a maximum mean loss, accept if the upper bound stays within the limit and reject if the lower bound exceeds it. Otherwise seek more evidence. The endpoints bound possible values. Never record them as observations for missing units. If rating categories express only order, establish whether taking their arithmetic mean is justified. In the absence of a reliable upper limit on loss, the largest observed loss cannot cap losses on unresolved cases.

**Minimum selection rate at period end.** Establish what counts as selection and when it becomes irrevocable. With a known number of eligible objects, include those awaiting a decision among the unresolved cases. If the remaining places reliably cap further selections, tighten the upper bound on additional selections to the smaller of the unresolved count and the remaining places. Adequate capacity alone cannot guarantee compliance. Check subsequent arrivals and the choices permitted at each decision.

**Uncertain denominator.** Distinguish unresolved eligibility, an open period, and missing group membership. The current processed count cannot stand in for the final denominator. Retain every potentially eligible unit and check how each permissible addition affects both numerator and denominator. Decide early only if all compatible cases lead to the same conclusion. If any could yield a zero denominator, settle the empty-group rule first.

**Zero denominator.** The rate is undefined. Agree in advance whether to report no applicable units for the period, extend observation under agreed conditions, or follow a specified official rule. An extension changes the scope and requires prior agreement. An empty group supplies no evidence of good performance. Some engineering measurement standards explicitly leave rates undefined for an empty sample. [40]

## 4.4 Distinguish pending evidence, irrecoverable gaps, and missed evidence deadlines

| Status of evidence | What can be concluded now | What to do next |
|---|---|---|
| Feedback is not due yet or may still arrive. | Retain established facts about content, handover, and timing, together with the original denominator and unresolved cases. | At the agreed time, the party responsible for feedback checks receipt, version, and attribution and updates the affected findings. |
| Feedback arrived but the evidence linking it to a request expired. | Retain only supported facts. Never assign an unlinked outcome to a similar request. | The record owner checks independent, permitted evidence. After restoring the link, establish which details of the version, action, and original inputs remain recoverable. |
| Required records expired and no substitute remains. | Identify individual and aggregate questions that the remaining material cannot resolve. Preserve any valid bounds. | Record the gap as irrecoverable and explain the implications for formal acceptance and future evidence retention. |
| A separate deadline for evidence has passed. | If the evidence establishes that no adequate proof arrived by then, the party failed its duty to supply proof on time. | Reliable late proof may update the finding on the underlying outcome under the revision rules. Retain the finding as of the original deadline. |

An incorrect link can assign the outcome of one request to another. Missing links can systematically obscure outcomes for some groups. [41] Even if new evidence leaves the acceptance decision unchanged, update what has been verified, which records are missing, and when to check again. A reliable batch total may settle an overall threshold while leaving individual outcomes, subgroup performance, and joint compliance on the same request unresolved.

## Sources

[34] Kahan BC, Li F, Copas AJ, Harhay MO (2023). [Estimands in cluster-randomized trials: choosing analyses that answer the right question](https://doi.org/10.1093/ije/dyac131). *International Journal of Epidemiology*, 52(1), 107–118.

[35] Google Cloud (2026). [Concepts in service monitoring](https://docs.cloud.google.com/stackdriver/docs/solutions/slo-monitoring). *Google Cloud Observability*, “Compliance periods” and “Compliance in request- and windows-based SLOs.”

[36] Kearns M, Neel S, Roth A, Wu ZS (2018). [Preventing Fairness Gerrymandering: Auditing and Learning for Subgroup Fairness](https://proceedings.mlr.press/v80/kearns18a.html). *ICML*, PMLR 80, 2564–2572, §1, Example 1.1.

[37] El-Yaniv R, Wiener Y (2010). [On the Foundations of Noise-free Selective Classification](https://jmlr.org/papers/volume11/el-yaniv10a/el-yaniv10a.pdf). *Journal of Machine Learning Research*, 11(53), 1605–1641, §2, Definitions 1 and 2.

[38] Jones E, Sagawa S, Koh PW, et al. (2021). [Selective Classification Can Magnify Disparities Across Groups](https://openreview.net/forum?id=N0M_4BkQ05i). *ICLR*, §4, Figures 2 and 3, and §5, Proposition 1.

[39] Horowitz JL, Manski CF (2001). [Imprecise Identification from Incomplete Data](https://isipta01.sipta.org/proceedings/s016.pdf). *Proceedings of the Second International Symposium on Imprecise Probabilities and Their Applications*, 213–218, §2.1, equations (1)–(2), and §2.2.

[40] Almes G, Kalidindi S, Zekauskas M, Morton A (ed., 2016). [A One-Way Loss Metric for IP Performance Metrics (IPPM)](https://www.rfc-editor.org/rfc/rfc7680.html). *IETF*, STD 82, RFC 7680, §§2.3–2.5 and 4.1.

[41] Harron KL, Doidge JC, Knight HE, et al. (2017). [A guide to evaluating linkage quality for the analysis of linked data](https://doi.org/10.1093/ije/dyx177). *International Journal of Epidemiology*, 46(5), 1699–1710, “Why is linkage error important?”
