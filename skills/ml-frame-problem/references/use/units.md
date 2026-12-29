# 2. Relate requests, objects, decisions and consequences

## 2.1 Trace the units involved in a single use

Work in both directions from a defined request. Identify the facts and records establishing the obligation, then the decision or direct use that depends on delivery. Expand relationships where the units do not correspond one to one and that difference affects counts or responsibility.

| Relationship | What complicates the judgment | What to preserve |
|---|---|---|
| Facts, records and requests | One fact generates several records, or one record covers several requests. | Identifiers for each and the evidence linking them |
| Requests and objects | One request covers a set, or one object appears at several times. | Object identity, set membership and when membership is determined |
| Requests and decisions | One joint choice uses several answers, or several choices use the same answer. | Which results must be considered together and which decisions can be made separately |
| Decisions, actions and consequences | A decision involves several actions or affects people who never receive the result. | Who acts, who is affected, shared consequences and their duration |

Event specifications allow several events to represent one occurrence. Research on object-centric process mining shows how organizing all events around a single type of object identifier can duplicate shared events or impose a sequence on unrelated operations. Preserve the underlying relationships. After expanding records for computation, it should still be possible to recover the original counts of requests and joint decisions. [17, 18]

Model development uses its own units. An example can specify the object, the forecast origin and a separate cutoff for the information admissible at that origin. A delivery may require many predictions, and repeated computations may support one delivery. Training example counts do not determine obligation counts. [19]

For content delivered directly, trace its use and consequences. When several recipients use the same answer, determine what each needs and whether missing one delivery would cause a separate loss. Consult [Chapter VII §1](../tasks/boundaries.md#1-distinguish-shared-task-definitions-from-separate-obligations) before assuming one task. Downstream use establishes dependence. Check authorization separately. [20]

## 2.2 Decide whether requests or objects should carry equal weight

Frequent users or objects account for a larger share of all requests. Decide whether the outcome of interest is that of **a typical request** or **a typical object's average experience across requests**. The distinction parallels individual and cluster weighting in studies of groups. [21]

Suppose each request belongs to one object, outcomes are comparable and admit arithmetic means, and no consequence is credited twice. Let $J>0$ objects each have at least one eligible request during the period. For object $j$, let $n_j$ be its request count and $\bar y_j$ the mean outcome across those requests. Then

$$
\bar y_{\mathrm{req}}=\frac{\sum_{j=1}^{J}n_j\bar y_j}{\sum_{j=1}^{J}n_j},
\qquad
\bar y_{\mathrm{obj}}=\frac{1}{J}\sum_{j=1}^{J}\bar y_j.
$$

The first mean weights requests equally. The second averages within objects and then weights objects equally. They can differ when frequency is associated with mean outcome. Both cover only objects with requests. If the service goal includes objects with none, define an outcome for them over the period. Their mean per request is undefined, so assigning zero is unjustified.

**When outcomes are missing, check whom each mean represents.** Suppose outcomes are known for $o_j$ requests by the observation cutoff, with $0\le o_j\le n_j$.

- With at least one observed outcome, averaging only observed requests changes the weight for object $j$ from $n_j/\sum_k n_k$ to $o_j/\sum_k o_k$. Different feedback completeness for frequent and infrequent objects changes their relative weights.
- With equal object weights, objects with $o_j=0$ have no observed mean. Excluding them narrows the population. Even if every object has some feedback, systematic differences between observed and missing or delayed outcomes can distort both means.

Distinguish the response status in [§1.4](requests.md#14-separate-a-change-in-response-rate-from-a-change-in-scope) from the feedback status in [§3.4](timing.md#34-distinguish-occurrence-information-availability-and-feedback-arrival). Count a verified consequence of nonresponse under the agreed rule. Keep requests with unresolved referrals or delayed feedback and mark their unknown outcomes as missing. Do not fill them with zeros. [6, 13, 14]

If the concern is whether an object suffers at least one serious harm during the period, define that event directly. Mean harm per request answers a different question. [Chapter VI §4.1](../success/rates.md#41-choose-the-unit-of-assessment-and-its-weight) defines acceptance criteria. Validation addresses estimation and uncertainty.

## 2.3 Identify shared consequences and displaced work

When **several paths lead to one consequence**, avoid counting it repeatedly. When **handling one request affects outcomes for others**, extend the analysis to the affected requests. In causal inference, dependence of one object's outcome on how others are treated is called *interference*. [22, 23]

Start with a single change of interest and trace all records, requests and actions that refer to it. Repeated alerts can concern a single event. Each adds work, but the event occurs once. Keep both units if the project requires alerts as specified and timely detection of the underlying event. [24]

Check whether prioritizing a request uses time, slots or computing resources that others need. If so, identify the requests subject to the same allocation decision. Define a **full allocation period** long enough to cover the decision and material effects on later work. If a backlog, resource commitments or delayed consequences persist, extend observation or record the closing state and costs still to come. Daily totals can conceal effects across days. [23, 25]

Report processing volume by request if useful. Count shared gains once for the affected population and period. For cost allocation, state the basis and reconcile the amounts to the total. An accounting allocation alone cannot establish each request's contribution.

## Sources

[6] Wei D (2021). [Decision-Making Under Selective Labels: Optimal Finite-Domain Policies and Beyond](https://proceedings.mlr.press/v139/wei21a.html). *ICML*, PMLR 139, §2.

[13] Geifman Y, El-Yaniv R (2017). [Selective Classification for Deep Neural Networks](https://proceedings.neurips.cc/paper_files/paper/2017/file/4a8423d5e91fda00bb7e46540e2b0cf1-Paper.pdf). *Advances in Neural Information Processing Systems*, 30, §2.

[14] Mozannar H, Sontag D (2020). [Consistent Estimators for Learning to Defer to an Expert](https://proceedings.mlr.press/v119/mozannar20b.html). *ICML*, PMLR 119, 7076–7087, equation (1).

[17] CloudEvents Authors (2022). [CloudEvents Specification 1.0.2](https://github.com/cloudevents/spec/blob/v1.0.2/cloudevents/spec.md). Definitions of event, occurrence and event identity.

[18] van der Aalst WMP (2019). [Object-Centric Process Mining: Dealing with Divergence and Convergence in Event Data](https://doi.org/10.1007/978-3-030-30446-1_1). *Software Engineering and Formal Methods*, 3–25.

[19] Robinson J, Ranjan R, Hu W, et al. (2024). [RelBench: A Benchmark for Deep Learning on Relational Databases](https://proceedings.neurips.cc/paper_files/paper/2024/hash/25cd345233c65fac1fec0ce61d0f7836-Abstract-Datasets_and_Benchmarks_Track.html). *NeurIPS*, 37, §2.

[20] Sculley D, Holt G, Golovin D, et al. (2015). [Hidden Technical Debt in Machine Learning Systems](https://proceedings.neurips.cc/paper_files/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf). *Advances in Neural Information Processing Systems*, 28, §§2, 4 and 7.

[21] Kahan BC, Li F, Copas AJ, Harhay MO (2023). [Estimands in cluster-randomized trials: choosing analyses that answer the right question](https://doi.org/10.1093/ije/dyac131). *International Journal of Epidemiology*, 52(1), 107–118.

[22] Hudgens MG, Halloran ME (2008). [Toward Causal Inference With Interference](https://doi.org/10.1198/016214508000000292). *Journal of the American Statistical Association*, 103(482), 832–842, §2.

[23] Kastelman D, Ramesh R (2018). [Switchback Tests and Randomized Experimentation Under Network Effects at DoorDash](https://careersatdoordash.com/blog/switchback-tests-and-randomized-experimentation-under-network-effects-at-doordash/). *DoorDash Engineering*, interference through shared resources.

[24] Yèche H, Burger M, Veshchezerova D, Rätsch G (2024). [Dynamic Survival Analysis for Early Event Prediction](https://proceedings.mlr.press/v248/yeche24a.html). *CHIL*, PMLR 248, 540–557, §4.1.

[25] Bojinov I, Simchi-Levi D, Zhao J (2023). [Design and Analysis of Switchback Experiments](https://doi.org/10.1287/mnsc.2022.4583). *Management Science*, 69(7), 3759–3777.
