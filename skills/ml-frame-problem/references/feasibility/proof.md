# 4. Can fulfillment be demonstrated and sustained after delivery?

## 4.1 Determine when proof is due

Following [Chapter V §2.1](../conditions/feedback.md#21-trace-the-action-taken-to-a-verifiable-record) and [Chapter VI §4.4](../success/rates.md#44-distinguish-pending-evidence-irrecoverable-gaps-and-missed-evidence-deadlines), list the deadlines for actual completion, receipt of evidence, verification of its link to the action, and submission of proof. Specify each fact to be proved under [Chapter III §5](../delivery/exceptions.md#5-specify-evidence-of-execution-and-responses-to-exceptions). Acceptance, execution, external effect, absence of duplicate effects, and subsequent remedies may each require different evidence.

Work backward from the intended conclusion to the minimum records needed. The origin, creation, use, and revision of a record determine how far it can be traced. Retention terms affect whether it can still be checked later. Traceability alone cannot establish truth, and a need to retain records confers no authority to extend retention. [38, 39]

| Finding | Supported judgment | Next step |
|---|---|---|
| Feedback is still developing and the means of linkage remain valid. | Retain confirmed delivery facts. Leave the benefit open. | Identify the earliest reassessment, the latest opportunity to obtain evidence, and work that can continue in between. |
| Feedback exists but the original mapping is lost. | Similar timing or content alone cannot establish which result it belongs to. | Look for independent identifiers, acknowledgments, or other permitted evidence. If linkage can be recovered, check separately whether the version used can be reconstructed. |
| Evidence arrived after a binding deadline for proof. | Proof is late. If the terms allow, the evidence may still establish actual completion. | Preserve the deadline and actual receipt time. Record later assessment, tracing, and remediation separately. |
| No permitted evidence can establish in time whether the operation took effect. | A definitive answer cannot be guaranteed by the deadline. | Investigate independent verification. A change to reporting pending status on time requires separate approval, a responsible investigator, and a deadline for closure. |

For a commitment to future traceability of each case, check whether identifiers, versions, access rights, and verification capacity can survive until the last agreed check. If the terms permit creating reliable evidence early and retaining it until the last check, verify that it supports the required judgment. Losing original inputs may preclude recomputation while leaving the identity of the decision maker and the decision verifiable. Treat a record gap as a conflict in the proof requirement itself only after ruling out all qualifying substitutes.

## 4.2 Does the known portion suffice for a decision?

**How many more outcomes could settle the batch decision?** Under [Chapter VI §4.3](../success/rates.md#43-determine-what-incomplete-outcomes-or-denominators-already-establish), find the required number of successes $K$ for the target rate $r$ and its equality rule. Use a fixed batch of equally weighted units with $S$ confirmed successes and $U$ unresolved cases. Retain all outcomes compatible with the known facts. [40] If the bounds already settle acceptance, stop investigating for that judgment. Preserve individual proof and remedy obligations. A failed batch still leaves other plans open.

For $S<K\le S+U$, first check whether a shared constraint narrows the range. Otherwise $K-S$ further successes establish compliance and $S+U-K+1$ further failures establish failure. Inspecting the smaller number of cases cannot guarantee a decision because checks may reveal both outcomes. Recompute the bounds when the denominator, weights or confirmed results change. For bounded losses, use the remaining weights and permitted values. Separate extremes may be unattainable together.

**Would linking the records resolve the question?** For a common population and weights, use the joint bounds in [Chapter VI §3.2](../success/deadlines.md#32-when-do-separate-rates-establish-joint-compliance). [41] When the bounds straddle the threshold, recover which requests missed any requirement. For a rate calculated only among requests reaching a later step, first recover a common denominator or use the appropriate conditional proportions. For sample estimates, ask validation to quantify uncertainty for conclusions that must hold simultaneously.

## 4.3 Would more observations settle the question of proof?

More observations primarily improve precision. They may do little when the observation process cannot identify the required outcome or the assessment rule can rarely pass under the specified conditions.

**How small a failure probability can zero observed failures support?** In a fixed sample of $n>0$ independent, identically distributed binary trials with complete outcomes and true failure probability $p$, the probability of zero failures is $(1-p)^n$. With zero failures, the exact one-sided binomial upper confidence bound at confidence level $1-\alpha$ is $p_{\mathrm{up}}=1-\alpha^{1/n}$ for $0<\alpha<1$. [42] To pass under $p_{\mathrm{up}}\le p_0$ with $0<p_0<1$, even an entirely successful series requires at least

$$
n_{\min}=\left\lceil\frac{\log\alpha}{\log(1-p_0)}\right\rceil .
$$

Use this as an optimistic scheduling check. If the maximum number of eligible independent trials available by the proof deadline is below $n_{\min}$, even universal success cannot pass under this evidence and decision rule. The actual failure rate may still be below $p_0$, and other approved proof methods may remain available. For a bound strictly below $p_0$, use the smallest integer strictly greater than the quotient. No finite series of zero failures proves $p=0$. For prohibited actions, first verify that permission controls and checks before execution cover every route. Use boundary tests to look for gaps.

Repeated attempts on the same object, failures shared across trials, and recording only successful responses can all undermine the trial assumptions. Repeatedly checking results and stopping on success also invalidates automatic reliance on a bound justified only at a fixed time. For decisions at arbitrary times, ask validation to select an inference method compatible with observation and stopping. [43]

**Can the proof rule accept a truly equal process as often as required?** First check the margin and endpoint convention under [Chapter VI §5.4](../success/priorities.md#54-specify-how-to-decide-whether-performance-improved). With a zero margin and a one-sided test that requires excluding equality, the probability of passing under true equality is at most the test level $\alpha_{\mathrm{test}}$. [44] If the required probability is higher, stop seeking a larger sample to resolve this conflict. Ask the responsible party how to proceed when the evidence is inconclusive. Keep the current rule in force unless that party authorizes a change before a new comparison.

## 4.4 Check trials, routine operation, transitions, and exit separately

An unfamiliar process may take longer in a short trial. Extra supervision and heightened initial attention may also reduce oversights. Displaying predictions can change actions and subsequent samples. Before transferring a finding from a before-and-after comparison, check staffing, workload, request mix, opportunities for feedback, and versions. [45–47]

| Operating stage | Facts to verify | What would change the conclusion? |
|---|---|---|
| Transition from trial to routine use | Which temporary support ends? Which independent spot checks, reviews, and handoffs remain? | Without evidence after supervision ends, limit the finding to trial conditions. If supervision was essential, retain its staffing and costs in the calculation. |
| Routine and peak demand | Who can detect missed outcomes? When must recovery start? Who can take over then? | If mandatory rechecks exceed even the upper bound on capacity in that period, rule out the affected guarantee. If peak observations alone are missing, identify what remains open. |
| Ongoing updates | How long from a change to feedback, verification of deterioration, and activation of a qualifying replacement? | If even the fastest update misses the response deadline, check switching or handoff during the transition. If feedback is merely incomplete, retain the period covered by current evidence. |
| Release and migration | Which commitments, versions, and approvals apply separately to new and open requests? What can carry over and what must be repeated? | Check continued use of the old version, authorized migration, and reprocessing separately. If all fail, identify affected open requests and assess new requests independently. |
| Suspension and recovery | Short-term triggers, handling of work in progress, responsibility for remedies, evidence needed to resume, and approving party | Specify who must suspend operations when the agreed condition occurs. Assess the cumulative rate for the period under the original rule. Returning to an earlier version does not automatically satisfy recovery conditions. |
| Permanent exit | Who assumes external commitments, unfinished work, proof, notification, and consequences of actions already in effect? | If timely recovery is binding and all recovery routes fail, reject the transition plan. If recovery is a preference, present residual obligations to the authorized decision maker. |

**Can quality be maintained or restored in time under distribution shift?** Identify the quality requirement at risk, how soon a breach could occur, and the time allowed to respond once triggered. A continuous guarantee allows no unapproved period of noncompliance. The conditional distribution of outcomes given inputs can change while the input distribution stays fixed. Observing only inputs and predictions from a fixed predictor may reveal nothing about such a change. Conversely, an input shift alone cannot establish a quality decline. [48]

Use actual feedback arrival times to reconstruct available labels and the prediction version delivered at each decision. Account separately for time to observe outcomes, accumulate sufficient evidence, label and verify, update or retrain, validate, approve, and switch. For parallel work, follow the critical path. Preserve original predictions separately. Never substitute later corrections for the predictions originally delivered. Requests with available feedback can stand for all requests only if their representativeness is justified. [49]

Compare the earliest possible recovery with the latest permissible recovery from the same starting point. Specify whether equality qualifies. If in a covered scenario the old model can no longer meet the standard and even the earliest recovery misses the deadline, this update alone cannot guarantee fulfillment. Check earlier updates, a route independent of the same signal, or handoff to another authorized party. Mean update time or historical rates of deterioration alone can establish neither certain success nor certain failure. When comparing update frequencies, account for performance losses while the old model remains in service and update costs over the same period. [50]

Pinning a version, migrating during operation, and releasing to a limited population can help contain the effects of changes. Technical records can establish which executions used each version and when traffic changed. The applicable terms govern whether previous approval carries over and whether external effects can be reversed. For ongoing monitoring, human intervention, and retirement procedures, confirm who actually has authority to take over once triggered. [51–53]

If a guarantee depends on continuing spot checks, identify errors they can uncover that would otherwise escape detection, the delay to discovery, and what can still be remedied. Monitoring that reveals mistakes only after they occur cannot replace a check required before the action takes effect.

## Sources

[38] W3C (2013). [PROV-DM: The PROV Data Model](https://www.w3.org/TR/prov-dm/). *W3C Recommendation*, relations for generation, use, and revision.

[39] Joint Task Force (2020). [Security and Privacy Controls for Information Systems and Organizations](https://doi.org/10.6028/NIST.SP.800-53r5). NIST SP 800-53 Rev. 5, AU-4 and AU-11.

[40] Horowitz JL, Manski CF (2001). [Imprecise Identification from Incomplete Data](https://isipta01.sipta.org/proceedings/s016.pdf). *Proceedings of the Second International Symposium on Imprecise Probabilities and Their Applications*, 213–218, §2.1, Equations (1)–(2), and §2.2.

[41] NIST/SEMATECH. [Bonferroni’s method](https://itl.nist.gov/div898/handbook/prc/section4/prc473.htm). *e-Handbook of Statistical Methods*, §7.4.7.3.

[42] Hanley JA, Lippman-Hand A (1983). [If Nothing Goes Wrong, Is Everything All Right? Interpreting Zero Numerators](https://doi.org/10.1001/jama.1983.03330370053031). *JAMA*, 249(13), 1743–1745.

[43] Howard SR, Ramdas A, McAuliffe J, et al. (2021). [Time-uniform, nonparametric, nonasymptotic confidence sequences](https://doi.org/10.1214/20-AOS1991). *The Annals of Statistics*, 49(2), 1055–1080.

[44] U.S. Food and Drug Administration (2016). [Non-Inferiority Clinical Trials to Establish Effectiveness](https://www.fda.gov/media/78504/download). *Guidance for Industry*, §III.A, Figure 3 in §III.C, and §IV.D.

[45] Microsoft Experimentation Platform (2024). [External Validity of Online Experiments: Can We Predict the Future?](https://www.microsoft.com/en-us/research/articles/external-validity-of-online-experiments-can-we-predict-the-future/). *Microsoft Research*.

[46] Parasuraman R, Manzey DH (2010). [Complacency and Bias in Human Use of Automation: An Attentional Integration](https://doi.org/10.1177/0018720810376055). *Human Factors*, 52(3), 381–410.

[47] Perdomo JC, Zrnic T, Mendler-Dünner C, Hardt M (2020). [Performative Prediction](https://proceedings.mlr.press/v119/perdomo20a.html). *ICML*, PMLR 119, 7599–7609, §§1–2.

[48] Žliobaitė I (2010). [Change with Delayed Labeling: When is it Detectable?](https://doi.org/10.1109/ICDMW.2010.49). *IEEE International Conference on Data Mining Workshops*, 843–850.

[49] Grzenda M, Gomes HM, Bifet A (2020). [Delayed labelling evaluation for data streams](https://doi.org/10.1007/s10618-019-00654-y). *Data Mining and Knowledge Discovery*, 34, 1237–1266.

[50] Mahadevan A, Mathioudakis M (2024). [Cost-aware retraining for machine learning](https://doi.org/10.1016/j.knosys.2024.111610). *Knowledge-Based Systems*, 293, 111610, §§4.1–4.2.

[51] Temporal Technologies. [Worker Versioning](https://docs.temporal.io/worker-versioning). *Temporal Documentation*, Pinned Workflows and version overrides.

[52] Warner A, Davidovič Š, Hidalgo A, et al. (2018). [Canarying Releases](https://sre.google/workbook/canarying-releases/). *The Site Reliability Workbook*, Chapter 16, Figure 16-4, assessment by version, and rollback.

[53] National Institute of Standards and Technology (2023). [Artificial Intelligence Risk Management Framework (AI RMF 1.0)](https://doi.org/10.6028/NIST.AI.100-1). NIST AI 100-1, MEASURE 2.1, 2.3, 2.4 and MANAGE 2.4, 4.1.
