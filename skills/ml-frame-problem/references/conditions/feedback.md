# 2. Decide when feedback is sufficient for each use

## 2.1 Trace the action taken to a verifiable record

Name the fact to verify. Separate records may show whether the recipient saw or adopted the recommendation, whether the action took effect, and whether the outcome occurred. An acknowledgment establishes only what it confirms. If delivery alone matters, stop at the corresponding proof of delivery. If feedback will inform a model update or an assessment of benefit, follow how it arose.

Check the outcome definition in [Chapter IV §3.2](../actions/evidence.md#32-separate-changes-in-outcomes-from-changes-in-observation-and-delays-in-feedback). If the outcome is undefined under one course of action, clarify the comparison first. For defined outcomes, group cases by object and action taken. Establish **who could observe the outcome, who recorded it, who reported it to whom, and who can link it to the original decision**. An action may affect the opportunity for verification, and reporting delay may depend on the outcome. [18–20] The same blank field can therefore call for very different checks.

| Established state | Next check | What the evidence supports |
|---|---|---|
| No one following this process could observe the outcome. | Is an independent source permitted? Which objects and periods does it cover? | The original channel offered no opportunity to observe the outcome. Waiting longer cannot fill this gap. |
| Observation was possible, but records are incomplete. | Did anyone verify the outcome? Is there original evidence? Which records were omitted or lost? | Retain confirmed facts. Distinguish cases never checked from cases checked but left unrecorded. |
| The source has a record that the recipient has yet to obtain. | Check publication, transmission, and access. Is retransmission possible? | Evidence exists at the source but remains unavailable at the point of use. |
| The record has arrived but cannot yet be linked or used. | Check the object, request, version, action, effective period, and permitted purpose. | Record why the link or use is unresolved. The latest answer for the same object need not be the relevant one. |
| All that is known is that no report had arrived by a given time. | Who should have reported? Does the source also report when the event does not occur? | Nonoccurrence, lack of observation, missing records, and late arrival remain possible. |

Inference and event identifiers can link predictions to later feedback. [21] For a request with multiple calls, revisions, or retries, identify the version the recipient acted on and the action that ultimately took effect. One outcome may relate to several judgments. Linking it to them does not establish which, if any, caused it. The historical reasons for choosing an action in [Chapter IV §3.1](../actions/evidence.md#31-what-justifies-generalizing-from-those-who-received-an-action-to-the-target-population) may matter only when interpreting a comparison. Require them as inputs to each answer only if delivery depends on them.

**Will the original request still be identifiable when feedback arrives?** Place the end of the target period, the latest expected arrival of feedback, completion of linkage, and the last need for audit evidence on one timeline. Compare each with the access and retention limits in [§1.1](information.md#11-check-permissions-by-user-purpose-and-stage). Feedback can arrive before deletion of the logs yet remain impossible to match if the mapping table disappears before the next linkage job. [4, 21, 22]

Linking an outcome to a delivery may still leave the original inputs beyond reconstruction. If the retained link is authorized and sufficient for evaluation, reuse it. A version identifier alone cannot reconstruct inputs whose content is irretrievable. For unmatched cases, state separately what can still support updates, evaluation, and audit. Keep the original cohort denominator and explain why the records can no longer be traced.

## 2.2 Which questions can the same feedback answer?

Following [Chapter II §3.2](../use/timing.md#32-distinguish-fixed-and-rolling-targets), let $t_0$ denote the forecast origin, $\tau\geq 0$ the interval from that origin to the start of the target period, and $h>0$ the length of that period. For the half-open interval $[t_0+\tau,\ t_0+\tau+h)$, assign events by occurrence time, including the start and excluding the end. Then determine what was known at the time of use. Once the period ends, no new event can occur within it, but reports, additions, and corrections about earlier events can still arrive. [23, 24]

**Did the event occur at least once?** One correctly linked record suffices if it meets the definition and later corrections cannot overturn it. To infer no occurrence from an empty record, establish that observation covered the entire relevant period, every occurrence would have been recorded, and all expected records have arrived. Alternatively, obtain independent evidence that rules out the event. Channels that report only occurrences make it especially easy to mistake a pending report for a negative outcome. [19]

**When did it first occur?** The first report received may describe a later event. To identify the first occurrence within the target period, rule out missing events between the start of the period and that occurrence. If observation began late, investigate the earlier gap separately. If follow-up stopped before the period ended and the subject was known to be event-free from the start until then, retain that duration as *right-censored* information. It establishes only how long the subject was known to remain event-free. Silence since the last report cannot extend follow-up to today. When another event precludes the target event, distinguish that competing event from loss to follow-up under the outcome definition. [25]

**What was the count or total over the whole period?** A confirmed occurrence may be followed by further contributions. For additive quantities, retain verified results over nonoverlapping subperiods with established coverage. [26] The running total is a direct lower bound only if contributions are distinct, none can be withdrawn or revised downward, and all remaining contributions are nonnegative. If entries must be deduplicated across periods, verify the correspondence between objects or events first.

**Would waiting help?** For one fixed period of occurrence, compare the versions available at successive cutoffs. Separate newly received reports from corrections and withdrawals. Then compare coverage across objects, actions, and channels after equal waits. Estimating delay from recent reports already received omits long delays that have yet to elapse. [24] Without an independent count of expected reports, a plateau in the historical cumulative count shows only that few new reports have arrived recently. Systematic underreporting remains possible.

## 2.3 Assess the present answer, the next update, and later evaluation separately

| Use | What must be known by the cutoff | What late feedback can still change |
|---|---|---|
| Present answer or review | Which earlier feedback has arrived, can be verified, and may be used by this step's information cutoff? | Use it where revision is still permitted, or issue a clearly identified new version. Preserve the basis for the original judgment. |
| Next update | At data extraction, which feedback meets the observation requirements of this training target? Which records entered the designated dataset version? | If extraction has passed, check whether records can still be added or must wait for a later update. Identify the versions actually trained, checked, released, and put into use. |
| Later evaluation | By the agreed assessment date, which outcomes in the original cohort can be determined and which remain unresolved? | Revise the affected conclusions under the agreed rules. Retain the earlier cutoff, the unresolved cases, and the original denominator. |

For a fixed period of occurrence, later extraction may improve feedback coverage but leave less time before release. With a fixed extraction date, requiring adequate observation of each cohort may exclude more recent records. Monitoring systems can distinguish the period covered by the data from the job start time. Continuous training can separate preparation, training, and release. [22, 27] To identify requests served by a version trained with a given piece of feedback, first inspect the records actually used in training, then the release and request logs. Inclusion in training alone cannot establish that a particular prediction changed.

Data audit verifies coverage, delays, and revisions by group. Validation determines which comparisons these findings support. If verification is possible only after one action, the records contain no direct observations under the other and cannot by themselves support a comparison of outcomes. If the other action now produces records that simply arrive later, check their availability at each cutoff and revisit the comparison conditions in [Chapter IV §3](../actions/evidence.md#3-determine-which-questions-the-records-can-answer). Records on both sides still leave comparability to be established.

## Sources

[4] National Institute of Standards and Technology (2020). [NIST Privacy Framework: A Tool for Improving Privacy through Enterprise Risk Management, Version 1.0](https://doi.org/10.6028/NIST.CSWP.01162020). ID.IM-P8, CT.PO-P1, CT.PO-P4, CT.DM-P5.

[18] Wei D (2021). [Decision-Making Under Selective Labels: Optimal Finite-Domain Policies and Beyond](https://proceedings.mlr.press/v139/wei21a.html). *ICML*, PMLR 139, 11035–11046, §2.

[19] Vernade C, Carpentier A, Lattimore T, et al. (2020). [Linear Bandits with Stochastic Delayed Feedback](https://proceedings.mlr.press/v119/vernade20a.html). *ICML*, PMLR 119, 9712–9721, §3.

[20] Lancewicki T, Segal S, Koren T, Mansour Y (2021). [Stochastic Multi-Armed Bandits with Unrestricted Delay Distributions](https://proceedings.mlr.press/v139/lancewicki21a.html). *ICML*, PMLR 139, 5969–5978, §2, protocol 1.

[21] Amazon Web Services. [Ingest Ground Truth labels and merge them with predictions](https://docs.aws.amazon.com/sagemaker/latest/dg/model-monitor-model-quality-merge.html). *Amazon SageMaker AI Developer Guide*, event and inference identifiers.

[22] Amazon Web Services. [Schedule model quality monitoring jobs](https://docs.aws.amazon.com/sagemaker/latest/dg/model-monitor-model-quality-schedule.html). *Amazon SageMaker AI Developer Guide*, monitoring time offsets.

[23] Yang JQ, Li X, Han S, et al. (2021). [Capturing Delayed Feedback in Conversion Rate Prediction via Elapsed-Time Sampling](https://doi.org/10.1609/aaai.v35i5.16587). *Proceedings of the AAAI Conference on Artificial Intelligence*, 35(5), 4582–4589, figure 1 and problem definition.

[24] McGough SF, Johansson MA, Lipsitch M, Menzies NA (2020). [Nowcasting by Bayesian Smoothing: A flexible, generalizable model for real-time epidemic tracking](https://doi.org/10.1371/journal.pcbi.1007735). *PLOS Computational Biology*, 16(4), e1007735, reporting triangle in Methods.

[25] Alligon M, Mahlaoui N, Bouaziz O (2024). [Pitfalls in time-to-event analysis of registry data: a tutorial based on simulated and real cases](https://doi.org/10.3389/fepid.2024.1386922). *Frontiers in Epidemiology*, 4, 1386922, study planning subsection and box 1.

[26] Badanidiyuru A, Evdokimov A, Krishnan V, et al. (2021). [Handling many conversions per click in modeling delayed feedback](https://research.google/pubs/handling-many-conversions-per-click-in-modeling-delayed-feedback/). *AdKDD 2021*, §4.1.

[27] Baylor D, Haas K, Katsiapis K, et al. (2019). [Continuous Training for Production ML in the TensorFlow Extended (TFX) Platform](https://www.usenix.org/conference/opml19/presentation/baylor). *USENIX OpML ’19*, 51–53, figure 1 and §2.
