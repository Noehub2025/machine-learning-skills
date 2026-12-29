# 1. Determine which version of the information each step can use

**At the agreed time of use, can the person or system responsible for a step obtain the information they may use and finish the work within the deadline and available capacity?**

Identify the permitted use and its cutoff. Keep the governing rule, observed access and unresolved facts separate. If the first permitted access comes after the cutoff, exclude that input for this decision, including in replay. Identify the alternatives that depend on it. Keep the terms if a permitted route can meet them. Seek a revision only if the obligation itself is in question.

Reuse the findings on use in [Chapter II §5.1](../use/terms.md#51-specify-six-conditions-for-each-use) and the delivery specification from [Chapter III §6.1](../delivery/terms.md#61-add-only-conditions-that-affect-use). One request represents one distinct delivery obligation, which may involve several calls and decisions. If delivery prompts action, check the courses of action, conditions for comparison, and authority established in [Chapter IV §6.1](../actions/terms.md#61-add-only-the-missing-terms). If the result goes directly to a reader or a program, start where that recipient obtains a usable result. There is no need to pose a separate question about intervention.

| What is known | What to check before making a commitment | Start in |
|---|---|---|
| A historical database contains the field. | Could the person or system answering the request obtain the applicable version for the right object and use it for this purpose? | §1 |
| Feedback exists, or no record has arrived yet. | Which decision does the feedback concern? How far does coverage extend? Can it inform the present answer, the next update, or a later evaluation? | [§2](feedback.md#2-decide-when-feedback-is-sufficient-for-each-use) |
| The service responds quickly. | When can the recipient use the result? When does the decision become final? Can execution and confirmation each meet their deadlines? | [§3](deadlines.md#3-work-backward-from-each-deadline-to-the-latest-time-the-result-must-be-ready) |
| Total use stays within budget. | Who can take on the work when it must happen? How much capacity have earlier commitments claimed? | [§4](capacity.md#4-check-capacity-when-the-work-must-take-place) |
| The process provides for human review, retries, or corrective action. | When the original route fails, does the alternative still have the required authority, information, time, and capacity? | [§5](review.md#5-check-whether-review-and-exception-handling-can-work-in-practice) |

Record the basis for each limit. An applicable specification or an authorized decision maker establishes an **external requirement**. For a **measured condition**, identify the object, period, load, version, and measurement point. **Implementation settings** include the current refresh interval, maximum wait, and concurrency limit. Whether they can change depends on the underlying requirements and available implementations. Even for the same service objective, the measurement point affects which failures appear in the record. [1] Keep conclusions within the steps the evidence covers.

## 1.1 Check permissions by user, purpose, and stage

Permission depends on who will do what with the material, under what conditions, and what the recipient may see. Data quality research distinguishes fitness for the task from accessibility to the user. Access control and data governance frameworks also distinguish the actor, resource, operation, environment, and purpose of processing. [2–4] For material that could change a decision, check each relevant use separately.

| Stage | Use to establish | Unwarranted inference |
|---|---|---|
| Development and training | Will the material serve as an input, supervision, auxiliary information available only during training, or evidence for audit or evaluation alone? | Access to historical examples with known outcomes makes every field a required input at prediction time. |
| Advance computation and retention | Who may create summaries, indexes, or caches? What may they keep, and when must they refresh it, stop using it, or delete it? | Permission to read the source permits indefinite retention and reuse of derived material for other purposes. |
| Answering a request and collecting additional information | Whom may the system ask? Which sources may it query? What may it send to an external service, and who may see the response? | A working interface permits the system to send the contents of this request. |
| Human review and execution | May the reviewer inspect the evidence? May the party carrying out the action read the necessary parameters within the approved scope? | A reviewer's access permits the system to extract the same material automatically. |
| Feedback, updates, and evaluation | Which records may be linked to the outcome? May the linked data be used for review, training, evaluation, or a different purpose? | Permission to resolve a dispute also permits reuse of its records in the next training run. |

Make each permission verifiable. Identify the version of the governing authorization, whom or what it covers, its effective period, the permitted operations, and the recipients. For third-party processing, check transmission, return, retention, and reuse separately. Determine what expiration or withdrawal of permission means for requests in progress, existing copies, derived results, and later updates. Distinguish how long the material may be retained, how long its content remains valid for the task, and when a particular user may read it. [4, 5]

**Compare the retention period with the last necessary use.** For request identifiers, tables that map identifiers across systems, input snapshots, and evidence of versions, record when retention begins, access ends, and deletion occurs. Use [§2.1](feedback.md#21-trace-the-action-taken-to-a-verifiable-record) to identify what must survive until feedback returns, records are linked, and any later audit is complete. If the period is too short, establish what the minimum evidence permitted for retention can still verify. Obtain separate authorization for any necessary extension.

**Limit the effect of a missing permission to the steps it affects.** If source text must stay in a designated environment, check whether the necessary processing can take place there and which results may leave. If only version identifiers and operation records may be retained, state which processing step they can establish and which input content can no longer be reconstructed. When evidence is missing, leave the use unresolved. Technical access alone does not establish permission, and past nonuse does not establish a prohibition.

## 1.2 Reconstruct the version available at the time

First fix the **information cutoff for this judgment**. The forecast origin, receipt of the request, actual read, and release of the answer can be far apart. A reconstruction of what was known at a historical point must respect that cutoff even when performed today. If new information may enter before delivery, specify which judgment it updates. Preserve the historical meaning of any earlier version on which someone acted. Use a sufficient audit finding directly. For a disputed fact ask data audit about visibility. For historical reconstruction under a settled rule use feature engineering.

### If the time of access is uncertain

Temporal databases distinguish **valid time**, when a fact holds, from **transaction time**, when a particular database holds the record as current. Stream processing distinguishes event time from processing time. Neither distinction alone establishes when a given user could obtain a version through a designated channel. [6, 7] Trace the evidence in order.

| Question | Evidence | What remains unproven |
|---|---|---|
| What time does the fact concern? | Interval during which a state holds, time of an event, or period covered by a plan | The fact was already public at that time. |
| Which version had the source released? | Publication records, revision numbers, or source snapshots retained at the time | A downstream system had received it and made it available for queries. |
| When could the intended user obtain it? | Records of transmission, ingestion, indexing, replication, permission changes, and readability at the user's access point | The decision actually used that version. |
| What did this request read? | Input versions and read logs tied to the request, the snapshot used for computation, and the result version | The same content was available through another channel or at another time. |

**Check both the time a fact concerns and the time it became known.** A plan published in advance may concern the future. If the use is permitted, the relevant version is the one already released, accessible through the designated channel by the cutoff, and still applicable. Later events cannot replace that plan in a historical reconstruction. Conversely, a retroactive correction to a past fact may take effect before the date anyone could have known about it.

Some feature stores record both the time a write request was accepted and the time a file was written. Write order need not determine the order in which records become visible to queries. A point-in-time join may impose separate limits for the lookback period and source delay. [8, 9] The lookback period limits record age. Source delay accounts for how late a record becomes available. If eligibility depends on subtracting a fixed delay from the cutoff, check whether it covers the entire interval from the timestamp used to actual readability, including late entries and revisions. An average delay provides no such bound. When visibility records exist for individual versions, use them directly. They can preserve timely information that a uniform delay would exclude.

### If an accessible version might be stale or expire

**Does a readable value still represent the required state?** For changing inputs, specify when the state was observed, which step assesses freshness, and the maximum permissible age. For updates timestamped at sampling, the *age of information* is the time of use minus the sampling time of the update used. Copying or caching it again leaves the observation just as old. [10] For a summary over a time window, also establish the last point through which coverage is complete. A successful calculation does not establish that all sources have reported.

For a storage system's time to live (TTL), check when the clock starts and which copies expire. Some online stores set the expiration time by adding the configured duration to the event time. [11] Specify the maximum acceptable age separately for the intended use, including whether a value exactly at the limit qualifies. If a readable record is too old, check the alternatives in [§5.2](review.md#52-test-alternatives-under-the-conditions-that-blocked-the-original-route). If it expires too early, look for another permitted channel that can supply it in time.

**For advance computation, identify the records actually included.** Check the input cutoff, versions used, completion time, release time at the actual point of access, and expiration. To reconstruct a historical window, use the event times visible when that run retrieved its inputs. A correction to an event time can move an event into or out of the window. To establish what the run actually included, inspect its input snapshot, filters, and computation records. Distinguish the close of the window, completion of the calculation, and publication of the result. If the source accepts late arrivals or withdrawals, specify whether recipients may use the initial release and whom subsequent revisions affect. [5, 7]

**Could the material lose validity while the request waits?** If a condition must still hold when an action takes effect, a check at the time of the answer may be insufficient. Establish whether the state can be maintained until execution or read again before execution, with authority to pause if it changes. If delivery requires a fixed historical version, preserve it and handle later updates under the revision terms.

For matching timestamps from different sources, check precision, time zones, and the operation each timestamp describes. Version numbers, commit order, or the causal order of a request and its response may resolve ties. If clock uncertainty across systems leaves the order unclear, retain the possible time range and identify the unresolved boundary. Two timestamps displayed to the same second cannot establish that the read followed the update. [12]

## 1.3 Check that the object, time, and meaning match

**Check record linkage first.** Was the identifier unique during the relevant period? When a request covers several objects, which fields describe the group and which describe one member? Does the mapping survive mergers, identifier reuse, or conversion across systems? A false link can retrieve another object's state. A missed link can make existing history appear absent. The overall match rate cannot show how either error varies across groups. [13] Preserve the four cases in [Chapter II §4.2](../use/scope.md#42-state-the-reference-for-calling-an-object-new). Distinguish confirmed absence of history, usable history, history unavailable for this request, and unknown history status.

**Then compare training with actual use.** Training may use supervision obtained later and, where the method permits, auxiliary information available only during training. [14] Identify the inputs required at delivery and locate the first point at which the two settings diverge.

- For fields with the same name, do training records and live requests agree on units, ranges, the meaning of missing values, generation time, and update frequency?
- Can the historical summaries, links between objects, or previous scores used to simulate a request during training be constructed solely from information available at the corresponding decision? After removing fields that directly record the outcome, do later revisions, review status, or calculations across records still reveal it? [15]
- When replaying the same historical request, can the team compare each reconstructed input with the value actually used, within the limits of its authorization? Similar distributions can conceal individual mismatches. If distributions differ, investigate the mix of objects, timing, and computations before assigning a cause. [16, 17]

Report separately **what the original system used, what the original terms permitted, and what the proposal still needs**. If the original version cannot be reconstructed, identify the historical conclusions that lose support. A new channel that supplies the material in time can still be assessed independently for future delivery. Data audit verifies coverage and linkage errors. Data preparation specifies how to construct reusable inputs. Solution design examines other ways to meet the original terms. Validation assesses which comparisons the evidence supports.

## Sources

[1] Thurgood S, Ferguson D, Hidalgo A, Beyer B (2018). [Implementing SLOs](https://sre.google/workbook/implementing-slos/). *The Site Reliability Workbook*, chapter 2, indicator definitions and measurement methods.

[2] Wang RY, Strong DM (1996). [Beyond Accuracy: What Data Quality Means to Data Consumers](https://doi.org/10.1080/07421222.1996.11518099). *Journal of Management Information Systems*, 12(4), 5–33.

[3] National Institute of Standards and Technology (2014). [Guide to Attribute Based Access Control (ABAC) Definition and Considerations](https://doi.org/10.6028/NIST.SP.800-162). NIST SP 800-162, updated in 2019.

[4] National Institute of Standards and Technology (2020). [NIST Privacy Framework: A Tool for Improving Privacy through Enterprise Risk Management, Version 1.0](https://doi.org/10.6028/NIST.CSWP.01162020). ID.IM-P8, CT.PO-P1, CT.PO-P4, CT.DM-P5.

[5] W3C (2013). [PROV-DM: The PROV Data Model](https://www.w3.org/TR/prov-dm/). *W3C Recommendation*, relations for generation, use, and revision.

[6] Jensen CS, Dyreson CE, Böhlen M, et al. (1998). [The Consensus Glossary of Temporal Database Concepts — February 1998 Version](https://doi.org/10.1007/BFb0053710). In Etzion O, Jajodia S, Sripada S (eds.), *Temporal Databases: Research and Practice*, LNCS 1399, 367–405, §§3.1 and 3.2.

[7] Akidau T, Bradshaw R, Chambers C, et al. (2015). [The Dataflow Model: A Practical Approach to Balancing Correctness, Latency, and Cost in Massive-Scale, Unbounded, Out-of-Order Data Processing](https://vldb.org/pvldb/vol8/p1792-Akidau.pdf). *Proceedings of the VLDB Endowment*, 8(12), 1792–1803, §§1.3 and 2.3.

[8] Amazon Web Services. [Amazon SageMaker Feature Store offline store data format](https://docs.aws.amazon.com/sagemaker/latest/dg/feature-store-offline.html). *Amazon SageMaker AI Developer Guide*, fields `api_invocation_time` and `write_time`.

[9] Microsoft (2026). [Offline feature retrieval using a point-in-time join](https://learn.microsoft.com/en-us/azure/machine-learning/offline-retrieval-point-in-time-join-concepts?view=azureml-api-2). *Azure Machine Learning*, “Parameters used by point-in-time join.”

[10] Yates RD, Sun Y, Brown DR III, et al. (2021). [Age of Information: An Introduction and Survey](https://doi.org/10.1109/JSAC.2021.3065072). *IEEE Journal on Selected Areas in Communications*, 39(5), 1183–1210, §I, definition of age of information.

[11] Amazon Web Services. [Time to live (TTL) duration for records](https://docs.aws.amazon.com/sagemaker/latest/dg/feature-store-time-to-live.html). *Amazon SageMaker AI Developer Guide*, expiration of online records and scope of deletion.

[12] Lamport L (1978). [Time, Clocks, and the Ordering of Events in a Distributed System](https://doi.org/10.1145/359545.359563). *Communications of the ACM*, 21(7), 558–565.

[13] Harron KL, Doidge JC, Knight HE, et al. (2017). [A guide to evaluating linkage quality for the analysis of linked data](https://doi.org/10.1093/ije/dyx177). *International Journal of Epidemiology*, 46(5), 1699–1710, “Why is linkage error important?”

[14] Vapnik V, Izmailov R (2015). [Learning Using Privileged Information: Similarity Control and Knowledge Transfer](https://www.jmlr.org/papers/v16/vapnik15b.html). *Journal of Machine Learning Research*, 16(61), 2023–2049, §1.

[15] Kaufman S, Rosset S, Perlich C (2011). [Leakage in Data Mining: Formulation, Detection, and Avoidance](https://doi.org/10.1145/2020408.2020496). *KDD ’11*, 556–563, §§3 and 4.1.

[16] Breck E, Polyzotis N, Roy S, et al. (2019). [Data Validation for Machine Learning](https://proceedings.mlsys.org/paper_files/paper/2019/file/928f1160e52192e3e0017fb63ab65391-Paper.pdf). *Proceedings of Machine Learning and Systems*, 1, §4, “Training-Serving Skew.”

[17] Zinkevich M (2025). [Rules of Machine Learning: Best Practices for ML Engineering](https://developers.google.com/machine-learning/guides/rules-of-ml/). *Google for Developers*, rules 29, 31, and 32.
