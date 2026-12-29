# Reconcile updates, backfills and version changes

Chapter XI · [§§1–2](inputs.md) · [§3](comparison.md) · [§§4–5](reuse.md) · §§6–7 · [Sources](#references)

## 6. Keep incremental updates, backfills and recovery consistent

### 6.1 Align the inputs received and how time advances

Before comparing incremental updates with full recomputation, align input progress. For each source, retain the range of versions received and incorporated, recording positions by shard where necessary. Also hold fixed the event-time range, processing order, rules for late arrivals and retractions, timer conditions and fitted state. Recomputing a day later from a complete archive can reveal how much arrived subsequently. It cannot by itself establish an error in the previous day's incremental computation.

For transformations defined to update exactly, the incremental result at every externally visible point in processing should be equivalent to full computation on the same effective inputs (Armbrust et al., 2018, Budiu et al., 2023). If execution order forms part of the definition, replay that order in the reference computation. For permitted approximations, assess error, coverage and output stability against the specified requirements.

**Distinguish event time from processing time during accelerated replay.** Reading a day of history can take seconds, during which the machine's clock advances only seconds. Event-time windows, expiry and deduplication should advance according to record timestamps and the corresponding progress. Identify operations that read the current system time, rely on processing-time timers or depend on an external store clearing state according to wall-clock time (Apache Flink, *Timely Stream Processing*).

If the original service triggered actions by processing time, advance a simulated processing clock using retained records of arrivals, triggers and cleanup. Event times alone cannot reconstruct those actions. When the evidence is unavailable, use the actual results retained at the time or identify periods and states that cannot be verified.

**For multiple streams, check how watermarks are combined.** Spark Structured Streaming takes the minimum input watermark by default, with an option to take the maximum. The minimum can leave faster streams waiting for slower ones. The maximum can cause records from slower streams to be discarded as late (Apache Spark, *Structured Streaming Programming Guide*).

| Observation during replay | First question | Response |
|---|---|---|
| The watermark stalls and records from the faster stream accumulate while awaiting matches. | Which partition limits progress? Have new events genuinely stopped? | Limit how far the faster stream can advance ahead of the others. Temporarily exclude an input from watermark computation only after confirming it is idle. Specify how to handle late records when it resumes. |
| The watermark advances rapidly and matches fall sharply when the slower stream resumes. | Was a faster watermark selected? Was a temporarily unreadable partition classified as idle? | Check how many records were discarded as late and which state was cleared. If evidence for matching was lost, replay from a point at which both inputs remain recoverable. |
| Memory or disk usage rises sharply on a few partitions. | How many windows await closure, which keys are heavily used and how much history awaits cleanup in each partition? | Limit the lead of the faster stream and the amount read per batch. If the state that must coexist for one key exceeds capacity, increase capacity or split the computation into parts whose results can be merged. |

Limiting how far one stream runs ahead can reduce the state accumulated while awaiting slower streams. Support depends on the source and execution engine (Apache Flink, *Generating Watermarks*). Shortening the allowed lateness or clearing deduplication records earlier can change which results survive. Treat either as a rule change.

**Compare intermediate states visible to requests.** Suppose an update counts one extra contribution and the next batch retracts it. A prediction between the two updates may have used an incorrect value even if the final total is correct. Check when a result first appears, a window expires with no new arrivals, a late correction arrives, an update is replayed or state first becomes readable after recovery. For unpublished state, ensure that readers cannot observe internal transitions and that the state advances correctly to the next publication point.

### 6.2 Distinguish duplicate facts, retried writes and late arrivals of old versions

| Situation | Evidence for identification | Treatment |
|---|---|---|
| Different channels report the same fact | Business identity, evidence of a match and relationships between revisions | Merge or retain reports according to the counting rule for that fact. Different transmission identifiers cannot establish that it occurred twice. |
| A change is resent after a processing failure | Logical change identifier, update batch and target result | Repeating the operation must not add the contribution again. Retain deduplication records for the full range still subject to replay. |
| A fact is corrected or withdrawn | Fact identity, version order, old and new values | Retract the old contribution and add any new contribution still valid. Retain sufficient evidence of withdrawal to prevent restoration of the old record. |
| An earlier computation finishes later | Input progress, definition version and target state on which the computation relied | Check eligibility before committing. Later completion alone cannot justify overwriting a newer result already in effect. |

First specify whether each message supplies **a complete replacement, an increment since the previous result or a retraction**. If a window emits successive cumulative values of 12 and 15, the receiver replaces 12 with 15. Only if the second message is an increment of 3 should the receiver add 3 once to 12. Confusing the two conventions leads to double counting (Akidau et al., 2015).

An operation is **idempotent** if executing it repeatedly has the same effect on the target state as executing it once. Writing a fixed value by key can be idempotent yet still overwrite a new value with an old one. Use version information that establishes order and perform the check and commit in one protected operation. Discard an old replacement outright only when a newer complete result covers the older version's progress. Apply the late-arrival rules to independent increments that arrive late and have yet to be counted. If an increment requires a particular predecessor state, supply the intervening changes first or rebuild from complete state.

If two results are each further ahead on a different source and neither is complete, a single timestamp cannot decide which to keep. Recombine them at a common target position or wait for missing dependencies. Even when storage detects conflicting commits within one table, establish the order of business revisions and cross-table dependencies separately (Delta Lake, *Concurrency control*).

**Rule out the return of old values before clearing deletion markers.** A deletion marker, or **tombstone**, indicates that an old value for a key is invalid. Clearing the marker too soon can allow an unsynchronized replica to restore that value. A consumer falling far behind on a compacted log may also miss the tombstone and keep an old value (Apache Cassandra, *Tombstones*, Apache Kafka, *Topic Configs*).

When tombstones are the only protection against stale writes, the retention period from the effective time of deletion must exceed the longest interval in which an old value could be written back. Queuing, downtime, recovery, replay and retries can occur in succession. The longest individual delay may therefore be insufficient. Before cleanup, verify that replicas have synchronized or been isolated and that old snapshots, pending queues and backfills in progress can no longer restore the deleted version.

If there is no reliable upper bound, restrict how far back recovery can start or persist a minimum acceptable version for rejecting stale writes. If recovery must use an older copy, apply all outstanding deletions and corrections in isolation before enabling reads and writes. Evidence of deletion is itself subject to retention limits. Retire old recovery points when necessary.

### 6.3 Set the boundary between historical backfills and ongoing writes

**Define the purpose of the backfill.** To repair a training dataset, you can create a new version in a separate location and document which data the previous version used and what problems were known. If the backfilled state will replace actively updated online state, specify how the new version will incorporate additions, corrections and retractions received during the backfill.

1. **Establish a starting point.** Use a snapshot that can be read consistently. Associate it with the position through which changes from each source have been incorporated. Record the computation definition and fitted state. The snapshot creation date alone rarely identifies which changes it includes.
2. **Isolate writes.** Write the backfill to a separate version and continue collecting changes after the starting point. If chunks are read at different times, establish a boundary for each and handle modifications and deletions of the same key during the read.
3. **Apply ongoing updates.** Incorporate changes after the starting point still missing from the result, in the prescribed order. For overlap between the snapshot and change log, deduplicate by fact version and change identity. If a gap cannot be recovered, obtain a new complete starting point.
4. **Determine which reads can switch.** Verify by source and partition that the new version has reached the target position, covers the keys still served and handles deletions and pending expiries. Ensure that subsequent updates can continue reaching the new version before switching those reads.

**Writes to different versions can still compete for resources.** Reserve capacity for online reads and writes. Give backfills their own queues, concurrency limits and read and write rates. Increase writes in stages. Slow down or pause according to online tail latency, write backlog, replication lag and cache evictions. Resume from the last confirmed commit. Even writes to another table on shared storage can displace frequently accessed online data during large scans and bulk loads. GitLab's *Batched background migrations* describes pausing background work in response to database health indicators.

If the system supports writing markers to an ordered change log, one option is to insert a marker before and after reading each chunk. Use them to identify primary keys modified during the read so that old snapshot rows cannot overwrite newer state in the log. The DBLog preprint presents one such method (Andreakis & Papapanagiotou, 2020). These markers establish the order of snapshot reads and changes. Event-time watermarks serve a different purpose by estimating progress in event arrivals.

Without a traceable change log, compatible snapshot or reliable conflict detection, pause the affected updates at a controlled boundary, obtain a consistent copy and then resume. Alternatively, retain the old version until reconstruction from a reliable source becomes possible. A successful full batch job establishes only that it finished computing over the data it read.

### 6.4 Recover from corresponding input positions, state and outputs

A recovery point must establish how far inputs were read, which changes the saved state incorporates and which results downstream consumers have accepted. For features that evolve over time, include contributions awaiting expiry, scheduled actions and the data needed for late corrections. Restoring a count without the information required to expire its contributions will produce errors when the window next advances.

- **State updated, output uncommitted.** Republish the saved pending result or replay from an earlier compatible recovery point. Avoid accumulating the same contribution in the already updated state.
- **Output committed, acknowledgment lost.** Determine what the receiver accepted by batch or logical change identifier, or ensure that the receiver can safely accept a repeat delivery.
- **Input progress saved, state missing.** Return to a position from which both progress and state are recoverable. If required data have passed their retention limit, reconstruct a verifiable starting point and identify periods that cannot be recovered.

When progress, state and outputs can be committed in one transaction, specify exactly what it covers. For writes across systems, receivers must also handle retries and version order. An engine's internal guarantee of exactly-once processing does not automatically extend to independent caches, indexes or external services (Armbrust et al., 2018, Google Cloud, *Exactly-once in Dataflow*).

If an online store keeps only the current value while a historical table receives all versions, successful ingestion targeting both stores need not change the current value. For example, when Amazon SageMaker Feature Store's `PutRecord` targets both stores, a record for an existing key must have a later event time to update the online value. Otherwise, it enters only the offline history. If the task permits multiple corrections at the same event time, implement revision ordering and online replacement rules separately (Amazon SageMaker, *PutRecord*).

## 7. Preserve input compatibility during changes and failures

### 7.1 Determine which components must be used together

Use the meanings on which the model relies to decide what can change independently. Real-time counts can usually continue to change under a fixed definition. Changes to category codes, selected column order, projection directions or quantization rules can invalidate a model that relies on the previous meanings. For each usable combination, keep an immutable version manifest listing the model, transformations, fitted parameters, external tables or indexes, state that may update and fallback paths.

**Publish a new definition when a shared feature changes meaning.** A different population, time boundary, treatment of refunds or default for missing values can change what a downstream model receives even when names and types stay fixed. Assign the new definition a distinct name or version and preserve the definitions of released versions. When fixing an implementation that violated its existing definition, retain the implementation version and effective scope and backfill the affected periods. Tecton's *Change Features* discusses the effects of in-place changes and parallel releases on historical values.

For each consumer, register the model or job, owner, version in use, update procedure and fallback. While old and new definitions run concurrently, generate the corresponding training and prediction inputs separately. Ask each consumer to determine what backfilling, refitting or threshold adjustment it needs. Switch its reads after that work is complete. Check the registry against model dependencies and actual reads and writes, paying particular attention to infrequent jobs (Databricks, *Feature governance and lineage*).

| Change | Evidence permitting an independent switch | If evidence is insufficient |
|---|---|---|
| Implementation, execution environment or precision | Input meaning is unchanged for the relevant requests. Numerical and decision differences meet the specified criteria. | Retain the original implementation or regenerate and evaluate all inputs in a compatible environment. |
| Added or removed fields, changed order, vocabulary or units | The model still receives every required input under its original definition, or an unambiguous conversion exists. | Switch the adapter and model together. Reconstruct training data and refit if necessary. |
| Upstream scores, calibration or projection | Output coordinates, target, scale, applicable population and error still meet downstream requirements. | Regenerate eligible training columns and refit affected downstream models. |
| Encoder, retrieval collection, codebook or index | The proposed query and candidate versions together meet retrieval and downstream decision requirements. | Build candidate representations and indexes separately by version. Read only compatible combinations. |
| Source discontinued or use restricted | Regular reads, cache refreshes, backfills, fallback and rollback paths all comply with the new restrictions. | Disable affected combinations and use an independent design that remains authorized. |

**Compatibility is directional.** A new query vector may achieve the required recall in an old collection. This does not establish that old queries can search the new collection successfully or that an index mixing old and new vectors can use a single score threshold. Evaluate the actual combination even for representations learned for backward compatibility (Shen et al., 2020). If only two of the four combinations of old and new versions work during the transition, rule out the other two through routing and version selection.

### 7.2 Keep each request on one compatible set of versions

Select the combination when the request begins and pass that choice to all branches and retries. For values that must update together, read a single published batch or use a manifest identifying every component. Reading the latest version separately at each location during a release can expose only part of an update. Bailis et al. (2014) discuss this problem of partial visibility.

**Fix the computation version and the data's reference time separately.** Pinning the model and vocabulary cannot guarantee that two reads retrieve the same dynamic history. If several inputs must come from the same instant, provide a corresponding snapshot, a version that can be read again or a group of results with a defined visibility boundary. If this is infeasible, follow an authorized asynchronous update rule and retain each input's progress, or use a fallback.

Prepare the corresponding inputs, indexes and historical state before release. Copying the same production requests to a candidate path creates **shadow traffic**. Use candidate outputs only to compare coverage, versions, state and values received by the model. Keep them out of actual decisions. Identify the source of the traffic to prevent duplicate feedback writes, additional business counts or external actions (Gud, 2020, Song et al., 2024).

**Even read-only requests can affect production performance.** When both paths read the same key, the first reader can warm the cache for the second, inflating its hit rate and lowering its latency. Separate cache keys can still compete for space and evict one another's data through shared eviction queues (Cidon et al., 2017). To estimate standalone costs, isolate cache capacity and upstream quotas and compare under the same warm-up conditions. To assess capacity during concurrent operation, preserve the planned sharing arrangements, limit shadow traffic and measure its effect on the primary path.

After the parallel comparison passes, serve a small fraction of requests with the new version. Use prespecified business and operational criteria to expand the rollout, pause it or roll back. Parallel computation can reveal differences in inputs. It cannot directly measure behavioral responses to new decisions (Google, *Canarying Releases*).

### 7.3 Specify permissible outputs for each failure

The input cutoff, permitted use and model capabilities constrain every fallback. For each failure type, specify which inputs remain usable, the maximum wait, permitted substitutes and what to do if no eligible result is available. **A substitute input needs a defined meaning and a model that can interpret it.**

| Situation | Permitted response | Distinctions to preserve |
|---|---|---|
| Current result pending | Within the deadline, wait for an eligible version or compute under the original cutoff. An older snapshot is also possible if still eligible. | Actual snapshot, coverage and lag |
| Partial membership or some fields missing from the response | Compute an explicitly permitted partial statistic, apply the agreed coverage threshold or use independent inputs. | Confirmed absence of members, incomplete roster and missing member values |
| Encoding, decoding or version matching failed | Switch to a complete, compatible combination or a fallback model independent of that input. | Computation failure and a missing source observation are distinct. Keep unrecognized codes out of ordinary categories. |
| Source timeout or insufficient capacity | Omit optional branches and use a previously evaluated simplified design. | Record the branch used and distinguish operations skipped, timed out and completed normally. |
| Source disabled or data withdrawn | Use only inputs and models that remain authorized. If none qualify, defer, decline or refer the request as specified. | Prohibited access differs from temporary unavailability. Never use an old cache to regain access to the original source. |

**Waiting or retrying under one request key preserves the original input cutoff.** A response already eligible may arrive later. A snapshot published only after the cutoff is ineligible. If the task calls for a new decision, select inputs under the new request's cutoff. Budget waiting, retries and fallback computation within one request deadline. Primary and fallback paths sharing storage or a shard may fail together. Redirecting every request to slower detailed records during widespread timeouts can amplify the failure. Limit retries to sustainable concurrency and retain an independently operable path (Ulrich, *Addressing Cascading Failures*).

**Evaluate a fallback on the requests that trigger it.** Timeouts can concentrate among requests with longer histories, more members or higher load. Randomly masking the same proportion of inputs may poorly represent the actual failure. Compare coverage, error costs and latency under observed or otherwise justified failure patterns. Check which groups enter fallback more often. Even for a stable population, changes in how data are recorded can alter the predictive implications of missingness (Zhou et al., 2023).

During normal operation, exercise infrequent branches with controlled requests covering partial results, delayed responses, incompatible versions and early recovery. Verify what the model ultimately received, whether a late primary response can overwrite a selected fallback and when normal reads may resume. For cacheable substitutes, record the conditions that produced them and the invalidation rules to prevent continued use after the failure ends.

### 7.4 Reassess whether the old version remains usable before rollback

**Reloading an old program does not restore the data state it requires.** If rapid rollback is needed during an observation period, keep the old version processing authorized additions, revisions, expiries and deletions under its original definition. Alternatively, retain a change log that allows it to catch up within the required time. If the new version has written state that the old version cannot interpret, maintain separate versions or complete a justified conversion before switching back.

A rollback restores the old computation rules while respecting current request cutoffs and restrictions on use. If the old version can read only the snapshot from when it stopped updating, check whether it has expired. Remove rollback options affected by subsequent withdrawal of source access, deletion requirements or findings that the old version used ineligible fitted state. Switch to a combination that still qualifies, even if it covers only some requests.

Before retiring a definition, verify that each registered consumer has migrated or stopped using it. Then check both reads and writes for omissions. Include online models, cache refreshes, training, backfills, indexes, fallback branches and old jobs still running. Release resources only once old jobs have stopped writing and no readers remain.

For data requiring removal, apply the specified scope to derived tables, caches, training columns, models and recoverable copies. If removal must extend to the data's influence on fitting, rebuild or refit the affected state separately. Retraining alone cannot establish that information disclosed in past releases is no longer exposed (Sculley et al., 2015, Chourasia & Shah, 2023). See [Chapter IX, §6.3](../fitting/state.md#63-schedule-updates-by-the-effective-time-of-each-state) for identifying the fitted components affected.

For each request with retained provenance, recover the versions and actual path used. For each change, identify the results requiring action. The first capability determines how far a discrepancy can be explained. The second determines how much computation can safely be reused after the next change.

## Review checklist for implementing and reusing feature computation

Complete the checklist for one set of model inputs and the computations they share. Record separate answers for features with different time boundaries, update procedures or fallback paths.

| Review item | Questions to resolve | Decision or evidence |
|---|---|---|
| Requests and delivery | How are retries distinguished from new requests? Can the same sampled requests be aligned across stages and traced to the final inputs? | |
| Data and versions | What was readable at the time? How does one request select a definition, fitted state and runtime progress? Which conditions are unrecoverable? | |
| Input representation | How do rows, columns, types, shapes, units, vocabularies, masks and missingness states reach the model? Which transformations occur inside it? | |
| Explaining differences | Which differences are intentional? How many requests are comparable? Where does the discrepancy begin and does it change a branch or final decision? | |
| Scope for reuse | Which results are reusable and until when? How many refreshed results were read? What remains of the savings after maintenance and the costs of heavily accessed keys? | |
| Propagating changes | Which keys, periods and artifacts do additions, expiry, revisions and deletions affect? What prevents stale writes after tombstones are cleared? | |
| Correction and reconstruction | Which retractions and corrections does current state support? Which inputs provide the reference for full recomputation? When is refitting necessary? | |
| Backfills and recovery | How do replay clocks and watermarks across streams advance? How are snapshots and increments joined and recovered? When should backfills slow down or pause? | |
| Failures and fallback | What is delivered after a timeout or partial response? What if no path qualifies? Is rollback possible and when can normal reads resume? | |
| Switching and retirement | How are changes to shared definitions versioned? Does shadow traffic affect the primary path? Which consumers have yet to migrate? When can the old version be retired? | |

## References

The source manuscript records December 2026 as the access month for online materials. Research papers, preprints and engineering sources are listed separately. Product documentation illustrates the behavior of specific implementations. The examples concerning time boundaries, counts and costs follow from their stated assumptions.

### Research papers

- Akidau, T. et al. (2015). [The Dataflow Model: A Practical Approach to Balancing Correctness, Latency, and Cost in Massive-Scale, Unbounded, Out-of-Order Data Processing](https://www.vldb.org/pvldb/vol8/p1792-Akidau.pdf). *Proceedings of the VLDB Endowment*, 8(12). §2.
- Akidau, T. et al. (2021). [Watermarks in Stream Processing Systems: Semantics and Comparative Analysis of Apache Flink and Google Cloud Dataflow](https://doi.org/10.14778/3476311.3476389). *Proceedings of the VLDB Endowment*, 14(12).
- Armbrust, M. et al. (2018). [Structured Streaming: A Declarative API for Real-Time Applications in Apache Spark](https://doi.org/10.1145/3183713.3190664). *ACM SIGMOD*. §§3 and 6.1.
- Bailis, P. et al. (2014). [Scalable Atomic Visibility with RAMP Transactions](https://doi.org/10.1145/2588555.2588562). *ACM SIGMOD*.
- Breck, E. et al. (2017). [The ML Test Score: A Rubric for ML Production Readiness and Technical Debt Reduction](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/). *IEEE Big Data*. Monitor 3.
- Breck, E. et al. (2019). [Data Validation for Machine Learning](https://proceedings.mlsys.org/paper_files/paper/2019/file/928f1160e52192e3e0017fb63ab65391-Paper.pdf). *MLSys*. Page 6.
- Budiu, M. et al. (2023). [DBSP: Automatic Incremental View Maintenance for Rich Query Languages](https://doi.org/10.14778/3587136.3587137). *Proceedings of the VLDB Endowment*, 16(7). Definition 3.1 and Theorem 3.4.
- Buneman, P., Khanna, S., & Tan, W.-C. (2001). [Why and Where: A Characterization of Data Provenance](https://homepages.inf.ed.ac.uk/opb/papers/ICDT2001.pdf). *ICDT*.
- Chourasia, R., & Shah, N. (2023). [Forget Unlearning: Towards True Data-Deletion in Machine Learning](https://proceedings.mlr.press/v202/chourasia23a.html). *ICML*.
- Cidon, A. et al. (2017). [Memshare: a Dynamic Multi-tenant Key-value Cache](https://www.usenix.org/conference/atc17/technical-sessions/presentation/cidon). *USENIX ATC*. §2.2.
- Gupta, A., Mumick, I. S., & Subrahmanian, V. S. (1993). [Maintaining Views Incrementally](https://doi.org/10.1145/170035.170066). *ACM SIGMOD*.
- Jensen, C. S., & Snodgrass, R. T. (1999). [Temporal Data Management](https://doi.org/10.1109/69.755613). *IEEE Transactions on Knowledge and Data Engineering*, 11(1).
- Liu, R. et al. (2023). [Optimizing Data Pipelines for Machine Learning in Feature Stores](https://doi.org/10.14778/3625054.3625060). *Proceedings of the VLDB Endowment*, 16(13). §5.
- McSherry, F. et al. (2013). [Differential Dataflow](https://www.cidrdb.org/cidr2013/Papers/CIDR13_Paper111.pdf). *CIDR*.
- Mokhov, A., Mitchell, N., & Peyton Jones, S. (2018). [Build Systems à la Carte](https://doi.org/10.1145/3236774). *Proceedings of the ACM on Programming Languages*, ICFP.
- Nishtala, R. et al. (2013). [Scaling Memcache at Facebook](https://www.usenix.org/conference/nsdi13/technical-sessions/presentation/nishtala). *USENIX NSDI*. §3.2.
- Prokhorenkova, L. et al. (2018). [CatBoost: Unbiased Boosting with Categorical Features](https://papers.nips.cc/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf). *NeurIPS*. §3.2.
- Qiu, H. et al. (2022). [ML-EXray: Visibility into ML Deployment on the Edge](https://proceedings.mlsys.org/paper_files/paper/2022/file/c04f25be56ab86371563568dce31808f-Paper.pdf). *MLSys*.
- Rabanser, S., Günnemann, S., & Lipton, Z. C. (2019). [Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift](https://proceedings.neurips.cc/paper_files/paper/2019/file/846c260d715e5b854ffad5f70a516c88-Paper.pdf). *NeurIPS*.
- Sculley, D. et al. (2015). [Hidden Technical Debt in Machine Learning Systems](https://research.google/pubs/hidden-technical-debt-in-machine-learning-systems/). *NeurIPS*.
- Shen, Y. et al. (2020). [Towards Backward-Compatible Representation Learning](https://openaccess.thecvf.com/content_CVPR_2020/papers/Shen_Towards_Backward-Compatible_Representation_Learning_CVPR_2020_paper.pdf). *CVPR*. §2.2.
- Tangwongsan, K., Hirzel, M., & Schneider, S. (2019). [Optimal and General Out-of-Order Sliding-Window Aggregation](https://doi.org/10.14778/3339490.3339499). *Proceedings of the VLDB Endowment*, 12(10), 1167–1180.
- Wooders, S. et al. (2023). [RALF: Accuracy-Aware Scheduling for Feature Store Maintenance](https://doi.org/10.14778/3632093.3632116). *Proceedings of the VLDB Endowment*, 17(3). §3.2.
- Xin, D. et al. (2018). [HELIX: Holistic Optimization for Accelerating Iterative Machine Learning](https://doi.org/10.14778/3297753.3297763). *Proceedings of the VLDB Endowment*, 12(4).
- Xin, D. et al. (2021). [Production Machine Learning Pipelines: Empirical Analysis and Optimization Opportunities](https://research.google/pubs/production-machine-learning-pipelines-empirical-analysis-and-optimization-opportunities/). *ACM SIGMOD*.
- Zhou, H., Balakrishnan, S., & Lipton, Z. C. (2023). [Domain Adaptation under Missingness Shift](https://proceedings.mlr.press/v206/zhou23b.html). *AISTATS*.
- Zhou, X. et al. (2025). [OpenMLDB: A Real-Time Relational Data Feature Computation System for Online ML](https://doi.org/10.1145/3722212.3724446). *Companion of the 2025 International Conference on Management of Data*.

### Preprints

- Andreakis, A., & Papapanagiotou, I. (2020). [DBLog: A Watermark Based Change-Data-Capture Framework](https://arxiv.org/abs/2010.12597). arXiv:2010.12597. Algorithm 1.
- Rajula, A. (2026). [Feature Freshness Budgets for Real-Time ML Inference Under Stream Lag](https://arxiv.org/abs/2610.02259). arXiv:2610.02259. §7.

### Engineering practice and technical documentation

- Amazon SageMaker. [PutRecord](https://docs.aws.amazon.com/sagemaker/latest/APIReference/API_feature_store_PutRecord.html). Conditions for writing online values and historical records.
- Apache Cassandra. [Tombstones](https://cassandra.apache.org/doc/stable/cassandra/managing/operating/compaction/tombstones.html). Replica lag, deletion markers and the return of old values.
- Apache Flink. [Generating Watermarks](https://nightlies.apache.org/flink/flink-docs-stable/docs/dev/datastream/event-time/generating_watermarks/). Idle inputs, watermark alignment and state accumulation.
- Apache Flink. [Timely Stream Processing](https://nightlies.apache.org/flink/flink-docs-stable/docs/concepts/time/). Event time, processing time and accelerated historical replay.
- Apache Kafka 4.3. [Topic Configs](https://kafka.apache.org/43/configuration/topic-configs/). Retention of deletion markers in compacted logs and consumer progress.
- Apache Spark. [Structured Streaming Programming Guide](https://spark.apache.org/docs/latest/streaming/apis-on-dataframes-and-datasets.html). Policies for combining watermarks from multiple input streams.
- Amazon Web Services. [Caching Best Practices](https://aws.amazon.com/caching/best-practices/). Concurrent misses and staggered expiration.
- Databricks. [Feature governance and lineage](https://docs.databricks.com/aws/en/machine-learning/feature-store/lineage). Tracing feature tables, transformations and the models that use them.
- Delta Lake. [Concurrency control](https://docs.delta.io/concurrency-control/). Concurrent commits and conflict detection using snapshots.
- Feast. [Point-in-time joins](https://docs.feast.dev/getting-started/concepts/point-in-time-joins). Historical lookback limits relative to each row's timestamp.
- GitLab. [Batched background migrations](https://docs.gitlab.com/development/database/batched_background_migrations/). Pausing background migrations in response to database health indicators.
- Ulrich, M. [Addressing Cascading Failures](https://sre.google/sre-book/addressing-cascading-failures/). *Site Reliability Engineering*, Chapter 22. Overload, retries and graceful degradation.
- Google. [Canarying Releases](https://sre.google/workbook/canarying-releases/). *The Site Reliability Workbook*. Limited rollout and rollback.
- Google Cloud. [Exactly-once in Dataflow](https://docs.cloud.google.com/dataflow/docs/concepts/exactly-once). External writes and repeated execution.
- Gud, A. (2020). [Why We Leverage Multi-tenancy in Uber’s Microservice Architecture](https://www.uber.com/blog/multitenancy-microservice-architecture/). Uber Engineering. Identifying and isolating shadow traffic.
- Nottingham, M. (2010). [HTTP Cache-Control Extensions for Stale Content](https://www.rfc-editor.org/rfc/rfc5861.html). RFC 5861. §3.
- NumPy. [numpy.isclose](https://numpy.org/doc/stable/reference/generated/numpy.isclose.html). Reference values and relative and absolute tolerances.
- Open Neural Network Exchange (ONNX). [QuantizeLinear](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html). Quantization axes, scale factors and zero points.
- OpenTelemetry. [TraceState: Probability Sampling](https://opentelemetry.io/docs/specs/otel/trace/tracestate-probability-sampling/). Shared basis for sampling across stages and sampling thresholds.
- Protocol Buffers. [Application Note: Field Presence](https://protobuf.dev/programming-guides/field_presence/). Presence and default values of scalar fields.
- PyTorch. [Numerical Accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html). Batched operations, reduction order and differences between environments.
- scikit-learn. [ColumnTransformer](https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html). Output column order and handling of remaining fields.
- scikit-learn. [OneHotEncoder](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html). Dropped categories and representations of unseen values.
- scikit-learn. [TargetEncoder](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html). Cross-fitted training values and the mapping learned on the full training data.
- Song, H., Miao, X., & Kumar, U. (2024). [How to Investigate the Online vs Offline Performance for DNN Models](https://careersatdoordash.com/blog/how-to-investigate-the-online-vs-offline-performance-for-dnn-models/). DoorDash Engineering. Reconstructing and comparing features for the same production traffic.
- Tecton. [Change Features](https://docs.tecton.ai/docs/change-features). Updating shared definitions, backfilling and migrating consumers.
- TensorFlow. [Data preprocessing for ML: options and recommendations](https://www.tensorflow.org/tfx/guide/tft_bestpractices). Preprocessing boundaries in training and prediction.
- TensorFlow. [ML Metadata](https://www.tensorflow.org/tfx/guide/mlmd). Computation runs, inputs, outputs and provenance.
- TensorFlow. [SignatureDefs in SavedModel for TensorFlow Serving](https://www.tensorflow.org/tfx/serving/signature_defs). Inputs and outputs declared by an exported model.
- TensorFlow Data Validation. [tfdv.DetectFeatureSkew](https://www.tensorflow.org/tfx/data_validation/api_docs/python/tfdv/DetectFeatureSkew). Example-level comparisons and duplicate identifiers.
- XGBoost. [Frequently Asked Questions](https://xgboost.readthedocs.io/en/stable/faq.html). Treatment of unstored sparse entries by tree and linear models.
- Zanoyan, V., & Raprolu, N. S. (2024). [Chronon, Airbnb’s ML Feature Platform, Is Now Open Source](https://airbnb.tech/data/chronon-airbnbs-ml-feature-platform-is-now-open-source/). Airbnb Tech Blog. Comparing online values with a backfill by key.
- Zinkevich, M. [Rules of Machine Learning: Best Practices for ML Engineering](https://developers.google.com/machine-learning/guides/rules-of-ml/). Google. Rules 29–32.
