# Plan caching and determine what to recompute

Chapter XI · [§§1–2](inputs.md) · [§3](comparison.md) · §§4–5 · [§§6–7](updates.md) · [Sources](updates.md#references)

## 4. Choose what to precompute, cache or compute on demand

### 4.1 Locate the first step that distinguishes requests

Trace the computation in order and identify each new dependency. Look first for reusable results before the first step that requires information unique to a request. If there are multiple branches, establish the scope for reuse separately on each. Dependence on a request in one branch can leave other branches suitable for precomputation. Shared upstream operations can also eliminate redundant computations across tasks in a feature store (Liu et al., 2023).

| Result to retain | Requests that can share it | Decisions still needed downstream |
|---|---|---|
| Local representations of a source item | Same source version, preprocessing, context and encoder configuration | Matching, filtering and pooling specific to the query |
| Basic group statistics | Same membership criteria, time range and weighting rules | Whether to exclude the entity itself and whether this changes eligibility or weights for the remaining members |
| Time aggregates by segment | Intervals assembled from disjoint, complete segments with sufficient state retained for merging | Partial segments at either end, deduplication across segments and late corrections |
| Final model inputs | Identical conditions affecting prediction or evidence that any differences are immaterial | Remaining period of validity, version compatibility, coverage and restrictions on use |

**Choose how much to retain by asking whether it suffices for later computations.** To combine means across segments, recover each segment's effective weight and corresponding weighted sum, or equivalent information. To exclude an entity for a given request, also identify all its contributions across segments. A single final mean may be insufficient for a new request even if it never expires.

### 4.2 Identify results that requests can share

A cache key locates a candidate result. The reader must still determine whether it applies to this request. Include relevant conditions directly in the key or enforce them through a fixed set of versions, dependency records stored with the result and eligibility checks at read time. If an important difference cannot be identified, narrow the scope for sharing or retain an intermediate result from before that difference arises.

| Condition | Question before reuse |
|---|---|
| Entity and context | Do the entity, tenant, candidate, role in the request, reference set and access scope represented by the key agree? |
| Time and coverage | Do the window, snapshot, first availability and actual coverage satisfy the request? Are partial results still acceptable? |
| Computation and representation | Can the current consumer use these transformation rules, defaults, units, coordinates, numerical precision and decoding procedure? |
| Fitting and updates | Did the result come from an approved training population, fold, period and state version? Have dynamic statistics advanced as required? |
| Permission to use | Is continued access allowed for this purpose? Has a revision, withdrawal or deletion notice arrived? |

**Handle pending writes when invalidating a cache.** A job reading an old snapshot can finish after invalidation and write the old value back. Isolate results by dependency version or verify at commit time that the producing job still has permission to write. If the new result is pending, specify whether to compute from eligible sources, use a fallback or withhold the result. Nishtala et al. (2013) describe revocable write leases that prevent stale values from returning to the cache.

**Account for every condition that affects output.** Two calls may look identical in the records yet differ because of an unrecorded external table, system clock, environment setting or dynamically chosen model. In that case, the records cannot establish eligibility for reuse. Make those dependencies explicit or perform the affected computation at request time. Mokhov et al. (2018) discuss reuse based on actual dependencies.

During training, reuse must also respect fitting exclusions. A permitted representation computed independently for each source item under a fixed configuration may be reusable across splits. Identical input rows alone do not justify sharing vocabularies, projections, target statistics or selected column lists learned from the full table across folds. If an earlier step learned from the current data precedes a fixed transformation, trace the dependency back to that step.

### 4.3 Distinguish validity, data coverage and cache lifetime

**Check eligibility at the cutoff, freshness and the presence of a cached copy separately.** To reproduce a historical read, the snapshot must have been readable by the original cutoff. Recomputing later from records eligible then is also possible. Identify that output as a reconstruction. Writing an old result back to the cache can extend its residence without changing its data coverage.

Suppose a request has cutoff $t$ and requires a published snapshot covering data through $p\le t$. Its lag relative to that cutoff is $t-p$. For a maximum permitted lag $h$, require $t-p\le h$. Define precisely what coverage through $p$ means. The last business event, job completion or most recent read time cannot automatically serve as $p$. A lack of new events can reflect either inactivity or an interrupted feed.

The lookback period of a historical join also differs from the lifetime of a current cache entry. Feast performs point-in-time joins by searching backward from each row's timestamp, measuring the lookback limit relative to that timestamp (Feast, *Point-in-time joins*). A record's presence within the interval alone cannot establish that the prediction service could read it at the time.

In continually updated systems, record processing progress by source or shard and what completeness that progress establishes. An **event-time watermark** indicates how far the system considers arrivals of earlier events to have progressed. If estimated from historical delays, the watermark can pass the end of a window before all late records arrive (Akidau et al., 2015, 2021). For complete coverage, specify the signal that establishes completion. For provisional partial results, record the uncovered range, whether revisions will follow and what happens at expiry.

A confirmed absence of matches is reusable subject to its coverage conditions. Keep upstream timeouts, missing shards and denied requests distinct from that result. A failure cached briefly to limit retries must still be returned as a failure. Once the primary path recovers, prevent old failures or fallback values from being served as normal results.

### 4.4 Compare costs among eligible forms of reuse

**Precomputation** suits shared work with stable demand and high waiting costs. **Computing and caching on first use** suits demand concentrated on a few entities whose identities are hard to predict. **Computing per request** suits operations that depend on current context, offer little reuse or require frequent updates. Another option is to maintain basic state and finish boundary corrections and combinations when a request arrives.

Over a common accounting period, let $C$ be the cost of one independent computation, $N$ the total number of requests and $H$ the number served directly by reusing results. Let $L$ be the cost per request of lookup and eligibility checks. Suppose each of the other $N-H$ requests still requires a full computation and $B$ covers additional precomputation, writing, storage, updating and invalidation costs. The net saving is

$$
NC-\big[(N-H)C+NL+B\big]=HC-NL-B.
$$

This expression assumes additive costs. Exclude computation already charged for cache misses from $B$. For heterogeneous costs, sum the work actually avoided for each request. If another branch must still perform the same operation, count only the work that can stop. Reading a large intermediate result can take longer than recomputing it (Xin et al., 2018, Liu et al., 2023). See [Chapter X, §7.1](../selection/cost.md#71-trace-costs-from-retained-inputs-to-their-sources) for comparing the cost of retaining or removing features.

**Separate the request hit rate from the utilization of precomputed results.** For a full refresh, computation and writing costs in $B$ grow with the number of entities refreshed and the refresh frequency. The term $HC$ depends on the number of requests that actually avoid computation. For each refresh cycle, count the results read at least once and then the number of reads per result.

Suppose 100 million entities are refreshed once a day and results for only 1 million are read before the next refresh. Utilization is 1%. Even with a high request hit rate, compare a policy that refreshes active entities and generates other results on demand. The choice also depends on unit cost in batch computation, repeat reads and the deadline for first requests.

**For frequently accessed keys, examine read and write pressure separately.** When simultaneous requests miss on the same key under identical reuse conditions, one computation can supply all of them. Recalculate costs from actual executions and include waiting time. When many keys could expire together, randomize the timing of early refreshes (Nishtala et al., 2013, Amazon Web Services, *Caching Best Practices*).

If an old value may be returned while a refresh proceeds asynchronously, distinguish the refresh trigger from the deadline for discontinuing use of the old value. That value must still meet the request's cutoff, maximum age and eligibility requirements. A failed refresh cannot extend these limits. Nottingham (2010, §3) describes time-limited asynchronous revalidation for web caches.

When writes concentrate on a few keys, examine queues, waits for locks and retries after conflicts by key and shard. Aggregate compatible increments by segment before committing them. If requests must be able to read intermediate states, preserve the corresponding publication times. Reducing writes cannot justify skipping changes that should be visible.

**Choose refresh frequency under actual load.** Compare mean cost, tail latency on misses and the burden on fallback paths when updates lag behind requests. Measure staleness at the points in each refresh cycle when actual requests arrive. Sampling immediately after every refresh misses the lag just before the next one. Rajula (2026) discusses this sampling bias in a preprint comparing simulations with an operational pipeline.

When delayed refresh is permissible, compare losses for the same requests using stale and timely values. Combine the difference with request frequency to prioritize updates (Wooders et al., 2023). Meet the required freshness and minimum output quality first, then compare allocations of the remaining resources.

## 5. Trace changes to affected outputs and choose how to recompute them

### 5.1 Determine where and when a change applies

A change can affect a business fact, what the system knows about that fact, a computation rule or permission to use data. First identify which result to update, then locate the affected inputs. Historical records of values delivered, training rows reconstructed from information available at the time and tables of statistics based on the latest corrections may each require different treatment.

| Change | First dependencies to trace |
|---|---|
| New or late record | Entities, windows and queries that could select it, including results previously empty, below a threshold or based only on a substitute candidate |
| Revised value, identity, membership or event time | All contributions of the old version and possible contributions of the new one, including both groups left and groups joined |
| Withdrawal or expiry | Values, counts, orderings and denominators that lose support, candidates previously displaced and records that may now take the vacated place |
| Changed transformation or fitted state | The earliest step using it and all subsequent steps using its outputs as training data, references, indexes or inputs |
| Narrower permissions or a deletion requirement | Prohibited reads and derivations, retained copies and restorable versions. Determine whether the requirement also covers the record's influence on fitted state. |

Trace dependencies in both directions. Follow inputs forward to identify affected results and trace an erroneous delivery back to its sources. If record-level tracking is too costly, preserve coarser links by partition, period or affected group. Coarser tracking requires a wider recomputation scope. Treat untracked dependencies as unknown.

### 5.2 Identify affected requests from window boundaries

Suppose a feature aggregates a window $(t-W,t]$ of length $W>0$ at each cutoff $t$. An event at $s$ qualifies by event time when

$$
t-W<s\le t
\quad\Longleftrightarrow\quad
s\le t<s+W.
$$

Suppose a version of this event becomes readable at $a$ and is superseded, withdrawn or expires at $b$. When the rule selects the version directly available at the cutoff, this version can contribute at cutoffs

$$
t\in [s,s+W)\cap[a,b).
$$

With no successor, withdrawal or expiry, take $b$ to be positive infinity. Further restrict these cutoffs by actual requests, entities, membership and exclusions. For reads from published snapshots, use each snapshot's availability interval and determine membership from the window endpoints the snapshot actually used. Use [Chapter VI, §2.2](../history/cutoffs.md#22-reconstruct-versions-before-selecting-the-history) for version eligibility and [Chapter VI, §3.3](../history/windows.md#33-choose-a-time-window-an-event-count-or-a-process-boundary) for the membership rules of the original window.

**Consider a record from 09:00 first available at 09:20 and a one-hour window.** If it remains available, only requests with cutoffs in $[09{:}20,10{:}00)$ can include it. At 10:00 the event lies exactly on the excluded left endpoint. If it first becomes readable at 10:05, the intersection is empty. For separate statistics on the complete corrected history, use the event-time interval and indicate that later information was used.

**Closing the left endpoint and opening the right reverses the inclusion of boundary cutoffs.** For $[t-W,t)$, the condition $t-W\le s<t$ yields $t\in(s,s+W]\cap[a,b)$. With the same first availability time, the 09:00 record still qualifies at 10:00. An open right endpoint excludes all events simultaneous with the cutoff. To exclude only the triggering event, identify it separately.

If a revision moves an event from one time to another or from group A to group B, **find the affected requests under each version and take their union**. For results requiring correction, use the pre-revision rules and assignments to identify the old range. Otherwise contributions requiring retraction can be missed. For reconstruction based on information available at the time, the revision affects requests only from its first availability onward. Preserve records of past deliveries for their original authorized use or remove them as required.

A fixed window's upper limit cannot bound the effects on every feature. The latest state may persist until the next effective update. An insertion can join two sessions and change the boundaries of the combined session. Cumulative quantities and recursive state can affect all subsequent results. In chronological recomputation, stop only once the state needed downstream agrees again and subsequent inputs and rules also agree.

### 5.3 Choose incremental correction or reconstruction from the state available

Correct a result incrementally only if the stored state and the recorded changes determine its new value. Check whether the old contributions can be withdrawn even when no new records arrive. Merging two summaries does not guarantee that one can be removed. For the information to retain in each time slice, including continuity across boundaries and the reference time for decay, see [Chapter VI, §7.1](../history/reuse.md#71-assess-reuse-merging-and-retraction-separately).

| Computation | Conditions sufficient for correction | If the conditions fail |
|---|---|---|
| Count, sum or weighted mean | All affected old and new contributions can be recovered, including weights redistributed after membership changes. | Recompute from segments or records that retain sufficient detail. Correct eligible member counts, weighted sums and denominators together. |
| Maximum, minimum or top-ranked items | Enough reserve candidates, multiplicities, stable identities and tie rules have been retained. | If too few replacements remain after removing a selected item, select again from eligible candidates. |
| Distinct counts and membership | The remaining number of valid records supporting each member is known or eligibility can be reassessed. | After deleting a match, check whether others still support the member before removing it. |
| Quantiles and approximate summaries | The data structure supports the necessary insertions, expiries, retractions and error requirements. | If only merging is supported, rebuild from valid segments and reconstruct boundary segments from finer records. |
| Recursive statistics, online learning and sequence representations | State can be restored from before the affected position, and subsequent inputs and processing order remain available. | Replay from a verifiable starting point or rebuild or refit using eligible data. If essential history has been lost, report that exact recovery is impossible. |

**Reassess the result's status when the denominator becomes zero.** An incomplete roster, confirmed absence of members, members whose values are all missing and a zero sum of eligible weights can each leave the mean undefined. Retain coverage information and counts that distinguish the reasons. Return a missing value, the known portion or a fallback as specified for each condition.

When several relationships support one result, deleting a supporting record and deleting the result are distinct operations. Maintain support counts or derive the remaining support again to avoid erroneous removal (Gupta et al., 1993). For associative window aggregates, retain ordered segment results and recombine them after local updates. This avoids requiring an inverse for every operation (Tangwongsan et al., 2019). See Chapter VII, §§[2](../relationships/members.md#2-reconstruct-eligible-relationships-and-select-members-neighbors-and-paths), [3](../relationships/aggregation.md#3-interpret-repeated-matches-and-assign-final-weights) for membership, multiplicity and weighting.

Even when retraction is algebraically possible, repeated addition and subtraction can accumulate finite-precision errors. The relative error of the remainder can be particularly large when the original sum nearly equals the amount subtracted. Compare against higher-precision recomputation from eligible records to choose the accumulation precision and when to rebuild.

### 5.4 Derive updates from the complete result when several dependencies change

If two inputs change, summing their separate effects relative to the old state can omit new combinations. Let $\bowtie$ denote an inner join preserving multiplicities. Let $A,B$ be the old inputs and let $\Delta A,\Delta B$ assign positive multiplicities to insertions and negative ones to retractions. With an unchanged join condition, the change in the result is

$$
\Delta(A\bowtie B)
=(\Delta A\bowtie B)+(A\bowtie\Delta B)+(\Delta A\bowtie\Delta B).
$$

**Suppose each of two empty tables gains one row and the join matches equal keys.**

- The left table gains $(7,\text{A})$ and the right table gains $(7,\text{B})$. Each new row joins with the old opposite table, leaving the first two terms empty.
- The inserted rows match each other. The third term produces the only row, $(7,\text{A},\text{B})$.
- If the left table is updated first and the new right row then joins with the updated left table, that row has already been produced. Adding the third term again would double-count it.

This expansion applies to inner joins that preserve multiplicities. Outer joins, deduplication, rankings and eligibility thresholds also require handling transitions in match or selection status (McSherry et al., 2013, Budiu et al., 2023).

**Decide separately where propagation can stop along each dependency.** If recomputation leaves all downstream values, identities, order, coverage, availability times and permissions unchanged, and no other dependency changed, propagation can stop on that branch. Even if the value is identical, update the relevant records if a source has been withdrawn, the reason for missingness has changed or evidence needs revision. Unchanged values do not remove deletion obligations.

When a change affects fitting data, its consequences can extend from a few training rows to every request using that state. Determine which folds, training periods and production versions depended on the records. If refitting is required, rebuild the affected training inputs, fitted state and downstream models. Correcting an index entry alone leaves the record's influence on a learned mapping intact. When dependency records are incomplete, expand the scope to an upstream version whose completeness can be established before recomputing.
