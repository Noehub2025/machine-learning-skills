# Map requests to required outputs and training examples

Chapter II · §§1–2 · [§§3–4](identity.md) · [§5](instances.md) · [§6](labels.md) · [§7](coverage.md) · [Sources](coverage.md#references)

**List every prediction the task requires before checking which observations were available at the time and which outcomes later became known.** Missing inputs affect how the system can answer a request. Missing labels limit training and evaluation. Neither absence alone determines whether the task required a prediction.

Agree on the target entity, the trigger and retry rules, the prediction time, the target and its period, the unit of delivery, and the permitted uses of the data. Specify the **input cutoff** separately. It sets the latest permissible availability time for inputs. State whether the cutoff itself is inclusive. If the system prepares inputs in advance, the cutoff may precede the prediction time.

Keep three records that can be checked independently. The **prediction roster** lists the required outputs. The **input mapping** identifies the records actually retrieved and the instances derived from them. The **label record** gives the outcome supported by the target definition and available evidence, along with its confirmation status. The same tables can store all three if each can be reconstructed separately. Defining the task population by complete inputs, successful matches, and known labels hides gaps in service and can obscure selection bias in the examples available for supervision.

| Decision | Basis | Deliverable |
|---|---|---|
| [§1](#1-identify-which-entities-require-predictions-and-when) When does the task require a prediction? | Triggers, eligibility, and the state visible at the time | A list of prediction requests that includes entities with no detail records |
| [§2](#2-map-prediction-requests-to-examples-and-required-outputs) Which outputs does one computation produce? | Unit of delivery, output structure, and computation | Result keys and a mapping among requests, examples, and output positions |
| [§3](identity.md#3-distinguish-copies-revisions-and-repeated-observations) Which observation does each record represent? | Identifier scope, how records were generated, revisions, and availability times | Versions of observations that can be replayed and a record of disputes |
| [§4](identity.md#4-link-records-across-sources-and-retain-uncertain-matches) Which records can be linked across sources? | The relationship, independent evidence, and limits on the number of links in both directions | Confirmed, rejected, and unresolved links |
| [§5](instances.md#5-construct-derived-instances-and-preserve-their-correspondence) How should the model's instances be constructed? | Members, positions, order, and scope of comparison to preserve | Instance provenance, reconstruction rules, and the basis for sampling |
| [§6](labels.md#6-determine-which-outputs-each-label-can-describe) Which outcomes have reliable labels? | Attribution, target period, observation coverage, and adjudication rules | Versioned labels, their status, and supporting evidence |
| [§7](coverage.md#7-verify-coverage-and-counts-after-joins-filtering-and-expansion) Which examples are ready for each use? | Checks on keys, members, contribution counts, and final positions at each step | Lists by use, itemized discrepancies, and the acceptance record in [§7.8](coverage.md#78-record-and-verify-the-alignment-of-prediction-examples-and-observations) |

**Four checks for the first pass**

1. Use independent evidence of triggers to enumerate required outputs and assign each a unique result key. Keep outputs even when there are no input records.
2. Replay the versions the system could actually read and was permitted to use at the time. Determine when a gap supports a zero, when it calls for a fallback, and when the historical evidence no longer suffices.
3. Check each label against the entity, window, and time of confirmation. Leave cases pending review, lost to follow-up, or unlabeled out of the confirmed negatives.
4. Account for every key in the batch and count its occurrences. Verify the correspondence between inputs and outputs individually using source items from ordinary cases, boundary cases, and failures.

## 1. Identify which entities require predictions and when

### 1.1 Reconstruct the expected requests from trigger records

A **prediction request** is one occasion on which the task requires a response. Schedules, registrations, or events from the period can establish those occasions even before a prediction service existed. For an existing service, reconcile three sets of requests separately. Which should have been initiated, which reached the service, and which did it complete successfully? Invocation logs miss requests that should have been sent but never arrived. Success logs also omit timeouts and failures.

Start with a condition that could have been evaluated at the time. For the specified entity and time, which facts would have obliged the system to respond? Retain the original evidence that satisfied the condition and the applicable rule version. A trigger record can also supply inputs. If receipt of an alarm calls for a prediction, its receipt record can generate the request. If every shift calls for a prediction, alarm records can supplement the information available before a shift, but they cannot identify shifts with no alarms.

Check the scope of prediction by an independent route. Compare the roster by site, date, and operational status with an independent shift schedule or an upstream handover list. Look for missing batches first, then for omissions within batches. Two lists derived from the same successful retrievals can agree exactly while sharing the same omissions. Data warehouses can detect activities that never occurred or went unrecorded by storing expected combinations separately from actual activity (Kimball Group, “Factless Fact Tables”).

### 1.2 Generate prediction times from the trigger rules

Specify at least who needs a prediction, what establishes a request, when the response is due, and what counts as a retry of the same request. Select the time field that corresponds to the actual trigger. Preserve the time zone, calendar version, and evidence that orders events with the same timestamp.

| Trigger | How to construct the requests | A choice that can change the task population |
|---|---|---|
| Fixed schedule | Generate the scheduled batches, then identify the entities and service coverage applicable to each batch. | Pair today's roster with every historical date. |
| Receipt of an operational event | Identify the request by the event or intake number recognized by the task. Keep the first time the system could process it. | Create a request for every delivery or treat a new application as a retry. |
| State transition | Use the sequence of states readable at the time to identify entry, exit, or a threshold crossing. | Infer what the system knew at the transition from the final state compiled later. |
| Repeated prediction while a condition holds | Generate times at the agreed frequency within each eligible period. Specify the first and last points and how to handle pauses. | Create one prediction per measurement or sliding window regardless of the trigger. |

Scrutinize any trigger that refers to the “last” occurrence. If only a subsequent event or the end of observation establishes that a visit was the last, “at the last visit” cannot trigger a prediction in real time. Predicting at every visit and predicting when a specified period of inactivity expires are two possible tasks. Their starting times, available information, and target periods differ. Ask the task owner to confirm which one is intended.

### 1.3 Assess eligibility for a response, target applicability, and observability separately

For repeated prediction, keep one or more eligibility intervals per entity. Decide whether entry and exit endpoints are inclusive, whether time continues to accrue during a pause, and whether service resumes on the old schedule or starts a new one. For entities that can reenter, identify the episode to which the current interval belongs. Prediction frequency determines the number of requests. Target duration determines how long each outcome covers. Overlapping target periods alone do not imply duplicate requests.

Make three judgments at each candidate time.

1. **Was a response due at the time?** Use only the facts permitted then. If notice that service has ended arrives late, retain the requests generated under the rules before the notice arrived.
2. **Did the target still apply at the start?** For time to first event, later evidence may show that the event occurred before the start. This case cannot serve as a negative example of no subsequent occurrence. Record when the fact came to light and retain the original request for service review.
3. **Can the subsequent outcome be observed?** Interrupted follow-up limits which labels can be confirmed. Removing earlier requests solely because follow-up later ended favors entities that remain observable.

For a first event, the **risk set** at a given time consists of entities under observation that have yet to experience the event and can still experience it. Determine this set from the target definition and observation records. Reconstruct the service population from the response rules in force at the time. Count discrepancies by cause. If the target is the first registration in the system, derive the risk set afresh using registration times. The first actual occurrence may define a different set.

### 1.4 Establish when the absence of detail records supports a zero

**Before interpreting an empty set as zero, establish that any qualifying record in scope would have been found.** For historical replay, check first whether the system could capture, transmit, and link records correctly at the time. Then verify that the versions readable then can still be reconstructed today. Complete receipt logs suffice to count how many records the system had received by a given time. Counting actual occurrences also requires evidence that each would have left an identifiable record.

| Verified facts | Supported conclusion | What to retain |
|---|---|---|
| The entity is in scope, relevant records are complete, and none qualify. | The count is zero. The mean and the time of the most recent occurrence remain undefined for an empty set. | The request, zero count, and status of each statistic |
| The entity is in scope, but only some periods or sources are covered. | Report the observed scope. In the absence of false positives and duplicates, the observed count is a lower bound on the total. | Covered intervals, gaps, and conditions for use with reduced coverage |
| Candidate records exist, but their attribution or availability time is unclear. | Whether they count remains unresolved. | Candidates and reasons for dispute. Decide by use whether to fall back or await verification. |
| Old versions were overwritten, records were purged, or anonymization prevents verification of the original links. | Current records cannot establish whether the historical count was zero, retrieval failed, or a fallback ran. | A separate “replay unverifiable” status and the periods, sources, and judgments affected |
| Evidence of eligibility is insufficient. | It is unclear whether a request is missing. | A separate list of entities to check against a second source of trigger evidence |
| The entity is demonstrably out of scope. | Exclude it from the denominator for required predictions. | The exclusion condition and the rule version in force |

If only the expected total is available, a numerical shortfall can be reported when all observed items are verified, distinct, and counted on the same basis. The total cannot identify missing entities. Preserve the reason for missingness even after imputation so that estimates remain distinguishable from observations.

**Set minimum conditions for use in advance.** A **feature family** is a group of features constructed under common rules for the same predictive purpose. A family is fully available when it meets the original specification. This includes delivery of the known portion and a coverage indicator if that is what the specification requires. If the full specification is unmet, classify the family as usable with reduced information only when it meets the minimum conditions and the predictor can recognize and use that state. In all other resolved cases the family is unusable. Switch to a verified alternative, the **fallback**. If none exists, mark the request unanswerable or refer it for review as agreed.

“Replay unverifiable” describes a present lack of evidence about the past. It says nothing definitive about usability at the time. See [§7.7](coverage.md#77-determine-which-outputs-to-deliver-for-each-use) for reporting availability and Chapter III, §§[3](../observations/fallback.md#3-verify-prediction-coverage-and-decide-when-to-fall-back), [4](../observations/missingness.md#4-distinguish-missing-values-inapplicability-and-unresolved-states) for representing available evidence about values and coverage, causes of missingness, and reliability.

## 2. Map prediction requests to examples and required outputs

### 2.1 Define a result key for each required output

A **required output**, denoted by $k$, is the smallest unit within a prediction request for which a result must be delivered separately. Its **result key** is a set of fields that uniquely identifies it within the agreed scope. Specify the request, the entity being served, the period or position in question, and the question to be answered. Then select fields sufficient to distinguish the outputs. Try removing one field at a time. Keep it if removal would merge distinct outputs. Retain attributes that can be reliably derived from other fields for cross-checks.

Suppose a store issues a daily footfall forecast every Sunday for the seven days of the following week. If the release batch uniquely identifies the prediction time and task, the result key can consist of the release batch, store, and target date. Keep a Thursday forecast for the same target date as a separate output because the release batch differs. If a transmission failure causes the same Sunday batch to be sent again, log both transmissions and deliver one valid result. If Wednesday's actual count is missing, leave Wednesday's position unconfirmed. Thursday's count must stay in Thursday's position.

Test the key in both directions. First look for outputs that must remain distinct in practice but share the proposed key. Check for a missing batch, role, namespace, or target position. Then look for a single output that acquires several keys after a rerun, file change, or revision. Check for accidental use of a row number, load time, or run identifier. A system-generated identifier can simplify joins if it maps back to a result key that can be verified against operational records.

### 2.2 Organize examples for computation and deliver results by key

A **prediction example** consists of the input arranged for a model computation and a specification of its output positions. A **derived instance** is a computational unit obtained by splitting, combining, or extracting material from source items. One instance can form an example on its own or together with others. The computation determines the number of examples. The task determines the number of required outputs.

When a request, required output, or source item expands into several instances, call the original unit a **parent** if it must be reconstructed or weighted separately. An instance can have several parents. For each link, specify which output it supports, how many times the instance contributes to that parent, and how those contributions are weighted.

| Correspondence | Mapping to preserve | Check before delivery |
|---|---|---|
| One example per required output | Example key to result key | Every eligible result key receives exactly one result. |
| One example produces several outputs | Example key and output position to result key | Target, unit, label, and validity indicator agree at each position. |
| Several instances support one output | Instance key to parent, local region, and combination rule | All expected instances are present, overlaps are handled as specified, and one result can be recovered. |
| Several examples contribute to multiple outputs | Each contribution and its role, recorded explicitly | The sources of every output can be enumerated and the number of computations on shared material is justified. |

Seven days of footfall can be represented as seven single-day examples or as one example with seven output positions. In the latter case, record separately which positions require predictions, which inputs are available, and which labels are confirmed. A missing label usually limits supervision only at its own position. If the loss requires a complete vector, list the requests excluded from that training operation and explain how they differ from the full population.

For a task that fills in a field in an existing record, identify the required output by the original record's identity, version, and field to fill. Mask the target value, direct copies, and derived content from which it can be recovered. Check related tables, caches, and precomputed summaries to confirm that the information actually readable when filling the field agrees with what training exposes.

### 2.3 Check the entire request first when the number of outputs is unknown

If candidates are specified before scoring, identify each required output by the request and candidate identifiers. Include the occurrence position when the same candidate needs a separate score at each position. For a task that finds all targets in a source item, only the request and the scope to process are known in advance. The number of reported targets becomes known after processing. Identify the set to deliver by the request, source item, and scope, then record its members separately. The number of detections cannot establish how many targets the model should have found.

Keep the processing status, region covered, and member list for each set. An empty set after complete processing establishes that the computation reported no targets. Establishing that the source item contained none requires sufficient independent annotation evidence. Distinguish a run that never started, a failure, partial coverage, and a completed run with an empty result.

Before checking individual members, define the source version, coordinates, tolerances, whether one-to-many matches are allowed, and how to resolve conflicts. If order has no operational meaning, changing the return order should leave membership unchanged. An output index can identify a member within a run. Across runs, match members again by entity or position.

### 2.4 Trace results to their sources and sources to their results

Starting from a result key, recover where each input came from and why it was selected. Within applicable retention limits, store either the individual links or the historical snapshots, rule versions, and selection criteria. For the latter option, recompute a batch from the source items and verify membership, order, and contribution counts. Selection criteria alone cannot reconstruct earlier results from a continually changing source (Buneman et al., 2001).

| Starting point | What the trace should recover |
|---|---|
| A result key | Trigger evidence, input cutoff, example and output position, input versions, label status, and supporting evidence |
| A source record or revision | The underlying observation, all result keys it contributed to, and the role and count of each use |
| A derived instance | All parents, source versions, segments or positions, transformation rules, and valid regions |
| An entity mapping or label adjudication | Examples and results that used that version, and the scope to review after a revision |

A reverse search must also find **items that had no match before the revision but could match now**. Following the old mapping alone misses them. Search for affected requests over the union of the old and new entity identifiers, effective periods, and retrieval scopes. Decide which historical inputs must remain unchanged and which labels or subsequent computations need updates.

**Keep two identifiers for the same entity when their uses differ.** Entity relationships may become clear only after prediction. Input reconstruction and separation of training, validation, and test data can use different evidence cutoffs.

| Use | Mapping to apply | Acceptance condition |
|---|---|---|
| Input entity key | The mapping permitted and available at the input cutoff $c_k$ for that prediction and effective for the period concerned | Adding evidence of mergers or splits confirmed later leaves the members, values, and weights of historical inputs unchanged. |
| Grouping entity key | The latest verified mapping permitted at the time the split is frozen and applicable to the records concerned | For evaluation on unseen entities, all relevant examples of one entity belong to one partition. Grouping information stays out of historical inputs. |

If accounts A and B are shown to belong to the same person only after prediction, replay for A can use only the history linkable at the time. When evaluating performance on new users, place A and B in the same group. If an old identifier later splits into several entities, check attribution record by record against mapping versions and effective periods. Records that cannot be separated reliably can be grouped conservatively or isolated with a report of the affected scope.

**Set the evaluation objective before splitting the data.** To evaluate predictions of future behavior for known entities, the same entity may occur in several time periods. Still verify the data cutoff at training, when labels mature, and which source items and events span periods. Supply the mapping versions and applicable periods for both keys, the split freeze time, and the source items, request batches, outcome events, and input intervals shared across partitions. When new evidence changes attribution, check cross-partition overlap again and identify the affected versions of the split and evaluation.
