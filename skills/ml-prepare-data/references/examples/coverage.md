# Verify keys, membership and coverage

Chapter II · [§§1–2](requests.md) · [§§3–4](identity.md) · [§5](instances.md) · [§6](labels.md) · §7 · [Sources](#references)

## 7. Verify coverage and counts after joins, filtering, and expansion

### 7.1 Specify the keys and permitted counts for each check

Whenever an operation can change the population, membership, number of contributions, or output positions, list expectations before the operation and count actual results afterward. Derive the expected list from evidence independent of that step. For large batches, check partitions by request batch, date, and source, with separate checks across partitions for duplicates, omissions, and boundary records (Schelter et al., 2018, and Breck et al., 2019).

Let $K$ be the set of keys to check at this step, $l_k$ and $u_k$ the minimum and maximum permitted matches for key $k$, and $m_k$ the number of qualifying links observed. For each $k\in K$, check

$$
l_k\le m_k\le u_k.
$$

Where no upper limit applies, check only the lower bound. If three measurements must be present together or all absent, first check $m_k\in\{0,3\}$. For $m_k=3$, also verify that each of the three measurement types occurs once. Count constraints catch only some errors. Verify separately that the actual keys are in scope and that the members are correct.

| Step | Key to check | Usual condition | Reverse check |
|---|---|---|---|
| Generate required outputs | Request and target component | Each expected key occurs once. | Were any outputs generated outside the eligible population? |
| Join an optional attribute | Result key, attribute, and applicable time | Zero or one valid value, with a reason for zero. | Which times use the same version of the attribute? |
| Attach historical records | Result key and event type | Zero or more records. Check multiplicity for each underlying event. | May one event be used in all windows in which it appears? |
| Construct derived instances | Parent key and member, position, or comparison role | Instances satisfy the segmentation and pairing rules. | Are any instances missing a parent or assigned to the wrong one? |
| Link labels | Result key, definition, and frozen version | Every output has a status. A single-valued task has at most one official value per output. | Was evidence mistakenly counted twice or applied across levels? |
| Restore results for delivery | Original result key | Each output has one explicit delivery status. | Did any predictions go to entities outside the roster? |

### 7.2 Check scope, counts, and member identity separately

State what the step may change. Adding optional attributes must preserve all original required outputs. Selecting examples currently eligible for supervision may narrow the population if each exclusion can be traced to an eligibility condition. When checking derived instances, establish exactly which members should appear under each parent.

| Check | Procedure | Pass condition |
|---|---|---|
| Basis of the lists | Verify unit, batch, period, and version for the expected and actual lists separately. | The same identity fields refer to the same level on both sides. Each expected key is unique and complete. |
| Expected scope | Trace every expected item forward, then every actual item back to its source. | All keys that must be kept are accounted for. No unauthorized keys were added. |
| Occurrences | Count actual qualifying links per key, explicitly recording zero when none exist. | Every key meets the count rule. Surplus records under other keys cannot compensate for omissions. |
| Member identity | Compare in both directions by full key, member, role, and original position, consulting independent evidence where needed. | Every expected member is present, every actual member is supported, and identities and roles agree. |

**Check retention of required outputs separately from detail counts.** With no match for an optional attribute, there is still one required output and zero actual matches. If only a detail list is at hand, start from the expected roster and fill in each match count. Counting only outputs that have details cannot identify those that never entered processing.

Equal totals can hide an omission paired with a duplicate. Even when every key occurs once, swapping the data of two entities passes the count check. For each discrepancy, preserve the original key, expected and actual identities, permitted and observed counts, and the first step showing the discrepancy. Use these details to locate the scope of the repair.

### 7.3 Count and aggregate independent sets of detail records separately

When two sets of detail records correspond to one output, pairing them on the result key alone repeats each record for every member of the other set. Suppose output $k$ has $r_k$ maintenance records and $a_k$ alarm records. If all result keys are retained and an empty set receives a single empty position, expansion yields the following number of rows for that output.

$$
\max(1,r_k)\max(1,a_k).
$$

With records on both sides, every maintenance charge appears once per alarm. Two maintenance jobs costing 30 yuan each and three alarms produce six rows. Summing the amounts gives 180 yuan. Deduplicating by amount leaves only 30 yuan. The two jobs have different event keys and total 60 yuan.

Choose the order of operations according to the calculation.

1. **Separate statistics for each set.** Determine membership and valid versions independently for each set. Aggregate each to at most one row per final join key, then join both back to the output roster. For every key, compare distinct event counts, valid value counts, and totals before and after the join.
2. **Links between maintenance jobs and alarms.** Specify direction, time range, and whether an alarm can belong to multiple jobs. Then generate pairs. Check every link and the number of uses of each event. Aggregating first would lose times or members needed for linkage.
3. **Both sets of raw records.** Deliver separate detail records keyed by result or two nested collections. Preserve the order within each set. Perform comparisons across sets as specified when the model requires them.

After a repair, check the number of contributions from each event as well as the output row count. Deduplicating complete rows can remove legitimate repeat observations and still leave repeated charges in rows with distinct alarm identifiers.

### 7.4 Retain all required outputs when filtering observations

**Determine the eligibility of individual observations, then record those judgments against the required outputs.** Each observation's eligibility depends on identity, applicable period, version, availability time, and permitted use. Even when no observation qualifies for a prediction, keep the original identifier, filtering criteria, and processing status.

For a task that requires readability by the cutoff, establish the cutoff time and whether it is inclusive. The cases below require availability strictly before the cutoff. If the cutoff is missing, suspend the time judgment for that output. Otherwise, check each original record's availability time and keep counts from before filtering to distinguish the following states.

| Finding | Supported conclusion | Action |
|---|---|---|
| No candidate observation found | No matching record has been found so far. | Check source completeness and whether the entity can be identified. Then apply [§1.4](requests.md#14-establish-when-the-absence-of-detail-records-supports-a-zero) to decide whether zero is justified. |
| All candidates first became readable at or after the cutoff | No observation meets the time condition. | Retain the output. Record lateness or exact coincidence with the cutoff. The event may still have occurred. |
| Availability time unknown for some candidates | Time eligibility is known for the rest, but the total eligible count may be uncertain. | Keep the verified portion and the number unknown. Check whether the unknown portion could change selection or aggregation. |
| Confirmed matches exceed the permitted maximum | The count constraint has already been violated. | Check for copies, concurrent versions, and identity conflicts. Suspend affected computations until adjudication. |

Suppose at most one valid observation is allowed. One has been confirmed eligible and a second independent observation lacks only its availability time. Either one or two observations may qualify, so the check cannot yet pass. If the only requirement is to establish the existence of at least one observation, the known portion suffices.

For acceptance, take an output with a single eligible observation and change its availability in turn to late, exactly at the cutoff, and unknown. Check that the roster remains unchanged while eligibility responds to the evidence. For sources allowing availability exactly at the cutoff, also verify the order of publication and actual retrieval at that timestamp.

### 7.5 Check members after expansion and parents after recombination

Retain the parent list from before expansion and generate expected child keys under the original rules. Compare original members and positions within each parent before aggregating back to parents. If recombination requires complete positions, any missing, duplicate, or out-of-range position must prevent it. If partial delivery is allowed, return the missing positions and valid scope together. Leave the remaining positions in place.

Check against the target dates or original coordinates specified before expansion. If the task requires results for three consecutive days and returns one for day 1 and two for day 3, the count is sufficient but day 2 is missing. Neither sorting nor renumbering can recover it. Explain individually why any parent produced no instances and how it was handled.

For each intentional filter, identify the level at which it changes scope. An entity deactivated before prediction may be excluded under the eligibility rules. A label awaiting review limits current supervision only. Retaining entities with complete histories alone can also change the mix of new and established entities. Track expected key counts, distinct original keys remaining, extra keys, keys affected by each cause, and overlaps among causes at each step. When exclusion counts must reconcile to the total, assign one mutually exclusive primary reason per item and retain secondary reasons as well.

If a discrepancy appears between steps, locate the earliest step that changed membership or contribution counts. Retain the smallest input that reproduces the error. After repair, rerun failing cases, previously correct cases, and counts for the entire batch. After a source revision, compare rates of omissions, duplicates, unresolved cases, and fallbacks across versions. Review partitions with abrupt changes first.

### 7.6 Verify order and attribution before delivery by position

When later computations pair inputs and labels by position, both sides must refer to the same entity and output component at each position. Totals, key sets, and uniqueness checks miss discrepancies caused by ordering the same members differently.

1. Align inputs, labels, and statuses by full example key and output component. For examples with several members, also check group membership, sequence length, and valid positions. Check for duplicates and extra records before imposing the required order.
2. Select or reorder inputs, labels, weights, validity indicators, and groups with a single position mapping. Before removing operational identifiers, compare the ordered keys on both sides position by position. Keep the mapping from positions to required outputs.
3. If examples were reordered by length or batched before computation, restore them by example key and output position when collecting results. Where one output receives several contributions, combine them under the agreed rule before checking delivery status.

**Test dependence on storage order in two separate passes.** If the original order has operational meaning, first save it in an explicit ordering field. Shuffle only the physical row order in the following checks, leaving the operational order intact.

| Check | Hold fixed | Rerun and verify |
|---|---|---|
| Alignment | Source snapshots, sampled keys, and number of times each key was drawn | Shuffle just one source, then repeat linkage and reconstruction. Check inputs, labels, statuses, weights, and output positions by key. |
| Sampling | Candidate list before sampling, operational keys, strata, salt or saved random assignments, and rule version | Reorder the rows and repeat sampling. Check selected members, draw counts, and stratum membership. Checking sample size alone misses substitutions. |

For nearest-value selection, truncation among tied scores, and selection among copies, deliberately swap the storage order of tied items. Where a unique choice is required, verify that the primary order and successive tie rules determine one result. Where ties are allowed, compare members and counts. A factual uncertainty should remain unresolved after the swap. Check identifiers, membership, statuses, and positions exactly as defined. For numerical values subject to rounding, use tolerances specified in advance.

### 7.7 Determine which outputs to deliver for each use

For every required output, state the obligation to respond, the prediction procedure actually used, and the form of supervision the evidence supports. An output with complete inputs and a label awaiting review can receive a prediction while remaining ineligible for training that requires a confirmed label. An output with a known label for which only a fallback was possible still belongs in the evaluation of the corresponding service population. Eligibility for training a particular model depends on whether the inputs available at the time met that model's requirements.

**Check the denominator against the original roster.** For feature family $G$, build the set $K$ of applicable required outputs before joining the feature values. Reconcile the result keys after the join. Keep outputs with failed retrievals or fallback predictions on the roster and list inapplicable outputs separately. Use [Chapter I, §1.3](../design/evidence.md#13-measure-availability-across-the-full-population) to compute availability $C_G$ and its full and reduced components.

**Report bounds when historical evidence is incomplete.** Suppose the roster of applicable outputs is complete and nonempty, but for $U$ outputs the evidence cannot establish whether the minimum conditions held at the time. Leave those statuses unresolved. Let $N_A$ count outputs verified to have met the minimum. Using all applicable outputs as the denominator gives

$$
\frac{N_A}{\lvert K\rvert}\le C_G\le\frac{N_A+U}{\lvert K\rvert}.
$$

The lower and upper bounds correspond to all unknown cases being unusable or usable, respectively. If the evidence establishes that the minimum was met but cannot distinguish full from reduced availability, include the output in $N_A$, exclude it from $U$ and report the unknown level separately. If the expected roster itself cannot be reconstructed, limit the report to the scope supported by the evidence. The proportion among recovered outputs cannot stand for all requests.

**Check the units before reporting completion and label confirmation.** Reassemble the outputs by request and check the agreed delivery conditions. One missing output prevents completion when all are required. Report completed requests that used fallback separately. For each applicable result key, check label status at the extraction cutoff and distinguish immature labels, loss to follow-up and disputed attribution. Apply the counting rules in [Chapter III, §3.3](../observations/fallback.md#33-measure-actual-coverage-under-time-and-capacity-constraints).

If records have been linked across the wrong entities, future information has entered inputs, or results have been delivered to the wrong positions, isolate the affected links or batches first. Repair the earliest erroneous step. When the affected scope is known, the rest may remain in use. For every unresolved case, specify the facts still supported, permitted uses, additional evidence needed, and party responsible for review.

### 7.8 Record and verify the alignment of prediction examples and observations

A small, low-risk project can use one table to reconcile all three records on the first pass. Combine applicable entries below on one page and attach operational rules and verification records. When inferring identity across sources, using partial annotations, or sampling nonuniformly, add error and bias checks appropriate to the intended use. Where linkage errors are costly, specify tolerable levels of false and missed links in advance and arrange independent verification.

| Record | Evidence to retain | Acceptance check | Suggested reviewers |
|---|---|---|---|
| Prediction scope and definitions | Triggers, eligibility, schedule, result key, and target version | Use an independent list to find omissions. Inspect entry, pause, exit, and retry cases. | Operations or domain specialists and the data team |
| Sources and readable versions | Identifier scope, revision history, reference clock, cutoff, and evidence of reads | Replay corrections, withdrawals, and events exactly on a boundary. Distinguish zero, unavailability, and unverifiable replay. | Data and platform teams |
| Entities and linkage | Input and grouping entity keys, mapping versions, split objective, and freeze time | Check false and missed links, exact group recovery, and subgroup differences. Recheck cross-partition overlap and original inputs after changes in attribution. | Domain specialists, data team, and modelers |
| Instances and positions | Parents, shared instances, roles, coordinates, output positions, and tie rules | Check parents with no instances, coverage gaps, contribution weights, and reconstruction after shuffling. | Modelers and data team |
| Labels | Entity level, target window, freeze time, evidence, and adjudication version | Check evidence for positives, coverage for negatives, causes of unresolved status, and effects of revisions separately. | Domain specialists and annotation or data team |
| Supervision and sampling | Verified labels and unlabeled pool, sampling unit, probabilities, weights, and correction plan | Resample after reordering. Look for entities with no chance of selection, misuse of fields known only afterward, and duplicate corrections. | Modelers, data team, and evaluation lead |
| Delivery and review | Lists by use, coverage denominators, fallbacks, unresolved scope, and conditions for rechecking | Recover results by key. Check availability, completion, and confirmation rates separately and revisit exceptions. | Modelers, platform team, and operations |

Recheck the affected scope after changes in matching rules, identifiers, time zone rules, source delays, sampling methods, label definitions, or output order. Preserve both sets of results, rule versions, and reasons for differences. For implementation of reuse and replay, see Chapter XI, §§[3](../computation/comparison.md#3-compare-training-and-prediction-paths-and-locate-discrepancies), [4](../computation/reuse.md#4-choose-what-to-precompute-cache-or-compute-on-demand).

#### Example record for a return with the same fault within 30 days of handover

Each of three simulated handover records corresponds to one device, one prediction request, and one required binary output. All three handovers occur at 10:00 on April 1 in a time zone with a fixed offset. Use the continuous 720-hour window in [§6.2](labels.md#62-separate-the-input-cutoff-target-window-and-label-confirmation-time). The batch involves no sampling, segmentation, or data splitting.

The first label freeze occurs two hours after the window closes. Assume every intake channel relevant to B can confirm complete records and no late reports by then. Assess other channels on their own evidence. The two-hour interval illustrates an early freeze and supplies no general deadline for confirming negatives.

| Item | Verified rules and evidence |
|---|---|
| Expected roster and identity | The handover register contains A, B, and C for distinct devices. Identify each result by handover number and task version. Retrieve history with the device serial number mapping available at handover. |
| Inputs | Retrieval closes at handover, $c_k=t_k$. Identify events by device and alarm number. Reconstruct valid versions readable strictly before $c_k$, then select alarms occurring in $[t_k-7\text{ days},t_k)$. Use the alarm count only with complete coverage of the period. Otherwise, use a fallback that omits alarms. |
| Labels | The first fault report time determines window membership. Confirm attribution by reference to the original order and final adjudication of whether the fault was the same. A negative requires coverage of every intake channel and resolution of late reports and pending reviews. |
| Delivery and review | Retain one result and a label status per handover. Freeze labels at 12:00 on May 1 and 12:00 on May 4. Operations confirms attribution, the data team confirms channel coverage, and modelers and the platform team check input replay and fallback use. |

| Result key | Input conditions and expected treatment | Outcome evidence | May 1 | May 4 |
|---|---|---|---|---|
| A | Complete coverage and no past alarms. Count 0. | Fault reported at 10:00 on May 1 and confirmed as the same fault on May 3. | Pending review | 1 |
| B | Complete coverage. The same version of the only alarm was retransmitted twice before the cutoff. Count 1. | The only new report came at 10:01 on May 1. By the first freeze, all channels had confirmed complete coverage of the window and no pending cases. | 0 | 0 |
| C | The alarm source was unavailable for one day. Use the fallback. | One intake site still lacks a week's records at both freezes. No other channel reports a qualifying event. | Insufficient coverage | Insufficient coverage |

**Reconciliation.** All three result keys remain on the roster throughout. For the historical alarm family, two outputs have full availability and none have reduced availability. The documented input gap for C establishes that the family was unusable then. Thus $C_G=2/3$. A and B use the original procedure, and C uses the fallback. All three results arrive on time, giving a request completion rate of $3/3$.

The label confirmation rate rises from $1/3$ at the first freeze to $2/3$ at the second. By then A qualifies within the window, B does not, and C remains unresolved. The 30-day return proportion for the entire batch can only be $1/3$ or $2/3$. The proportion of $1/2$ among confirmed cases cannot represent the entire batch. Review C's label once the site supplies the missing records. Historical inputs continue to use the versions available at handover.

## References

### Data provenance, time, and quality checks

- Akidau, T. et al. (2015). [The Dataflow Model: A Practical Approach to Balancing Correctness, Latency, and Cost in Massive-Scale, Unbounded, Out-of-Order Data Processing](https://www.vldb.org/pvldb/vol8/p1792-Akidau.pdf). *Proceedings of the VLDB Endowment*, 8(12), 1792–1803.
- Breck, E. et al. (2019). [Data Validation for Machine Learning](https://proceedings.mlsys.org/paper_files/paper/2019/file/928f1160e52192e3e0017fb63ab65391-Paper.pdf). MLSys.
- Buneman, P., Khanna, S., & Tan, W.-C. (2001). [Why and Where: A Characterization of Data Provenance](https://doi.org/10.1007/3-540-44503-X_20). ICDT.
- Jensen, C. S. et al. (1998). [The Consensus Glossary of Temporal Database Concepts – February 1998 Version](https://www2.cs.arizona.edu/~rts/pubs/LNCS1399.pdf). In *Temporal Databases: Research and Practice*, LNCS 1399, 367–405.
- Schelter, S. et al. (2018). [Automating Large-Scale Data Quality Verification](https://www.vldb.org/pvldb/vol11/p1781-schelter.pdf). *Proceedings of the VLDB Endowment*, 11(12), 1781–1794.

### Record linkage across sources and match quality

- Binette, O., & Steorts, R. C. (2022). [(Almost) All of Entity Resolution](https://doi.org/10.1126/sciadv.abi8021). *Science Advances*, 8, eabi8021.
- Binette, O. et al. (2024). [How to Evaluate Entity Resolution Systems: An Entity-Centric Framework with Application to Inventor Name Disambiguation](https://arxiv.org/abs/2404.05622). arXiv:2404.05622.
- Doidge, J., Christen, P., & Harron, K. (2021). [Quality Assessment in Data Linkage](https://www.gov.uk/government/publications/joined-up-data-in-government-the-future-of-data-linking-methods/quality-assessment-in-data-linkage). GOV.UK, *Joined up data in government: the future of data linking methods*.
- Fellegi, I. P., & Sunter, A. B. (1969). [A Theory for Record Linkage](https://doi.org/10.1080/01621459.1969.10501049). *Journal of the American Statistical Association*, 64(328), 1183–1210.
- Harron, K. L. et al. (2017). [A Guide to Evaluating Linkage Quality for the Analysis of Linked Data](https://doi.org/10.1093/ije/dyx177). *International Journal of Epidemiology*, 46(5), 1699–1710.
- Murray, J. S. (2016). [Probabilistic Record Linkage and Deduplication after Indexing, Blocking, and Filtering](https://arxiv.org/abs/1603.07816). arXiv:1603.07816.
- Papadakis, G. et al. (2023). [Benchmarking Filtering Techniques for Entity Resolution](https://doi.org/10.1109/ICDE55515.2023.00389). ICDE.
- Sadinle, M. (2017). [Bayesian Estimation of Bipartite Matchings for Record Linkage](https://doi.org/10.1080/01621459.2016.1148612). *Journal of the American Statistical Association*, 112(518), 600–612.

### Levels of supervision, feedback, and sampling

- Austin, P. C., Lee, D. S., & Fine, J. P. (2016). [Introduction to the Analysis of Survival Data in the Presence of Competing Risks](https://pmc.ncbi.nlm.nih.gov/articles/PMC4741409/). *Circulation*, 133(6), 601–609.
- Bekker, J., & Davis, J. (2018). [Learning from Positive and Unlabeled Data under the Selected At Random Assumption](https://proceedings.mlr.press/v94/bekker18a.html). *Proceedings of Machine Learning Research*, 94, 8–22.
- Busa-Fekete, R. et al. (2023). [Easy Learning from Label Proportions](https://proceedings.neurips.cc/paper_files/paper/2023/hash/3085fd61063840fdb2e6eafac58589f8-Abstract.html). NeurIPS.
- Chapelle, O. (2014). [Modeling Delayed Feedback in Display Advertising](https://doi.org/10.1145/2623330.2623634). KDD.
- Gupta, A., Dollár, P., & Girshick, R. (2019). [LVIS: A Dataset for Large Vocabulary Instance Segmentation](https://openaccess.thecvf.com/content_CVPR_2019/papers/Gupta_LVIS_A_Dataset_for_Large_Vocabulary_Instance_Segmentation_CVPR_2019_paper.pdf). CVPR.
- Lakkaraju, H. et al. (2017). [The Selective Labels Problem: Evaluating Algorithmic Predictions in the Presence of Unobservables](https://doi.org/10.1145/3097983.3098066). KDD.
- Maron, O., & Lozano-Pérez, T. (1997). [A Framework for Multiple-Instance Learning](https://proceedings.neurips.cc/paper_files/paper/1997/hash/82965d4ed8150294d4330ace00821d77-Abstract.html). NIPS.
- Saito, Y. et al. (2020). [Unbiased Recommender Learning from Missing-Not-At-Random Implicit Feedback](https://doi.org/10.1145/3336191.3371783). WSDM.
- Suresh, K., Severn, C., & Ghosh, D. (2022). [Survival Prediction Models: An Introduction to Discrete-Time Modeling](https://doi.org/10.1186/s12874-022-01679-6). *BMC Medical Research Methodology*, 22, 207.
- Wang, H., Zhang, A., & Wang, C. (2021). [Nonuniform Negative Sampling and Log Odds Correction with Rare Events Data](https://proceedings.neurips.cc/paper/2021/file/a51c896c9cb81ecb5a199d51ac9fc3c5-Paper.pdf). NeurIPS.

### Technical standards and engineering references

- Bray, T. (2017). [The JavaScript Object Notation (JSON) Data Interchange Format](https://www.rfc-editor.org/rfc/rfc8259.html). RFC 8259, §6.
- Health Level Seven International (HL7). (2023). FHIR R5. [Resource](https://hl7.org/fhir/R5/resource.html), [Observation](https://hl7.org/fhir/R5/observation.html), [Observation Status](https://hl7.org/fhir/R5/codesystem-observation-status.html).
- Kimball Group. [Factless Fact Tables](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/factless-fact-table/).
- Sharma, U., & Bormann, C. (2024). [Date and Time on the Internet: Timestamps with Additional Information](https://www.rfc-editor.org/rfc/rfc9557.html). RFC 9557.
- Statistics Canada. [3.5.1 Weighting](https://www150.statcan.gc.ca/n1/edu/power-pouvoir/ch6/5214809-eng.htm). See “Design weight.”
