# Resolve record identity, versions and uncertain links

Chapter II · [§§1–2](requests.md) · §§3–4 · [§5](instances.md) · [§6](labels.md) · [§7](coverage.md) · [Sources](coverage.md#references)

## 3. Distinguish copies, revisions, and repeated observations

### 3.1 Establish what each identifier means and where it is valid

A detail record may carry separate identifiers for an entity, operational event, item, version, and delivery. For each, determine who assigns it, where it is unique, whether it can be reused, and whether it survives a device change, system migration, or account split or merger. Decide what the computation counts before choosing the key that identifies that unit. Different items on the same report can share a report number. That alone cannot justify keeping only one row.

**Check whether identifiers remain distinguishable throughout processing.** Preserve the original value, source namespace, and normalized value together. For each normalized key, count how many original keys map to it. Inspect a sample to establish whether they really are aliases for one entity. Work backward from known identities to detect entities split across several keys. Write and read the identifiers back across tables, files, and model interfaces, comparing the values at each boundary.

Converting “0017” and “17” to integers merges them. A common double-precision floating-point representation can also make $2^{53}$ and $2^{53}+1$ indistinguishable (Bray, 2017, §6). For identifiers that require no arithmetic, prefer strings that preserve the original format or a type that can represent the values exactly. Recover lost original values upstream. Adding row numbers after a collision distinguishes rows again but cannot recover their attribution.

Missing values, shared default codes, and expired identifiers are insufficient evidence of identity on their own. Route such records separately from direct matches and preserve their original positions and the reasons direct matching was unavailable.

### 3.2 Determine how often a record contributes from the process that generated it

Identify the underlying operational event or observation, establish the effective version of each observation at the specified time, and account for multiple deliveries of that version. Original message identifiers, acquisition sequence numbers, revision histories, and content comparisons can help identify copies. Equal field values establish only that the fields compared agree.

| Case | Evidence | Effect on a count of actual observations |
|---|---|---|
| Copies of one version | Several deliveries refer to the same observation, item, and version, with identical or losslessly recoverable content. | Count once. Retain all deliveries and evidence of the first successful availability. |
| Correction or supplement | The source confirms that a new version replaces the previous value or updates only specified fields. | Reconstruct one state as of the cutoff using the revision rules. Apply incremental updates to the base version. |
| Withdrawal or entry in error | An authoritative source explicitly invalidates the observation. | Exclude it as specified from the time the withdrawal becomes visible. Keep earlier historical versions. |
| Independent repeat observations | Separate acquisition actions, specimens, or observation sequence numbers establish separate observations. | Keep each one even when readings agree. |
| One observation supports several outputs | The observation meets the criteria for multiple requests or roles. | Register its use for each output and check for duplicate contributions within each output. |

**Identifying versions and ordering them require different evidence.** Use an identifier to establish order only if the source guarantees that it increases with successive revisions. For example, the Fast Healthcare Interoperability Resources standard, Release 5 (FHIR R5), specifies no numerical or alphabetical ordering for resource version identifiers. Its observation statuses also distinguish a corrected result from an observation entered in error (Health Level Seven International, 2023). If an export loses the revision links, keeping the last row by arrival time can allow a retransmitted old message to overwrite a confirmed correction.

After identifying independent observations, decide how much weight each entity should carry. A mean over observations gives greater influence to frequently measured entities. When entities should have equal weight, summarize within each entity as specified before combining across entities. For each entity, list the number of valid observations, the actual number of contributions, and the final weight. Record entities with no valid observations separately and explain whether and why they enter the denominator.

### 3.3 Recover the versions actually available before assigning observations

**Valid time** describes when an event occurred or a fact held. **Transaction time** describes when the database held a version as current (Jensen et al., 1998, §§3.1–3.2). **Availability time** at the prediction service determines whether it could retrieve that version. Upstream registration, commitment to the warehouse, and availability to the service can be several batches apart.

Reconstruct inputs for each result key $k$ in the following order. Select late arrivals and revisions from each source and check both the members of the input and their values. Where actual records are unavailable, test the rules on constructed boundary cases and identify the historical scope that remains unverified.

1. **Locate the readable versions.** Use commit records, snapshots, cache refreshes, or read logs to establish which versions the service could read at the input cutoff $c_k$. Even when the cutoff is inclusive, establish that publication at the same timestamp completed before the actual read.
2. **Reconstruct the state recognized by the source.** Consolidate copies of each version. Apply corrections and withdrawals using authoritative commit sequence numbers, replacement links, or a verified revision order. Replay incremental updates from a known base version up to the cutoff. Leave unmerged branches and unadjudicated conflicts unresolved.
3. **Select members by their reconstructed attributes.** Check the entity, role, status, and period described before aggregating. A correction can move an event outside the window or assign it to another entity. Filtering first by the old entity or date can miss the correction or even reselect a superseded version.

Historical facts must meet both the occurrence and availability conditions. For future arrangements, verify that the relevant plan version was readable by the cutoff and applied to the target period. Record actual execution separately.

**Handle interval uncertainty in first availability in three cases.** Suppose the first availability time lies in a closed interval $[a,b]$ and must strictly precede $c_k$. Even for a version once known to be readable, check whether it had already been withdrawn, overwritten, or removed by retrieval time.

| Evidence | Time eligibility | Action |
|---|---|---|
| $b<c_k$ | Passes the first availability check | Check expiration, the actual read path, and membership. |
| $a\ge c_k$ | Definitely too late | Exclude and distinguish late arrival from arrival exactly at the cutoff. |
| $a<c_k\le b$ | Unresolved | Investigate commit or read order. Preserve the uncertainty interval if the evidence remains insufficient. |

A nominal delay or a historical delay percentile cannot serve as a guaranteed upper bound. A stream processing watermark indicates progress in event time. Downstream users still need to establish when the result was written and became readable (Akidau et al., 2015).

**Check which historical versions survive.** If a source overwrites values in place or physically deletes records and no usable snapshot or complete change log exists, the current state alone cannot reconstruct the observation. After scheduled deletion or anonymization that prevents linkage, use only evidence that remains authorized. A service log that identifies only which prediction procedure ran can verify that choice alone. List unverifiable portions separately under [§1.4](requests.md#14-establish-when-the-absence-of-detail-records-supports-a-zero), specify the affected periods and uses, and exclude them from comparisons that require exact replay. Never reconstruct identity links that were required to be erased.

**Identify the clock behind each timestamp.** Device time reports when the client says the event occurred. Server receipt time records when the message reached that server. Their difference includes transmission and offline buffering delays, so it cannot directly measure device clock offset. For each source, specify the reference clock, independent synchronization evidence, permissible offset, and response to excessive offset. Set tolerances from synchronization accuracy, known drift, and window resolution. After a clock reversal, exceptional jump, or extended disconnection, leave assignment unresolved if the corrected range of possible times still crosses a boundary. When investigating a device clock anomaly, avoid substituting server receipt time for the actual occurrence time. A date alone does not establish that the event occurred at midnight.

**Identify eligible observations before selecting the nearest one.** Filter both streams by their respective cutoffs before pairing. Then check direction, maximum gap, and conditions for reuse. Selecting the nearest observation from all records and discarding it if late misses the next nearest observation that was available at the time.

For simultaneous or equidistant observations, look first for an authoritative order. Use a stable, unique secondary key only when the task permits an arbitrary choice. If order affects true attribution or revision status, retain the tie or mark it unresolved under [§3.4](#34-limit-disputes-to-the-judgments-they-affect). A row number supplies no factual evidence to settle such a tie.

### 3.4 Limit disputes to the judgments they affect

When two sources conflict, first compare the entities, units, periods, versions, and operational states they describe. Identical content may reflect forwarding or separate operational uses. If file contents and processing are identical, a single encoding can be reused. Merging the corresponding observations still requires evidence that they arose from the same event.

Identify the source authorized to correct each attribute and specify how disputes are adjudicated. For records with several plausible interpretations, list the judgments each interpretation would change. Suppose two rows could represent a retransmission or two independent observations, with at least one occurrence confirmed. The answer to “Did it happen?” is yes, but the count lies between one and two. If the entity is also in dispute, even occurrence for a particular entity can be uncertain.

For every unresolved link, retain the original evidence, possible interpretations, affected result keys and computations, currently permitted uses, and evidence needed for the next review, subject to retention permissions. Deliver as established facts only conclusions that hold under all admissible interpretations. If a computation requires a single version and no evidence settles the choice, use inputs independent of the dispute or suspend the affected part of the computation.

## 4. Link records across sources and retain uncertain matches

### 4.1 Specify the relationship, roles, and limits in both directions

Express each link as a testable statement. Which record on the left relates to which record on the right, in what capacity, over what period, and how? Identity, participation in the same event, membership at a given time, adjacency in a sequence, and participation in the same comparison require different evidence. Knowing that two records concern the same entity seldom suffices to establish that they describe the same event.

| Required relationship | From left to right | From right to left |
|---|---|---|
| Each output has one responsible party at a specified time. | Expect exactly one. Zero indicates a gap. For multiple matches, check for overlapping effective periods. | One party may be responsible for several outputs. |
| Reconcile two lists item by item within a given scope, allowing absences. | At most one match per item. Items may remain unmatched. | At most one match per item on this side too. No item can be used twice. |
| An output uses every valid detail record in a period. | Zero or more records may qualify. Check coverage separately. | The same record can contribute to several overlapping windows. |
| Several parties participate in one event. | List participants, roles, and applicable periods. | Verify the evidence for each link and decide whether the intended use requires apportionment. |

Choose the unit to check from the actual constraints. An entity acting in two roles may legitimately appear twice. Repeated occurrences in the same role require investigation. If the amounts assigned to participants must sum to the original total, verify the allocation weights and any unallocated amount. If each party needs only an indicator of participation, preserve membership directly.

### 4.2 Verify identity independently even with a shared key

On each side, check scope, missing and duplicate keys, encoding changes, and effective periods. Then join on the full key. Review a sample of matches and nonmatches using evidence independent of key construction, such as original documents, identifiers issued separately, or a verifiable event sequence. Comparing the fields used to build the key a second time checks only implementation consistency.

**Missing identifiers alone cannot establish that two records belong to the same entity.** Replacing every missing identifier with a common default and joining on that value can pair unrelated records across the two sources. Separate records that lack essential identifiers and check them against other independent evidence. Test cases where both identifiers are missing, only one is missing, or a default code coincides with a valid identifier. Confirm that no pair was accepted solely because both identifiers were missing.

Include effective intervals and mapping versions when a source migrates or reissues identifiers or transfers personnel. Reconcile the mapping table itself in both directions. Even if each detail record matches exactly one row, a systematic shift of identifiers across the batch can pass every count check.

### 4.3 Evaluate candidate generation and match decisions separately when keys are unreliable

First narrow the search with inexpensive conditions. Then confirm, reject, or refer candidate pairs for review. Several complementary retrieval rules can generate candidates separately. Combine the sets, deduplicate by record pair, and retain the rules that retrieved each pair. **Scoring cannot recover true matches omitted during candidate generation.** Check how many relationships established by independent evidence enter the candidate set. Pairs available only after filtering can support an assessment of the subsequent decisions. They cannot establish coverage of all true relationships (Papadakis et al., 2023).

Let $M$ denote the event that a record pair satisfies the required relationship, $B$ the event that it enters the candidate set, and $g$ the comparison outcomes for attributes such as name, time, and location. Within the candidate set, a likelihood ratio measures how strongly the evidence supports a match (Fellegi & Sunter, 1969).

$$
\Lambda(g)=\frac{P(g\mid M,B)}{P(g\mid \neg M,B)}.
$$

This expression applies to discrete outcomes. For continuous differences in time or distance, use the corresponding conditional densities or first group the values into intervals. When both classes are possible and the denominator is nonzero, posterior odds equal prior odds among candidates multiplied by $\Lambda(g)$.

**Estimate the discriminatory value of evidence among the actual candidates.** Suppose only pairs with equal postal codes can enter the set. Among candidates, both matches and nonmatches agree on postal code with probability 1, giving a likelihood ratio of 1. Reapplying the weight of postal code agreement from the full population would count the same evidence twice. The particular postal code or finer address differences may still help. For a union of retrieval rules, reestimate on the actual candidate set or stratify by the combination of rules that retrieved each pair. Estimate prior odds and likelihood ratios on the same population. Count a pair retrieved by multiple routes only once (Murray, 2016).

Individual likelihood ratios can be multiplied when the comparison outcomes are mutually independent within each of the two candidate classes, matches and nonmatches. A postal code and administrative district derived from the same address are often dependent. Assess their joint evidence in that case. Interpret missing fields in light of how missingness arose. Neither agreement nor disagreement follows automatically.

Set conditions for automatic acceptance, rejection, and review from the downstream consequences of false and missed links. The top score establishes only a relative rank among available candidates. Keep open the possibility of no match or an unresolved link when all candidates are weak, the two best scores are close, or essential facts conflict. For a learned matching rule, record the eligible fitting data and version. Links used in prediction inputs may draw only on evidence available at the time.

### 4.4 Check whether the local matches can all hold simultaneously

**One-to-one relationships.** Choosing the best score in each row can assign the same entity to two records. Solve jointly for records that share candidates, limiting use to at most once on each side and allowing records without a qualifying match to remain unmatched. Require a complete assignment only with evidence that the lists are complete and genuinely correspond one to one. If several assignments fit the evidence equally well, confirm only the links they all support (Sadinle, 2017).

**Entity resolution.** Merging groups of $m$ and $n$ records on the basis of shared identity implies $mn$ new identity links across the groups. Inspect the critical evidence connecting the groups, mutually exclusive attributes within them, and temporal conflicts. Sharing an address, device, or contact detail does not establish identity. Different links in a chain may involve different shared attributes. A connected group of records linked through such attributes need not represent one person (Binette & Steorts, 2022).

**Relationships with time periods or roles.** Check mutual exclusions within periods and changes across periods. One member may belong to different organizations successively. Flattening every period's links into a single permanent mapping can misclassify legitimate changes as conflicts and introduce a later affiliation into an earlier prediction.

### 4.5 Estimate linkage quality within the intended scope of use

Let $K$ be the set of required outputs that need the relationship, $H$ the subset meeting the specified matching conditions, $P$ the pairs accepted by the system, and $T$ the complete set of independently verified true pairs. Restrict all sets to the same evaluation scope. Define what constitutes one pair by relationship and role before counting.

$$
C_{\text{match}}=\frac{|H|}{|K|},\qquad
\text{precision}=\frac{|P\cap T|}{|P|},\qquad
\text{recall}=\frac{|P\cap T|}{|T|}.
$$

The first measure gives the share of required outputs that meet the matching conditions. Precision measures how many accepted pairs are correct, and recall measures how many true pairs were recovered, each as a proportion. Record a measure as inapplicable if its denominator is zero. Where zero links are permitted, distinguish confirmed absence from unresolved status. For tasks involving multiple members, check the completeness of the entire group. Even with a low error rate per pair, many requests may contain at least one error.

**For grouped records, also check recovery with equal weight per entity.** Pairwise metrics must include in $P$ all pairs implied to represent the same entity by the final grouping, including those without a directly confirmed link. A group of $m$ records contributes $m(m-1)/2$ pairs. Erroneous mergers of large groups can dominate pairwise metrics, while entities with only one record have no true within-group pairs.

**Exact recovery by entity**, or cluster recall, uses as its denominator the true entities whose complete membership can be verified. Count in the numerator those recovered exactly by one predicted group, with no missing or extraneous members (Binette et al., 2024). Compare against the entire predicted group. Removing records outside the review list first could hide false mergers. Include entities with a single record and report mergers and splits by group size. Count groups with unverifiable membership separately as unresolved and limit the interpretation of the metric to the verified portion.

When exhaustive verification is impractical, draw a stratified sample covering automatic acceptances, rejections, unresolved cases, and entities without candidates. Use independent material to find the true links for unmatched, matched, and partially recovered entities. An incorrect link from A to B adds a false link and may also miss the true link from A to C. Weight the results to reflect stratum sizes under the sampling design. Report numbers verified, uncertainty intervals, and the proportion that could not be adjudicated. A representative review of accepted pairs alone can estimate precision. Recall remains unknown (Harron et al., 2017, and Doidge et al., 2021).

Finally, compare rates of missed, false, and unresolved links by source, period, data sparsity, and key subgroups authorized for inspection. An identity error can change both inputs and labels. Temporarily remove disputed links or substitute plausible alternatives, recompute affected results, and identify conclusions that change. Repeat the sample review after changes in identifier rules, collection methods, or candidate set sizes. When a false link could introduce another entity's data into a request, a gain in coverage alone cannot justify relaxing acceptance criteria.
