# Choose reference sets, neighbors and paths

Chapter VII · §§1–2 · [§§3–5](aggregation.md) · [§§6–7](incomplete.md) · [Sources](incomplete.md#references)

**Begin by specifying the population and quantity a relational feature describes.** For each prediction request, identify whose attributes might reveal a difference relevant to the prediction. Then choose the relationships to follow, the eligible members, how much each unit contributes and which connections to preserve after aggregation. The source table, grouping fields and aggregation function alone leave these questions open.

Use a **result key** to identify each required output within a prediction request. The key typically includes the target entity or pair, prediction time and target period. The **input cutoff** $c$ limits which information the system can use. It can precede prediction time when inputs must be prepared in advance. Different target periods can require different relationships for the same entity.

Identify the **eligible fitting data** before constructing features. Estimate parameters only from training data permitted in the current fit. A training row's inputs must not reveal its own outcome, directly or indirectly. For each evaluation, isolate the labels to be predicted and any related outcomes excluded by the evaluation design. Historical replay must respect the time each outcome became known. Apply these restrictions to reference selection, contribution weights and the handling of incomplete information throughout this chapter.

## 1. Define the reference population and quantity of interest

### 1.1 Specify the quantity the feature should describe

Determine the role of entities other than the target. Peers provide a reference level. Participants jointly determine totals or composition. Upstream, downstream and intermediate entities determine possible directions of influence. Each role has its own membership criteria, even if all relationships come from one table.

| Quantity of interest | Membership criterion | Statistical unit and representation |
|---|---|---|
| Typical level under comparable conditions | Key determinants of the measured property agree. Other differences fall within tolerance. | One representative value per peer, weighted for the target population. Retain location, dispersion and reference size. |
| Total shared across participants | Entities actually consume, produce or bear the quantity within the specified scope. | Attribute each additive contribution to its owners. Retain the total, scope and unassigned amount. |
| Activity intensity or event proportion | Entities or exposures genuinely at risk during the period | Use opportunities, duration or service volume as appropriate. Retain numerator and denominator. |
| Direct or indirect dependency | Entities connected to the target under specified direction, relation type and timing constraints | Organize by source, indispensable step or alternative path. Preserve overlap and concentration. |
| Compatibility of two entities | Experiences, partners or resources relevant to the pair | Retain each side's size, the shared portion and its fraction of each side. |

Distinguish **a fact about a specified population** from **a reference level estimated from other entities**. The fact defines the population boundary. With missing members, report the known part, bounds or a justified estimate. A reference population can expand as long as comparability holds. This distinction determines which fallbacks in [§6](incomplete.md#6-determine-what-to-return-for-incomplete-rosters-or-missing-values) make sense.

A link used only to retrieve a unique, unambiguous attribute needs a key-based match. Consider relational features if entities with identical attributes warrant different predictions under different external conditions. Represent the difference through composition, relative position, shared exposure or connectivity. Similar entities may cluster, share an environment or interact. Adjacency and correlation alone cannot identify propagation or an intervention effect (Shalizi & Thomas, 2011).

### 1.2 Distinguish the output, selection and contribution units

The **output unit** follows from the request. The reference may depend on a pair of entities, a candidate or a target period. Share a final aggregate across requests only if membership, timing, exclusions, values and weights agree. Keep the result key even for requests without members.

The **selection unit** is the entity to which eligibility, ranking and quotas apply. When selecting the nearest members, one member reached by several paths takes one place. When selecting distinct routes, routes to the same destination can take separate places. Organize candidates by selection unit before ranking or truncating.

The **contribution unit** is what the final statistic counts or weights separately. Each activity of a selected member may contribute once, or all its activities may first form a single member attribute. The first describes the distribution across activities. The second describes the distribution across members. They differ systematically if activity frequency depends on the member attribute.

Keep identifiers for relationships, members and events that identify repeated records of the same fact. Use common deduplication and aggregation rules only when the facts to distinguish, scope of values and denominators agree. Marginal attribute distributions, joint attributes of the same member and correspondences across tables require different information. Combining records too early limits the features that can be constructed later (Perlich & Provost, 2003).

### 1.3 Distinguish neighbor attributes from historical outcomes

For ordinary neighbor attributes, membership and values must both be available by the cutoff and applicable to the relevant period. For historical outcomes, determine which cases also have usable results. **Knowing the relationship does not establish the outcome at its other end.** The relationship, activity, end of observation and recording of the outcome can occur at four different times.

How outcomes become known also determines whom the reference represents. A previous policy may have directed earlier, more frequent reviews toward high-risk entities. Propagating the positive rate among reviewed entities can transfer that selection bias to neighborhood statistics. Bias can accumulate if those statistics then influence who receives review (Lakkaraju et al., 2017, Dal Pozzolo et al., 2018).

Keep separate counts of eligible, reviewed and confirmed cases and the applicable policy version. When only reviews reveal outcomes, unreviewed cases remain unknown. Without evidence of representativeness or a reliable correction, interpret the rate only for reviewed cases with known outcomes. For population estimates, prefer an independent audit sample covering the target population or use [§6.3](incomplete.md#63-distinguish-sampling-deliberate-truncation-and-unreported-relationships) when the sampling mechanism is documented.

## 2. Reconstruct eligible relationships and select members, neighbors and paths

### 2.1 Distinguish when a relationship applies from when it becomes available

Fix the input cutoff $c$ for each request. Use [Chapter II, §3.3](../examples/identity.md#33-recover-the-versions-actually-available-before-assigning-observations) to reconstruct the relationships knowable by $c$ from version precedence, retractions and actual availability times. Then assess membership for the period relevant to the quantity. A relationship may take effect before registration. A scheduled change may take effect after the cutoff. Database valid time and transaction time describe different facts. Synchronization across systems can further delay availability to the predictor (Jensen & Snodgrass, 1996). When constructing a history, resolve changes of membership before selecting records for the window ([Chapter VI, §2.2](../history/cutoffs.md#22-reconstruct-versions-before-selecting-the-history)).

Choose the applicable period according to the question.

- **Membership at a specified time.** Identify members at that time, then retrieve their attributes or histories. Include records from before entry only if the attribute can arise outside the group.
- **Activity attributable to a group over a period.** Align each activity or exposure interval with the membership then in effect. Split intervals at membership changes. If only an interval total is known and its components cannot be recovered, assigning the entire history to the final group lacks support.
- **Known arrangements for a target period.** Use the version published and available by the cutoff that applies to the target period. Separate scheduled from actual participants. Determine membership separately for each target period sharing a cutoff.
- **Shared exposure.** Intersect the periods of participation, actual activity and the period in question. Take the union of overlapping intervals if exposure through any relation suffices. Measure exposure by relation if each contributes additively.

Exclusive membership, simultaneous memberships and permitted gaps impose distinct conditions. Resolve conflicting exclusive assignments using authoritative versions or handover rules. Retain all valid concurrent memberships and decide on allocation in [§3](aggregation.md#3-interpret-repeated-matches-and-assign-final-weights). When completeness is uncertain, mark membership unresolved. An unmatched record alone cannot establish nonmembership.

**Features derived from a graph inherit the time constraints of the entire input graph.** Edges outside the target neighborhood may influence connected components, communities, PageRank, core numbers and graph embeddings. Backfilling the latest component identifiers into history can merge previously unconnected groups. Aggregating only earlier activity cannot undo this use of future information in member selection.

Construct the graph from eligible edges and node attributes before computing structural quantities. Reconstruct at each cutoff, use a historical snapshot published by that time or maintain incremental state that incorporates only available changes. Retain the graph cutoff, result availability time and version in all three cases. Reproduce actual staleness when using older snapshots. If the full graph history cannot be reconstructed, consider a local neighborhood with time restrictions at every step. State what it covers. Apply the restrictions to edges, attributes and precomputed degrees even in a local search (You et al., 2022, Robinson et al., 2024).

### 2.2 Restrict path direction and type by the meaning of each relationship

Specify the starting point, permissible intermediate entities, edge types and directions, destination and stopping rule. Even with the same endpoint types, intermediate relations can denote common membership, direct contact or a shared dependency. In heterogeneous networks, a **meta-path** describes such a sequence of typed relations (Sun et al., 2011). Keep distinct mechanisms separate until their contributions can legitimately substitute for one another.

For simultaneous relationships, all validity intervals must share an intersection within the period of interest. For sequential transmission, compare the completion of each step with the start of the next. Allow for processing time, maximum waiting time and whether a same-time handoff is possible. Tracking one event or carrier also requires continuity of identity. Temporal reachability establishes only an opportunity for transmission (Kempe et al., 2002).

Choose path length from the range of influence. Use direct neighbors for local effects. If effects plausibly traverse intermediaries, summarize separately by distance or path type. For relationships traced to a boundary, define the stopping and revisit rules. If resources force an early stop, record the depth covered and any known extent of truncation. A valid path establishes a connection. An unfinished search generally cannot rule out additional paths.

**Identify high-degree intermediaries before expanding paths.** For each relation type and direction, examine upper quantiles and maxima of distinct neighbor counts and the number of matches contributed by the most connected nodes. An intermediary with $d$ members gives $d-1$ matches for one member and $d(d-1)$ ordered pairs of distinct members for the full group. A few hubs can concentrate work in particular partitions, exhaust memory or cause timeouts (Gonzalez et al., 2012).

- **Placeholders and erroneous merges.** A default account or unknown address that does not denote one entity cannot establish a link. Preserve the original missing state.
- **Common intermediaries.** If a shared gateway or public address supplies little evidence of similarity, restrict the relation types it can support or exclude it from peer retrieval. For weak evidence, weight by the degree $d(w)$ of intermediary $w$ in the relevant relation. The resource allocation index weights common neighbors by $1/d(w)$ (Zhou et al., 2009). The slower decay $1/\sqrt{d(w)}$ is an alternative when warranted by the meaning of sharing.
- **Genuine large entities or common dependencies.** Retain a hub if its connectivity reflects operational scale or concentrated risk. Preaggregate by intermediary when additive statistics suffice. For details, partition large groups and retain identities for deduplication across partitions during merging.

Downweighting changes statistical contributions but saves no work already spent on expansion. If a cap is necessary, limit candidates before expansion and document the criterion. Retain a truncation indicator and the original size when known. A subset selected for relevance cannot directly represent all neighbors.

### 2.3 Restrict similarity searches to comparable neighbors

If no roster defines the reference, establish eligibility before comparing similarity. Treat requirements such as a common measurement definition, entity type or applicable stage as nonnegotiable when other similarities cannot compensate. Measure the remaining differences by distance. Apply the cutoff to both the candidate collection and comparison attributes. Fit standardization, embeddings or learned distances on eligible training data and fix them for the corresponding new requests. For historical replay use parameter versions available to that prediction.

Neighbor count, comparability and computation often cannot all remain fixed. Prioritize the constraint most consequential to interpretation.

| Primary constraint | Selection rule | If the constraint limits coverage |
|---|---|---|
| Differences must stay within tolerance. | Set a maximum distance or minimum similarity. | Permit variable counts. Retain an empty set or use a predefined fallback population. |
| Local sample sizes should be fairly stable. | Select the nearest $K$ distinct eligible units. | Retain the largest selected distance. Allow fewer than $K$ if necessary to preserve comparability. |
| Too many eligible candidates exceed capacity. | Truncate by relevance or sample under an explicit design. | Specify whether the target describes the most relevant subset or estimates a population quantity. |

For a member reachable by multiple paths, define distance as the shortest feasible distance, the distance along a specified path or a summary of repeated contacts. When tied members are interchangeable, keep the tie group and divide the remaining places' weight equally. Under a strict count limit, break ties using a reproducible order independent of the prediction target. Give neighbors equal weight when distance determines only eligibility. Consider distance decay if closer members provide a better reference. Specify how inverse-distance weights handle zero. Zero distance may mean only that the comparison fields agree. It does not establish entity identity.

Selecting neighbors before checking measurement completeness preserves the intended population. Removing members with missing measurements first selects the nearest observable members. If observability depends on the attribute, the latter reference may systematically favor easily observed members. When replacement is permitted, retain original missingness and changes in distance due to substitution. In high dimensions a few entities may recur as neighbors. Examine selection frequency and cumulative weight for excessive concentration (Radovanović et al., 2010).

### 2.4 Specify the scope and timing of self-exclusion

**The reference determines whom to exclude.** For history preceding an activity, exclude the event and its copies by logical event identity. Retain earlier eligible activities of the same entity. For a peer reference, keep the links that locate the group but exclude the target entity on every contribution path. For a total that includes the target, retain its eligible contributions.

To select other members, exclude the target first, consolidate duplicate paths by selection unit, then rank and truncate.

> **Two nearest peers.** In order of distance, the candidates are the target, A, B and C. Taking two and removing the target leaves only A. Removing the target first gives A and B. With $K=2$, B originally ranked $K+1$.

To predict an unobserved link, exclude that link, reverse records of the same fact and all other links unavailable by the cutoff. Apply exclusions before computing degrees, common neighbors, reachability or graph representations. When predicting recurrence, previously visible links of the same type can still provide history. Distinguish leakage of the target link from the predictive value of earlier links (Jing Zhu et al., 2024, Poursafaei et al., 2022).

**The retained statistics determine whether a contribution can be subtracted.** Subtract counts and sums directly if the other members' eligibility, values and relative weights remain unchanged and all excluded contributions can be identified. For means, subtract from numerator and denominator separately. If the original weighted sum and total weight are $S,W$ and the target contributes $S_f,W_f$, the remaining mean is $(S-S_f)/(W-W_f)$ for $W>W_f$. Recompute from the earliest affected step if exclusion changes ranking, between-group weights or the fallback level.

A maximum, minimum, median, quantile or distinct count alone generally cannot recover the result after exclusion. To recover the maximum after removing one entity, compute maxima per entity and retain the top two from **different entities**, with identifiers. The two largest records can come from the same excluded entity. Quantiles require enough detail to recover the remaining order or a distribution summary supporting deletion. Exact distinct counts require knowing whether any other valid contribution still contains each removed identifier.

If the target accounts for nearly the entire total, $S-S_f$ and $W-W_f$ can suffer catastrophic cancellation. Subtraction of nearly equal floating-point values can magnify earlier rounding errors and even yield zero for a positive remaining weight. When the remainder is comparable to accumulated rounding error, sum the remaining members directly or use higher-precision accumulations. Increasing storage precision after rounding cannot recover lost significant digits (Goldberg, 1991).
