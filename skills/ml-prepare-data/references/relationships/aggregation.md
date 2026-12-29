# Choose weights, denominators and summaries

Chapter VII · [§§1–2](members.md) · §§3–5 · [§§6–7](incomplete.md) · [Sources](incomplete.md#references)

## 3. Interpret repeated matches and assign final weights

### 3.1 Resolve repetition by identifying the underlying facts

A member can recur through copies of one record, distinct activities, several paths or the expansion of a join between two sets of detail records. Resolve each cause separately. A row count after a join need not measure either activity frequency or strength of evidence.

| Source of repetition | Unit to retain | How to handle it |
|---|---|---|
| Versions or copies of one fact | The logical fact applicable at the cutoff | Resolve versions and copies first. Equal amounts or measurements do not establish identity. |
| Several eligible activities of one member | Activity or member | Count events for activity volume. For member levels, compute one representative value per member first. |
| Several valid paths to one member | Distinct destination, path or typed relation | Consolidate destinations for member retrieval. Retain each path if it represents a separate contribution. For paths describing one exposure, merge overlap first. |
| Two sets of details sharing only a parent | The facts in each set | Aggregate each to the common output unit before combining. For joint attributes, first obtain evidence of the actual correspondence. |

Aggregate early only when subsequent operations can recover the information they need. Retain identifiers and positions through self-exclusion, deduplication across groups, time alignment and joint conditions. A shared parent identifier cannot establish a direct link between every pair of detail records. If attribution is uncertain, retain an unresolved state or allocate under explicit assumptions.

### 3.2 Distinguish reuse of evidence from allocation of a total

One fact can support several predictions. If each request describes its own related facts, each reference can use the full contribution. Dividing by the number of matching requests would make an input depend on the other requests in its batch.

Conservation applies when recipients share a fixed total. Let $A_j$ be the eligible recipients of source fact $j$, and $a_{jg}$ the nonnegative share assigned to recipient $g$. For complete allocation, every fact with eligible recipients must satisfy

$$
\sum_{g\in A_j}a_{jg}=1.
$$

Use known ownership when available. Reliable exposure or usage can support proportional allocation. Equal shares are defensible for interchangeable recipients with no distinguishing evidence. Report amounts without recipients separately as unassigned. If the roster or denominator is incomplete, later reports can change even the shares already listed. Treat these as provisional. Conservation prevents joins from inflating totals but cannot establish attribution (Huang et al., 2023).

### 3.3 Align weights with the target population

For a mean with nonnegative weights and positive total weight, normalized weights describe the units' shares of the target population. **The level at which units receive equal weight determines how size enters the result.** Equal weighting of individuals and equal weighting of groups define different targets even with identical measurement procedures (Kahan et al., 2026).

Let $P$ be the eligible matches. Match $p$ points to member $i(p)$ and has weight $w_p$. If member $i$ has the same attribute $x_i$ along every path, then

$$
\mu=\sum_i q_i x_i,\qquad
q_i=\frac{\sum_{p:\,i(p)=i}w_p}{\sum_{p\in P}w_p}.
$$

Determine each member's intended final share before distributing it across matches.

- **Equal weights per member.** Consolidate records by member or distribute the member's weight across paths. Adding a path used only to locate an existing member should leave its total share unchanged.
- **Equal weights per match.** Each eligible match contributes once. A member's final weight is proportional to its match count. Use this when the unit is a contact, collaboration or relationship.
- **Equal weights per group.** Give each of $G$ nonempty groups weight $1/G$. If members have equal weight within each group, member $i$ receives $\sum_{g:\,i\in g}1/(G n_g)$, where $n_g$ counts distinct eligible members in group $g$. Overlap gives members shares from multiple groups.
- **Weights by exposure or target composition.** Use valid exposure or specified population shares for levels per unit of time, per opportunity or under a given composition. Similarity measures comparability. It cannot directly stand in for exposure. If weights with different purposes are multiplied, specify which population their product represents.

If a member's values vary across paths, retain the correspondence between each value and its path. For equal member weights, first choose within-member path weights and compute one representative value, then assign weights across members. Keeping an arbitrary record per member makes the result depend on storage order.

**Three means for the same roster.** After self-exclusion, one group contains B and C and another contains only B. B has value 10 and C has value 40.

| Equally weighted units | Final share of B | Calculation | Mean |
|---|---:|---|---:|
| Distinct members | $1/2$ | $(10+40)/2$ | 25 |
| Group–member pairs | $2/3$ | $(10+40+10)/3$ | 20 |
| Groups, then members within groups | $3/4$ | $[(10+40)/2+10]/2$ | 17.5 |

### 3.4 Separate weight concentration from correlated observations

When a few members carry most of the weight, head count alone conveys little about precision. For fixed normalized weights $q_i$ and uncorrelated measurement errors of equal variance, the effective sample size is $1/\sum_i q_i^2$. Combine weights for repeated uses of a single measurement across paths before calculating this quantity.

Shared instruments, environmental shocks or upstream processes can correlate errors. With error covariance matrix $\Sigma$, the measurement error variance of the weighted mean is $q^{\mathsf{T}}\Sigma q$. When correlations are unknown, report the largest member share, number of distinct sources and concentration of weights after grouping by common source. Path counts cannot establish the amount of independent information. Coverage alone cannot establish precision.

## 4. Choose the denominator and order of aggregation

### 4.1 Define the denominator by opportunities for occurrence

Identify the units that could enter the numerator. The denominator usually comes from the full eligible population. Filtering to records of activities first drops eligible inactive units and turns a population proportion into a proportion conditional on activity.

| Statistic | Numerator and denominator | Limits on interpretation |
|---|---|---|
| Proportion with an event | Distinct units with at least one event divided by all eligible units | Count recurrences once per unit. Incomplete follow-up or unresolved outcomes cannot establish nonoccurrence. |
| Mean count per unit | Eligible events divided by eligible units | Include confirmed zeros. State any restriction to active units. |
| Event rate | Events divided by accumulated valid exposure in the same population at risk | Recurrent events are allowed. The rate can exceed one and is undefined at zero exposure. |
| Weighted mean | Weighted sum of eligible values divided by their total weight | Using only weights of observed units gives their mean. Dividing the observed sum by all weights implicitly assigns zero to missing values. |
| Concentration or share | Contribution of a subset relative to an additive total in the same population | The total must be positive. Offsetting signed contributions or overlapping categories can invalidate a compositional interpretation. |

Align attribution, period and observation conditions for numerator and denominator. If positive outcomes are reported early while negative outcomes require full follow-up, restricting a historical proportion to confirmed outcomes changes its composition. For the final proportion, use cohorts with comparable complete follow-up and reporting, or retain pending counts and bound the population proportion. For a shorter horizon, recompute every cohort at that horizon.

Distinguish direct aggregation of historical outcomes available by each cutoff from fitting a mapping with labels. The latter additionally requires isolating the fitting examples. For label encodings, shrinkage estimates or upstream predictions, fit without the held-out rows and related examples that must be isolated. Then generate the inputs for those rows. For prospective use, respect chronology during fitting. Random folds that exclude the current row alone cannot ensure this. See [Chapter IX, §3](../fitting/exclusions.md#3-generate-out-of-sample-features-within-the-eligible-training-data).

### 4.2 Let the target weights determine whether to pool before dividing

Let $a_g,b_g$ be the numerator and denominator in group $g$, with $b_g>0$ in each participating group. For the proportion over pooled opportunities use

$$
\frac{\sum_g a_g}{\sum_g b_g}
=\sum_g \frac{b_g}{\sum_h b_h}\frac{a_g}{b_g}.
$$

Pooling weights groups by denominator. For the average proportion of a typical group, compute proportions first and weight groups equally. For group proportions $1/2$ and $9/90$, equal group weights give 30%. Pooling opportunities gives $10/92$, about 10.87%. For comparisons at a common composition, use the same explicit target shares to weight stratum-specific proportions. Changing weights can reverse a comparison. Separate differences due to actual composition from within-stratum differences under a common composition.

A group with zero opportunities has no observed proportion. Verify that its numerator is also zero before pooling opportunities. If the target gives this group positive weight, dropping it and redistributing its weight changes the population. Restrict the comparison to common support, disclose the uncovered share or estimate the missing group level separately. With overlapping groups the formula describes contributions as summed. Equal weights for distinct members still require identification across groups or prior allocation.

### 4.3 Compute joint quantities before losing correspondence

Before aggregating over members or time, identify which calculations still require common identities, positions or times. Use [Chapter V, §7.3](../interactions/order.md#73-reorder-operations-only-when-membership-weights-and-algebra-permit-it) to check when separate summaries preserve a paired comparison.

**Joint conditions precede marginal summaries.** For several conditions on one member, event or period, align observations at that level before computing a joint indicator, product or difference. Marginal distributions generally cannot recover which attributes belong to the same member. Measure coverage separately in units of pairs if only some pairs are observable (Frank et al., 2007).

**Align simultaneous quantities before taking extremes.** For a simultaneous system peak, sum across members at common times and then maximize over time. The sum of individual peaks represents this quantity only if those peaks can coincide. Specify whether thresholds, quantiles, ranking and truncation apply to members, local groups or the final population.

**Retain mergeable information at each level.** A pooled mean requires local weighted sums and sums of weights. A distinct count requires member sets or mergeable set summaries of the required accuracy. Local quantiles generally cannot recover the pooled quantile. Totals require complete scope, contributions without duplication or with appropriate allocation, and additivity along the aggregation dimension (Gray et al., 1997, Lenz & Shoshani, 1997).

Preaggregation can substantially reduce intermediate matches across tables. Compute quantities confined to one relationship branch at the common unit before combining branches. For intersections, correspondence or co-occurrence across branches, retain the required identifiers and joint details. Database algorithms that avoid materializing all intermediate matches likewise depend on the query structure and operations (Lanzinger et al., 2025).

## 5. Preserve distinctions that aggregation would erase

### 5.1 Choose summaries by the information required

Identify changes that may leave features unchanged and those that should still affect prediction. If exchanging member identities, repeating a type of member, re-pairing attributes or changing connectivity affects the target, compute the relevant features before aggregation or retain the relations.

**Size and composition.** Repeating all members by the same factor leaves ordinary means and proportions unchanged. Repeating an existing value leaves the maximum unchanged. Where scale matters, retain distinct member counts, activity counts or effective exposure alongside levels and proportions. A few extremes and a widespread elevation can produce equal means. Consider quantiles, dispersion, tail shares or the fraction above a threshold according to which distributional properties matter (Xu et al., 2019).

**Member counts and opportunities for extremes.** Larger neighborhoods offer more opportunities for an extreme or at least one match. When any anomaly matters, size contributes to overall risk. To compare individual propensities, use proportions or rates with comparable exposure and retain the denominator. When the number of relationships is predictive, extremes, presence indicators and frequent categories alone can make a size effect appear to be a member attribute effect (Jensen et al., 2003).

**Concentration and shared dependencies.** For nonnegative additive contributions with source shares $s_i$ summing to one, the largest share measures maximum direct exposure to one source. The sum $\sum_i s_i^2$ measures overall concentration. When sources and shares coincide with the measurement units and weights in [§3.4](#34-separate-weight-concentration-from-correlated-observations), its reciprocal gives the effective sample size under that section's assumptions. With correlated sources the reciprocal still describes dispersion, but cannot be interpreted directly as a count of independent observations.

If several direct sources share an upstream dependency, apparent diversification overstates substitution capacity. Regroup contributions by the units that can fail together. When one contribution depends on several essential steps, take the union of affected contributions under a joint outage to avoid double counting. Exposure equals loss directly only under complete interruption with no diversion, buffer or substitute. Otherwise estimate how much can be maintained or recovered.

### 5.2 Preserve overlap, direction and reachability where they matter

For entities $u,v$, define neighbor sets $N(u),N(v)$ under the same relationship rules. Their intersection size measures shared scale. Divide by the union size to measure neighborhood similarity. To quantify one entity's dependence on shared sources, divide the number of common sources by that entity's source count, or its exposure to shared sources by its total exposure. Compute both directions for asymmetric roles. An empty source set and a nonempty set with zero total exposure can leave different ratios undefined. Record the causes separately. Report zero share only for a positive denominator and no shared contribution (Liben-Nowell & Kleinberg, 2007).

Direct neighbors' attributes do not describe links among them. For local collaboration, count links between neighbors and their proportion among possible links. A simple undirected graph with $d$ distinct neighbors permits $d(d-1)/2$ neighbor pairs. For $d<2$ there is no pair to compare. When common membership automatically generates adjacency, the construction rule largely determines within-group density. Collaboration beyond membership requires independent evidence of contact (Watts & Strogatz, 1998, Henderson et al., 2011).

Distinguish three quantities for multistep relations.

- **Distinct destinations** measure reach. Count an endpoint only once across paths.
- **Eligible paths** count ways of connecting under specified rules. Define direction, length, chronology, permitted repetition of nodes or edges and how to count parallel relations. Several paths need not be independent.
- **Neighbors at an exact shortest-path distance** measure additional coverage at that distance. After traversing the specified number of steps, remove the target and entities reachable in fewer steps. Longer valid paths may still matter when assessing multiple transmission channels.

Averaging neighborhood means recursively reweights contributions according to intermediate degrees. Backtracking can reintroduce the target. For equal destination weights, identify common endpoints across all eligible paths first. Preserve direction and distance separately when pooling would obscure complementary, opposing or unequal effects (Jiong Zhu et al., 2020).

### 5.3 Decide how long to retain relational detail

Aggregate after the required pairing, attribution and deduplication when a few interpretable quantities capture the predictive evidence. Retain relevant edges, shared identities and timing when summaries fail to express joint member attributes, common bottlenecks or ordered dependencies. For fixed-length model inputs, compute structural quantities while these details remain available. For models consuming relations directly, retain edge direction, type, time, member attributes and missingness.

RelBench and its extension RelBench v2 benchmark learning over relational databases. The former changed both input representation and learning method when comparing manually constructed features across tables with relational models. Some comparisons for new entity tasks in the latter used raw fields from a single entity table. Neither comparison isolates the contribution of an aggregation operator or model architecture (Robinson et al., 2024, Gu et al., 2026).

To assess a group of relational features, hold requests, cutoffs, other inputs and model specification fixed. Compare size and coverage alone, then add member attribute summaries, then structural features. Retain features with incremental predictive value available under equivalent serving conditions. If the model also changes, the comparison supports a conclusion only about the complete designs.

### 5.4 Account for shared neighborhoods according to the generalization target

**Shared neighbors can correlate prediction errors. Overlap alone does not establish leakage.** Leakage occurs when features use the outcome to be predicted, labels the evaluation must isolate, or relations and fitted results unavailable by the relevant cutoff. Even without leakage, random row splits can overstate generalization to new groups by testing prediction within familiar groups (Neville et al., 2012, Roberts et al., 2017).

- **Future requests in a known network.** Hold out later periods and reconstruct references under the applicable availability rules. Training and evaluation may share history genuinely accessible at deployment. If updates during evaluation are permitted, use new outcomes only after they become available to subsequent requests.
- **Previously unseen groups.** Hold out entire groups defined by the main dependency. Add chronological restrictions for future deployment. Multiple memberships can cross boundaries. Combine groups according to the links that require isolation, or restrict information used in fitting and aggregation.

Keep the evaluation group identifier, rationale and relationship snapshot version with each result key. A batch, primary membership or connected component under restricted relations can define the group. If a public intermediary connects many entities, check whether that relationship really requires isolation. A group key cannot guarantee independence and should not automatically enter the model.
