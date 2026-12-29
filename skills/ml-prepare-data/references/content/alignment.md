# Match, pool and combine local information

Chapter VIII · [§§1–2](units.md) · [§§3–4](extraction.md) · §§5–6 · [§7](delivery.md) · [Sources](delivery.md#references)

## 5. Decide whether and how to align local units

### 5.1 Establish the purpose of a correspondence

**No local alignment needed.** When prediction needs only overall attributes of each source, extract them independently. Use the request key for features shared by the whole request. Match features specific to a candidate, target period, or other required output by result key. A shared request key cannot establish which region a sentence describes or whether two anomalies occurred simultaneously. Those questions require a calculation that represents local relationships.

**Known correspondence.** Use shared identifiers, calibrated coordinates, or synchronized times to map the two sides to comparable units, directions, and resolutions. Check the level at which the correspondence holds. A paragraph-level time interval narrows the candidate frames without locating the utterance of each word. If one side is coarser, aggregate the finer side over the actual extent covered by the coarser unit and retain the uncovered portion. Copying a coarse value to several fine positions adds no independent observations.

**Correspondence to be inferred.** When known relationships constrain only the region of interest, first narrow the candidates, then infer local correspondences from content. If pairing lacks reliable evidence, retain attributes of the two sides, the distribution of candidate similarities, or the range of feasible offsets. If the model can operate directly on two collections of local representations, retain both sequences for joint computation. Research on unaligned multimodal sequences shows how models can compute interactions across positions without a hard pairing specified in advance (Tsai et al., 2019).

### 5.2 Restrict admissible correspondences before measuring similarity

Define the unit on each side and whether the sides play different roles, such as query and candidate or target and reference. Exclude impossible combinations by type, region, direction, time, known order, and physical reach. If a violation rules out a shared object or process, remove the pair from consideration. A mere reduction in similarity can still let it win against worse candidates.

Base tolerances on coordinate precision, measurement errors, and permitted real changes. Suppose absolute localization errors in a common coordinate system are bounded by $e_A,e_B$, and true positions can differ by at most $\delta$. Exclude a pair whose observed separation exceeds $\delta+e_A+e_B$. Falling within the bound establishes only that this criterion has not ruled out the pair. Standard deviations and empirical quantiles do not provide guaranteed upper bounds on error.

When searching a source item for repeated patterns, exclude a match to the query itself. If the task asks for a distinct occurrence, also exclude near duplicates caused solely by shared source content. Define the exclusion range using separation between starts, fraction of overlap, event boundaries, or shared source identifiers. Retain relevant overlaps when studying continuity between adjacent positions (Yeh et al., 2018).

For eligible pairs, choose local costs according to the differences that matter. Absolute error retains the original units. Shape distances after standardization reduce the effects of level and scale. Angular similarity ignores the lengths of nonzero vectors. Before summing across channels, set units, reliability criteria, and relative weights. If only channels with data on both sides contribute, require a minimum amount of common information and record the channels actually compared. Rejecting a match may be appropriate when too few dimensions overlap, even at a small distance.

### 5.3 Choose constraints that reflect the intended relationship

| Relationship of interest | Possible constraints | What the score can establish |
|---|---|---|
| Can each query component find support? | Choose the best eligible candidate independently for each query component. Several components may select one candidate | Strength of support for each query component. Exchanging the sides generally changes the result, and the same evidence can serve repeatedly (Khattab & Zaharia, 2020) |
| Each unit on either side can be used at most once | Solve a one-to-one assignment over all eligible candidates, allowing units with no counterpart to remain unmatched | Mutually compatible pairs. Independent nearest choices may compete for a candidate, and assigning it to the first arrival changes subsequent choices (Sarlin et al., 2020) |
| One process progresses at different rates on the two sides | Constrain path monotonicity, allowed steps, local stretching, endpoints, and maximum displacement | A unit may correspond to several consecutive units on the other side. Retain original durations and the stretching required for alignment (Sakoe & Chiba, 1978) |
| Only a local segment or shared portion must match | Relax the relevant start or end constraints. For unrelated interior segments, define separate rules and costs for skipping them | Report matched spans, internal gaps, and the remainder on each side. Free endpoints alone cannot skip interior anomalies (Dvornik et al., 2021) |
| A contribution can be divided among positions | Specify allocatable amounts, receiving capacities, and permitted unallocated amounts on each side | Interpret as allocated amounts or shares. Retain the remainder under partial allocation. Continuous weights alone cannot establish a unique correspondence (Chapel et al., 2020) |

Dynamic time warping compares two sequences along a constrained path. A horizontal or vertical step reuses a position on one side. Limiting maximum displacement controls overall misalignment. Limiting consecutive repeated steps controls local stretching. These constraints serve distinct purposes. If each event may appear at most once, choose sequence matching that allows insertion and deletion without reusing events.

If global translation, rotation, or time shift is permitted, decide whether all local matches must obey **one common transformation**. Choosing an optimal offset independently at each location may produce incompatible correspondences. If the global transformation has operational meaning, retain its estimate, the region supporting it, and local residuals after transformation.

### 5.4 Set costs for unmatched units and gaps, and choose the score denominator

Consider one-to-one matching with unmatched units allowed on both sides. Let $A,B$ be the sets of valid units and let $P$ be a set of pairs meeting eligibility and capacity constraints. Let $A_P,B_P$ be the units actually matched on the two sides. Write $c_{ij}$ for a local difference and $u_i,v_j$ for the respective costs of leaving units unmatched. One interpretable objective is to minimize

$$
J(P)=\sum_{(i,j)\in P}c_{ij}
+\sum_{i\in A\setminus A_P}u_i
+\sum_{j\in B\setminus B_P}v_j.
$$

**Interpret the local threshold through the cost of leaving both units unmatched.** With all other pairs fixed, suppose $i,j$ can both remain unmatched or form a feasible pair. Matching them changes the cost by

$$
\Delta J=c_{ij}-(u_i+v_j).
$$

Pairing is preferable to leaving both unmatched when $c_{ij}<u_i+v_j$. Equality gives a tie. Derive the sum of the two costs from the local difference the task can tolerate, then apportion it according to the consequences of a missed match on either side. Put any hard upper bound on a pair's difference directly into the eligibility rule, especially when it cannot be written as $u_i+v_j$.

A pair below this threshold may still lose to a better candidate for the same endpoint. With mandatory matches or minimum coverage, removing a pair may make the assignment infeasible. The local threshold alone cannot then determine whether to keep it.

When only the query side needs support, unused candidates may incur zero cost. If both sides need to be accounted for, specify missed-match costs for each. With unrestricted nonmatching and nonnegative pair costs, minimizing only the sum of costs for matched units makes the empty matching an optimum. Express the actual objective through costs for unmatched units, required matches, or a minimum coverage constraint. If the constraints are incompatible, report infeasibility. Retain the original eligibility restrictions.

For contiguous gaps, a single missing stretch may differ in consequence from the same number of scattered omissions. In that case, distinguish the cost of opening a gap from the cost of extending it. Record regions made incomparable by missing data separately from well-observed regions where no match was found. Otherwise data quality can be mistaken for a content difference.

**Decide whether to optimize total cost or cost per unit before matching.** Total cost measures cumulative discrepancy. Unit cost measures average discrepancy per specified unit. The two objectives have the same optima when all feasible solutions share a positive denominator. With path-dependent lengths or pair counts, dividing the minimum total cost by its denominator afterward need not minimize the average (Marzal & Vidal, 1993). Mean cost per pair is undefined for an empty matching. If difficult positions may be dropped, constrain or report coverage as well, since a handful of excellent matches could dominate the decision.

Suppose only two paths are feasible and all pairs carry equal weight.

| Path | Pair costs | Total cost | Mean cost |
|---|---|---:|---:|
| A | 2, 2, 2 | 6 | $6/3=2$ |
| B | 2, 1, 2, 2 | 7 | $7/4=1.75$ |

The total favors A and the mean per pair favors B. Since the denominator varies by path, choose the objective before choosing the path.

**Identify which units receive extra weight when scoring a path.** Counting each pair visited lets a repeatedly matched unit contribute repeatedly. For equal weight per matched query unit, combine the responses corresponding to one query unit into one value by the designated rule, then average across query units. For equal weight per unit of time, weight by original valid duration. If the score must cover all query units, specify how unmatched units enter both score and denominator. An average over matched units alone describes only that subset.

### 5.5 Handle ties, search opportunities, and unmatched portions

**Assess local and global ambiguity separately.** For independent selections, compare distances to the best and second-best candidates or the gap between scores. The alternatives should represent distinct explanations. With only one candidate or a second-nearest distance of zero, a distance ratio cannot establish reliability. Under ordering or uniqueness constraints, compare two complete feasible solutions or solve again after forbidding a selected pair. The local runner-up may be incompatible with the rest of the assignment (Lowe, 2004, and Murty, 1968).

If tied optima give identical target features, select by a stable order and retain the source chosen. If ties change locations, coverage, or downstream differences, resolve them first using a secondary criterion justified by the application. With insufficient evidence, mark uncertainty or report the range of the feature across feasible optima. Stable ordering ensures reproducibility alone. A cost gap requires calibration before it can be interpreted as a probability of correctness.

For a fixed query, adding candidates cannot reduce the maximum similarity if the original candidates and their scores are retained. Normalizing again across the entire candidate set can change existing pair scores, so the conclusion need no longer hold. When comparing best scores across source items, consider candidate count, effective search region, and degrees of freedom in the transformations. If a preliminary cutoff saves computation, distinguish finding no match in the searched portion from establishing the absence of any eligible match throughout the allowed range.

For each side report the valid extent, matching coverage, quality of the matched portion, and size of the unmatched portion. For discrete matching, divide the number of distinct matched units on each side by the number of eligible units on that side. Reusing a unit leaves its side's coverage unchanged. For divisible contributions, divide the amount actually allocated by the total allocatable amount on that side. A tiny allocation to a unit gives no grounds for counting it as fully covered. Coverage is undefined for a side with a zero denominator.

When both sides have valid units and all matches are rejected, coverage is zero and the mean discrepancy among matches is undefined. A total score including rejection costs can still be computed. If a side has no comparable units at all, report its state first. Lack of comparable data cannot establish that the contents are completely different.

## 6. Choose the order of comparison, pooling, and combination

### 6.1 Compare corresponding positions before deciding how to summarize them

If the task requires only the mean signed difference, subtract the two means computed over the same valid pairs with identical weights ([Chapter V, §7.3](../interactions/order.md#73-reorder-operations-only-when-membership-weights-and-algebra-permit-it)). Local discrepancies in opposite directions can cancel. To measure their typical magnitude, take the absolute difference at each matched position before pooling. For nonnegative weights $q_i$ with $\sum_i q_i=1$,

$$
\left|\sum_i q_i(x_i-y_i)\right|\leq \sum_i q_i|x_i-y_i|.
$$

Suppose the two sides have values $(1,0)$ and $(0,1)$ at two corresponding positions. Both equally weighted means are $0.5$, so their difference is zero. The mean of the absolute differences at each position is 1. The first quantity captures the net difference. The second captures the mismatch.

For the proportion of joint threshold exceedances, simultaneous peaks, or local similarity, also compute the required paired quantity first. Means calculated over available positions separately on each side may use different sets of positions. Their difference then need not equal the mean signed difference at shared positions. Local differences describe only the portion that can be paired. Where necessary, separately retain the extent of additions, disappearances, occlusions, and failures to localize.

### 6.2 Pool according to the unit that should contribute

Let $w_i\geq 0$ be the intended weight of local vector $h_i$. Exclude ineligible positions from the calculation. Over the valid set $I$, compute

$$
z=\frac{\sum_{i\in I}w_i h_i}{\sum_{i\in I}w_i}.
$$

If no position is valid or the weights sum to zero, mark the representation unavailable. A fabricated average vector could appear valid. Equal weight per token, original word, passage, or source item gives different representations. When one word splits into several tokens and each original word should have equal weight, combine its tokens into one word representation first or divide the word's weight among its tokens. To reuse a sentence encoder trained with specific pooling, retain its definition and treat equal weighting per original word as a separate feature.

To combine chunk means, keep each mean before normalization to unit length and the sum of valid weights in the chunk. If only normalized directions survive and the original norms are lost, the overall mean generally cannot be recovered. For disjoint contributions across chunks, weighting chunk means by these sums recovers the weighted mean of all local outputs. For overlaps, resolve the assignment or weights of duplicate positions first. If the outputs are independently encoded whole-chunk vectors, weighting by length provides no assurance of recovering an encoding of the complete document.

Coordinatewise maxima preserve strong responses attained in each dimension. Different dimensions can attain their maxima at different positions, so the resulting vector may describe no actual local unit. To find the segment that best matches a query as a whole, compute the full match score for each local vector first, then retain the best position and its vector. Exclude invalid positions from consideration. A placeholder zero can exceed every negative response.

### 6.3 Distinguish information lost in pooling from information retained by the encoder

Permuting a fixed collection of local vectors leaves its equally weighted mean unchanged. Changing word order before encoding can change the local vectors themselves through context. Permutation invariance of the mean alone cannot establish that the representation ignores word order entirely. Nor can one assume the vectors encode every local relationship of interest. Hara et al. (2026) examined cases where token-vector distributions had markedly different second-order structure but very similar means. Under their metric, text encoders fine-tuned by contrastive learning generally exhibited this behavior less often than their pretrained backbones. Explicit measures of order, direction, or co-location are easier to interpret when the task requires them.

The order of normalization matters as well. Normalizing each nonzero vector to unit length before taking an equally weighted mean lets each position contribute by direction alone. Taking the equally weighted mean of the original vectors before normalizing gives longer vectors greater influence on the combined direction.

For vectors $(1,0)$ and $(0,10)$, normalizing first and averaging gives $(0.5,0.5)$, in the direction of $(1,1)$. Averaging first gives $(0.5,5)$. Normalizing that mean yields $(1,10)/\sqrt{101}$, closer in direction to the second vector.

**The norm of the mean describes geometric concentration.** Normalize each nonzero local vector to unit length and average with nonnegative weights summing to one. The norm of the mean lies between 0 and 1. If the mean is subsequently normalized to unit length, retain its previous norm separately. A zero vector has no direction. When the resultant vector is near zero, its direction is sensitive to small perturbations.

Some pretrained representations are anisotropic, meaning their directions are unevenly distributed. Even vectors for different content may concentrate in a narrow cone. A large mean norm then need not indicate semantic agreement (Ethayarajh, 2019, and Liang et al., 2022). Compare norms among reference items with similar lengths, numbers of valid units, and weight distributions, using the same model, layer, and processing. To reduce the influence of a common offset, consider estimating a center on the eligible training data, subtracting it, and renormalizing the remaining nonzero vectors. Check whether the feature now distinguishes cases more effectively. Centering changes the geometry. Reassess the original similarity thresholds before reuse.

### 6.4 Restrict coordinatewise operations to comparable spaces

Create separate feature groups for different sources and concatenate them in a fixed order if appropriate. Subtract or multiply corresponding coordinates, or compute angles directly, only when coordinates have the same meaning or both sides use mappings trained for the comparison. Equal dimensionality alone cannot establish comparability. After an encoder change, verify compatibility before comparing new vectors with an existing vector collection.

Image–text similarity in Contrastive Language–Image Pretraining (CLIP) relies on paired image and text encoders with their projections and normalization (Radford et al., 2021). Comparability of whole images and passages does not provide word-to-patch correspondences automatically. For localization, use representations supported at the required granularity or establish local correspondences separately.
