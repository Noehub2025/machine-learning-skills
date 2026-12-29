# Choose category codes and preserve distinct states

Chapter IV · [§§1–3](matrix.md) · [§§4–5](scales.md) · [§6](bins.md) · §7 · [§8](sharing.md) · [Sources](sharing.md#references)

## 7. Check the order, distances, and mergers induced by category encodings

### 7.1 Decide which operations on codes are meaningful

Determine where a category identifier is unique, whether it can be compared directly across sources and versions, and whether its use as a predictor is permitted. Then ask what is known about two values beyond their equality or inequality. An integer representation in a dictionary does not justify arbitrary arithmetic on codes.

| Available evidence | Relationship that can be used directly | Additional assumptions and checks |
|---|---|---|
| Identity alone | Equality and membership in a specified set | Numerical differences and code order lack justification. Adjacent codes need not represent similar categories |
| Known order of levels | Higher or lower rank and attainment of a specified level | A single linear term on consecutive integer ranks also assumes the same score increment per level |
| Known scale or quantity | Increments in common units | Check the origin before comparing ratios and the observation opportunities behind counts |
| Hierarchy or attributes | A shared parent category or attribute | Whether members can share a predictive effect depends on the relationship of that attribute to the task |

**Recode categories to detect unintended relationships.** Swap codes for nominal categories without changing their identities in the application. If the full indicator columns simply permute, Euclidean distances between categories remain unchanged. If codes enter as numbers, code differences, nearest neighbors, and the sets selectable by a single threshold split can all change. An equivalent permutation of an existing model requires corresponding changes to the dictionary, weights, and relevant split conditions. Retraining introduces randomness and tie-breaking effects. Two prediction scores alone give insufficient evidence about the properties of an encoding.

**Decide order, spacing, and direction of effect separately for ordinal categories.** For $J$ ordered levels, use $J-1$ cumulative indicators of whether each successive level has been reached. A linear score can take the form

$$
f(r)=b+\sum_{j=2}^{J}\delta_j\mathbf{1}\{r\ge j\}.
$$

Here $\delta_j$ is the score increment from level $j-1$ to level $j$. The increments may differ. A nondecreasing contribution requires $\delta_j\ge0$ for every $j$. Ordering the levels does not force the estimated increments to have the same sign. Recheck the overall direction if the target changes or the model also includes interactions between rank and operating conditions (Bürkner & Charpentier, 2020).

### 7.2 Check reference categories, distances, and member weights in indicator encodings

**Single-selection fields.** Suppose every row has exactly one valid category. Full one-hot encoding puts 1 in the corresponding position and 0 elsewhere. Omitting the reference position represents the reference category by all zeros. Examine scoring, penalties, and distances separately before deciding whether to omit it.

| Operation | Full one-hot encoding | One reference category omitted |
|---|---|---|
| Unconstrained linear score with a free intercept | Any set of category levels can be represented. Coefficients are nonunique because the indicators sum to the intercept column | Any set of levels is still possible. The intercept includes the reference contribution, and other coefficients express differences from it |
| Unpenalized intercept and an equal squared penalty on each category coefficient | Among equivalent scores, the minimum-penalty representation has category coefficients summing to zero in this group | Deviations from the selected reference incur penalties. Changing the reference can change the fit |
| Squared Euclidean distance without further scaling | 2 between any two distinct categories | 1 between the reference and any other category, still 2 between distinct nonreference categories |

For a model with only one single-selection field and an intercept, fix the scores $a_1,\ldots,a_J$ for the $J$ categories. Omitting category $r$ gives a sum of squared coefficients of $\sum_j(a_j-a_r)^2$. With all indicators present, the intercept that minimizes this sum among equivalent representations is the arithmetic mean $\bar a$ of the category scores. The minimum is $\sum_j(a_j-\bar a)^2$. Each category has equal weight because the penalty weights each category coefficient equally. For scores 10, 12, and 15, using the first or second category as reference gives sums of 29 and 13, respectively. The minimum with full encoding is $38/3$.

Before dropping a reference column, decide whether the task calls for uniquely interpretable coefficients, symmetric penalties, or equal distances between categories. To make each category mismatch contribute 1 to squared distance, multiply the entire one-hot block by $1/\sqrt{2}$. Recalculate under [§4.3](scales.md#43-check-how-scaling-affects-regularization-and-optimization) if individual columns are then scaled by their prevalence.

**Check zero vectors.** With the reference column omitted, the reference category has a zero block. Normalizing that block alone, or the entire row when all other blocks are also zero, encounters a zero Euclidean norm. Cosine similarity is undefined. The ordinary dot product remains defined, but that block contributes zero against every object. To compare the direction of the reference category, consider keeping all indicators. Test the reference, unseen, and missing states separately under §§[4.4](scales.md#44-choose-the-center-denominator-and-axis-of-computation) and [7.3](#73-distinguish-reference-rare-missing-and-unseen-categories).

**Multiple-selection fields.** Establish whether repeated members reflect retransmissions, genuine recurring events, or repeated listings within a set. If only presence matters, remove duplicates and use indicators that can be active simultaneously. Keep counts when multiplicity matters and positions when order matters.

For a multi-hot vector $u$ after deduplication, let $k>0$ positions equal 1 and let $w_j$ be the coefficient for member $j$. Three common representations give the following contributions.

| Representation | Group contribution to a linear score | Euclidean norm |
|---|---|---|
| $u$ | Sum of the member coefficients | $\sqrt{k}$ |
| $u/k$ | Arithmetic mean of the member coefficients | $1/\sqrt{k}$ |
| $u/\sqrt{k}$ | Sum of the member coefficients divided by $\sqrt{k}$ | 1 |

The squared Euclidean distance between two raw multi-hot vectors equals the number of members present on only one side. To compare relative overlap, reconsider the normalization or similarity measure. When members fall outside the vocabulary, record the original number of members, the number recognized, and the number actually included in aggregation. If only two of four members are recognized, dividing by 2 gives each recognized member twice the weight it would receive with a divisor of 4. When the denominator is zero, first distinguish an empty set, no recognized members, and a missing source record.

### 7.3 Distinguish reference, rare, missing, and unseen categories

Establish the source and state of each item before encoding. A reference category is the comparison chosen for the model. A rare category is a known member with little support in the fitting data. A missing value was expected but unavailable. An unseen value is valid and available but never appeared in the designated reference data. If the final dictionary retains only common categories, distinguishing pooled rare categories from genuinely new ones requires an authorized record of previously seen members. Under [§3.2](matrix.md#32-verify-the-source-of-each-rule-eligible-fitting-data-and-time-of-use), verify who can inspect it and at what stage. If there is no verifiable record of membership, disclose that separate counts are no longer possible. Interpret zero and negative codes according to each field’s specification. Do not assume that one missing-value code applies across sources.

| State to distinguish | Evidence | Handling to verify |
|---|---|---|
| Known reference category | Confirmed category identity and encoding convention | Whether all zeros can also mean something else after omitting its indicator |
| Known rare category | Previously seen identity and support in the designated data | Retain a separate position, pool into a specified group, or use parent attributes |
| Valid unseen category | Permitted by the current specification and absent from the frozen record of training members | Separate unseen position, fallback to attributes, or a verified shared estimate |
| Expected but missing | Applicable to the case, with no reliable category value by the cutoff | Retain the missingness state available at the time. Missingness alone cannot assign a real category |
| Inapplicable or inserted as padding | Eligibility rule or position convention | Supply a separate eligibility indicator or exclude padding from specified operations and denominators |
| Invalid or unresolved | Version conflict, reuse of a reserved code, parsing failure, or inability to verify | Isolate and investigate. A failed dictionary lookup alone cannot establish a new category |

If the reference column is omitted, new categories activate no known column, and no other indicator is supplied, the model sees new and reference categories as identical in this field. Accept that merger only when the shared treatment is intended. If the application needs to distinguish them, retain both states and specify what evidence can support prediction.

**A reserved position provides no evidence for estimation on its own.** If a new-category indicator is always zero during training and its coefficient enters the score only through this column, the data loss is independent of that coefficient. If the coefficient also has its own strictly positive squared penalty and no other constraints, its optimum is zero. The contribution of that column for a new category is then zero. Check actual behavior separately for unpenalized coefficients, lookup vectors that receive no updates, and default tree branches.

Compare at least two fitting conditions. Include missing values and a rare group in one and exclude both from the fitting data in another. Compare the same check records item by item. Verify whether missingness remains identifiable, the group used for new categories exists, and which reference position was omitted after pooling. Dictionaries may legitimately vary across splits. Each must stay paired with the model that uses it.

### 7.4 Check the categorical operations the model actually performs

A model that accepts integers or strings may compare numerical magnitudes or look up identities. Check field declarations, internal conversions, the actual split or lookup path, and model delivery.

| Actual operation | Conditions to preserve | Check most likely to reveal misuse |
|---|---|---|
| Compare integer magnitudes | Order and split types justified by the application | Permute nominal codes and check whether one split can still select the same members |
| Test equality to one category or membership in a subset | Dictionary identity, how candidate sets are generated, and scope of seen members | Choose members with nonconsecutive codes that require a joint decision and verify that the search supports it |
| Generate indicators, frequencies, or target statistics internally | Which fields use each procedure and which data contribute to fitting | Inspect actual representations at different cardinalities and for rare and new categories. Use [§8.3](sharing.md#83-choose-which-category-differences-a-target-statistic-should-preserve) when labels contribute |
| Look up a row by index | One-to-one mapping from dictionary entries to weight rows, with valid reserved positions | Test first and last indices, missing and unseen values, padding, and version permutations. Check for rounding and out-of-range access |
| Export and deploy a trained model | Preserve field types, alias rules, missing-value routing, and dictionary version | Compare parsing, model paths, and final scores on the same inputs one by one |

For trees with categorical splits, distinguish a category absent from the training dictionary, absent from the sample used by a particular tree, and absent at the current node. Even a globally common category may have no evidence at a particular node for routing it to either side. Inspect the default direction, grouping, or other handling actually used, and check affected requests along their paths (Au, 2018).

**For high-cardinality fields, also assess reliability within each node.** Some gradient-boosted trees estimate category contributions from gradient statistics within the current node, order categories by those estimates, and search for a cut that divides them into two groups. Using training outcomes to choose a split is supervised learning. That operation alone does not establish label leakage. If the model also uses target statistics as row-level inputs, check label isolation separately under [§8.3](sharing.md#83-choose-which-category-differences-a-target-statistic-should-preserve).

At deep nodes, list record counts, independent entity counts, and weights by category. Check whether a few records can change the order or selected groups. A leaf meeting its minimum sample count can still contain a category observed only once. Establish whether minimum support applies to individual categories, pooled groups, or entire leaves. Compare grouping stability and held-out loss before and after raising support thresholds or strengthening category smoothing or penalties. If training gains arise mainly from poorly supported categories and repeatedly fail on later requests, restrict these splits or use more stable parent groups.

If the system treats negative codes as missing, converts floating-point values to integers, or standardizes textual variants, identify which identities will merge. Valid, unseen, and missing categories can become indistinguishable before the first model operation. Correct these problems at input conversion.
