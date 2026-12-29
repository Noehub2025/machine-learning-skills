# Share evidence across rare and new categories

Chapter IV · [§§1–3](matrix.md) · [§§4–5](scales.md) · [§6](bins.md) · [§7](categories.md) · §8 · [Sources](#references)

## 8. Decide what high-cardinality and new categories can share

### 8.1 Estimate how much prior experience applies to new requests

Cardinality is the number of distinct categories. To decide whether to estimate effects separately by identity, also determine how often categories recur, how much independent support each has, and what existing information can apply to new entities. Compare the requests the system expects to serve. No single category-count threshold fits every task.

Freeze a dictionary constructed under [§3.2](matrix.md#32-verify-the-source-of-each-rule-eligible-fitting-data-and-time-of-use) and check it on a separate batch of development records that reflects actual prediction conditions. Establish applicability, missingness, and invalidity before computing the following statistics.

| Question | Quantities to report together | Decision informed |
|---|---|---|
| How prevalent are rare categories? | Counts and shares of categories, records, and independent entities in each support range | Whether separate positions are worthwhile and whether repeated records or short observation periods explain limited independent support |
| Whom do known categories cover? | For each field, share of unseen values among valid values obtained. Across all required outputs and all requests, respective shares with at least one unseen value | Scope of service with the original dictionary, affected requests, and fallback load |
| Does experience with a category transfer? | Recurrence, outcome confirmation rates, and conditional errors by period, source, and entity group | Whether identity remains useful later and whether stable attributes are needed |
| What evidence is available on first appearance? | Availability of parent categories, specifications, composition, and text attributes, reporting coverage separately for seen and new categories | Use of hierarchies, attributes, shared estimates, or another method |
| Which resources constrain the design? | Dictionary size, stored entries, training state, access frequency, tail latency, and update cost | Whether to change storage, pool parameters, change lookups, or reduce dependencies first |

State the unit of support. Multiple reports from one entity increase the record count without necessarily adding as many independent comparisons. If prediction concerns previously unseen entities, preserve genuine first appearances in development checks. If the system mainly serves known entities, evaluate them in later periods separately. If it serves both populations, conduct separate acceptance checks and compute overall results using the actual mix of requests.

### 8.2 Use shared attributes to decide which categories can be pooled

**List the distinctions that pooling will remove.** Once two categories have identical representations, a model can distinguish them only through the remaining inputs. Low frequency suggests that separate estimates may be unstable. It provides no evidence by itself that all rare members have the same effect. Select a basis for pooling according to the information to be shared.

- **Identical entities.** Unify identities when the applicable dictionary confirms the correspondence among aliases, old codes, and new codes. If an old code later splits into several categories and information available at the time cannot resolve the subdivision, retain a common parent or an unresolved state. See [Chapter II, §4.2](../examples/identity.md#42-verify-identity-independently-even-with-a-shared-key) for alignment across sources.
- **Shared attributes.** Supply the series, process, or specification for every member. Retain specific contributions for finer categories with adequate support. If each child belongs to one parent and all children have indicators, a parent indicator may equal the sum of its children's indicators. Check constraints and penalties before interpreting coefficients. New members can use this shared information only when the parent or attribute is known.
- **Prevalence as a predictor.** Frequency encoding can use a count or share within a reference population. Fix the observation scope, counting unit, duplicate rules, and denominator. Equally frequent categories receive the same value. Retain other evidence if identity matters. Estimate prevalence at a given time using only records already available.
- **Informative names.** Character fragments or constituent words can let related spellings share part of their representation (Cerda & Varoquaux, 2022). First check the roles of prefixes, digits, and suffixes. Similar random codes need not imply similar attributes, and similar names alone cannot confirm entity identity.

When the number of positions is the main constraint, compare pooling all rare categories, pooling within parent groups, retaining important exceptions, and choosing groups using task information under a fixed budget. When grouping uses the target distribution, the grouping itself requires fitting and independent evaluation (Bateni et al., 2019). Retain the membership list and check separately for persistent prediction bias within pooled groups.

### 8.3 Choose which category differences a target statistic should preserve

Target encoding represents a category by a statistic of confirmed outcomes. Consider it when categories with similar outcomes can share an estimate. Retain identity or relevant attributes if similar estimates conceal differences that matter under other conditions.

For a binary target, suppose the eligible reference data contain $n_g$ confirmed outcomes for category $g$, of which $S_g$ are positive. With an eligible overall reference probability $\mu$ and shrinkage strength $m>0$, one encoding is

$$
\widehat\theta_g=\frac{S_g+m\mu}{n_g+m}.
$$

For $n_g>0$, the category's own proportion receives weight $n_g/(n_g+m)$. With no eligible outcomes, fall back to $\mu$ if it has reliable support. An entirely empty reference set requires a separate predefined prior or fallback. Distinguish categories never observed, categories observed but awaiting confirmed labels, and categories with few confirmed outcomes. Even if the statistics coincide, their evidence and subsequent updates differ.

**Check which distinctions survive.** For multiple classes, verify the number and order of the statistic columns. Tied means or ranks can merge categories with different responses under particular conditions. If the means serve only to order a split search, inspect the resulting groups and support within each node under [§7.4](categories.md#74-check-the-categorical-operations-the-model-actually-performs).

**Check how the estimate changes between training and prediction.** A training row's label can affect the estimate through the category total, the overall reference, the shrinkage strength or the rule for pooling rare categories. Even subtracting that row's outcome from a fixed total can create an inverse association that disappears at prediction time (Prokhorenkova et al., 2018). See [Chapter IX, §§4.2–4.3](../fitting/exclusions.md#42-trace-self-exclusion-through-the-prior-and-denominator) to trace these effects and choose an independent reference, cross-fitting or an estimate based on preceding observations. Use [Chapter IX, §§6.1–6.3](../fitting/state.md#61-retain-training-features-separately-from-mappings-for-new-requests) for the mapping applied to new requests and its update schedule. Preserve the original training values if reapplying the deployment mapping would use a row's own label to encode it.

**When accumulating outcomes over time, check shrinkage and sampling variation separately.** Early in the history, $n_g$ is small and the encoding relies more heavily on the $\mu$ available at the time. This can reduce differences between categories. Within one category, however, sampling variance need not change monotonically as history accumulates. Suppose that conditional on $n_g$, outcomes are independent with the same probability $p_g$ of a positive result, and $\mu$ and $m$ are fixed. Then

$$
\operatorname{Var}(\widehat\theta_g\mid n_g)=\frac{n_g\,p_g(1-p_g)}{(n_g+m)^2}.
$$

This quantity describes variation under repeated sampling from one category. It does not determine whether encodings across requests become more or less dispersed. If the same history also estimates $\mu$, account for its own variation and its covariance with the category statistic.

1. Reconstruct the mappings for early training, late training, and simulated deployment using outcomes confirmed at each time. For each period, list the support distribution, fraction with no history, fallback rate, and quantiles and variance of the encoding.
2. Group requests by time since the category first appeared and by number of confirmed outcomes, using the same boundaries in every period. Within groups compare deviations from the current reference and held-out prediction errors. Check calibration too if probabilities are delivered. Investigate whether new categories have become more frequent, confirmation has slowed, or outcomes within categories have changed.
3. If deployment genuinely includes time to accumulate history before activation, compare two fitting strategies. One retains early training rows. The other accumulates statistics during a warm-up period and trains the predictor only on later rows. Evaluate both under actual activation conditions, keeping cold-start requests that will still arise after launch. Leave early references free of means computed from later periods.

**For regression, decide which quantity to borrow.** With heavy-tailed amounts or durations, one extreme value can dominate the mean of a rare category. A fixed $m$ assigns weights by support alone and cannot reflect variance differences between categories of equal sample size. Verify extreme records and compare their effects on category statistics, predictions in adjacent batches, and tail loss.

Use the shrunken mean on the original scale as a comparison. For typical levels, consider a median or trimmed mean. For relative changes, consider a mean on the logarithmic scale if the domain permits it. Its inverse transformation generally differs from the original-scale mean. For an upper-tail summary, check whether rare categories have enough observations to support the chosen high quantile.

Use the same isolation rules for trimming thresholds, transformation parameters, and shrinkage strength. Select the statistic according to the target and loss used for delivery. Before distributing a mapping, check under [§3.2](matrix.md#32-verify-the-source-of-each-rule-eligible-fitting-data-and-time-of-use) whether outcomes of individuals in small groups could be identified.

### 8.4 Quantify collisions and their effects in feature hashing

Feature hashing maps input keys to a fixed number of buckets. Form each key from both field identity and category identity. Specify input values, bucket indices, signs, and accumulation within a row. Keeping only the category string merges identically named values across fields before hashing even begins.

Suppose $K$ distinct input keys map to $B>0$ buckets. Let $H$ count the unordered pairs of distinct keys that share a bucket. If each pair collides with probability $1/B$, then

$$
E[H]=\binom{K}{2}\frac{1}{B}=\frac{K(K-1)}{2B}.
$$

The formula follows by summing indicators for pairs of keys. It requires no independence between collision events for different pairs. Three distinct keys in one bucket contribute three pairs. The expectation determines neither the number of affected requests nor the magnitude of the loss.

| Two keys each contributing one unit | Each appears separately | Both appear in one row and contributions add |
|---|---|---|
| Same bucket and sign | Indistinguishable in this position, with the same linear contribution | Two units of the same sign, with member identities lost |
| Same bucket and opposite signs | Linear contributions are $w$ and $-w$. The two coefficients cannot be set independently | Contributions cancel, leaving a bucket value of zero |
| Different buckets | Separate coefficients are possible | Both positions retain their contributions. Check collisions with other keys as well |

Suppose distinct keys receive independent, equally likely positive and negative signs, independent of bucket assignment. If both vectors use the same mapping, the expected inner product of the signed sums over random mappings equals the original inner product (Weinberger et al., 2009). A fixed mapping in deployment repeatedly produces the same collisions. Test that mapping directly.

**Fix the complete mapping from application key to bucket.** In some languages, the default string hash uses a random seed chosen at process startup. One key can then land in different buckets across processes. Even with the same bits, languages can differ in their treatment of remainders for negative integers. Freeze the following conventions with the model.

| Step | Conventions to specify | Checks across processes and languages |
|---|---|---|
| Application key to bytes | Field order, case, spaces, separators and escaping, Unicode normalization form, and byte encoding. Examples include Normalization Form C (NFC) and the 8-bit Unicode Transformation Format (UTF-8). Normalize only forms equivalent in the application | Compare normalized results and input bytes for Chinese text, characters with combining diacritics, empty strings, and keys containing separators |
| Key to bucket | Choose an algorithm with deterministic cross-platform results. Specify variant, version, seed, bit width, byte order, and bucket count. One convention interprets the specified hash bits as an unsigned integer and takes its remainder modulo $B$ | Include results whose most significant bit is 1. Compare intermediate integers and final bucket indices. Under this convention, indices range from $0$ through $B-1$ |
| Sign and accumulation | Specify how signs are generated and interpreted. Fix weights and handling of duplicate keys and cancellation within a bucket | After restart, replay the same keys in training and deployment. Compare bucket and sign for each key, then totals for each row |

See the Unicode Consortium's *Unicode Normalization Forms* for normalization rules. The identity rules for the field determine whether two spellings may be merged.

**Measure collisions on actual records.** Using a key table authorized for inspection, list members of each shared bucket. Count occurrences, co-occurrences within the same vector, and affected requests separately. Candidates in the same request cannot cancel one another if their contributions accumulate in separate rows. Even when keys never appear together, shared parameters let the training records for one affect the other.

**Keep evidence for offline checks when predictions must be traceable.** For buckets with large absolute weights, large actual contributions, or frequent collisions, consider keeping a separate list by mapping version, reporting period, and bucket index. Include frequent input keys, signs, counts, and co-occurrence counts within vectors. Store this inventory separately from the model and reserve it for authorized offline checks. Exclude it from online prediction. The list identifies possible sources but cannot uniquely recover the inputs for a request from a bucket index. Explaining a single prediction also requires checking the original keys and contributions authorized for retention for that request. When such evidence cannot be kept and individual explanations are required, use a representation that retains the relevant identities.

Compare predictions for important categories with an alternative that preserves identity. If collisions are too costly, separate fields, increase the bucket count, or reserve distinct positions only for important categories, then recheck layout and errors. After changing the mapping, reusing weights by bucket index alone is unsafe.

### 8.5 Decide whether to learn category embeddings

A category embedding uses an index to retrieve a learnable vector for computation alongside other inputs. This lets members with similar roles in a task share downstream operations. Adjacent indices do not automatically imply similar vectors. Rare categories receive fewer effective updates. Without training support, a reserved row for unseen categories has no reason to represent a reliable average category (Guo & Berkhahn, 2016).

**Compare first with a direct connection of the same output size.** Let the category table have $K$ rows, with vectors of width $d$ connected directly to $h$ linear outputs. Ignoring biases, full one-hot inputs connected to the outputs require $Kh$ weights. Lookup followed by the linear connection requires

$$
Kd+dh=d(K+h)
$$

weights. The latter has fewer parameters only if $d(K+h)<Kh$. For a single linear output, switching to a multidimensional lookup solely to save category coefficients offers no saving. Without an intervening transformation, the product $EW$ of lookup matrix $E$ and downstream matrix $W$ has rank at most $\min(K,d,h)$. When $d<\min(K,h)$, this introduces an additional rank constraint. Parameter count can increase even as rank is restricted.

Account separately for gradients and optimizer state during training. At prediction, check rows accessed, data transferred, caching, and the longest list. For variable-length lists, decide how multiplicity, padding, and unseen members affect aggregation. Duplicating an entire nonempty valid list should double the sum and leave the mean per member unchanged. With prior deduplication, both results should remain unchanged. Use these comparisons to test whether aggregation implements the intended rule.

**Handle additions and permutations by category identity.**

- When known categories change rows, migrate every position-dependent parameter by field and category identity. Preserve the separate purposes of missing, unseen, and padding rows. If a deleted category returns, apply the new rule.
- For new rows, specify initialization, the shared representation to use until training supplies support, and the conditions for reevaluation. Verify that new requests actually provide the series or attributes before relying on them.
- When continuing training, migrate optimizer state maintained per row as well. Check the step count shared across the table and the learning-rate schedule separately. Resetting history only for new rows need not reproduce training from step one.
- For versions differing only in row order, compare lookups and predictions for common categories. Then apply the same next update aligned by identity. If initial predictions agree but diverge after the update, check state alignment, shared parameters, and update order.

### 8.6 Compare alternatives on the population the system will serve

Studies differ in models, data cardinalities, targets, and computational budgets. Comparisons of target encoding for high-cardinality inputs, alternative encodings for classification, and computational efficiency suggest useful experiments. They do not determine a pooling threshold or preferred algorithm for the present task (Pargent et al., 2022, Matteucci et al., 2023, and Clerici & Nobani, 2026).

| Most consequential question | Initial comparisons | Evidence needed before adoption |
|---|---|---|
| Are estimates unstable for rare categories? | Preserve identity, pool by common attributes, or use estimates with shrinkage | Lower errors and less variation across independent entities in low-support groups, with important members correctly distinguished |
| Do most requests concern new entities? | Remove identity, use transferable attributes alone, or combine attributes with known identities | Attributes are available at genuine first appearance. Quality and coverage meet requirements for unseen entities |
| Does expansion exceed the budget? | Sparse indicators, native handling of categories, fixed buckets, or lookups | A measured drop in the constrained resource, whether peak use, parameters, latency, or update cost |
| Do target statistics perform unusually well in training? | Baseline without target information and target encoding generated within eligible data | Held-out performance remains supported after changing splits, delaying label confirmation, or isolating related entities |
| Do vocabulary or category versions change frequently? | Replay with the old version frozen, rebuild with the new version, and test an equivalent permutation alone | Identities correspond as designed, additions and withdrawals have explicit handling, and a matching old version can be restored |

Use the same prediction task, input cutoff, and roster of required outputs. Report common, known rare, unseen, missing, and invalid cases separately. If pooling thresholds differ, also use a fixed set of support strata to compare the same members. Reporting results only on the categories retained by each design can mistake a change of population for an improvement.

**To assess the encoding itself**, compare paired losses on the same outputs with verifiable outcomes for which all encodings supply usable inputs. Record errors and support by source and period. For ranking, reconstruct each full candidate roster and examine changes in selection across categories and prediction paths.

**To choose a design**, compare what each would deliver for the same population of requests, including new coverage, lost outputs, reduced inputs, fallback predictions and timeouts. Apply the agreed costs of incomplete or late responses. If overall loss cannot be established, report the scope of the comparison and the unresolved cases ([Chapter I, §6.1](../design/priorities.md#61-estimate-incremental-value-and-stability-over-time)). Report feature availability and label confirmation per required output, and timely automatic predictions and completion per request.

If only the column count falls and the cost and prediction problems persist, retain the original design when it is easier to explain and verify. Use [Chapter X, §7.4](../selection/cost.md#74-apply-the-agreed-criteria-for-switching) to choose among acceptable alternatives. For compatible dictionaries, parameters and models during a transition or rollback, see [Chapter XI, §§7.1–7.4](../computation/updates.md#71-determine-which-components-must-be-used-together).

### 8.7 Record the initial representation and check it against an example

Save common rules by input group and list exceptions separately. Before model selection, record relationships among values, states, eligible data, and any cost ranges that can already be established. Once a candidate is chosen, add the model, actual layout, and comparison results. For small, low-risk projects, one page can suffice if independently verifiable boundary records are retained. If a single value difference can alter an important action, specify tolerances, fallbacks, and conditions for suspending use in advance.

The evaluation lead in the table is the person responsible for checking data isolation, the scope of comparisons, and the acceptance conclusions. A modeling or quality specialist with those responsibilities can serve in this role. Name the person who actually confirms each item. Identify a separate reviewer when independent review is required.

| Record | Evidence to retain | Acceptance check | Suggested people to confirm |
|---|---|---|---|
| Original meaning and purpose | Entity, result key, units, dictionary, scope, inputs to treat alike and inputs to distinguish | Independently check equivalent values, critical differences, and source versions against source records | Business, domain, and data specialists |
| Rules and fitting | Fixed specifications, parameters, weights, splits and cutoffs, and separate fitting scopes for lagged values and targets | Change data that should be isolated and check the original parameters and corresponding training inputs | Data and modeling specialists, evaluation lead |
| Target statistics | Separate references for training and prediction, support, shrinkage, warm-up, and fallback | Check cold-start coverage, encoding variation, effects of extreme outcomes, and held-out errors by period | Data and modeling specialists, evaluation lead |
| Numerical representations | Axis, center, scale, domain, endpoints, bins, and out-of-range handling | Test first changes in constants, zero denominators, actual cut points, calendar boundaries, and precision and extrapolation at valid extremes | Domain and modeling specialists |
| Categorical representations | Identity, order, grounds for sharing, rules for rare and unseen values, valid members, and denominator | Check valid zero codes, reference categories, zero vectors, missing values, new categories, support within nodes, and members of shared buckets | Data, domain, and modeling specialists |
| Model and positions | Actual model operations, output positions, storage types, parameters, and versions | Compare keys, bucket indices, signs, and totals across processes. Recheck vocabulary permutations, actual branches, scores, and actions | Modeling and platform specialists |
| Distribution of artifacts | Recipient, contents, restricted records, inspection rights, and retention period | Inspect the delivered package for plain text, identity mappings, and small-group statistics. Retest fallback and coverage for restricted cases | Business, data, and platform specialists |
| Resources and coverage | Output width, stored entries, parameter count, measured peak use, latency, and affected requests | Measure training and prediction separately. Recheck concatenation, timeouts, and fallback at target concurrency | Platform, modeling, and business specialists |
| Adoption and reconsideration | Alternatives compared, losses, scope of use, unverified conditions, and triggers for review | Compare with the original design on the same roster. Report new categories, missing values, and critical subgroups separately | Modeling specialist, evaluation lead, and business representative |

#### Example record for estimating storage savings from pooling rare categories

This example uses simulated data. At intake, the task is to predict processing time from the quality inspection and equipment records already available. Each request has one required output and one input row. Fit the representation on 4,096 historical rows and check it on 100,000 subsequent development requests. The model can use a sparse categorical block directly. The question is whether pooling rare categories saves storage for that block.

| Item | Decision and evidence |
|---|---|
| Inputs and alignment | Locate records by batch and request key. The 104 fields comprise 32 durations, 32 counts, and 40 single-selection categorical fields. Use only data available before intake. Exclude outcomes and join keys from the representation |
| Durations and counts | Convert durations to seconds. One column is always 5 seconds. Defer its use and monitor for changes. Zeros in counts have been verified. One column equals 100 in 64 rows and zero elsewhere. Keep it despite its zero interquartile range |
| Numerical block | All 63 remaining columns have positive variance. Scale each using the mean and population standard deviation of the fitting records. Assume no missing values and supply a dense block |
| Category identity | Each field has its own dictionary. Code 0 is a common category seen during fitting. In each field, 20 categories occur 200 times each, 80 occur once each, and 16 rows have missing values. The total is $20\times200+80+16=4{,}096$ |
| Two layouts | A preserves every seen identity. B pools seen categories occurring fewer than 5 times. Both reserve separate positions for missing and unseen values and keep all indicators. B still needs to check membership among seen values to distinguish rare from new categories. The threshold of 5 is specific to this comparison |
| Trial training conditions | A single linear output with an unpenalized intercept and independent squared penalties of positive strength on coefficients. The numerical and sparse categorical blocks can be used separately. Unseen positions are always zero during fitting. Under [§7.3](categories.md#73-distinguish-reference-rare-missing-and-unseen-categories), other inputs and the intercept provide the score when these positions activate |

**Calculate storage for the same requests.** Each categorical field stores exactly one entry per row. Values, column indices, and row pointers each occupy 4 bytes. The calculation stores 100,000 rows at once. The dense numerical block is separate from the categorical block, which uses one compressed sparse row (CSR) matrix for all 40 fields. One megabyte (MB) is 1,000,000 bytes. Account for dictionaries, temporary copies, and training state separately.

| Quantity | A. Retain seen identities | B. Pool rare categories |
|---|---:|---:|
| Positions per categorical field | $100+2=102$ | $20+1+2=23$ |
| Categorical block width | 4,080 | 920 |
| Total width including numerical block | 4,143 | 983 |
| Entries actually stored in the categorical block | 4,000,000 | 4,000,000 |
| Dense categorical block | 1,632 MB | 368 MB |
| CSR categorical block | 32,400,004 bytes (about 32.40 MB) | 32,400,004 bytes (about 32.40 MB) |
| Dense numerical block plus CSR categorical block | 57,600,004 bytes (about 57.60 MB) | 57,600,004 bytes (about 57.60 MB) |

Both categorical blocks require $4{,}000{,}000(4+4)+(100{,}000+1)\times4$ bytes in CSR format. Pooling removes 3,160 coefficients from a single linear output. For a fully connected layer of width 256, it would remove $3{,}160\times256=808{,}960$ weights. Neither saving implies a proportional reduction in latency.

**Boundary checks.** All request numbers in the following table refer to the same subsequent batch. Changes can overlap.

| Input to check | Expected result under the rules |
|---|---|
| The same duration recorded as 2 seconds and 2,000 milliseconds | Both become 2 seconds. With the frozen parameters for the same column, the transformed results agree |
| A field formerly constant at 5 seconds becomes 7 seconds for requests 0 through 99 | Report 100 changes. Retain the existing layout without adding a column to the old model |
| The 64 positive values and remaining zeros in the count column | Fitting on all 4,096 rows maps 100 to $\sqrt{63}$ and 0 to $-1/\sqrt{63}$. The rare positive values remain distinct |
| A valid zero code, a known rare category, a missing value, and a valid new category in the same field | Code zero maps to its common category. A retains the known rare category and B pools it. Missing and new values occupy separate positions |
| New categories in each of the first two fields for requests 0 through 599 and in the third field for requests 400 through 899 | Count $2\times600+500=1{,}700$ unseen positions. The number of distinct requests is $600+500-200=900$, or 0.9% |

The 100 requests with changes in the former constant are already among these 900. The union of the two types of change still contains 900 requests. After identifying unseen positions, verify predictive quality for these requests separately.

**Initial decision.** Take A into trial training. Pooling saves no space in the arrays of the current CSR categorical block and removes the separate identities of 80 known rare categories per field. Reconsider B if parameters become the limiting resource, concatenation requires dense storage, or prediction errors for rare categories warrant testing shared estimates. Data specialists verify membership and dictionaries. Modelers compare predictions for rare and unseen categories. Platform specialists confirm actual peak use and timing limits. The calculation supports an initial choice. Deployment quality remains to be established.

## References

### Measurement, scaling, and proportions

- Aitchison, J. (1982). [The Statistical Analysis of Compositional Data](https://doi.org/10.1111/j.2517-6161.1982.tb01195.x). *Journal of the Royal Statistical Society Series B (Methodological)*, 44(2), 139–160.
- de Amorim, L. B. V., Cavalcanti, G. D. C., & Cruz, R. M. O. (2023). [The Choice of Scaling Technique Matters for Classification Performance](https://doi.org/10.1016/j.asoc.2022.109924). *Applied Soft Computing*, 133, 109924.
- Gelman, A. (2008). [Scaling Regression Inputs by Dividing by Two Standard Deviations](https://doi.org/10.1002/sim.3107). *Statistics in Medicine*, 27(15), 2865–2873.
- Johnson, A. A., Ott, M. Q., & Dogucu, M. (2021). [Bayes Rules! An Introduction to Applied Bayesian Modeling](https://www.bayesrulesbook.com/chapter-4.html). Online edition, Chapter 4.
- Larsson, J., & Wallin, J. (2025). [The Choice of Normalization Influences Shrinkage in Regularized Regression](https://openreview.net/pdf/3ee3680fc265e3731af993e9510562c550769c61.pdf). *Transactions on Machine Learning Research*.
- National Institute of Standards and Technology (NIST). [SI Units – Temperature](https://www.nist.gov/pml/owm/si-units-temperature) and [Guide to the SI, Chapter 8](https://www.nist.gov/pml/special-publication-811/nist-guide-si-chapter-8). International System of Units (SI).
- Quinn, T. P. et al. (2019). [A Field Guide for the Compositional Analysis of Any-Omics Data](https://doi.org/10.1093/gigascience/giz107). *GigaScience*, 8(9), giz107.

### Numerical transformations, binning, and piecewise representations

- Box, G. E. P., & Cox, D. R. (1964). [An Analysis of Transformations](https://doi.org/10.1111/j.2517-6161.1964.tb00553.x). *Journal of the Royal Statistical Society Series B (Methodological)*, 26(2), 211–243.
- Chen, T., & Guestrin, C. (2016). [XGBoost: A Scalable Tree Boosting System](https://doi.org/10.1145/2939672.2939785). *Proceedings of the 22nd International Conference on Knowledge Discovery and Data Mining*, 785–794.
- Collins, G. S. et al. (2016). [Quantifying the Impact of Different Approaches for Handling Continuous Predictors on the Performance of a Prognostic Model](https://doi.org/10.1002/sim.6986). *Statistics in Medicine*, 35(23), 4124–4135.
- Fayyad, U. M., & Irani, K. B. (1993). [Multi-Interval Discretization of Continuous-Valued Attributes for Classification Learning](https://ijcai.org/proceedings/1993/0141.pdf). *Proceedings of the International Joint Conference on Artificial Intelligence*, 2, 1022–1027.
- Galili, T., & Meilijson, I. (2016). [Splitting Matters: How Monotone Transformation of Predictor Variables May Improve the Predictions of Decision Tree Models](https://arxiv.org/abs/1611.04561). Preprint, arXiv:1611.04561.
- Gorishniy, Y., Rubachev, I., & Babenko, A. (2022). [On Embeddings for Numerical Features in Tabular Deep Learning](https://proceedings.neurips.cc/paper_files/paper/2022/file/9e9f0ffc3d836836ca96cbf8fe14b105-Paper-Conference.pdf). *Advances in Neural Information Processing Systems*, 35, 24991–25004.
- Holzmüller, D., Grinsztajn, L., & Steinwart, I. (2024). [Better by Default: Strong Pre-Tuned MLPs and Boosted Trees on Tabular Data](https://proceedings.neurips.cc/paper_files/paper/2024/file/2ee1c87245956e3eaa71aaba5f5753eb-Paper-Conference.pdf). *Advances in Neural Information Processing Systems*, 37, 26577–26658.
- Raymaekers, J., & Rousseeuw, P. J. (2024). [Transforming Variables to Central Normality](https://doi.org/10.1007/s10994-021-05960-5). *Machine Learning*, 113(8), 4953–4975.
- Yeo, I.-K., & Johnson, R. A. (2000). [A New Family of Power Transformations to Improve Normality or Symmetry](https://doi.org/10.1093/biomet/87.4.954). *Biometrika*, 87(4), 954–959.

### Category representations, parameter sharing, comparisons, and delivery

- Au, T. C. (2018). [Random Forests, Decision Trees, and Categorical Predictors: The “Absent Levels” Problem](https://jmlr.org/papers/v19/16-474.html). *Journal of Machine Learning Research*, 19(45), 1–30.
- Bateni, M. et al. (2019). [Categorical Feature Compression via Submodular Optimization](https://proceedings.mlr.press/v97/bateni19a.html). *Proceedings of the International Conference on Machine Learning*, Proceedings of Machine Learning Research, 97, 515–523.
- Bürkner, P.-C., & Charpentier, E. (2020). [Modelling Monotonic Effects of Ordinal Predictors in Bayesian Regression Models](https://doi.org/10.1111/bmsp.12195). *British Journal of Mathematical and Statistical Psychology*, 73(3), 420–451.
- Cerda, P., & Varoquaux, G. (2022). [Encoding High-Cardinality String Categorical Variables](https://doi.org/10.1109/TKDE.2020.2992529). *IEEE Transactions on Knowledge and Data Engineering*, 34(3), 1164–1176.
- Cheng, H.-T. et al. (2016). [Wide & Deep Learning for Recommender Systems](https://doi.org/10.1145/2988450.2988454). *Proceedings of the Workshop on Deep Learning for Recommender Systems*, 7–10.
- Clerici, F., & Nobani, N. (2026). [Categorical Variable Encoding Methods for Tabular Data: A Benchmarking Study](https://doi.org/10.1007/s41060-025-00886-w). *International Journal of Data Science and Analytics*, 22(1), 55.
- Erickson, N. et al. (2025). [TabArena: A Living Benchmark for Machine Learning on Tabular Data](https://papers.neurips.cc/paper_files/paper/2025/file/1697e3fb412da11dc9488249f9e7bbc9-Paper-Datasets_and_Benchmarks_Track.pdf). *Advances in Neural Information Processing Systems*, 38, 17285–17350.
- Garfinkel, S. L. et al. (2023). [De-Identifying Government Datasets: Techniques and Governance](https://doi.org/10.6028/NIST.SP.800-188). NIST Special Publication 800-188.
- Guo, C., & Berkhahn, F. (2016). [Entity Embeddings of Categorical Variables](https://arxiv.org/abs/1604.06737). Preprint, arXiv:1604.06737.
- Matteucci, F., Arzamasov, V., & Böhm, K. (2023). [A Benchmark of Categorical Encoders for Binary Classification](https://proceedings.neurips.cc/paper_files/paper/2023/file/ac01e21bb14609416760f790dd8966ae-Paper-Datasets_and_Benchmarks.pdf). *Advances in Neural Information Processing Systems*, 36, 54855–54875.
- Pargent, F. et al. (2022). [Regularized Target Encoding Outperforms Traditional Methods in Supervised Machine Learning with High Cardinality Features](https://doi.org/10.1007/s00180-022-01207-6). *Computational Statistics*, 37(5), 2671–2692.
- Prokhorenkova, L. et al. (2018). [CatBoost: Unbiased Boosting with Categorical Features](https://papers.nips.cc/paper_files/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf). *Advances in Neural Information Processing Systems*, 31, 6638–6648.
- Unicode Consortium. [Unicode Normalization Forms](https://www.unicode.org/reports/tr15/). Unicode Standard Annex #15.
- Weinberger, K. et al. (2009). [Feature Hashing for Large Scale Multitask Learning](https://doi.org/10.1145/1553374.1553516). *Proceedings of the International Conference on Machine Learning*, 1113–1120. See the [authors’ revised version](https://arxiv.org/pdf/0902.2206), §3, Lemma 2.
