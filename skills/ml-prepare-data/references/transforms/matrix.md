# Select a representation and check storage and precision

Chapter IV · §§1–3 · [§§4–5](scales.md) · [§6](bins.md) · [§7](categories.md) · [§8](sharing.md) · [Sources](sharing.md#references)

**Before transforming a group of inputs, specify which values the model needs to distinguish and which differences it should disregard.** Converting measurements to a common unit can remove discrepancies due to recording conventions. Replacing a count with an occurrence indicator collapses all positive counts into one value. Scaling each column can preserve the order within every column while changing which objects are close to one another. Each operation requires a different justification.

Before choosing a model, verify units, identities, order, scope, and observation states. Supply inputs from which these facts can be recovered. Once a candidate model is available, examine how it computes differences, distances, splits, or category contributions to decide whether to change the representation. **Keeping the original values for an entire group is a complete design decision if they preserve the necessary distinctions, the model can exploit them, and the computation fits the budget.**

A **prediction request** is one occasion on which the application requires a prediction. A **required output** is the smallest unit for which a separate result is due. A result key identifies each such output. A request may have several required outputs. The **input cutoff** for each output determines which versions of the data are eligible for that prediction. Count the rows actually processed when estimating storage. Count required outputs or requests when assessing the impact on service.

| Decision | Main considerations | Expected result |
|---|---|---|
| [§1](#1-decide-which-distinctions-to-preserve) Which inputs can share a procedure? | What they represent and how the model uses them | Groups to retain or transform, with exceptions |
| [§2](#2-estimate-storage-and-computation-for-a-mixed-feature-matrix) Can the system afford the proposed representation? | Output width, stored entries per row, parameters, and temporary copies | Estimated storage, peak memory use, and measured throughput |
| [§3](#3-check-which-distinctions-survive-each-transformation) Do essential distinctions survive? | Boundary cases, eligible fitting data, and values received by the model | Separate findings on the inputs, the model, and the available examples |
| [§4](scales.md#4-choose-units-scales-and-the-direction-of-comparison) How should values of different magnitudes be compared? | Units, origins, distances, penalties, and the axis of computation | Reference values, denominators, and conditions under which they fail |
| [§5](scales.md#5-choose-nonlinear-transformations-by-the-increments-that-matter) Which increments matter? | Absolute differences, ratios, relative position, and extrapolation requirements | Formula, domain of use, and treatment of values outside the range |
| [§6](bins.md#6-choose-bins-piecewise-representations-and-cyclic-features) Which values can share a result? | Thresholds, continuity, local changes, and periodicity | Endpoint assignments, rules for each segment, and the origin of the cycle |
| [§7](categories.md#7-check-the-order-distances-and-mergers-induced-by-category-encodings) Which relationships between categories are meaningful? | Identity, rank, number of members, and the geometry of the encoding | Dictionary, reference category, states preserved, and actual model behavior |
| [§8](sharing.md#8-decide-what-high-cardinality-and-new-categories-can-share) Which categories can share information? | Effective sample size, frequency of first appearances, and resource limits | Method of sharing, fallback conditions, and the acceptance record in [§8.7](sharing.md#87-record-the-initial-representation-and-check-it-against-an-example) |

**Four checks for the first design**

1. For each group, list the equivalences that apply and the distinctions that must survive. Confirm units, precision, category identity, and missingness states.
2. Record predefined rules, parameters estimated from inputs, and mappings selected using labels separately. Fit only on data permitted by the current split and time limits. Before delivery, check separately whether the recipient may receive the dictionaries, vocabularies, and tables of statistics.
3. Run applicable cases through the actual computation, including constants, boundary values, out-of-range inputs, new categories, and source outages. Trace each case to the positions the model reads and the final action.
4. Compare predictive quality, coverage, and end-to-end cost on the same roster of required outputs. For outputs that cannot be produced reliably, specify alternative inputs, a fallback method, or the conditions for referral.

If the model is undecided, check the steps completed so far. Reserve verification of what the model reads, the resulting actions, and end-to-end cost for later acceptance. For a low-risk project, start with [§§1–3](#1-decide-which-distinctions-to-preserve) and record the initial decision using [§8.7](sharing.md#87-record-the-initial-representation-and-check-it-against-an-example). Use the relevant parts of §§[4](scales.md#4-choose-units-scales-and-the-direction-of-comparison), [5](scales.md#5-choose-nonlinear-transformations-by-the-increments-that-matter), [6](bins.md#6-choose-bins-piecewise-representations-and-cyclic-features), [7](categories.md#7-check-the-order-distances-and-mergers-induced-by-category-encodings), [8](sharing.md#8-decide-what-high-cardinality-and-new-categories-can-share) to check the assumptions behind consequential transformations. If essential values are already indistinguishable, repair the representation or restrict its use before comparing models.

## 1. Decide which distinctions to preserve

### 1.1 Group inputs by meaning and how they were produced

Start with the source records, measurement specifications, or dictionaries common to a group. Establish what each row, column, and position represents. Then divide the group according to the operations each input permits. The same integer can denote a count, a rank, or an unordered identifier. These support comparisons of quantity, order, and identity, respectively.

| Input group | Check across the group | Cases to handle separately |
|---|---|---|
| Durations, measurements, and monetary amounts | Unit, origin, measurement resolution, valid range, and source version | Identical names with different meanings, prices with different base periods, or point values mixed with bounds and substitutes |
| Counts, proportions, and rates per unit of exposure | What counts as one, observation coverage, numerator, denominator, and evidence for zero | No coverage versus confirmed absence of events, a zero denominator versus a zero proportion, and the same count under different exposures |
| Identifiers, nominal categories, and ordinal levels | Dictionary scope, aliases, versions, order, and number of independent entities | Keys used only for joins, identities permitted as predictors, and ordered levels whose spacing may be unequal |
| Multiple-selection fields and variable-length lists | Member identity, multiplicity, order, length, and source completeness | Sets versus multisets, a confirmed empty set, a list containing only new members, and a source that has yet to arrive |
| Expanded indicators, count vectors, and upstream representations | Meaning of each position, valid range, stored entries per row, length, and existing normalization | Cases requiring total intensity, composition alone, different meanings for unstored positions, or a new version of the upstream representation |

If only a processed wide table is available, propose groups from shared prefixes, value distributions, and simultaneous changes. Check a sample against the source records and field definitions. First examine the hundreds of columns expanded from one categorical field as a unit. Scaling them independently can change the weight of the entire field in a distance or penalty.

**Decide separately whether to share a rule and whether to share its parameters.** Durations can all be converted to seconds. Whether the columns should also share a center and scale depends on whether subsequent operations compare them directly. A code in two fields can be treated as the same identity on the strength of the code alone only if the fields share a dictionary. List special values, local exceptions, and the versions to which they apply separately from the common rule.

### 1.2 Establish relationships before choosing a model

For each group, describe three kinds of relationships and state the evidence and scope for each.

- **Values to treat as equivalent.** Two recording conventions may describe the same quantity, or two names may denote one category under the applicable dictionary. Check the start and end events, what was measured, and the version before merging them. Retain the source separately if it conveys information about measurement quality.
- **Values to keep distinct.** Readings on opposite sides of a decision threshold, categories with different operational meanings, and a confirmed zero and an unmeasured quantity must remain distinguishable through the last step that needs them. A value and a state indicator can jointly preserve the distinction.
- **Relationships still open.** Evidence from the task or model is needed to decide whether an extra event matters equally at all starting counts, whether levels are equally spaced, and whether members of a group can share estimates. Keep enough detail to repeat the comparison.

If two values give the same result under a known rule, that justifies merging them for that rule alone. A contract tier may determine a fixed charge while usage within the tier still helps predict future demand. If several calculations use the inputs, defer irreversible merging to the step that permits it.

When a source report provides only bounds or a set of candidates, or raises doubts about quality, first identify the quantity the report constrains. Supply a bin directly if it is uniquely determined. If the possibilities span several bins, retain the possible range. See Chapter III, §§[5](../observations/measurements.md#5-interpret-measurements-limits-and-intervals), [7](../observations/bounds.md#7-determine-what-follows-from-partial-information).

### 1.3 Choose an initial representation for the operations the model performs

Choose a feasible design that addresses the question, has support in the development data, and fits the resource budget. Start with an existing usable baseline. If none is available, choose a pairing below according to the relationship most worth testing. Verify which operations are enabled in the model implementation.

| How the model uses the inputs | Initial representation | Evidence that warrants another comparison |
|---|---|---|
| Linear score or linear predictor in a generalized linear model | Preserve meaningful increments, choose scales to suit the penalty, and represent nominal categories with indicators | The effect of an equal increment varies with the starting value, or uniform penalties cause inappropriate shrinkage |
| Tree splits at thresholds on individual columns | Use original values in common units with sufficient precision. Supply categories in a form the implementation supports | Candidate splits are too coarse, gaps between training values matter, or the model treats category codes as continuous quantities |
| Nearest neighbors, distance-based clustering, or radial basis function kernels | Decide which differences across groups should have comparable effects, then choose scales and weights | Changing units changes neighbors, or one categorical mismatch outweighs all other information |
| Neural networks for tabular data | Keep continuous inputs in a numerically stable range. Use indicators or dictionary-based lookups for categories | Heavy tails dominate early updates, local changes in slope are hard to learn, or the vocabulary or first layer is too large |
| Inner products, cosine similarity, or vector retrieval | Retain vectors and their lengths initially. Normalize according to whether only direction matters | Intensity predicts the target, or vectors from different sources lack a common coordinate system |

When a model uses several operations, derive different representations from the same verified inputs as needed (Cheng et al., 2016). Specify scales and output positions separately for each use so that scaling for distance calculations leaves units intact where another operation needs them. Comparisons across models also depend on preprocessing, model capacity, and the tuning budget.

### 1.4 Retain, change, or defer an input

Before adding a transformation, state the specific problem it should solve and a check that could rule it out. Exhaustive trials on every column have little justification if no cases are known in which the original representation loses distinctions, imposes inappropriate comparisons, or exceeds the budget.

| Evidence | Initial decision | Reconsider when |
|---|---|---|
| Original values are usable, comparisons fit the task, and costs are acceptable | Keep the group unchanged and record critical ranges and precision | The model changes operations, the source changes, or values change in magnitude |
| Recording conventions introduce spurious differences and a conversion is justified | Standardize units, identities, or order and retain the conversion version | The standard changes or historical mappings become ambiguous |
| Identity or order survives, but the model struggles to express the required relationship | Compare a targeted transformation with the original representation | Important subgroups suffer, training support is inadequate, or costs are too high |
| Some values have unclear meanings, or essential states inevitably collapse | Isolate the affected inputs and use the verified remainder or a fallback | Source records become available, the scope is clarified, or the necessary states are restored |

To select a deployable design, compare complete pipelines under comparable tuning budgets (Erickson et al., 2025). To explain the effect of one transformation, run a separate comparison varying only that operation. If the change also alters the effective regularization strength or kernel bandwidth, specify which quantities remain fixed and which change. See [Chapter I, §6](../design/priorities.md#6-select-the-initial-inputs-and-define-when-to-reconsider-them) for the overall prediction objective and tradeoffs.

## 2. Estimate storage and computation for a mixed feature matrix

### 2.1 Calculate output width from the actual layout

Establish what one row represents. List the positions each group occupies after transformation. Suppose the original numerical inputs, additional flags, piecewise basis functions, and similar features occupy $p$ columns in total. A further $q$ categorical fields use disjoint output positions. If field $j$ occupies $d_j$ columns in the final layout, the concatenated width is

$$
D=p+\sum_{j=1}^{q}d_j.
$$

One-hot encoding assigns an indicator position to each category. To compute $d_j$, start with the groups actually retained in the current dictionary. Add separate positions for missing, unseen, or other states and subtract any reference position deliberately omitted. Count a pooled group of rare categories once. Exclude states already counted in $p$. If several fields use the same set of hash buckets, count the shared block of buckets once.

A categorical index may occupy only one column before lookup, yet each member requires a vector after lookup. Record the width of the indices and the shapes after lookup and after aggregation separately. If lists are padded to the longest in the batch, use the actual batch maximum to estimate how many positions coexist in memory. Neither the original field count nor the average list length determines the peak.

When the dictionary comes from data, count categories within the eligible fitting data. Report separately the number seen, the number supported by enough independent entities, and the number of reserved positions with no training records. Codes can have gaps, so the largest code can misrepresent the category count.

### 2.2 Count stored entries, parameters, and operations separately

Consider a block of $n$ rows and $D$ columns of one numerical type, with $b_v$ bytes per value. A dense array of values occupies

$$
M_{\mathrm{dense}}=nD b_v.
$$

In compressed sparse row (CSR) format, suppose the matrix stores $m$ entries, each with a column index of $b_c$ bytes. Each row pointer uses $b_r$ bytes. The three arrays for one matrix occupy a total of

$$
M_{\mathrm{CSR}}=m(b_v+b_c)+(n+1)b_r.
$$

The count $m$ includes explicitly stored zeros and duplicate positions that have yet to be combined. The number of nonzero positions is a valid substitute only if each such position occurs exactly once and nothing else is stored. Use the actual data types when comparing the formulas. Wider indices change storage even if the dimensions stay fixed.

For $n,D>0$ and equal value precision, CSR uses less space for these arrays if and only if

$$
\frac{m}{nD}<\frac{b_v}{b_v+b_c}-\frac{(n+1)b_r}{nD(b_v+b_c)}.
$$

Use this bound to identify layouts worth measuring. Speed also depends on access patterns, batch size, and conversion costs.

**Identify the cost to reduce.** If each single-selection field always stores one indicator per row, pooling rare categories reduces the number of columns. With the same entry count and data types, the three sparse arrays occupy exactly as much space as before. Omitting the position of a common reference category, removing duplicates after pooling members of a multiple-selection field, or changing the rules for explicit zeros can also change $m$. See [§7](categories.md#7-check-the-order-distances-and-mergers-induced-by-category-encodings) for the effects on meaning.

| Source of cost | Basis for the estimate | What to check when reducing width |
|---|---|---|
| Linear scores and fully connected layers | Direct connections from $D$ inputs to $h$ outputs require $Dh$ weights, excluding biases | If computation visits only stored entries, the number of multiply-add operations may decline much less than the number of weights |
| Trees that split on columns | Features considered for splits, candidate thresholds, nodes, and statistics | Effect of added columns on split search and memory, and which nodes prediction actually visits |
| Categorical lookups | Table rows, vector width, parameter precision, and rows accessed per lookup | Gradients and optimizer state during training, and lookups, transfers, and caching during prediction |
| Mixed input blocks | Space per block, format after concatenation, and temporary conversions | Whether a block becomes entirely dense or all blocks are promoted to higher precision |

With fixed row and entry counts, reducing width raises $m/(nD)$ and may trigger conversion of the entire block to dense storage. When duplicates or explicit zeros occur, compute the actual fraction of nonzero positions separately. Subtracting a nonzero center from ordinary sparse inputs also turns existing zeros into nonzeros. Inspect the actual representations before and after the change. The ratio of column counts alone cannot predict the ratio of total memory use.

### 2.3 Measure peak use by batch and impact by request

Check the largest block shapes and the limits of the index types. Column indices must accommodate the largest position. The last row pointer must accommodate the total number of stored entries. With zero-based indexing, a signed 32-bit integer cannot represent that pointer when $m>2^{31}-1$. Recalculate after concatenation even if each block fits on its own. If the matrices remain separate, each has its own final pointer.

Follow the execution order and list what coexists in memory, including raw inputs, transformed values, dictionaries, model parameters, intermediate arrays, training state, and copies made for transfer. Measure peak use and end-to-end latency under expected concurrency. Test separately for batches with many long lists, a high fraction of new categories, fallback data retrieval, and two model versions resident at once. If the system works only with batching, specify the allowed batch sizes, waiting limit, and action when a limit is exceeded.

**Count the effects of a single change in several units.**

- For each field, count applicable positions, then count positions with known rare, missing, unseen, and invalid values separately. Identify which dictionary or source accounts for the problem.
- Take the union of affected result keys to count required outputs with at least one affected input. If requests can have several outputs, also count distinct requests.
- For each affected output, check whether the inputs changed the score, action, or procedure used to produce the result. Retain anomaly states and subsequent outcomes even for requests the system can still serve.

A version change can introduce new values across several fields for the same requests. First check dictionary versions and identity mappings. Apply the established rule to genuinely new categories. Keep the released column layout fixed. When a formerly constant field starts to vary, check separately whether the new data support estimating the effect of that variation.

### 2.4 Trace the field inventory through scoring

For each group, record source fields and versions, output positions, data types, the meaning of implicit values, states included in each operation, parameter versions, and applicable models. For contiguous blocks with zero-based indexing, each block starts at the sum of the actual widths of all preceding blocks. Recheck every affected position after removing columns, revising a dictionary, adding a state, or changing the reference category.

1. **Establish expectations independently.** Use domain rules and frozen dictionaries to select a small batch in which easily confused fields produce distinct patterns of values. The inventory that generated the layout cannot by itself verify the positions.
2. **Check the actual layout.** At the output of each block, after concatenation, and at model input, use result keys to check which rows belong to each output, column order, active positions, and precision. If one required output expands to several rows, also track member identity, position, or window. Swapping two blocks of equal width can leave both width and nonzero counts unchanged.
3. **Vary the batch.** Hold event order, tie rules, and available versions fixed. For a frozen mapping applied separately to each item, vary physical row order, block size, or the other requests in the batch. After alignment by key, results should agree within the specified tolerance. If a rule depends on batch membership, first fix the eligible reference set, then test ordering and partitioning.
4. **Check service results.** Use the same model and inference configuration to compare inputs, predictions, and final actions for each output in development and deployment. Investigate any change in threshold assignment or selection order, even when the numerical difference falls within tolerance.

If costs exceed the limit, locate the constraint in the matrix, parameters, temporary copies, or time spent waiting for service. Check whether partitioning the work or preserving sparsity resolves it before merging useful categories for a saving that may never materialize.

## 3. Check which distinctions survive each transformation

### 3.1 Use pairs of inputs to locate the first loss of information

Hold other conditions fixed. Prepare pairs of records with the same meaning in different forms and pairs with different meanings that could easily collapse into one. Specify in advance where the records should become equivalent and where they must remain distinguishable. Check ingestion, unit conversion, state handling, application of fitted mappings, concatenation, and type conversion in turn. If several positions jointly determine the meaning, compare them together with the state indicators.

| Purpose | Minimum contrasts | Expected result |
|---|---|---|
| Consistent conversion | The same duration recorded as 2 seconds and 2,000 milliseconds | The same quantity at the same precision, with corresponding thresholds, centers, and scales converted consistently |
| Distinct states | A measured zero, zero substituted for a missing value, and a zero denominator | The actual values and flags supplied distinguish states whenever they require different handling |
| Numerical range | First change in a constant, valid extremes, domain endpoints, and values outside the fitted range | Each follows its specified procedure. Any mapping of a valid new value to a training endpoint is explicit |
| Binning | Each cut point, the nearest representable value on each side, and a value with only an upper bound | Endpoint inclusion, out-of-range handling, and unresolved states agree with the specification |
| Categories | A valid zero code, the reference category, a known rare category, an unseen category, a missing value, and a code with different meanings across fields | Dictionaries, positions, and sharing agree with expectations. Each field uses the applicable dictionary |
| Lists | One member, repeated members, all new members, a confirmed empty set, and a missing source | Valid members, the actual denominator, and the portion left unrepresented can be verified |

**Precision is part of the representation.** In binary32 floating-point arithmetic with rounding to nearest and ties to even, the integers $2^{24}$ and $2^{24}+1$ map to the same number. To preserve neighboring time ticks, subtract a common origin at sufficient precision before converting the differences. For category identities, first construct a compact index without collisions. Increasing precision after two values have merged cannot recover the distinction.

When the smallest interval that matters to the task is finer than the storage resolution, test adjacent values at their actual magnitude. Pay particular attention to large numbers after unit conversion, subtraction of nearly equal large numbers, and inputs and cut points that coincide after separate rounding.

### 3.2 Verify the source of each rule, eligible fitting data, and time of use

Establish who specifies the rule, which records determine its parameters, and when that version of the parameters may be used. Generating inputs for training examples, new requests, and final evaluation may require different procedures.

| Basis of the decision | Typical examples | Evidence to retain |
|---|---|---|
| Task definition or external specification fixed in advance | Unit conversions, contractual cut points, applicable dictionaries, and level order | Authoritative source, version, applicable entities, effective period, and availability time |
| Estimates from the input distribution | Centers, scales, quantiles, common categories, and occurrence frequencies | Fitting records, period, weights, exclusions, estimation method, and times for freezing and refitting |
| Selection using labels or model performance | Supervised binning, target statistics, and thresholds chosen by predictive loss | Cutoff for confirmed labels, groups and splits, procedure for generating training rows, selected rule, and scope of independent evaluation |

Consider pooling rare categories. A predefined rule might group categories that occur fewer than five times. Which categories meet that condition depends on the eligible records. If the team compares thresholds and chooses five using predictive loss, selection also uses labels. These three decisions should be independently verifiable.

In each validation round, fit the initial mapping on the corresponding training portion and isolate related entities as the task requires. Even without labels, determining extrema or vocabularies from the entire table in advance can let later records alter validation conditions. Match validation to the update procedure used in deployment.

- **Fixed mapping.** Apply the same version fitted in that round to all held-out requests. If the task permits shared information from a closed batch, specify when the batch is complete and reproduce that condition in validation.
- **Periodic or per-item updates.** Fix the update rule in advance and replay requests chronologically. Include only data available and permitted at each update. If evaluation permits outcomes of earlier requests to inform later ones, wait for confirmation and the designated update time. Changing a late outcome should leave all earlier inputs unchanged.

**Check two times when historical outcomes serve as inputs.** For each required output, use its input cutoff to identify the historical outcomes already confirmed and available. Then use the model's fitting cutoff and data split for that round to verify the centers, scales, or power parameters applied to those inputs. A lagged value and the target can use the same fixed conversion. Sharing estimated parameters requires evidence that the fitting data are eligible for both uses. Exclude target transformation parameters estimated using future outcomes or labels that must remain isolated.

**Test the limits of the fitting data by perturbation.** Set aside a check set within the development data, excluded from both fitting and parameter selection. Fix the fitting records, ordering rules, and sources of randomness. Vary only the values or labels in the check set. The dictionaries, cut points, and parameters should stay unchanged. If labels generate training inputs, also fix the inner splits and eligible reference records. Vary only the label for the current output or the labels of entities that must remain isolated. The category statistic for that output and the overall reference it uses should remain unchanged. See Chapter IX, §§[2](../fitting/scope.md#2-identify-which-steps-require-refitting), [3](../fitting/exclusions.md#3-generate-out-of-sample-features-within-the-eligible-training-data) for fitting eligibility and the generation of training inputs.

**Check what the recipient can actually read before delivery.** Authorization to train does not automatically extend to distribution. Assess disclosure risk in light of the recipient and the mode of access (Garfinkel et al., 2023). Inspect each part of the model package and its accompanying files. Column names, alias dictionaries, and vocabularies of character fragments may retain original text. A mapping to embedding table rows may expose identities.

For tables containing outcome statistics, count distinct individuals per group. Repeated records for one person can make a group appear well supported. Even after smoothing, assess whether the recipient could infer an individual's outcome using available support counts, overall references, and other versions.

Remove unnecessary source text and mappings. If detailed entries exceed the authorized scope, use an approved parent group, withhold statistics for small groups, or restrict lookups to an authorized environment. Specify access and retention limits and retest coverage and fallbacks for affected outputs. Frequency thresholds, smoothing, and hashing alone cannot establish de-identification.

### 3.3 Separate input distinctions, model capacity, and empirical support

Let $T$ denote a fixed version of the complete input transformation, and let $u,v$ be two otherwise comparable records. Check three constraints in turn.

| Level | Key test | Response to a gap |
|---|---|---|
| Inputs delivered | If $T(u)=T(v)$, any deterministic predictor receiving only these inputs must give the same result | Locate the first merger. If the task requires a distinction, retain another justified input, restore precision, or change the mapping |
| Relationships the model can express | Even when $T(u)\ne T(v)$, a single linear term for three equally spaced levels cannot set the two increments independently | Inspect the model's actual operations. Consider separate indicators, a piecewise representation, or a more suitable model |
| Data for estimation | Even if the model can express a difference, a single observed version or perfect confounding between version and factory precludes an independent comparison | Obtain overlapping observations, use attributes that transfer, or narrow the conclusions and the scope of prediction |

Check the size of a surviving difference. Mathematical invertibility alone is insufficient if the transformed increment of interest is smaller than the corresponding measurement noise, quantization step, or resolution supported by the sample. Conversely, equal scores from one fitted model cannot by themselves establish that two inputs have merged.

### 3.4 Specify deliverables at two stages

**During data preparation**, supply the original meaning, units, dictionaries, states, and basis for generating each group, along with several independently verified pairs of boundary records. Identify settled transformations and those that depend on model and loss requirements. Defer expansion of large matrices if the retained data suffice to reconstruct candidate representations.

**Before trial training**, pair each representation with its actual computation, eligible fitting data, output layout, and resource budget. Check at least one batch of ordinary inputs and every important class of exceptions. If no executable procedure handles missing, new, or out-of-range values, restrict use and provide a verified alternative for the remaining requests.

Use the same record from [§8.7](sharing.md#87-record-the-initial-representation-and-check-it-against-an-example) across both stages. When deliberately refitting a mapping on new data, evaluate the old and new versions separately. Verify that the original model can still interpret the new positions, the original cut points, and the category identities. Equal output width alone does not justify replacement.
