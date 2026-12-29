# Choose what to represent and what to compute

Chapter I · [§§1–2](evidence.md) · [§3](exploration.md) · §§4–5 · [§6](priorities.md) · [Sources](priorities.md#references)

## 4. Design feature representations for the required outputs

The representation determines which distinctions the model can observe. Establish which ones matter before choosing a unit, reference or aggregation. For each simplification, identify the original records it makes indistinguishable.

### 4.1 Determine what the output requires

For given inputs, the best prediction depends on the task. Under expected loss minimization, squared loss targets the conditional mean, absolute loss a conditional median and quantile loss the specified conditional quantile (Gneiting, 2011). Two groups with equal means can have very different tails. A screen based only on means can discard inputs relevant to exceedance probabilities or high quantiles.

| Output | Criterion for combining two sets of records | Information at risk |
|---|---|---|
| Conditional mean or expected total | Whether the expectations still differ given other inputs | Normalization can remove scale. Averaging components can change their weights. |
| Probability of a specified event | Whether the event probabilities differ under comparable conditions | Smoothing can conceal brief threshold crossings. Aggregation can mix exposure opportunities. |
| Quantile or prediction interval | Compare the specified quantile, both endpoints of an equal-tailed interval, or coverage and width for other intervals. | Measures of location alone can conceal relevant tail differences. |
| Time to first event, remaining duration or survival probability | Compare survival to a given horizon, duration quantiles or hazards among entities still at risk with the same time origin. | Confusing the process origin with the start of observation, losing elapsed duration or treating interrupted follow-up as absence of an event |
| Ranking within a request | Whether the relative priority of candidates changes | Request-level attributes alone omit how candidates fit request conditions. |
| Localization or component outputs | Whether each judgment maps back to its position, entity or component | Aggregation can erase membership. A common representation may prevent recovery of coordinates. |

**Time to first event and remaining duration.** The survival probability is the probability of remaining event-free up to a specified time. The hazard is the instantaneous event rate conditional on having remained event-free. Define the time origin and the population at risk for both. When predicting partway through a process, assess whether elapsed duration affects the distribution of remaining time.

If follow-up ends before an event is observed, right censoring establishes only that the event had not occurred through the last valid observation. Keep follow-up duration and the event indicator for constructing outcomes. Follow-up duration known only after prediction cannot enter the inputs at prediction time (Clark et al., 2003).

For ranking based solely on scores, adding a common constant to all candidates leaves their order unchanged. Request attributes still matter if they affect relative scores. Check absolute levels and calibration separately when scores must be comparable across requests or interpretable as probabilities.

### 4.2 Specify which changes to ignore and which to preserve

For plausible changes at deployment, describe the transformation of the input and the required response of the output. Then decide whether to enforce the requirement in preprocessing, the representation or the model.

- **Invariance.** Reordering stored rows with no semantic order, converting equivalent units or changing notation should leave predictions unchanged. Standardize units or encodings, or use permutation-invariant set operations. Check that meaningful order, multiplicity and version differences remain distinguishable.
- **Equivariance.** A coordinate change or a reordering of output entities should transform output positions or order correspondingly. Retain coordinates, identities and the inverse mapping. Check alignment after transforming the result back.
- **Sensitivity where needed.** If actual order, scale, duration or pairing may matter, the complete input must distinguish the cases. The predictor can still give the same answer when appropriate.

Invariance and equivariance apply to a specified stage (Zaheer et al., 2017, Cohen & Welling, 2016). Compare processed values directly when preprocessing removes a difference. When the model enforces the property, check the final output, since internal features can differ. Retain recoverable original values or correspondences for changes whose irrelevance remains uncertain. See Chapter IV, §§[4](../transforms/scales.md#4-choose-units-scales-and-the-direction-of-comparison), [7](../transforms/categories.md#7-check-the-order-distances-and-mergers-induced-by-category-encodings) for units, scales and encodings.

### 4.3 Select units, granularity, coordinates and stable references

**The unit defines one contribution.** Identify individually interpretable events, segments, entities or relationships before assigning weights. Weighting records equally, weighting entities equally and weighting by exposure emphasize different contributions. Specify the population of interest before choosing the denominator.

**Granularity determines the smallest distinguishable difference.** Estimate the shortest relevant duration, smallest relevant region or smallest meaningful change from knowledge of the process. Compare this with actual resolution and measurement error. Coarse aggregation mixes states. Subdividing beyond the resolution of the records can amplify noise or repeat information. For multiple scales, identify the process that might contribute independently at each scale.

**Coordinates determine which positions are comparable.** Processes that progress at different rates can look different when aligned by clock time, progress or physical state. Use coordinates that give the comparison a clear meaning and are knowable at prediction. If alignment removes differences in speed that might matter, retain original duration or the displacement required for alignment.

**The reference defines a deviation.** Specifications define permissible ranges, plans describe expected schedules, personal history describes individual baselines and peers reflect common conditions. For each reference, specify the applicable entities, validity period, available version and amount of supporting evidence. Supply the reference alongside the deviation when levels matter. For a group reference, check membership, self-inclusion and the meaning of an empty group in Chapter VII, §§[1–2](../relationships/members.md#1-define-the-reference-population-and-quantity-of-interest), [6](../relationships/incomplete.md#6-determine-what-to-return-for-incomplete-rosters-or-missing-values).

**Check whether meaning persists across environments.** Identify likely changes and compare the following representations across seasons, regions or versions with verifiable definitions.

| Source of change | Representations to compare | Basis for selection |
|---|---|---|
| Common shifts due to prices, markets or seasons | Absolute value, difference or ratio relative to a contemporary reference, reference plus deviation | Consider differences for additive shifts and ratios for proportional changes with stable, nonzero denominators. Retain scale when absolute level matters. |
| Codes split, merge or acquire new meanings | Original code with version, semantic attributes recovered from the applicable dictionary | Check for changes in meaning, recognition after recoding and handling of old versions and unseen codes. |
| Changes in the reference population or collection coverage | A consistently defined reference, a contemporary peer group, original values and supporting counts | Separate changes in the entity from changes due to membership turnover. |

Relative measures inherit reference errors and revisions. Check whether the reference was available at the time. Compare the outcomes associated with a given representation across periods. Making feature distributions look similar can remove common changes that matter to the task.

### 4.4 Identify records that become indistinguishable

Let $X$ denote the observations to transform, $B$ the other inputs supplied alongside them and $Z=g(X,B)$ the result. For fixed $B=b$, if

$$
g(x_1,b)=g(x_2,b),
$$

a predictor that receives only $(B,Z)$ cannot exploit the difference between $x_1$ and $x_2$. Use this property to check the design.

1. Select a distinction the hypothesis requires. Construct a permissible pair differing only in that respect, or find two original records that differ in the property and match as closely as possible on other conditions.
2. Apply the actual pairing, truncation, aggregation, encoding and concatenation steps. Compare everything the model receives. If the inputs coincide, locate the first step that erased the difference.
3. Assess whether the difference can change the predictive quantity specified in [§4.1](#41-determine-what-the-output-requires). If evidence supports retaining it, restore the least information that separates the cases. If uncertain, keep the detailed representation as a comparator.

**Test whether aggregation erases a relationship.** Hold each variable's values fixed and change only the correspondence between them. If the prediction depends on which values coincide, compare the inputs before and after aggregation. Separate peaks, for example, cannot in general recover the largest simultaneous difference. See [Chapter V, §7.1](../interactions/order.md#71-make-time-aligned-comparisons-before-losing-correspondence) for a paired counterexample and [Chapter VI, §2.2](../history/cutoffs.md#22-reconstruct-versions-before-selecting-the-history) for the versions eligible for pairing.

**Distinguish loss from attenuation.** Identical complete inputs eliminate the distinction. When a difference survives, compare it with background variation. If one of $n$ equally weighted measurements increases by $\delta$, the mean increases by only $\delta/n$. Compare this with repeated measurements over equivalent windows and with the actual precision of quantization. Consider retaining a peak or local representation when necessary.

This check establishes what the representation preserves. Two realized outcomes may still differ by chance. The value of the distinction depends on systematic variation in the predictive quantity of interest.

### 4.5 Define the common rule for a family and its exceptions

Specify the applicable entities, sources, conditions of availability, comparison unit, reference, operation order, output meaning and handling of no valid observations. List the dimensions that may vary and the combinations allowed. Document exceptions for particular channels, stages or categories.

Keep together the quantities needed to interpret a result. Supply the effective denominator with a proportion to distinguish equal proportions based on different opportunities. Check whether components need an overall total, deviations need a reference level or local features need positions. When other inputs can reliably recover a quantity, use [§5](#5-decide-what-to-compute-explicitly-and-what-the-model-should-learn) to decide whether to supply it explicitly.

Start each family with a few inputs whose answers are known. Check usual values, boundaries, empty sets, duplicates and partial coverage. Apply the calculation in bulk only to members with the same definition. Check shared dependencies first because one error can affect the entire family.

### 4.6 Bound automatic feature generation

When entities and operations are well defined but many combinations are possible, generate candidates in batches. Established approaches include composing aggregations and transformations along relational paths and searching expressions over tabular fields (Kanter & Veeramachaneni, 2015, Zhang et al., 2023).

| Specify before generation | Exclude before expanding combinations |
|---|---|
| Sources, available versions, permitted paths and membership | Later records, unintended repeated contributions along multiple paths and references equivalent by definition |
| Variable semantics, units, permissible operations and domains | Subtraction of incomparable quantities, invalid denominators and arithmetic on nominal codes |
| Temporal or spatial scales, matching tolerances and grouping levels | Subdivisions unsupported by source resolution and duplicate windows with identical membership, weights and other rules |
| Expression depth, candidate count, computation and fitting budgets | Provably equivalent expressions and combinations infeasible at prediction |

Features equal on the current sample may diverge for new entities or conditions. Before treating two summaries as equivalent, verify identical membership, weights, coverage requirements, operations and exception handling throughout their scope. Candidate discovery, estimation, label-based screening and final comparison have different restrictions on data use. See [Chapter IX, §§1–2](../fitting/scope.md#1-separate-prediction-time-information-from-fitting-data) for fitting and [Chapter X, §§1–2](../selection/search.md#1-define-the-baseline-selection-unit-and-decision-criteria) for selection.

## 5. Decide what to compute explicitly and what the model should learn

**Check whether the model receives the necessary information. Then ask whether it can learn the relevant relationship with the available structure, data and computation.** For the same records, one can fix entity correspondences and unit conversions, compute well-defined relationships explicitly and let the model learn how those relationships affect the target.

### 5.1 Distinguish new observations, changes in representation and loss of detail

Let $B$ denote other common inputs, $X$ a set of original quantities already supplied, $U$ a proposed new observation and $g(X)$ a fixed transformation of $X$ alone. Select the comparison that addresses the decision.

| Question | Reference | Candidate | Conditions to check |
|---|---|---|---|
| Does a new observation add evidence? | $B,X$ | $B,X,U$ | Which previously indistinguishable facts does $U$ reveal? Which requests can use it? |
| Does explicit computation help this model? | $B,X$ | $B,X,g(X)$ | Hold observations, history and model conditions fixed. Add only the deterministic calculation. |
| Can a simpler representation replace the original quantities? | $B,X,g(X)$ | $B,g(X)$ | What disappears with $X$? Can the system actually eliminate the original retrieval and maintenance costs? |

The pair $(X,g(X))$ contains no observations beyond those in $X$. It can change which functions a given model can express readily, how many examples fitting requires and the effect of regularization. Supplying $g(X)$ alone may suppress irrelevant variation or merge cases that still need different predictions. Y. Xu et al. (2020) discuss usable information under computational constraints.

Identify the source of knowledge in external lookups and existing encoders. In a fixed catalog version, an identifier may uniquely determine an attribute set. Supplying the attributes lets the model share information across identifiers, especially new ones with known attributes. If the same identifier has different attributes across requests or versions, the extra context can also supply new observations. For a mapping fitted from other examples or labels, specify the fitting data and how new requests obtain a value.

### 5.2 Match explicit computations to the model's capabilities

Describe the relationship on the scale where the model operates. For generalized linear and generalized additive models, inspect the linear or additive predictor on the link scale. For trees, examine the comparisons available at each split and the permitted path depth. For models that process positions, check whether parameters can be shared across positions for the same relationship.

| Model | Relationships accessible from the original inputs | What to check or supply explicitly |
|---|---|---|
| Unconstrained linear score | Linear combinations of inputs | Products, breakpoints, two-sided deviations and slopes that vary with conditions |
| Additive score with only univariate terms | Separate nonlinear effects of individual variables | Effects that depend on other variables or nonlinear functions of differences |
| Trees with single-column threshold splits, including standard gradient-boosted trees | Intervals of individual variables and conditions combined along paths | Oblique boundaries, ratio thresholds and recurring conditions across cycles, especially with shallow trees, sparse support or extrapolation |
| Distance or similarity methods | Shared behavior of nearby entities under the specified metric | Units, weights, alignment and redundant dimensions change the neighbors. Verify the meaning of distance first. |
| Tabular multilayer perceptron | Linear combinations, nonlinear transformations and multivariate interactions | Sensitivity to scale, heavy tails, redundancy and irrelevant dimensions. Identify thresholds and exceptions requiring exact enforcement. |
| Sequence, set or content models with shared parameters | Recurring local patterns or relationships among members | Missing information on intervals, positions, entity correspondence and valid entries, and any exact constraints |

Consider the signed difference $d=a-b$. With $a$ and $b$ already available, $wd=wa-wb$ lies in the original linear span. The three columns are exactly collinear. Without additional constraints, their individual coefficients have no unique interpretation. Using $d$ alone for this pair imposes equal and opposite coefficients in a linear score. With a penalty on each coefficient, adding a column can change the minimum penalty for the same score and hence the fitted function.

**Axis-aligned trees.** Over a continuous two-dimensional domain, $a-b>c$ has an oblique boundary. With only the original columns, an axis-aligned tree generally needs many rectangular regions to approximate it. Greater depth or more trees can improve the fit but leave few independent examples in local regions. With $d$, one split at $c$ expresses the condition if binning and minimum leaf counts permit it.

For a ratio, check the sign and uncertainty of the denominator first. For a periodic effect, retain a defensible phase or cycle reference. For extrapolation, examine behavior outside the training range. With other inputs fixed, an ensemble of constant-leaf trees gives a constant prediction beyond all split thresholds on a given input coordinate.

**Tabular neural networks.** An affine layer can compute $a-b-c$. A rectified linear unit then gives $\max(a-b-c,0)$. This capacity alone does not establish that a finite sample will reveal the correct boundary. Compare fitting stability before and after scaling, examine errors in typical ranges and tails separately, and remove suspected noise features in groups to assess their influence. Examine heavy tails, irrelevant dimensions and irregular response curves separately (Grinsztajn et al., 2022, McElfresh et al., 2023).

**Separate mandatory decisions from risk estimation.** Implement a mandatory threshold explicitly and test both sides and equality. For a known permissible interval $[l,u]$, consider $\max(l-d,0)$ and $\max(d-u,0)$ so the model can learn risks on either side. Both vanish within the interval. Retain the continuous value if distinctions inside the interval matter.

### 5.3 Count the comparisons from which the model can learn

Measure how often the data reveal the same relationship. For within-entity changes, count entities with comparable earlier and later states. For generalization across entities, count distinct entities observed under similar conditions. For pair effects, examine the number of distinct partners on each side, the overlap in conditions and the expected prevalence of new entities and combinations at prediction.

- If particular pairs recur and differ from other pairs, retain supported pair-specific terms alongside attributes of both participants.
- If combinations are sparse but participants have several partners, use attribute matching or low-dimensional interactions to share information. Factorization machines represent pairwise interactions through shared parameters (Rendle, 2010). An identifier absent from training supplies no individual history on its own.
- When new entities are frequent, prioritize attributes, specifications and relationships observable for those entities. Check for overlap with the ranges in the development data.
- When two factors always vary together, the data lack a comparison that distinguishes their contributions. Use them under the observed joint conditions. Seek additional evidence or narrow the scope for new pairings.

With limited data, established correspondences and comparison rules let entities share a relationship. Crossing all levels of high-cardinality variables can fragment the same relationship into many sparsely supported combinations. Decide which effects merit separate estimates before choosing the level of detail.

### 5.4 Fix well-supported calculations and leave uncertain effects open

Decompose an expert rule into its observations, correspondences, calculation, conditions of use and effect on the prediction. Decide separately which parts to fix.

| Knowledge | What can be fixed | What remains to judge or learn |
|---|---|---|
| Precise definition and verifiable conditions | Unit conversions, entity correspondence and physical or operational identities | Effect on the target and exceptions |
| Known range or stage | Eligible positions, stage boundaries and permitted matches | Position weights, local shapes and combinations |
| Empirical or policy limit | Applicable version, limit and position relative to it | Whether risk changes there and whether the change depends on conditions |
| Approximate mechanism with errors that vary by operating conditions | Approximate calculation and its domain | Preserve the main components and conditions so the model can learn corrections. |

Discard original quantities or force states to share a representation only if the rule holds throughout the intended scope and exceptions can be identified and handled. For monotonicity, interpretability or traceability requirements, examine every path from original values through derived quantities, interactions and postprocessing to the output. Constraining one column alone cannot ensure the property for the complete prediction function.

### 5.5 Combine manual construction, automatic generation and representation learning

Before model selection, establish units, correspondences, availability and necessary distinctions. Preserve the original structure. After model selection, use [§§5.2–5.3](#52-match-explicit-computations-to-the-models-capabilities) to identify relationships worth supplying explicitly. Parts of the same source can warrant different approaches.

**For well-defined content that requires verification**, extract explicit fields with their qualifiers and retain source locations. Distinguish no mention, explicit negation, unreadable content and extraction failure. Check a sample of extracted values against their evidence. A correct final prediction cannot validate intermediate fields.

**For extraction with a large language model or a multimodal model**, evaluate extraction as a separate upstream step. Even prompt formatting can affect results (Sclar et al., 2024).

- Record source version, excerpt or crop, base model and version, prompt template, decoding parameters, output format and parser rules. For exact replay, store the extraction and its evidence. Repeating the same settings may produce different outputs.
- Repeat extraction on source items with verified answers. Measure field disagreement across runs of the same version separately from errors against the reference. After model or prompt changes, compare key fields, reasons for missingness and downstream predictions across versions. Valid format and consistency across runs each leave content accuracy unresolved.
- Include queuing, calls and retries in the end-to-end deadline. Specify when to stop waiting and which inputs to use after parsing fails. For precomputed extractions, verify the version and actual availability time.

**For well-defined operations with many plausible combinations**, use [§4.6](#46-bound-automatic-feature-generation) to restrict the entities and operations. Generate candidates in batches and retain provenance. Where correspondence is partly known, fix the admissible range and preserve enough content to learn local matches. Choosing one match prematurely eliminates alternatives.

**For local patterns that resist enumeration**, retain the original structure for learning or use a frozen pretrained encoder to produce inputs for a conventional model. Check what survives truncation, resizing and aggregation. Compare the original table alone, the table with appended vectors and separate models whose predictions are combined. Concatenation changes dimensionality and the model's search space. If predictions of other models become training inputs, isolate the fitting data as specified in Chapter IX, §§[3](../fitting/exclusions.md#3-generate-out-of-sample-features-within-the-eligible-training-data), [5](../fitting/scores.md#5-use-upstream-model-outputs-as-downstream-features).

For task-specific adaptation, count independent labeled source items, examine the variation they cover and estimate training resources and the scope of recomputation after an upgrade. Check preprocessing, encoder and downstream model together. Equal dimensions do not establish compatibility. Chapter VIII, §§[3–4](../content/extraction.md#3-construct-explicit-features-from-local-structure), [6](../content/alignment.md#6-choose-the-order-of-comparison-pooling-and-combination) covers extraction, encoding and combination. Structured content includes paragraph boundaries and scope in text, spatial relationships in images, and timing and channels in signals. The source need not be tabular.
