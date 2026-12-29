# Trace what the predictor received

Chapter XI · §§1–2 · [§3](comparison.md) · [§§4–5](reuse.md) · [§§6–7](updates.md) · [Sources](updates.md#references)

**Before reusing a result, specify what the current request should receive.** A window count can change as old records expire even if the entity has no new records. Conversely, a new model may be able to use every previously computed feature. Reuse depends on what the new request requires and whether the conditions underlying the existing result still hold.

A **prediction request** specifies the target entity, prediction time and scope of the target. The **request key** is the set of fields that uniquely identifies that request. A request may require separate predictions for several candidates. A **result key** identifies one required output, including the candidate's identity where applicable. A timeout may lead to several **execution attempts** for the same request. Record the attempts and their order separately from the result keys. See [Chapter II, §§2.1–2.3](../examples/requests.md#21-define-a-result-key-for-each-required-output) for the roster of required outputs.

The **input cutoff** is the latest time at which information may become available for this prediction. **Fitted state** includes parameters, mappings, projections and models learned from data. **Runtime state** includes histories, window statistics and processing progress maintained as requests arrive, events occur or time advances.

The **values received by the model** are the inputs it actually reads. After a feature service responds, the caller may impute missing values, reorder fields or convert types. If the model incorporates preprocessing, distinguish the raw fields at its service interface from the final representation the predictor reads. Specify where each value was recorded.

## Where to start

| Task | First decision | Sections |
|---|---|---|
| Reproduce inputs to a past prediction | What evidence identifies what was available, what was selected and what the model received? | [§§1.1–1.4](#11-decide-which-result-to-reproduce) |
| Supply fitted transformations to a prediction service | How do rows and columns align? What do categories and missing values mean? What precision is required and which operations does the model perform internally? | [§§2.1–2.4](#21-align-requests-and-output-positions-before-batching) |
| Investigate a discrepancy between training and prediction | Which requests can be paired, which differences are intentional and where does the first difference arise? | [§§3.1–3.4](comparison.md#31-choose-a-comparison-before-deciding-whether-values-should-agree) |
| Choose between precomputation, caching and computation on demand | Which requests can share results? How fresh must they be, which dependencies can change and how much work would reuse save? | [§§4.1–4.4](reuse.md#41-locate-the-first-step-that-distinguishes-requests) |
| Handle late arrivals, revisions, deletions or rule changes | Which entities and periods are affected? Which state can be corrected and which must be rebuilt? | [§§5.1–5.4](reuse.md#51-determine-where-and-when-a-change-applies) |
| Backfill history while accepting new records | How should processing progress, version order, retries and recovery be coordinated? When can readers switch? | [§§6.1–6.4](updates.md#61-align-the-inputs-received-and-how-time-advances) |
| Change versions or handle upstream failures | Which versions work together, which fallbacks are allowed and when can normal service resume? | [§§7.1–7.4](updates.md#71-determine-which-components-must-be-used-together) |

## 1. Trace model inputs to the computation that produced them

### 1.1 Decide which result to reproduce

| Question | Conditions to hold fixed | What the evidence establishes |
|---|---|---|
| What did the model actually receive? | Request, execution attempt, branch ultimately used, values and state at the model input | A complete record establishes what the model received. Partial records support conclusions only about the fields retained. |
| What should the model have received under the rules then in force? | Versions available then, active rules, fitted and runtime state, and execution conditions that could affect the result | Comparison with the recorded inputs can reveal discrepancies at the time. Without records of timeouts or partial responses, only the normal path may be reproducible. |
| What would a new design produce for historical requests? | Each original input cutoff and the new design's eligible fitting data, transformations and update schedule | Use the results as training or evaluation inputs for the new design. Store them separately so they remain distinguishable from the historical version. |
| What would the statistics show after incorporating later corrections? | Corrected versions, periods of applicability and purpose of recomputation | Revise current estimates or investigate errors. The corrected facts may have been unavailable for requests made before the correction. |

**Establish the actual and expected inputs independently.** If both paths read the same erroneous aggregate table, agreement on every row establishes only that the reads agree. To check the aggregate itself, reconstruct it from eligible records under the specified definition or choose requests whose expected results can be established independently. Zinkevich (rules 29 and 31) recommends logging the features used at prediction, particularly when joined tables can change. Zanoyan and Raprolu (2024) describe backfilling features by the keys and timestamps of online requests and comparing them with the values actually retrieved.

### 1.2 Distinguish the input cutoff, the effective time of state and the actual read time

To reconstruct a fact, first identify the entity and period it describes. Then determine which version was available by the specified cutoff. Temporal databases distinguish **valid time**, when a fact applies, from **transaction time**, when the database records the corresponding version. After transfer between systems, the prediction service may first be able to read that version even later (Jensen & Snodgrass, 1999).

| Time or progress to retain | What it establishes |
|---|---|
| Instant or interval for which the fact applies | Does it fall in the target period? Should attribution follow the relationship then or now? |
| Order in which the source accepted revisions and first availability of each version to the prediction service | Which version was visible by the cutoff? Can a later correction enter this input? |
| Data covered by a snapshot and its publication and withdrawal times | How far does coverage extend? When can the snapshot be selected and when must reads stop? |
| Fitting cutoff and effective interval of the fitted state | Which data influenced the parameters and which parameter set should this computation load? |
| Request's input cutoff, actual read time and delivery time | Did a queued or retried computation retrieve information that became visible only after the cutoff? |

**A snapshot covers data through 10:00 but first becomes readable at 10:08.** Suppose the original input cutoff was 10:05. A retry at 10:09 under the same request key cannot use that snapshot. If the previous version has expired, apply the specified fallback. If a new decision is required at 10:09, with a new request key and a cutoff of 10:09, that snapshot is eligible under the new cutoff. Determine whether there was a new prediction decision. A request identifier or elapsed time between calls alone cannot settle the question.

Sources need not update at the same frequency. If several inputs must describe one settlement or one cohort of members, use a shared batch or an explicit correspondence between versions. For independently updated inputs, record data coverage and availability times separately. If the task requires a joint state at one instant, individual freshness checks cannot establish that all inputs were ever valid simultaneously.

### 1.3 Record the dependencies that determine a result

Data provenance explains both where a value came from and why a record contributed to the result (Buneman et al., 2001). Store stable definitions, versions shared across an execution and request-specific choices separately. This avoids copying the entire configuration into each row.

| Level | Minimum information needed for reconstruction |
|---|---|
| Computation definition | Input units and granularity, filtering and sorting rules, window endpoints, tie handling, missing-value policy, precision, and the outputs and dependencies of each step |
| Fit, release or batch computation | Actual source snapshots or ranges of changes, transformation implementations and configurations, fitted state, execution environment, output locations and compatible model versions |
| Request | Request key, result keys and candidates, cutoff, versions chosen, actual coverage, lookup hits or fallback paths, execution outcomes and the attempt ultimately used |

**Record the path actually taken.** The same query can return different content depending on permissions, routing, available shards or upstream state. Record the dependencies selected and enough information to explain each branch. For external services, dynamic vocabularies and tables updated in place, an address and query text usually cannot recover the historical content. Use immutable snapshots, replayable change logs or, where permitted, the actual responses (Xin et al., 2021, TensorFlow, *ML Metadata*).

Record **which future additions could change the result**. A query with no matches still depends on the key, time range, eligibility criteria and coverage of the search. One new qualifying record can change that empty result. A list of previous matches alone cannot identify the requests that now need updating.

### 1.4 Specify the precision and limits of historical replay

When each value must be reproduced exactly, preserve its original representation where the model reads it or retain enough information to reconstruct it uniquely. For computations sensitive to sampling, approximate retrieval, external responses or parallel execution order, determine which sources of variation can affect the output. Fixing a random seed alone may fail to recover values when the candidate order, library version or hardware changes.

**Use one sampling decision per request when pairing observations across stages.** Sample at entry and propagate the inclusion flag with the request key through feature computation, model serving and subsequent label linkage. If stages must decide independently, agree on the request key encoding, deterministic hash function, seed and sampling threshold. Record retries as distinct attempts while retaining the original sampling decision. The OpenTelemetry specification on consistent probability sampling describes how stages can share a basis for sampling.

Trace requests from entry through delivery or failure. Distinguish logs that were not retained, labels that have yet to arrive and outcomes that are unobservable. Keeping only requests with final labels can omit cases for which the current decision precludes observation (Breck et al., 2019).

Report any additional sample of anomalous requests separately if appropriate. To combine it with the regular sample when estimating a population proportion, first deduplicate by request key. Weight each request by the reciprocal of its probability of being selected at least once. Determine that probability from both sampling rules and their overlap. Weighting cannot recover requests with zero probability of selection (Zinkevich, rule 30).

For high-dimensional vectors read repeatedly, log a reference to an immutable object version and the vector's location to avoid copying it on each read. The reference must remain resolvable throughout the required replay period. Record any subsequent truncation, reordering or quantization and the corresponding parameters. Where references cannot reconstruct the model inputs, store the permitted values directly for sampled requests.

Original values, version identifiers and content digests support different conclusions. With consistent serialization, a digest can help detect changes but cannot recover a lost input. Retain data only for authorized uses and periods. If only summaries remain, version references no longer resolve or some records have been removed as required, specify how far replay is still possible and which historical results can no longer be verified.

## 2. Preserve the meaning and layout of model inputs

### 2.1 Align requests and output positions before batching

Before assembling a batch, specify how many rows each request key should produce, which candidate each row represents and how to map each result back to the original request. When expanding a row into multiple items, retain the parent key, each item's local identity and its position in the request. If only some candidates have results, mark the others as missing or failed in their original positions. Sorting, partitioning and asynchronous responses can all change the order. The position of a returned row is therefore an unreliable guide to its position in the request.

When an entity recurs, compare the input cutoffs, target periods and current contexts of the requests. If a shared read is permitted, retain the mapping from that result to each request. When retries yield multiple responses, identify which one was used. Treating those responses as independent predictions changes both the feature distribution and the weights that examples receive in subsequent training.

### 2.2 Match the representation to how the model reads it

Use what the predictor actually received during final training to document the mapping from source fields to final positions. At delivery, compare the assembled inputs against the model's declared names, order, types and shapes. For a model that performs transformations internally, check the raw fields required at the interface and the transformed inputs separately (TensorFlow, *SignatureDefs*). Suspend use of the combination or switch to an authorized fallback if positions are misaligned, names are duplicated or required fields are absent and the discrepancy remains unexplained.

For access by name, specify permitted aliases and how to handle optional fields, duplicate names and extra fields. For positional access, fix the order after selection, encoding and concatenation. The order of transformations can determine the order of expanded columns independently of their physical order in the source table (scikit-learn, *ColumnTransformer*).

| Input | Distinctions to preserve | Changes that can go undetected |
|---|---|---|
| Numbers and identifiers | Units, scale, sign, precision, valid range and original identifier type | Lower-precision floating-point conversion merges adjacent large integers. Integer conversion truncates small values. |
| Categories and tokens | Vocabulary, assigned codes, reserved codes, treatment of unseen and missing values, reference category | Independent coding by batch assigns the same integer to different categories. |
| Sequences, chunks and vectors | Axis meanings and order, valid length, positions, masks, truncation direction and output layer | Dimensions agree despite changes in time direction, channels or valid positions. |
| Sparse and dense inputs | Distinct meanings of unstored entries, explicit zeros and missing values, and rules for combining duplicate coordinates | Conversion fills unstored entries with zeros that participate in tree splits. |
| Low-precision and compressed inputs | Numeric type, scale factors, zero points, quantization axis, codebook and decoding rules | With different parameters, identical array dimensions and bytes can represent different quantities. |

Interpret category codes or quantized arrays using the mapping that produced them. Then determine whether conversion to the required representation is possible. Renaming a column or changing its type cannot recover categories or values merged by an earlier representation. In linear quantization to integers, scale factors and zero points may be specified per tensor or along a given axis. Matching shapes alone cannot establish that the mappings agree (Open Neural Network Exchange, *QuantizeLinear*).

### 2.3 Preserve relevant missingness states during storage and transmission

For a known distinction, send matched requests through the training and prediction paths. Change only the relevant state. Check values, stored positions and observation indicators before and after conversion and at the receiving interface. If both states lose their last distinguishing value, the predictor cannot recover it. If the first loss is unclear, [trace the intermediate transformations](../transforms/matrix.md#31-use-pairs-of-inputs-to-locate-the-first-loss-of-information).

List the states the model must distinguish, then identify where each distinction could disappear. A confirmed zero, no eligible members, missing member values, a field never requested, a timeout and an access denial can support different conclusions. A design may assign the same substitute value to several states. Retain the reason whenever later fallback, updates or diagnosis depend on it. See Chapter III, §§[2](../observations/quality.md#2-apply-shared-rules-according-to-how-inputs-are-produced-and-used), [4](../observations/missingness.md#4-distinguish-missing-values-inapplicability-and-unresolved-states) for choosing which distinctions to expose to the model.

- **Transmission.** A Protocol Buffers scalar field with implicit presence may omit a default value from its serialized representation. If the receiver must distinguish an explicit zero from an absent field, record presence explicitly or transmit a separate status (Protocol Buffers, *Field Presence*).
- **Encoding.** If one-hot encoding drops the reference category and represents unseen categories with all zeros, those states coincide in that field's output. To distinguish them, retain the relevant category or add an indicator the model has learned to use (scikit-learn, *OneHotEncoder*).
- **Reading.** XGBoost treats unstored sparse entries as missing in tree models and as zero in linear models. If zero is valid, filling unstored positions with zeros during conversion to a dense array can change the branch taken by a tree (XGBoost, *Frequently Asked Questions*). Specify conversion rules for the actual learner and its missing-value marker.

If imputation maps a distinct state to an ordinary numeric value, create any required indicators before imputation. Deliver failure reasons used only for operational diagnosis separately from model inputs. Model inputs must be knowable at prediction time and provided under the same definitions during training.

### 2.4 Assign responsibility for each transformation

List the operations already performed before inputs reach the model and those that the model performs internally. Check unit conversion, imputation, standardization, vocabulary lookup and vector normalization in particular. If the exported preprocessing already includes standardization, the caller should provide values on the scale that step expects. Supplying standardized arrays applies the transformation twice.

Where rules can be shared, generate training and prediction computations from a common definition. TensorFlow Transform applies learned preprocessing both in training and in the exported prediction procedure. OpenMLDB uses a common mechanism for generating query plans for offline and online feature computation (TensorFlow, *Data preprocessing for ML*, Zhou et al., 2025). Shared definitions reduce opportunities for two implementations to diverge. Verify input versions, execution parameters and the data actually read on each path.

If different engines are necessary, specify defaults that can change meaning. These include timestamp units and time zones, null handling in comparisons and grouping, integer division, overflow, string normalization, tie order and duplicate-key handling. When an operation on one example depends on others in its batch, determine whether the task permits that dependence. If requests must be independent, changing batch order or adding unrelated rows should leave the evidence for the request unchanged.
