# Compare explicit features and frozen representations

Chapter VIII · [§§1–2](units.md) · §§3–4 · [§§5–6](alignment.md) · [§7](delivery.md) · [Sources](delivery.md#references)

## 3. Construct explicit features from local structure

### 3.1 Define local responses by occurrence, intensity, or opportunity

A **response** is the output of a local calculation. It can be a hit indicator, count, measurement, or local vector. Establish its units, direction, and valid range before deciding how to compare positions. If the response also depends on content length, background level, or sampling density, represent the property of interest and the opportunities for a response separately.

**Occurrences and repetitions in text.** Use a presence indicator when a single occurrence matters and counts when repetition matters. To compare content of varying length, compute rates per eligible word, sentence, field, or segment start and retain the corresponding counts of opportunities. If adjacency and order matter, include ordered contiguous sequences and specify whether occurrences can overlap. Equal counts of individual vocabulary terms can conceal different local word orders. Consecutive word pairs, or bigrams, improved some sentiment classification tasks, but other text tasks may need different spans (Wang & Manning, 2012).

To reduce the influence of widespread terms on document comparisons, weight term counts by inverse document frequency. Term frequency reflects occurrences within one item. Inverse document frequency increases as the proportion of documents containing the term in the reference corpus decreases. Decide first whether one document is an entire source item, a field, or a segment. Treating overlapping chunks of one long document as separate documents changes document frequency. Estimate the vocabulary, document frequencies, and cutoffs for rare terms using only the eligible fitting corpus (Manning et al., 2008).

**Local shapes in images.** If the target depends on edge orientation and local contours, accumulate gradient magnitudes by orientation in neighborhoods at a fixed scale, then normalize by local contrast. Distinguish opposite directions if reversing light and dark should change the decision. If absolute contrast matters, also retain intensity before normalization. For a coarse layout, accumulate statistics separately in comparable spatial regions and concatenate the results. Finer partitions are more sensitive to local misalignment (Dalal & Triggs, 2005, and Lazebnik et al., 2006).

**Frequency bands and signal shape.** To describe average power in a frequency band, integrate the power spectral density over that band. For equally spaced frequencies, approximate the integral by multiplying the sum of densities by the frequency spacing and treat boundary frequencies according to the integration rule. Compare a common band supported by the sampling rates. Match window energy normalization and the convention for one-sided or two-sided spectra. When using the fraction of power in each band to describe composition, retain total power as well. Specify what to return if total power is zero or below the reliable measurement range (Welch, 1967, and SciPy, *Welch’s Method*).

An average spectrum describes the typical frequency composition of a recording. If onset, persistence, or the order in which frequency bands become active matters, keep window-level responses. Compute onset times, order across bands, or durations while time positions remain available. Responses to the original series more readily preserve levels. Responses to differences emphasize change. With unequal sampling intervals, a simple difference and a rate of change per unit time measure different quantities.

**Field extraction with a frozen generative model.** When the meaning of a field depends on context or on relationships between images and text, a language or vision-language model can extract values according to a predefined schema. For each field, define meaning, units, allowed values, and handling of negation and uncertainty. Require a supporting text span or image region for each extracted value and map the evidence back to the source item. Both layout complexity and field definitions can affect extraction (Ji et al., 2026).

Store field values and extraction states separately. A well-formed output can still supply the wrong value. Distinguish explicit negation in the source, failure to find evidence, model refusal, interrupted generation, and parsing failure. Treat a missing extraction as evidence of no mention only when the required search is complete and the evidence justifies that conclusion. Keep inferences with no locatable evidence separate from facts directly extracted from the source (OpenAI, *Structured Model Outputs*).

### 3.2 Identify distinct occurrences in a sequence or field of responses

**Decide what to count.** The number of positions above a threshold, the duration or area above it, and the number of distinct events have different units. For proportions or rates, use the corresponding denominator of valid positions, valid duration or area, or exposure during which events could occur. Denser sampling may increase the position count. That alone should leave the event count unchanged. When merging adjacent hits, specify adjacency, the largest gap that can be bridged, minimum duration or extent, and when two touching objects count separately.

Fluctuations near a threshold can split a sustained process into several events. If the task counts entries to and exits from a state, consider distinct entry and exit thresholds and a minimum holding time. For a decision at a given instant, the readings needed to confirm the state must already have arrived. An onset identified retrospectively may precede the confirmation time. Keep both times distinct.

Across chunks, connect local responses belonging to one process in source coordinates before counting events. Continuity across a gap requires additional evidence. For a truncated event, the observed length gives only a lower bound on the full length. Record whether the left and right boundaries are visible. Loss of visibility alone does not establish that the event ended. Interpret the number of peaks as the event count only when each event has one distinguishable peak and each peak corresponds to an event.

### 3.3 Choose summaries that preserve the necessary distinctions

| Property to retain | Quantities to supply directly | Decisions before aggregation |
|---|---|---|
| Typical level and overall size | Mean, median, total, valid length or area | Give equal weight to original positions, units of time or area, or objects? Are the quantities additive? |
| Local intensity and rare responses | Peak, high quantile, amount above threshold | How large was the search region? Did the extreme come from one position or a sustained region? |
| Prevalence and persistence | Proportion of positive responses, longest run, number of distinct events | Specify denominator, threshold, continuity, and gap handling. The proportion is undefined without valid positions |
| Location and order | First and last positions, peak position, relative stage, interval between occurrences | Specify the frame of reference, tie handling, and precision of ordering. Position is undefined without a hit |
| Spatial or hierarchical composition | Shares by region, differences between regions, co-occurrence within or across levels | Are regions comparable across source items? How are objects spanning several regions assigned? |

For one-dimensional convolutional responses, the proportion of positive values, mean position of positive values, and longest positive run reflect prevalence, position, and persistence, respectively. Lo et al. (2026) compared pooling operators and input representations on time series classification datasets from the University of California, Riverside (UCR) archive. The better combinations varied by dataset. Choose according to the property to preserve. For irregularly spaced or interrupted outputs, derive duration from the valid intervals that support a run. Multiplying the number of consecutive points by a nominal hop can misstate it.

## 4. Use frozen pretrained encoders to generate inputs for conventional models

### 4.1 Decide how to use encoder outputs

A frozen encoder generates representations with previously trained parameters. Fit a downstream classifier or regressor separately. Choose the encoder according to the information the final computation needs to extract. Three uses place different requirements on the same vectors.

| Use | Basis for choosing a representation | Output to obtain first |
|---|---|---|
| Inputs for a supervised model | Can the planned model extract the required distinctions from the vectors? | Representation at the prediction unit or fixed-length features constructed from local outputs |
| Direct similarity, distance, or ranking | Do both sides occupy comparable spaces? Do the training objective, roles, and metric suit this comparison? | Vectors after the specified projection, pooling, and normalization |
| Localization, matching, or description of local changes | Do the output spacing and region of dependence distinguish the necessary positions? | Token, image patch, or time frame representations with source coordinates and a mask of valid positions |

A vector useful for classification may be unsuitable for direct interpretation of cosine similarity. Reimers and Gurevych (2019, Tables 1 and 5) found that several sentence representations from the original Bidirectional Encoder Representations from Transformers (BERT) model performed relatively poorly in direct semantic similarity comparisons but were competitive as classification inputs to logistic regression. The Massive Text Embedding Benchmark (MTEB) found no single dominant method across all tasks evaluated at the time (Muennighoff et al., 2023). Consider target language, data source, input length, granularity of outputs, and actual use.

### 4.2 Choose input processing and output extraction together

Treat the released weights, matching processor, input conventions, selected layer, pooling, and normalization as one representation definition. Start with the configuration the provider specifies for the intended use. If any component changes, explain how the new representation differs from the original use and whether existing distance thresholds and cross-source comparisons remain justified.

| Input | Decide before encoding | Distinguish when extracting representations |
|---|---|---|
| Text | Character normalization, tokenizer and vocabulary versions, field separators, task instructions or role prefixes, special tokens, and usable input length | Token vectors, designated summary tokens, sentence or passage vectors, and retrieval projections. The attention mask governs which positions can be read. The pooling mask governs which contribute to the summary |
| Images | Orientation, color space, channel order, pixel range, interpolation for resizing, aspect ratio, cropping, and normalization | Whole-image representation, spatial feature maps, patch vectors, and auxiliary tokens without patch locations. Retain the actual field of view and output grid |
| Signals and audio | Sampling rate, amplitude range, channel mixing, framing, spectral or filtering requirements, and which step performs front-end processing | Frame-level and whole-recording representations and scores for pretrained classes. Retain the time interval, actual context, and valid length for each frame |

**When content exceeds capacity, decide what to keep according to the task.** Measure capacity in the units actually produced by preprocessing. Allow for instructions, special tokens, and necessary context. If decisive information can occur anywhere, prioritize chunking that covers the required region. If the target region is known, crop around it with enough context. Where the budget covers only part of the content, select segments using information available at prediction time. Record the grounds for selection and the unread regions. A processor's default truncation point has no inherent significance for the task.

Conventions vary by model. Multilingual E5 Base distinguishes query and passage prefixes in asymmetric retrieval. It uses the query prefix on both sides for symmetric similarity and when extracting classification features. Its example configuration averages over tokens retained by the mask and then normalizes the vector. Some DINOv2 vision models include register tokens in addition to the whole-image class token and patch tokens. Only patch tokens correspond to positions when reconstructing a spatial grid (intfloat, *Multilingual E5 Base*, and Meta AI, *DINOv2 Model Card*).

Output spacing also differs from the span read for one output. The YAMNet audio front end takes a 25-millisecond analysis window every 10 milliseconds. Each input patch comprises 96 consecutive frames, with a 480-millisecond hop between patches. An unpadded patch needs $95\times10+25=975$ milliseconds of waveform. Judging availability from the start of the patch or its nominal hop overlooks samples still needed on the right (Google, *YAMNet*).

### 4.3 Extract information at the level where it is available

**Choose between a class decision and a general representation.** If a pretrained class matches the required concept, consider its score, retaining its scale and scope of use. If the downstream task must distinguish cases within a pretrained class, prefer representations before the classification head. A pretrained class score cannot be interpreted directly as an outcome probability for a new task.

**For local tasks, retain local outputs first.** When outputs are too widely spaced, the last layer may already have combined locations that must be identified separately. Consider an intermediate layer with finer resolution, explicit features computed at the original resolution, or a different encoder with the required local outputs. Interpolating a coarse grid to the size of the original only increases the number of output positions. The Holistic Evaluation of Audio Representations (HEAR) benchmark assessed whole-recording classification and temporally localized event detection separately because their output granularity requirements differ (Turian et al., 2022).

**For whole items, start with the readout suited to the training objective.** A readout specifies how to obtain final features from encoder outputs. If a whole-item vector was specifically trained for that purpose, use the corresponding readout first. When only local vectors are available, choose pooling according to whether the task needs prevalence, local intensity, or regional composition. The first token of the final layer, the mean of all tokens, and a projected vector have different definitions. Equal dimensions alone cannot justify substituting one for another.

The context for local vectors can extend beyond the region included in the summary. If references or omitted words require surrounding text, jointly encode the permitted context and pool only the target passage. If adjacent passages concern other entities or introduce irrelevant meanings, encode them independently or restrict attention across passages. In passage retrieval, Conti et al. (2025, Table 2 and §5) found that broader context could improve results or degrade them by introducing noise.

### 4.4 Specify what remains frozen

Fixing weights, disabling gradient recording, and selecting inference behavior are three decisions. For ordinary feature extraction, disable training-time dropout and random cropping. Prevent layers that use running statistics accumulated during training from updating them during extraction. Layers defined to compute statistics per example or token still use the current input. If inference depends on statistics of the current batch, a source item's representation may change with other requests. Establish whether this dependency is compatible with the conditions of use (PyTorch, *Autograd Mechanics* and *LayerNorm*).

**Set numerical tolerances according to the consequences for decisions.** Record the inference engine and version, hardware, arithmetic and accumulation precision, quantization configuration, batch size, and padding rules. Switching from single precision to half precision or integer arithmetic can add rounding or quantization error. Even with identical weights, changing batch size or padding length may change the order of floating-point accumulation. If padding also changes indices of valid positions, masks, or the range retained after truncation, resolve the change of input meaning first (NVIDIA, *TensorRT*, and PyTorch, *Numerical Accuracy*).

Use reference outputs for the same source items and specify the maximum allowable deviation for each use. Suppose a similarity threshold $t$ determines whether to accept a match and $\varepsilon$ is a genuine upper bound on the absolute change in score. The decision cannot flip if the original score $s$ satisfies $\lvert s-t\rvert>\varepsilon$. Recompute cases within the boundary band at reference precision if necessary. For nearest-neighbor retrieval, also compare actual selections and rankings. The largest observed deviation in a sample cannot establish a bound for every request.

For generative extraction, also fix the model version, prompt template, field definitions, and decoding settings. Even at temperature zero, implementations using greedy decoding may generate different text when batch size or parallel execution changes. For exact replay, retain the actual extraction and its evidence (Zhang et al., 2026).

Record pretraining data sources, the date ranges for which information is available, and known overlap risks. To reproduce what could have been predicted in the past, use weights and processor versions available at that time. If today's encoder is used to study a future deployment, limit conclusions to that proposed configuration. If the pretraining corpus cannot be verified, state which overlaps remain possible.

Any additional vocabularies, imputation values, normalization parameters, layer combinations, projections, or pooling weights learned on task data are part of the fitted state. Estimate them only from the eligible training data in the current round, then apply them to the corresponding new requests. Selecting an encoder, layer, or chunking scheme using task labels also uses label information. Isolate these choices from final evaluation (scikit-learn, *Common Pitfalls and Recommended Practices*). See Chapter IX, §§[2](../fitting/scope.md#2-identify-which-steps-require-refitting), [3](../fitting/exclusions.md#3-generate-out-of-sample-features-within-the-eligible-training-data) for fitting eligibility and holdouts.
