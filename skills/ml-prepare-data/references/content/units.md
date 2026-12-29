# Choose local units, resolution and boundaries

Chapter VIII · §§1–2 · [§§3–4](extraction.md) · [§§5–6](alignment.md) · [§7](delivery.md) · [Sources](delivery.md#references)

**Decide what the model must distinguish before choosing where to split, align, and summarize the content.** A peak value may suffice if only the presence of a local change matters. If the model also needs to distinguish where the change occurs, how long it lasts, or whether it coincides with another change, retain positions, spans, and correspondences before combining local information.

Structure here includes word order and hierarchy in text, spatial layout in images, the organization of signals in time and frequency, and interpretable relationships between sources. A **source item** is a document, image, or record obtained as one item with its own provenance and version. A **request key** identifies the entity or pair of entities, time, and target scope of a prediction request. If a request requires several separate outputs, a result key distinguishes each one. A single source item can serve many predictions, and a single prediction can depend on many source items. **Pooling** combines multiple local values or vectors into a summary.

## Where to start

| Task | Initial decisions | Sections |
|---|---|---|
| Incorporate text or image features into a table | Which quantities can be extracted directly? When are pretrained vectors needed? Should they be compressed first? | §§[3.1](extraction.md#31-define-local-responses-by-occurrence-intensity-or-opportunity), [4.1](extraction.md#41-decide-how-to-use-encoder-outputs), [7.3](delivery.md#73-combine-features-according-to-the-learner) |
| Process long documents, scans, or multicolumn tables | How can reading order and field provenance be preserved? Does splitting lose information that spans chunks? | §§[2.1](#21-define-the-observation-unit-computational-context-and-output-position-separately), [2.3–2.5](#23-trace-local-results-back-to-the-source-item), [3.1](extraction.md#31-define-local-responses-by-occurrence-intensity-or-opportunity) |
| Locate or count objects in images | Which positions are comparable? How should detections across tiles or scales be merged? | §§[1.2](#12-distinguish-changes-to-remove-from-changes-to-track), [2.2–2.5](#22-choose-scales-from-the-smallest-relevant-difference-and-the-context-needed-to-interpret-it), [3.2](extraction.md#32-identify-distinct-occurrences-in-a-sequence-or-field-of-responses) |
| Process audio or multichannel signals | Which samples can contribute to each output? Which channels, intervals and frequency bands are comparable? | §§[2.2–2.3](#22-choose-scales-from-the-smallest-relevant-difference-and-the-context-needed-to-interpret-it), [3.1](extraction.md#31-define-local-responses-by-occurrence-intensity-or-opportunity), [4.2](extraction.md#42-choose-input-processing-and-output-extraction-together), [5.1](alignment.md#51-establish-the-purpose-of-a-correspondence). For resampling and timing restrictions, see [Chapter VI, §§5.4–5.5](../history/time-scales.md#54-resample-according-to-what-each-grid-point-or-interval-represents). |
| Compare local segments or find correspondences across sources | Which pairs are admissible? Can a unit be reused or left unmatched? Which differences must be computed before pooling? | §§[5.1–5.5](alignment.md#51-establish-the-purpose-of-a-correspondence), [6.1–6.3](alignment.md#61-compare-corresponding-positions-before-deciding-how-to-summarize-them) |
| Deploy or replace a frozen model | How should incomplete inputs, inference errors, and compatibility between historical representations and new queries be handled? | §§[4.4](extraction.md#44-specify-what-remains-frozen), [6.4](alignment.md#64-restrict-coordinatewise-operations-to-comparable-spaces), [7.2](delivery.md#72-define-distinct-outputs-for-missing-content-truncation-and-rejected-matches), [7.4](delivery.md#74-choose-inputs-by-the-information-they-add-and-their-actual-cost) |

## 1. Decide which differences matter for prediction

### 1.1 Choose the granularity of the representation

Identify which parts must contribute jointly to the quantity of interest. If a pattern can be recognized locally and only its presence matters, process each candidate position independently. For order, relative distance, or co-occurrence across sources, bring the relevant parts together in at least one computation, or retain intermediate results sufficient to recover the relationship.

| Distinction needed for prediction | Information to preserve first | When to combine |
|---|---|---|
| Presence or absence | Local hits, decision threshold, and scope of the search | For an event defined by a rule, one hit suffices to establish presence. Establishing absence requires checking all eligible positions. When detection is fallible, distinguish a hit from an actual occurrence |
| One strong response or repeated occurrences | Intensity, event boundaries, number of distinct events, and opportunities to observe them | Merge repeated responses to the same occurrence before counting events or calculating rates |
| Equal totals with different spatial or temporal distributions | Positions, regions, relative order, or spacing | For a coarse layout, summarize within regions that have stable meanings |
| Equal local values with different shapes | Changes between neighbors, direction, run length, turning points, or relationships across scales | Compute quantities describing shape before summarizing them |
| Parts that are individually similar but do not correspond | Common coordinates, admissible local pairs, and differences within pairs | Combine values at comparable positions first. Summarize each side separately if only its overall attributes matter |

Start with explicit features that have a direct interpretation and are available at prediction time. Consider pretrained representations when the same meaning takes many surface forms or recognizing local patterns requires extensive context. The two approaches can coexist. When choosing which to keep, state which cases the added representation distinguishes that the existing inputs cannot.

### 1.2 Distinguish changes to remove from changes to track

**Set limits on the changes to remove.** Correct acquisition shifts by registration within a permitted range when the shifts have no bearing on the target. Where local waveform amplitude is immaterial, remove differences in baseline and scale before comparison. If absolute position, original signal level, or object size also predicts the target, retain the transformation parameters, baseline, amplitude, or original dimensions separately. Treat transformed content as equivalent only within the range where those differences are immaterial.

**Location outputs should move with the source content.** For whole-image classification, features may remain similar after translation. For localization in the source image, a target that moves should produce an output position that follows the same coordinate transformation. The first property is insensitivity to translation. The second makes the displacement recoverable. If cropping removes part of the target, the visible content has changed and the comparison is no longer a pure translation (Lowe, 2004, and Zhang, 2019).

The choice also depends on the **frame of reference**. Rotating each object to its principal orientation permits local shape comparisons but loses pose relative to an external direction. For completed processes of known duration, rescaling time to a fraction of that duration permits comparisons of stage order but removes differences in total duration. For a process still under way, use only progress measures available at the cutoff, such as completed steps or elapsed time relative to a known plan ([Chapter VI, §3.4](../history/windows.md#34-align-cycles-and-progress-using-the-process-clock)). Retain the original coordinates when they also matter. When several reference directions are possible or the origin is uncertain, preserve that uncertainty. A small perturbation should not decide the entire coordinate system.

### 1.3 Restrict the content available before extraction

For each request key, use the input cutoff to identify eligible source versions, fields, regions, and time intervals. Exclude conclusions added after the cutoff, retrospective edits, and annotations generated from the outcome to be predicted. Apply any further restrictions specific to individual required outputs.

If prediction relies on automatic localization for cropping, train the downstream model on localization results generated under comparable conditions. Keep requests for which localization failed. When a localizer learns from labels in the current sample, exclude the training example being localized and related examples requiring isolation from the data used to fit that localizer. Cropping directly from manual annotations conceals localization errors that will occur in deployment.

**Restrictions apply to all context used to compute a feature.** Bidirectional encoding, whole-segment normalization, smoothing, resampling, and registration can make the value at a retained position depend on other positions. Exclude unavailable content before these operations. Masking prohibited positions only during final pooling cannot remove information already transmitted to other positions. At the input cutoff, replace centered windows requiring future samples with an available one-sided range, defer the output if permitted, or mark the position as temporarily unavailable for computation.

Check whether a feature mainly reflects how the data were produced. Annotation wording, template versions, image borders, and acquisition equipment may vary with the labels. In natural language inference, wording patterns introduced during annotation helped predict some labels from just the hypothesis in a premise–hypothesis pair (Gururangan et al., 2018). If source identity or one side alone yields high performance, investigate whether the model draws on durable predictive evidence or incidental traces of annotation and collection.

## 2. Choose local units, scales, and boundaries

### 2.1 Define the observation unit, computational context, and output position separately

The **observation unit** defines one occurrence or measurement. The **computational context** comprises everything needed to obtain the value. The **output position** identifies the part of the source item the value describes. Splitting content into chunks organizes the computation. Chunk length, observation unit length, and spacing between outputs can all differ.

| Content | How to choose local units | Boundaries to specify |
|---|---|---|
| Text and documents with layout | Character fragments for spelling or coding patterns, ordered word groups for fixed expressions, sentences, passages, or fields for conditions and scope, and pages, regions, and reading order for layout | Decide whether combinations can span sentences, fields, or columns. Line breaks may reflect typesetting alone. Text adjacent across columns need not be consecutive |
| Images and spatial measurements | Neighborhoods for texture, regions for shape, and distinct objects for counts. Use physical scale when dimensions have operational meaning | Distinguish the field of view, occlusion, object boundaries, and computational tile edges. Use consistent rules to assign an object spanning several tiles |
| Audio and sensor signals | Choose windows by required duration, frequency band, or number of cycles. Specify synchronization accuracy for joint decisions across channels | Decide whether windows may cross gaps, device restarts, or changes in operating conditions. Joining the two ends of a gap can create a spurious continuous waveform |
| Hierarchical content | Locate units in their original hierarchy. Decide which relationships to retain among peers, parents and children, or neighboring units | Pages, paragraphs, tables, rows, columns, and tracks have different boundaries. Preserve the necessary hierarchy and coordinates when flattening |

Boundaries inferred from content can also be wrong. If segmentation or localization misses a unit, averaging only the units found changes the population described. Retain unlocalized regions when the result must describe the whole item. For quantities near boundaries, specify whether membership requires the center to fall inside, the whole unit to be contained, any intersection, or allocation in proportion to overlap. An area or duration fraction is appropriate when membership itself is defined by that fraction. Allocating an actual total in this way also requires evidence of approximately uniform contribution density. With known nonuniform density, accumulate the actual contribution over the intersection.

### 2.2 Choose scales from the smallest relevant difference and the context needed to interpret it

Identify the shortest span, smallest size, or finest interval that can change a decision. Then determine the larger region needed to interpret that local phenomenon. The former constrains resolution and output spacing. The latter determines how much context to read. If the scales differ greatly, extract local responses at a fine scale and add broader context or regional information. Search across scales if pattern size or speed varies substantially. If scale itself matters, retain the scale of the best response. Before counting occurrences, consolidate repeated detections of the same phenomenon across scales.

**Decide which details can be lost before reducing resolution.** For images or signals sampled on a regular grid, limit the frequency band to suit the new sampling rate before downsampling. This reduces aliasing, where high frequencies appear as lower ones. If the removed narrow peaks, fine lines, or high-frequency energy matter, extract those quantities at the original resolution or retain a higher-resolution branch. Interpolation onto a finer grid cannot recover detail missing at acquisition. Antialiasing can improve the stability of some convolutional networks under small translations without guaranteeing exact invariance (Zhang, 2019, and SciPy, *Polyphase Resampling*).

**Choose window length, window shape, and hop size separately for signals.** Longer observation windows help resolve nearby stationary frequencies but more readily mix adjacent stages. Window shape affects spectral leakage and how strongly a large component masks a weaker neighbor. Hop size determines the time between successive outputs. A shorter hop leaves the duration required for one estimate unchanged. Zero padding makes the frequency grid denser without improving the resolving power supplied by the actual observations (Harris, 1978, and MathWorks, *Amplitude Estimation and Zero Padding*).

### 2.3 Trace local results back to the source item

Record the source identifier and version, coordinate units, origin, direction, and endpoint convention. After a series of transformations, retain a mapping from final positions to original regions. Merging, deletion, interpolation, and resampling can link one output to several inputs. Where no unique position can be recovered, report the region supporting the value and the localization precision.

- **Text.** Distinguish byte offsets, character positions, and token indices. Maintain their correspondence through normalization, markup removal, and tokenization. Inserted control tokens have no source position. A merged token may span a stretch of the original text (Hugging Face, *Tokenizers*).
- **Images.** Specify whether coordinates refer to the pixel array in the file or the image after rotation or reflection according to the Exchangeable Image File Format (Exif) orientation tag. If the decoder has already applied the orientation, transform only annotations based on the original pixel array. Boxes drawn on the oriented image already use the new coordinates. Retain crop rectangles, scale factors, padding boundaries, grid origins, and strides. A patch center identifies the position alone. It cannot determine the full region on which the computation depends (Pillow, *ImageOps*).
- **Signals.** Retain the original clock, sampling rate, time shifts from filtering or resampling, output timestamps, and intervals on which outputs depend. Correct for clock offset and drift across devices. Two values with identical timestamps but different intervals of coverage may measure different processes.

**Record parsing quality by field.** Optical character recognition (OCR) may drop a decimal point. Layout reconstruction may join adjacent columns into one field. Word boundaries from automatic speech recognition (ASR) also have localization errors. Even when the file is read in full, those errors propagate to explicit features and encoder inputs (Mieskes & Schmunk, 2019, and Google Cloud, *WordInfo*).

Keep the parser version, page and region or audio interval, available confidence scores, and anomaly flags. If a number is legible but its column is uncertain, keep the original text and candidate locations. Defer numerical operations that depend on the assignment. Assess critical fields individually, since page-level average confidence may conceal errors in them. Mark confidence as unknown if the parser supplies none.

### 2.4 Measure coverage in the units the task requires

Let $D$ be the region of the source item that the task requires observing. Let $V_k$ be the source region for which chunk $k$ actually produces acceptable local results. Let $\mu$ measure count, duration, or area according to the question. If $0<\mu(D)<\infty$, positional coverage is

$$
C_{\mathrm{pos}}=\frac{\mu\!\left(D\cap\bigcup_k V_k\right)}{\mu(D)}.
$$

The union avoids counting overlaps more than once. Set eligibility conditions in the required units. Positions used only as context supply no local result of their own. Padding, reflection, and copies of context from elsewhere do not extend the observed region. Acquisition, actual reading by the algorithm, and production of valid outputs are three distinct stages. Retain the relevant scope of each stage that can limit prediction.

If the denominator is unknown, report the absolute extent covered and explain why the denominator is unknown. Coverage is undefined when there are no positions to check. For tasks requiring continuous observation, also report the longest gap or the locations of uncovered intervals. Equal overall coverage can leave very different usable spans.

**For contiguous patterns, count eligible starting positions in the denominator.** For a pattern of length $m$, a start is covered only if a single local computation can use all $m$ units together or retained boundary information permits recovery across chunks. The natural boundaries of the task determine eligible starts. Keep starts missed because of chunking in the denominator.

Take a continuous record of length 8 and process positions 1–4 and 5–8 independently. All positions are read. A segment of length 3 has six eligible starts, but only 1, 2, 5, and 6 yield complete segments in a single chunk. Positional coverage is 100% and segment coverage is only 4/6.

In general, if each chunk has length $L$, $1\le m\le L$, and every complete segment in the chunk participates, one chunk covers $L-m+1$ consecutive starts. Provided both ends are covered and successive chunk starts are at most $L-m+1$ units apart, chunking misses no segment of that length. This guarantees only that each segment can be read intact. If context on either side is also required, include it in the span and handle the two ends according to the actual boundary rules.

### 2.5 Separate overlapping reads from repeated contributions

When boundary context is needed, let adjacent chunks overlap in what they read while each supplies results only for its own valid region. If multiple chunks produce results for one position, choose one result or specify how to combine the estimates before computing statistics for the source item.

Suppose each original position should contribute once, all chunk estimates $r_k(u)$ for position $u$ refer to the same quantity on comparable scales, and linear averaging is meaningful. Use nonnegative weights to combine them as

$$
r(u)=\sum_{k\in K(u)} a_k(u)r_k(u),\qquad
\sum_{k\in K(u)}a_k(u)=1,
$$

where $K(u)$ includes only chunks that provide an acceptable estimate for $u$. Select a single result with sufficient context or assign weights by reliability. Keep positions with no acceptable estimate missing. If the target itself is the mean response of a randomly sampled window, the window is the unit of contribution. The same original position may then contribute through several windows.

**Identify the output type first.** Real values in common units and vectors in a common coordinate space can be combined under the preceding conditions. Probability estimates for one event also need comparable calibration evidence. The combination need not remain calibrated. Use voting for category labels or select one chunk according to context. Avoid averaging uncalibrated raw scores meaningful only as within-chunk rankings. Resolve ambiguous signs by adopting a common orientation. Combine phases circularly to avoid averaging angles near opposite ends of a cycle to a direction on the far side of the circle.

Map detection boxes back to common coordinates and use classes and spatial relationships to identify boxes that may represent one object. When a single candidate should survive, nonmaximum suppression (NMS) can remove duplicate boxes. When several boxes estimate the boundaries of the same object, use weighted fusion within that group if appropriate. If neighboring objects can overlap, overlap alone cannot justify merging them (Solovyev et al., 2021).

Weights summing to one control repeated contributions alone. The same position may yield different values because its context varies between chunks. In a convolutional network with a fixed, finite receptive field, reproducing whole-image outputs by tiling requires the full context for each output, aligned sampling grids, and consistent boundary handling (Majurski & Bajcsy, 2021, §§3–4). Global attention, normalization statistics reestimated within each tile, or reset position indices can break equivalence. Studies of long-document classification also show that the effects of chunk length and overlap vary across datasets (Dai et al., 2022, §5.2).
