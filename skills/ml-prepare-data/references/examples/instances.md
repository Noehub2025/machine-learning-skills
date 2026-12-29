# Expand records and preserve correspondence

Chapter II · [§§1–2](requests.md) · [§§3–4](identity.md) · §5 · [§6](labels.md) · [§7](coverage.md) · [Sources](coverage.md#references)

## 5. Construct derived instances and preserve their correspondence

### 5.1 Decide whether to combine or expand records by the unit of delivery

Identify the final result to deliver, then organize intermediate data as the model requires. When a result depends only on a specified aggregate, verify identity and membership before combining records. When the distribution, order, relationships, or local positions of members matter too, retain the detail needed to express those distinctions. After expansion, record the source of each instance, the outputs it supports, and whether it has a prediction target and label of its own.

| Delivery requirement | Possible organization | Correspondence to preserve |
|---|---|---|
| One overall result | Combine summaries, a set, a sequence, or several input segments in one prediction. | Membership scope, empty-set status, combination order, and weights |
| One result per member | Expand by member or produce multiple outputs with designated positions. | Parent key, member key, role, original position, and validity indicator |
| Local positions within a source item | Process in blocks, map local results back to the source, and merge them. | Source version, valid regions, coordinate transformations, and rules for resolving overlaps |
| Relative comparisons within a request | Keep the candidate group or generate eligible pairs. | Group key, candidate provenance, left and right roles, and comparison eligibility |

When padding to a fixed length, record the number of real members, valid input positions, and positions eligible for supervision separately. Padding must remain distinguishable even when its value equals a legitimate reading. Keep parents that yield no instances on the roster. Distinguish an empty set, insufficient length, removal of every member by filtering, and processing failure.

Before truncation, specify which end to retain, the ordering criterion, and how to handle ties. If the cutoff crosses a group of tied scores and the tied members must stay together, keep the entire group or adjust capacity. If capacity is fixed and any tied member may be selected, use a stable secondary key to assign unique positions. Record excluded members and check whether the fixed ordering consistently excludes a particular class of entities. When the task requires actual chronology, verify it under [§3.3](identity.md#33-recover-the-versions-actually-available-before-assigning-observations). Identifiers alone cannot supply missing facts.

### 5.2 Verify segment coverage using the union of valid intervals

Before windowing continuous data, divide the source at boundaries no window may cross, such as changes of entity, acquisition restarts, session endings, or interruptions defined by the task. When windows jointly support a single prediction, adding windows leaves the number of required outputs unchanged but can change coverage, weights in overlaps, and the overall prediction. If every window end triggers a new prediction, apply the input cutoff and align labels independently at each time.

Suppose a continuous valid segment has length $T$, a window has length $w>0$, and the stride is $s>0$, all in the same units. Starting at the beginning of the segment, take equally spaced windows and keep only complete ones. The expected number is

$$
N=\max\left(0,1+\left\lfloor\frac{T-w}{s}\right\rfloor\right).
$$

Let $D$ be the region that should be covered and $I_j$ the valid region of window $j$ drawn from the source. Examine $D\setminus\bigcup_j I_j$ for omissions, then count how many windows cover each position to find repeated coverage. Summing window lengths counts overlaps repeatedly, and padding provides no real coverage. For discrete samples, check the actual points or sampling intervals. Elapsed time between the first and last samples cannot establish continuity.

A complete 12-second signal cut into 5-second windows with a 2-second stride yields four windows. Their lengths sum to 20 seconds, yet the valid union is only $[0,11)$. The last second never reaches the model. If the task requires full coverage, add a window aligned with the end or retain a short final segment with validity indicators, then check contributions in the overlaps again. When the stride exceeds the window length, also check for interior gaps. Adding a final window cannot generally repair those gaps.

If the model produces reliable outputs only in the center of a window, recalculate coverage using just the subintervals where outputs are permitted. Reading a position as input does not establish that it received a result. To detect targets that span boundaries, also verify that at least one instance contains the necessary context or that merging across segments can recover the target.

### 5.3 Preserve a mapping from local positions back to the source

Specify the reference frame before transforming content. At each step, record the input version, position units, endpoint conventions, and valid regions. For irreversible changes such as deletion, merging, or reordering, save a position mapping or the original spans. Final length and scale alone seldom suffice to reconstruct deleted material.

- **Text.** Distinguish bytes, characters, tokens, and positions on a page. After normalization, whitespace compression, tokenization, and truncation, a token may correspond to a span of source text, and several positions may have merged. Map tokens to original spans and mark special positions with no source counterpart. Retrieve the original passage to verify the mapping. Comparing start and end indices alone is insufficient.
- **Images.** For a crop followed by resizing and padding, exclude padding first. With proportional scaling in continuous boundary coordinates, subtract the padding offset, divide by the scale factor on each axis, and add back the crop origin, in that order. For pixel-center or corner alignment, invert the actual transformation and check edge points and rounding errors. Mark targets that are only partially retained as truncated.
- **Time segments.** Keep the original start, sampling times, and the mapping for speed changes or resampling. Locate irregular samples by their actual times. After concatenating segments across an interruption, locally adjacent points can be far apart on the original timeline.

Test round trips at the start and end of the source, split boundaries, overlaps, and truncated regions. Reversible portions should return to their original positions within the specified tolerance. If a local position can be traced back only to a range, deliver that range. When an annotation falls outside the current segment, distinguish a target elsewhere, a target cut by the boundary, a region that has yet to be examined, and a mapping error. Assign a local negative only when the annotation rules support it.

### 5.4 Define the candidate group before generating pairs

Here, candidates are entities eligible for scoring or ranking within one prediction request. Define the scope of comparison, candidate eligibility, left and right roles, and permitted reuse counts. The same entity can face different candidate sets, available information, and relative positions across requests. Keep each request's group separate. If the system first selects a subset of all eligible entities for scoring, retain the selection pool and the chosen list. Then record filtering, scoring, display, and feedback at their respective steps.

For a group of $n$ distinct members in which any two members may be compared, excluding self-pairs yields $n(n-1)/2$ unordered pairs or $n(n-1)$ ordered pairs. Recount eligible relationships if comparisons are allowed only across different grades or one side must play a specified role. When adding a reversed copy of a pair, check whether the label should reverse and whether the copy changes the group's training weight. Requests with zero or one candidate may yield no comparable pairs. Check whether they still require delivery of an empty set or a single result.

Feedback takes its meaning from the steps a candidate went through. To construct preference pairs from clicks, record exposure, position, the feedback waiting period, and the range of choices available to the previous policy. First decide whether the prediction target is an observable action or the underlying preference (Saito et al., 2020).

| Sampling source | What the evidence establishes | Treatment in training and review |
|---|---|---|
| Verified negatives | The target rules establish a negative. For instance, a confirmed impression with complete tracking and no click within the window received no click. | Verified negatives may be downsampled. A lack of clicks alone cannot establish irrelevance. |
| Candidates without observed interactions | No positive feedback was observed. Candidates may never have been shown, records may be missing, or some positives may remain unidentified. | If training provisionally treats them as negatives, identify them separately as “pseudo-negatives.” Keep their original label status as unlabeled and separate them from verified negatives. |

When only positives are confirmed and the other entities have unknown class, the setting is **positive and unlabeled (PU) learning**. Record the scope of the unlabeled pool, exposure mechanism, sampling time, and whether sampling depends on popularity or difficulty. Sampling by popularity changes the mix of candidates. Even with known selection probabilities, weighting can adjust only for that sampling step. It cannot restore missing exposure or identify latent positives (Bekker & Davis, 2018).

### 5.5 Account for instance weights, inclusion probabilities, and probability correction

**Choose the unit of weighting first.** Suppose there are $M>0$ parents, each with $n_i>0$ instances eligible for supervision. Each instance belongs to just one parent and contributes once. Let $\ell_{ij}$ be the loss on instance $j$ of parent $i$. Equal weights per instance and equal weights per parent give, respectively,

$$
L_{\text{instance}}=\frac{\sum_{i=1}^{M}\sum_{j=1}^{n_i}\ell_{ij}}{\sum_{i=1}^{M}n_i},
\qquad
L_{\text{parent}}=\frac{1}{M}\sum_{i=1}^{M}\frac{1}{n_i}\sum_{j=1}^{n_i}\ell_{ij}.
$$

Both formulas require a well-defined local loss. If the label holds only for the whole, copying it to every segment and dividing the contribution by the number of segments still fails to supervise the overall prediction. Combine instances under the task rules before computing the overall loss, or retain the group label. Count parents with no eligible instances separately. Their mean loss is undefined.

When an instance supports several parents, specify the target on each link. For equal parent weights, normalize separately within each parent to which the instance contributes. For equal weights per original instance, distribute that instance's total weight across its links and check that the allocations sum to the intended weight for each instance. Report counts of parents, distinct instances, and contribution links separately. Multiple contributions from a shared instance do not constitute independent evidence.

**Distinguish the populations before and after sampling.** Keep three lists covering all required outputs, those eligible for the specified supervision, and those actually sampled. At each level, record counts and reasons for exclusion by source, period, and sampling unit. If sampling unlabeled entities as well, record their sampling pool separately under [§5.4](#54-define-the-candidate-group-before-generating-pairs) and keep them outside the population with confirmed labels.

Let $\pi_i$ be the probability that sampling unit $i$ appears in the sample at least once. If the procedure samples requests and then candidates within selected requests, and this is a candidate's only route into the sample, multiply the request's inclusion probability by the candidate's conditional inclusion probability given that request. With several routes, calculate the probability of inclusion by at least one route. Adding the probabilities directly would double-count overlaps.

Estimating the original population total with design weights $1/\pi_i$ requires a known, positive inclusion probability for each unit in the target population (Statistics Canada, “Weighting”). When sampling favors hard cases, the fraction retained within a stratum may not represent every unit's probability. Weighting alone cannot represent units with no chance of inclusion. Count each sampled unit once when estimating a total with these weights. If repeated draws of a unit all contribute, derive weights for the design that governs each draw. Applying the same inclusion weight repeatedly would miscount the unit.

**Make the sample reproducible.** Decide whether to sample groups or individual items and choose a stable operational key at that level. One option is to draw a random value called a salt once and hold it fixed. Hash the salt together with the normalized key to assign each unit a reproducible, approximately uniform sampling value. Save the key fields, salt or its controlled version, mapping rule, strata, and selection criteria. A fixed random seed alone can still assign different values to the same entities after rows are reordered if draws follow read order.

Under fixed thresholds, adding other units leaves existing selection decisions unchanged provided the mapping, salt, and thresholds within strata stay fixed and each existing unit keeps its eligibility, stratum, and key. With fixed quotas filled by sorting sampling values within each stratum, new arrivals can displace current members. Freeze the candidate list and tie rules as well. Reproducibility guarantees only that the same selection can be repeated. Check actual sampling fractions against expectations by stratum. For design weights, also establish each inclusion probability from the sampling design.

**Identify the population that a probability represents.** Suppose each unit has a confirmed binary label and may be retained at most once. Write $p(x)$ for the probability of a positive outcome given input $x$ in the eligible population before sampling, and $q(x)$ for the corresponding probability after sampling. Let positives and negatives be retained with fixed probabilities $s_1,s_0>0$, respectively, with selection independent of the input conditional on class. For probabilities strictly between 0 and 1, conditional probability gives

$$
\log\frac{p(x)}{1-p(x)}
=\log\frac{q(x)}{1-q(x)}-\log\frac{s_1}{s_0}.
$$

Retaining all positives and a uniform 10% of negatives multiplies the positive odds in the sample by ten relative to the original population. If a model trained without sampling correction estimates $q(x)$, recover the original probability by dividing the **odds** by ten and then converting back to probability. Model scores need not be calibrated. This constant correction cannot be applied directly when the relative inclusion probabilities of positives and negatives vary with input difficulty, when pseudo-negatives come from an unlabeled pool, or when only ranking scores are available (Wang et al., 2021).

At delivery, have the modeling team specify the target population, class counts before and after sampling, inclusion probabilities, actual training weights, and interpretation of the output. To report original population probabilities, identify who will apply weights during training or correct predictions afterward. Avoid correcting the same sampling shift twice if training weights have already compensated for it. Check calibration on data representative of the target population with mature labels and no role in fitting. Keep sampling strata, inclusion probabilities, and grouping keys established after the fact separate from prediction inputs, especially when the inclusion probability itself can reveal the label.

If the sample will also be used to fit features, specify the eligible fitting data and any shared sources. See [Chapter IX, §§1–2](../fitting/scope.md#1-separate-prediction-time-information-from-fitting-data) for limits on the use of training data.
