# Method study: Contrastive Predictive Coding

## Conclusion and scope

Contrastive Predictive Coding (CPC) trains an encoder by asking a restricted context to identify a future encoded observation among sampled alternatives. The implementable innovation is the combination of a learned local representation, a causal context, horizon-specific prediction matrices, and a categorical contrastive objective. Both sides of the comparison train the same encoder. There is no momentum teacher, stopped target gradient, reconstruction decoder, or mandatory feature normalization in the original method.

The most consequential engineering decisions are what the context can see, what counts as a future target, and where negative candidates come from. A recurrent network can be causal in its latent inputs while those inputs overlap the future waveform. A low contrastive loss can reflect speaker identity or shared pixels rather than useful abstraction. Therefore, retain the sampler and receptive-field contract with the weights, and select representations using the downstream task rather than the contrastive accuracy alone.

This report covers the supplied 13-page paper, including Appendix A.1, and its speech, image, sentence and reinforcement-learning applications. The first public paper appeared on 10 July 2018; arXiv lists revision v2 on 22 January 2019. The attachment's 2019 filename is not a new method year. The supplied file is identified by its own hash; byte identity with the remote v2 PDF has not been established. [S1]

No public implementation attributable to the original three authors and matching the original experiments was verified in the scoped search. The core below is an explicit paper-based reconstruction. The available, pinned `CPC_audio` repository belongs to a later 2020 paper and supplies a useful implementation comparison, not missing historical defaults. The reconstructions are sufficiently specified to implement; they do not claim to reproduce the published numbers. No model was run or trained for this report.

## Method coverage

| Element | Treatment | Source and boundary |
|---|---|---|
| Local encoder, causal context, horizon-specific bilinear scores | Implemented in Algorithms 1–3 | Original §§2.1–2.3, Eqs. 1–4 |
| Positive and negative candidate construction; gradients and reduction | Explicit candidate slots, policies and complete update | Original sampling distribution is conceptual; finite-pool policies below are declared reconstructions |
| Audio feature extraction and frame readout | Full training/export/probe path | Original §3.1; padding and label alignment are explicit port choices |
| Spatial prediction | Masked context, patch identities, horizons and pooled output | Original §3.2 and Fig. 4; exact historical mask stack and horizon set remain unspecified |
| Ordered-sentence prediction | Full ordered-unit caller and standalone sentence output | Original §3.3; exact tokenizer, convolution and reported readout are not recoverable from the paper |
| Auxiliary prediction in an actor–critic agent | Complete auxiliary update interface with episode boundaries | Original §3.4; host rollout/return estimator is an explicit dependency |
| Mutual-information interpretation | Qualified by the actual sampling distribution | Appendix A.1 reconciled with rigorous later derivation and dependent-negative counterexamples |
| Later implementations and independently selectable controls | Kept separate from the original recipe | CPC v2, `CPC_audio`, horizon and sampler ablations |

## Construction and development

Classical noise-contrastive estimation learns an unnormalized model by distinguishing data from known noise. CPC inherits the use of sampled alternatives but uses a categorical task: identify which candidate belongs with this context. Its encoder and context are learned jointly to make that discrimination possible. A binary data/noise classifier is not an interchangeable implementation of Eq. 4. [S2; S1 §2.2]

Let a local observation be $x_t$, its embedding be $z_t\in\mathbb{R}^{d_z}$, and its context be $c_t\in\mathbb{R}^{d_c}$. The context must depend only on allowed local embeddings:

$$
z_t=g_{\mathrm{enc}}(x_t),\qquad
c_t=g_{\mathrm{ar}}(z_{\leq t}),\qquad
s_k(z,c)=z^\top W_kc,\qquad W_k\in\mathbb{R}^{d_z\times d_c}.
$$

The shape convention fixes the transpose: the predicted vector is $W_kc_t$. For one positive $z^+=z_{t+k}$ and $M$ negative slots $z^-_1,\ldots,z^-_M$, define $N=M+1$:

$$
\ell_{t,k}=\operatorname{LSE}\!\left(s_k(z^+,c_t),s_k(z^-_1,c_t),\ldots,s_k(z^-_M,c_t)\right)-s_k(z^+,c_t).
$$

Here $\operatorname{LSE}(a)=\log\sum_j\exp(a_j)$ is evaluated stably. The positive is included in the denominator. Repeated draws are repeated slots, not a deduplicated set. The loss depends on $N$, the proposal distribution and the critic scale. Adding a temperature or dividing the dot product by feature width changes optimization unless the parameter transformation and optimizer state are also accounted for.

The ideal density-ratio argument assumes a positive from $p(z\mid c)$ and negatives independently drawn from $p(z)$. Define the positive-valued score $f_k(z,c)=\exp s_k(z,c)$. Its unrestricted optimum is proportional to $p(z\mid c)/p(z)$, up to a context-dependent factor that cancels in the softmax. Equivalently, the unrestricted optimal logit is $s_k^*(z,c)=\log p(z\mid c)-\log p(z)+a(c)$. A finite bilinear model need not represent that optimum. Raw logits are not density ratios, and neither quantity is a normalized likelihood for generating observations. Under the independent sampling assumptions, $\log N-\mathbb{E}\ell$ lower-bounds the relevant mutual information and cannot exceed $\log N$. [S1 §2.3; S3]

The supplied appendix replaces a random sum by its expectation in Eq. 8. That approximate step should not be advertised as an exact finite-sample proof. Poole et al. provide an exact multisample derivation under independent joint draws. The bound does not automatically apply to temporally related negatives from the same utterance or image. Tschannen et al. explicitly show how dependent negatives break the usual argument and how architectural and critic choices can matter more than a larger information estimate. This changes what may be concluded from training curves, without invalidating the contrastive optimization procedure. [S3 §2.3; S4 §3, Appendix D]

## What the diagrams establish

All six figures were inspected as rendered pages, together with their captions, formulas and adjacent tables.

| Figure | Observation from the image | Implementation or interpretation consequence |
|---|---|---|
| 1, p. 2 | One encoder is repeated over positions; the context chain moves left to right and predicts several future latents | Preserve encoder sharing, causal state and separate horizons; the diagram contains no teacher branch |
| 2, p. 5 | A two-dimensional embedding plot displays ten selected speakers | It illustrates retained speaker information; it does not establish phone separation or population accuracy |
| 3, p. 5 | Contrastive classification accuracy declines as prediction distance increases | Horizon changes task difficulty; the graph is not downstream phone accuracy, and the unspecified candidate count prevents reading off a chance baseline |
| 4, p. 6 | Overlapping image patches feed a context; the illustrated predictions are labelled two, three and four rows ahead | Do not silently include an immediate next-row target; preserve patch origins and distinguish latent causality from pixel overlap |
| 5, p. 7 | Rows show patches that strongly activate particular neurons | Qualitative selectivity does not prove that every unit or downstream classifier uses semantic information |
| 6, p. 9 | Five return-versus-frame plots compare the actor–critic baseline with its CPC auxiliary loss; curves nearly coincide on laser tag | Benefits depend on task and the full training recipe; no uncertainty bands are shown, and the memory explanation is an author hypothesis |

## Evidence and possible causes

In speech, the paper reports a frozen-context linear phone accuracy of 64.6%, versus 27.6% for random features, 39.7% for Mel-frequency cepstral coefficients, and 74.6% for supervised features. A nonlinear probe raises CPC to 72.5%, which changes the classifier rather than the pretrained representation. Speaker accuracy reaches 97.4%, so this training objective does not remove speaker identity. These results concern the specified LibriSpeech setup and aligned phone labels. [S1 §3.1, Table 1]

The horizon and candidate experiments are independently selectable controls. With 12 predicted steps, mixed-speaker sampling gives 64.6% phone accuracy, same-speaker sampling 65.5%, mixed-speaker sampling excluding the current sequence 57.3%, same-speaker sampling excluding the current sequence 64.6%, and current-sequence-only sampling 65.2%. These are not five spellings of a single recommended sampler. At the same reported sampling setup, predicting 2, 4, 8, 12 and 16 steps gives 28.5%, 57.6%, 63.6%, 64.6% and 63.8%. A harder or longer task is not monotonically better. Speaker-conditioned candidates can remove an easy discrimination cue, but these ablations do not uniquely identify that mechanism. [S1 Table 2]

The image setup reports 48.7% top-1 and 73.6% top-5 linear classification. Its pooled 1024-dimensional feature is not classifier-capacity matched to every comparison: the paper explicitly contrasts a baseline retaining a $3\times3$ feature grid. Sentence transfer is competitive on the listed tasks but does not beat the reported normalized skip-thought model on all of them. The reinforcement-learning gains occur in four of five presented tasks; architecture, auxiliary weighting and optimization remain alternative explanations to the proposed benefit of memory. [S1 §§3.2–3.4, Tables 3–5]

CPC v2 changes capacity, normalization, prediction directions and patch augmentation. Its incremental ablations support treating those as separate engineering choices, not crediting the entire improvement to the original loss. Its normalization discussion also identifies a possible shortcut through shared batch statistics. Its whole-image transfer path differs from the original pooled patch-grid protocol. The report below therefore keeps patch encoding independent and names the representation exported for each task. [S5 §§2.1–2.2, 4.1]

The existing [SimCLR report](simclr-2020-contrastive-visual-learning.md), [MoCo report](moco-2020-momentum-contrast.md) and [alignment/uniformity report](alignment-uniformity-2020-contrastive-representations.md) provide scoped comparisons: augmentation-defined positives, a momentum dictionary, and geometric objectives are later design choices. None should be silently inserted into CPC or used to equate lower pretext loss with better transfer. Their retained conclusions require no revision for this report.

## Implement the method

### Contracts and initialization

The algorithms are original pseudocode. One- and two-dimensional convolutions (`Conv1D`, `Conv2D`), gated recurrent units (`GRU`), long short-term memory (`LSTM`), automatic differentiation, log-sum-exp and optimizer updates are standard primitives. Indexing, sampling, causal masking, state transitions and CPC loss construction are expanded locally. All indices are zero-based; slices exclude their right endpoint. Finite-gradient checks inspect existing gradient tensors; an absent gradient on an unused or frozen parameter is allowed. A `stop_gradient` appears only for probe freezing, rollout boundaries or actor–critic targets, never on the CPC target branch.

An observation identity is a tuple containing its source identifier and position, not its embedding value. Two different positions with equal vectors remain separate observations. A batch contains separate, unpadded sequences, or padded arrays plus exact valid lengths. Source boundaries are never crossed by a positive pair. `sequence_indices` means indices into this batch; metadata fields are indexed by that same index. Require unique sequence identifiers within each batch. In the audio port, a sequence is a sampled crop; excluding another crop from the same parent recording is an additional policy, not implied by `other_sequence`. The generic objective uses a declared set of positive offsets `H`, a required integer `M >= 1`, and a sampler policy. `M` is a task configuration; the original paper does not supply a recoverable universal value. The default portable reduction averages anchors within each horizon and then averages horizons with at least one anchor. This is an explicit choice; a sum or an average over all pairs gives different weights when lengths differ.

For a from-scratch port, initialize convolutional weights with independent variance $2/\text{fan-in}$, convolutional biases at zero, and GRU weights with a declared standard initialization saved in the configuration. Initialize each prediction matrix independently with zero-mean variance $1/d_c$; do not initialize every matrix to zero. This proposed initialization is not a recovered paper setting. At exactly zero $W_k$, CPC sends no first-step gradient to the encoder or context through that head, although $W_k$ itself can receive a gradient. Nonzero random matrices avoid that artificial initial stall. Inspect initial score spread and gradient norms when changing width.

The original speech recipe uses five 512-channel convolutions, a 256-dimensional GRU, 12 prediction steps, Adam at $2\times10^{-4}$, eight devices with eight sequences each, and 20,480-sample audio windows at 16 kHz. Negatives are local to a device's minibatch. Approximate convergence at 300,000 updates is an observation, not a schedule that transfers unchanged to other corpora. Adam coefficients, epsilon placement, clipping, weight decay and warm-up must be recorded by the port; they are not supplied here as original values. A concrete starting port uses Adam with $(0.9,0.999)$, epsilon $10^{-8}$ outside the square root, no weight decay or clipping, constant learning rate, and a configured update limit. Those additional values are declared trial choices. [S1 §3.1]

### Algorithm 1: candidates, objective and one complete update

`Z[u,t]` and `C[u,t]` are live tensors. `valid[u]` counts local embeddings. Metadata provides `source_id[u]` and optionally `speaker_id[u]`. Policies are `mixed`, `same_speaker`, `mixed_other_sequence`, `same_speaker_other_sequence`, or `current_sequence`. Missing speaker metadata is an error for speaker-conditioned policies. This finite-pool reconstruction excludes the positive identity and samples other valid positions with replacement; it does not claim independent population-marginal negatives. The actual historical exclusion and replacement rules are not specified in the original paper.

```text
NEGATIVE_IDS(u, positive_id, valid, metadata, policy, M, rng):
    require M >= 1 and policy is one of the five declared policies
    pool = []
    for v in sequence_indices:
        if policy contains "same_speaker":
            require speaker_id[u] and speaker_id[v] are available
            if speaker_id[v] != speaker_id[u]: continue
        if policy contains "other_sequence" and source_id[v] == source_id[u]: continue
        if policy == "current_sequence" and source_id[v] != source_id[u]: continue
        for j in 0 .. valid[v]-1:
            identity = (source_id[v], j)
            if identity != positive_id: pool.append((v,j))
    require pool is nonempty
    return [pool[rng.uniform_integer(0,len(pool))] for slot in 1 .. M]

CPC_LOSS(Z, C, valid, H, W, metadata, policy, M, rng):
    require H is a nonempty set of positive integers and all tensors are finite
    horizon_losses = []; counts = {}; accuracy = {}
    for k in sorted(H):
        losses = []; correct = 0
        for u in sequence_indices:
            for t in 0 .. valid[u]-k-1:
                ids = [(u,t+k)] + NEGATIVE_IDS(
                    u, (source_id[u],t+k), valid, metadata, policy, M, rng)
                prediction = W[k] @ C[u,t]
                scores = [dot(Z[v,j], prediction) for (v,j) in ids]
                require all scores are finite
                losses.append(logsumexp(scores) - scores[0])
                correct += (argmax_with_lowest_slot_tie(scores) == 0)
        if len(losses) > 0:
            horizon_losses.append(sum(losses)/len(losses))
            counts[k] = len(losses); accuracy[k] = correct/len(losses)
    if len(horizon_losses) == 0: return NO_VALID_PAIR
    return sum(horizon_losses)/len(horizon_losses), counts, accuracy

TRAIN_STEP(batch, model, cfg, optimizer, rng, step):
    # ENCODE_AND_CONTEXT is exactly one of Algorithms 2 or 3 below.
    optimizer.zero_grad()
    Z, C, valid, metadata = ENCODE_AND_CONTEXT(batch, model, cfg, rng)
    result = CPC_LOSS(Z,C,valid,cfg.H,model.W,metadata,cfg.policy,cfg.M,rng)
    if result == NO_VALID_PAIR:
        return {status: "skipped", step: step}   # no parameter/optimizer update
    loss, counts, accuracy = result
    loss.backward()                            # target, negatives, context all live
    require every parameter gradient is finite
    optimizer.step()                           # shared encoder, context and W updated once
    require all updated parameters and optimizer floating state are finite
    step = step + 1
    return {status: "updated", step: step, loss: detached(loss), counts, accuracy}
```

`TRAIN_STEP` is a single-device caller. With multiple devices and local candidates, average the per-device loss gradients using a declared equal-device reduction; unequal valid counts then retain that weighting. A global candidate pool is a separate modification and requires candidate-side gradients across the gather. Gradient accumulation does not by itself enlarge a local candidate pool. Failure of a pre-update finite-value requirement aborts the step before the optimizer; it does not promise restoration of the consumed random stream. Exact restart uses a saved checkpoint. There are no batch-statistic buffers in these portable encoders. A nonfinite optimizer result is an abort requiring restoration, not an automatically recoverable skip.

**Trace.** For one anchor with scalar context and matrix both equal to one, positive value two, and two draws of the same negative value zero, the score vector is $(2,0,0)$. The loss is $\log(e^2+2)-2$, about $0.2395$, rather than $\log(e^2+1)-2$, about $0.1269$. The shared negative receives both slot contributions. The positive derivative with respect to its score is $p_0-1$, and each negative derivative is its softmax probability. Both candidate embeddings and context therefore affect the next encoder update. Deduplicating candidates or detaching them changes that update.

With lengths four and three and offsets one and two, the anchor counts are five and three. The caller gives each horizon half the objective weight, not five-eighths and three-eighths. A sequence of length one has no positive pair; no valid horizon means no optimizer step. These are declared port semantics, not reconstructed historical reductions.

### Algorithm 2: audio encoding, state and final readout

The explicit port uses valid convolutions, no normalization and a reset GRU for every independently sampled crop. The original paper gives kernels and strides but not enough padding information to identify output alignment uniquely. Valid padding is chosen to make the visibility contract inspectable. The receptive field is 465 samples and the stride is 160 samples:

$$
R=1+9+7\cdot5+3\cdot20+3\cdot40+3\cdot80=465,
\qquad T(L)=\left\lfloor\frac{L-465}{160}\right\rfloor+1.
$$

For $L=20{,}480$, $T=126$. Latent $t$ consumes samples $[160t,160t+464]$ and is available at sample $160t+464$. The context through $t$ sees no later sample. A one-step target overlaps 305 samples of its local predecessor; a two-step target overlaps 145; three steps do not overlap. “One feature every 10 ms” describes the stride, not a 10 ms receptive field or guaranteed nonoverlapping prediction.

Training crops are records containing a finite mono waveform, sample rate, unique crop identifier, parent recording identifier and nonnegative integer sample offset. `speaker_id` is optional and defaults to `None`; only a speaker-conditioned training sampler requires it. Inference accepts a waveform and sample rate, with optional recording identifier, offset and speaker metadata. `AUDIO_FEATURES` explicitly converts that input to the crop record. The bundle has exactly three named model groups, `bundle.model.conv`, `bundle.model.gru` and `bundle.model.W`, plus `bundle.cfg` and its input/time contract. `cfg.input_scale` records the actual waveform scaling used by the input pipeline. A persistent serialization stores these tensors and configuration; loading reconstructs the same groups and shapes before calling either inference path. The fitting caller accepts a finite batch stream and an already initialized or restored model, optimizer and random generator; `start_step` is zero for a fresh run. Their `state()` methods return serializable state, including the stream's position and any sampler state needed to resume.

```text
AUDIO_ENCODE_AND_CONTEXT(crops, model, cfg, rng):
    Z = []; C = []; valid = []; metadata = []
    for crop in crops:
        require crop.sample_rate == 16000 and len(crop.waveform) >= 465
        require crop.offset is a nonnegative integer and crop.waveform is finite
        x = crop.waveform[None, :]              # channel,time; no padded time positions
        for layer in 0 .. 4:
            x = relu(Conv1D(x, model.conv[layer],
                     kernel=[10,8,4,4,4][layer], stride=[5,4,2,2,2][layer],
                     padding=0))
        z = transpose_channel_time(x)
        h = zeros(cfg.context_width)
        c = []
        for t in 0 .. len(z)-1:
            h = GRU_step(z[t],h,model.gru)
            c.append(h)
        Z.append(z); C.append(stack(c)); valid.append(len(z))
        metadata.append({source_id: crop.unique_crop_id,
                         speaker_id: crop.get("speaker_id",None),
                         parent_recording: crop.recording_id,
                         offset_samples: crop.offset})
    return Z,C,valid,metadata

FIT_AND_EXPORT_AUDIO(stream, model, cfg, optimizer, rng, start_step=0):
    require 0 <= start_step <= cfg.maximum_updates
    step = start_step
    while step < cfg.maximum_updates:
        try: batch = next(stream)
        except END_OF_STREAM: break
        result = TRAIN_STEP(batch,model,cfg,optimizer,rng,step)
        step = result.step
    bundle = {model: {conv: deep_copy(model.conv), gru: deep_copy(model.gru),
                      W: deep_copy(model.W)}, cfg: deep_copy(cfg),
              input_contract: {sample_rate: 16000, channels: 1, scale: cfg.input_scale},
              time_contract: {padding: "valid", stride: 160, receptive_field: 465,
                              timestamp: "right_edge"}}
    checkpoint = {bundle: bundle, optimizer_state: optimizer.state(), step: step,
                  rng_state: rng.state(), stream_state: stream.state()}
    return bundle, checkpoint

AUDIO_FEATURES(recording, bundle, output_kind):
    require output_kind in {"local", "context"}
    record_id = recording.get("recording_id","single_recording")
    offset = recording.get("offset",0)
    crop = {waveform: recording.waveform, sample_rate: recording.sample_rate,
            unique_crop_id: (record_id,offset,len(recording.waveform)),
            recording_id: record_id, offset: offset,
            speaker_id: recording.get("speaker_id",None)}
    set bundle.model.conv and bundle.model.gru to evaluation mode
    with no_gradient:
        Z,C,valid,metadata = AUDIO_ENCODE_AND_CONTEXT([crop],bundle.model,bundle.cfg,unused)
    values = Z[0] if output_kind == "local" else C[0]
    times = [offset + 160*t + 464 for t in 0 .. valid[0]-1]
    return values, times                       # right-edge sample timestamps

FIT_FRAME_PROBE(labeled_recordings, frozen_bundle, head, probe_optimizer):
    freeze every encoder and GRU parameter; keep them in evaluation mode
    for recording, label_intervals in labeled_recordings:
        features,times = AUDIO_FEATURES(recording,frozen_bundle,"context")
        selected = []
        for t in 0 .. len(times)-1:
            matches = [label for [start,end,label] in label_intervals
                       if start <= times[t] < end]
            require len(matches) <= 1
            if len(matches) == 1: selected.append((t,matches[0]))
        if len(selected) == 0: continue
        logits = [head(features[t]) for t,label in selected]
        loss = mean(cross_entropy(logits,[label for t,label in selected]))
        probe_optimizer.zero_grad(); loss.backward(); probe_optimizer.step()
    return {frozen_bundle: frozen_bundle, head: head, output_kind: "context",
            label_time_rule: {timestamp: "right_edge", intervals: "half_open",
                              uncovered: "omit", multiple_matches: "error"}}

PREDICT_FRAMES(recording, probe):
    features,times = AUDIO_FEATURES(recording,probe.frozen_bundle,"context")
    return [(times[t],argmax_with_lowest_class_tie(probe.head(features[t])))
            for t in 0 .. len(times)-1]
```

The probe's right-edge alignment is a declared causal evaluation convention. It must not be reported as reproducing the original frame alignment. Phone labels are used only in the probe. The original linear phone head maps 256 context values to 41 classes; its speaker counterpart maps them to 251 classes and uses the speaker label at each retained time point. Utterance averaging changes that readout. Another task must supply its own label set and matching affine head. [S1 Table 1] Pretraining stream order, crop offsets and random state belong in a resumable checkpoint; a representation-only bundle does not promise exact training continuation. The update-limit check precedes fetching a batch: after one update on batch A from stream A/B/C, the saved cursor still points to B. Resuming with a larger update limit consumes B, matching uninterrupted training under the saved constant schedule. A no-pair batch is consumed without incrementing the update count, and an exhausted stream terminates even below the configured limit.

**Trace.** A 785-sample valid crop produces three embeddings, available at samples 464, 624 and 784. With offset two, only context zero predicts target two. Feeding a different crop next must reset the GRU: carrying the old hidden state would make the new context depend on an unrelated recording. A phone boundary at sample 624 assigns the second output to the interval beginning at 624 under the half-open rule. A change to same-padding would require a new output-count and timestamp derivation before reusing this probe.

### Algorithm 3: spatial and sentence instances

For images, the paper uses $7\times7$ overlapping patches of size $64\times64$ with stride 32, a ResNet-v2-101 encoder without batch normalization, third-stage outputs pooled to 1024 dimensions, and a PixelCNN-style top-to-bottom context. The block below specifies a minimal masked-convolution context rather than guessing the original unpublished mask stack. It has two learned $3\times3$ layers, width `D_c`, and masks out offsets below the current row in both layers. Within-row information is allowed. The chosen horizon set is `{2,3,4,5,6}` to exclude adjacent overlapping rows; the diagram supports a gap but does not uniquely establish that exact published set. [S1 §3.2, Fig. 4]

For sentences, a separately configured port uses a fixed tokenizer/vocabulary, trainable token embeddings, a width-three valid convolution with 2400 output channels, ReLU and mean over valid token positions, then a 2400-dimensional GRU over sentences. Sentences shorter than three tokens are padded with explicit boundary tokens. This concrete convolution width is a tutorial choice; the paper specifies the convolution/pooling family and dimension but not this exact architecture. The prediction horizons are one, two and three sentences, with a reset at every document boundary. [S1 §3.3]

The original image pretraining uses Adam at $2\times10^{-4}$ on 32 devices with 16 examples each; sentence pretraining uses the same reported rate on eight devices with 64 examples each. These are separate reported training configurations. Device counts alone do not establish a global negative pool; the reconstruction's pool is the batch visible to its caller. Original sentence transfer uses ten-fold cross-validation for movie-review sentiment, customer-review sentiment, subjectivity and opinion polarity, with nested selection of the logistic classifier's regularization weight. Question-type classification uses the TREC train/test split, with regularization selected by cross-validation on training data. Keep probe selection separate from final held-out evaluation. [S1 §§3.2–3.3]

```text
MASKED_CONTEXT(grid, model):                    # grid: rows,columns,D_z
    x = grid
    for layer in [0,1]:
        y = zeros(rows,columns,D_c)
        for r in 0 .. rows-1:
            for q in 0 .. columns-1:
                y[r,q] = model.bias[layer]
                for dr in [-1,0]:              # never dr = +1
                    for dq in [-1,0,1]:
                        if 0 <= r+dr < rows and 0 <= q+dq < columns:
                            y[r,q] += model.kernel[layer,dr,dq] @ x[r+dr,q+dq]
        x = relu(y)
    return x

IMAGE_STEP(images, model, cfg, optimizer, rng):
    require cfg.H is nonempty and cfg.M >= 1 and len(images) > 0
    require every k in cfg.H is an integer with 2 <= k <= 6
    optimizer.zero_grad(); grids = []; contexts = []
    for image in images:
        canvas = random_256_crop(resize_to_300(image),rng)
        canvas = grayscale(random_horizontal_flip(canvas,probability=0.5,rng=rng))
        grid = zeros(7,7,1024)
        for r in 0 .. 6:
            for q in 0 .. 6:
                patch = canvas[32*r:32*r+64,32*q:32*q+64]
                dy,dx = rng.uniform_integer(0,5),rng.uniform_integer(0,5)
                patch = zero_pad(patch[dy:dy+60,dx:dx+60],2_on_each_side)
                grid[r,q] = spatial_mean(model.patch_encoder_stage3(patch))
        grids.append(grid); contexts.append(MASKED_CONTEXT(grid,model.context))
    horizon_losses = []
    for k in sorted(cfg.H):
        require 2 <= k <= 6                     # declared nonadjacent-row port
        losses = []
        for b,r,q with r+k < 7:
            positive = (b,r+k,q)
            pool = [(v,i,j) for v in batch_indices for i,j in grid_indices
                    if (v,i,j) != positive]
            ids = [positive] + [pool[rng.uniform_integer(0,len(pool))] for m in 1 .. cfg.M]
            p = model.W[k] @ contexts[b][r,q]
            scores = [dot(grids[v][i,j],p) for v,i,j in ids]
            require all scores are finite
            losses.append(logsumexp(scores)-scores[0])
        horizon_losses.append(mean(losses))
    loss = mean(horizon_losses)
    loss.backward()                            # includes every selected patch embedding
    require all parameter gradients are finite
    optimizer.step()
    return detached(loss), model

IMAGE_FEATURE(image, frozen_encoder, preprocessing):
    canvas = deterministic_resize_and_center_crop_256(image,preprocessing)
    apply the saved grayscale/channel convention
    vectors = [spatial_mean(frozen_encoder(canvas[32*r:32*r+64,32*q:32*q+64]))
               for r,q in the 7_by_7_grid]
    return mean(vectors,axis=patch)             # 1024 values, not flattened 49*1024

SENTENCE_ENCODE_AND_CONTEXT(documents, model, cfg, rng):
    Z = []; C = []; valid = []; metadata = []
    for doc in documents:
        require len(doc.ordered_sentences) > 0
        z = []; c = []; h = zeros(2400)
        for sentence in doc.ordered_sentences:
            ids = cfg.tokenizer(sentence,unknown_token=cfg.unknown_id)
            append boundary tokens until len(ids) >= 3
            e = model.token_embedding[ids]
            local = relu(Conv1D(transpose(e),model.sentence_conv,kernel=3,stride=1,padding=0))
            z.append(mean(local,axis=token_position))
            h = GRU_step(z[-1],h,model.gru); c.append(h)
        Z.append(stack(z)); C.append(stack(c)); valid.append(len(z))
        metadata.append({source_id: doc.id})
    return Z,C,valid,metadata

SENTENCE_FEATURE(sentence, frozen_model, cfg):
    # Use exactly the local path above, with a one-sentence document.
    doc = {id: "single_sentence_inference", ordered_sentences: [sentence]}
    Z,C,valid,metadata = SENTENCE_ENCODE_AND_CONTEXT([doc],frozen_model,cfg,unused)
    return Z[0][0]                              # no fabricated preceding sentences

FIT_GLOBAL_PROBE(examples, frozen_model, feature_fn, head, optimizer):
    set frozen_model to evaluation mode; freeze all its parameters
    for batch in examples:
        with no_gradient: features = [feature_fn(x,frozen_model) for x,label in batch]
        logits = head(stack(features))
        loss = mean(cross_entropy(logits,[label for x,label in batch]))
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    return {frozen_model, feature_fn, head}

PREDICT_GLOBAL(example, probe):
    with no_gradient: feature = probe.feature_fn(example,probe.frozen_model)
    return argmax_with_lowest_class_tie(probe.head(feature))
```

Use `TRAIN_STEP` with `SENTENCE_ENCODE_AND_CONTEXT`, policy `mixed`, and offsets one through three for the sentence port. Disallow empty documents before encoding. For `FIT_GLOBAL_PROBE`, bind the saved preprocessing/configuration to `feature_fn`, so its remaining arguments are exactly the example and frozen model. The example's local sentence representation is a useful standalone output; the original paper does not identify the precise downstream $z$ versus $c$ readout sufficiently to claim that this reproduces its transfer scores. Its vocabulary-expansion procedure also requires the original vocabulary, pretrained word vectors and mapping convention. The explicit unknown-token port above omits that procedure and keeps this difference visible.

The image port's resize interpolation, aspect-ratio handling, grayscale replication and evaluation crop are configuration values, not implicit library defaults. Configure the patch encoder's input channels consistently. A linear head has one affine map and no hidden layer; the original image probe uses momentum 0.9, batch 2048, and rates 0.1, 0.01, 0.001 for 50,000, 25,000 and 10,000 updates. Reusing these values with another feature scaling or batch size is a trial, not an invariant. `FIT_GLOBAL_PROBE` consumes that configured schedule. Prediction discards the CPC context and horizon heads for this image readout.

**Trace.** For a three-row, two-column test grid, a context at row zero may use row-zero neighbors but cannot read row one or two. Offset two targets row two in the same column. Every sampled candidate retains its image/row/column identity, including equal-valued embeddings. The target's shared encoder receives a gradient through its score; the context receives no computational path through future rows. In the seven-row port, offsets two and six have 35 and 7 anchors per image, respectively, but equal horizon weight. Flattening the grid at evaluation would produce 50,176 rather than 1024 values and therefore a different classifier.

For a three-sentence document, offsets one and two have two and one valid anchors; offset three has none. The next document starts at a zero recurrent state. A standalone sentence returns its local embedding, so its prediction is unchanged by what unrelated sentence happened to be evaluated immediately before it.

### Algorithm 4: add CPC to an existing actor–critic update

This is a complete auxiliary-loss integration, not a new environment collector. The host supplies a batch of valid unroll observations, actions, detached advantages and return targets, episode identifiers, and recurrent states at the beginning of each unroll. Its collector owns action sampling, terminal-versus-time-limit bootstrapping and return estimation. The CPC integration does not infer these from padded tensors. The original uses an unroll of 100 and predicts up to 30 future steps, without replay; it does not provide a universal auxiliary weight. [S1 §3.4]

```text
ACTOR_CRITIC_CPC_UPDATE(unrolls, model, cfg, optimizer, rng):
    require cfg.M >= 1 and cfg.auxiliary_weight >= 0
    optimizer.zero_grad(); Z = []; C = []; actor_losses = []
    for u in unrolls:
        h = stop_gradient(u.initial_hidden)
        z_seq = []; c_seq = []
        for t in 0 .. u.valid_length-1:
            if u.episode_starts[t]: h = zeros_like(h)
            z = model.frame_encoder(u.observation[t])
            h = LSTM_step(z,h,model.context)
            c = hidden_output(h)
            logits = model.policy_head(c); value = model.value_head(c)
            logp = logsoftmax(logits); p = exp(logp)
            actor_losses.append(-stop_gradient(u.advantage[t])*logp[u.action[t]]
                + cfg.value_weight*(value-stop_gradient(u.return_target[t]))^2
                + cfg.entropy_weight*sum(p*logp))
            z_seq.append(z); c_seq.append(c)
        Z.append(z_seq); C.append(c_seq)
    horizon_losses = []
    for k in sorted(cfg.H):
        require k >= 1
        losses = []
        for u,t with t+k < unrolls[u].valid_length:
            if episode_id[u,t] != episode_id[u,t+k]: continue
            positive = (u,t+k)
            pool = [(v,j) for v,j in valid_unroll_positions if (v,j) != positive]
            if len(pool) == 0: continue
            ids = [positive] + [pool[rng.uniform_integer(0,len(pool))] for m in 1 .. cfg.M]
            pred = model.W[k] @ C[u][t]
            scores = [dot(Z[v][j],pred) for v,j in ids]
            require all scores are finite
            losses.append(logsumexp(scores)-scores[0])
        if len(losses)>0: horizon_losses.append(mean(losses))
    require len(actor_losses)>0 and cfg.M>=1 and cfg.auxiliary_weight>=0
    auxiliary = mean(horizon_losses) if len(horizon_losses)>0 else 0
    loss = mean(actor_losses) + cfg.auxiliary_weight*auxiliary
    require loss is finite
    loss.backward(); require all gradients are finite; optimizer.step()
    return model, detached(loss),
           {auxiliary_active: len(horizon_losses)>0}
```

Episode identifiers must be unique across resets within each unroll; equality of a recycled class label is insufficient. Targets across a reset are excluded even when both observations are valid. Recurrent gradients stop only at the supplied unroll boundary and resets. During rollout, the host carries the current recurrent state along the same environment and resets it at a new episode; prediction heads are unused for action inference. A live environment state and its collector random stream are additional requirements for exact interaction continuation, beyond a network/optimizer checkpoint. Cross-unroll CPC targets are omitted by this bounded integration.

**Trace.** With episode identifiers `[a,a,b,b]` and offset one, pairs zero-to-one and two-to-three are valid; one-to-two is not. The state at position two resets before the policy and CPC context are computed. If no CPC pair survives, the actor–critic loss still updates its own paths, while the unused prediction matrices have no auxiliary gradient. An all-invalid rollout is an input error rather than a division by zero.

### Source reconciliation: later author code is a separate configuration

The later `CPC_audio` code is fixed at commit `b98a1bdf1fe9ea219816db7a6c28115d404a3510`. Its README attributes the code to Rivière et al., *Unsupervised pretraining transfers well across languages* (ICASSP 2020). Inspecting that code does not establish the original 2018 implementation. [S6]

| Inspected operation | Actual later-code behavior | Why copying it would alter this reconstruction |
|---|---|---|
| `CPCEncoder`, `cpc/model.py` | Convolution padding 3, 2, 1, 1, 1; configurable normalization | 20,480 samples produce 128 positions, with a different time origin and boundary padding |
| `ChannelNorm` | Per-time channel mean and framework variance, then affine parameters | This is a normalization addition; it is not evidence for original batch normalization |
| `set_default_cpc_config` | Encoder width 256, LSTM context, Transformer predictor, 128 negative slots and same-speaker loader default | Original speech uses 512-channel encoder, GRU and linear horizon maps; the defaults are a later full recipe |
| `sampleClean` | Draw a batch index and a nonzero modular time offset relative to context time; reuse negatives across horizons | Excludes the context time index, not necessarily the positive target index; collisions can remain |
| `CPCUnsupersivedCriterion.forward` | Use a common context prefix of length `seqSize - nPredicts` for every horizon | The reconstruction retains all valid contexts separately per horizon; length four with horizons one and two gives three/two anchors here versus two/two there |
| `PredictionNetwork.forward` | Mean of elementwise products over feature dimension | Scores are dot products divided by feature width, not Eq. 3's raw dot products |
| `trainStep` | Sum returned horizon/device loss entries before backward | Loss scale differs from the per-horizon mean and equal-device average above |
| `CPCAR` | Hidden-state carry is conditional and detached when retained | Caller ordering and reset policy remain necessary; a hidden tensor is not safe to carry between shuffled utterances |

For example, with four latent positions and context time zero, an offset draw of one from the same sequence is also the positive for horizon one. Its repeated slot contributes the same score and creates an irreducible competition in that row. This is the inspected sampler's behavior, not a claim that every negative collides. Likewise, a two-dimensional prediction/candidate pair with dot product two has score one in that implementation. Treat these as explicit alternative configurations when comparing losses; do not combine its defaults with the original reported accuracy.

## Use and adapt the method

| Situation | Useful mapping | Required decision or invalid mapping |
|---|---|---|
| Unlabelled acoustic or sensor streams | Ordered windows become local embeddings; context predicts later states | Specify sensor rate, receptive field, prediction delay, sequence reset and nuisance-conditioned candidates |
| Images with local structure | Patches supply spatial order; masked context predicts held-out rows | Pixel overlap and shared statistics can expose targets; a causal mask on latents alone is insufficient |
| Ordered text documents | Sentence embeddings predict future sentence embeddings | Randomly shuffled sentences destroy the relationship; standalone output must specify local versus contextual features |
| Recurrent control policy | Add future-state discrimination to the existing context | Candidate distribution changes with the policy; reset boundaries and actor–critic gradient balance are part of the method |
| Unordered independent table rows | No justified temporal or spatial prediction relation | Arbitrary row order is an invalid CPC mapping; supply a real relation or use a different objective |

### Modify horizons, sampling or context without losing the update contract

These changes are implementable configurations of the algorithms above. Keep the following decisions separate: immediate behavior of retained weights, performance under the unchanged training recipe, and performance after equally budgeted retuning. Failure after retuning does not uniquely prove insufficient capacity.

| Change | Weight/state handling and first update | Training coupling and discriminating comparison |
|---|---|---|
| Remove overlapping audio horizons; keep only offsets at least three | Keep encoder, GRU and retained $W_k$ exactly; remove unused matrices and their optimizer slots. Retained feature outputs are initially identical | Anchor counts and gradient mix change. Compare matched update counts and separately matched compute; inspect each horizon's loss and phone probe, not aggregate accuracy alone |
| Add new horizons | Preserve retained matrices; independently initialize each new $W_k$ as above with fresh optimizer slots | Do not zero all new heads if immediate encoder gradients are required. Compare old objective alone, new heads with frozen encoder, and joint adaptation; adjust new-head rate before changing the shared encoder rate |
| Change negative population or count | Keep weights; replace only the explicit pool/filter/draw path and save its RNG state | The objective and score calibration change. Keep candidates and updates fixed when comparing context capacity; same-speaker policies require metadata and can make speaker discrimination less useful |
| Widen the encoder or replace its context | Rebuild incompatible prediction maps and optimizer slots; reuse only tensors whose shape and semantics match | Initial feature preservation is not promised. Recheck logit spread, gradients and physical receptive field; compare a new model trained from scratch with the same compute budget |
| Insert CPC into a pretrained recurrent model | Copy encoder/context exactly; add nonzero random horizon matrices. In the first forward pass the policy output is preserved because the new heads do not feed it | A positive auxiliary weight immediately changes shared gradients. Select the weight against task loss/gradient norms, then use the complete Algorithm 4 update; compare zero auxiliary weight and equal-cost training |

For a new prediction head, a staged adaptation can freeze the encoder/context and train only its matrix for a configured number of updates, then unfreeze with a separately selected shared learning rate. The caller remains `TRAIN_STEP`; freezing changes the trainable parameter set, not the candidate values or loss. On transition, add optimizer slots only for newly trainable parameters and preserve existing slots for retained trainable tensors. Save the phase and per-group schedule. If both candidate and context features are frozen, only the prediction maps learn; this phase alone does not improve the exported encoder.

When total training duration changes, define peak learning rate, any warm-up and decay endpoint in optimizer updates. The original constant-rate audio setting does not justify a universal cosine schedule. Select a rate on a short fixed-data comparison by finite loss, score scale, encoder/context update norms and a held-out readout; record it as a trial. A fresh head and a pretrained encoder may need different rates. Reusing the later code's mean-dot-product score with the original raw-score learning rate is not a controlled comparison. Do not automatically scale learning rate with width or negative count.

### A concrete streaming adaptation

The valid-convolution encoder can process a growing waveform without re-encoding its entire history. Preserve the raw samples needed by the next uncomputed 465-sample receptive field and keep a global stride phase; never reset phase at arbitrary chunk boundaries. This preserves offline features under the same deterministic weights, padding and GRU reset rules. It is an implementation deduction, not a reported original streaming experiment.

```text
STREAM_AUDIO(new_samples, state, bundle, new_recording, recording_offset=0):
    require new_samples are finite mono samples with the bundle's scale and sample rate
    set bundle.model.conv and bundle.model.gru to evaluation mode; disable gradients
    if new_recording:
        require recording_offset is a nonnegative integer
        state = {buffer: [], buffer_start: 0, next_start: 0,
                 seen: 0, hidden: zeros(bundle.cfg.context_width),
                 recording_offset: recording_offset}
    else: require state was initialized for this same recording and bundle
    state.buffer.append(new_samples); state.seen += len(new_samples)
    outputs = []
    while state.next_start + 465 <= state.seen:
        local_start = state.next_start - state.buffer_start
        window = state.buffer[local_start:local_start+465]
        x = window[None,:]
        for layer in 0 .. 4:
            x = relu(Conv1D(x,bundle.model.conv[layer],
                     kernel=[10,8,4,4,4][layer],stride=[5,4,2,2,2][layer],padding=0))
        z = x[:,0]                            # exactly one valid output position
        state.hidden = GRU_step(z,state.hidden,bundle.model.gru)
        outputs.append((state.recording_offset+state.next_start+464,z,state.hidden))
        state.next_start += 160
    discard_count = state.next_start - state.buffer_start
    state.buffer = state.buffer[discard_count:]
    state.buffer_start = state.next_start
    return outputs,state
```

The convolution loop uses evaluation mode and no stochastic operation. No future sample is fabricated at the end of the stream. With chunks of 400 and 385 samples and offset zero, the first call emits nothing; the second emits timestamps 464, 624 and 784. The remaining buffer starts at sample 480. With recording offset 100, both offline and streaming outputs instead have timestamps 564, 724 and 884. A reset before the second chunk deliberately changes the result because it denotes a new recording. The method holds up to 464 unconsumed samples between calls, plus recurrent state; using a normalization that aggregates over time would invalidate this equality.

## Specific limits and candidate improvements

The limits below concern mechanisms or operating cost, not merely missing experiments. Their proposed changes are hypotheses with concrete rejection comparisons; the report does not claim novelty from a search result.

1. **Predictable nuisance can dominate useful content.** Speaker or recording identity may solve a mixed-speaker task without learning phonetic distinctions. Change `NEGATIVE_IDS` to the already specified same-speaker or current-sequence policy, preserve independent controls for excluding the current sequence, and keep the remaining training recipe fixed first. Compare phone and speaker readouts at equal compute; reject the modification if it removes task-relevant information or merely raises pretext difficulty. A speaker-conditioned sampler needs reliable speaker identity and no longer has the ordinary marginal-negative interpretation.

2. **Overlapping fields allow short-range shortcuts.** Use the receptive-field derivation to choose a minimum gap; for the valid audio encoder, three latent steps remove local waveform overlap. The supplied `H` interface implements this without changing retained features. For images, enforce independent patch encoding and the masked context before comparing gaps. Larger patches require recomputing the gap in pixels, not preserving a row offset by habit. Reject a gap increase if reduced supervision or excessive difficulty worsens task readouts under matched budgets.

3. **Long recordings waste work or break boundary semantics.** `STREAM_AUDIO` gives a concrete inference path that retains stride phase and recurrent context. Its exact equivalence is restricted to the stated valid-convolution architecture and deterministic evaluation. It adds latency of 465 samples for the first feature and does not solve cross-recording domain shift. Compare chunk sizes including boundaries not divisible by 160; reject an implementation that changes the timestamped feature sequence.

4. **More candidates increase score work and can create false distinctions.** With $A$ anchor–horizon pairs, $M$ negatives and dimension $d_z$, sampled scoring costs $O(A(M+1)d_z)$ and prediction projections cost $O(A d_z d_c)$, in addition to encoder/context work; stored score tensors scale with $A(M+1)$. Exact candidate chunking must combine a single log-sum-exp over all slots and preserve both candidate and context gradients. Independently averaging chunk losses changes the denominator. A queue is another design, already examined in the [MoCo report](moco-2020-momentum-contrast.md), with stale targets and different gradient ownership; it is not a free memory optimization for this method. Use bounded candidate counts or score recomputation before adopting that changed objective.

The end-to-end budget includes waveform or patch encoding, all context passes, candidate gathering/scoring, backward work on both paths, optimizer state, validation and probe fitting. For images, 49 independently encoded patches per image can dominate the contrastive matrix. Audio inference may discard $W_k$ but retains the GRU when returning contextual features; the image and standalone sentence ports discard both context and prediction heads. Representation storage, optimizer checkpoints and the data/random stream are different artifacts.

## Remaining gaps and sources

The unresolved historical details are audio padding and label alignment, exact negative counts/exclusion/replacement and reduction, the visual context stack and complete horizon set, text tokenization/convolution/vocabulary expansion/readout, and the reinforcement-learning auxiliary coefficient and host return estimator. Each taught core path uses explicitly named reconstruction choices or a declared host input instead of guessing those facts. Exact historical-score reproduction and the omitted vocabulary-expansion path remain unsupported. No core operation is deferred to an unspecified method-specific helper.

The external investigation changed the implementation guidance: independent-negative assumptions restrict interpretation; CPC v2 separates representation and recipe changes; and pinned later code reveals concrete non-equivalent padding, sampler, predictor and score defaults. The original paper's evidence is sufficient to implement the core without training data or reproduction compute.

- **S1.** van den Oord, Li and Vinyals, [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748), 2018; public v2 dated 22 January 2019. Supplied PDF, §§2–3, Figs. 1–6, Tables 1–5 and Appendix A.1; local file hash recorded in the manifest.
- **S2.** Gutmann and Hyvärinen, [Noise-contrastive estimation: A new estimation principle for unnormalized statistical models](https://proceedings.mlr.press/v9/gutmann10a.html), AISTATS 2010. Prior objective family; not a categorical-loss implementation reference.
- **S3.** Poole et al., [On Variational Bounds of Mutual Information](https://proceedings.mlr.press/v97/poole19a/poole19a.pdf), ICML 2019, §2.3, Eqs. 8–10. Exact multisample bound and its assumptions.
- **S4.** Tschannen et al., [On Mutual Information Maximization for Representation Learning](https://arxiv.org/html/1907.13625v2), v2, 23 January 2020, §3 and Appendix D. Interpretation and dependent-negative boundary.
- **S5.** Hénaff et al., [Data-Efficient Image Recognition with Contrastive Predictive Coding](https://proceedings.mlr.press/v119/henaff20a/henaff20a.pdf), ICML 2020, §§2.1–2.2 and 4.1. Later method and separately changed configurations, not the original recipe.
- **S6.** Rivière et al., [Unsupervised pretraining transfers well across languages](https://arxiv.org/abs/2002.02848), ICASSP 2020; [author implementation at the inspected commit](https://github.com/facebookresearch/CPC_audio/tree/b98a1bdf1fe9ea219816db7a6c28115d404a3510), specifically `cpc/model.py`, `cpc/criterion/criterion.py`, `cpc/cpc_default_config.py` and `cpc/train.py`. Inspected as source, not executed.

Sources last checked: 2026-11-18. The primary paper was fully read and its figures visually inspected. Later sources were checked for the specific claims cited here; their entire experimental programs were not independently reproduced.

## Review status

Document acceptance is separate from executable implementation verification and measured model benefit.
