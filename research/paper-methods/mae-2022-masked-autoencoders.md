# Masked Autoencoders: Learn from Missing Patches, Export the Encoder

## Conclusion and scope

A masked autoencoder (MAE) trains a vision Transformer to predict missing image patches while running its expensive encoder on visible patches only. A smaller decoder restores the complete patch sequence and predicts pixels. For recognition, discard that decoder and train a task head on the encoder with all image patches present. The main engineering contribution is this combination of removal, asymmetric computation and a sufficiently difficult reconstruction task; neither autoencoding nor image Transformers originated here.

This report reconstructs pixel-target pretraining, full and partial supervised adaptation, frozen linear evaluation, and important structural changes. It distinguishes the supplied **arXiv 2111.06377v3, 19 December 2021**, from its **CVPR 2022** publication and the authors' later PyTorch release. The PDF has 14 pages, including Appendices A–C and additional visualizations. The release identifies itself as a GPU reimplementation of the original TensorFlow/TPU work. Its recipes and pooling conventions must not silently replace the paper's. [P1, C1]

The method is useful when unlabeled images are available and a substantial encoder will subsequently be adapted with labels. It is not a guarantee that a frozen representation is linearly separable, that plausible reconstructions are correct, or that a smaller downstream dataset will benefit. No model was trained or executed for this report.

## Method coverage

| Method or choice | Treatment and consequence |
|---|---|
| Uniform subset masking; visible-only encoder | Complete construction, including spatial positions and inverse permutation. Masking values while retaining all tokens does not reproduce the computation. |
| Full-sequence decoder; raw or normalized pixels | Complete masked-only objective and target convention. Neither decoder output nor loss is a downstream recognition prediction. |
| Full fine-tuning, partial fine-tuning, linear probing | Separate state conversions, objectives, parameter groups and final artifacts. Linear probing freezes the representation, not necessarily the classifier's normalization statistics. |
| Mask ratio/pattern, decoder size, image geometry, encoder depth | Implementable adaptations with weight mapping, initial gradients, training changes and comparisons. |
| A video transfer and an absolute-intensity target extension | Explicit proposals with bounded guarantees; not reproductions of VideoMAE or claims of new research. |
| Discrete visual tokens and principal-component targets | Evidence alternatives in Table 1/7, not second complete pipelines. Their separately trained tokenizer or fitted basis is not necessary to implement pixel MAE. |
| Detection and segmentation | Published transfer evidence and interface requirements. Mask R-CNN, feature pyramids and UperNet are inherited applications, not reconstructed detectors here. |

## Construction and development

Denoising autoencoders already learned representations by recovering clean inputs from corrupted observations. A vision Transformer already supplied patch projection, positional information and attention blocks. MAE changes which tokens reach the encoder and separates representation learning from full-resolution reconstruction. This is a changed training system, not a new attention formula. [P1 §2; S1]

The closest masked-image predecessor inspected here is **BEiT**, whose June 2021 version retains mask embeddings in the encoder sequence and predicts discrete labels from a separately trained image tokenizer. Its settings include roughly 40% block masking. MAE instead removes masked patches from the encoder, uses a separate decoder and obtains useful results with pixel targets and a much larger missing fraction. BEiT's own pixel-target ablation performs worse within its recipe; that does not contradict MAE's different system. Do not credit a single target substitution for the complete difference. [S2 §§2.3–2.5, Table 4]

Later **MaskFeat** provides a competing target explanation: normalized histograms of oriented gradients impose useful local invariances without a learned tokenizer. Its image experiment reports 83.6% for these targets against 82.5% for pixels, whereas combining both gives 82.3%, under its own 300-epoch ViT-Base setup. This supports checking target properties and loss coupling; it does not isolate the cause of MAE's results. [S3 §5.2, Tables 12–13]

Later **VideoMAE** changes the missing-data pattern to tubes shared across time and studies 90–95% masking. Neighboring frames can otherwise expose nearly identical content. This makes the observation process, rather than a universal 75% rule, the transferable idea. Its video evidence does not prove that all temporally correlated data need that ratio. [S4 §3, §4.2]

## What the diagrams establish

All figure pages were actually viewed, including the supplementary examples; see the inspection record for page locations.

- **Figure 1, page 1:** visible patch embeddings enter the encoder; only the decoder receives the added mask tokens. The diagram's spatial arrangement is explanatory: a real implementation must retain original patch identities after shuffling. Its caption states that downstream recognition discards the decoder; the drawing itself depicts pretraining.
- **Figures 2–4, pages 2–3:** reconstructions can be plausible while differing from the hidden original. Visible-patch predictions can be poor because they are not supervised. The 80% examples and the 75/85/95% application examples are not all training configurations. Replacing visible outputs with original pixels makes a useful composite, but changes what is being displayed.
- **Figure 5, page 4:** fine-tuning and linear-probe curves have different vertical scales and different sensitivities to masking. The broad fine-tuning range does not mean identical frozen representations. No uncertainty interval is plotted.
- **Table 1, page 5; Figure 6, page 6:** random, grid and block masks change spatial information, not just the number of visible patches. Sharper grid reconstructions do not imply better recognition features. Decoder capacity can strongly affect linear probing while barely changing full fine-tuning.
- **Figures 7–9, pages 6–7:** training-length points are separately scheduled runs, not checkpoints along one long schedule. Partial fine-tuning changes both the permitted adaptation and, in the reported comparison, the chosen training duration. These figures cannot identify representation quality independently of the evaluation procedure.
- **Tables 4–7, page 8; Tables 8–13, pages 11–12; Figures 10–11, pages 13–14:** transfer, recipes, robustness and uncurated reconstructions qualify the headline results. The larger input in Table 13 improves several accuracy measures but worsens ImageNet-C error for the Huge model, from 33.8 to 36.8. Resolution is not a uniformly beneficial robustness adjustment.

## Evidence and possible causes

The default Table 1 experiment is ViT-Large with 800 pretraining epochs, 75% masking and raw pixel targets. Removing encoder mask tokens changes fine-tuning accuracy from 84.2% to 84.9% and linear probing from 59.6% to 73.5%; the table reports a 3.3-fold operation reduction. This is evidence for the combined change in encoder distribution and computation, not just a faster implementation of an unchanged forward function. [P1 Table 1c]

A one-block decoder gives 84.8% fine-tuning and 65.5% linear probing; eight blocks give 84.9% and 73.5%. The decoder can absorb reconstruction-specific work, but that causal interpretation is not uniquely established by those numbers. Optimization, where information resides, and compatibility with the particular classifier are competing accounts. Choose decoder capacity against the intended deployment evaluator and total pretraining cost. [P1 Table 1a]

Normalized pixels improve that baseline from 84.9% to 85.4% fine-tuning, while discrete-token targets give 85.3%. Target normalization changes what the loss rewards; it is not merely a numerical accelerator. Table 7 finds small differences between normalized pixels and tokens across larger systems. The paper calls these statistically insignificant, but the displayed table supplies no trial distribution or interval; use the observed proximity, not a stronger equivalence claim. [P1 Tables 1d, 7]

The best Table 3 entries use normalized targets and 1600 epochs: Base 83.6%, Large 85.9%, Huge 86.9%, and Huge at larger input size 87.8%. These differ from the default ablation recipe. Strong supervised competitors use different regularization and schedules. Table 2's roughly 2.8–4.1-fold wall-clock gains are for specified TPU systems; its Huge masked-encoder baseline is estimated from ten epochs. A quarter-length encoder does not imply a sixteen-fold end-to-end speedup because projection, multilayer perceptrons, the full decoder and backward work remain. [P1 Tables 2–3, Appendix A]

The actionable conclusion is conditional: visible-only computation is directly reconstructable; favorable feature learning depends on the target, mask, encoder/decoder division and downstream adaptation. To distinguish causes, compare the original structure/recipe, a changed structure under that recipe, the changed structure with budgeted retuning, and the original with equal tuning effort. A failed retuning search still does not prove a capacity limitation. Keep data, labels, crop policy, total compute and evaluation access explicit.

## Implement the method

### 1. Fix the image and patch contract

Let a batch be $X\in\mathbb{R}^{B\times H\times W\times 3}$, after a recorded crop, flip and channel normalization. Require positive dimensions divisible by patch side $p$. Write $h=H/p$, $w=W/p$, $L=hw$, and $F=3p^2$. The tutorial uses row-major patch order and, inside a patch, row, column, then color. Patch vectors are $P\in\mathbb{R}^{B\times L\times F}$. `unpatchify` is the exact inverse permutation and reshape; it is not a second learned operation.

For the release's pretraining setup, convert RGB to unit-range values, randomly crop/resize to 224 using bicubic interpolation with area range $[0.2,1]$, apply horizontal flipping, and normalize by ImageNet channel means $(0.485,0.456,0.406)$ and standard deviations $(0.229,0.224,0.225)$. Labels returned by the data loader are ignored. Record the crop aspect-ratio distribution, fallback and interpolation implementation; they are preprocessing dependencies, not specified by the MAE mechanism. For an independent tutorial implementation, choose and record these once rather than claiming an unspecified crop sampler exactly reproduces C1. At evaluation, use a fixed resize/center-crop policy and the same channel normalization; do not resample a training mask for classification. [C1 `main_pretrain.py`, P1 Table 8]

Project each patch with a learned affine map to encoder width $D$. A convolution with kernel and stride $p$ is equivalent only after reconciling its channel-first kernel layout with this pixel order. Do not include pixels from masked patches in any encoder statistic or preprocessing fitted per image. Global channel constants fitted on training data are acceptable; whole-image content-dependent normalization would expose hidden-image statistics.

Use fixed two-dimensional sine/cosine position vectors in pretraining. For width divisible by four, each axis receives half the coordinates, with frequencies $\omega_j=10000^{-j/(D/4)}$ for $j=0,\ldots,D/4-1$. Concatenate the sine and cosine values for the column, then those for the row. Give the separate class token a zero positional vector. The decoder has its own vectors at its own width. This ordering matches the inspected helper; changing it requires permuting associated weights or accepting changed initial behavior. [C1 `util/pos_embed.py`]

### 2. Select visible patches without losing their identities

For each image independently, draw a uniform random permutation $\pi$ of $\{0,\ldots,L-1\}$. Set $K=\lfloor(1-r)L\rfloor$, with masking fraction $r$, and require $1\le K<L$. Keep the first $K$ indices; retain the full inverse permutation. Add spatial positions **before gathering**, or gather positions with exactly the same indices. At $H=W=224$, $p=16$ and $r=0.75$, there are 196 patches, 49 visible patches and 147 masked targets. The encoder processes 50 tokens including the class token; the decoder processes 197.

```text
prepare_visible(image, permutation):
    patches = split_into_row_major_patches(image)
    embedded = patch_affine(patches) + encoder_position_grid
    ids_keep = permutation[0:K]
    inverse[permutation[j]] = j for every j in 0..L-1
    visible = gather(embedded, ids_keep)
    tokens = prepend(class_token, visible)
    mask_original[permutation[0:K]] = 0
    mask_original[permutation[K:L]] = 1
    return tokens, inverse, mask_original, patches
```

The permutation is discrete data-loader state; no gradient is taken through sampling or indices. Gathered embeddings, encoder parameters and the class token receive gradients. A masked input patch has no path through patch projection in that forward pass, although shared projection parameters learn from the visible patches.

### 3. Encode, restore and decode

Use pre-normalization Transformer blocks. For token matrix $Z$, apply layer normalization across features, project packed queries/keys/values, split into $a$ heads of width $d=D/a$, and compute $\operatorname{softmax}(QK^\top/\sqrt d)V$ across keys. There is no causal mask: all visible tokens may interact. Concatenate heads, apply an output projection and add the residual. Apply a second feature normalization, a two-layer multilayer perceptron with hidden width $4D$ and Gaussian error linear unit activation, then another residual. The encoder ends with feature normalization. The decoder uses the same block form at its smaller width. Normalization epsilon is $10^{-6}$ in the inspected construction. [C1 `models_mae.py`]

```text
reconstruct(encoded_tokens, inverse):
    projected = affine_to_decoder_width(encoded_tokens)
    projected_class = projected[0]
    visible_sequence = projected[1:]
    shuffled_patches = concatenate(visible_sequence,
                                  repeat(shared_mask_token, L-K))
    original_order = gather(shuffled_patches, inverse)
    decoded_input = prepend(projected_class, original_order)
    decoded_input += decoder_positions_in_original_order
    for block in decoder_blocks:
        decoded_input = pre_norm_transformer_block(decoded_input)
    decoded = final_decoder_norm(decoded_input)
    prediction = pixel_affine(decoded[1:])
    return prediction                         # one F-vector per original patch
```

The class token never participates in patch shuffling. With four patches, $\pi=[2,0,3,1]$ and $K=2$, the inverse is $[1,3,0,2]$. The restored decoder patch inputs are $[e_0,m,e_2,m]$, with mask $[0,1,0,1]$. Gathering the encoder sequence itself with the inverse fails because it contains only two patch entries; appending mask tokens first is necessary. Reusing the permutation instead of its inverse can silently attach predictions to the wrong targets.

Published encoder configurations are Base: width 768, 12 blocks, 12 heads; Large: width 1024, 24 blocks, 16 heads; Huge: width 1280, 32 blocks, 16 heads. Base/Large use patch side 16 and Huge uses 14. The usual decoder has width 512, eight blocks and 16 heads. All learned branches start active; there is no teacher, queue, stop-gradient target network or momentum encoder. [P1 Appendix A; C1]

Initialize learned linear maps with Xavier uniform and zero biases; use one joint fan calculation for a packed query/key/value matrix rather than three separately initialized matrices. Initialize the flattened patch-projection weight similarly, the class and mask tokens with Gaussian standard deviation 0.02, and normalization scales/biases to one/zero. Set patch-projection bias to zero in this tutorial: C1 explicitly resets its weight but leaves the convolution bias to its library constructor, so this is a declared micro-convention rather than an exact replay. Fixed positions are excluded from optimization. No dropout or stochastic depth is needed in the pretraining tutorial. [C1 initialization; P1 Table 8]

### 4. Form targets and reduce the masked loss exactly once

Raw targets are the normalized-image patch vectors $P$, not unnormalized byte values. For normalized targets, compute each patch's mean $\mu_{bi}$ and sample variance $v_{bi}$ across its $F$ entries, then set $T_{bi}=(P_{bi}-\mu_{bi})/\sqrt{v_{bi}+10^{-6}}$. Sample variance here uses divisor $F-1$, matching the release's default variance operation; do not silently substitute population variance. The API's renamed correction argument is documented separately. [C1 `forward_loss`; S5]

With binary mask $M$ equal to one for hidden patches, the objective is

$$
\mathcal L=\frac{\displaystyle\sum_{b,i}M_{bi}\left[\frac1F\sum_{f=1}^{F}(\widehat P_{bif}-T_{bif})^2\right]}{\displaystyle\sum_{b,i}M_{bi}}.
$$

Targets and their normalization statistics are data, with no gradient. Only masked prediction rows receive direct output-loss gradients; attention allows those rows to send indirect gradients through visible decoder rows and all visible encoder tokens. A constant prediction has no special protection against this loss. Visible-patch reconstruction quality is not optimized directly.

For accumulated microbatches or unequal workers, aggregate **unnormalized masked-error sums and masked counts**, then divide once. To avoid storing all graphs, precompute the intended window's total count, backpropagate each local sum divided by that global count, and sum worker gradients. If the distributed runtime averages gradients, multiply the local contribution by the worker count instead. Do not perform both corrections. Equal-size, equal-mask batches permit averaging microbatch means; otherwise that changes the objective. Reject an empty masked set before division.

For visualization, unpatchify predictions and invert the global channel normalization only for raw-target models. A normalized-target model does not predict each hidden patch's absolute mean and scale. Using its hidden ground-truth statistics to invert normalization would be an oracle visualization, not usable inpainting. Keep original visible pixels when making a composite, and label it as such. [P1 Figures 2–3; C1 `PRETRAIN.md`]

### 5. Train with an explicit state and schedule

The paper's usual pretraining optimizer is AdamW with first/second moment factors $(0.9,0.95)$, weight decay 0.05, batch size 4096, base learning rate $1.5\times10^{-4}$ and 40 warmup epochs. Scale the published base rate by effective batch size divided by 256, giving peak 0.0024 at batch 4096. This is the source recipe, not a universal scaling law. The best result uses 1600 epochs; common release instructions use 800. The parser's bare defaults differ from those instructions. Always save the resolved configuration. [P1 Tables 3, 8; C1 `PRETRAIN.md`, `main_pretrain.py`]

The tutorial excludes biases and one-dimensional normalization parameters from decay, includes trainable token vectors, and excludes fixed positions. Reset optimizer state when changing the objective or architecture unless an explicit compatible-state mapping is justified. For parameter $\theta$ and gradient $g$, AdamW updates moving moments $m\leftarrow\beta_1m+(1-\beta_1)g$ and $v\leftarrow\beta_2v+(1-\beta_2)g^2$, bias-corrects them by the successful step count, then applies decoupled decay and $\widehat m/(\sqrt{\widehat v}+\epsilon)$. Use an explicitly recorded optimizer epsilon, here $10^{-8}$ as a tutorial choice.

Define total intended successful updates $U$ and warmup updates $U_w<U$. For zero-based successful-update index $u$, use multiplier $(u+1)/U_w$ during warmup and $\tfrac12[1+\cos(\pi(u-U_w)/(U-U_w))]$ afterward; omit warmup if $U_w=0$. Multiply by the parameter-group peak rate. This explicit successful-update clock differs from C1's fractional-epoch clock, which can advance when a mixed-precision step is skipped. Preserve that distinction when comparing recipes.

```text
initialize parameters, zero optimizer moments, update_count = 0
initialize sampler, crop/mask random generators, optional loss scaler
while update_count < total_updates:
    realize all crops and independent permutations for this accumulation window
    global_hidden_count = all_workers_sum(sum of masked-patch counts over its microbatches)
    if global_hidden_count == 0: return invalid_window with the last committed state
    zero gradients
    for microbatch in window:
        use the same crops/masks counted for the window; encode visible tokens, restore and decode
        # First apply checkpoint channel normalization to the realized crop once, as for the encoder.
        target = stop_gradient(patchify(encoder_input_images))  # [B,L,F], same normalized crop
        # "Raw" patch targets keep these values; the option below further standardizes each patch.
        if normalized_pixel_targets:
            require F > 1
            centered = target - mean(target, axis=features, keepdims=True)
            target = centered / sqrt(sum(centered^2, axis=features, keepdims=True)/(F-1) + 1e-6)
        error[b,j] = mean_f((prediction[b,j,f] - target[b,j,f])^2)
        local_sum = sum(error[b,j] for positions where mask[b,j]==1)
        backpropagate local_sum / global_hidden_count
    sum gradients across workers, with the declared reduction convention
    unscale if needed; verify finite loss, gradients and normalization counts
    compute candidate AdamW moments and parameters using this update's rate
    verify candidate parameters and moments before committing them
    if invalid: discard candidate, clear gradients, lower scaler if applicable
                retain previous parameters/moments/update_count; bound retries
    else: commit candidate; update_count += 1; update scaler if applicable
    at checkpoint boundaries save complete committed state
return the final valid pretraining checkpoint, or an explicitly incomplete one
```

The tutorial flushes a shorter final accumulation window using its actual count; alternatively reject it before training. C1 steps only at complete accumulation boundaries. Sampling can advance after a rejected window, but persist the resulting sampler/random state and record the skip. Activation recomputation must reuse the same mask and stochastic draws, not draw a different training problem during backward. Layer normalization has no running-average buffers to reconcile.

A resumable checkpoint contains weights, fixed positions, geometry, target convention, preprocessing, optimizer moments, successful-update count, schedule horizon, scaler, data order/cursor and per-worker random-generator states. C1 saves model, optimizer, epoch, scaler and arguments, but does not establish exact mid-epoch replay of all those states. A failed run may return its last valid checkpoint with consumed budget and failure reason; it must not label it the planned completed run. No loss-based pretraining checkpoint selection implies best recognition. For downstream selection, specify validation data and metric beforehand, prefer the earlier checkpoint on ties, and evaluate the selected artifact once on the held-out test set.

### 6. Convert the checkpoint to a recognition system

**Full fine-tuning.** Remove decoder projection, decoder blocks, mask token and pixel head. Preserve patch projection, class token and encoder blocks. Feed every patch in original order with no masking. A class-token classifier uses the encoder's final normalization and its class output. The release's default global-pool classifier instead averages patch tokens **before** final normalization, removes the old final encoder norm, and creates a new norm after pooling. Mean of normalized tokens and normalized mean are different functions. Retain the class token in attention even when its output is not pooled. [P1 A.1; C1 `models_vit.py`, `main_finetune.py`]

For the pool variant, initialize the new norm to unit scale/zero bias; do not pretend its parameters are the old encoder norm. Initialize the class head with small random weights (release standard deviation $2\times10^{-5}$) and zero bias. The tutorial makes the position table trainable during fine-tuning and records that change; the pretraining table was fixed. Use a new optimizer. Verify every missing and unexpected checkpoint key against the intended decoder removal, norm replacement and new head; unrestricted non-strict loading can hide a missing encoder block.

Train on labeled examples with cross-entropy. For a mixed soft label $y$, use $-\sum_c y_c\log\operatorname{softmax}(z)_c$. Mixing and label smoothing must have one declared composition; do not apply smoothing twice through the loader and loss. The new nonzero head sends small but generally nonzero gradients to the backbone from the first update. A zero head would initially block those backbone gradients. Return logits or probabilities in a saved class order, the selected weights and inference preprocessing; discard optimizer state for inference only.

The paper's Table 9 uses AdamW $(0.9,0.999)$, weight decay 0.05, base rate $10^{-3}$, batch 1024, five warmup epochs, layer decay 0.75 and 100 epochs for Base or 50 for Large/Huge. It includes label smoothing 0.1, mixup 0.8, CutMix 1.0, RandAugment and stochastic depth. Release commands use different model-specific base rates, layer decay and drop-path rates and include random erasing. Treat these as separate recipes; do not form an undocumented hybrid. The complete minimal teaching path can omit mixing/strong augmentations and use plain cross-entropy, but then it is explicitly not the published accuracy recipe.

For $n$ encoder blocks, assign group zero to patch/class/position parameters, group $j+1$ to zero-based block $j$, and group $n+1$ to the final norm/head. Multiply group rates by $\gamma^{n+1-g}$ for group $g$. Larger $\gamma$ updates early layers more aggressively relative to the head. Copying the source's peak rate without its batch, grouping or duration changes its meaning. Increasing resolution or reducing batch requires revisiting the effective batch and peak separately from positional adaptation. [C1 `util/lr_decay.py`]

**Partial fine-tuning.** Choose a suffix of encoder blocks plus the final norm/head to train. Freeze all earlier parameters, exclude them from decay and optimizer updates, and keep stochastic behavior off in the frozen prefix. Compute that prefix without a gradient graph if its outputs feed only the trainable suffix. Keep the same feature/pooling convention across comparisons. The paper chooses among 50/100/200-epoch partial schedules; matching its outcome requires accounting for that tuning budget. Do not interpret its one-block gain as the result of changing only one variable. [P1 Figure 9, §4.3]

**Frozen linear probing.** Freeze the full encoder and choose the class-token representation after its final norm. Fit only a linear head. The release inserts an affine-free batch normalization layer before this head, with epsilon $10^{-6}$; its running mean/variance are additional training state. Keep encoder behavior fixed, update classifier statistics on training batches only, and freeze those statistics for validation/inference. Local batch normalization requires at least two examples per feature; gradient accumulation does not create a larger normalization batch. Small-batch alternatives need a different declared protocol, such as training-only fixed feature statistics.

For the tutorial's probe normalization, calculate statistics and store running buffers in float64, initializing the running mean to zero and running variance to one. Normalize each training microbatch with its population variance, but update the running variance with that batch's sample variance. Use running-state update $s\leftarrow0.9s+0.1s_{\mathrm{batch}}$, independently on each worker; this tutorial does not silently synchronize local statistics. Stage these buffers through an accumulation window. Check each batch statistic, normalized feature before and after its model-type cast, candidate running mean and candidate running variance before use or commit: all values must be finite, variances nonnegative and computed normalization denominators finite and strictly positive. Combine any invalid flag across workers before an update decision. Commit staged buffers only together with valid candidate optimizer parameters/moments; otherwise reject the update on every worker, restore prior buffers and clear gradients. A finite loss or successful scaler check alone is insufficient to validate buffers. This precision and rollback policy is a declared tutorial choice, not a claim about the release's scaler behavior. The variance distinction and momentum convention agree with the documented normalization operation. [S6]

Predetermine worker zero as the owner of inference normalization statistics, without selecting it by validation accuracy. Before each validation, make an inference copy of the synchronized classifier weights and worker zero's committed buffers, then distribute that same copy to every evaluator. Evaluate and select that artifact, and export exactly its weights, statistics and class order. Validation must not overwrite live per-worker training buffers. For resumption, save and restore every worker's own buffers with the common parameter/optimizer state and its data/random state; preserve worker assignment and count, or declare a changed normalization protocol. Thus distributed validation never combines predictions from different local running-statistic models, and the score identifies the model actually returned.

The paper's probe recipe uses layer-wise adaptive rate scaling (LARS), momentum 0.9, zero decay, base rate 0.1, batch 16384, ten warmup epochs and 90 total epochs with cosine decay. Release instructions recommend 90 epochs for Base and 50 for Large/Huge; these are different evaluation budgets. A complete teaching update for matrix weights is: form gradient $g$; compute trust factor $q=0.001\|W\|/\|g\|$ when both norms are nonzero, otherwise use one; update momentum buffer $b\leftarrow0.9b+qg$, then $W\leftarrow W-\eta b$. Apply ordinary momentum updates to one-dimensional bias. Initialize classifier weights with standard deviation 0.01 and zero bias. This captures the inspected release's non-Nesterov update at zero weight decay. Apply the same finite-candidate checks and successful-update schedule contract as above to LARS parameters and momentum, and save them with normalization buffers on resume. [P1 Table 10; C1 `util/lars.py`, `main_linprobe.py`]

At inference the affine-free normalization can be folded into the linear head: $W'=W\operatorname{diag}((v+\epsilon)^{-1/2})$ and $b'=b-W'\mu$, for column-vector features and saved running statistics. This equality holds in evaluation mode, not while batch statistics change. Validate loaded means/variances and denominators as above; calculate the folded parameters in float64 and check them before and after the inference-type cast. An invalid state or derived head returns an invalid-model result and cannot enter selection or export. Export the valid folded head or preserve the validated normalization buffers. Count unique validation examples once; distributed padding duplicates must not silently enter the accuracy denominator.

## Use and adapt the method

### Choose a deployment-relevant evaluator first

For a frozen embedding service, compare frozen-head or nearest-neighbor behavior under a fixed feature convention; full fine-tuning accuracy is insufficient. For a task-specific classifier, label access, regularization and adaptation budget belong to the method comparison. For dense prediction, keep the spatial encoder tokens and define how multiple block outputs become spatial scales; the paper's detector uses four block groups and convolutional resizing. A class-token-only export throws away that interface. Unlabeled pretraining and supervised adaptation datasets need split and duplicate controls appropriate to the deployment, even though labels are ignored during pretraining.

### Change the mask ratio or spatial pattern

Reuse all weights and fixed positions; change only the retained-index generator and its inverse. The following bounded block sampler is a tutorial alternative, not a claim to reproduce the paper's unspecified block generator. Its inputs are grid height/width, requested hidden count $M=L-K$, inclusive integer ranges for block height and width, and a random generator. Require valid ranges within the grid and $1\le M<L$. A concrete starting policy uses block sides from one quarter to one half of each grid side, rounded down and clamped to at least one; these are comparison settings, not established optima.

```text
hidden = empty set; attempts = 0
while size(hidden) < M and attempts < 4*L:
    sample height and width uniformly from their configured integer ranges
    sample top-left uniformly from all placements fitting the grid
    fresh = row-major indices in that rectangle not already in hidden
    add the first min(size(fresh), M-size(hidden)) entries to hidden
    attempts += 1
if size(hidden) < M:
    uniformly sample the missing count without replacement from its complement
    add those indices; record the fallback count
verify exactly M unique in-range hidden indices and a nonempty complement
permutation = sorted(complement(hidden)) followed by sorted(hidden)
construct its inverse and the original-order mask as in the image pipeline
```

Overlaps add no duplicates. Overshoot truncation can produce a partial rectangle and a row-order bias; fallback introduces isolated random holes. Record both truncation and fallback frequencies so the actual information pattern remains interpretable. The finite attempt limit and complement fill guarantee termination. Use actual hidden counts in the loss and reject invalid masks before gathering. Existing weights remain shape-compatible, but the forward function and gradient participants change immediately. Keeping the loss normalized by hidden count does not keep its difficulty or gradient variance fixed.

Compare random and block masks at the same hidden count, then compare ratio changes at both matched images and matched measured compute. First examine whether reconstructions merely copy local texture or become uninformative. If loss becomes unstable, inspect target scale, retained count and gradient norms before reducing the peak rate or lengthening warmup. A change of mask alone introduces no new parameter group and does not require a reset merely by definition; for a controlled new experiment, restart from the same checkpoint and optimizer boundary. More aggressive masking may save encoder work while requiring longer learning; choose duration against downstream validation, not reconstruction loss alone.

### Shrink the decoder or change encoder depth

For a decoder-only reduction, keep the pretrained encoder untouched; copy selected decoder blocks when dimensions match, or initialize a new decoder/projection/head with the rules above. The encoder's immediate recognition function is unchanged if exported before further pretraining. Its next gradient is changed because the reconstruction pathway changed. A smaller randomly initialized decoder can initially dominate error; compare a lower encoder rate with the full rate while giving the new decoder its own warmup. Do not freeze the encoder indefinitely if the goal is new representation learning. Observe encoder gradient norms and downstream scores alongside masked loss. Table 1 warns that decoder shrinking can damage frozen features even when fine-tuning recovers.

Adding a pre-normalization encoder block can preserve the **current forward function** by zeroing its attention output projection and second multilayer-perceptron projection, with their biases zero. Initialize its internal query/key/value and first multilayer-perceptron maps normally, and leave both residual paths intact. On the first backward pass the zero output maps can learn, while their upstream maps receive zero gradients through those branches. After the output maps move, upstream learning begins; independently initialized internals break intended symmetry. Use new optimizer moments for the inserted block, map retained blocks by identity, and recompute layer-rate groups after insertion. Check the conversion equality before training, then separately compare unchanged-recipe and retuned performance. Longer networks still change activation/gradient accumulation once branches open; inspect residual-to-stream norms before adjusting peak rate, warmup or explicit branch scales. Deleting blocks or widening hidden features has no analogous blanket preservation guarantee. Width changes also require coordinated projection, attention-head and normalization mappings; this report prioritizes depth and decoder changes rather than claiming an arbitrary width slice preserves the model.

### Change spatial resolution or patch size

With fixed patch size, copy projection/block weights and rebuild the patch grid. For continued fixed-position pretraining, generate the new two-dimensional position vectors under a declared coordinate convention. For a fine-tuned learned table, separate the class entry, reshape the spatial entries to their original grid, bicubically interpolate to the new grid, flatten, then restore the class entry. Reset changed-shaped optimizer moments. These are different positional choices and neither preserves the entire function at new image content. The release's input-size argument alone does not pass a new image size into its model constructor; configure both preprocessing and model geometry. [C1 entry points, `util/pos_embed.py`]

Changing patch size changes both projection fan-in and pixel-head output width. A complete conservative conversion copies dimension-compatible encoder/decoder blocks and tokens but **reinitializes the patch projection and pixel head**, rebuilds positions, and starts new moments for changed parameters. This sacrifices immediate function preservation explicitly. Warm up the new input/output maps; initially compare a reduced rate for copied blocks against uniform rates, and unfreeze all blocks for joint adaptation. Smaller patches increase sequence length and can expose more detail but raise attention cost. Track newly initialized projection gradients, masking granularity, target scale and downstream small-object/detail performance. Kernel resizing is a separate hypothesis needing its own scale convention, not an automatically correct reuse rule.

### Transfer the construction to video

The following is a concrete image-weight reuse proposal inspired by S4, not its exact experiment. Use clips shaped $B\times T\times H\times W\times3$, with positive $q$, $T$ divisible by $q$, and spatial dimensions divisible by $p$; reject incompatible clips rather than padding silently. Apply the same spatial crop/flip to all frames and partition into cubes of $q$ frames and $p\times p$ pixels. Let $n_t=T/q$. Index cube tokens by time first, then spatial row/column; inside each cube flatten time, pixel row/column and color. Cube target width becomes $3qp^2$, and total token count becomes $n_t hw$. Sample one spatial visible subset and repeat it over all cube times, then form the full original-order index map and inverse. Apply restoration and the actual masked-cube loss count to that map. Independent frame masks would reveal many static hidden locations in neighboring frames.

Copy Transformer blocks. Initialize each temporal slice of the input projection to the image projection divided by $q$, retaining its bias once. For a constant-frame cube, its projected content equals the image projection; this says nothing about later attention over the longer sequence. Initialize the pixel head anew and keep the decoder width. Construct **separate**, unshared trainable temporal tables $E_t\in\mathbb{R}^{n_t\times D}$ and $D_t\in\mathbb{R}^{n_t\times D_d}$, both initially zero; keep independent spatial position grids at those widths. Before visible gathering, add encoder spatial position plus $E_t[t]$ to each cube embedding. After full original-order restoration, add decoder spatial position plus $D_t[t]$ to every cube token, including hidden ones. The single class token gets a zero positional vector and is not assigned a cube time.

Encoder temporal entries receive gradients through visible cubes at their respective times; a repeated tube pattern leaves some visible spatial locations at every time. Decoder temporal entries can receive different gradients directly from different hidden-time targets even when their initial vectors coincide. Without these decoder entries, identical hidden rows at the same spatial location would remain indistinguishable across time under the shared Transformer operations. Distinct frame content also gives different gradients to copied temporal projection slices, allowing them to diverge. If all frames and targets are identical, temporal symmetry can persist; fixed small distinct temporal positions are an alternative that deliberately changes the initial function. Neither construction claims equality between the full video and image networks.

Use temporally consistent preprocessing, a split by source video, and masked cube counts in the loss. Start with the image-compatible mask ratio as a control, then compare more aggressive tube masking at matched update/compute budgets. Reinitialize the optimizer; give the changed input/head maps a warmup and inspect their gradients before raising the encoder rate. Save clip length, frame stride and spatial/temporal flattening conventions in the checkpoint. Evaluate with the deployment's clip sampling and an explicitly fixed aggregation rule, for example arithmetic mean of per-clip class probabilities over a fixed set of clip starts. No valid decoded clips returns an explicit invalid prediction, not an all-zero class score. Joint attention and a full decoder still limit long clips. A spatial grid is an invalid direct mapping for an unordered molecular graph: arbitrary node order and RGB pixel targets would encode the wrong invariances and supervision.

## Specific limits and candidate improvements

**Missing absolute intensity.** Per-patch normalization deliberately removes hidden-patch brightness and contrast. For a deployment requiring calibrated intensities, either train raw targets or add a separate masked-patch statistics head. A concrete proposed extension predicts mean $a$ and log-scale $s$ from each decoder token, alongside normalized pixels $z$. Define target scale $\sigma=\sqrt{v+10^{-6}}$, use squared losses for $a-\mu$ and $s-\log\sigma$, and reconstruct $a+\exp(s)z$. Initialize the two statistics-head output matrices and biases to zero. Initial predictions are mean zero/scale one; those heads receive gradients immediately, while their upstream contribution begins only once their weights move. The original pixel branch still trains the decoder from the first update.

```text
for each masked patch:
    normalized_error = mean_square(z - normalized_target)
    mean_error = square(a - target_mean)
    log_scale_error = square(s - log(target_scale))
loss = masked_mean(normalized_error + lambda_mean*mean_error
                   + lambda_scale*log_scale_error)
at inference, calculate in float64:
    reject nonfinite a, s or z
    reject s outside log(smallest_normal_float64)..log(largest_finite_float64)
    candidate_scale = exp(s); verify finite and strictly positive
    candidate_patch = a + candidate_scale * z; verify every value finite
    restore image layout; invert the saved channel normalization
    verify every derived image value finite before any cast
    cast to the declared output type; verify the cast values finite
    return the image only if every required patch passed; otherwise INVALID_IMAGE
```

For a composite, copy observed pixels into visible positions and use reconstructed patches only at hidden positions; state this display/output policy. The returned image is in the original unit-range RGB convention before normalization, with finite predictions left unclipped. Physical-range clipping is a separate visualization operation, not proof of calibrated intensities. Any invalid required patch invalidates the whole image; do not store, score or average it as a valid reconstruction. Return its failure reason and count, and require an explicit caller policy before excluding failed cases from evaluation. Even finite head outputs and a finite exponential can overflow in the product, sum, channel inverse or output cast, hence all four derived checks.

Choose positive loss weights by a bounded comparison of initial branch-gradient scales and downstream/intensity validation; save them as task choices. Do not describe an arbitrary value as generally optimal. Do not use hidden ground-truth statistics at inference. The nearest alternatives are P1's raw targets and S3's invariant targets; the added head is a proposed compromise, not claimed novel or superior. Reject it if extra losses weaken recognition without improving calibrated reconstruction under equal tuning. It adds small heads and targets, but still cannot recover unknowable content.

**Ambiguous hidden content.** Squared loss encourages a conditional mean; plausible alternatives can average into blurry patches. This is a representation limitation of the reconstruction objective, not missing benchmark evidence. A probabilistic decoder could model alternatives but introduces likelihood and sampling choices outside the necessary recognition method. The implemented choice here is to retain pixel MAE for feature learning and reject it as a guaranteed image-restoration system; accurate reconstruction and good recognition remain separate selection criteria.

**Full decoder sequence cost.** With encoder depth $n$, visible length $K$, decoder depth $n_d$ and width $D_d$, attention work includes terms proportional to $nK^2D+n_dL^2D_d$, alongside projection and feed-forward terms proportional to token count times squared width. Backward activations and optimizer moments add memory; validation uses the full encoder length. Decoder removal saves downstream state but does not eliminate full-image attention. Shrinking the decoder is the implementable first alternative above. Query chunking can reduce one score allocation, but training must recompute or free each chunk's graph to reduce peak storage; merely looping and retaining all chunks is insufficient. This report does not claim measured speed from asymptotic savings.

**Evaluation mismatch.** MAE's full fine-tuning gains do not ensure cheap frozen-feature deployment. Before paying for longer pretraining, hold a frozen-probe protocol fixed and compare it with an explicitly budgeted partial/full adaptation. Record feature pooling and normalization state. Otherwise a change in evaluator can be mistaken for a better representation.

## Remaining gaps and sources

The reconstruction and adaptations above are implementable teaching specifications. Exact historical TPU kernels, all augmentation internals and a complete deterministic replay of the original jobs are not recovered. Two attempts to fetch a presumed `timm` version tag returned missing-ref responses; library constructor defaults are therefore not treated as verified experiment settings. This does not prevent the explicit initialization and preprocessing contract from being used. Detection/segmentation heads and alternative target generators remain outside the reconstructed core. Proposed conversions have analytical initial-state properties only; their trained effects are unmeasured.

- **P1:** supplied PDF, [CVPR 2022 publication](https://openaccess.thecvf.com/content/CVPR2022/html/He_Masked_Autoencoders_Are_Scalable_Vision_Learners_CVPR_2022_paper.html). Primary locators: §§3–5, Figures 1–11, Tables 1–13, Appendices A–C. Supplied revision and hash are preserved in the source record.
- **C1:** [authors' MAE release at commit `efb2a8062c206524e35e47d04501ed4f544c0ae8`](https://github.com/facebookresearch/mae/tree/efb2a8062c206524e35e47d04501ed4f544c0ae8), 20 April 2022. Inspected model, three entry points, both training engines, position, layer-rate, schedule, LARS and checkpoint helpers, plus README/PRETRAIN/FINETUNE instructions. No code was executed.
- **S1:** Vincent et al., [Stacked Denoising Autoencoders](https://www.jmlr.org/papers/v11/vincent10a.html), 2010; abstract, used only for the corruption/recovery predecessor.
- **S2:** Bao et al., [BEiT, June 2021 version](https://arxiv.org/html/2106.08254v1), §§2.3–2.5, Table 4; encoder mask embeddings, token targets and changed comparison conditions.
- **S3:** Wei et al., [Masked Feature Prediction for Self-Supervised Visual Pre-Training](https://arxiv.org/html/2112.09133v2), CVPR 2022, inspected January 2023 revision, §5.2/Tables 12–13; target invariance and loss-combination evidence.
- **S4:** Tong et al., [VideoMAE](https://arxiv.org/html/2203.12602v3), NeurIPS 2022, October 2022 revision, §3/§4.2; temporal information exposure and tube masking.
- **S5:** [PyTorch variance documentation](https://docs.pytorch.org/docs/2.15/generated/torch.var.html), correction argument and pre-2.0 naming; used narrowly to disambiguate the target-variance convention.
- **S6:** [PyTorch batch-normalization documentation](https://docs.pytorch.org/docs/2.15/generated/torch.nn.BatchNorm1d.html), training and running variance plus momentum conventions; the tutorial separately declares buffer initialization and rollback policy.

## Review status

Review acceptance, formula parsing and repository tests do not establish model execution, benchmark reproduction or measured benefit.
