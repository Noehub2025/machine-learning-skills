# CoAtNet: combining convolution and global relative attention

## Conclusion and scope

CoAtNet provides a practical way to reserve expensive global interactions for coarse image features while retaining local processing at higher resolutions. Its reusable contribution is the combination of a staged convolutional hierarchy, attention with learned relative-position logits, and experiments on where to allocate convolution and attention. It does not establish that attention always has more capacity than convolution, or that relative attention implements an arbitrary convolution exactly.

This report teaches an image classifier through initialization, training, selection and inference, then gives implementable changes to resolution, downsampling, depth, normalization and channel capacity. It covers the standard CoAtNet-0 through CoAtNet-4 family and explains the larger variants' departures. Detection is a feature-interface use case; an inherited detector is outside this classifier's reconstruction. No model execution, training, benchmark reproduction or measured improvement was performed.

The supplied manuscript, P1, is **arXiv:2106.04803v2, 15 September 2021**, 18 pages including Appendices A.1–A.3. Its SHA-256 is `1d468281fe5924a616f43251fd9be5bcead36cbad7714e50849ae76a04a85056`. The filename year is the NeurIPS 2021 publication year. Page numbers below refer to this supplied version, including its JFT-3B additions. Sources were checked on 2026-11-10.

Several low-level conventions are not specified in P1. The tutorial makes them explicit rather than importing an unrelated library's defaults. It reconstructs the innovation and a complete usable variant, not the exact historical program or every reported checkpoint. These choices are called out where they affect comparisons.

## Method coverage

| Component | Coverage and reason |
| --- | --- |
| Convolutional stem and mobile inverted bottleneck convolution (MBConv) | Complete local feature path, channel gate, normalization and both stride placements. These determine what information reaches attention. |
| Global relative attention | Complete projections, signed two-dimensional offsets, softmax, output projection and resolution conversion. |
| Stage layout and scaling | Standard family, layer counts, first-block transitions, and the mixed third stage of the largest variants. |
| Supervised learning and transfer | Single-label objective, state updates, explicit tutorial preprocessing, historical recipe, changed label set, averaging and final outputs. Large-source sigmoid supervision is distinguished. |
| Important modifications | Concrete operations, reused and new state, first learning behavior, coupled training choices and diagnostic comparisons. |
| Limits and improvements | Irrecoverable downsampling, quadratic attention and positional transfer; nearest existing solutions and rejection criteria. |

Private JFT labels, historical image splits, complete augmentation code and exact normalization/initializer settings are not recovered. They bound score reproduction, not the ability to implement the core method. An exhaustive implementation of CoAtNet-6/7's large-data system, detection losses, or later MaxViT is not claimed.

## Construction and development

Start from an inverted bottleneck: expand channels with a pointwise convolution, mix neighboring locations with a depthwise convolution, and project back to a narrower representation. The residual path connects the narrow states. This structure predates CoAtNet; [MobileNetV2, Section 3 and Table 1](https://openaccess.thecvf.com/content_cvpr_2018/papers/Sandler_MobileNetV2_Inverted_Residuals_CVPR_2018_paper.pdf), explains this predecessor. CoAtNet uses expansion four, squeeze-and-excitation channel gates, Gaussian Error Linear Units (GELU), and pre-activation residual structure rather than simply copying MobileNetV2.

The other predecessor is multihead self-attention, already taught in the [Transformer report](transformer-2017-attention.md). Attention forms input-dependent spatial weights. CoAtNet adds a learned scalar for each signed image displacement to each head's logits. Relative scalar biases also predate it: [T5, Section 2.1](https://jmlr.org/papers/volume21/20-074/20-074.pdf), uses head-specific offset biases shared across layers and bucketed by distance. CoAtNet instead uses separate per-layer two-dimensional tables without distance bucketing. The [Swin report](swin-2021-shifted-windows.md) supplies a contrasting window-restricted use of relative bias; CoAtNet's standard late stages attend across their complete feature maps.

P1 Equations 1–3 motivate combining a static displacement preference with content-dependent similarity. For one head, the implemented attention weight is

$$
A_{ij}=\frac{\exp(q_i^\top k_j/\sqrt{d}+P_{r_i-r_j+H-1,\,c_i-c_j+W-1})}{\sum_{k=1}^{HW}\exp(q_i^\top k_k/\sqrt{d}+P_{r_i-r_k+H-1,\,c_i-c_k+W-1})}.
$$

Here $(r_i,c_i)$ is a zero-based position, $H,W$ are the current feature-grid dimensions, $d$ is head width, and $P$ is that layer and head's table. The scaled query/key form restores projections omitted from P1's motivational equations. The additive bias is **inside** softmax; adding it to probabilities afterward gives a different operator.

The analogy has limits. Softmax weights are nonnegative and sum to one for each query; a depthwise kernel can have signed, channel-specific weights. A head shares its spatial weights across that head's value channels. Output projections broaden the resulting function class but do not make one arbitrary depthwise kernel identical to the scalar-bias construction. Relative coordinates remove an explicit absolute-position dependence in this operator. Finite boundaries and strided sampling still prevent unconditional pixel-shift equivariance of the whole classifier.

The network then puts the two operations in different stages. The stem reduces resolution, S1 and S2 use MBConv, and S3 and S4 use relative attention plus feedforward blocks. This is the paper's C-C-T-T layout; the stem is excluded from those four letters. Both the convolutional middle stage and the attention stage grow when the family gets deeper. The engineering decision is an allocation of local processing, global interaction and resolution, not merely the addition of attention to an unchanged convolutional model. [P1 Sections 2–3](https://arxiv.org/abs/2106.04803v2).

## What the diagrams establish

All four figures were viewed as rendered pages, not inferred from extracted captions.

| Source | Visual observation and implementation consequence |
| --- | --- |
| Figure 4, page 14 | Two stem convolutions feed repeated MBConv stages, followed by two repeated attention/feedforward stages, global pooling and a fully connected output. Each attention block has two residual additions. The drawing omits gates, normalization and first-block transition details; Appendix A.1, not the drawing alone, supplies them. |
| Figure 1, page 5 | Separate training-loss and evaluation panels compare five layouts over updates, with different loss scales for ImageNet and JFT. The low-data ordering differs from the large-data ordering. Loss and accuracy are different quantities, so their vertical separation is not a numerical generalization gap. There are no uncertainty bands. |
| Figure 2, page 7 | The ImageNet-only comparison plots top-1 against floating-point operations at image size $224\times224$. It does not measure latency or isolate one design change. |
| Figure 3, page 7 | The transfer plot uses parameter count on the horizontal axis; its reference line is ViT-H with JFT pretraining. Data, training and architecture differ from the plotted ImageNet-21K models. |

Tables 3–12 were cross-checked visually where architecture, stride, schedule or attribution depends on the cells. Table 10 has merged cells: reading its text extraction alone can assign a training setting to the wrong phase. Table 12 is also consequential: S3 of CoAtNet-6/7 contains MBConv and Transformer blocks at different channel widths, not only repeated attention.

## Evidence and possible causes

P1's controlled comparisons are more useful for engineering than its headline rankings, but their scope still matters.

| Observation in P1 | Supported judgment and remaining competing explanation |
| --- | --- |
| Figure 1 uses roughly matched model size and computation, ImageNet for 300 epochs and JFT for three, without the main experiments' augmentation/regularization. | The chosen hierarchy and convolution allocation work better under these recipes. The experiment jointly changes stem, spatial progression and operators. Finite-budget optimization is not a proof of representational capacity, and its rankings need not survive retuning. |
| Table 2: C-C-T-T and C-T-T-T obtain JFT precision at one of 34.40 and 34.36, then ImageNet top-1 of 82.39/81.78 at $224\times224$ and 84.23/84.02 at $384\times384$. | Similar source scores do not imply equal transfer. The result favors the selected layout in this setting, with no uncertainty estimate establishing how stable the smaller difference is. |
| Table 6: relative bias changes ImageNet-only top-1 from 83.8 to 84.1 at $224\times224$ and from 85.3 to 85.7 at $384\times384$. Its transfer pair is 87.4/87.9. | A relatively direct reason to keep relative bias. It does not isolate translation behavior from optimization or learned spatial regularization. The transfer row does not name a complete checkpoint configuration; do not combine it with Table 7 as one controlled run. |
| Table 7: CoAtNet-2 stage depths change from $(2,2,6,14,2)$ to $(2,2,2,18,2)$ and top-1 drops from 84.1 to 83.4. Moving the opposite way to $(2,2,8,12,2)$ gives 84.0. | Removing too much local processing can hurt. A fixed block total does not guarantee fixed parameters or work because stages have different widths and resolutions. |
| Tables 8–9: doubling head width from 32 to 64 gives 83.9 rather than 84.1 for CoAtNet-2; moving stride into depthwise convolution improves CoAtNet-0 from 81.6 to 82.0 with operations increasing from 4.2 to 4.6 billion. | Head width and stride placement are quality/device-cost choices, not universally fixed ratios. Batch normalization and layer normalization perform similarly in the reported comparison; TPU speed observations are device-specific. |

The 88.56 top-1 result is CoAtNet-4 at $512\times512$, after ImageNet-21K pretraining with RandAugment and 150 rather than the standard 90 epochs, then fine-tuning. It is not the result of changing only attention. Table 5 reports 90.88 for CoAtNet-7 with JFT-3B; the adjacent sentence contains a stray 89.77 from the smaller-model result. The table, abstract and model description support 90.88, with the private-data and large-compute conditions retained. These are historical reported results, not results obtained here.

Later primary work narrows the original interpretation. [ConvNeXt, Section 2.1](https://arxiv.org/html/2201.03545v2), improves its ResNet-50 baseline from 76.1 to 78.8 with a changed training recipe before architecture modernization. This does not explain away CoAtNet's ablations, but it rules out treating old convolutional baselines as a fixed capacity ceiling. [MaxViT, Section 3.2 and Table 7](https://arxiv.org/html/2204.01697v4), combines local windows with sparse grid attention and reports benefits from early global interactions. Thus dense global attention confined to late stages is one cost allocation, not a necessary condition for useful global context.

For a new task, compare the original and changed operator first under one recipe, then give both equal tuning opportunities and total compute. Separate source training loss, selection accuracy, update stability and measured device cost. Restoration after retuning supports recipe mismatch as one cause; failure after retuning alone does not prove an information or capacity bottleneck. No such experiment was run for this study.

## Implement the method

### 1. Declare the grid, parameters and complete taught variant

Use channel-last tensors $X\in\mathbb R^{B\times H\times W\times C}$, where $B$ is batch size and $C$ channels. The core classifier accepts fixed image dimensions divisible by 32, each at least 32. Resize/crop before entering the network; do not silently append padded spatial tokens and average them as real pixels. RGB is the original input, but the first kernel can be constructed for another declared channel count.

The following is **CoAtNet-0's paper layout with explicit tutorial micro-conventions**:

| Stage | Output grid for a $224\times224$ image | Width | Blocks |
| --- | --- | --- | --- |
| S0 | $112\times112$ | 64 | Two $3\times3$ convolutions, first stride two |
| S1 | $56\times56$ | 96 | Two MBConv blocks |
| S2 | $28\times28$ | 192 | Three MBConv blocks |
| S3 | $14\times14$ | 384 | Five attention/feedforward blocks |
| S4 | $7\times7$ | 768 | Two attention/feedforward blocks |

Only the first block of each stage downsamples. Later blocks have equal input/output width and identity shortcuts. CoAtNet-1 changes the S2/S3 counts to 6/14; CoAtNet-2 additionally uses widths $(128,128,256,512,1024)$; CoAtNet-3 uses $(192,192,384,768,1536)$; CoAtNet-4 uses the same widths as CoAtNet-3 and counts 12/28 in S2/S3. P1 Section 4.1 specifies doubling from S1 through S4; S0 is independently chosen at or below S1. Table 3 supplies the exact widths.

For the tutorial, each MBConv expands its **input** width to $E=4C_{\mathrm{in}}$ and uses a channel-gate hidden width $R=\max(1,\lfloor C_{\mathrm{in}}/4\rfloor)$. P1 gives expansion and squeeze ratios but does not unambiguously specify their transition-width basis. This explicit choice must be recorded when comparing parameter counts; it is not a claim of exact historical counts. Attention projects the incoming width to total query, key and value width $C_{\mathrm{out}}$, with $n_h=C_{\mathrm{out}}/32$ heads. The feedforward hidden width is $4C_{\mathrm{out}}$.

Tutorial micro-conventions: use bias-free convolutional kernels; use biases in linear attention/feedforward, channel-gate and classification maps. The stem applies convolution, batch normalization and GELU twice. MBConv uses input batch normalization, GELU after expansion and after depthwise convolution, then a sigmoid channel gate and an unactivated output projection. No additional internal normalization is inserted. These fully specified choices fill P1's incomplete micro-architecture description and may differ from historical code. Layer normalization acts over channels separately at every location. Both norms use epsilon $10^{-5}$; batch normalization uses population variance over the declared current batch and spatial axes, with running mean/variance initialized to zero/one and updated by old weight 0.9. No batch statistics are estimated during inference.

Initialize ordinary dense and convolutional kernels independently with zero-mean normal variance $1/f_{\mathrm{in}}$, where fan-in counts actual connected inputs, hence nine for a $3\times3$ depthwise kernel. Biases are zero, normalization scale/offset are one/zero, and relative tables are zero. These are declared starts, not recovered author settings. Random content projections already break symmetry across heads when their position tables start at zero. Independent positions receive gradients through different query/key pairs. Initial gates have sigmoid outputs determined by their random two-layer maps; they are not forced to one or assumed function-preserving.

Use explicit same-size padding for stride-one spatial convolution. For stride-two $3\times3$ stem convolution on an even grid, pad one on bottom/right and zero on top/left, then sample with stride two (a declared SAME convention). Tutorial pooling is nonoverlapping $2\times2$ max pooling with stride two and no padding. The first pointwise convolution's stride-two samples start at the top-left. Pooling and subsampling have matching output indices but different receptive fields. These alignment conventions must accompany a checkpoint; another library's padding or pooling kernel is not automatically equivalent.

### 2. Local blocks and stage transitions

Squeeze-and-excitation means taking a spatial average for each channel, mapping through a small hidden layer and sigmoid, then multiplying each spatial feature by its channel's gate. The gate depends on the same image's features; it is differentiable, not detached.

```text
MB_BLOCK(x, output_width, downsample, state, training):
    z = BatchNorm(x, state, training)
    expanded = GELU(Pointwise(z, width=4*input_width,
                             stride=2 if downsample else 1))
    local = GELU(Depthwise3x3(expanded, stride=1, symmetric_padding=1))
    summary = mean(local, axes=[height, width])
    gate = sigmoid(Dense(GELU(Dense(summary, gate_hidden)), expanded_width))
    branch = Pointwise(local * broadcast_spatial(gate), output_width)
    skip = Pointwise(MaxPool2x2(x), output_width) if downsample else x
    return skip + DropPath(branch, block_drop_rate, training)
```

`Pointwise` mixes channels with a $1\times1$ kernel; `Depthwise3x3` applies an independent spatial kernel to each channel. `DropPath` draws one Bernoulli keep decision per example for a whole residual branch and divides a kept branch by its keep probability. At evaluation it is identity. Assign a linearly increasing drop rate over all non-stem blocks; reuse a block's rate for its two attention/feedforward branches with independent masks. This schedule is a tutorial convention; P1 reports maximum rates without fully describing their allocation. Require every drop rate below one.

The shortcut remains unnormalized. On a downsampling block, the main branch's pointwise convolution has stride two **before** the depthwise operation, as in P1 Equation 5. The alternative taught later moves this stride. Merely inserting a conventional library MBConv may implement the alternative instead.

### 3. Relative attention, two residuals and final prediction

For every attention block allocate an independent table per head of shape $(2H-1,2W-1)$ at that block's output grid. Do not share tables across blocks. Cache integer displacement indices if useful, but during training gather current trainable values on every forward pass.

```text
RELATIVE_ATTENTION(z, grid_height, grid_width, output_width):
    # Flatten in row-major order, retaining the position of every token.
    q, k, v = independent_dense_maps(z)  # [batch, heads, tokens, head_width]
    for each head and query position (r, c):
        for each key position (u, vpos):
            bias = table[head, r-u+grid_height-1, c-vpos+grid_width-1]
            score[key] = dot(q[head,query], k[head,key]) / sqrt(head_width) + bias
        weights = exp(score - max(score))
        weights = weights / sum(weights)
        result[head,query] = sum_over_keys(weights[key] * v[head,key])
    return Dense(concatenate_heads(result), output_width).restore_grid()

ATTENTION_BLOCK(x, output_width, downsample, state, training):
    z = LayerNorm(x)
    if downsample:
        z = MaxPool2x2(z)
        skip = Pointwise(MaxPool2x2(x), output_width)
    else:
        skip = x
    x = skip + DropPath(RELATIVE_ATTENTION(z,height(z),width(z),output_width), rate, training)
    z = LayerNorm(x)
    x = x + DropPath(Dense(GELU(Dense(z, 4*output_width)), output_width),
                     rate, training)
    return x

CLASSIFY(images, training):
    z = conv3x3(pad_bottom_right(images,1), width=64, stride=2)
    x = GELU(BatchNorm(z,training))
    x = GELU(BatchNorm(conv3x3(x,64,stride=1,padding=1),training))
    for (op,width,count) in [(MB_BLOCK,96,2),(MB_BLOCK,192,3),
                             (ATTENTION_BLOCK,384,5),(ATTENTION_BLOCK,768,2)]:
        for j in range(count): x = op(x,width,downsample=(j==0),state=stage_state[width,j],training=training)
        # Every call has its own learned parameters and normalization state.
    pooled = mean(x, axes=[height, width])
    logits = Dense(pooled, number_of_classes)
    return logits, pooled
```

Normalize before pooling on the attention branch, exactly as P1 Equation 4. Layer normalization and pooling do not commute. There is no class token and no extra final layer normalization in this declared tutorial. `pooled` is a reusable image representation; logits become class probabilities through softmax, with top-one ties resolved by the lowest fixed class index. Multilabel outputs use independent sigmoid probabilities instead and require separately selected thresholds.

For the offset boundary, on a $2\times3$ grid the table has shape $3\times5$. Query $(0,0)$ and key $(1,2)$ index $(0,0)$; reversing them indexes $(2,4)$; self-pairs index $(1,2)$. Replacing signed offsets with absolute distances erases directional information. At the S2-to-S3 transition for CoAtNet-0, $28\times28\times192$ becomes $14\times14\times384$: normalize 192 channels first, pool, project to 12 heads of width 32, attend over 196 tokens, project, and add the separately pooled/projected shortcut. Flattening before the spatial pool or normalizing after channel expansion changes this computation.

### 4. Objective, complete update state and selection

Use separate fitting, model-selection and final-assessment examples, preserving subjects or acquisition groups where images are related. The tutorial accepts decoded finite image arrays and a fixed class mapping. For a completely specified minimal preprocessing path, resize each image directly to the chosen fixed rectangle with bilinear interpolation, map channel values from $[0,1]$ to $[-1,1]$, and optionally flip horizontally with probability one half only when labels are invariant. Disable flips for a domain where they change meaning. This simple path deliberately differs from P1's ImageNet crop/RandAugment pipeline; it supplies a runnable teaching contract, not a claimed reproduction recipe.

For ImageNet-style single-label fitting, smooth one-hot targets using $y'=(1-\epsilon)y+\epsilon/K$, with $K$ classes and published $\epsilon=0.1$. If using Mixup, independently permute the batch, draw $\lambda\sim\operatorname{Beta}(0.8,0.8)$, and mix both already-preprocessed images and their smoothed targets with the same coefficient. Minimize mean cross-entropy over examples, computed with stable log-softmax. Each image's target weights sum to one. P1's ImageNet-21K/JFT source pretraining instead uses sigmoid loss; do not apply a mutually exclusive softmax to multilabel annotations. A declared multilabel implementation sums stable binary cross-entropies over known classes and averages examples, masking unknown labels explicitly. Its gradient scale differs from averaging classes as well, so a learning rate cannot be copied without checking the reduction convention. Historical smoothing and reduction for those private-source targets are not reconstructed here.

State consists of model parameters; batch-normalization buffers; AdamW first and second moments and successful-update counter; schedule position; random generator and data position; optional exponential moving average (EMA) parameters; and model-selection records. Use tutorial AdamW coefficients $(0.9,0.999)$ and denominator epsilon $10^{-8}$. Decay convolutional and dense kernels; do not decay biases, norm parameters or relative tables. This decay partition is explicit, not a recovered paper setting.

```text
TRAIN_UPDATE(examples, committed_state):
    stage a copy of normalization buffers and random/data state
    logits = CLASSIFY(preprocess_and_mix(examples), training=True)
    local_loss_sum = sum(per_example_cross_entropy on this worker)
    backpropagate local_loss_sum through all paths, including gates and bias tables
    sum gradients across workers, then divide once by global_example_count
    loss = sum_worker_loss_sums / global_example_count  # For finite checks/reporting.
    # If a reducer already averages workers, compensate for that convention.
    unscale gradients if using a numeric loss scale
    reject nonfinite loss or gradients; discard staged normalization updates
    clip the full gradient vector to Euclidean norm at most 1.0
    propose Adam moments, bias correction and decoupled weight-decay update
    if EMA is enabled: ema_next = decay * old_ema + (1-decay) * proposed_weights
    reject and restore pre-attempt state if any candidate parameter, moment, buffer
        or enabled ema_next is nonfinite on any worker
    commit weights, moments, buffers, enabled ema_next and successful-update counter together
    advance schedule once; save resumable state when required
```

The displayed loss is the global mean; implementations may equivalently backpropagate local **sums**, sum those gradients, and divide once by the global count. Do not divide already-averaged loss gradients again. Gradient accumulation reproduces that example reduction, but ordinary batch normalization still uses each forward batch's statistics; it does not become large-batch normalization. Specify whether normalization is local or synchronized. The tutorial uses one logical batch for normalization and rejects a group with fewer than two spatial-example observations per channel. Recomputed forwards reuse saved stochastic masks and do not update running statistics a second time.

For rejected updates retain committed weights, moments, EMA and schedule. Restore the pre-attempt normalization and random/data state; retry the same batch only after a declared numeric correction, with a finite retry limit, then stop and report failure. This transactional failure policy is an engineering choice rather than a claimed historical implementation. When parameters are frozen, they have no optimizer updates or decay; freeze their normalization buffers too unless deliberately recalibrating them.

The published ImageNet-only CoAtNet-0 start is 300 epochs, batch 4096, AdamW peak learning rate $10^{-3}$, minimum $10^{-5}$, warmup 10,000 steps, weight decay 0.05, Mixup 0.8, smoothing 0.1, RandAugment two operations/magnitude 15, maximum stochastic-depth rate 0.2 and gradient clipping 1.0. Larger variants use maximum drop rates 0.3, 0.5 and 0.7. These settings are tied to the original data, augmentation and normalization batch; they are not defaults for a small transferred dataset. P1 does not fully define its RandAugment operation implementation or “center crop” row. Do not label the minimal tutorial preprocessing as that pipeline.

For a declared implementation of cosine decay, let $T$ be total successful updates, $U<T$ warmup updates, and $t$ the zero-based update being applied. During warmup use $\eta(t)=\eta_{\max}(t+1)/U$. After warmup, with $V=T-U>1$, set $s=(t-U)/(V-1)$ and $\eta(t)=\eta_{\min}+(\eta_{\max}-\eta_{\min})(1+\cos(\pi s))/2$. If there is one post-warmup update, use the minimum. Define $T$ from the actual batch plan, not a presumed steps-per-epoch constant. For shorter training, choose warmup and endpoint together; truncating a long schedule is a different recipe.

P1 fine-tunes for 30 epochs with constant $5\times10^{-5}$ learning rate, no warmup, weight decay $10^{-8}$ and EMA decay 0.9999. Fine-tuning batch size is 512 after ImageNet-only or JFT training, 1024 after ImageNet-21K. The tutorial initializes EMA from the converted current model and averages parameters only after a successful optimizer update. To avoid mixing EMA weights with stale batch statistics, select a fixed unlabeled calibration subset from fitting data, recompute each batch-normalization layer's moments using EMA weights, and then evaluate that calibrated EMA model in inference mode. One implementable calibration is sequential by layer: with earlier layers already fixed to calibrated inference statistics and stochastic operations disabled, accumulate count, mean and second central moment of that layer's inputs across calibration batches; store its population mean/variance, then continue. Do not use selection or final-assessment data for calibration. P1 does not specify EMA buffer handling, so this is a declared variant with extra forward cost.

At declared checkpoints evaluate the same inference artifact on selection data. Select highest top-one accuracy, then lower selection loss, then earliest update on ties. Save the actual chosen weights, calibrated buffers if applicable, geometry, normalization convention, label mapping and preprocessing. Final assessment uses that frozen artifact once; predictions are probabilities and class indices in the saved label order. If no finite valid candidate exists, return failure and the last resumable state, not an unvalidated classifier. An interrupted run may return its best already-evaluated candidate explicitly as an early-stopped result.

## Use and adapt the method

### Carry the source training policy into transfer decisions

P1 Section 4.1, page 7, reports that introducing an augmentation only during fine-tuning often harmed performance in the authors' runs. Some large-data runs therefore used modest RandAugment and stochastic depth during pretraining, accepting worse source metrics to allow more useful regularization during transfer. The authors suggest distribution shift; this is an interpretation, not an isolated causal finding or a universal rule against new augmentation. Table 4's PT-RA results and Table 10 must be read with that phase dependency.

Record each candidate checkpoint's preprocessing, augmentation and stochastic-depth history alongside its weights. If that history is unavailable, flag it as an unresolved transfer condition; do not infer it from source accuracy. Keep a source-compatible fine-tuning control and change target augmentation separately from resolution or architecture. Use the same target split, number of updates and tuning allowance. Keep source and target metrics separate: better source accuracy need not select the better transfer initialization.

When controlling pretraining, compare a modest label-preserving policy present in both phases with the policy introduced only during fine-tuning. For a completely specified proposed illustration, where horizontal reflection preserves labels, use the tutorial's flip operator with source probability zero versus 0.1 and target probability zero versus 0.5. These four phase combinations are diagnostic choices, not published CoAtNet settings or recommended optima. Keep other settings fixed and compare stochastic depth separately. Changing only the input policy creates no new parameters and does not alter inference at conversion; it changes the first training batch's activations, gradients and batch statistics immediately. Preserve initial weights and declare the same optimizer reset/continuation rule across arms. If needed, test a gradual target-policy ramp as another proposal while jointly specifying its duration and learning-rate warmup; it is not a paper-proven remedy. Reject a policy for the new domain if it changes the target meaning, regardless of its image-classification precedent.

### Resolution and aspect ratio

Increasing image size preserves convolution and projection shapes but changes every attention grid and relative table. For each head and block, bilinearly resize its table from $(2H-1,2W-1)$ to $(2H'-1,2W'-1)$. The tutorial aligns endpoints: new index $a$ maps to old continuous index $a(2H-2)/(2H'-2)$, with the analogous width mapping; a dimension of size one maps to zero. Rebuild signed-offset indices and invalidate any cached gathered bias. Keep unchanged weights; initialize each resized table from this interpolation, clear its optimizer moments, and start a new fine-tuning schedule and EMA. For a new label set replace the classifier, initialized as above, and clear its optimizer state. This is not immediate function preservation: the image samples, token counts, normalization populations, attention denominator and spatial pooling all change.

P1 uses interpolation and fine-tuning rather than evaluation-only enlargement. In a new domain, first compare the old model and the resized model without updates to expose conversion errors; then compare unchanged-recipe fine-tuning with a budgeted tuning of peak rate, duration and augmentation. Newly interpolated biases receive ordinary attention-logit gradients immediately; existing query/key/value weights also adapt immediately. If training becomes unstable, inspect score magnitudes and per-group update-to-weight ratios before lowering all learning rates. Choose any separate rate for resized/new parameters from measured relative update sizes, not a fixed universal multiplier. Larger images can force smaller batches, which additionally changes batch-normalization estimates and updates per epoch.

For a spectrogram, map time and frequency to distinct axes, choose a fixed physical sampling/window definition, and replace image flips and color augmentation with label-preserving acoustic operations. Relative offsets then describe feature-grid displacements in those physical axes. Use a new input kernel and task head, retain compatible middle weights only as an unvalidated initialization, and train with the actual class or regression target. Fixed-length classification is defined by the same pooling/readout; causal streaming is **not**: full attention and pooling use future frames. Arbitrarily ordering graph nodes into a rectangular image is also invalid because spatial offsets would encode an arbitrary ordering rather than graph relations.

### Move the downsampling operation

For the alternative in P1 Table 9, change the first pointwise stride from two to one and the following depthwise stride from one to two, using the declared SAME padding. Leave the shortcut's pool/projection and stage output shape unchanged. Existing kernels have compatible shapes, so copy them, but reset optimizer state for the changed block and recalibrate its normalization before assessing a transferred checkpoint. This operation is not function-preserving: the depthwise kernel now sees intermediate positions omitted by the original sampler. Gradients reach those newly used spatial contributions on the first update; there are no new parameters requiring a zero-start gate.

The expanded activation before depthwise convolution now has four times the spatial entries at a twofold reduction on each axis. Compare training memory and latency as well as arithmetic. Start with the original recipe as the direct-swap control, then retune peak rate and batch/normalization setup if update scales or memory constraints change. Match the baseline's tuning budget. If fine spatial details improve but total accuracy falls, separate changed preprocessing or normalization from the retained-detail hypothesis before reverting. Do not generalize the small-model improvement to all widths; P1's CoAtNet-2 shows equal reported accuracy with higher cost.

### Add, remove or relocate blocks

Only same-resolution, same-width blocks can be inserted as exact initial identities without changing stage interfaces. For an added attention/feedforward block, initialize query/key/value and first feedforward maps randomly as above, copy no unrelated trained block, and set the attention output projection and final feedforward projection, including their biases, to zero. Its output equals its input initially for both residual branches. On the first backward pass those output projections generally receive gradients, while the upstream new projections, norms and bias table receive zero gradient through the zero output maps. After the output maps move, upstream gradients become available. Random upstream maps and independent masks prevent a forced identical-function symmetry between added blocks. Do not zero every weight in the branch.

For an added MBConv, zero only its final pointwise projection; the new input norm maintains its own buffers, and the unchanged old model's outputs are initially preserved because the residual contribution is zero. New gate and depthwise parameters initially receive no task gradient, then learn after the output projection moves. Set optimizer moments for new parameters to zero; preserve moments for unchanged parameters only for a continuation with the same optimizer convention. Compare immediate outputs with stochastic operations disabled, and separately account for any changed stochastic-depth schedule. Keep old blocks' drop rates fixed at conversion if claiming preservation; ramp a newly chosen schedule as a separate change.

Removing a block deletes a learned transformation and is not its inverse. Copy the retained blocks by explicit stage/ordinal identity, remove their obsolete state, keep stage-transition blocks, and perform recovery training. Relocating an S2 block into S3 changes both spatial scale and usually width; rebuild that block and its interface, initialize new maps normally, and treat any compatible copied kernels as initialization only. First compare deleted-block and identity-inserted controls to distinguish lost information paths from optimization effects. Tune warmup and peak rate around observed layer update scales, then duration and regularization; a deeper model may need a longer recovery budget, but no universal rate direction follows from depth alone.

The very large CoAtNet-6/7 variants illustrate an actual resource-motivated layout change: eight MBConv blocks move to S3, with wider states, before 42 attention blocks. Attention head width becomes 128. This is not obtained by uniformly multiplying Table 3's widths; preserve the mixed-stage transition when constructing it. Exact checkpoint conversion is outside scope because no matching historical checkpoint and channel correspondence were supplied. A fresh architecture from Table 12 is possible, but its private-data recipe is not reproduced here.

### Width, heads, normalization and output changes

At fixed stage width, changing head width from 32 to 64 halves the head count and changes which channels share a softmax. Reinterpreting the same projection array as new heads is not a function-preserving conversion. A concrete rebuild retains the input/output widths and feedforward/normalization weights, initializes new query/key/value and output maps normally, and initializes each new bias table to the mean of the two old corresponding tables as a spatial prior only. Clear changed-map moments and begin a recovery schedule; both score and value paths learn immediately. Compare this with a fully copied/repartitioned initialization as a separate option, recording the score-scale change from $1/\sqrt{32}$ to $1/\sqrt{64}$. Measure device latency; fewer heads need not improve every kernel.

For overall width changes, construct a fresh model using widths divisible by head width and recompute all expansion/gate dimensions. Independent fan-in-scaled initialization gives a complete from-scratch procedure. Do not claim pretrained preservation from prefix slicing: channel normalization, gates, residual projections and head partitions all change. A checkpoint-specific preservation scheme would require an explicit channel replication/mapping through all these operations; it is not needed to implement the fresh-width option. Screen candidate widths under matched training budgets, then retune rate and regularization with an equally tuned original-width control. Width alone does not prescribe a larger or smaller learning rate.

When a small per-device batch makes batch normalization unreliable, replace each MBConv input normalization and stem normalization with per-location channel layer normalization, using scale one/offset zero. Copy convolutional weights, discard batch statistics, reset optimizer state for changed norms and use a short recovery phase chosen from initial loss/update stability. The initial function changes even if affine parameters match: the axes and statistics differ. Compare frozen old batch statistics, recalibrated batch statistics and the replacement under equal recovery budgets. P1 Table 8 supports examining this option, not unconditional equivalence. With a newly randomized classifier, gradients can reach the backbone immediately; freezing it for head fitting is an optional schedule. On unfreezing, explicitly restore training-mode buffers or retain frozen statistics, clear any stale optimizer state for the resumed parameters, and define their new warmup rather than inheriting an expired schedule.

For dense prediction, keep stage maps with strides 4, 8, 16 and 32 and remove global pooling/classification. An existing detector must supply the feature adapters, matching rules and output decoder; this report does not claim a complete detector. A complete simpler alternative is pixel classification: pointwise-project each stage to the same chosen channel width, bilinearly resize to the S1 grid, sum the four maps, apply a $3\times3$ GELU layer and pointwise class head, then resize logits to the original image. Train mean per-pixel cross-entropy over labeled pixels only; normalize by the total valid-pixel count across the batch, not by per-image means unless that weighting is intended. New maps use the tutorial initializer and learn immediately. Preserve valid image regions during resize, return per-pixel probabilities and class indices, and reject a batch with zero labeled pixels. Retune the backbone/head update ratio and spatial augmentation because classification's average-pooling invariance is no longer the objective. This is an implementable proposal, not a published CoAtNet dense-result claim.

## Specific limits and candidate improvements

**Late global attention cannot recover discarded detail.** Early point sampling and repeated downsampling can remove distinctions before any global content interaction. Moving stride into depthwise convolution is the nearest tested local correction above. Retaining a higher-resolution stage increases attention cost; a concrete alternative is to keep the classifier backbone and add the multi-scale pixel head when the task requires localization. Compare outputs on small objects and boundaries at matched image preprocessing and training budgets. Reject the extra route if it does not justify its memory and latency. Lack of experiments is not this limitation; loss of information before the task head is.

**Full attention remains quadratic.** With $N=HW$, head count $n_h$ and width $C$, a block's attention matrix has $Bn_hN^2$ entries and score/value work is proportional to $BN^2C$; projections and feedforward maps also cost order $BNC^2$. Doubling both image dimensions multiplies the matrix entries by sixteen at the same stage, not four. A cached dense bias has the same quadratic spatial footprint even though its learned table has only $n_h(2H-1)(2W-1)$ parameters. Cache indices or generate bias tiles when memory matters; cached bias **values** must be invalidated after updates, interpolation, model loading or head changes.

A complete exact-memory proposal is query chunking: for each fixed-size chunk of queries, compute scores against **all** keys, gather the matching bias rows, softmax over all keys, form output rows, and concatenate in original order. In training, save only the inputs and recompute each chunk's scores during backward, accumulating key/value and parameter gradients from every chunk before one optimizer update. Preserve dropout masks if any; this tutorial has no attention-probability dropout. Normalization and branch DropPath run once outside the chunk loop. A naive autograd loop retaining every score matrix does not achieve this memory bound. The arithmetic remains quadratic and recomputation adds work; floating-point reduction order may differ. Reject a claimed speed improvement without device measurements; compare analytical equivalence separately from actual memory/latency. No new weights, initialization or learning-rate change is mathematically required by exact regrouping.

For a change in the interaction graph, MaxViT's fixed local and sparse grid groups provide a nearest existing solution, rather than an unexplored novelty claim. That changes which tokens interact at each step and needs its own positional alignment and training comparison. The present report's exact chunking preserves CoAtNet's operator and is the fully specified lower-risk memory route; it does not remove the arithmetic limit.

**Relative tables encode a resolution convention.** Interpolating a table rescales its learned displacement preferences; this is not guaranteed to preserve a fixed physical-distance prior when resolution or aspect ratio changes. Compare the interpolation procedure with a concrete fixed-offset reuse: retain each old signed-offset value at the same offset, copy boundary values for offsets beyond the old range, and fine-tune all entries. Reset table moments and EMA in either arm. The former preserves normalized field-of-view coordinates; the latter preserves old lattice offsets but initially collapses new long distances. Choose based on whether new pixels mean finer sampling or a larger observed field, then compare with a freshly zero-initialized table under the same recovery budget. Both variants learn immediately through ordinary score gradients; neither guarantees better accuracy.

Training resource accounting must include intermediate MBConv expansions, all saved layer activations, gradients, two Adam moments, optional EMA parameters, normalization buffers, calibration forwards and selection evaluation. Parameters and the classifier are retained for inference, while optimizer moments and fitting data are not. Arithmetic counts in a paper exclude many of these costs. The largest variants also require source data and compute unavailable in the supplied artifacts; no claim of matching their effectiveness follows from an implementable architecture.

## Remaining gaps and sources

The supplied PDF and appendix suffice for the defining stage layout, relative attention, transition equations, pooling and historical recipe summary. They do not fix all internal MBConv normalization, transition expansion bases, initializer distributions, pooling/padding details, optimizer exclusions, EMA buffer treatment or historical data manifests. Explicit tutorial choices above resolve construction while preserving those reproduction limits. The inspected later [official MaxViT repository](https://github.com/google-research/maxvit) identifies itself as MaxViT's release; its model-directory listing is not evidence of the 2021 CoAtNet experiment code. Community implementations were not promoted to author authority.

Primary external sources used narrowly: [MobileNetV2](https://openaccess.thecvf.com/content_cvpr_2018/papers/Sandler_MobileNetV2_Inverted_Residuals_CVPR_2018_paper.pdf), [T5](https://jmlr.org/papers/volume21/20-074/20-074.pdf), [ConvNeXt](https://arxiv.org/html/2201.03545v2), and [MaxViT](https://arxiv.org/html/2204.01697v4). The supplied [CoAtNet revision](https://arxiv.org/abs/2106.04803v2) remains the main source. Reused local Transformer and Swin findings retain their recorded scope; no existing report conclusion was changed.

All proposed adaptations have specified procedures but unmeasured benefits. No lack of training data or compute was treated as a reason to omit implementable guidance. Missing historical dependencies prevent exact benchmark reproduction, and the inherited detector dependency prevents claiming a complete detection system.

## Review status

Acceptance is a document-level result; it does not establish executed implementation, model effectiveness or deployment performance.
