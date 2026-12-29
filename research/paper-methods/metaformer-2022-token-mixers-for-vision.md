# MetaFormer and PoolFormer — how much does the spatial mixer contribute?

A vision model can classify images well with a fixed neighborhood average in place of attention. On ImageNet-1K at 224 × 224, PoolFormer-S12 achieved 77.2% top-1 validation accuracy. Replacing its pooling operation with an identity map gave 74.3%, a frozen random mixing matrix gave 75.8%, and a learned depthwise convolution gave 78.1%. The shared backbone makes all four results possible, and the choice of mixer still matters. These comparisons do not assign a fraction of the accuracy to the backbone. Even the identity variant mixes nearby pixels in its patch projections and computes image-wide normalization statistics. [Yu et al., supplied July 2022 version, §§3–4 and Table 5](https://arxiv.org/pdf/2111.11418v3#page=8)

Use PoolFormer as a supervised image backbone or as a control when asking what a more expensive mixer adds. Its **MetaFormer** block is a design pattern. The first branch changes or combines image positions, called tokens. The second learns how to combine the feature channels at each position. Each branch adds its result to its input. **PoolFormer** instantiates this pattern with four successive image grids and a pooling branch. The implementation and results here belong to the original paper and its contemporary release. The later paper *MetaFormer Baselines for Vision* trains separate IdentityFormer and RandFormer families. Their scores above 80% are different experiments. [Original paper, Eqs. 1–4](https://arxiv.org/pdf/2111.11418v3#page=3) · [Follow-up paper and version history](https://arxiv.org/abs/2210.13452)

## What the design changes

The vision Transformer used attention to combine positions, followed by a per-position multilayer perceptron (MLP) to combine channels. MLP-Mixer and ResMLP used learned maps over positions. Yu et al. kept the two pre-normalized residual branches and made the first operator a choice. They used a fixed, per-channel spatial average to test this idea. PoolFormer also inherits overlapping strided convolutions, a hierarchy of spatial resolutions, learned residual scales (LayerScale), and stochastic depth, which omits a residual contribution for randomly selected training examples. These choices distinguish the actual backbone from a flat Transformer with only its attention deleted. [Supplied paper, Fig. 1 and §§2–3](https://arxiv.org/pdf/2111.11418v3#page=1) · [Vision Transformer study](vit-2021-vision-transformer.md)

Figure 2 shows the input flowing through a patch projection, then a stack of blocks, four times. The third stage contains half the blocks, each with its own parameters. Inside a block the second shortcut starts **after** the first sum. Figures 1 and 3 plot top-1 accuracy vertically against billions of multiply–accumulate operations (MACs) or millions of parameters. Bubble size in Figure 1 also encodes parameters. Points joined within a family represent different model sizes. Figure 4 shows activation maps for four selected validation images. The examples illustrate where class scores were sensitive. They do not estimate localization accuracy. [Architecture, Fig. 2](https://arxiv.org/pdf/2111.11418v3#page=4)

## Implement the block and its mixers

**Algorithm inputs.** Arrays use batch, channel, row, column order. Each example is a complete rectangular image with positive feature dimensions. The model has no padding mask for missing image pixels. Indices start at zero. A channel vector broadcasts over images and positions. Each block owns two affine normalization parameter pairs, two channel scale vectors, and two biased pointwise linear maps, each shared over positions. The normalization gains and offsets are channel vectors, even when statistics span the full image. The Gaussian error linear unit is $\operatorname{GELU}(v)=v\Phi(v)$, where $\Phi$ is the standard normal cumulative distribution. The two calls to stochastic depth use independent random draws. The classification setting has no elementwise dropout. A mixer returns the whole first branch's proposed update before scaling. Both the original model and the proposal below call the same block.

```text
normalize(X, affine, axes):
    # "image" reduces C,H,W within each example; "position" reduces C at each pixel.
    dims = [channel, row, column] if axes == "image" else [channel]
    mu = mean(X, dims, keep_dims=true)
    v = mean((X - mu)^2, dims, keep_dims=true)
    return affine.gain * (X - mu) / sqrt(v + 1e-5) + affine.bias

drop_branch(V, p, training):
    require 0 <= p < 1
    if not training or p == 0: return V
    for each sample b:
        s[b] = Bernoulli(1 - p) / (1 - p)
    return s[:, None, None, None] * V

mix(U, spec):
    B,C,H,W = shape(U); N = H*W
    if spec.kind == "identity": return U
    if spec.kind in {"random", "spatial_fc", "attention"}:
        T[b,i*W+j,c] = U[b,c,i,j] for all b,i,j,c
        if spec.kind == "random" or spec.kind == "spatial_fc":
            require (H,W) == spec.grid and shape(spec.A) == [N,N]
            Z[b,t,c] = sum_u spec.A[t,u] * T[b,u,c] for all b,t,c
        else:
            # Linear projections act on channels; each head has width 32 in the release.
            require C % 32 == 0
            # The bias-free projection yields contiguous Q, K, V chunks of C.
            # Split each into C/32 heads and reorder to [B,heads,N,32].
            Q,K,V = split_heads_and_qkv(linear(T, spec.qkv), head_width=32)
            scores = Q @ transpose_last_two(K) / sqrt(32)
            head_out = softmax(scores, axis=source_position) @ V
            Z = linear(join_heads(head_out), spec.output)
        return reshape_to_BCHW(Z, row_major=true, H=H, W=W)
    require spec.kind in {"pool", "offset_pool"} and spec.k positive odd
    r = floor(spec.k/2)
    for each b,c,i,j:
        D = [(a,d) for a,d in [-r..r] x [-r..r] if 0<=i+a<H and 0<=j+d<W]
        center = U[b,c,i,j]
        delta = sum(U[b,c,i+a,j+d] for (a,d) in D) / len(D) - center
        if spec.kind == "offset_pool":
            delta += sum(spec.w[c,a,d] * (U[b,c,i+a,j+d] - center)
                         for (a,d) in D if (a,d)!=(0,0)) / len(D)
        Z[b,c,i,j] = delta
    return Z

block(X, P, p, training):
    U = normalize(X, P.norm1, P.axes)
    Y = X + drop_branch(P.scale1 * mix(U, P.mixer), p, training)
    V = normalize(Y, P.norm2, P.axes)
    F = pointwise_linear(GELU(pointwise_linear(V, P.in)), P.out)
    return Y + drop_branch(P.scale2 * F, p, training)
```

The pool window includes its center and counts only real positions, including at corners. For one channel with a normalized row $[-a,a]$, a three-wide window gives zero mean at both sites and the mixer returns $[a,-a]$. In an evaluation block with scale $1/2$ and a zero second branch, the output is $X+[a/2,-a/2]$. This zero-mean row hides a padding error. For a constant row of nines, the correct update is zero. Counting padded zeros gives $2-9=-7$ at both sites. The skip carries raw $X$, whereas the subtraction uses normalized $U$. Even scale one generally does not turn the branch and skip into average pooling of $X$. The identity control returns $U$, so the first sum includes a scaled normalized input. Setting a one-pixel window instead returns zero. With image normalization, a distant pixel can change a local result through the shared variance; it cannot transmit an arbitrary vector from the distant location as attention can. [Supplied Eq. 4 and Algs. 1–4](https://arxiv.org/pdf/2111.11418v3#page=15) · [Pinned pooling, MLP and residual paths](https://github.com/sail-sg/poolformer/blob/2a73fbbbfc5812f62b7b6b0a393cf7e1a4eeac91/models/poolformer.py#L86-L209) · [Pinned stochastic depth](https://github.com/huggingface/pytorch-image-models/blob/9d6aad44f8fd32e89e5cca503efe3ada5071cc2a/timm/models/layers/drop.py#L140-L172)

**Algorithm inputs.** Supply a model variant, image batch, and task. Each convolution below uses learned weights and a bias, zero-padding the image, at unit dilation. Each stage projection changes the width to that stage's configured channel count. The four small widths are 64, 128, 320 and 512. The medium widths are 96, 192, 384 and 768. For total depth $L$ of 12, 24, 36 or 48 the stage depths are $[L/6,L/6,L/2,L/6]$. The MLP first expands from $C$ to $4C$, then returns to $C$. Base PoolFormer uses image normalization, unit norm gains, zero offsets, and a three-wide window throughout. Two separate LayerScale vectors start at $10^{-5}$ for S12/S24 and $10^{-6}$ for S36/M36/M48. For S12, S24, S36, M36 and M48 respectively, the peak drop probabilities are 0.1, 0.1, 0.2, 0.3, 0.4. The MLP kernels and classification-head weights use truncated normal initialization with standard-deviation argument 0.02 and zero biases. The patch projections keep the framework's convolution initialization. For a fresh S12 control, supply four copies of the same kind for all-pooling, identity, or frozen random; for a hybrid replace the final one or two pool entries with attention or spatial_fc. Use the four input-resolution-specific stage grids. A tap is a copy of a stage’s features sent to a downstream head. In a dense fork only the first tap may skip its norm, when the release’s optional RetinaNet setting requests it. All other taps normalize. Control construction precedes training or checkpoint loading.

```text
prepare_matrix(kind, H, W):
    N = H*W
    if kind == "random":
        R[t,u] = independent Uniform(0,1) for each t,u
        return freeze(softmax(R, axis=source_column))  # once per block; save it
    if kind == "spatial_fc":
        return learned_matrix([N,N], truncated_normal_std=0.02, bias=false)

configure_control(model, kinds_by_stage, grids):     # one of the S12 control layouts below
    attention_stages = [s for s in [0,1,2,3] if kinds_by_stage[s] == "attention"]
    axes = "position" if attention_stages else "image"
    model.final_axes = axes
    for s in [0,1,2,3]:
        C = model.width[s]; H,W = grids[s]
        model.position_table[s] = none
        if attention_stages and s == first(attention_stages):
            model.position_table[s] = trainable_zeros(1,C,H,W)
        for P in model.blocks[s]:
            P.axes = axes; S = P.mixer; S.kind = kinds_by_stage[s]
            if S.kind == "pool": S.k = 3
            if S.kind in {"random","spatial_fc"}:
                S.grid = (H,W); S.A = prepare_matrix(S.kind,H,W)
            if S.kind == "attention":
                S.qkv = learned_linear(C, 3*C, bias=false, truncated_normal_std=0.02)
                S.output = learned_linear(C, C, zero_bias=true, truncated_normal_std=0.02)
    return model        # pass directly to forward or fit; restore saved parameters on resume

forward(images, model, training, task):
    X = images; depth_index = 0; maps = []
    for s in [0,1,2,3]:
        k,stride,pad = (7,4,2) if s == 0 else (3,2,1)
        X = conv2d(X, model.projection[s], kernel=k, stride=stride, zero_pad=pad)
        if model.position_table[s] exists:
            require table grid matches shape(X)[row,column]
            X = X + model.position_table[s]     # before the first block of this stage
        for P in model.blocks[s]:
            p = model.peak_drop * depth_index / (model.total_blocks - 1)
            X = block(X, P, p, training)
            depth_index += 1
        if task == "features":
            tap = X if model.skip_tap_norm[s] else normalize(X, model.tap[s], "image")
            maps.append(tap)                    # raw X still feeds the next projection
    if task == "features": return maps
    T = normalize(X, model.final_norm, model.final_axes)
    return linear(mean(T, [row,column]), model.head)   # logits [B,classes]

predict(images, model):
    logits = forward(images, model, training=false, task="classification")
    return smallest_index_of_max(logits, axis=class)   # one index per original image
```

Prepare the control matrices once on construction. A transposition error can survive a shape check. For flattened values $[0,2]$ and a first destination row $[0.25,0.75]$, the mixer returns 1.5 at destination zero. The shortcut then adds 1.5 times that channel’s residual scale in evaluation. The random matrix is different in each block, shared across channels and images, and receives no optimizer updates. Gradients still flow through its product into $U$. The generic release initializes all linear weights, including spatial mixing and attention projections, with the same truncated-normal argument 0.02 and zeroes their biases where present. Spatial fully connected layers learn a separate unnormalized square matrix per block. Both bind the matrix indices to the training grid. The released attention hybrids use per-position channel normalization throughout, a learned zero-initialized position table before the first attention stage, and a 32-channel head width. For the last-stage-only variant this table is 7 × 7; for the last-two-stage variant it is 14 × 14 in stage three alone. PoolFormer, identity and the spatial fully connected controls use image-wide normalization. The random-matrix procedure is reconstructed from the paper; the pinned files provide the identity and hybrid constructors. [Table 5 and Appendix A](https://arxiv.org/pdf/2111.11418v3#page=8) · [Pinned control operators](https://github.com/sail-sg/poolformer/blob/2a73fbbbfc5812f62b7b6b0a393cf7e1a4eeac91/models/metaformer.py#L41-L138) · [Control constructors and recursive initialization](https://github.com/sail-sg/poolformer/blob/2a73fbbbfc5812f62b7b6b0a393cf7e1a4eeac91/models/metaformer.py#L289-L450)

At 224-square input the grids are 56, 28, 14 and 7 on a side. For an odd side of 227 the exact convolution rule $\lfloor(n+2p-k)/s\rfloor+1$ yields 57, 29, 15 and 8. Base pooling still works on these grids. A fixed 49 × 49 last-stage matrix cannot multiply 64 positions. At the classification head, consider two channels with final normalized spatial means 0.5 and −0.5. Two zero-bias class rows $[1,0]$ and $[0,1]$ produce logits 0.5 and −0.5; the prediction is class zero. For dense prediction take the four maps **before** the classification head. Normalize the output copy at each stage, without feeding that copy to the next stage. [Pinned projections, stage taps and classifier](https://github.com/sail-sg/poolformer/blob/2a73fbbbfc5812f62b7b6b0a393cf7e1a4eeac91/models/poolformer.py#L254-L322) · [Forward paths](https://github.com/sail-sg/poolformer/blob/2a73fbbbfc5812f62b7b6b0a393cf7e1a4eeac91/models/poolformer.py#L383-L412)

## Train and compare on the same task

**Algorithm inputs.** The training loader supplies augmented images, paired image labels $y,y'$ and per-example retained fractions $\lambda$. For Mixup the image is the convex combination with weights $\lambda,1-\lambda$. For CutMix the pasted area after clipping determines $1-\lambda$. Use $\lambda=1$ for an unmixed example. Let $K$ be the number of classes. The evaluation loader supplies unpaired images and hard labels. The loop below describes a full-precision update with one optimizer step per batch. The release’s default batch mixing uses one draw per even-sized batch and pairs row $b$ with row $B-1-b$. Its fast collation path rounds mixed images to 8-bit values before normalizing. This loop accepts the resulting mixing fractions and original class indices, or equivalently a prepared soft target in place of both target-construction lines. Each optimizer group has a stored rate multiplier, initially one. Data augmentation, automatic differentiation and AdamW (Adam with decoupled weight decay) are standard primitives.

```text
fit(model, optimizer, plan, train_data, validation):
    update = plan.completed_updates
    for epoch in plan.remaining_epochs:
        for (images, y, y2, fraction) in train_data[epoch]:
            # The original cosine schedule uses epochs; an update-level pilot uses update.
            set_group_rates(optimizer, plan.base_rate(epoch,update), optimizer.group_multipliers)
            logits = forward(images, model, true, "classification")
            T = fraction[:,None]*one_hot(y,K) + (1-fraction[:,None])*one_hot(y2,K)
            T = 0.9*T + 0.1/K
            loss = -mean_over_batch(sum_over_classes(T * log_softmax(logits, axis=class)))
            gradients = differentiate(loss, model.trainable_parameters)
            require finite(loss, gradients) before updating
            optimizer.step_AdamW(model.trainable_parameters, gradients)
            update += 1
        hits = 0; count = 0
        for images, labels in validation:
            predicted = predict(images, model)
            hits += sum(predicted == labels); count += length(labels)
        require count > 0
        record_accuracy(epoch, hits / count)
    return model
```

With two classes, mixed labels 0 and 1 at retained fraction 0.75 give a smoothed target $[0.725,0.275]$. Equal logits yield per-image logit gradients $[-0.225,0.225]$ before batch averaging. Smoothing an already smoothed loader target a second time changes the update. Validation uses the hard label and disables both branch draws. Set the classification crops and interpolation explicitly in comparisons. The release specifies bicubic evaluation, crop fraction 0.9 for small models and 0.95 for medium, with ImageNet channel normalization. [Original training defaults and loss selection](https://github.com/sail-sg/poolformer/blob/2a73fbbbfc5812f62b7b6b0a393cf7e1a4eeac91/train.py#L505-L589) · [Classifier evaluation configuration](https://github.com/sail-sg/poolformer/blob/2a73fbbbfc5812f62b7b6b0a393cf7e1a4eeac91/models/poolformer.py#L47-L61) · [Pinned image and target pairing](https://github.com/huggingface/pytorch-image-models/blob/9d6aad44f8fd32e89e5cca503efe3ada5071cc2a/timm/data/mixup.py#L281-L315)

The paper describes 300 epochs, five warmup epochs followed by cosine decay, global batch 4,096, weight decay 0.05, Adam coefficients $(0.9,0.999)$ and numerical epsilon $10^{-8}$. Its body, Appendix A and batch-scaling formula imply a peak rate of 0.004. One Table 6 cell instead prints 0.0004. The released eight-processor example uses 0.001 at total batch 1,024, consistent with the formula. Table 6 says AutoAugment while the body and release describe RandAugment; the training script also sets random erasing probability 0.25, Mixup alpha 0.8 and CutMix alpha 1.0. The paper reports disabled hidden dropout and no exponential moving average of weights. The public script defaults to an additional ten cooldown epochs. Its dependency adds them to the cosine cycle when setting the loop length. Matching the advertised 300-epoch budget requires checking the actual stopping epoch. In the pinned optimizer, decay applies to weight matrices and kernels; biases and one-dimensional parameters, including LayerScale and normalization gains, are exempt. Save weights, optimizer moments and step counters, schedule position and sampling/random state when exact continuation matters. A frozen random control additionally needs its matrices. [Appendix A and Table 6](https://arxiv.org/pdf/2111.11418v3#page=12) · [Training example](https://github.com/sail-sg/poolformer/blob/2a73fbbbfc5812f62b7b6b0a393cf7e1a4eeac91/README.md#4-train) · [Scheduler length](https://github.com/huggingface/pytorch-image-models/blob/9d6aad44f8fd32e89e5cca503efe3ada5071cc2a/timm/scheduler/scheduler_factory.py#L37-L49) · [Pinned optimizer groups](https://github.com/huggingface/pytorch-image-models/blob/9d6aad44f8fd32e89e5cca503efe3ada5071cc2a/timm/optim/optim_factory.py#L26-L50)

## Which comparisons identify a mixer effect?

| ImageNet-1K validation comparison | Observation | What else changes or survives |
| --- | --- | --- |
| S12, pooling / identity / frozen random / depthwise | 77.2 / 74.3 / 75.8 / 78.1% | The identity branch retains two shortcuts, learned MLPs, image-wide normalization, overlapping projections and the final mean. The frozen matrix offers global connections at 3.3 billion MACs versus 1.8 billion for pooling, plus about 21 million stored frozen entries excluded from the trainable parameter count. Learned depthwise filtering also changes parameterization. |
| Window widths 3 / 5 / 7 / 9 | 77.2 / 77.2 / 77.1 / 76.8% | More nearby positions contribute to each update. The printed one-decimal MACs stay at 1.8 billion. Runtime and repeated-run spread were not reported in this table. |
| Image-wide / per-position / batch / no normalization | 77.2 / 76.5 / 76.4 / 46.1% | The controlled changes alter scale, gradient conditioning and the spatial or batch information available for normalization. Removing both shortcuts gives 0.1%; removing the channel MLP gives 5.7% and reduces parameters from 11.9 to 2.5 million. These measure failure under the training conditions used. |
| Replace the last one / two stages with attention | 78.3 / 81.0%, at 1.9 / 2.5 billion MACs | The two-stage variant has 16.5 million parameters versus 11.9 million for S12. Appendix A also changes normalization, batch to 1,024 and peak rate to 0.001. The released hybrids add position embeddings and specify a different default crop fraction from S12. An isolated attention gain cannot be read from these rows. |
| Last one / two stages with learned spatial fully connected layers | 77.5 / 77.9%, at 1.8 / 1.9 billion MACs | A fixed-grid learned linear map uses all positions, with the same matrix across channels. The two-stage release sets the generic 0.95 evaluation crop default. Compare with identical preprocessing before attributing the gap to learned spatial weights. |

The strongest result across families is a resource comparison. PoolFormer-M36 reaches 82.1% at 8.8 billion MACs and 56.1 million parameters. DeiT-B records 81.8% at 17.5 billion and 86 million; ResMLP-B24 records 81.0% at 23.0 billion and 116 million. Depth, width, token grids, preprocessing and training differ across families. Table 7 also changes S12 from 77.2% at 300 epochs to 78.8% at 2,000, with the same rounded value at 2,500 and 3,000. That is a 1.6-point difference between table entries. For a narrower causal test, cross mixer choice with the two normalization schemes at fixed widths, depths, data, augmentation, crop, batch, optimizer and update count. Keep position embeddings and their initialization matched, include a compute-matched local model, and report variation across paired seeds. Then allow equal tuning budgets for each. [Tables 1–2](https://arxiv.org/pdf/2111.11418v3#page=4) · [Table 5](https://arxiv.org/pdf/2111.11418v3#page=8) · [Table 7](https://arxiv.org/pdf/2111.11418v3#page=13)

## Transfer and a checkpoint-preserving local experiment

For a complete regularly sampled image with a new label set, the overlapping projections and channel widths can be reused directly. Load matching backbone weights, retain the final norm and initialize a new linear head for the target classes. A pixel label or an object bounding box requires a spatial output. The paper transfers ImageNet weights to object detectors and semantic segmentation heads. On COCO val2017, RetinaNet with S12 scores 36.2 box average precision versus 31.8 for ResNet-18 after 12 epochs. With Mask R-CNN the corresponding box/mask values are 37.3/34.6 versus 34.0/31.2. On ADE20K, Semantic Feature Pyramid Network with S12 gives 37.2% mean intersection over union in Table 4 versus 32.9% with ResNet-18. The narrative instead prints 37.1 for S12. These are complete backbone-and-head systems. [Transfer conditions and Tables 3–4](https://arxiv.org/pdf/2111.11418v3#page=7)

The dense interface returns four spatial maps in fine-to-coarse order. For example the released S12 semantic neck consumes channels 64/128/320/512, followed by a 150-category decode head. RetinaNet starts its pyramid at stage two and also produces coarser levels. The release can bypass the first tap norm for that case. Matching trunk keys load from the classifier checkpoint, while its class head is discarded and newly named tap norms initialize independently. The paper uses Xavier initialization for added layers, then fine-tunes the detector with AdamW at 0.0001 and a total batch of 16. Its ADE20K run uses 40,000 updates, batch 32, initial rate 0.0002 and polynomial power 0.9. The detector's assignment, suppression and mask decoding and the segmentation neck's fusion belong to the chosen heads. The study reconstructs the backbone interface. [RetinaNet configuration](https://github.com/sail-sg/poolformer/blob/2a73fbbbfc5812f62b7b6b0a393cf7e1a4eeac91/detection/configs/retinanet_poolformer_s12_fpn_1x_coco.py) · [Semantic configuration](https://github.com/sail-sg/poolformer/blob/2a73fbbbfc5812f62b7b6b0a393cf7e1a4eeac91/segmentation/configs/sem_fpn/PoolFormer/fpn_poolformer_s12_ade20k_40k.py)

Consider a trained PoolFormer with recurrent errors on small oriented edges. A proposed comparison keeps the original window and lets each channel learn how much each neighbor's difference from the center contributes. The published depthwise control learns separate filters for each channel. The paper and pinned model files do not specify that control’s exact kernel, padding, bias, initialization or whether it subtracts the center. Only its reported score and channelwise operation can be reconstructed. That control motivates allowing directional weights, but its score does not validate this conversion. Unlike an ordinary zero-padded convolution initialized with nine fixed weights, this form preserves the valid-neighbor denominator at an image boundary and produces zero on a constant feature map regardless of learned weights. It changes direction sensitivity, without adding access to more distant tokens. Choose the last block of the earliest stage where a tuning-set error analysis finds those edges still resolved. Select the stage before comparing arms.

**Algorithm inputs.** Use a trained all-pooling classifier with the original class labels, unchanged preprocessing and held-out examples. Keep the same downstream head in both arms. Use disjoint training, tuning and final evaluation data. Use a nonempty set of tuning examples for the conversion check and choose the comparison tolerance for the evaluation dtype. Before comparing arms, define an edge subset from fixed image annotations or a fixed image-only rule chosen on the tuning split. Freeze the rule and both overall and subset top-1 metrics before evaluating the final data. The new parameter is a table per channel over the eight noncentral offsets of a three-wide window in one selected block. Each block owns its own parameters. The `offset_pool` branch in `mix` above defines the operation completely. `fit` above consumes the mixed features through the classifier loss and returns trained parameters.

```text
adapt(source, stage, index, data, paired_plan):
    old = source.blocks[stage][index].mixer
    require old.kind == "pool" and old.k == 3
    base = copy_all_parameters_and_model_config(source)
    trial = copy_all_parameters_and_model_config(source)
    S = trial.blocks[stage][index].mixer
    S.kind = "offset_pool"
    S.w = trainable_zeros(channels_of(S), eight_noncentral_offsets)
    require data.conversion_examples is nonempty
    for images in data.conversion_examples:
        expected = forward(base, images, false, "classification")
        actual = forward(trial, images, false, "classification")
        require all_finite(expected,actual) and all_close(expected,actual,data.tolerance)
        record_max_absolute_logit_difference(expected,actual)
    # A failed check stops before either copy is trained; the original checkpoint survives.
    for M in [base,trial]:
        reset sampler, augmentation and stochastic-depth streams to the same starting states
        opt = new_AdamW(trainables(M), fresh_moments_and_step_zero)
        # Same old-parameter decay groups. Put trial.w in a separate zero-decay group.
        if M is trial: move_parameter_to_own_group(opt, S.w, rate_multiplier=1, decay=0)
        fit(M, opt, fresh_copy(paired_plan), data.training, data.tuning)
    return base, trial

evaluate_pair(base, trial, held_out):            # after both arms and all settings are fixed
    counts = zeros(2,2); correct = zeros(2,2)    # columns: all, predeclared edge subset
    for images, labels, belongs_to_edge_slice in held_out:
        for arm,M in enumerate([base,trial]):
            predicted = predict(images,M)
            for i in indices(labels):
                counts[arm,0] += 1; correct[arm,0] += (predicted[i] == labels[i])
                if belongs_to_edge_slice[i]:
                    counts[arm,1] += 1; correct[arm,1] += (predicted[i] == labels[i])
    require counts[0,0] > 0                     # an empty evaluation set has no accuracy
    overall = correct[:,0] / counts[:,0]
    edge = correct[:,1] / counts[:,1] if counts[0,1] > 0 else unavailable
    return overall, edge, counts                 # an empty subset still permits overall accuracy

base,trial = adapt(source,chosen_stage,chosen_index,data,selected_plan)
overall,edge,counts = evaluate_pair(base,trial,data.final_evaluation)
```

At conversion the added coefficients vanish, so both models return the same logits in exact arithmetic on every finite input, even in corners. No weights are removed, and neither normalization keeps running statistics. Verify evaluation logits before tuning; matched training draws yield the same starting forward pass. At the first update the loss can reach each offset through the retained scale and skip. For example if two valid horizontal positions contain normalized values $-a,+a$, the right-neighbor coefficient contributes $a$ to the derivative of the left site's mixer output. Its perturbation enters the block output multiplied by that channel's scale and the path multiplier, then reaches later blocks and the head. The left-neighbor coefficient acts on the other site. To follow the right coefficient to a class score, take raw channels $[0,2]$ and $[1,1]$ in a final block with unit normalization gains and first scale, zero offsets and zero second branch. Let $a=1/\sqrt{0.5+10^{-5}}$. At conversion the first channel becomes $[a,2-a]$, the second stays constant at one, and both channel means equal one. A class head reading the first channel after the final image norm has score zero. Increasing the right coefficient by $h$ changes the first site by $ah$. The score derivative at zero is $a/(4\sqrt{v+10^{-5}})>0$, where $v=(a-1)^2/2$ is the variance entering the final norm. A second class with zero logit and a target favoring it therefore supplies a nonzero loss gradient to this new parameter. Different inputs and downstream derivatives can break the equality of their first updates. A constant feature, a missing neighbor, a zero scale or a dropped branch supplies zero on that route. At initialization the loss gradients of inherited parameters match across arms under matched stochastic draws, because both the correction and its input derivative vanish. Resume an interrupted arm with its own optimizer state including the new moments. There is no later conversion back to plain pooling unless all learned corrections are zero or proven inactive on the intended inputs.

Use paired data order and augmentations and compare first under the same fine-tuning budget, starting from a stable target-task rate, schedule, warmup and stopping epoch for the unmodified checkpoint. If none is known, pilot the baseline on the target training split with five percent of the update budget for linear warmup and cosine decay over the remainder; choose a peak by increasing it in short training pilots until old-layer update norms or tuning loss begin to jump, then select the last stable rate using tuning data. Use that schedule for both arms before equal-budget retuning. For scarce data, test frozen inherited weights in a separate comparison and exclude them from updates and decay in both arms. With a frozen baseline and the same head, only the trial can move. A tiny trained branch scale can suppress new gradients. Inspect gradient and update norms before tuning the new group's rate multiplier. Count those trials against the same tuning budget as baseline trials. Keep the training duration and selection opportunities equal. Reject the added weights if repeated paired comparisons fail a prespecified useful edge-slice improvement at acceptable overall accuracy and measured cost. Report the baseline, conversion check, unchanged-recipe comparison and equally retuned comparison separately.

For $N=HW$ tokens and width $C$, a $k$-wide fixed pool visits at most $NCk^2$ entries per image. The channel MLP takes roughly $8NC^2$ MACs at expansion four, excluding biases and activation. The proposed table adds $8C$ trainable weights, gradients and two Adam moment values per weight, plus at most eight weighted differences per site and channel. A naive implementation materializing neighborhoods can use much more memory than a fused pass. A frozen global matrix needs $N^2$ stored entries per block and order $CN^2$ mixing work even during inference. Backpropagation still has to multiply the upstream gradient by the transposed matrix. Trainable parameters alone miss this cost. For deployment, measure forward latency, peak memory and batch throughput at the actual grid. For development include backward passes, optimizer and checkpoint storage, all validation passes and tuning runs. Printed MACs omit data movement and do not determine any of these measurements. [Published count example](https://github.com/sail-sg/poolformer/blob/2a73fbbbfc5812f62b7b6b0a393cf7e1a4eeac91/misc/mac_count_with_fvcore.py) · [Paper, Table 5](https://arxiv.org/pdf/2111.11418v3#page=8)

An unordered point set gives no intrinsic row/column neighbors. A streaming task cannot allow centered windows or image-wide normalization to read unseen future data. Padding different-size images inside a batch also changes normalization, stem features and pooling denominators unless the system handles valid regions throughout. Increasing the window alone cannot repair those mappings. MambaOut offers a related full-image control with learned gated convolutions, and the early-convolution study examines patch stems. Either is relevant when the decision concerns a learned local operator or the stem itself; neither isolates the causal contribution of the 2022 PoolFormer block. [MambaOut study](mambaout-2025-gated-convolutional-vision-backbones.md) · [Early convolutions study](early-convolutions-2021-vision-transformer-stems.md)

The examples above are analytical traces. This study did not run a training or inference experiment, reproduce a reported score, or measure the proposed conversion's benefit. Primary-source inspection
