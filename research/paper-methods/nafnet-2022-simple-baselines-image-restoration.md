# Simple Baselines for Image Restoration (NAFNet)

Chen et al. (2022) restore a degraded image with a single encoder and decoder. Their Nonlinear Activation Free Network (NAFNet) replaces both Gaussian error linear unit (GELU) activations with products between learned features and simplifies the channel attention. The products let the output depend nonlinearly on the input. At the larger model size, the authors' simpler block improves GoPro deblurring from 33.40 to 33.69 decibels (dB) and ties their own denoising baseline at 40.30 dB. Reproducing the deblurring result also requires specifying the area over which the model averages features at inference. [Conference paper, §§4–5](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136670017.pdf)

## From the baseline to the block

The starting point is a single U-shaped network with shortcuts at matching resolutions. Inside each PlainNet block, two successive branches add a learned correction to their input. The first branch mixes nearby pixels with a depthwise convolution, which applies a separate spatial filter to each channel. The second mixes channels at each pixel. The authors' baseline normalizes each branch input across channels, uses GELU and adds squeeze-and-excitation channel attention to the first branch. In their NAFBlock, **SimpleGate** pairs channels and multiplies the two values at each pixel. **Simplified channel attention** (SCA) uses a single affine projection of a spatial average to scale the gated features. The scale can be negative or greater than one. Both branches keep their own residual path. [Figures 2–4 and equations 4–7](https://arxiv.org/html/2204.04676v4) · [Author baseline](https://github.com/megvii-research/NAFNet/blob/2b4af71ebe098a92a75910c233a3965a3e93ede4/basicsr/models/archs/Baseline_arch.py)

**Block inputs.** A tensor has shape $[B,C,H,W]$ in batch, channel, row, column order. All indices start at zero. In the algorithms, each named projection belongs to one block, uses its own weights and bias, and mixes all input channels at each pixel unless marked depthwise. Weight sharing across spatial positions follows convolution. Means retain reduced axes for broadcasting. The two normalization gains start at one and their offsets at zero. The two independent residual scales $\beta,\gamma$ start at zero, one pair of values per channel in every block. These recipes use zero dropout. In the baseline pseudocode, $D=C$ in the ablation and $D=2C$ in the released width-64 application.

```text
normalize(x, gain, offset):
    mu = mean(x, axis=channel)
    var = mean((x - mu)^2, axis=channel)
    return gain * (x - mu) / sqrt(var + 1e-6) + offset

gate(u):                                  # [B,2M,H,W] -> [B,M,H,W]
    M = channels(u) / 2                   # require even channels
    return u[:, 0:M, :, :] * u[:, M:2*M, :, :]

block(x, p, kind, pool_spec, mix=None):
    C = channels(x)
    # p.gain1, p.offset1, p.gain2, p.offset2, p.beta, p.gamma and any mix
    # broadcast as [1,C,1,1]. Fresh norm gain=1, offset=0, beta=gamma=0.
    n = normalize(x, p.gain1, p.offset1)
    u = depthwise3x3(p.spatial, pointwise(p.expand1, n), zero_pad=1)
    if kind == baseline:                  # u has D channels
        f = GELU(u)
        q = spatial_summary(f, pool_spec)
        s = sigmoid(pointwise(p.raise, ReLU(pointwise(p.reduce, q))))
        # p.reduce maps D -> floor(D/2); p.raise maps back to D
    else:                                 # u has 2C channels
        f = gate(u)                       # C channels
        s = pointwise(p.attention, spatial_summary(f, pool_spec))
        if mix is present:                # proposed last-decoder change only
            g = pointwise(p.attention, mean(f, axes=(row,column)))
            s = s + mix * (g - s)
    r = pointwise(p.project1, f * s)       # C channels
    y = x + p.beta * r
    v = pointwise(p.expand2, normalize(y, p.gain2, p.offset2))  # C -> 2C
    z = GELU(v) if kind == baseline else gate(v)
    t = pointwise(p.project2, z)           # baseline: 2C -> C; NAFBlock: C -> C
    return y + p.gamma * t
```

For one pixel, gate input $(2,3,5,7)$ gives $(10,21)$. With a one-pixel map and an identity attention projection, $f\odot s=(100,441)$ before the first output projection. Pairing adjacent channels would give different features. For an upstream derivative $d$, at initialization the output is $x$, the derivative into $x$ is $d$, and the scale derivatives are $\sum_{b,h,w}d\odot r$ and $\sum_{b,h,w}d\odot t$. Both branches can receive a scale update on the same first step. Inside the branches, task gradients into convolutions and normalization parameters are zero on that step. When a learned scale becomes nonzero, its branch can receive task gradients on the next backward pass. Decoupled weight decay can still move nonzero weights with zero gradients. The stem, resolution changes and output convolution sit outside these zero-scaled branches, so initializing the blocks as identities does not initialize the whole restorer as an identity. [NAFBlock](https://github.com/megvii-research/NAFNet/blob/2b4af71ebe098a92a75910c233a3965a3e93ede4/basicsr/models/archs/NAFNet_arch.py) · [LayerNormFunction and LayerNorm2d](https://github.com/megvii-research/NAFNet/blob/2b4af71ebe098a92a75910c233a3965a3e93ede4/basicsr/models/archs/arch_util.py)

## Restore a full image

The input is a positive-size degraded RGB image (red, green, blue) in $[0,1]$. Each checkpoint fixes its own stage depths and stem width. Decoder lists run from coarsest to finest. GoPro width 64 uses encoder depths $(1,1,1,28)$, one middle block and decoder depths $(1,1,1,1)$. Smartphone Image Denoising Dataset (SIDD) width 64 uses $(2,2,4,8)$, 12 and $(2,2,2,2)$. Both have 36 distinct blocks. Each stage groups independent block parameters in forward order. A pool specification is either GLOBAL or a fixed pair of positive window dimensions belonging to that block.

```text
spatial_summary(f, spec):
    H,W = spatial_shape(f)
    if spec == GLOBAL or (spec.height >= H and spec.width >= W):
        return mean(f, axes=(row,column))                     # [B,C,1,1]
    kh,kw = min(spec.height,H), min(spec.width,W)
    for row in 0..H-1, col in 0..W-1:
        i = clamp(row - floor((kh-1)/2), 0, H-kh)
        j = clamp(col - floor((kw-1)/2), 0, W-kw)
        q[:,:,row,col] = sum(f[:,:,i:i+kh,j:j+kw], axes=(row,column)) / (kh*kw)
    return q                                                  # [B,C,H,W]

restore(image, net, mix=None):
    H,W = spatial_shape(image); L = number_of_encoder_stages(net)
    A = zero_pad_bottom_right(image, (-H) mod 2^L, (-W) mod 2^L)
    x = conv3x3(net.stem, A, zero_pad=1)
    saved = []
    for k in 0..L-1:
        for p in net.encoder[k]: x = block(x,p,net.kind,p.pool)
        append(saved,x)
        x = conv2x2(net.down[k],x,stride=2,pad=0)            # C -> 2C
    for p in net.middle: x = block(x,p,net.kind,p.pool)
    for k in 0..L-1:
        u = pointwise_without_bias(net.up[k],x)               # C -> 2C
        B,K,h,w = shape(u)
        x = empty([B,K/4,2*h,2*w])                          # shuffle into a new array
        for a,b in {0,1} x {0,1}:
            x[:,:,a::2,b::2] = u[:,2*a+b::4,:,:]
        x = x + saved[L-1-k]
        for p in net.decoder[k]:
            a = mix if p is the last block of the last decoder stage else None
            x = block(x,p,net.kind,p.pool,a)
    restored = conv3x3(net.end,x,zero_pad=1) + A
    return restored[:,:,0:H,0:W]

configure_pools(net, inference_type, reference_crop=(256,256)):
    # All published configurations here have four levels and a divisible reference crop.
    for p in all blocks of net:
        d = level(p)                  # 0 at full resolution, L in the middle
        h,w = reference_crop.height / 2^d, reference_crop.width / 2^d
        p.pool = GLOBAL if inference_type == global else (
            floor(h * floor(1.5*reference_crop.height) / reference_crop.height),
            floor(w * floor(1.5*reference_crop.width) / reference_crop.width))
    return net
```

The official Test-time Local Converter (TLC) derives those window sizes once from a reference forward pass and keeps them for larger inputs. For a 256-pixel crop the finest window is $384\times384$, the next is $192\times192$. During training the windows cover every feature map, so even the converted GoPro configuration uses the global average on those crops. At full resolution, only the attention summary changes. The exact implementation gets each valid rectangle sum from four corners of a prefix-sum array, then replicates the nearest valid **mean** at the borders. Padding raw features before averaging would change those means. Its optional subsampled fast path is approximate and disabled by default. For a single-channel row $[0,0,6,6]$ and a $1\times2$ window, the summary is $[0,3,6,6]$, whereas the global summary is $3$. [Converter and pooling](https://github.com/megvii-research/NAFNet/blob/2b4af71ebe098a92a75910c233a3965a3e93ede4/basicsr/models/archs/local_arch.py) · [TLC paper](https://arxiv.org/abs/2112.04491v4)

For an input of $17\times19$, four levels pad it to $32\times32$. Encoder skips have widths $C,2C,4C,8C$ at resolutions $32,16,8,4$ and the middle runs at $2\times2$ with $16C$ channels. The first shuffle therefore returns a $4\times4$ map with $8C$ channels that can be added to the last saved skip. The final RGB correction is added to the padded input and cropped from the top-left to $17\times19$. A zero correction returns the original image exactly. Padding may still affect real predicted border pixels through convolutions and pooling. [NAFNet.forward and check_image_size](https://github.com/megvii-research/NAFNet/blob/2b4af71ebe098a92a75910c233a3965a3e93ede4/basicsr/models/archs/NAFNet_arch.py)

## Train and evaluate

A training pair contains a degraded image and its registered clean target, with identical dimensions and color convention. The release first stores overlapping 512-square tile pairs. It then draws a common 256-square crop inside each sampled tile. Overlapping tiles change how often particular pixels can appear. GoPro uses a 256-pixel tile stride and SIDD uses 384. Both include the last valid tile origin on each axis. The released width-64 configurations use 256-square crops, batch 64 across eight devices, and 400,000 optimizer steps. GoPro enables random flips and quarter-turn augmentations, SIDD disables them. The paper's ablation uses width 32, batch 32 and 200,000 steps. Its text specifies Adam, moment coefficients $(0.9,0.9)$, no decay and cosine decay from $10^{-3}$ to $10^{-6}$. The width-64 release uses AdamW with the same moments, cosine to $10^{-7}$, no warmup and weight decay $10^{-3}$ for GoPro or zero for SIDD. Keep the recipe version with any comparison. [Paper §5](https://arxiv.org/html/2204.04676v4) · [GoPro training](https://github.com/megvii-research/NAFNet/blob/2b4af71ebe098a92a75910c233a3965a3e93ede4/options/train/GoPro/NAFNet-width64.yml) · [SIDD training](https://github.com/megvii-research/NAFNet/blob/2b4af71ebe098a92a75910c233a3965a3e93ede4/options/train/SIDD/NAFNet-width64.yml)

```text
pair_loss(pred,clean):
    e = mean((pred-clean)^2, axes=(channel,row,column))        # one MSE per image
    return (10 / ln(10)) * mean(ln(e + 1e-8), axis=batch)

sample_training_batch(pairs, task, batch_size):
    batch = []
    # pairs are prepared 512-square tiles, not full frames; draw distinct distributed shards
    for pair in next_shuffled_pairs(pairs, batch_size):
        x,y = read_aligned_uint8_pair_as_RGB(pair)
        x,y = float(x)/255, float(y)/255
        row,col = draw_uniform_valid_top_left(spatial_shape(x),256,256)
        x,y = x[:,row:row+256,col:col+256], y[:,row:row+256,col:col+256]
        if task == GoPro:
            for op in (horizontal_flip,vertical_flip,swap_row_column):
                if fair_coin(): x,y = op(x),op(y)
        append(batch,(x,y))
    return stack_inputs_and_targets(batch)                    # [B,3,256,256] each

fit_release(task, prepared_tile_pairs, net, total_steps):
    # Prepared from aligned native frames at least 512 tall and wide. In each dimension,
    # use origins 0,stride,... <= size-512; append size-512 if missing. Pair all row/col
    # origins at identical coordinates. stride=256 for GoPro and 384 for SIDD.
    net = configure_pools(net, local if task == GoPro else global)
    set_training_mode(net)
    state = AdamW_state_with_zero_moments_and_step_zero(net.parameters)
    for step in 0..total_steps-1:
        x,y = sample_training_batch(prepared_tile_pairs, task, batch_size=8)  # per device, eight devices
        pred = restore(x, net)                                # no output clipping in the loss
        grad = gradient(pair_loss(pred,y), net.parameters)
        average_grad_across_devices(grad)                     # equal per-device batch sizes
        clip_global_L2_norm_in_place(grad, maximum=0.01)
        rate = 1e-7 + (1e-3 - 1e-7)*(1+cos(pi*step/total_steps))/2
        AdamW_update(net.parameters, grad, state, rate, betas=(0.9,0.9),
                     weight_decay=(0.001 if task==GoPro else 0), epsilon=1e-8)
    return net

predict(image, checkpoint, task):
    net = strict_load_matching_architecture(checkpoint,task)
    configure_pools(net, local if task == GoPro else global)
    set_evaluation_mode(net)
    return restore(image,net) without recording gradients
```

The log follows each image's mean squared error. For image errors 0.01 and 0.09, the mean log-error corresponds to their geometric mean of 0.03, whereas pooling errors before taking the log gives 0.05. Each step uses fresh gradients and persistent Adam moments and step counts. The release delegates AdamW to PyTorch 1.11.0, which defaults to epsilon $10^{-8}$. Resume with matching weights, optimizer and schedule position. Evaluation returns the unsaturated RGB prediction. Both test configurations score all RGB channels with no crop border, then average image scores. GoPro scores converted 8-bit images and SIDD selects the tensor metric path. The release first clamps single-precision CPU visuals to $[0,1]$ during image conversion. GoPro rounds to 8-bit values and SIDD uses the clamped floating-point visuals through shared storage. Preserve the release metric path when comparing small differences. For an independent metric, specify clipping, quantization and peak value explicitly. [PyTorch 1.11.0 AdamW](https://github.com/pytorch/pytorch/blob/v1.11.0/torch/optim/adamw.py) · [Loss](https://github.com/megvii-research/NAFNet/blob/2b4af71ebe098a92a75910c233a3965a3e93ede4/basicsr/models/losses/losses.py) · [Training and validation calls](https://github.com/megvii-research/NAFNet/blob/2b4af71ebe098a92a75910c233a3965a3e93ede4/basicsr/models/image_restoration_model.py)

## What the experiments distinguish

| Comparison | SIDD denoising, peak signal-to-noise ratio (PSNR), dB | GoPro deblurring, PSNR, dB | Interpretation |
| --- | ---: | ---: | --- |
| PlainNet, then normalization with a higher learning rate (Table 1) | 39.29 → 39.73 | 28.51 → 31.90 | The unnormalized model was unstable at the higher rate. This tests a training recipe together with normalization. |
| Width-32 baseline / SimpleGate alone / SCA alone / both (Table 2) | 39.85 / 39.93 / 39.95 / 39.96 | 32.35 / 32.76 / 32.54 / 32.85 | Both substitutions can help here. The gains overlap. Replacing GELU also changes the hidden channel counts. |
| Width-64 baseline / NAFNet (Tables 6–7) | 40.30 / 40.30 | 33.40 / 33.69 | Three-run means in §5.2. Seed-level uncertainty is unreported. The SIDD online benchmark is a separate 40.15 dB result. |
| Full-image global / patches / full-image TLC (Table 4) | — | 33.08 / 33.65 / 33.69 | Inference context alone changes the reported score by as much as 0.61 dB. SIDD evaluates 256-square patches. |

In the application tables, NAFNet has 65 billion multiply–accumulates (MACs) at $256\times256$. MPRNet-local on GoPro has 778.2 billion and 33.31 dB. Restormer on SIDD has 140 billion and 40.02 dB. The supplied and conference PDFs list the large baseline at 65 billion, whereas the authors' fourth preprint lists 84 billion and describes a widened first branch, also present in the released baseline configuration. The approximation of $6HWC^2$ per block covers the dominant pointwise convolutions in the width-matched ablation. It excludes depthwise filters, normalization and activation storage. Table 2 reports 1.09× relative inference speed for both changes on the authors' hardware. MAC ratios alone do not give training or full-image latency. [Conference tables](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136670017.pdf) · [Fourth preprint, appendix A and Tables 6–7](https://arxiv.org/html/2204.04676v4)

Figure 1 plots PSNR against log-scaled MACs without error bars. Figure 5's selected text crop favors the baseline (35.97 vs 35.77 dB). Figure 6's blurred car favors NAFNet (32.54 vs 31.58 dB). The text and car crops favor different models. The tables give the average across evaluated images. For a clean comparison on a new task, keep pair sampling, block layout, budget, image extent, pooling and metric conversion fixed. Full training also stores activations, gradients, optimizer moments and full-resolution skip features. Exact local pooling requires linear spatial work for prefix sums and a spatially varying channel projection; profile peak memory and latency at deployment resolution. Figures, timings and release details

## Adapt the context used by one trained block

Use the appropriate published weights directly for RGB inputs with the corresponding degradation and encoding. Reusing the architecture for raw sensor data requires a compatible input/output representation and training pairs. The paper separately trained a width-16, seven-block model on the raw-denoising task (40.05 dB on 39 raw images across four scenes) and evaluated deblurring with compression artifacts on REDS-val-300 (29.09 dB). These results support task-specific training. A segmentation label or an unregistered clean photograph cannot serve as the aligned RGB target in the stated loss. [Paper §5.2, Tables 8–9](https://arxiv.org/html/2204.04676v4)

**Proposed change.** When locally estimated channel scales vary across a large image whose degradation also has a scene-wide component, test a learned interpolation between local and whole-image scales in the last full-resolution decoder block of the GoPro checkpoint. This isolates one place where scene-wide context could change the output. Original TLC is the closest fixed alternative. Selective Kernel Networks learned input-dependent combinations of convolutional scales in a recognition model. Here each channel gets one static mixing coefficient and both summaries use the same frozen projection. This is a transfer experiment. [TLC](https://arxiv.org/abs/2112.04491v4) · [Selective Kernel Networks](https://arxiv.org/abs/1903.06586v2)

```text
fit_mix(source_checkpoint, paired_training_frames, step_budget, rate):
    net = strict_load_matching_architecture(source_checkpoint,GoPro)
    configure_pools(net,local)                                # same cached windows as source
    freeze_all_weights(net); set_evaluation_mode(net)
    C = width_of_last_decoder_block(net)
    a = trainable_zeros([1,C,1,1])                            # sole trainable array
    require finite(rate) and rate > 0 and step_budget > 0
    for step in 0..step_budget-1:
        x,y = sample_aligned_full_frames(paired_training_frames)   # e.g. 720 x 1280
        pred = restore(x,net,mix=a)                            # enable gradient through frozen tail
        loss = pair_loss(pred,y)
        if any_nonfinite(pred,loss): return failure, source_checkpoint
        g = gradient(loss,a)
        eta = rate*(1+cos(pi*step/step_budget))/2
        trial = a - eta*g
        if any_nonfinite(g,eta,trial): return failure, source_checkpoint
        copy_into_parameter_without_gradient(a,clamp(trial,0,1))
    return net, a

predict_mix(image, net, a):                                   # net keeps its local pools
    require shape(a) == [1,width_of_last_decoder_block(net),1,1]
    return restore(image,net,mix=a) without recording gradients
```

At conversion, $a=0$ gives the original local output on finite inputs. Keep the source checkpoint intact and verify equal output within numerical tolerance on a reference crop, a large frame and an odd-sized frame before fitting. The trained $\beta$, $\gamma$, normalization and all earlier blocks retain their values. At initialization each channel's derivative is the spatial and batch sum of the upstream scale derivative times $(g-s)$, where $g$ and $s$ are its global and local projected summaries. Channels can acquire different derivatives through their features and downstream weights. At zero, a negative loss derivative moves a coefficient above zero. A zero or positive derivative leaves it at zero after projection. If the window covers the frame, $g=s$ and the model has no training signal for $a$. The same happens if the frozen branch suppresses the relevant feature. On the row example above with identity projection, the third pixel's scale changes from 6 to 4.5 at $a=0.5$, so its feature contribution changes from 36 to 27 before output projection. At completion, $a=1$ selects whole-image context **only in that block**.

The extra work is one global mean, one $C$-to-$C$ projection on a vector and a broadcast blend over the final feature map. Freeze the prefix to omit its gradient tape, retain the frozen tail's input derivatives, and budget one full forward plus this short backward path per training frame. Start with the unchanged 256-crop recipe as a zero-gradient control. For the proposed fit, use aligned native training frames from before the 512-square tiling step. On a training-only pilot batch, compute $m=\max_c\max(-\partial L/\partial a_c,0)$. If $m>0$, try a peak rate of $0.01/m$ so the largest initial coefficient change is about 0.01. Compare half and twice that rate for the same number of frame passes. Use cosine decay without warmup, momentum or weight decay. This controls the initial change in the gate itself. If the negative gradients all point outward or vanish, inspect the difference between summaries, the frozen residual scale and other batches before setting a rate. For a reproducible resume, save the coefficients, base checkpoint identity, pool geometry, rate, total budget, completed step count and data order or sampler state. A failed trial returns the original checkpoint.

Compare the original local model, the final-block global endpoint and the learned mix on independent scenes at native size. Inspect per-image PSNR, flat regions, sharp edges, boundary errors and peak memory. If fitted coefficients stay at zero, or improvements depend on one scene or disappear against fixed endpoints at the same evaluation resolution, retain the simpler endpoint. The published TLC ablation converted all blocks; it cannot predict whether adding a global path in this one block helps. No model was trained or timed for this study. Source and inspection record
