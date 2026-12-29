# MambaOut — when can a gated convolution replace a visual state-space backbone?

A four-stage network using local convolution and a learned gate attained 84.1% ImageNet-1K top-1 accuracy at 224 × 224 (Small, 9.0 billion multiply–accumulates). LocalVMamba-S reported 83.7% at 11.4 billion. This gives a concrete scan-free comparison when the whole image is available. At a larger input size on COCO, the same MambaOut-Small backbone scored 47.4 box and 42.7 mask average precision, below LocalVMamba-S at 48.4 and 43.2. These comparisons establish a viable classifier and a reason to test longer-range mixing for dense prediction. They cannot identify the effect of removing a scan from a fixed trained network. [Conference paper, Tables 1–3](https://openaccess.thecvf.com/content/CVPR2025/papers/Yu_MambaOut_Do_We_Really_Need_Mamba_for_Vision_CVPR_2025_paper.pdf)

Weihao Yu and Xinchao Wang supplied this work as a May 2024 preprint. The 2025 Conference on Computer Vision and Pattern Recognition (CVPR) version adds material controls in its supplement. The implementations below reconstruct the released image classifier, show the interface to dense prediction, and derive one checkpoint-preserving kernel experiment. [Supplied version 3](https://arxiv.org/abs/2405.07992v3) · [Conference supplement](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Yu_MambaOut_Do_We_CVPR_2025_supplemental.pdf)

## What changed

Dauphin et al. multiplied a convolutional value by a sigmoid gate in a causal language model. Original Mamba projects two paths, applies a short causal convolution, activation and input-dependent state-space model (SSM) on the value path, gates that output and projects back. Its state can carry information beyond one filter's neighborhood. VMamba uses four scan routes to integrate information across a two-dimensional grid. MambaOut retains multiplicative gating and learned projections, uses a centered two-dimensional filter with independently learned taps on part of the value path, and removes recurrence. Its gate uses the Gaussian error linear unit (GELU). A residual connection carries the input around the whole branch. The contribution is a controlled question about an existing family of components and a backbone with which to test it. Prior work already used wide depthwise filters and split channels into spatial and identity paths. InceptionNeXt, for instance, uses square and band filters on different subsets. [Gated convolution, Eq. 1](https://proceedings.mlr.press/v70/dauphin17a.html) · [Mamba, §3](https://arxiv.org/abs/2312.00752) · [VMamba, §3](https://arxiv.org/abs/2401.10166) · [InceptionNeXt](https://arxiv.org/abs/2303.16900) · [MambaOut, Eqs. 8–11 and supplement Algorithm 1](https://openaccess.thecvf.com/content/CVPR2025/html/Yu_MambaOut_Do_We_Really_Need_Mamba_for_Vision_CVPR_2025_paper.html)

Figure 1 plots classification accuracy against multiply–accumulates, with bubble size representing parameter count and no uncertainty bars. Figure 4 in the supplied version shows the residual shortcut and four stages. Its convolution symbol hides the bypassed value channels that Algorithm 1 exposes. Gradient-based class activation overlays in the later supplement show localized class evidence on selected images, without a matched scan-based control or localization metric. [Supplied Figs. 1 and 4](https://arxiv.org/abs/2405.07992v3) · [Supplement, Figs. 1–2](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Yu_MambaOut_Do_We_CVPR_2025_supplemental.pdf)

The authors' length argument compares the quadratic attention term to the linear projections in a conventional vision Transformer with feedforward expansion four. Their ratio is $L/(6D)$ for sequence length $L$ and width $D$. A 224-square image with 16-square patches gives 196 tokens. This cost crossover belongs to that Transformer. It does not give a length at which MambaOut loses accuracy, or a receptive field for its four unequal grids. A class label can depend on distant pixels even on a small image. A larger image can contain many independent local decisions. The authors' causal-mask control favored fully visible attention on ImageNet (Tiny 72.2 vs 70.6, Small 79.8 vs 78.9). It changes the attention mask of a vision Transformer. Each directional scan in VMamba is causal in its own order, while their combined output can use both sides. [Supplied paper, Figs. 2–3, Eqs. 6–7](https://arxiv.org/abs/2405.07992v3) · [VMamba](https://arxiv.org/abs/2401.10166)

## Implement a block and its caller

Use image features in batch, height, width, channel order. Let $C$ be the input width, $M=\lfloor rC\rfloor$ the value width, and $Q=\lfloor qC\rfloor$ the number of convolved channels. The release uses $r=8/3$, $q=1$ and an odd filter width $k=7$. Thus the filter sees roughly three eighths of the expanded **values**, even with $q=1$. The other values bypass spatial mixing. A depthwise filter has one kernel and bias per selected channel. Weights are shared over all positions in that block. Blocks have distinct parameters. Each channel normalization below uses the current position's population variance, a learned scale and offset, and epsilon $10^{-6}$. There are no running normalization statistics. A linear map acts on the last dimension and includes a bias. GELU here is $z\Phi(z)$, with $\Phi$ the standard normal cumulative distribution. The following block computes cross-correlation, as the released convolution does. [Pinned GatedCNNBlock and MambaOut](https://github.com/yuweihao/MambaOut/blob/9f2f2343eb0f99f2cf3ba6b92290b5a81be2bad1/models/mambaout.py)

```text
gated_block(X, params, r, q, k, drop_rate, training):
    B,H,W,C = shape(X)
    M = floor(r*C); Q = floor(q*C); R = (k-1)/2
    require 1 <= Q <= M and k positive odd and 0 <= drop_rate < 1
    U = linear(channel_norm(X, params.norm), params.in)       # [B,H,W,2*M]
    G = U[..., 0:M]
    I = U[..., M:2*M-Q]                                      # may have zero channels
    V = U[..., 2*M-Q:2*M]
    for b,y,x,j in indices(B,H,W,Q):
        Z[b,y,x,j] = params.depth_bias[j]
        for dy,dx in {-R,...,R} x {-R,...,R}:
            if 0 <= y+dy < H and 0 <= x+dx < W:
                Z[b,y,x,j] += params.kernel[j,dy+R,dx+R] * V[b,y+dy,x+dx,j]
    A = concat(I, Z, axis=channels)                           # [B,H,W,M]
    branch = linear(GELU(G) * A, params.out)                 # [B,H,W,C]
    if training and drop_rate > 0:
        for b in 0..B-1:
            branch[b] *= Bernoulli(1-drop_rate) / (1-drop_rate)
    return X + branch
```

With $C=3$, the default split is 8 gate, 5 bypass and 3 spatial channels. Suppose at an output position the first bypass is 2, the first spatial value has a left neighbor 4, and its filter selects only that neighbor. Let the paired gates equal 1, and let one output row sum those two features with zero bias. Its residual increment is $6\Phi(1)$. At the left border the increment is $2\Phi(1)$ with the same bypass. Applying the convolution to the gate, reversing the kernel, or swapping the concatenation order changes the result for suitable gates/output rows. In training a dropped sample returns its entire input. At evaluation the original branch contributes once. The supplement omits stochastic depth in its listing. The release applies it after the output projection.

The stem converts red–green–blue (RGB) input into a grid at one quarter of the original size. The following notation expresses standard spatial convolutions directly on channel-last arrays. The release begins with channel-first images and permutes when moving between convolution and normalization. All stage transitions use symmetric one-pixel zero padding and a stride of two. Each such step rounds an odd side up. Layer parameters named below are independent. The last stage contains $C_4$ channels, the head hidden width is $4C_4$, and dropout in the head defaults to zero.

```text
features(rgb, model, training):                          # [B,H,W,3], positive sides
    x = conv2d(rgb, model.stem1, kernel=3, stride=2, pad=1)    # C1//2 channels
    x = GELU(channel_norm(x, model.stem_norm1))
    x = conv2d(x, model.stem2, kernel=3, stride=2, pad=1)      # C1 channels
    x = channel_norm(x, model.stem_norm2)
    maps = []; n = 0; depth = sum(model.depths)
    for s in 1..4:
        if s > 1:
            x = conv2d(x, model.down[s], kernel=3, stride=2, pad=1)
            x = channel_norm(x, model.down_norm[s])
        for j in 1..model.depths[s]:
            p = model.peak_drop * n / (depth-1)                # all listed models depth > 1
            x = gated_block(x, model.block[s,j], model.r, model.q,
                            model.block[s,j].k, p, training)
            n += 1
        maps.append(x)                                        # distinct stage outputs
    return maps

class_logits(rgb, model, training):
    maps = features(rgb, model, training)
    v = channel_norm(mean(maps[4], axes=[height,width]), model.final_norm)
    a = linear(v, model.head_in)
    a = channel_norm(GELU(a), model.head_norm)
    a = dropout(a, model.head_dropout, training)
    return linear(a, model.head_out)                          # [B,number_of_classes]
# Stage lists in all algorithms use indices 1..4. Pixel and class indices start at 0.
```

| Variant | Blocks per stage | Widths per stage | Parameters (millions) | Operations (billion MACs, 224-square) | Top-1 (%) |
| --- | --- | --- | ---: | ---: | ---: |
| Femto | 3, 3, 9, 3 | 48, 96, 192, 288 | 7.3 | 1.2 | 78.9 |
| Tiny | 3, 3, 9, 3 | 96, 192, 384, 576 | 26.5 | 4.5 | 82.7 |
| Small | 3, 4, 27, 3 | 96, 192, 384, 576 | 48.5 | 9.0 | 84.1 |
| Base | 3, 4, 27, 3 | 128, 256, 512, 768 | 84.8 | 15.8 | 84.2 |

Each multiply–accumulate (MAC) counts one multiplication with accumulation. Tiny maps a 225 × 223 image to grids of 57 × 56, 29 × 28, 15 × 14 and 8 × 7. The classifier averages 56 positions per channel and then normalizes. Averaging separately normalized positions would feed a different vector to the head. The four shapes at 224-square are 56, 28, 14 and 7 per side. The released Kobe variant adds six Femto blocks at stage 3 and is outside the four model rows. [Supplement, Tables 1–2](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Yu_MambaOut_Do_We_CVPR_2025_supplemental.pdf) · [Model constructors and forward_features](https://github.com/yuweihao/MambaOut/blob/9f2f2343eb0f99f2cf3ba6b92290b5a81be2bad1/models/mambaout.py)

## Fit and evaluate the classifier

The reported ImageNet-1K recipe trains on image labels with no distillation. It uses 300 epochs, 20 warmup epochs, cosine decay, effective batch 4,096, and Adam with decoupled weight decay (AdamW). The peak rate is 0.004, weight decay 0.05, moment coefficients 0.9 and 0.999, epsilon $10^{-8}$. The four peak residual drop rates are 0.025, 0.2, 0.4 and 0.6 in table order. The paper uses random resized crop at 224-square, flipping, color jitter, RandAugment, random erasing (0.25), Mixup (0.8), CutMix (1.0), and label smoothing (0.1). No gradient clipping or exponential weight average was reported. The code initializes convolutional and linear weights from a truncated normal with standard deviation parameter 0.02 and zeroes their biases. Layer normalization starts with unit scale and zero offset. The authors used tensor processing units for their reported training. Their GPU example uses eight devices, 128 images per device and four gradient accumulations. The default Tiny GPU script sets 20 warmup epochs and leaves the driver's 10-epoch cooldown enabled. With timm 0.6.11 the scheduler returns 310 loop epochs for a 300-epoch cosine cycle. The paper reports 300 epochs. Use a zero cooldown to target 300 loop epochs, or explicitly report the release defaults. The library excludes biases and one-dimensional normalization parameters from decay. [Preprint §4.2 and Appendix A](https://arxiv.org/abs/2405.07992v3) · [Tiny launch arguments](https://github.com/yuweihao/MambaOut/blob/9f2f2343eb0f99f2cf3ba6b92290b5a81be2bad1/scripts/train_mambaout_tiny.sh) · [Training driver](https://github.com/yuweihao/MambaOut/blob/9f2f2343eb0f99f2cf3ba6b92290b5a81be2bad1/train.py) · [Scheduler factory](https://github.com/huggingface/pytorch-image-models/blob/v0.6.11/timm/scheduler/scheduler_factory.py) · [Parameter groups](https://github.com/huggingface/pytorch-image-models/blob/v0.6.11/timm/optim/optim_factory.py)

In the released batch mode, one draw selects Mixup or CutMix with equal probability, and the entire local batch shares the mixing fraction or rectangle. The parameters 0.8 and 1.0 are the shapes of symmetric beta distributions. Pair image indices in reverse batch order. The floating-point pseudocode below shows the unrounded image calculation. With the release's default prefetcher, the fast collator rounds mixed byte pixels before normalization; the unprefetched path can mix floating-point inputs. Use one target per *resulting* image. The uniform smoothing mass is included exactly once. For accumulated or distributed batches, average the per-example losses over the total number of images in the update. Preprocessing follows the selected checkpoint, including color order and channel means and standard deviations. The release advertises bicubic interpolation and a validation crop fraction of 1.0. [Mixup and fast collator, timm 0.6.11](https://github.com/huggingface/pytorch-image-models/blob/v0.6.11/timm/data/mixup.py)

```text
classification_update(images, labels, model, optimizer, rate, K, smoothing):
    N,H,W,_ = shape(images)                              # augmented and normalized floating RGB
    require N > 0 and N even and len(labels) == N and K == model.head_out.output_width
    cut = Bernoulli(0.5)
    alpha = 1.0 if cut else 0.8
    fraction = Beta(alpha, alpha)
    if cut:
        half_h = floor(H*sqrt(1-fraction)) // 2; half_w = floor(W*sqrt(1-fraction)) // 2
        cy = random_integer(0,H-1); cx = random_integer(0,W-1)     # inclusive upper bound
        region = [max(0,cy-half_h):min(H,cy+half_h), max(0,cx-half_w):min(W,cx+half_w)]
        w = 1 - area(region)/(H*W)
    else:
        w = fraction
    for i in 0..N-1:
        j = N-1-i                                          # donors read from original batch
        if cut:
            X[i] = copy(images[i]); X[i,region] = images[j,region]
        else:
            X[i] = w*images[i] + (1-w)*images[j]
        T[i] = (1-smoothing)*(w*one_hot(labels[i],K) + (1-w)*one_hot(labels[j],K)) + smoothing/K
    z = class_logits(X, model, training=true)
    loss = -sum(T * log_softmax(z, axis=classes)) / len(X)
    zero_grad(optimizer); backpropagate(loss)
    AdamW_step(optimizer, trainable_model_parameters, rate)
    return loss

classify(preprocessed_images, model):
    z = class_logits(preprocessed_images, model, training=false)
    return first_argmax(z, axis=classes)               # one class index per input
```

In a 4 × 4 image, a clipped CutMix patch covering four pixels contributes one quarter of the donor label, even if the sampled box extended beyond the image. With two classes, different labels and smoothing 0.1, the target is (0.725, 0.275) for receiver class zero. This drives both logits and the backbone. Inference requires only the image. Validation compares each predicted class to its own true label and divides total correct by total evaluated, including a shorter final batch. Splitting an effective batch into equal microbatches preserves its loss weighting if the optimizer updates once and the actual mixed images, targets and drop masks match. Pairing within each microbatch changes possible donors. Use a fresh AdamW state for a new training run. Retain parameters, optimizer moments, step, schedule and random/sampler position together when resuming an existing run.

## Transfer to dense tasks

A classifier's pooled vector has discarded pixel correspondence. Before pooling, stage outputs retain a known stride and channel order. Feed these maps to a head with the matching four input widths. For a detector, an established Mask R-CNN host consumes the pyramid, predicts scored boxes and instance masks, and uses its own proposal, class, regression and mask losses. On COCO 2017 the authors initialized from ImageNet, trained 12 epochs with batch 16 and peak rate 0.0001, resized the shorter side to 800 and capped the longer side at 1,333. Their cost table uses 800 × 1,280. For semantic masks the published host was UperNet, with 150 ADE20K classes, 160,000 updates, batch 16 and rate 0.0001. Both used AdamW and 16-bit floating point on four RTX 4090 devices. These hosts need instance annotations or pixel labels, respectively. Their own decoder implementations and complete training configurations are outside the pinned classifier release. [Conference paper, §§4.3–4.4](https://openaccess.thecvf.com/content/CVPR2025/papers/Yu_MambaOut_Do_We_Really_Need_Mamba_for_Vision_CVPR_2025_paper.pdf) · [Release tree](https://github.com/yuweihao/MambaOut/tree/9f2f2343eb0f99f2cf3ba6b92290b5a81be2bad1)

A cheaper proposed diagnostic asks whether a small decoder can already read the four frozen maps. The procedure below yields a full image label map. Use aligned, unpadded image/mask pairs on a common grid, or run single images. Ignore void pixels in training. Bilinear resizing acts on score maps, uses half-pixel centers and edge extension, and targets the exact original height and width. Labels remain integer indices. Drop the classifier's final normalization and head. Load all stem, transition and block parameters including normalization. Initialize a separate per-stage channel-to-class affine map from independent truncated-normal weights (scale 0.02) with zero bias. This decoder differs from UperNet.

```text
dense_scores(rgb, backbone, heads, train_backbone):
    H,W = spatial_shape(rgb)
    F = features(rgb, backbone, training=train_backbone)
    score = zeros(batch_size(rgb), H, W, heads.num_classes)
    for s in 1..4:
        v = F[s] if train_backbone else stop_gradient(F[s])
        small = linear(v, heads[s])                       # retains B,h_s,w_s and order
        score += resize_bilinear(small, target=(H,W), align_corners=false)
    return score

dense_update(rgb, labels, valid, backbone, heads, optimizer, rate, tune):
    if count(valid) == 0: return "skipped"                 # no optimizer or schedule step
    z = dense_scores(rgb, backbone, heads, train_backbone=tune)
    logp = log_softmax(z, axis=classes)
    loss = -sum(logp[b,y,x,labels[b,y,x]] for (b,y,x) where valid[b,y,x]) / count(valid)
    zero_grad(optimizer); backpropagate(loss)
    update heads and, only when tune is true, backbone using AdamW with rate
    return loss

dense_predict(rgb, backbone, heads):
    return first_argmax(dense_scores(rgb, backbone, heads, false), axis=classes)
```

For an image with one valid pixel, that pixel supplies the whole loss. Its gradient reaches each resizing stencil and its stage head. With frozen maps no backbone parameter changes. Full fine-tuning also sends gradients into each shared upstream stage. Evaluate mean intersection over union (mIoU) from per-class intersections and unions accumulated over valid pixels of the whole validation set. State the treatment of classes with zero union. In this probe omit them. Keep crop policy, decoder, pretraining, update count, and evaluation scales fixed when contrasting frozen and trainable arms. The original ADE20K results depend on the comparator. Single-scale Tiny scored 47.4, versus 47.3 for the original VMamba-T and 47.9 for LocalVMamba-T. Small scored 49.5, tying VMamba-S and trailing LocalVMamba-S at 50.0. A later preprint using UperNet found MambaOut-Tiny slightly ahead of VMamba-Tiny with frozen ADE20K features (40.7 vs 40.2), and behind after full tuning (47.1 vs 47.9). Removing token-magnitude information at the decoder also affected MambaOut more. That observation motivates the freeze comparison. It does not establish which operation produced the difference. [MambaOut, Table 3](https://openaccess.thecvf.com/content/CVPR2025/papers/Yu_MambaOut_Do_We_Really_Need_Mamba_for_Vision_CVPR_2025_paper.pdf) · [Yu and Park, §5.2, Table 2 and Appendix A](https://arxiv.org/abs/2607.18625)

## Isolate receptive field before adding another mixer

The published Tiny kernel sweep gives the first decision. At sizes 3, 5, 7, 9, 11, top-1 was 82.2, 82.6, 82.7, 82.9, 82.8. ADE20K single-scale mIoU was 45.3, 47.1, 47.4, 46.9, 46.9. Increasing support helped up to 7 on this dense task. The authors suggest optimization difficulty beyond that size, but the measurements cannot separate optimization, regularization, or a mismatch to the task. A 7-to-9 checkpoint conversion can test whether an extra ring is worth learning without discarding the old response. Start with one identified stage, keeping the others fixed in structure. The supplement reports whole-model kernel choices. It does not specify a center-preserving, single-stage conversion. Its segmentation protocol uses pretrained ImageNet weights. [Conference supplement, Table 3](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Yu_MambaOut_Do_We_CVPR_2025_supplemental.pdf)

```text
widen_stage(model7, s):                                  # published odd kernels; new fine-tune
    model9 = independent_copy(model7)                     # copy every parameter and all metadata
    for j in 1..model9.depths[s]:
        old = model7.block[s,j]; new = model9.block[s,j]
        require old.k == 7
        K = zeros(shape=(old.Q,9,9))                      # Q = number of old filter channels
        K[:,1:8,1:8] = old.kernel
        new.kernel = trainable_parameter(K); new.k = 9    # block now uses pad 4; old bias retained
    return model9

paired_logits(rgb, model7, s):
    model9 = widen_stage(model7, s)
    return class_logits(rgb, model7, false), class_logits(rgb, model9, false)
# To fit the candidate, retain the returned model from widen_stage and pass it
# to classification_update or dense_update with tune=true and a fresh optimizer.
```

In the released framework, construct a fresh depthwise convolution with $Q$ groups, kernel width 9, stride 1 and padding 4, on the source device and in its dtype. Its weight layout has shape $[Q,1,9,9]$. Copy all old biases and the centered weights, and install the new module only in the copied backbone. Keep the source checkpoint if finite parameters, intermediate maps, border outputs or logit agreement fail the conversion check.

At the upper-left pixel, an old offset of (0,1) is stored at (3,4) in the 7-square filter and (4,5) in the 9-square filter. Both multiply the same neighbor, and the zero outer ring contributes nothing even at a boundary. With equal data, mode and parameters all maps and logits agree in real arithmetic. Check odd sizes and corners, then allow a tolerance for floating-point kernels. Compare pre-training outputs before changing any learning setting. All old weights can receive their usual gradients. A zero outer coefficient receives the product of the local upstream derivative and the corresponding offset input, summed across examples and positions. Distinct offsets generally see different inputs, so they can change differently on the first update. On a 7 × 7 map some offsets are present only near certain positions; on a 1 × 1 map every added coefficient sees zero. A completely dropped residual branch also supplies no loss gradient for that example. The new ring increases the support by one cell in each direction at that stage. Several layers and strides already aggregate distant input, and global average pooling can combine distant evidence without learning pairwise interactions there.

For a new fine-tune, reset optimizer moments for **both** baseline and enlarged models. The center copy preserves the initial function, not the next AdamW trajectory if one arm instead resumes old moments. Fit the original kernel under the same update budget and recipe, then the enlarged kernel. Start at the matched baseline peak, duration, warmup, decay and parameter groups. For a dense full-tuning reproduction the paper's 0.0001 at batch 16 is a concrete reference. For a different dataset, choose the peak using validation on the unchanged baseline first. Keep biases and normalization in the same decay groups across arms. If the enlarged model moves too far during warmup, compare a lower peak or longer warmup in a second, equally budgeted search for both arms. Track validation performance, ring gradients and weight change, per-stage feature drift, training time and peak memory. A trainable center with the ring held at zero controls for the enlarged implementation. Reject the added ring if accuracy gains are within run variation or vanish at the required latency. A failure after matched retuning leaves cause unresolved.

## Evidence that changes deployment decisions

- **Depth and topology.** The supplement's isotropic MambaOut-S and Vim-S both reach 80.5% (18 vs 24 residual blocks). Matching VMamba-T's four stage depths at (2,2,9,2) and increasing expansion to four gives MambaOut-T15 82.9% at 5.5 billion MACs and 32 million parameters, versus VMamba-T's 82.2% at 5.6 billion and 22 million. These controls show that MambaOut still matches Vim-S without a pyramid and exceeds VMamba-T at the same stage depths. Parameters and compute still differ. A same-stage-count experiment using convolution early and convolution plus attention late reaches 83.3%, versus 82.1% for convolution plus SSM late. The two have different parameter counts (26 vs 28 million). The table does not document the stage widths. The supplement also compares pure mixers on small images without the Mamba gate and convolution. That changes the block being tested. [Supplement, Tables 5–8](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Yu_MambaOut_Do_We_CVPR_2025_supplemental.pdf)
- **Alternative tasks.** ImageNet-pretrained Tiny averaged 92.8% across five 224-square fine-grained classification transfers versus VMamba-T's 91.9%. On Something-Something V2 video the reported Femto variant scored 63.6 versus VideoMamba-Ti's 65.1 (7 million parameters each, 58 vs 54 billion MACs). The release's 2D classifier has no temporal mixer. This video row cannot specify a video implementation or show that frame counts caused the gap. A later non-causal state-space architecture (VSSD) reported 47.0 box and 42.8 mask average precision with its Tiny backbone on the same COCO 1× protocol. It is another global-context comparator, with different parameters and compute. [Supplement, Tables 9–10](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Yu_MambaOut_Do_We_CVPR_2025_supplemental.pdf) · [VSSD, Table 3](https://openaccess.thecvf.com/content/ICCV2025/papers/Shi_VSSD_Vision_Mamba_with_Non-Causal_State_Space_Duality_ICCV_2025_paper.pdf)
- **Compute.** Per image and block, the two linear layers cost approximately $HW(3CM)$ MACs and the spatial branch adds $HWQk^2$, excluding normalization, elementwise operations and bias. Kernel storage is $Qk^2$, plus $Q$ biases. The 7-to-9 conversion costs $32HWQ$ more MACs per converted block and 32 additional coefficients per spatial channel. Training stores or recomputes gate and value activations, computes parameter and input gradients, and stores two AdamW moment arrays per trainable parameter. Validation needs a forward pass and metrics. Inference has no scan cache; dense heads retain several feature maps. Early-stage expansion and memory traffic can dominate. On an RTX 4090 using half precision, PyTorch 2.3 and CUDA 12.1, the supplement reports 1,055 vs 194 training images/s and 3,370 vs 582 inference images/s for Tiny versus the cited VMamba-T. Those are implementation-specific throughputs, not single-image latency, peak memory or full retraining cost. Measure both complete updates and deployed inference at the target batch and resolution. [Supplement, Table 4](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Yu_MambaOut_Do_We_CVPR_2025_supplemental.pdf)
- **Invalid transfers.** Symmetric padding lets one side inspect the other. The released classifier violates a past-only stream's information boundary, has no persistent decoder state, and expects a regular 2D neighborhood. Rasterizing an unordered set arbitrarily changes neighbors. Neither task has a valid direct mapping. For full-image dense tasks with suspected long-range failures, compare a late global mixer against the kernel control under the same pretraining and decoder. Vary image resolution and required interaction distance separately; report object-size or boundary-stratified scores, time and memory. A distant-region occlusion is evidence of sensitivity only when local content and evaluation policy remain comparable. If local and global variants have similar errors, the comparison gives little reason to pay for a scan.

The original study trained different models. It provides neither a function-preserving conversion from a selective scan nor evidence that deleting it from a trained Mamba checkpoint would leave predictions intact. Loading an official MambaOut checkpoint transfers exact compatible features. Reusing the architectural idea in another host requires matching spatial axes, residual dimensions, normalization and supervision, then fitting the changed paths. The independent review concerns the report and its analytical traces. No checkpoint was executed and no accuracy, speed or learning outcome was reproduced here. Issue dispositions
