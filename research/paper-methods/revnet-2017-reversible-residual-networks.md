# The Reversible Residual Network

Aidan N. Gomez, Mengye Ren, Raquel Urtasun and Roger B. Grosse, *The Reversible Residual Network: Backpropagation Without Storing Activations*, 2017.

A long chain of blocks with a fixed feature shape can train while retaining just its final feature map. Each block updates one half of its input using the other half, then swaps their roles. Given the output, subtraction recovers the two inputs in reverse order. The backward pass rebuilds the short-lived computation inside each block and sends the gradient through the **forward** computation. On ImageNet, the authors report 23.10% single-crop top-1 error for RevNet-104 and 23.01% for ResNet-101. Their activation-storage figures are about 1,440 and 5,250 MB respectively. The gain trades additional training work for space. Pooling, the classification head, parameters, optimizer state and the workspace for the currently active block still occupy memory. [Paper, §§3–5 and Appendix](https://papers.nips.cc/paper_files/paper/2017/file/f9be311e65d81a9ad8150a60844bb94c-Paper.pdf)

## From residual learning to reversible training

A conventional residual unit adds a learned correction to its input, $y=x+F(x)$. Finding its input from the sum can be impossible. For example, $F(x)=-x$ maps every input to zero. Dinh et al.'s NICE density model leaves one subset untouched, adds a function of it to the other, then alternates subsets across layers. Each elementary addition is a shear with determinant one. Gomez et al. group two opposite shears into a classifier block, put residual convolutional networks inside them, and use the inverse during training to recover the inputs needed for differentiation. The functions inside the shears may themselves discard information. There is no likelihood objective or need for a log determinant in the classifier. Ordinary gradient checkpointing offers a different choice for an existing model. It saves selected inputs and repeats the original forward graph from those inputs, including at layers that have no inverse. [He et al., §3](https://openaccess.thecvf.com/content_cvpr_2016/papers/He_Deep_Residual_Learning_CVPR_2016_paper.pdf) · [Dinh et al., §§3.2–3.3](https://arxiv.org/pdf/1410.8516) · [Chen et al., §3 and Algorithm 1](https://arxiv.org/pdf/1604.06174)

Figure 1 shows an ordinary residual bypass and two choices of branch. The basic branch has two spatial convolutions. The bottleneck uses pointwise convolutions to reduce and restore width around one spatial convolution. Figure 2 shows the dependency that distinguishes RevNet. In the forward panel, the second branch reads the **updated** first half. In the inverse panel, the first subtraction recovers the input to the other branch. Neither panel draws the gradient graph. The identity node introduced in Equation 8 carries an additional gradient from the second branch before the first branch receives its gradient. [Paper, Figures 1–2, Equations 3 and 6–8, Algorithm 1](https://papers.nips.cc/paper_files/paper/2017/file/f9be311e65d81a9ad8150a60844bb94c-Paper.pdf#page=2)

## Build a classifier with reversible stages

Images and feature maps use batch, height, width, channel order. Use a nonempty batch, finite values, integer class labels from zero to $K-1$, and an even channel count at each split. Each half contains contiguous channels in their original order. Inside a reversible run both halves keep their spatial shape and width. Each unit has its own branch parameters $w_F,w_G$. Convolution here uses same padding, no bias and the indicated spatial stride. The pin initializes convolution kernels from a truncated normal with pre-truncation standard deviation $\sqrt{2/(k^2 C_{\mathrm{out}})}$, normalization scales to one and offsets to zero. Its head uses uniform unit scaling and zero bias. The example below reproduces the basic CIFAR RevNet-110 architecture. The bottleneck option describes the published alternative. [Convolution and classifier initializers](https://github.com/renmengye/revnet-public/blob/5486f6147bb1b61577e8be5db74461b07256bd3d/resnet/models/resnet_model.py#L426-L465) · [Release, convolution and pooling](https://github.com/renmengye/revnet-public/blob/5486f6147bb1b61577e8be5db74461b07256bd3d/resnet/models/resnet_model.py#L309-L394) · [CIFAR configuration](https://github.com/renmengye/revnet-public/blob/5486f6147bb1b61577e8be5db74461b07256bd3d/resnet/configs/cifar_configs.py#L77-L96)

The pseudocode uses three modes. TRAIN computes mini-batch statistics and stages detached running-statistic updates in a candidate model state. REPLAY computes statistics over the same batch and sites with differentiation enabled where requested, without changing the running state. EVAL reads committed running statistics. Each normalization site owns its running mean and variance, initially zero and one. The residual branch has no stochastic layer. All calls refer to the same parameter objects until the optimizer commits the update. A mode records its kind and, in TRAIN only, a map for proposed running statistics. Each branch record holds its layer settings, trainable parameters and normalization sites. The notation REPLAY or EVAL supplies a mode object of that kind without a writable map. A model owns its stem, ordered units and classification head.

~~~text
norm(h, site, mode):
    if mode.kind == EVAL:
        m, v = site.running_mean, site.running_variance
    else:
        m = mean(h, axes=[batch,height,width])
        v = mean((h-m)^2, axes=[batch,height,width])
        if mode.kind == TRAIN:
            mode.pending[site.id] = (0.99*site.running_mean + 0.01*stop(m),
                                     0.99*site.running_variance + 0.01*stop(v))
    return site.gamma * (h-m) / sqrt(v+0.001) + site.beta

branch(h, weights, mode):
    # weights contain the listed kernels and a normalization site per active preactivation
    # basic widths: D,D; bottleneck widths: D/4,D/4,D (require integral widths)
    for j in 1..number_of_kernels:
        if j != 1 or not weights.skip_first_preactivation:
            h = ReLU(norm(h, weights.site[j], mode))
        h = convolution(h, weights.kernel[j], stride=weights.stride if j==1 else 1)
    return h

shortcut(t, spec, half):
    if spec.stride == 1 and spec.input_half_width == spec.output_half_width: return t
    if spec.bottleneck: return convolution(t, spec.project[half], stride=spec.stride)
    if spec.stride > 1: t = average_pool(t, window=spec.stride, stride=spec.stride, padding=VALID)
    p = (spec.output_half_width - spec.input_half_width)/2  # nonnegative integer here
    return zero_pad_channels(t, left=p, right=p)

unit(h, U, mode):
    a, b = split_equal(h, axis=channel)
    c = shortcut(a,U,1) + branch(b,U.F,mode)
    d = shortcut(b,U,2) + branch(c,U.G,mode)
    return concatenate([c,d], axis=channel)

stem(image, S, mode):
    h = ReLU(norm(convolution(image, S.kernel, stride=S.stride), S.site, mode))
    if S.initial_pool: h = max_pool(h, window=3, stride=2, padding=SAME)
    return h

head(h, H, mode):
    feat = mean(ReLU(norm(h, H.site, mode)), axes=[height,width])
    return feat @ H.weight + H.bias       # [B,K]

build basic CIFAR RevNet-110:
    stem_kernel is 3 by 3, RGB to 32, stem_stride=1, no initial pooling
    for stage s in 1..3, with total widths [32,64,128] and first strides [1,2,2]:
        append nine units in order
        first unit reads preceding width; all other units read this stage's width
        U.stride = first stride on the first unit, else 1
        F: two 3 by 3 kernels, stride U.stride on first, output width stage_width/2
        G: two 3 by 3 kernels, stride 1, output width stage_width/2
        only F of the very first unit skips its first normalization and ReLU
        mark first unit of every stage as a boundary; all others as reversible
~~~

For a basic strided transition the two shortcuts pool then pad, and the first convolution in $F$ strides. The stride is one throughout $G$. The released configurations use compatible spatial extents and even per-half channel increases, so padding and the two joins agree. A bottleneck uses separate learned $1\times1$ projections for the two shortcuts when stride or width changes. Its branch kernels are $1,3,1$ pixels wide. In the code, bottleneck stage widths are four times their configured base widths. ImageNet RevNet-104 uses a $7\times7$ stride-two stem and initial pooling, base widths 128, 256, 512, 832, and 2, 2, 11, 2 units. A fixed-shape first unit may also be saved. This matches the release's uniform stage boundary policy. [Release, block split and joins](https://github.com/renmengye/revnet-public/blob/5486f6147bb1b61577e8be5db74461b07256bd3d/resnet/models/revnet_model.py#L63-L153) · [Stage construction](https://github.com/renmengye/revnet-public/blob/5486f6147bb1b61577e8be5db74461b07256bd3d/resnet/models/resnet_model.py#L159-L247) · [ImageNet configuration](https://github.com/renmengye/revnet-public/blob/5486f6147bb1b61577e8be5db74461b07256bd3d/resnet/configs/imagenet_configs.py#L78-L85)

## Recover inputs and differentiate the forward additions

A vector–Jacobian product (VJP) propagates an incoming output gradient through a local computation to its inputs and parameters. A local tape records one short evaluation, returns its output and a callable pullback, then releases its intermediates after one call. A tape registers the named input as a new independent value and the named parameters as trainable leaves. Its returned parameter gradients are sums over all uses in that tape, including all examples and spatial locations. There is no implicit write to the optimizer's gradient buffer. The outer value-only calculation records no global differentiation graph. Local tapes explicitly enable differentiation, including when called from a custom backward. The pseudocode computes first derivatives.

~~~text
reverse_unit(h, dh, U):                        # stride 1, identity shortcuts only
    c, d = split_equal(stop(h), channel)
    dc, dd = split_equal(stop(dh), channel)
    gv, backG = local_tape(t -> branch(t,U.G,REPLAY), c, U.G.trainable)
    b = stop(d - stop(gv))
    dc_from_G, gradG = backG(dd)                # derivatives of G(c), not of d-G(c)
    dz = dc + dc_from_G
    fv, backF = local_tape(t -> branch(t,U.F,REPLAY), b, U.F.trainable)
    a = stop(c - stop(fv))
    db_from_F, gradF = backF(dz)
    return concatenate([a,b],channel), concatenate([dz,dd+db_from_F],channel), [gradF,gradG]
~~~

For $c=a+F(b)$ and $d=b+G(c)$, the direct gradient on $c$ first gains $J_G(c)^\top\bar d$. That sum is both the gradient on $a$ and the incoming gradient for $F$. A second direct path contributes $\bar d$ to the gradient on $b$. The inverse supplies evaluation points only. Differentiating the subtraction instead of the original additions gives wrong signs and may cancel valid paths. Reading branch weights into fresh *parameter copies* also loses their association with the optimizer unless their gradients are explicitly mapped back. In the release, the authors rebuild the complete forward block from reconstructed, stopped inputs and then call automatic differentiation. Algorithm 1 can use the branch tapes from the reconstruction itself, as above. [Paper, Algorithm 1 and §5.1](https://papers.nips.cc/paper_files/paper/2017/file/f9be311e65d81a9ad8150a60844bb94c-Paper.pdf#page=5) · [Release, inverse and local gradients](https://github.com/renmengye/revnet-public/blob/5486f6147bb1b61577e8be5db74461b07256bd3d/resnet/models/revnet_model.py#L155-L334)

## Train and classify

An input cache holds the **input** to each boundary, including the first unit of each stage. Optional internal anchors hold the **output** of selected reversible units to shorten inverse chains. Leave the anchor set empty for the original method. An anchor names a unit by its stable identifier. The helper chooses those identifiers from the order of the model actually being trained, including any inserted units. After a boundary's ordinary backward pass, its exact input also supplies the output of the preceding unit. A cache entry stores values without a gradient graph. Stage only the small candidate running-statistic vectors. Batch order, feature axis, normalization groups and numerical precision must agree between the forward and replay passes.

~~~text
select_anchors(M, spacing):
    if spacing is absent: return empty set
    require positive integer spacing
    anchors = empty set; count = 0
    for i,U in enumerate(M.units) in forward order:
        if U.boundary: count = 0; continue
        count += 1
        terminal = (i is last) or M.units[i+1].boundary
        if count modulo spacing == 0 and not terminal: add U.id to anchors
    return anchors

forward(M, images, mode, anchors):
    cache = empty map; outputs = empty map
    under value_only:
        h = stem(images, M.stem, mode)
        for U in M.units in forward order:
            if mode.kind == TRAIN and U.boundary: cache[U.id] = stop(h)
            h = unit(h, U, mode)
            if mode.kind == TRAIN and U.id in anchors: outputs[U.id] = stop(h)
        z = head(h, M.head, mode)
    return z, stop(h), cache, outputs

update(state, images, labels, anchors, rate_for, wd):
    M, velocity, step = state
    require B > 0, valid labels, compatible shapes and repeatable branch evaluations
    pending = empty map; train_mode = Mode(kind=TRAIN, pending=pending)
    z, h, cache, outputs = forward(M,images,train_mode,anchors)
    loss = mean(logsumexp(z[row,:]) - z[row,labels[row]] over rows)
    dz = (softmax(z,axis=class) - one_hot(labels,K)) / B
    grad = zeros keyed by unique trainable parameter ID
    _, pb = local_tape(t -> head(t,M.head,REPLAY), stop(h), M.head.trainable)
    dh, dw = pb(stop(dz)); add each dw to grad by parameter identity
    for U in M.units in reverse order:
        if U.boundary:
            x = cache[U.id]
            _, pb = local_tape(t -> unit(t,U,REPLAY), x, U.trainable)
            dh, dw = pb(dh); add each dw to grad
            h = x                                # exact input of the same boundary
        else:
            if U.id in outputs: h = outputs[U.id]   # reset values, keep incoming dh
            h, dh, [dwF,dwG] = reverse_unit(h,dh,U)
            add each dwF and dwG to grad by parameter identity
    _, pb = local_tape(t -> stem(t,M.stem,REPLAY), images, M.stem.trainable)
    _, dw = pb(dh); add each dw to grad
    for each distinct trainable parameter w in M:
        g = grad[w.id] + (wd*w if w is a convolution or classifier weight else 0)
        v_new[w.id] = 0.9*velocity[w.id] + g
        w_new[w.id] = w - rate_for(w,step)*v_new[w.id]
    if any loss, gradient, v_new, w_new or pending running statistic is nonfinite:
        discard proposals; return FAILURE(state)   # previous weights, moments, velocities, step
    commit w_new and pending to M, v_new to velocity and step+1 to step together
    return OK(state=(M,velocity,step), loss=loss)

predict(M, images):
    z, _, _, _ = forward(M,images,EVAL,empty set)
    return rowwise_argmax(z, tie=lowest class index), softmax(z,axis=class)

fit_and_evaluate(state, batches, images_to_predict, extra_updates, rate_for, wd, spacing):
    require extra_updates >= 0 and batches has at least extra_updates labeled batches
    anchors = select_anchors(state.model,spacing)
    for batch in the next extra_updates batches:
        result = update(state,batch.images,batch.labels,anchors,rate_for,wd)
        if result is FAILURE: return FAILURE(result.state)
        state = result.state
    classes, probabilities = predict(state.model,images_to_predict)
    return OK(state, classes, probabilities)
~~~

REPLAY and EVAL denote mode objects with those kinds and no writable state. The captured branch, unit, stem or head supplies its own shape settings and sites, including parameter identity when it reappears in a tape. For a new network, pass its initialized model, one zero velocity per trainable parameter and step zero. For a resumed network, supply the three committed objects together. Here local tapes for stem, head and boundaries use the same operations shown above, including both projections when present. For a single replica the reduction in the caller gives the gradient of mean cross entropy. With several replicas or microbatches, sum their loss-gradient numerators and divide by the total sample count before the optimizer step. Weight decay applies once per unique weight. Preserve the normalization groups used by the forward pass. Combining gradients from two batches does not reproduce joint batch-normalization statistics. For exact continuation at an update boundary, save weights, running statistics, optimizer velocity, step, data cursor, augmentation and random-generator state, plus stage construction and optimizer schedule. On a failed step, retry the same examples and random choices if repetition is intended. No optimizer update or normalization write occurs during evaluation. [Release, top-to-bottom gradient assembly and manual weight decay](https://github.com/renmengye/revnet-public/blob/5486f6147bb1b61577e8be5db74461b07256bd3d/resnet/models/revnet_model.py#L336-L465) · [Running statistics](https://github.com/renmengye/revnet-public/blob/5486f6147bb1b61577e8be5db74461b07256bd3d/resnet/models/nnlib.py#L300-L356)

**A hand calculation through an update.** Use $F(b)=2b$, $G(c)=3c$ with inputs $(1,2)$. The block returns $(5,17)$. Suppose the downstream loss supplies $(\bar c,\bar d)=(4,1)$. Subtract 15 from 17, then 4 from 5, to recover $(1,2)$. The first branch receives $4+3=7$. Input gradients are $(7,15)$, and scalar weight gradients are $2\cdot7=14$ and $5\cdot1=5$. Direct differentiation of the same output loss $4c+d$ gives the same values. With zero velocity and decay, a step of 0.1 changes branch weights from $(2,3)$ to $(0.6,2.5)$. Using only the direct gradient of four would instead change the first weight to 1.2. Taking this step *before* reconstruction would give different input values.

**When replay changes the function.** Training normalization computes means and variances from all original examples and sites, and differentiates through both statistics. Replaying with inference statistics, detaching batch moments, or moving a sample to a different replica changes values or derivatives. Applying a moving-mean update twice also changes the predictor. With initial mean zero and batch mean ten the released decay gives 0.1 after one update and 0.199 after two. If a new branch uses dropout, generate each mask from a repeatable key identifying the training call, logical block, branch, stochastic site and replica, or store its random state. Use the same key and element order in replay, without advancing the global random stream twice. A fresh mask makes the subtraction subtract a different function. If routing, masks, external inputs or side effects cannot be reproduced, retain the needed decisions or keep that part on an ordinary tape. Constant activation storage then depends on the size and number of retained decisions.

## What the experiments establish

The networks have roughly matched computational depth and parameter count. Each reversible unit contains two branch networks in series. The authors therefore use approximately half as many units and widen the representation before splitting it. On CIFAR-10 the residual/reversible error pairs were 7.14/7.24%, 5.74/5.76%, and 5.24/5.17% for ResNet-32/RevNet-38, the 110-layer pair and the 164-layer pair. On CIFAR-100 the corresponding pairs were 29.95/28.96%, 26.44/25.40%, and 23.37/23.69%. The last pair uses bottlenecks. The reported error differences change sign, and Table 3 gives no run-to-run uncertainty. The results support comparable errors for those configurations. They do not identify a classification benefit caused by inverting activations. The change also alters widths, connectivity and the order of operations. [Paper, Tables 2–4](https://papers.nips.cc/paper_files/paper/2017/file/f9be311e65d81a9ad8150a60844bb94c-Paper.pdf#page=7)

For CIFAR the authors used batches of 100, momentum 0.9, an initial rate of 0.1, factor-of-ten reductions at 40,000 and 60,000 updates, and 80,000 updates with weight decay 0.0002. They subtracted the mean image, cropped and horizontally flipped training images. For ImageNet they used effective batches of 256, momentum 0.9, weight decay 0.0001 and 600,000 scheduled updates with three tenfold rate drops. The pinned configuration gives the base rate as 0.1 and the drop steps as 160,000, 320,000 and 480,000. Training used crop, scale, flip and color augmentation. For the comparison on four Titan X devices, RevNet ran 64 examples per device. ResNet accumulated two passes of 32 per device. This changes the grouping that normalization sees and limits a strictly capacity-matched interpretation. [Paper, Appendix 7.1](https://papers.nips.cc/paper_files/paper/2017/file/f9be311e65d81a9ad8150a60844bb94c-Paper.pdf#page=11) · [ImageNet recipe](https://github.com/renmengye/revnet-public/blob/5486f6147bb1b61577e8be5db74461b07256bd3d/resnet/configs/imagenet_configs.py#L8-L45)

Figure 3 compares ImageNet train loss on a logarithmic vertical axis and single-crop classification error on a percentage axis. The horizontal axes show epochs. The loss curves largely track one another and the validation errors end close together. These are learning curves against progress through the data, not clocks. Figure 4 makes the more diagnostic comparison on *the same* CIFAR-10 RevNet-164. Its left panel plots the angle between gradients from stored and reconstructed activations, which grows into the high single digits late in the plotted run. The right panels compare log-scale training loss and classification error. Their curves are close. This demonstration uses the tested depth, precision and training conditions. With a small gradient angle, the magnitudes may still differ. [Paper, Figures 3–4 and captions](https://papers.nips.cc/paper_files/paper/2017/file/f9be311e65d81a9ad8150a60844bb94c-Paper.pdf#page=8)

**Cost of a complete update.** Let $N$ denote the dominant forward multiply-add count. A conventional stored-activation update costs roughly $3N$, including the $2N$ backward pass. Reusing the two local branch tapes costs about $4N$. Reconstructing and then rerunning the whole unit, as in the paper's TensorFlow implementation, costs about $5N$. These estimates omit boundaries, memory traffic and kernel scheduling. The paper describes updates as roughly 1.5–2 times as costly depending on implementation. Measure elapsed time and peak allocated memory over complete updates at the same batch size and precision. Separately measure maximum batch that fits, examples per second and time to the same validation target. Validation and inference only run forward, so they gain no activation-reconstruction speedup. Table 5 reports approximately 178 versus 180 MB for parameters, and 5,250 versus 1,440 MB for activations, so RevNet uses about 27.4% of the reported ResNet activation storage in this comparison. It does not report a 3.65-fold reduction in total device peak. Appendix 7.2 describes a separate memory-capacity exercise with tensor handles and a 600-layer demonstration using explicit loops. The pinned README lists the loop implementation as a future release. [Paper, §§3.2, 5.1, Table 5 and Appendix 7.2](https://papers.nips.cc/paper_files/paper/2017/file/f9be311e65d81a9ad8150a60844bb94c-Paper.pdf#page=5) · [Pinned release scope](https://github.com/renmengye/revnet-public/blob/5486f6147bb1b61577e8be5db74461b07256bd3d/README.md)

For $L$ equal-shape reversible units in a fixed number of stages, the largest local tape and the stage boundaries have activation storage independent of $L$. Unique weights, their gradients, momentum and normalization state grow with the number of untied units. A framework that retains every original forward graph forfeits the activation saving even when its formulas are correct. An auxiliary prediction, skip into a decoder, external consumer, or loss that reads every intermediate map makes those values live beyond their original units. Budget those consumers and the largest branch workspace explicitly. Conventional checkpointing can retain the original architecture and recompute selected sections from stored inputs. Compare it when retrofitting an existing residual classifier or when the largest single branch dominates peak memory. [Paper, Table 1](https://papers.nips.cc/paper_files/paper/2017/file/f9be311e65d81a9ad8150a60844bb94c-Paper.pdf#page=6) · [Checkpointing algorithm](https://arxiv.org/pdf/1604.06174)

## Extend a trained stage without changing its initial predictions

Suppose an existing even-width image classifier has a long fixed-resolution stage, known gradient-memory pressure and an ordinary head on its last feature map. A proposed experiment inserts additional reversible units *after* an existing unit while preserving the initial map into the next layer. With a pretrained RevNet this reuses every existing parameter and running statistic. For a conventional host, only the inserted chain is reversible. Keep its original surrounding graph and tape. Replacing an arbitrary pretrained residual unit by two half-width branches offers no general weight conversion that preserves its function. If memory is the only objective for that host, first compare forward checkpointing of the existing graph. The added units have possible value when the application also needs more capacity. Net2DeeperNet is a related way to preserve predictions while increasing depth. It inserts an identity mapping subject to conditions on the layer's activation. Here the zeros at the ends of the two residual branches leave existing features unchanged through the two shortcuts. [Net2Net, §2.4](https://arxiv.org/pdf/1511.05641#page=5) Kitaev et al. demonstrated a separate architectural transfer to sequences by placing attention and a feed-forward network inside reversible residual connections. Their hashing and chunking address different costs, and their experiments did not transfer image convolution weights. [Reformer, §3 and Figure 3](https://arxiv.org/pdf/2001.04451#page=6)

~~~text
extend_and_fit(old_state, position, count, training_batches, validation_images,
               extra_updates, rate_for, wd, spacing, optimizer_policy):
    require count >= 1, position inside a stage after its first unit
    require even width at position, same width and spatial grid across the insertion
    M = copy old_state.model with its head, running statistics and existing stable IDs
    if optimizer_policy == CONTINUE:
        v = copy old_state.velocity by parameter ID; step = old_state.step
    else:                                    # explicit RESTART, also apply to comparison model
        require optimizer_policy == RESTART
        v = zeros by old parameter ID; step = 0
    for k in 1..count:
        U = new fixed-width basic unit with fresh ID, stride=1, both shortcuts identity
        U.boundary = false
        for Q in [U.F,U.G]:
            allocate two 3-by-3 kernels on Q, with normalization and ReLU before each
            Q.first_kernel = fresh fan-scaled sample, distinct draw for each branch/unit
            Q.last_kernel = zeros; Q has no convolution biases
            Q.sites: gamma=1, beta=0, running_mean=0, running_variance=1
            for each new trainable parameter w on Q: v[w.id] = 0
        splice U immediately after position in M.units; position = U
    return fit_and_evaluate((M,v,step),training_batches,validation_images,
                            extra_updates,rate_for,wd,spacing)
~~~

Supply a rate schedule defined over the added updates. Continuing from step 80,000 for 100 updates selects rates at steps 80,000 through 80,099. Restarting the optimizer selects steps zero through 99. Neither choice silently ends the run at the old training budget. Both branch outputs are zero at insertion when their intermediate values remain finite, so the host receives the same feature map in training and evaluation before the first update. Existing normalization sites see their old inputs and have the same initial state. The added sites can collect their own statistics. Nothing is removed. A nonzero hidden activation $u$ and an upstream gradient $g$ can give a nonzero final kernel gradient from their spatial correlation. The chain rule through a zero final kernel sends zero **task gradient** to its earlier convolution and normalization parameters on the first update. The direct skip gradients on the old map still flow through. New first kernels can move from weight decay even at this step, and copied host parameters can move from task gradients, decay or existing momentum. If every hidden branch were also initialized to zero, the last kernel would lack a useful input. Distinct hidden branch weights break symmetry as their output kernels start learning. Once a final kernel changes, the extension need no longer preserve predictions. New branches add forward work and weights at inference. Training also pays for backward work, gradients and optimizer state.

Check the initial logits on identical images in evaluation mode, then compare the original model, the expanded model with ordinary stored-activation backpropagation, and the same expanded model with reversible backpropagation. Keep batches, augmentation, normalization groups, precision and optimizer states matched. This separates extra capacity from gradient reconstruction. First compare unchanged recipes. If the new paths grow too abruptly, compare a smaller peak rate for the new kernels or a short warmup with an equal search budget for controls. If the last kernels barely move before a scheduled decay, inspect their gradient norms and updates, then compare delaying that decay or extending the budget while charging the extra work. Preserve the old groups' rate and velocity as the initial continuation control. Compare under both matched updates and matched wall time. Decline the extension if it fails the application's accuracy and throughput requirements relative to the unchanged host or checkpointed baseline; an unproductive tuning run alone cannot assign a cause.

## Limit inverse drift without changing the classifier

A long chain of floating-point sums and subtractions can lose input bits. Even a scalar addition in 32-bit floating point can absorb one when added to $2^{24}$ under nearest-even rounding. Subtracting $2^{24}$ returns zero. Strong local changes in $F$ or $G$ can amplify such errors in earlier blocks. Mathematically invertible transformations can also be poorly conditioned. Behrmann et al. demonstrated serious failures for an unregularized affine-coupling CIFAR-10 classifier and much smaller errors in their additive comparator. Their Table 2 concerns a different Glow-based architecture. It identifies a failure mechanism and an alternative involving regularization without measuring the risk of this specific RevNet. [Behrmann et al., §4 and Table 2](https://proceedings.mlr.press/v130/behrmann21a/behrmann21a.pdf#page=7)

The optional anchors in the caller are a proposed compromise. Choose a trial spacing $m$ in **reversible units within each stage** and retain the output of each $m$th one unless it ends the run. The terminal value of each run is already available at a boundary input or the head. In the reverse loop restore the original saved value before reversing that unit. Keep the actual incoming gradient. With equal map size $A$, the extra storage scales as $O(A L/m)$ while inverse chains extend at most about $m$ units. The extra copies change neither forward logits nor parameterization. They cannot undo an already inaccurate incoming gradient from higher layers or cure catastrophic cancellation within a single block.

Choose spacing under a measured memory budget. On fixed development batches compare reconstructed inputs, relative weight-gradient error $\lVert g_{\mathrm{reconstructed}}-g_{\mathrm{stored}}\rVert_2/\lVert g_{\mathrm{stored}}\rVert_2$, and gradient angle against an ordinary stored-activation pass on the same weights and batches, with running-statistic writes suppressed for the check. Report zero-reference norms separately; angles need two nonzero finite vectors. Evaluate early and late in training. Shorten the spacing if errors grow with distance from an anchor. If a single block fails, test higher precision for its stored streams and additions, or save its input and replay its forward operation exactly as for a boundary. Promote operands *before* the lossy addition. Reject an anchor configuration if its peak storage erases the gain or its gradients, held-out error or runtime miss the application tolerance. If ordinary checkpointing meets the same limits on the original model with less work, it is the better retrofit. None of these comparisons was executed for this report.

The inspected conference PDF includes its appendix. The report contains an analytical reconstruction and proposed adaptations. It provides no new training, runtime or device-memory measurements. The independent verdict covers the written study. Source and figure inspection
