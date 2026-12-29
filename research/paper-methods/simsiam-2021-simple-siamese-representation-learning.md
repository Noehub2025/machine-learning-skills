# SimSiam: learning representations with a shared encoder and stopped targets

## Conclusion and scope

SimSiam trains one encoder on two transformations of the same image. A predictor transforms each view's projected representation; its target is the other view's projection with the gradient stopped. Both directions contribute to **one** optimizer update. The two branches share parameters and normalization state. There is no separate teacher, exponential moving average, negative-pair denominator or representation queue. The deployed representation is the backbone output before the projector and predictor. [S1, §3, Algorithm 1; S2, `SimSiam.forward`]

The useful engineering claim is that this particular combination can learn without those other mechanisms. It is not a theorem that stop-gradient prevents every form of collapse. Small-model behavior, augmentation semantics, predictor optimization and normalization still matter. Low similarity loss can coexist with lost information, and nonzero variation in every channel does not establish that the representation has useful rank.

Chen and He's paper appeared at CVPR 2021. The supplied ten-page PDF is visibly marked **arXiv:2011.10566v1, 20 November 2020**, and includes Appendices A–D on page 10. This report preserves that version's settings and distinguishes the later official release. The complete supplied paper, all four figures, Algorithm 1 and all tables were read; the official model, augmentation, pretraining and linear-evaluation files were inspected. No model was trained or executed. [S1; S2]

## Method coverage

| Part | Treatment |
| --- | --- |
| Two independently augmented views and shared encoder | Full pairing, forward order and original image identity. |
| Projector, predictor and stop-gradient | Exact head structure, separate gradient roles and initialization. |
| Batch normalization and optimizer state | Participants, running-buffer updates, parameter groups, schedules and checkpoint boundaries. |
| Negative cosine objective and published numerical implementations | Original reconstruction with explicit denominator choices; normalized squared-distance equivalence has a stated domain. |
| Representation monitoring, export and frozen linear classification | Complete callers through features, classifier updates and final predictions. |
| Head resizing, changed batch and predictor learning rate | Concrete weight/state treatment and first-update consequences. |
| Alternating-optimization and representation-memory experiments | Retained as separate evidence and hypotheses. They are not the default algorithm or a proven explanation. Their unreleased caching/normalization details are not filled in as historical facts. |
| Detection, segmentation and CIFAR transfer | Preserve settings and results. Full detector implementation is inherited evaluation machinery, not an omitted SimSiam operation. |
| Conditional covariance penalty | Explicit proposed implementation for redundant features, with its own costs and failure conditions. |

## Construction and development

Let $r_\theta(x)\in\mathbb R^H$ be the backbone's pooled feature, $g_\theta$ the projector, and $h_\phi$ the predictor. For two independent augmentations $x_1,x_2$ of one source image,

$$
z_1=g_\theta(r_\theta(x_1)),\quad z_2=g_\theta(r_\theta(x_2)),\qquad
p_1=h_\phi(z_1),\quad p_2=h_\phi(z_2).
$$

For nonzero vectors, define $D(p,z)=-p^\top z/(\|p\|_2\|z\|_2)$. The batch objective is

$$
L=\frac{1}{2N}\sum_{i=1}^N
\left[D(p_{1,i},\operatorname{sg}(z_{2,i}))+
D(p_{2,i},\operatorname{sg}(z_{1,i}))\right].
$$

The first term trains the first view through predictor, projector and backbone. Its second-view target has no gradient. The second term reverses those roles. Consequently, neither whole encoder branch is frozen. Detaching a tensor does not turn a network into evaluation mode, undo a normalization-buffer update, or remove that tensor's use in another gradient path. [S1, Eqs. 1–4]

The saved [SimCLR report](simclr-2020-contrastive-visual-learning.md) establishes a contrasting objective: all views participate in a positive/negative softmax and receive both anchor and candidate gradients. The [BYOL report](byol-2020-bootstrap-representation-learning.md) establishes the closest stopped-target predecessor, with a separate averaged target and different heads, loss scale, initialization and optimization. SimSiam's successful recipe does not imply that setting BYOL's averaging retention to zero preserves its performance. The [MoCo report](moco-2020-momentum-contrast.md) distinguishes momentum keys, queues and the later augmentation/head changes. These retained findings are reused within their recorded scope; no earlier report needs revision from this inspection. [S3]

SimSiam's contribution is the working shared-weight construction and controlled investigation of which ingredients matter. The initializers, residual network, multilayer perceptrons (MLPs), normalization, cosine comparison and stopped gradients are inherited operations. Figure 3's descriptions of “removing” components from other methods are conceptual comparisons, not literal recipes that preserve every other training choice.

### What the mechanism explanations establish

The original alternating-optimization hypothesis introduces a representation variable for each image and alternates between network updates and target estimation. Section 5.3 explicitly says this does not explain why collapse is prevented. The predictor-as-expectation interpretation also needs care: the least-squares optimum for a predictor of $Z_2$ from $Z_1$ is $\mathbb E[Z_2\mid Z_1]$, not automatically an augmentation average conditioned on the original image. The input representation may have already discarded information. Normalized finite networks with moving parameters further depart from that idealized regression problem. [S1, §5; deduction]

Later work tests the predictor on the opposite gradient path and explicit averaging over many augmentations. Its failures challenge the claim that estimating an augmentation expectation alone explains the predictor's success. It instead emphasizes gradient asymmetry and examines centering/decorrelation effects. These are conditional mechanisms and experiments, not permission to invert a bottleneck predictor: a map through 512 hidden coordinates need not have an inverse on arbitrary 2,048-dimensional inputs. [S4, §§2–3, Appendices A.3–A.5]

A separate later study finds partial dimensional collapse for smaller encoders on larger ImageNet subsets, despite retaining SimSiam's usual components. It changes the practical question from “did every output become constant?” to “which independent directions survived?” Its width/depth and data-order experiments motivate checking representation spectra and training exposure together. They do not establish that adding width or changing sample order always helps. [S5, §§3–4]

## What the diagrams establish

| Visual actually viewed | Reading and consequence |
| --- | --- |
| Figure 1, page 1 | One direction is drawn: predictor on the gradient-carrying side, stopped projection on the target side, shared encoder. Equation 4 and Algorithm 1 supply the reverse direction. Copying the picture as two separately optimized networks would be wrong. |
| Algorithm 1, page 2 | Both projections and predictions precede a single loss/backward/update. Stop-gradient is applied to the target argument of each comparison. |
| Figure 2, page 3 | Over 100 epochs, removing stop-gradient drives loss near its minimum, output variation near zero and nearest-neighbor accuracy near chance. The displayed linear result is 67.7 ± 0.1 over five trials versus 0.1 without stopping. Loss, variation and a labeled monitor answer different questions. |
| Figure 3, page 8 | Dashed arrows denote backward paths; red components distinguish SimCLR, BYOL and SwAV. Missing symmetric arrows are intentional simplifications, not evidence for omitting the reverse loss. |
| Figure D.1, page 10 | CIFAR-10 nearest-neighbor curves span 800 epochs and a truncated accuracy axis; the separate linear scores are 91.8 versus 91.1. This uses a CIFAR ResNet-18, a two-layer projector and no blur, not the ImageNet pipeline unchanged. |

Pages 4 and 7 were also viewed to verify ablations and transfer tables.

## Evidence and possible causes

Keep the controls independently selectable:

| Intervention | Reported observation | Engineering judgment |
| --- | --- | --- |
| Remove stop-gradient only | 0.1% linear accuracy and collapsed output variation. | Its placement matters under this recipe; this does not prove all stopped-target designs are stable. |
| Remove predictor | 0.1%; with symmetric loss and identity predictor the gradient equals half that of the unstopped direct comparison. | The useful asymmetry involves the predictor and gradient route together. |
| Freeze a randomly initialized predictor | 1.5%; loss remains high rather than reaching a collapsed minimum. | Failure to optimize is different from constant representations. |
| Keep predictor rate constant instead of cosine decay | 68.1 versus 67.7 in Table 1. | A separate parameter-group schedule is a supported option; it is not a universal faster-is-better rule. |
| Change batch size | 66.1 at 64, 68.1 at 256/512, 64.0 at 4096, with linear rate scaling and warm-up for larger batches. | Absence of negatives removes one batch dependence, not normalization or optimizer dependence. |
| Remove all MLP normalization / keep hidden normalization / add projector-output normalization / also normalize predictor output | 34.6 / 67.4 / 68.1 / unstable. | These are four different controls. “No MLP normalization” does not remove the backbone's normalization. Instability is not automatically collapse. |
| Cross-entropy instead of cosine; asymmetric instead of symmetric loss | 63.2 for cross-entropy; 64.8 asymmetric; 67.3 with doubled asymmetric sampling. | Loss, gradients and image exposure change. Symmetry improves this recipe but is not necessary in every tested condition. |
| Output width 256, 512, 1024, 2048 | 65.3, 67.2, 67.5, 68.1; predictor bottleneck remains one quarter of output width. | This is a joint width/ratio experiment, not a single output-dimension change with every other matrix fixed. |

These observations are from 100-epoch ImageNet studies unless specified otherwise. The paper's no-MLP-normalization trial additionally uses ten warm-up epochs. Predictor-output normalization and a frozen predictor are poor outcomes for different reasons; merging them into one “collapse” category loses the useful diagnosis. [S1, §4; Appendix B]

Table 4 compares method-specific reproductions using two 224-by-224 views. SimSiam reaches 68.1 at 100 epochs and 71.3 at 800; BYOL reaches 74.3 at 800 in that comparison. The competing SimCLR and SwAV reproductions use three-layer projectors rather than their original two, and MoCo v2 uses a symmetric loss. Therefore, these are complete-recipe comparisons with different batch sizes and training work, not an isolated test of negatives or a teacher. [S1, §6; Appendix C]

The “optimal” SimSiam transfer row changes pretraining learning rate to 0.5 and weight decay to $10^{-5}$, despite similar ImageNet linear accuracy. Downstream learning rates are selected per method. For COCO box average precision, the base/optimal rows are 37.9/39.2; the supervised row is 38.2. This shows that linear ranking and transfer ranking need not agree. It does not identify which changed pretraining scalar caused the improvement. [S1, Table 5, §6.1]

The proof-of-concept experiments remain separate: frozen target caches for 1/10/100 steps or one epoch give 68.1/68.7/68.9/67.0; an image-indexed target moving average with coefficient 0.8 reaches 55.0 without the predictor. These require extra target computation or per-image state and do not establish equivalence to ordinary SimSiam, a momentum encoder, or explicit multi-view averaging. The released files do not implement those variants, so this report does not claim to recover their exact buffer, cache or first-visit policy. [S1, §5.2]

## Implement the method

### A. Construct the representation and prediction paths

Use an image backbone returning pooled features of width `H`. The default ResNet-50 has `H=2048`; the code's projector hidden width follows `H`, while projection width `d` and predictor hidden width `b` are separate configuration values. Defaults are `d=2048`, `b=512`. A switch to an ImageNet ResNet-18 can therefore shrink both the backbone output and projector hidden layers; that is more than deleting residual blocks.

Dense weights and present biases use independent uniform samples on $[-1/\sqrt{\mathrm{fan\_in}},1/\sqrt{\mathrm{fan\_in}}]$, matching the supplied appendix's stated default. The checked historical torchvision ResNet initializes convolution weights with He normal using fan-out, normalization scales to one and offsets to zero, then zeroes each residual branch's final normalization scale. Its zero scale receives a task gradient before the preceding branch weights receive task gradients; decay can still change weights. Transition projections and post-addition activation mean not every residual block is initially an identity on arbitrary inputs. [S1, Appendix A; S2; S6]

All normalization state consists of running means, running variances and counters, plus learned scales/offsets where present. Initialize means to zero, variances to one and counters to zero. The final projector normalization has **no** learned scale or offset in the release, a supported paper ablation. The release retains a randomly initialized last-projector bias but freezes it; training-mode centering cancels it, while evaluation must retain its value and corresponding running mean. A port may use zero bias from the start, but must not delete a trained frozen bias without converting its running mean.

```text
NEW_HEADS(H, d, b, rng):
    require H > 0, d > 0, b > 0
    projector.W1 = uniform_matrix(H,H, bound=1/sqrt(H), rng)
    projector.W2 = uniform_matrix(H,H, bound=1/sqrt(H), rng)
    projector.W3 = uniform_matrix(H,d, bound=1/sqrt(H), rng)
    projector.bias3 = frozen_uniform_vector(d, bound=1/sqrt(H), rng)
    projector.BN1 = new_BN(H, affine=true)
    projector.BN2 = new_BN(H, affine=true)
    projector.BN3 = new_BN(d, affine=false)
    predictor.V1 = uniform_matrix(d,b, bound=1/sqrt(d), rng)
    predictor.V2 = uniform_matrix(b,d, bound=1/sqrt(b), rng)
    predictor.bias2 = trainable_uniform_vector(d, bound=1/sqrt(b), rng)
    predictor.BN = new_BN(b, affine=true)
    return projector, predictor

PROJECT(projector, y[N,H], mode):
    a = relu(BN_FORWARD(y @ projector.W1, projector.BN1, mode))
    a = relu(BN_FORWARD(a @ projector.W2, projector.BN2, mode))
    z = BN_FORWARD(a @ projector.W3 + projector.bias3, projector.BN3, mode)
    return z

PREDICT(predictor, z[N,d], mode):
    a = relu(BN_FORWARD(z @ predictor.V1, predictor.BN, mode))
    return a @ predictor.V2 + predictor.bias2

ENCODE(model, images, mode):
    y = BACKBONE_WITH_GLOBAL_POOL(model.backbone, images, mode)
    return y, PROJECT(model.projector,y,mode)
```

`BACKBONE_WITH_GLOBAL_POOL` is the supplied standard ResNet, with all its normalization following B. There is no activation after either output linear layer. `new_BN` implements the initialization above with epsilon $10^{-5}$ and running-update fraction 0.1. Matrix conventions use row vectors. Source: `simsiam/builder.py`, constructor and forward.

### B. Normalization is shared mutable state

`A` contains one view branch across the complete normalization group. A head channel aggregates over its `N` images; convolutional normalization additionally aggregates over spatial positions. With synchronized normalization, statistics and their derivatives include all participating devices. The pseudocode treats that group as one logical array; an implementation may combine counts, sums and squared deviations across devices without concatenating images. All participants execute the same collective calls in the same order.

```text
BN_FORWARD(A, state, mode):
    if mode == "train":
        n = number_of_values_per_channel(A across normalization group)
        require n > 1
        mean = sum_over_participants(A) / n
        centered = A - mean
        variance = sum_over_participants(centered*centered) / n
        normalized = centered / sqrt(variance + state.epsilon)
        state.running_mean = 0.9*state.running_mean + 0.1*stop(mean)
        state.running_var = 0.9*state.running_var + 0.1*stop(variance*n/(n-1))
        state.counter += 1
    else:
        require mode == "eval"
        normalized = (A-state.running_mean) / sqrt(state.running_var+state.epsilon)
    if state.affine:
        return state.scale*normalized + state.offset
    return normalized
```

Training normalization uses the population variance, whereas this historical running variance uses its sample-unbiased correction. Means/variances used in the forward remain differentiable; only saved buffers are detached. This convention is supported by the inspected PyTorch 1.7.0 source, the version named in the release README. [S6]

The order in C is two encoder forwards followed by two predictor forwards. Each shared encoder normalization buffer is updated twice; each predictor buffer is also updated twice. If a running mean starts at zero and the first/second view means are 2 and 4, its new value is $0.9(0.1\times2)+0.1\times4=0.58$. Concatenating both views into one normalization batch gives mean 3 and one update to 0.3, as well as different training normalized values. Two forwards are therefore not merely a slower implementation of concatenation. Stop-gradient does not change either buffer calculation.

### C. Pairwise loss and one complete optimizer update

The augmentation function independently samples each image/view. The release's order is random resized crop to 224 with area scale 0.2–1.0; color jitter with strengths 0.4/0.4/0.4/0.1 applied with probability 0.8; grayscale with probability 0.2; Gaussian blur with probability 0.5 and radius sampled from 0.1–2.0; horizontal flip; conversion to floating RGB and channel normalization with mean `(0.485,0.456,0.406)` and standard deviation `(0.229,0.224,0.225)`. Standard crop/aspect-ratio/interpolation behavior must be recorded when porting; changing it is a data-pipeline change. The two views retain the same image key and batch row. [S1, Appendix A; S2, `TwoCropsTransform`, `GaussianBlur`, augmentation list]

Two numerical objectives are explicit. `paper_normalize` mirrors the sketch's separate row normalization, with a chosen norm floor $10^{-12}$. `release_1_7` mirrors the checked historical cosine primitive: square-root of the clamped product of squared norms, with epsilon $10^{-8}$. These agree away from their floors but need not agree near zero. A modern library's default is not a substitute for this declared choice.

```text
PAIR_LOSS(p[N,d], target[N,d], numeric_mode):
    t = stop(target)
    if numeric_mode == "paper_normalize":
        pn = p / max(row_l2_norm(p),1e-12)
        tn = t / max(row_l2_norm(t),1e-12)
        similarity = row_sum(pn*tn)
    else:
        require numeric_mode == "release_1_7"
        denominator = sqrt(max(row_sum(p*p)*row_sum(t*t),1e-16))
        similarity = row_sum(p*t) / denominator
    return -mean_over_images(similarity)

VIEW_PAIR_LOSS(model, x1, x2, numeric_mode, covariance_weight=0):
    y1,z1 = ENCODE(model,x1,"train")
    y2,z2 = ENCODE(model,x2,"train")
    p1 = PREDICT(model.predictor,z1,"train")
    p2 = PREDICT(model.predictor,z2,"train")
    loss = (PAIR_LOSS(p1,z2,numeric_mode) + PAIR_LOSS(p2,z1,numeric_mode))/2
    if covariance_weight > 0:
        loss += covariance_weight*(OFF_DIAGONAL_COVARIANCE(y1)+OFF_DIAGONAL_COVARIANCE(y2))/2
    return loss, stop(y1), stop(z1)

SGD_STEP(parameters, gradients, velocity, rates, weight_decay, momentum):
    for name in parameters with a defined gradients[name]:
        g = gradients[name] + weight_decay*parameters[name]
        velocity[name] = momentum*velocity[name] + g
        parameters[name] -= rates[group_of(name)]*velocity[name]
    return parameters, velocity

TRAIN_SIMSIAM(model, images_by_key, config, rng, resume=None):
    require config.global_batch_size >= 2 and complete global batches available
    if resume is None:
        state = {velocity:zeros_like(named_trainable_parameters(model)), step:0,
                 next_epoch:0, next_batch:0, ordered_keys:None, rng:copy(rng)}
    else:
        require resume.config == config and resume.image_keys == images_by_key.keys
        load_parameters_and_buffers(model,resume.model)
        state = copy(resume.state)                 # includes saved permutation and RNG
    for epoch in state.next_epoch .. config.epochs-1:
        if state.ordered_keys is None:
            state.ordered_keys = random_permutation(images_by_key.keys,state.rng)
            state.next_batch = 0
        batches = full_batches(state.ordered_keys,config.global_batch_size)
        for batch_index in state.next_batch .. len(batches)-1:
            keys = batches[batch_index]
            x1 = [AUGMENT(images_by_key[k],state.rng) for k in keys]
            x2 = [AUGMENT(images_by_key[k],state.rng) for k in keys]
            saved_buffers = copy(all_BN_buffers(model))
            zero_parameter_gradients(model)
            loss, monitor_y, monitor_z = VIEW_PAIR_LOSS(model,x1,x2,config.numeric_mode,
                                                       config.covariance_weight)
            if not finite(loss):
                restore_BN_buffers(model,saved_buffers); return failed_state(state,"nonfinite loss")
            backward(loss)                         # both directions, one shared graph/update
            gradients = complete_global_mean_gradients(model)
            if any defined gradient is nonfinite:
                restore_BN_buffers(model,saved_buffers); return failed_state(state,"nonfinite gradient")
            rates = PRETRAIN_RATES(epoch,config)
            candidate_parameters, candidate_velocity = SGD_STEP(copy(named_trainable_parameters(model)),
                    gradients,copy(state.velocity),rates,config.weight_decay,config.momentum)
            if any candidate parameter or velocity or current BN buffer is nonfinite:
                restore_BN_buffers(model,saved_buffers); return failed_state(state,"nonfinite state")
            commit(model,candidate_parameters); state.velocity = candidate_velocity
            state.step += 1
            state.next_batch = batch_index+1
            if checkpoint_due(state.step):
                save_copy({model:parameters_and_buffers(model),state:state,
                           config:config,image_keys:images_by_key.keys})
        state.next_epoch = epoch+1
        state.next_batch = 0; state.ordered_keys = None
    return {pretraining_model:model, training_state:state,
            encoder:EXPORT_BACKBONE(model), config:config}

PRETRAIN_RATES(epoch,config):
    peak = config.base_rate*config.global_batch_size/256
    encoder_rate = peak*(1+cos(pi*epoch/config.epochs))/2
    predictor_rate = peak if config.fixed_predictor_rate else encoder_rate
    return {backbone:encoder_rate, projector:encoder_rate, predictor:predictor_rate}
```

Parameter and gradient dictionaries use stable names; copying them preserves those names. `group_of` maps backbone, projector and predictor names to their respective groups. The probe below puts both classifier tensors in the `head` group. Standard automatic differentiation supplies all live-path derivatives. A resume restores the frozen bias, normalization buffers/counters, velocities, saved permutation, next batch, random state and original schedule horizon. The explicit cursor skips earlier batches without resampling their augmentations. The release saves model, optimizer and epoch, but not complete augmentation/data random streams. It supports checkpoint continuation, not a demonstrated bitwise replay. The failure branch above preserves the previous parameters/velocities and restores buffers, then stops; its consumed random draws are not rolled back. It does not silently skip an update after mutating normalization state.

The default release recipe uses 100 epochs, global batch 512, base rate 0.05, momentum 0.9 and weight decay $10^{-4}$ applied to trainable biases and normalization parameters too. The README enables a fixed predictor rate; the command-line default alone does not. At batch 512 the initial rate is 0.1. Weight decay is included **before** momentum, matching stochastic gradient descent (SGD) with coupled regularization; it is not an AdamW-style separate shrinkage. The tutorial uses `covariance_weight=0` for the original method.

For equal-size distributed shards, averaging local mean-loss parameter gradients reproduces the global mean provided synchronized normalization's backward is correct. For unequal shard sizes, weight local losses by their sample counts; averaging unweighted means changes the objective. `complete_global_mean_gradients` denotes this standard reduction, not a second division by device count. There is no negative-feature all-gather or queue update. The official pretraining caller supports distributed training only; the logical-global-batch pseudocode is a portable reconstruction, not a claim that its script runs unmodified on one device.

For orthogonal unit vectors $p=(1,0)$ and stopped $t=(0,1)$, one unsymmetrized loss is zero but its derivative with respect to $p$ is $(0,-1)$. The target derivative is zero. Detaching `z1` **before** its predictor would remove the first direction's encoder gradient while preserving a predictor gradient, a different algorithm. At the loss interface, if all prediction and target rows equal one constant unit vector, the loss is $-1$ despite containing no image information. This is not a construction of that state through the specified non-affine training normalization, which centers each target channel. The numerical floor prevents division failure, not collapse; a low loss alone does not certify useful representations.

The squared-distance identity $\|\hat p-\hat z\|_2^2=2+2D(p,z)$ holds when both hats are true unit vectors. Its gradient has a factor of two relative to negative cosine. Below a norm floor, the squared-norm terms are not constant. Do not replace the code with mean squared error without preserving its scale and domain. The inherited contrastive methods' losses also have different reductions, so identical learning rates do not imply identical parameter updates.

### D. Monitor information, export the correct state, and evaluate

Use fixed unlabeled diagnostic examples and a deterministic transform to compare checkpoints. Keep evaluation mode while extracting diagnostics so the monitor does not update training buffers. Examine both backbone `y` and projection `z`; surviving variation in one does not certify the other. The following reports coordinate variation and a spectrum from centered features. Its effective rank is a proposed diagnostic, not the later paper's fitted accuracy predictor.

```text
REPRESENTATION_DIAGNOSTICS(model, diagnostic_images):
    require len(diagnostic_images) >= 2
    Y = []; Z = []
    for batch in deterministic_batches(diagnostic_images):
        y,z = ENCODE(model, EVAL_TRANSFORM(batch), "eval")
        append_rows(Y,stop(y)); append_rows(Z,stop(z))
    result = {}
    for name,F in {"backbone":Y,"projection":Z}:
        norms = row_l2_norm(F)
        U = F / max(norms,1e-12)
        coordinate_std = sqrt(mean_rows((U-mean_rows(U))^2))
        X = F - mean_rows(F)
        singular = singular_values(X)              # include zero modes up to feature width
        eigen = singular^2 / (len(F)-1)
        if sum(eigen) == 0:
            effective_rank = 0
        else:
            probabilities = eigen / sum(eigen)
            effective_rank = exp(-sum_{p>0}(p*log(p)))
        result[name] = {norms:norms, coordinate_std:coordinate_std,
                        spectrum:eigen, effective_rank:effective_rank}
    return result

EXPORT_BACKBONE(model):
    artifact = copy(model.backbone including all normalization buffers)
    artifact.mode = "eval"
    artifact.preprocessing = fixed_resize256_center224_RGB_normalization
    artifact.output = "pooled features before projector"
    artifact.output_width = model.backbone.output_width
    return artifact

TRAIN_LINEAR_PROBE(encoder, labeled_training, config, rng):
    freeze_all_parameters(encoder); encoder.mode = "eval"
    frozen_reference = copy(parameters_and_buffers(encoder))
    head.W = normal_matrix(encoder.output_width,config.classes,std=0.01,rng=rng)
    head.bias = zeros(config.classes); velocity = zeros_like(head)
    for epoch in 0..config.epochs-1:
        rate = config.base_rate*config.batch_size/256*(1+cos(pi*epoch/config.epochs))/2
        for images,labels in shuffled_batches(labeled_training,config.batch_size,rng):
            features = stop(encoder(PROBE_TRAIN_TRANSFORM(images)))
            logits = features @ head.W + head.bias
            loss = mean(cross_entropy(logits,labels))
            gradients = differentiate(loss,head)
            head,velocity = SGD_STEP(head,gradients,velocity,{head:rate},0,0.9)
    require parameters_and_buffers(encoder) == frozen_reference
    return {encoder:encoder,head:head,class_mapping:config.class_mapping}

CLASSIFY(probe, original_images):
    features = probe.encoder(EVAL_TRANSFORM(original_images))
    logits = features @ probe.head.W + probe.head.bias
    probabilities = softmax(logits,axis=classes)
    labels = [probe.class_mapping[smallest_argmax(row)] for row in logits]
    return labels, probabilities
```

The exported `preprocessing` field is metadata. Encoder calls consume prepared tensors and do not apply another transform internally; each caller applies its selected transform exactly once. `PROBE_TRAIN_TRANSFORM` is random resized crop to 224, horizontal flip, RGB normalization; `EVAL_TRANSFORM` resizes the short side to 256, takes a 224 center crop and applies the same normalization. These are ordinary image transforms with recorded interpolation conventions. The probe caller uses the paper's explicit SGD alternative: 90 epochs, batch 256, base rate 30, zero decay and momentum 0.9. It is not its LARS result. The supplied appendix's Layer-wise Adaptive Rate Scaling (LARS) base rate is 0.02 with batch 4096; the released evaluation script defaults to 0.1 and wraps SGD in Apex LARC with trust coefficient 0.001 and clipping disabled when `--lars` is selected. The report preserves that difference rather than promising the published probe score from this SGD caller. [S1, Appendix A; S2, `main_lincls.py`]

As a diagnostic boundary, rows $(1,1)$ and $(-1,-1)$ have variation in both coordinates but their centered matrix has rank one. Mean per-channel standard deviation cannot distinguish this redundancy from two independent directions. Also, a diagnostic set of $n$ examples has centered rank at most $n-1$; report its size and keep it fixed rather than interpreting a small-sample rank ceiling as learned collapse. A labeled nearest-neighbor monitor or linear probe can test usefulness, but its labels are not unsupervised training inputs.

### E. Change head width or test a covariance intervention

A smaller output requires changing the projector's last matrix and normalization, both predictor matrices and its output bias. A smaller predictor bottleneck alone leaves the projector intact. The following explicit conversion reinitializes the affected prediction path rather than pretending arbitrary truncation preserves it. It preserves the backbone's evaluation function immediately, not the training objective or later representation.

```text
CHANGE_HEADS_AND_CONTINUE(bundle, new_d, new_b, images, config, rng):
    model = copy(bundle.pretraining_model)
    H = model.backbone.output_width
    new_projector,new_predictor = NEW_HEADS(H,new_d,new_b,rng)
    if new_d == bundle.config.d:
        new_projector = copy(model.projector)
    else:
        new_projector.W1 = copy(model.projector.W1)
        new_projector.W2 = copy(model.projector.W2)
        new_projector.BN1 = copy(model.projector.BN1)
        new_projector.BN2 = copy(model.projector.BN2)
    model.projector = new_projector
    model.predictor = new_predictor
    continuation = copy(config)
    continuation.d = new_d; continuation.b = new_b
    return TRAIN_SIMSIAM(model,images,continuation,rng,resume=None)

OFF_DIAGONAL_COVARIANCE(Y[N,H]):
    require N > 1
    X = Y - mean_rows(Y)
    C = transpose(X) @ X / (N-1)
    penalty = 0
    for i in 1..H:
        for j in 1..H:
            if i != j: penalty += C[i,j]^2
    return penalty/H

CONTINUE_WITH_COVARIANCE(bundle, images, lambda_value, config, rng):
    require lambda_value > 0
    model = copy(bundle.pretraining_model)
    continuation = copy(config); continuation.covariance_weight = lambda_value
    return TRAIN_SIMSIAM(model,images,continuation,rng,resume=None)
```

Fresh nonzero matrices allow task gradients into the changed head and retained layers on the first update, except for any zero-scaled residual paths already described. New normalization buffers start fresh; retained matrices keep their matching buffers. A whole-head reset would be another valid control, not the same weight reuse. If a small head only trains at a much smaller rate, examine prediction norms, effective rank and gradient balance before claiming lack of representational capacity.

The covariance caller is a **proposal** applied to backbone features on both live view paths. It adds no new parameters, so copied evaluation features are unchanged at conversion; its first gradient can change the backbone and subsequent targets. Its coefficient must be selected against both retrieval/classification quality and the spectrum under a fixed compute budget. Decorrelation alone admits zero features and is not a variance-preservation guarantee. The penalty costs $O(NH^2)$ work and $O(H^2)$ storage, unlike the $O(Nd)$ pairwise similarity. It should not be advertised as a free or universally stabilizing change. [Related construction: S4, Appendix A.6; proposed placement and caller]

## Use and adapt the method

Image pretraining is suitable when two transformations preserve the information a downstream task needs. Natural-image classification often tolerates crops and color changes; color-based defect identification may not. Two crops can also omit the same small lesion or object, teaching an invariance that destroys the desired signal. A cross-domain port must decide the valid pairing before copying the loss. For audio, graph or tabular observations, specify the encoder, paired transformations and output width; arbitrary column permutations, node deletion or time shifts are not justified merely because the loss accepts two tensors.

For scarce labels, pretrain only on allowed unlabeled data, export the backbone and use D's frozen probe as a representation test. End-to-end fine-tuning is a separate experiment: unfreeze selected backbone layers, explicitly decide whether their normalization buffers update, initialize a new task head, and assign separate learning rates. The report's complete supervised caller is the frozen probe; a medical segmentation decoder with alignment, mask and label conventions is outside that contract until those task details are supplied.

Prioritize modifications by the mechanism that changes:

| Change | Initialization, state and training decisions | Diagnostic comparison |
| --- | --- | --- |
| Predictor bottleneck or projection width | Use E's conversion. Keep matrix shapes coordinated, reset new normalization state and all optimizer velocities for a controlled continuation. Keep the backbone fixed at the moment of conversion. | Original checkpoint plus original heads; changed heads under the original recipe; changed heads with budgeted rate selection. Measure initial prediction norms, rank and a held-out probe. |
| Predictor learning rate | Keep architecture and weights; compare cosine for both groups with a fixed predictor rate using C. Reset optimizer state consistently across comparison arms. | Check whether predictor error tracks current targets and whether oscillation/feature redundancy increases; a smaller loss alone is insufficient. |
| Fewer images per update | Recalculate the **global** rate input, normalization population, number of updates and total images seen. Accumulation changes the optimizer batch but does not merge each forward's normalization statistics or its two buffer updates. | Compare same exposures, then same compute. The paper's larger-batch warm-up is a separate setting, not implemented by its small-batch release schedule. |
| Smaller backbone or more data | Track backbone width, projector hidden width, capacity, exposure order and spectral diagnostics together. Use the backbone's own initialization if training afresh; no arbitrary cross-architecture tensor slicing. | The same original recipe, matched tuning, and a comparable BYOL/contrastive baseline can distinguish recipe sensitivity from a universal capacity claim. |
| Change normalization | New statistics, scales and gradient coupling change the method. A layer-normalized head cannot preserve batch-normalized outputs for all batches by copying affine weights alone. | Test the changed head with its own initialization and rate selection. The paper's no-head-BN experiment is not a test of a normalization-free backbone. |

The default schedule has no learning-rate warm-up. The paper adds ten warm-up epochs for batch sizes at least 1024 and for its no-head-normalization control, while leaving other settings conditional. For a new port, treat peak rate, ramp length, total image exposure, decay endpoint and predictor schedule as separate decisions. If training length changes, specify whether cosine spans the new horizon or resumes the old one. Neither a frozen predictor nor a predictor with decayed rate is equivalent to the constant-rate variant.

## Specific limits and candidate improvements

**Invariance can erase the needed information.** The method has no label-based mechanism to reject a harmful positive pair. A concrete repair is to replace the crop/color policy with transformations that preserve the target factor, keeping the architecture and loss fixed; compare that intervention before adding model capacity. This requires domain knowledge of what may change, not merely stronger augmentation.

**Redundant coordinates can survive a simple collapse monitor.** The later capacity study motivates D's centered spectrum. E gives an implementable covariance intervention, but its zero-feature optimum remains a failure mode and its coefficient can compete with invariance. Reject a change that flattens correlations by shrinking all features or harms the held-out task. Increasing width and changing exposure order are alternative controls, not substitutes for that test.

**The teacher-free path still depends on a normalization population.** Small microbatches and identical inputs can make head statistics degenerate. Synchronized statistics require communication, and two branch calls must stay aligned across workers. Replacing them with local statistics, one concatenated view batch or a stateless normalizer changes gradients or stored state. If memory is the limitation, first account for activation storage, head width and normalization groups rather than treating gradient accumulation as exact large-batch emulation.

**The released backbone-width coupling can hide an intervention.** With hidden width equal to backbone output width, replacing ResNet-50 with ResNet-18 changes the head as well. To test backbone depth independently, explicitly select a fixed projector hidden width and initialize its changed first matrix with the correct fan-in; compare that variant separately. Exported inference cost concerns only the backbone and task head, while pretraining cost includes both view forwards/backwards, both projectors/predictors, momentum buffers and normalization communication.

The default projector has two $H\times H$ matrices and an $H\times d$ matrix; the predictor adds $d\times b$ and $b\times d$. Two live view graphs are retained until the shared backward. Removing a target network avoids BYOL's extra teacher storage/forwards, but it does not eliminate either view or the need to differentiate normalization statistics. Monitoring and repeated probe training also consume resources. No hardware-speed claim follows from counting only pairwise-loss operations.

**The explanatory variants have unresolved reproduction details.** Per-image moving-average targets require stable image identities and persistent target state; multi-step alternation requires cache invalidation tied to a particular parameter snapshot and augmentation sample. Their precise released construction is absent here. They remain evidence about possible optimization trajectories, not interchangeable recommended replacements. Implementing them as a new adaptation would require choosing initialization, normalization state, update order and caching scope explicitly and comparing the complete resulting algorithm.

## Remaining gaps and sources

The CVPR publication identity is verified, but the supplied text and numerical locators are the 2020 arXiv v1. Direct access to the conference supplement was blocked; the included appendix supplies the necessary method details. No claim of byte identity with the conference supplement is made. The official code is pinned to `a7bc1772896d0dad0806c51f0bb6f3b16d290468`. Historical dependency sources resolve cosine and normalization behavior; they do not establish compatibility with a current installation.

No training data, weights, logs or target benchmarks were executed. Initialization, head conversion and recovery examples are analytical. The source does not fully specify every historical image interpolation or random-stream convention. Exact reproduction of its unreleased alternation variants and complete detection pipelines is outside the implemented scope. Primary sources and reused findings were checked on 2026-11-18:

- **S1.** Supplied [arXiv v1](https://arxiv.org/abs/2011.10566v1), SHA-256 `37d37c81d423d503f54d99bc5c9d9dc23d07c7bd1aad62f37b47ec7d2871e63e`, ten pages including Appendices A–D. [CVPR 2021 publication record](https://openaccess.thecvf.com/content/CVPR2021/html/Chen_Exploring_Simple_Siamese_Representation_Learning_CVPR_2021_paper.html).
- **S2.** Official [model builder](https://github.com/facebookresearch/simsiam/blob/a7bc1772896d0dad0806c51f0bb6f3b16d290468/simsiam/builder.py), [pretraining caller](https://github.com/facebookresearch/simsiam/blob/a7bc1772896d0dad0806c51f0bb6f3b16d290468/main_simsiam.py), [augmentation helper](https://github.com/facebookresearch/simsiam/blob/a7bc1772896d0dad0806c51f0bb6f3b16d290468/simsiam/loader.py), [linear evaluation](https://github.com/facebookresearch/simsiam/blob/a7bc1772896d0dad0806c51f0bb6f3b16d290468/main_lincls.py), and README, all read in full.
- **S3.** Existing reviewed [BYOL](byol-2020-bootstrap-representation-learning.md), [SimCLR](simclr-2020-contrastive-visual-learning.md) and [MoCo](moco-2020-momentum-contrast.md) reports. Reused only the recorded gradient, normalization, predecessor and recipe distinctions stated above.
- **S4.** Zhang et al., [How Does SimSiam Avoid Collapse Without Negative Samples?](https://arxiv.org/html/2203.16262), §§2.1–2.3 and Appendices A.3–A.6, predictor-path controls and covariance construction. Conceptual inverses are not assumed implementable inverses.
- **S5.** Li, Efros and Pathak, [Understanding Collapse in Non-Contrastive Siamese Representation Learning](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136910476.pdf), §§3.1–3.5 and 4, capacity, partial collapse and data-order conditions. The report's effective rank is a separate diagnostic, not their fitted accuracy model.
- **S6.** Historical [PyTorch 1.7.0 cosine implementation](https://github.com/pytorch/pytorch/blob/v1.7.0/aten/src/ATen/native/Distance.cpp), `cosine_similarity`; [normalization implementation](https://github.com/pytorch/pytorch/blob/v1.7.0/aten/src/ATen/native/Normalization.cpp), running-statistic update; [torchvision 0.8.1 ResNet](https://github.com/pytorch/vision/blob/v0.8.1/torchvision/models/resnet.py), initialization. The chosen torchvision version makes the tutorial initialization explicit; the SimSiam README itself pins PyTorch, not every dependency.

External research used the available project `ml-research` path; adequate prior findings were reused instead of repeated.

## Review status

Document acceptance, implementation execution and measured representation quality remain separate statuses.
