# CaiT: Going deeper with Image Transformers

Class-Attention in Image Transformers (CaiT) showed that a deep image classifier can train more reliably when each residual branch starts small and learns how much to change each feature channel. Once the patch representations are ready, two short blocks can read them into a class token. These changes address different problems. At 36 blocks, LayerScale and the choice of stochastic depth affected convergence. In the paper’s stepwise comparison, adding the class-attention stage to an already stabilized network moved ImageNet top-1 accuracy from 83.0% to 83.2% (percentage of images whose highest-scoring class was correct). The 86.5% headline used a much larger distilled model fine-tuned at 448 pixels. [Touvron et al., supplied revision, §§2–4, Tables 5 and 8](https://arxiv.org/pdf/2103.17239v2)

## What changes from a vision transformer

The Vision Transformer (ViT) and Data-efficient Image Transformer (DeiT) project nonoverlapping image patches to tokens, add positions, and run a class token alongside the patches. Each token can query every other token in each block. A feed-forward network then transforms each token separately. CaiT retains the patch projection, positions, multihead attention, feed-forward layers, residual additions and layer normalization before each branch. It changes the following operations. [Maintained ViT study](vit-2021-vision-transformer.md) · [DeiT](https://proceedings.mlr.press/v139/touvron21a.html)

- **LayerScale** gives the attention output and the feed-forward output separate learned vectors. In a branch $x+\gamma\odot F(\operatorname{LN}(x))$, each entry of $\gamma$ multiplies one output channel at every token of every image. The shortcut passes the original $x$. Per-channel scaling lets channels take different steps from the same initial scale. The original ReZero Transformer shared one zero-initialized scalar between the attention and feed-forward branches in each layer. CaiT retains pre-normalization and warmup, and generally starts the vector at a small positive constant. [Figure 1 and Eq. 4](https://arxiv.org/pdf/2103.17239v2#page=4) · [ReZero, §6.1, Eq. 10](https://arxiv.org/html/2003.04887v2)
- **Class attention** moves the class token to the readout stage. Patch blocks operate on patches alone. The two readout blocks update the class token, which can attend to itself and every patch. The patches keep their forward values throughout this stage. Gradients still flow from each readout into the patch encoder. A learned seed that pools a set already appears in the Set Transformer. CaiT includes the current class token in the keys and values at each read and uses a position-aware image encoder. [Figure 2, Eqs. 5–9 and Appendix B](https://arxiv.org/pdf/2103.17239v2#page=6) · [Set Transformer, §3.2, Eq. 11](https://arxiv.org/html/1810.00825v3)
- **Talking-Heads attention**, an inherited component in the released patch encoder, mixes heads on both sides of the softmax. The class readout uses ordinary dot-product attention. Stochastic depth, the optional convolutional teacher, higher-resolution tuning, and evaluation cropping also have distinct roles. [Talking-Heads Attention](https://arxiv.org/abs/2003.02436) · [Released attention and blocks](https://github.com/facebookresearch/deit/blob/b61ce9afc516459ed1f6020eada857d723a90300/cait_models.py)

## Build the classifier

Choose a fixed grid of nonempty, unpadded red-green-blue images and use the same crop, patch order, channel order and class vocabulary as the checkpoint. With patch edge $P=16$, a $224\times224$ crop gives $N=196$ patches. Split width $D$ into $h$ heads of $d=D/h$ channels. Released named models use $d=48$, feed-forward width $4D$, biases on the projections, and layer-normalization epsilon $10^{-6}$. Each layer owns its weights, normalization gains and offsets, and two scale vectors. The pseudocode follows the corrected 2021 source with ordinary dropout set to zero. [Model constructors and forward](https://github.com/facebookresearch/deit/blob/b61ce9afc516459ed1f6020eada857d723a90300/cait_models.py) · [Pinned dependency, timm 0.3.2](https://pypi.org/project/timm/0.3.2/)

```text
# Arrays have a leading batch axis B. Affine maps act on the last axis with a bias.
# heads splits the last width D into h groups of d and orders axes [B,h,rows,d].
# join reverses heads. All parameters below belong to the indicated block a.
# LN (layer normalization) normalizes channels per row with its own learned gain/offset.
# GELU is the Gaussian error linear unit. Published factories use two class blocks.
function attention(a, rows_for_queries, rows_for_keys_and_values, talking):
    q = heads(a.q(rows_for_queries)) / sqrt(d)
    k = heads(a.k(rows_for_keys_and_values))
    v = heads(a.v(rows_for_keys_and_values))
    scores = q @ transpose_last_two(k)                 # [B,h,Q,K]
    if talking:
        for each image b, query i, key j:
            scores[b,:,i,j] = a.before(scores[b,:,i,j])  # affine h -> h
    weights = stable_softmax(scores, axis=key)
    if talking:
        for each image b, query i, key j:
            weights[b,:,i,j] = a.after(weights[b,:,i,j]) # no second softmax
    return a.out(join(weights @ v))                      # [B,Q,D]

function residual(base, branch, scale, rate, mode):
    contribution = branch * scale[None,None,:]
    if mode == train and rate > 0:                        # 0 <= rate < 1
        keep = Bernoulli(1-rate, shape=[B,1,1])          # fresh per call
        contribution = contribution * keep / (1-rate)
    return base + contribution

function feed_forward(a, rows):
    return a.down(GELU(a.up(rows)))                        # D -> 4D -> D

function patch_block(a, patches, mode):
    z = a.norm1(patches)
    branch = attention(a, z, z, talking=true)
    t = residual(patches, branch, a.att_scale, a.rate, mode)
    return residual(t, feed_forward(a, a.norm2(t)), a.ff_scale, a.rate, mode)

function class_block(a, patches, cls, mode):
    z = a.norm1(concat_rows(cls, patches))                # [B,N+1,D], cls first
    branch = attention(a, z[:,0:1,:], z, talking=false)
    t = residual(cls, branch, a.att_scale, 0, mode)
    return residual(t, feed_forward(a, a.norm2(t)), a.ff_scale, 0, mode)

function encode_patches(model, images, mode):
    # images [B,3,H,W], positive fixed H,W divisible by P, B >= 1
    grid = conv2d(images, model.patch_kernel, model.patch_bias, stride=P, padding=0)
    patches = flatten_spatial_in_row_major_order(grid)    # [B,N,D], kernel [D,3,P,P]
    patches = patches + model.position[None,:,:]          # N positions, no CLS entry
    for a in model.patch_blocks_in_order:
        patches = patch_block(a, patches, mode)
    return patches

function predict(model, images, mode):
    patches = encode_patches(model, images, mode)
    cls = broadcast(model.learned_cls, [B,1,D])           # same parameter across images
    for a in model.class_blocks_in_order:
        cls = class_block(a, patches, cls, mode)          # leave patches attached
    return model.head(model.final_norm(cls)[:,0,:])       # [B,number_of_classes]
```

The release packs the patch query, key and value maps into one projection. The pseudocode splits its three output slices in the same order. It also normalizes just the final class row. The release normalizes the concatenated rows and then selects row zero. The outputs and their gradients agree because layer normalization acts on channels within a row. The class-attention score array has $N+1$ keys, despite the $p$ label after Eq. 8. The concatenation, Appendix B self-key ablation and source agree. Only the per-head probabilities **before** the second Talking-Heads projection sum to one over keys. [Class attention, Talking-Heads and `forward_features`](https://github.com/facebookresearch/deit/blob/b61ce9afc516459ed1f6020eada857d723a90300/cait_models.py#L37-L252)

For deployment, if the branch ends in an affine projection $Wz+b$ in column-vector notation, replace its output weights and bias with $W' = \operatorname{diag}(\gamma)W$ and $b' = \gamma\odot b$. On the deployment copy, bypass the now-folded scale multiplication or set its scale vector to ones. The resulting evaluation branch agrees in real arithmetic with stochastic depth disabled. Keep the separate trainable scale and original projection in a resumable training checkpoint. The proposed folding changes the training parameterization and, in finite precision, can change rounding. This distinction helps explain why fixed scales in Appendix A are a meaningful control. [§2, LayerScale](https://arxiv.org/pdf/2103.17239v2#page=5)

**Trace a read and its gradient.** Suppose one class query has equal scores for its own key and two patch keys. In one value channel let the projected values be 9, 3 and 0. The attention output before the output projection is 4. Excluding the self-key would give 1.5. Under an identity output projection in that channel and gain $g$, the class residual adds $4g$ and the next class block reads the same two patches with the updated class row. With downstream derivative $u$ into that addition, the value-path derivative to the first patch value is $ug/3$. A stop-gradient at the patch tensor would discard its contribution to the encoder. As a separate head-mixing check, take two identical head probabilities $(1/2,1/2)$ over two keys and let the post-softmax affine map double head 1 only. Head 1 then weights its two values by $(1,1)$, producing their sum. An extra softmax would produce their average. These are hand traces of intermediate variables.

## Initialize, train and evaluate

The paper names models by the number of **patch** blocks, with two further class blocks. The preliminary DeiT-S study starts both branch scales at $0.1$ for 12 or 18 blocks. For the final two-stage models, the paper starts the scales in both stages at $10^{-5}$ for 24 patch blocks and $10^{-6}$ for 36 or 48. Table 4 specifies the following uniform patch drop probabilities for the final models. The release sets class-block drop probabilities to zero and the base constructor defaults the patch rate to zero. Pass the training rate explicitly. The April release with the XXS models also omitted the `DropPath` import needed for a positive rate. The November correction adds it. [Paper §2 and Table 4](https://arxiv.org/pdf/2103.17239v2#page=12) · [Import correction](https://github.com/facebookresearch/deit/commit/b61ce9afc516459ed1f6020eada857d723a90300)

| Paper width | 24 patch blocks | 36 patch blocks | 48 patch blocks |
| --- | --- | --- | --- |
| XXS (192) or XS (288) | 0.05 | 0.10 | — |
| S (384) | 0.10 | 0.20 | 0.30 |
| M (768) | 0.20 | 0.30 | 0.40 |

The XXS-36 factories for 224 and 384 pixels explicitly set $10^{-5}$, unlike the paper’s $10^{-6}$. Follow the chosen source for from-scratch comparisons. Loading a complete checkpoint restores its learned scales. The base constructor’s $10^{-4}$ is another default, outside those named settings. The release initializes class and position embeddings and linear weights with a truncated normal of standard deviation parameter 0.02, linear biases to zero, and the layer-normalization gain/offset to one/zero. Its patch convolution uses the dependency’s convolution initialization. [2021 model constructors](https://github.com/facebookresearch/deit/blob/b61ce9afc516459ed1f6020eada857d723a90300/cait_models.py#L177-L464)

For ImageNet-1k classification the paper reports 400 epochs at 224, effective batch size 1,024, repeated augmentation, Adam with decoupled weight decay (AdamW), peak learning rate 0.001, five epochs of warmup, cosine decay and weight decay 0.05. The preliminary comparison uses 300 epochs. Historical timm excludes one-dimensional parameters and biases from weight decay, and CaiT lists the position table and class token as additional exclusions. A larger stochastic-depth rate reduces the expected number of active branches per image and increases the magnitude on kept paths. It can change learning substantially even when LayerScale is fixed. Use Table 4 in its original setting, then inspect the loss, branch-to-shortcut norm ratios by depth, and validation accuracy when changing depth or width. [§§4.1–4.3](https://arxiv.org/pdf/2103.17239v2#page=8) · [Optimizer grouping in timm 0.3.2](https://pypi.org/project/timm/0.3.2/)

```text
# One nonempty batch. images have already been augmented; Y [B,K] contains
# matching class distributions (one-hot, smoothed or mixed), each summing to one.
# teacher, when used, is a fixed evaluation model with the SAME ordered K labels.
# Optimizer owns only trainable student parameters. step is a successful-update counter.
function learn(student, images, Y, teacher_or_none, state):
    logits = predict(student, images, train)
    target = Y
    if teacher_or_none exists:
        t = no_gradient(teacher_or_none.eval_forward(images))
        if shape(t) != shape(Y) or any_nonfinite(t): return state, failed_update
        id = first_argmax(t, axis=class)                      # smallest index on ties
        target = (Y + one_hot(id, K)) / 2
    loss = -sum(target * log_softmax(logits, axis=class)) / B
    grad = differentiate(loss, state.trainable_student_parameters)
    # AdamW proposal computes new trainable weights, moments, per-param steps;
    # rate uses state.step, no decay for excluded groups. No live mutation yet.
    proposed = AdamW_proposal(state, grad)
    if any_nonfinite(loss, grad, proposed.weights, proposed.moments):
        return state, failed_update
    commit(proposed.weights, proposed.moments, proposed.parameter_steps)
    state.step += 1
    return state, loss

function evaluate(student, preprocessed_images):
    scores = no_gradient(predict(student, preprocessed_images, eval))
    if any_nonfinite(scores): return invalid_prediction
    return first_argmax(scores, axis=class)                   # one label per image
```

This single-head hard-distillation path reconstructs Appendix B. With target class 0 and teacher class 1, the same student logits receive half the cross-entropy from each. At probabilities $(0.8,0.2)$, the logit gradient for one image is $(0.3,-0.3)$. It passes through the head and both class blocks to the patch stack through keys and values. The teacher sees the same view, remains in evaluation mode, and receives no update. The generic 2021 DeiT `DistillationLoss` requires a second output when distillation is enabled, whereas released CaiT returns a single tensor. The formula above supplies the missing single-head connection. A nonfinite teacher score must fail before argmax can turn it into a plausible class. The two-token variant was a separate ablation. The teacher and training targets are unnecessary for prediction. At evaluation the released recipe resizes the shorter side to the requested size with bicubic interpolation, center-crops that size, and normalizes RGB values in $[0,1]$ with means $(0.485,0.456,0.406)$ and standard deviations $(0.229,0.224,0.225)$. [Appendix B](https://arxiv.org/pdf/2103.17239v2#page=30) · [Historical loss](https://github.com/facebookresearch/deit/blob/cb29b5efd522a0ac83d64aa8b41fe27cead3a030/losses.py) · [Evaluation recipe and distilled checkpoints](https://github.com/facebookresearch/deit/blob/cb29b5efd522a0ac83d64aa8b41fe27cead3a030/README_cait.md)

The update above is a portable full-precision example. Validation aggregates correct predictions over all held-out images. For a restart, save the student, optimizer groups/moments/counters, schedule, augmentation and dropout random state, sampler cursor, and teacher identity; save the loss scaler or moving-average weights only if used. Retry a failed proposal from the last complete state and reuse the batch and random draws to diagnose it. Activation recomputation must replay each branch mask from its forward pass. The release advises 32-bit evaluation for M-48. Small scales, branch increments and gradients can round away in reduced precision. Inspect them before drawing conclusions about depth. [Historical README](https://github.com/facebookresearch/deit/blob/cb29b5efd522a0ac83d64aa8b41fe27cead3a030/README_cait.md)

## Which results distinguish the mechanisms?

| Comparison in the supplied paper | What it permits a reader to conclude |
| --- | --- |
| Table 1, DeiT-S at 36 blocks and 300 epochs. The default drop rate 0.05 failed before completion. A tuned baseline reached 81.9%, a scalar initialized to the same small value reached 81.6%, and LayerScale reached 82.9%. | Adjusting depth regularization can rescue the baseline. These numbers refer to the paper’s adapted scalar comparisons, which restore normalization and warmup, alongside LayerScale. Per-channel scaling performed better in this comparison, which also allowed method-specific drop rates. A factorial test at matched rates would separate their interaction. |
| Appendix A, 36 blocks. Zero vectors, uniform random vectors, and a constant small positive vector reached 82.7%, 82.6% and 82.9%. Retraining with the previously learned scales fixed reached 81.6%. At 12 blocks fixed scales reached 80.6% versus 80.5% learned. | The deep result favors learning the scales during training. It cannot identify the best initialization for every depth or establish that the branch norms cause the gain. |
| Table 2, no LayerScale. Ordinary 12-block DeiT scored 79.9% at 4.6 billion floating-point operations per image. Mean pooling scored 80.3% at the same cost. A 10+2 allocation reached 80.3% at 4.0 billion. A 12+1 and a 12+2 model both reached 80.8% at 4.7 billion, with 24 and 26 million parameters. | Class attention can save readout work or add readout capacity. At fixed encoder depth extra readout parameters matter. Two class blocks were a workable choice, with no visible advantage over one here. |
| Table 8, one cumulative sequence. After Talking-Heads and increased depth, the 36-block run failed. LayerScale reached 80.5%, then adjusted stochastic depth reached 83.0%, class attention 83.2%, and 400 epochs 83.4%. From the longer run, 256-pixel inference reached 83.8%. Fine-tuning at 384 reached 84.8%, hard distillation 85.2%, crop ratio 1.0 reached 85.4%. | The inference-only 256 row and the 384 fine-tune are different alternatives. The latter costs 48.0 billion operations at evaluation against 13.9 billion at 224. Training time, teacher work and view selection also change. These successive gains depend on the order and conditions. |
| Appendix B, S-36. Including class as a key/value scored 83.44% versus 83.31% without it. Keeping scales in the class blocks scored 83.44% versus 83.36% without them. With/without a distillation token, XXS-24 scored 78.5/78.4 and M-24 scored 84.7/84.8. | The paper retains the self-key and class-block scales for consistency. These small differences and opposing token results provide weak evidence for performance claims. |

Figure 3’s accuracy peaks move as depth and drop probability change. Figure 4 tracks the residual-to-shortcut norm across 36 layers at several epochs and shows more uniform profiles with LayerScale. Figure 5 plots accuracy against inference operations and parameter count across model families with different procedures. Figures 6–7 show attention in four heads and two successive class layers, including a church tower classified as a flagpole. These maps show where a particular readout placed weight. They provide neither a localization label nor a causal attribution of the score. [Figures 3–7 and Tables 1–10](https://arxiv.org/pdf/2103.17239v2#page=9)

## Transfer and a proposed way to deepen a trained model

**Published transfer.** Table 7 fine-tunes on image-level labels. At 224 and crop ratio 0.875, S-36 reached 92.2% on CIFAR-100 and 77.1% on iNaturalist 2018. Fine-tuning used no distillation, including when the source model had been distilled. The authors reduced the learning rate tenfold for Cars, Flowers and iNaturalist and a hundredfold for CIFAR, with 1,000 epochs on CIFAR, Flowers and Cars and 360 on iNaturalist. For a new class vocabulary, load the compatible patch encoder, class blocks, class token, positions and final norm. Fit a fresh $D$-to-category head. Keep a disjoint validation set to choose the schedule. At a new resolution, reshape the learned **patch-only** positions to their old two-dimensional grid, bicubically interpolate to the new patch grid, then flatten in row order. The class token has its own parameter. A changed grid changes the forward function. The historical driver assumes square grids and disables corner alignment during interpolation. The following implementation uses known source and destination dimensions, which also permits rectangular grids in a compatible host. When vocabulary changes it replaces the entire head, even if the category count happens to match. [§4.4.3, Table 7](https://arxiv.org/pdf/2103.17239v2#page=15) · [Historical position interpolation](https://github.com/facebookresearch/deit/blob/cb29b5efd522a0ac83d64aa8b41fe27cead3a030/main.py#L250-L284)

```text
function transfer(host, old_grid, new_grid, old_labels, new_labels, P, fit_batches, config):
    # Both label lists are ordered and unique. SAME patch shape, channels, and encoder width.
    # fit_batches must supply enough nonempty batches to complete config.total_steps.
    model = deep_copy(host)
    if old_grid != new_grid:
        pos = reshape(host.position, [old_grid.rows, old_grid.cols, D])
        pos = bicubic_resize_spatial(pos, new_grid, align_corners=false)
        model.position = new_trainable_parameter(reshape(pos, [new_grid.rows*new_grid.cols,D]))
        model.expected_image_size = [P*new_grid.rows, P*new_grid.cols]
    if new_labels != old_labels:
        model.head = new_affine(D, size(new_labels), truncated_normal_std=.02, bias=0)
    # Fresh optimizer for the new task, all model weights trainable. Use a supplied
    # fine-tuning schedule, zero decay for vectors, biases, positions and class token.
    per_parameter_decay = {p: 0 if p is a vector, bias, position table or class token
                              else config.matrix_decay for p in model.parameters}
    opt = fresh_AdamW(model.parameters, config.schedule, config.betas, config.adam_epsilon,
                      decay=per_parameter_decay)
    for images,Y in fit_batches until config.total_steps successful updates:
        opt, status = learn(model, images, Y, none, opt)
        if status == failed_update: return last_committed(model,opt), update_failed
    if opt.step != config.total_steps: return last_committed(model,opt), incomplete_training
    return model, new_labels     # new_labels[evaluate(model, validation_images)] gives names
```

**Proposal for a pretrained CaiT host.** To ask whether more patch mixing helps an existing checkpoint, insert a new patch block immediately before the trained class stage. Start both of its scale vectors at exactly zero. Keep the two nonzero internal maps in each branch functional, with independent random draws across blocks. This is a proposed function-preserving conversion for a particular host, distinct from training the paper’s positive gates from scratch. Function-preserving deepening and zero-gated residual learning have precedents. [Net2Net](https://arxiv.org/abs/1511.05641) · [ReZero, §6.1, Eq. 10](https://arxiv.org/html/2003.04887v2)

```text
# Proposed one-block conversion. Host is a trained, finite CaiT classifier, same
# image grid and vocabulary; no batch-normalized student layers. All copies independent.
# config supplies positive peak, 0 <= warmup_steps < total_steps, total_steps >= 2,
# positive matrix_decay from the host tuning recipe, AdamW betas and positive epsilon.
# Portable schedule (starts above zero): s counts already committed updates.
function rate(config,s):
    w = config.warmup_steps
    if s < w: return config.peak * (s+1)/w
    return config.peak * (1 + cos(pi*(s-w)/(config.total_steps-w))) / 2

function deepen(host, held_out_images, atol, rtol, config):
    candidate = deep_copy(host)                         # retain every trained tensor/buffer
    a = fresh_block_like(host.last_patch_block)          # same dimensions and patch_block above
    # Fresh affine weights: independent truncated normal (std parameter .02), zero biases;
    # norm gains ones and offsets zeros. The new maps must have nonzero outputs in general.
    fill(a.att_scale, 0)
    fill(a.ff_scale, 0)
    a.rate = 0
    for retained in candidate.patch_blocks_in_order: retained.rate = 0
    candidate.patch_blocks_in_order.append(a)           # old class token/blocks/head untouched
    old = predict(host, held_out_images, eval)
    new = predict(candidate, held_out_images, eval)
    if not all_finite(candidate.parameters, old, new) or not allclose(new, old, atol, rtol):
        return failure                                  # host survives
    # Gate-only first update: exclude ALL other tensors from the optimizer, including decay.
    gates = [a.att_scale, a.ff_scale]
    opt = fresh_AdamW(trainable=gates, decay=0, step=0, schedule=(s -> rate(config,s)),
                      betas=config.betas, epsilon=config.adam_epsilon)
    return candidate, opt, a

function adapt(host, probe, batches, validation, atol, rtol, gate_updates, config):
    total_updates = config.total_steps
    result = deepen(host, probe, atol, rtol, config)
    if result == failure: return host, conversion_failed
    candidate, opt, a = result
    # Require 1 <= gate_updates < total_updates and enough nonempty batches.
    for each (images,Y) until opt.step == total_updates:
        if opt.step == gate_updates and only_gates_are_registered(opt):
            # Keep gates and their moments. New state starts at zero for each new parameter.
            for param in parameters_of(a) excluding its gates:
                decay = config.matrix_decay if param is a weight matrix else 0
                opt.add(param, moments=zeros, parameter_step=0, weight_decay=decay,
                        schedule=opt.schedule, betas=config.betas, epsilon=config.adam_epsilon)
        opt, status = learn(candidate, images, Y, none, opt)
        if status == failed_update: return last_committed(candidate,opt), update_failed
    metrics = score_classifier(candidate, validation)
    if metrics == invalid: return candidate, invalid_validation
    opened = any_nonzero(a.att_scale) or any_nonzero(a.ff_scale)
    return candidate, (metrics, opened)

function score_classifier(model, labeled_batches):
    # Ordered class IDs 0..K-1; each validation image appears once, same preprocessing.
    loss_sum = 0
    correct = 0
    n = 0
    for images,ids in labeled_batches:
        logits = no_gradient(predict(model,images,eval))
        if any_nonfinite(logits): return invalid
        lp = log_softmax(logits,axis=class)
        if any_nonfinite(lp): return invalid
        for b in 0..size(ids)-1:
            loss_sum -= lp[b,ids[b]]
            correct += integer(first_argmax(logits[b,:]) == ids[b])
            n += 1
    if n == 0 or nonfinite(loss_sum): return invalid
    return (mean_loss=loss_sum/n, accuracy=correct/n)

function choose_deepening(host, probe, labeled_validation, seeded_train_stream, configs, atol, rtol):
    baseline = score_classifier(host, labeled_validation.replay())
    if baseline == invalid: return host, invalid_validation
    best = host
    best_loss = baseline.mean_loss
    for config in configs ordered by increasing peak:
        # Reset the independent new-block seed too, so each trial starts from the same weights.
        reset_new_block_seed(configs.common_seed)
        candidate, result = adapt(host, probe, seeded_train_stream.replay(),
                                  labeled_validation.replay(), atol, rtol, 1, config)
        if result is a failure status: continue
        metrics, opened = result
        if opened and metrics.mean_loss < best_loss:
            best = candidate
            best_loss = metrics.mean_loss
    return best, best_loss     # ties keep the host, then the smaller peak
```

The host weights remain fixed during this small-budget variant. Its patch features can be computed without gradient tracking up to the insertion point. Its class blocks and head still have to pass gradients back to the inserted output. Parameter registration is an idempotent phase change. A failed first expanded-group update retains the registered zero moments and the already trained gates; no proposed parameter or moment update is committed. For a mid-phase resume, restore the parameter groups before loading their moments and counters. The conversion sets all retained patch drop rates to zero on the candidate to keep its frozen feature paths deterministic. Disable retained dropping likewise on the host continuation control; dropout is already zero in this construction. Evaluation parity uses masks disabled in both models regardless of these rates. CaiT’s layer norms have no running means or variances. A hybrid host with batch normalization would need its trained running statistics copied and locked in evaluation mode while frozen. Updating them during a gate-only phase changes the predictor even if every added gate is zero. A DeiT/ViT host with an early class token is also outside this parity claim. Removing that token changes the original patch attention denominators. The proposed CaiT conversion therefore requires a host that already has separate patch and readout stages.

For a branch $y=x+\gamma\odot f_\theta(x)$ and upstream gradient $u$, the gate gradient sums $u\odot f_\theta(x)$ over images and token rows. The gradient to $\theta$ is proportional to $u\odot\gamma$. With zero gates and finite branches, both residual additions initially return their inputs, so every downstream retained operation receives its old input. The new gates can change on the first successful update. The inner weights have zero first data gradient and are excluded from decay and momentum in that phase. For example, if one channel has branch values 2 and 5 and upstream derivatives 1 and −1, its gate gradient is $2-5=-3$. Zeroing both the gate and the entire branch output would prevent this opening signal. A positive initial gate admits first-step inner gradients and sacrifices exact parity. After the gates move, freezing the old weights still allows its *predictions* to change. A zero gate times a nonfinite branch does not produce a valid identity.

For this proposal, choose a peak rate from a short, equal-budget comparison using the host’s successful fine-tuning peak and a tenfold smaller value. Start with one gate-only update, keep the host’s warmup fraction and decay over the new successful-update budget, and give each new group the current scheduled rate at the transition. Copy the host fine-tuning recipe’s matrix-decay coefficient, AdamW moment factors and optimizer epsilon into the configuration. Among candidates that open their gates, select the lowest held-out loss, using the smaller rate to break ties. A large jump in branch norms is a diagnostic for an additional lower-rate trial within the declared budget. If gates remain tiny, inspect their pre-optimizer gradients and numeric precision before increasing the rate. If pretrained performance drops as gates open, shorten the schedule or lower the gate rate. If fixed features cannot support the new target, compare unfreezing the last retained patch block under the same selection budget. Keep the unchanged host, a zero-gated insertion, and a small-positive insertion on identical samples. Measure initial parity first, then the unchanged recipe, then equal-budget retuning. The frozen host is the reference for preservation. For a separate control of continued training, unfreeze the same retained classifier head in both the original and extended model, train the extra block only in the extended model, and match the update and rate-selection budgets. Compare total compute separately. A failed short run is compatible with weak supervision, an unsuitable schedule, or insufficient useful depth.

## Cost and limits

A patch block stores up to $BhN^2$ attention entries before accounting for temporaries. Its attention/value products cost order $BN^2D$, its linear maps and feed-forward work order $BND^2$, and its two affine head projections add order $BN^2h^2$. A class block has one query, $N+1$ keys and values, and only one feed-forward row per image. Its attention matrix needs $Bh(N+1)$ entries, but computing keys and values still costs order $BND^2$. The rest of the encoder remains quadratic in patch count. LayerScale adds two vectors of length $D$ per block. The post-projection stochastic-depth mask normally leaves dense branch evaluation intact. It changes gradients and activations without providing a proportional wall-clock saving. Complete updates also carry backward activations and optimizer state; distillation adds teacher inference per training view. Report validation and serving resolution, peak memory, elapsed update time and latency separately. Table 9 already finds different throughput at essentially equal operation counts when changing head count on one V100. [§§3–4.5, Tables 3, 5 and 9](https://arxiv.org/pdf/2103.17239v2#page=7)

A whole-image label provides supervision for one class readout. An application that needs a category for **each pixel** cannot use that output directly. A concrete alternative is to retain the patch grid, apply a learned category map to each patch row, reshape the logits to the grid, upsample to the image size and fit a masked per-pixel cross-entropy using aligned label masks. This introduces a dense output and requires new supervision. Its spatial detail is limited by patch stride. For that task compare against a decoder with higher-resolution features before investing in more class blocks. A cheaper image-level comparator is mean pooling of the final patch rows followed by a trained head, as in Table 2. That removes the query-dependent weighting and the two class blocks. Refit the head and give both readouts comparable tuning. Distillation likewise needs a teacher with aligned categories, input preprocessing and useful predictions; a different output vocabulary requires an explicit target mapping.

Each alternative below trains its own head on the row-major output of `encode_patches`. The dense version uses an aligned target mask and a nonempty set of valid pixels. It is a proposed task adaptation.

```text
# patches [B,R*C,D] follow the SAME grid order as the image.
function alternative_readout(encoder, images, head, task, labels_or_none, mode):
    patches = encode_patches(encoder, images, mode)
    H,W = image_height_width(images)
    R,C = H/P,W/P
    image_shape = [H,W]
    if task == image_classification:
        logits = head(mean(patches, axis=patch_row))
        if labels_or_none exists: return mean_cross_entropy(logits, labels_or_none)
        return first_argmax(logits, axis=class)
    # Per-pixel classification, head D -> K, no class token or class-stage parameters.
    coarse = reshape(head(patches), [B,R,C,K])
    logits = bilinear_resize_spatial(coarse, image_shape, align_corners=false, edge=replicate)
    if labels_or_none exists:
        valid = indices(b,y,x) where 0 <= labels_or_none[b,y,x] < K
        # An absent annotation uses a sentinel outside 0,...,K-1.
        if size(valid) == 0: return skip_update
        return sum(-log_softmax(logits, axis=class)[b,y,x,labels_or_none[b,y,x]]
                   for (b,y,x) in valid) / size(valid)
    return first_argmax(logits, axis=class)               # [B,H,W]
```

For training, differentiate the returned scalar and update the selected head and encoder using the same optimizer and finite-step rule as `learn`. An empty mask leaves weights and optimizer state untouched. Prediction carries the batch and spatial location through the reshape and resize. If the image preprocessing changed its geometry, map each output back through that image’s recorded transform before scoring at original resolution.

The release evidence and appendix establish the classifier’s operations and tested settings. They do not resolve a unique historical single-head training command or the cause of small accuracy differences without repeated runs. The conversion and dense-output suggestion have no measured outcomes here. Source inspection
