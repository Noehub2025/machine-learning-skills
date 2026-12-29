# Method study: On-the-fly Gradient Modulation with Generalization Enhancement

## Conclusion and scope

On-the-fly Gradient Modulation with Generalization Enhancement (OGM-GE) changes the gradient sent to each modality's encoder after the joint classification loss has been differentiated. It estimates which branch currently assigns more probability to the correct labels, slows that branch, and adds Gaussian noise. It does not require auxiliary classifiers, counterfactual training runs, or labels at inference. It is a useful low-overhead candidate when two aligned, independently informative modalities learn at different rates. It does not establish that equal branch confidence is desirable, that the weaker input contains recoverable information, or that adding noise guarantees better generalization.

The distinction between the paper and its release matters. The paper describes encoder-gradient modulation with a sample-gradient covariance. The inspected release modulates only four-dimensional convolution weights and uses one scalar standard deviation across each gradient tensor's coordinates. The report reconstructs that inexpensive release noise explicitly, while retaining the paper's symmetric rule at an exact confidence tie. A switch exposes the release's asymmetric tie. These choices are not silently presented as the same algorithm.

The supplied ten-page CVPR 2022 paper is the primary version, with the authors' four-page supplement and official repository pinned to commit `43aa7332e1dbb2fc84a0c5e5c36a19f710eba085` (2025-09-22). Sources were inspected on 2026-11-15. The supplied PDF has SHA-256 `c8f3a233c29965b2d7409b939d1de89ad2ea7b800eddf327d1d300d01b366d1c`. This is a document reconstruction, not an executed implementation or reproduction. [Paper, §§3–4](https://arxiv.org/html/2203.15332v1); [official revision](https://github.com/GeWu-Lab/OGM-GE_CVPR2022/tree/43aa7332e1dbb2fc84a0c5e5c36a19f710eba085).

## Method coverage and development

| Component | Role and origin | Coverage here |
|---|---|---|
| Separate encoders, pooled features, affine fusion, cross-entropy | Inherited supervised classification machinery | Shapes, frame ownership, loss reduction, initialization, gradients and prediction |
| Branch confidence ratio and attenuation | OGM contribution | Exact scoring, ties, numerical limits, parameter ownership and caller |
| Added gradient noise | GE contribution, motivated by prior stochastic optimization research | Paper covariance versus actual scalar release noise; order relative to momentum and decay |
| Modulation interval | Release engineering choice | Inclusive epoch endpoints, continuation, checkpoint selection and recovery |
| Summation and nonlinear fusion | Published extensions | Exact summation route; nonlinear release failures and bounded exclusion |
| Existing model and new modality | Proposed practical adaptations | Explicit masks, state reuse, zero-block conversion and first updates |
| Continuous controller and bounded noise | Proposed changes, not measured contributions | Complete replacement helpers, training caller, controls and rejection conditions |

The nearest inspected predecessor, Gradient Blending, estimates held-out gain relative to overfitting through isolated training probes, then weights unimodal and joint losses. OGM uses the current labeled batch and one joint backward pass. Its control acts on encoder parameters; the joint classifier keeps the ordinary joint-loss gradient. Thus OGM is neither a cheaper evaluation of the same overfitting statistic nor ordinary loss weighting. An auxiliary loss can give a weak encoder a gradient even when the joint objective barely needs it; attenuation alone cannot do that on the current step. See the accepted [Gradient Blending study](gradient-blending-2020-multimodal-training.md) for its already inspected evidence; the OGM paper itself discusses this distinction in §2.2 and Table 2.

The authors' mechanism is plausible but conditional. For a row with joint probabilities $p_i$ and class $y_i$, the derivative of the mean cross-entropy with respect to joint logits is $(p_i-e_{y_i})/B$. A strong branch can make the correct joint probability approach one, shrinking this shared error signal. Each encoder still multiplies it by its own classifier weights and Jacobian. Slowing the strong branch may leave future error for the other branch to learn. It does not directly amplify the weak branch's current gradient, and the shared error is a real coupling between branches. Feature scale, classifier norm, label quality, and irreducible modality uncertainty are alternative explanations for a confidence difference. [Paper, Eqs. 1–11](https://arxiv.org/html/2203.15332v1).

For affine concatenation, write column-feature logits as

$$
z_i=W_a h_{a,i}+W_v h_{v,i}+b,
\qquad z_{a,i}=W_a h_{a,i}+b/2,
\qquad z_{v,i}=W_v h_{v,i}+b/2.
$$

The two proxy logits sum to the actual logits. Their separate softmax probabilities do not sum to the joint softmax. The half-bias allocation is the paper's convention, not a measurement of causal contribution. The controller uses the sums of true-label probabilities, not accuracy, loss, the average of per-row ratios, or the largest predicted probability. For $S_u=\sum_i\operatorname{softmax}(z_{u,i})_{y_i}$, the rule is

$$
\rho_v=S_v/S_a,\quad \rho_a=S_a/S_v,\qquad
k_u=\begin{cases}1-\tanh(\alpha\rho_u),&\rho_u>1,\\1,&\rho_u\leq1.\end{cases}
$$

The paper then uses $k_u g_u+h_u$ in the encoder update. If $k_u$ were fixed independently of a random batch gradient with covariance $\Sigma_u$, and independent added noise had covariance $\Sigma_u$, the resulting covariance would be $(k_u^2+1)\Sigma_u$. This exceeds, rather than exactly restores, the original covariance. In the actual controller, $k_u$ and $g_u$ depend on the same batch; generally $\mathbb{E}[k_u g_u]\ne\mathbb{E}[k_u]\mathbb{E}[g_u]$. The fixed-coefficient covariance argument therefore does not prove the adaptive procedure's distribution or generalization.

The paper's Theorem 1 summarizes a noise/generalization motivation; its later phrase “guaranteed generalization ability” is stronger than the derivation supports. Jastrzębski et al. analyze a stochastic differential equation approximation with local assumptions, including a quadratic loss and a gradient-covariance/Hessian relationship. The gradient covariance scales approximately with inverse batch size; the diffusion scale involves learning rate divided by batch size. A discrete parameter increment instead has covariance proportional to the squared learning rate. These are different quantities. [Three Factors Influencing Minima in SGD, §§2–3, assumptions 1–2](https://arxiv.org/pdf/1711.04623v3).

Wu et al. express stochastic gradient noise as a per-example gradient matrix times sampling noise. Their covariance formula depends on variation across examples, and their discussion distinguishes magnitude, covariance structure, and noise distribution. This supports testing structured noise; it does not identify the standard deviation across coordinates of one mean gradient as the same covariance. [On the Noisy Gradient Descent that Generalizes as SGD, §2, Eq. 1 and §2.1](https://proceedings.mlr.press/v119/wu20c/wu20c.pdf).

## What the diagrams establish

The author directly viewed rendered source pages, not only extracted captions. Figure 2 on printed page 8241 shows paired inputs entering separate encoders, pooled features entering a joint classifier, branch-logit softmax calculations feeding the discrepancy ratio, and coefficients/noise acting along the backward encoder paths. The depicted fully connected blocks are portions of the joint affine classifier, not independently supervised auxiliary heads. Noise follows gradient attenuation in the illustrated update. The diagram does not specify a four-dimensional parameter filter; the release supplies that restriction.

Figure 1 on page 8239 compares audio-only/visual-only training with frozen-encoder classifier probes from joint models. Audio and visual probe panels show roughly epochs 5–50; the joint panel shows roughly epochs 30–100. Those axes must not be read as one synchronized trajectory. OGM-GE improves the joint-trained probes but does not reach the separate unimodal red curves. Figure 3 on page 8245 plots the audio ratio against training iterations: modulation lowers the ratio but it stays well above one. It is evidence of changed confidence balance, not proof that a ratio of one is optimal or that the weaker modality caused the final gain.

Supplement Figure 1 contains selected per-class bars with different vertical ranges and no uncertainty intervals. The weaker branch often improves more; selected examples cannot establish a distribution-wide effect. Figure 2 contains selected training confidence traces, not held-out accuracy trajectories. The row labeled “Playing guitar” has the subcaption “Snow shovelling,” and the next row reverses them; this visible caption swap is retained as a source error. [Supplement, pp. 3–4](https://github.com/GeWu-Lab/OGM-GE_CVPR2022/blob/43aa7332e1dbb2fc84a0c5e5c36a19f710eba085/OGM_Sup.pdf).

## Evidence and possible causes

| Published comparison | Observation | What changes the decision |
|---|---|---|
| Table 1, concatenation | CREMA-D accuracy 51.7 to 61.9; VGGSound 49.1 to 50.6; mean average precision 53.5 to 63.9 and 52.5 to 53.9 | Improvements depend strongly on the dataset; retain both probability-ranking and class-accuracy measures |
| Table 2 | CREMA-D: OGM 59.0, OGM-GE 61.9, Gradient Blending 56.8; Kinetics-Sounds: 61.1, 62.3, 62.2 | Kinetics-Sounds advantage over Gradient Blending is only 0.1 point in this table |
| Table 7, GE without OGM | CREMA-D baseline 51.8 to 60.2; VGGSound 49.1 to 50.3 | Noise alone explains much of the observed combined gain in these reported settings; slowing the dominant branch is not isolated as the sole cause |
| Table 6, optimizer changes | Both SGD and Adam improve with OGM-GE; SGD is better under these reported settings | This is not a tuned optimizer ranking or proof of equivalent behavior under Adam |
| Tables 3–5 | Gains with several existing architectures; event localization 72.0 to 72.8 and 76.2 to 76.9 | Published transfer exists, but the exact controller interface in interactive fusion needs additional definition |

Table 6 reports Kinetics-Sounds SGD plus OGM-GE as 63.1, whereas Table 2 gives 62.3 for the apparently corresponding setting. Table 7's CREMA-D baseline 51.8 also differs from 51.7 elsewhere. No reconciliation or repeated-run uncertainty is provided in the inspected paper. Do not merge these into one exact reproduction target or treat the small cross-method difference as established significance.

The reported backbone is ResNet-18 for each modality, with one audio input channel. The main setup uses stochastic gradient descent (SGD), momentum 0.9, weight decay $10^{-4}$, initial learning rate $10^{-3}$, and a tenfold drop every 70 epochs. The modulation strength is selected from $[0,1]$ using validation. The release defaults to batch size 64, 100 epochs, and modulation during epochs 0 through 50 inclusive; its README suggests 0.1 for VGGSound and 0.8 for CREMA-D. These are historical starting points, not a general optimum. Paper visual sampling uses three frames per ten-second clip and one for CREMA-D. The VGGSound subset has 168,618 training/validation videos and 13,954 test videos after unavailable videos are excluded. CREMA-D split wording is ambiguous about the validation subset; the release selects best checkpoints using its `test` loader. A new evaluation should have a separate development set and an untouched test set. [Paper, §§4.1–4.4](https://arxiv.org/html/2203.15332v1); [release settings and selection](https://github.com/GeWu-Lab/OGM-GE_CVPR2022/blob/43aa7332e1dbb2fc84a0c5e5c36a19f710eba085/main.py).

A useful causal comparison holds data, initialization, architecture, effective batch size, parameter mask, optimizer, update count and checkpoint selection constant across ordinary training, OGM, GE alone and OGM-GE. Match additional tuning budgets as well as nominal learning rates. Measure joint accuracy/loss, frozen-encoder probe quality, branch score ratios, gradient norms before/after modulation, actual parameter changes, and calibration. Better confidence balance without better target predictions is not success. Training longer or changing learning rates can explain apparent relief from undertraining; GE is also ordinary regularization. Probe classifiers require their own matched training protocol and are distinct from the online split-head proxy.

A later counterexample sharpens the use boundary. MMCosine normalizes each modality's features and class weights and removes bias, addressing radial scale in the classification geometry. In its pretrained SSW60 bird protocol, vanilla concatenation scores 73.32, OGM-GE 72.50, and MMCosine 75.95; OGM-GE with MMCosine reaches 74.30. These are later, different conditions, not a rerun of the 2022 paper. They show why suppressing a confident branch alone may be wrong for fine-grained discrimination. [MMCosine, §§2.2–3.3, Table 3](https://arxiv.org/html/2303.05338v2).

## Implement the method

### Source contract and deliberate reconstruction choices

The following is original framework-neutral pseudocode. It teaches additive concatenation and summation, single-label classification, complete aligned observations, and an explicit parameter registry. It does not pretend the paper's full covariance is cheaply available. `mode` is `Normal`, `OGM`, `GE`, or `OGM_GE`; `GE` alone is an ablation added here. `tie_policy` is `paper` by default or `release`. The default parameter mask reproduces the inspected convolution-weight scope through semantic ownership rather than names. Selecting all encoder tensors is a separate adaptation.

At the pinned revision, `main.train_epoch` differentiates only the joint loss. Its two proxy losses are logged but never differentiated. It then edits gradients before `optimizer.step`. The mask checks the second component of a parameter name for `audio`/`visual` and requires gradient rank four, relying on the `DataParallel` wrapper. Batch-normalization scales/biases and the fusion classifier escape modulation. GE adds noise to both eligible branches even when a branch has coefficient one. The raw, unscaled gradient tensor supplies the noise standard deviation before its assignment is replaced. [main.py, `train_epoch`](https://github.com/GeWu-Lab/OGM-GE_CVPR2022/blob/43aa7332e1dbb2fc84a0c5e5c36a19f710eba085/main.py).

| Release discrepancy | Consequence and choice here |
|---|---|
| `ratio_v > 1` / `else` attenuates audio at an exact tie | The paper makes both coefficients one; both policies are explicit below |
| Summation training proxies use full branch biases; validation halves each | Use the actual separate biases for all summation proxies; joint predictions are unaffected by this proxy correction |
| Concat training halves classifier width, validation assumes 512 per branch | Slice at the declared audio width, allowing unequal feature dimensions |
| FiLM/gated output classifier has width 512, while the generic branch proxy slices it into 256-wide blocks and multiplies 512-wide features | These inspected branches have a static shape mismatch. Their nonlinear joint logits also lack the assumed additive decomposition. They require a justified alternative score definition; the report does not supply a fake additive one |
| `--optimizer` is accepted but `main` always instantiates SGD | The paper's Adam result cannot be reproduced merely by this argument |
| Inference assigns `load_state_dict`'s return value to `model` | Keep the model object; load parameters into it, then call inference |
| Saved checkpoints omit random-generator/data-position state | The portable driver saves these and supports epoch-boundary recovery |

The public data loaders and newer preprocessing also differ from the main paper. The inspected CREMA-D loader uses a short-time Fourier transform hop of 353, while the paper calls 353 an overlap; it chooses indices but subsequently opens the first directory entries instead. The latest linked Kinetics-Sounds script makes 128-bin filterbanks, whereas the paper describes 257-bin spectrograms. Thus input generation must be versioned separately. Below, preprocessing supplies aligned tensors and identifiers; exact historical media decoding and missing-file membership remain outside the reconstruction. [CramedDataset](https://github.com/GeWu-Lab/OGM-GE_CVPR2022/blob/43aa7332e1dbb2fc84a0c5e5c36a19f710eba085/dataset/CramedDataset.py); [current preprocessing script at the pinned revision](https://github.com/GeWu-Lab/OGM-GE_CVPR2022/blob/43aa7332e1dbb2fc84a0c5e5c36a19f710eba085/data/KineticSound/process_audio.py).

### Inputs, state, forward pass and scores

A training pack has audio $A$ of shape $B\times1\times F\times L$, video $V$ of shape $B\times3\times T\times H\times W$, integer labels $y$ of length $B$, and aligned object identifiers. Every row has both modalities and at least one real frame. The core has no padding mask; padded frames must not be silently averaged. Each pack has a common $T$; different packs may use different counts. Encoders output audio maps and per-frame visual maps, pooled to features of widths $d_a,d_v$. There are $C\geq2$ classes. The parameter registry, stored in `S.registry` and exposed as `registry` within an invocation, maps each tensor to `audio`, `visual`, or `fusion`, its shape, whether it is a convolution kernel, and its optimizer group. Shared parameters are rejected by this two-owner reconstruction.

`cfg` is constructed locally, then frozen before fitting and treated as an immutable lexical argument to all helpers within one driver invocation. Controller/editor choices are serialized recipe tags consumed by every update, including resumed fitting. A view request is an iterable of packs plus `requested_object_order`, the exact ordered set of objects to return. `S` contains parameters, normalization buffers, momentum tensors, random-generator states and completed epoch count. `cfg` contains architecture/preprocessing identities, class order, fusion type, masks, mode, tie policy, epoch interval, strength, optimizer groups and schedule, trainable sets by epoch, and development/inference view definitions. It also stores `controller_kind` (`original` or `continuous`), `editor_kind` (`release` or `capped`), and any corresponding deadband/noise-cap values. Defaults are `original` and `release`. All are fixed before fitting and are part of checkpoint identity. `logsoftmax`, `logsumexp`, differentiation, pooling, random draws, serialization and finite-value checks are standard primitives. They do not hide a method-specific controller. Floating score arithmetic uses at least binary64; gradients and model values use the chosen training precision. `stop_gradient` prevents score decisions from creating extra differentiated losses.

```text
FORWARD(S, A, V, training, trainable):
    require aligned nonempty rows, finite inputs, and T >= 1
    # A frozen encoder uses evaluation buffers and returns detached features.
    audio_active = any(owner(p)==audio for p in trainable)
    visual_active = any(owner(p)==visual for p in trainable)
    a_map = audio_encoder(A, S, training AND audio_active)
    frame_rows = [(i,t) for i in 0..B-1 for t in 0..T-1]
    packed = stack(V[i,:,t,:,:] for (i,t) in frame_rows)
    v_map = visual_encoder(packed, S, training AND visual_active)
    a = spatial_mean(a_map)                         # B x d_a
    v = zeros(B,d_v)
    for j,(i,t) in enumerate(frame_rows):
        v[i] += spatial_mean(v_map[j]) / T
    if not audio_active: a = stop_gradient(a)
    if not visual_active: v = stop_gradient(v)
    if cfg.fusion == concat:
        z_a = a @ S.W_a.T + S.b/2
        z_v = v @ S.W_v.T + S.b/2
    else:                                         # sum, independent biases
        z_a = a @ S.W_a.T + S.b_a
        z_v = v @ S.W_v.T + S.b_v
    z = z_a + z_v
    require finite z, z_a, z_v
    return z, z_a, z_v

BATCH_VALUES(S, pack, trainable):
    z,z_a,z_v = FORWARD(S,pack.A,pack.V,true,trainable)
    require len(pack.y) == number_of_rows(z)
    require every label is an integer in 0..C-1
    rows = 0..number_of_rows(z)-1
    row_loss = -logsoftmax(z, class_axis)[rows,pack.y]
    log_s_a = logsumexp(stop_gradient(logsoftmax(z_a)[rows,pack.y]))
    log_s_v = logsumexp(stop_gradient(logsoftmax(z_v)[rows,pack.y]))
    require finite row_loss, log_s_a, log_s_v
    return sum(row_loss), log_s_a, log_s_v, len(rows)

COEFFICIENTS(log_s_a, log_s_v, alpha, tie_policy, mode):
    require finite inputs, alpha >= 0, tie_policy in {paper,release}
    k_a,k_v = 1,1
    if mode in {Normal,GE} OR alpha == 0: return k_a,k_v
    delta = log_s_v - log_s_a
    if delta > 0: owner,log_ratio = visual,delta
    else if delta < 0: owner,log_ratio = audio,-delta
    else if tie_policy == release: owner,log_ratio = audio,0
    else: return k_a,k_v
    # Evaluate alpha*rho as one log-domain product, including tiny positive alpha.
    log_argument = log(alpha) + log_ratio
    if log_argument >= log(20): k = 0
    else: k = max(0, 1 - tanh(exp(log_argument)))
    if owner == audio: k_a = k
    else: k_v = k
    return k_a,k_v
```

The release's encoders are ResNet-18 maps: the video encoder flattens object/frame axes, then `AVClassifier.forward` restores them before pooling across space and frames. The mapping in `frame_rows` prevents frames from different objects being merged. The split widths above come from the model specification, not a fixed 512. ResNet, convolution and normalization internals are inherited primitives. [backbone.py, `ResNet.forward`](https://github.com/GeWu-Lab/OGM-GE_CVPR2022/blob/43aa7332e1dbb2fc84a0c5e5c36a19f710eba085/models/backbone.py); [basic_model.py, `AVClassifier.forward`](https://github.com/GeWu-Lab/OGM-GE_CVPR2022/blob/43aa7332e1dbb2fc84a0c5e5c36a19f710eba085/models/basic_model.py).

A distinguishing score example has two rows with audio correct-class probabilities $(0.9,0.1)$ and visual probabilities $(0.6,0.6)$. The ratio is $1.2$, so visual is attenuated; averaging row ratios would give approximately $3.33$, a much stronger intervention. With $\alpha=0.1$, the intended visual coefficient is about $0.8806$. With both sums equal, the paper returns $(1,1)$, while the release returns audio coefficient about $0.9003$. Setting $\alpha=0$ removes attenuation but still leaves GE active in `OGM_GE`; it is not the ordinary-training ablation.

### Raw gradients, noise and optimizer updates

An effective update can contain several packs. Their loss sums are divided by the total number of rows, not averaged equally across differently sized packs. Score sums are combined in log space across those same rows. This defines accumulation semantics; it is not generally identical to one large training-mode batch when normalization or augmentation couples rows. Apply modulation and sample noise once per complete effective update.

The release noise standard deviation for a tensor with $n>1$ coordinates is the sample standard deviation $s=\sqrt{\sum_j(g_j-\bar g)^2/(n-1)}$. It yields independent coordinate noise with covariance $(s+10^{-8})^2I$, not an estimate of $\Sigma_u$. The singleton case below deliberately uses zero standard deviation before the floor; the release's default corrected standard deviation is undefined for a singleton. Eligibility and `None` gradients are checked before reduction. [PyTorch standard-deviation definition and prior `unbiased` default](https://docs.pytorch.org/docs/stable/generated/torch.std.html).

```text
EDIT_GRADIENTS(raw, registry, eligible, k_a, k_v, mode, rng):
    edited = copy(raw)
    for parameter p in stable_registry_order:
        if p not in eligible: continue
        if raw[p] is NONE: continue
        g = raw[p]                              # before scaling and weight decay
        require all_finite(g)
        k = k_a if owner(p) == audio else k_v
        if mode in {Normal,GE}: k = 1
        h = zeros_like(g)
        if mode in {GE,OGM_GE}:
            n = number_of_elements(g)
            s = 0 if n == 1 else sqrt(sum((g-mean(g))^2)/(n-1))
            require finite s
            h = (s + 1e-8) * independent_standard_normals(shape(g),rng)
        edited[p] = k*g + h
    require all present edited tensors finite
    return edited, rng

UPDATE(S, packs, epoch, cfg):
    require nonempty packs; validate all labels/alignment before any forward
    Q = deep_copy(S)                            # includes buffers and RNG states
    trainable = cfg.trainable(epoch)
    eligible = cfg.mask INTERSECT trainable
    require every eligible tensor has exactly one audio/visual owner
    B_total = sum(number_of_rows(pack) for pack in packs)
    raw = {p:NONE for p in trainable}; logs_a=[]; logs_v=[]; total_loss=0
    for pack in packs:
        loss_sum,la,lv,n = BATCH_VALUES(Q,pack,trainable)
        g = differentiate(loss_sum/B_total, Q.parameters[trainable])
        for p in trainable:
            if g[p] is not NONE:
                raw[p] = g[p] if raw[p] is NONE else raw[p]+g[p]
        logs_a.append(la); logs_v.append(lv); total_loss += loss_sum/B_total
    require finite raw and Q.buffers
    active = cfg.start_epoch <= epoch <= cfg.end_epoch
    mode = cfg.mode if active else Normal
    la,lv = logsumexp(logs_a),logsumexp(logs_v)
    if cfg.controller_kind == original:
        k_a,k_v = COEFFICIENTS(la,lv,cfg.alpha,cfg.tie_policy,mode)
    else if cfg.controller_kind == continuous:
        k_a,k_v = CONTINUOUS_COEFFICIENTS(la,lv,cfg.alpha,cfg.deadband,mode)
    else: fail unknown_controller
    if cfg.editor_kind == release:
        edited,Q.noise_rng = EDIT_GRADIENTS(raw,registry,eligible,
                                           k_a,k_v,mode,Q.noise_rng)
    else if cfg.editor_kind == capped:
        edited,Q.noise_rng = CAPPED_EDIT(raw,registry,eligible,k_a,k_v,
                                        mode,Q.noise_rng,cfg.noise_cap)
    else: fail unknown_editor
    for p in trainable:
        if raw[p] is NONE: continue             # no decay or momentum for unused p
        group = registry[p].group
        eta = cfg.rate(group,epoch)
        d = edited[p] + cfg.decay(group,epoch)*Q.parameters[p]
        Q.momentum[p] = cfg.momentum*Q.momentum[p] + d
        Q.parameters[p] -= eta*Q.momentum[p]
    require finite parameters, buffers, momentum and RNG state in Q
    Q.successful_updates += 1
    return OK(Q, {loss:total_loss, coefficients:(k_a,k_v)})
    # Any failed precondition/nonfinite value returns FAILED(S,reason).
    # No state from Q, including buffer changes or consumed noise RNG, is committed.
```

Raw gradient accumulation adds available derivatives coordinatewise; a tensor stays `NONE` only if every pack leaves it disconnected. Frozen parameters are absent from `trainable`, so neither gradients, decay nor momentum move them. Their encoders also use evaluation-mode buffers. Eligible tensors with a present zero gradient still receive the release noise floor. In ordinary mode the helper neither modifies gradients nor consumes noise draws. All helpers raise a failure on a failed `require`; each public fitting/continuation driver catches it and returns `FAILED(last_saved_bundle, reason)` without committing a candidate. `UPDATE` catches its own failures and returns the input state as shown. Initial construction failures return `FAILED(NONE, reason)`. Inference failures return no prediction. The optimizer uses ordinary momentum, zero dampening and no Nesterov term, as in the inspected release. Initial momentum is zero, which gives the same first step for these settings. Weight decay enters after gradient editing, and momentum mixes current and earlier edited gradients. A zero current coefficient therefore does not freeze a parameter. [SGD update definition](https://docs.pytorch.org/docs/2.15/generated/torch.optim.SGD.html).

For a raw two-coordinate tensor $(1,3)$, $s=\sqrt2$. With $k=0.5$ and a chosen standard-normal trace $(1,-1)$, the edited tensor is approximately $(1.9142,0.0858)$. Scaling first would halve the noise magnitude and produce another method. If previous momentum is $(2,0)$, momentum 0.9 adds $(1.8,0)$ before the parameter update; the coefficient does not scale that existing momentum. This trace is analytical, not an execution of training.

For distributed use, the required mathematical input is one global raw mean gradient and global score sums. Sum local loss gradients with sample-count weighting; reduce each log-score by a distributed log-sum-exp; then apply a common coefficient. Sample a single noise realization for the shared parameter tensor and distribute that same realization to all replicas before the optimizer step. Independent post-reduction noise would make replicas diverge; averaging independent pre-reduction noise would reduce its variance. This report does not implement a distributed transport or synchronization engine. A port needs its explicit gradient-reduction timing, normalization-buffer policy and random stream ownership before those semantics can be guaranteed.

Likewise, the pseudocode uses unscaled full-precision gradients. In a mixed-precision port, accumulate a complete effective batch, unscale once, reject nonfinite gradients, then compute noise and modulation before the optimizer consumes them. A skipped update must not advance optimizer/schedule counters or commit changed buffers/RNG under the transactional policy above. The framework's default skipped-step behavior alone does not implement that rollback. [Automatic Mixed Precision examples, gradient accumulation and unscaling](https://docs.pytorch.org/docs/2.15/notes/amp_examples.html).

### Initialization, fitting, selection, prediction and recovery

Fresh release-style convolution weights use Kaiming normal initialization with fan-out/ReLU; linear weights use Xavier normal initialization; linear biases and normalization offsets are zero; normalization scales are one. The outer `weight_init` overrides the backbone constructor's earlier normalization-scale initialization. No pretrained checkpoint is loaded in the inspected driver. Independent random draws break symmetry between encoders. [utils.py, `weight_init`, and main.py, `main`](https://github.com/GeWu-Lab/OGM-GE_CVPR2022/blob/43aa7332e1dbb2fc84a0c5e5c36a19f710eba085/utils/utils.py).

The driver below saves epoch-boundary bundles. It does not claim exact mid-epoch recovery. A bundle includes both the latest optimizer state and the independently retained best development state, plus the complete configuration identity, class order and dataset/view identities. The finite checks include candidate loaded values before any fitting or prediction. Development predictions use fixed views without augmentation. The default schedule is $\eta_g(e)=\eta_{g,0}\gamma^{\lfloor e/D\rfloor}$; $D=70$ and $\gamma=0.1$ reproduce the release schedule for zero-based epochs. The chosen checkpoint minimizes development error; ties retain the earlier state. The final test set is used only after selection.

```text
INITIALIZE(spec,cfg,seed):
    S = construct_model_with_explicit_registry(spec)
    init_rng,S.data_rng,S.noise_rng = independent_streams(seed,3)
    initialize convolution/linear tensors with the defined rules and init_rng
    initialize normalization scales/offsets with the defined constants
    S.buffers = default_running_means_variances_and_counts(spec)
    S.momentum = zeros_like_all_parameters
    S.completed_epochs=0; S.successful_updates=0
    require finite S and registry shapes/owners match cfg
    return S

PREDICT(S, view_packs, cfg):
    # Every row carries (object_id,view_id); no labels are accepted or required.
    score_sum={}; count={}; seen=set()
    for pack in view_packs:
        keys = list(zip(pack.object_id,pack.view_id))
        require len(keys)==number_of_rows(pack.A) and len(set(keys))==len(keys)
        require set(keys) has empty intersection with seen
        z,_,_ = FORWARD(S,pack.A,pack.V,false,empty_set)
        probability = softmax(z,class_axis)
        for i in 0..number_of_rows(z)-1:
            id = pack.object_id[i]
            if id not in count: score_sum[id]=zeros(C); count[id]=0
            score_sum[id] += probability[i]; count[id] += 1
            seen.add((id,pack.view_id[i]))
    require unique view_packs.requested_object_order
    require set(count)==set(view_packs.requested_object_order)
    result={}
    for id in view_packs.requested_object_order:
        p = score_sum[id]/count[id]
        result[id] = {probability:p, class:lowest_index_argmax(p)}
    return result

DEV_ERROR(S,dev,cfg):
    prediction = PREDICT(S,dev.fixed_view_packs,cfg)
    require nonempty unique dev objects and one valid label per object
    require set(prediction)==set(dev.ids)==set(dev.fixed_view_packs.requested_object_order)
    return sum(prediction[id].class != dev.label[id] for id in dev.ids)/len(dev.ids)

FIT(bundle,train,dev,total_epochs,cfg):
    require total_epochs >= bundle.latest.completed_epochs
    for epoch in bundle.latest.completed_epochs .. total_epochs-1:
        Q = deep_copy(bundle.latest)
        # Standard shuffled sampling/augmentation consumes Q.data_rng only.
        effective_batches,Q.data_rng = make_epoch_batches(train,cfg,Q.data_rng)
        require nonempty effective_batches and no unintended dropped training rows
        for packs in effective_batches:
            outcome = UPDATE(Q,packs,epoch,cfg)
            if outcome is FAILED: return FAILED(bundle,outcome.reason)
            Q = outcome.state
        error = DEV_ERROR(Q,dev,cfg)
        require finite error and finite Q
        Q.completed_epochs = epoch+1
        candidate = deep_copy(bundle)
        candidate.latest = Q
        if error < bundle.best_error:
            candidate.best = deep_copy(Q); candidate.best_error=error
        validate_bundle(candidate,cfg)           # standard schema/finite/identity check
        atomic_save(candidate,cfg.checkpoint_path)
        bundle = candidate
    return OK(bundle)

TRAIN_AND_PREDICT(spec,cfg,train,dev,inference_views,total_epochs,seed,resume):
    if resume:
        bundle = deserialize(cfg.checkpoint_path)
        validate_bundle(bundle,cfg)              # latest AND best, including momentum/RNG
    else:
        S = INITIALIZE(spec,cfg,seed)
        error = DEV_ERROR(S,dev,cfg)              # reject invalid state before fitting
        bundle = {latest:S, best:deep_copy(S), best_error:error, identities:cfg.identities,config:deep_copy(cfg)}
        validate_bundle(bundle,cfg); atomic_save(bundle,cfg.checkpoint_path)
    outcome = FIT(bundle,train,dev,total_epochs,cfg)
    if outcome is FAILED: return outcome         # never send a failure tuple to PREDICT
    selected = outcome.bundle.best
    return {bundle:outcome.bundle, prediction:PREDICT(selected,inference_views,cfg)}
```

Dictionary sums/counts in `PREDICT` start at zero on first use; `seen` rejects a repeated view key before forward evaluation. Empty requested output is allowed and returns an empty mapping; a requested object with no views is an error. Different objects may have different view counts; each gets its own denominator. The probabilities are averaged after per-view softmax, not after averaging logits. The release has one prediction per loaded sample; multiple-view averaging is an explicit portable extension. Selection includes the initialized model, so a fully harmful fit can return that model rather than an uninitialized best checkpoint. `validate_bundle` verifies expected tensor names/shapes, finite parameters/buffers/momentum, legal counters, valid serialized generators, matching immutable identities/configuration and a best state no later than latest; it is a schema primitive, not a hidden learning procedure.

An inference trace with object A having two views $(0.8,0.2)$ and $(0.4,0.6)$ returns $(0.6,0.4)$ and class 0. Object B's single view $(0.1,0.9)$ remains unchanged. Reordering packs changes neither result; duplicating A's first view is rejected by its view identifier. Labels enter only `DEV_ERROR`, never the controller during prediction. If update two fails after update one, `FIT` returns the last saved epoch bundle; the unfinished epoch's parameter, buffer and generator changes are discarded. Resume validates that bundle and regenerates the same epoch order from its saved generator state, subject to deterministic primitives and the same environment.

### Cost and operational checks

For concatenation, the two classifier blocks already exist. Scoring adds two class softmax calculations and reductions, approximately $O(BC)$ work, plus $O(P_m)$ tensor statistics/noise for $P_m$ eligible coordinates. An effective update containing $q$ packs makes $q$ ordinary joint forward/backward calls and one optimizer update; with a single pack, $q=1$. No probing trajectory or full covariance matrix is stored. An implementation need not separately materialize the joint classifier multiplication after computing its two blocks. The release `.std().item()` per tensor can incur device synchronization. The transactional teaching implementation copies model, buffers and momentum; a practical port may use checkpoint/replay or another verified rollback mechanism, but cannot claim its lower memory cost while retaining the copy-based semantics unchanged.

Persistent training state includes model/normalization buffers, one momentum tensor per parameter, configuration, generators, and latest/best checkpoint states. Inference retains only the selected model and view/preprocessing/class definitions. The per-parameter GE energy can grow with tensor width: expected squared noise norm is $n(s+10^{-8})^2$. Scalar spread can be large even for a deterministic gradient, or tiny despite variable gradients across examples. This is a concrete mechanism limit, not merely an unrun experiment.

## Use and adapt the method

### Existing additive models, unequal widths and parameter masks

The continuation input is an already durable, validated epoch-boundary bundle; a failure to save the new boundary returns that prior bundle. For a pretrained additive audio/video classifier with the same task labels, keep its parameters, normalization state, optimizer momentum and scheduler position. Build the explicit owner registry once, choose the mask, and start modulation at a specified future epoch. This preserves the current evaluation prediction exactly; it changes subsequent updates. Unequal encoder widths require only correct slices in the affine classifier. A transformer port must not reuse the rank-four filter: it would select no ordinary attention/linear weights. Use an explicit list of encoder parameter names grouped by ownership, and compare all-encoder versus selected projection weights while keeping fusion/normalization exclusions declared.

Frozen encoder features remain detached and their buffers stay in evaluation mode. `UPDATE` intersects the modulation mask with trainable parameters, so a frozen tensor receives neither noise nor decay. A model with shared early parameters cannot simply attach two owner labels to them: it would apply conflicting coefficients to one derivative. A valid port must choose a shared-gradient rule and demonstrate its effect; this report excludes that case rather than double-modulating the tensor.

```text
CONTINUE_ADDITIVE(existing_bundle,cfg_new,train,dev,views,total_epochs):
    require same model architecture, class order, input/view meanings
    require disjoint audio/visual ownership; cfg_new.mask uses existing tensor identities
    validate_bundle(existing_bundle,existing_bundle.config)
    B = deep_copy(existing_bundle)
    B.identities = cfg_new.identities; B.config = deep_copy(cfg_new)
    # A new recipe is a new selection experiment; do not compare stale dev errors.
    B.best = deep_copy(B.latest)
    B.best_error = DEV_ERROR(B.latest,dev,cfg_new)
    validate_bundle(B,cfg_new)
    try:
        atomic_save(B,cfg_new.checkpoint_path)   # persist even with zero further epochs
    catch save_failure:
        return FAILED(existing_bundle,save_failure)  # prior durable recipe remains valid
    result = FIT(B,train,dev,total_epochs,cfg_new)
    if result is FAILED: return result
    return {bundle:result.bundle,
            prediction:PREDICT(result.bundle.best,views,cfg_new)}
```

Changing the mask is not equivalent to multiplying the global loss. For two encoder weights and one fusion weight with raw gradients $(2,3,5)$, audio coefficient $0.2$ and visual coefficient one produce $(0.4,3,5)$ before GE/decay; multiplying the loss by $0.2$ would also change the other two gradients. The continuation caller persists its new starting bundle before fitting, including when no additional epochs are requested. Use a new checkpoint path for a new recipe to retain the previous experiment. It retains momentum, so its first actual update must also be checked against the retained velocities. Rate groups connect directly to `cfg.rate` in every `UPDATE`; an encoder group can use a smaller peak than a new head without changing the score formula.

### Add a new modality to an existing visual classifier

This is a proposed architecture conversion, not a published OGM experiment. Start with an affine visual classifier and create the additive two-branch model. Copy the visual encoder, its normalization buffers and classifier weights; set the appended audio classifier block to zero; copy the original bias. Evaluation logits immediately equal the original visual logits for every audio input. The new audio encoder is initialized independently. Do not initialize both the audio features and classifier weights to zero: that would remove both sides of the first useful classifier gradient.

The adapter resets the completed-epoch counter for a new adaptation schedule while retaining copied visual momentum; the old optimization trajectory is not preserved. During a short declared warmup, freeze the visual path and its classifier/bias, disable modulation/noise, and train the new audio encoder and classifier block with zero decay on the new encoder. The first audio-encoder task gradient is zero because its classifier block is zero; the classifier block can receive a gradient from nonzero audio features. On the next update the encoder can receive a task gradient. Audio normalization buffers may change during warmup. There is no promise of immediate performance preservation after an update. Without the noise-disabled warmup, release GE would still perturb zero-gradient encoder tensors through its floor.

```text
ADD_AUDIO(visual_state,audio_spec,base_cfg,train,dev,views,warmup_epochs,total_epochs,seed):
    cfg = mutable_copy(base_cfg)                  # caller recipe remains unchanged
    require cfg.fusion == concat; 1 <= warmup_epochs < total_epochs
    require visual_state has affine W_v,b with the intended class order
    validate finite visual parameters, buffers and momentum before use
    spec = combined_spec(visual_state,audio_spec)
    for p in spec.registry with owner(p)==audio:
        spec.registry[p].group = new_audio
    spec.registry[W_a].group = new_audio_head
    cfg.rate(new_audio,e) = base_cfg.new_audio_rate(e)
    cfg.rate(new_audio_head,e) = base_cfg.new_head_rate(e)
    cfg.decay(new_audio,e) = 0 if e < warmup_epochs else base_cfg.new_audio_decay
    cfg.decay(new_audio_head,e) = base_cfg.new_head_decay
    cfg.trainable(e) = {audio encoder,W_a} if e < warmup_epochs else all_parameters
    cfg.start_epoch = warmup_epochs
    require cfg.end_epoch >= cfg.start_epoch
    # Retained groups keep their declared rates/decays; all schedules are now fixed.
    cfg.identities = identities_of_spec_recipe_and_data(spec,cfg)
    cfg = freeze_configuration(cfg)
    S = INITIALIZE(spec,cfg,seed)
    copy visual encoder parameters/buffers/momentum into S
    S.W_v = copy(visual_state.W_v); S.b = copy(visual_state.b)
    S.momentum[W_v] = copy(visual_state.momentum[W_v])
    S.momentum[b] = copy(visual_state.momentum[b])
    S.W_a = zeros(C,d_a); S.momentum[W_a] = zeros(C,d_a)
    S.completed_epochs=0; S.successful_updates=0  # new adaptation schedule, not old clock
    initial_error = DEV_ERROR(S,dev,cfg)
    B = {latest:S,best:deep_copy(S),best_error:initial_error,identities:cfg.identities,config:deep_copy(cfg)}
    validate_bundle(B,cfg); atomic_save(B,cfg.checkpoint_path)
    outcome = FIT(B,train,dev,total_epochs,cfg)
    if outcome is FAILED: return outcome
    return {bundle:outcome.bundle,
            prediction:PREDICT(outcome.bundle.best,views,cfg)}
```

The adapter requires finite nonnegative `new_audio_rate(e)` and `new_head_rate(e)` schedules and nonnegative `new_audio_decay`/`new_head_decay` inputs. It gives the new encoder and its classifier block separate optimizer groups, so the zero-decay warmup cannot accidentally change the head or retained visual groups. Configuration identity includes these actual group assignments and schedules; resume must use this derived configuration from the saved bundle. Here `{audio encoder,W_a}` expands to the encoder's declared parameter identities and the classifier block; it is not a module-name guess. Encoder training/evaluation flags in `FORWARD` are derived from whether its encoder parameters are trainable. The copied visual momentum remains stored while frozen and resumes at the transition; choosing to clear it would be another experiment. For one audio feature $h_a=2$, a binary joint residual $(-0.25,0.25)$ gives audio classifier gradient $(-0.5,0.5)$, while the zero block gives zero audio-encoder task gradient. After a nonzero classifier update, the next derivative can reach the audio encoder. This establishes trainability, not useful audio information.

A one-epoch warmup is only a cheap proposed diagnostic for this adapter, which initializes the audio encoder freshly and does not load pretrained audio weights. Large new encoders may need substantially longer before a useful joint-training comparison. Use matched development loss and frozen-encoder probes to decide whether warmup is merely fitting a classifier or learning new information. For a pretrained visual path, compare its inherited rate with a rate one order lower, and compare the new classifier at the base rate and a higher rate under a fixed tuning budget. Keep warmup, peak rate, total duration, decay and modulation interval explicit; restarting a schedule while retaining momentum changes the first step. Reject the conversion if the new modality cannot improve held-out performance within the allowed budget; unsuccessful retuning alone does not prove that modality information is absent.

### Contrasting valid and invalid mappings

Aligned speech/video emotion classification is close to the published setting. Paired image/text product classification can use the same additive equations if both branches predict the same class vocabulary; the encoder mask, token pooling and pretraining scales are new dependencies. Temporal event localization has published support, but one must define which segment rows share a label, how background is represented, and where the score is estimated. The supplement restricts PSP modulation to parameters before positive sample propagation; a generic global encoder mask would not reproduce it. The supplement also reports self-supervised positive/negative-pair balancing, but does not fully specify the gradient ownership and score interface. Those directions remain partial; this report does not claim a deployable reconstruction of them.

A pure relation target such as whether two individually uninformative bits agree is an invalid mapping for the independently useful-branch interpretation. Additive branch logits may not even represent the relation, and equal confidence does not reveal the missing interaction. Missing audio at inference is another different problem: OGM-GE trains an ordinary multimodal predictor and supplies no missing-input rule. Noise addition cannot create absent information. Nonlinear fusion is not inherently incompatible with gradient control, but it needs a defensible branch-quality measure beyond slicing an output weight matrix.

## Specific limits and candidate improvements

### Remove the near-tie discontinuity without changing inference

The paper's coefficient jumps from one at $\rho=1$ to approximately $1-\tanh(\alpha)$ immediately above one. With $\alpha=0.8$, an arbitrarily small advantage can reduce one branch to about 0.336. Batch composition can repeatedly switch the suppressed branch. A proposed continuous alternative uses $1-\tanh(\alpha\max(\rho-1,0))$, with an optional multiplicative deadband. This changes the controller, not the classifier or target. It requires no new learned state. The exact rule below treats ratios within $1+\delta$ as ties. Its defaults are a proposal; no novelty or measured improvement is claimed.

```text
CONTINUOUS_COEFFICIENTS(log_s_a,log_s_v,alpha,deadband,mode):
    require finite inputs; alpha >= 0; deadband >= 0
    if mode in {Normal,GE} OR alpha == 0: return 1,1
    gap = log_s_v-log_s_a
    if abs(gap) <= log1p(deadband): return 1,1
    owner = visual if gap > 0 else audio
    # r = exp(abs(gap))/(1+deadband); attenuation is tanh(alpha*(r-1)).
    adjusted = abs(gap)-log1p(deadband)
    if adjusted <= 0: return 1,1                # floating boundary rounding
    if adjusted <= log(2): log_excess = log(expm1(adjusted))
    else: log_excess = adjusted + log1p(-exp(-adjusted))
    log_argument = log(alpha)+log_excess
    if log_argument >= log(20): k=0
    else: k=max(0,1-tanh(exp(log_argument)))
    return (1,k) if owner == visual else (k,1)

FIT_CONTINUOUS(existing_bundle,cfg,train,dev,views,total_epochs):
    require cfg.deadband >= 0
    derived = mutable_copy(cfg)
    derived.controller_kind = continuous
    derived.identities = identities_of_model_registry_recipe_and_data(existing_bundle.latest,derived)
    derived = freeze_configuration(derived)
    return CONTINUE_ADDITIVE(existing_bundle,derived,train,dev,views,total_epochs)
```

At a ratio of $1.001$ with zero deadband and strength 0.8, the proposed coefficient is approximately 0.9992; the paper coefficient is about 0.3355. The serialized controller tag makes this a changed encoder update, not only a displayed diagnostic. To resume either proposal, pass the saved derived configuration to `TRAIN_AND_PREDICT` with `resume=true`; its ordinary `FIT` path preserves best-state selection and `UPDATE` dispatch restores the chosen controller/editor. Recalling a proposal wrapper starts a new recipe comparison and resets selection, so it is not the resume operation. Compare against the paper tie rule, the release tie rule and ordinary training with equal budgets; a small ratio variance is insufficient for acceptance. Too much deadband can leave a real imbalance untouched. With a large ratio, both controllers can still almost stop a useful dominant branch. Starting with deadband zero isolates continuity before adding another hyperparameter.

### Bound coordinate noise and test whether its scale is useful

The release's noise floor gives nonzero perturbations even when an eligible tensor's gradient is exactly zero. Its scalar spread also has no bound relative to the tensor's task-gradient norm. A practical proposal caps the sampled noise norm at a fraction $c$ of the raw tensor norm. This changes its distribution and deliberately gives zero noise when the raw gradient is zero; it does not restore the paper covariance. The cap can protect newly added or saturated branches, but may suppress useful regularization. Full sample-gradient covariance or a low-rank approximation is a distinct, more expensive alternative: per-example derivatives, normalization semantics and covariance estimation would have to be implemented. Wu et al.'s structured-noise analysis is a nearest alternative under another name, not evidence that this cap is novel or effective.

```text
CAPPED_EDIT(raw,registry,eligible,k_a,k_v,mode,rng,cap):
    require finite cap and cap >= 0
    edited = copy(raw)
    for p in stable_registry_order:
        if p not in eligible: continue
        if raw[p] is NONE: continue
        g=raw[p]; require finite g
        k=k_a if owner(p)==audio else k_v
        if mode in {Normal,GE}: k=1
        h=zeros_like(g)
        if mode in {GE,OGM_GE} AND cap > 0:
            n=number_of_elements(g)
            s=0 if n==1 else sqrt(sum((g-mean(g))^2)/(n-1))
            h=(s+1e-8)*independent_standard_normals(shape(g),rng)
            require finite h
            limit=cap*stable_l2_norm(g); norm=stable_l2_norm(h)
            require finite limit,norm
            if norm > 0: h *= min(1,limit/norm)
        edited[p]=k*g+h
    require finite present edited tensors
    return edited,rng

FIT_CAPPED(existing_bundle,cfg,train,dev,views,total_epochs):
    require finite cfg.noise_cap and cfg.noise_cap >= 0
    derived = mutable_copy(cfg)
    derived.editor_kind = capped                  # retain the chosen controller tag
    derived.identities = identities_of_model_registry_recipe_and_data(existing_bundle.latest,derived)
    derived = freeze_configuration(derived)
    return CONTINUE_ADDITIVE(existing_bundle,derived,train,dev,views,total_epochs)
```

For raw $g=(0,0)$ the cap makes $h=(0,0)$, so a coefficient of zero leaves only retained momentum/decay to move that tensor. For $g=(3,4)$, cap 0.2 and sampled $h=(6,8)$, the noise becomes $(0.6,0.8)$ before adding $kg$. In a GE update with a positive cap, the extra cost is two norm evaluations and at most one rescaling per eligible tensor, with no inference overhead. Compare no noise, original release noise and cap values such as 0.1 and 1 under the same seed/tuning budgets; these are proposed diagnostics, not published settings. Reject the cap if it reduces weak-branch learning or joint validation performance even when it stabilizes norms. Test continuous control and noise capping separately before their combination; the two explicit `UPDATE` dispatch tags make a later combination straightforward but do not establish joint gains.

## Remaining gaps and sources

The exact historical preprocessing, inaccessible-video membership, development selection, repeated-run uncertainty, all experimental hyperparameters, and the published nonlinear-fusion/event-localization interfaces remain incomplete. The inspected release is later than the paper and contains material static defects; this report neither repairs nor executes it. No training, benchmark reproduction, package installation, skill edit or implementation test occurred. Analytical traces and document checks support implementability of the reconstruction, not measured task benefit.

The main contribution, figures, tables and supplement were read in full; related sources were read at the cited methods/results, not used from abstracts alone. The previously accepted Gradient Blending report was reused only for already supported predecessor findings. Exact executable behavior across all release branches and historical commits was not audited.

## Review status

Document review does not establish implementation success, training benefit, or publication.
