# Dynamic Tanh in Transformers without Normalization

**Decision.** When training a Transformer from scratch, a learned scalar and a bounded function at each normalization site can replace the calculation of statistics over each token's channels. Zhu, Chen, He, LeCun and Liu trained models this way across image, language and speech tasks. Their 200-billion-token language models reached the same *reported mean* zero-shot scores as the normalized controls at four sizes. The new models learned with the replacement in place. A trained model that needs its original predictions immediately has a different requirement. Two input tokens can have the same value in one channel and different normalized outputs in that channel. No fixed element-wise function can reproduce both. [Conference paper, §§2–5, Tables 1–6](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhu_Transformers_without_Normalization_CVPR_2025_paper.pdf)

## What changes inside a block

Take a token with $C$ channels $x_1,\ldots,x_C$. Layer normalization (LN) subtracts the token mean $\mu$ and divides by $\sqrt{C^{-1}\sum_j(x_j-\mu)^2+\epsilon}$. Root mean square normalization (RMSNorm) divides by $\sqrt{C^{-1}\sum_j x_j^2+\epsilon}$ without subtracting the mean. Both denominators read the other channels. A learned channel gain, and a bias if the host has one, then set the output scale and offset. These operations use the current token during both training and inference. [Ba et al., §3](https://arxiv.org/pdf/1607.06450) · [Zhang and Sennrich, §3](https://papers.nips.cc/paper_files/paper/2019/hash/1e8a19426224ca89e83cef47f1e7f53b-Abstract.html)

Dynamic Tanh (DyT) learns one input multiplier $\alpha$ for each replaced module. For the ordinary affine version its output is
$$
y_{btc}=\gamma_c\tanh(\alpha x_{btc})+\beta_c.
$$
Batch item $b$, token $t$ and channel $c$ all use the same $\alpha$ in that module. Each channel has its own $\gamma_c$ and $\beta_c$, shared across positions and examples. The inner output approaches $\pm1$. The outer interval is $[\beta_c-|\gamma_c|,\beta_c+|\gamma_c|]$, which can expand as the gain learns. Near zero the slope is $\gamma_c\alpha$. Increasing $|\alpha|$ brings more inputs into saturation, where changes in their magnitude and their input gradients become small. The model learns $\alpha$ across optimizer updates. It never estimates $\alpha$ anew from a test token. Attention, feed-forward activations, residual additions, prediction head and task loss keep their original jobs. [Conference paper, §4, Eq. 2, Algorithm 1](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhu_Transformers_without_Normalization_CVPR_2025_paper.pdf)

**Why the pictures matter.** Figures 2–3 use one mini-batch per trained model and show the LN output *before* its learned gain and bias. A line of points from one token has slope equal to that token's inverse standard deviation (with the stabilizing constant). Superimposing many such lines can produce an S shaped cloud. Different channels supply different parts of the tails. Early layers look closer to straight lines, and the horizontal ranges differ substantially across panels. These measurements motivate a smooth function that passes small values and compresses large ones. They cannot identify the function of any individual token, the gradients through its mean and variance, or which operation caused good training. Figure 7 shows two layer scales tracking inverse activation spread over time, and a correlation across layers at convergence. Scale, activations and incoming weights change together. The plot gives no rule to substitute a batch statistic for the learned parameter. [Conference paper, §§3 and 6.2, Figs. 2, 3 and 7](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhu_Transformers_without_Normalization_CVPR_2025_paper.pdf)

## Implement the replacement

The following pseudocode uses arrays of finite real values and one site per original module. `axis` is the actual channel axis. In the examples it is the last axis of a tensor shaped $[B,T,C]$, or axis 1 of an image feature map shaped $[B,C,H,W]$. For distinct modules, allocate independent parameters. Repeated calls to a shared module reuse its parameters and accumulate their gradients. A static layout check must establish which axis has the channel meaning even when two axes happen to have equal length. Finite parameters and inputs are prerequisites. In reduced precision, use an adequately wide product before tanh when a scale can overflow; a nonfinite gain or bias can contaminate the residual even when tanh is bounded. The scope here is normalization over one channel axis. A host that normalizes a different shape needs an explicit layout and affine contract.

```text
make_site(C, axis, variant, a0):
    require C > 0 and finite(a0) and variant in {affine, gain_only, bare}
    a = trainable_scalar(a0)
    gain = trainable_vector(C, fill=1) if variant in {affine, gain_only} else absent
    bias = trainable_vector(C, fill=0) if variant == affine else absent
    return record(C=C, axis=axis, a=a, gain=gain, bias=bias)

dyt(X, site):
    require X.shape[site.axis] == site.C
    Y = empty_like(X)
    for index in all_indices(X):
        c = index[site.axis]
        q = tanh(site.a * X[index])
        g = site.gain[c] if site.gain exists else 1
        b = site.bias[c] if site.bias exists else 0
        Y[index] = g*q + b
    return Y

configure_fresh_llama(model, attention_a0, other_a0):
    C = model.embedding_width
    model.embedding_scale = trainable_scalar(sqrt(C))
    for block in model.blocks:
        block.attention_site = make_site(C, -1, gain_only, attention_a0)
        block.feedforward_site = make_site(C, -1, gain_only, other_a0)
    model.final_site = make_site(C, -1, gain_only, other_a0)
    return model

residual_sublayer(H, site, branch, position):
    # branch includes the host's dropout, masks and other branch operations.
    if position == pre:
        return H + branch(dyt(H, site))
    require position == post
    return dyt(H + branch(H), site)

token_logits(ids, model):
    # Full-prefix causal language model, without a key/value cache.
    H = model.embedding(ids) * model.embedding_scale
    for block in model.blocks:
        H = residual_sublayer(H, block.attention_site, block.causal_attention, pre)
        H = residual_sublayer(H, block.feedforward_site, block.feedforward, pre)
    return model.vocabulary_head(dyt(H, model.final_site))

language_batch(sequences, valid, model, mode):
    # Right-padded rows with >=1 real token each. Valid positions form a prefix.
    # Training uses complete next-token pairs; inference returns one choice per row.
    logits = token_logits(sequences, model)   # host includes positions and causal mask
    if mode == inference:
        return [first_argmax(logits[b, sum(valid[b])-1, :]) for b in rows(sequences)]
    pairs = [(b,t) for b,t with t+1 < sequence_length and valid[b,t] and valid[b,t+1]]
    if count(pairs) == 0: return skip_update
    return -sum(log_softmax(logits[b,t,:])[sequences[b,t+1]] for b,t in pairs) / count(pairs)
```

The model registers each returned site as a trainable submodule. Run `configure_fresh_llama` before constructing its optimizer. Reload its stored values when resuming. A standard pre-normalized block transforms the branch input. For a post-normalized host, use the `post` path exactly at its original site, including any final norm only where the host already has one. The residual in the pre case carries raw $H$ around the bounded branch, so the entire residual stream need not be bounded. The diagram in Fig. 1 depicts the pre case. An identity branch with $H=2$, unit gain, zero bias and $\alpha=0.5$ gives $2+\tanh(1)\approx2.762$ at a pre site and $\tanh(2)\approx0.964$ at a post site. Keeping the original locations is a design transfer. The study does not establish comparable results for every placement. [Fig. 1](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhu_Transformers_without_Normalization_CVPR_2025_paper.pdf) · [Released language block and head](https://github.com/jiachenzhu/DyT/blob/aab5dde0bc1bdd4410f687dad404c87b31808f90/other_tasks/LLaMA/fms_fsdp/models/llama.py)

**Trace one backward pass.** Let $q=\tanh(\alpha x)$ and let $u$ be the loss derivative arriving at that output. The contribution to the input gradient is $u\gamma_c\alpha(1-q^2)$. Accumulate $u\gamma_c x(1-q^2)$ into the site's scalar gradient over every occurrence, $uq$ into the matching gain and $u$ into the matching bias. Absent parameters receive no update. At $x=2$, $\alpha=0.5$, $\gamma=1$, $\beta=0$ and $u=1$, the four derivatives for input, scalar, gain and bias are about $0.210,0.840,0.762,1$. A skip connection contributes its own gradient by addition. A zero input contributes to bias but cannot teach $\alpha$ or gain from that element. At $\alpha=0$ the input and gain derivatives vanish there, while the scalar can still move if upstream terms do not cancel. Different channel inputs and upstream gradients can break the initial equality of the gains on the first step. These are algebraic traces.

**Train or predict.** For a fresh model initialize the host first, install the trainable sites, then construct the optimizer over the resulting parameters. For `language_batch`, training backpropagates the returned scalar and takes one host optimizer step per nonempty effective batch. When accumulating unequal microbatches, divide the total loss sum by the total valid-pair count. Inference disables dropout and gradient recording before calling the same layers. A row with tokens $[a,b,\mathrm{pad}]$ trains position 0 to predict $b$ and reads the logits at position 1 for its next-token choice. The selection rule above is a deterministic tutorial consumer. The paper's zero-shot evaluator scores task-specific answers. Cached decoding can reuse the host's attention implementation with matching prefix, positions, weights and masks. DyT adds no running activation state. Save site parameters and host parameters, optimizer moments, schedule, any weight averages, random generator and data position for a training resume. Recomputing a site within a forward/backward pass adds no parameter update. [Language implementation](https://github.com/jiachenzhu/DyT/blob/aab5dde0bc1bdd4410f687dad404c87b31808f90/other_tasks/LLaMA/fms_fsdp/models/llama.py) · [Training and checkpoint entry](https://github.com/jiachenzhu/DyT/blob/aab5dde0bc1bdd4410f687dad404c87b31808f90/other_tasks/LLaMA/main_training_llama.py)

### Three distinct host contracts

- **Vision Transformer (ViT) and ConvNeXt.** Use the affine variant with $\alpha_0=0.5$ as the authors' initial setting. The released converter recognizes standard PyTorch layer norm and a channels-first two-dimensional subclass. It constructs fresh gains and biases. For images it broadcasts them as $[C,1,1]$ inside the batch. Constructing these modules on the final device and in the intended precision, or moving the complete model afterward, matters. An unrestricted recursive replacement can also touch a normalization site serving another role. Inventory sites before conversion. [Released converter, lines 6–36](https://github.com/jiachenzhu/DyT/blob/aab5dde0bc1bdd4410f687dad404c87b31808f90/dynamic_tanh.py#L6-L36)
- **LLaMA.** Choose the gain-only variant at both residual branches and before the vocabulary head. Allocate one additional learned embedding multiplier initialized to $\sqrt C$; this is `model.embedding_scale` in the caller. It receives a sum of incoming residual gradients times embedding coordinates. Omitting it left initial activations too small in the authors' runs. The released parameters start as empty storage and require the host reset/materialization path before use. The reported attention versus feed-forward/final initial scales were $0.8/0.2$ (7B), $0.6/0.15$ (13B) and $0.2/0.05$ (34B and 70B). The authors selected settings on 30 billion tokens. Read the host width from its configuration when allocating parameters. These are trained-model comparisons with an extra parameter and a search. [Conference paper, Table 9](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhu_Transformers_without_Normalization_CVPR_2025_paper.pdf) · [Conference supplement, §§A and C](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Zhu_Transformers_without_Normalization_CVPR_2025_supplemental.pdf) · [Released layer, embedding and reset](https://github.com/jiachenzhu/DyT/blob/aab5dde0bc1bdd4410f687dad404c87b31808f90/other_tasks/LLaMA/fms_fsdp/models/llama.py)
- **Class-conditioned Diffusion Transformer (DiT).** At a site with externally supplied modulation, choose the bare variant with no learned channel gain or bias. The original condition-dependent scale, shift and residual gate act on its result. For example, given branch-specific vectors from the host's timestep/class embedding, the branch computes the following. The final site uses its own scale and shift before the output projection. The authors also removed zero initialization of block modulation outputs, final modulation and final linear output in the DyT arm. With a zero output projection, the first gradient into its input would be zero; removing that initialization changes more than the normalization operation. [Paper, §5](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhu_Transformers_without_Normalization_CVPR_2025_paper.pdf) · [Release patch](https://github.com/jiachenzhu/DyT/blob/aab5dde0bc1bdd4410f687dad404c87b31808f90/other_tasks/DiT/dynamic-tanh.patch)

```text
conditioned_branch(H, bare_site, shift, scale, gate, branch):
    # shift, scale and gate have shape [B,C]; insert a singleton token dimension.
    Z = dyt(H, bare_site) * (1 + scale[:,None,:]) + shift[:,None,:]
    return H + gate[:,None,:] * branch(Z)

conditioned_output(H, final_bare_site, shift, scale, output_linear, unpatchify):
    Z = dyt(H, final_bare_site) * (1 + scale[:,None,:]) + shift[:,None,:]
    return unpatchify(output_linear(Z))

diffusion_prediction(H, blocks, final, condition):
    for block in blocks:
        sa, ka, ga, sf, kf, gf = block.modulation(condition)  # host vectors in this order
        H = conditioned_branch(H, block.attn_site, sa, ka, ga, block.attention)
        H = conditioned_branch(H, block.ff_site, sf, kf, gf, block.feedforward)
    s, k = final.modulation(condition)
    return conditioned_output(H, final.site, s, k, final.linear, final.unpatchify)
```

Here $H$ consists of projected noisy latent patches with their position information. The returned latent-grid predictions feed the host diffusion loss or sampler, with its original channel interpretation. At $H=2$, $\alpha=0.5$, shift $=1$, scale $=2$, gate $=0$ and an identity branch, the branch sees $1+3\tanh(1)$ and the residual output is still 2. Its gate can learn on that backward pass, while a zero gate blocks the direct gradient to the branch and its DyT. At a final site there is no residual gate. [Original DiT, block, final layer and unpatchify](https://github.com/facebookresearch/DiT/blob/ed81ce2229091fd4ecc9a223645f95cf379d582b/models.py) · [Released conditional converter](https://github.com/jiachenzhu/DyT/blob/aab5dde0bc1bdd4410f687dad404c87b31808f90/other_tasks/DiT/dynamic_tanh.py)

## What the comparisons support

| Setting and metric | Normalized control → DyT | Conditions that affect the conclusion |
| --- | --- | --- |
| ImageNet-1K supervised top-1 accuracy | ViT-B 82.3% → 82.5%, ViT-L 83.1% → 83.6%. ConvNeXt-B 83.7% → 83.7%, ConvNeXt-L 84.3% → 84.4%. | The 300-epoch loss curves for the two base models broadly track. The differences have no seed uncertainty in Table 1. |
| ImageNet-1K self-supervised pretraining, then labeled fine-tuning | Masked autoencoder B/L 83.2/85.5% → 83.2/85.4%. DINO self-distillation, patch widths 16/8, 83.2/84.1% → 83.4/84.5%. | This tests representations learned with the replacement. In DINO the released patch converts both teacher and student backbones. |
| ImageNet diffusion, Fréchet Inception Distance (lower is better) | DiT B/4 64.9 → 63.9, L/4 45.9 → 45.7, XL/2 19.9 → 20.8. | The LN control supplied the selected learning rate. The initialization difference described above can influence all three comparisons. |
| The Pile, 200B tokens per LLaMA, mean over 15 zero-shot tasks and terminal training loss | Means 0.513, 0.529, 0.536, 0.549 match to three decimals. Loss at 7B/13B rises by 0.01, and matches at 34B/70B to two decimals. | These means can hide individual task differences. The embedding multiplier and per-site initialization are part of the DyT recipe. |
| LibriSpeech self-supervised validation loss; GenomicBenchmarks mean classification accuracy | wav2vec 2.0 Base 1.95 → 1.95, Large 1.92 → 1.91. HyenaDNA 85.2% → 85.2%, Caduceus 86.9% → 86.9%. | The speech frontend retained its first group normalization. The genome result concerns benchmark classification. The released speech and genome patches each have an unresolved call-site defect. See the source inspection. |

Conference Tables 1–6 compare the published recipes. Supplement Table 14 reports a separate learning-rate search, for example 82.8% on ViT-B with DyT at 0.006 versus 82.5% at the original 0.004. Supplement Table 13 includes Fixup and SkipInit, which use initialization to control residual updates, and sigma reparameterization, which constrains weight scale during training. All candidates were searched over learning rate. ViT-B reached 77.2%, 74.1%, 82.5% and 82.8% for the three alternatives and DyT respectively. These figures compare selected configurations. They do not measure the cost of finding those configurations or establish a gain over all competing recipes. [Paper, §5](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhu_Transformers_without_Normalization_CVPR_2025_paper.pdf) · [Conference supplement, §§D–F](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Zhu_Transformers_without_Normalization_CVPR_2025_supplemental.pdf)

**Does suppressing extremes cause the result?** Under the original ViT recipe, retaining a learned multiplier and using an identity function diverged after reaching 61.0% on ViT-B. Hard tanh reached 82.2%, sigmoid 81.6%, and tanh 82.5%. Omitting the learned multiplier from tanh gave 81.1%. Thus there is evidence for a bounded response and a useful input scale in these comparisons. The switch to an identity also changes derivatives, the effective update size and attainable nonlinear functions. Removing the multiplier amounts to a fixed slope setting and changes its starting value relative to the ordinary 0.5 initialization. A fixed-0.5 control, a fixed tuned scalar, a learned scalar with identical starting value, and saturators matched on central slope and output scale would distinguish some of these explanations. Match budget and data, check tail compression, gradients and held-out accuracy together. Hard/soft curves with matched ranges could still differ in optimization. A later function search found that learned, shifted error functions can also work. Its comparisons cannot identify the cause of the 2025 outcomes. [Conference paper, Tables 7–8](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhu_Transformers_without_Normalization_CVPR_2025_paper.pdf) · [Chen et al., §§3–7](https://arxiv.org/html/2512.10938v2)

**Training choices and cost.** The released supervised ViT recipe uses Adam with decoupled weight decay (AdamW), a peak rate of 0.004, 20 warmup epochs followed by cosine decay across a 300-epoch run, effective batch 4,096 and moving-average evaluation. Its ordinary weight decay is 0.05, with rank-one site parameters excluded. The released LLaMA optimizer applies decay 0.1 to all parameters, including the scale, with momentum coefficients 0.9 and 0.95. The paper gives peak rates 0.0003 at 7B/13B and 0.00015 at 34B/70B, with batches of about four million tokens. Compare against the host with the same data order, warmup, duration, clipping, optimizer groups, precision and validation criterion first. Track the distribution of $|\alpha x|$ and of $1-\tanh^2(\alpha x)$ by layer, along with branch-to-residual magnitude and early update norms. Shrinking $\alpha_0$ reduces the initial central slope and moves the saturation threshold outward. In supervised ViT-L the authors saw divergence above 0.6 at the original recipe; their stability grid varies rate, width and depth. If updates spike, compare reducing peak rate against reducing $\alpha_0$ in a separate arm. If early progress stalls with small branch signals, first check initialization and embedding scale. A short pilot identifies gross failures; compare at the target duration with equal tuning budgets before selecting a model. [Conference Figures 8–9](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhu_Transformers_without_Normalization_CVPR_2025_paper.pdf) · [Supplement Tables 12–15](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Zhu_Transformers_without_Normalization_CVPR_2025_supplemental.pdf) · [Vision recipe](https://github.com/jiachenzhu/DyT/blob/aab5dde0bc1bdd4410f687dad404c87b31808f90/README.md) · [Optimizer groups](https://github.com/jiachenzhu/DyT/blob/aab5dde0bc1bdd4410f687dad404c87b31808f90/optim_factory.py) · [Language optimizer and schedule](https://github.com/jiachenzhu/DyT/blob/aab5dde0bc1bdd4410f687dad404c87b31808f90/other_tasks/LLaMA/main_training_llama.py)

For $N=BTC$ values, both forward passes take $O(N)$ work. DyT avoids per-token reductions in the forward pass but pays for a tanh per element. Backpropagation still reduces gradients for the shared parameters and may retain or recompute $q$. The ordinary affine case adds one parameter and its optimizer state per site relative to affine LN. The authors measured 100 full-sequence calls on a single H100 with bfloat16 and one 4,096-token sequence per call. Whole-model time fell from 14.1 to 13.0 seconds for forward evaluation and 42.6 to 39.1 for forward plus backward in the eager comparison. When the normalization or DyT layers were individually compiled, both rounded to 12.3 and 38.9 seconds. The released timing script uses random token IDs, computes a loss and never takes an optimizer step. It provides the eager workload; the compiled results come from the supplement. Neither measurement covers an entire training update, real-data validation, or cached single-token generation. Compare those workloads on the target hardware before making a deployment decision. [Conference supplement, §B, Tables 10–11](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Zhu_Transformers_without_Normalization_CVPR_2025_supplemental.pdf) · [Timing script](https://github.com/jiachenzhu/DyT/blob/aab5dde0bc1bdd4410f687dad404c87b31808f90/other_tasks/Efficiency/benchmark.py)

## Reusing a pretrained model

**Direct replacement changes its function.** For tokens $(1,1)$ and $(1,3)$, with unit LN gain and zero bias, LN maps the first channel to 0 and to $-1/\sqrt{1+\epsilon}$, respectively. DyT receives the same first-channel value 1 both times and returns the same output. A head that reads that coordinate exposes the change immediately. RMSNorm also depends on the other coordinate through its denominator. Copying a learned gain and bias can give a starting point but cannot preserve this dependence. Exact invariance to per-token common shifts, when required by the problem, makes ordinary LN a valid choice and a point-wise substitute invalid. A speech frontend that needs input-level standardization is another poor target. In classic batch-normalized ImageNet models, substituting DyT reduced ResNet-50 accuracy from 76.2% to 68.9% and VGG19 from 72.7% to 71.0%. [Conference supplement, Table 16](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Zhu_Transformers_without_Normalization_CVPR_2025_supplemental.pdf)

**A proposed conversion for a pretrained image classifier.** If representative labeled images and a tuning budget are available, transition between the old and new site outputs while keeping the classifier weights fixed. The gate below is an externally scheduled number. At zero the original path runs exactly; at one only the new path runs. Freezing the old model preserves its parameters while allowing differentiation through its operations to earlier new sites. This is a candidate for testing, not a result from Zhu et al. A nearby published procedure fine-tuned GPT-2 Small while removing one LN at a time and using calibrated scale constants, with separate treatment of unusual tokens. Its choice of replacement and trainable parameters differs. [Heimersheim, §§2–3](https://arxiv.org/html/2409.13710v1)

```text
mixed_site(X, old, new, r):
    if r == 0: return old(X)
    if r == 1: return dyt(X, new)
    return (1-r)*old(X) + r*dyt(X, new)

convert_classifier(original, train_batches, validation, stages, tolerance, rate):
    # stages is a finite list (r, positive update count), increasing from r>0 to r=1.
    # Nonempty labeled batches, disjoint fixed validation set; tolerance is permitted
    # mean validation cross-entropy increase relative to the original checkpoint.
    baseline = independent_copy_preserving_internal_aliases(original)
    baseline.set_evaluation_mode_recursively()
    model = independent_copy_preserving_internal_aliases(baseline)
    freeze_all_parameters(model)
    # Snapshot all selected parent/child slots before editing, including every alias.
    # Select affine LN modules with one channel axis, each (parent,key) only once.
    slots = selected_slots_in(model)
    wrappers = empty_map_by_object_identity()
    for (parent,key,old) in slots:
        if old not in wrappers:
            new = make_site(old.width, old.channel_axis, affine, 0.5)
            copy_values(old.gain, new.gain)
            copy_values(old.bias, new.bias)
            w = registered_module(old=old, new=new)  # both are children with persistent state
            w.forward(X) = mixed_site(X, w.old, w.new, model.r)  # bind w as receiver
            wrappers[old] = w
        parent.children[key] = wrappers[old]
    model.set_evaluation_mode_recursively()  # keep it here even while gradients are enabled
    new_parameters = trainable_parameters_of([w.new for w in wrappers.values()])
    optimizer = fresh_AdamW(new_parameters, rate, weight_decay=0)
    model.r = 0
    reference = mean_validation_cross_entropy(baseline, validation)
    if not finite(reference): return original
    for batch in validation:
        baseline_logits = baseline(batch.images)
        if not elementwise_equal(model(batch.images), baseline_logits): return original
    release(baseline)   # the original object, modes and buffers were never changed
    for (r, n) in stages:
        model.r = r
        for batch in next_n_batches(train_batches, n):
            logits = model(batch.images)   # calls mixed sites inside original blocks and final head
            loss = mean(cross_entropy(logits, batch.labels))
            grads = differentiate(loss, new_parameters)
            trial_parameters, trial_moments = optimizer.propose(grads)
            if any_nonfinite(loss, grads, trial_parameters, trial_moments): return original
            optimizer.commit(trial_parameters, trial_moments)
        held_out = mean_validation_cross_entropy(model, validation)
        if not finite(held_out) or held_out > reference + tolerance: return original
    require model.r == 1
    for (parent,key,old) in slots:
        parent.children[key] = wrappers[old].new
    return model
```

This candidate assumes ordinary finite-output affine LN sites with known axes and matching parameter shapes, deterministic evaluation, nonnegative tolerance, sufficient batches, and an optimizer that can stage a complete update before committing it. All modifications occur on the copy. Run the parity check on an independent evaluation copy of the original. The host must have read-only, deterministic evaluation forwards, including its retained buffers. The copy stays in evaluation mode throughout, so retained running statistics remain fixed while the new site parameters receive gradients. The initial zero-gate check compares all validation logits with the same dtype, inputs and kernels and needs no optimizer update. At the first positive gate, new-site gradients include the factor $r$; as the schedule advances, the mixed Jacobian changes too. At $r=1$ removing wrappers preserves the candidate immediately for all finite inputs. A rollback returns the original checkpoint, discarding the student optimizer and its moments. Resume a partial attempt only with its matching copied weights, moments, gate/stage, within-stage update and data position. For $x=2$ and an old site returning zero at that coordinate, the example above gives $0$, $0.381$ and $0.762$ at gates 0, 0.5 and 1. A head reading this coordinate sees all three values, despite the identical weights elsewhere.

Keep an unconverted control and a direct-swap control. Give the two conversion schedules equal examples, updates and hyperparameter trials; predeclare acceptable validation loss and check top-1 and calibration on a separate test split once the choice is fixed. Select a candidate learning rate with short runs starting from the host's fine-tuning schedule, then allocate the same total updates, warmup and decay to each arm. Freezing the backbone keeps memory for its optimizer moments low, but gradients must still traverse its operations. The initial parity check temporarily holds a separate baseline copy. The staged arm temporarily evaluates two functions per selected site and stores both sets of parameters. Rare activation ranges or large domain shifts can defeat the new function even with a gradual schedule. Reject the switch if the final independent comparison exceeds the allowed quality loss or if the target deployment shows no required benefit. A failed attempt on a frozen backbone cannot distinguish an unsuitable substitution from insufficient adaptation capacity or budget.

## Evidence and review record

The traces above are analytical. No model was trained, evaluated or timed for this study.
