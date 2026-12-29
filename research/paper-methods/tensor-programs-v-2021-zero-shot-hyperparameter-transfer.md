# Tensor Programs V — tune a narrow network and train a wider one with the selected settings

Greg Yang, Edward J. Hu and colleagues, NeurIPS 2021. This study uses the supplied 14-page conference paper, its separately published supplement, the March 2022 expanded paper and the authors' implementation. [Conference paper](https://proceedings.neurips.cc/paper/2021/file/8df7c2e3c3c3be098ef7b382bd2c37ba-Paper.pdf) · [Conference supplement](https://proceedings.neurips.cc/paper_files/paper/2021/file/8df7c2e3c3c3be098ef7b382bd2c37ba-Supplemental.pdf) · [Expanded paper](https://arxiv.org/pdf/2203.03466v2)

## Conclusion and scope

A learning rate optimized on a narrow model can fail on a wider one because the same rate changes different parts of the network by different amounts. The **maximal update parametrization** ($\mu$P) chooses initialization scales, forward multipliers and optimizer rates by the role of each parameter as width changes. **$\mu$Transfer** uses this construction to search for settings on a narrow *proxy* and then trains an independently initialized wide *target* with the selected base constants. A single target run still has to be paid for. Zero-shot here means that the search does not use target performance to select its settings.

The strongest case is a fixed task and architecture family whose width can change without changing the meaning of inputs, outputs or supervision. The paper finds useful transfer of optimization settings even as training duration, depth or batch size changes in some transformers. Those are empirical extensions. Regularization that controls held-out performance, fine-tuning choices, and compute-optimal training duration remain separate decisions. A coordinate check can catch incorrect width scaling before a long run. It does not measure target quality. [Algorithm 1 and §§4–6](https://proceedings.neurips.cc/paper/2021/file/8df7c2e3c3c3be098ef7b382bd2c37ba-Paper.pdf)

## Method coverage

| Decision | Rule and observation |
|---|---|
| Form a family of models | Mark dimensions that grow, record a common base size and retain fixed dimensions such as vocabulary and class count. Per-parameter width ratios make the same base setting meaningful in each model. |
| Initialize, run and update the model | Input and output matrices, hidden matrices, normalization parameters and scalars have different roles. The basic paper table and the practical tied-weight table use different output-weight coordinates. Each requires its own matching optimizer rule. |
| Find a transferable configuration | Search constants on the proxy, validate under a declared objective and transfer the entire configuration, including width-independent forward multipliers. Preserve layer-group scaling throughout the schedule. |
| Verify and adapt | Check observed activation sizes across widths and steps. The authors also map unstable target settings back to a cheap proxy. A second proxy width can test ranking sensitivity before any target result is seen. |

## Construction and development

The standard initialization of a hidden matrix with entry variance proportional to inverse fan-in controls forward activation size for random, roughly independent coordinates. A training update correlates a weight change with the input it will later multiply. A sum of $n$ independent centered terms can have magnitude proportional to $\sqrt n$, while an aligned sum can grow proportionally to $n$. Initialization alone therefore cannot specify how far a representation will move after training. A single small global rate may stop a growing readout from exploding while leaving the embeddings nearly unchanged. Expanded Figure 5 illustrates the imbalance after Adam updates. An order-one change here means a change that stays finite and substantial as width increases, at a fixed number of steps.

The width theory of Yang and Hu classified feature-learning and kernel-like limits and provided a maximal update construction for gradient descent. This paper extends the practical scaling rules to Adam, connects width-stable training behavior to the shape of hyperparameter search landscapes, and tests selecting settings without searching the expensive target. A well-defined wide limit helps when the useful region of a *finite* proxy's landscape approximates the target's. Existence of a limit by itself does not bound the excess validation loss of an arbitrary selected proxy setting. Flat valleys can tolerate a shift in the exact best grid point. [Width-theory predecessor](https://proceedings.mlr.press/v139/yang21c.html) · [Conference §§2–5](https://proceedings.neurips.cc/paper/2021/file/8df7c2e3c3c3be098ef7b382bd2c37ba-Paper.pdf) · [Expanded §§4–5](https://arxiv.org/pdf/2203.03466v2)

**Two equivalent choices of coordinates.** For a multilayer perceptron (MLP) with fixed input/output dimensions and hidden width $n$, set $m=n/n_0$. Write $\eta$ for a base learning rate and $\sigma_0$ for the corresponding tensor's base entry standard deviation. At base width the ratios below equal one. Ignore weight decay and assume the Adam denominator stabilizer is negligible or transformed consistently. Entries in the table are multiples of their base values for *uniform* widening.

| Parameter in the forward computation | Stored entry standard deviation | Forward multiplier | SGD learning rate | Adam learning rate |
|---|---:|---:|---:|---:|
| Input weights or hidden bias / normalization vector | $1$ | $1$ | $m$ | $1$ |
| Hidden weight with both axes growing | $m^{-1/2}$ | $1$ | $1$ | $1/m$ |
| Untied output weight, directly stored, conference Table 3 | $1/m$ | $1$ | $1/m$ | $1/m$ |
| Output weight, factor in forward pass, supplement Table 12 | $1$ | $1/m$ | $m$ | $1$ |
| Finite output bias or scalar multiplier | $1$ | $1$ | $1$ | $1$ |

In absolute powers the basic Table 3 uses initial variances $1/\mathrm{fan}_{\rm in}$ for inputs and hidden weights and $1/\mathrm{fan}_{\rm in}^2$ for outputs. Equation (4) inserts constants so the output variance is $1/(nm)$ and matches standard initialization at $n=n_0$. A width-independent input variance is compatible with fan-in normalization for fixed dense inputs; a one-hot token simply selects a row, so its embedding usually uses constant coordinate scale. Normalization gain can start at one, biases at zero. The practical table supports a shared embedding and readout because their *stored* matrices can now use the same initialization and rate.

For an untied readout let the directly stored weight be $W=A/m$. For the same loss, $\nabla_A=\nabla_W/m$. SGD therefore needs $\eta_A=m^2\eta_W$ to produce the same next $W$. Adam's normalized direction is invariant to a positive constant across its gradient history when the denominator stabilizer scales with that constant. Adam then needs $\eta_A=m\eta_W$. For $m=4$, a unit raw SGD gradient on $W$ becomes $1/4$ on $A$. With $\eta_W=\eta/4$ and $\eta_A=4\eta$, the change in $A$ is $-\eta$ and its effective change after dividing by four is $-\eta/4$. Applying a forward divisor to an already direct-form readout would shrink the function twice. This equivalence concerns the same untied function, initialization, minibatches, moment histories and bias placement. The shared-table model intentionally adds a second route for gradients. [Conference Table 3 and Eq. 4](https://proceedings.neurips.cc/paper/2021/file/8df7c2e3c3c3be098ef7b382bd2c37ba-Paper.pdf) · [Expanded Tables 8–9 and Appendix J](https://arxiv.org/pdf/2203.03466v2)

## What the diagrams establish

- Conference Figure 2 has one arrow from tuning the small model to training the large one. Algorithm 1 identifies the object crossing that boundary as the selected hyperparameters. Figures 1 and 3 plot training loss against log learning rate. The minima drift more under standard parametrization. In the widest plotted cases, retuning a single standard global rate still leaves a worse training loss than the width-aware recipe.
- In conference Figure 4 the first row changes width and the second changes depth. Several width sweeps have overlapping low-loss regions. The initialization-standard-deviation panels in the depth row show poorer alignment. The authors observed approximate transfer above certain proxy scales in this particular WikiText-2 experiment, including widths around 256. These are empirical operating points. Depth transfer was fragile with normalization after the residual addition.
- Conference Figure 5 compares **two budgets**. At equal compute, more narrow-model candidates can be trained. At equal number of candidates, direct target searches perform slightly better in this experiment. Expanded Figure 5 is a different figure: standard deviations of changes in output logits and attention logits grow with width under standard parametrization, while word embeddings do not show the same blowup. Its ordinate is a change from initialization; the released diagnostic defaults to the mean absolute value of the current activation. [Conference Figures 1–5](https://proceedings.neurips.cc/paper/2021/file/8df7c2e3c3c3be098ef7b382bd2c37ba-Paper.pdf) · [Expanded Figure 5 and Appendix D](https://arxiv.org/pdf/2203.03466v2)

## Evidence and possible causes

| Setting | Result under its comparison conditions | What changes the interpretation |
|---|---|---|
| IWSLT14 German–English | At equal estimated tuning FLOPs, 64 quarter-width $\mu$P proxy candidates versus five direct target candidates produced median validation BLEU scores of 35.33 versus 35.00. The 25th percentiles were 35.27 versus 33.62. The published default scored 35.40. | The paper repeated the search 25 times, selected configurations by validation loss and averaged selected performance across five initializations. Increased search coverage contributes to the compute advantage. BLEU was the reported translation metric. |
| WMT14 English–German | A 15M-parameter proxy for a 211M-parameter post-normalization transformer gave median validation BLEU 26.34 with 64 proxy candidates. Equal-compute direct searches used three candidates; the best scored 25.69. The default was 26.40. | Only three independent searches were reported. This comparison transfers across width and head count. It supplies no evidence for robust depth transfer in this architecture. |
| BERT pretraining | A 13M-parameter proxy, 256 configurations and 100,000 steps each cost roughly one full million-step BERT-large pretraining run in total. The 350M-parameter target's test loss was 1.683 versus 1.731 with the Megatron defaults. The same proxy supplied settings for BERT-base. | Model size and horizon both changed. At batch size 256, the authors estimated a 22-fold per-step and 220-fold per-candidate speedup relative to a full BERT-large run. The target runs are additional. Fine-tuning hyperparameters for downstream tasks were hand-picked separately. |
| GPT-3 6.7B | A width-256 proxy for the 32-block width-4,096 target had about 40M parameters. Held-out loss was 1.98 versus 2.03 for the baseline rerun. Zero-shot LAMBADA accuracy rose from 70.8 to 73.5, while few-shot LAMBADA fell from 77.1 to 74.7. | The transferred target used FP32 after FP16 backward underflow, relative positions, and linear decay. The rerun used FP16, absolute positions and cosine decay. These choices and the joint proxy search prevent attribution of the entire difference to width scaling. |
| Image classification | In the extended CIFAR-10 residual-network comparison, transfer from $0.5\times$ to $8\times$ channels gave 95.29% validation accuracy with $\mu$P and 94.86% with standard parametrization. On ImageNet, the $0.125\times$ to $1\times$ comparison reported 77.16% versus 76.75%. | Those are architecture- and training-specific validation results. The base can differ from the tuned proxy. Convolution kernel axes remain fixed when channels grow. |

The GPT search had 350 trials scheduled for four billion tokens and 117 for 16 billion, with 286 and 80 completing without divergence. The authors chose a base rate of 0.006, initialization scale of 2.5 and embedding multiplier of 10 from the sweeps and retained several defaults. Their approximate budget ratio was $40\mathrm M(350\cdot4+117\cdot16)/(6.7\mathrm B\cdot300)\approx0.065$, with token counts in billions. The denominator is **one target pretrain**. Seven percent describes search overhead in the paper's FLOP approximation. It does not include the final run or imply seven percent of its elapsed time. The 16-fold width reduction gives about 168-fold fewer parameters. A width-squared estimate would predict a 256-fold reduction, overlooking terms such as the token table that scale linearly. [Conference Tables 4–7](https://proceedings.neurips.cc/paper/2021/file/8df7c2e3c3c3be098ef7b382bd2c37ba-Paper.pdf) · [Supplement H–I and Fig. 15](https://proceedings.neurips.cc/paper_files/paper/2021/file/8df7c2e3c3c3be098ef7b382bd2c37ba-Supplemental.pdf) · [Expanded Appendices F–G](https://arxiv.org/pdf/2203.03466v2)

Cerebras-GPT provides a later application under a different compute policy. Its authors searched 200 settings on a 40M model trained for 600M tokens and transferred to 111M–2.7B models. The selected base rate was 0.006, base standard deviation 0.08 and embedding multiplier 10. Their standard deviation and the original GPT experiment's multiplicative initialization scale of 2.5 have different units. Their tests qualify batch transfer by the gradient-noise regime. The agreement on two constants is evidence for the tested recipes, without establishing defaults for a new tokenizer, activation, schedule or data distribution. [Cerebras-GPT, Appendix G](https://arxiv.org/pdf/2304.03208)

## Implement the method

### 1. Mark width axes, initialize each stored parameter once and construct optimizer groups

Inputs are matching base and *delta* model specifications, plus the model to instantiate. The base defines reference units. The delta changes every intended width axis to a different positive integer and leaves every fixed axis unchanged. No delta weights are trained. Each specification includes canonical parameter names, shapes, tied aliases, matrix roles and ordinary architectural constants. Use the same layer topology for this mapping; rebuild consistent base/delta specifications if the number of repeated blocks changes. Hidden matrices use stored layout $[\mathrm{fan}_{\rm out},\mathrm{fan}_{\rm in},\ldots]$ with fixed trailing kernel dimensions, while the embedding and readout use $[\mathrm{vocabulary},\mathrm{width}]$. A configuration specifies base standard deviations, centers, per-group base rates and optimizer options. All dimensions, ratios and rates must be finite and valid. A portable check below also rejects changes in intended fixed dimensions.

~~~text
DESCRIBE(base, delta):
    check matching parameter names, ranks, aliases and tensor roles
    for each unique parameter name p:
        for each axis i:
            width_axis[p,i] = (base.shape[p,i] != delta.shape[p,i])
        require width_axis agrees with the intended architectural axes
    return base dimensions, width_axis, roles and alias map

PREPARE(spec, description, settings, seed, saved=None):
    create empty host model with the declared ties; compare its names, ranks and aliases
    for each unique trainable p:
        require every fixed dimension matches the description
        ratios = [spec.size[p,i]/base.size[p,i] for growing axes i in order]
        if there are more than two ratios: return unsupported
        if two: require a matrix with growing fan-out and fan-in; out,in = ratios
        m = last ratio if present, otherwise 1
        init_scale = 1/sqrt(in) if two growing axes, otherwise 1
        if Adam or AdamW: step_factor = 1/in if two axes, otherwise 1
        if SGD: step_factor = out/in if two axes, m if one axis, otherwise 1
        remember growing axes, m, init_scale and step_factor on the canonical p
    if saved is absent:
        for each unique p using a seeded generator:
            initialize fixed gains/biases to their declared constants
            initialize stochastic p once with base_mean + base_std*init_scale*unit_normal
            use zero mean for two-growing-axis matrices
            if an untied output or a query projection is requested zero: zero its tensor/slice
        create fresh optimizer buffers for each unique p and set step to 0
    else:
        require saved architecture, reference dimensions, aliases, forward conventions,
                numerical options and optimizer-group identities match this run
        before publishing ready, validate the complete saved state in temporary storage:
            canonical keys, model tensors and all required buffers have expected shapes/types
            all numeric model tensors and optimizer moments are finite
            Adam/AdamW first and second moments match each trainable tensor; second >= 0
            integer update counts, schedule position and recorded batch cursor agree
            required reproducibility state (including valid random and sampler state) is present
        if any check fails: return invalid checkpoint; do not initialize a fallback run
        attach width metadata with no rescaling and restore the validated state exactly
    for each unique p:
        group(p) = original optimizer options plus the remembered step_factor
        if using release default decay adjustment: group.decay = base_group_decay / step_factor
        otherwise: group.decay = base_group_decay
    verify all fresh tensors, group factors and required numeric state before returning ready
    return ready(model, groups, state) or fail without exposing partial initialization
~~~

A hidden feedforward matrix with base shape $(128,64)$, delta shape $(256,128)$ and target shape $(512,128)$ has $m_{\rm out}=4,m_{\rm in}=2$. Its base standard deviation is divided by $\sqrt2$. Adam uses half the base rate and SGD twice the base rate. A token embedding $(10{,}000,128)$ has only one growing axis even though it is a rank-two array. The same hidden dimensions can be represented as one fused query/key/value tensor when all slices share their scaling and only the query slice is zeroed. Scalars and fixed classes have no growing axis.

This procedure initializes directly in the *factored-output* storage convention. The pinned library also supports converting framework-default initializers: set_base_shapes attaches per-axis metadata and by default multiplies MuReadout's matrix and bias by $\sqrt m$ once, and handles ordinary linear biases according to their fan-in multiplier. Custom initialization after attaching shapes must establish its intended distribution explicitly. With a shared embedding, framework conversion that rescales the readout mutates the same embedding storage; use one variance rule and one initialization for the shared tensor. A normal parameter checkpoint omits the attached shape metadata. The release README reattaches it with rescaling disabled on an already loaded model. Its training example instead initializes an empty model, builds groups, then overwrites those values and buffers from the checkpoint. A proxy checkpoint cannot be resumed as a wider target by reattaching metadata.

The package groups at most two growing axes. Its default weight-decay multiplier keeps the product of group learning rate and decay coefficient fixed for multiplicative shrinkage. Its optional flag suppresses that group adjustment; MuAdamW delegates to MuAdam with AdamW as the underlying optimizer. Coupled Adam adds decay into the gradient and thus into both moments, which is different from a separate shrink. The paper cautions against transferring the regularization effect on test performance. Appendix B.3 of the expanded version assumes negligible Adam epsilon in deriving rates and discusses scaling when it is appreciable (inverse fan-in for an outside-root epsilon, inverse fan-in squared for an inside-root epsilon in its stated convention). The library wrapper leaves the optimizer's epsilon intact. Record the denominator convention, stored parameter coordinates, actual values and precision in proxy and target; test a materially active stabilizer on both widths. [Conference supplement J](https://proceedings.neurips.cc/paper_files/paper/2021/file/8df7c2e3c3c3be098ef7b382bd2c37ba-Supplemental.pdf) · [Pinned shapes](https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/mup/shape.py#L133) · [Groups](https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/mup/optim.py#L38) · [Initializers](https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/mup/init.py#L22)

### 2. Run the tied or untied readout and scaled attention through a training step

Inputs are a ready model, one nonempty labeled batch, its valid prediction positions, and a schedule with a finite nonnegative rate at the current committed step. Below is a representative pre-normalization causal transformer, with row-vector features. The host supplies its ordinary layer normalization, position embeddings, residual paths, hidden activation and feedforward weights. Width adaptation enters the attention contraction, readout and optimizer groups. $d_h$ is the actual head dimension, $m$ the final hidden-width ratio and $c_{\rm att}$ a fixed or tuned attention constant. The original rule permits $c_{\rm att}=\sqrt{d_{h,0}}$ to match standard scaling at the base. Stored embedding $E$ and untied readout $R$ have vocabulary rows. All score reductions use valid positions and the same loss convention across widths. A run failure retains the last committed parameters, model buffers, optimizer state, data cursor and random state. UPDATE mutates the ready handle in place on success. Train-mode state changes are staged until the full update commits. Callers reuse that same handle for the next batch.

~~~text
FORWARD(model, token_ids, mask, mode):
    check each named operation's required outputs for finiteness before its consumer
    on any failure return failed(operation name, layer/parameter/position if known, reason)
    x = input_multiplier * embedding_lookup(E, token_ids) + position_embedding
    for each layer from input to output:
        h = layer_norm(x)
        q,k,v = project and split h into heads using this layer's Q,K,V parameters
        for each head and each valid query position i:
            J = permitted key positions from padding and causal mask
            if J is empty: return failed(attention mask, layer/head/query i, no allowed key)
            scores[j] = c_att * dot(q[i], k[j]) / actual_head_dimension for j in J
            if any permitted score is nonfinite: identify its first key j and return
                failed(attention scores, layer/head/i/j, nonfinite score)
            weights = softmax(scores over J); head[i] = sum_j weights[j]*v[j]
        set padded query outputs to zero
        x = x + output_projection(concatenate_heads(head))
        x = x + feedforward_2(activation(feedforward_1(layer_norm(x))))
    h = final_layer_norm(x)
    A = E if tied, otherwise R
    logits = (output_multiplier/m) * h @ A.T + optional_finite_vocab_bias
    return success(logits, named activations for this same pass)

UPDATE(ready, batch, rate_schedule, optional_observer):
    validate labels and masks and require at least one valid prediction position
    open provisional model/buffer, optimizer, random and data state for this batch
    on any abort: discard staged state and observations; separately return a failure diagnostic
        with attempted step, first failed operation, reason and known layer/head/tensor/index
    forward_result = FORWARD(model, batch.tokens, batch.mask, training)
    if forward_result failed: abort with its diagnostic before reading logits
    logits, activations = forward_result.logits, forward_result.activations
    loss = sum of categorical cross-entropies on valid positions / valid_position_count
    if loss nonfinite: abort and return failed
    stage requested observation from this forward, tagged with current committed step
    if observer failed: abort and return failed without a partial observation
    gradients = differentiate loss w.r.t. unique trainable tensors
    if any required gradient is missing, wrong-shaped or nonfinite: abort and return failed
    for each unique p:
        g = gradients[p]     # all input/output uses of a shared E already accumulated
        lr = rate_schedule[group(p)](step) * step_factor[p]
        if SGD or coupled Adam: g = g + group.decay*p
        if plain SGD: proposal = p - lr*g
        if Adam or AdamW:
            next_first = beta1*first + (1-beta1)*g
            next_second = beta2*second + (1-beta2)*g*g
            t = step+1; direction = (next_first/(1-beta1^t)) /
                                     (sqrt(next_second/(1-beta2^t)) + group.epsilon)
            base = (1-lr*group.decay)*p if AdamW, otherwise p
            proposal = base - lr*direction
        stage proposal and its new optimizer buffers
    if any required statistic, rate, intermediate, buffer or proposal is nonfinite:
        discard full provisional batch and observation; return failed
    atomically commit the whole batch including observation and step+1
    return success(loss, optional observation, updated state)
~~~

The bias is added **after** scaling the readout input. With $m=4$, output multiplier two, $hA^\top=4$, and bias three, the logit is five. Scaling the bias would give 3.5. A tied model uses a single parameter object for input and output, with one gradient sum and one set of moments. With a direct input-side gradient of two and output-side gradient of three on one entry, Adam sees five once. Two optimizer steps would also advance the history twice. When using the pinned MuSharedReadout with a nonsquare embedding, use its bias-free path or explicitly allocate a correctly sized vocabulary bias; that constructor assigns the shared weight after constructing an ordinary linear layer with the embedding's shape arguments. Its example disables decoder bias by default. For a tied model, independently zeroing its output matrix would also erase its lexical embeddings.

A zero *untied* readout gives uniform initial token probabilities if bias is zero. On the first step it can acquire a gradient when $h$ and the loss residual are nonzero, while the gradient from logits into $h$ vanishes on that step. A zero query projection gives equal attention scores among permitted keys. With a nonzero upstream gradient and distinct keys and values it can learn, while the score-path key gradient is initially zero. If the untied readout is also zero, the first step that sends this upstream gradient generally comes later. Zero query and output initialization are optional techniques for matching narrow-model initial behavior more closely to the wide limit. Zeroing all hidden weights could remove the mechanism needed to learn. At $d_h=64$, a compatible constant $c_{\rm att}=8$ gives a dot-product multiplier $1/8$. At $d_h=256$ it gives $1/32$, while standard inverse-square-root scaling would give $1/16$. The release example uses $\sqrt{\texttt{attn\_mult}}/d_h$ and the README illustrates $8/d_h$. If head width is fixed as head count grows, that contraction factor stays constant. [Expanded Appendices B and D](https://arxiv.org/pdf/2203.03466v2) · [Pinned readout](https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/mup/layer.py) · [Transformer example](https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/examples/Transformer/model.py#L450)

### 3. Check coordinates before investing in a sweep

Inputs are at least two widths, a fixed nonempty training batch, at least one seed, at least two forward observations per trajectory, predeclared module names and a family configuration. For each selected output use the same meaning and tensor positions across training steps within a width. The following portable check uses a copy of the batch on each update and disables stochastic augmentations/dropout for its paired change measurement; restore the production recipe when training. It records both the release statistic and the expanded paper's change statistic. The latter compares a tensor only with the *same width's* initialization. The package by default records ordinary train-mode outputs, seeds once per replicate, and labels the initial forward pass as one. Here $t$ counts completed updates, so initialization is $t=0$.

~~~text
COORDINATES(widths, seeds, batch, count, settings, description, names):
    for each seed and width:
        ready = PREPARE(family(width), description, settings, seed)
        if preparation failed: record failed trajectory; continue
        initial = empty map; history = empty
        for t in 0..count-1:
            observer(activations):
                for each named output and invocation in the declared order:
                    x = all entries at predeclared valid indices of that tensor
                    require nonempty indices, all selected entries finite and aligned
                    if t == 0: initial[name,invocation] = (indices, shape, detached copy of x)
                    ids0, shape0, baseline = initial[name,invocation]
                    require ids0 and shape0 match the current selection and all baseline entries are finite
                    diff = x - baseline
                    statistics = mean(abs(x)), sqrt(mean((diff-mean(diff))^2))
                    if diff or either statistic is nonfinite: return observer failure
                    save both statistics, preserving the full set of declared coordinates
                return rows tagged by seed, width, t, name and invocation
            outcome = UPDATE(ready, fixed_batch, schedule, observer)
            if outcome failed: record failed trajectory and completed prefix; break
            append outcome.observation to history
        record per-seed trajectory and completion status
    summarize each width/time/module/invocation only across complete scheduled repeats
    return per-run statuses and records; flag missing or nonfinite summaries as unavailable
~~~

For a tensor $(1,-1)$ that becomes $(3,-1)$ on replay of the same input, the release-style mean absolute activation changes from one to two. The change vector $(2,0)$ has population standard deviation one. If a declared coordinate becomes nonfinite, the observer fails the trajectory. Deleting that coordinate would silently change its denominator. Absolute activation size, standard deviation of change and norm of the full width-dependent vector answer different questions. A correctly zeroed readout has zero initial magnitude by design. Inspect later steps, output and internal logits, and input embeddings together. If only hidden outputs grow with width, inspect the marked input dimension of their weights and whether the scheduler preserved the hidden group rate. If embedding motion vanishes while output logits grow, lowering the sole global rate is a poor repair. Passing a few widths cannot establish correctness for omitted operations, long schedules or held-out accuracy. [Expanded Fig. 5 and Appendix D.1](https://arxiv.org/pdf/2203.03466v2) · [Pinned hook and caller](https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/mup/coord_check.py#L283)

### 4. Select proxy settings and train or resume the target

Inputs are a model family, base/delta specification, proxy and target widths, finite candidate configurations in fixed order, nonempty seed lists, strictly positive trial horizons, training batches, and independent nonempty validation and evaluation sets with valid labels. The stand-alone trial below chooses the smallest mean validation cross-entropy across complete proxy repeats, as a portable deterministic selection rule. Random search can generate candidates before the runs. Each candidate includes a base schedule, initialization constants and parameter multipliers. Benchmark-specific choices such as the authors' GPT manual selection from the landscape should be recorded as such. The validation rule weights examples or tokens by count over the entire set. It does not weight differently sized minibatches equally. Inference uses FORWARD with training-only randomness disabled. The supplied rate schedule returns a separate base rate for each original group before UPDATE applies the width factor. If changing duration, explicitly carry the schedule family and its horizon convention, for example linear decay to zero over the new horizon with a declared warmup fraction. Record any change in warmup measured in steps.

~~~text
SCORE(model, evaluation_samples):
    run FORWARD in deterministic evaluation mode for each evaluation batch without state changes
    if a forward failed: return evaluation failure with its diagnostic before reading logits
    accumulate cross-entropy sum and count on valid prediction positions
    if evaluation failed, count == 0 or any sum or resulting mean is nonfinite: return failed
    return sum/count

FIT(width, description, cfg, seed, horizon, optional_same_run_checkpoint):
    ready = PREPARE(family(width), description, cfg, seed, optional_same_run_checkpoint)
    if preparation or checkpoint validation failed, or committed step exceeds horizon:
        return failed(reason, incurred cost) without a successful model
    while ready.step < horizon:
        read next batch at committed position without advancing the committed cursor
        if unavailable: return incomplete(last committed state, incurred cost)
        if UPDATE(ready, batch, cfg.schedule_for(horizon), none) failed:
            return failed(reason, last committed state, incurred cost)
    return success(model=immutable model at horizon, checkpoint=complete resumable state,
                   cost, status and training history)

TRANSFER(candidates, proxy, target, proxy_seeds, target_seed, settings):
    validate nonempty candidate/seed lists, split support, horizon and family metadata
    description = DESCRIBE(base, delta); if invalid: return failed
    for cfg in candidate order, s in proxy_seeds:
        run = FIT(proxy, description, cfg, s, proxy_horizon, none)
        store cfg, seed, cost, status and SCORE(run.model, validation) if successful
    eligible = configs with finite successful scores for every scheduled proxy seed
    compute finite mean across seeds for each eligible config; exclude invalid means
    if none remain: return failed selection and all proxy records
    winner = first config achieving the smallest eligible mean
    target_description = DESCRIBE(target-topology base spec, target-topology delta spec)
    require matching reference widths and family rules for corresponding parameter roles
    saved = optional checkpoint of this exact target training run, otherwise none
    require a supplied checkpoint matches width, chosen cfg, architecture, horizon,
        schedule, data identity/order, optimizer group order, precision and resume position
    if target description or checkpoint identity is invalid: return winner, proxy records and failure
    target_run = FIT(target, target_description, winner, target_seed, target_horizon, saved)
    if target training failed or incomplete: return winner, proxy records and target status
    score = SCORE(target_run.model, evaluation)
    return winner, proxy records, target checkpoint, held-out score or evaluation failure
~~~

If candidate A validates at losses $(1.5,2.0)$ and B at $(1.75,1.75)$ on two scheduled proxy seeds, their means tie and the fixed candidate order selects A. If A's second run failed, B is the only eligible choice. Suppose A uses hidden Adam base rate 0.004 and the target hidden fan-in quadruples. The target update uses 0.001 on that matrix while retaining 0.004 on its embedding. The target training starts with fresh random weights and moments unless resuming its own interrupted run. A successfully trained target checkpoint remains usable if a subsequent evaluation fails. A resume restores the previous rate schedule position. A saved model at the requested horizon with a negative or nonfinite Adam second moment fails preparation even if its forward logits are finite. No step or score from that resumed job can enter selection or be published as a successful checkpoint. If the target's evaluation is inspected to change the winner, report the new procedure and its target tuning cost. [Conference Algorithm 1 and §6](https://proceedings.neurips.cc/paper/2021/file/8df7c2e3c3c3be098ef7b382bd2c37ba-Paper.pdf) · [Pinned example, restore and optimizer construction](https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/examples/Transformer/main.py#L342)

### 5. Diagnose a wide-model failure at small width

Inputs are a fixed, inexpensive diagnostic width, a list of simulated wide shapes from the same family, their actual parameterization and failure-inducing settings, a common nonempty training batch or ordered stream, seed list, finite update budget, and named observables such as attention scores, logits and embeddings. Here the wide references use standard parametrization. To reproduce the conference supplement's construction, anchor a separate $\mu$P family at each simulated wide shape so its base-width model agrees with that reference in initialization, native optimizer rates and forward constants. A change of coordinates can require an explicit constant even when width ratios equal one.

~~~text
REVERSE_DIAGNOSE(cheap_width, simulated_widths, bad_settings, seeds, horizon):
    for each simulated width W and its actual wide reference:
        set base shape to family(W) and make a delta changing every intended width axis
        D = DESCRIBE(base, delta)
        if D failed: record invalid reference and continue without constructing a model
        define base tensor standard deviations, optimizer rates and readout constants
            equal to that wide reference in the chosen stored parameter coordinates
        for standard dot-product attention, set c_att = sqrt(reference_head_dim)
            times the reference's constant so base attention scores match
        if sharing, activation, initialization or forward paths cannot match: record unsupported; continue
        for each seed:
            ready = PREPARE(family(cheap_width), D, mapped_base_settings, seed)
            if preparation failed: record failed setup; continue
            for each of horizon ordered diagnostic batches:
                monitor finite per-module activation sizes and extrema on the UPDATE forward
                result = UPDATE(ready, batch, mapped schedule, monitor)
                if result failed:
                    record its separate failure diagnostic under reference, seed and attempted step
                    retain last committed state and completed-step history; stop this run
                otherwise append the returned observation and loss to completed-step history
            record completion or short-stream status for this seed
    return per-reference, per-seed loss and activation traces with failure statuses
~~~

For a simulated width of 1,024 and diagnostic width of 256, the hidden fan-in ratio is $1/4$. Adam uses four times the *wide base rate* on cheap hidden matrices. Treating 256 as the base instead would reuse the unscaled rate and simulate a different reference. For example, a nonfinite permitted attention score at layer three, head two, produces a failure tagged with that score location before softmax. The observer contributes no measurements for the rejected step. Earlier committed state and observations remain intact. The published example reproduced attention-logit blowup in a narrow WikiText-2 transformer. This gives a reproducible location to inspect. A failure to reproduce a wide instability can also reflect precision, distributed execution, data order or a proxy too small to follow the same dynamics. [Conference supplement K, Figure 21](https://proceedings.neurips.cc/paper_files/paper/2021/file/8df7c2e3c3c3be098ef7b382bd2c37ba-Supplemental.pdf)

## Use and adapt the method

For image classification, grow channel axes while preserving spatial kernel shape, input channels and classes. For sequence models, decide whether width changes head count, head dimension, feedforward width, or several of them. Use actual per-head contraction size in attention and input fan-in in each optimizer group. Preserve tokenizer, objective, masks, normalization placement, batch-loss denominator, and data/augmentation policy across the comparison. A vocabulary change introduces new output categories, changed token frequencies and potentially a different sequence length distribution. Marking the vocabulary as a growing hidden axis would change both the meaning and cost of the problem. A new architecture or task warrants a new proxy and its own selection evidence.

Per-step compute must include both the forward and backward passes, optimizer work, validation and failed trials. An MLP-like stack of $D$ dense width-$n$ blocks costs order $DBSn^2$ multiply-adds per forward for batch $B$ and sequence length $S$. Attention additionally costs order $DBS^2n$, and a full vocabulary projection costs order $BSnV$ for vocabulary size $V$. Activation memory, optimizer-state storage and hardware utilization vary with these terms. Coordinate checking stores only scalar summaries per named output unless changes from initialization are requested; the latter also require copies of the selected baseline activations per active trajectory. Inference uses the same attention/readout scales with no optimizer or width-comparison work.

## Specific limits and candidate improvement

A single proxy can choose an unstable winner when candidate scores are close or when activation saturation changes with small width. A narrowly scoped alternative is to shortlist on the cheap proxy, rerank on one intermediate width, and still run only one target. The added computation is explicit. This changes the paper's one-proxy selection rule. The comparison of equal-candidate and equal-compute budgets in conference Figure 5 motivates testing whether a better width estimate is worth fewer cheap trials.

Inputs are the same declared training/evaluation protocol as TRANSFER, a fresh intermediate width strictly between proxy and target, an intermediate training horizon and seed list, a positive shortlist length $K$, and a predetermined total budget measured in the same units for both policies. For this budgeted proposal, supply fixed conservative upper bounds on work for each fit and each scoring pass, covering all scheduled batches, maximum allowed shapes, and associated setup. Use a declared operation-count convention; a wall-clock estimate alone is insufficient to enforce this cap. A candidate's proxy record consists of its complete seed scores and finite aggregate on proxy validation. The second stage uses the same validation population and metric; all target decisions precede evaluation. The direct one-proxy control may spend the corresponding second-stage budget on additional cheap candidates. The inspected intermediate settings, selection, cost estimates and any actual failed runs count toward this method.

~~~text
TWO_PROXY(candidates, K, widths, costs, budget):
    create ledger keyed by stage, candidate and seed; start every entry as unrun
    every attempted fit or score records its actual cost and its success/failed/incomplete
        status before any selection or return; return the whole ledger on every exit
    plan one FIT and one validation SCORE for every proxy candidate and seed
    reserve one intermediate FIT and one validation SCORE per shortlisted config and seed
        using the most expensive possible shortlist of up to K eligible candidates
    include one target FIT and one complete target held-out SCORE, using the largest
        combined bound over all possible winners, plus any shared setup charged once
    if the sum of these upper bounds exceeds budget: return infeasible, ledger
    before every fit or score enforce its reserved work cap; if it cannot be honored,
        return budget failure and ledger without starting the next unit of work
    for each width, build its matching description with DESCRIBE in the same base units
    if any description fails: return invalid setup, ledger
    fit all candidate/seed pairs at proxy width using FIT and its description
    only call SCORE(run.model, validation) for successful FIT results
    exclude failed/incomplete fits, unsuccessful scores and nonfinite results
    rank configurations with all required finite scores by finite mean, then original order
    choose first min(K, number eligible); if empty: return failed proxy selection, ledger
    for each shortlisted cfg and intermediate seed:
        use FIT with the intermediate description and horizon
        only call SCORE(run.model, validation) after success; record all other statuses
        preserve completion, cost and score for every scheduled repeat
    rank candidates with every intermediate repeat valid by finite mean, then original order
    if no eligible candidate: return failed intermediate selection, ledger
    winner = first config in the ranked intermediate list
    target_run = FIT(target, target_description, winner, target_seed,
                     target_horizon, none)
    if target_run failed or incomplete: return winner, its status, ledger
    score = SCORE(target_run.model, evaluation); record success or evaluation failure
    return winner, stage rankings, target_run.checkpoint, score/status and ledger
~~~

For $K=2$ suppose A and B rank first and second at the proxy and B wins at the middle width. The target is trained once with B; A's proxy checkpoint is never widened. With $K=1$ the added run can screen for failure but cannot change the winner. For one candidate and seed, let proxy fit/score and intermediate fit/score each cost $1+1$, then let the target fit cost 3 and its held-out score cost 1. The reservation is 8 and a budget of 7 rejects the plan before any fit. Compare held-out loss at equal total cost including all fits, validation passes and the final held-out score under the same accounting for both policies. Use repeated independent searches, the same deployment horizon and the same target evaluation examples. Reject the extra stage if its per-search cost or target-loss distribution is worse than allocating that budget to more narrow candidates. The second-stage ranking can still reward an intermediate-only effect. This is an untested proposal. [Conference Figure 5](https://proceedings.neurips.cc/paper/2021/file/8df7c2e3c3c3be098ef7b382bd2c37ba-Paper.pdf)

## Remaining gaps and sources

The public package establishes the base-shape, optimizer, attention and readout conventions. Its example is a small training program; the full private GPT-3 trainer, all run logs and the missing matched FP32/position/schedule controls are unavailable here. The final report distinguishes numerical checks from reproducing the original training and from measured benefit. Sources and figure record

## Review status

Independent final review and manuscript fingerprint
