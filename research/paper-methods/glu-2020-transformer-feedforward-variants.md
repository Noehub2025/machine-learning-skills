# Gated linear units in Transformer feed-forward networks

In Noam Shazeer's 2020 study, a Transformer assigned higher probability to the missing tokens, on average in log space, when two learned views of each token multiplied one another inside the feed-forward network (FFN). At the same dense weight count, a Gaussian error linear unit gate (GEGLU) lowered held-out log-perplexity from 1.677 to 1.633. A Swish gate (SwiGLU) reached 1.636. Different gates led on different downstream measures. The paper gives a reason to try a narrower, gated FFN and a baseline against which to test it. It provides little evidence for choosing between the two smooth gates in a new model. [Shazeer, §§2–3 and Tables 1–4](https://arxiv.org/pdf/2002.05202v1)

## From activation to multiplication

The original Transformer applies the same two affine transformations to every position separately. With a row vector $x$, its output is $\operatorname{ReLU}(xW+b)O+c$, where the rectified linear unit (ReLU) clamps negative entries to zero. Shazeer's Text-to-Text Transfer Transformer (T5) baseline removes both biases. Its ungated alternatives replace ReLU with the Gaussian error linear unit (GELU) or Swish. Dauphin and colleagues had multiplied a linear convolution by a second, sigmoid-activated convolution at each position. Shazeer imports that product into the position-wise FFN, varies the function on one branch, and restores model width with an output projection. Attention still supplies context across positions. The product itself reads only the current row. [Transformer §3.3](https://arxiv.org/pdf/1706.03762) · [Gated convolution §2, Eq. 1](https://proceedings.mlr.press/v70/dauphin17a.html) · [Shazeer, Eqs. 1–6](https://arxiv.org/pdf/2002.05202v1)

Let $D$ be the model width, $H$ the ungated hidden width and $G$ the gated hidden width. For the gated version, $W,V\in\mathbb R^{D\times G}$ and $O\in\mathbb R^{G\times D}$. Define $a=xW$ and $v=xV$. For each hidden channel $j$, multiply $f(a_j)$ by $v_j$, then mix the resulting channels with $O$. For the ungated version, $W\in\mathbb R^{D\times H}$ and $O\in\mathbb R^{H\times D}$. The names below specify the exact analytical versions. The paper's general GLU definitions allow branch biases and a Swish slope $\beta$. Its tested FFNs omit all FFN biases and fix $\beta=1$. [Eqs. 2–6](https://arxiv.org/pdf/2002.05202v1#page=2)

| Family | Hidden feature before dropout and output projection |
| --- | --- |
| Ungated ReLU, GELU, Swish | Respectively $\max(a,0)$, $a\Phi(a)$, or $a\sigma(a)$ |
| Gated linear unit (GLU) | $\sigma(a)\odot v$ |
| Bilinear | $a\odot v$ |
| ReLU-gated linear unit (ReGLU) | $\max(a,0)\odot v$ |
| GELU-gated linear unit (GEGLU) | $(a\Phi(a))\odot v$ |
| Swish-gated linear unit (SwiGLU) | $(a\sigma(a))\odot v$ |

Here $\sigma$ is the logistic sigmoid, $\Phi$ the standard normal cumulative distribution function and $\odot$ pointwise multiplication. Only the sigmoid gate is confined to $(0,1)$. A bilinear feature is quadratic in the input when the same row feeds both branches. A value branch can flip the sign of a positive activated feature. The second projection in Eq. 6 stays linear. Activating it changes the magnitude and may change the sign. Multiplying two different positions would introduce a dependency on another token.

**Width and cost.** A bias-free ungated block has $2DH$ learned scalars. A gated block has $3DG$. These counts also give the dense multiply-accumulates per position for the forward pass. Set $G=2H/3$ for exact equality when this is an allowed integer. The paper uses $D=768$, $H=3072$ and $G=2048$, or 4,718,592 dense weights per FFN in either case. When a kernel requires multiples of $q$, compare the two positive multiples bracketing $2H/3$ and minimize the absolute mismatch, choosing the smaller width on a tie. If the lower one is zero, take $q$. Report the resulting ratio $3G/(2H)$. For $H=1000$ and $q=64$, the nearest is $G=640$ and the ratio is 0.96. An absolute cost ceiling may rule out the higher multiple even when it is closer. The matched formula assumes equal input and output widths and excludes biases. [Shazeer, §3.1](https://arxiv.org/pdf/2002.05202v1#page=2)

## Implement the token operation

The following pseudocode operates on rows of shape $[B,L,D]$, where $B$ counts examples and $L$ counts token positions. Every matrix multiplication contracts the final axis. Each FFN owns separate matrices; all its positions share them. A host supplies normalized input, padding and attention masks, the residual stream, the rest of the model and the optimizer. The pinned Mesh TensorFlow implementation exposes the FFN as `DenseReluDense.call` and orders each factor by its position in `dense_product`'s activation list. Its `gelu` uses the hyperbolic tangent approximation below. Choosing the paper's mathematical GELU versus the released approximation changes numerical and gradient parity. A March 2020 configuration from the later T5 1.1 release explicitly selects `["gelu", "linear"]` and 2,048 hidden units. It also changes embedding/output sharing. No public job manifest tying all eight 2020 rows to exact training binaries or seeds was identified. [Shazeer's January 2020 change](https://github.com/tensorflow/mesh/commit/9ae4bd2ec187c5e6a3bbfd160d0c45d96e0d86b5) · [February 2020 FFN](https://github.com/tensorflow/mesh/blob/c340f6ca971bb6426d56a9606534ecd68ce9a72f/mesh_tensorflow/transformer/transformer_layers.py#L35-L73) · [Activation functions](https://github.com/tensorflow/mesh/blob/c340f6ca971bb6426d56a9606534ecd68ce9a72f/mesh_tensorflow/ops.py#L1741-L1758) · [Later T5 configuration](https://github.com/google-research/text-to-text-transfer-transformer/blob/a9a4c85a6368a9ad8c8b52eefa1564487c92bbee/t5/models/gin/models/t5.1.1.base.gin)

~~~text
# kind is ReLU, GELU, Swish, GLU, Bilinear, ReGLU, GEGLU or SwiGLU.
# All tensors and projections below retain their original batch and position order.
# state.layout is separate or packed. O is the output map. For a gated FFN,
# G = number of rows of O; its input maps are separate W,V or packed_WV.
function ffn(x, state, kind, gelu_mode, training, hidden_rate):
    gated = kind in {GLU, Bilinear, ReGLU, GEGLU, SwiGLU}
    if gated and state.layout == packed:
        z = x @ state.packed_WV         # export by concatenating W then V along columns
        a = z[..., 0:G]
        v = z[..., G:2*G]              # zero-based, end-exclusive slices
    else:
        a = x @ state.W
        if gated: v = x @ state.V
    if kind in {ReLU, ReGLU}:          h = maximum(a, 0)
    if kind in {GELU, GEGLU}:
        if gelu_mode == exact:         h = a * normal_cdf(a)
        if gelu_mode == mesh:          h = 0.5*a*(1+tanh(sqrt(2/pi)*(a+0.044715*a^3)))
    if kind in {Swish, SwiGLU}:        h = a * stable_sigmoid(a)
    if kind == GLU:                    h = stable_sigmoid(a)
    if kind == Bilinear:               h = a
    if gated:
        h = h * v                     # element by element
    return length_shared_dropout(h, hidden_rate, training) @ state.O

function length_shared_dropout(h, p, training):
    require 0 <= p < 1
    if not training or p == 0: return h
    keep = independent_Bernoulli(1-p, shape=[batch_size(h), 1, last_width(h)])
    return h * keep / (1-p)           # broadcast over sequence length
~~~

Apply hidden dropout once after the product. Separate masks on both branches would square the probability of retaining a channel. The host applies its own output dropout before adding the residual. In the historical code both masks broadcast over sequence positions; an incremental inference call samples neither. When packing both input projections into one matrix, concatenate $[W\;V]$ along the output axis and split the projected tensor at $G$. Store which slice receives the activation. Multiplication commutes after activation, but moving the activation to another learned slice changes the function. For a forward-equivalent import, copy the output matrix, normalization and numerical activation mode as well. Preserve separate optimizer states for the two logical matrices when resuming, especially with factored second moments; a new optimizer on the packed matrix can produce different updates. [Dense product and parameter names](https://github.com/tensorflow/mesh/blob/c340f6ca971bb6426d56a9606534ecd68ce9a72f/mesh_tensorflow/layers.py#L115-L156) · [Historical residual and normalization](https://github.com/tensorflow/mesh/blob/c340f6ca971bb6426d56a9606534ecd68ce9a72f/mesh_tensorflow/transformer/transformer.py#L313-L375)

**Backward pass.** Flatten positions and examples to rows of $X$ for this derivation. Let $A=XW$, $P=XV$, $F=f(A)$, and $M$ be the broadcast dropout mask divided by its keep probability, or ones in evaluation. Write $U=M\odot F\odot P$. For an upstream derivative $E$ of the loss with respect to $UO$, the product's derivative is $Q=(EO^\top)\odot M$. The weight and input derivatives are

$$
\begin{aligned}
\nabla_O &= U^\top E, &
\nabla_W &= X^\top\bigl(Q\odot P\odot f'(A)\bigr), &
\nabla_V &= X^\top(Q\odot F),\\
\nabla_X &= (Q\odot P\odot f'(A))W^\top + (Q\odot F)V^\top .
\end{aligned}
$$

The matrix products for weights sum over examples and positions. Use the derivative of the activation actually evaluated; take the usual zero subgradient at the ReLU kink. Gradients from both branches meet at the input and the surrounding residual adds its own path. These are dense computations even when a particular gate is zero. Matching the forward matrix work also matches leading dense work to compute both weight and input gradients when all weights train. Elementwise kernels, saved activations, optimizer state shapes, communication and memory traffic can still differ.

## Connect the block to learning and prediction

The historical host uses pre-normalization by the root mean square over each token's $D$ channels, with a learned gain. In this example the host supplies already implemented attention, embeddings, vocabulary projection and task data. `encoder` and `decoder` run their original attention sublayers and call the supplied `ffn_slot` after them at each original FFN location. They preserve the original layer order, masking, final normalization and parameters. Training uses teacher-forced decoder inputs shifted right; prediction uses only previously selected tokens. The example below uses ordinary token cross-entropy and greedy generation to specify the interfaces. The Mesh host can smooth targets, add a training-only log-partition penalty and divide by the allocated target size. The exact historical job settings and decoding policy are unavailable. [Historical layer stack](https://github.com/tensorflow/mesh/blob/c340f6ca971bb6426d56a9606534ecd68ce9a72f/mesh_tensorflow/transformer/transformer.py#L298-L375) · [T5 host and denoising, §§2–3](https://www.jmlr.org/papers/v21/20-074.html)

~~~text
# x is the residual stream just after attention. valid is [B,L], false for padding.
# Preserve the existing norm_gain (a real vector of length D) and positive epsilon.
# branch may be the ffn above or the migration rule below. rng is the host's
# stream for dropout; successive masks are fresh, and replay uses saved masks.
function ffn_slot(x, valid, layer, branch, training):
    r = where(valid[...,None], x, 0)
    n = layer.norm_gain * r / sqrt(mean(r*r, axis=last, keepdims=true) + layer.epsilon)
    y = branch(layer, n, training)
    return x + length_shared_dropout(y, layer.output_rate, training)

# Host encoder/decoder accept an FFN slot callback with this signature.
# plain_branch applies ffn using each layer's own weights, kind, GELU mode and rate.
function plain_branch(layer, n, training):
    return ffn(n, layer.ffn, layer.kind, layer.gelu_mode, training, layer.hidden_rate)

# source_valid and target_valid describe positions, independently of the input token IDs.
# target_keep selects supervised positions and must be a subset of target_valid.
function train_batch(host, source, source_valid, target, target_valid, target_keep,
                     branch, trainable, opt):
    require all(not target_keep or target_valid)      # elementwise logical implication
    if sum(target_keep) == 0: return SKIP                     # no update or schedule step
    enc = host.encoder(source, valid=source_valid, slot=ffn_slot, branch=branch, training=true)
    inp = concat([host.start_id] per example, target[:, :-1], axis=length)
    dec = host.decoder(inp, valid=target_valid, memory=enc, memory_valid=source_valid,
                       slot=ffn_slot, branch=branch, causal=true, training=true)
    logits = host.vocabulary_projection(dec)
    rows = logits[target_keep]                                # [valid target count, vocab]
    ref = target[target_keep]                        # same row order as rows
    logs = log_softmax(rows, axis=vocabulary)
    loss = -sum(logs[i,ref[i]] for i in 0..len(ref)-1) / len(ref)
    grads = differentiate(loss, trainable)                    # shared weights listed once
    next_weights, next_opt = proposed_optimizer_step(trainable, opt, grads)
    if any_nonfinite(loss, grads, next_weights, next_opt): return REJECT
    commit(next_weights, next_opt)                            # step & schedule advance together
    return loss

# One unpadded source of shape [1,S], max_new >= 0; all generated tokens belong to it.
function generate(host, source, max_new, branch):
    source_valid = all_true(shape(source))
    enc = host.encoder(source, valid=source_valid, slot=ffn_slot, branch=branch, training=false)
    prefix = [host.start_id]
    for k in 1..max_new:
        # Include the start even when its ID equals the padding ID.
        ids = add_batch_axis(prefix)                  # [1,len(prefix)]
        dec = host.decoder(ids, valid=all_true(shape(ids)), memory=enc, memory_valid=source_valid,
                           slot=ffn_slot, branch=branch, causal=true, training=false)
        scores = host.vocabulary_projection(dec[0,len(prefix)-1,:])
        require all_finite(scores)
        token = lowest_id_attaining_maximum(scores)
        if token == host.end_id: break
        append(prefix, token)
    return prefix[1:]                                         # omit start and end
~~~

The padding and segment masks on both sides come from the host. A packed host must reset the shifted decoder inputs at each segment start and restrict self- and cross-attention to the matching segment; the training caller above assumes one example per row. Output masking follows the host at its stack exit. The FFN keeps no history for the next token. Inference can reuse the host's attention cache with an unchanged model; rebuild that cache after changing the weights. The uncached loop specifies the same inputs without a cache interface. To reproduce the paper's fine-tuning choice, exclude embedding matrices from the optimizer, including any tied output view of the same parameter. A frozen embedding can still pass gradients into trainable layers.

**An order-sensitive check.** At one valid position let the normalized row be $[1]$, the two scalar projections $W=-1$ and $V=2$, and $O=3$. With ReGLU and no dropout the branch returns zero. Exchanging the activation and value branches gives $-6$. For a residual of 1, sending the result to the next layer therefore gives 1 or $-5$. For a two-token vocabulary with scores $[s,0]$ from that residual $s$, the two implementations select different tokens. In the correct branch here the ReLU derivative is zero, so no first-order signal reaches its FFN matrices from that row. With Bilinear on the same input the output is $-6$; a unit upstream derivative gives $\nabla_W=6$, $\nabla_V=-3$ and $\nabla_O=-2$. Summing over token positions would mix positions within an example. Mixing across the batch axis would let another example change this prediction.

## What the experiments establish

The supplied five-page paper contains no architecture or result figures. Equations 1–6 specify the branches. Table 1 groups three single-branch controls above five gated variants. Four short runs per architecture supply inter-run variation; the long-run column supplies one value per architecture. At 65,536 updates, GEGLU scored 1.942 (0.004), SwiGLU 1.944 (0.010) and ReLU 1.997 (0.005) on held-out log-perplexity, where lower is better. At 524,288 steps the ungated ReLU, GELU and Swish scored 1.677, 1.679 and 1.683. GLU, Bilinear, ReGLU, GEGLU and SwiGLU scored 1.663, 1.648, 1.645, 1.633 and 1.636 respectively. The smooth single-branch controls did not reproduce the long-run improvement. Bilinear already improved on all three. This supports testing the product and the activation as separate choices. How much of the gain comes from feature interactions, gradient behavior, or redistributing the same weights into fewer channels remains open. [§§3.1–3.2, Table 1](https://arxiv.org/pdf/2002.05202v1#page=2)

The encoder and decoder each had 12 layers, with 12 attention heads of width 64. Pretraining used span corruption on the Colossal Clean Crawled Corpus (C4). The corrupted text contains placeholders for missing spans. The target lists the corresponding identifiers and missing text in order, followed by a final sentinel in the T5 example. Each batch had 128 examples with 512 input and 114 target tokens. The runs used Adafactor, an inverse-square-root learning-rate schedule, linear decay over the final 10% of steps and zero pretraining dropout. The paper gives about 0.15 seconds per training step on a 32-core second-generation Tensor Processing Unit cluster. It gives no per-variant timing breakdown. Held-out log-perplexity concerns prediction of the missing spans under this tokenization and objective. [Shazeer, §3.2 and footnote 2](https://arxiv.org/pdf/2002.05202v1#page=3) · [Raffel et al., §3.1.4](https://www.jmlr.org/papers/volume21/20-074/20-074.pdf)

Fine-tuning used a single 131,072-step run for each long-trained model. Tasks were sampled in proportion to their numbers of examples. The learning rate was 0.001, the input batch contained about 65,536 tokens, embeddings were fixed, and dropout was 0.1 on FFN hidden features, layer outputs and attention weights. Each task was scored at its best recorded development checkpoint. Those scores need not come from the same checkpoint. The General Language Understanding Evaluation (GLUE) average rose from 83.80 for ReLU to 84.67 for ReGLU. On SuperGLUE, SwiGLU led with 74.56 against 72.76. On the Stanford Question Answering Dataset (SQuAD) v1.1, Bilinear led on exact match (83.82) and ReGLU on token-overlap F1 (91.18); ReLU scored 83.18 and 90.87. The sigmoid GLU scored below ReLU on both SQuAD measures. Historical T5 standard deviations at the bottom of Tables 2–4 belong to Raffel et al.'s other runs. Their use of separate task fine-tunes and pretraining dropout complicates the original author's attribution of that historical difference to dropout. [§3.3, Tables 2–4 and footnote 3](https://arxiv.org/pdf/2002.05202v1#page=3)

A later study by Narang and colleagues included both transfer learning and supervised translation. At 223 million parameters and a reported 11.1 trillion operations, its Table 1 gives final denoising losses of 1.838 for the baseline, 1.792 for GEGLU and 1.789 for SwiGLU. The corresponding measured pretraining rates were 3.50, 3.55 and 3.53 steps per second on their hardware. This extends the task evidence, with substantial overlap in project code and authors. LLaMA later used SwiGLU in a decoder-only language model alongside other changes. Its full-model comparisons show the design can be used at scale; they do not isolate the effect of its gate. [Narang et al., §3, Table 1](https://aclanthology.org/2021.emnlp-main.465.pdf) · [LLaMA, §2.2](https://arxiv.org/html/2302.13971v1#S2.SS2)

## Change an existing model

**Choose what to reuse.** A fresh encoder–decoder can replace the FFN at every corresponding position and train all projections from scratch. A decoder-only model can use exactly the same row operation on the state after masked attention. An image patch encoder can gate the channels of each contextualized patch, provided its residual width and normalization are preserved. That is a proposed transfer; the text benchmarks do not measure vision accuracy. A token mixer that must see the neighbors of an isolated row cannot be replaced by this FFN alone. Two inputs with identical local features and different neighboring rows produce identical FFN outputs at that row. An attention or spatial mixing path must supply the missing context.

A pretrained ReLU FFN with width $H$ does not supply the narrower $W,V,O$ needed by a gated FFN. Copying a subset of its hidden channels discards the others, and the new value branch changes even the retained function. For a pretrained host where conversion shock matters, the following **proposed transition** keeps the old FFNs frozen and gradually replaces their outputs. This costs more during the transition. Each old branch disappears from the deployment model. If starting from fresh random weights, train the desired architecture directly and avoid that extra work.

~~~text
# Use a copy of an existing, shape-compatible pretrained host with finite weights.
# K >= 1 is the number of successful transition updates chosen before the comparison.
# Per old slot, preserve its full function including any existing biases or hidden dropout.
# Normalization, residual, embedding/head tying, masks, and output dropout belong to the host.
# Choose candidate_gelu_mode in {exact, mesh}, candidate_hidden_rate in [0,1).
# For a matched recipe, copy the host's intended hidden dropout rate for the stage.
# All non-FFN parameters, including normalization and any tied matrices, keep their identities.
function prepare_transition(host, width_G, kind, K, seed, candidate_gelu_mode, candidate_hidden_rate):
    require width_G > 0 and K >= 1 and kind in {GLU, Bilinear, ReGLU, GEGLU, SwiGLU}
    gen = seeded_random_stream(seed)                 # one advancing stream for the entire copy
    for layer in host.ffn_slots:
        layer.old = frozen_copy(layer.ffn_with_its_original_forward)
        layer.new.layout = separate
        layer.new.W = gen.uniform(-sqrt(3/D), sqrt(3/D), [D,width_G])
        layer.new.V = gen.uniform(-sqrt(3/D), sqrt(3/D), [D,width_G])
        layer.new.O = gen.uniform(-sqrt(3/width_G), sqrt(3/width_G), [width_G,D])
        layer.new_gelu_mode = candidate_gelu_mode
        layer.new_hidden_rate = candidate_hidden_rate
        layer.new_kind = kind                         # one of the five gated kinds
    # Only new matrices train in this transition. All other host weights stay frozen.
    opt = fresh_optimizer_for_all_new_matrices()      # no old moments or old weight decay
    return host, opt, successful=0, K

function blended(layer, n, training, alpha):
    if alpha == 0: return layer.old(n, training)      # do not draw a new-branch mask
    candidate = ffn(n, layer.new, layer.new_kind, layer.new_gelu_mode, training, layer.new_hidden_rate)
    if alpha == 1: return candidate
    return (1-alpha)*layer.old(n, training) + alpha*candidate

function transition_update(state, batch):
    require state.successful < state.K
    alpha = (state.successful + 1) / state.K
    callback = (layer,n,training) -> blended(layer,n,training,alpha)
    result = train_batch(state.host, batch.source, batch.source_valid, batch.target,
                         batch.target_valid, batch.keep, callback, all_new_matrices, state.opt)
    if result is a committed loss: state.successful += 1   # checkpoint both together
    return result                                    # skip/reject preserves stage

function finish(state):
    require state.successful == state.K
    for layer in state.host.ffn_slots:
        install layer.new as layer.ffn and layer.new_kind as layer.kind
        layer.gelu_mode = layer.new_gelu_mode
        layer.hidden_rate = layer.new_hidden_rate
        remove layer.old and the temporary migration handles from this deployment copy
    return state.host                                # training/inference use plain_branch
~~~

The uniform initialization gives each input map independent draws with variance $1/D$ and the output map variance $1/G$; these are proposed settings, not recovered 2020 seeds. The February Mesh library defaults to a fan-in-scaled truncated normal unless configured otherwise. Independent nonzero weights avoid trapping a bilinear or smooth gated unit with both branches zero. A zero ReGLU gate can also have a zero derivative. Preserve the host's gain, epsilon, hidden/output dropout conventions and shared vocabulary map. A baseline that uses a different normalization or padding convention must keep its own original slot wrapper; the illustrative T5 wrapper applies to the documented host only. [Historical dense initializer](https://github.com/tensorflow/mesh/blob/c340f6ca971bb6426d56a9606534ecd68ce9a72f/mesh_tensorflow/layers.py#L169-L221)

At $\alpha=0$, compare the entire original and converted models in evaluation mode on the same inputs. They agree up to the host's numerical tolerance because every layer follows its original path. On the first training step, $\alpha=1/K$ multiplies the new branch's local upstream derivative. All three new projections can now receive a gradient when their inputs, activations and upstream derivatives permit; the old matrices receive no updates. Keep the frozen host operations differentiable with respect to their inputs so new matrices in earlier layers receive gradients. Freezing weights must suppress optimizer updates, including decoupled weight decay. At $\alpha=1$, compare the blended and standalone candidates on the same input with dropout off, including logits and next-token choices. Equality at this endpoint says nothing about agreement with the *original* model. Publish a checkpoint only after both the optimizer step and stage counter have advanced. Save the optimizer, counter, random and data-stream state plus both branches for exact training resume. For a retry on the same batch replay the same masks and positions; keep the last committed state until checks pass.

**Select against the decision you face.** For an architecture choice from scratch, first compare ReLU, its corresponding ungated smooth activation, Bilinear, and the target gate with common data order, seeds, tokens, optimization and parameter budgets. The original paper supplies one reasonable recipe for a similar T5 host. For checkpoint replacement, include the unmodified starting checkpoint, a continuation that trains the original FFNs with the rest frozen, and an immediate gated replacement trained over the same examples. At fixed settings the comparison answers what happens under today's recipe. Separately give each architecture the same tuning budget, compare the best validation results on a reserved evaluation split, and report both search and final training cost. Across seeds report variability and use one agreed checkpoint selection rule.

Choose the transition length $K$, optimizer and learning-rate schedule on held-out data. As a first comparison, keep the host optimizer family, peak rate, warmup and total token budget; give the new matrices fresh state. For a budget of $T$ successful updates, compare direct replacement ($K=1$) with a short transition such as $K=\max(1,\lfloor T/10\rfloor)$. This trial leaves about 90% of the budget to train at full strength. It is a proposed comparison for a host that shows a sharp loss increase after immediate replacement. Too many nearly closed-gate steps can leave the new layers undertrained. Track gradient norms and relative updates by matrix, loss at full strength and endpoint validation. If the first full-strength updates overshoot, compare a lower peak or longer warmup at fixed duration. If new weights barely move, compare a shorter ramp or longer full-strength training. Hold the decay rule and any weight-decay groups constant within each paired trial; if training continues after transition, retain the new matrices' moments and schedule position. Evaluate validation cost, peak training memory, inference prefill and per-token decode time on target shapes. Reject the transition if the extra branch work buys no improvement over immediate replacement or continuation at the relevant resource ceiling. Matched matrix counts cannot establish latency parity.

When separate projection launches dominate runtime, try packing the two input projections, keeping the slice map, activation and post-product dropout identical. Pack once for deployment; compare the separated and packed implementations on the same inputs including negative gates and multiple positions, then time both. Training fusion additionally requires equivalent gradients, random masks and optimizer grouping. The paper neither measures that optimization nor tests the proposed checkpoint transition. Failing one tuning search cannot identify a mathematical limitation of the gate.

## Sources and review

All examples in this study are analytical. No checkpoint conversion, training run or benchmark was executed.
