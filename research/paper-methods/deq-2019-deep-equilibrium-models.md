# Deep Equilibrium Models: learn the state that a shared layer leaves unchanged

## Conclusion and scope

Bai, Kolter and Koltun replace a stack of shared sequence layers with a numerical solve. Given the input, find a hidden sequence that one more application of the layer leaves unchanged. A second solve computes how the loss changes at that state. This removes the need to retain the entire stack for backpropagation. On WikiText-103, the 70-layer TrellisNet and its equilibrium counterpart reached test perplexities of 29.2 and 29.0. Their measured training memory, excluding word embeddings, was 24.7 and 3.3 GB. The equilibrium model took 2.40 times as long per training comparison. A memory-constrained model with time to solve is the case the evidence supports. [Bai et al., Tables 3–4](https://proceedings.neurips.cc/paper/2019/file/01386bd6d8e091c2ab4c7c7de644d37b-Paper.pdf)

The supplied paper is the 12-page 2019 conference version. The separate conference supplement contains proofs and practical observations. The implementation below reconstructs both published sequence updates and the shared forward and backward algorithms. It uses a plain vocabulary head, one solve per sequence and explicit failure handling to expose the complete caller. These choices differ from the released batched language-model training pipeline. Source inspection

## What changed

A finite TrellisNet already shares a causal convolution across depth, injects the input at every layer and applies gates to the convolution result. It returns the state after a chosen number of layers and trains by differentiating that sequence of operations. The universal Transformer also repeats attention and a feedforward block. The equilibrium Transformer adds input to the queries, keys and values at each application and uses relative positions and previous-segment memory. Both maps can run on all current time positions together. The repeated dimension is depth. A time position continues to represent the same token at each application. [TrellisNet, §3](https://openreview.net/pdf?id=HyeVtoRqtQ) · [DEQ, §§2–4](https://proceedings.neurips.cc/paper/2019/file/01386bd6d8e091c2ab4c7c7de644d37b-Paper.pdf)

For a fixed input $x$, a deep equilibrium model (DEQ) defines $z^*=f_\theta(z^*,x)$. Writing $g(z)=f_\theta(z,x)-z$ turns this into a zero of a function. The local derivative exists on a differentiable solution branch where $I-J$ is invertible, with $J=\partial f_\theta/\partial z$ at the root. With the column gradient $b=\partial L/\partial z^*$, solve $(I-J)^\top v=b$. The update to the layer receives $(\partial f_\theta/\partial\theta)^\top v$. This follows by differentiating the fixed-point equation. Any direct loss dependence on a parameter contributes its own derivative. A contraction gives a useful sufficient condition for direct iteration to converge. Invertibility alone guarantees neither global convergence nor a unique root. Calling the DEQ an infinite tied stack requires that the stack actually converges to this root. [DEQ, Eqs. 3–11](https://proceedings.neurips.cc/paper/2019/file/01386bd6d8e091c2ab4c7c7de644d37b-Paper.pdf) · [Conference supplement, A](https://proceedings.neurips.cc/paper_files/paper/2019/file/01386bd6d8e091c2ab4c7c7de644d37b-Supplemental.zip)

Recurrent backpropagation already differentiated a stable state's defining equation. Liao et al. applied vector–Jacobian products, a truncated Neumann expansion and conjugate gradients on the normal equations. The DEQ paper's contribution combines sequence-level equilibria, modern causal maps, a quasi-Newton root solver and large language-model experiments. A successful Broyden update uses the observed change in residual to enforce one secant condition on its inverse-derivative estimate. This can improve the next step without guaranteeing monotonic progress. The sequence architecture, numerical method and implicit differentiation have distinct origins. [Liao et al., §§3–4](https://proceedings.mlr.press/v80/liao18c/liao18c.pdf) · [DEQ, §§2–3](https://proceedings.neurips.cc/paper/2019/file/01386bd6d8e091c2ab4c7c7de644d37b-Paper.pdf)

The two capacity arguments have narrow implications. Two successive equilibria $a=f(a,x)$ and $c=h(c,a)$ have a joint fixed point of $(a,c)\mapsto(f(a,x),h(c,a))$. Read the $c$ coordinates to recover the second result. This uses the combined width and requires compatible solution branches. Separately, an ordinary finite network can use one block of hidden coordinates per original layer. Inject the input into the first block and connect each other block only to its predecessor, with its original weights, activation and bias. After as many applications as there were original layers, the last block recovers the output. Neither construction establishes equal cost, equal optimization behavior or equivalence at the original width. [Conference supplement, B–C, Eqs. 15–21](https://proceedings.neurips.cc/paper_files/paper/2019/file/01386bd6d8e091c2ab4c7c7de644d37b-Supplemental.zip)

## What the diagrams and comparisons establish

Figure 1a draws fixed-point iteration as a staircase to the intersection of the update curve and the identity. The green solver path targets the same point. Figure 1b draws the repeated layer, fixed history and input, and a backward path through the sequence of layers. The equilibrium panel retains the input and endpoint with no backward arrows through the solver trajectory. Solver workspace, vocabulary weights and optimizer state still occupy memory. [DEQ, Fig. 1, p. 6](https://proceedings.neurips.cc/paper/2019/file/01386bd6d8e091c2ab4c7c7de644d37b-Paper.pdf)

Figure 2 plots Broyden steps per sequence position against training epoch at length 150. The forward and backward curves generally rise, with fewer steps for the backward solve. Its right panel plots the residual norm on a log scale against function evaluations. At epoch 12, the explicit Transformer oscillates with a substantial residual while the DEQ approaches a small residual. Supplement Figure 4 shows different behavior across length-100–800 test samples. The tied TrellisNet residual eventually falls sharply while the tied Transformer curves continue to oscillate. The curves examine particular trained maps and samples. They do not isolate whether training changed conditioning or establish convergence on unseen inputs. [DEQ, Fig. 2, p. 8](https://proceedings.neurips.cc/paper/2019/file/01386bd6d8e091c2ab4c7c7de644d37b-Paper.pdf) · [Supplement, Fig. 4](https://proceedings.neurips.cc/paper_files/paper/2019/file/01386bd6d8e091c2ab4c7c7de644d37b-Supplemental.zip)

Figure 3 uses validation perplexity on its vertical axes. Looser forward tolerance initially has little effect, then perplexity rises sharply. Increasing the iteration cap initially helps and eventually has small marginal effects. The plot omits timing and variability across seeds. A tolerance and a hard cap are separate controls. Select both against a high-accuracy reference on held-out prefixes before accepting a cheaper inference setting. [DEQ, Fig. 3 and §5.2](https://proceedings.neurips.cc/paper/2019/file/01386bd6d8e091c2ab4c7c7de644d37b-Paper.pdf)

| Test and conditions | Observation reported by the authors | What remains open |
| --- | --- | --- |
| Synthetic copy, delay 400, 20,000 training and 2,000 test sequences | DEQ-Transformer loss $3.5\times 10^{-6}$, temporal convolution $2.7\times 10^{-5}$, long short-term memory network 0.0501. The first two use 14,000 and 16,000 parameters. | This tests delayed copying of 10 symbols after a cue. It does not measure word prediction. |
| Word-level Penn Treebank, 24M parameters for both TrellisNets | The 60-layer baseline with auxiliary supervision reached test perplexity 57.0 at 8.5 GB. DEQ reached 57.1 at 1.2 GB without intermediate losses. | No isolated benefit from equilibrium supervision or statistical separation of the perplexities. |
| WikiText-103, 180M parameters in both TrellisNets | The 70-layer model used 24.7 GB, or 5.2 GB with checkpointing. DEQ used 3.3 GB. | Checkpointing retains explicit-layer semantics and recovers much of the memory on this example. |
| WikiText-103, small Transformer, 138M total and 4.5M non-embedding parameters | Sixteen tied layers reached 34.9 test perplexity at 6.8 GB. DEQ reached 32.4 at 1.1 GB. In the 110M adaptive-embedding comparison the eighteen-layer model and DEQ reached 23.6 and 23.2 at 9.0 and 3.7 GB. | Matching total parameters leaves effective compute, solver accuracy, widths, training objective and tuning as possible explanations. |

Perplexity is the exponential of mean token negative log likelihood. Lower is better. The memory benchmark sets batch size 15 and sequence length 150, excludes word embeddings and differs from actual training configurations. Table 4 gives DEQ/explicit runtime ratios of 2.82 for training and 1.76 for inference against the 18-layer Transformer, and 2.40 and 1.64 against the 70-layer TrellisNet. To distinguish a better learned equilibrium from extra computation, hold the map, input injection, readout, data order, supervision and optimizer fixed. Compare a finite tied stack, the same stack with checkpointing and the DEQ, reporting both matched update counts and matched wall time. [DEQ, Tables 1–4](https://proceedings.neurips.cc/paper/2019/file/01386bd6d8e091c2ab4c7c7de644d37b-Paper.pdf) · [Supplement, F](https://proceedings.neurips.cc/paper_files/paper/2019/file/01386bd6d8e091c2ab4c7c7de644d37b-Supplemental.zip)

## Implement the two sequence maps

**Inputs and conventions.** Indices start at zero. Each sequence contains $T>0$ real tokens with embedding vectors $x[t]$. Strip batch padding before the solve. Initial examples have empty history. Each row retains its stream identity. A history comes only from earlier segments of the same stream. Each call below produces either the next *candidate state* at every time position or a root estimate. All right-hand sides in a map read the old state. Dot products and layer normalization use feature dimensions. Linear projections include a bias where the release does. The tutorial disables dropout by default. When enabled, each indicated mask consists of independent Bernoulli feature draws divided by their keep probability, sampled once per sequence/segment, broadcast across time, held fixed throughout both solves and set to one for evaluation. Default probabilities may all be zero. Freeze normalized effective weights for the duration of this forward/backward pair while retaining their derivative with respect to the underlying trainable parameters.

**Trellis map.** Use the release's kernel size two and dilation one. Per time step, $z=(h,c)$ has two width-$D$ vectors. $W_x[0],W_h[0]$ multiply the current value and index 1 multiplies its predecessor. Both output $4D$ gate inputs. The input projection is zero-padded at the start of the segment. The previous segment supplies one hidden/cell pair, zero for a new stream. $D_o$ is the readout width, with $1\le D_o\le D$. This code uses the last $D_o$ hidden channels, as in the release. [TrellisNetLSTMLayer.forward, DEQTrellisNet.forward and get_output](https://github.com/locuslab/deq/blob/3fba434e69cb5b153cc212171c7cf714c8e58fba/DEQModel/models/trellisnets/deq_trellisnet.py)

```text
prepare_trellis(x):
    for t in 0 .. T-1:
        left = x[t-1] if t > 0 else zeros_like(x[t])
        U[t] = Wx[0] x[t] + Wx[1] left + bx
    return U

trellis(z, U, history, mask):
    for t in 0 .. T-1:
        (left_h, left_c) = z[t-1] if t > 0 else history
        h = hidden_part(z[t])
        q = U[t] + Wh[0] (mask * h) + Wh[1] (mask * left_h) + bh
        i, o, candidate, forget = four_equal_slices(q)
        c_new = sigmoid(forget) * left_c + sigmoid(i) * tanh(candidate)
        out[t] = concat(sigmoid(o) * tanh(c_new), c_new)
    return out
```

**Transformer map.** Use the post-normalized release branch. Width $D$ is even, and $H$ heads each have width $d=D/H$. $M$ history entries contain aligned hidden states and their input projections; the current hidden state has shape $T\times D$. Function `project_x` below is the tokenwise affine projection $W_x x+b_x$ to $3D$ channels. Relative positions use $D/2$ frequencies, indexed by $i=0,\ldots,D/2-1$. The window $w\ge1$ counts the current token. `norm` subtracts the feature mean at each token and divides by the square root of (the mean squared deviation across features plus a small positive constant). The historical post-normalized branch uses no learned affine transform in these norms. [WeightShareSelfAttention.forward, WeightSharePositionwiseFF and DEQTransformerLM._forward](https://github.com/locuslab/deq/blob/3fba434e69cb5b153cc212171c7cf714c8e58fba/DEQModel/models/transformers/deq_transformer.py) · [Relative sinusoid construction](https://github.com/locuslab/deq/blob/3fba434e69cb5b153cc212171c7cf714c8e58fba/DEQModel/utils/positional_embedding.py)

```text
transformer(z, U, history, masks):
    states = concat_time(history.z, z)
    inject = concat_time(history.U, U)
    for j in 0 .. M+T-1:
        Q[j], K[j], V[j] = split_QKV_into_heads(Wqkv states[j] + inject[j])
    for t in 0 .. T-1:
        p = M + t
        keys = integers from max(0, p-w+1) through p inclusive
        for head in 0 .. H-1:
            for j in keys:
                a[i] = (p-j) / 10000^(2*i/D) for each frequency i
                r = head_slice(Wrel (concat(sin(a), cos(a)) * masks.position), head)
                q = Q[p,head]
                score[j] = (dot(q+bcontent[head], K[j,head])
                            + dot(q+bposition[head], r)) / sqrt(d)
            prob = softmax(score over keys after subtracting their maximum)
            value[head] = sum(prob[j] * V[j,head] for j in keys)
        s = norm(z[t] + masks.attn * affine_O(concat_heads(value)))
        middle = masks.inner * relu(affine_1(s))
        out[t] = norm(s + masks.ff * affine_2(middle))
    return out
```

An empty history contributes zero attention keys. The current token is always available. The position mask above is one feature vector shared across displacements. The state mask and normalization rule are part of the map. Dropping a new set of features at every residual evaluation changes the equation while it is being solved.

## Solve and differentiate

**Solver inputs.** `root(R,y0,eps,K,m)` uses the Euclidean norm over the flattened state of one sequence, a positive tolerance, step cap $K\ge1$, and a maximum of $m\ge1$ stored secant pairs. Dot products include all token and feature coordinates of that sequence. Vector–Jacobian product `VJP(output,input,seed)` returns the transpose of the indicated partial Jacobian times the seed, treating other explicit inputs as fixed. `finite` checks all entries. Return the earliest best iterate if residuals tie. Copy best states so later updates cannot overwrite them. `u,v` pairs represent $B=-I+\sum_i u_i v_i^\top$. Retain full history by setting $m=K$. Clearing a full history before forming a new step, per-row stopping and the finite guards below are portable choices. [DEQ, Eqs. 6 and 10–11](https://proceedings.neurips.cc/paper/2019/file/01386bd6d8e091c2ab4c7c7de644d37b-Paper.pdf) · [broyden, matvec and rmatvec](https://github.com/locuslab/deq/blob/3fba434e69cb5b153cc212171c7cf714c8e58fba/DEQModel/modules/broyden.py)

```text
root(R, y0, eps, K, m):
    y = copy(y0); r = R(y); pairs = []
    if not finite(y, r, norm(r)): return NO_FINITE_START
    best = copy(y); best_norm = norm(r)
    for step in 1 .. K:
        if best_norm <= eps: return (best, best_norm, OK)
        if length(pairs) == m: pairs = []
        B(a)  = -a + sum(u * dot(v,a) for (u,v) in pairs)
        BT(a) = -a + sum(v * dot(u,a) for (u,v) in pairs)
        s = -B(r)
        next = y + s; r_next = R(next) if finite(next) else NONFINITE
        if not finite(r_next, norm(r_next)): break
        if norm(r_next) < best_norm: best, best_norm = copy(next), norm(r_next)
        if best_norm <= eps: return (best, best_norm, OK)
        delta = r_next-r; v = BT(s); denom = dot(v, delta)
        if abs(denom) > machine_epsilon * norm(v) * norm(delta):
            u = (s - B(delta)) / denom
            if finite(u,v): append (u,v) to pairs
        y, r = next, r_next
    return (best, best_norm, FAILED)
```

**Caller and gradient ownership.** Each training batch contains one segment per distinct stream. Stream IDs, valid target positions and next-token IDs are provided. The total number of supervised positions across the batch is $N$. The input and shifted target satisfy `target[t] = token at t+1`; a label may come from the next segment of the same stream. Omit positions lacking a successor. A plain learned affine vocabulary head produces one logit per word. All stored stream histories are detached between training batches. `F` dispatches to the map selected above. `prepare` computes `prepare_trellis(embedding(tokens))` or `project_x(embedding(tokens))`. For the Transformer, retain at most $P\ge0$ previous entries. `tail(0)` returns an empty history. `controls(mode)` supplies the chosen forward tolerance, cap and history budget for training or inference, and separate backward settings for training. A computed gradient on an empty sum is zero. A row with no supervised positions still advances its history on an otherwise successful batch. A segment returns a named record with fields outputs, history, z, U and F. A differentiable leaf is an independent state that can receive a derivative without reconnecting it to the iterations that produced it. For plain gradient descent, the optimizer proposal subtracts the learning rate times each accumulated gradient and has no moment slots. A host using Adam instead supplies its own step, clipping, learning rate and schedule. Before any attempt, snapshot the random generator; on failure discard candidate states, restore that generator and leave the cursor and schedule at the old step. For retries, start from the same rows and masks. The training objective and roots below use single-segment solves. Errors abort the batch before any new history or parameter becomes visible.

```text
token_segment(tokens, id, reset, mode, old_cache):
    H0 = empty_history_for_map if reset or id missing else old_cache[id]
    # Empty Trellis history is one all-zero pair. Empty Transformer history has zero rows.
    masks = draw_fixed_masks_if_training_else_ones(mode)
    U = prepare(tokens)
    if not finite(U,H0,masks): return FAILURE
    F(z) = selected_map(z, U, H0, masks)
    under no gradient recording:
        result = root(lambda z: F(z)-z, zeros(T, state_width), controls(mode).forward)
    if result is NO_FINITE_START or result.status != OK: return FAILURE
    zhat = stop_gradient(result.best)
    if mode == TRAIN: zhat = differentiable_leaf(zhat)
    state_values = zhat
    read = last_Dout_hidden_channels(state_values) if Trellis else state_values
    logits = vocabulary_affine(read)
    Hnext = state_values[-1] if Trellis else
            (tail(P, concat_time(H0.z,state_values)), tail(P, concat_time(H0.U,U)))
    if not finite(logits,Hnext): return FAILURE
    return record(outputs=logits, history=stop_gradient(Hnext), z=zhat, U=U, F=F)

train_batch(rows, current, segment_fn, position_loss, head_parameters):
    N = sum(number of valid target positions in each row)
    if N == 0: return EMPTY preserving current
    new_cache = copy(current.cache); gradients = zeros_for_unique_trainable_parameters(); losses = []
    for row in rows:
        result = segment_fn(row.observations, row.id, row.reset, TRAIN, current.cache)
        if failed(result): return FAILURE preserving current
        outputs, z, U, F = result.outputs, result.z, result.U, result.F
        new_cache[row.id] = result.history
        loss = sum(position_loss(outputs[t],row.targets[t]) for t in row.valid) / N
        append loss to losses
        b = partial_gradient(loss, z) if row.valid is nonempty else zeros_like(z)
        gradients += direct_gradients(loss, head_parameters, z held fixed)
        graph = F(z)    # compute once, record the map and U's upstream graph
        A(v) = VJP(graph,z,v) + b - v
        solve = root(A, zeros_like(b), controls(TRAIN).backward)
        if failed(solve): return FAILURE preserving current
        # z is held fixed. VJP through U includes the input projection and embedding.
        gradients += VJP(graph, unique_trainable_map_and_input_parameters, stop_gradient(solve.best))
    if any nonfinite(losses,gradients,new_cache): return FAILURE preserving current
    candidate_params, candidate_optimizer = optimizer_proposal(current, gradients)
    materialize candidate effective weights before commit, including weight normalization if used
    if any nonfinite(candidate_params, candidate_optimizer, candidate_effective_weights):
        return FAILURE preserving current
    atomically commit candidate_params, candidate_optimizer, new_cache and next training cursor
    return sum(losses), updated state

train_tokens(rows,current):
    loss_at(scores,token) = -log_softmax(scores)[token]
    return train_batch(rows,current,token_segment,loss_at,vocabulary_head_parameters)

predict_next(observed_prefix, id, reset, current):
    require a nonempty prefix; pass only observed tokens since the last committed history
    result = token_segment(observed_prefix, id, reset, EVAL, current.cache)
    if failed(result): return FAILURE preserving current
    logits, Hnext = result.outputs, result.history
    probs = softmax(logits[-1] over vocabulary)
    if any nonfinite(probs,Hnext): return FAILURE preserving current
    token = smallest vocabulary ID attaining max(probs)
    current.cache[id] = Hnext
    return token, probs, current.cache
```

A successful training update stores detached segment history calculated with the pre-update parameters. This truncates gradients at the outer batch boundary. The tutorial reads $\hat z$ itself and uses a differentiable re-evaluation only for the partial derivatives. The release recomputes $f(\hat z)$ on the trainable path for training, passes that value through a custom backward function using copied weights and masks, and returns the solver state for evaluation. At a finite residual those forward values and linearization points can differ. Historical code applies per-sequence low-rank updates but chooses the best step and stops using a norm aggregated over the batch. It allocates two factor arrays sized by its iteration cap. The training wrapper above rejects an unsolved batch and exposes it for retry with the same observations, masks and original state; the released caller uses its returned estimate. [DEQFunc, DummyDEQFunc](https://github.com/locuslab/deq/blob/3fba434e69cb5b153cc212171c7cf714c8e58fba/DEQModel/modules/deq.py) · [2019 Transformer forward/backward wrappers](https://github.com/locuslab/deq/blob/3fba434e69cb5b153cc212171c7cf714c8e58fba/DEQModel/models/transformers/deq_transformer_forward_backward.py)

**Analytical boundary checks.** With $f(z,x)=az+x$, $a=1/2$, $x=1$, begin at zero. The first Broyden step is $+1$, the residual falls from 1 to 0.5 and the secant sets the scalar inverse estimate to $-2$. The second step reaches $z^*=2$. For $L=(z^*)^2/2$, $b=2$, $v=4$, $\partial L/\partial a=8$ and $\partial L/\partial x=4$. A single substitution with a detached root and ordinary backpropagation gives 4 and 2 instead. An optimizer with learning rate $\eta$ and plain gradient descent changes $a$ to $1/2-8\eta$. An affine readout with logits $(0,z^*)$ selects ID 1. If the cap is one and $\epsilon<0.5$, the returned best iterate is 1 with a failed status, so this caller emits no prediction and does not advance the history.

In the Trellis map set all gate logits to zero and give the preceding cell value 2. The current output cell is 1 and its hidden feature is $\tfrac12\tanh(1)$. Resetting the stream instead gives zero. The head reads the hidden part and the cache retains both values. The external segment boundary also resets the lagged input projection. With all recurrent weights zero, all gate logits zero except a candidate fed only by the preceding input, and inputs 1, 0, a two-token segment gives a positive second hidden value. Two singleton segments give zero. The pinned Trellis pipeline computes its input projection before any internal subdivision of an external training segment. In Transformer attention with one history token and one current token, zero scores, $w=2$ and values 2 and 4 on a single head coordinate, the weighted value before projection is 3. With $w=1$ it is 4. Keys exclude future positions. A finite-iteration joint root solver can still couple prefix and suffix through its global dot products or stopping decision. For generation, solve only an observed prefix and check logit agreement on prefix-only solves before using whole-sequence validation as a proxy.

### Streaming with a trained segment boundary

A low-level call to `predict_next` or `predict_forecast` treats its entire argument as one **new external segment**. Running it once per event changes the model if training used longer segments. To preserve a fixed external segmentation during token-at-a-time service, keep the uncommitted raw prefix and recompute it from the preceding segment's committed history. The size $S$ must match the external segmentation used for training and validation; the 2019 release also has separate internal subsequence controls. This proposed caller works for either map. Use it for strict prefix evaluation, or train and evaluate consistently with singletons if that model is acceptable.

```text
stream_one(new_observation,id,reset,S,task,committed,pending):
    require S >= 1; segment_fn = token_segment if task is words else forecast_segment
    prefix = [new_observation] if reset or id missing from pending else pending[id] + [new_observation]
    # A reset also invalidates an older committed boundary on the next successful call.
    history_view = committed excluding id if reset else committed
    result = segment_fn(prefix,id,false,EVAL,history_view)
    if failed(result): return FAILURE preserving both stores
    last = result.outputs[-1]
    if task is words:
        probs = softmax(last); if not finite(probs): return FAILURE preserving both stores
        prediction = (smallest ID attaining max(probs), probs)
    else: prediction = last
    stage copies of committed and pending; remove id from staged_committed on reset
    if length(prefix) == S:
        staged_committed[id] = result.history; remove id from staged_pending
    else: staged_pending[id] = prefix
    atomically replace committed and pending with their staged values
    return prediction, committed, pending
```

At $S=2$ the Trellis example keeps input 1 pending, then processes $[1,0]$ together before committing the hidden/cell pair. The second prediction now includes the lagged input. Recomputing prefixes costs up to $S$ solves per segment, with growing sequence length. Training-time dropout, changed parameters between calls or finite numerical tolerances can spoil equality with full-segment evaluation even with matched boundaries. Set dropout to evaluation mode, hold parameters fixed and compare corresponding logits at an accurate reference tolerance. Save pending observations and committed history with the model version and stream cursor if service must resume mid-segment.

## Conversion, costs and limits

A practical way to reuse a **shallow weight-tied checkpoint** is to preserve its map, injection, vocabulary order, head, normalization, context protocol and weights. Change which state the head receives. A model with untied layers generally lacks this conversion at the original width. Averaging its weights can change every prediction. The supplement's block construction is a separate, wider representation. The published shallow pretraining option uses a shared stack before switching to the implicit objective. [Supplement, C and E](https://proceedings.neurips.cc/paper_files/paper/2019/file/01386bd6d8e091c2ab4c7c7de644d37b-Supplemental.zip)

```text
# Inside a host with the same prepare, F, readout and cache contract as token_segment.
# A finite host returns F applied L times, uses the same masks, and trains by ordinary backprop.
convert(checkpoint, representative_prefixes, L, optional_max_logit_change):
    restore all shared parameters, optimizer slots by parameter identity, schedule step and RNG
    save the complete finite-host checkpoint as a fallback
    on diagnostic copies, reset history, disable dropout and disable optimizer updates
    require at least one nonempty representative prefix
    for prefix in representative_prefixes:
        z = zeros(length(prefix), state_width); F = map prepared for this prefix as in token_segment
        repeat L times: z = F(z)
        finite_logits = vocabulary_affine(extract_readout(z))
        result = token_segment(prefix, fresh_id, true, EVAL, empty_cache)
        if failed(result) or not finite(finite_logits,result.outputs): return failed conversion and retain finite-host checkpoint
        change = max(abs(result.outputs - finite_logits)); residual = norm(F(z)-z)
        if not finite(change,residual): return failed conversion and retain checkpoint
        if optional_max_logit_change is set and change > optional_max_logit_change: return failed conversion
        record change, residual
    at a stream boundary set live cache empty and switch the host to train_tokens / predict_next
    return equilibrium host with original, trainable shared parameters and saved optimizer state
```

`extract_readout` selects the last $D_o$ hidden channels for Trellis or the entire Transformer state. The comparison uses identical inputs, weights and starting histories, and records the *immediate* prediction change preceding any update. Identical predictions require, for example, that the finite stack already reached the selected equilibrium. Its gradient can still change when the two functions agree on one input. For $a=1/2,x=1,L=2$ in the scalar example, the old and new outputs are 1.5 and 2. The original head, map and input projection can all change on the first successful DEQ update under nonzero gradients and an active learning rate. No additional trainable branch starts at zero. Shared embedding/head parameters accumulate both gradient paths into one optimizer slot. Treat existing moments as a declared reuse choice. Compare resetting them if the gradient scale changes at conversion. To resume an interrupted run, restore model, optimizer, schedule, random generator and cursor together; restore detached stream histories keyed to the same positions or restart at an independent stream boundary. Do not carry training history into validation.

Section 5.2 writes its near-zero initialization for the shared map as $\mathcal{N}(0,0.05)$ and emphasizes small matrix operator norms. The paper leaves the second argument’s convention unstated. Check the first forward and adjoint residuals under the intended caps and precision on representative inputs before adopting an initialization. This made roots tractable in the authors’ experiments; normalization and bounded gates alone do not prove contraction. The historical trainer includes a normal-initialization option with default standard deviation 0.01, so checkpoint provenance matters when reconstructing the experiment. The released WikiText-103 Transformer script uses Adam, a peak learning rate of 0.00025, 16,000 explicit pretraining steps with two layers, a 16,000-step learning-rate warmup, a 300,000-step cap, length 150, and subsequences of 75. The trainer defaults to cosine decay and clips the full gradient norm to 0.25. The script supplies the configured rate to Adam at construction and the trainer adjusts the rate after each update. Under that ordering the first update uses the configured rate before the subsequent warmup updates. These are configuration choices. The paper reports absolute tolerances $\sqrt T\,10^{-5}$ forward and $\sqrt T\,10^{-8}$ backward in training and a relaxed $\sqrt T\,10^{-2}$ in inference. In the pinned code, the constants are $10^{-6}$ and $2\times10^{-10}$ multiplied by $\sqrt{BTD_s}$ for batch size $B$, actual solve length $T$ and state width $D_s$. These thresholds live on different reductions. Match the norm, dimensions and numeric precision before comparing them. [Published settings, §5](https://proceedings.neurips.cc/paper/2019/file/01386bd6d8e091c2ab4c7c7de644d37b-Paper.pdf) · [2019 script](https://github.com/locuslab/deq/blob/3fba434e69cb5b153cc212171c7cf714c8e58fba/DEQModel/run_wt103_deq_transformer.sh) · [Trainer](https://github.com/locuslab/deq/blob/3fba434e69cb5b153cc212171c7cf714c8e58fba/DEQModel/train_transformer.py)

Start conversion comparisons with identical optimizer groups, peak, warmup, decay and token budget. Measure predictions and residuals at conversion, then validation loss and elapsed time after unchanged training. In a separately budgeted retuning trial, if the adjoint norm or number of failed solves spikes after the switch, first tighten the reference solve to distinguish numerical error from a large gradient. Compare a lower peak or a longer post-switch ramp for the map with the original head rate. Hold the token horizon and decay endpoint fixed for that comparison; then measure a matched wall-clock budget too. If slower convergence leaves fewer optimizer updates under a fixed time budget, poor results do not identify the map or learning rate as the sole cause.

**Costs.** For one example of state size $n=TD_s$, a solver iteration uses a map evaluation (forward) or a vector–Jacobian product (backward) plus $O(mn)$ work for up to $m$ retained pairs. Factor storage is $O(mn)$ even though the backward graph keeps just one map evaluation. A full update also pays for embeddings/readout, their gradients, parameters and optimizer slots. Standard attention can allocate $O(HT(M+T))$ scores for a single map. Validation needs forward solves and token-weighted losses; decoding needs repeated forward solves and per-stream cache. Neither cost is constant in sequence length. For long sequences, the supplement's causal split requires all needed earlier input/state for an equivalent forward and the derivative of later losses through earlier states for an equivalent within-segment backward. The pinned Transformer wrapper replaces internal history with the immediately preceding chunk. The outer training history is detached. Matching a whole-segment objective requires checking the effective context and those gradient paths. [DEQ, §3.2](https://proceedings.neurips.cc/paper/2019/file/01386bd6d8e091c2ab4c7c7de644d37b-Paper.pdf) · [Supplement, E, Eq. 22](https://proceedings.neurips.cc/paper_files/paper/2019/file/01386bd6d8e091c2ab4c7c7de644d37b-Supplemental.zip)

**Conditional engineering change.** If peak memory is dominated by Broyden factors, use the bounded-history restart in `root`. Choose $m$ from the memory available after one map, its backward graph and the optimizer fit. Compare against full $m=K$ on the same checkpoints, examples, cap, precision, targets and tolerances. Record residuals, failure counts, logits, gradient direction, peak bytes and wall time. A restart discards curvature information and can increase solve time or alter the selected root. Reject it if it breaks a predeclared gradient/logit agreement or latency requirement. On the scalar example $m=1$ discards the first secant before the second step; state advances to 1.5 instead of 2. The caller rejects it at cap 2 and tolerance below 0.25. The original code already discusses bounded-memory optimization, and the later multiscale paper reports limited-memory Broyden on images. This specific full restart is a proposed policy. [Multiscale DEQ, §4](https://proceedings.neurips.cc/paper/2020/file/3812f9a59b634c2a9c574610eaba5bed-Paper.pdf)

If residuals worsen during training even with sufficient history, a different published approach penalizes the squared norm of a random vector–Jacobian product at the equilibrium. Bai et al. estimate the squared Frobenius norm with a Gaussian probe and divide by state dimension. The penalty adds a gradient graph and can trade prediction quality for faster solves. Their WikiText-103 comparison reduced relative training time from 3.1 to 1.5 times the explicit baseline in the cited setting. This 2021 result concerns a changed training objective. It cannot explain the 2019 memory table. [Jacobian regularization, §§4.2–5 and Table 1](https://proceedings.mlr.press/v139/bai21b/bai21b.pdf)

**Where to transfer.** Multiscale DEQs later replaced the token sequence with simultaneous feature maps at several image resolutions, using cross-resolution interactions and image/segmentation labels. This transfers the equilibrium and adjoint procedures; the state layout, map and heads are task specific. Causal sensor forecasting is a proposed transfer when current and prior readings are available at prediction time. The following caller reuses the Trellis map and the solver. Sensor vectors replace word embeddings. The target is a scalar future reading and its value is withheld from the injection. A system expected to infer two different outcomes from identical observations without the distinguishing intervention or a probability model has no such deterministic mapping. An equilibrium cannot recover missing information. [Multiscale Deep Equilibrium Models, §§3–4](https://proceedings.neurips.cc/paper/2020/file/3812f9a59b634c2a9c574610eaba5bed-Paper.pdf)

With a new forecasting head, use a finite nonzero slope at initialization so the first loss can reach the map. Initialize a new sensor projection with small independent channel weights; a vocabulary-specific embedding table has no compatible coordinates. Reusing a pretrained map requires matching hidden widths and checking the new injection distribution. Start the two new parameter groups with fresh optimizer state. Preserve old map slots only for matching parameters. Compare a trained finite tied sensor baseline under the same observation/target split and budget.

```text
forecast_segment(observed_vectors, id, reset, mode, old_cache):
    require T > 0
    earlier_pair = zero_hidden_cell_pair if reset or id missing else old_cache[id]
    U = prepare_trellis(observed_vectors) using the new sensor projection
    masks = draw_fixed_masks_if_training_else_ones(mode)
    if not finite(U,earlier_pair,masks): return FAILURE
    F(z) = trellis(z, U, earlier_pair, masks)
    r = root(lambda z: F(z)-z, zeros(T,2*D), controls(mode).forward) without gradient recording
    if failed(r): return FAILURE
    z = stop_gradient(r.best)
    if mode == TRAIN: z = differentiable_leaf(z)
    read = last_Dout_hidden_channels(z)
    predictions[t] = dot(regression_weight,read[t]) + regression_bias for t in 0 .. T-1
    if not finite(predictions,z): return FAILURE
    return record(outputs=predictions, history=stop_gradient(z[-1]), z=z, U=U, F=F)

train_forecast(rows,current):
    squared_error(predicted,future_reading) = (predicted-future_reading)^2
    return train_batch(rows,current,forecast_segment,squared_error,regression_head_parameters)

predict_forecast(observations,id,reset,current):
    result = forecast_segment(observations,id,reset,EVAL,current.cache)
    if failed(result): return FAILURE preserving current
    current.cache[id] = result.history
    return result.outputs[-1], current.cache
```

**Forecast gradient check.** Take one sensor input equal to 1, a zero initial state, a unit head slope, zero biases and a target of 1. Set every map weight to zero, including the trainable current-input weight into the candidate gate. The prediction is 0. At that point both the input and output gates are one half. The derivative of the hidden coordinate with respect to the candidate weight is $1/4$. The adjoint's hidden coordinate receives $-2$ from the squared loss, so the candidate weight gradient is $-1/2$. The head bias receives $-2$ and the head slope receives zero on this example. The numeric root and the cached pair remain detached.

**Evidence limits.** The supplied experiments do not establish global uniqueness, latency under a service deadline or performance following conversion of arbitrary pretrained weights. Adaptive vocabulary heads, exact corpus pipelines and every dropout variant are outside the tutorial. Numerical examples above are hand calculations. No model, optimizer or benchmark was run for this study. Source and figure notes
