# Learning to (Learn at Test Time): a small model as recurrent memory

Yu Sun, Xinhao Li, Karan Dalal and colleagues, International Conference on Machine Learning (ICML), 2025. This study uses the supplied 20-page proceedings paper, including its appendices. Figure numbers refer to that edition. [Paper and publication record](https://proceedings.mlr.press/v267/sun25h.html)

## What changes inside a language model

A Test-Time Training (TTT) layer gives each sequence its own small prediction function. When the decoder **consumes** a token, the layer uses one projection of that token to predict a second projection and takes a gradient step on the error. It then reads the updated function with a third projection. The result is a feature for predicting the **next** token. None of these three projections requires knowing the next token. At the end of a sequence, the private function can be discarded. The outer training run learns which information the function should store, how much it should change and how to use its answer.

This is a candidate for a causal decoder that needs a fixed amount of memory per live sequence as the prompt grows. The conference comparison supports evaluating it on long text. On Books3, loss by position continued to improve late in 32k-token sequences for both TTT variants, while the tested Mamba model flattened after roughly 16k. This measures language prediction. It does not establish that the layer can return an arbitrary fact verbatim, deliver lower latency on a given server, or retain everything in a book. [Figures 1, 7, 8 and 12](https://proceedings.mlr.press/v267/sun25h/sun25h.pdf#page=7)

### How the method developed

An attention head keeps past keys and values separately and reads their weighted sum. An additive fast-weight memory can instead store one matrix: each new value writes along the direction of its key. Repeated keys then interfere. The delta-rule fast-weight programmer of Schlag, Irie and Schmidhuber retrieves the old value, writes only the error times a learned rate, then reads the matrix with a query. For a bias-free linear function, a squared reconstruction loss and one token per update, this is the elementary gradient step underlying TTT. Earlier test-time training also learned from an unlabeled test example. The change here is to put a separate learner inside each sequence layer, learn the training, target and read views from the outer task, and make a small nonlinear network a feasible state. Mini-batching and a matrix-product implementation help pay for that choice. The ablations combine these changes in a specific order. [Fast-weight delta rule, §4, equations 23–25](https://proceedings.mlr.press/v139/schlag21a/schlag21a.pdf#page=4) · [TTT, §§2 and 4](https://proceedings.mlr.press/v267/sun25h/sun25h.pdf#page=2)

## What goes into a write and a read

Work with one layer, one sequence and one head. Token representations are row vectors. Model width is $D$, head width is $d=D/H$ for $H$ heads. At position $s$ the layer creates a training key $k_s$, reconstruction label $v_s$ and test query $q_s$, all width $d$. Section 2.3 presents learned linear views. The Mamba-style backbone in Figure 9 shares the input projection for key and query and follows it with separate causal convolutions. The releases rotate query and key using position within the inner mini-batch. Values bypass those convolutions and rotations. The rate gate sees the layer input, before these projections. Different sequences, layers and heads have independent fast states. Each head has its own outer-trained initialization shared across sequences.

The linear learner uses one affine map $F(w)=wW_1+c_1$. The multilayer perceptron (MLP) uses $F(w)=\operatorname{GELU}(wW_1+c_1)W_2+c_2$ with hidden width $4d$. GELU is the Gaussian error linear unit. Both practical learners return $f(w)=w+\operatorname{LN}(F(w))$. Layer normalization (LN) uses a token's head features only. The practical “linear” learner therefore has a nonlinear normalized readout. The fast state $P$ contains all affine weights and biases of $F$. The normalization gain and offset belong to the outer parameters. We use the released gradient convention

$$
\ell_s(P)=\tfrac12\left\|\operatorname{LN}(F(k_s;P))-(v_s-k_s)\right\|^2.
$$

This is half the squared error of $f(k_s)$ against $v_s$, summed over features. The proceedings use the unhalved squared norm in equation 3 and a half in Appendix A. Moving the factor of two into the rate is valid only if both forms use the same convention. [Paper §§2.3–2.7, Appendix A](https://proceedings.mlr.press/v267/sun25h/sun25h.pdf#page=4) · [Released linear and MLP learners](https://github.com/test-time-training/ttt-lm-jax/blob/6f529b124c7fb5879b33c06926408b15add1d82f/ttt/models/ttt_layer.py#L356-L603)

### Compute the write direction at the block entrance

Inputs are row vectors $k,v$, a fixed entrance state $P$ with one or two affine layers, and shared outer parameters $\gamma,\beta$ for LN. Shapes are $d\times d$ in the linear case, or $d\times4d$ then $4d\times d$ in the MLP. Each $c_l$ matches its output width. Mean is over the last feature axis, products between equal-shaped vectors below are elementwise. GELU and its derivative use the same tanh approximation. The returned lists contain each affine layer's input and derivative with respect to its output before the activation. A row $A_l$ and a row $E_l$ give weight gradient $A_l^\top E_l$ and bias gradient $E_l$.

```text
NORMALIZE(y):
    r = y - mean(y)
    inv = 1 / sqrt(mean(r*r) + 1e-6)
    h = r * inv
    return gamma*h + beta, h, inv

FACTORS(k, v, P):
    A[1] = k
    u = k @ W[1] + c[1]                            # all weights from P
    if P has two layers:
        A[2] = GELU(u)
        y = A[2] @ W[2] + c[2]
    else:
        y = u
    n, h, inv = NORMALIZE(y)
    r = (n - (v-k)) * gamma
    E[last] = inv * (r - mean(r) - h*mean(r*h))
    if P has two layers:
        E[1] = (E[2] @ transpose(W[2])) * GELU_derivative(u)
    return A, E

READ(q, P):
    y = q @ W[1] + c[1]                            # weights from read state P
    if P has two layers: y = GELU(y) @ W[2] + c[2]
    n, _, _ = NORMALIZE(y)
    return q + n
```

A zero reconstruction error gives zero write gradient, even if the key has large norm. A one-feature test accidentally makes LN independent of the fast weights, so it cannot exercise a practical write. For a two-feature check, take $y=(0,0)$, $\gamma=(1,1)$, $\beta=(0,0)$ and $v-k=(1,-1)$. The fused derivative is $(-1000,1000)$ under the stated epsilon. Feeding it to a step subtracts a negative first bias gradient and a positive second one. This deliberately extreme case also shows why tiny pre-normalization variance matters. [Fused normalization derivative and epsilon](https://github.com/test-time-training/ttt-lm-pytorch/blob/cd831db10c8c9a0f6340f02da5613316a8a92b67/ttt.py#L461-L508)

### Parallel reads with the same state as the explicit updates

Each block covers $b$ consecutive tokens, conventionally 16 in these experiments. With one-based absolute position $t$, the preceding boundary is $b\lfloor(t-1)/b\rfloor$. Thus positions 1 through $b$, including $b$, all evaluate their write direction at the same entrance state $P_0$; position $b+1$ uses the newly committed state. Within a block let $i=1,\ldots,b$ be the read position and $s$ the source position. The paper's simple rule gives each source write a scalar rate. The released models also apply a **read-position coefficient** to the entire prefix, making the effective weight $C_{is}$

$$
a_s=\frac{\eta_{\rm base}}{d}\,\sigma(u_h^\top x_s+e_h),\qquad
p_i=\max(0,1/i+\delta_i),\qquad C_{is}=\mathbf{1}_{s\leq i}\,p_i a_s .
$$

Here $x_s$ is the full-width layer input, $u_h,e_h$ are the head's learned gate parameters and $\delta_i$ is a learned correction initialized to zero. For column $s$ in row $i$, the write gate is evaluated on source $s$. The position factor is evaluated at **reader** $i$. With the paper's fixed-rate example simply use $p_i=1$, $a_s=\eta$. [Released rate and positional encoding](https://github.com/test-time-training/ttt-lm-jax/blob/6f529b124c7fb5879b33c06926408b15add1d82f/ttt/models/ttt_layer.py#L180-L271)

Inputs are a complete block of $b$ query, key and value rows, rates $a_s,p_i$ just defined, the entrance state $P_0$ and an implementation choice. Each affine layer's stacked key-path inputs $A_l$ and errors $E_l$ have one row per token. The outputs are $b$ read features and the next block's entrance state. Biases broadcast over rows. The identity below uses lower triangles because tokens are rows; the paper stores columns and masks an upper triangle.

```text
BLOCK(Q, K, V, a, p, P0, form):
    if form == primal:
        initialize Rw,Rc to zero for each fast weight and bias in P0
        for i in 1..b:
            Ai,Ei = FACTORS(K[i],V[i],P0)
            for each affine layer l:
                Rw[l] += a[i] * outer(Ai[l],Ei[l])
                Rc[l] += a[i] * Ei[l]
                W_read[l] = W0[l] - p[i]*Rw[l]
                c_read[l] = c0[l] - p[i]*Rc[l]
            Z[i] = READ(Q[i],(W_read,c_read))
        return Z,(W_read,c_read)
    for s in 1..b:
        A[:,s],E[:,s] = FACTORS(K[s],V[s],P0)       # layer first, token second
    C[i,s] = p[i]*a[s] if s <= i else 0
    U = Q
    for each affine layer l from first to last:
        similarity = U @ transpose(A[l])            # b by b
        Y = U @ W0[l] + c0[l] - (C * (similarity + 1)) @ E[l]
        W_end[l] = W0[l] - transpose(C[b,:,None] * A[l]) @ E[l]
        c_end[l] = c0[l] - C[b,:] @ E[l]
        if l is not last: U = GELU(Y)
    for i in 1..b:
        n, _, _ = NORMALIZE(Y[i])
        Z[i] = Q[i] + n
    return Z, (W_end, c_end)
```

Why the dual works: a weight update contributed by row $s$ changes the affine result for row $i$ by $-C_{is}(U_i A_s^\top) E_s$. The bias adds $-C_{is}E_s$. Their sum accounts for the $+1$ above. The MLP's second dual layer uses the **already updated query-path activation** as $U$, and the **entrance-state key-path activation** as $A_2$. Substituting the updated key-path activation for $A_2$ changes the gradients. Layerwise induction gives the same reads and final state in exact arithmetic, for identical tokens, masks, entrance state, rate matrix and numerical functions. Arbitrarily regrouping the tokens changes the entrance states, and in the release can also change positions and rates. Recomputing weights after every write gives online descent and a different answer when $b>1$. Floating-point reductions can differ even when both forms implement the same mathematics. [Appendix A](https://proceedings.mlr.press/v267/sun25h/sun25h.pdf#page=13) · [Two-layer implementation](https://github.com/test-time-training/ttt-lm-pytorch/blob/cd831db10c8c9a0f6340f02da5613316a8a92b67/ttt.py#L1107-L1170)

**Hand calculation.** Remove the normalization, residual and bias just for this check; take the scalar learner $f(k)=kw$, $w_0=1$, keys and queries all 1, values $(3,0)$, $a=(1,1)$ and $p=(1,1/2)$. At entry the two write gradients are $(-2,1)$. The primal reads $1-(-2)=3$, then $1-(-2+1)/2=1.5$, and commits $1.5$. The dual subtracts the masked sums $(-2,-0.5)$ from the two initial reads $(1,1)$, with the same result. Evaluating the second gradient at $w=3$ would give 3 instead of 1. Reading from the block-end state at both positions would let the second value change the first read.

### Two narrower equivalences

In Theorem 1 the inner model is strictly linear, lacks bias, normalization and residual, starts at zero, and uses **one entrance state for the entire sequence**. Under the paper's full squared norm and $\eta=1/2$, all write gradients at zero are $-2k_s^\top v_s$. The updated read is $\sum_{s\leq i}(q_i k_s^\top)v_s$, the unnormalized dot-product linear attention numerator for these features. A divisor or feature transform from another linear-attention implementation has to be accounted for separately. Refreshing the entrance for a later block allows an error-correcting term. Under Theorem 2, a different learner explicitly retains the prefix and uses Nadaraya–Watson regression. Its normalized exponential weights give ordinary causal softmax attention with the same dot-product scaling. That estimator stores every pair. Its equality to attention offers no fixed-state speedup. [Theorems 1–2 and Appendix B](https://proceedings.mlr.press/v267/sun25h/sun25h.pdf#page=5)

The printed equations 8 and 9 reverse the operands if composed literally: equation 8 puts the current token first, while equation 9 gives the first argument the key projection. For the attention equivalence the **current query** must score each stored key. Take old and current tokens $(0,1)$ and $(1,0)$, a query projection that selects coordinate one, a key projection that selects coordinate two, and stored values 1 and 0. With unit temperature the old key has score 1 and the current key 0, so the read is $e/(1+e)$. Scoring the current key against stored queries gives both scores 0 and a read of $1/2$. Theorem 2 uses unit temperature; another positive temperature works if applied identically on both sides. [Conference equations 8–9](https://proceedings.mlr.press/v267/sun25h/sun25h.pdf#page=6)

Inputs are width-$d$ keys, values and queries in chronological order. The simplified linear example uses an unscaled dot product; any temperature for the exponential estimator must also be used by the attention comparator. $M$ is a matrix with key and value dimensions; the list grows for the second, separate learner.

```text
M = zeros(d,d); pairs = []
for i in sequence order:
    M = M + outer(k[i], v[i])                       # whole-sequence anchor is zero
    linear_feature[i] = q[i] @ M
    pairs.append((k[i], v[i]))
    s[j] = dot(q[i], pairs[j].key) / temperature    # j ranges over stored pairs
    w = exp(s - max(s))
    softmax_feature[i] = sum_j(w[j]*pairs[j].value) / sum(w)
return linear_feature, softmax_feature
```

With duplicate unit keys, values 1 and 3 and a unit second query, the two outputs at position two are 4 and 2, respectively. With online error correction at unit rate and a half-squared loss, the same key is overwritten and the second read is 3. These are three different behaviors even on a two-token stream.

## Train the shared parameters and use the resulting decoder

In training, the target is the following token. The inner reconstruction error defines a differentiable **operation** within the forward pass. The outer optimizer minimizes vocabulary cross-entropy; it does not perform a separate model-wide reconstruction update. A gradient from the next-token loss can change a write projection by differentiating through the write gradient, including the LN derivative. Detaching the fast weights between successive blocks removes long-range credit. At inference the analytic inner derivatives still run, while outer training stops. The code below follows the authors' Transformer-style backbone to show one complete path. The additional Mamba-style convolutions and gate follow below. [Figures 2, 3 and 9](https://proceedings.mlr.press/v267/sun25h/sun25h.pdf#page=16) · [Outer differentiation](https://github.com/test-time-training/ttt-lm-jax/blob/6f529b124c7fb5879b33c06926408b15add1d82f/ttt/train.py#L72-L97)

Inputs are unpadded independent sequences of token identifiers, with lengths $T+1$ for teacher forcing. For simplicity the batch caller below admits lengths $T$ divisible by $b$. Make one private differentiable copy of the learned entrance parameters per layer, sequence and head. Scratch matrices start independently per head with small random weights (standard deviation 0.02 in the PyTorch release), zero biases, unit LN gain, zero LN shift. After training, reload the learned values. With even head width, rotary positional encoding (RoPE) rotates feature pairs with fixed frequencies and the supplied position. RMSNorm is root mean square normalization. SwiGLU denotes the standard feed-forward block $[\operatorname{SiLU}(xG)\odot xU]V$. The shared outer collection includes embeddings, every block, head, all view and output projections, rates, normalization and the initial fast weights. Division by the total number of scored token positions below defines a pooled-token tutorial objective.

```text
FEATURES(X, layer, offset):                         # X holds normalized decoder rows
    Q = split_heads(X @ layer.q); K = split_heads(X @ layer.k)
    V = split_heads(X @ layer.v)
    for token index j starting at 0:
        pos = (offset + j) mod b
        rotate both Q[j] and K[j] with RoPE at pos
        for head h:
            a[j,h] = base_lr * sigmoid(dot(X[j],gate[h]) + gate_bias[h]) / d
        p[j] = max(0, 1/(pos+1) + delta[pos+1])     # one-based delta
    return Q,K,V,a,p

OUTER_STEP(batch, theta, opt):
    loss_sum = 0; count = 0
    for ids in batch:
        h = embed(ids[0:-1]); target = ids[1:]
        for layer in order:
            x = RMSNorm_seq(h)
            Q,K,V,a,p = FEATURES(x, layer, offset=0)
            for head r:
                P = layer.learned_init[r]
                for successive complete blocks I of b token indices:
                    z[I,r], P = BLOCK(Q[I,r],K[I,r],V[I,r],a[I,r],p[I],P,dual)
            h = h + LN_post(concat_heads(z)) @ layer.out
            h = h + SwiGLU(RMSNorm_ff(h))
        logits = RMSNorm_final(h) @ vocabulary_weights
        for j in scored positions:
            loss_sum += logsumexp(logits[j]) - logits[j,target[j]]
            count += 1
    if count == 0: return theta, opt
    g = differentiate(loss_sum / count, theta, through all inner writes and reads)
    return AdamW_step(theta, opt, clip_global_norm(g,1), scheduled_outer_rate)
```

The released Mamba-style sequence block replaces the two dense views in FEATURES with separate depthwise causal convolutions on one shared projection of $X$. Each feature uses its own finite filter, current sample and left history only. It also multiplies the post-normalized head output by $\operatorname{GELU}(XG)$ before the output projection. The configurable extra pre-convolution adds a residual branch before sequence normalization when enabled. The PyTorch block ends with the same residual feed-forward structure. A decoder port must match the checkpoint's configuration, RoPE feature pairing and normalization placement. In Figure 9 the key and query arrows branch before the convolutions and the gate meets the normalized output at a multiply. This matters even if all dimensions happen to agree. [Figure 9](https://proceedings.mlr.press/v267/sun25h/sun25h.pdf#page=16) · [Projection, convolution and block order](https://github.com/test-time-training/ttt-lm-pytorch/blob/cd831db10c8c9a0f6340f02da5613316a8a92b67/ttt.py#L639-L809) · [Residual block caller](https://github.com/test-time-training/ttt-lm-pytorch/blob/cd831db10c8c9a0f6340f02da5613316a8a92b67/ttt.py#L1276-L1330)

The JAX data loader pairs each input with its successor and its Llama 2 path masks shifted target identifier 1. Its loss helper first divides each sequence’s scored loss by its own valid count, then averages sequences, with a small denominator floor for empty rows. The pooled tutorial loss agrees when valid counts are equal and weights lightly masked sequences more when counts differ. For two sequences with scored counts 1 and 3 and mean losses 2 and 0, the pooled loss is 0.5 and the released mean is 1. An all-masked row contributes zero to the released batch mean. [Training pair construction](https://github.com/test-time-training/ttt-lm-jax/blob/6f529b124c7fb5879b33c06926408b15add1d82f/ttt/dataloader/lm_dataset.py#L85-L104) · [Published loss helper](https://github.com/test-time-training/ttt-lm-jax/blob/6f529b124c7fb5879b33c06926408b15add1d82f/ttt/infra/jax_utils.py#L255-L269)

For the training stream A, B, C, the read after A scores B, and the read after B scores C. Replacing $v_A$ with a projection of B would give the first score access to its answer. Copying the *value* of the initialization but severing its gradient would also prevent the outer run from learning the starting function. Recompute intermediate blocks from identical, preserved entrance states during backward to reduce activation memory. Such recomputation must never advance a live inference cache.

### Hand off an unfinished block from prompt to generation

The cache must preserve the distinction between the **entrance** of the block and the **read state** after a partial prefix. Keep $P_0$ fixed until the block closes. For each affine weight and bias maintain $S$, its running sum of source-weighted gradients, **without** multiplying by $p_i$. Then the temporary state is $P_0-p_i S$. When the final token of a block arrives, commit that state as the next entrance and clear $S$. The full prompt can use dual blocks, followed by explicit token steps for its tail. This also gives a reference implementation for confirming a faster kernel. [PyTorch cache initialization and update](https://github.com/test-time-training/ttt-lm-pytorch/blob/cd831db10c8c9a0f6340f02da5613316a8a92b67/ttt.py#L515-L598) · [Prompt splitting](https://github.com/test-time-training/ttt-lm-pytorch/blob/cd831db10c8c9a0f6340f02da5613316a8a92b67/ttt.py#L850-L916)

Inputs are one nonempty unpadded prompt or one newly consumed token, one stream cache with global count $m$, and the trained Transformer-style decoder above. The cache starts at $m=0$, with a learned $P_0$ and zero $S$ per layer and head. Matrix and bias operations act elementwise over the state collection. Cache positions for all layers use the same incoming $m$. For a convolutional backbone, also carry independent feature histories per stream and layer, updating each once per consumed token with the same causal filters used during training. This portable caller accepts arbitrary contiguous slices. The reference GPU benchmark uses aligned, equal-length prompts, and the PyTorch cache has explicit restrictions on fractional updates.

```text
STREAM_HEAD(Q,K,V,a,p,m,P0,S):                      # contiguous rows, position m onward
    j = 0
    while j < length(Q):
        i = (m+j) mod b + 1
        if i == 1 and length(Q)-j >= b:
            I = j .. j+b-1
            z[I], P0 = BLOCK(Q[I],K[I],V[I],a[I],p[I],P0,dual)
            S = zeros_like(P0); j += b
        else:
            A,E = FACTORS(K[j],V[j],P0)
            for each layer l of the inner learner:
                S.W[l] += a[j] * outer(A[l],E[l])
                S.c[l] += a[j] * E[l]
            P_read = P0 - p[j]*S
            z[j] = READ(Q[j],P_read)
            if i == b: P0 = P_read; S = zeros_like(P0)
            j += 1
    return z,P0,S

CONSUME(ids,cache):
    m = cache.count_all_layers; h = embed(ids)
    for layer in order:
        x = RMSNorm_seq(h)
        Q,K,V,a,p = FEATURES(x,layer,m)
        for each head r:
            z[:,r],cache[layer,r].P0,cache[layer,r].S = STREAM_HEAD(
                Q[:,r],K[:,r],V[:,r],a[:,r],p,m,cache[layer,r].P0,cache[layer,r].S)
        h = h + LN_post(concat_heads(z)) @ layer.out
        h = h + SwiGLU(RMSNorm_ff(h))
    cache.count_all_layers = m+length(ids)
    return RMSNorm_final(h) @ vocabulary_weights, cache

GENERATE(prompt, maximum_new, stop_id):
    cache = fresh copies of learned P0, zero S and count
    logits,cache = CONSUME(prompt,cache)
    new_ids = []
    while length(new_ids) < maximum_new:
        token = lowest-index argmax(logits[last])    # tutorial greedy choice
        new_ids.append(token)
        if token == stop_id or length(new_ids) == maximum_new: break
        logits,cache = CONSUME([token],cache)        # previously predicted; now observed
    return new_ids
```

For the preceding two-token scalar calculation, stop the prompt just after the first write. The cache holds entrance 1, sum $-2$, position 1; the last prompt read is 3. On consuming the second token, compute its gradient $+1$ at entrance 1. Now $S=-1$ and $p_2=1/2$, so the read and next entrance are 1.5. Committing 3 early loses that result. A prompt ending exactly at the boundary already has $S=0$. Generation uses the final prompt logits immediately: feeding the last prompt token again would double-count it. If a client wants to resume after emitting a token, save the prefix cache **and** the still-unconsumed emitted token, or consume it once and save its resulting logits and cache. For serving, key this entire state by sequence identity and apply the same permutation to the count, all fast parameters, gradient sums and convolution histories when regrouping requests. [Release generation caller](https://github.com/test-time-training/ttt-lm-pytorch/blob/cd831db10c8c9a0f6340f02da5613316a8a92b67/ttt.py#L1451-L1580)

### Carry causal convolutions in the Mamba-style backbone

For the Mamba-style checkpoints, replace the part of the caller from the input of one residual block through its feed-forward output by the following procedure. This makes the extra residual convolution in the released configuration visible alongside the shared projection in Figure 9. Three short histories suffice per block in the version below. Padding at the start of a sequence is zero; history persists across every division of that sequence into calls.

Inputs are contiguous hidden rows $h$, a decoder layer, the stream offset $m$, and this layer's private cache. For training on a whole unpadded sequence, use fresh state and retain the derivatives of the returned values. In generation, the higher-level caller updates $m$ once after all layers. $L$ is a filter width. Each input row and each lag-specific filter tap has model width. The tap at lag zero multiplies the current input. Apply the same RoPE and rates as FEATURES, using $x$ as the full-width gate input and $m+j$ as the absolute index.

```text
CAUSAL_FILTER(rows, history, taps, bias):
    for each row u:
        append u to history                        # start with L-1 rows of zeros
        out.append(bias + sum_{r=0..L-1}(taps[r] * history[last-r]))
        remove oldest row                          # preserve L-1 inputs for next call
    return out, history

MAMBA_STYLE_BLOCK(h,m,cache):
    if config.pre_conv:
        hpre,cache.pre = CAUSAL_FILTER(RMSNorm_pre(h),cache.pre,Tpre,bpre)
        h = h + hpre
    x = RMSNorm_seq(h)
    shared = x @ W_shared
    Q,cache.q = CAUSAL_FILTER(shared,cache.q,Tq,bq)
    K,cache.k = CAUSAL_FILTER(shared,cache.k,Tk,bk)
    V = x @ W_value
    split Q,K,V into heads; rotate Q,K and compute a,p as in FEATURES with offset m
    for each head r:
        z[:,r],cache[r].P0,cache[r].S = STREAM_HEAD(
            Q[:,r],K[:,r],V[:,r],a[:,r],p,m,cache[r].P0,cache[r].S)
    mixed = LN_post(concat_heads(z)) * GELU(x @ W_gate)
    h = h + mixed @ W_out
    return h + SwiGLU(RMSNorm_ff(h)), cache
```

For example, take one shared projected feature with successive values 2 and 3. A width-two key filter with lag-zero weight 1 and lag-one weight 2 gives keys 2 and 7, even if the second token comes in a new call. A query filter with weights 1 and 0 gives queries 2 and 3 before rotation. Zeroing the histories between calls would give the second key 3, even with perfect fast-weight caching. The paper's Mamba-style branch therefore shares an input projection without forcing the key and query to agree. [JAX causal pre-convolution](https://github.com/test-time-training/ttt-lm-jax/blob/6f529b124c7fb5879b33c06926408b15add1d82f/ttt/models/model.py#L382-L414) · [Released Mamba-style projections and gate](https://github.com/test-time-training/ttt-lm-jax/blob/6f529b124c7fb5879b33c06926408b15add1d82f/ttt/models/ttt_layer.py#L432-L505)

## What the comparisons support

| Observation in the supplied edition | What it changes in an engineering decision |
| --- | --- |
| Table 1, 125M parameters, Pile, 2k context. Improved linear attention and its TTT equivalent both have perplexity 15.23. Successive configurations give 15.27 with learned initialization, 14.05 after LN plus residual, 12.35 after changing $b$ from 2048 to 16, 11.99 after learning the rate, and 11.09 with the Mamba backbone. Lower is better. | The largest change on this path is the block update, 1.70 perplexity points. These are adjacent comparisons on progressively modified models. The isolated initialization row is slightly worse, while authors report that subsequent rows needed it for stability. Rate, normalization and backbone interact. |
| Figure 4 measures perplexity and dual forward time against $b$ for 2048 tokens. Small $b$ refreshes the entrance frequently; as $b$ grows, the time to produce only the boundary states falls and the cost of all reads eventually rises. The authors chose 16. | Tune token block length as a model hyperparameter. Kernel tiling that preserves the same $b$ should reproduce both outputs and state, and is a different optimization. |
| Figures 1, 6–7 and 11–12. At 2k on the Pile, TTT-Linear with the Mamba-style backbone broadly tracks Mamba and Transformer on the compute plot. At 8k, relative to Mamba, the TTT curves improve; on Books3 at 32k both variants also compare favorably with Mamba. Figure 1 right compares training compute matched to Mamba 1.4B, using a fine-tuned Transformer with 2.8 times the inference operations. | The effect depends on corpus, backbone, length and whether comparison fixes parameters or compute. At short lengths the MLP may have better perplexity at a given size yet lose that advantage at equal operations. From-scratch models in Figure 12 eventually worsen as **training context** grows at fixed size. That is a separate comparison from token positions in one long test sequence. |
| Figure 10 compares the same current-token reconstruction at initial, pre-write and post-write weights for 12 layers of the 125M online model. In several middle layers all losses rise while the gap from initialization grows. | A falling inner loss at the current token can reflect adaptation; its absolute scale varies across positions and layers. Select on held-out **next-token** prediction. Compare the identical backbone with writes disabled and examine retrieval separately. |
| Figure 8 uses 1.3B models (Mamba 1.4B), one 80 GB PCIe A100, prefill batch 16 and decode batch 512. TTT-Linear time per token is roughly flat over plotted lengths; TTT-MLP costs more. §3.3 reports 0.27 s/step for TTT-Linear vs 0.30 for the Transformer on a v5e-256 pod at 2k. §2.5 reports over fivefold faster training for dual vs primal in their JAX setup. | Report prompt and generation latency separately. Training versus inference, accelerator kernels, batch size, data type and context determine which comparison applies. The GPU kernel code uses random inputs and aligned lengths. Its reported mean argmax disagreement of about 3% with the PyTorch path also distinguishes finite-precision agreement from exact algebra. |

The authors trained 125M, 350M, 760M and 1.3B configurations with roughly 2.5B, 7B, 15B and 26B tokens. Table 2 reports 0.5M tokens per outer batch, peak rates 0.003, 0.0015, 0.00125 and 0.001, AdamW (adaptive moment estimation with decoupled weight decay) with moments 0.9 and 0.95, weight decay 0.1, a 10% warmup and cosine decay to $10^{-5}$. The inner base rate was selected from 0.01, 0.1, 1 and 10 for stability; the chosen values were 1 for Linear and 0.1 for MLP. The released 125M MLP training script starts that inner base rate at 0.01 and raises it over 480 **outer** steps. The 32k fine-tuned Transformer starts from Books3 at 2k and receives 20% extra training tokens, with its peak fine-tuning rate selected from three candidates. Parameter count alone cannot match these conditions. [Experiments and Appendix C](https://proceedings.mlr.press/v267/sun25h/sun25h.pdf#page=16) · [125M MLP script](https://github.com/test-time-training/ttt-lm-jax/blob/6f529b124c7fb5879b33c06926408b15add1d82f/scripts/ttt_mlp/125m.sh) · [Kernel benchmark limits](https://github.com/test-time-training/ttt-lm-kernels/tree/99851e6dcc44060952a5618f0131a5ca6d7f6519#limitations)

A plausible reason for the MLP's better long-context curve is its ability to store nonlinear associations. More fast parameters also mean more state traffic, and the surrounding convolutions and feed-forward widths vary in some comparisons. To separate these effects, compare frozen writes, additive writes and error-correcting writes with the same projections and backbone; then compare linear and MLP state under both matched arithmetic and matched state bytes. Hold data, token order, training budget and validation positions fixed. Report uncertainty across runs or books. No factorial comparison or error bars in the cited plots identify one cause for the entire improvement.

## Adapt a pretrained decoder with local attention

**Proposed use.** Suppose an existing decoder can attend to the most recent $w$ tokens. Its late-position loss is high on long documents where earlier observations establish a style or topic. Keep its existing sliding-window attention, embeddings, normalization, feed-forward weights and readout. Add one TTT-Linear branch in parallel with the attention sublayer of a selected block. Both branches receive the identical pre-normalized hidden state. This lets an experiment test a learned summary of older context while retaining the finite local window. A local attention cache of size $w$ is still required. The paper trained full architectures; it supplied no conversion of a pretrained attention checkpoint.

Inputs are a frozen causal host with one selected residual block $h+A(N(h))$, learned attention $A$ and its existing normalization $N$, sequences, baseline validation data, and an outer update budget. TTT uses its own normally initialized entrance weights and independently initialized nonzero query, key, value and read projections. Biases and position corrections start at zero, LN scale at one. Scalar $g$ starts at zero and receives no weight decay. The inserted branch can use the Transformer-style block calls above without its own feed-forward or extra residual branch. Its read projection starts nonzero. Preserve host parameters and optimizer state by freezing and excluding them from the new optimizer. On each training example reset branch state and the host's local history.

```text
on forward at selected block:
    x = existing_pre_norm(h)
    old = existing_causal_window_attention(x)
    Q,K,V,a,p = FEATURES(x,new_layer,0)              # training on complete fresh sequences
    for head r:
        P = new_layer.learned_init[r]
        for each block I:
            z[I,r],P = BLOCK(Q[I,r],K[I,r],V[I,r],a[I,r],p[I],P,dual)
    extra = LN_post(concat_heads(z)) @ new_read_projection
    h = h + old + g*extra
    finish existing feed-forward and remaining blocks; score the shifted labels
    use the pooled outer loss in OUTER_STEP to differentiate only g and new parameters
first outer update:
    update g with its own optimizer group
    leave other new tensors and their optimizer states untouched for this step
later outer updates:
    update g and the new branch; keep host weights frozen
for generation:
    replace fresh-block loops with STREAM_HEAD using each actual cache offset in FEATURES
    keep original attention window and new branch cache per sequence
    combine the same two branches before the existing feed-forward and vocabulary readout
```

At insertion the original logits agree in exact arithmetic for finite branch outputs. The first task-gradient into the new branch's internal weights is multiplied by $g=0$. The gate derivative is $\sum_{t}\langle\partial L/\partial h_t,\mathrm{extra}_t\rangle$. It can be nonzero on the first batch; set neither the gate and output projection both to zero nor all fast matrices to identical constants. If the gate derivative vanishes systematically, inspect branch variance and its alignment with the host gradient before increasing rates. After $g$ moves, future loss can train the entrance, views, gate parameters and readout. The preserved local path continues to run throughout. This design adds parameters and work even when no long-range signal is present.

For a small controlled trial, use the host's fixed document split, tokenizer and validation slice. Reserve a training budget of $U$ outer updates for each arm and keep token count per update constant. Run the unchanged host, the trainable new branch with writes disabled ($a_s=0$), and the trainable branch with writes. Compare an unchanged host-rate schedule first, then give each trainable arm the same number of rate trials. A proposed grid is one tenth and one times the host's peak adaptation rate, 10% warmup and cosine decay over $U$ steps. Use the host's AdamW moment settings, put matrices in a decay group and biases, normalization, fast initialization biases, position coefficients and the scalar gate in zero-decay groups. Fix inner base rate and $b=16$ initially; if the branch activates but update norms or later-position losses spike, compare a tenfold lower inner rate within the same budget. Predeclare selection by held-out loss beyond $w$, subject to an acceptable short-context loss and maximum measured latency. Charge all rates, complete updates, validation and both prompt and decode measurements to the comparison. Separately record zero-step preservation, unchanged-recipe results and equal-search results. A missing gain under this budget cannot distinguish insufficient optimization from insufficient memory capacity.

A late token can benefit from a recent write. Stacking sliding-window layers can also transmit information farther than one window. To ask whether **older branch state itself** helps the current prediction, use a second paired evaluation on the same trained model. Choose target positions $t$ for which $r=t-w>0$ is an inner-block boundary. Record the original upstream layer inputs and ordinary decoder caches while scoring a document by teacher forcing. In a private scratch branch reset only the TTT fast state at $r$, keep the absolute position, and replay the same $w$ inputs. Score the one token that follows $t$ with both versions. The following diagnostic makes a single-position intervention. Keep all earlier downstream states of the full run for both arms.

Inputs are a frozen trained host plus one new branch, a held-out sequence, a window of $w$ consumed tokens, and a position $t$ satisfying the boundary condition. The raw record includes the full decoder cache just before $t$, the unmodified upstream normalized inputs $x$, the selected layer's ordinary attention output and its input residual at $t$. Below, times $r+1$ through $t$ are one-based and $r$ is an absolute count.

```text
scratch.P0 = learned_init for each head; scratch.S = zero for each head
Q,K,V,a,p = FEATURES(x[r+1 .. t],new_layer,offset=r)
for each head i:
    z_short[:,i],_,_ = STREAM_HEAD(Q[:,i],K[:,i],V[:,i],a[:,i],p,r,scratch.P0[i],scratch.S[i])
short_extra = LN_post(concat_heads(z_short[last])) @ new_read_projection
for arm,extra in [(full,recorded_full_extra_at_t),(reset,short_extra)]:
    h = recorded_residual_at_t + recorded_attention_at_t + g*extra
    finish the selected feed-forward at t and all later blocks for t only,
        using separate copies of their same recorded pre-t caches
    logits = RMSNorm_final(h) @ vocabulary_weights
    score[arm] = logsumexp(logits) - logits[observed_token_at_t_plus_1]
return score[reset] - score[full]
```

A positive mean paired difference favors retaining the older fast state for the last read. Report the distribution across documents and the number of qualifying positions. This intervention holds the host's earlier context, including signals already present in recent inputs, fixed. It estimates a direct contribution at the chosen token; downstream effects accumulated from earlier changed reads are excluded. The reset may itself be unfamiliar to the trained system. A third arm can replace the entrance with that of an unrelated prefix of equal length at the same boundary, then perform the same replay. A benefit over both arms is stronger evidence that the older state contains relevant content. Report the full held-out quality comparison alongside this diagnostic, and compare periodic-reset training if sensitivity to the reset changes the decision.

**Other regimes and limits.** A forecasting stream can supply current measured features as reconstruction targets and use a later observation as the supervised outer target, if feature availability and the reset unit match deployment. In contrast, an unordered table of independent customers has no causal history to carry from one row to the next. Ordering customers by the outcome before running the layer would produce leakage. An exact archive lookup also needs addressable storage when arbitrary past records must be recovered without error. Repeated or similar keys can overwrite or mix evidence in a finite state.

With $H$ heads of width $d$, a TTT-Linear layer stores $H(d^2+d)$ fast scalars per stream, and the MLP stores $H(8d^2+5d)$. Mid-block decode adds gradient sums of the same dimensions, plus convolution buffers when enabled. A dense dual block spends $O(bd^2+b^2d)$ arithmetic per linear head, compared with $O(bd^2)$ for explicit steps; the MLP widens the constant. For fixed $b,d$, sequence cost is linear in length. The dual avoids a $d\times d$ gradient per token, but materializes block-sized products, and training also needs activations and gradients. Checkpointing saves boundary states at selected intervals and recomputes intervening steps. A constant-size inference state can still be too expensive for many concurrent users.

A useful control for the proposed branch is the later end-to-end TTT approach. It uses sliding-window attention for local history and the available next-token errors to update a subset of the network's own feed-forward layers, with an outer objective that prepares them for adaptation. This changes the supervision, weights updated, timing and cost of a write. Its reported results cannot be credited to the original local reconstruction layer. On a workload that requires exact recent access, compare the local window alone under the same memory and latency constraints before enlarging the fast MLP. Reject the added memory if its gain vanishes on held-out documents or its state per request exceeds the serving budget. [Later end-to-end formulation, §§2.3–2.4](https://arxiv.org/html/2512.23675v1#S2.SS3)

The derivations and examples here are static checks. Perplexities and timings above are the original authors' measurements. The adaptation, first-step calculation and serving contract are engineering proposals without a training or latency result in this study. Evidence record
