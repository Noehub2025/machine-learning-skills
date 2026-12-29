# Root mean square layer normalization

## Conclusion and scope

Zhang and Sennrich replace the centered standard deviation in LayerNorm with the root mean square (RMS) of the raw activations and keep a learned gain. Positive rescaling of the whole vector cancels in the ideal formula, while a common offset remains visible. Full RMSNorm uses every normalized coordinate. Partial RMSNorm uses the first fraction to estimate one denominator and then scales **all** coordinates. The experiments support both methods on several tasks, with material differences in accuracy, numerical behavior and time across implementations. The reported 7–64% range refers to reduced elapsed training time per fixed amount of work relative to LayerNorm. The largest figure comes from partial RMSNorm in an image–caption model. [NeurIPS 2019 paper, §§4–6](https://proceedings.neurips.cc/paper_files/paper/2019/file/1e8a19426224ca89e83cef47f1e7f53b-Paper.pdf)

## Method coverage

| Method | Statistic and scope |
| --- | --- |
| Layer normalization | Center one activation vector by its mean, then divide by its population standard deviation. Apply gain and optionally offset. Uses statistics of the current example. |
| Full RMSNorm | Divide each component by the quadratic mean of the entire raw vector. A learned gain per feature controls its resulting scale. |
| Partial RMSNorm | Replace the full quadratic mean with a fixed prefix estimate. Keep the full output shape and learned gain. Sampling new random coordinates each step changes the method. |
| Host-specific choices | A dense model usually reduces its last axis. The paper's convolutional model reduces spatial dimensions independently per example and channel. Its recurrent models normalize selected projections inside their gates. |

## Construction and development

For a layer with column-vector convention $a=Wx$, width $d$ and elementwise nonlinearity $f$, the paper uses $y_i=f(g_i a_i/r+b_i)$, where $r=\sqrt{d^{-1}\sum_i a_i^2}$. The normalization gain $g$ starts at one. The additive bias $b$ belongs after rescaling in this expression. Some released layers omit the offset or keep a bias in the surrounding host; the order matters. Before its affine transform, a full, unstabilized normalization gives Euclidean norm $\sqrt d$ for a nonzero input. Simply dividing by the Euclidean norm instead would yield norm one for every width. [Eqs. 1–5](https://proceedings.neurips.cc/paper_files/paper/2019/file/1e8a19426224ca89e83cef47f1e7f53b-Paper.pdf)

For population variance $s^2$ and mean $\mu$, $r^2=s^2+\mu^2$. If $\mu=0$, full RMSNorm and LayerNorm agree on this input when their stabilizers and affine parameters agree. Adding a common constant preserves centered LayerNorm outputs but generally changes RMSNorm. Positive global rescaling preserves the ideal RMSNorm result when the denominator is nonzero. Negative rescaling flips the normalized vector. A different factor per coordinate changes its direction. A positive stabilizer also breaks exact rescaling invariance at small magnitudes. Row-normalizing the weight matrix, normalizing across a batch, or normalizing across sequence positions would produce different functions. [Table 1 and §§4.1–4.2](https://proceedings.neurips.cc/paper_files/paper/2019/file/1e8a19426224ca89e83cef47f1e7f53b-Paper.pdf)

With zero stabilizer and a full, nonzero vector, the derivative of $a/r$ is $(I-aa^\top/(d r^2))/r$. It removes the radial component and divides tangential gradients by $r$. At a bias-free linear producer, rescaling the input by a positive factor cancels between this derivative and the outer product with $x$. Scaling the whole weight matrix by that factor instead leaves the task output fixed and shrinks its gradient by the inverse factor. These are properties of the local task gradient under the paper's assumptions, not a prescription for an optimizer's global learning rate. An optimizer with momentum, adaptive moments or decay also carries state. [Eqs. 8–10](https://proceedings.neurips.cc/paper_files/paper/2019/file/1e8a19426224ca89e83cef47f1e7f53b-Paper.pdf)

Partial RMSNorm estimates $r$ from the first $k$ elements. If those coordinates resemble the remainder, their mean square may approximate the full mean square. Even under independent identically distributed coordinates, taking a square root introduces bias as an estimator of a population RMS. A fixed prefix with systematically small amplitudes can badly underestimate the denominator. Full RMSNorm bounds the pre-gain magnitude of any coordinate by $\sqrt d$ in the ideal case. The unsampled coordinates in the partial version have no analogous bound from the prefix alone. [§5](https://proceedings.neurips.cc/paper_files/paper/2019/file/1e8a19426224ca89e83cef47f1e7f53b-Paper.pdf)

## What the diagrams establish

Figure 1 plots the first 10,000 recurrent translation updates twice, once against steps and once against minutes. At the point where the unnormalized model's loss is 7.0, LayerNorm reaches 5.4 after equal steps and 5.9 after equal time. The curves compare LayerNorm with an unnormalized baseline; they motivate measuring both time and quality. Figures 2–3 use validation translation scores. In the tested recurrent model the score changes modestly and nonmonotonically as the prefix percentage changes. Figure 4 changes the center of the **weight initialization** to 0.2. Both normalization methods perform worse than under the original settings and RMSNorm performs better than LayerNorm in that altered run. This intervention differs from adding a constant to one activation at inference. [Figures 1–4](https://proceedings.neurips.cc/paper_files/paper/2019/file/1e8a19426224ca89e83cef47f1e7f53b-Paper.pdf)

Figure 5 plots attentive-reader validation error by updates; the normalized recurrent models improve earlier than the unnormalized baseline. Figure 6 separates retrieval recall at ranks 1, 5 and 10, showing similar normalized curves without a uniform winner. The plot labeled Table 9 shows CIFAR-10 *training* error against epochs, whereas Table 10 reports test error and epoch time. The publisher appendix's Figure 7 places WeightNorm on the same recurrent translation development-score plot and shows slower convergence in that setup. None of these curves times a standalone normalization kernel. [Main results, §§6.2–6.4](https://proceedings.neurips.cc/paper_files/paper/2019/file/1e8a19426224ca89e83cef47f1e7f53b-Paper.pdf) · [Publisher appendix](https://proceedings.neurips.cc/paper_files/paper/2019/file/1e8a19426224ca89e83cef47f1e7f53b-Supplemental.zip)

## Evidence and possible causes

| Workload | LayerNorm / full RMSNorm / partial RMSNorm | Interpretation |
| --- | --- | --- |
| WMT14 English–German recurrent translation, TensorFlow | 665 / 501 / 493 s per 1,000 updates. Test 2014 SacreBLEU 22.6 / 22.4 / 22.6. Test 2017 23.6 / 23.7 / 23.1. | Full saves 24.7% of step time, partial 25.9%. The unnormalized baseline takes 399 s but needs more updates to converge. The unit-Euclidean-norm model scores 20.7 / 22.0 on the two tests. |
| Same translation task, other recurrent implementations | Theano takes 988 / 652 / 658 s per 1,000 updates. PyTorch takes 857 / 763 / 754 s. | The Theano partial implementation is slower than full. Less arithmetic did not guarantee shorter elapsed time. |
| Transformer translation, Tesla V100 | 248 / 231 / 225 s per 1,000 updates. Test 2014 scores 26.6 / 26.8 / 26.5; Test 2017 scores 27.7 / 27.7 / 27.8. | The paper reports 6.9% and 9.3% reductions in time. Training without normalization failed in this recipe. |
| CNN news reading comprehension, attentive reader | 392 / 333 / 330 s per 100 updates. | The recurrent architecture and Theano implementation matter. Batch normalization used cuDNN, limiting direct timing comparisons to it. |
| COCO image–caption retrieval | 12.02 / 7.12 / 4.34 s per 100 updates, compared with 2.11 s without normalization. Caption recall at 1 was 47.9 / 48.7 / 46.8. | The partial saving is 63.9% against LayerNorm. It is neither a 64% saving against an unnormalized model nor a measured inference benefit. |
| CIFAR-10 convolutional classifier, GeForce RTX 2080 Ti | 39 / 31 / 30 s per epoch. Test errors 10.49% / 8.83% / 10.37%. BatchNorm scored 8.25%, unnormalized 8.96%. | Partial reduced training time beyond full at the cost of 1.54 percentage points of test error. The spatial partial ratio here was 12.5%, not the 6.25% used elsewhere. |

Timing rows are means over three runs. Unless otherwise specified, the paper used a Titan X (Pascal). Table 2 gives standard deviations of 32.5, 11.8 and 10.7 s for the normalized TensorFlow recurrent runs. Relative time reduction is $(t_{\rm LN}-t_{\rm method})/t_{\rm LN}$; speed as a throughput multiplier instead uses $t_{\rm LN}/t_{\rm method}$. The measured workloads vary in sequential operations, hardware, framework and kernel implementation. These results support measuring the entire update on a target host. They cannot establish the share attributable to arithmetic alone. [Tables 2–8 and 10](https://proceedings.neurips.cc/paper_files/paper/2019/file/1e8a19426224ca89e83cef47f1e7f53b-Paper.pdf)

## Implement the method

### 1. Select and normalize one group of coordinates

Inputs are finite activations $x$ of shape $[B,\ldots,d]$ grouped into independent rows of width $d>0$, shared feature gains $g$ initially one, optional offset $b$ initially zero, and a denominator policy. Prefix indices are zero-based. Set mode FULL or PARTIAL with $0<p\le1$. PAPER uses $k=\lceil pd\rceil$; the released TensorFlow and PyTorch examples truncate to $k=\lfloor pd\rfloor$. Their out-of-range numeric sentinel selects full normalization; this interface uses an explicit mode and rejects any zero-length prefix. INSIDE uses $D=\sqrt{q+\epsilon}$, OUTSIDE uses $D=\sqrt q+\epsilon$, IDEAL uses $D=\sqrt q$ and requires $q>0$. Use $\epsilon>0$ for stabilized modes. Accumulate in at least float32 and use a wider or scaled norm if finite input squares may overflow. Rows can be tokens, but outputs always retain every feature.

~~~text
normalize(x, g, b, mode, p, count_rule, policy, epsilon, training):
    d = width(x); require all gain/offset feature lengths equal d
    if mode == FULL: k = d
    else:
        require 0 < p <= 1
        k = ceil(p*d) if count_rule==PAPER else floor(p*d)
    require 1 <= k <= d
    for each row a in x:
        q = sum(a[:k]^2) / k
        R = sqrt(q)
        if policy == IDEAL: require R>0; D = R
        if policy == INSIDE: D = sqrt(q + epsilon)
        if policy == OUTSIDE: D = R + epsilon
        z = a/D
        output[row] = g*z + (b if present else 0)
        save row (a,z,R,D,k) when training
    return output and row caches (no cache if training is false)
~~~

The paper omits a stabilizer in Eq. 4. The standalone author PyTorch example defaults to $10^{-8}$ **after** the root, and the TensorFlow example to $10^{-8}$ **inside**. The TensorFlow Nematus translation recipe instead uses $10^{-5}$ inside the root, with gain and no offset; the Theano Nematus example permits an offset. In Theano recurrent cells the authors use $10^{-5}$ inside, while the Lasagne convolutional example uses $10^{-6}$ inside. With $a=(0,0)$ and $\epsilon=10^{-8}$ both stabilized outputs equal the offset, but the corresponding denominators are $10^{-8}$ and $10^{-4}$. Even adjacent nonzero gradients can differ dramatically. For $a=(1,2,9)$, $p=1/2$, the paper uses the first two entries and obtains $R=\sqrt{2.5}$. The standalone code uses only the first and obtains $R=1$. Both scale the 9. With $d=8$ and $p=1/16$, the paper yields one entry while the released truncation yields zero, an undefined statistic. [Standalone PyTorch](https://github.com/bzhangGo/rmsnorm/blob/2e726f1a3f106bb719056422f4f9b6aca03d3ce6/rmsnorm_torch.py) · [Standalone TensorFlow](https://github.com/bzhangGo/rmsnorm/blob/2e726f1a3f106bb719056422f4f9b6aca03d3ce6/rmsnorm_tensorflow.py)

### 2. Backpropagate through sampled and unsampled coordinates

Inputs are the caches from normalize, the forward gains, the matching denominator policy, and an upstream derivative $u=\partial\ell/\partial y$ of identical output shape. The loss reduction is already present in $u$. Coordinatewise multiply by the gain before differentiating the denominator. Reduce shared gain and offset gradients across all rows. OUTSIDE at a zero prefix uses a zero subgradient for the sampled vector's Euclidean norm, specified as a portable convention.

~~~text
backward(caches, u, g, policy, has_offset):
    dg = zeros_like(g); db = zeros_like(g) if has_offset else absent
    for each row (a,z,R,D,k), with its upstream row urow:
        t = g*urow; S = sum(t*a over all d coordinates)
        da = t/D
        if policy == OUTSIDE:
            if R>0: da[:k] -= a[:k]*S/(k*R*D^2)
        else: da[:k] -= a[:k]*S/(k*D^3)
        dx[row] = da
        dg += urow*z
        if has_offset: db += urow
    return dx,dg,db
~~~

For $a=(2,10)$, $k=1$, $g=(1,1)$, $u=(0,1)$ and no stabilizer, the output is $(1,5)$. The loss only sees the unsampled output. Its derivative with respect to the sampled input is $-2.5$ because that input controls the denominator, and its derivative with respect to the unsampled input is $0.5$. The gain gradients are $(0,5)$. Summing $S$ only over the sampled coordinates would discard the $-2.5$ term. On a zero prefix with nonzero unsampled inputs, the OUTSIDE map can be nondifferentiable in the sampled coordinates even though its denominator is finite. The INSIDE map is smooth for positive epsilon.

### 3. Put the layer inside a model

Inputs are aligned examples and class labels, a nonempty supervised minibatch, a configuration for normalize, and a simple dense classifier with trainable $W,g,b,U,c$. The hidden projection has no input-side bias here, its post-normalization offset is enabled, and the nonlinearity is tanh. Arrays use rows for examples. All gradients below refer to the same forward pass; SGD updates every trainable tensor only after the gradients have been collected. This caller exposes the operator and its gradients independently of the paper's benchmark hosts.

~~~text
classify(M,X,training):
    A = X @ transpose(M.W)
    Y,cache = normalize(A,M.g,M.b,expand M.config,training)
    H = tanh(Y); logits = H @ transpose(M.U) + M.c
    return logits, (X,H,cache) if training else no_cache

classifier_step(M,X,labels,rate):
    logits,(X,H,cache) = classify(M,X,True)
    loss = mean_softmax_cross_entropy(logits,labels)
    e = (softmax(logits)-one_hot(labels))/number_of_examples
    dU = transpose(e) @ H; dc = sum_rows(e)
    dy = (e @ M.U)*(1-H^2)
    dA,dg,db = backward(cache,dy,M.g,M.config.policy,True)
    dW = transpose(dA) @ X
    subtract rate times each matching gradient from W,g,b,U,c
    return M,loss

predict(M,X):
    logits,_ = classify(M,X,False)
    return softmax(logits), first highest-logit class per row
~~~

A one-hot upstream feature error on the second coordinate in the preceding trace reaches the first row of $W$ through $dA$. This is how a partial statistic trains the input producer. Normalization is identical in evaluation and training; only saved intermediates differ. Checkpoint the gain, any offset, upstream/downstream parameters, epsilon policy, subset rule and order. It has no running batch statistics.

The same operator enters a recurrence at specific projections. The author code for the order-embedding sentence encoder normalizes the input and recurrent contributions separately. The code for the attentive reader's long short-term memory cell separately normalizes the joint input and recurrent gate vectors, then the stored cell value before producing the output activation. This last normalization does not overwrite the carried raw cell state. [Released recurrent cells](https://github.com/bzhangGo/rmsnorm/blob/2e726f1a3f106bb719056422f4f9b6aca03d3ce6/layers.py)

Inputs are token vectors $x_t$, validity masks $m_t$ and a previous state per example. RN returns the output of full last-axis normalize with the indicated site-specific gain, no offset, the host training flag and $10^{-5}$ inside the root as in the released Theano cells. The four gated recurrent unit (GRU) sites have separate gains of widths $2h,h,2h,h$. The long short-term memory (LSTM) gains have widths $4h,4h,h$. Gate order below follows the release. Its LSTM input projection adds its bias before normalization and adds the same host bias again when combining the projections. Preserve that placement for a literal port. Mask selection is row-wise and never aggregates examples. Each reader example has a nonempty passage and question with left-justified valid tokens. The source host uses four independent LSTM parameter sets and four trainable, initially zero hidden vectors for forward/reverse passage/question encoders; it shares the word embedding lookup. Each call broadcasts its own hidden vector to all batch rows. Memory starts at zero unless explicitly supplied. Dropout follows the host mode on embedding and output features. Reader projections named below are independent learned affine or linear maps; scores and the similarity term are scalars per valid passage position.

~~~text
gru_step(params,x,h,valid):         # unqualified weights/gains belong to params
    gates = RN(x@W + b, g1) + RN(h@U, g3)
    reset, keep = split_equal(sigmoid(gates),2)
    proposal = tanh(RN(x@Wx + bx,g2) + reset*RN(h@Ux,g4))
    return where(valid, keep*h + (1-keep)*proposal, h)

lstm_step(params,x,h,c,valid):
    G = RN(x@W+b,g1) + RN(h@U,g2) + b
    i,f,o,z = split_equal(G,4)
    cnext = where(valid, sigmoid(f)*c + sigmoid(i)*tanh(z), c)
    hnext = where(valid, sigmoid(o)*tanh(RN(cnext,g3)), h)
    return hnext,cnext

encode_sequences(inputs, valid, cell, params, explicit_h=None, explicit_c=None):
    h = explicit_h if supplied else broadcast(params.h0 if learned else zero_vector, batch)
    c = explicit_c if supplied else zeros_like(h)
    for t in chronological order:
        if cell == GRU: h = gru_step(params,inputs[t],h,valid[t])
        else: h,c = lstm_step(params,inputs[t],h,c,valid[t])
        states[t] = h
    return states,h

reader_bidirectional(ids, mask, forward_params, reverse_params):
    for each example b:
        n[b] = number of valid tokens; require n[b]>0 and mask[b] a valid prefix
        reversed_ids[t,b] = ids[n[b]-1-(t mod n[b]),b] for every padded time index t
    F,fh = encode_sequences(embed(ids),mask,LSTM,forward_params)
    R,rh = encode_sequences(embed(reversed_ids),mask,LSTM,reverse_params)
    for each example b and valid time t:
        annotations[t,b] = concat(F[t,b], R[n[b]-1-t,b])
    set annotations at masked positions to zero
    return annotations, concat(fh,rh)

answer_reader(passage,pmask,question,qmask,model):
    D,_ = reader_bidirectional(passage,pmask,model.p_forward,model.p_reverse)
    _,q = reader_bidirectional(question,qmask,model.q_forward,model.q_reverse)
    for each example and valid passage position j:
        sim[j] = dot(D[j]@T, q@T)             # one shared bilinear-projection matrix T
        score[j] = dot(v, tanh(affine_D(D[j]) + linear_Q(q) + sim[j]))
    weights = softmax(scores over valid passage positions only)
    ctx = sum_j weights[j]*D[j]; meanD = mean_j D[j] over valid passage positions
    h = tanh(linear_ctx(ctx) + affine_q(q) + linear_mean(meanD))
    probs = softmax(affine_vocab(host_dropout(h)), over=vocabulary)
    return probs, highest-probability allowed entity for entity-restricted evaluation
~~~

The authors’ reader command enables bidirectionality, a learned initial hidden vector, the similarity term, and the mean-description skip (the last value of the repeated flag is one). Word embeddings are shared by the passage, question and reverse passes. The classification loss consumes the gold vocabulary probability; the entity-restricted evaluation additionally masks predictions. For a two-word passage [A, B] in a padded batch, the reverse scan reads [B, A]. Its first state aligns with forward position B, and its second state with A. For a one-direction call whose first token is masked, the recurrence carries the supplied or learned initial hidden state. A loss on that carried value sends a gradient to the shared initial vector, summed across the batch. If the final input is padding, both callers return the prior hidden state; the LSTM also returns the prior cell value. Different timesteps reuse the same gains. The paper's convolutional example makes a different choice of normalized axes. For activations $[B,C,H,W]$, reduce over $(H,W)$ for each example and channel, divide that channel's entire map, broadcast $g_c,b_c$, then apply the original nonlinearity. The standalone last-axis helper without reshaping would normalize each scanline instead. The original convolutional wrapper disables the preceding layer's bias and moves its nonlinearity after normalization. [Appendix A.4](https://proceedings.neurips.cc/paper_files/paper/2019/file/1e8a19426224ca89e83cef47f1e7f53b-Supplemental.zip) · [Author host integration](https://github.com/bzhangGo/rmsnorm/blob/2e726f1a3f106bb719056422f4f9b6aca03d3ce6/README.md)

## Use and adapt the method

For new training, start with full RMSNorm at exactly the sites and axes occupied by the LayerNorm comparator. Preserve affine choices, initial weights, task loss and data order to isolate centering. In recurrent translation the authors used width 1,024, batch size 80 and Adam at $10^{-4}$. Their Transformer used width 512, eight heads, feed-forward width 2,048, 25,000-token batches, a 4,000-step warmup and inverse-square-root decay. These contexts affect the size and cost of each normalized group. Compare matched schedules first; then give both methods the same tuning budget for peak rate, warmup and duration. Watch small denominator quantiles, gradient norms and held-out task quality before changing the partial fraction. A 6.25% prefix makes limited sense for a tiny or highly ordered feature group. [Publisher appendix, A.1–A.4](https://proceedings.neurips.cc/paper_files/paper/2019/file/1e8a19426224ca89e83cef47f1e7f53b-Supplemental.zip)

Copying LayerNorm gain and offset alone generally changes a pretrained model's predictions on the first forward pass. A constant input such as $(3,3)$ has centered representation zero but nonzero RMS-normalized coordinates. A fixed learned offset cannot compensate across arbitrary means and scales. One exact conversion is possible when the preactivation to LayerNorm comes exclusively from a single untied affine map, the same group is normalized, and no other consumer needs the raw output of that map. Let $P=I-\mathbf{1}\mathbf{1}^{\top}/d$. Replacing the affine map $Wx+c$ by $P W x+P c$ produces the centered vector directly. Its full RMS equals the population standard deviation of the original vector. Preserve the learned affine transform and the inside-root epsilon. This simple case is also analyzed in later work on centering upstream weights. Pre-normalized residual Transformers with several incoming branches require constraints on the entire residual stream, as Jiang et al. show. [Upstream centering construction](https://arxiv.org/abs/2605.14521) · [Jiang et al., NeurIPS 2023, §3](https://proceedings.neurips.cc/paper_files/paper/2023/file/8f1bacee31caf990a4f08d84f0ccb322-Paper-Conference.pdf)

Inputs are an exclusive affine producer in column-vector convention, trained LayerNorm gain/offset, population variance over its output features, and the former LayerNorm epsilon inside the root. Give RMSNorm an offset if the former offset is nonzero. Downstream code consumes the post-normalization result only. INFERENCE freezes and stores the centered producer. TRAIN_MASTER keeps the original, unconstrained producer parameters and optimizer state, and differentiates through the centering expressions on each call. Preserve the same parameter groups, updates, stochastic operations, reduction axes and arithmetic assumptions when comparing training.

~~~text
center_rows(W,c):
    Wc = W - mean(W, over_output_rows, keep_axis=True)
    cc = c - mean(c) if c present else absent
    return Wc,cc

convert(old, mode):
    require eligible producer, full feature group, compatible affine and inside-root epsilon
    M = copy old model and gains, offsets, optimizer and all unrelated state
    replace this normalization site by FULL RMSNorm with the old epsilon, gain and offset
    if mode == INFERENCE: replace its producer by frozen center_rows(old.W,old.c)
    else: keep W,c as trainable masters and use differentiable center_rows(W,c) in forward
    return M

converted_forward(M,raw_input,training):
    X = existing upstream computation(raw_input,training), or raw_input for a first layer
    Wc,cc = stored centered weights if INFERENCE else center_rows(M.W,M.c)
    a = X @ transpose(Wc) + (cc if present else 0)
    y,_ = normalize(a,M.g,M.b,FULL,unused,PAPER,INSIDE,M.epsilon,training)
    return existing downstream model(y,training)

continue_or_predict(M,X,labels,mode):
    logits = converted_forward(M,X,mode==TRAIN_MASTER)
    if mode == INFERENCE: return existing model prediction rule(logits)
    loss = existing task loss(logits,labels)
    update all retained trainables, including upstream, master W,c, gains/offsets and downstream,
        with original optimizer and gradients through centering, then refresh at next forward
    return M, optimizer state, loss
~~~

For $Wx+c=(1,3)$, the old LayerNorm numerator is $(-1,1)$. The centered producer supplies that same vector, so both normalizations divide by $\sqrt{1+\epsilon}$. If the next input produces $(2,6)$, the same weights still center correctly and both divide by $\sqrt{4+\epsilon}$. The plain replacement would instead divide the uncentered first vector by $\sqrt{5+\epsilon}$. In TRAIN_MASTER, both formulas define the same function of the original parameters in real arithmetic, so their first-step task gradients and subsequent updates agree under a matched optimizer and state. Unconstrained updates on already-centered weights, especially coordinatewise adaptive updates, need not keep them centered. Fused kernels and altered reduction order can introduce finite-precision differences. The exclusive-use check excludes a shared embedding/output head and raw residual bypasses. Partial RMSNorm also breaks this equivalence in general.

## Specific limits and candidate improvements

A fixed prefix can systematically miss a group of high-amplitude features. Before adopting partial normalization on a trained **full RMSNorm** model, measure error on held-out examples and give the smallest candidate fraction that passes a quality constraint a chance to save time. For each candidate preserve the same gain, offset, epsilon and feature order. Changing the statistic immediately changes the first forward and therefore the gradient to every earlier producer; a frozen probe with no parameter updates tests this change separately.

Inputs are a full RMSNorm checkpoint, a validation set, candidate fractions including 1, a maximum allowed validation loss increase $\delta\ge0$, a fixed hardware/batch/precision workload, and a deterministic tie rule. A held-out evaluation set remains separate for the final choice. Compare end-to-end forward and backward work on independent copies so timing steps do not change the models used to calculate validation losses. Time the actual FULL implementation independently from any PARTIAL call at $p=1$. Both can produce identical values with different kernels. Prefer actual FULL in a timing tie, then prefer the larger fraction.

~~~text
select_fraction(full, candidates, validation, delta, workload):
    require equivalent FULL and p=1 convention, including epsilon and affine settings
    baseline = evaluation_loss(full, validation); require baseline finite
    reference_time = timed_full_updates(scratch_copy(full), workload)
    records = [(reference_time, FULL, 1, full)] if reference_time finite else []
    for p in candidates:
        if a chosen site would have invalid k under the declared count rule: skip this p
        copy full model and replace chosen RMS sites by first-prefix estimates with fraction p
        measure validation loss with fixed weights and evaluation mode
        time = timed_full_updates(scratch_copy(model), workload)
            # same full-update warmup, synchronization and repetitions as for actual FULL
        if measurements finite and loss <= baseline+delta: record (time,PARTIAL,p,model)
    if records empty: return original full model, FULL, 1, no valid timing
    choose minimum time, breaking ties by actual FULL first, then by larger p
    return selected model, implementation mode, p and time
~~~

At equal validation loss, if FULL takes 1 ms and the PARTIAL implementations at fractions 1 and 0.5 take 4 and 3 ms, this selector keeps FULL. At $d=16$ and $p=1/16$ only the first coordinate controls the denominator. If it is small while fifteen later coordinates are large, the range of the normalized features and the backward correction can grow sharply. Reject such a candidate if its held-out quality falls or if the measured end-to-end benefit disappears after retuning under an equal compute budget. A fixed representative subset spread across known feature groups could reduce this bias, but gathering scattered indices can cost more than contiguous access. A permutation must act on the statistic selection alone or be undone on the output and associated gain layout.

Full and partial RMSNorm still read and rescale every output coordinate. The partial forward reduces $k$ squared terms instead of $d$. Its backward forms the dot product with upstream gradients over **all** $d$ features and reduces gain gradients across rows. Both require activation storage or recomputation during training. Inference has neither parameter-gradient reductions nor saved backward caches. The cost of a fused LayerNorm or RMSNorm on a modern accelerator can differ from the historical unfused workloads, so compare numerical precision, memory traffic, throughput and end-to-end validation cost on the intended host.

## Remaining gaps and sources

The report combines the supplied 12-page conference paper with its separately published two-page appendix. The public code contains multiple epsilon and affine conventions. It provides a full spatial convolution example but does not specify in that snippet how the partial spatial positions were ordered in the reported run. The methods above label teaching, conversion and selection procedures separately from the paper's observations. Source and implementation record
