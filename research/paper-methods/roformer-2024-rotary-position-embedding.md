# RoFormer and rotary position embedding

Rotary position embedding (RoPE) lets attention distinguish a key one token to the left from a key one token to the right. At each layer, the model rotates pairs of numbers in the query and key by angles proportional to their token positions. When the query scores the key, the two angles subtract. Moving both tokens the same distance therefore preserves the score for the same input vectors. This gives a useful test for a checkpoint conversion or decoder cache. It supplies neither a monotone distance penalty nor a guarantee of useful predictions at longer lengths. [Su et al., Sections 3.1–3.4](https://arxiv.org/pdf/2104.09864v5)

The authors' strongest direct long-text comparison is on Chinese legal case matching. Raising RoFormer's maximum pair length from 512 to 1,024 increased test accuracy from 68.29% to 69.79%. The longer input can expose more of each case, and the model had already trained at length 1,536. For a new encoder, this evidence supports testing rotary attention against a same-length baseline. For an existing rotary decoder, first preserve the checkpoint's coordinate layout and position rule, then measure any proposed length extension at both old and new distances. [Su et al., Tables 3–5](https://arxiv.org/pdf/2104.09864v5)

## Which paper and which implementation?

The supplied 14-page manuscript is arXiv:2104.09864v5, revised November 8, 2023. The first preprint appeared April 20, 2021. The journal citation is *Neurocomputing* 568 (2024), article 127063. References to numbered equations, figures and tables below refer to the supplied v5. The publisher lists some names in a different order and spelling. The public source record verifies the journal identity. A complete comparison with the typeset journal text remains open. [Preprint history](https://arxiv.org/abs/2104.09864v5) · [Journal record](https://doi.org/10.1016/j.neucom.2023.127063)

The Zhuiyi Technology release specifies `bert4keras` 0.10.4. Its repository illustrates the rotation, supplies Chinese pretraining and case-matching callers, and links checkpoints. The numerical attention implementation lives in Jianlin Su's `bert4keras`. The masked encoder, its case matcher and Eq. 19 for linear attention are distinct paths. Decoder caching, checkpoint layout conversion and context extension below are portable adaptations with separate sources. The translation experiment mentions changes to self-attention, without specifying a rotary rule for source-to-target cross-attention. [Release](https://github.com/ZhuiyiTechnology/roformer/tree/dfc678ad506fc527ba17ead8db23cbe4d947a9b4) · [Dependency version](https://github.com/bojone/bert4keras/blob/73c0e9e3e6a99154b97b5d2752ec7bc2520c81a7/setup.py)

## Where the change enters attention

The original Transformer added a fixed sine/cosine vector to each token embedding, before projecting queries, keys and values. Its frequencies already represent many distances. Shaw et al. gave each allowed, clipped relative displacement a learned vector in the score and optionally in the value readout. Each key can then contribute a different relation vector to different queries. Wang et al. used complex phase to express word embeddings as functions of their positions. Su et al. brought a phase rotation to each layer's **projected query and key**, with the same frequencies on both sides. The score now carries position through a relative rotation without fetching a learned vector for each token pair. The ordinary value mixes information from selected tokens. These predecessors establish related operations and different locations for them. [Vaswani et al., Sections 3.2, 3.5](https://arxiv.org/html/1706.03762v7) · [Shaw et al., Sections 3.1–3.3](https://aclanthology.org/N18-2074.pdf) · [Wang et al., Sections 2–3](https://arxiv.org/pdf/1912.12333) · [Su et al., Sections 2–3](https://arxiv.org/pdf/2104.09864v5)

Write $q=W_q x_m+b_q$ and $k=W_k x_n+b_k$ as column vectors for one head. Use the full, even query/key width $d$ in the original method. For pair $j$ starting at zero, the angular frequency in radians per token is $\theta_j=10000^{-2j/d}$. The base 10,000 is the published choice. The head width and positions come from the model and input. At position $p$, the block for this pair is

$$
R_j(p)=
\begin{pmatrix}
\cos(p\theta_j)&-\sin(p\theta_j)\\
\sin(p\theta_j)&\cos(p\theta_j)
\end{pmatrix}.
$$

Let $R(p)$ contain these blocks on its diagonal. Its transpose undoes its rotation. In real column-vector notation the **key minus query** displacement appears in the score,

$$
(R(m)q)^\top R(n)k
=q^\top R(n-m)k.
$$

The complex expression in Eq. 35 conjugates the key and writes $m-n$ in the exponent. Taking its real part gives the same scalar. Keeping the real-vector signs and switching the displacement alone would reverse directional scores. Expanded in the input coordinates, the left projection appears as $W_q^\top$ when the bias is zero. The product above avoids an apparent missing transpose in the final shorthand of Eq. 16. At one position the ordinary dot product survives. At different positions the score still depends on both token vectors. If a boundary, mask or other feature changes one of those vectors, whole-model translation invariance requires a separate check. [Su et al., Eqs. 11–16, 34–35](https://arxiv.org/pdf/2104.09864v5)

## Implement the rotation and the encoder

The following blocks use zero-based indices, immutable right-hand inputs, affine projections with their checkpoint biases, and stable softmax over the listed participants. Segment type means sentence A or B within a pair. Document membership identifies independent examples that must be isolated when packed. They are different fields. Positions count all valid tokens, including boundary markers, in the logical example. The author encoder generates an ordinary zero-based sequence for each right-padded row. The portable blocks also accept explicit per-example locations in a packed batch. Each logical location maps back to the original example and token when it is read out. [Position generation and attention](https://github.com/bojone/bert4keras/blob/73c0e9e3e6a99154b97b5d2752ec7bc2520c81a7/bert4keras/layers.py#L613-L646)

```text
rotate(x, p, cfg):
    # One head, vector length d. cfg specifies even rotary width r, base B,
    # scale s > 0 and layout. Paper: r=d, B=10000, s=1, adjacent pairs.
    d = length(x); r,B,s,layout = cfg.rotary_width,cfg.base,cfg.scale,cfg.layout
    require 0 < r <= d, r even, finite p, finite positive B and s
    y = copy(x)
    for j in 0 .. r/2-1:
        if layout == adjacent: a,b = 2*j,2*j+1
        else if layout == split: a,b = j,j+r/2
        else: fail
        angle = (wide_float(p) / s) * B**(-2*j/r)
        c,t = cos(angle), sin(angle)
        y[a] = c*x[a] - t*x[b]
        y[b] = t*x[a] + c*x[b]
    return y

attend(q, keys, values, allowed):
    # One already rotated query, correspondingly rotated keys, original values.
    # allowed contains column indices. Dot products use full key width d.
    d = length(q)
    if allowed is empty: return zero vector of value width
    score[n] = dot(q, keys[n]) / sqrt(d) for n in allowed
    weight = softmax(score over allowed)
    return sum(weight[n] * values[n] for n in allowed)

encoder(ids, types, valid, doc, pos, cfg, training):
    # ids, types, valid, doc, pos have one entry per physical token slot.
    # For each example pos is its logical token order. cfg is shared across heads.
    # Token table E uses rows as vectors. Other affine maps use output-by-input weights.
    x = E[ids] + segment_embedding[types]                 # for a model using segment types
    x = dropout(layer_norm(x, embedding_norm), training)
    x = embedding_mapping(x) if checkpoint has this affine map else x
    for layer in encoder_layers:
        for head h in layer:
            q[t] = rotate(h.Q(x[t]), pos[t], cfg) for each valid t
            k[t] = rotate(h.K(x[t]), pos[t], cfg) for each valid t
            v[t] = h.V(x[t]) for each valid t
            for each valid t:
                J = [n for valid n if doc[n] == doc[t]]
                out[h,t] = attend(q[t], k, v, J)
        for each valid t:
            a = layer.O(concatenate(out[h,t] in head order))
            u = layer_norm(x[t] + dropout(a, training), layer.attention_norm)
            f = layer.F2(layer.activation(layer.F1(u)))
            next_x[t] = layer_norm(u + dropout(f, training), layer.feedforward_norm)
        x = next_x for valid slots, zero vectors for invalid slots
    return x
```

For example, with one pair, $q=(1,0)$ at position zero and $k=(0,1)$ at position one, the raw score is $-\sin(1)$ before dividing by $\sqrt{2}$. Add a second allowed key at position zero with zero dot product, and give the two keys scalar values 1 and 0. The output is $\exp(-\sin(1)/\sqrt{2})/(1+\exp(-\sin(1)/\sqrt{2}))$, below one half. Reversing the sine sign puts it above one half. Masking the second key instead returns 1. At width four the angular frequencies are 1 and 0.01. Mixing coordinates across heads, rotating values or dividing by the full model width would change the result. The dense block takes the original post-residual normalization order from the release. [Author attention](https://github.com/bojone/bert4keras/blob/73c0e9e3e6a99154b97b5d2752ec7bc2520c81a7/bert4keras/layers.py#L292-L364) · [Author encoder](https://github.com/bojone/bert4keras/blob/73c0e9e3e6a99154b97b5d2752ec7bc2520c81a7/bert4keras/models.py#L1095-L1192)

### From masked inputs to a token or case decision

The Chinese release loads compatible WoBERT weights into a rotary encoder and trains masked language modeling (MLM). It removes the additive absolute position table and keeps compatible token, segment, normalization, attention, feed-forward and prediction parameters. The old model's outputs generally change at conversion. Verify the names, shapes, tokenizer and missing-weight list. Initialize any new affine weights with the host initializer, new biases to zero, and keep the token table tied to the output classifier. The script allows invalid checkpoint weights to be skipped, so the exact loaded set requires the actual checkpoint. Fixed angles have no gradient. Errors flow through both rotated projections, the value and output paths, the shared token table and the remaining trainable encoder. Rotating a gradient back into projection coordinates multiplies it by $R(p)^\top$. [Released pretraining script](https://github.com/ZhuiyiTechnology/roformer/blob/dfc678ad506fc527ba17ead8db23cbe4d947a9b4/train.py#L68-L147) · [Prediction head](https://github.com/bojone/bert4keras/blob/73c0e9e3e6a99154b97b5d2752ec7bc2520c81a7/bert4keras/models.py#L642-L673)

```text
place_tokens(examples):
    # Each record has fields id, ids, types. id is unique and stable across reordering.
    # ids/types have equal lengths. Real token IDs differ from the padding ID zero.
    # One contiguous packed array suffices; all returned arrays have length total real tokens.
    ids,types,valid,doc,pos = [],[],[],[],[]; slot = {}
    for record in examples, in supplied physical order:
        for t in 0..length(record.ids)-1:
            slot[record.id,t] = length(ids)
            append record.ids[t], record.types[t], true, record.id, t to the five arrays respectively
    return ids,types,valid,doc,pos,slot

masked_forward(examples, cfg, training, requested):
    # Each example is a tokenized model input. Zero denotes padding, never a real target.
    # Training samples before padding, including boundary tokens in the Chinese script.
    # In inference examples already contain masks at the user-requested logical positions.
    selected = []; corrupted = deep_copy(examples)      # original token arrays remain intact
    if training:
        for record in corrupted:
            for t in 0..length(record.ids)-1:
                u = Uniform(0,1)
                if u < 0.15:
                    selected.append((record.id,t,record.ids[t]))  # save target before editing
                    if u < 0.12: record.ids[t] = MASK
                    else if u >= 0.135: record.ids[t] = UniformInteger(1, vocab_size-1)
        if selected is empty: return (loss_sum=0, count=0)
    else if requested is empty: return {}
    # e below is always a logical ID, including in the supplied (e,t) requests.
    ids,types,valid,doc,pos,slot = place_tokens(corrupted)
    x = encoder(ids, types, valid, doc, pos, cfg, training)
    points = [(e,t) for (e,t,target) in selected] if training else requested
    for (e,t) in points:
        require (e,t) in slot
        z = layer_norm(activation(mlm_affine(x[slot[e,t]])), mlm_norm)
        logits[e,t] = E @ z + vocab_bias
    if training:
        return (sum(-log_softmax(logits[e,t])[target] for (e,t,target) in selected),
                length(selected))
    return {(e,t): smallest_id_at_max(logits[e,t]) for (e,t) in requested}

complete_update(groups):
    # Portable token-weighted objective. groups are microbatches on all workers of this update.
    clear gradient buffers
    for g in groups: S[g], C[g] = masked_forward(g, cfg, true, [])
    N = sum(C[g] across groups and workers)
    if N == 0: clear buffers; return skipped
    grad = sum(gradient(S[g]) for nonempty groups on all workers) / N
    propose optimizer update at next successful step using grad
    if gradients, proposed parameters or optimizer state are nonfinite:
        discard proposal; clear buffers; return skipped
    commit parameters, optimizer state and successful step together; clear buffers
    return updated
```

`place_tokens` assigns each input token exactly one physical slot, copies its ID and type there, writes its example ID and token position, marks unused slots invalid and returns the inverse lookup `slot[e,t]`. It can also simply right-pad each example to the longest sequence in the batch. The release averages cross-entropy over nonzero targets in its loss call, with four-way gradient accumulation in its Chinese example. That script uses microbatches of 64, a peak learning rate of $10^{-5}$ and weight decay 0.01 excluding names containing Norm or bias. Its piecewise multiplier reaches one at optimizer iteration 20,000 and stays there. The accumulation wrapper separately gates updates by the iteration modulo four, so a new implementation should distinguish the schedule clock from the count of applied parameter updates. If microbatches select one and three tokens, a mean of their two mean losses gives the first token half of the weight. The token-weighted objective above gives it one quarter. For exact release reproduction preserve its original reduction, replica behavior and accumulation contract. For checkpointed training retain model and optimizer state, step, data cursor, corruption and dropout random state, and any unfinished accumulation or restart at a completed update. Its example's weight-only save serves inference or a new fine-tune. [Release training settings and loss](https://github.com/ZhuiyiTechnology/roformer/blob/dfc678ad506fc527ba17ead8db23cbe4d947a9b4/train.py#L99-L170)

For legal case matching, training compares two examples that share the anchor case. During inference the model must return the original candidate label even if packing, padding or sorting changed the row order. The release places the known positive first for training and for computing labeled accuracy. A correct unlabeled caller encodes both labeled identities, scores both and compares them. The following reconstruction uses the release's joint length cap and averages valid hidden states, including special tokens. [Case-matching caller](https://github.com/ZhuiyiTechnology/roformer/blob/dfc678ad506fc527ba17ead8db23cbe4d947a9b4/finetune_scm.py#L24-L140) · [Pair tokenizer](https://github.com/bojone/bert4keras/blob/73c0e9e3e6a99154b97b5d2752ec7bc2520c81a7/bert4keras/tokenizers.py#L113-L159)

```text
case_scores(triplets, cap, cfg, training, labels=None):
    # One word-tokenized anchor A and candidates B,C per triplet. cap >= 3.
    # Each triplet record has unique id and fields A,B,C; labels maps id to B or C.
    if triplets empty:
        if training: return no_update
        return {} if labels absent else ({}, undefined_accuracy)
    if training or labels present: require one B or C label for every triplet.id
    rows = []
    for record in triplets:
        for candidate c in [B,C]:
            a = copy(content_token_ids(record.A)); b = copy(content_token_ids(record[c]))
            while length(a)+length(b)+3 > cap:
                if length(a) >= length(b): pop_last(a)
                else: pop_last(b)
            ids = [CLS] + a + [SEP] + b + [SEP]
            types = [0]*(length(a)+2) + [1]*(length(b)+1)
            rows.append(record_with_fields(id=(record.id,c), ids=ids, types=types))
    ids,types,valid,doc,pos,slot = place_tokens(rows)
    x = encoder(ids, types, valid, doc, pos, cfg, training)
    for row in rows:
        e,c = row.id; n = length(row.ids)         # e is original triplet ID
        pooled = sum(x[slot[(e,c),t]] for t=0..n-1)/n
        logit[e,c] = dot(case_weight, pooled) + case_bias
    if training:
        return mean(binary_cross_entropy_with_logits(logit[e,c], int(c == labels[e]))
                    over all rows)  # differentiate through head and shared encoder
    for e in original triplet IDs:
        decision[e] = B if logit[e,B] >= logit[e,C] else C  # chosen unlabeled tie policy
    if labels absent: return decision
    wins = count(e for which logit[e,labels[e]] > logit[e,other_candidate(labels[e])])
    return decision, wins/length(triplets)  # strict labeled evaluator counts ties as misses
```

For triplet 7, suppose the two physical rows were sorted as `(7,C)` then `(7,B)` with logits 2 and 0. The answer is C. If C was the positive, it also earns a win under the strict comparison. Equal logits receive no labeled win. The release computes the comparison after sigmoid. Comparing logits is equivalent in exact arithmetic but can avoid a tie caused by sigmoid saturation. Its example fits a sigmoid head using binary cross-entropy, Adam at $6\times10^{-6}$ and 20 epochs, then reloads the weights selected by validation accuracy. Inference needs the tokenizer, backbone and trained head, without a target label. This supervised head differs from the masked-token head. [Training and evaluation](https://github.com/ZhuiyiTechnology/roformer/blob/dfc678ad506fc527ba17ead8db23cbe4d947a9b4/finetune_scm.py#L79-L141)

## Linear attention uses a different denominator

With ordinary softmax, every allowed score participates in its row's exponential normalization. Katharopoulos et al. instead apply positive feature maps to queries and keys, then sum a key–value matrix and a key vector. Su et al.'s Eq. 19 rotates the features **after** the feature map in the numerator. In the denominator it uses the same features before rotation. Writing $u_m=\phi(q_m)$ and $w_n=\varphi(k_n)$, its output is

$$
o_m =
\frac{\left(\sum_{n\in J_m}v_n(R(n)w_n)^\top\right)R(m)u_m}
     {u_m^\top \sum_{n\in J_m}w_n}.
$$

Here $J_m$ is the allowed key set. Numerator weights can be negative. The denominator stays positive in exact arithmetic for nonempty sets and strictly positive feature maps. The resulting coefficients need not sum to one. Positive random features in Performer and the simple positive map below are separate choices. Only the latter is specified here. The supplied paper does not pin the experiment's Performer revision or disclose enough settings to certify the exact released training path for Figure 3. [Su et al., Eqs. 17–19, Section 4.4](https://arxiv.org/pdf/2104.09864v5) · [Katharopoulos et al., Sections 3.2–3.4](https://proceedings.mlr.press/v119/katharopoulos20a/katharopoulos20a.pdf)

```text
linear_head(q, k, v, valid, doc, pos, cfg, causal):
    # Per head: q and k are projected vectors of even feature width f, v has width dv.
    # q/k have one feature row per physical slot; all document operations write original slots.
    # Accumulate in wide precision. This realization has full rotary width f.
    # ELU(x)+1 means x+1 for x>=0, exp(x) otherwise, coordinate by coordinate.
    output = zeros(number_of_slots, dv)
    for distinct document e:
        I = valid slots with doc==e, ordered by logical position, require unique positions
        phi[t] = ELU(q[t])+1 for t in I
        psi[t] = ELU(k[t])+1 for t in I
        S = zeros(f,dv); z = zeros(f)
        if not causal:
            for n in I:
                S += outer(rotate(psi[n],pos[n],cfg), v[n]); z += psi[n]
        for t in I:
            if causal:
                S += outer(rotate(psi[t],pos[t],cfg), v[t]); z += psi[t]
            denom = dot(phi[t], z)
            if denom <= 0 or nonfinite(denom,S,z): fail this call before publishing state
            output[t] = transpose(S) @ rotate(phi[t],pos[t],cfg) / denom
            require finite(output[t])
    return output  # padded slots stay zero; empty documents have no valid query

# In a rotary linear encoder replace the entire per-head softmax read in encoder:
out[h,:] = linear_head(h.Q(x), h.K(x), h.V(x), valid, doc, pos, cfg, false)
# Then concatenate heads and run the same layer.O, residual, norms and task head.
```

Take a causal head with $q=k=(0,0)$ at both positions and scalar values 1 at index 0 and 0 at index 1. Positive features are $(1,1)$. The first read is 1. At the second read the numerator is $2\cos(1)$ and the unrotated denominator is 4. Its output, $\cos(1)/2$, would be $\cos(1)/(1+\cos(1))$ if the denominator were rotated too. The second key is included before the second read. With the scalar output as the caller's single head and an identity output projection, these are different attention contributions to the residual. For an independent document both accumulators start at zero. A shared numerator or denominator across independent examples leaks information. A general pairwise mask may require a separate sum per distinct allowed set, sacrificing the speedup. [Su et al., Eq. 19](https://arxiv.org/pdf/2104.09864v5)

For prefix inference the matrix and vector are sufficient state for this head, along with the next position, feature-map identity and rotary configuration. Replaying a prefix or changing weights, random features, scale or history invalidates that state. For end-to-end training keep gradients through the sums across the intended sequence. Detaching every prefix state changes which past keys and values learn from a later prediction. Linear time at a fixed feature width does not describe training storage unless the backward implementation also handles saved prefixes. [Linear attention study](linear-attention-2020-autoregressive-transformers.md)

## Porting across coordinate layouts

An adjacent-pair checkpoint stores $(a_0,b_0,a_1,b_1,\ldots)$. A split-half kernel pairs the first half with the second, in order $(a_0,a_1,\ldots,b_0,b_1,\ldots)$. Both rotate the same planes **if all their inputs use the matching basis**. Let $P$ reorder the coordinates. Then $R_{\rm split}(p)=P R_{\rm adj}(p)P^\top$ and $(Pq)^\top(Pk)=q^\top k$. Swapping the kernel alone usually changes attention even if shapes match. The Meta Llama release uses adjacent complex pairs. The Transformers v4.44.2 Llama converter permutes query and key projection rows for its split-half implementation. These are later decoder examples. [Meta implementation](https://github.com/meta-llama/llama/blob/689c7f261b9c5514636ecc3c5fefefcbb3e6eed7/llama/model.py#L132-L162) · [Converter](https://github.com/huggingface/transformers/blob/v4.44.2/src/transformers/models/llama/convert_llama_weights_to_hf.py#L148-L178) · [Split-half kernel](https://github.com/huggingface/transformers/blob/v4.44.2/src/transformers/models/llama/modeling_llama.py#L246-L282)

```text
adjacent_to_split(model, cfg, state):
    # Dense projections are output-by-input, biases and optimizer slots follow those outputs.
    # Scope: plain dot-product attention; only Q/K output coordinates change basis.
    # No coordinate-coupled query/key operation except rotation; otherwise adapt it separately.
    require cfg is model.cfg and cfg.layout == adjacent; take immutable input snapshot
    r = cfg.rotary_width; d = head_key_width; require even r <= d
    src = [0,2,...,r-2] + [1,3,...,r-1] + [r,r+1,...,d-1]
    candidate = deep_copy({model: model, cfg: cfg, state: state}, preserving all aliases)
    # candidate.state is the private copy of the supplied optimizer and pending-update state.
    for each unique Q or K projection name in model (including its layer index):
        old = model.projection[name]; new = candidate.model.projection[name]
        for head in old.heads:                   # K may have fewer heads than Q
            for j in 0..d-1:
                new.weight[head,j,:] = old.weight[head,src[j],:]
                if old has a bias: new.bias[head,j] = old.bias[head,src[j]]
                for each per-output-axis tensor in state[name] (moments, master weights, pending gradients):
                    candidate.state[name,tensor][head,j,...] = state[name,tensor][head,src[j],...]
    # In a fused Q/K/V matrix, apply the gather within its Q and K slices only.
    # V, output projection, embedding, parameter steps and other scalar state are copied.
    set candidate.cfg.layout = split              # consumed by rotate in every affected layer
    clear inference caches; rebuild sine/cosine tables for the new indexing
    check finite params/slots; check transformed slices against expected gathers
    compare reference and candidate valid-token logits at distinct offsets,
        no dropout, same mask and inputs, using a precision-based tolerance
    if any check fails: discard candidate, retain original
    else: publish candidate and resume from the converted state
```

With $d=4$, a checkpoint output $(1,2,3,4)$ becomes $(1,3,2,4)$. The rotation of the original first pair $(1,2)$ occurs in split coordinates 0 and 2. With $q=e_0$, $k=e_1$ in the original basis, one token apart, the raw score is $-\sin(1)$. Keeping $k$ in slot 1 of a split kernel would rotate it in the other plane and give zero. A key already rotated under the old layout can in principle be reordered with $P$ at the same positions and frequencies. Clearing and refilling avoids serving incompatible state. For normalization or quantization metadata indexed by query/key output channels, transform the corresponding axes or regenerate/validate the packed weights. This recipe excludes layouts where weights tie input and output bases or where groups cross the changed axes unless the full transformation is derived. There are no new trainable rows. For a partial rotary prefix, the tail passes through unchanged and the dot-product scale still uses full $d$. Partial width and the frequency convention must agree with the source checkpoint. The original encoder uses full width.

## Causal decoding with persistent keys and values

A bidirectional masked-token encoder must recompute earlier hidden states if a new token can change their context. A causal decoder can reuse earlier layer keys and values because earlier tokens cannot attend to the newly appended token. The released RoFormer generation example concatenates the prompt and generated tokens and reads the final prediction. The cache below is a portable caller for a trained, dense, causal transformer. The Meta implementation illustrates rotating new keys once, storing unrotated values and selecting the correct frequency slice for a chunk. [RoFormer generation example](https://github.com/ZhuiyiTechnology/roformer/blob/dfc678ad506fc527ba17ead8db23cbe4d947a9b4/test_roformer_gpt.py#L24-L40) · [Meta cache and score](https://github.com/meta-llama/llama/blob/689c7f261b9c5514636ecc3c5fefefcbb3e6eed7/llama/model.py#L273-L305)

```text
empty_stream(id, signature):
    return {id: id, signature: signature, next_position: 0,
            entries: empty list for every layer and key/value head of the model in signature}

append_token(token, stream, model, cfg):
    # One stream and one fresh real token. This example uses a pre-normalized causal host.
    # stream starts with empty lists per layer/head, next_position=0, and a fixed signature.
    # Signature includes model/weights, tokenizer, mask/window rule, layout, frequencies,
    # position origin and scale. Never append a pad or switch documents in the same stream.
    require stream signature matches (model,cfg) and token is valid
    window = cfg.window   # absent for full attention, otherwise a positive integer
    p = stream.next_position; require 0 <= p < cfg.max_length and position table covers p
    x = model.token_embedding[token]; staged = {}
    for l in layer order:
        u = l.attention_norm(x)
        for h in l.heads:                       # example: one K/V head per query head
            q = rotate(h.Q(u),p,cfg); k = rotate(h.K(u),p,cfg); v = h.V(u)
            previous = stream.entries[l,h]      # ordered (absolute position, rotated K, V)
            entries = previous + [(p,k,v)]
            J = [j for j in indices(entries) if entries[j].pos <= p
                 and (window is absent or entries[j].pos > p-window)]
            o[h] = attend(q, entries.keys, entries.values, J)
            staged[l,h] = [entries[j] for j in J]
        x = x + l.O(concatenate(o in head order))
        x = x + l.feedforward(l.feedforward_norm(x))
    logits = model.vocab_projection(model.final_norm(x))
    if logits or any staged key/value is nonfinite: discard staged; fail without advancing p
    atomically commit staged entries and stream.next_position=p+1
    return logits                               # predicts token AFTER this input

generate(request_id, prompt, model, cfg, maximum_new_tokens, EOS):
    # Each physical prompt slot supplies valid, request_id, logical_index and token_id.
    # A single unpadded input uses valid=true and logical_index=0,1,... in input order.
    require maximum_new_tokens is a nonnegative integer
    generated = []
    if maximum_new_tokens == 0: return request_id, generated
    selected = [slot for slot in prompt if slot.valid and slot.request_id == request_id]
    selected = sort(selected, by=logical_index)
    require [slot.logical_index for slot in selected] == [0..length(selected)-1]
    tokens = [slot.token_id for slot in selected]
    if tokens is empty:
        require model has a valid beginning token, otherwise fail before creating a stream
        tokens = [model.beginning_token]
    stream = empty_stream(request_id, signature=(model,cfg))
    for token in tokens:
        logits = append_token(token, stream, model, cfg)
    while length(generated) < maximum_new_tokens:
        choice = smallest_id_at_max(logits)     # deterministic tutorial policy
        if choice == EOS: break
        generated.append(choice)
        if length(generated) < maximum_new_tokens:
            logits = append_token(choice, stream, model, cfg)
    return request_id, generated
```

For an all-padding prompt and a positive generation budget, prefill the model-defined beginning token or reject the request if the model has none. A zero budget returns an empty sequence before prefill. For a two-token prompt batched beside a longer, differently padded prompt, the next real token of the first stream starts at position 2, regardless of the batch width. If a sliding window of two retains absolute positions 1 and 2, the next token uses 3. Reading a cache length of two as its position would silently alter relative scores. One-shot masked causal evaluation and token-by-token decoding agree in mathematical arithmetic with deterministic layers, identical positions, weights, masks, token history and window in **every layer**. In a multi-token chunk, mask each new query against its own prefix, including its current key. A shared prompt cache is safe only for the identical prefix and signature. On branching, duplicate or safely share the prefix then keep each branch's appends private. A scheduler that packs, reorders or left-pads requests must retain request IDs, stream states and per-stream positions together when returning generated sequences. An isolated packed document starts fresh even when a physical row continues. Training usually uses the entire masked tensor without a persistent inference cache.

A different scale or base can change previous hidden states in deeper layers. Re-rotating stored keys or extending a trigonometric table alone cannot repair those states. Start from an empty stream and replay the complete original token prefix with the new rule. If the full history is unavailable, reject reuse or start a new request with an explicitly chosen shorter history. Fresh allocation at a greater length with the **same** frequencies and positions only extends table storage. A windowed decoder also needs its original history to reproduce earlier multi-layer states after reconfiguration. Store the logical positions as integers, form angles in sufficient precision and check that adjacent large positions remain distinguishable before casting trigonometric results to model precision.

## Change the supported context deliberately

For an existing rotary decoder trained at length $L_0$, Chen et al. propose position interpolation. Choose a fixed target length $L_1>L_0$. If the old checkpoint uses scale $s_0$, set $s=s_0 L_1/L_0$ for every query and key. Chen et al. start from $s_0=1$. The new angle is $p\theta_j/s$. The unscaled old coordinate corresponding to each new index is $pL_0/L_1$, in the half-open length range $[0,L_0)$. The last coordinate is $(L_1-1)L_0/L_1$, which can exceed the largest old integer $L_0-1$. Short displacements also shrink. Old-context scores can change immediately. A fixed scale still gives the relative-phase identity at every layer. Changing the rule midway through one cached request changes the model that produced its prefix. [Chen et al., Sections 2.2–3.4](https://arxiv.org/html/2306.15595v2)

```text
interpolate(checkpoint, L0, L1):
    require checkpoint already uses fixed rotary frequencies and compatible full-context causal mask
    require L1 >= L0 > 0, and host mask, indexing, memory and attention support L1
    require checkpoint.cfg.max_length == L0 and fixed checkpoint.cfg.scale > 0
    candidate = deep_copy(checkpoint model and full config, preserving weight aliases)
    # Copy all weights, norms, tokenization, base, rotary width, layout and causal mask policy.
    candidate.cfg.scale = checkpoint.cfg.scale * (L1/L0)
    candidate.cfg.max_length = L1; reset new training optimizer, step and inference caches
    rebuild angle table for all applicable positions via rotate's angle formula
    require finite, distinct intended positions and unchanged weight values/aliasing
    return candidate

continuation_loss(candidate, documents):
    # Fixed config for the batch. Use one sequence of <= L1 tokens per example,
    # or impose a block-diagonal causal mask on packed examples. No inference cache.
    # Parallel forward is exactly the causal host in append_token with dropout disabled
    # for this tutorial host; below evaluates the same operations with gradient tracking.
    loss_sum = 0; count = 0
    for document in documents:                 # fields id and token array ids
        tokens = document.ids; require length(tokens) <= candidate.cfg.max_length
        s = empty_stream(document.id, signature=(candidate,candidate.cfg))
        for t in 0..length(tokens)-2:
            logits = append_token(tokens[t], s, candidate, candidate.cfg)
            # Here s is a functional differentiable sequence of per-layer K/V tensors.
            # Preserve graph links across positions in this example; do not detach cache entries.
            loss_sum -= log_softmax(logits)[tokens[t+1]]; count += 1
    return loss_sum, count

# Sum losses/counts over the update, differentiate, then apply the finite-step/skip
# contract of complete_update using continuation_loss in place of masked_forward.
# Validate on held-out short and target-length inputs at fixed checkpoint/scale.
# At deployment pass the selected model and its same fixed cfg to generate.
```

With original scale $s_0=1$, $L_0=2$ and $L_1=4$, the first pair acquires an angle difference of 0.5 radians per neighboring token instead of 1. With $q=e_0$ and $k=e_1$ the raw logit changes from $-\sin(1)$ to $-\sin(0.5)$. At scale one the same-weight duplicate should match all original logits to numerical tolerance. At scale two, adjacency and long-distance scores can change before the first gradient step. No trainable frequency or zero-initialized branch must open first. Unless frozen, existing attention, feed-forward, embedding, normalization and output parameters with nonzero gradients can update immediately. The fixed scale is chosen outside the optimizer, and a shared embedding remains one parameter. This distinguishes weight reuse from exact function preservation. The analogous change to an absolute-position encoder is an architectural replacement requiring renewed training. Its old learned position table has no general exact conversion into rotary angles.

**Training comparison.** First measure unchanged weights and one fixed recipe at both scales. Include ordinary continued training at the target length with the original frequencies, on the same document mix, target tokens per update, compute allowance and seeds. Treat batches, total token targets and optimizer updates as different budgets. If the new run is unstable, compare the baseline peak rate with a smaller one under equal tuning budgets on both arms. Preserve the baseline's warmup, post-warmup rule, parameter groups and clipping for the first comparison, recreate optimizer state consistently in both arms, and extend duration only when matched validation curves have not plateaued within the available budget. Abrupt early updates or deteriorating short-context results motivate a lower peak or longer warmup. Persistent underfitting at stable updates motivates testing a longer run against the same control. Track short- and long-context losses separately. Keep an untouched test set until the scale, rate and duration have been chosen.

Chen et al.'s LLaMA continuation used next-token prediction and Adam with decoupled weight decay (AdamW), moments 0.9 and 0.95, weight decay zero, 20 steps of linear warmup from one tenth of peak, and typically 1,000 updates for interpolation. The peaks were $2\times10^{-5}$ for 7B/13B and $10^{-5}$ for 33B/65B models. Their usual direct fine-tuning comparator ran 10,000 steps. These are resource- and model-specific settings. Their language modeling, passkey retrieval and short-context measurements motivate checking all three outcomes. Later LongRoPE searches scale factors by frequency and by position and adds short-context readjustment. Its extra search, fine-tuning and validation complicate attribution. Uniform scaling is the smaller initial comparison when a fixed extension is needed. [Chen et al., Sections 3.1–3.4](https://arxiv.org/html/2306.15595v2) · [Ding et al., Sections 2–4](https://arxiv.org/html/2402.13753v1)

**Rejection test.** Declare an acceptable short-context loss or task regression from baseline repeat variation, a minimum long-context retrieval or task improvement and a feasible memory/latency budget before selecting a model. Use held-out documents with the same tokenization, insert controlled evidence near the start, middle and end, vary distractors, and measure answer correctness as well as token loss. Compare target-length unscaled training, fixed interpolation with and without training, and the short-context baseline on shared lengths. Reject the extension if it misses the long-context target, exceeds the short-context tolerance or cannot serve within the budget. If direct and interpolated models both improve on receiving more text, that observation cannot identify a frequency-specific gain. A failed retuning attempt alone cannot distinguish lost short-range resolution from insufficient updates or unsuitable training data.

## What the figures and experiments establish

**Figure 1, p. 5.** Each input row is a token. The repeated colors along a row identify coordinate pairs, each assigned its own frequency. The inset carries one pair and one position into a rotated two-dimensional vector, which returns to the corresponding place in the output row. Nothing in the picture sends that token's value vector or another token's features into the rotation. The first mixing of tokens happens later through attention. The boxes label queries/keys and the equations specify post-projection rotation. [Figure 1 and Eqs. 13–16](https://arxiv.org/pdf/2104.09864v5)

**Figure 2, p. 8.** The horizontal axis is relative distance out to roughly 250. The vertical axis is a relative upper-bound quantity. The blue curve falls overall and oscillates markedly. There is no learned head, dataset, confidence band or attention probability in the figure. To derive the bound, write $h_j$ for the complex query–conjugate-key product of pair $j$, $M=d/2$, $h_M=0$, and $S_i(\Delta)=\sum_{j=0}^{i-1}\exp(\mathrm{i}\Delta\theta_j)$. Summation by parts gives

$$
\left|\sum_{j=0}^{M-1}h_j\exp(\mathrm{i}\Delta\theta_j)\right|
\leq \max_{0\le j<M}|h_{j+1}-h_j|\sum_{i=1}^{M}|S_i(\Delta)|.
$$

The plotted factor averages the partial-sum magnitudes. The other factor depends on the query and key. Cancellation across frequencies can favor some shorter offsets on this finite range. Put all content in the first pair and set $q=k=(1,0)$ there. The raw score is $\cos(\Delta)$, which rises between offsets 3 and 6. Even the score bound from orthogonality, $|q^\top R(\Delta)k|\leq\|q\|_2\|k\|_2$, places no order on distances. Softmax also compares all other allowed keys. [Figure 2 and Eqs. 35–37](https://arxiv.org/pdf/2104.09864v5)

**English translation and language modeling.** On WMT 2014 English–German (about 4.5 million sentence pairs), Table 1 reports 27.5 versus 27.3 Bilingual Evaluation Understudy (BLEU) for RoFormer versus Transformer-base. Both use the shared 37k subword vocabulary, the average of five final checkpoints, beam width 4 and length penalty 0.6. A 0.2-point difference without variation across runs does not establish a general translation advantage. Figure 3 left shows lower **training** MLM loss for RoFormer than BERT on English BookCorpus and Wikipedia. Both curves flatten, with a small gap late in training. Section 4.2 states 100,000 steps, batch size 64, maximum length 512 and AdamW at $10^{-5}$. The step axis extends to 250,000. Its description of BERT as using sinusoidal encoding also conflicts with original BERT's learned input position table. The exact baseline variant and curve span therefore remain uncertain. Figure 3 right shows lower training loss for a 12-layer, width-768, 12-head character Performer on enwik8 with rotary encoding, under the reported common length 1,024, batch 128 and rate $10^{-4}$. Neither panel shows held-out loss, wall-clock time or seed variation. The paper itself leaves the cause of faster convergence open. [Su et al., Table 1 and Figure 3](https://arxiv.org/pdf/2104.09864v5) · [Original BERT embedding implementation](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/modeling.py#L485-L523)

**English fine-tuning.** Table 2 reports validation results after three epochs, length 512, batch 32 and a learning-rate search from $2\times10^{-5}$ through $5\times10^{-5}$. RoFormer exceeds the BERT row on paraphrase F1 (MRPC 89.5 versus 88.9), semantic similarity Spearman correlation (STS-B 87.0 versus 85.8), and duplicate-question F1 (QQP 86.4 versus 71.2). It is lower on sentiment accuracy (SST-2 90.7 versus 93.5), question inference (QNLI 88.0 versus 90.5) and natural language inference in both domains (MNLI matched/mismatched 80.2/79.8 versus 84.6/83.4). The paper gives no uncertainty estimates or per-seed selection record. Confirm split, threshold and metric implementation before interpreting the unusually large QQP difference. [Su et al., Table 2 and Section 4.3](https://arxiv.org/pdf/2104.09864v5)

**Chinese case matching.** Table 3 distinguishes word-level WoBERT/RoFormer from character-level BERT/NEZHA. Table 4 changes length, batch size and number of updates in six successive stages on approximately 34 GB of Chinese text. Lengths are 512, 1,536, 256, 128, 1,536 and 512. The fifth stage's 67.4% pretraining accuracy follows an earlier stage at the same length. Its result mixes training history, context and optimization. Table 5 uses 8,964 legal case triples split in proportions of 60%, 20% and 20%. The cutoff applies to the **combined pair**, not to each case independently. At 512 the test scores are 67.77% for BERT, 68.10% for WoBERT and 68.29% for RoFormer. RoFormer at 1,024 reaches 69.79%. The within-RoFormer change is 1.50 percentage points. Against WoBERT-512 the difference is 1.69 points. Table 5 has no WoBERT-1024 comparator. To isolate the rotary mechanism, match tokenization, crop lengths, visible evidence, initialization, pretraining token budget and tuning allowance. Report results separately for pairs whose relevant evidence survives the shorter cutoff. [Su et al., Tables 3–5](https://arxiv.org/pdf/2104.09864v5) · [Release input pairs](https://github.com/ZhuiyiTechnology/roformer/blob/dfc678ad506fc527ba17ead8db23cbe4d947a9b4/finetune_scm.py#L53-L75)

## When the input or resource budget changes

| Application | What the model can use | Decision and limit |
|---|---|---|
| Bidirectional document or pair classification | Ordered tokens in one logical example, jointly encoded sentence types, supervised labels and a trained readout | Reuse a tokenizer-compatible encoder. Pool valid hidden states and tune the head. Check performance by actual input length and by what truncation removes. |
| Causal generation | A trained causal model, ordered prompt, previous layer states and a next-token head | Reuse rotary weights, a matching coordinate rule and an independent cache per stream. Validate incremental logits, then measure generated-task outcomes. A bidirectional MLM checkpoint and its readout alone do not provide this decoder. |
| Stream with an associative feature-map attention head | A fixed positive feature map, ordered tokens, a separable allowed-prefix or full-document set | Eq. 19 gives bounded-size sufficient state per head. It changes the weighting rule relative to softmax, so simply retaining a softmax checkpoint's projections does not preserve its outputs. |
| Unordered records or unrelated query/key coordinate systems | A row number or an arbitrary source/target token index can be supplied, but has no shared displacement meaning | Input permutations can now change scores for accidental reasons. Use an order justified by the task, or a set/relational model. Relative coordinates across independently tokenized source and target streams require an explicit alignment before interpreting the offset. |

For $N$ tokens in one head, rotation takes $O(Nd)$ work. A shared sine/cosine lookup of length $N$ and rotary width $r$ takes $O(Nr)$ space, or compute angles as needed. It adds no learned position parameters. Dense scoring and value aggregation still cost $O(N^2(d+d_v))$ per head. A straightforward implementation materializes $O(N^2)$ scores. Fused exact attention can change storage and memory traffic while retaining pairwise work. Projection, feed-forward and vocabulary heads still contribute training and inference costs. Backward propagation and the optimizer add activation storage, gradient work and parameter state for the host model. Validation incurs full forwards at the tested lengths plus generation for retrieval evaluations. [Dense attention and memory-aware implementation](flashattention-2022-io-aware-attention.md)

For a causal dense head with $T$ retained keys and values the cache uses $O(T(d+d_v))$ space per layer and head. Each new query attends to those entries in $O(T(d+d_v))$ work, beyond projections and feed-forward layers. Prefilling remains quadratic in prompt length for full attention. The Eq. 19 feature head instead takes $O(N f d_v)$ work and $O(f d_v+f)$ inference state at feature width $f$ and value width $d_v$, ignoring feature-map construction. A complete update must also count the backward pass, and step-to-step cache reuse is invalid across optimizer updates. A twice-longer dense sequence has roughly four times as many query/key pairs per example. A same-token-budget comparison then uses fewer examples. Compare total compute along with update count and vocabulary loss.

## Sources, checks and open questions

Source inspection covers the supplied v5 manuscript, the journal record, both author repositories, original predecessors and later decoder/conversion/interpolation evidence. The supplied preprint and its tables are the basis for the empirical claims. Missing experimental revisions, raw curves, random seeds, uncertainty intervals and a matched 1,024-token WoBERT control keep causation and extrapolation open. Direct equivalence checks in this report are algebra and hand traces. No checkpoint, model, training or generation was run. The report records how to decide whether a port preserves a computation and how to test a changed position rule. It supplies no local evidence of task gains, deployment or benefit from using the extraction skill. Source and visual inspection
