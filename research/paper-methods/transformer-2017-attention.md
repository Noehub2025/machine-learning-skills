# Transformer sequence transduction: construction, use, and limits

Notation revision, 2026-11-09: mathematical expressions use LaTeX; executable-style pseudocode remains code. That notation revision changed only the presentation. The revised relation-index procedure now defines its mapping, integration and checkpoint state.

## Conclusion and scope

The Transformer replaces sequence-aligned recurrent or convolutional mixing with attention over representations. Its useful construction combines learned query/key/value projections, several attention heads, positional information, position-wise transformations, residual paths, normalization, and an autoregressive output contract. Attention alone is not a complete translation system. Parallel training does not remove sequential dependence when generating unknown output tokens.

The primary source is the supplied 15-page *Attention Is All You Need* PDF by Vaswani et al. Its first page identifies **arXiv:1706.03762v5, 6 December 2017**, despite the local filename's 2023 date. The [version record](https://arxiv.org/abs/1706.03762v5) confirms that identity. All page references below refer to this supplied version. All 15 pages were visually inspected, including the architecture, attention diagrams, tables, and appendix attention plots.

This study teaches the original encoder-decoder model with normalization **after** each residual addition. The pseudocode is original and framework-neutral. It is not an executed implementation or a reproduction of the reported scores. Explicit teaching choices fill some contracts without claiming to recover the original training program. Later methods and candidate changes are identified separately. No target dataset, trained checkpoint, or compute budget was supplied.

## Method coverage and inherited foundations

| Method or choice | Role and treatment |
| --- | --- |
| Scaled dot-product attention | Core learned mixing operation; shapes, softmax axis, masking, numerical boundary, and gradients below. |
| Multi-head attention | Separate learned projections, head-wise mixing, concatenation, and output projection; used in three distinct data relationships. |
| Encoder-decoder stack | Complete assembly with position-wise feed-forward networks, residual paths, layer normalization, and parameter ownership. |
| Positional encoding | Sine/cosine construction, embedding scaling, and what it does and does not establish. |
| Training and generation | Shifted targets, admissible information, smoothed objective, updates, training termination, and bounded beam decoding. |
| Training/evaluation recipe | Tokenization, batching, regularization, checkpoint averaging, and benchmark conditions; inherited choices kept separate from attention's contribution. |
| Constituency parsing | Published transfer, with changed output length and decoding; not a new attention algorithm. |
| Complexity and head visualizations | Evidence for engineering choices and hypotheses, not standalone algorithms or proofs of causal importance. |

[Bahdanau, Cho, and Bengio, section 3](https://arxiv.org/html/1409.0473v7#S3) already compute a learned alignment distribution and a weighted sum of source annotations for each output step. The recurrent decoder still produces its state sequentially. The Transformer keeps conditional sequence prediction and source-target attention but replaces within-sequence recurrence with masked or unmasked self-attention. It does not invent attention or the encoder-decoder factorization.

[Gehring et al., sections 2-3](https://proceedings.mlr.press/v70/gehring17a/gehring17a.pdf) already use convolutional sequence models with parallel training-position computation and attention in decoder layers. The Transformer's all-pairs mixing offers a short route between positions instead of requiring stacked local convolutional routes. Parallel training is therefore not an invention unique to attention. Residual connections, layer normalization, learned token embeddings, subword tokenization, dropout, and Adam are inherited components. The source's sections 2-3 and references identify these dependencies; chronology alone does not establish undocumented influence.

## What the diagrams and results establish

| Source | Consequential reading |
| --- | --- |
| Figure 1, p. 3 | Source embeddings feed the encoder. Shifted target embeddings feed the decoder. Decoder cross-attention receives encoder outputs as memory. Each sublayer has its own residual addition followed by normalization. Repeated layers have the same design, not tied weights. |
| Figure 2, p. 4 | Compute query-key scores, scale, mask, normalize, then multiply values. Each head has separate projections. Concatenation precedes the final linear projection; averaging the heads is a different construction. |
| Table 1, p. 6 | The attention-mixing term has quadratic sequence dependence and a short graph path. Its per-layer sequential-operation entry concerns known representations, not end-to-end autoregressive generation. Projection and feed-forward costs still matter. |
| Tables 2-3, pp. 8-9 | Test comparisons and development-set variations use different checkpoint policies. Width, heads, training steps, dropout, and decoding conditions must accompany results. |
| Table 4 and section 6.3, pp. 9-10 | Parsing changes the task and data regime; its four-layer model and longer decoding settings are not the base translation configuration. |
| Figures 3-5, pp. 13-15 | Selected layer-five encoder heads show different attention patterns. These are selected examples of weights, not interventions proving which head caused the output or every head's necessity. |

Table 2 reports Workshop on Machine Translation (WMT) 2014 English-to-German test scores of 27.3 for the base model and 28.4 for the big model using the Bilingual Evaluation Understudy (BLEU) metric. These are whole trained systems, not a controlled replacement of one operation. Training-cost estimates use time, device count, and estimated sustained throughput; they are not portable wall-time guarantees. The source is internally inconsistent for English-to-French: Table 2 and the abstract give 41.8, while section 6.1's paragraph gives 41.0. This study retains that discrepancy rather than silently selecting a number.

Table 3's English-to-German **newstest2013 development** comparison uses no checkpoint averaging. At the stated base width, one head gives 24.9 BLEU, eight heads 25.8, and 32 heads 25.4. Head dimensions change as the count changes. This supports a conditional tradeoff between multiple mixing patterns and each head's width; it does not establish eight as universally optimal. Learned position embeddings give 25.7 versus the sinusoidal base's 25.8. That comparison does not demonstrate reliable extrapolation to longer sequences. Reported perplexity is per subword unit, not per word.

Three later findings change the interpretation or use decision:

- [Voita et al., sections 6.1-6.3](https://arxiv.org/html/1905.09418v2#S6) prune a previously trained model with learned gates and a regularized objective. Their encoder-pruning experiment freezes the decoder while fine-tuning the encoder. It shows that many trained heads can be removed in that setting; it does not show that an equally sparse model trained from scratch is equivalent. Inspect output sensitivity and retraining conditions, not only attractive attention plots, when choosing head count.
- [Xiong et al., section 3 and Table 1](https://arxiv.org/html/2002.04745v2#S3) connect normalization placement to initialization-time gradient scale under their assumptions. Pre-normalization uses $x+F(\operatorname{LN}(x))$, with final normalization at the stack output, instead of $\operatorname{LN}(x+F(x))$. This makes normalization, initialization, and warm-up a coupled design decision. The theory and experiments do not isolate the exclusive cause of the 2017 model's gains or justify removing warm-up from every variant.
- [Dao et al., sections 2.2-3.2](https://arxiv.org/html/2205.14135v2#S3) compute exact dense attention through tiled computation and recomputation without materializing the full score matrix in external memory. This changes the memory-access cost while retaining dense pair interactions. Quadratic score storage is not an unavoidable semantic requirement of attention; dense arithmetic still grows quadratically. A sparse architectural change needs comparison against an efficient exact implementation, not just a naive materialization.

The source authors' short-path and scaled-score arguments are useful mechanisms, not a complete causal decomposition. Scaling has a variance rationale when query/key components have the stated independence and unit-variance assumptions; trained representations need not retain those assumptions. To identify an effect in a new project, keep tokenization, information access, model width, optimization, training budget, and decoding fixed where possible, and state what remains unmatched. No such experiment was performed here.

## Implement the method

### 1. Define tokens, positions, and prediction targets

Use batch size $B$, source length $S$, target length $T$, model width $d$, head count $h$, and feed-forward width $f$. Tensors use $[\mathrm{batch},\mathrm{position},\mathrm{feature}]$ before head splitting. Indices start at zero; slices exclude the end. For the base model, $d = 512$, $h = 8$, $d_k = d_v = 64$, $f = 2048$, and each stack has six layers. These are published settings, not required constants.

Fit and freeze the tokenizer and token-to-index mapping on the permitted training corpus. The source uses a shared source-target byte-pair vocabulary of about 37,000 tokens for English-German; English-French uses 32,000 word pieces with a different corpus (section 5.1). Preserve the exact learned tokenizer and normalization for checkpoint reuse. This paper alone does not supply a complete tokenizer artifact or reproducible evaluation signature.

For this tutorial, define distinct beginning-of-sequence (`BOS`), end-of-sequence (`EOS`), and padding (`PAD`) symbols. Append `EOS` to each source. With target tokens $[a,b,\mathrm{EOS}]$, teacher-forcing input is $[\mathrm{BOS},a,b]$, and labels are $[a,b,\mathrm{EOS}]$. Pad after constructing these sequences. Teacher forcing means using known previous target tokens during training, while predicting the next token. Shift the input and apply the causal mask together. An unshifted target would reveal the current answer through the same-position residual path even if future positions were masked.

Let $E$ have one learned row per vocabulary token and width $d$. For a compatible shared vocabulary, both embeddings and the output projection use this same parameter matrix. Sharing a shape is insufficient if source and target token indices mean different things. The tutorial's predictive class set $C$ contains lexical tokens and `EOS`, excluding `BOS` and `PAD`; output logits use $E[C]$, and labels are mapped to their indices within $C$. This explicit class policy is a teaching choice, not a recovered detail of the original release.

For even $d$, define, for $i=0,\ldots,d/2-1$:

$$
\begin{aligned}
\operatorname{PE}_{s,2i}&=\sin\!\left(\frac{s}{10000^{2i/d}}\right),\\
\operatorname{PE}_{s,2i+1}&=\cos\!\left(\frac{s}{10000^{2i/d}}\right),\\
\mathrm{embedded}&=\operatorname{dropout}\!\left(\sqrt d\,E[\mathrm{token\_ids}]+\operatorname{PE}[\mathrm{positions}],\mathrm{rate},\mathrm{mode}\right).
\end{aligned}
$$

Here $s$ denotes a position.

Source and target positions each start at zero for an unpadded sequence. The scale multiplies the token embedding, not the positional term. For $d = 4$, position zero is $[0, 1, 0, 1]$; position one is $[\sin(1),\cos(1),\sin(0.01),\cos(0.01)]$. Sine/cosine shifts can be expressed as rotations within each frequency pair. That algebra does not ensure that learned attention will use the rotations or generalize to any length. Sources: sections 3.4-3.5, pp. 5-6.

### 2. Compute one attention head without hiding the mask

After projection, $Q$ is $[B,L_q,d_k]$, $K$ is $[B,L_k,d_k]$, and $V$ is $[B,L_k,d_v]$. The key and value positions must refer to the same objects. $\mathrm{allowed}_{b,i,j}$ states whether query $i$ may use key $j$. The normalization axis is the key axis $j$, separately for each query.

```text
function attention(Q, K, V, allowed, query_valid):
    scores = Q @ transpose_last_two_axes(K) / sqrt(d_k)
    for each batch b and query i:
        J = indices j where allowed[b,i,j]
        if not query_valid[b,i]:
            output[b,i] = zeros(d_v)
            continue
        require J is nonempty
        m = max(scores[b,i,J])
        for j in J: weight[j] = exp(scores[b,i,j] - m)
        denominator = sum_j_in_J(weight[j])
        output[b,i] = sum_j_in_J(weight[j] * V[b,j]) / denominator
    return output
```

This restricted-index form means forbidden logits receive negative infinity before softmax; it also defines the all-masked boundary explicitly. Do not apply an ordinary softmax to an all-negative-infinity row. Reject a valid query with no admissible key, or design a documented sentinel; do not conceal it as a normal observation. Padded query outputs are ignored. Later residual or feed-forward operations can make padded rows nonzero, so key masks must still be carried through every layer.

With two equal zero logits and scalar values $[2, 6]$, both keys allowed gives $4$; allowing only the first gives $2$. Multiplying the already normalized $[0.5, 0.5]$ by $[1, 0]$ without renormalizing would give $1$, which is a different computation. This is an analytical boundary example, not a numerical program result.

The translation objective trains all projections through this computation. For a valid row with probabilities $p$ and incoming derivative $g=\nabla_p\mathcal{L}$, the logit derivative, with $\odot$ denoting elementwise multiplication and $\mathbf{1}$ the all-ones vector, is $p\odot\left(g-\left(\sum_j p_jg_j\right)\mathbf{1}\right)$; forbidden entries have zero derivative. The score's $\frac{1}{\sqrt{d_k}}$ also enters derivatives to queries and keys. Values receive weighted derivatives. There is no external supervision target for an attention matrix, no hard argmax in training attention, and no stop-gradient on the residual connection.

### 3. Introduce multiple learned heads

For each head $a$, learn $W^Q_a$ and $W^K_a$ of shape $[d,d_k]$, and $W^V_a$ of shape $[d,d_v]$. Learn $W^O$ of shape $[hd_v,d]$.

```text
function multi_head(query_states, memory_states, allowed, query_valid):
    for a in 0..h-1:
        Q = query_states @ WQ[a]
        K = memory_states @ WK[a]
        V = memory_states @ WV[a]
        head[a] = attention(Q, K, V, allowed, query_valid)
    return concatenate_features(head[0], ..., head[h-1]) @ WO
```

Each head can form a different distribution before the results mix through $W^O$. Splitting the output of one already computed attention distribution does not implement this operation. The base shape path is $[B,L_q,512]$ to eight $[B,L_q,64]$ heads, concatenated back to $[B,L_q,512]$. Fused projections must reshape and transpose so the position and head axes keep these meanings. Sources: Figure 2 and section 3.2.2, pp. 4-5.

### 4. Build the three information relationships and the stacks

| Attention use | Queries | Keys and values | Allowed keys |
| --- | --- | --- | --- |
| Encoder self-attention | Current source states | Same source states | Valid source positions, with no causal restriction for offline translation. |
| Decoder self-attention | Current shifted-target states | Same shifted-target states | Valid target-input positions $j \le  i$. |
| Decoder cross-attention | States after decoder self-attention | Final encoder states | Valid source positions, regardless of target position index. |

Combine key padding and causal restrictions; a triangle alone does not remove padding. Do not apply a target-length triangle to cross-attention: source and target positions are different objects. This tutorial uses one example per batch row. Packed examples require segment-membership restrictions in addition to padding and causality, or tokens from different examples can mix.

Layer normalization ($\operatorname{LN}$) centers and rescales the $d$ features **of one token**, then applies learned feature scales and offsets. For each token vector $u$, define:

$$
\begin{aligned}
\mu&=\frac{1}{d}\sum_{j=0}^{d-1}u_j,\\
\sigma^2&=\frac{1}{d}\sum_{j=0}^{d-1}(u_j-\mu)^2,\\
\operatorname{LN}(u)_j&=\gamma_j\frac{u_j-\mu}{\sqrt{\sigma^2+\epsilon_{\mathrm{LN}}}}+\beta_j.
\end{aligned}
$$

Here $\gamma$ and $\beta$ have shape $[d]$ and belong to that normalization instance. The variance is the mean squared deviation, with divisor $d$, not the unbiased sample estimate with divisor $d-1$. Gradients pass through the computed mean and variance. The illustrative build uses $\epsilon_{\mathrm{LN}}=10^{-6}$, inside the square root and distinct from Adam's epsilon. This matches the inspected [Tensor2Tensor normalization primitive](https://github.com/tensorflow/tensor2tensor/blob/bafdc1b67730430d38d6ab802cbd51f9d053ba2e/tensor2tensor/layers/common_layers.py#L697), but does not authenticate the original experiment's numerical setting; preserve a reused checkpoint's setting. [Ba et al., section 3](https://arxiv.org/html/1607.06450v1#S3) supplies the per-example centering and scaling construction. With constant features, the centered vector is zero, so positive epsilon makes the output equal to $\beta$ rather than undefined. This is an analytical boundary check.

$\operatorname{LN}$ does not normalize across sequence positions or use saved batch statistics. Dropout randomly zeros selected values during training and rescales the retained ones by $\frac{1}{1-\mathrm{rate}}$; it is disabled at inference.

```text
function post_norm_residual(x, change, LN, mode):
    return LN(x + dropout(change, residual_rate, mode))

function feed_forward(x):
    return max(0, x @ W1 + b1) @ W2 + b2
    # W1: [d,f], W2: [f,d]; biases: [f] and [d]

function encode(source_input, source_mask, source_valid, mode):
    x = source_input
    for each encoder layer l:
        x = post_norm_residual(x,
            MHA_l(x, x, source_mask, source_valid), LN_attn_l, mode)
        x = post_norm_residual(x, FFN_l(x), LN_ffn_l, mode)
    return x

function decode(target_input, encoder_output, target_mask,
                cross_mask, target_valid, mode):
    x = target_input
    for each decoder layer l:
        x = post_norm_residual(x,
            SelfMHA_l(x, x, target_mask, target_valid), LN_self_l, mode)
        x = post_norm_residual(x,
            CrossMHA_l(x, encoder_output, cross_mask, target_valid),
            LN_cross_l, mode)
        x = post_norm_residual(x, FFN_l(x), LN_ffn_l, mode)
    return x @ transpose(E[C])
```

`MHA` and `FFN` in the stack name the multi-head attention and feed-forward computations defined above. Every layer and attention use owns separate projections, feed-forward parameters, and normalization parameters. Feed-forward weights are shared over positions within a layer, not across depth. The encoder output remains in the differentiation graph during training. These choices reconstruct Figure 1, including the cross-attention memory and the post-addition normalization order.

The teaching path uses the embedding and residual dropout specified in section 5.4, with no additional internal attention or feed-forward dropout. A selected implementation may add those operations and must identify them. The inspected [Tensor2Tensor definitions, `transformer_base_v1` and `transformer_base_v2`](https://github.com/tensorflow/tensor2tensor/blob/bafdc1b67730430d38d6ab802cbd51f9d053ba2e/tensor2tensor/models/transformer.py#L1772) differ in attention/hidden dropout, normalization routing, and warm-up. That current repository snapshot clarifies variant differences; it is not proof of the exact 2017 experiment configuration. Do not call a current default “the original Transformer.”

### 5. Connect the objective, updates, and termination

For a nonpadding label $y$, let $p=\operatorname{softmax}(\mathrm{logits})$ over the predictive class set $C$. This tutorial defines label smoothing as $q=(1-\epsilon_{\mathrm{LS}})\operatorname{one\_hot}(y)+\frac{\epsilon_{\mathrm{LS}}}{\lvert C\rvert}\mathbf{1}$, with $\epsilon_{\mathrm{LS}}=0.1$ as the published smoothing magnitude. Thus the target class also receives its uniform share. Minimize $-\sum_{c\in C}q_c\log p_c$, implemented with log-softmax for numerical stability. This class set and smoothing convention are explicit tutorial choices; the source does not fully specify special-token treatment. Sum losses over valid labels, including `EOS`, and divide by their count. Padding labels contribute neither loss nor denominator. Reject a batch with no valid target labels.

```text
embed(ids, mode):                        # [B,L], even width d, zero-based positions
    for b,s and k in [0,d/2):
        angle = s / 10000**(2*k/d)
        position[s,2*k:2*k+2] = [sin(angle), cos(angle)]
    return dropout(sqrt(d)*E[ids] + position, embedding_rate, mode)

translation_loss(source_words, target_words):
    for each example b:                   # words here are already token IDs
        src[b] = source_words[b] ++ [EOS]
        labels[b] = target_words[b] ++ [EOS]
        prev[b] = [BOS] ++ target_words[b]
    right_pad_with_PAD(src); right_pad_with_PAD(labels); right_pad_with_PAD(prev)
    s = src != PAD; t = labels != PAD
    src_mask[b,i,j] = s[b,i] and s[b,j]
    tgt_mask[b,i,j] = t[b,i] and t[b,j] and j <= i
    cross_mask[b,i,j] = t[b,i] and s[b,j]
    memory = encode(embed(src, train), src_mask, s, train)
    logits = decode(embed(prev, train), memory, tgt_mask, cross_mask, t, train)
    require sum(t) > 0 and every valid label belongs to C
    loss = 0
    for b,i where t[b,i]:
        logp = log_softmax(logits[b,i,:], axis=classes)
        loss -= (1-epsilon_LS)*logp[index_in_C(labels[b,i])] + epsilon_LS*mean(logp)
    return loss / sum(t)
```

With target $[a,b]$, the query that predicts $b$ receives $a$ at its own position and has legal decoder keys 0 and 1. Its label index refers to $b$ in the ordered class list $C$. For two equiprobable classes its smoothed loss is $\log 2$. The paper supplies positional frequencies and smoothing magnitude. The special tokens, restricted vocabulary and uniform share above belong to this port. The pinned Tensor2Tensor definitions document distinct model presets. [Paper §§3.2–3.5 and 5.4](https://arxiv.org/abs/1706.03762) [Tensor2Tensor `transformer_base_v1` and `transformer_base_v2`](https://github.com/tensorflow/tensor2tensor/blob/bafdc1b67730430d38d6ab802cbd51f9d053ba2e/tensor2tensor/models/transformer.py)

Initialize each distinct learned matrix independently with a documented variance-controlled initializer. For a concrete teaching implementation, use zero-mean uniform values with variance $\frac{2}{\mathrm{fan}_{\mathrm{in}}+\mathrm{fan}_{\mathrm{out}}}$ for dense matrices, embedding entries with variance $\frac{1}{d}$, zero biases, and normalization scales/offsets equal to one/zero. These are proposed starting choices, not recovered paper settings; the inspected release names a different initializer. Keep tied embedding/output weights as one parameter. Treat initialization and learning rate together when depth or normalization changes.

For Adam, initialize first and second moments to zero. At update $t \ge  1$, after computing the batch gradient $g$, use:

$$
\begin{aligned}
m_t&=\beta_1m_{t-1}+(1-\beta_1)g_t,\\
v_t&=\beta_2v_{t-1}+(1-\beta_2)(g_t\odot g_t),\\
\widehat m_t&=\frac{m_t}{1-\beta_1^t},\qquad
\widehat v_t=\frac{v_t}{1-\beta_2^t},\\
\eta_t&=d^{-1/2}\min\!\left(t^{-1/2},\;t\,t_{\mathrm{warmup}}^{-3/2}\right),\\
\theta_t&=\theta_{t-1}-\eta_t\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon_{\mathrm{Adam}}}.
\end{aligned}
$$

Here $\theta$ denotes a learned parameter array; products, square roots, and division in Adam's array updates are elementwise.

The source uses $\beta_1 = 0.9$, $\beta_2 = 0.98$, $\epsilon_{\mathrm{Adam}}=10^{-9}$, and $t_{\mathrm{warmup}}=4000$, with 100,000 updates for base and 300,000 for big. The base residual dropout is 0.1. The big setting in Table 3 uses width 1024, feed-forward width 4096, 16 heads, and dropout 0.3; section 6.1 instead uses 0.1 for big English-French. Approximate-length batches contain about 25,000 source and 25,000 target tokens across the stated eight-device setup. These historical settings describe that data and update regime, not a universal schedule.

Reset accumulated gradients at each intended optimizer step. With microbatches, combine loss sums and valid-token counts so padding and microbatch sizes do not change token weights; advance $t$ once per actual update. Persist model parameters, optimizer moments, step, tokenizer, and configuration for resumption. Inference requires model parameters and input/output conventions but not Adam state. Unlike batch normalization, $\operatorname{LN}$ has no running mean to export.

### 6. Generate unknown outputs and interpret reported decoding

Encode each source once in inference mode. Start the decoder with $[\mathrm{BOS}]$. At step $t$, run the shifted prefix through the causal decoder, use the **last** position's logits to predict the next token, append that token, and stop on `EOS` or a declared cap. Greedy argmax is a complete simple route, but it is not the paper's beam-search evaluation. Decode token IDs with the same tokenizer, remove control symbols, and report whether generation hit the cap.

For a concrete beam route, keep $G$ active prefixes and a separate completed set. Accumulate log probabilities, including the probability of `EOS`. Rank completed candidates by $\frac{\log P(\mathrm{sequence})}{\left((5+\ell)/6\right)^\alpha}$, where $\ell$ is the output length, excluding `BOS` and counting `EOS`. This uses the length penalty from [Wu et al., section 7](https://arxiv.org/html/1609.08144v2#S7); this tutorial does not add that paper's separate coverage penalty.

```text
active = {([BOS], log_probability=0)}
completed = {}
for length in 1..maximum_output_length:
    candidates = {}
    for prefix, score in active:
        logp_by_token = pair(C, log_softmax(last_logits(full_prefix_decode(prefix))))
        for token in C:
            candidate = (prefix + token, score + logp_by_token[token])
            if token == EOS: add candidate to completed
            else: add candidate to candidates
    completed = best G completed by length-normalized score
    active = best G candidates by cumulative log_probability
    if active is empty: break
if completed is nonempty: return best completed by normalized score
return best active by normalized score, with truncated=True
```

Here `full_prefix_decode` is the embedding-plus-decoder procedure already defined, with fixed encoder memory and inference mode. At a given step, active candidates have equal length. This deliberately simple search runs to the cap unless no active prefix remains; it does not claim to reproduce the paper's unspecified early-termination details. The published route uses beam width four, $\alpha = 0.6$, and maximum output length equal to input length plus 50. Define whether source control symbols count when implementing that cap. Section 6.1 averages the last five base checkpoints and the last 20 big checkpoints before decoding; this is parameter averaging, not averaging their output probabilities. Table 3's ablations omit that averaging.

A cache is an optional execution change. In causal self-attention, previous positions' keys and values can be retained separately for each decoder layer; append only the newly processed position. Cross-attention keys and values from the fixed encoder can also be projected once per decoder layer. Keep the new token's absolute position and matching validity mask. Reorder or copy caches with their beam parents, and discard them between examples or model versions. Full-prefix decoding above avoids this cache dependency and remains the reference computation. Training here uses full sequences without detached hidden-state caches.

### 7. Account for complete costs

For self-attention at length $n$, width $d$, and $d_k=d_v=\frac{d}{h}$, projections cost on the order of $Bnd^2$; query-key and probability-value products cost $Bn^2d$. Materialized scores contain $Bhn^2$ elements. The feed-forward network adds $Bndf$ work and hidden activations of size $Bnf$. Increasing the head count at fixed $d$ leaves the leading attention arithmetic similar but enlarges the number of score elements and narrows each head. Parameter counts alone miss these effects.

Decoder cross-attention adds pair mixing proportional to $BTSd$, plus source and target projections. Training retains or recomputes intermediate states for backward computation. The encoder is parallel over positions once its inputs are known. Autoregressive generation still has $T$ dependent output decisions. Recomputing every decoder prefix makes its total self-attention pair work cubic in generated length; caching reduces that pair work to quadratic while adding persistent per-layer key/value storage. Vocabulary projection, beam expansion, feed-forward work, source cross-attention, and device memory movement remain additional costs.

## Use and adapt the method

Use attention when the allowed collection of objects and their relationships are meaningful inputs to the target decision. Define what each token represents, which objects may interact, what information is available at prediction time, and which output object each state predicts. Shape compatibility is only one condition.

| Setting | Mapping and required changes | Decision and invalid shortcut |
| --- | --- | --- |
| Offline translation | Source tokens form fully visible encoder memory; shifted target tokens form causal queries; lexical next-token objective and decoding remain. | Requires complete source availability. A causal target mask does not make a bidirectional full-source encoder suitable for a streaming service that has not received future source tokens. |
| Image classification | Map patches to $d$-wide vectors, retain spatial identity through positions, use encoder mixing and a classification readout. | [Vision Transformer, section 3.1](https://arxiv.org/html/2010.11929v2#S3.SS1) is a published mapping, but uses pre-normalization and a different activation. Replacing words by patches does not preserve the translation head, tokenizer, checkpoint meanings, or data-scale assumptions. |
| Multivariate forecasting | Map timestamped observed measurements and missingness to states; construct future queries from information actually available at the forecast origin; use a regression or distributional head. | This is a proposed use mapping. Teacher-forced target values and future-derived normalization can leak the answers. Irregular intervals require real time information, not merely row numbers. Reassess autoregressive versus direct horizon outputs and their objectives. |
| Sets or relational objects | Use object features and permitted relation information; preserve permutation correspondence through mixing and a suitable invariant or equivariant readout. | Arbitrary row-order sinusoidal positions impose an unintended meaning. Same tensor shape does not justify transferring text position rules or vocabulary weights. |

The paper's parsing application is a narrower published transfer: a four-layer, width-1024 model predicts a linearized structured output. Section 6.3 uses different data settings, a longer cap of input length plus 300, beam width 21, and length penalty 0.3. Table 4's 91.3 and 92.7 F1 results refer respectively to Wall Street Journal-only and semi-supervised training on the stated test section. These changes show that output structure, sequence lengths, and decoding remain design choices; they do not make every structured prediction a drop-in text task.

| Changed condition | First technical decision | Adjustment signal and coupled choices |
| --- | --- | --- |
| More tokens from longer text, finer patches, or denser time sampling | Recalculate pair work, score storage, and feed-forward cost; compare efficient exact attention before changing the information graph. | Peak memory, throughput, and errors on long-range dependencies determine whether to reduce tokens, sparsify, or change representation. |
| More depth or unstable early updates | Inspect normalization placement, initialization, loss scaling, and warm-up together. | A pre-normalization alternative also changes terminal normalization and checkpoint compatibility; do not change only one line and call it the same recipe. |
| Few observations or strongly local relationships | Consider stronger local restrictions or a simpler sequence model, while preserving necessary long connections. | Extra attention capacity may add tuning and data needs without a useful dependency. Compare task quality at the actual resource limit. |
| Smaller or redundant heads | Keep enough query/key capacity for useful discrimination; assess removing heads only with a defined adaptation path. | Similar-looking weights do not prove dispensability. Measure held-out output changes and cost after any retraining. |
| Online arrivals or restricted information | Rebuild encoder visibility, target visibility, position conventions, and persistent state together. | A correct target triangle cannot undo source-side future information. Previously cached bidirectional states may change when new source tokens arrive. |

These are conditional decisions, not universal head counts, sequence lengths, or numerical tuning ranges. Select initial budgets from the represented objects and required interactions, then adjust the operation causing the observed resource or information problem.

## Specific limits and candidate changes

### Dense pair mixing under a long-sequence budget

The defining dense operation evaluates every allowed query-key pair. Efficient exact kernels can avoid storing all pairs, but cannot simply skip semantically required pairs while claiming the same operation. The source already proposes restricted-neighborhood attention in section 4. [Longformer, section 3.1](https://arxiv.org/html/2004.05150v2#S3.SS1) develops local and global patterns, so sparse connectivity is established prior work, not a new proposal here.

A concrete project candidate is to use local mixing in most encoder layers and a full mixing layer every $k$ layers. This targets offline long inputs where many local transformations are useful but some global comparisons remain necessary. It is a conditional engineering proposal, not a novelty claim or the Longformer algorithm:

```text
for encoder layer l in 0..N-1:
    if (l+1) % k == 0:
        allowed[b,i,j] = source_valid[b,i] and source_valid[b,j]
    else:
        allowed[b,i,j] = source_valid[b,i] and source_valid[b,j]
                         and abs(i-j) <= radius
    x = encoder_layer(x, allowed)
```

For local layers, gather only the allowed neighborhood or use an actual sparse/window kernel. Building all $n^2$ scores and then masking saves no pair arithmetic. Train the changed graph through the same task objective. If every $k$th layer is dense, choose depth so the intended number of dense layers is actually present; $k > N$ removes all full layers. An isolated local layer reaches only its own window; composing $q$ such layers expands the reachable range by at most $q\,\mathrm{radius}$ each way. One full layer restores a global route, but not the same sequence of transformations as repeated full mixing.

Ignoring boundary effects and projection costs, local layers use about $n(2\,\mathrm{radius}+1)d$ pair work; each full layer still uses $n^2d$. Dense layers therefore retain quadratic peak pair work, and a naive dense implementation retains quadratic peak storage. This candidate is appropriate only if less frequent global mixing addresses the actual bottleneck. It does not solve an absolute peak-memory limit by itself. Compare against efficient exact dense attention, pure local mixing, and a shorter or coarser input under a declared budget. Reject the candidate if long-range errors rise without useful measured savings. Neither task benefit nor originality has been established.

### Position semantics that depend on distance or relations

Adding absolute sine/cosine vectors gives positions a representation but does not explicitly parameterize which pairwise distance or edge type should affect compatibility. [Shaw et al., section 3](https://aclanthology.org/N18-2074.pdf) supplies an established relation-aware alternative: add a learned pair vector to a key before scoring, and optionally to its value contribution. For distance, the relation index clips $j-i$ to a selected interval.

The following key-only adaptation retains the checkpoint's absolute positions and changes encoder self-attention. It uses separate tables per layer, shared over that layer's heads. Decoder self-attention and encoder–decoder attention keep their original operations. Shaw et al. describe separate key/value edge contributions and a clipped-distance map. The logarithmic tail and checkpoint conversion below are engineering choices. [Shaw et al., §§3.1–3.3](https://aclanthology.org/N18-2074.pdf)

~~~text
# E>=1 exact distances per sign; T>=1 tail buckets per sign. Positions are original token offsets.
bucket(delta):
    a = abs(delta)
    if a==0: return 0
    k = a if a<=E else E+1+min(T-1,floor(log2(a-E)))
    return k if delta>0 else E+T+k
on_checkpoint_conversion(base):
    for layer in encoder: attach_persistent_parameter(layer,"R",zeros([1+2*(E+T),head_key_width]))
on_encoder_attention_forward(layer,Q,K,V,positions,validity):
    table = layer.R; out = zeros_like(V)  # query and value rows share the encoder grid
    for b,h,i in all_example_head_query_indices(Q):
        if not validity[b,i]: continue
        allowed = indices_where(validity[b,:]); require len(allowed)>0
        for j in allowed:
            row = bucket(positions[b,j]-positions[b,i])
            score[j] = dot(Q[b,h,i],K[b,h,j]+table[row])/sqrt(head_key_width)
        weights = softmax(score[allowed])
        out[b,h,i] = sum(weights[t]*V[b,h,j] for t,j in enumerate(allowed))
    return out
on_save: save_model_and_optimizer_including_layer_tables(E,T,sign_convention,position_origin,sharing_rule)
~~~

With exact range two and three tail buckets, positive displacements 3, 4, 5 and 6 map to rows 3, 4, 4 and 5. Reversing the displacement selects a different row. Zero initialization leaves all old logits unchanged. Positions sharing a row accumulate gradients into it. Preserve existing optimizer slots for continued training, create zero slots for new parameters, retain padding exclusions and compare the first-step table gradient by distance frequency. Use the original learning rate as a control and adjust the table rate for sparsely updated buckets only after comparing within-distance validation errors.

For a task where distant intervals must remain distinguishable, clipping all sufficiently distant pairs to one endpoint is a specific restriction. A candidate changes the relation index to signed distance bins with finer nearby intervals and coarser distant ones, or to an observed edge type. Implement $\mathrm{score}_{ij}=\frac{Q_i^\top\!\left(K_j+R_{\mathrm{relation}(i,j)}\right)}{\sqrt{d_k}}$ before the same admissibility mask and softmax. Learn $R$ jointly. Distances or edge types must be available at use time; target-derived relations can leak answers. This is a proposed adaptation of an existing family, not an originality claim. Binning still merges distances, adds parameters and lookup work, and can overfit rare relations. Compare with absolute positions and the clipped-relative baseline under matched information and cost; retain it only if errors involving the intended relationships improve. Do not infer length extrapolation from the existence of a formula.

## Remaining gaps and review status

The source does not fully fix tokenizer artifacts, special-token conventions, initialization details, numerical settings, evaluation tokenization, or the exact decoding stopping program. This study supplies an explicitly labeled teaching route and records consequential differences. Exact checkpoint loading and score reproduction require those missing artifacts; those are evidence and reproduction gaps rather than intrinsic limitations of attention.

The primary source's English-to-French score discrepancy remains unresolved. External reading was selective: it addressed predecessors, normalization, head necessity, efficient exact attention, relation representations, and a contrasting published transfer. It was not an exhaustive novelty survey or a claim about the best architecture in 2026.

No model code, numerical experiment, training, or benchmark ran. Arithmetic examples and complexity statements are analytical. Review verdicts apply to exact file fingerprints and are tracked outside the report. Incorporation into another skill remains a separate authoring decision.
