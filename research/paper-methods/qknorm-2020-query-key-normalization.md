# Query-Key Normalization for Transformers

## Conclusion and scope

Henry, Dachapally, Pawar and Chen change the similarity score inside Transformer attention. They normalize each projected query and key within its head, then multiply their cosine similarity by a learned scalar before softmax. A token can attract attention through its direction without gaining an advantage simply by increasing the length of its key. Values still carry magnitude into the weighted sum. On five low-resource translation directions, the authors' full model gained an average of 0.928 Moses BLEU points over their comparison model. That comparison also changed the normalization around each sublayer. [Findings of EMNLP 2020, §§3–4 and Table 2](https://aclanthology.org/2020.findings-emnlp.379.pdf)

## Method coverage

| Operation | Origin and role |
| --- | --- |
| Project tokens into multiple query, key and value heads, apply a row-wise softmax and mix values | Inherited Transformer. The comparator scores each pair with its dot product divided by the square root of head width. |
| Normalize both projected vectors, then scale their similarity | QKNorm, the paper's change. The release allocates one trainable scalar per attention module, shared across its heads and positions. Encoder self-attention, decoder self-attention and encoder–decoder attention each own their parameters. |
| Initialize the scalar using a percentile of sequence length | Empirical rule from the paper. The main configurations store constants for the five translation directions. The separate demonstration notebook uses a different population. |
| Pre-normalized residual blocks, unit word embeddings and ordinary layer normalization | The first two are inherited from the translation baseline. Ordinary layer normalization replaces its ScaleNorm. These choices occupy different places in the computation from QKNorm. |

## Construction and development

For a projected head of width $d$, conventional attention assigns score $z_{ij}=q_i^\top k_j/\sqrt d$. Its numerator is $\lVert q_i\rVert_2\lVert k_j\rVert_2\cos\theta_{ij}$. Changing the length of a query changes its row's concentration. Changing one key's length can change the ranking of keys inside that row. Subtracting a constant from all logits leaves softmax invariant, so even a small *relative* difference between large logits can yield a large probability ratio.

The paper replaces this expression with $z_{ij}=g\hat q_i^\top\hat k_j$, where a hat denotes normalization along the last, within-head coordinate. Normalizing the complete model-width vector before splitting heads would couple their lengths. Residual LayerNorm precedes the learned projections and cannot enforce unit lengths after them. For nonzero vectors above the numerical floor, positive radial rescaling of either vector has no effect on its score. The normalization derivative projects onto directions tangent to the unit sphere and scales by the inverse vector norm. This changes both the forward scores and how the projections learn. A freely learned $g$ can sharpen, flatten, or, if negative, reverse preferences.

With $m$ valid keys and finite $g$, the best possible probability for one key is bounded by $e^{2|g|}/(e^{2|g|}+m-1)$. It reaches this bound if one similarity is at one extreme and every other similarity is at the opposite extreme. This explains why a unit multiplier can leave long rows too diffuse. It does not derive the authors' initializer. They tried heuristics and used $g_0=\log_2(L^2-L)$, with $L$ the 97.5th percentile over individual **source and target training sequences pooled together**. $L^2-L$ counts off-diagonal entries of a square of side $L$ even though cross-attention can be rectangular and causal attention masks part of a square. The scalar is initialized once per module, then optimized. [Henry et al., Eqs. 3–5 and Appendix B](https://aclanthology.org/2020.findings-emnlp.379.pdf)

Nguyen and Salazar's predecessor used PreNorm (normalize the input of each residual branch), FixNorm (normalize rows of the tied embedding matrix) and ScaleNorm, $s x/\lVert x\rVert_2$ at the sublayer input and final stack output. For that comparator, use $s_0=\sqrt D$ for model width $D$. Henry et al.'s background gives its reciprocal, but the precursor and both released stack constructors specify the square root. This radius is independent of the new similarity multiplier $g$. [Nguyen and Salazar, §§2.3 and 3.2](https://aclanthology.org/2019.iwslt-1.17.pdf) · [Released layer constructors](https://github.com/CyndxAI/QKNorm/blob/c628cb5d21f1475ba95db779a175748ff9efe940/QKNorm/layers.py)

## What the diagrams establish

Figures 1 and 2 display four heads from one encoder layer on the same example. Each row describes a query's distribution over input key positions. In Figure 1 several rows have a strong band in one column. Figure 2 shows appreciable weight at more positions in several panels, with other rows still selective. The heads are shown at corresponding indices in separately trained models. They have no enforced semantic alignment. The figures do not estimate how often saturation occurs across layers, examples or training runs. The illustrations come from a separate ten-epoch IWSLT 2016 German-to-English demonstration. Its baseline and QKNorm models scored 19.4 and 24.33 SacreBLEU. The released notebook computes the 97.5th percentile from source sentences in **training, validation and test**. That preprocessing differs from Eq. 3 and should be disclosed when interpreting the demonstration. The notebook also calls functional attention dropout without an evaluation flag, so its stored weights can include dropout at evaluation. The production release explicitly switches dropout off. The five-task production configurations set $L$ directly. [Figures 1–2 and §3](https://aclanthology.org/2020.findings-emnlp.379.pdf) · [Authors' figure notebook](https://github.com/CyndxAI/QKNorm/blob/c628cb5d21f1475ba95db779a175748ff9efe940/simple_demo/qknorm_annotated_transformer.ipynb)

## Evidence and possible causes

| Direction | Training sentence pairs | $L$ | Baseline Moses BLEU | QKNorm + LayerNorm |
| --- | ---: | ---: | ---: | ---: |
| English → Vietnamese | 133,000 | 72 | 32.79 | 33.24 |
| Arabic → English | 214,000 | 75 | 36.09 | 36.75 |
| English → Hebrew | 212,000 | 72 | 28.28 | 28.96 |
| Galician → English | 10,000 | 79 | 22.01 | 24.21 |
| Slovak → English | 61,000 | 75 | 32.58 | 33.23 |

English–Vietnamese comes from IWSLT 2015. The other four directions use TED Talks. The table reports test Bilingual Evaluation Understudy (BLEU) scores for the epoch with highest validation BLEU. Both arms used PreNorm and FixNorm. The baseline used scaled dot products with ScaleNorm. The new package used cosine scores with LayerNorm. Galician had the largest gain and also the smallest corpus and a smaller model. The study cannot attribute the difference in gains to corpus size. The paper reports $p<0.01$ by bootstrap resampling. This addresses variability across evaluated translations, while variability across independently trained seeds remains unmeasured here. [Tables 1–3](https://aclanthology.org/2020.findings-emnlp.379.pdf)

Tokenization changes what counts as a match. The authors used the supplied preprocessed text and Moses tokenized scoring for English–Vietnamese, and detokenized scoring for the other directions. For English–Vietnamese they retained the predecessor's published 32.79 in Table 2 even though their best baseline reproduction scored 32.48. Their alternative SacreBLEU comparison was 32.41 versus 33.18. The training recipe uses 8,000 warmup steps and validation-based decay. Reported runtimes cover individual new models on different hardware and corpora, without a paired speed comparison. [§4 and Tables 1–3](https://aclanthology.org/2020.findings-emnlp.379.pdf)

On English–Vietnamese, omitting $g$ leaves the unit cosine score and drops BLEU from 33.24 to 24.53. This establishes the importance of **scaling versus unit scaling** in that recipe. To isolate learning the multiplier, hold a properly initialized $g_0$ fixed and compare against training it. Other ablations scored 31.56 without LayerNorm, 32.63 without FixNorm, 32.20 without FixNorm or PreNorm and 32.34 when values were also normalized. Eight heads scored 33.24, four scored 33.16, and the tested two, sixteen and thirty-two heads scored 32.40, 32.42 and 32.30. The 97.5th percentile scored 33.24 versus 33.13 at the 95th, 32.64 at the 99th and 33.10 at the maximum. These comparisons were reported on the task used to choose the percentile. They support an initializer to try, with a separate validation set needed to choose one elsewhere. [Appendices A–C, Tables 4–6](https://aclanthology.org/2020.findings-emnlp.379.pdf)

## Implement the method

### 1. Build the attention modules

Inputs are a training split of source–target sequence pairs, a model width $D$, head count $H$ dividing $D$, encoder depth $E$, decoder depth $F$, and mode DOT or COSINE. Published reproduction takes the stored $L$ from the table. For a new corpus the portable convention counts processed model tokens before padding or adding sequence delimiters and uses linear percentile interpolation. The paper calls these sequence lengths or word counts and does not specify rounding or delimiter treatment. Parameter constructors make independent tensors unless sharing is explicit.

~~~text
build(train_pairs, D, H, E, F, mode, stored_L=None):
    require D,H,E,F positive integers and D divisible by H
    if mode == COSINE:
        L = stored_L
        if L is None:
            lengths = sort([len(seq) for pair in train_pairs for seq in pair])
            require lengths nonempty
            t = 0.975 * (len(lengths)-1)
            L = lengths[floor(t)] + (t-floor(t))*(lengths[ceil(t)]-lengths[floor(t)])
        require L finite and L > 1
        g0 = log2(L*(L-1))
    M = new translation model with E encoder and F decoder blocks, width D
    for A in all E encoder self, F decoder self and F decoder cross-attention sites of M:
        A.mode, A.H, A.d = mode, H, D/H
        initialize independent D-to-D affine maps A.Q, A.K, A.V, A.O
            with normal weights of standard deviation sqrt(2/(5*D)) and zero biases
        if mode == COSINE: A.g = new trainable scalar(g0)
    return M
~~~

For all training lengths equal to 3, $L=3$, so the initializer is $\log_2 6\approx2.585$. With one encoder and one decoder layer the model receives three independent scalars initialized to that value. On English–Vietnamese the stored length is 72 and $g_0=\log_2(5112)\approx12.32$. Reusing this number for every corpus discards the dependence on the training sequences. For $L\le1$ the logarithm has no real finite value under this length convention. Supply a documented, separately chosen scale or a different attention baseline in that case. [Eq. 3 and Table 1](https://aclanthology.org/2020.findings-emnlp.379.pdf) · [Per-direction configuration](https://github.com/CyndxAI/QKNorm/blob/c628cb5d21f1475ba95db779a175748ff9efe940/QKNorm/configurations.py)

### 2. Score visible keys and mix values

Inputs are $X$ of shape $[B,T,D]$ (queries), $Y$ of shape $[B,S,D]$ (keys and values), a Boolean allow-mask $[B,T,S]$ shared across heads, and attention module $A$. Head splitting reshapes the last axis to $H,d$ and transposes to $[B,H,\text{positions},d]$. Stable softmax subtracts the largest valid score. Norms, dots and softmax are computed here in at least 32-bit floating point, with $\epsilon=10^{-12}$. Inverted dropout drops each weight independently with probability $p<1$ and divides retained weights by $1-p$ in training. It is the identity at evaluation.

~~~text
attention(A, X, Y, allow, training):
    q,k,v = heads(A.Q(X)), heads(A.K(Y)), heads(A.V(Y))
    if A.mode == COSINE:
        q = q / max(vector_norm(q, last_axis, keep_axis=True), epsilon)
        k = k / max(vector_norm(k, last_axis, keep_axis=True), epsilon)
        z = A.g * (q @ transpose_last_two(k))
    else:
        z = (q @ transpose_last_two(k)) / sqrt(A.d)
    P = zeros_like(z)
    for each example b, head h, query i:
        J = indices where allow[b,i,:]
        if J nonempty: P[b,h,i,J] = stable_softmax(z[b,h,i,J])
    mixture = dropout(P, attention_dropout, training) @ v
    out = A.O(merge_heads(mixture))
    out[queries with no allowed key] = 0
    return out, P
~~~

Let $q=(2,0)$, keys $(3,0),(0,4)$ and $g=\ln 3$. With both keys visible, the logits are $(\ln3,0)$ and the probabilities $(0.75,0.25)$. At evaluation, values $(2,0),(0,4)$ yield $(1.5,1)$ before the output projection. A zero query yields equal mass over valid keys. A zero key has score zero and still participates if allowed. With only the second key visible, it receives all the mass. When every key is hidden, the portable function explicitly zeros the post-projection output, including its bias. The release fills masked logits with $-10^9$ and returns weights **after** dropout. In a finite-precision type that represents this sentinel, an entirely masked row produces uniform softmax values. The explicit branch and pre-dropout diagnostic above are deliberate portable choices. [Released attention and projection code](https://github.com/CyndxAI/QKNorm/blob/c628cb5d21f1475ba95db779a175748ff9efe940/QKNorm/layers.py) · [Normalization denominator](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.normalize.html)

### 3. Connect the operator to translation

Inputs are source tokens, right-padded target tokens with beginning and end markers, training state, and a choice of LayerNorm or precursor ScaleNorm for each block's separate pre-normalizers and final normalizer. The host shares a raw vocabulary table $W$ across input and output. Each input uses its language ID and position. Source and target input word dropout independently replaces each nonpadding token, including a beginning or end symbol if present, with the unknown symbol (UNK) with probability 0.1. The algorithm uses a private copy so the original examples and gold labels are immutable. Apply host activation, residual, feed-forward and attention dropout in training only. FF is the two-affine-map ReLU feed-forward branch. Each sublayer uses its own weights and its own normalization; residual_dropout has the current training flag. The head applies the tied classifier and bias then masks tokens outside the target vocabulary, including beginning and padding symbols, before probabilities. For clarity the decoder below recomputes full prefixes.

~~~text
word_table(M):
    if M.fixnorm: return M.W / max(vector_norm(M.W, last_axis, keep_axis=True), epsilon)
    return M.W

embed(M, ids, language, train):
    input_ids = copy(ids)
    if train:
        for each nonpadding position i: with probability 0.1 set input_ids[i] = UNK
    words = sqrt(D) * word_table(M)[input_ids]
    return input_dropout(words + language_embedding[language] + position_embedding, train)

encode(M, src, train):
    x = embed(M, src, source_language, train)
    srcOK[b,i,j] = (src[b,i] is not PAD and src[b,j] is not PAD)
    for layer in M.encoder:
        n = layer.norm1(x)
        a,_ = attention(layer.self, n, n, srcOK, train)
        x = x + residual_dropout(a, train)
        x = x + residual_dropout(layer.FF(layer.norm2(x), train), train)
    return M.encoder_final_norm(x)

decode(M, prefix, memory, src, train):
    x = embed(M, prefix, target_language, train)
    tgtOK[b,i,j] = (prefix[b,i] != PAD and prefix[b,j] != PAD and j <= i)
    crossOK[b,i,j] = (prefix[b,i] != PAD and src[b,j] != PAD)
    for layer in M.decoder:
        n = layer.norm1(x)
        a,_ = attention(layer.self, n, n, tgtOK, train)
        x = x + residual_dropout(a, train)
        a,_ = attention(layer.cross, layer.norm2(x), memory, crossOK, train)
        x = x + residual_dropout(a, train)
        x = x + residual_dropout(layer.FF(layer.norm3(x), train), train)
    logits = M.decoder_final_norm(x) @ transpose(word_table(M)) + M.output_bias
    return logits with forbidden target vocabulary entries masked out

train_step(M, optimizer, src, target_with_BOS_EOS):
    prefix, labels = copy(target_with_BOS_EOS[:,:-1]), copy(target_with_BOS_EOS[:,1:])
    require at least one nonpadding label, and every such label allowed by the vocabulary
    logits = decode(M, prefix, encode(M, src, True), src, True)
    loss = mean over nonpadding labels of cross_entropy(logits, labels,
               smoothing=0.1 uniform over allowed target vocabulary)
    clear gradients; backpropagate loss through all blocks, tied embeddings and each g
    clip combined gradient norm to 1; optimizer.step(all trainable weights at current rate)
    return loss, updated M and optimizer

translate_one(M, src, limit):
    require one unpadded source and positive output limit; disable training randomness
    memory = encode(M, src, False); prefix = [BOS]
    repeat up to limit times:
        logits = decode(M, prefix, memory, src, False)
        token = highest allowed logit at final prefix position (tie: smallest token ID)
        if token == EOS: break
        append token to prefix
    return prefix excluding BOS
~~~

For a target sequence beginning with BOS followed by “go” and EOS, the first training row predicts “go” with only BOS visible in decoder self-attention. Cross-attention can read the entire unpadded source. The second row predicts EOS with both inputs visible. A training sequence [BOS, A, B, EOS] may have A dropped from the decoder input. Its gold labels remain [A, B, EOS], because only private input IDs are corrupted. A zero word-table row remains zero on both lookups and the classifier. Only the input word component receives the square-root width multiplier. At inference the returned first token becomes the next query input. The illustrative greedy decoder has one hypothesis. The released decoder instead keeps four hypotheses with length-penalty exponent 0.6. Its first expansion forbids EOS, so even a width-one beam must emit a word if EOS would otherwise win. For a live hypothesis it adds the next token’s log probability to its cumulative log probability and divides that sum by $((5+n)/6)^{0.6}$ to rank candidates of generated length $n$. A finished hypothesis can only append EOS, retaining its cumulative probability in log space and its last ranking score. Within each source sentence it takes the four highest-ranked parent/token extensions jointly and gathers their histories. It returns the highest-ranked history truncated at its first EOS, restoring input sentence order when batched sources have been sorted. Tied top-k candidates have no specified lexical tie break.

Before each expansion with $t$ symbols already emitted, the release finalizes a sentence if all four beams end in EOS, if its nominal cap (number of unpadded source tokens, including the source EOS, plus 50) is strictly less than $t$, or if $t$ equals the largest nominal cap in that batch. A shorter, nonterminating item in a mixed batch can therefore reach its own cap plus one. An item at the batch maximum stops at its nominal cap. The release caches projected keys and values, concatenates each new self-attention entry, normalizes the projected keys inside the attention call, and gathers self-attention caches by the selected parent beam. For right-padded teacher inputs its self-attention uses a causal mask, source attention masks source padding, and padded target labels are excluded from loss. The stricter query masks above make invalid rows explicit. [Translation model](https://github.com/CyndxAI/QKNorm/blob/c628cb5d21f1475ba95db779a175748ff9efe940/QKNorm/model.py) · [Decoder and cache implementation](https://github.com/CyndxAI/QKNorm/blob/c628cb5d21f1475ba95db779a175748ff9efe940/QKNorm/layers.py)

## Use and adapt the method

For a from-scratch comparison use identical preprocessing, data splits, optimizer, training budget, seed set, decoding and scoring in all four combinations of dot/cosine attention and ScaleNorm/LayerNorm. Hold FixNorm, PreNorm, dimensions and dropout fixed. The release uses width 512, feed-forward width 2,048, six encoder and six decoder layers with eight heads for four pairs. Galician uses four layers on each side and four heads. The corresponding dropout settings are 0.3 and 0.4. Pair the baseline and trial on the same initial projection weights when shapes match. Record validation BLEU, translation loss, learned $g$, row entropy by valid-key count and length-bucket performance. A lower entropy alone is neither an improvement nor a failure. Keep the corpus scoring signature and translations used for bootstrap evaluation. [Configurations](https://github.com/CyndxAI/QKNorm/blob/c628cb5d21f1475ba95db779a175748ff9efe940/QKNorm/configurations.py)

The released warmup for step $t<8000$ uses $D^{-1/2}t\,8000^{-3/2}$ with unit rate scale. Its up-flat scheduler holds the last rate through the end of warmup, then decays by 0.8 when the newest validation BLEU falls below every one of the preceding three. Preserve validation frequency, minimum rate, epoch cap and best-validation checkpoint selection when reproducing those conditions. As a transfer comparison, first run the old peak rate, warmup and duration with the new score. Then give both models an equal tuning budget over peak rate and warmup, keeping the duration and decay rule matched. A wider or narrower winning rate interval can affect utility even if the original fixed-recipe comparison fails. The released trainer uses Adam and saves the model state dictionary, including its learned scales. An exact continuation also needs Adam's moments, counters, schedule, data order and random-generator state. Save those separately when resuming training. [Training controller](https://github.com/CyndxAI/QKNorm/blob/c628cb5d21f1475ba95db779a175748ff9efe940/QKNorm/controller.py)

For an existing dot-attention checkpoint, adding $g$ leaves projections, embedding rows, output map and residual branches available to reuse. The first forward pass generally changes: a single number cannot restore arbitrary token-dependent products of query and key lengths. If all usable products in a module equal $c$ and all norms exceed the floor, initializing $g=c/\sqrt d$ reproduces its former scores. Practical calibration below preserves each old row's logits up to an additive constant as closely as one shared scalar allows. It is an engineering proposal for converting existing models. The paper trained new models.

Inputs are a trained DOT model with no additional score bias, a nonempty training-only calibration sample, and fallback scales from build. Collect teacher inputs at every attention site with dropout off via the same encode/decode calls as above, using teacher-forced prefixes and valid masks. Accumulate all heads and valid rows for each site separately. The portable conversion starts a new optimizer and scheduler for both the converted model and its continuing DOT control. Checkpoint-resume bookkeeping thereafter follows the training procedure above.

~~~text
convert(dot_model, calibration, fallback_by_site):
    M = copy all weights, host norms and configuration from dot_model
    numerator[A], denominator[A] = 0,0 for each attention site A
    for each source and teacher prefix in calibration:
        record inputs and allow-masks during evaluation-mode forward of dot_model
        for each site A and each valid head/query row at that site:
            q, keys = projected teacher query and allowed projected keys in this head
            if count(keys) < 2: continue
            C[j] = dot(q/max(norm(q),epsilon), keys[j]/max(norm(keys[j]),epsilon))
            Z[j] = dot(q,keys[j])/sqrt(A.d)
            C = C-mean(C); Z = Z-mean(Z)
            numerator[A] += dot(C,Z); denominator[A] += dot(C,C)
    for each site A of M:
        g = numerator[A]/denominator[A] if denominator[A]>0 else fallback_by_site[A]
        A.mode = COSINE; A.g = new trainable scalar(g)
    discard any previous decoding cache
    return M, fresh optimizer over M including its scales
~~~

For one two-key row with teacher logits $(4,0)$ and cosine scores $(1,0)$, the fit gives $g=4$. It recovers that row's probabilities exactly. Conflicting norm products across rows ordinarily leave residual error. The fit uses the teacher's hidden states, so discrepancies in early converted layers can change later inputs. Evaluate the converted model end to end on held-out examples before updating, then apply the same train step. Both the old projections and new $g$ take gradients at the first update. A zero fitted $g$ makes the initial row uniform, shuts off the score-path gradient to queries and keys on that pass, and can still receive its own gradient. Values and residual paths still train. Compare calibration against the published $g_0$ and continued dot attention under equal schedules. Reject calibration if it worsens held-out translation loss or simply preserves an unwanted sharp distribution without improving budgeted translation quality.

## Specific limits and candidate improvements

Normalizing projected keys discards their radial confidence signal. Two positively collinear keys with different norms above the floor receive equal scores even if a trained dot model reliably preferred one. A global scalar cannot restore that ranking. Extremely large learned scales can still saturate softmax, while tiny query or key norms can make normalization gradients large. Track pre-normalization norms, learned scales, entropy and translation quality by length on held-out data. If scales grow with increasing validation loss, compare a fixed $g_0$ against a trainable $g$ first, then test an explicit cap under the same tuning budget. A cap trades representable concentration for numerical control. A later vision model, Swin Transformer V2, uses a separate positive temperature per head and layer, constrained above 0.01, and adds a relative position bias after scaling the cosine. Its windowed image task and other architectural changes leave its results outside the translation comparison. [Liu et al., §3.2](https://arxiv.org/pdf/2111.09883)

QKNorm adds two last-axis norm reductions per attention call and one learned scalar per module. In each head, the additional work is proportional to $(T+S)d$, alongside $TSd$ work for score products and the same order for value mixing. Dense attention still has quadratic cost in sequence length for self-attention. Norm gradients and their saved or recomputed statistics also cost work during learning. Beam search repeats scoring for live hypotheses. Cache normalized keys once for deterministic inference if storage, dtype and indexing permit. Invalidate them after changes to projected-key weights, embeddings or earlier layers. That optimization saves repeated normalization while retaining value magnitudes and the beam-parent mapping. Neither compute savings nor translation quality for the proposed checkpoint conversion was measured in the paper.

## Remaining gaps and sources

The production code publishes the five length inputs but its training path does not expose the corpus counting script that produced them. The notebook's held-out source lengths must not be silently substituted. The five-task table cannot isolate score normalization, scalar learning or residual LayerNorm on its own, and it does not establish benefits for large corpora, pretrained language models or long-context decoding. The supplied eight-page conference paper includes the appendices. The original algorithms above were reconstructed from the paper and its public code. Calibration and the explicit empty-row rule are proposed extensions. Source and implementation record
