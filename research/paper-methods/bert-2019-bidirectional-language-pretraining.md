# BERT for bidirectional language understanding

## How can one encoder learn from unlabeled documents and answer supervised questions?

Consider an extractive reading test. To locate “bank” in a passage, a system may need the word following it, a clue in the question, and the identity of the other occurrences. A predictor that sees only earlier words cannot use all three in the representation at that position. A network with unrestricted access can, but asking it to predict *every visible word at its own position* rewards copying. Devlin, Chang, Lee and Toutanova pretrain Bidirectional Encoder Representations from Transformers (BERT) by corrupting selected input positions, predicting their originals, and learning whether two spans follow one another. Supervised fine-tuning then teaches the same encoder which information each task needs. This yields a sequence of contextual vectors that a small output layer can read. The method is appropriate when the entire input is available before prediction, the label or span can be mapped to that input, and supervised validation can test the transfer. [Devlin et al., §§3–4](https://aclanthology.org/N19-1423/)

The Transformer supplied the attention and feed-forward architecture. Embeddings from Language Models (ELMo) supplied contextual features by combining levels of separately directional recurrent language models. Radford et al. pretrained a left-to-right Transformer, then adapted the whole network to downstream labels. BERT inherited the latter two-stage training procedure and combined a jointly bidirectional *encoder* with selected-token prediction and a pair-level objective. Figure 3 draws paths in both directions between successive BERT layers, left-context attention for the generative Transformer, and two separate directional stacks for ELMo. Concatenating their final states gives both contexts to a downstream reader, while in BERT a clue on the right can influence a representation that another token reads in the very next layer. This distinction matters for tagging and span endpoints. [Original Transformer](https://proceedings.neurips.cc/paper/7181-attention-is-all-you-need) · [Peters et al., ELMo](https://aclanthology.org/N18-1202/) · [Radford et al., generative pretraining](https://openai.com/index/language-unsupervised/) · [BERT, Appendix A.4](https://aclanthology.org/N19-1423.pdf)

Earlier work also supplied the training signals. Denoising autoencoders reconstructed clean examples from corrupted inputs. BERT uses the uncorrupted sequence as its source of labels and scores only the selected pieces. Jernite et al. used discourse structure to supervise sentence encoders, and Logeswaran and Lee trained a sentence representation by discriminating its context from distractors. BERT packs the spans in one network, adds a binary relationship loss, and transfers the entire encoder. [Vincent et al.](https://icml.cc/Conferences/2008/papers/592.pdf) · [Jernite et al.](https://arxiv.org/abs/1705.00557) · [Logeswaran and Lee](https://arxiv.org/abs/1803.02893)

## Construct examples with two different kinds of supervision

Keep documents and their ordered sentence boundaries. The paper used BooksCorpus (800 million words) and English Wikipedia (2.5 billion words, passages excluding tables, lists and headings). A shuffled collection of individual sentences loses the positive-pair label. Split by document or source group before creating examples if held-out estimates of either objective will guide a new system. Deduplicate across splits and inspect shared boilerplate. A classifier can distinguish sources using formatting while learning little about their discourse. [BERT, §3.1 and Appendix A.2](https://aclanthology.org/N19-1423.pdf)

**Tokenization and shapes.** Use the checkpoint's exact WordPiece vocabulary, casing and normalization. In the release the basic tokenizer cleans and splits text, optionally lowercases and strips accents, and separates punctuation. WordPiece greedily takes the longest vocabulary prefix at each remaining offset, using continuation pieces such as “##ing” inside a word. If a word cannot be segmented, the tokenizer emits its unknown symbol for the whole word. Keep the map from original words or character spans to pieces for supervised labels. The paper describes roughly 30,000 entries. Read the actual row count and token-to-index mapping from a checkpoint. Equal vocabulary sizes do not imply the same IDs. [Released tokenizer](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/tokenization.py)

For a batch of $B$ examples padded to length $T$, make integer token and type arrays $[B,T]$, a Boolean valid-key array $[B,T]$, and position indices $0,\ldots,T-1$. Pack “[CLS] A [SEP] B [SEP]”. The initial and first separator tokens belong to type zero, the second span and final separator to type one. A single span uses just “[CLS] A [SEP]” with type zero throughout. In Figure 2, “play” and “##ing” have separate positions and share the B segment embedding. Position indices continue across the boundary. The pair uses two type IDs. Read the size of the type-embedding table from the configuration, since it may reserve additional rows. Both spans share one attention graph. The type ID tells the model the source of the piece. It does not block attention. [BERT, Fig. 2 and §3](https://aclanthology.org/N19-1423.pdf)

**Next sentence prediction (NSP).** A “sentence” here may contain several contiguous sentences. From a contiguous chunk select a nonempty prefix of sentences for A. Roughly half the time use the remaining consecutive text as B, label 0, and roughly half the time draw a random span from another document, label 1. The release forces a random B if the chunk has only one sentence, makes up to ten attempts to select a different document, and returns unused current-document sentences to the stream on the random branch. For each document pass, the generator normally targets $T-3$ content pieces. With default probability 0.1 it instead draws an inclusive integer target from 2 to $T-3$. Accumulate whole input sentences until reaching that target or document end. With at least two sentences, draw the A/B split uniformly from the internal boundaries. For a negative, start uniformly at a sentence of the sampled document and accumulate until B supplies the desired remaining length or reaches that document's end. The random-branch label remains 1 on the rare same-document fallback. Supply multiple genuine documents and reject invalid empty spans. Trim from the longer span's front or back until both fit $T-3$ positions. Both spans must contain text. A random negative is a label about how the example was drawn. The two spans can still make a plausible pair. [Data generator](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/create_pretraining_data.py)

**Masked language modeling (MLM).** Select a set of ordinary *piece* positions $M$ without replacement. The historical target rate is 15%. The release computes the requested count as the smaller of the configured prediction-slot limit and $\max(1,\operatorname{round}(0.15\,T_{\rm real}))$, where $T_{\rm real}$ counts the unpadded packed sequence including structural tokens. Selection excludes original [CLS] and [SEP]. Save the original ID of every selected position. Independently replace it with [MASK] with probability 0.8, draw uniformly from the vocabulary with probability 0.1, or keep its original value with probability 0.1. Thus an unchanged selected word still contributes to the loss, a random draw can coincide with its original, and unselected neighboring words supply context. For a long sequence away from caps, roughly 12% of its positions become dedicated mask tokens from the first branch. Structural validity and segment IDs come from the original packed positions. A replacement that happens to have a special-token ID cannot change those positions' meaning. The released prediction cap defaults to 20 for length 128. At length 512 the nominal count is 77, so raise the cap to at least 77 in both writer and reader to preserve the 15% regime (80 leaves three spare slots). The release README recommends scaling the slot count with sequence length and mask probability and illustrates 20 for length 128. The long-stage 77 and 80 are derived choices; the original training flags are unverified. Leaving it at 20 permits at most 3.9% of 512 positions to be targets. The released offline generator makes ten document passes by default, stores variants and reuses them during training. Its later optional whole-word setting groups pieces for selection. The supplied study selected individual pieces. [BERT, §3.1 and Appendix A.1](https://aclanthology.org/N19-1423.pdf) · [Generator and flags](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/create_pretraining_data.py)

A toy pair “[CLS] water froze [SEP] it cracked [SEP]” illustrates the bookkeeping. If the only selected index is two and its replacement is “thawed,” the model still owes the original ID of “froze” at index two. It also owes the true relationship of the two source segments. Do not recompute that label from the corrupted string. The valid-key mask includes position two in all corruption branches. Padding inserted to fill arrays carries zero valid-key and zero target weight. Calling all of these arrays “the mask” is an easy way to accidentally withhold the very context the model needs.

## Encode the sequence and calculate the two losses

Let $V$ be the vocabulary size, $H$ the hidden width, $A$ the number of heads, $L$ the number of blocks, and $d=H/A$. Learned tables $E\in\mathbb R^{V\times H}$, $P\in\mathbb R^{T_{\max}\times H}$ and $U\in\mathbb R^{K_{\rm type}\times H}$ embed the (possibly corrupted) ID, position and segment, with $K_{\rm type}$ configured type rows. For each position $i$, the released encoder begins with dropout on the layer-normalized sum $E_{x_i}+P_i+U_{u_i}$. Layer normalization computes mean and variance over the $H$ features of one position and applies learned featurewise gain and offset. BERT Base uses $L=12,H=768,A=12$ (about 110 million parameters). Large uses $L=24,H=1024,A=16$ (about 340 million). Both have $d=64$ and intermediate width $4H$. [BERT, §3](https://aclanthology.org/N19-1423.pdf) · [Encoder implementation](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/modeling.py)

In each layer, project the current sequence $X$ into queries, keys and values, then reshape each to $[B,A,T,d]$. For one head and example, let $m_j$ be zero for a valid key and a very negative number for padding. Its output before concatenation is

$$
O_i=\sum_j D\!\left(\operatorname{softmax}_j\left(\frac{q_i k_j^\top}{\sqrt d}+m_j\right)\right)v_j .
$$

$D$ applies dropout to the attention probabilities during training. Concatenate the heads and project to $H$ with a learned affine map. Add dropout on that projection to the input $X$ and layer-normalize the sum to obtain $Y$. Apply a positionwise affine $H\to4H$, Gaussian error linear unit (GELU), and affine $4H\to H$. Add the dropped output to $Y$ and layer-normalize again. Repeat with independent weights for each block. This **post-residual normalization** order, the embedding normalization and the checkpoint's GELU variant matter when loading existing weights. The release uses the GELU approximation $g(x)=\tfrac{x}{2}[1+\tanh(\sqrt{2/\pi}(x+0.044715x^3))]$. Its normalization helper delegates to TensorFlow's contributed layer normalization. The 1.11 source computes population variance and adds $10^{-12}$ inside the square root. Use sufficiently precise intermediate reductions and verify the kernel when porting a checkpoint. [TensorFlow layer normalization](https://github.com/tensorflow/tensorflow/blob/v1.11.0/tensorflow/contrib/layers/python/layers/layers.py#L2162-L2173) Valid tokens can see keys on either side, including both separators. Padding query rows may still produce vectors, so exclude their outputs from tasks. Evaluation disables dropout. The final sequence $Z$ has shape $[B,T,H]$. Pretraining and task inference share these operations. [Encoder layers and activations](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/modeling.py)

For MLM, a compact implementation gathers $Z_{bi}$ only for actual targets. The release allocates a fixed cap $C_m$ per example and gathers all $BC_m$ slots, including index-zero placeholders. Transform each gathered row by hidden-width affine, GELU and layer normalization. Multiply by $E^\top$ and add a separate vocabulary bias to get logits $l_{bi}\in\mathbb R^V$. The output shares the token lookup weights. For NSP the release uses $c_b=\tanh(W_p Z_{b0}+a_p)$ and an independent affine map to two logits $r_b$. The paper's $C$ denotes the first token's last hidden state. The checkpoint contains this additional pooler for its pooled classifiers. Span heads read the sequence itself. Implement the normalizer with log-sum-exp after subtracting the maximum logit. With $\mathrm{CE}(l,y)=\log\sum_k\exp(l_k)-l_y$, originals $y_{bi}$, pair labels $n_b$, and $M_b$ the actual selected positions, the release computes

$$
\mathcal L=
\frac{\sum_b\sum_{i\in M_b}\mathrm{CE}(l_{bi},y_{bi})}
     {\sum_b |M_b|+10^{-5}}
+\frac{1}{B}\sum_b\mathrm{CE}(r_b,n_b).
$$

The release produces $[BC_m,V]$ logits, computes per-slot cross-entropy and multiplies by the real-target weights before reduction. With two examples, capacity 20 and two real targets each, the release computes 40 vocabulary rows and the compact alternative computes four. For finite outputs, gathering only the four real rows yields the same objective and derivatives because the padded slots have zero weight. Compare compute and peak memory using the actual number of decoded rows. Adding the two terms gives each task one mean. Averaging over all input positions would scale MLM with the corruption rate. Averaging separately for each sequence would weight a short example like a long one regardless of how many labels it contributes. In a port that targets a global batch mean, combine the MLM numerator and count across gradient accumulation steps or unequal devices before taking the ratio. The release expression above describes one invocation's tensors. [Pretraining heads and losses](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/run_pretraining.py)

**Framework-neutral pretraining procedure.**

~~~text
# Inputs: docs[d][j] is the nonempty WordPiece-ID list for sentence j.
# T >= 5 and slots >= 1. Slices exclude their upper bound; random integers include both.
docs = shuffled([d for d in docs if len(d) > 0])
records = []
for pass in range(duplicate_count):
    for d, sentences in enumerate(docs):
        target = randint(2, T-3) if uniform01() < short_probability else T-3
        lo = 0
        while lo < len(sentences):
            hi = lo + 1
            while hi < len(sentences) and count_pieces(sentences[lo:hi]) < target: hi += 1
            cut = lo + 1 if hi-lo == 1 else randint(lo+1, hi-1)
            A = flatten_copy(sentences[lo:cut])
            negative = (cut == hi) or (uniform01() < 0.5)
            if negative:
                for attempt in range(10):
                    other = randint(0, len(docs)-1)
                    if other != d: break
                j = randint(0, len(docs[other])-1)
                B = copy(docs[other][j])
                while len(B) < target-len(A) and j+1 < len(docs[other]):
                    j += 1
                    B.extend(docs[other][j])
                lo = cut                         # reuse unconsumed current sentences
            else:
                B = flatten_copy(sentences[cut:hi])
                lo = hi
            while len(A)+len(B) > T-3:
                longer = A if len(A) > len(B) else B
                longer.pop(front if uniform01() < 0.5 else back)
            clean = [CLS] + A + [SEP] + B + [SEP]
            types = zeros(len(A)+2) ++ ones(len(B)+1)
            eligible = shuffled([i for i in range(len(clean)) if clean[i] not in {CLS,SEP}])
            n = min(slots, max(1, round(len(clean)*mask_probability)))
            selected = eligible[:n]
            x = copy(clean)
            for i in selected:
                u = uniform01()
                x[i] = MASK if u < 0.8 else (clean[i] if u < 0.9 else uniform(vocabulary_IDs))
            pos = sort(selected)
            records.append((pad(x,T,0), pad(types,T,0), pad(ones(len(x)),T,0),
                            pad(pos,slots,0), pad(clean[pos],slots,0),
                            pad(ones(len(pos)),slots,0), int(negative)))
shuffle(records)   # offline variants; a one-draw corruption has the release distribution

# Per training batch: independent layer parameters, shared input/output table E.
for ids, types, valid, pos, gold, w, pair in scheduled_batches(records):
    X = dropout(layer_norm(E[ids] + position_table[range(T)] + type_table[types]))
    for layer in encoder:
        Q,K,V = split_heads(layer.query(X)), split_heads(layer.key(X)), split_heads(layer.value(X))
        scores = Q @ transpose_last_two(K) / sqrt(head_width)
        scores += (1-valid[:,None,None,:]) * (-10000)       # key axis, both segments visible
        O = merge_heads(dropout(softmax(scores,axis=key)) @ V)
        Y = layer.attn_norm(X + dropout(layer.out(O)))
        X = layer.ff_norm(Y + dropout(layer.down(GELU(layer.up(Y)))))
    rows = X[batch_indices[:,None], pos]                    # includes padded slots at zero
    logits = mlm_norm(GELU(mlm_affine(rows))) @ transpose(E) + vocab_bias
    mlm = sum(w * cross_entropy(logits,gold,axis=vocabulary)) / (sum(w) + 1e-5)
    pooled = tanh(pool_affine(X[:,0,:]))
    nsp = mean(cross_entropy(pair_affine(pooled),pair,axis=class))
    g = clip_by_global_norm(gradients(mlm+nsp, all_parameters),1)  # local to replica
    g = cross_shard_aggregate(g) if using_TPU_replicas else g
    rate = base_rate * (step/warmup if step < warmup else 1-step/total_steps)
    for p in all_parameters:
        m[p] = 0.9*m[p] + 0.1*g[p]; v[p] = 0.999*v[p] + 0.001*g[p]**2
        decay = 0 if p is bias_or_normalization else 0.01
        p -= rate*(m[p]/(sqrt(v[p])+1e-6) + decay*p)
    step += 1
return encoder, pooler, tokenizer, configuration, heads, optimizer_state, step, data_cursor, rng_state
~~~

## Train, restore and adapt the checkpoint

The supplied recipe uses 256 sequences per update for one million updates, 90% of steps with length 128 and 10% with length 512. Long inputs train position rows that short sequences never reach. Appendix A.2 also gives an illustrative full-length token count and approximate corpus passes. The two-stage schedule has at most $256(900{,}000\cdot128+100{,}000\cdot512)=42{,}598{,}400{,}000$ padded slots, including structural and padding positions. Neither actual nonpadding words nor distinct corpus passes can be recovered by multiplying the full-length setting by every step. The paper reports four days for both configurations with 16 versus 64 tensor processing unit chips, respectively. This is historical throughput on two different allocations. [BERT, Appendix A.2](https://aclanthology.org/N19-1423.pdf)

The release initializes embedding tables and linear kernels from a truncated normal with initializer scale 0.02, uses zero linear biases, and starts normalization with unit gain and zero offset. Independent layers receive separate draws. It sets hidden and attention-probability dropout to 0.1. The historical optimizer uses Adam moments ($\beta_1=0.9,\beta_2=0.999$), zero initial moment slots, gradient norm clip 1 within a replica, denominator $\sqrt{v_t}+10^{-6}$ and *uncorrected* moments. It adds $0.01\,\theta$ to the normalized update for decayed tensors, excluding bias and normalization parameters by name. Thus weight decay does not contribute to the moment estimates. This differs from a loss penalty whose gradient enters both moments. For maximum step $S$, base rate $\eta_0=10^{-4}$ and warmup $W=10{,}000$, the release at global step $s<W$ uses $\eta_0 s/W$, then uses $\eta_0(1-s/S)$ from the original decay clock. At $s=W$ the value is $0.99\eta_0$. At step zero a nonzero gradient changes the two moments even though the parameter increment is zero. The global step advances. In the released tensor processing unit path, each replica differentiates its local objective and clips the norm across its own parameters before passing gradients to the cross-shard optimizer for aggregation and update. A global-mean port can sum the numerators and counts, backpropagate the combined objective and clip the combined gradient. With scalar local gradients +3 and −1, summing separately clipped values gives zero, whereas clipping their sum at one gives +1. The choice changes the optimizer slots as well as the first nonzero displacement. A modern AdamW with bias correction and decay restarted after warmup changes the early updates. Record the chosen equations and tune the rate if switching. [Optimizer and schedule](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/optimization.py) · [Initialization](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/modeling.py)

For supervised use, restore the encoder and, for the released sequence classifier, its pooler. Attach a new task head with independent small random weights and zero bias. Start a fresh optimizer and task schedule when switching losses. The paper's general search used batches of 16 or 32, two to four epochs and peak learning rates from $\{2,3,5\}\times10^{-5}$. Its General Language Understanding Evaluation (GLUE) experiments used batch 32, three epochs and selected from $\{2,3,4,5\}\times10^{-5}$ on development labels, with multiple restarts for unstable small datasets on Large. The released task runners default to warmup for 10% of the chosen task update horizon. Score small datasets over several seeds and account for the number of selection attempts. First inspect a frozen-encoder baseline and a small end-to-end run under the same split. A small random classifier transmits an encoder gradient proportional to its weights. A zero classifier transmits none on its first step. If a new head cannot fit a tiny labeled training subset even with the encoder fixed, inspect labels, dropout, token alignment and loss before increasing the encoder's learning rate. When validation deteriorates while training improves, compare a smaller encoder rate, fewer epochs or partial freezing with an independently tuned head rate. Changing rates or frozen layers also changes the suitable warmup and decay horizon. Monitor relative update norms per layer. [BERT, §§4–5 and Appendix A.3](https://aclanthology.org/N19-1423.pdf) · [Released sequence head](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/run_classifier.py)

## Turn task labels into outputs

Figure 1 connects the same pretrained parameter stack to different heads at fine-tuning. Figure 4 specifies the readout location. A pair classifier and a single-sentence classifier both read the first position. The question-answering diagram reads all candidate endpoints and the tagging diagram reads word positions. These are different prediction spaces with different denominators. [BERT, Figs. 1 and 4](https://aclanthology.org/N19-1423.pdf)

| Task | Supervised training | Prediction |
|---|---|---|
| Sequence or pair classification | Encode one packed input, apply an affine $H\to K$ to pooled $c_b$ (release includes head dropout during training), minimize example cross-entropy. For a scalar similarity target, use a scalar head and a regression loss such as squared error. | Class argmax or scalar score. B can attend directly to A in the pair. Separate independent encodings cannot reproduce this classifier by concatenating two fixed vectors. |
| Multiple-choice continuation | For Situations With Adversarial Generations (SWAG), put the given sentence in A and one full candidate continuation in B, sharing encoder and scalar readout weights. Stack the four pooled scores in SWAG, normalize **across choices for that prompt**, minimize cross-entropy at the correct index. | Select the highest scoring completion. Flattening choices into a minibatch is safe if the scores are regrouped before normalization. |
| Word tagging | Preserve casing and document context for the CoNLL-2003 experiment. Use the state of the first piece of each labeled word, then a learned affine map to tag logits. Sum or average cross-entropy over labeled words. Exclude special tokens, continuation pieces and padding from target counts. The study used no conditional random field. | Map one predicted tag back to each original word. Use entity-level span F1 for named entities, with the same decoding conventions on validation and test. |
| Frozen token features | Extract hidden layers with dropout disabled. The paper concatenates the top four Base layers ($4H$ features) or compares individual layers and weighted combinations. Train a separate randomly initialized two-layer, 768-dimensional bidirectional long short-term memory network and tag classifier. | Reuse features only for the same tokenization and surrounding context. Table 7 reports development comparisons of readouts. |

**Extractive question answering.** Encode “[CLS] question [SEP] passage [SEP]”. Each final state drives two separate learned affine projections, one for the start logit $a_i=w_s^\top Z_i+d_s$ and one for the end logit $b_i=w_e^\top Z_i+d_e$. For annotated endpoints $(s,e)$ train independent categorical distributions over positions. The release repeats and shuffles a stream of window features and averages each endpoint loss over the current batch of features. A question with three windows therefore supplies three available records, including any windows labeled null, while a short question can supply one. Before expanding windows, the released runner sets the update horizon to $\lfloor N_q E/B_f\rfloor$ for $N_q$ accepted original questions, nominal epoch count $E$ and batch size $B_f$ measured in features. Its warmup is the integer part of the chosen fraction of that horizon. With two questions producing one and three windows, a two-feature batch and three nominal epochs give three updates (six presented slots). Three passes over the four generated features would give six updates. Changing stride can change feature counts and relative question weights without changing the historical update horizon. A port that samples questions uniformly, averages within each question, or defines epochs over generated windows changes the experiment. The paper describes adding the two log-likelihoods and normalizing over paragraph words. The release applies log-softmax across the whole fixed-length feature sequence and averages the two endpoint cross-entropies. The two means differ by a constant factor for identical candidate sets, while their normalization sets can differ. Prediction filters to valid passage indices. A scalar bias per endpoint cancels in the positional softmax. [BERT, §§4.2–4.3](https://aclanthology.org/N19-1423.pdf) · [Released training and decoding](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/run_squad.py)

~~~text
# Offset-preserving port: piece[g] carries [char_lo[g],char_hi[g]) in the original passage.
# Align a training annotation to inclusive piece indices (gs,ge); report unalignable gold.
q = wordpiece(question)[:max_question]
prefix = len(q)+2; cap = T-len(q)-3
require cap > 0 and stride > 0 and k > 0 and max_answer_length > 0
windows = []; lo = 0
while lo < len(piece):
    hi = min(lo+cap,len(piece))                 # exclusive
    windows.append((lo,hi))
    if hi == len(piece): break
    lo += min(hi-lo,stride)
for g in range(len(piece)):
    owner[g] = first_argmax(min(g-lo,hi-1-g)+0.01*(hi-lo)
                            for (lo,hi) in windows containing g)  # return window ID
for wid,(lo,hi) in enumerate(windows):
    ids = [CLS] + q + [SEP] + piece[lo:hi] + [SEP]
    type_ids = zeros(prefix) ++ ones(hi-lo+1)
    y = (prefix+gs-lo,prefix+ge-lo) if gold_exists and lo <= gs <= ge < hi else (0,0)
    save_feature(question_id,wid,pad(ids,T,0),pad(type_ids,T,0),pad(ones(len(ids)),T,0),y)
# Training: keep the original-question horizon, while sampling expanded features.
for batch in take(floor(num_training_questions*epochs/feature_batch_size), shuffled_repeating_feature_batches):
    a,b = unbind(affine_2(encoder(batch)),axis=last)
    L = (mean(cross_entropy(a,batch.start,axis=position)) +
         mean(cross_entropy(b,batch.end,axis=position))) / 2
    update_encoder_and_head(gradients(L), task_schedule)

# Decode one question. Use raw logits in a common score space across its windows.
candidates = []; null = +infinity
for wid,(lo,hi) in enumerate(windows):
    a,b = unbind(affine_2(encoder_eval(feature[wid])),axis=last)
    null = min(null,a[0]+b[0])
    for s in stable_topk(a,k):                  # indices over every packed position
        for e in stable_topk(b,k):
            if not (prefix <= s <= e < prefix+hi-lo): continue
            if e-s+1 > max_answer_length: continue
            gs,ge = lo+s-prefix,lo+e-prefix
            if owner[gs] != wid: continue
            candidates.append((a[s]+b[e],char_lo[gs],char_hi[ge]))
if candidates is empty:                         # portable recovery
    for wid,(lo,hi) in enumerate(windows):
        a,b = cached_or_recomputed_logits(wid)
        for gs in range(lo,hi):
            if owner[gs] != wid: continue
            for ge in range(gs,min(hi,gs+max_answer_length)):
                candidates.append((a[prefix+gs-lo]+b[prefix+ge-lo],char_lo[gs],char_hi[ge]))
if candidates is empty: return "" if version == 2 else NO_LEGAL_SPAN
ranked = stable_sort(candidates, descending_score)
answers = first_per_distinct_substring(ranked, original_passage)   # keep highest score per text
score,left,right = answers[0]
if version == 2 and null-score > development_threshold: return ""
return original_passage[left:right]
~~~

The release defaults to a total length of 384, up to 64 question pieces and a window advance of 128. For $q$ question pieces the window holds $C=T-q-3>0$ passage pieces. Advance by the smaller of the current length and the configured positive stride. Every start index belongs to the covering window maximizing $\min(i-\ell,r-i)+0.01(r-\ell+1)$ for inclusive window bounds $[\ell,r]$, breaking exact ties by first occurrence. The decoder keeps up to 20 start and end indices per window by default and limits a span to 30 pieces. It sorts by summed raw logits, maps to text and deduplicates the best distinct strings. Equal scores use stable enumeration order. For example, if the top one start and end are both [CLS], the sole proposed pair fails the passage test even when a one-piece answer exists. With no legal non-null combination the version 1 code can emit a literal placeholder, and the pinned version 2 code can dereference a missing non-null entry. For a portable decoder, use a deterministic complete search over legal bounded spans when pruning removes every candidate. Use the recovered span for version 1 and the null threshold comparison for version 2. In the example, the fallback scores the legal one-piece passage span. For version 2 it then compares its score with the null score; on exact span-score ties a portable policy can use original start then end offset and first window. If no legal span exists, return the declared null or input failure directly. Include this boundary in the evaluation contract.

The paper presents the one-window comparison as “non-null if best span score exceeds null score plus a tuned margin.” The release's threshold is on the opposite signed difference and the inequality resolves a tie in favor of the non-null candidate. Do not carry a threshold numerically from one convention to the other. Across windows raw logit sums and per-window normalized probabilities can rank spans differently. Inspect boundary-crossing answers, window overlap, unavailable spans, null calibration, offsets after normalization and the proportion of positives truncated before blaming the encoder. [Released decoder](https://github.com/google-research/bert/blob/eedf5716ce1268e56f0a50264a88cafad334ac61/run_squad.py)

The following readouts use the same encoder parameters for every input in a task. A portable tagger keeps a Boolean first-piece mask and uses the same mapping to return tags at inference.

~~~text
H = encoder(packed, types, valid_keys)
c = tanh(pool_affine(H[:,0]))
if task == class: logits = class_affine(dropout(c)); return CE(logits,label), argmax(logits,class_axis)
if task == regression: value = scalar_affine(c); return mean((value-label)**2), value
if task == choice:
    scores = reshape(scalar_affine(c), [num_prompts,num_choices])  # pack one pair per choice
    return mean(CE(scores,correct_choice,axis=choice)), argmax(scores,axis=choice)
if task == tagging:
    logits = tag_affine(H[first_piece & labeled_word])
    return mean(CE(logits,word_labels,axis=tag)), tag_affine(H[first_piece]).argmax(axis=tag)
if task == frozen_features:
    layers = stop_gradient(encoder_eval.all_layers(packed,types,valid_keys))
    features = concatenate(layers[-4:], axis=hidden)
    return tag_affine(two_layer_bidirectional_LSTM(features[first_piece], grouped_by_sentence))
~~~

[Task heads and readout locations, Fig. 4 and §§4–5](https://aclanthology.org/N19-1423.pdf)

## What did the comparisons identify?

- **Task results.** Table 1's selected GLUE test-column average is 79.6 for Base and 82.1 for Large versus 75.1 for the earlier generative Transformer. It excludes WNLI, mixes task metrics, and differs from the official leaderboard scores of 80.5 for Large and 72.8 for the earlier model. The open comparison also changes corpora, batch exposure, special-token training and tuning. On the Stanford Question Answering Dataset (SQuAD) version 1.1, Large alone reaches 90.9 development F1. Test F1 of 93.2 is from a seven-model ensemble with preceding TriviaQA supervision. Table 3's SQuAD 2.0 test F1 of 83.1 uses one Large model without TriviaQA. Table 4 reports 86.3% SWAG test accuracy for Large, with a human comparison based on only 100 samples. F1 balances precision and recall. In span answering it measures overlap of answer tokens, while named entity F1 counts matched labeled entities. The study fine-tuned its version 1.1 reader for three epochs with batch 32 and version 2.0 for two with batch 48, both at $5\times10^{-5}$. These are distinct experiments. [BERT, Tables 1–4](https://aclanthology.org/N19-1423.pdf)
- **Objectives.** Question Natural Language Inference (QNLI) evaluates question–sentence pairs. Table 5 uses Base with the authors' shared pretraining data and fine-tuning scheme. Full / without NSP / left-to-right without NSP obtain 88.5 / 87.9 / 77.8 SQuAD 1.1 development F1 and 88.4 / 84.9 / 84.3 QNLI development accuracy. Adding a randomly initialized bidirectional recurrent readout to the left-to-right model recovers SQuAD to 84.9. The no-NSP to left-to-right comparison changes the prediction loss and attention access together. The data support transfer from the combined recipe. They do not identify a context-only causal effect. [BERT, Table 5](https://aclanthology.org/N19-1423.pdf)
- **Capacity, training time and readout.** Table 6 increases depth, width or head count at the same training recipe, moving from 3 layers/768 hidden/12 heads to 24/1024/16. Held-out masked-target perplexity falls from 5.84 to 3.23 and matched Multi-Genre Natural Language Inference (MNLI) development accuracy rises from 77.9 to 86.6, averaged over five fine-tuning restarts for the downstream scores. Larger architectures spend more compute per update. Figure 5 plots *downstream MNLI development accuracy after fine-tuning* against *thousands of pretraining steps*. The masked objective crosses above the left-to-right curve early, continues improving from 500k to 1M, and ends around 84.5 versus 82.2. Neither axis measures wall-clock speed or masked-word accuracy. [BERT, Table 6 and Fig. 5](https://aclanthology.org/N19-1423.pdf)
- **Which tokens to corrupt.** Table 8 compares replacement mixtures conditional on selection. The mixed 80/10/10 model obtains 94.9 development F1 on frozen-feature named entity recognition versus 94.0 when every selected token is replaced by [MASK]. MNLI fine-tuning is 84.2 versus 84.3. Table 7 separately shows 96.1 development F1 for a frozen top-four concatenation against 96.4 for end-to-end Base. The frozen variants have no test scores in that table. The mismatch was more visible for that frozen-feature comparison than for the fully adapted MNLI classifier. [BERT, Tables 7–8](https://aclanthology.org/N19-1423.pdf)
- **Later tests.** Liu et al. found comparable or slightly stronger transfer with fresh online masking in their reproduction. Their Table 2 reports 84.0 MNLI-m development accuracy with paired segments and NSP versus 84.7 with document-bounded full sentences and no NSP, at broadly matched token exposure. Changing the input construction together with the objective prevents attributing the difference to the loss alone. Lan et al. later drew negatives by reversing the order of two adjacent segments from the same document, preserving topic while asking for order. Use the negative generator to specify what an auxiliary classifier has an incentive to learn. [RoBERTa, §§4.1–4.2](https://arxiv.org/html/1907.11692) · [ALBERT, §3](https://arxiv.org/abs/1909.11942)

## Change the method without losing the comparison

**A domain with specialized vocabulary.** First transfer an intact tokenizer, encoder, pooled head if used, and input layout. Measure the number of pieces per word and by task-critical term, truncation rate, held-out original-domain and new-domain MLM loss, and downstream development scores. For adaptation on unlabeled domain documents, first continue MLM with the existing vocabulary. For short, unordered records, train MLM on contiguous available text. Drop the relationship head and its loss if adjacency has no defensible meaning. An inherited pooler then receives no MLM gradient and needs a supervised signal later. Preserve output tying and record whether any old objective continues. Compare the original checkpoint, continued MLM with original tokens, then a vocabulary extension at equal new-domain exposure. [BERT, §§3–5](https://aclanthology.org/N19-1423.pdf) · [RoBERTa, §4.2](https://arxiv.org/html/1907.11692)

If adding entries, retain every old ID and embedding row, extend the decoder bias and ensure the output table still shares the input table. A new embedding can start near the mean of the old piece vectors for that term or from a draw at the old embedding scale. Those are engineering alternatives. New bias rows can start at zero. For continuation with saved moments, copy only slots for unchanged tensors or preserved rows and initialize new-row slots to zero. For a fresh adaptation run, reset all moments and record the new schedule. At one gathered hidden row $h$ with target $y$, a decoder row $E_j$ receives gradient $(p_j-\mathbf1[j=y])h$, plus input-side gradients at attended occurrences because the table is shared. Thus even a new row with no positive targets can receive a suppressive update. A larger output vocabulary changes the softmax denominator immediately even if no input IDs change. New segmentation can also move every later position and break span alignments. Test encoder states on old inputs with the original ID sequence and dropout off, then separately compare tokenization, decoding scores, offsets and retained task performance. For vocabulary comparisons, match original documents or raw input bytes and report actual pieces and masked positions. Per-piece MLM loss lives on different alphabets. Compare fixed masks and IDs on unchanged text under one tokenizer for retention, and use the same labeled task examples and span/word metrics for cross-tokenizer utility. Two identical new rows receiving identical decoder-only gradients and identical optimizer updates would move together until distinct input occurrences or targets supply different gradients. To assign a different rate to appended rows, apply a rowwise multiplier to the *completed normalized parameter update*, including any intended decay, while retaining one shared table and matching rowwise optimizer state. Multiplying raw gradients before adaptive normalization need not produce the desired relative step. SciBERT continued the existing-vocabulary variants from BERT Base and trained its new scientific-vocabulary variants from scratch. The comparison changes initialization as well as vocabulary and supplies no test of this incremental row extension. [SciBERT, §3.3](https://aclanthology.org/D19-1371/)

~~~text
# Checkpoint extension; keep old row IDs and all surviving shared references.
new_E = concatenate([E, truncated_normal([added_tokens,H],scale=0.02)], axis=row)
token_lookup.weight = new_E; mlm_decoder.weight = same_parameter(new_E)
vocab_bias = concatenate([vocab_bias,zeros(added_tokens)])
position_table = concatenate([position_table,truncated_normal([added_positions,H],0.02)], axis=row)
config.vocab_size = rows(new_E); config.max_positions = rows(position_table)
if continuing_optimizer:
    for expanded_parameter in [new_E,vocab_bias,position_table]:
        for moment in optimizer.moments(expanded_parameter): extend_new_rows_with_zeros(moment)
else: reset_optimizer_and_schedule()
return checkpoint, tokenizer_with_appended_ids, updated_input_length_policy
~~~

Moderate the rate on old layers while allowing new rows and heads to learn, bound warmup by actual update count, and track update-to-weight ratios, new-token frequency and original-task regression. If new targets are rare, a global rate increase can damage the encoder before new rows are estimated. Increase informative exposure or retain the original tokenizer if the extension fails the matched controls.

**Long passages or strict latency.** Learned absolute positions support only rows present in the table. A longer tensor alone cannot introduce trained positions. Start with overlapping windows when a window contains both the answer and enough evidence to identify it. Under the release filter the window owning the start must also contain the end. Otherwise local question-conditioned encoders cannot recover the required evidence or propose the desired span. Tune stride and maximum answer length on a distribution that includes long and unanswerable passages. If the task requires evidence spread beyond the window, compare a longer position table with deliberate initialization of new rows, long-sequence continued pretraining and an equal-budget window baseline. As one implementable extension, copy rows $0$ through $T_{\max}-1$, append independently drawn rows at the original initialization scale, and update both the position configuration and input builder. Keep the original position IDs for short inputs. Copy old row moments only on a true continuation, zero the new slots, and otherwise restart all slots. Ensure real long text and supervised or masked positions actually exercise the appended rows. Mix in short documents, compare old-sequence states before updating, and monitor task quality by position after updates. Look for excess new-row updates or boundary degradation before raising the encoder rate. Lengthening a sequence from $T$ to $2T$ quadruples the dense score matrix per head and doubles the positionwise activations. A full layer has time terms on the order of $BT^2H$ and $BTH^2$. Reducing microbatch size can change the number of targets and sequences per update. Recalculate the accumulation, number of schedule steps and token exposure. Each dense attention layer may materialize $BAT^2$ scores and the feed-forward intermediate has $4BTH$ entries. Training also retains backward activations and two moment slots per optimized parameter. The tied MLM release decodes $BC_m$ rows, including padding; a compact implementation decodes $\sum_b|M_b|$. For $R$ decoded rows the vocabulary projection costs order $RHV$ forward work and produces $RV$ logits, in addition to the hidden transform and training derivatives. Report both the real target count and allocated decoder cost separately from encoder inference. Log memory, latency by length, accuracy by evidence distance, and performance on retained short inputs. Count the number of query-window or query-candidate encodings at serving time, the storage required to retain generated inputs or cached features, and all validation or restart runs. Include parameter, gradient and moment arrays, forward and backward work and optimizer updates when budgeting a training comparison. Longformer repeated pretrained 512-position rows to initialize a 4,096-position table, changed the attention pattern and continued pretraining on long text. Repeated rows are independent parameters at distinct positions and can separate under different training gradients. Its reported benefits do not measure the isolated dense-table extension. [Longformer, §5 and Table 5](https://arxiv.org/html/2004.05150#S5)

**Different inference contracts.** A causal next-token service cannot expose right-side text during training or prediction. Applying a triangular mask at deployment to a pretrained bidirectional stack changes every layer's available evidence and does not train an autoregressive likelihood. A pairwise retrieval service that needs separately cacheable document embeddings cannot cache BERT's original joint score, because passage states already depend on the query. A practical comparison can shortlist with a separately trained retrieval model and rerank a bounded candidate set with this cross-encoder. Measure recall of the shortlist, end-to-end ranking quality and pairwise latency before attributing any gains to the reranker. For any port, check that changing a real right-hand token *can* change an earlier representation, appending masked padding preserves earlier predictions within numerical tolerance, and only selected MLM targets contribute to the loss. Keep validation documents, token budgets, selection opportunities and task-specific metrics fixed across alternatives. These are engineering checks and proposed experiments. This study documents reported results and source inspection, with no model run. Source and figure inspection
