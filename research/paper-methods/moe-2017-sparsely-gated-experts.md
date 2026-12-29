# How to add expert capacity while evaluating only a few experts per token

Shazeer and colleagues put a bank of feed-forward networks between recurrent layers and taught a router to decide which networks should process each token. They called the layer a sparsely-gated mixture of experts (MoE). On the One Billion Word Benchmark, four always-active experts gave test perplexity 45.0. Routing each token through four of 4,096 experts gave 34.1 after the same ten epochs. The paper counts 8.4 and 8.9 million forward multiply-adds per token, respectively, excluding the vocabulary head. The second model stored 5.1 billion parameters in total and required enough simultaneous tokens to use the experts efficiently. Sparse evaluation buys access to many more weights per unit of expert arithmetic. Memory, communication, training examples per expert and the latency of a single prediction still matter. [Shazeer et al., §§3, 5.1 and Table 7](https://arxiv.org/pdf/1701.06538)

A good first use is a model with plentiful contextual inputs, a costly position-wise transformation and room to store more weights. Keep the host representation, output head and supervision. Replace one transformation, verify how rows return to their original positions and compare under the actual training and serving budgets. For a pretrained host, copying its existing transformation into every expert can preserve its predictions at conversion. The exact conditions and the first optimizer update are derived below. [Sparse Upcycling, §2 and Appendices B.6–B.8](https://arxiv.org/pdf/2212.05055)

## What changed

An expert is a network with its own weights. For input $x$, a gate supplies a weight $G_i(x)$ for expert $i$. Their weighted sum, $y=\sum_i G_i(x)E_i(x)$, is an intermediate representation. The task head still makes the prediction. Eigen, Ranzato and Sutskever already stacked such mixtures. A subsequent gate read a representation formed by the earlier mixture. They temporarily suppressed experts whose running gate assignment exceeded the mean by a margin, then removed that constraint. Their experiments showed distinct assignments on translated handwritten digits and speech. Shazeer et al. cite this work directly. They made sparse execution part of the layer, used the same layer at each word position, trained the selection and expert networks together and pooled rows from multiple devices for each stationary expert. [Eigen et al., §§2–4 and Figure 1](https://arxiv.org/pdf/1312.4314) · [Shazeer et al., §§1.3–4](https://arxiv.org/pdf/1701.06538)

| Decision | How it changes the computation |
| --- | --- |
| Select $k$ experts before normalizing | The selected experts share one unit of gate weight for each valid token. Only their networks run. Gaussian noise during training allows different experts to receive early examples. |
| Penalize uneven gate mass and uneven expected counts | Two experts can carry the same total gate mass while one handles many more rows. The first penalty addresses influence and the second addresses workload. |
| Route through groups for large banks | A shared first gate selects groups. Separate gates inside those groups select leaves using the original input. Primary and secondary weights multiply. |
| Pack examples across data replicas | The owners of the experts receive rows from all participating replicas. At return, each replica recovers a weighted vector for every original row. |
| Require equal counts per expert for the historical single-pair translation experiments | Each expert picks rows from the training batch. At inference an individually learned threshold for each expert approximates the training decision without access to a large batch. The number of experts per token can vary. |

The study reconstructs those operations and the language-model caller. It also covers the large-corpus optimizer change and a pretrained feed-forward conversion. The translation attention rewrite in Appendix G makes matrix multiplication across source and target positions easier. It is an additional change to the translation comparison and need not accompany a new expert layer. No original experimental checkpoint or full training graph was identified. The 2017 Tensor2Tensor sources establish release behavior for the expert utilities. Their noisy router and variable-size dispatch are useful reference implementations. [Paper, Appendices A–G](https://arxiv.org/pdf/1701.06538) · [June public implementation](https://github.com/tensorflow/tensor2tensor/blob/3d9c62f2aca9492db5c22676416974005b9dcbae/tensor2tensor/utils/expert_utils.py)

## What the figures and experiments establish

Figure 1 shows two successive positions between lower and upper recurrent layers. At each position the same input feeds the router and its selected experts. The highlighted second and penultimate experts each multiply their output by their own gate and send it to a sum. The recurrent arrows are on the surrounding layers. Thus the lower recurrent layer can finish its sequence before the expert layer batches all its positions. The two highlighted experts illustrate the diagram. The flat low-compute language experiments actually use four. The post-mixture sigmoid, dropout and residual connection come from Appendix C.1. [Paper, Figure 1 and Appendix C.1](https://arxiv.org/pdf/1701.06538)

Figure 2 plots test perplexity, where lower is better. Its left horizontal axis is logarithmic in parameters excluding embeddings and the vocabulary head. The flat and hierarchical series approach one another around the 256-expert point. Table 7 gives 35.7 and 36.0 there. Adding more hierarchical experts then helps with diminishing returns. The horizontal axis in the right panel gives forward cost on a logarithmic scale. The recurrent baselines and roughly four-billion-parameter expert models both improve as cost increases. The models differ in expert width, number of experts, recurrent width and selected dropout. The plots give individual model results without seed intervals. An experiment that aims to credit *learned selection* should also compare balanced random routing at the same bank size, active width, exposure, wall time and search budget. That comparison is absent. [Paper, Figure 2, Table 1 and Table 7](https://arxiv.org/pdf/1701.06538)

Figure 3 uses the same parameter convention. Blue crosses show test perplexity after ten billion training words and green circles after 100 billion. The largest bank reverses the improvement. After the full corpus, 65,536 experts give 28.9 versus 29.2 for 131,072. The four-layer recurrent baseline gives 47.0. Observed throughput falls from 0.72 to 0.30 trillion floating-point operations per second per graphics processing unit between the two largest models. The authors point to a fixed batch spread over more devices. Fewer examples per expert and saturation of useful capacity are also plausible. To distinguish these, separately vary the tokens per update and cumulative tokens per expert, while measuring both validation loss and time to a fixed loss. [Paper, Figure 3 and Table 8](https://arxiv.org/pdf/1701.06538)

Table 6 isolates the balancing weights more directly on the flat 256-expert language model over ten epochs. With no penalties, test perplexity is 39.8 and the most heavily loaded expert has 17.80 times the mean estimated load. Importance-only weighting of 0.2 gives 35.6 and 1.47. Load-only weighting of 0.2 gives 35.7 and 1.15. Setting both to 0.1 gives 35.6 and 1.14, with coefficients of variation of 0.06 for mass and 0.05 for load. The utilization statistics average training batches. These runs support a need to control imbalance here. They offer little basis for choosing between nearby penalty settings on quality alone. An estimate from a batch also cannot guarantee that an expert buffer will hold the next batch. [Paper, Appendix A, Table 6](https://arxiv.org/pdf/1701.06538)

Figure 4 plots test perplexity against training source words, with separate English–French panels for the public and production corpora. It compares 0, 32, 512 and 2,048 experts. The authors attribute early differences partly to batch size; the zero-expert baseline also has a different compute budget. **These single-pair models used the batchwise gate in Appendix F.** The longer 2,048-expert run reaches 40.56 tokenized bilingual evaluation understudy (BLEU) points on the 2014 Workshop on Statistical Machine Translation (WMT) English–French test set. The English–German run reaches 26.03. Changes to depth, attention, training and hardware accompany the comparison. Table 9 inspects high-weight *training* contexts for three experts, which suggests specialization but gives no bank-wide or held-out measure of it. The multilingual experiment instead used flat noisy top-2 at both encoder and decoder. It improved test BLEU over the multilingual baseline in eleven of twelve directions; English–Korean fell from 18.41 to 16.62. The authors suggest oversampling of rare pairs. A matched per-language exposure comparison would test that explanation. [Paper, §§5.3–5.4, Figure 4, Tables 2–5 and 9, Appendices E–G](https://arxiv.org/pdf/1701.06538)

## From gate scores to expert outputs

**Inputs and conventions.** A routing batch has $N$ valid token positions, each with a unique source identity such as (replica, sequence, time). Repeated vocabulary IDs are different positions. Each input row has width $D$. A flat bank has $E$ experts of compatible output width $O$. Initialize each historical expert independently; zero initialization in Appendix A applies to the router matrices. The input and expert parameters are finite. Indices below start at zero. One routing batch spans all synchronous data replicas. Use a floating-point format with sufficient range for gate arithmetic, stable softplus and max-subtracted softmax. Dispatch by selected indices. Detect an unrepresentable intended-positive gate before using it for learning or claiming the published active count. Reject a nonfinite intermediate or candidate state before use. The examples below are analytical pseudocode.

### Noisy top-k and the two balancing losses

Each router has separate $D\times E$ matrices for mean scores and noise scale. Their published zero initialization makes all clean scores equal and gives a positive standard deviation, $\operatorname{softplus}(0)=\log 2$. Independent noise breaks the initial ties during training. With $k>1$, task gradients can change the relative weights of the selected experts. The derivative through the discrete membership itself is zero under the usual fixed-order backward pass. For an expert outside the selected set, the separate load objective can still provide a signal. [Paper, §2.1 and Appendix A](https://arxiv.org/pdf/1701.06538)

```text
noisy_route(X[N,D], router{Wg,Wn,k,noise_floor}, training, random_stream):
    E = columns(Wg); require 1 <= k <= E
    clean = X @ Wg
    score = clean
    if training:
        sigma = stable_softplus(X @ Wn) + noise_floor
        require finite(sigma) and all(sigma > 0)
        Z = independent_standard_normals([N,E], random_stream)
        score = clean + sigma * Z
    require finite(score)
    edges = []; load = zeros(E)
    for r in range(N):
        # Descending score, ascending expert ID on ties. Retain *live* sorted values.
        rank = sort_ids(range(E), key=(-score[r,id], id))
        S = rank[0:k]
        weight = stable_softmax(score[r,S], axis=experts)
        require all(weight > 0) and finite(weight)
        for u in range(k):
            edges.append((r, S[u], weight[u]))
        if training and k < E:
            for e in range(E):
                # Removing a winner promotes the current (k+1)st.
                rival = rank[k] if e in S else rank[k-1]
                load[e] += normal_CDF((clean[r,e] - score[r,rival]) / sigma[r,e])
        else:
            for e in S: load[e] += 1
    return edges, load

cv2(v):
    # Flatten all experts, including unused ones. Use population variance.
    avg = mean(v)
    return mean((v - avg)^2) / (avg^2 + 1e-10)
```

Here $\Phi$, the cumulative distribution function of a standard normal, integrates over a fresh noise draw **for the candidate only**. The other experts keep their sampled scores. Do not redraw once per rival or compare a selected expert to itself. For a sorted score row $(3,2,0)$, $k=2$, clean scores $(2,1,0)$ and unit standard deviations, experts 0 and 1 face threshold 0, while expert 2 faces threshold 2. Their inclusion estimates are $\Phi(2),\Phi(1),\Phi(-2)$. Their sum need not be exactly two on this draw. The dispatched rows are exactly two. Removing the gradient from the rival's score would also change the derivative of the estimator. The report uses the actual selected IDs to resolve finite ties. For $k=E$, every expert is visited and there is no outside rival. At inference the report uses clean scores and hard counts for diagnostics. The June release disables the noise multiplier at inference and uses a small denominator offset inside its normal cumulative distribution function. The paper writes no additive noise floor; set it to zero for its formula, or 0.01 for the June release's training default. [Paper, Eqs. 3–11](https://arxiv.org/pdf/1701.06538) · [June release, noise default](https://github.com/tensorflow/tensor2tensor/blob/3d9c62f2aca9492db5c22676416974005b9dcbae/tensor2tensor/utils/expert_utils.py#L37-L52) · [Load estimator](https://github.com/tensorflow/tensor2tensor/blob/3d9c62f2aca9492db5c22676416974005b9dcbae/tensor2tensor/utils/expert_utils.py#L359-L442) · [Training and evaluation](https://github.com/tensorflow/tensor2tensor/blob/3d9c62f2aca9492db5c22676416974005b9dcbae/tensor2tensor/utils/expert_utils.py#L536-L581)

Importance is the sum of returned gate weights for an expert. Load is the sum of its per-row inclusion estimates. For four rows going to expert A with weight 0.25 and one row going to B with weight 1, A and B have the same importance and different observed counts. Other experts can carry the remaining row weights. For each vector, the squared coefficient of variation is its variance divided by the square of its mean. Compute both penalties over the full bank. Averaging separate penalties across replicas or microbatches changes the objective because the variance and its denominator are nonlinear. To reproduce one pooled batch, aggregate expert totals, including the hierarchical numerator and actual group counts, before normalizing. Keep their gradient paths across replicas. Gradient accumulation with separate per-microbatch penalties is a different recipe. [Paper, §4 and Appendix B](https://arxiv.org/pdf/1701.06538) · [Tensor2Tensor, distributed reductions](https://github.com/tensorflow/tensor2tensor/blob/12c59a7d3fa452af0de7b792126d32c35d60d37f/tensor2tensor/utils/expert_utils.py#L692-L729)

### Equal-size expert batches in the single-pair translation experiment

The paper's alternative in Appendix F has a different selection axis. It computes a probability over experts for each row, then each expert takes its highest-scoring $m=kN/E$ rows. The integer $k$ describes the *average* number of experts per row in this training variant. Some rows can get no expert. Appendix E describes exactly four experts per input for its single-pair models, but Appendix F explicitly gives equal counts per expert and an average of $k$ per row. Equations 16–18 allow unequal row counts, as the example below shows. The formula supports the average statement; the paper gives no extra operation that would enforce exactly four per token. At inference, the learned cutoff for each expert replaces competition with other rows. The published equations leave rounding, a zero normalization denominator and threshold-training details partly unspecified. This implementation requires exact divisibility inside every routing call during training, including each secondary group, defines an empty selection as a zero mixture and fits thresholds using the summed mismatch in Eq. 20. The choices make the layer usable on their stated domain. [Paper, Appendix F, Eqs. 15–20](https://arxiv.org/pdf/1701.06538)

```text
strict_route(X[N,D], router{Wg,T[E],k}, training):
    p = rowwise_stable_softmax(X @ Wg); E = columns(p)
    require finite(p) and all(p > 0) and finite(T) and 1 <= k <= E
    above = p > T[None,:]                       # equality fails the cutoff
    M = above
    fit = 0
    if training:
        require (k*N) mod E == 0
        m = (k*N) / E
        M = zeros_bool(N,E)
        for e in range(E):
            order = sort_ids(range(N), key=(-p[row,e], row))
            M[order[0:m],e] = true
        # Literal Eq. 20. Comparisons have no gradient. The scores and T are live.
        fit = sum((float(above) - float(M)) * (p - T[None,:]))
    edges = []
    for r in range(N):
        S = ids_where(M[r,:])
        if length(S) == 0: continue
        denom = sum(p[r,S]); require finite(denom) and denom > 0
        for e in S:
            w = p[r,e] / denom; require finite(w) and w > 0
            edges.append((r,e,w))
    load = sum(float(M), axis=rows)
    return edges, load, fit

route(X, router, training, rng):
    if router.kind == "strict": return strict_route(X, router, training)
    edges, load = noisy_route(X, router, training, rng)
    return edges, load, 0
```

For three rows, three experts and $k=1$, let the score probabilities be $(0.42,0.43,0.15)$, $(0.41,0.35,0.24)$ and $(0.40,0.32,0.28)$. Each column takes one row. The first row gets experts 0 and 1 with weights $42/85$ and $43/85$, the second gets none and the third gets expert 2 with weight 1. Per-row top-1 would give three assignments with a different distribution. With inference thresholds $(0.415,0.40,0.25)$ the same assignments occur without access to other rows. A score equal to its threshold fails the test. If a selected score lies below threshold, its mismatch term is $T_e-p_{re}$ and descent lowers the threshold. Eq. 20 also gives a score gradient if applied literally. The paper does not specify whether its training graph stopped that score gradient, the penalty coefficient or the initial thresholds. Use equal thresholds $1/E$ only as a proposed training start, monitor agreement, per-expert counts and uncovered rows on held-out batches and serialize the learned thresholds for serving. A future token can affect an earlier row's batchwise training mask if both compete in a decoder pool. For a causal decoder, form each competition pool from the same time step across independent sequences, with at most one position from each sequence in that pool, or use the token-wise router. Never use a later position from the same sequence to decide an earlier assignment. Bucket sizes must make the quota integral at each time and within each visited strict child. If they do not, the specified strict training algorithm rejects that batch; use compatible length buckets or a token-wise gate for this case. [Paper, Appendices E–F](https://arxiv.org/pdf/1701.06538)

### Flat and hierarchical dispatch

Each edge carries a local row, an expert and a differentiable weight. A two-level bank indexes leaves by (group, expert within group). The secondary gate reads the same row as the primary gate. A group receives only rows assigned to it. Computing every secondary router for every input would lose the benefit of reducing the branching factor. A combined leaf weight is the product of the primary and secondary weights. For smooth load, multiply the primary estimated count by the conditional secondary load divided by the *actual* number of rows in that group. That product gives the load penalty a path back to the primary router. [Paper, Appendix B, Eqs. 12–14](https://arxiv.org/pdf/1701.06538)

```text
mixture(X[N,D], bank, training, rng):
    # bank.leaves contains every expert, with a common output width O.
    first, parent_load, fit = route(X, bank.primary, training, rng)
    L = zeros_like_leaf_index(bank)
    if bank.is_flat:
        leaf_edges = first
        L = parent_load
    else:
        leaf_edges = []
        for g in range(bank.groups):
            members = [(r,a) for (r,group,a) in first if group == g]
            n = length(members)
            if n == 0: continue                 # zero L[g,:], no estimated child rates
            original = [r for (r,a) in members]
            child, child_load, child_fit = route(X[original,:], bank.secondary[g],
                                                  training, rng)
            fit += child_fit
            L[g,:] = parent_load[g] * child_load / n
            for (j, e, b) in child:
                (r,a) = members[j]
                w = a*b; require finite(w) and w > 0
                leaf_edges.append((r, (g,e), w))
    Y = zeros(N,bank.O); I = zeros_like_leaf_index(bank); count = zeros_like(I)
    buckets = {e: [] for e in bank.leaves}
    for (r,e,w) in leaf_edges:
        buckets[e].append((r,w)); I[e] += w; count[e] += 1
    for e in bank.leaves:
        if length(buckets[e]) == 0: continue
        rows = [r for (r,w) in buckets[e]]
        # On distributed devices, send X[rows] to the owner, retain these row IDs.
        output = bank.leaves[e].forward(X[rows,:])     # output[j] belongs to rows[j]
        for j in range(length(rows)):
            (r,w) = buckets[e][j]
            Y[r,:] += w * output[j,:]
    penalty = bank.wI * cv2(flatten(I)) + bank.wL * cv2(flatten(L)) + bank.wT * fit
    return Y, (penalty if training else 0), count

feed_forward_expert(X, W1[D,H], W2[H,O]):
    return max(X @ W1, 0) @ W2                       # one historical hidden layer
```

If the strict mask includes a zero softmax probability after underflow, a nonempty row sum can hide the lost edge. Likewise two representable gate weights can have an unrepresentable product in a hierarchy. Retry these computations in a wider precision when a positivity check fails. The historical leaf in this reconstruction calls `feed_forward_expert`. The June library also exposes optional per-layer width scaling. Keep that convention if loading weights trained with it. The algebra above describes variable-length dispatch with no token cap. Each source remembers its row IDs, weights and positions in the owner's concatenated message. Split the replies by those same lengths, then scatter-add at the source. Backpropagation reverses these gathers and sums. An owner can process an empty bucket by doing no expert computation. An empty *group* gives no observations of its child distribution. Its leaf-load rows are assigned zero here, even if the parent has positive smooth load; that limits the quality and gradient of the estimate on small batches. The June implementation multiplies the zero secondary total by the parent estimate divided by the actual count plus a small epsilon. [Tensor2Tensor, hierarchical dispatch and load](https://github.com/tensorflow/tensor2tensor/blob/3d9c62f2aca9492db5c22676416974005b9dcbae/tensor2tensor/utils/expert_utils.py#L823-L871) · [SparseDispatcher](https://github.com/tensorflow/tensor2tensor/blob/3d9c62f2aca9492db5c22676416974005b9dcbae/tensor2tensor/utils/expert_utils.py#L908-L958)

With primary weights $(0.75,0.25)$, child weights $(0.8,0.2)$ and $(0.6,0.4)$, four scalar expert values $(2,4,10,20)$ give $0.6(2)+0.15(4)+0.15(10)+0.1(20)=5.3$. Multiplying the primary weight twice changes that number. For the strict variant at inference, suppose primary weights are $(0.6,0.4)$, the first child chooses an expert returning 10 and the second child chooses none. The mixture returns 6, its leaf importance sums to 0.6 and the example language-model caller adds $\operatorname{sigmoid}(6)$ before the next recurrent layer. Renormalizing the surviving leaf would give 10 before that sigmoid. This handling of partial coverage follows the explicit zero-child convention above; Appendix F leaves the empty case unspecified. In a group that actually receives two rows, primary estimated load 2.4 and child estimated load $(1.5,0.5)$ give leaf loads $(1.8,0.6)$. Those estimates are distinct from both scalar mixture weights and bucket counts. In the low-compute language models the root has 16 groups, one per graphics processing unit. Selecting two groups and two experts per group gives four actual leaf calls for every valid token. An ordinary flat gate and a hierarchical gate over the same leaves need not select the same four. [Paper, Appendix C.1](https://arxiv.org/pdf/1701.06538)

### Train the language model and predict without targets

The caller below uses separate sentences with valid prefixes. Prepare training pairs by shifting tokens within each sentence so that output at position $t$ predicts its next word, including the end-of-sentence marker. At inference the valid prefix can include the last observed token without a target. A long short-term memory (LSTM) layer is a standard recurrent sequence operator here. Each call resets both recurrent layers for each sentence and advances only valid positions in time order. Reprocessing a prefix makes this inference caller simple and costs more than preserving the recurrent states. Layer widths match for the residual additions. Inverted dropout masks stay fixed across any recomputation of the same forward pass. [Paper, Figure 1 and Appendix C.1](https://arxiv.org/pdf/1701.06538)

```text
language_forward(P, token_ids[B,T], valid[B,T], training, rng):
    # P holds embeddings, two LSTMs, bank, dropout probability and vocabulary head.
    pos = [(b,t) for b in range(B) for t in range(T) if valid[b,t]]
    if length(pos) == 0: return {}, 0, zeros_like_leaf_index(P.bank)
    U = inverted_dropout(P.embedding[token_ids], P.drop, training, rng)
    A = U + inverted_dropout(masked_LSTM(P.lower, U, valid), P.drop, training, rng)
    # Appendix C uses noisy gates and runs one pooled call. The optional strict
    # training variant restricts each competition to independent sentences at time t.
    gates = [P.bank.primary] + (P.bank.secondary if not P.bank.is_flat else [])
    if training and any(g.kind == "strict" for g in gates):
        pools = [[(b,t) for b in range(B) if valid[b,t]] for t in range(T)]
    else:
        pools = [pos]
    V = copy(A); aux = 0; count = zeros_like_leaf_index(P.bank)
    for pool in pools:
        if length(pool) == 0: continue
        X = stack([A[b,t,:] for (b,t) in pool])
        Y, pool_aux, pool_count = mixture(X, P.bank, training, rng)
        aux += (length(pool)/length(pos)) * pool_aux
        count += pool_count
        delta = inverted_dropout(sigmoid(Y), P.drop, training, rng)
        for r in range(length(pool)):
            (b,t) = pool[r]; V[b,t,:] = A[b,t,:] + delta[r,:]
    H = V + inverted_dropout(masked_LSTM(P.upper, V, valid), P.drop, training, rng)
    logits = {(b,t): H[b,t,:] @ P.head.W + P.head.b for (b,t) in pos}
    return logits, aux, count

train_language(state, ids, valid, target_at_pos):
    # target_at_pos is nonempty and defined at every valid input position.
    if length(target_at_pos) == 0: return state
    work_rng = clone(state.rng)
    logits, aux, count = language_forward(state.P, ids, valid, true, work_rng)
    require keys(logits) == keys(target_at_pos)
    data_loss = mean([-log_softmax(logits[z])[target_at_pos[z]] for z in keys(logits)])
    loss = data_loss + aux
    if not finite(loss): return state
    gradients = backward(loss, state.P.trainable)
    return commit_step(state, gradients, loss, work_rng)

predict_next(P, prefix_ids, valid):
    logits, _, _ = language_forward(P, prefix_ids, valid, false, no_random_draws)
    return {b: softmax(logits[b,last_valid_time(b)]) for b with a nonempty prefix}

score_sentences(P, batches_with_shifted_targets):
    nll = 0; n = 0
    for (ids,valid,target) in batches_with_shifted_targets:
        logits, _, _ = language_forward(P, ids, valid, false, no_random_draws)
        require keys(logits) == keys(target)
        for z in keys(target):
            nll -= log_softmax(logits[z])[target[z]]; n += 1
    require n > 0
    return exp(nll/n)
```

The historical language-model path has only noisy gates and uses one routing batch. The optional strict training example ranks across different sentences at one time and weights each pool’s auxiliary objective by its share of valid rows. Both the ranking pools and this weighting change the training objective relative to ranking all times together; this variant illustrates a causal adaptation. Threshold inference uses no cross-row ranking. This caller implements the Appendix C ordering, including the sigmoid after the weighted sum and before dropout. On a strict-route row with no assignments, the proposed zero-mixture convention therefore adds $\operatorname{sigmoid}(0)=0.5$ per feature before dropout. A host with a plain feed-forward residual would add zero. If two occurrences of the same word receive scalar expert outputs $(2,10)$ with weights $(0.75,0.25)$ and $(12)$ with weight 1 respectively, the recovered rows are 4 and 12. The upper recurrent layer receives different inputs at the two times, and their logits pair with different shifted targets. Joining on vocabulary ID would silently change both predictions. In a tie at clean initialization a deterministic no-noise router repeatedly selects the same lowest-index experts. That is a poor test of the distribution during noisy training.

One reported configuration with this structure is **MoE-4096-h**. Use 512-dimensional embeddings, two 512-unit recurrent layers, and a 512-dimensional input and output for the mixture. Its 16 groups each contain 256 separate experts with a 1,024-unit rectified hidden layer. Select two groups and two leaves per group, set the importance and load weights to 0.1 each, and use dropout probability 0.2. The authors used about 300,000 words per synchronous update on 16 K40 devices for 27,000 updates. Their four-expert always-active comparison used dropout probability 0.1, selected by the same search procedure. The paper does not give the peak learning rate or the complete vocabulary sampler. [Paper, Appendix C.1 and Table 7](https://arxiv.org/pdf/1701.06538)

The training caller uses full vocabulary cross-entropy to define a complete portable objective. Appendix C trained the vocabulary head with importance sampling for a vocabulary of 793,471 words; the released expert utilities do not establish that sampler or its exact correction. Exact full-head validation uses the vocabulary distribution and aggregates log probabilities across positions, including sentence ends. The reported forward-operation proxy excludes that head; the paper's achieved-throughput calculation instead includes its sampled training work, backward work and two floating-point operations per multiply-add. A dense head can dominate a reconstruction even when sparse experts are inexpensive. [Paper, §§5.1–5.2 and Appendix C](https://arxiv.org/pdf/1701.06538)

Selected experts get gradients multiplied by their gate weights. The router gets task gradients through the selected softmax and load gradients through both the score and noise projections. The lower representations get gradients through gating, expert transformations and residuals. The cumulative distribution remains differentiable for nonselected candidates when it has not numerically saturated. Index selection has no learned straight-through gradient in this construction. With $k=1$, a softmax over a single selected logit returns 1. The task and importance terms then supply no local router derivative. The smooth-load loss can still train the router, but carries no direct preference for the expert that improves this prediction. Switch Transformer instead computes probabilities over the full bank and uses the selected expert's original probability as its multiplier. A one-expert output can then teach the router from the task gradient. Its capacity rule can also skip overloaded experts, passing the token along the residual path. These changes affect both the function and the evidence one can transfer. [Paper, §2.1](https://arxiv.org/pdf/1701.06538) · [Switch Transformers, §§2.1–2.2 and Figures 2–3](https://jmlr.org/papers/volume23/21-0998/21-0998.pdf)

### Optimizer state at large scale

On the billion-word benchmark the authors used Adam, with a linear rise for 1,000 updates followed by inverse-square-root decay. They tuned dropout for each model. On their largest news corpus, recomputing expert hidden activations during backward saved peak memory. For expert matrices they used zero first-moment decay, eliminating the first-moment buffer, and factored the second-moment estimate into row and column means. A matrix of size $D\times H$ then needs $D+H$ stored moment entries. The parameters themselves still need $DH$. Here is a portable update consistent with the published approximation. The paper does not determine its epsilon, bias-correction details or exact per-parameter optimizer settings. The full Adam branch below means the standard bias-corrected update. [Paper, Appendices C–D](https://arxiv.org/pdf/1701.06538)

```text
commit_step(state, gradients, loss, work_rng):
    # All groups use dense zero gradients for unused trainable parameters. Frozen
    # parameters and all their slots are skipped. No weight decay in this example.
    # schedule[group](step), beta2 in [0,1), eps > 0, and optimizer mode are configured.
    if not finite(loss, gradients): return state
    proposal = staged_state(state); s = state.step + 1  # logical candidate, no live writes
    for p in state.P.trainable:
        g = gradients.get(p, zeros_like(p))
        lr = state.schedule[group(p)](s)
        old = state.slot[p]; u = old.age + 1       # age counts this parameter's updates
        if group(p).mode == "factored_expert_matrix":
            q = square_in_wide_accumulator(g)
            if not finite(q): return state
            R = beta2*old.R + (1-beta2)*mean(q, axis=columns)
            C = beta2*old.C + (1-beta2)*mean(q, axis=rows)
            if not finite(R,C) or any(R < 0) or any(C < 0): return state
            avg = wide_mean(R); correction = 1 - beta2^u
            if not finite(avg,correction,lr) or correction <= 0: return state
            if avg == 0:
                if any(R != 0) or any(C != 0): return state
                V = zeros_like(p)
            else:
                V = outer(R/avg,C)                    # normalize before multiplying
            if not finite(V) or any(V < 0): return state
            corrected = V / correction
            if not finite(corrected): return state
            denom = sqrt(corrected) + eps
            if not finite(denom) or any(denom <= 0): return state
            next_p = p - lr*(g/denom)
            new_slot = (R,C,age=u)
        else:
            next_p, new_slot = standard_Adam_proposal(p,g,old,age=u,rate=lr)
        proposal.P[p] = next_p; proposal.slot[p] = new_slot
    proposal.step = s; proposal.rng = work_rng
    if not finite(proposal.P, proposal.slot) or any negative variance slots: return state
    return proposal
```

For a first matrix gradient with squared entries $\left(\begin{smallmatrix}4&0\\0&0\end{smallmatrix}\right)$ the bias-corrected row means are $(2,0)$ and column means $(2,0)$. Their mean is 1 and the reconstruction recovers the single nonzero 4. For a diagonal matrix with squared entries $(4,4)$ and zeros off the diagonal, the row and column means are both $(2,2)$ and all four approximated entries equal 2. The latter case loses diagonal structure; the next update differs from full Adam. With one matrix entry, squared gradient $10^{20}$ and zero decay, multiplying the unnormalized row and column moments first would overflow binary32 at $10^{40}$ even though the reconstructed value $10^{20}$ fits. Normalizing first returns the representable value. The staged updates above describe an atomic result. Storing a second full candidate bank would double parameter storage. One bounded-memory implementation validates each deterministic update in chunks, reaches agreement across shards, then repeats the same candidate computation on the retained gradients to commit. This costs an extra optimizer pass. Recovery from interruption during commit requires a complete earlier checkpoint or journal. The code's dense-zero semantics can still move an idle expert under full Adam because of past momentum. With the factored zero-first-moment branch and a zero gradient, its weights stay fixed while its slots decay. Skipping the expert and its slot ages entirely would lead to another optimizer. To resume an identical next step, save the committed parameters, optimizer slots and ages, schedule step, gate and hierarchy configuration, random stream and data cursor together at an update boundary. Keep the cursor at the same batch on failure. Reuse the same route noise and activation masks if recomputing a backward pass.

## A concrete conversion for a pretrained host

Suppose a Transformer predicts classes from contextual tokens and has a deterministic, position-wise two-layer feed-forward sublayer. Its pre-normalized residual is $h+F(\operatorname{Norm}(h))$ when dropout is disabled. Replace $F$ at **one** layer by a small flat noisy top-2 bank. Create independent copies of every weight, bias, activation choice and precision convention inside $F$. Retain the shared normalization, residual addition, output dropout and head. This preserves the task interface and isolates what routing changes. The host used here has token-wise layer normalization and no running-statistic updates during the forward pass. Sparse Upcycling studied copying dense multilayer perceptrons in language and vision models. It reports that the benefit of restoring optimizer slots and of normalizing combine weights differed between those settings. The following conversion uses a particular normalized, uncapped token router and supplies its own state policy. [Sparse Upcycling, §2 and Appendices B.6–B.8](https://arxiv.org/pdf/2212.05055)

```text
convert_dense_block(dense_state, layer_id, E, chosen_wI, chosen_wL):
    out = deep_copy(dense_state)
    oldF = out.P.blocks[layer_id].F
    require E > 2 and oldF is deterministic and independently maps rows
    require this block object, oldF and every oldF parameter are exclusive to layer_id
    require chosen_wI >= 0 and chosen_wL >= 0
    out.P.converted_layer_id = layer_id
    bank = flat_bank(O=oldF.output_width, wI=chosen_wI, wL=chosen_wL, wT=0)
    bank.primary = {kind:"noisy", k:2, Wg:zeros(oldF.input_width,E),
                     Wn:zeros(oldF.input_width,E), noise_floor:0.01}
    for e in range(E): bank.leaves[e] = independent_copy(oldF)
    out.P.blocks[layer_id].F = bank
    remove oldF parameters and their slots from out optimizer
    register every new expert and router weight with full Adam, zero moments and age=0
    retain every other parameter, slot, age and normalization statistic
    set out.schedule for continued training; store the chosen groups and rates
    return out

classification_forward(P, batch, training, rng):
    # Prefix returns contextual rows immediately before the replaced feed-forward residual.
    # The original suffix pools per example and applies its learned classification head.
    H, valid = P.prefix(batch, training, rng)
    pos = ordered_valid_positions(valid)          # pairs (example, token)
    block = P.blocks[P.converted_layer_id]
    X = stack([block.norm(H[b,t]) for (b,t) in pos])
    Y, aux, _ = mixture(X, block.F, training, rng)
    V = copy(H)
    for r in range(length(pos)):
        (b,t) = pos[r]
        V[b,t] += inverted_dropout(Y[r], P.output_drop, training, rng)
    return P.suffix_and_head(V, valid, training, rng), aux

use_converted(state, batch, labels_or_none):
    require each example has a valid position
    if labels_or_none is none:
        logits, _ = classification_forward(state.P, batch, false, no_random_draws)
        return rowwise_softmax(logits)
    work_rng = clone(state.rng)
    logits, aux = classification_forward(state.P, batch, true, work_rng)
    loss = mean_cross_entropy(logits, labels_or_none) + aux
    if not finite(loss): return state
    grad = backward(loss, state.P.trainable)
    return commit_step(state, grad, loss, work_rng)
```

The forward call looks up the bank by the same layer ID that conversion writes. If a second block shares a weight with the selected sublayer, this conversion stops before changing either block. Retaining the shared training behavior would need an explicit policy for parameter and optimizer-slot ownership. The host prefix and suffix reuse the original masks, pooling, attention and head, including padding handling. Give a frozen parameter group an empty trainable list and leave its slots alone. Setting its learning rate to zero while continuing to alter its moments would not implement this freeze.

**What survives conversion.** For any nonempty selected set, every copy initially computes $F(x)$ and the gate weights sum to 1. The new sublayer therefore returns $F(x)$ in exact arithmetic for each valid token. Copying $F(x)=4$ into three leaves gives $0.3(4)+0.7(4)=4$ for either selected pair. The residual, normalization and head see the original representation. Floating-point summation can cause small differences. No historical sigmoid is added here because the host did not have one. Independent dropout masks *inside* copied experts or batch-dependent normalization can give different values for the same row. With a capacity cap, equality still holds for a row if at least one clone processes it and the surviving weights sum to 1. Dropping one of two copies that both return 4 still returns 4 when the survivor is renormalized to weight 1. An uncovered row or surviving weights that have lost mass generally change the result. Retain stochastic layers outside the sum or limit the equivalence claim to deterministic evaluation. At training time replicated independent internal state can change even with frozen weights.

**Who can change on update one.** If the expert outputs are identical, the task derivative for selected logit $s_i$ is $g_i\langle\partial\ell/\partial y,E_i(x)-y\rangle=0$. Each selected expert still receives $g_i$ times the original task derivative for that row. Distinct noisy assignments, gate weights and row gradients can make the copies diverge on the first update. Shared trainable parameters, including the classification head, can change immediately. The router can receive an auxiliary gradient on the first batch, depending on imbalance and numerical saturation. A new expert with no routes has zero task gradient and zero Adam history and stays unchanged under the stated no-decay policy. Once the expert outputs differ, the task can train the top-2 router. If the new slots had inherited old momentum, an unvisited expert could move despite zero task gradient. The function-preservation result concerns the instant of conversion and does not predict behavior after updates. [Sparse Upcycling, Appendix B.7](https://arxiv.org/pdf/2212.05055)

**How to choose a first run.** Compare the dense continuation to an identical checkpoint just after conversion with dropout disabled. Check matched masks, per-example logits and nonempty routes, then resume the dense and converted models on the same data. Use the host's approved dense continuation rate and schedule as one comparison, and start a separate schedule for the fresh router/experts if the rate has already decayed near zero. Specify peak candidates from a known stable continuation rate, for example half and equal to that rate; include twice the rate only if the loss, router scores and parameter-relative updates remain stable. The effective number of expert updates differs across groups. Give the fresh groups a short ramp measured in updates with adequate active rows, watch the first successful nonzero task gradients in the router, and reserve enough updates after ramp-up for the initially identical experts to specialize. Keep the shared group's previous scheduler position or declare a common restart in both arms. Record the duration and decay end in **tokens and time**, with the same validation and tuning budget. The 1,000-step language-model warmup depended on its approximately 300,000-word batch and 27,000-step run. The translation schedule used 2,000 warmup steps and 8,000 further steps at constant rate. No universal peak rate follows from these values. [Paper, Appendices C and E](https://arxiv.org/pdf/1701.06538)

For a first comparison of balancing weights, use the Table 6 pair 0.1 and 0.1 as a historical reference when both quantities have the same reductions. Reduce or remove one term in a matched arm if the corresponding variability is already low, the auxiliary gradient dominates the task gradient and validation stalls. Increase the load weight or aggregate more rows if a few experts repeatedly determine step time while many experts remain idle. In either case measure the actual counts as well as the estimate. Use held-out negative log likelihood or classification loss alongside the target metric, per-expert true row counts, gate-mass variation, worst-device time, complete update time and rare-group performance. First compare immediate equivalence, then the unchanged training recipe, then equal-budget retuning. If learned top-2 fails to beat dense continuation or balanced random routing at the same *measured* cost and required latency, the added state is difficult to justify. A failed retuning run alone cannot distinguish too few examples, overly strong balancing, communication overhead and redundant experts. Test one of those hypotheses by changing effective exposure, loss weights or device placement while retaining the rest.

## Scaling and boundaries

| Decision | What to estimate or measure |
| --- | --- |
| Will the arithmetic fit? | For one hidden layer of width $H$, each leaf stores about $H(D+O)$ weights and a flat bank about $EH(D+O)$. The forward expert matrix products cost about $NkH(D+O)$ multiply-adds. The flat router costs $NDE$ for clean scores and approximately another $NDE$ for its training noise projection. Count selection, normalization and the $NE$ training load estimates as well. A hierarchy with $a$ groups of $b$ leaves and $k_1$ selected groups scores approximately $N(a+k_1 b)$ router entries and visits $Nk_1 k_2$ leaves. |
| Are experts large enough to keep devices busy? | Under balanced assignment, the expected number of rows per flat expert is $Nk/E$. Packing across replicas increases $N$ while each expert stays on its owner. Small buckets make launch costs and parameter reads expensive. Wider experts raise arithmetic per transferred activation but also increase active compute and state. Compare flat to hierarchical routing with active leaves, width and batch held close. |
| What actually moves? | Forward dispatch and return carry approximately $Nk(D+O)$ scalar activations for the flat layer, before accounting for local traffic, messages, padding or metadata. Backward sends the corresponding activation gradients. Shared parameters still need gradient reduction. Include activations, routing buffers, expert weights, gradient and optimizer memory, checkpoint I/O, full-head validation and recovery time. Sparse dispatch saves expert evaluations; it does not itself shrink the stored bank. |
| Where does inference differ? | Batched scoring can combine many token positions. A single autoregressive stream supplies one next-token row per step, even if its training sequence had thousands of positions. Cache recurrent state in a production implementation and measure tail latency, memory and transfer for actual batch sizes. Turn off routing noise and dropout. In the threshold variant, log the fraction of tokens with no expert and how this differs across domains. |
| Does the task have the missing information? | A multilingual sequence model can route using observed context and learn from the same next-token or translation supervision. A pretrained image Transformer can route contextual patch vectors and reuse its pooling and labels if representation widths match. Related upcycling experiments support that broad transfer, but do not verify this particular gate. A deployment in which two kinds of case have identical available features but require different predictions cannot recover the missing category by adding experts. At serving time no gate can condition on an unobserved future label. |

For a few thousand highly correlated examples, a very large bank divides the scarce supervision and adds parameters that still have to be learned. For a serving system whose experts do not fit in available memory, lowering $k$ reduces arithmetic but leaves storage largely intact. Fix the identified constraint before adding experts. If a static device layout dominates cost, Switch-style capped buckets trade predictable size against overflows and padding. If equal expert work is essential and batch-dependent assignment is acceptable, the original Appendix F and later Expert Choice both rank tokens per expert. Later Expert Choice studies a fixed bucket size in a different architecture. Neither establishes that a particular threshold approximation will transfer. [Switch Transformers, §2.2](https://jmlr.org/papers/volume23/21-0998/21-0998.pdf) · [Zhou et al., §3](https://papers.neurips.cc/paper_files/paper/2022/file/2f00ecd787b432c1d36f3de9800728eb-Paper-Conference.pdf)

## Evidence and review

These documents assess the method description and analytical examples. No model was trained or run for this study. No local accuracy, throughput, quality of expert specialization or improvement from the conversion has been measured.
