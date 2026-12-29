# BigBird: build and adapt sparse attention for long sequences

## Decisions this method supports

BigBird makes long bidirectional context affordable by restricting which query-key pairs are evaluated, then arranging those pairs into blocks that accelerators can process. Use it when useful evidence is distributed beyond the affordable dense context and local neighborhoods plus a small number of long-range routes are plausible. Its projection and feed-forward layers remain dense. A sparse mask applied to an already materialized full score matrix does not deliver its memory benefit.

The main engineering choices are the attention graph, block size, global-token roles, position representation, and the training needed after changing them. Weight shapes can remain compatible while the represented function changes. The most consequential adaptations below therefore specify the changed operations, retained/new parameters, initialization, optimizer state, training priorities and comparisons. They do not guarantee recovered accuracy.

The supplied paper is a 42-page NeurIPS 2020 manuscript with appendices, despite its 2021 filename. Its SHA-256 is `9dc448464532d61f084de6a224b84acf3b421142e05a40ebfb982b4eca5834a2`. The public [arXiv record](https://arxiv.org/abs/2007.14062) identifies version 2 as 8 January 2021; byte identity with the supplied PDF is not established. Paper locations below refer to supplied PDF pages. Public code was inspected at [commit 5e7d375](https://github.com/google-research/bigbird/tree/5e7d375950f9b001e13f1bbafb814c2956ed80af). No model was executed or trained.

## What changed from the predecessors

Dense Transformer attention learns query, key and value projections, scores every available key for each query, normalizes those scores and combines values. BigBird retains those learned operations and residual/feed-forward computation. It changes the set of available keys. Internal Transformer Construction (ITC) makes selected existing tokens global. Extended Transformer Construction (ETC) adds auxiliary tokens that provide extra storage and can encode document structure. These are different constructions, not interchangeable names for one checkpoint.

The closest predecessor explicitly identified by BigBird is [ETC](https://aclanthology.org/2020.emnlp-main.19/), which separates long and global streams, supplies four attention relations, and combines relative relation labels with contrastive predictive coding. Longformer independently combines local and task-selected global attention. BigBird adds a local/random/global graph account, a block implementation, theoretical analysis and a broad evaluation. Random routes distinguish the ordinary ITC pattern, but are absent from several reported ETC configurations. Do not attribute those ETC results to random edges. Paper §1.1, §2, Appendix E.3; ETC §3, Figures 2–3.

| Inspected figure | What the operations mean |
| --- | --- |
| Figure 1, p. 3 | Rows are queries and columns are keys. Orange random entries, the blue local band, and green global rows **and columns** form a union. A global key alone is not a globally aggregating query. |
| Figure 3, p. 30 | Each drawn square becomes a block of token pairs. Block counts and token counts must be distinguished. Local windows include the query's own block. |
| Figures 4–6, pp. 31–32 | Reshape queries; arrange local key blocks by shifts, gather random blocks and include globals. Values must undergo the identical arrangement. Global query rows use all keys. The drawing's circular roll is an indexing device; a nonperiodic sequence must mask wraparound. |
| Figure 2, p. 23 | The theoretical decoder uses extra intermediate steps between simulated Turing-machine transitions. This is not a claim that a normal sparse decoder reproduces a dense decoder at equal depth or latency. |
| Figures 7–9, pp. 40–41 | Deoxyribonucleic acid (DNA) bases become segmented documents and variable-length tokens before corruption. Figure 8 compares masked-token accuracy against steps for different lengths; equal steps need not mean equal tokens or masked targets. Figure 9 connects contextual sequence to labels for a designated genomic region, not to every input token. |

Theorem 1 covers approximation of continuous sequence functions on a compact domain in an integral distance, using a suitable stack and a graph containing the specified star. It does not preserve an existing checkpoint's function after sparsification, guarantee a fixed-depth solution, or prove that three random blocks are optimal. The Turing construction assumes arbitrary precision and a particular causal schedule. Conversely, Appendix C uses the Orthogonal Vectors Conjecture, a growing dimension and constrained per-layer computation to obtain a near-linear layer lower bound for a farthest-vector task. Its exact-selection construction is not ordinary finite-temperature softmax. These results motivate attention-path judgments; they are not convergence guarantees. Paper §3 and Appendices A–C.

## What the results can and cannot explain

The strongest practical account is a combination: sparse computation permits more input evidence; local paths preserve nearby interactions; global paths connect distant regions; initialization and continued training make the changed operator usable. Different experiments do not isolate these factors equally.

- Table 1, p. 4, compares base models at length $512$: masked language modeling accuracy is $64.2$ for BERT, $60.1$ for random-only, $58.3$ for window-only and $62.7$ for their combination. This supports the insufficiency of those particular sparse configurations under that setup, not a universal necessity theorem for every component.
- Tables 8–10, p. 33: base ITC uses block size $64$, two global blocks, three local blocks and three random blocks. ETC uses block size $84$, $256$ auxiliary globals and **zero** random tokens. Their held-out masked-language bits per character are $1.678$ and $1.611$, versus $1.846$ for length-$512$ RoBERTa. All use pretrained initialization; length, graph, storage and training differ. Large ITC, at $1.456$, is worse than the listed Longformer value $1.358$; the table is not a uniform dominance result.
- Tables 2 and 12, pp. 7 and 34: HotpotQA base joint F1 is $67.7$ for ITC and $67.8$ for ETC, versus $64.4$ for Longformer. ETC also uses structural relations and additional training. Its global count varies by task. The leaderboard comparisons in Table 3 mix systems, training and sometimes ensembles.
- Table 4, p. 8: on arXiv summarization, BigBird-Pegasus has Recall-Oriented Understudy for Gisting Evaluation (ROUGE)-2 $19.02$ versus $16.83$ for re-evaluated Pegasus. Encoder context, sparse implementation and adaptation change together. Table 20, p. 38, shows slightly lower BigBird-Pegasus results on the shorter XSum and CNN/DailyMail tasks. Longer-context benefits are conditional.
- Tables 6–7 and Appendix F: promoter F1 $99.9$ concerns synthetic negatives generated by changing sequence fragments, not unrestricted discovery of promoters. Chromatin results use $919$ binary outputs, longer context, positive weighting and two independently trained models. Histone-mark area under the receiver operating characteristic curve rises from $85.6$ to $88.7$; DNase sensitivity falls from $92.3$ to $92.1$. These results do not isolate random attention or transfer to new organisms.

Later evidence narrows the performance interpretation. [Long Range Arena](https://arxiv.org/html/2011.04006v1), Tables 1–2 and §3, evaluates models without pretrained contextual representations. BigBird has the highest reported five-task average, $55.01$, but every tested model fails Path-X. Its speed is near the dense Transformer in that implementation, despite lower memory. The efficiency comparison uses batch $32$ on a $4\times4$ Tensor Processing Unit (TPU) v3 slice; common hyperparameters do not establish each model's best tuned outcome. This supports testing information use and actual runtime separately from asymptotic edge count.

[FlashAttention](https://arxiv.org/html/2205.14135v2), §3, shows that exact dense attention can avoid storing a quadratic score matrix by tiling and recomputation. It also supports block-sparse computation. Consequently, BigBird's reduction in evaluated pairs and an implementation's memory traffic are separate benefits. A present-day comparison should include an appropriate exact dense implementation when it fits; quadratic arithmetic does not by itself imply quadratic stored scores. This later result cannot explain the original paper's historical measurements.

## Build the bidirectional ITC encoder

### Define tokens, padding and the graph

Use a batch of token identifiers $I\in\{0,\ldots,V-1\}^{B\times n}$ with an explicit Boolean validity mask, document identifiers when packing, and a tokenizer-provided mapping to source spans. $V$ is vocabulary size, $B$ batch size, $n$ allocated token length, $d$ residual width, $H$ head count and $d_h=d/H$ an integer. Include the tokenizer's classification and separator symbols when the task requires them. Do not assume a particular numeric padding or mask identifier: the public loader's zero-padding convention is not a portable tokenizer contract.

Choose block size $b$ and pad to $n_p=b\lceil n/b\rceil$, with $m=n_p/b$ blocks. Padding contributes neither keys, outputs, targets nor metrics. Position-table capacity must cover the indices actually embedded, including padded allocation if those rows are looked up. A useful tutorial start matching the usual ITC scale is $b=64$, local block count $w_b=3$, random block count $r_b=3$ and global block set $G_b=\{0,m-1\}$. These are historical starts, not optima. Require at least one valid global token and a valid classification token; padding in the last block does not become a new learned global memory.

For ordinary block $i$, define a clipped nonperiodic local neighborhood and sample random blocks without replacement:

$$
W_i=\{j:0\leq j<m,\ |j-i|\leq (w_b-1)/2\},\quad
C_i=\{0,\ldots,m-1\}\setminus(G_b\cup W_i),\quad
R_i\subseteq C_i,\quad |R_i|=\min(r_b,|C_i|).
$$

Here $w_b$ is odd and includes the self block. A global block attends to all blocks; otherwise $S_i=G_b\cup W_i\cup R_i$. Sort the **unique** block identifiers into a deterministic order. This defines a directed graph; random edges need not be reciprocal. Sample separate tables per layer and head, shared across examples with the same allocated layout, using a stored seed and explicit generator/version. Save the realized tables with the model; freeze them for evaluation and resume. Changing length, block size or layout requires rebuilding them. Resampling each step is a different training method.

This tutorial's uniform eligible-set sampler differs from the pinned release: `generate_rand_attn_list` uses layer seeds, static tables and legacy special plans for lengths $1024$, $2048$, $3072$ and $4096$, with `last_idx=1024`. Those plans constrain random destinations rather than drawing uniformly over the entire long sequence. Preserve the original tables when evaluating an existing release; do not silently call a new uniform sampler exact reproduction. Short layouts with insufficient candidates use the set-size rule above; a fixed-width kernel needs unused-slot masks, not repeated filler keys. Alternatively use dense attention with the same permitted document mask.

When packing unrelated documents, a key must share the query's document identifier on **every** route, including globals. Each document needs a valid global aggregator if that capability is intended. A physical block can contain tokens from different documents: block routing alone does not establish separation; apply the token-level document mask after gathering. A packed layout must retain source/document identifiers and a stable global assignment. Use one document per sequence for the first build when packing would complicate that contract.

### Compute the sparse operator, not a dense simulation

For each layer, project hidden states to $Q,K,V_h\in\mathbb R^{B\times H\times n_p\times d_h}$, with independent learned affine maps for query, key and value; $V_h$ denotes values, not vocabulary size. For each ordinary query block, gather keys and values in the order specified by $S_i$. If $q$ is a valid token and $\mathcal N(q)$ its valid permitted keys, compute one joint normalization:

$$
s_{qk}=\frac{Q_qK_k^{\mathsf T}}{\sqrt{d_h}},\qquad
p_{qk}=\frac{\exp(s_{qk}-a_q)}{\sum_{j\in\mathcal N(q)}\exp(s_{qj}-a_q)},\quad
a_q=\max_{j\in\mathcal N(q)}s_{qj},\qquad
c_q=\sum_{k\in\mathcal N(q)}p_{qk}(V_h)_k.
$$

Mask unavailable keys before the maximum and denominator. A valid query always has its valid self token in the bidirectional construction; reject a configuration that leaves a valid query with no key. Skip padded query rows and return zero instead of evaluating an all-masked softmax. Concatenate heads, apply a learned output projection and then the residual block. All gather operations remain differentiable with respect to gathered values; repeated use of a key by different queries accumulates its gradients. Integer graph selection has no gradient. Do not detach gathered keys/values or update a shared parameter more than once.

```text
make_tables(m, G, odd_window, requested, seeded_rng):
    radius = floor(odd_window/2)
    for each layer l, head h and query block i:
        if i in G: S[l,h,i] = [0,...,m-1]; continue
        local = set(range(max(0,i-radius), min(m,i+radius+1)))
        base = set(G) union local
        candidates = sorted(set(range(m)) minus base)
        shuffle(candidates, seeded_rng)                # without replacement
        S[l,h,i] = sorted(base union set(candidates[:min(requested,len(candidates))]))
    return S                                          # serialize with layout and reuse

for each layer l:
    Q,K,V = split_heads(three_affine_projections(X))
    context = zeros_like(V)
    for batch a, head h, valid query q:
        blocks = S[l,h,floor(q/b)]
        J = [j for k in blocks for j in range(k*b,(k+1)*b)
             if valid[a,j] and document[a,j] == document[a,q]]
        require len(J) > 0
        score[j] = dot(Q[a,h,q],K[a,h,j])/sqrt(head_width) for j in J
        weights = softmax(score, axis=J)
        context[a,h,q] = sum_j(weights[j]*V[a,h,j])
    U = layer_norm(X + dropout(affine(join_heads(context))))
    X = layer_norm(U + dropout(affine(GELU(affine(U)))))
    X[invalid_rows] = 0
```

The release uses its saved plans for random attention. The uniform complement sampler above is a portable alternative. [Author code at 5e7d375, `generate_rand_attn_list` and `bigbird_block_sparse_attention`](https://github.com/google-research/bigbird/blob/5e7d375950f9b001e13f1bbafb814c2956ed80af/bigbird/core/attention.py)

The loops express dependencies, not an efficient kernel. Batch ordinary blocks with equal padded neighbor capacity into matrix multiplications. Their score tensor has shape approximately $[B,H,m,b,(|G_b|+w_b+r_b)b]$, with invalid slots masked. Global query blocks have a separate $[B,H,|G_b|b,n_p]$ score computation. Local shifts may avoid gathers, but keys **and** values, validity and document identifiers must shift identically; mask sequence endpoints rather than joining unrelated ends. Never concatenate duplicate global/local/random keys. If one key appears twice, its exponential contribution is counted twice and the operator changes.

For a worked boundary, take $m=6$, $b=2$, $G_b=\{0,5\}$, $w_b=3$ and $r_b=1$. Block $i=2$ has $W_i=\{1,2,3\}$, leaving only block $4$ eligible; its union contains all six blocks. At this short size, this query is dense. Block $1$ has two eligible choices, $3$ and $4$. A score row with equal logits and values $(0,1)$ returns $1/2$; duplicating the second key returns $2/3$. Padding an invalid third key must leave $1/2$. These deductions test union/mask semantics, not runtime speed.

### Retain the host network's order and initialization

For the BERT/RoBERTa-style tutorial, embed token, absolute position and segment type, apply embedding dropout and layer normalization, then use post-normalized blocks:

$$
u=\operatorname{LN}_1(x+\operatorname{Drop}(\operatorname{SparseAttention}(x))),\qquad
x'=\operatorname{LN}_2(u+\operatorname{Drop}(\operatorname{GELU}(uW_1+b_1)W_2+b_2)).
$$

The output projection is included inside `SparseAttention`. $W_1\in\mathbb R^{d\times f}$ and $W_2\in\mathbb R^{f\times d}$; $f=4d$ is the usual starting expansion. Layer normalization uses each token's residual coordinates, learned scale/shift, population variance and an explicit epsilon. Use float32 statistics and $10^{-12}$ to match the inspected float32 release; a lower-precision implementation must select and record its numerical convention. The pinned implementation uses $10^{-3}$ for float16. Its Gaussian Error Linear Unit (GELU) uses the tanh approximation $\tfrac12x[1+\tanh(\sqrt{2/\pi}(x+0.044715x^3))]$.

Initialize new kernels and embedding rows from a normal distribution with requested standard deviation $0.02$, rejecting draws outside two standard deviations; biases and normalization shifts are zero, normalization scales one. This is the release's starting convention, not a sparsity-specific optimum. Copy all compatible pretrained weights exactly, including normalization, vocabulary ordering and embedding scale. Random sparse edges add no trainable parameters and do not require reinitializing query/key/value kernels.

Dropout independently keeps an activation with probability $1-p$ and divides retained values by $1-p$ during training; disable it at inference. Distinguish embedding/residual dropout from dropout on attention probabilities. Tables 8, 14 and 17 list attention dropout $0.1$, but the pinned sparse and simulated-sparse branches do not apply probability dropout; the full branch does. This tutorial uses residual/embedding dropout $0.1$ and probability dropout zero in **both** dense and sparse operator comparisons. Matching the paper's listed probability dropout requires implementing it after the joint softmax without renormalization and comparing matched variants. The mismatch prevents inferring a private run's behavior from its table alone.

## Train, evaluate and preserve state

### Masked language modeling and document heads

Masked language modeling (MLM) predicts selected original token identifiers from corrupted input. Preserve the uncorrupted identifiers before replacement. For the tutorial, if $N>0$ valid nonspecial tokens exist, select $\min(N,\max(1,\lfloor0.15N+0.5\rfloor))$ without replacement using a stored random stream; select none when $N=0$. Use the same nearest-integer, at-least-one convention for other selected fractions of nonempty eligible sets. Independently for each selected token, choose replacement by the mask symbol with probability $0.8$, a uniformly sampled nonspecial vocabulary item with probability $0.1$, or no replacement with probability $0.1$. All selected positions are targets, including unchanged ones. Whole-word masking instead samples word groups and retains every selected subtoken; it changes target counts and requires tokenizer word-boundary metadata. The public on-the-fly text loader uses such grouping. Do not impose text word boundaries on DNA tokens.

At selected positions apply a learned $d\rightarrow d$ affine map, GELU and layer normalization, then multiply by the transpose of the **same** token embedding table and add a vocabulary bias. Stable log-softmax cross-entropy is summed over selected positions and divided by their count across the effective batch. A sequence with no eligible target adds zero numerator and zero count, not an artificial padding target. Embedding parameters receive gradients from both lookup and tied output projection. Predicting only selected positions avoids allocating vocabulary logits for every input token.

For single-label document classification, take the valid classification-token state, apply a new affine map to the class logits and use cross-entropy averaged over labeled documents. This is the paper's stated simple head. The public classification path can include a tanh pooler; preserve that path when using its checkpoint. A new task head uses the kernel/bias initialization above. A zero head is a distinct initialization that initially blocks the encoder's task gradient; do not treat it as equivalent evidence about encoder quality.

For $K$ binary labels, use a vector of logits $z$ and observed-label mask $o$. The unweighted element loss is $\max(z,0)-zy+\log(1+e^{-|z|})$. Sum over observed example-label pairs and divide by their observed count. Unknown labels are not negatives. Positive weighting changes it to $a y\operatorname{softplus}(-z)+(1-y)\operatorname{softplus}(z)$; define $a$ from the task, and retain the denominator. The genomic reproduction example uses $a=8$ as reported. Do not silently alternate between averaging labels and summing labels per example: that changes gradient scale.

```text
word_and_document_heads(batch, training):
    lm_sum = doc_sum = 0; lm_count = doc_count = 0
    for example in batch:
        original = copy(example.ids); ids = copy(original)
        I = valid nonspecial positions
        count = 0 if empty(I) else min(len(I),max(1,floor(0.15*len(I)+0.5)))
        J = sample_without_replacement(I,count) if training_MLM else []
        for j in J:
            r = uniform(0,1)
            if r < 0.8: ids[j] = MASK
            else if r < 0.9: ids[j] = uniform_draw(nonspecial_vocabulary)
        H = sparse_encoder(ids, example.valid, example.document, saved_tables)
        for j in J:
            z = LN(GELU(H[j] @ W_m + b_m)) @ transpose(token_embedding) + vocab_bias
            lm_sum += logsumexp(z)-z[original[j]]; lm_count += 1
        if using_document_head:
            z = H[valid_classification_row] @ W_doc + b_doc
            if exclusive:
                probs = softmax(z); output = saved_classes[first_argmax(probs)]
                if observed_label: doc_sum += logsumexp(z)-z[y]; doc_count += 1
            else:
                probs = sigmoid(z); output = [c for c if probs[c]>=saved_threshold[c]]
                for c where observed[c]:
                    doc_sum += positive_weight*y[c]*softplus(-z[c])+(1-y[c])*softplus(z[c])
                    doc_count += 1
            save (example.id,probs,output)
    global_sum the two sums and their two counts separately
    return predictions and each positive-count loss divided by its own count
```

An unchanged selected token still contributes its original vocabulary ID to the numerator and one target to the count. The public whole-word grouping and optional classification pooler are separate configurations. [BigBird author implementation at 5e7d375](https://github.com/google-research/bigbird/tree/5e7d375950f9b001e13f1bbafb814c2956ed80af/bigbird)

### A complete tutorial update, separate from historical recipes

Use dense-state adaptive moment estimation (Adam) with optional decoupled weight decay for the tutorial. At update $t$, aggregate **loss numerators and counts**, including across gradient-accumulation microbatches and devices, then differentiate the resulting average. For multiple objectives use a separate denominator for each and declared weights; an individually zero-count objective contributes zero while other valid objectives continue. The coupled CPC denominator below requires its own effective-batch assembly, not independent microbatch means. Average accumulated gradients only through this chosen objective; do not average unequal-size microbatch means. Accumulation approximates the effective-batch objective, but dropout/corruption still depend on its realized random samples.

For each active trainable parameter, with gradient $g_t$, first clip the combined gradient vector to norm $c$ if clipping is enabled, then compute

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,\quad
\widehat m_t=\frac{m_t}{1-\beta_1^t},\quad
\widehat v_t=\frac{v_t}{1-\beta_2^t},\quad
\theta_{t+1}=\theta_t-\eta_g(t)\left[\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}+\lambda_\theta\theta_t\right].
$$

Clip after effective-batch aggregation. Initialize moments and counter to zero at a new adaptation phase. Start $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-6}$ from the release configuration; use no decay when matching its ordinary Adam, or explicitly choose decoupled decay as a separate recipe. Biases and normalization scale/shift can be excluded from decay by a recorded parameter list. The release's `AdamWeightDecay` implementation omits this tutorial's bias correction, and its ordinary Adam and Adafactor routes differ. A shared tensor has one parameter identity and one pair of moments, even when used in encoder and decoder.

For a finite tutorial budget of $T>W\geq1$ accepted updates, an explicit continuous warmup/decay choice is

$$
\eta_g(t)=m_g\eta_{\mathrm{peak}}s(t),\qquad
s(t)=\begin{cases}t/W,&1\leq t\leq W,\\(T-t)/(T-W),&W<t\leq T.\end{cases}
$$

The last rate is zero; count that convention when comparing budgets. If no warmup is selected, use $s(t)=(T-t)/(T-1)$ for $T>1$; a one-update diagnostic uses its declared constant rate. $m_g$ is a parameter-group multiplier. Historical pretraining tables use peak $10^{-4}$ with $10{,}000$ warmup steps, while document classification uses dataset-specific rates and $10\%$ warmup. These are conditional references, not a requirement to spend $10{,}000$ steps on a shorter run. The pinned zero-based linear schedule decays over total steps and switches away from warmup, so its join differs from the continuous tutorial formula. Summarization uses an inverse-square-root schedule in the release; its `init_lr` is also scaled by hidden width and warmup and is not automatically the peak rate.

```text
save tokenizer/configuration, graph tables, trainable parameter identities,
     parameters, moments, accepted-update count and all random/data-stream states
while accepted updates < T and attempted batches < the declared limit:
    obtain microbatches; form corruptions and task targets
    sum each objective's loss numerator and valid count across the effective batch
    if every objective has zero valid count: skip the whole optimizer transition
    differentiate the declared weighted mean objective
    if loss or gradients are nonfinite: stop this candidate and retain the last finite checkpoint
    aggregate, clip if selected, and update each active parameter once
    increment accepted-update count; advance schedule; save at declared intervals
    evaluate at fixed intervals with dropout off and fixed graph/masking evaluation sets
select a checkpoint by the declared validation metric, not the held-out test result
```

A skipped update does not apply momentum, decay or a schedule increment. Frozen parameters are excluded from all optimizer operations, not merely assigned zero gradients. Preserve gradients through frozen layers when earlier trainable parameters need them. A finite attempt limit prevents an empty-supervision stream from looping forever. Evaluation MLM loss/accuracy uses fixed selected positions; its bits-per-character denominator must state whether it counts original characters represented by selected targets or all input characters. The paper does not define every normalization detail, so this tutorial uses selected-target characters and does not claim exact Table 10 reproduction.

## Add auxiliary globals and structured supervision

BigBird-ETC is needed when global slots should represent questions, sentences, paragraphs or candidates rather than arbitrary existing tokens. Retain a long stream $X\in\mathbb R^{n\times d}$ and an auxiliary stream $Z\in\mathbb R^{g\times d}$. For a complete tutorial construction, create one classification global plus one global per retained segment, record each segment's long-token membership, and cap or group segments under a declared budget. Initialize each new global from a learned type embedding; a question-associated global may instead reuse its corresponding question-token embedding. No answer label may determine an input relation at prediction time.

The inspected ETC predecessor supplies shared or separate projections, relation vectors, joint normalization across long/global keys, and a masked-segment dual-encoder objective. These details explain why an ETC result is not a random-edge ablation. See [ETC §3 and Appendices B–C](https://aclanthology.org/2020.emnlp-main.19.pdf). The following explicit shared-projection variant completes an implementable teaching path; it is not asserted to recover every private BigBird-ETC question-answering run.

For a long query, concatenate its permitted local/random long keys and permitted global keys before one softmax. A global query concatenates all permitted long/global keys. All outputs at a layer read the **previous** layer's states, not partially updated global states. Let a relation identifier $\rho(q,k)$ select a learned vector $a_{\rho}\in\mathbb R^{d_h}$, separately per head and layer. Replace the score by

$$s_{qk}=\frac{Q_q(K_k+a_{\rho(q,k)})^{\mathsf T}}{\sqrt{d_h}}.$$

Define a finite relation vocabulary: clipped signed distance for two long tokens, same-segment versus other-segment for long/global pairs, and clipped segment-order distance for two segment globals. Give classification and question relations separate identifiers. Specify distance clipping $c_{\mathrm{rel}}$ before building the table; a start is the maximum local token span when no broader ordering information is needed. Missing membership is an explicit other-segment relation, not a guessed association. Apply document/padding masks before normalization. Use a neutral relation vector initialized to zero for relations absent in an old model; new nonneutral relation vectors may also start at zero so that their addition initially leaves existing scores unchanged. Distinct relation identifiers can then receive different gradients.

A soft membership relation leaves all global-to-long edges available. A hard membership variant restricts a segment global's long keys to its own segment, while long queries may read globals of all segments. With simultaneous updates, remote information through two segment globals can require more layers. This hard mask removes edges and therefore does not automatically satisfy the theorem's fully connected star assumption. Exclude empty segment slots and their relation edges; a padded global cannot aggregate or receive supervision.

To train segment summaries, use an explicit contrastive predictive coding (CPC) tutorial: select complete sentences/segments, replace all their long-stream tokens by masks in the context view, and preserve their auxiliary globals. Encode each selected uncorrupted segment in a second isolated view with the **same encoder parameters**, one segment global and no other document content. Let $u_i$ be the masked-context summary and $v_i$ the isolated summary. With at least two distinct selected segments across the effective batch, use

$$
\mathcal L_{\mathrm{CPC}}=-\frac1M\sum_{i=1}^{M}\log\frac{\exp(u_i v_i^{\mathsf T}/\sqrt d)}{\sum_{j=1}^{M}\exp(u_i v_j^{\mathsf T}/\sqrt d)}.
$$

The scaled dot product and full within-batch denominator are declared tutorial choices; do not silently substitute an undocumented private score. Gradients flow through both views and their shared parameters once. Collect the selected summaries from every microbatch before forming this one denominator, retaining both views' computation graphs until the combined backward pass. With multiple devices, collect the states differentiably and return each summary gradient to its producing encoder before summing shared-parameter gradients. This can erase much of ordinary accumulation's activation-memory saving; checkpointed recomputation must replay the same corruption, dropout and graph state. Detaching earlier summaries is not this objective. Microbatch-local negatives are a possible explicitly different objective. In particular, two microbatches with one distinct segment each produce a valid two-segment loss together, even though neither supplies a negative alone. Exclude duplicate segments from the negative pool or mark them as positives under a separately specified objective; do not label the same source segment negative. If fewer than two distinct segments exist, skip this objective while retaining valid MLM supervision. No extra trainable projection is required. Generate the two views before either encoder pass so that unmasked target content cannot enter context globals. A joint start following the predecessor is $0.8\mathcal L_{\mathrm{MLM}}+0.2\mathcal L_{\mathrm{CPC}}$, masking $10\%$ of sentences and then $15\%$ of remaining eligible tokens for MLM. BigBird names a CPC variant but does not provide all its task-specific score/weight settings; this complete tutorial is a reproducible alternative, not proof of their identity.

```text
encode_segments(long_tokens, segment_id, doc, hard_membership):
    outputs = empty_map
    for document in ordered_documents(doc):
        G = [classification_global] ++ [segment_global[s] for each nonempty segment s]
        X = embed(long_tokens of this document); Z = stack(type_embedding[g.type] for g in G)
        for each layer:
            old = concatenate_rows(X,Z)
            Q,K,V = per_head_affine_projections(old)
            context = zeros_like(V)
            for head h and each valid query q in this document:
                if q is long:
                    keys = permitted_long_keys_of_q_from_saved_table union G
                else:
                    keys = all_valid_long_rows_in_document union G
                    if hard_membership and q is a segment_global:
                        remove long rows j where segment_id[j] != q.segment from keys
                for key j in keys:
                    if both long: rel = (long_distance, clip(pos(q)-pos(j),-c,c))
                    else if either is classification_global: rel = (classification, type(q), type(j))
                    else if both globals: rel = (segment_distance, clip(order(q)-order(j),-c,c))
                    else: rel = (membership, type(q), type(j), segment(q)==segment(j))
                    score[j] = dot(Q[h,q], K[h,j]+relation_vector[h,rel]) / sqrt(head_width)
                a = softmax(score, axis=keys)
                context[h,q] = sum_j(a[j]*V[h,j])
            U = layer_norm(old + dropout(affine(join_heads(context))))
            X,Z = split_at_long_count(layer_norm(U + dropout(affine(GELU(affine(U))))))
        for g in G: outputs[document,g] = Z[row_of_g]
    return outputs

segment_loss(batch):
    ids = ordered_distinct(selected_complete_segment_ids_across_effective_batch)
    if len(ids) < 2: return no_segment_objective
    masked = copy(batch)
    for s in ids: replace each long token of s in masked with MASK
    U = encode_segments(masked.tokens, masked.segments, masked.docs, hard_membership)
    for i,s in enumerate(ids):
        u[i] = U[document(s), segment_global[s]]
        v[i] = encode_segments(original_tokens_of_s, only_segment_s, only_its_document,
                               hard_membership)[document(s),segment_global[s]]
    A = u @ transpose(v) / sqrt(d)                   # both operands retain gradients
    return mean_i(logsumexp(A[i,:]) - A[i,i])
```

Here `c` denotes the declared relation-distance clip, and the isolated view keeps its own classification and segment globals. Each saved routing table matches the layout of its view. For two distinct segments in separate microbatches and four equal scores, each row has its own positive and one negative. Both contribute $\log 2$ when collected before the loss. The shared encoder and score above implement the stated tutorial variant. The predecessor gives its structural and masked-segment objectives in §§3 and B–C. [ETC](https://aclanthology.org/2020.emnlp-main.19.pdf)

### Attach question-answering outputs

Maintain an offset map from every retained token to its document, source characters and word boundaries. Tokenize questions and evidence separately, then compose them with separators. Truncation/windowing must update answer spans, segment membership, relation labels and valid answer positions together. Exclude question, special and padding positions from answer spans. For an example with one or more valid answer spans $A$, compute start/end logits from token states and a joint score $s_{ij}=a_i+b_j$ over permitted pairs in one source document, with $i\leq j$ and the task's maximum **source-word** span. The tutorial loss is $-\log\sum_{(i,j)\in A}\exp s_{ij}+\log\sum_{(i,j)\in\mathcal P}\exp s_{ij}$. Define $\mathcal P$ as all valid pairs; a bounded span keeps enumeration finite. Empty $A$ needs a labeled no-answer outcome or exclusion from that span objective, not a fabricated span at padding.

This joint-pair objective is a complete generic adaptation. The paper's systems are more specific:

| Task | Paper-specific additions that must survive a port |
| --- | --- |
| HotpotQA | Auxiliary question/paragraph/sentence globals; yes/no/span classification from the classification global; supporting-evidence prediction; spans at most $30$ words. The text names paragraph globals for supporting facts although the benchmark scores sentence evidence: exact sentence-output mapping requires the original task contract and must not be inferred from shape. |
| Natural Questions | Length-$4096$ windows with stride $2048$, four long/short start/end predictors, end conditioned on chosen start, answer types and short spans at most $38$ words. Combine overlapping windows using source offsets and an explicit null/answer selection rule. |
| TriviaQA | Noisy answer occurrences, article-specific span scores, at most $16$ words, and normalization across the question's articles. An article without a matched alias is not automatically a verified negative. |
| WikiHop | One score per candidate, with candidate/mention relations available from the input. Normalize candidate logits over the supplied list and pick the largest; do not use the gold candidate to construct attention. |

For an implementable bounded port, use the joint-pair span rule above and binary sentence-support heads on globals associated with explicit sentence identifiers. Add one **question-level** type head with classes `null` and `span`, plus `yes`/`no` only when those labels exist. Encode the question's nonempty windows, average their classification states, and apply a new affine map followed by softmax. Train that head against the question's known type; gradients pass through all contributing windows. Train span losses only on windows with verified positive spans, and sentence losses only on observed evidence labels. An unverified missing match does not become a null label. Average each loss over its own labeled units and select declared coefficients on development data. When a question's answer lies outside all retained windows, mark supervision coverage incomplete and expand coverage or exclude that span objective; do not relabel the question as unanswerable.

```text
qa(question, windows, mode):
    if empty(windows):
        if mode==training: return loss_sums=(0,0,0), counts=(0,0,0), status=incomplete_coverage
        return no_valid_window, empty_evidence, status=incomplete_coverage
    spans = {}; type_states = []; positive_window_losses = []; evidence = {}
    if mode==training: coverage_status = incomplete if a required gold span has no retained occurrence else complete
    support_sum = 0; support_count = 0
    for w in windows:
        H,G = final long and global states of this window
        type_states.append(G[class_row])
        for s in retained sentences:
            l = dot(G[s],w_support)+b_support
            evidence[source_sentence_id(s)].append(sigmoid(l))
            if mode==training and observed[s]:
                support_sum += softplus(l)-support_label[s]*l; support_count += 1
        pairs = [(i,j) where i<=j, interval i..j is valid evidence from one document,
                 and 1<=number_of_source_words(i,j)<=span_limit]
        if empty(pairs): continue
        score[i,j] = dot(H[i],w_start)+b_start + dot(H[j],w_end)+b_end for (i,j) in pairs
        Z = logsumexp(score over pairs)
        if mode==training:
            A = pairs whose document and original character offsets match any verified answer alias
            if A is nonempty: positive_window_losses.append(Z-logsumexp(score over A))
        for i,j in pairs:
            key = (document_id,source_start(i),source_end(j))
            spans[key].append(exp(score[i,j]-Z))
    type_logits = mean(type_states) @ Wtype+btype
    if mode==training:
        type_n = int(question.type_is_observed)
        type_sum = logsumexp(type_logits)-type_logits[type_label] if type_n else 0
        return loss_sums=(type_sum,sum(positive_window_losses),support_sum),
               counts=(type_n,len(positive_window_losses),support_count), coverage_status
    evidence_scores = {s:mean(scores) for s,scores in evidence}   # overlapping occurrences
    chosen = first_argmax(type_logits in saved order null,yes,no,span restricted to this task)
    if chosen != span: return chosen,evidence_scores
    if spans is empty: return no_valid_span,evidence_scores
    answer = first key sorted by (-mean(spans[key]),document_id,start,end)
    return answer,evidence_scores

qa_batch_loss(questions):
    sums,counts = componentwise sums of qa(q,q.windows,training) loss_sums and counts
    sums,counts = globally_sum_with_gradient_paths(sums), globally_sum(counts)
    if no objective with positive count and nonzero configured weight: return skipped_update
    return sum(weight[j]*sums[j]/counts[j] for j with counts[j]>0 and weight[j]!=0)
```

For two windows assigning the same source span probabilities 0.2 and 0.8, its ranking score is 0.5. A window containing no verified gold alias contributes no span loss. The generic port combines coverage with a separate question-level type decision. The task-specific output artifacts remain unresolved where noted.

At prediction time, select the largest **question-level type probability** first, with a declared tie order `null`, `yes`, `no`, `span` among available types. Return the selected non-span type directly. Only when `span` wins, map valid pairs to source coordinates, average the conditional span probabilities over windows containing each pair, and return the highest-scoring pair; break ties by document identifier, start offset, then end offset. The averaged span values are ranking scores, not calibrated question-level probabilities. Do not compare them with type logits or type probabilities. If `span` wins but there is no legal pair, return an explicit `no-valid-span` abstention, record a coverage failure, and use the evaluation contract's stated abstention representation rather than silently claiming a learned null prediction. This is a complete tutorial policy, not recovered leaderboard code.

For a boundary example, two windows give the same source span probabilities $0.6$ and $0.2$, so its ranking score is $0.4$; another span seen in one window scores $0.5$. If the pooled question-level type probabilities are $(0.7,0.3)$ for `(null, span)`, return null regardless of those conditional span scores. If they are $(0.2,0.8)$, return the second span. Adding any common constant to the type logits changes neither answer. The same pooling and window rules must be used in training and evaluation; varying window coverage can change the learned question representation and must be assessed. Evaluate with the dataset's official answer/evidence definitions. Exact published question-answering reproduction remains partial where task-specific contracts are unpublished; the sparse operator and generic port remain defined.

## Use a sparse encoder with a dense decoder

The practical summarization model sparsifies the **encoder**. The decoder retains causal self-attention and dense cross-attention to the encoder. For output length $t_y$, those terms cost $O(t_y^2d)$ and $O(t_y n_p d)$ per layer. They do not become linear in both lengths merely because the encoder is sparse. This choice is useful when the output is much shorter than the input. Paper §4.1 and Appendix E.5.

Form targets as actual output tokens followed by an end symbol, padded only afterward. Decoder inputs are the start symbol followed by previous target tokens. A causal self-attention query at position $j$ may read positions at most $j$; cross-attention may read all valid encoder tokens because the source is observed. Apply the inherited projection, joint softmax and residual rules to each attention sublayer. A post-normalized decoder performs self-attention/residual/normalization, cross-attention/residual/normalization, then feed-forward/residual/normalization. A pre-normalized decoder normalizes before each sublayer and adds a final stack normalization. Preserve the chosen checkpoint's ordering, activation, embedding scale and biases.

A complete RoBERTa-based tutorial copies the encoder's layer parameters into the corresponding decoder self-attention and feed-forward layers, tying those tensors when the coupled variant is intended; corresponding existing normalization parameters can be shared as declared by the release's variable reuse. Cross-attention projections and its new normalization are new parameters, initialized as above. Token embeddings and output projection are tied. The gradient from each use contributes to one shared update. Do not create independent copies while claiming tied training. The inspected Pegasus script instead uses separate encoder/decoder weights, pre-normalization, ReLU, no dense biases and scaled token embeddings. This conflicts with a literal reading of Table 17's common GELU row and Appendix E.5's broad sharing sentence; use a declared family rather than mixing them.

Use teacher-forced cross-entropy summed over nonpadding targets, including the end symbol, divided by their count across the effective batch. The main update procedure is sufficient for an Adam tutorial; the paper's Pegasus/Adafactor run is a different recipe, not reproduced by substituting its learning-rate number into Adam. Choose the adaptation rate and warmup under the procedure below. New cross-attention deserves a separate parameter group if its scale or learning differs; no universal multiplier follows from being new.

For decoding, start with one empty hypothesis and accumulated log probability zero. Maintain separate active and finished pools, each with the declared beam capacity. At each step expand all active hypotheses by vocabulary log probabilities. Keep the highest accumulated log-probability non-end extensions in the next active pool; merge end-symbol extensions with the saved finished pool and retain its best entries by the final normalized score below. Finished entries do not consume active slots and are never extended. Break score ties lexicographically by token identifiers. This declared tutorial rule need not reproduce the released beam search. A complete simple implementation recomputes the decoder prefix each step, with dropout off; stop when the active pool is empty or the declared output cap is reached. At the cap, rank the union of saved completions and the remaining active hypotheses by the same final score. Rank final hypotheses by $\log P(y)/((5+|y|)/6)^\alpha$, counting the end symbol in $|y|$ and recording that convention. A starting beam of $5$ and $\alpha=0.8$ follow the long-document table, but select them jointly with latency and validation quality. A capped unfinished hypothesis is marked truncated, not a naturally completed output. Cached decoding may reuse each layer's prior self-attention keys/values and encoder cross-attention keys/values; reorder all cache rows with beam ancestry and use the current absolute position index. Caching changes work, not permitted information.

## Transfer the method to DNA or other ordered measurements

The genomic pipeline teaches architecture reuse, not reuse of an English token embedding table. Start with a fixed genome assembly, chromosome/strand coordinates and a train/validation/test region policy. Store the sequence extraction and token-to-base offsets. The supplied text names GRCh37 but one Appendix F link points to a different accession suffix; use the named assembly and verify its identifiers rather than trusting that link. Reject or explicitly handle an interval that cannot be mapped uniquely between assemblies.

Following Appendix F.1, a document generator chooses a chromosome start offset uniformly from $0$ through $5000$, then repeatedly draws $50$–$100$ sentences of $500$–$1000$ consecutive bases, moving forward by the extracted length; repeat the segmentation ten times. At chromosome ends, this tutorial retains only complete nonempty sentences and never wraps into another chromosome. Fit a byte-pair encoding (BPE) tokenizer on permitted training sequence using the alphabet A/C/G/T/N; save the learned merge ranks, special symbols and normalization rules. BPE starts from characters, repeatedly merges the most frequent adjacent symbol pair under a deterministic tie rule, and applies those saved merge ranks at inference. Use a declared treatment of whitespace/sentence separators, not an English vocabulary. The historical vocabulary has $32{,}000$ items and an average $8.78$ bases per token; this average does not bound every fragment's token length.

Train fresh genomic embeddings/encoder or explicitly declare a tested transfer mapping; no inspected evidence makes direct English weights the genomic baseline. The paper combines MLM with next-sentence prediction (NSP): construct `[CLS] A [SEP] B [SEP]`, draw a true next segment half the time and an unrelated segment otherwise, and classify the pair from the classification state. Use training-only segments, exclude the true continuation from negatives, and retain segment labels. A tutorial combines count-normalized MLM and example-averaged binary NSP with equal weights. The original Figure 7 caption says $10\%$ masking, while Appendix F.1 says $15\%$ with the usual replacement mixture; this tutorial chooses the explicit F.1 text, and the historical run's exact setting remains unresolved.

For promoter prediction, extract the stated $8000$-base region around a transcription start site with $5000$ upstream and $3000$ downstream, respecting strand and coordinate convention. Split by original region **before** generating synthetic negatives. Divide each region into $20$ equal pieces and replace $12$ randomly chosen pieces, retaining the others; the replacement-base distribution is not fully specified in the paper, so a tutorial must declare one, such as training-base frequencies with independent draws. Add special tokens and use a binary classification head. This tests discrimination against that synthetic-negative process. It is not a realistic background-genome false-positive estimate. Table 21 reports only $711$ fine-tuning steps, inconsistent with applying its surrounding blanket $10{,}000$-step warmup literally; select a finite schedule that fits the actual budget rather than claiming that conflict is resolved.

For chromatin prediction, Appendix F.3 defines an $8000$-base context centered on a labeled $200$-base bin and $919$ labels. Figure 9's drawn $5000/3000$ contexts and caption about before/after sequence do not consistently specify the same geometry. This tutorial follows F.3: for zero-based half-open label interval $[s,s+200)$, extract $[s+100-4000,s+100+4000)$, preserving the central-bin identity. Reject chromosome-boundary examples or record an explicit padding/validity convention. Use the classification-state affine head and positive-weighted binary loss with $a=8$ described above. Do not assign the $919$ labels to every token in the context.

The paper holds out chromosomes $8$ and $9$ and describes a chromosome-$7$ validation interval. New splits should separate all overlapping extracted contexts, and tokenizer fitting and any pretraining exposure must be recorded separately from supervised holdout. Unsupervised exposure to a held-out chromosome changes the evaluation claim even without labels. The reported two-model ensemble is not automatically reverse-complement averaging. A tutorial reverse-complement augmentation must reverse order, complement A/T and C/G, preserve N, transform coordinates and confirm label invariance; strand-specific targets may need channel changes. If tokenization exceeds the model capacity, select a central-bin-preserving base window or expand capacity; blind token truncation can discard required context or shift the labeled region.

The same reasoning applies to sensor sequences: tokens must carry time/variable meaning, local windows must correspond to actual neighboring observations, and global summaries must only use available measurements. A bidirectional encoder is valid for retrospective classification. It is invalid for forecasting if a global token or cross-window path reads future observations. Making only the final head causal does not remove leakage through earlier hidden states. A generic causal sparse adaptation intersects **every** layer's query-key permission with $k\leq q$, builds random routes only among eligible past keys, and excludes a future-position global from earlier queries. Cache only past states and freeze its position/graph convention. This is implementable but does not inherit the bidirectional star theorem or the paper's summarization results.

## Select structural changes and their training adjustments

The selected changes address the paper's main adoption decisions: preserve usable pretrained behavior while extending context, alter the attention budget, or improve long-range information routes. Depth and width are included where they change those routes or dominate cost. Arbitrary activation swaps and a complete catalog of efficient-attention methods are excluded because the supplied use does not justify them. No selected modification is left direction-only merely because its outcome is unmeasured. Exact unpublished task recipes remain distinct source-reproduction gaps.

### Separate conversion, old-recipe recovery and retuned performance

First compare the old and converted model **before training**, with identical valid input tokens, positions, head, dropout disabled and a common allowed graph where equality is claimed. Check hidden states as well as logits: an equal zero-initialized head can hide damaged representations. A sparse graph ordinarily changes the function even when every weight is copied. Equal short-input outputs do not establish correct new positions or long-range paths.

Next compare the converted model trained with the old recipe against the original trained under that same recipe, recording effective examples, valid tokens, supervised targets and resource usage. Finally allow targeted retuning under a declared budget and compare with a similarly retuned baseline. Equal optimizer steps, equal tokens and equal wall time are different controls; use the one matching the adoption question and report the others. Failure after a limited search justifies rejecting a candidate under that budget, not proving a capacity limit.

### Extend context while retaining a checkpoint

1. Keep the tokenizer, vocabulary ordering, token embedding scale, normalization family and existing learned projections. Increase allocated length and graph capacity together. Preserve old real-position indices; account for special/padding offsets in the donor table rather than copying its first nominal $512$ rows blindly.
2. If the model uses learned absolute positions, extract the donor's real-position rows $P_0,\ldots,P_{L_0-1}$. Copy them unchanged and initialize a longer table by $P'_j=P_{j\bmod L_0}$, retaining reserved rows separately. New rows are independent parameters after copying, not aliases tied forever. This gives old positions their old embeddings but repeats position identities beyond the old range; attention changes still prevent general function preservation.
3. Rebuild the sparse tables for the new allocation, document masks and output/source offsets. Decide whether global blocks remain first/last or represent selected evidence. A changed last global block is an operator change even if the first part of the input is unchanged. Copy existing optimizer state only for a truly identical resume; for conversion start fresh moments and counter for every active tensor, including copied rows.
4. Continue MLM or the task's existing training objective on examples that actually use the new positions. Use an initial group multiplier $m_g=1$ for old/new positions as a comparison baseline, then consider separate rates if new positions learn too slowly or pretrained blocks destabilize. A position-only warmup can freeze old weights, but it cannot teach those weights a changed attention graph; unfreeze with a declared phase transition and fresh moments before claiming full adaptation.
5. Control effective valid-token/target counts, not padded allocation alone. Prefer reducing microbatch size and accumulating the corresponding loss sums/counts when memory rises. Recompute total updates from the chosen token or epoch budget, then define warmup and decay over that budget. Check validation by position and evidence distance, along with short-context retention.

Longformer's inspected §5/Table 5 provides a relevant precedent: copied positions and continued pretraining substantially outperform random new positions in that configuration, and training only new positions is weaker than full adaptation. That supports this initialization hypothesis, not an optimal BigBird schedule or unlimited extrapolation. A new relative-position system is a larger model change: it replaces absolute information and introduces relation parameters; it is not a table-extension trick. [Longformer v2](https://arxiv.org/html/2004.05150v2).

### Change local, random or global connectivity

To reduce random routes, lower $r_b$, rebuild unique neighbor tables and keep learned weights. To test their contribution, use the same seed policy and retained data; for nested comparisons sample one eligible permutation per query and take prefixes so that removing routes does not also replace retained routes. To increase locality, choose a larger odd $w_b$ and recompute the random eligible set. Distinguish wider local coverage from simply adding more pairs by comparing equal pair budgets where feasible. Do not multiply attention logits or change $1/\sqrt{d_h}$ merely because the number of keys changed; the softmax distribution changes without that extra modification.

Changing block size is not just a kernel setting. At fixed block counts it changes the number of global/local/random **tokens**, boundary grouping and information routes. If the goal is a hardware-layout comparison, hold the token-level graph fixed and evaluate it under different tilings; a kernel that cannot express the same graph does not provide that comparison. If the goal is a new graph, pick the desired token spans first, convert to realizable block counts, and record the rounding difference. Position indices and all old weights can stay fixed; graph tables and packed masks cannot. Measure padding overhead and gathers as well as score count.

An ITC global-role change marks different existing token indices as fully connected. It adds no weights, but changes both what is aggregated and who can read it. Require those indices to be valid and available at prediction time; make question-global selection depend on tokenized question length rather than a hard-coded prefix that may also consume evidence. For an auxiliary-global change, use the ETC stream and explicit type/membership mapping above. Initialize new type embeddings with the existing embedding scale, relation vectors to zero, and copy projection weights. Adding a zero-valued key/value does **not** preserve output: with an old zero-logit value $1$ and one new zero-logit value $0$, the output changes from $1$ to $1/2$.

If immediate preservation is required, a complete transitional variant keeps old queries' scores and adds a multiplicative availability weight $\alpha$ only to new global keys. For old keys set $a_k=1$; for new keys set $a_k=\alpha$. Compute

$$p_{qk}=\frac{a_k\exp(s_{qk}-s_{\max})}{\sum_j a_j\exp(s_{qj}-s_{\max})},\qquad \alpha\in[0,1].$$

At $\alpha=0$, omit the new-key terms entirely, including from the numerical maximum. New global queries can read old states normally, but old queries cannot yet receive their information. Keep old positions and other operations unchanged; then the old-stream function is preserved at conversion, layer by layer. The task supplies no gradient to new globals while they cannot affect an output. Introduce positive $\alpha$ to open learning paths: a declared start is a fixed linear ramp $\alpha(t)=\min(1,t/T_g)$ over a selected transition budget $T_g$, with $T_g$ chosen from validation stability and adaptation needs. Save the ramp counter; do not reset it accidentally on resume. This is an analytical tutorial proposal, not a BigBird result or a novelty claim. It spends the new attention work during the transition and provides no final-performance guarantee.

For all graph edits, first retain the existing rate/normalization as an old-recipe diagnostic. If activations or update-to-weight ratios jump, reduce the peak rate or lengthen a feasible warmup before changing several regularizers. If training remains stable but distant evidence is poorly used, compare greater global/random coverage or more recovery training; merely lowering the rate may not restore a missing path. Inspect repeated seeds when random route choice is the uncertainty. Keep probability-dropout behavior matched when comparing dense and sparse branches.

### Change depth or feed-forward width for a concrete budget

A global communication route needs at least two synchronous attention layers for a remote token to influence another nonglobal token through a fully connected global. A hard segment-membership route can need more. Removing layers therefore changes both computation and how many communication stages remain. For a complete deletion baseline with original depth $L$ and desired $1<L'\leq L$, retain complete blocks at indices $\lfloor j(L-1)/(L'-1)\rfloor$ for $j=0,\ldots,L'-1$ in order. For $L'=1$, explicitly select a block and acknowledge that remote relay stages disappear. Copy embeddings/head and complete retained blocks; reset optimizer state. This is a baseline, not a claim that uniformly spaced blocks are least important.

Do not insert an arbitrary zero-output **post-normalized** block and call it identity: layer normalization still changes the residual stream. If adding depth to a checkpoint, define a transitional block $x'=x+\alpha(F(x)-x)$, where $F$ is a complete copied block and $\alpha$ is the saved fixed ramp above. At zero it is exactly identity on the old stream; at one it is the chosen block. Its parameters initially receive no task gradient through the zero gate. Positive ramp values permit adaptation. Copy a neighboring block for $F$, give the copy independent parameters and fresh state, and keep the old blocks' normalization family. This increases work immediately and requires joint recovery; it is not a universal stable deep-network parameterization.

If token-wise feed-forward computation dominates, narrow its hidden width from $f$ to $f'$ by choosing a declared retained coordinate set $J$ and copying $W'_1=W_1[:,J]$, $b'_1=b_1[J]$, $W'_2=W_2[J,:]$, with unchanged $b_2$. The omitted contribution is $\sum_{j\notin J}\operatorname{GELU}(uW_{1,:,j}+b_{1,j})W_{2,j,:}$, so general function preservation fails. A simple first-coordinate set is a reproducible baseline, not an importance estimate; task-informed selection needs its own calibration data and budget. Reset moments and recover under the same three-comparison procedure. This changes token-wise capacity while leaving attention paths intact, helping distinguish capacity loss from a missing communication stage.

A fresh smaller residual-width model must rebuild token/position embeddings, every projection, normalization vector and task head consistently, with $d$ divisible by $H$. Initialize it from the declared fresh scheme and train normally. Exact narrower-checkpoint conversion would need a valid mapping through attention and normalization, which is not supplied here; it is not promised by selecting a subset of residual coordinates. Reducing head count alone at fixed $d$ does not remove the main $nd^2$ projections or $Ed$ pair arithmetic, and it repartitions representation coordinates. It is not the first cost reduction in this report.

### Choose the coupled recipe in a limited budget

Begin from the nearest compatible checkpoint recipe and state what the budget measures. Select peak rate before fine schedule details: compare a small declared set around the donor rate under the same effective objective and token exposure, rejecting nonfinite or persistently unstable candidates. A conditional search can start at the donor rate and halve it when update spikes or loss instability appear; this is a search procedure, not evidence that halving solves a broken mask. If all stable choices learn too slowly, inspect gradient paths and objective scaling before extending the run. For a fresh model the donor rate is only a candidate; there is no reliable multiplier based solely on sequence length.

Then adjust warmup to fit the actual number of accepted updates and the stage introducing new positions/globals. Newly unfrozen parameters require an explicit state decision; this tutorial starts a new phase with zero moments for all active groups and a new finite schedule. Keep a control with the same reset when attributing benefit. A resume of an unchanged phase instead restores its counters and moments. When shortening a run, compress the intended warmup/decay to the new budget rather than truncating an old schedule before its main learning or decay phase. Retain regularization initially; change it when training/validation behavior gives a reason, after accounting for changed mask density and target counts.

| Observation after a change | First discriminating action |
| --- | --- |
| Only new positions fail; short inputs retain behavior | Check actual position-row offsets and graph regeneration, then compare copied versus fresh rows and full versus position-only adaptation. |
| Loss changes with microbatch partition or padding | Reconstruct numerator/count reductions, masks and optimizer transitions before tuning learning rate. |
| Long-range tasks fail while local tasks learn | Trace layer-by-layer permitted paths, valid globals and depth; compare route budget with unchanged initialization and recipe. |
| New globals receive no gradient | Inspect the availability gate, output dependence and any detached suffix; a zero gate intentionally delays learning. |
| A sparse model is not faster | Include projections/feed-forward work, gathers, padding, launch overhead, decoder/cross-attention and the actual dense implementation. |
| A graph edit loses accuracy under the donor recipe | Compare bounded retuning and equal tuning opportunity; inspect train/validation and distance-conditioned errors before concluding capacity was removed. |

## Account for complete cost

Let $E=\sum_q|\mathcal N(q)|$ count query-key pairs **per head** for one example, including globals. A bound for the block ITC layout is

$$E\leq |G_b|b n_p+(n_p-|G_b|b)(|G_b|+w_b+r_b)b.$$

At $n_p=4096$, $b=64$, $|G_b|=2$, $w_b=r_b=3$, the bound is $2{,}555{,}904$ pairs, versus $16{,}777{,}216$ dense pairs. Overlap removal and boundary masks reduce actual work only if the kernel avoids the corresponding padded slots. This ratio is not a whole-model speedup.

Per encoder layer, forward projection work is approximately $4Bn_pd^2$, pair score/value work $2BEd$, and feed-forward matrix work $2Bn_pdf$, with additional normalization, activation and gathering. Backpropagation must compute both input and parameter derivatives through these operations; do not count forward pairs alone as training cost. Saved activations include hidden/feed-forward states and, in a straightforward implementation, $BHE$ probabilities. Recompute/checkpointing saves some activations by doing additional forward work and must replay the same dropout and graph randomness. Full optimizer work/state scales with all active parameters, including vocabulary/position tables and heads, not only used token rows when dense Adam semantics are chosen. Parameters, gradients and two moments remain stored; frozen tensors still need parameter storage and sometimes input derivatives.

For masked language modeling with $M$ selected target positions across the effective batch, the tied vocabulary projection adds $O(MVd)$ forward work and potentially $O(MV)$ stored logits, plus input/weight derivatives and normalization. The preceding selected-state transform also adds $O(Md^2)$ work. Microbatching or recomputation can reduce the live logits allocation; it does not remove total projection work. This target count differs from the full input length and from the decoder target count.

For ETC, global-long work is $O(ngd)$ and global-global work $O(g^2d)$ in addition to local pairs. Constant global count yields linear growth in long-input length; one global per fixed-size segment makes $g$ grow with $n$, so unrestricted global-to-all attention is no longer asymptotically linear. The second CPC view and its negative-score matrix add real training work and activations. Reducing trainable parameter count does not remove these forward costs.

Question-level window pooling retains or recomputes every contributing encoder graph during training; ordinary independent-window losses cannot reproduce its type-head gradient. Count all retained windows at inference as well. For encoder-decoder learning include dense decoder/cross-attention and vocabulary projection for output targets. Autoregressive decoding adds repeated prefix work without caches; caches add persistent per-layer state and beam-size expansion. Include tokenization, graph construction, accumulation, synchronization, validation, checkpoint writes and tuning runs in an adoption budget. Report measured throughput, peak memory and task quality only after executing them; this study supplies operation counts and inspection, not such measurements.

## Specific limits worth improving

**Fixed routes can omit useful direct comparisons.** Global paths shorten graph distance but compress many interactions into limited hidden state and require multiple layers. A concrete candidate is to replace selected upper encoder layers' sparse operator with exact dense attention while retaining weights, order and the same token masks. Start with one declared layer, copy its projections, reset state for a controlled recovery comparison, then compare a similarly budgeted increase in sparse routes. The cost adds a dense $O(n_p^2d)$ term per selected layer; it abandons whole-stack linear arithmetic. Reject it if gains disappear with comparable sparse tuning or if it violates the resource constraint. Exact memory-efficient attention is a known implementation option, not a new contribution; this proposal concerns where to spend the dense work.

**A constant set of global slots may be too small, while per-segment globals can become quadratic.** For a concrete bounded hierarchical candidate, partition long tokens into fixed-size segments, keep local long-token attention, and create a summary per segment by the valid-token arithmetic mean. At each layer, compute summaries from the old long states, allow each long query to read only its own and neighboring segment summaries plus a fixed set of learned root globals, and let roots attend all summaries. Use shared projections with separate zero-initialized relation vectors for summary/root roles; normalize over the combined allowed keys once. Root and long outputs update simultaneously. Define the segment size and neighboring-summary radius, preserve padding counts in each mean, and propagate gradients through mean construction. Root-mediated remote influence therefore takes additional layers. Freshly initialized roots and changed compression need the recovery procedure above. The replacement removes some old routes, so gating only new keys does not preserve the old function. Use a direct non-preserving conversion, or the complete transition defined below when initial preservation is required. It reduces global-to-all pair growth but loses detail in segment means and may miss rare decisive tokens. Compare with the original graph at matched work and evidence distances; reject when compression destroys the relevant signal. Hierarchical summaries and hard relation masks already exist in ETC. A closer later comparison is [LongT5, §3.1.2 and Figure 2](https://aclanthology.org/2022.findings-naacl.55.pdf): it regenerates normalized block aggregates within each attention operation and lets every input token read every aggregate. With segment size $k$ and local radius $r$, its stated complexity is $O(n(r+n/k))$, not linear for fixed $k$. The proposed root hierarchy restricts direct summary visibility and introduces persistent roots and additional relay stages. It therefore has different information loss and costs; neither its novelty nor superiority is established.

For a preservation transition, retain every old token/global state, old position, old projection and old query permission initially. Keep the old scores, relation terms, normalization and residual operations unchanged for those states; assess initial equality with dropout disabled as above. Introduce the new means and root states alongside them. For each retained query, build the union of its old and new key identities, counting a key in both sets only once. Use availability weight $1$ for a common key, $1-\alpha$ for an old-only key and $\alpha$ for a new-only key, then apply the weighted softmax above. At $\alpha=0$, exclude zero-weight keys from both the maximum and denominator; **all old routes remain**, including old global-query rows. New-only queries can compute their defined hierarchy updates but cannot affect old queries yet. Keep updates synchronous. Ramp the saved $\alpha$ to one, at which point old-only routes disappear. Before computing an operation at $\alpha=1$, retire old auxiliary query/key rows absent from the final hierarchy, so they cannot create an all-zero-weight query. Drop parameter slots only when no surviving node or operation still uses those parameters; original content tokens cannot be dropped. Until that endpoint, keep the old auxiliary updates and storage. The transition requires at most the union of old/new pair work plus new-node computation and retains both sets of state. Record this temporary cost and the reset/ramp policy in the recovery comparison.

For example, an old query reading equal-logit values $(0,1)$ returns $1/2$. If the hierarchy removes the second route, suppressing only new summary keys would instead return zero. The complete union transition retains the second old key at $\alpha=0$ and still returns $1/2$; its effect is allowed to change as that old-only key fades. Initial equality does not guarantee equality after the ramp or recovered task performance.

**Token compression can hide the supervised object.** In DNA, variable-length BPE tokens and truncation can obscure the central labeled interval even though the input tensor has the right shape. A concrete alternative adds a central-region indicator per token: mark a token when its saved base interval intersects the labeled bin, add one learned binary-type embedding before the encoder, and retain the classification head. Initialize that added embedding table to zero, so the original function is initially unchanged; both rows can receive task gradients. Its size is $2d$ and it does not restore discarded bases. Keep the base extraction, offsets and label definition fixed and compare with expanding context or a region-specific readout. This is a task-aware proposal with familiar segment-embedding operations, not evidence of a new general method. Do not use a target interval unavailable at prediction time.

The key unresolved outcomes are whether these edits improve a particular task under its budget, not whether their operations have been defined. Remaining reconstruction limits concern exact private ETC task recipes, contradictory genomic settings and historical optimizer/initialization details that the available artifacts do not uniquely identify. Keep those limits beside the corresponding claims; a successful document review cannot resolve them by assumption.
