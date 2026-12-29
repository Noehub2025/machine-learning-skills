# GenRET: learning document tokens for generative retrieval

## Conclusion and scope

GenRET learns the document identifiers that a retrieval model predicts. A shared Text-to-Text Transfer Transformer (T5) maps document text and queries to prefix-conditioned hidden states. A learned codebook turns document states into discrete tokens; query supervision teaches the same model to predict those tokens. Training adds one identifier position at a time, keeps earlier document assignments fixed, and encourages balanced use of the current codebook. At inference, a query generates valid code sequences and an external reverse index turns each sequence into original documents. The reconstruction objective identifies a document among competing document representations; it does **not** regenerate its text.

This report studies Sun et al., *Learning to Tokenize for Generative Retrieval*, NeurIPS 2023. The supplied 17-page conference paper includes Appendices A–E. The earlier arXiv submission, 2304.04171v1, is a different manuscript and does not identify this supplied version. The entire supplied paper, all five figures, and the official implementation's main training and inference file were inspected. [S1, §§3–5, Appendices A–E; S2]

The implementation lesson is conditional. Learned codes can support documents without human query labels, and the appendix tests genuinely excluded documents. These are different forms of generalization. Corpus-specific synthetic queries, staged optimization, collision handling and restricted benchmark corpora contribute to the reported results. The published code also differs from the paper's initialization objective, contains an active balancing error, and has a shape mismatch in its extra final fitting stage. The report preserves these distinctions and gives explicit, implementable reconstructions. It does not claim that either reconstruction reproduces historical scores. No model, clustering routine or retrieval experiment was executed.

## Method coverage

| Part | Treatment |
| --- | --- |
| Shared query/document model and separate code tables | Full forward path, teacher-forced shift, code assignment and gradient ownership. |
| Document reconstruction, commitment and retrieval losses | Separate mechanisms, participants, reductions and stage weights. |
| Progressive code learning | Full caller through warm-up, centroid initialization, learning, immutable assignments and deployment. |
| Constrained clustering and balanced reassignment | Expanded initialization and Sinkhorn normalization; hard assignments are not guaranteed unique. |
| Valid-code generation and document lookup | Fixed-length beam search, probability normalization, collisions, ties and final document keys. |
| Synthetic query generation | Supervision source and published sampling settings; a supplied query generator is a standard external dependency, not a new GenRET architecture. |
| Additional collision suffix in the release | Diagnosed separately; a corrected optional fitting path is provided. It is not a defining requirement of the paper. |
| Initialization, reassignment, fixed identifiers and model-size controls | Retained as independently selectable comparisons. |
| T5 internals and generic minimum-cost flow solver | Standard primitives with explicit contracts; their complete implementations are outside this report. |

## Construction and development

An identifier is a tuple $z(d)=(z_1,\ldots,z_M)$ with $z_t\in\{0,\ldots,K-1\}$. Here $M$ is the number of code positions, $K$ the alphabet size at each position, and $D$ the model hidden width. At position $t$, the document and query use the same encoder-decoder parameters $\theta$:

$$
h_t(x,z_{<t})=\operatorname{Decoder}_{\theta}(\operatorname{Encoder}_{\theta}(x),z_{<t})_t,
\qquad a_t(x)=E_t h_t(x,z_{<t}),
$$

where $E_t\in\mathbb R^{K\times D}$ is the position-specific output codebook. Softmax of $a_t$ defines the next-code distribution. The release also has separate decoder-input tables $I_t\in\mathbb R^{K\times D}$: a previous token is embedded with the table for its **input position**. Those tables are not tied to $E_t$, and the pretrained text vocabulary head is not the identifier classifier. [S1, Eqs. 1–3; S2, `Model.__init__`, `Model.forward`]

For a batch of paired queries and documents, write $u_i=h_T(q_i,z_{i,<T})$ and $v_i=h_T(d_i,z_{i,<T})$. A current document code is selected without differentiating through its integer value. For selected code $c_i$, the reconstruction-side vector is

$$
r_i=E_T[c_i]+v_i-\operatorname{sg}(v_i).
$$

Its forward value is the selected centroid. Its backward derivative reaches both that centroid row and the document state. The reconstruction target branch is detached:

$$
\ell_{\mathrm{rec},i}=-\log
\frac{\exp(r_i^\top\operatorname{sg}(v_i))}
{\sum_{j\in S_i}\exp(r_i^\top\operatorname{sg}(v_j))}.
$$

$S_i$ contains the competing documents with the same stored prefix in the paper. The released filler policy can instead put other prefixes into the denominator. A categorical document loss makes the document model predict its selected codes; a query loss predicts those same codes from queries. A separate query-document contrastive term uses $u_i^\top v_j$, with gradients through **both** sides. Reconstruction is a training auxiliary: query inference uses code probabilities and a reverse index, not $R(d\mid z)$ as a final reranker. [S1, Eqs. 4–8; S2, `OurTrainer.train_step`]

The predecessor chain changes the engineering interpretation. Vector Quantised Variational Autoencoders (VQ-VAE) already learn discrete representations and use straight-through gradients, but their reconstruction gradient does not directly update the embedding table; their separate embedding objective does. Substituting that gradient convention into GenRET changes its current-centroid update. RepCONC already combines retrieval supervision, learned quantization and balanced assignments, but uses product-quantized vector search rather than autoregressive document identifiers. GenRET combines query-aware discrete learning with sequential code prediction and a staged, prefix-conditioned construction. It does not originate quantization, balanced clustering or straight-through estimation individually. [S3, §3.2; S4, §§3.2–3.6; S1, related work]

The number $K^M$ bounds the number of possible tuples. It is only a necessary capacity bound: learned assignments can leave most tuples unused, and two documents can share a tuple even when $K^M$ greatly exceeds corpus size. Soft balancing and hard uniqueness are different properties. [Deduction]

## What the diagrams establish

| Figure and actual inspection | Reading and engineering consequence |
| --- | --- |
| Figure 1, PDF page 2 | Query-to-code and document-to-code paths share parameters. The reconstruction arrow returns to a document symbol, but Eqs. 3–4 specify representation-based document discrimination, not a language decoder producing all original words. |
| Figure 2, page 4 | The current position changes while previous identifiers remain fixed. Fixed labels do not imply a frozen shared backbone; the release explicitly continues updating it. |
| Figure 3 left, page 9 | Sorted code frequency is plotted against code index. Full initialization plus reassignment uses 512 codes with diversity 0.90; removing reassignment gives 494/0.77, removing initialization 34/0.07, removing both 1/0.00. These are four separate controls. The plot supplies no uncertainty intervals. |
| Figure 3 right, page 9 | Recall@1 compares full GenRET, fixed final identifiers with retrieval training, and T5-small, separately for full/seen/unseen test subsets. This does not isolate every individual loss or equalize all training compute. |
| Figure 4, page 9 | A small identifier hierarchy and word clouds illustrate related documents under prefixes. They do not prove every prefix is semantically coherent or every collision harmless. |
| Figure 5, page 17 | Two-dimensional t-SNE projections show document points and centroid markers at three stages. Projection geometry cannot establish uniform use of the original space or lossless document semantics. |

The author also viewed pages 5, 7, 8, 14 and 16 to reconcile equations, result tables, preprocessing and appendix generalization.

## Evidence and possible causes

The Natural Questions corpus contains 109,739 documents after title-based deduplication. Its 7,830 test queries split into 6,075 targeting documents with human training queries and 1,755 without them. The main experiment can still expose the latter documents through document tokenization and generated queries. Its reported Recall@1 values are 68.1 overall, 70.2 for seen and 62.5 for unseen. The appendix's held-out-document condition is stricter and reports 34.2 on Natural Questions. Those two “unseen” values answer different questions. [S1, Table 1; Appendices A, C]

The MS MARCO experiment has 323,569 documents selected from top-ranked query-document pairs, not the full 8.8-million-passage retrieval corpus. Its Recall@1 of 47.9 and mean reciprocal rank (MRR) at 10 of 58.1 cannot be transferred to full-corpus settings by name. The six BEIR experiments use target-corpus synthetic queries, approximately 250,000 pairs per corpus, without target human relevance labels. Their mean normalized discounted cumulative gain (nDCG) at 10 of 41.1 is below the reported DocT5Query 41.9 and Contriever 41.8; this is not evidence of universal dominance or one frozen checkpoint transferring unchanged to every corpus. [S1, Tables 2–3; §§4.3, 5.1; Appendix A]

For Natural Questions and MS MARCO, the paper uses the pretrained DocT5Query generator to sample five queries per document, with nucleus probability 0.8 and temperature 0.8. These are published supervision settings, not requirements of the code-learning equations. The BEIR setting instead uses approximately 250,000 target-corpus queries from its MS MARCO-trained generator. Preserve which documents the generator sees when constructing an unseen-document test. [S1, §4.3]

Table 3's six displayed GENRE scores average approximately 23.0, whereas its printed average is 30.0. This report does not use that average to compute a gain. This arithmetic discrepancy does not change the GenRET row's average of approximately 41.1. [S1, Table 3; arithmetic]

Figure 3 supports initialization and assignment balancing as useful parts of the tested recipe. It leaves several competing causes: better code utilization, less label churn, query-conditioned geometry and the additional optimization spent learning identifiers. The fixed-identifier control tests another training procedure, not a clean intervention holding all compute and intermediate representations constant. The smaller-backbone control changes capacity and optimization simultaneously. To attribute a gain to reconstruction, compare it independently from query-document contrastive learning, preserve actual updates and synthetic queries, and monitor collisions and held-out retrieval together.

Later dynamic-corpus evaluation reports GenRET mean arrival-cohort Hit@10 of 0.378 on Natural Questions and 0.388 on MS MARCO. That study freezes parameters after an initial half-corpus and evaluates successive additions against expanding indexes. Its corpus selection, training exposure, retrieval cutoff and arrival-cohort denominator differ from this paper's main and appendix settings. The results motivate testing code stability and collision growth under additions; they do not directly refute the original numerical claims. Reused findings and their metric definitions are in the [dynamic-corpora report](dynamic-corpora-2025-generative-retrieval.md). No accepted statement there requires correction from this inspection. [S5]

### Paper and release are separate configurations

The official repository was inspected at `a1d80e1506de7e4d5b21afa7c10e08ebff8c104e`. Its latest `run.py` change at the checked head is from May 2024. The following differences are material, not cosmetic. [S2]

| Decision | Paper | Checked release and consequence |
| --- | --- | --- |
| Warm-up objective | Continuous document representation replaces the discrete reconstruction vector; reconstruction plus commitment. | Query-document contrastive learning plus previous-code prediction. The author explicitly acknowledges this change in issue 4. |
| Frozen state | Earlier identifiers and “other parameters” described as fixed. | Earlier output codebooks are frozen; the shared T5 and decoder-input tables remain trainable. Old-label prediction discourages drift but does not mathematically prevent it. |
| Batch formation | Prefix-conditioned reconstruction competitors. | Sample same-prefix documents, then fill short groups with arbitrary documents. The unmasked reconstruction denominator includes those fillers. |
| Balanced assignment | Sinkhorn row and column marginals, followed by hard assignment. | Active `sinkhorn_raw` normalizes the sample dimension with one scalar rather than one value per sample. The unused `sinkhorn_algorithm` is not the caller's implementation. |
| Objective reduction | Sums over identifier positions; practical reconstruction weight 0.1. | Separate means for current and previous code losses, each with weight 0.5; contrastive weight 0.5 and reconstruction 0.1 during learning. |
| Schedule | Batch 256, 5,000 warm-up updates, up to 500,000 learning updates per position, AdamW at $5\times10^{-4}$. | Default inner batch 128, constant learning rate, clip norm 1, unusual checkpoint counters called epochs. The unused optimizer helper's 20-fold codebook rate is not active. |
| Query inference | Beam size 100 in the experimental description. | Beam size 10 in `test`; collision-group shuffling is commented out, leaving corpus-order expansion. |
| Final collision handling | Appendix allows shared identifiers and arbitrary ordering of their documents. | `add_last` adds an ordinal modulo $K$, then the active fitting call has mismatched input/target lengths. |

The report's `paper_reconstruction` profile retains the paper's warm-up, summed position losses, same-prefix competitors and raw-score balancing. Its explicit pre-initialization commitment uses **previous** codes only, because a target for an uninitialized current codebook is not specified clearly enough to recover. The `release_repaired` profile retains the acknowledged release objective, separate means, filler batches and score-range scaling, but corrects balancing and avoids the broken final call. Both use the release's explicit backbone/codebook freeze contract. These choices are named reconstructions, not identical implementations of either historical recipe. Do not combine their settings silently.

## Implement the method

The pseudocode uses one device, finite floating-point inputs, distinct immutable document keys, zero-based code values and one-based position indices. `stop` preserves a value and removes its derivative. Standard primitives are stable log-softmax, log-sum-exp, cross-entropy, automatic differentiation, AdamW, T5 encoder/causal decoder, random sampling without replacement, k-means++ initialization and minimum-cost flow. A flow solver must honor lower/upper edge capacities and integral supplies. No helper below silently retrieves held-out relevance labels.

`model` stores `theta`, output tables `E[1..T]`, input tables `I[1..T]`, the text tokenizer and text truncation limits. `START=0` is a decoder-input value in its own position; it is not an end marker. Text padding is masked separately. The explicit text limits are `query_limit=32` and `document_limit=128`; these are tutorial/release settings, not mathematical requirements. `D` is read from the pretrained model configuration, `B` is the actual batch length, and `T` is always the supplied prefix length plus one. All code values, including 0 and 1, are ordinary legal symbols. Code decoding stops after the configured number of positions, never because a text-model end-of-sequence value happens to match a code.

### A. Shared forward computation and balanced targets

Input `prefix` has shape `(B,T-1)` and contains stored document codes during training. At inference it contains the current beam prefix. `H` has shape `(B,T,D)` and logits `(B,T,K)`. For deterministic indexing/inference the model is in evaluation mode, including dropout.

```text
CODE_FORWARD(model, texts[B], prefix[B,T-1]):
    text_ids, real_mask = model.tokenizer.encode_and_pad(texts, model.text_limit)
    memory = T5_ENCODER(model.theta, text_ids, real_mask)
    decoder_input[:,1] = model.I[1][START]
    for t in 2..T:
        decoder_input[:,t] = model.I[t][prefix[:,t-1]]
    H = T5_CAUSAL_DECODER(model.theta, decoder_input, memory, real_mask)
    for t in 1..T:
        logits[:,t,:] = H[:,t,:] @ transpose(model.E[t])
    return H, logits

BALANCED_TARGETS(scores[B,K], epsilon, iterations, range_scale, balance_tolerance):
    require B > 0, K > 0, epsilon > 0, all scores finite
    require integer(iterations) and iterations >= 1 and balance_tolerance > 0
    S = stop(scores)
    if range_scale:
        midpoint = (max(S) + min(S)) / 2
        amplitude = (max(S) - min(S)) / 2 + 1e-5
        S = (S - midpoint) / amplitude
    logA = transpose(S) / epsilon                 # K by B, all finite
    for iteration in 1..iterations:
        for k in 0..K-1:
            logA[k,:] -= logsumexp(logA[k,:]) + log(K)
        for b in 0..B-1:
            logA[:,b] -= logsumexp(logA[:,b]) + log(B)
    Q = transpose(exp(logA + log(B)))             # B by K; rows sum to one
    residual = max_k(abs(sum_b(Q[b,k]) - B/K))
    require residual <= balance_tolerance
    labels[b] = smallest_argmax_k(Q[b,k])
    return stop(labels), stop(Q), residual
```

The last sample normalization makes each row of `Q` sum to one; the code-use marginal may retain a finite-iteration residual and is checked rather than assumed. The tolerance is an explicit numerical configuration, not a reported performance hyperparameter. A failed balance check rejects that update before optimizer state changes. With identical rows, even perfectly uniform `Q` can give the same hard label to every document under deterministic ties. To require distinct labels, an assignment problem with integer capacities is needed; Sinkhorn followed by independent argmax does not provide that guarantee.

### B. Batch construction, losses and updates

`queries[d]` contains only allowed training or synthetic queries. Every document used for paired training must have at least one such query; missing groups require query generation or an explicitly separate document-only objective, not evaluation-query substitution. `prefix[d]` is immutable during a stage. The release-like filler branch samples corpus documents with query bundles, possibly repeats an existing document, and deliberately exposes that objective change. The prefix-only branch uses unique documents and shrinks the batch for small groups. Sampling is driven by saved random state.

```text
MAKE_BATCH(corpus, queries, prefix, anchor, target_B, policy, rng):
    require integer(target_B) and target_B >= 1
    eligible = [d for d in corpus.keys if length(queries[d]) > 0]
    require anchor in eligible
    same = [d for d in eligible if prefix[d] == prefix[anchor] and d != anchor]
    keys = [anchor] + sample_without_replacement(same, min(target_B-1, len(same)), rng)
    if policy == "release_fill":
        while len(keys) < target_B:
            keys.append(uniform_sample(eligible, rng))
    else:
        require policy == "prefix_only"
    q = [uniform_sample(queries[d], rng) for d in keys]
    text = [corpus[d] for d in keys]
    return keys, q, text, [prefix[d] for d in keys]

DIAGONAL_CE(scores[B,B]):
    lp = log_softmax(scores, axis=columns)
    return -sum_i(lp[i,i]) / B

STAGE_LOSS(model, batch, phase, profile, balance_config):
    keys, q, docs, prefix = batch
    Hq, Aq = CODE_FORWARD(model.with_text_limit(query_limit), q, prefix)
    Hd, Ad = CODE_FORWARD(model.with_text_limit(document_limit), docs, prefix)
    u = Hq[:,T,:]; v = Hd[:,T,:]
    Lpair = DIAGONAL_CE(u @ transpose(v))          # both sides receive gradients
    if T == 1:
        old_q = 0; old_d = 0
    else:
        cq = cross_entropy(Aq[:,:T-1,:], prefix, reduction="none")
        cd = cross_entropy(Ad[:,:T-1,:], prefix, reduction="none")
        if profile == "paper_reconstruction":
            old_q = sum(cq)/B; old_d = sum(cd)/B
        else:
            old_q = sum(cq)/(B*(T-1)); old_d = sum(cd)/(B*(T-1))
    if phase == "warmup":
        if profile == "paper_reconstruction":
            Lcontinuous = DIAGONAL_CE(v @ transpose(stop(v)))
            return 0.1*Lcontinuous + old_d
        return 0.5*Lpair + 0.5*(old_q + old_d)
    require phase == "learn"
    c, soft_assignments, residual = BALANCED_TARGETS(Ad[:,T,:], balance_config.epsilon,
                                                  balance_config.iterations, balance_config.range_scale,
                                                  balance_config.tolerance)
    current_q = mean(cross_entropy(Aq[:,T,:], c, reduction="none"))
    current_d = mean(cross_entropy(Ad[:,T,:], c, reduction="none"))
    r = model.E[T][c] + v - stop(v)
    Lrec = DIAGONAL_CE(r @ transpose(stop(v)))
    if profile == "paper_reconstruction":
        return Lpair + current_q + current_d + old_q + old_d + 0.1*Lrec
    return 0.5*Lpair + 0.5*(current_q+current_d) + 0.5*(old_q+old_d) + 0.1*Lrec

TRAIN_PHASE(model, corpus, queries, prefix, phase, profile, config, rng):
    require integer(config.update_budget) and config.update_budget >= 1
    optimizer = new_AdamW(trainable_parameters(model), config.learning_rate,
                          config.explicit_weight_decay)
    for step in 1..config.update_budget:
        anchor = uniform_sample([d for d in corpus.keys if queries[d] is nonempty], rng)
        policy = "prefix_only" if profile == "paper_reconstruction" else "release_fill"
        batch = MAKE_BATCH(corpus, queries, prefix, anchor, config.batch_size, policy, rng)
        model.train_mode()
        optimizer.zero_grad()
        loss = STAGE_LOSS(model, batch, phase, profile, config.balance)
        require finite(loss)
        backward(loss)
        require all defined trainable gradients finite
        clip_global_gradient_norm(trainable_parameters(model), config.clip_norm)
        set_learning_rate(optimizer, config.schedule(step, config.update_budget))
        optimizer.step()
        save_resume_if_due(model, optimizer, step, phase, profile, prefix, config, rng)
    return model
```

`balance_config` supplies the named settings and residual tolerance to A. The paper profile applies the reported reconstruction factor 0.1 in both warm-up and learning; the paper states no warm-up exception. This remains a reconstruction because current-code commitment before centroid initialization is not recovered. In the paper profile, `epsilon=1`, `iterations=100`, `range_scale=false`; in the repaired release profile the first two are unchanged and `range_scale=true`. `with_text_limit` is a nonmutating view sharing all parameters; it changes only tokenizer truncation. The caller fixes `query_limit=32` and `document_limit=128` for the inspected release profile. Input text beyond that limit is unavailable to its code assignment.

The prefix-only batch gives exactly the paper's prefix-conditioned reconstruction denominator. A singleton group has zero reconstruction and query-document contrastive losses, although categorical losses may still update it; increasing a batch request cannot create absent within-prefix negatives. The filler profile changes that behavior and can treat repeated document keys as false negatives. A multi-positive alternative must change the numerator and comparison design explicitly; it cannot be described as the same diagonal loss with faster batching.

During warm-up the current centroid is not involved in either returned loss and receives no useful loss gradient. The new input table and shared backbone can change immediately; earlier output tables remain frozen by the next caller. During learning, the current centroid receives categorical and selected-row reconstruction gradients. Previous-code losses update the backbone/input tables through frozen output projections. Resetting the optimizer between phases is deliberate and follows separate release `train` calls. Finiteness checks inspect defined gradients; unused current centroids may have no gradient during warm-up. An exact resume instead restores optimizer moments, step, random streams, phase and frozen assignment table; the release's weight-only saves are insufficient for that promise.

### C. Initialize codebooks and advance stages

The initialization shifts each prefix group's mean to the global mean, matching the active release normalization. It does not whiten variances: the source computes a scale and then replaces it with one. This is a one-time initialization transform; normal document scoring still uses untransformed model states. The capacity bounds below are explicit inputs. For the release's bounds, check feasibility before invoking a solver.

```text
INITIAL_CENTROIDS(model, corpus, prefix, K, lower, upper, rng):
    require len(corpus) >= K and 1 <= lower <= upper
    require K*lower <= len(corpus) <= K*upper
    model.eval_mode()
    for d in corpus.keys_in_stable_order:
        H, unused = CODE_FORWARD(model.with_text_limit(document_limit), [corpus[d]], [prefix[d]])
        V[d] = stop(H[0,T,:])
    global_mean = mean_d(V[d])
    for p in distinct(prefix.values):
        group = [d for d in corpus.keys if prefix[d] == p]
        group_mean = mean_d_in_group(V[d])
        for d in group:
            X[d] = V[d] - group_mean + global_mean
    best_cost = infinity
    for restart in 1..10:
        centers = kmeans_plus_plus(X, K, rng)
        for iteration in 1..10:
            graph = empty_flow_network()
            set_supply(graph, source, len(corpus)); set_supply(graph, sink, -len(corpus))
            for d in corpus.keys:
                add_edge(graph, source, d, lower=1, upper=1, cost=0)
                for k in 0..K-1:
                    add_edge(graph, d, code_node(k), lower=0, upper=1,
                             cost=squared_norm(X[d]-centers[k]))
            for k in 0..K-1:
                add_edge(graph, code_node(k), sink, lower=lower, upper=upper, cost=0)
            flow = minimum_cost_integral_flow(graph, deterministic_ties=true)
            assignment[d] = the k with flow[d,code_node(k)] == 1
            new_centers[k] = mean([X[d] for d if assignment[d] == k])
            cost = sum_d(squared_norm(X[d]-new_centers[assignment[d]]))
            centers = new_centers
        if cost < best_cost:
            best_cost = cost; best_centers = copy(centers)
    return best_centers

ADVANCE_STAGE(model, prefix, corpus, queries, K, profile, config, rng):
    T = length(any prefix value) + 1
    require all prefix values have length T-1
    append(model.I, random_normal(shape=[K,D], std=config.input_init_std, rng=rng))
    append(model.E, random_uniform(shape=[K,D], low=-1/sqrt(D), high=1/sqrt(D), rng=rng))
    freeze(model.E[1..T-1]); unfreeze(model.E[T], model.I[1..T], model.theta)
    model = TRAIN_PHASE(model, corpus, queries, prefix, "warmup", profile, config.warmup[T], rng)
    lower, upper = config.cluster_bounds(len(corpus), K)
    model.E[T] = trainable_copy(INITIAL_CENTROIDS(model, corpus, prefix, K, lower, upper, rng))
    model = TRAIN_PHASE(model, corpus, queries, prefix, "learn", profile, config.learn[T], rng)
    model.eval_mode()
    next_prefix = empty_map()
    for d in corpus.keys_in_stable_order:
        H, A = CODE_FORWARD(model.with_text_limit(document_limit), [corpus[d]], [prefix[d]])
        next_prefix[d] = prefix[d] + [smallest_argmax(A[0,T,:])]
    next_prefix = immutable_copy(next_prefix)      # raw argmax, not balanced batch labels
    save_stage(model, next_prefix, T, profile, config, rng)
    return model, next_prefix

BUILD_GENRET(corpus, queries, pretrained_T5, tokenizer, M, K, profile, config, rng):
    require integer(M) and M >= 1 and integer(K) and K >= 1
    require nonempty corpus, unique keys, all training targets belong to corpus
    require no held-out queries in queries and at least one eligible training document
    model = {theta: copy(pretrained_T5), tokenizer: tokenizer, E: [], I: []}
    prefix = {d: [] for d in corpus.keys}
    for T in 1..M:
        model, prefix = ADVANCE_STAGE(model, prefix, corpus, queries, K, profile, config, rng)
    index = MAKE_INDEX(prefix, M)
    return {model: model, index: index, assignments: prefix, config: config, M: M, K: K,
            layout: "semantic_only"}

EXTEND_SEMANTIC_POSITION(bundle, corpus, queries, profile, extended_config, rng):
    require bundle.layout == "semantic_only"
    require corpus.keys == bundle.assignments.keys
    require extended_config supplies warmup and learning settings for position bundle.M+1
    model, assignments = ADVANCE_STAGE(copy(bundle.model), bundle.assignments,
                                      corpus, queries, bundle.K, profile, extended_config, rng)
    index = MAKE_INDEX(assignments, bundle.M+1)
    return {model:model, index:index, assignments:assignments, config:extended_config,
            M:bundle.M+1, K:bundle.K, layout:"semantic_only"}
```

The temporary clustering labels initialize centroids; they do not replace the stage's saved document codes. At each transition, existing corpus assignments stay fixed even though their current autoregressive re-encoding could drift. Save the exact checkpoint/assignment pairing and test that drift on held-out documents before choosing a deployment policy. The published code's old-code prediction loss is a mitigation, not a proof of equality. [S2, `do_epoch_encode`, `train`; author response in issue 9]

The release uses a cluster lower bound $\min(\lfloor N/(2K)\rfloor,\lfloor K/4\rfloor)$ and upper bound $2K$. Thus it requires $N\leq2K^2$. At $K=256$, its maximum feasible corpus is 131,072 documents, smaller than this paper's MS MARCO subset. A portable feasible alternative is lower $\lfloor N/K\rfloor$, upper $\lceil N/K\rceil$, when $N\geq K$; this changes the initialization constraint and must be recorded. `input_init_std` is an explicit trial setting; 1 matches the usual independent embedding-table initialization scale used by this release, but is not a proven optimum. Copying centroid values into input tables would be a different design.

A practical learning-rate specification records optimizer, explicit weight decay, peak rate, update horizon and whether a ramp is used. The published $5\times10^{-4}$ is a starting recipe under its data and scale, not a safe universal rate. The repaired release configuration uses a constant schedule and clip norm 1; the paper's complete decay and weight-decay details are not recoverable from its scalar rate. If the new input table destabilizes early activations, compare a reduced rate or short explicit ramp while monitoring current/old code accuracy, gradient norms and retrieval. Keep warm-up **objective selection** separate from learning-rate warm-up.

### D. Fixed-length generation, collisions and new documents

Index construction stores both a trie and a reverse mapping. Beam scores sum log-probabilities normalized over the full code alphabet at each position; invalid children are removed **after** that normalization. Renormalizing over allowed children changes cross-prefix ranking. All tuples have the same length, so this path uses no length penalty. Stable document-key order is the portable collision tie policy; it is not evidence of relevance ordering within a collision.

```text
MAKE_INDEX(assignments, M):
    children = map_from_prefix_to_set(default=empty_set)
    reverse = map_from_full_tuple_to_list(default=empty_list)
    for d in sorted(assignments.keys):
        z = tuple(assignments[d]); require len(z) == M
        reverse[z].append(d)
        for t in 0..M-1:
            children[z[:t]].add(z[t])
    return {children: children, reverse: reverse, M: M}

RETRIEVE(bundle, query, beam_width, document_cutoff):
    require bundle.layout in {"semantic_only", "fixed_collision_suffix"}
    require integer(beam_width) and beam_width >= 1
    require integer(document_cutoff) and document_cutoff >= 0
    if document_cutoff == 0 or bundle.index.reverse is empty: return []
    bundle.model.eval_mode()
    beams = [(prefix=[], score=0)]
    for t in 1..bundle.M:
        expanded = []
        for beam in beams:
            H, A = CODE_FORWARD(bundle.model.with_text_limit(query_limit), [query], [beam.prefix])
            lp = log_softmax(A[0,t,:], axis=codes)
            for c in sorted(bundle.index.children[tuple(beam.prefix)]):
                expanded.append((beam.prefix+[c], beam.score+lp[c]))
        beams = first(beam_width, sort(expanded, key=(-score, lexicographic_prefix)))
        if beams is empty: return []
    results = []; emitted = empty_set
    for beam in sort(beams, key=(-score, lexicographic_prefix)):
        for d in bundle.index.reverse[tuple(beam.prefix)]:
            if d not in emitted:
                results.append({document_key: d, score: beam.score, code: beam.prefix})
                emitted.add(d)
            if len(results) == document_cutoff: return results
    return results

ADD_DOCUMENTS(bundle, new_documents):
    require bundle.layout == "semantic_only"
    require new keys do not overlap existing assignments
    bundle.model.eval_mode()
    additions = empty_map()
    for d in sorted(new_documents.keys):
        prefix = []
        for t in 1..bundle.M:
            H, A = CODE_FORWARD(bundle.model.with_text_limit(document_limit), [new_documents[d]], [prefix])
            prefix.append(smallest_argmax(A[0,t,:]))
        additions[d] = prefix                     # unrestricted document assignment
    candidate_assignments = copy(bundle.assignments) union additions
    candidate_index = MAKE_INDEX(candidate_assignments, bundle.M)
    require every candidate document occurs in candidate_index.reverse
    return copy(bundle, assignments=candidate_assignments, index=candidate_index)
```

In A, `T` is the length of the supplied prefix plus one, so the same function supports partial generation with a model that owns more tables. A validated bundle has a reverse mapping and trie equal to `MAKE_INDEX(assignments,M)` and matching model/tokenizer fingerprints. The `layout` field survives copies and distinguishes semantic-only codes from a fixed collision suffix. `RETRIEVE` accepts both; additions and semantic extension reject a fixed suffix before any work. A suffix conversion also rejects another suffix conversion.

The new-document path can introduce code combinations absent from original training; it does not restrict assignment to old complete tuples as MDGR does. New trie entries allow such tuples to be emitted but do not prove the query model assigns them useful probability. The caller publishes the entire new mapping/index pair only after construction and validation, preserving the previous bundle if an addition fails.

Returning a code is insufficient: two documents assigned `[2,7]` must both remain represented in the reverse mapping. A cutoff of one selects only the first under the stated tie policy. Enlarging the beam does not separate those documents. After any model update, reusing a changed tokenizer or incompatible code tables with an old mapping is invalid; keep a fingerprint of tokenizer, model, code layout and assignment policy with the index.

### E. Optional collision suffix with a corrected fitting caller

The release appends group counts modulo $K$: for a collision group the suffixes begin `1,2,...`, wrap to `0`, and repeat after $K$ documents. This cannot resolve groups larger than $K$. Its subsequent call declares model length $M+1$ but passes decoder inputs of length $M+2$ and previous-code targets of length $M+1$ to a loss with only $M$ previous positions. With $M=3$, $B=2$, that loss receives 6 rows and 8 targets. Issue 16 reports the same active-path mismatch; no correction was present in the checked head. [S2, `add_last`, `main`, `Model.forward`, `OurTrainer.train_step`; S7]

The following is an **optional proposed replacement**, not a claim about the paper's historical final fit. It uses zero-based collision ranks without modulo, rejects insufficient suffix capacity, and fits complete fixed identifiers with correctly shifted inputs. This suffix is an address learned from supervision, not a new semantic tokenization stage. It has no automatic assignment rule for genuinely new documents.

```text
FIT_COLLISION_SUFFIX(bundle, corpus, queries, Ksuffix, update_budget, lr, rng):
    require bundle.layout == "semantic_only"
    require corpus.keys == bundle.assignments.keys
    require bundle.index == MAKE_INDEX(bundle.assignments,bundle.M)
    require integer(update_budget) and update_budget >= 1
    require integer(bundle.config.fit_batch_size) and bundle.config.fit_batch_size >= 1
    eligible = [d for d in corpus.keys if queries[d] is nonempty]
    require len(eligible) > 0
    M = bundle.M
    require Ksuffix == bundle.K and each collision group size <= Ksuffix
    targets = empty_map()
    for z, keys in bundle.index.reverse.items():
        for ordinal, d in enumerate(sorted(keys)):
            targets[d] = list(z) + [ordinal]
    model = copy(bundle.model)
    append(model.I, random_normal([bundle.K,D], std=bundle.config.input_init_std, rng=rng))
    append(model.E, random_uniform([Ksuffix,D], -1/sqrt(D), 1/sqrt(D), rng))
    freeze(model.E[1..M]); unfreeze(model.E[M+1], model.I, model.theta)
    optimizer = new_AdamW(trainable_parameters(model), lr, bundle.config.explicit_weight_decay)
    for step in 1..update_budget:
        keys = sample_without_replacement(eligible, min(bundle.config.fit_batch_size,len(eligible)), rng)
        z = [targets[d] for d in keys]
        shifted_prefix = z[:,:M]                   # START is inserted inside CODE_FORWARD
        model.train_mode()
        Hq, Aq = CODE_FORWARD(model.with_text_limit(query_limit),
                              [uniform_sample(queries[d],rng) for d in keys], shifted_prefix)
        Hd, Ad = CODE_FORWARD(model.with_text_limit(document_limit), [corpus[d] for d in keys], shifted_prefix)
        loss = 0
        for t in 1..M+1:
            loss += mean(cross_entropy(Aq[:,t,:],z[:,t])) + mean(cross_entropy(Ad[:,t,:],z[:,t]))
        loss /= M+1
        optimizer.zero_grad(); backward(loss)
        require finite(loss) and all defined gradients finite
        clip_global_gradient_norm(trainable_parameters(model),1)
        optimizer.step()
    index = MAKE_INDEX(targets,M+1)
    return {model:model, index:index, assignments:targets, M:M+1, K:bundle.K,
            config:bundle.config, layout:"fixed_collision_suffix"}
```

This path deliberately keeps `Ksuffix=K`, preserving A's rectangular logits. It rejects larger collision groups instead of silently wrapping their suffixes. Both query and document complete-code losses are trained; this is neither a query-only fit nor the release's extra balanced-current-token loss. First-step query/document losses train the new output table and input table immediately and also reach the shared backbone. Old output tables remain frozen; their distributions can still drift through the backbone. Copying all old weights preserves old-prefix computations in evaluation mode at conversion because the decoder is causal, but multiplying by a new suffix probability changes complete-code scores immediately. It does not preserve the old ranking or later training trajectory. If two documents have identical truncated text and the same stored semantic prefix, their deterministic document forwards are identical and cannot perfectly predict different suffix targets. The index still stores both addresses, but this fit cannot manufacture missing distinguishing information; query discrimination and the document-side conflict must be evaluated separately.

## Use and adapt the method

Use GenRET when text supplies a useful route to a compact document code and query supervision can align those codes with retrieval. It is a plausible corpus-specific retriever or learned index. For an enterprise corpus, retain immutable document keys independently of generated codes, version index/model pairs, and evaluate documents excluded from every training and synthetic-query stage. For frequently changing news, measure additions and deletions with the model frozen separately from retraining; a code collision can grow even when no model parameter changes. For product retrieval, changing stock or price should remain explicit metadata filtering rather than being assumed to survive lossy text codes.

A cross-modal transfer would need a document encoder whose states have the decoder's width, suitable query-item positives, and a code-learning objective that preserves the required signal. Replacing text with images while retaining a text tokenizer is invalid. The provided source does not specify that encoder adapter, its pretraining or positives; this adaptation remains direction-only until those dependencies are chosen. It is not a promise that an unchanged T5 checkpoint learns useful image codes.

Prioritize these modifications by the failed requirement:

| Modification | Weight/state treatment and first update | Coupled training and discriminating comparison |
| --- | --- | --- |
| Change alphabet size $K$ | It changes output rows, next-position input rows and cluster capacities. For a fresh fit use C with new feasible bounds and seeded initialization. Existing assignments cannot be reused unless every old symbol is mapped consistently across all dependent tables and indexes. | Compare collision distribution and code accuracy at equal code length and equal training updates; then compare equal total bits/cost. Retune balancing temperature after score scaling changes. Merely increasing $K$ does not create better supervised symbols. |
| Add one semantic position | Continue C's stage loop from a saved bundle: keep existing assignments and old output tables, append fresh input/output tables, warm up, cluster, learn, append raw assignments and rebuild the index. | Compare fixed old ranking before conversion, new-position training under the same recipe, then budgeted retuning. Longer prefixes make groups smaller, weakening reconstruction negatives; monitor singleton frequency and old-code drift. This differs from the ordinal suffix in E. |
| Remove reconstruction | Set its coefficient to zero only in the learning objective; keep pairing, categorical terms, initialization and code construction unchanged. | Keep actual update counts and query data equal. Examine code utilization, within-prefix errors and final retrieval. A gain or loss cannot be attributed just to “semantics” without these controls. |
| Improve new-document discrimination | Use D to add documents without gradients first; compare collision-group size and held-out ranking before any training. If unacceptable, collect allowed training queries and rebuild through C or use a separate reranker. | Compare index-only additions, resumed training and full rebuild at explicit budgets. Changing the index cannot be credited as new parameter learning. |

For changes to $K$ or $M$, learning-rate selection should distinguish conversion behavior, performance under the old recipe and performance after budgeted adjustment. Codebook initialization changes score scales; more positions change old-loss reduction and prefix-group sizes. Log current categorical, old categorical, contrastive and reconstruction components separately. Select rates and ramp duration on held-out **training-corpus** queries, preserving genuinely unseen documents for final evaluation. Avoid selecting a checkpoint on every arriving cohort's final test labels. If two objectives have different position reductions, equal scalar coefficients do not mean equal gradient pressure.

The `EXTEND_SEMANTIC_POSITION` caller in C starts with the saved assignments and a copy of the model instead of reinitializing T5. It returns D's complete index and updated bundle after the new assignments are saved. Old stages are not rerun. This is an explicit continuation of C, not reuse of E's supervised ordinal labels. When past optimizer state is unavailable, start a new phase optimizer and label the run a continuation from weights, not an exact resume.

## Specific limits and candidate improvements

**Finite and uneven identifier capacity.** $K^M$ can be large while realized collision groups remain large. Increasing beam width cannot rank members of a shared tuple. E is an implementable address-level repair for a fixed corpus; it sacrifices automatic semantic assignment of the extra symbol. A reranker is another route, but it adds document storage and computation, and requires specified relevance supervision before being presented as a complete recipe.

**Balanced soft assignments do not impose one-to-one hard codes.** The corrected A exposes the remaining limitation. If a batch must have distinct current labels and $B\leq K$, replace `smallest_argmax` with minimum-cost integral flow: source-to-document capacity one, document-to-code cost `-log(Q[b,k])`, code-to-sink capacity at most one. Use the returned hard labels in B's categorical and reconstruction terms. When $B>K$, use explicit integer code capacities summing to $B$ instead. This is a proposed change to target construction, with a combinatorial assignment cost; compare it against soft balancing at equal batch/compute and measure retrieval, not uniqueness alone.

**A batch sampler changes the objective.** Repeated keys and cross-prefix filler documents alter diagonal contrastive learning and reconstruction. A direct repair is the prefix-only policy in B. It loses negative strength in small groups. A separate multi-positive version can replace each row numerator with the sum over equal document keys, but still needs an explicit decision about whether cross-prefix candidates belong in reconstruction. Compare these two interventions independently instead of merging them into “better batching.”

**Progressive labels can outlive the representation that produced them.** The shared backbone changes after a code is saved. Old-code cross-entropy reduces but does not eliminate disagreement between stored identifiers and new autoregressive document encoding. Measure exact full-code agreement, per-position disagreement and retrieval before replacing an index. Re-encoding the entire corpus is a coherent alternative deployment policy, but changes trained targets and collisions; it needs its own evaluation, not an undocumented refresh.

**The release's scalar normalization is not Sinkhorn.** For a positive code-by-document matrix with rows `[9,1]` and `[1,1]`, prototype normalization gives rows `[0.45,0.05]` and `[0.25,0.25]`. Their document totals are 0.70 and 0.30. The active scalar division cannot equalize those totals. A normal per-document division would. This trace proves the missing marginal constraint; it does not claim that every such input changes the final hard argmax. A implements the correction before the target labels enter B. [S2, `sinkhorn_raw`, `Model.quantize`; arithmetic]

**Initialization and training have substantial corpus-wide costs.** Each stage encodes all documents and clusters their $D$-dimensional states. The explicit flow graph in C has $NK$ document-code edges; practical sparse/optimized solvers can reduce overhead but are not free. Balanced assignment requires $O(BK)$ storage and $O(IBK)$ work for $I$ iterations; pairwise losses require $O(B^2D)$ dot-product work. Autoregressive beam decoding costs $M$ rounds with up to the beam width of prefixes; caching can reduce repeated decoder work but must preserve the same scores. The trie and reverse mapping require corpus-dependent storage, up to $O(NM)$ entries plus document keys. “Model-only memory” does not account for this full deployment state.

Appendix D's 220-minute offline cost, 860 MB memory and 0.16/0.10-second online costs are measurements on its MS MARCO subset and beam settings, with incomplete full-system accounting. They exclude the multi-stage model training needed to construct the checkpoint. The author reports eight A100 devices and several days including evaluation/debugging in an issue response; this is contextual evidence, not a controlled end-to-end timing benchmark. [S1, Table 6; S6]

## Remaining gaps and sources

No historical checkpoint, dataset or training job was downloaded or executed. Paper/code differences are documented, and the algorithmic repairs above are derived rather than empirically validated. Exact paper-profile weight decay, complete optimizer scheduling, pre-initialization current-code commitment and original collision tie randomness remain unrecovered. Distributed execution is outside the pseudocode contract: prefix grouping, global balancing marginals, gradient averaging and save/load ownership require a separate synchronized design before calling this a multi-device reproduction.

Primary sources checked on 2026-11-18:

- **S1.** [NeurIPS 2023 conference paper and supplement](https://papers.nips.cc/paper_files/paper/2023/hash/91228b942a4528cdae031c1b68b127e8-Abstract-Conference.html). Supplied PDF: SHA-256 `f8fbdc7a164fe4d5ad59b89407ad9931a0e9b405f49603726406c91134e81707`.
- **S2.** [Official GenRET implementation at the inspected commit](https://github.com/sunnweiwei/GenRet/blob/a1d80e1506de7e4d5b21afa7c10e08ebff8c104e/run.py), especially `Model`, `OurTrainer.train_step`, `BiDataset`, `train`, `test`, `norm_by_prefix`, `do_epoch_encode`, `constrained_km`, `add_last`, and `main`; `eval.py` and README also read.
- **S3.** [Neural Discrete Representation Learning](https://proceedings.neurips.cc/paper/2017/file/7a98af17e63a0ac09ce2e96d03992fbc-Paper.pdf), §3.2, gradient ownership.
- **S4.** [RepCONC: Learning Discrete Representations via Constrained Clustering](https://arxiv.org/html/2110.05789), §§3.2–3.6, quantization, balanced assignments and inference.
- **S5.** [Reviewed dynamic-corpora study](dynamic-corpora-2025-generative-retrieval.md), evaluation definitions and GenRET comparison, with its primary-source locators retained.
- **S6.** Author responses on [warm-up changes](https://github.com/sunnweiwei/GenRet/issues/4), [training diagnostics and hardware](https://github.com/sunnweiwei/GenRet/issues/3), and [old-code consistency](https://github.com/sunnweiwei/GenRet/issues/9). These clarify intent; they do not replace source-level verification or prove convergence.
- **S7.** [Reported final-fit length mismatch](https://github.com/sunnweiwei/GenRet/issues/16), corroborated against the pinned active caller. The issue had no author fix at inspection.

## Review status

Document acceptance does not establish executable implementation success or retrieval effectiveness.
