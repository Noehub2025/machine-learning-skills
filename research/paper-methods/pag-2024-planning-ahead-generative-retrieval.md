# Method study: Planning Ahead in Generative Retrieval

## Conclusion and scope

Planning Ahead in Generative Retrieval (PAG) uses a document-level lexical plan to protect promising document-identifier prefixes during finite-beam decoding. Implement it as two related scorers with explicit search state: accumulate the sequential **raw dot-product score**, recompute the best compatible planning score at each depth, and use their sum to select the next beam. Adding the planning score repeatedly changes the method. The released default also restricts decoding to a query-specific trie built from the planning candidates. A larger beam cannot recover a document whose identifier is absent from that trie. [S1, §§3–4, Algorithm 1; S2, `beam_search_lex_tmp_rescore`, `BatchPrefixerForLexInc`]

The engineering contribution is the combination of compact lexical document identifiers, relevance-trained sequential identifiers, and a shared model trained to support both. It is not a new language-model probability correction. The planner, identifier construction, staged training, and identifier-to-document mapping are necessary parts of the method; a beam-search modifier alone does not reconstruct PAG.

This report reads the supplied 12-page SIGIR 2024 proceedings paper, including its references; it has no appendix. The publication year is 2024. The author repository is pinned to `49802454fb157fc659c1c6c42bb2d940a9f6bc1b` (24 April 2024). Paper settings, released behavior, and explicit portable choices are distinguished below. The report teaches construction and inference without claiming to reproduce published scores or to have run training. Source checks include a later reproduction and its July 2026 correction. [S1–S6]

## Method coverage

| Component | Engineering decision and coverage |
|---|---|
| Sparse lexical representation | Learn vocabulary-wide weights; select a fixed set of document terms; retain query weights at inference. Expanded in Procedures A and B. |
| Sequential identifier | Train a relevance-oriented dense encoder, quantize full-dimensional residuals, allocate position-specific code tokens, and retain original document mappings. Procedure B distinguishes released artifacts from a portable rebuild. |
| Training | Sparse and dense prerequisites, negative pools, generated-query pretraining, prefix losses, weight averaging, and joint training. Procedure C includes gradients, update clocks, and saved state. |
| Planning and search | Score all fixed document term sets, retain candidates, build prefix maxima, carry raw beam scores, and map completed codes to documents. Procedure D includes collisions and empty outputs. |
| Adaptation | Change search budgets, lexical identifier length, code length, or query planning while accounting for weights, initialization, and training. Procedures E and F supply planning and identifier-budget callers. |
| Exclusions | Ordinary Transformer attention, optimizer internals, cross-encoder teacher construction, and query-generator training are standard or external dependencies. Their required outputs are explicit; they are not attributed to PAG. |

## Construction and development

An autoregressive retriever represents a document with a sequence of discrete symbols. A relevant full sequence may receive a good final score but still disappear when an early prefix falls outside the beam. PAG first scores documents with an inexpensive representation that does not depend on having already generated their prefixes. That complete-document signal guides prefix selection.

The sequential branch inherits relevance-based identifiers, raw conditional-logit scoring, generated-query pretraining, and prefix-oriented ranking from RIPOR. RIPOR also introduced progressive prefix training; PAG's released training does not simply run that complete curriculum unchanged. This distinction prevents attributing the whole sequential training pipeline to the new planner. [S3, §§2–3; S1, §§3.3, 3.4.2]

The lexical branch inherits vocabulary expansion, log-saturated positive weights, maximum pooling, sparsity regularization, and teacher-margin training from sparse retrieval research. SPLADE v2 specifically explains maximum pooling and vocabulary expansion. PAG adapts these ideas to its T5 encoder–decoder and retains only a fixed number of unweighted term identifiers per document. These identifiers can include vocabulary terms absent from the document text; “lexical” does not mean literal word extraction. [S4, §§3.1–3.4; S2, `T5Splade`, `spalde_get_bow_rep`]

PAG then averages compatible parameters of separately trained branches and trains one model with both objectives. The sequential code embedding rows exist only in the sequential branch and are retained from it. Averaging is an initialization heuristic, not a guarantee of preserving either branch's function. [S1, §3.4.3; S2, `merge_model_weights.py`]

### Representations and scores

Let the corpus contain $N$ documents with stable original identifiers. Each document $d$ has a fixed set $t_d$ of $m$ distinct lexical token indices and a fixed sequential code $c_d=(c_{d,1},\ldots,c_{d,L})$. The code vocabulary at position $i$ has $V$ symbols with trainable rows $E_i\in\mathbb{R}^{V\times D}$. Different positions use different rows even when their local integer labels coincide.

For a tokenized query of length $T$, lexical decoder states $Q_t\in\mathbb{R}^{D}$ produce nonnegative vocabulary weights. With the tied T5 output projection, the release scales lexical states by $D^{-1/2}$ before projection; it does not apply that scaling to sequential states:

$$
h_q[v]=\max_{t\in\mathrm{real}(q)}\log\left(1+\operatorname{ReLU}\left(E_{\mathrm{lex}}[v]^\top Q_t/\sqrt D\right)\right),\qquad
p_d=\sum_{v\in t_d}h_q[v].
$$

There is no document term frequency, stored document weight, or division by $m$ in the released set score. Top-$m$ selection uses the document's learned weights, but only its selected indices survive into this score. [S1, Eqs. 4–5; S2, `LexicalRipor.encode`, `TermEncoderRetriever`]

Given a prefix, let $H_i(q,c_{<i})$ be the next sequential decoder state. The sequential score is

$$
a_i(c_{\leq i};q)=\sum_{j=1}^{i}E_j[c_j]^\top H_j(q,c_{<j}).
$$

This sum contains neither softmax normalization nor log probabilities. For planned documents $D_n(q)$ and a compatible prefix $u$, define

$$
b(u;q)=\max_{d\in D_n(q):\ c_d\text{ begins with }u}p_d,\qquad
g(u;q)=a_{|u|}(u;q)+b(u;q).
$$

The released default only creates prefixes with at least one compatible planned document, so it never needs a maximum over an empty compatible set. A full-corpus trie with zero bonus outside the plan is a different search-support policy. [S2, `BatchPrefixerForLexInc`; contrast S5, Eq. 5]

## What the diagrams establish

The actual rendered PDF pages were inspected, not just their extracted captions. Reading record

| Figure or algorithm | What the image establishes | Limit of that evidence |
|---|---|---|
| Figure 1, p. 3 | RIPOR effectiveness rises with beam size while latency rises steeply; the full-identifier scoring reference remains above finite-beam results. The effectiveness and latency curves use different vertical axes. | This supports a search bottleneck for that model and setup, not an assertion that every retrieval error comes from pruning. |
| Figure 2, p. 4 | Shared query encoding supplies both vocabulary weights and sequential states. The sequential decoder also receives query tokens; the planner joins the prefix score before selection. | The drawing does not specify collision handling, padding masks, or the final code-to-document expansion. |
| Algorithm 1, p. 5 | Beam entries carry separate sequential and guided scores. A child expands the sequential score and receives a fresh compatible-document maximum. | Treating the guided score as the recurrent score would contradict this state separation. |
| Figure 3, p. 9 | Prefix and full-document retrieval are plotted separately across prefix lengths and beam sizes; PAG is less beam-sensitive in those comparisons. | Different prefix lengths change the retrieval target. The curves are not repeated measurements of one unchanged task. No uncertainty bands are shown. |
| Figure 4, p. 9 | Each upper point represents a document by the average of its selected term embeddings. The lower plots compare full PAG with planning-only retrieval and include queries on which full PAG is worse. | The projection is illustrative. The lower comparison does not isolate adding guidance to an unchanged sequential decoder, and does not establish the cause of the losses. |

## Evidence and possible causes

On MS MARCO development queries, Table 1 reports mean reciprocal rank at 10 (MRR@10) of $0.385$ and Recall@10 of $0.670$, compared with RIPOR's $0.333$ and $0.562$. PAG's reported index is larger: $3.27$ GB versus $1.06$ GB. This comparison changes the complete model and training recipe as well as the search procedure. It does not isolate a pure decoding improvement. PAG also does not dominate every dense baseline on every metric: its TREC-DL 2019 normalized discounted cumulative gain at 10 is $0.705$, below TAS-B's $0.717$ in that table. [S1, Table 1]

Preserve Table 2's independently selectable controls. “Only the planning component of the unified model” and “the separately trained planning model” answer different questions:

| Table 2 configuration | MRR@10 | Recall@10 | What it separates |
|---|---:|---:|---|
| Full PAG | 0.385 | 0.670 | Reference recipe |
| Remove planning score from decoding | 0.349 | 0.614 | Guidance within the unified system |
| Only planning score from unified model | 0.303 | 0.569 | Final shared model's lexical capability |
| Remove sequential generative pretraining | 0.381 | 0.660 | Generated-query initialization |
| Remove multi-objective prefix training | 0.380 | 0.663 | Intermediate prefix supervision |
| Only separately trained set model | 0.322 | 0.606 | Planner before parameter merging and joint training |
| Only separately trained sequential model | 0.339 | 0.566 | Sequential branch before merging |
| Linear combination of separate models | 0.360 | 0.593 | Post-hoc combination versus shared training |
| Sparse precursor alone | 0.378 | 0.667 | Larger weighted sparse representation; 35.28 GB index |
| Dense precursor alone | 0.365 | 0.641 | Dense representation before code compression; 25.30 GB index |

These observations support a useful combination and a memory–quality tradeoff. They do not establish that weight sharing alone causes the gain: identifier compression, hard-negative pools, teacher targets, losses, and training duration also matter. To isolate the search contribution, fix the checkpoint and identifiers, vary only the beam's bonus, and state whether its trie remains candidate-restricted. To isolate shared training, compare separate and merged models with matched data, update budgets, and scoring support.

At $m=64$, Table 3 reports approximately $25$ ms for planning and $44$ versus $250$ ms for sequential decoding at beam sizes $10$ and $100$. The corresponding MRR@10 values are $0.379$ and $0.385$. Total stage latency is therefore approximately $69$ versus $275$ ms, a roughly fourfold ratio; the sequential-stage ratio alone is larger. These are the reported hardware and implementation measurements, not a universal speedup or a full service latency budget. Increasing $m$ from $16$ to $128$ also increases the index from $1.30$ to $5.96$ GB. [S1, Table 3]

A later study uses released artifacts for inference-time reproduction and query perturbation tests; it does not reproduce the complete training pipeline. It motivates separating planning coverage from subsequent ranking, with a clean-plan swap used only as a counterfactual diagnostic. Its repository corrected the robustness comparison because clean and perturbed queries had used different decoding paths. The corrected MS MARCO clean MRR@10 is $0.3856$ and the misspelling result is $0.2456\pm0.0016$; use these matched-path figures rather than the earlier table. This still supports testing query sensitivity, but does not prove that planner drift explains every error. [S5, §§3.4, 4.1; S6, “Correction to RQ2”]

## Implement the method

### Contracts and standard primitives

The following pseudocode is original. It makes mappings and callers explicit and does not copy the repository. `T5_ENCODER` and `T5_DECODER` are standard Transformer primitives with shared token embeddings, causal decoder self-attention, and encoder–decoder cross-attention. `KMEANS`, stable sorting, automatic differentiation, cross entropy, and an optimizer update are standard primitives. No retrieval-specific helper is left undefined.

All procedures use zero-based indices, finite floating-point scores, stable original document IDs, and deterministic tie breaks by token tuple or document ID. The release does not guarantee these tie breaks. Reject nonfinite inputs before selecting or committing an update. `E` denotes the current model's tied embedding/output matrix. `lex_vocab` is the original T5 vocabulary row set; appended code rows are excluded from lexical document selection. `code_row[i,k]` maps a position and local code to its actual tokenizer row, without assuming a numeric offset. Teacher scores and generated queries are fixed, detached input artifacts with document identities and versions. Selecting the first zero entries returns an empty list. All model-mode helpers use that model's matrix, not a global shared matrix across independently trained branches. `copy` makes independent tensors and containers while preserving tied-weight relationships within the copied model; it is not a shallow alias to the original bundle.

`TOK(text)` includes the tokenizer's ordinary end token, performs the recorded truncation, and rejects an empty real sequence. `PACK` right-pads a batch and returns token IDs and a real-position mask. A decoder start token may have the same integer ID as padding; it is nevertheless a valid position. Padding must therefore be masked by position, not by equality to that ID. `@NO_GRAD` disables automatic-differentiation recording during artifact construction, mining, and inference; it does not freeze the returned model's trainable parameters for later training.

The default below uses an explicit decoder padding mask as a **portable choice**. The released collator concatenates the right-padded query block, decoder start, and code prefix but omits `decoder_attention_mask`. Its semantic states can consequently attend to query-padding slots. For checkpoint-level comparisons, preserve that released layout through `padding_mode=RELEASE`; changing it is an intervention, especially when query lengths differ within a batch. [S2, `LexicalRiporForMarginMSECollator`, `LexicalConditionCollectionDataLoader`]

### Procedure A — representations and trainable scores

Inputs: text batches, model parameters, fixed code rows, and mode. Shapes: packed query IDs and mask are $B\times T$; decoder states are $B\times U\times D$; lexical weights are $B\times |V_T|$. `targets` contains complete code-row sequences, each of length $L$. `prefix` can instead contain any already selected code rows. `TRAIN` controls dropout, not whether gradients are stopped.

```text
FORWARD(model, texts, mode, targets=None, prefix=None, padding_mode=MASKED, TRAIN=False):
    x, real = PACK([TOK(text) for text in texts])
    enc = T5_ENCODER(model, x, key_mask=real, training=TRAIN)
    if mode == DENSE:
        dec_ids = one START token per example
        valid = all_true_like(dec_ids)
    elif mode == LEXICAL:
        dec_ids = x
        valid = real
    else:
        if targets is not None:
            tail = concatenate(START, targets[:, :-1])
        else:
            tail = concatenate(START, prefix)  # empty prefix still supplies START
        if mode == SEQUENTIAL:
            dec_ids = tail
            valid = all_true_like(tail)
        elif mode == UNIFIED:
            dec_ids = concatenate(x, tail, axis=positions)
            valid = concatenate(real, all_true_like(tail), axis=positions)
        else: fail("unknown mode")
    self_mask = valid if padding_mode == MASKED else all_true_like(valid)
    H = T5_DECODER(model, dec_ids, enc, causal=True,
                   self_key_mask=self_mask, cross_key_mask=real, training=TRAIN)
    if mode == DENSE: return H[:, 0, :]
    if mode in {LEXICAL, UNIFIED}:
        Z = (H[:, :width(x), :] / sqrt(model.hidden_width)) @ E[lex_vocab].transpose()
        W = log1p(relu(Z))
        W = W * real[:, :, None]
        h = max(W, axis=positions)
    if mode == LEXICAL: return h
    S = H if mode == SEQUENTIAL else H[:, width(x):, :]
    return (h if mode == UNIFIED else None), S

PAIR_SCORES(model, queries, doc_ids, mode, term_ids, code_ids, TRAIN):
    if mode == SET:
        h = FORWARD(model, queries, LEXICAL, TRAIN=TRAIN)
        p = sum(gather(h, term_ids[doc_ids]), axis=terms)
        return p, None
    c = code_ids[doc_ids]  # fixed original-document lookup; integer rows, no gradient
    h, S = FORWARD(model, queries, mode, targets=c, TRAIN=TRAIN)
    token_score = sum(S * E[c], axis=hidden_width)  # no sqrt scaling or softmax
    a = cumulative_sum(token_score, axis=code_position)
    p = sum(gather(h, term_ids[doc_ids]), axis=terms) if mode == UNIFIED else None
    return p, a

FLOPS(W):
    return sum(square(mean(abs(W), axis=examples)), axis=vocabulary)
```

The two occurrences of `E` are shared trainable rows, so a code-row gradient includes its output-score role and its earlier decoder-input role. Lexical pooling applies the real-position mask before reducing. SET training computes one query representation and gathers both document scores from it. PREFIX and JOINT use separate positive/negative conditioned passes, as in the release; their dropout realizations can differ. In evaluation mode, a unified query's lexical states precede its code tokens and are causally independent of the selected code. [S2, `T5TermEncoderForMarginMSE`, `T5ForLexicalSemanticGeneration.forward`, `LexicalRiporForDirectLngKnpMarginMSE`]

### Procedure B — fixed identifiers and initialization

Inputs: trained sparse and dense models, corpus ordered by stable `doc_id`, $1\leq m\leq |V_T|$, $L$ codebooks, $V$ rows per codebook, and an explicit construction policy. The release uses Faiss `IndexResidualQuantizer`, with $L=8$ and $V=2048$. The expanded greedy residual construction below is an implementable **portable rebuild**, not a claim to reproduce Faiss's training or beam assignment exactly. For released-checkpoint inference, load the released codes and centroids instead. Never recompute codes and silently attach them to an old trained decoder. [S2, `AddictvieQuantizeIndexer.index`, `create_customized_smtid_file.py`]

```text
@NO_GRAD
BUILD_IDENTIFIERS(corpus, sparse_model, dense_model, m, L, V, policy, released=None, quantizer=None):
    ids = sorted(corpus.original_ids)
    for d in ids:
        w = FORWARD(sparse_model, [corpus[d]], LEXICAL, TRAIN=False)[0]
        term_ids[d] = first_m(sort(lex_vocab, key=(-w[token], token)))
        # Keep exactly m distinct rows, even if some selected weights are zero.
        X[d] = FORWARD(dense_model, [corpus[d]], DENSE, TRAIN=False)[0]
    if policy == RELEASED:
        assert released.corpus_ids_and_tokenizer_match(ids)
        C = released.centroids  # shape [L, V, D]
        local_codes = released.original_doc_id_to_local_codes
    elif policy == GREEDY_REBUILD:
        assert len(ids) >= V and quantizer has L seeds and positive iteration counts
        R = copy(X)
        for i in range(L):
            C[i] = KMEANS(R[ids], clusters=V, recorded_seed=quantizer.seeds[i],
                          recorded_iterations=quantizer.iterations[i], empty_cluster="retain center")
            for d in ids:
                k = argmin_over_k((squared_norm(R[d] - C[i,k]), k))
                local_codes[d,i] = k
                R[d] = R[d] - C[i,k]  # next stage sees a full-D residual
    else: fail("construction policy required")
    assert shape(C) == [L,V,dense_model.hidden_width]
    assert every document has L valid local codes
    model = copy(dense_model)
    restore_tied_output_head(model)  # same pretrained shared rows, not a random head
    old_E = copy(model.shared_embedding)
    for i in range(L):
        for k in range(V):
            row = append_distinct_token(model.tokenizer, name=(i,k))
            code_row[i,k] = row
    expanded = zeros([len(model.tokenizer),model.hidden_width])
    retained = min(number_of_rows(old_E),len(model.tokenizer))
    expanded[:retained,:] = old_E[:retained,:]
    model.shared_embedding = TRAINABLE_PARAMETER(expanded)
    model.config.vocab_size = len(model.tokenizer)
    model.encoder_token_embedding = model.shared_embedding
    model.decoder_token_embedding = model.shared_embedding
    model.output_projection_weight = model.shared_embedding
    E = model.shared_embedding
    for i in range(L):
        for k in range(V):
            row = code_row[i,k]
            assert 0 <= row < number_of_rows(E) and len(C[i,k]) == model.hidden_width
            E[row] = copy(C[i,k])  # no alias to frozen centroids; input/output share this row
    for d in ids:
        code_ids[d] = tuple(code_row[i,local_codes[d,i]] for i in range(L))
    docs_by_code = empty_map_of_lists()
    for d in ids: docs_by_code[code_ids[d]].append(d)
    return model, term_ids, code_ids, docs_by_code, C, code_row
```

K-means initialization, training sample, and iteration count are recorded rebuild choices. The source's Faiss implementation also needs its library version and quantizer configuration for exact reconstruction; the available script does not freeze all of them. Residual quantization here acts on the entire hidden vector at each stage, not disjoint feature slices. The categorical codes remain fixed during subsequent neural training, while their initialized embedding rows can move.

The release selects terms over the learned vocabulary rather than intersecting it with words present in the document. If a document has fewer than $m$ positive weights, zero-weight rows still fill the set. Those rows may receive positive query weights later. Changing this to variable-length positive-only sets requires a term mask in every gather and changes the score distribution; padding with a real vocabulary token would incorrectly count it. [S2, `spalde_get_bow_rep`]

### Procedure C — learning, merging, and saved state

Inputs: supervised records `(record_id, query_id, query_text, positive_doc_id)`, detached teacher scores keyed by `(query_id, doc_id)`, the full known-positive set per query, negative-pool artifacts, generated queries associated with original document IDs, and per-stage schedules. A unique record ID selects one positive; several records may share a query without overwriting each other. A pool entry contains query ID/text, that positive ID, nonpositive candidate IDs, and teacher scores keyed by document ID. Filter all known positives before negative sampling; incomplete judgments can still leave false negatives. The release samples one negative uniformly from the stored alternatives. All losses below are means over examples unless explicitly stated otherwise.

For prefix positions $J=\{4,8\}$ and target fractions $\alpha_4=0.5$, $\alpha_8=1$, let $\delta=T(q,d^+)-T(q,d^-)$. The joint objective is

$$
\mathcal L_{\mathrm{joint}}=(p_{d^+}-p_{d^-}-\delta)^2+
\sum_{j\in J}\left(a_j(c_{d^+};q)-a_j(c_{d^-};q)-\alpha_j\delta\right)^2.
$$

It is not one squared error applied to a summed lexical-plus-sequential margin. The released class implements those separate loss terms. [S1, §3.4.3, unnumbered joint-loss display on PDF p. 6; S2, `LexicalRiporForDirectLngKnpMarginMSE`]

```text
@NO_GRAD
MINE_POOL(scorer, records, corpus, top_count, teacher_scores, known_positives, old_pool=None):
    pool = {}
    assert unique([rid for rid,qid,q,positive in records])
    for rid,qid,q,positive in records:
        assert positive in known_positives[qid]
        scored = [(d, scorer(q,d)) for d in corpus.original_ids]
        ranked = sort(scored, key=(-score, original_id))[:top_count]
        candidates = set(d for d,score in ranked)  # project pairs to original IDs
        if old_pool is not None:
            assert old_pool[rid].query_id == qid and old_pool[rid].positive == positive
            candidates = candidates union set(old_pool[rid].negatives)
        negatives = sorted(d for d in candidates if d not in known_positives[qid])
        if negatives is empty: fail("no valid negative for this query")
        assert teacher_scores contains (qid,d) for every d in union({positive},negatives)
        pool[rid] = {query_id:qid, query_text:q, positive:positive, negatives:negatives,
                     scores:{d:teacher_scores[qid,d] for d in union({positive},negatives)}}
    return detached(pool)  # an approximate miner may replace enumeration, explicitly

TRAIN_STAGE(model, stage, corpus, pool, generated_queries, term_ids, code_ids, recipe):
    optimizer = new_optimizer(model.parameters, recipe.optimizer, recipe.groups)
    update = 0; regularizer_calls = 0
    items = generated_queries if stage == GENERATE else sorted(pool.keys())
    data_iterator_for_this_stage = SHUFFLED_REPEAT(items,recipe.batch_size,recipe.seed)
    while update < recipe.total_updates:
        optimizer.zero_grad()
        for micro in range(recipe.accumulation):
            # A shuffled, resumable iterator supplies query IDs, or generated (query,doc) pairs.
            batch = next(data_iterator_for_this_stage)
            if stage == GENERATE:
                q = [query for query,doc_id in batch]
                d = [doc_id for query,doc_id in batch]
                c = code_ids[d]
                _, S = FORWARD(model, q, SEQUENTIAL, targets=c, TRAIN=True)
                logits = S @ E.transpose()  # release CE includes full extended vocabulary
                loss = mean(CROSS_ENTROPY(logits, c), axes=(examples, code_positions))
            else:
                q = []; pos = []; neg = []; tpos = []; tneg = []
                for rid in batch:
                    entry = pool[rid]
                    q.append(entry.query_text)
                    p = entry.positive
                    r = entry.negatives[RNG.uniform_integer(0,len(entry.negatives)-1)]
                    pos.append(p); neg.append(r)
                    tpos.append(entry.scores[p]); tneg.append(entry.scores[r])
                delta = stop_gradient(tpos - tneg)
                if stage in {SPARSE, DENSE}:
                    mode = LEXICAL if stage == SPARSE else DENSE
                    Q = FORWARD(model, q, mode, TRAIN=True)
                    P = FORWARD(model, corpus[pos], mode, TRAIN=True)
                    R = FORWARD(model, corpus[neg], mode, TRAIN=True)
                    margin = sum(Q*P, axis=features) - sum(Q*R, axis=features)
                    loss = mean(square(margin - delta), axis=examples)
                    if stage == SPARSE:
                        regularizer_calls += 1
                        u = min(1, regularizer_calls / recipe.reg_ramp_calls)
                        loss += u*u * (0.01*FLOPS(Q) + 0.008*(FLOPS(P)+FLOPS(R))/2)
                elif stage == SET:
                    h = FORWARD(model,q,LEXICAL,TRAIN=True)  # one dropout realization
                    pp = sum(gather(h,term_ids[pos]),axis=terms)
                    pn = sum(gather(h,term_ids[neg]),axis=terms)
                    loss = mean(square(pp-pn-delta),axis=examples)
                else:
                    mode = {PREFIX: SEQUENTIAL, JOINT: UNIFIED}[stage]
                    pp, ap = PAIR_SCORES(model,q,pos,mode,term_ids,code_ids,TRAIN=True)
                    pn, an = PAIR_SCORES(model,q,neg,mode,term_ids,code_ids,TRAIN=True)
                    loss = 0
                    if stage == JOINT:
                        loss += mean(square(pp - pn - delta), axis=examples)
                    if stage in {PREFIX, JOINT}:
                        for j, alpha in recipe.prefix_targets:  # default (4,.5),(8,1)
                            loss += mean(square(ap[:,j-1] - an[:,j-1] - alpha*delta))
            backward(loss / recipe.accumulation)
        rate = recipe.peak_rate * recipe.schedule(update, recipe.total_updates)
        assert finite(model.parameters, gradients, optimizer.state)
        clip_gradients_if_configured(recipe.clip)
        optimizer.step(rate)
        update += 1
        data_cursor = data_iterator_for_this_stage.state()
        RNG_state = capture_all_model_and_sampling_random_states()
        pool_version = hash(pool,generated_queries)
        identifier_versions = hash(corpus.version,term_ids,code_ids)
        save_if_due(model, optimizer, update, regularizer_calls, data_cursor, RNG_state,
                    recipe, pool_version, identifier_versions)
    model.eval()
    return model

BUILD_AND_TRAIN(base, corpus, records, known_positives, initial_pools, generated_queries, recipes):
    m,L,V = recipes.m,recipes.L,recipes.V
    sp = TRAIN_STAGE(copy(base), SPARSE, corpus, initial_pools.sparse, None, None, None, recipes.sp)
    dense = TRAIN_STAGE(copy(base), DENSE, corpus, initial_pools.dense, None, None, None, recipes.dense1)
    dense_score(q,d) = dot(FORWARD(dense,[q],DENSE)[0],FORWARD(dense,[corpus[d]],DENSE)[0])
    dense_pool = MINE_POOL(dense_score,records,corpus,100,recipes.teacher_scores,known_positives)
    dense = TRAIN_STAGE(dense, DENSE, corpus, dense_pool, None, None, None, recipes.dense2)
    seq, terms, codes, reverse, C, rows = BUILD_IDENTIFIERS(corpus,sp,dense,
                                m,L,V,recipes.identifier_policy,recipes.artifacts,recipes.quantizer)
    sparse_score(q,d) = dot(FORWARD(sp,[q],LEXICAL)[0],FORWARD(sp,[corpus[d]],LEXICAL)[0])
    sparse_pool = MINE_POOL(sparse_score,records,corpus,100,recipes.teacher_scores,known_positives)
    set_model = TRAIN_STAGE(copy(sp), SET, corpus, sparse_pool, None, terms, codes, recipes.set1)
    set_score(q,d) = PAIR_SCORES(set_model,[q],[d],SET,terms,codes,False)[0][0]
    set_pool = MINE_POOL(set_score,records,corpus,100,recipes.teacher_scores,known_positives,
                         old_pool=sparse_pool)
    set_model = TRAIN_STAGE(set_model,SET,corpus,set_pool,None,terms,codes,recipes.set2)
    # dense_score now closes over the final dense model, not its first-stage checkpoint.
    prefix_pool = MINE_POOL(dense_score,records,corpus,100,recipes.teacher_scores,known_positives)
    seq = TRAIN_STAGE(seq,GENERATE,corpus,None,generated_queries,terms,codes,recipes.generate)
    seq = TRAIN_STAGE(seq,PREFIX,corpus,prefix_pool,None,terms,codes,recipes.prefix)
    seq_score(q,d) = PAIR_SCORES(seq,[q],[d],SEQUENTIAL,terms,codes,False)[1][0,-1]
    joint_pool = MINE_POOL(seq_score,records,corpus,100,recipes.teacher_scores,known_positives,
                           old_pool=sparse_pool)
    joint = copy(seq)
    for parameter_name in shared_named_parameters(set_model,seq):
        assert compatible_shapes_and_semantics(parameter_name)
        if parameter_name is shared_embedding_or_tied_output:
            boundary = len(set_model.tokenizer)
            joint.E[:boundary] = (set_model.E[:boundary] + seq.E[:boundary]) / 2
            joint.E[boundary:] = seq.E[boundary:]
        else:
            joint[parameter_name] = (set_model[parameter_name] + seq[parameter_name]) / 2
    retie_shared_parameters(joint)
    joint = TRAIN_STAGE(joint,JOINT,corpus,joint_pool,None,terms,codes,recipes.joint)
    assert all_code_rows_and_original_ids_match(joint,terms,codes,reverse)
    bundle = {joint,terms,codes,reverse,tokenizer:joint.tokenizer,rows,lex_vocab,recipes,
              corpus_version:corpus.version,
              construction:{sparse_model:sp,dense_model:dense,frozen_centroids:copy(C)}}
    return STAMP_BUNDLE(bundle)  # producer and verifier are expanded in Procedure D
```

The exhaustive mining loop is a correctness specification, not an efficient requirement. The cross-encoder teacher is an external input provider: its scores must be computed for every candidate ID actually sampled, never reused by a changed row number. Generated-query pretraining needs the query strings and their document IDs; the paper uses ten generated queries per document. A user who lacks those artifacts can implement the pipeline but cannot claim its original training recipe. The stage iterator draws generated pairs for `GENERATE` and stored supervised record IDs otherwise, shuffles with recorded seeds, repeats until the configured update horizon, and saves its cursor. Corpus texts, tokenizer, masks, and identifier tables are immutable inputs to each stage. The paper mines prefix-training negatives with the final dense model and joint-training negatives from the union of initial sparse and trained sequential pools; the caller now constructs both explicitly. [S1, §§3.4.2–3.4.3]

The sparse regularizer averages positive and negative regularizers separately. Combining their rows before squaring the mean gives a different regularizer. The release advances its regularizer scheduler per `training_step` call; accumulation can therefore change its relation to optimizer updates. Record both clocks. A new `TRAIN_STAGE` call above deliberately starts fresh optimizer state; exact continuation instead restores the saved optimizer, scheduler/regularizer clock, accumulation position, data stream, and random state. Never silently average optimizer moments when merging independently trained models. [S2, `T5SpaldeForMarginMSE`, `SpladeTrainer.training_step`, `RegWeightScheduler`]

Paper settings include T5-base, $m=64$, $L=8$, $V=2048$, Adam, linear scheduling with approximately $4.5\%$ warmup, learning rate $5\times10^{-4}$ for the retrieval stages, and $10^{-3}$ for generated-query training. Reported durations include 250,000 generated-query steps, 150 prefix-training epochs, and 120 joint-training epochs. The released launchers do not form an exact frozen recipe: several use different durations or a default warmup ratio of $0.04$, and their branch conditions and artifact paths need checking. The paper describes an initial sparse-model negative pool for set training, while a launcher describes BM25 negatives. Procedure C follows the paper's staged intent with pool versions supplied explicitly; it does not claim historical checkpoint reconstruction. [S1, §4.1; S2, scripts and `arguments.py`]

### Procedure D — plan, decode, and return original documents

Inputs: trained unified model, fixed `terms`, `codes`, reverse map, query, candidate count $n$, beam size $B$, and output count $K$. These budgets are distinct. Prefix maps use full tuples including no artificial document label. This reference recomputes decoder states for clarity; a cached implementation must reorder every layer's cache by the selected parent beam and preserve the raw score separately.

`RELEASE_GROUP` reproduces the source's full-code group expansion and maximum planning score. `CANDIDATE_DOC` is an explicit alternative that returns only planned documents with their own planning scores. They agree when complete codes are unique. All documents assigned to one code have the same sequential score, so an autoregressive decoder cannot distinguish them by that score alone.

```text
STAMP_BUNDLE(bundle):
    bundle.model_version = hash(bundle.joint.parameters,bundle.joint.config)
    bundle.identifier_version = hash(bundle.terms,bundle.codes,bundle.reverse)
    bundle.tokenizer_version = hash(bundle.tokenizer.serialization,bundle.rows,bundle.lex_vocab)
    bundle.compatibility_record = (bundle.model_version,bundle.identifier_version,
                                    bundle.tokenizer_version,bundle.corpus_version)
    return bundle

CHECK_BUNDLE(bundle):
    current = (hash(bundle.joint.parameters,bundle.joint.config),
               hash(bundle.terms,bundle.codes,bundle.reverse),
               hash(bundle.tokenizer.serialization,bundle.rows,bundle.lex_vocab),
               bundle.corpus_version)
    assert current == bundle.compatibility_record
    assert bundle.tokenizer.serialization == bundle.joint.tokenizer.serialization
    table_rows = number_of_rows(bundle.joint.shared_embedding)
    assert table_rows == bundle.joint.config.vocab_size
    assert len(bundle.tokenizer) <= table_rows  # query tokenizer can omit numeric code tokens
    assert all(0 <= token < table_rows for token in bundle.lex_vocab)
    assert set(bundle.terms.keys()) == set(bundle.codes.keys())
    for d,c in bundle.codes.items():
        assert d in bundle.reverse[c]
        for i,token in enumerate(c):
            position_rows = {row for (position,local),row in bundle.rows.items() if position == i}
            assert token in position_rows and 0 <= token < table_rows
    return True

@NO_GRAD
PLAN(model, query, terms, n):
    assert n > 0
    h = FORWARD(model,[query],LEXICAL,TRAIN=False)[0]
    scored = []
    for d in sorted(terms.keys()):
        p = sum(h[v] for v in terms[d])
        assert finite(p)
        scored.append((d,p))
    return first_min(n,len(scored))(sort(scored,key=(-p,d)))

PREFIX_TABLE(plan, codes):
    children = empty_map_of_sets(); bonus = {}; planned_by_code = empty_map_of_lists()
    for d,p in plan:
        c = codes[d]
        planned_by_code[c].append((d,p))
        for i in range(len(c)):
            parent = c[:i]; child = c[:i+1]
            children[parent].add(c[i])
            bonus[child] = max(bonus.get(child,-infinity), p)
    return children, bonus, planned_by_code

@NO_GRAD
DECODE_PLAN(model, query, plan, codes, reverse, B, K, output_policy):
    assert B > 0 and K > 0 and all_codes_have_same_length(codes)
    if plan is empty: return []
    L = len(codes[plan[0][0]])
    assert L > 0
    children, bonus, grouped = PREFIX_TABLE(plan,codes)
    beam = [(prefix=(), raw=0)]
    for i in range(L):
        candidates = []
        for prefix,raw in beam:
            _, S = FORWARD(model,[query],UNIFIED,prefix=prefix,TRAIN=False)
            hnext = S[0,-1,:]
            for token in sorted(children.get(prefix,empty_set)):
                child = prefix + (token,)
                next_raw = raw + dot(E[token],hnext)
                guided = next_raw + bonus[child]
                assert finite(next_raw,guided)
                candidates.append((child,next_raw,guided))
        if candidates is empty: return []
        selected = first_min(B,len(candidates))(sort(candidates,key=(-guided,child)))
        beam = [(child,next_raw) for child,next_raw,guided in selected]
    output = {}
    for c,raw in beam:
        if output_policy == RELEASE_GROUP:
            group_bonus = max(p for d,p in grouped[c])
            for d in reverse[c]: output[d] = raw + group_bonus
        elif output_policy == CANDIDATE_DOC:
            for d,p in grouped[c]: output[d] = raw + p
        else: fail("output policy required")
    return first_min(K,len(output))(sort(output.items(),key=(-score,original_doc_id)))

RETRIEVE(bundle,query,n=1000,B=100,K=10,output_policy=RELEASE_GROUP):
    assert CHECK_BUNDLE(bundle)
    plan = PLAN(bundle.joint,query,bundle.terms,n)
    return DECODE_PLAN(bundle.joint,query,plan,bundle.codes,bundle.reverse,B,K,output_policy)
```

Hashes use a recorded canonical serialization, not object addresses. Stamping binds an intentionally assembled model and its fixed artifacts; it does not prove that a mismatched collection was trained together. `CHECK_BUNDLE` detects subsequent substitution and validates row/mapping compatibility. The release's merge script saves the original query tokenizer while retaining the expanded model table; the separate numeric code-row map therefore belongs in the contract. Do not require query-tokenizer length to equal model-row count. The constructor above retains its expanded tokenizer; preserve the query tokenization policy when loading released artifacts. A deployment can check an immutable bundle once at loading instead of hashing its index for every query. Recheck after conversion or retraining. This portable bookkeeping is excluded from the paper's latency figures.

The default release creates its trie from the top-$n$ plan, but expands final codes through the **global** reverse mapping. If an unplanned document shares a full code with a planned document, it can therefore reappear and inherit the group's highest lexical score. Do not infer a strict document-level recall ceiling from $n$ without checking code uniqueness or enforcing `CANDIDATE_DOC`. The code-level support ceiling still holds. [S2, `lexical_tmp_rescore_decode_doc`, `get_qid_smtid_scores`, `BatchPrefixerForLexInc`]

There is no end-of-sequence score in this fixed-length code search. Avoid importing a generic beam-search length penalty, full-vocabulary log softmax, or local renormalization. The source's final score handling undoes its beam scorer's length normalization and then adds the planning score once. For a variable-length extension, define stopping and scoring anew; the fixed-length equivalence no longer follows automatically.

### Hand checks that expose implementation differences

These are analytical traces, not executed model tests.

* **Residual versus product quantization.** For a two-dimensional document vector $(3,2)$, a selected first centroid $(2,1)$ leaves $(1,1)$ for the next full-dimensional stage. The second code row initializes a two-dimensional embedding. Splitting the input into two one-dimensional subvectors would create incompatible codebook semantics and could not initialize the same decoder rows.
* **One fresh prior per depth.** Suppose retained prefixes have raw scores $2$ and $5$, planning maxima $10$ and $6$, and next raw increments $0$ and $2$. First guided scores are $12$ and $11$; the next guided scores are $12$ and $13$. Carrying the guided score as the raw state instead produces $22$ and $19$ and reverses the second decision. Procedure D carries the raw state into the next call.
* **Collision through the output caller.** Documents `a` and `b` share a complete code; only `a` is in the plan with score $4$. If its raw code score is $3$, `RELEASE_GROUP` returns both with score $7$. `CANDIDATE_DOC` returns only `a`. This difference occurs after identical beam selection.
* **Separate training objectives.** If lexical and full-sequence margins are $0$ and $2$ with teacher margin $1$, their separate squared errors sum to $2$. A single error on their sum is $1$ and gives a different lexical gradient. Intermediate prefix losses add further terms, so they cannot be hidden in a final summed-score loss.
* **Sparsity reduction.** With one positive weight $2$ and one negative weight $0$, the mean of their separately squared batch means is $2$. Pooling the two rows before the square gives $1$. The coefficient in Procedure C multiplies the former.
* **Identical early codes.** If a positive and negative have the same first four symbols, deterministic evaluation gives identical four-symbol scores. Their margin is zero even when the teacher margin is positive; equal paths cannot learn a nonzero difference from that prefix term. Inspect shared-prefix frequency rather than diagnosing every persistent prefix loss as an optimizer failure.

## Use and adapt the method

Use PAG when the task retrieves identifiable corpus objects, relevance supervision or teacher scores are available, document-side preprocessing can be amortized, and compact learned identifiers offer a useful storage tradeoff. A legal-text or product-search transfer is plausible, but its tokenizer coverage, lexical expansions, teacher relevance, and query distribution must be checked. A rapidly changing corpus can be encoded with frozen artifacts, but a new code combination has not thereby acquired learned decoder semantics; measure candidate support and search recall separately.

It is an invalid direct mapping to generate arbitrary answer text: the output symbols are document identifiers, the trie controls valid corpus membership, and the objective distills retrieval margins. Likewise, a multilingual query against an English tokenizer/index is not automatically a multilingual retriever. Translation or planner adaptation introduces a distinct learned component and error source. [S5, §5.3]

### Choose modifications by the affected state

| Modification | Weights, initialization, and first learning behavior | Coupled training and diagnostic comparison |
|---|---|---|
| Change $B$, $n$, or $K$ | No weights change. $n$ changes allowed code paths, $B$ changes retained prefixes, and $K$ only truncates final documents. | No retraining is necessary to evaluate the change. Compare candidate recall, surviving relevant codes, and final ranking at matched total latency. A larger $B$ cannot repair absent code support. |
| Change $m$ | Recompute fixed term sets from the frozen sparse precursor. Keep model weights initially, but query scores change immediately because the gather sum changes. | First gradients in set/joint retraining reach query states and selected output rows; term IDs remain detached. Restart optimizer state if changing the training objective. Compare unchanged-recipe transfer with short joint adaptation and a matched-budget retuned baseline. |
| Shorten sequential codes | Keep prefix code rows and weights, truncate the document mapping, and rebuild reverse/prefix maps. More collisions appear; the output policy becomes more consequential. | The inherited prefix score is preserved for an unpadded, identical decoder input in evaluation mode, but full-document retrieval is not. Replace the old prefix targets and their fractions explicitly; changing the final target to full teacher margin creates a new objective. Retrain with a fresh schedule and report collision groups separately. |
| Add code positions or change $V$ | Rebuild or extend residual codebooks, allocate distinct rows, and initialize them from centroids. Existing rows need semantic compatibility to be reused. | New rows affect the first forward score and receive output/input gradients immediately. Use generated-query pretraining before prefix/joint training; compare stable pretrained-row update sizes and new-row learning. Centroid initialization is not function-preserving. |
| Replace or augment the planner | Preserve sequential weights and corpus codes. A changed candidate set or bonus alters search immediately. Procedure E gives a bounded query-variant intervention. | Inference-only changes require no optimizer. Learning a new planner while sharing the backbone can also change sequential states; isolate it or explicitly train/evaluate both branches. |

The reported peak rates are recipe values, not a scaling law. For a new jointly trained model, choose candidate rates using stability and held-out ranking under a fixed budget; examine lexical and sequential margin scales separately. Warmup and duration must use optimizer updates, while the released sparse regularizer has its own call clock. Reinitialize the schedule after merging rather than inheriting one branch's elapsed decay. Large codebook or $m$ changes can shift score scales enough that an unchanged learning rate and loss balance are no longer a fair test of the architecture.

### Procedure E — a concrete planner robustness experiment

This is an unvalidated engineering proposal, not an original PAG component. Inputs are the original query and one externally supplied normalized variant that is intended to preserve meaning. The variant provider and its quality are explicit dependencies. Keep the original query for sequential decoding. Allocate a total candidate budget between both plans, recompute one consistent per-document bonus, and use the same final code-to-document policy in every comparison. No training or new parameters are required.

```text
@NO_GRAD
RETRIEVE_WITH_VARIANT(bundle,q,variant,n,B,K,rho):
    assert 0 <= rho <= 1 and n > 0
    if variant is missing or rho == 0:
        return RETRIEVE(bundle,q,n,B,K,output_policy=CANDIDATE_DOC)
    n_variant = floor(rho*n); n_original = n - n_variant
    h0 = FORWARD(bundle.joint,[q],LEXICAL,TRAIN=False)[0]
    h1 = FORWARD(bundle.joint,[variant],LEXICAL,TRAIN=False)[0]
    score0 = {}; score1 = {}
    for d in bundle.terms.keys():
        score0[d] = sum(h0[v] for v in bundle.terms[d])
        score1[d] = sum(h1[v] for v in bundle.terms[d])
    ranked0 = sort(score0.keys(),key=(-score0[d],d))
    ranked1 = sort(score1.keys(),key=(-score1[d],d))
    chosen = set(ranked0[:n_original]) union set(ranked1[:n_variant])
    for d in ranked0:  # fill duplicate slots without exceeding the total budget
        if len(chosen) >= min(n,len(ranked0)): break
        chosen.add(d)
    plan = [(d,max(score0[d],score1[d])) for d in sorted(chosen)]
    assert all(finite(p) for d,p in plan)
    return DECODE_PLAN(bundle.joint,q,plan,bundle.codes,bundle.reverse,B,K,CANDIDATE_DOC)
```

Compare original-plan retrieval, variant-only retrieval, and the union at the same $n$ and $B$, counting the extra query encoding and planning work. To separate membership from score calibration, also decode the union using only `score0[d]` as its bonus. A maximum over two plans favors documents that match either query, so a meaning-changing variant can hurt precision. Reject the modification if gains disappear after latency matching or if candidate coverage rises while final ranking degrades. A clean-query plan available only in an evaluation pair is a diagnostic oracle, not a deployable variant generator.

For a small caller trace, let $n=2$ and $\rho=0.5$. Original-query document scores are $a:3,b:2,c:1$, while variant scores are $a:0,b:4,c:5$. The union contains $a,c$, with bonuses $3,5$; document $b$ is unreachable despite ranking second in both separate lists. If both codes survive and original-query sequential scores are $2,-1$, the final scores are $a:5,c:4$. The final winner follows the original decoder plus the combined plan, not the variant planner alone. This entire path has no training gradient.

### Procedure F — change identifier budgets without silently changing their meaning

This implements the two compactness changes in the adaptation table: a new lexical set size and a shorter sequential code. Inputs are a trained bundle, the identical corpus, desired budgets, and an optional supervised adaptation pool with the schema from Procedure C. Changing the lexical set size also requires the frozen sparse-construction checkpoint. A shorter code reuses existing prefix symbols; it does not refit a quantizer or relabel those symbols. The proposed prefix target fractions below are explicit trial settings, not measured optima. The portable decoder must support the new length rather than retain the release's hardcoded length assertions.

```text
ADAPT_BUDGETS(bundle,corpus,new_m,new_L,adapt_pool=None,adapt_recipe=None):
    old_L = length(any_value(bundle.codes))
    assert 1 <= new_L <= old_L and 1 <= new_m <= len(lex_vocab)
    assert corpus.version == bundle.corpus_version
    out = copy(bundle)
    with NO_GRAD:
        for d in sorted(corpus.original_ids):
            if new_m != len(bundle.terms[d]):
                assert bundle.construction.sparse_model is present
                w = FORWARD(bundle.construction.sparse_model,[corpus[d]],LEXICAL,TRAIN=False)[0]
                out.terms[d] = sort(lex_vocab,key=(-w[v],v))[:new_m]
            out.codes[d] = bundle.codes[d][:new_L]
        out.reverse = empty_map_of_lists()
        for d in sorted(corpus.original_ids): out.reverse[out.codes[d]].append(d)
    # Retain all parameter rows and their values; removed positions simply cease to be targets.
    if adapt_pool is not None:
        assert adapt_recipe is present and adapt_recipe.total_updates > 0
        J = sorted(set({max(1,floor(new_L/2)),new_L}))
        trial_recipe = copy(adapt_recipe)
        trial_recipe.prefix_targets = [(j,j/new_L) for j in J]
        out.joint = TRAIN_STAGE(out.joint,JOINT,corpus,adapt_pool,None,out.terms,out.codes,trial_recipe)
        # All shared parameters remain trainable; no integer-code or term-selection gradient.
    assert every original ID occurs once in out.codes and in its reverse-map group
    return STAMP_BUNDLE(out)

COMPARE_BUDGETS(bundle,corpus,held_out_queries,new_m,new_L,adapt_pool,adapt_recipe,n,B,K):
    direct = ADAPT_BUDGETS(bundle,corpus,new_m,new_L)
    trained = ADAPT_BUDGETS(bundle,corpus,new_m,new_L,adapt_pool,adapt_recipe)
    runs = {}
    for name,model_bundle in [("original",bundle),("direct",direct),("adapted",trained)]:
        runs[name] = {q.id:RETRIEVE(model_bundle,q.text,n,B,K,CANDIDATE_DOC)
                      for q in held_out_queries}
    return runs  # score against held-out document judgments; include adaptation/search cost
```

No optimizer state is reused for the adaptation call. Keeping the old parameters preserves the surviving prefix computation under identical inputs in evaluation mode; it does not preserve the old full-code score, collision structure, lexical score, or final ranking. A changed term gather changes which query/output rows receive set-loss gradients. Shorter-code supervision changes the required final margin; early shared rows can update on the first nonzero-rate step, while removed-position rows are retained only for compatibility and may still be affected by configured weight decay. Use a warmup and decay schedule fitted to the adaptation budget, then compare with an original-budget model receiving the same extra tuning effort. The three returned runs separate immediate conversion from adaptation, but they do not by themselves prove a causal capacity explanation.

For a boundary trace, let old term sets be $t_a=\{u,v\}$ and $t_b=\{u,w\}$, with query weights $h_q[u]=1,h_q[v]=3,h_q[w]=0$. Suppose the frozen sparse constructor ranks $u$ first for both documents. Reducing $m$ from two to one makes both planning scores $1$, instead of $4$ and $1$. If their codes $(r,s)$ and $(r,t)$ are also shortened to $(r)$, the reverse map must retain both original IDs. With raw prefix score $2$, `CANDIDATE_DOC` returns both at score $3$ and resolves the tie by ID. Under a diagnostic forward with dropout disabled, both lexical and new full-prefix margins are identically zero; a nonzero teacher margin cannot create document discrimination through either now-identical representation. Optional adaptation does not restore information that this conversion removed.

## Specific limits and candidate improvements

| Concrete limit | Implementable response and rejection condition |
|---|---|
| Hard candidate support couples planning errors to reachable codes. | Increase $n$ or use Procedure E at fixed resource budgets; inspect relevant-code coverage before blaming the beam. A full-trie zero-bonus fallback is another search algorithm, requiring its own cost and score-scale evaluation. |
| Full-code collisions erase distinctions in the sequential branch and can expand final output outside the plan. | Use `CANDIDATE_DOC` to preserve each planned document's lexical score; log group sizes. If these distinctions remain insufficient, extend/rebuild codes and retrain. Reject a code extension that only increases latency without useful discrimination. |
| Fixed unweighted term sets discard document strength and can include zero-weight selections. | Retain explicit document weights or variable-length positive-only sets as a new representation; add a mask and change the score to a weighted gather. This requires re-deriving the set/joint objective and matching storage. A stronger weighted sparse precursor already provides a relevant baseline. |
| Prefix ranking cannot separate documents with an identical supervised prefix. | Track the fraction of teacher pairs indistinguishable at each supervised depth. Move supervision to separating depths or rebuild identifiers; compare with unchanged-code, unchanged-budget training. Lower training loss alone does not prove better retrieval. |
| A unified backbone can trade lexical quality for sequential quality. | Inspect the separately trained set model and the unified planner independently, as Table 2 does. A planner-only adapter needs an explicit parameter partition; otherwise “planner adaptation” may also move sequential states. |
| Index compression does not remove expensive training and full-corpus planning. | Account for two branch pretraining paths, teacher scoring, negative mining, document encoding, quantizer fitting, generated queries, and joint training. Profile the all-document gather separately from the neural query pass. |

For $N$ documents, stored term IDs cost $O(Nm)$ and code IDs cost $O(NL)$, in addition to model parameters and auxiliary mappings. Query lexical projection costs approximately $O(T|V_T|D)$; a direct planner gathers $Nm$ weights before top-$n$ selection. The query-specific prefix table costs at most $O(nL)$ entries. Sequential decoding performs $L$ beam expansions with model-dependent attention/cache costs and vocabulary projection. Procedure D's full-prefix recomputation is pedagogical; the release caches states. Streaming document-score chunks can retain only top-$n$ candidates without materializing every score, while preserving the original IDs and a consistent tie policy.

## Remaining gaps and sources

The supplied paper and code support the core algorithm, but the inspected launchers and available artifacts do not establish one exact end-to-end historical training run. Unknown or inconsistent details include some negative-pool provenance, quantizer version/configuration, stage durations, and runtime library defaults. Those gaps limit score reproduction, not the implementation of the scoring and update rules given here. The portable quantizer and decoder padding policy are explicitly different choices. No performance benefit is asserted for Procedure E or the collision-policy change.

* **S1 — supplied primary paper.** Zeng, Luo, and Zamani, *Planning Ahead in Generative Retrieval: Guiding Autoregressive Generation through Simultaneous Decoding*, SIGIR 2024, pp. 469–480. [DOI](https://doi.org/10.1145/3626772.3657746), [arXiv v1](https://arxiv.org/abs/2404.14600). PDF SHA-256: `b5a5bf060e087d7a86512d748eb9452e6fc4dc1bde888b3ba2a750bd2a5b4726`.
* **S2 — official implementation.** [HansiZeng/PAG, pinned revision](https://github.com/HansiZeng/PAG/tree/49802454fb157fc659c1c6c42bb2d940a9f6bc1b). Consult `t5_pretrainer/modeling/t5_generative_retriever.py`, `modeling/t5_term_encoder.py`, `tasks/generation.py`, `utils/prefixer.py`, `evaluate.py`, `tasks/evaluator.py`, `dataset/data_collator.py`, `full_preprocess/merge_model_weights.py`, `preprocess/change_customized_embed_layer.py`, and `tasks/splade_trainer.py`.
* **S3 — predecessor.** Zeng et al., [*Scalable and Effective Generative Information Retrieval*](https://arxiv.org/html/2311.09134v1), WWW 2024, §§2–3. Relevance-based codes and prefix-oriented training predate PAG.
* **S4 — lexical foundation.** Formal et al., [*SPLADE v2*](https://arxiv.org/html/2109.10086), 2021, §§3.1–3.4. Vocabulary expansion, maximum pooling, sparsity, and distillation are inherited ingredients.
* **S5 — later evaluation.** Mekonnen et al., [*Lost in Decoding?*, v1](https://arxiv.org/html/2604.23396v1), SIGIR 2026, §§3.4, 4–5. Use its diagnostics with the correction below; its zero-bonus-outside-plan description does not override the original release's candidate-trie implementation.
* **S6 — corrected later evidence.** [Author reproduction repository, revision `f3446a6`](https://github.com/kidist-amde/lost-in-decoding/blob/f3446a67709f1829735d4d889a2975e00ce828af/README.md), “Correction to RQ2 (Robustness)” and corrected table. Checked 18 November 2026. The correction aligns decoding paths and is not yet incorporated into the inspected arXiv version.

## Review status

Acceptance concerns technical documentation, source fidelity, and implementability. It does not certify a trained model, benchmark reproduction, or the benefit of proposed adaptations.
