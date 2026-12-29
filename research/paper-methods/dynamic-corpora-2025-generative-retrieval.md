# Generative retrieval over dynamic corpora and Multi-Docid Generative Retrieval

## Conclusion and scope

An unchanged identifier generator can retrieve a newly added document if an external index connects that document to identifiers the generator already knows. Multi-Docid Generative Retrieval (MDGR) makes that connection by assigning several product-quantized chunk codes to each document and restricting new chunks to complete codes observed in the initial corpus. Retrieval therefore ends with a many-to-many code-to-document lookup and document scoring. Returning the generated codes alone does not implement this method.

Zhang et al., *Replication and Exploration of Generative Retrieval over Dynamic Corpora*, SIGIR 2025, combines a comparative evaluation with this design. The supplied ten-page manuscript contains the full paper and references, without an appendix. The main setting freezes retrieval parameters after initial training and adds documents to an external index. Its strongest conclusion is conditional: text-substring approaches generalize well in the reported random corpus partitions, while MDGR improves the numeric-code alternatives at a reported efficiency cost below SEAL. This does not establish that all textual identifiers generalize well or that the decoder learns new document semantics without training. [S1, §§2–6]

The official release contains useful baseline preparation, training and evaluation code, but an MDGR-specific entry point was not recovered from the pinned tree or targeted searches. Two consequential details remain underspecified: how a new chunk chooses among complete old codes, and whether the coverage term counts all codes in a candidate document or only codes generated for the current query. This report implements an explicit distance-based reconstruction and both coverage interpretations. It does not invent an author choice or claim to reproduce the historical MDGR scores. No model, indexing job, simulation or benchmark was run.

## Method coverage

| Part | Treatment |
| --- | --- |
| Initial and arriving corpus/query cohorts | Reconstructed with immutable document identities, explicit query ownership and separate metric denominators. |
| BM25, Dense Passage Retrieval (DPR) and its hard-negative variant (DPR-HN), DSI-SE, Ultron-PQ/URL, NCI, GenRET, SEAL, MINDER and LTRGR | Comparative evidence and distinct controls are retained. Their complete internal implementations are outside this MDGR-focused report. |
| Product quantization and text-to-code training | Inherited foundations; necessary code construction, symbol layout, target formation, gradients and update state are specified. |
| Multiple chunk codes and constrained expansion | Core MDGR changes; complete-code restriction, postings and index lifecycle are explicit. |
| Beam generation and code-to-document ranking | Full caller through original document keys; duplicate chunk codes, shared codes, missing candidates and score ties are handled. |
| Coverage, granularity, alphabet size, unconstrained expansion and incremental training controls | Independently selectable experiments. They are not merged into one presumed causal explanation. |
| Replay-based continual training | Reported comparison only. The paper does not supply enough details to claim a reconstruction of its exact DSI++-inspired training recipe. |

## Construction and development

Let $D_0$ be the initial corpus and $D_1,\ldots,D_5$ disjoint arriving sets. Define the cumulative corpus $C_o=\bigcup_{i=0}^{o}D_i$; the paper sometimes labels an expanded index by the newest set rather than a cumulative symbol. It initially selects half the documents and divides the rest into five equal additions. Queries targeting $D_0$ supply initial training and held-out evaluation; arriving queries are evaluated without updating the model. Random partitions test unseen membership under a largely shared source distribution, not a chronological shift in facts, language or user intent. [S1, §§2.2, 3.1]

For a chunk embedding $x\in\mathbb R^H$, product quantization (PQ) splits its dimensions into $m$ disjoint subvectors. Subspace $j$ has centroids $c_{j,a}$ for $a\in\{0,\ldots,k-1\}$. Ordinary assignment is

$$
z_j(x)=\arg\min_a\|x^{(j)}-c_{j,a}\|_2^2.
$$

The resulting tuple $z(x)$ has length $m$. The paper uses $m=4$, $k=1024$, a frozen Bidirectional Encoder Representations from Transformers (BERT-base) chunk encoder, 256-token windows and a stride of 128 for MDGR. These are published settings, not mathematical necessities. PQ is fitted on initial chunks and then frozen. Let $S_0$ be the set of complete tuples assigned to initial chunks. Knowing every individual centroid does not imply that a new combination belongs to $S_0$. [S1, §§6.1, 6.3]

The paper requires new chunks to use codes in $S_0$ without specifying the assignment algorithm. This report's portable choice is

$$
z^*(x)=\arg\min_{z\in S_0}\sum_{j=0}^{m-1}\|x^{(j)}-c_{j,z_j}\|_2^2,
$$

with lexicographic ties. It is exact nearest reconstruction among observed complete tuples. It is not equivalent to independent subspace assignment, nearest original chunk embedding, or greedy traversal of a code trie. Those alternatives may have different semantics and costs. The chosen distance is an implementation assumption, not a recovered author detail.

For each original document $d$, store a set $Z_d$ of its chunk codes and postings $I_z=\{d:z\in Z_d\}$. Codes intentionally cease to be unique document addresses: a document can have several codes, and a code can retrieve several documents. Repeated chunks with the same code contribute only once to $Z_d$. For query $q$, the decoder produces ordered distinct codes $Z_q=(z_1,\ldots,z_b)$, and the candidate documents are $\bigcup_{z\in Z_q}I_z$.

The reciprocal-rank part of Equation 8 is well defined only for generated codes present in the document. Write $M_d=Z_d\cap Z_q$ and

$$
s(d,q)=\operatorname{coverage}(d,q)+\beta\sum_{z\in M_d}\frac{1}{\operatorname{rank}_q(z)}.
$$

The paper's prose calls coverage the number of distinct codes in the document. A literal interpretation uses $|Z_d|$; a query-matched interpretation uses $|M_d|$. Both are implemented below and require an explicit configuration choice. The literal version gives a query-independent advantage to candidates with more distinct codes. Neither version counts chunk frequency, sums token probabilities directly, or replaces the reciprocal-rank sum with only the best rank. The paper does not report a value for $\beta$. [S1, §6.2, Eq. 8]

Ultron already combines PQ identifiers, a Text-to-Text Transfer Transformer (T5) encoder-decoder and text-to-code objectives. SEAL already permits many textual identifiers per document and aggregates their evidence after a compressed substring-index lookup. MDGR combines chunk-level numeric codes, restriction to old complete codes and a rank/coverage aggregation. Its originality should not be attributed to PQ, chunking, multiple identifiers, or teacher forcing individually. [S3, methodology; S4, introduction and index description]

Earlier DynamicIR work distinguishes index-only from training-based updates on temporally partitioned StreamingQA and tests timestamp-related bias. It provides a contrasting evaluation condition for this paper's random additions. A later synthetic study of SEAL and MINDER shows that adding documents sharing plausible identifiers can damage final ranking even when generated identifiers remain valid; changing decoding mitigates but does not remove that ambiguity. This supports checking code collisions and posting competition in MDGR. It does not establish MDGR's performance on that later benchmark. [S5, §§3–5; S6, §§6–8]

## What the diagrams establish

The supplied paper has three result figures and no architecture or algorithm diagram. The author viewed PDF pages 6–9, including all three figures, Equation 8 and the MDGR configuration/table. The pipeline above is a reconstruction from those sources, not an unseen architecture figure.

| Figure | Actual comparison and interpretation |
| --- | --- |
| 1, page 6 | Initial Document Bias Index (IDBI) across five additions, in separate old-query and new-query panels. Title and URL curves can exceed numeric-code curves; the figure does not support treating all text identifiers as uniformly unbiased. No variability bands are shown. |
| 2, page 7 | New-document Hit@10 for n-grams, sentences, paragraphs and titles. This compares representation granularity and its associated retrieval procedures. It is not a same-code-count intervention that isolates granularity alone. |
| 3, page 8 | Ultron-PQ alphabet sizes 64, 256, 1024, 4096 and 8192 at fixed four-subspace length. New-cohort results peak around 1024 in this experiment; the relationship is not monotonic. The vertical axis starts at 0.4. This is not the MDGR ablation curve in Table 6. |

## Evidence and possible causes

On Natural Questions, Table 2 reports mean arrival-cohort Hit@10 of 0.799 for LTRGR, 0.732 for SEAL, 0.632 for DPR-HN and 0.378 for GenRET. On MS MARCO the corresponding values are 0.600, 0.586, 0.640 and 0.388. Thus the broad textual-identifier advantage over numeric models is compatible with a stronger dense baseline outperforming the textual models on the second dataset. Different starting checkpoints, task construction, representations and training recipes remain part of these method-level comparisons. [S1, Tables 1–2]

Table 6 gives MDGR new-cohort Hit@10 values of 0.717 down to 0.633 over five NQ additions, compared with SEAL's 0.744 down to 0.725. Removing constrained expansion produces 0.447 down to 0.356; removing multiple codes produces 0.523 down to 0.473. The small-alphabet and oversized-alphabet variants are additional controls, not substitutes for either ablation. These observations support the combined design in that setup. They do not uniquely identify pretrained semantic familiarity as the cause: changed collisions, supported code combinations, amount of supervision per symbol, candidate-set sizes and document-length bias can also matter. [S1, Table 6]

The semantic-familiarity quantity in Equation 6 is a hypothesis about identifier likelihood under a pretrained language model. The reported IDBI is a separate output-composition statistic; it is not a direct measurement of that likelihood or a causal test of pretraining alignment. Frozen numeric symbols can acquire meaning during initial training, and newly added documents can reuse that meaning through postings without new parameter learning. Conversely, a larger vocabulary can create poorly estimated symbols. These distinctions explain why “larger alphabet,” “more textual,” and “more fine-grained” are not universal prescriptions.

Two numerical claims need correction when reusing the paper. Table 5 lists 53,544 distinct n-gram words, 5,736 title words and 17,195 URL words: approximately $9.33$ and $3.11$ times, not a general 10–100-fold increase. Words used across a corpus, decoder vocabulary rows, code combinations and representation dimension are different quantities. Table 7's SEAL/MDGR latency ratios are $619/241\approx2.57$ at cutoff 10 and $778/320\approx2.43$ at cutoff 100, not the accompanying 3.6-fold statement. Its reported 886 MB for MDGR and 2,200 MB for SEAL lack enough accounting detail to infer total deployment memory for a new corpus. [S1, Tables 5, 7; arithmetic]

### Interpret the evaluation metrics correctly

Let $P_{o,i}$ be Hit@10 on fixed held-out queries for cohort $D_i$, searching cumulative corpus $C_o$. The paper reports

$$
F_n=\frac1n\sum_{o=1}^n\max(P_{0,0}-P_{o,0},0),\qquad
GA_n=\frac1n\sum_{o=1}^nP_{o,o}.
$$

$F_n$ is average clipped degradation of the original-query score. With frozen parameters it measures competition or index/search effects, not parameter forgetting. Improvements are clipped and do not offset declines. $GA_n$ gives equal weight to arrival cohorts at their own arrival; it is neither the score of every new query against the final corpus nor an average weighted by query count. Both additional evaluations can be useful but must receive different labels. [S1, §§2.2–2.3]

For a full list of $K$ distinct retrieved documents, the paper defines

$$
f_o=\frac{|D_0|}{|C_o|},\qquad
\operatorname{IDBI}=\frac{R_{\mathrm{old}}-Kf_o}{K-Kf_o}.
$$

The formula can be negative, with range $[-f_o/(1-f_o),1]$ when $0\leq f_o<1$; the text's claimed $[0,1]$ range needs an additional clipping or domain restriction that is not stated. At the initial index $f_o=1$, it is undefined. With a half-old corpus and a top-ten list containing no old documents, it equals $-1$. Do not silently clip that value. A uniform-corpus null also need not match relevance for old-only or new-only query cohorts. Report the query cohort, observed old fraction and actual retrieval quality alongside IDBI; high old-document retrieval on old-target queries need not be undesirable. [S1, Eq. 7; deduction]

### What the official release actually supplies

The inspected repository is `zhangzhen-research/dynamicGR` at commit `a5872cd17c44b29c3b79f1a5ad65134613106913`. The supplied PDF directly links this repository. Searches for `MDGR` returned no code; `coverage` hits concern SEAL/MINDER, and constrained operations concern their decoding or GenRET clustering. The code evidence below is bounded to inspected baseline paths; it is not proof that no MDGR implementation exists elsewhere. [S2]

| Inspected code | Consequential distinction |
| --- | --- |
| Ultron `get_docids.py:product_quantization_docid` and `get_docids_pre.py` | Fit PQ once, reuse it for additions, and offset subspace tokens. The offset is hard-coded to 256, with defaults of 24 subspaces. Changing only the cluster argument to 1024 overlaps token ranges; it does not implement the MDGR token layout. Independent `pq.encode` can create previously unseen complete combinations. |
| Ultron `get_corpus_vectors.py` | Uses a GTR-T5 sentence encoder, not the MDGR paragraph's BERT-base encoder. Its vectors cannot certify the MDGR representation or pooling choice. |
| `runT5.py:load_encoded_docid`, `evaluate_beamsearch` | The map allows several documents per code, but collisions are randomly shuffled and appended. This is not MDGR's coverage/reciprocal-rank aggregation. A missing-code fallback inserts a sentinel document; the reconstruction below fails the invalid mapping instead. |
| `T5ForPretrain.forward`, `pretrain_dataset.add_padding` | Teacher forcing and cross entropy are present. The baseline pads targets with token zero while the loss ignores only index minus 100; a shortened target can therefore train padding unless its mask/labels are changed. The tutorial uses fixed complete numeric targets. |
| Ultron `readme.md`, `runT5.py:fit`, `starter_script/config.json` | Baseline examples use a learning rate of $10^{-3}$, a 24-token target and other stage defaults. These must not replace MDGR's reported $10^{-5}$, four-code recipe. `fit` saves model weights alone, not a complete optimizer/random-state resume. |
| `prepare_data/gen_t5_train_data.py` | The inspected baseline takes the last 1,000 initial query rows for evaluation and caps arriving evaluation at 1,000 with explicit document-index ranges. This does not recover a general multi-positive-query partition or every experiment's split. |
| `evaluate.py:recall` | Returns one when any relevant document occurs. The label `R@10` in that path is Hit@10, not the fraction of all relevant documents recovered. |

## Implement the method

### Contracts and implementation choices

All algorithms below are original pseudocode. Standard primitives are tokenization, a pretrained encoder/decoder forward pass, k-means, differentiation, AdamW, vector operations, sorting, random sampling, and atomic publication of an immutable snapshot. Method-specific code assignment, index construction, target selection, beam traversal, document aggregation and metrics are expanded locally. Every document keeps an immutable `doc_key`; a code is a tuple, never a replacement for that key.

The chunk encoder has a fixed tokenizer and checkpoint. This reconstruction mean-pools real content-token states, excluding padding and structural tokens, in evaluation mode. Empty content is rejected with a recorded reason. This is a declared pooling choice because the MDGR paper does not specify it. The embedding width `H` must be divisible by `m`. All embeddings, centroids, logits and learned parameters must be finite. All tie-breaking uses a stable integer code order, then `doc_key` order.

The retriever is a T5-like text encoder and causal decoder. `forward(source_ids, source_mask, decoder_ids, theta)` returns unnormalized logits for each decoder position over the complete vocabulary. The first decoder input is the pretrained decoder-start token. This reconstruction predicts exactly `m` numeric tokens, without an implicit end-of-sequence score or length penalty. Training and retrieval use the same fixed-length convention. An end-token implementation is possible, but must add its loss and its final probability consistently; it is not a harmless wrapper change.

### 1. Create document cohorts without silently sharing evaluation queries

`initial_query_split[qid]` is a frozen assignment to TRAIN, DEV or TEST for initial-cohort queries. Its creation uses only initial queries and is stored separately. Canonical query IDs group duplicate query rows; relevance sets are merged before this procedure. Cross-cohort multi-positive queries are retained in an exclusion record rather than entering both training and unseen evaluation. This is a conservative tutorial policy; the original policy is not recovered.

```text
PREPARE_COHORTS(doc_keys, qrels, initial_query_split, rng):
    require unique(doc_keys) and all qrels document keys exist
    N = size(doc_keys)
    shuffled = random_permutation(sorted(doc_keys), rng)
    boundaries = [0, floor(0.5*N), floor(0.6*N), floor(0.7*N),
                  floor(0.8*N), floor(0.9*N), N]
    for cohort in 0 .. 5:
        D[cohort] = set(shuffled[boundaries[cohort]:boundaries[cohort+1]])
        for key in D[cohort]: owner[key] = cohort
    train = {}; dev = {}; Q = [empty query map for each cohort]; excluded = {}
    for qid, positive_keys in qrels:
        if positive_keys is empty: excluded[qid] = NO_POSITIVES; continue
        groups = set(owner[key] for key in positive_keys)
        if size(groups) != 1: excluded[qid] = CROSS_COHORT_POSITIVES; continue
        cohort = the sole element of groups
        if cohort > 0: Q[cohort][qid] = positive_keys
        else:
            require qid in initial_query_split
            bucket = initial_query_split[qid]
            if bucket == TRAIN: train[qid] = positive_keys
            elif bucket == DEV: dev[qid] = positive_keys
            elif bucket == TEST: Q[0][qid] = positive_keys
            else: return INVALID_QUERY_SPLIT
    save D, owner, train, dev, Q, excluded, state(rng)
    return D, train, dev, Q, excluded
```

A query whose positive documents lie in both the initial and arriving sets is not a clean unseen-query example under this policy. Grouping only by query-document row would leak the same query into two roles. Report the excluded count; if it is substantial, design a separate overlapping-relevance evaluation rather than hiding the lost coverage. “Unseen” here means absent from initial retrieval training/indexing, not proven absent from language-model pretraining.

### 2. Build frozen chunk codes and the initial postings

```text
CHUNKS(document_tokens, window, stride):
    require window >= stride >= 1
    if length(document_tokens) == 0: return EMPTY_CONTENT
    pieces = []
    start = 0
    while start < length(document_tokens):
        end = min(start + window, length(document_tokens))
        pieces.append({start, end, tokens: document_tokens[start:end]})
        if end == length(document_tokens): break
        start += stride
    return pieces

CHUNK_VECTORS(documents, frozen_encoder, window, stride):
    rows = []
    for key, text in documents sorted by key:
        token_ids, character_offsets = tokenize_with_offsets(text, frozen_encoder.tokenizer,
                                                              add_structural_tokens=False)
        pieces = CHUNKS(token_ids, window, stride)
        if pieces is a failure: return INVALID_DOCUMENT(key, pieces)
        for chunk_id, piece in enumerate(pieces):
            piece.text = text[character_offsets[piece.start].start:
                              character_offsets[piece.end-1].end]
            h, real_content_mask = frozen_encoder(piece.tokens, evaluation_mode=True)
            x = sum(h[t] for t if real_content_mask[t]) / count(real_content_mask)
            require finite(x)
            rows.append({key, chunk_id, piece, x: detach(x)})
    return rows

FIT_INITIAL_INDEX(D0_documents, frozen_encoder, window, stride, m, k, rng):
    rows = CHUNK_VECTORS(D0_documents, frozen_encoder, window, stride)
    if rows is a failure: return rows
    require size(rows) >= k and H % m == 0
    for j in 0 .. m-1:
        C[j] = kmeans([row.x[j*H/m:(j+1)*H/m] for row in rows], k, rng)
        # Record initialization, stopping rule and deterministic empty-cluster reseeding.
    doc_codes = {key: empty set for key in D0_documents}
    for row in rows:
        for j in 0 .. m-1:
            row.code[j] = argmin_a squared_distance(row.x[j*H/m:(j+1)*H/m], C[j,a])
        doc_codes[row.key].add(tuple(row.code))
    S0 = union of all doc_codes.values
    postings = {z: empty set for z in S0}
    for key, codes in doc_codes:
        for z in codes: postings[z].add(key)
    return {C, S0, allowed_codes:copy(S0), assignment_mode:RESTRICTED,
            doc_codes, postings, rows, version: 0,
            encoder_version, tokenizer_version, window, stride, m, k}

ASSIGN_OLD_CODE(x, C, S0):
    require S0 is nonempty
    m, k, subwidth = shape(C)
    for j in 0 .. m-1:
        for a in 0 .. k-1:
            distance[j,a] = squared_distance(x[j*subwidth:(j+1)*subwidth], C[j,a])
    for z in S0: cost[z] = sum_j distance[j,z[j]]
    return lexicographically first argmin_z cost[z]

ASSIGN_FREE_CODE(x, C):
    m, k, subwidth = shape(C)
    for j in 0 .. m-1:
        z[j] = argmin_a squared_distance(x[j*subwidth:(j+1)*subwidth], C[j,a])
    return tuple(z)

FORK_ASSIGNMENT_CONTROL(initial_snapshot, assignment_mode):
    require initial_snapshot.version == 0 and assignment_mode in {RESTRICTED, FREE}
    control = independently_clone_mutable_maps_and_sets(initial_snapshot)
    control.assignment_mode = assignment_mode
    control.allowed_codes = copy(control.S0)
    return control  # Same initial centroids/codes; reuse the same trained retriever weights.

ADD_DOCUMENTS(snapshot, new_documents, frozen_encoder):
    require no new doc_key already exists in snapshot.doc_codes
    require encoder/tokenizer versions match snapshot
    rows = CHUNK_VECTORS(new_documents, frozen_encoder, snapshot.window, snapshot.stride)
    if rows is a failure: return rows without changing snapshot
    candidate = independently_clone_mutable_maps_and_sets(snapshot)
    for key in new_documents: candidate.doc_codes[key] = empty set
    for row in rows:
        if snapshot.assignment_mode == RESTRICTED:
            z = ASSIGN_OLD_CODE(row.x, snapshot.C, snapshot.S0)
        elif snapshot.assignment_mode == FREE:
            z = ASSIGN_FREE_CODE(row.x, snapshot.C)
        else: return INVALID_ASSIGNMENT_MODE without changing snapshot
        candidate.allowed_codes.add(z)
        if z not in candidate.postings: candidate.postings[z] = empty set
        candidate.doc_codes[row.key].add(z)
    for key in new_documents:
        for z in candidate.doc_codes[key]: candidate.postings[z].add(key)
    require every posting agrees with candidate.doc_codes
    require every document code belongs to candidate.allowed_codes
    require snapshot.S0 == candidate.S0 and candidate.S0 is a subset of candidate.allowed_codes
    if candidate.assignment_mode == RESTRICTED: require candidate.allowed_codes == candidate.S0
    candidate.version = snapshot.version + 1
    atomic_publish(candidate)  # Readers retain one complete snapshot per query.
    return candidate
```

The initial representation stores chunk rows for training provenance and document-level sets for retrieval. At inference the original chunk vectors can be discarded if no reranker needs them; the frozen encoder and centroids remain necessary for later additions. No gradient flows into PQ or the chunk encoder, and `ADD_DOCUMENTS` changes no optimizer or retrieval weight. In RESTRICTED mode the trie can remain fixed because `allowed_codes` stays $S_0$. The independent FREE control keeps immutable $S_0$ for provenance while extending `allowed_codes`; its trie and all consumers use that current set. An isolated copy means writes to nested sets cannot change an older reader's snapshot. Standard deep-copy or copy-on-write primitives can implement it.

**Trace.** With two one-dimensional subspaces, centroids $(0,10)$ in each and $S_0=\{(0,0),(1,1)\}$, a new vector $(1,8)$ has unconstrained code $(0,1)$, which is not allowed in RESTRICTED mode. Restricted squared distances are $65$ and $85$, so the reconstruction chooses $(0,0)$. Adding it to a posting that already contains document `A` yields `{A,B}`, not an overwrite of `A`. A second identical chunk of `B` leaves that set unchanged. In a separately forked FREE control, $(0,1)$ enters `allowed_codes` and its posting contains `B`; the trie can now generate it and either ranker can consume it. A second addition using that tuple extends the same posting while the original $S_0$ and the separate restricted snapshot remain unchanged.

### 3. Form supervision, initialize numeric symbols, and train the retriever

The paper lists chunk-context, synthetic-query and real-query objectives but does not give their mixing weights, target assignment across chunks, or full pseudo-query generator. The caller supplies frozen pseudo-query records made only from initial documents, with optional generating-chunk IDs. Before training or evaluation, join each query-ID relevance map from `PREPARE_COHORTS` to an immutable query-text map to create `{text, positive_keys}` records; reject a missing text or a reused canonical query in conflicting roles. The following transparent policy samples tasks with recorded probabilities `pi`, documents/queries uniformly within the selected task, and a distinct code uniformly when only a document-level label is available. It is a complete reconstruction, not a recovered historical mixture. It can train irrelevant chunks from a broad document label; chunk-aligned supervision is preferable when available.

```text
INITIALIZE_RETRIEVER(pretrained_T5, m, k, rng):
    theta = copy(pretrained_T5)
    Vbase = number of pretrained embedding rows
    sigma = root_mean_square(theta.shared_embedding)
    new_rows = normal_random(0, sigma, shape=[m*k, hidden_width], rng=rng)
    theta.shared_embedding = concatenate_rows(theta.shared_embedding, new_rows)
    tie output_projection to theta.shared_embedding  # Retain the pretrained tying/scaling rule.
    for j in 0 .. m-1:
        for a in 0 .. k-1: symbol[j,a] = Vbase + j*k + a
    return theta, symbol, zero_AdamW_state(theta)

SAMPLE_TARGET(task, initial_index, real_queries, pseudo_queries, rng):
    if task == CONTEXT:
        key = uniform_sample(keys(initial_index.doc_codes), rng)
        row = uniform_sample(initial_index.rows belonging to key, rng)
        return row.piece.text, row.code
    if task == SYNTHETIC:
        record = uniform_sample(pseudo_queries, rng)
        require record.doc_key belongs to initial_index
        if record has chunk_id:
            z = initial_index.rows[record.doc_key,record.chunk_id].code
        else: z = uniform_sample(initial_index.doc_codes[record.doc_key], rng)
        return record.query_text, z
    qid = uniform_sample(keys(real_queries), rng)
    key = uniform_sample(real_queries[qid].positive_keys, rng)
    z = uniform_sample(initial_index.doc_codes[key], rng)
    return real_queries[qid].text, z

TRAIN_RETRIEVER(state, symbol, initial_index, real_queries, pseudo_queries, pi, configuration):
    require pi is a probability vector and every positive-weight task has examples
    theta, adam, accepted_step, attempts, data_rng = restore(state)
    restore saved model/device random-generator states before any stochastic forward pass
    total_steps, batch_size = configuration.total_steps, configuration.batch_size
    while accepted_step < total_steps and attempts < configuration.max_attempts:
        attempts += 1
        examples = []
        for row in 1 .. batch_size:
            task = categorical_sample(pi, data_rng)
            source, z = SAMPLE_TARGET(task, initial_index, real_queries, pseudo_queries, data_rng)
            source_ids = T5_tokenize(source, truncation_limit=512, preserve_input_end_token=True)
            target = [symbol[j,z[j]] for j in 0 .. m-1]
            examples.append({source_ids, target})
        source, source_mask = pad_sources(examples.source_ids)
        target = stack(examples.target)  # All rows have exactly m numeric targets.
        decoder_input = concatenate_columns(decoder_start, target[:,0:m-1])
        logits = forward(source, source_mask, decoder_input, theta, training_mode=True)
        lp = log_softmax(logits, axis=vocabulary)
        loss = -sum_b_j lp[b,j,target[b,j]] / (batch_size*m)
        gradient = differentiate(loss, theta)
        if configuration.clip_norm is set:
            gradient = clip_global_norm(gradient, configuration.clip_norm)
        candidate_theta, candidate_adam = AdamW_candidate(theta, adam, gradient,
                          configuration.rate_schedule(accepted_step), configuration.weight_decay)
        if any loss, gradient, candidate_theta or candidate_adam is nonfinite:
            save unchanged theta/adam/accepted_step and advanced attempts/data_rng,
                 plus current model/device random-generator states
            continue
        theta, adam = candidate_theta, candidate_adam
        accepted_step += 1
        save theta, adam, accepted_step, attempts, data_rng, model/device random-generator states,
             task mixture, symbol map,
             tokenizer/encoder/PQ/index versions and schedule configuration
    return theta in evaluation mode, complete: accepted_step == total_steps

TRAIN_INITIAL_SYSTEM(D0_documents, real_queries, pseudo_queries, frozen_encoder,
                     pretrained_T5, index_configuration, training_configuration, pi, rng):
    index = FIT_INITIAL_INDEX(D0_documents,frozen_encoder,index_configuration.window,
                              index_configuration.stride,index_configuration.m,index_configuration.k,rng)
    if index is a failure: return index
    theta, symbol, adam = INITIALIZE_RETRIEVER(pretrained_T5,index.m,index.k,rng)
    state = {theta, adam, accepted_step:0, attempts:0, data_rng:state(rng),
             model_device_random_states:capture_current_random_states()}
    result = TRAIN_RETRIEVER(state,symbol,index,real_queries,pseudo_queries,pi,training_configuration)
    if not result.complete: return TRAINING_INCOMPLETE with resumable checkpoint
    return {theta:result.theta, symbol, initial_index:index, frozen_encoder,
            index_configuration, training_configuration, source_versions}
```

Every differentiable retriever parameter receives the sequence loss; centroids, target tuples and BERT states are constants. Fresh numeric rows break symbol symmetry. The output row for a target receives a classification gradient on its first occurrence; code embeddings supplied as previous decoder tokens receive gradients through subsequent predictions. There is no function-preserving conversion from a pretrained text generator to this new numeric retrieval task. The release's option to replace the entire output head is another initialization policy and should not be conflated with the retained/tied-head reconstruction above.

For a published starting recipe use AdamW, peak rate $10^{-5}$, ten percent linear warmup, batch size 64 and ten epochs, while remembering that the paper does not resolve task mixture or effective epoch definition. For an implementable trial, define total updates from the actual sampled-example budget, preserve that count across restart, and record the post-warmup decay. A linear decay to zero is a declared tutorial choice supported by the inspected baseline scheduler, not a recovered MDGR specification. Use held-out initial queries and simulated held-out document additions to choose mixture, duration and $\beta$; do not tune on the final five test cohorts. Compare unchanged-recipe and matched-budget retuning separately.

### 4. Generate complete codes and return ranked documents

Beam width `B` limits retained prefixes; `code_budget` limits completed codes; `document_cutoff` limits final documents. They are distinct. Here host logits are normalized over the complete vocabulary before invalid children are excluded. No local renormalization is silently applied. This explicit choice follows the distinction in the [constrained-decoding report](constrained-decoding-2025-generative-retrieval.md); it is not a claim that every baseline library uses identical normalization.

```text
CODE_TRIE(allowed_codes, symbol, m):
    tree = {empty_tuple: empty child map}
    leaf_code = {}
    require all tuples in allowed_codes have length m and valid centroid indices
    for z in sorted(allowed_codes):
        prefix = empty_tuple
        for j in 0 .. m-1:
            token = symbol[j,z[j]]
            child = prefix + (token,)
            tree[prefix][token] = child
            if child not in tree: tree[child] = empty child map
            prefix = child
        leaf_code[prefix] = z
    return tree, leaf_code

GENERATE_CODES(query, theta, tree, leaf_code, m, B, code_budget):
    require B >= code_budget >= 1 and theta uses evaluation mode
    if leaf_code is empty: return NO_CODES
    source_ids, source_mask = T5_tokenize_and_mask(query, limit=512)
    beam = [(empty_tuple, 0)]
    for depth in 0 .. m-1:
        candidates = []
        for prefix, cumulative in beam:
            logits = forward(source_ids,source_mask,[decoder_start]+prefix,theta)[last_position]
            require all logits are finite
            lp = log_softmax(logits, axis=vocabulary)
            for token, child in tree[prefix]:
                candidates.append((child,cumulative+lp[token]))
        beam = first B of sort(candidates, descending score, lexicographic prefix)
        if beam is empty: return BEAM_EXHAUSTED
    return [(leaf_code[prefix],score) for prefix,score in first code_budget of beam]

RANK_DOCUMENTS(generated_codes, snapshot, beta, coverage_mode, document_cutoff):
    require finite(beta) and beta >= 0 and coverage_mode in {MATCHED, ALL}
    require document_cutoff >= 1
    ranks = {}
    for z, score in generated_codes in their supplied rank order:
        if z not in snapshot.allowed_codes: return INVALID_CODE_MAP
        if z not in ranks: ranks[z] = size(ranks)+1  # Deduplicate before assigning ranks.
    matches = {}  # doc_key -> set of matched complete codes.
    for z in ranks:
        for key in snapshot.postings[z]: matches.setdefault(key,empty_set).add(z)
    if matches is empty: return []
    scored = []
    for key, matched in matches:
        if coverage_mode == MATCHED: coverage = size(matched)
        else: coverage = size(snapshot.doc_codes[key])
        value = coverage + beta * sum(1/ranks[z] for z in matched)
        scored.append({doc_key:key, score:value, matched_codes:matched})
    return first document_cutoff of sort(scored, descending score, doc_key)

RETRIEVE(query, theta, snapshot, symbol, B, code_budget, beta, coverage_mode, cutoff, ranking_mode):
    require model/PQ/symbol versions are compatible with snapshot
    require ranking_mode in {COVERAGE, FREQUENCY}
    tree, leaf_code = CODE_TRIE(snapshot.allowed_codes, symbol, snapshot.m)
    codes = GENERATE_CODES(query,theta,tree,leaf_code,snapshot.m,B,code_budget)
    if codes is a failure: return codes
    if ranking_mode == FREQUENCY:
        require coverage_mode == MATCHED  # The extension defines only matched-code coverage.
        return RANK_WITH_FREQUENCY(codes,snapshot,beta,cutoff)
    return RANK_DOCUMENTS(codes,snapshot,beta,coverage_mode,cutoff)
```

A production implementation can reuse an unchanged trie and decoder cache, but must reorder each cache by the selected prefix's parent, not by its new sorted row number. FREE-mode additions can change the trie; its cache key must include the allowed-code-set identity as well as assignment mode and index version. The posting snapshot remains attached through scoring, so concurrent additions cannot mix code membership from one version with document sets from another. Neural-state cache keys include query, tokenizer, checkpoint and prefix. Code collisions are handled by set-valued postings rather than random tie expansion.

**Trace.** Suppose the decoder returns codes `a,b` at ranks one and two. Document `A` has `{a,c,d}`, document `B` has `{a,b}`, and $\beta=1$. MATCHED scores are $2$ and $3.5$, so `B` wins. ALL scores are $4$ and $3.5$, so `A` wins. Repeating `a` in the generated list or in a document's chunks must not create another vote. If the index adds `C` with `{a}`, the decoder can return exactly the same codes and yet the system can now return `C`; that is retrieval through changed postings, not evidence of changed neural weights.

### 5. Evaluate all additions with the promised denominators

```text
EVALUATE_QUERY_SET(queries, corpus_keys, initial_keys, retriever, K):
    if queries is empty: return NO_EVALUATION_QUERIES
    hits = []; idbi = []; short_lists = []; failures = []
    f = size(initial_keys) / size(corpus_keys)
    for qid, item in queries:
        result = retriever(item.text, cutoff=K)
        if result is a failure:
            failures.append((qid,result)); hits.append(0); continue
        keys = [row.doc_key for row in result]
        require unique(keys) and all key in corpus_keys
        hits.append(indicator(any key in item.positive_keys for key in first K of keys))
        if length(keys) < K: short_lists.append(qid); continue
        if f == 1: continue  # IDBI has zero denominator at the initial index.
        old_count = count(key in initial_keys for key in first K of keys)
        idbi.append((qid,(old_count-K*f)/(K-K*f)))
    return {hit:mean(hits), idbi, short_lists, failures, query_count:size(queries)}

EVALUATE_STREAM(theta, initial_index, arriving_documents, Q, frozen_encoder, retrieve_configuration):
    snapshot = initial_index
    D0 = set(keys(initial_index.doc_codes))
    conf = retrieve_configuration
    for o in 0 .. 5:
        if o > 0:
            snapshot = ADD_DOCUMENTS(snapshot, arriving_documents[o], frozen_encoder)
            if snapshot is a failure: return INDEX_UPDATE_FAILED with prior metrics
        retriever = lambda text, cutoff: RETRIEVE(text,theta,snapshot,conf.symbol,conf.B,
                      conf.code_budget,conf.beta,conf.coverage_mode,cutoff,conf.ranking_mode)
        for i in 0 .. o:
            P[o,i] = EVALUATE_QUERY_SET(Q[i],keys(snapshot.doc_codes),D0,
                                       retriever,K=10)
    require every P[o,i] used below has valid nonempty query set
    F = mean(max(P[0,0].hit-P[o,0].hit,0) for o in 1 .. 5)
    GA = mean(P[o,o].hit for o in 1 .. 5)
    final_new = sum(P[5,i].hit*P[5,i].query_count for i in 1 .. 5)
                / sum(P[5,i].query_count for i in 1 .. 5)
    return {P, F, GA, final_new, snapshot_version:snapshot.version}
```

Query text and relevance sets travel together in `Q`; the cohort builder's relevance map is joined to the immutable query-text map before evaluation. Short lists still contribute their actual hit outcome, but receive no fabricated full-list IDBI. Report the number of undefined, short and failed cases alongside any IDBI average; selectively averaging only successful full lists can otherwise look artificially favorable. A production comparison should also report valid-request failure rates separately from retrieval quality.

**Trace.** If old-query Hit@10 starts at $0.8$ and is $0.7,0.9$ after two additions, $F_2=(0.1+0)/2=0.05$. If two arrival cohorts score $0.6$ and $0.8$, $GA_2=0.7$ even when their query counts differ. Scores on those cohorts after all later additions may be lower and belong in `final_new`, not substituted into $GA_n$.

## Use and adapt the method

| Scenario or change | Implementation, weight treatment and training consequence |
| --- | --- |
| New text documents whose chunks resemble initial semantic regions | Run `ADD_DOCUMENTS` with frozen BERT, PQ and T5. No new weight, optimizer slot, warmup or learning rate is required. Inspect reconstruction distance, posting length and new-query ranking; valid old codes alone do not ensure relevance. |
| Unconstrained complete-code control | Fork the initial index with `FORK_ASSIGNMENT_CONTROL(...,FREE)` and pass it to `EVALUATE_STREAM` with the same trained weights. Independent assignment adds new tuples to `allowed_codes`; publication, trie construction and both rankers consume that set while $S_0$ remains fixed. Repeat additions use the same FREE policy. Existing per-position symbol rows can be reused, but new combinations may be untrained. A separately retrained control answers a different question. |
| Different window or stride | Rebuild chunk provenance, vectors, code sets and postings. If initial documents change, their targets change, so rerun initial training or label a frozen-checkpoint conversion explicitly. Preserve BERT/PQ only when their input and vector semantics remain compatible. Document-uniform CONTEXT sampling preserves each document's total exposure while changing its within-document targets. Flat pseudo-query/chunk sampling can change exposure. Only new distinct codes can add coverage; duplicate-code windows cannot add votes. Record these effects separately before rebalancing. |
| Larger $k$ or different $m$ | Refit PQ on initial data, reconstruct all codes, change symbol offsets and rebuild the decoder targets. Copy pretrained language/backbone weights; initialize changed numeric rows independently and reset their optimizer state. Centroid index numbers do not preserve meanings after refitting. Retune peak rate, warmup and exposure per symbol under a stated budget; changing only `256` to a new argument is insufficient. |
| One code per document | Choose and record the document representation, including truncation or pooling, then rerun initial indexing and training. This changes both information and supervision. It is not equivalent to deleting all but one posting after training a multi-code model. |
| Repeated, near-duplicate or very long documents | Deduplicate chunk codes and keep immutable document identities. MATCHED and ALL coverage can respond differently; evaluate both and stratify by code count/posting frequency. A deterministic tie does not resolve indistinguishable document semantics. |
| Images, tables or multilingual collections | The index mechanism can accept another frozen chunk/region encoder, but an aligned query-to-code training set and compatible item decomposition are required. Swapping BERT vectors while retaining its old PQ centroids is invalid. Textual metadata is still usable for nontext items; the paper's claimed incompatibility of text identifiers is not categorical. |
| New domain creates concepts outside the old code regions | Restriction forces an approximation and can erase distinctions. Inspect assignment distance and candidate recall before adjusting the learning rate. If old codes cannot represent the necessary separation, more training of the same many-to-one map cannot restore the lost distinction. |

Changing coverage mode, $\beta$, document cutoff or beam width requires no neural weight initialization. It changes output immediately and should be selected with held-out relevance judgments and fixed latency accounting. Increasing beam width can expose more distinct codes but also much larger posting unions. Compare candidate recall before aggregation with final document recall; a larger candidate set may harm the fixed ranking rule.

When retraining a changed code design, start from the same pretrained text model and hold the evaluation split fixed. Compare the original recipe, the changed design under that recipe, and a budget-matched tuning procedure for both. The paper's rate is a starting condition for its reported setup. Numeric rows with low target frequency may need more exposure or different task sampling; high update norms or early instability motivate a lower peak rate or longer warmup. A failure after limited tuning does not uniquely diagnose representational capacity.

## Specific limits and candidate improvements

The decisive limitation is identifier ambiguity: all documents with identical code sets receive identical MDGR scores for every generated code list under either coverage mode. No beam expansion or learning-rate change can separate them without another signal. The later SEAL/MINDER ambiguity study supports taking shared-identifier competition seriously; its observed magnitudes should not be transferred to MDGR. [S6]

One concrete untrained extension discounts codes whose postings are broad. It needs only the current document count and posting sizes, and it fits directly into the aggregation caller. Define $w_z=\log((|C|+1)/(|I_z|+1))+1$. For MATCHED coverage, replace each matched-code contribution $1+\beta/r_z$ by $w_z(1+\beta/r_z)$. This is a report proposal inspired by common frequency weighting, not an MDGR result. It can reduce popular-code dominance but cannot separate identical code sets.

```text
RANK_WITH_FREQUENCY(generated_codes, snapshot, beta, cutoff):
    require finite(beta) and beta >= 0 and cutoff >= 1
    ranks = {}
    for z, score in generated_codes in their supplied order:
        if z not in snapshot.allowed_codes: return INVALID_CODE_MAP
        if z not in ranks: ranks[z] = size(ranks)+1
    scores = {}
    matched = {}
    N = size(snapshot.doc_codes)
    for z, rank in ranks:
        weight = log((N+1)/(size(snapshot.postings[z])+1)) + 1
        for key in snapshot.postings[z]:
            scores[key] = scores.get(key,0) + weight*(1+beta/rank)
            matched.setdefault(key,empty_set).add(z)
    records = [{doc_key:key, score:scores[key], matched_codes:matched[key]} for key in scores]
    return first cutoff of sort(records, descending score, doc_key)
```

Select `ranking_mode=FREQUENCY` and `coverage_mode=MATCHED` in the retrieval configuration; the explicit `RETRIEVE` caller then returns the same document-record schema through `EVALUATE_QUERY_SET`, including an empty list when there are no matches. Recompute weights after every index update, keep no trainable state, and compare with both original coverage branches using the same candidates. Reject the extension if it loses relevant documents that legitimately share common semantic codes or simply rewards rare noisy assignments. Distinguishing identical code sets requires an additional document-level signal, such as a separately specified reranker; its relevance model and resource budget are named dependencies rather than an invented guaranteed solution.

Constrained assignment itself can be expensive: the explicit version builds $mk$ subvector distances and scans $|S_0|$ tuples per new chunk. A quantized-centroid index or branch-and-bound search could reduce this cost, but approximate assignment changes the document's code and must be checked against exact restricted distance on a manageable sample. Normal PQ's cheap independent assignment is not a drop-in equivalent.

Memory includes the initial code set, centroids, tokenizer/encoder and retriever weights, trie, document-code sets and code-document postings. Training also needs optimizer state, task data and chunk provenance. Beam work scales with retained prefixes and vocabulary scoring; document scoring scales with the sum of visited posting lengths, which can grow with corpus size even though the neural model and $S_0$ stay fixed. Index-only updates avoid gradient training, not encoding, assignment, storage or scoring costs.

Deletion and replacement need a defined state transition. Remove an original key from every posting listed in its saved $Z_d$, then remove or replace its code set, and publish those changes atomically. Repeated chunks must not leave residual postings. Keeping empty old codes in the trie preserves decoder candidate scores but can waste code budget; removing them changes the search constraints. This is an extension beyond the paper's addition-only evaluation and must declare that choice before comparing scores.

## Remaining gaps and sources

The report provides an implementable reconstruction with explicitly selectable coverage behavior. It does not certify the original restricted-assignment metric, coverage choice, $\beta$, BERT pooling, pseudo-query checkpoint, task mixture, numeric-head initialization, post-warmup schedule, complete query split, significance-test design or memory/latency accounting. The paper's statistical-significance statement does not identify enough comparison/test details to audit it. No historical score is claimed as reproduced. These evidence gaps are separate from the operational limits of fixed old code support, shared postings, representation loss and growing candidate unions.

- **S1 — supplied manuscript.** Zhang et al., [*Replication and Exploration of Generative Retrieval over Dynamic Corpora*](https://arxiv.org/abs/2504.17519v1), SIGIR 2025, DOI 10.1145/3726302.3730314. Supplied pages 1–10 were read, including all three figures.
- **S2 — official release.** [dynamicGR at `a5872cd1`](https://github.com/zhangzhen-research/dynamicGR/tree/a5872cd17c44b29c3b79f1a5ad65134613106913), especially the Ultron preparation/training/evaluation paths and functions named above. No source program was executed.
- **S3 — closest numeric-code predecessor.** Zhou et al., [*Ultron: An Ultimate Retriever on Corpus with a Model-based Indexer*](https://www.zhouyujia.cn/attaches/Ultron.pdf), methodology on document identifiers and three-stage training, pages 3–5. Used to establish inherited PQ symbol construction and text-to-code objectives.
- **S4 — multi-identifier predecessor.** Bevilacqua et al., [official SEAL description](https://github.com/facebookresearch/SEAL), introduction and FM-index sections, accompanying *Autoregressive Search Engines*, 2022. Used for substring identifiers, many-document lookup and aggregation; no complete SEAL reimplementation is claimed.
- **S5 — earlier temporal update comparison.** Kim et al., [*Exploring the Practicality of Generative Retrieval on Dynamic Corpora*](https://aclanthology.org/2024.emnlp-main.755.pdf), EMNLP 2024, §§3–5. Used for index-only/training-based distinctions, chronological StreamingQA partition and timestamp-sensitive relevance, not a numerical replication of this paper's random split.
- **S6 — later ambiguity evidence.** Bracher and Vakulenko, [*Generative Retrieval Overcomes Limitations of Dense Retrieval but Struggles with Identifier Ambiguity*, v1](https://arxiv.org/html/2604.05764v1), 2026, §§6–8, Tables 3–5. Used for controlled shared-identifier negatives and candidate/scoring ambiguity; its models are SEAL and MINDER, not MDGR.

Sources were checked on 2026-11-18.

## Review status

Acceptance applies to the complete report at the final recorded digest and retains its reconstruction boundaries. It does not establish implementation execution, benchmark reproduction or measured improvement.
