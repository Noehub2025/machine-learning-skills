# Constrained decoding and beam search in generative retrieval

## Conclusion and scope

A valid document identifier is not necessarily sampled or ranked according to the model's original document probabilities. Two separate operations can change the result: renormalizing each token distribution after a corpus mask, and pruning prefixes before their best documents become visible. A larger beam addresses the second operation; it does not undo the first. This report reconstructs both effects and gives complete diagnostic and decoding procedures.

The source is Wu et al., *Constrained Auto-Regressive Decoding Constrains Generative Retrieval*, SIGIR 2025, supplied as a 13-page manuscript including Appendices A–C and references. Its equations, figures and pagination match the authors' arXiv v1 presentation. The paper provides analysis and simulations, not a new trained retriever. Its ideal model already knows the relevance distribution over a complete, fixed-length identifier space. That assumption isolates decoding effects; it is not an available checkpoint or evidence that actual models know unseen documents. [S1, §§3–4]

The useful engineering conclusion is narrower than an impossibility result for generative retrieval. First measure the distribution change caused by the chosen score normalization, then measure search loss under that same score. The original code supports first-token simulations; the full decoder, exact reference and learned correction below are original teaching reconstructions or explicitly marked proposals. No model, simulation, or benchmark was executed for this report.

## Method coverage

| Operation or claim | Role and coverage |
| --- | --- |
| Fixed-length identifiers and a prefix tree | Inherited representation and validity mechanism; construction, identity mapping and lifecycle are specified below. |
| Local masking versus whole-corpus conditioning | Central analysis; reconstructed from exact finite document weights through a complete returned ranking. |
| Sum of descendant probabilities versus best descendant | Central search analysis; separate branch and document metrics and full beam caller. |
| Uniform and weighted synthetic experiments | Implementable small finite reconstruction; released approximations and concentration calculation are distinguished. |
| MS MARCO first-step experiments | Paper setup, released score conversion, tail completion and denominators are audited; source artifacts are not supplied here. |
| Exact future mass and exact top-document reference | Derived diagnostic alternatives; the enumeration cost is explicit. |
| A corpus-aware residual correction | Implementable report proposal with initialization, first update, training, inference and cache conditions. |
| A universal retriever or a new semantic tokenizer | Not introduced by this paper; no invented architecture or training recipe is attributed to it. |

## Construction and development

Let a document identifier be a sequence of length $L$ over a vocabulary of size $V$. The paper uses $m$ and $k$ for these quantities; this report reserves $B$ for beam width and $K$ for requested results. A complete ideal corpus is $\mathcal D=[V]^L$. For a query $q$, $p(d\mid q)$ is a distribution over complete identifiers. A downstream corpus $C\subseteq\mathcal D$ retains only some identifiers. Its target conditional distribution is

$$
p_C(d\mid q)=\frac{\mathbf 1[d\in C]p(d\mid q)}{\sum_{e\in C}p(e\mid q)}.
$$

The denominator must be positive. Every identifier maps to exactly one original document. A collision changes the task: probabilities over codes no longer determine document probabilities without an additional allocation or reranking rule. The paper assumes collisions away. [S1, §3]

For a prefix $s$, let $A_C(s)$ be the tokens that extend it toward at least one identifier in $C$. The analyzed decoder uses

$$
\widetilde p_C(t\mid q,s)=
\frac{\mathbf 1[t\in A_C(s)]p(t\mid q,s)}{\sum_{u\in A_C(s)}p(u\mid q,s)}.
$$

This operation sees whether a completion exists, but not how much model probability remains in valid completions. Define the future survival probability

$$
h_C(s)=\Pr_{d\sim p(\cdot\mid q)}[d\in C\mid d\text{ starts with }s].
$$

Then the exact next-token conditional is

$$
p_C(t\mid q,s)=\frac{p(t\mid q,s)h_C(st)}{h_C(s)}.
$$

At a prefix with positive mass, local masking is exact when $h_C(st)$ is the same positive value for every allowed child. Counting allowed children alone does not establish this condition. If a model was trained to represent the particular $C$ directly, its learned distribution may already incorporate the constraint; the paper does not claim the same mismatch must occur. [S1, Eqs. 1–7]

The historical contribution is a quantitative analysis of random corpus restrictions and a constructed sparse-relevance case. The broader phenomena predate it. Zhuo et al. showed that locally optimal tree scorers can remain suboptimal under beam search and gave a sufficient condition based on maximum descendant relevance. Grammar-Aligned Decoding distinguished valid output from the original model conditioned on validity and explicitly used future-completion probabilities. These results prevent attributing all constrained-decoding distortion or all beam-search failure to the 2025 paper. [S3, Proposition 1; S4, §2]

Planning Ahead in Generative Retrieval supplies an approximate document-level look-ahead score to guide prefixes. It addresses a related search problem, but its maximum planning score is neither an exact valid-completion mass nor a universal correction to the probability distribution. A 2026 inference-time reproduction found that this guidance depends on the stability of its lexical plan under query changes. This motivates separate tests of planner quality and decoder quality, rather than treating a successful look-ahead example as proof that conditioning is solved. [S5, §3.2; S6, §§3.4, 5.2]

## What the diagrams establish

The supplied paper has six result figures and no architecture diagram or algorithm listing. All six were visually inspected on PDF pages 6–7; formulas on pages 4, 9 and 10 were also checked against extracted text.

| Figure | Reading and engineering consequence |
| --- | --- |
| 1 | First-step Kullback–Leibler divergence versus downstream corpus size, with different vocabulary sizes. Both axes and dashed bounds matter: more retained documents per branch reduce this particular mismatch. This does not measure final retrieval recall. |
| 2 | The same divergence for different concentration values. The two most concentrated curves have no plotted theoretical bound because the stated central-limit condition fails. The visual omission is substantive, not a missing plotting decoration. |
| 3 | Recall of relevant branches at a cutoff equal to the number of relevant branches, versus the relevant-document density parameter. The annotated perfect top-one result concerns branch membership. It does not prove that the final top document is always correct. |
| 4 | Branch recall changes steeply with a document-logit temperature. This is a simulation intervention on leaf scores; it is not an instruction to divide every autoregressive token logit by the same temperature. |
| 5 | A scored candidate pool with uniform or score-dependent subset selection. The two panels have different vertical scales. The latter selection uses query relevance and is not a query-independent corpus update. |
| 6 | Full-corpus completion with synthetic scores for unscored documents. Uniform and nonuniform panels again have different scales; the artificial tail and sampling procedure affect the observed gap. |

The synthetic plotting routines use mean plus/minus standard deviation across simulation repetitions, not confidence intervals for a trained model. The real-query plots summarize variation across queries; they do not supply repeated-training uncertainty. [S2, plotting functions]

## Evidence and possible causes

### What the theory establishes, and what it does not

The local-versus-global conditioning identity is exact. The paper's numerical lower bounds require much more. With independent Bernoulli document retention probability $r$, the general bound uses a concentration quantity

$$
A=\left(\sum_a p(a\mid q)\sqrt{\sum_{d:\,d_1=a}p(d\mid q,a)^2}\right)^2,
$$

and states an asymptotic lower bound of approximately $0.05A/r$. Here the inner probabilities are conditional within the branch, and the outer expectation is weighted by first-token probability. This is a concentration measure: larger values mean that probability is carried by fewer documents. The paper calls it an average Simpson diversity index. Use its actual formula rather than assuming that a quantity named “diversity” increases with diversity. [S1, Eq. 10, Theorem B.3]

The approximation is conditional on the theorem's regime, including a Lyapunov condition for weighted sums, enough retained mass and large branching. It cannot be applied to every small corpus or highly concentrated model. The uniform proof uses a normal approximation for binomial counts; taking the vocabulary to infinity does not alone justify that approximation when the expected count per branch stays tiny. At full retention the true error is zero, so the displayed positive expression must not be treated as a finite, all-parameter lower bound. These qualifications preserve the exact mechanism without claiming an audited universal theorem. [S1, Appendices B–C; report deduction]

Equation 8 also needs qualification: an expectation of normalized retained masses is not generally the normalization of their expectations. With two documents of weights $0.9,0.1$, independently retained with probability $0.5$, the three nonempty subsets are equally probable. The expected conditional probability of the first document is $(1+0+0.9)/3$, not $0.9$. Thus the displayed proportionality is not an exact finite-corpus identity for arbitrary relevance weights. The exact diagnostic does not rely on it. [S1, Eq. 8; report counterexample]

The beam result constructs a special score distribution: many weak leaves accumulate substantial branch mass while rare strong leaves are dispersed among branches. Its relevance density, leaf-score scaling and asymptotic assumptions are essential. It demonstrates a failure mode, not a fixed recall ceiling for any deployed retriever. The source's top-one precision is whether the winning first-level branch contains a designated relevant document. [S1, Theorem C.1]

Appendix A discusses enough identifier bits to encode document content losslessly. A lookup identifier only needs to distinguish the available documents; it need not reconstruct their bytes. Therefore the appendix's large-vocabulary argument is conditional on a substantially stronger representation requirement and should not set a tokenizer's engineering minimum. For unique codes alone, the counting requirement is $V^L\geq |C|$. Relevance quality imposes additional learning requirements that this counting inequality does not settle. [S1, Appendix A; report deduction]

### Paper and released implementation are not interchangeable

The official repository was inspected at commit `d16d6730e5b3a76b8b643a8fd644d733d3583f26`. It contains simulation scripts rather than a neural decoder. These differences change what a replication would mean:

| Source detail | Consequence |
| --- | --- |
| `synthetic_constraint.py:binomial_case` samples retained counts and compares count-normalized probabilities with uniform mass on nonempty branches. | This directly implements the uniform first-step diagnostic; it is not an end-to-end retrieval experiment. |
| `synthetic_constraint_general.py:compute` divides a weighted second moment by the sum of squared weighted probabilities. | For a categorical leaf-weight distribution, the corresponding population approximation needs the square of the weighted mean. With two equally likely identical weights, the released expression gives $2/n$ rather than $1/n$. Do not reuse its labels or bound curves as exact evaluations of Eq. 10 without reconciliation. |
| `synthetic_recall.py:main` uses `fast_calculate`. | Gaussian background sums and multinomial relevant-branch counts approximate the explicit leaf simulation; relevant mass is added to a background sum rather than replacing those leaves. Keep the exact finite construction separate. |
| `simulation_constraint_10k.py` changes sampling probabilities with a softmax option but aggregates the original scores. | Sampling temperature and relevance-mass definition are different choices. Exponentiating the scores everywhere silently changes the experiment. |
| Section 7.1 describes a top-10,000 scored pool; the constraint scripts configure 100,000 for the two TREC splits and 10,000 for development queries. | Pool size is another unresolved historical setting. Freeze it with the actual run file rather than inferring it from the script's filename. |
| `simulation_constraint_full.py` uses a one-percent tail with clipped perturbations; its nonuniform path includes every scored document for larger subsets. | This is not one common probability-proportional sample design at every size. A bend in the curve can reflect that change. |
| `simulation_recall_full.py` fills the tail at five percent of the minimum run score without the active perturbation used by the constraint script. Its entry point sets cutoff 100 and only one evaluation split. | These defaults do not reproduce Table 2, which reports cutoff 50 on three splits. The score tail itself changes branch ranks. |
| Query subsampling and caches depend on script defaults; one full-corpus branch samples 2,000 queries when there are at least 1,500. | Freeze explicit query IDs and cache inputs. The intermediate-size case is invalid; do not reproduce it as a recommended policy. |

For the real-data analysis, Table 2 reports branch recall at 50 of 53.7, 63.3 and 67.5 percent on TREC Deep Learning 2019, 2020 and MS MARCO development queries; branch precision at one is 69.8, 75.9 and 90.5 percent. The designated relevant documents are the highest-scored 50 documents from a stronger retriever, not the original relevance judgments. The result tests how those proxy scores distribute across inherited identifiers. It does not isolate neural model error or establish the same effect under human judgments. [S1, §7, Table 2; S2]

The first-step diagnostic permits a stronger attribution than comparing two independently trained retrievers: weights, document scores and identifier mapping can stay fixed while only the restriction or search rule changes. However, real-data tail synthesis, code assignment, query-dependent corpus selection and score transformation remain alternative causes of the measured magnitude. Use the same row-level weights and corpus subsets across compared operations.

## Implement the method

### Common contracts and primitives

The following is original framework-neutral pseudocode, not copied source code. It describes finite computations that a reader can implement. `logsumexp`, `log_softmax`, `argmax`, sorting, set membership, differentiation, stochastic gradient descent and categorical sampling are standard primitives. `argmax` and sorting break ties by a fixed identifier order. Rows always carry their original `doc_key`; filtering a score array never changes that key.

The core diagnostic inputs are `codes[N,L]`, unique `doc_key[N]`, and finite `log_weight[N]`. Each row is one complete document and all codes are unique. Weights are positive because their logarithms are finite. An allowed set is a Boolean row mask. An empty allowed set returns `NO_ALLOWED_DOCUMENTS`, not a distribution of zeros. A model that supplies zero probability to every allowed document cannot be conditioned there; the exact reference reports `ZERO_ALLOWED_MASS`. Finite search instead reports `BEAM_EXHAUSTED` when all retained candidates die: it may already have pruned a viable branch.

The neural scorer interface is `next_logits(q, prefix, theta) -> [V]`, defined over the complete token vocabulary. It includes the host query encoder and causal decoder. It has no corpus mask and runs in deterministic evaluation mode during diagnosis. Each returned vector must contain at least one finite entry, with every other entry finite or negative infinity (zero probability); reject NaN, positive infinity, or an all-negative-infinity full-vocabulary vector as `INVALID_SCORER`. This validation applies before every displayed `log_softmax` of host logits. The examples use fixed-length identifiers, so no end-of-sequence token or length penalty is implicit. Variable-length identifiers require an explicit terminal token and a separately specified finished-beam policy. Tree-consuming callers propagate a tree-construction failure without attempting to unpack it.

### 1. Build the allowed tree and preserve identity

```text
BUILD_TREE(codes, doc_key, allowed):
    require all rows have the same positive length L
    require doc_key values and complete codes are unique
    tree = {empty_prefix: empty ordered child map}
    leaf_to_document = {}
    for row in 0 .. N-1:
        if not allowed[row]: continue
        s = empty_prefix
        for position in 0 .. L-1:
            t = codes[row, position]
            require 0 <= t < V
            tree[s][t] = s concatenated with t
            s = tree[s][t]
            if s not in tree: tree[s] = empty ordered child map
        leaf_to_document[s] = doc_key[row]
    if size(leaf_to_document) == 0: return NO_ALLOWED_DOCUMENTS
    return tree, leaf_to_document
```

This tree is an external validity index. Changing corpus membership changes the tree even when model weights remain fixed. Store the code map version with it. Never publish a new tree while serving a document map from the previous corpus version. A repeated code for different documents is an error here; silently overwriting its leaf loses a retrievable document.

### 2. Measure the first-token conditioning error

The following reproduces the paper's central diagnostic for an arbitrary finite corpus and extends it to a supplied prefix. `s` must have length below $L$. The output includes token labels so the caller cannot confuse array position with token identity.

```text
CONDITIONING_DIAGNOSTIC(codes, log_weight, allowed, s):
    require 0 <= length(s) < number_of_code_columns
    rows = [j for j in 0 .. N-1 if codes[j] starts with s]
    selected = [j for j in rows if allowed[j]]
    if selected is empty: return NO_ALLOWED_DOCUMENTS
    pos = length(s)
    tokens = sorted unique values codes[j,pos] for j in selected
    for t in tokens:
        all_t = [j for j in rows if codes[j,pos] == t]
        kept_t = [j for j in selected if codes[j,pos] == t]
        full_log_mass[t] = logsumexp(log_weight[all_t])
        kept_log_mass[t] = logsumexp(log_weight[kept_t])
    local_logp = full_log_mass - logsumexp(full_log_mass)
    exact_logp = kept_log_mass - logsumexp(kept_log_mass)
    kl = sum_t exp(exact_logp[t]) * (exact_logp[t] - local_logp[t])
    return {tokens, local_logp, exact_logp, kl}

AUDIT_SUBSETS(codes, doc_key, log_weight, allowed_masks, query_key):
    results = []
    for subset_key, allowed in allowed_masks:
        value = CONDITIONING_DIAGNOSTIC(codes, log_weight, allowed, empty_prefix)
        if value is a failure:
            results.append({query_key, subset_key, status: value})
        else:
            results.append({query_key, subset_key, status: VALID,
                            kept_doc_keys: doc_key[allowed], diagnostic: value})
    return results
```

The two normalizers use exactly the same allowed first-token support; the numerator masses differ. Do not normalize the complete document weights after filtering and then label them the locally masked model. The computation uses no gradients and updates no neural parameters. Preserve the allowed masks and query identity to reproduce a comparison; a random seed alone may be insufficient after data order changes.

The historical first-step scripts require scored query/document rows, selected query IDs, and a document-key-to-first-token map. Repeated first-token values are valid and do not imply colliding complete identifiers. For a first-step-only diagnostic, form one column from that map and invoke `CONDITIONING_DIAGNOSTIC` at the empty prefix; it needs unique document keys but does not require unique values in this one column. Do not pass this incomplete map to `BUILD_TREE` or a full decoder. If raw positive run scores are to be summed as in the release, set `log_weight[j] = log(raw_score[j])`, rejecting nonpositive or nonfinite scores; this differs from using the scores themselves as logits. Join by document key and preserve the same row weights and subset mask in both mass calculations. A full decoder additionally needs unique complete codes and a neural scorer. None of those historical run files or mappings is supplied by this report.

**Trace.** Let the complete document weights for `AA, AB, BA, BB` be $0.45,0.05,0.49,0.01$. Keep `AA, BA, BB`. The local first-token probabilities are $(0.5,0.5)$, while exact conditioning gives $(0.45/0.95,0.50/0.95)$. At the next step the local decoder assigns probability one to `A` after prefix `A`. Its final document probabilities are $0.50,0.49,0.01$, ranking `AA` first; exact conditioning ranks `BA` first. With an empty allowed mask the caller records a failure row and produces no false divergence value. [Derived from S1, Eqs. 1–7]

### 3. Reconstruct finite synthetic evidence and its metric

Use exact finite leaves for a small analytical or executable check before choosing approximations for a large simulation. The sequence of random draws below makes the experimental intervention explicit. The supplied theorem's constants are study settings, not universal tuning values.

```text
MAKE_FINITE_CASE(V, L, relevant_count, delta, spread, temperature, rng):
    require V >= 2, L >= 2, 1 <= relevant_count <= V^L
    require finite(delta, spread, temperature), spread >= 0 and temperature > 0
    codes = lexicographically enumerate all sequences in [0,V)^L
    doc_key = sequence row numbers
    logits = uniform_random(-1, 1, count=V^L, rng=rng)
    relevant_rows = sample_without_replacement(V^L, relevant_count, rng)
    for j in relevant_rows:
        logits[j] = uniform_random(delta-spread, delta+spread, rng=rng)
    log_weight = logits / temperature
    return codes, doc_key, log_weight, set(relevant_rows)

BRANCH_METRICS(codes, log_weight, relevant_rows, cutoff):
    require cutoff >= 1 and relevant_rows is nonempty
    branches = sorted unique codes[:,0]
    for t in branches:
        mass[t] = logsumexp(log_weight[j] for j if codes[j,0] == t)
    ranked = sort branches by descending mass then token ID
    gold_branches = set(codes[j,0] for j in relevant_rows)
    selected = set(first min(cutoff, size(branches)) entries of ranked)
    branch_recall = size(selected intersection gold_branches) / size(gold_branches)
    retained_document_fraction = count(j in relevant_rows where codes[j,0] in selected)
                                 / size(relevant_rows)
    precision_at_one = indicator(ranked[0] in gold_branches)
    return {ranked, branch_recall, retained_document_fraction, precision_at_one}

SYNTHETIC_AUDIT(case, retention_probability, cutoff, rng):
    require 0 <= retention_probability <= 1
    codes, keys, log_weight, relevant = case
    allowed = bernoulli_random(retention_probability, count=size(keys), rng=rng)
    conditioning = AUDIT_SUBSETS(codes, keys, log_weight, [("draw",allowed)], "synthetic")
    search = BRANCH_METRICS(codes, log_weight, relevant, cutoff)  # Complete unfiltered corpus.
    return {conditioning, search, allowed, rng_state: state(rng)}
```

For the uniform experiment set all `log_weight` values to zero; sampling counts can then replace full leaf enumeration exactly. Independent retention produces a random realized corpus size, whereas choosing exactly a fixed number without replacement produces a different sampling design. Record which is used. When varying temperature, reuse the same unscaled leaf logits and designated relevant rows to isolate temperature; generating new labels at every setting changes two things.

For the sparse experiment the paper sets the relevant-logit center to $\tfrac12\log(0.8n)$ with $n=V^{L-1}$ and a spread of order $\tfrac12\log\log V$. Its simulations use much larger branch populations than this finite tutorial. The official fast path should not be substituted into the exact finite construction without labeling its normal approximation and replacement difference. [S1, §6, Theorem C.1; S2, `synthetic_recall.py`]

**Trace.** With branch masses $0.50,0.21,0.29$, let the designated relevant leaves have weights $0.50$ in branch `A` and $0.20$ in branch `B`; branch `C` consists of $0.15$ and $0.14$. Keeping two branches retains `A,C`. Branch precision at one is one, but branch recall and retained relevant-document fraction are both one half. If three relevant documents share `A` and one lies in `B`, the same branch outcome has document retention three quarters. The metrics must not share one denominator.

### 4. Run complete beam retrieval under an explicit score

The `mode` is part of the method. `LOCAL` reproduces local renormalization; `ORIGINAL` masks invalid children but retains original log probabilities, so a finished score remains the original sequence log probability. A mask applied after a full-vocabulary log softmax does not imply local renormalization. Inspect the actual caller order in a library implementation.

```text
RETRIEVE_BEAM(q, theta, tree, leaf_to_document, L, B, K, mode):
    require B >= K >= 1 and mode in {LOCAL, ORIGINAL}
    beam = [(empty_prefix, score=0)]
    for position in 0 .. L-1:
        candidates = []
        for s, cumulative in beam:
            allowed_tokens = sorted keys(tree[s])
            if allowed_tokens is empty: continue
            lp = log_softmax(next_logits(q, s, theta))
            if mode == LOCAL:
                normalizer = logsumexp(lp[allowed_tokens])
                if normalizer == negative_infinity: continue  # Drop only this dead prefix.
            else:
                normalizer = 0
            for t in allowed_tokens:
                if lp[t] == negative_infinity: continue
                candidates.append((tree[s][t], cumulative + lp[t] - normalizer))
        beam = first B of sort(candidates, descending score, lexicographic prefix)
        if beam is empty: return BEAM_EXHAUSTED
    finished = [(leaf_to_document[s], s, score) for s,score in beam]
    return first K of sort(finished, descending score, lexicographic code)
```

The simplified scorer recomputes a prefix from scratch. A cached implementation must gather each selected child's key/value state from its actual parent; the sorted beam row number is not the parent row number. Cache identity includes query, prefix, model version and tokenizer version. Corpus membership changes the allowed transitions, even when the neural key/value state itself remains valid.

`ORIGINAL` removes the distribution-changing local normalizers from complete-path ranking, but finite beam pruning still uses prefix probability sums. It is therefore not an exact top-$K$ algorithm. `LOCAL` with an exhaustive beam ranks the locally renormalized path scores, which can still differ from the original model conditioned on $C$. With hard zero probabilities, some path mass can reach a dead end; successful complete-path scores then form a subdistribution until explicitly conditioned on successful termination. Skipping dead prefixes does not recover their lost mass or prove that a finite beam searched all supported documents.

**Trace.** In the earlier four-leaf example, exhaustive `LOCAL` returns `AA,BA,BB`; exhaustive `ORIGINAL` returns `BA,AA,BB`. In a different complete corpus with `AA,AB,BA,BB` weighted $0.40,0.01,0.30,0.29$, width one keeps prefix `B` because its mass is $0.59$, then returns `BA`. The globally best `AA` has already disappeared. The caller returns document keys, not only token sequences.

### 5. Build an exact conditional reference and finish retrieval

The following reference traverses every allowed prefix. It retains original model probabilities and sums surviving leaf mass upward. It is an exact computation for the specified model and finite tree, not a cheap solution for a huge corpus.

```text
EXACT_REFERENCE(q, theta, tree, leaf_to_document, L, K):
    if leaf_to_document is empty: return NO_ALLOWED_DOCUMENTS
    prefix_logp = {empty_prefix: 0}
    for depth in 0 .. L-1:
        for s in sorted tree prefixes of this depth:
            if prefix_logp[s] == negative_infinity:
                for child in tree[s].values: prefix_logp[child] = negative_infinity
                continue
            lp = log_softmax(next_logits(q, s, theta))
            for t, child in tree[s]:
                prefix_logp[child] = prefix_logp[s] + lp[t]
    for leaf in leaf_to_document:
        surviving_log_mass[leaf] = prefix_logp[leaf]
    for depth in L-1 .. 0:
        for s in sorted tree prefixes of this depth:
            surviving_log_mass[s] = logsumexp(surviving_log_mass[c] for c in tree[s].values)
    root_mass = surviving_log_mass[empty_prefix]
    if not finite(root_mass): return ZERO_ALLOWED_MASS
    exact_transition = {}
    for s in nonterminal tree prefixes:
        if surviving_log_mass[s] == negative_infinity: continue
        for t, child in tree[s]:
            exact_transition[s,t] = surviving_log_mass[child] - surviving_log_mass[s]
    ranking = [(leaf_to_document[d], d, prefix_logp[d]-root_mass)
               for d in leaf_to_document if finite(prefix_logp[d])]
    ranking = sort(ranking, descending score, lexicographic code)
    return {ranking: first K of ranking, exact_transition, surviving_log_mass}
```

Complete-path products of `exact_transition` telescope to the exact conditional leaf probability. If these transitions are subsequently used in a narrow beam, they still aggregate descendant mass; exact conditioning alone does not guarantee optimal search. For diagnosis compare `LOCAL` beam, `LOCAL` exhaustive ranking, `ORIGINAL` beam and this exact original-model ranking on the same manageable corpus and query set. Separately compare the resulting documents with actual relevance judgments. This distinguishes distribution change, search approximation and a wrong learned relevance model.

**Trace.** In the four-leaf restriction, the root surviving mass is $0.95$, the masses below `A,B` are $0.45,0.50$, and the `B` children are $0.49,0.01$. Multiplying corrected transitions gives $0.49/0.95$ for `BA`. A singleton allowed corpus produces probability one for its sole positive-probability leaf. Removing an allowed leaf requires recomputing affected ancestor sums before using the reference.

## Use and adapt the method

### Choose the relevant question before changing the model

| Situation | Appropriate use and boundary |
| --- | --- |
| Existing identifier generator; corpus deletions or access restrictions | Compare score policies under the new allowed tree. The generator may know the removed and retained documents, so normalization effects can be isolated. |
| New documents arrive | A valid new leaf does not give the model semantic knowledge of it. Check document encoding, unique IDs and model support before blaming the beam. |
| Catalog recommendation with stable item IDs | The same finite-tree reasoning applies if the scorer defines a conditional distribution over those IDs. Query-dependent business rules change the allowed set per request. |
| Grammar-constrained text generation | Future validity probability has the same mathematical role, but finite document enumeration may be impossible; length and termination are additional conditions. [S4] |
| A continuous vector retriever or scores that are not probabilities | Prefix probabilities and conditional-distribution bounds do not directly apply. A tree index may still have pruning error, but its node score requires its own analysis. |

The first useful modifications often leave the neural architecture unchanged: choose `ORIGINAL` versus `LOCAL` deliberately, widen the beam, change the candidate set, or add an exact small-corpus reference. These changes require no weight conversion or new learning rate. Record increased decoding work and distinguish immediate output changes from any later retraining benefit.

Changing identifier width or length is more invasive because changed codes also change the target mapping. Enlarging the vocabulary requires additional input/output rows; adding positions requires additional parameters only if the host uses a limited learned position table or position-specific heads. Reusing old weights requires checking which row and position meanings survive. A consistent global vocabulary relabeling can preserve the function if all affected input/output rows, biases, tied tensors, optimizer state, tokenizer mappings, document codes and tree labels are transformed together. A prefix-local child permutation generally cannot be implemented by a global row swap when parameters are shared across prefixes. Arbitrary reclustering has no established function-preserving conversion here. The missing dependency for a concrete new tokenizer is its construction method and training targets; this paper does not specify one.

### Add a learned corpus correction without disturbing the initial decoder

This is a report proposal, motivated by the missing future mass. It is not the authors' released method and has no measured benefit here. It learns a residual on local next-token scores using exact conditional targets from manageable training corpora. The host scorer stays frozen. The corrector must receive a corpus summary that can distinguish differing surviving descendants; prefix identity alone cannot represent query-dependent deletion or permission changes.

For each allowed child, use fixed features containing the frozen query representation, the frozen prefix representation, the child's token embedding, and a mean of frozen document representations below that child, together with its descendant count. Compute the document means only from the allowed corpus. This adds an explicit document encoder/index dependency and per-corpus storage. Mean pooling can lose distinctions, so it is a candidate feature representation, not a sufficient statistic for future mass.

The correction is $r_\phi(x)=w^\top\tanh(Wx+b)+c$. Initialize $W$ with fan-in-scaled random values, $b=0$, $w=0$, $c=0$. All initial residuals are zero, so the complete `LOCAL` decoder is preserved, including its beam ties and dead-prefix policy. On the first gradient step, $w$ can change when targets differ from local probabilities; $W$ and $b$ receive zero gradient through zero $w$. The common scalar $c$ cancels in the per-prefix softmax and need not be trained. Do not also zero $W$, which would prevent useful feature-dependent learning at the first step.

The frozen host must expose token states from its query/document encoder, decoder states for `decoder_start` followed by a prefix, and its identifier-token embedding table. `decoder_start` is the same fixed beginning token used by `next_logits`; the last state at an empty prefix is its start-token state. The last state predicts the next identifier token. Pool only real encoder tokens and require at least one real token. Every frozen call uses evaluation mode with dropout disabled. These are explicit host-adapter dependencies; a black-box scorer that exposes only logits cannot supply these features.

```text
MAKE_CORRECTION_FEATURES(q, theta_frozen, tree, leaf_to_document, document_text, L, decoder_start):
    # Host encoder/decoder hidden states and token embeddings are existing frozen tensors.
    # Encoder means exclude padding. Decoder state follows the entire supplied prefix.
    for leaf, key in leaf_to_document:
        hdoc = host_encoder(document_text[key], theta_frozen, evaluation_mode=True)
        summary[leaf] = mean(hdoc over real token positions)
        count[leaf] = 1
    for depth in L-1 .. 0:
        for s in tree prefixes of depth:
            count[s] = sum(count[c] for c in tree[s].values)
            summary[s] = sum(count[c]*summary[c] for c in tree[s].values) / count[s]
    hquery = mean(host_encoder(q,theta_frozen,evaluation_mode=True) over real token positions)
    for s in nonterminal tree prefixes:
        hprefix = last_state(host_decoder(q,[decoder_start]+s,theta_frozen,evaluation_mode=True))
        for t, child in tree[s]:
            features[q,s,t] = concatenate(hquery, hprefix, host_token_embedding[t],
                                          summary[child], log(1+count[child]))
    return detach(features)

MAKE_TRAINING_EXAMPLES(training_pairs, theta_frozen, codes, keys, text, L, decoder_start):
    examples = []
    for q, allowed, corpus_version in training_pairs:
        built = BUILD_TREE(codes, keys, allowed)
        if built is a failure: record q, corpus_version, built; continue
        tree, leafmap = built
        reference = EXACT_REFERENCE(q, theta_frozen, tree, leafmap, L, K=1)
        if reference is ZERO_ALLOWED_MASS:
            record q, corpus_version, ZERO_ALLOWED_MASS; continue
        features = MAKE_CORRECTION_FEATURES(q,theta_frozen,tree,leafmap,text,L,decoder_start)
        examples.append({q, tree, features, target: detach(reference.exact_transition),
                         corpus_version})
    return examples

INITIAL_CORRECTOR(feature_dim, hidden_dim, rng, data_random_state):
    require feature_dim >= 1 and hidden_dim >= 1
    phi.W = normal_random(mean=0, variance=1/feature_dim, shape=[hidden_dim,feature_dim],rng=rng)
    phi.b = zeros(hidden_dim)
    phi.w = zeros(hidden_dim)
    return {phi, step: 0, attempts: 0, data_random_state}

FIT_CORRECTION(training_examples, theta_frozen, state, rate_schedule, steps, max_attempts):
    # Each example has query q, allowed tree, document features, and exact target transitions.
    # Examples and target transitions are produced only from training corpora/queries.
    phi, step, attempts, data_random_state = restore(state)
    # Fresh state has step=attempts=0; steps and max_attempts are total budgets.
    while step < steps and attempts < max_attempts:
        attempts += 1
        batch = next training examples from a saved data/random stream
        losses = []
        for example in batch:
            q, tree, features, target = example.q, example.tree, example.features, example.target
            for s in target prefixes with positive surviving mass:
                tokens = sorted keys(tree[s])
                base_lp = detach(log_softmax(next_logits(q,s,theta_frozen)))
                for t in tokens:
                    x = detach(features[q,s,t])
                    hidden[t] = tanh(phi.W * x + phi.b)
                    residual[t] = dot(phi.w, hidden[t])
                corrected_lp = log_softmax(base_lp[tokens] + residual[tokens])
                positive = [t for t in tokens if finite(target[s,t])]
                if any corrected_lp[t] is nonfinite for t in positive:
                    return TARGET_SUPPORT_MISMATCH with unchanged saved state
                losses.append(-sum_t_in_positive exp(detach(target[s,t])) * corrected_lp[t])
        if losses is empty:
            save phi, step, attempts and advanced data/random state
            continue without advancing optimizer step
        loss = mean(losses)       # Equal weight per valid prefix in this proposed objective.
        g = gradient(loss, phi)
        candidate = SGD(phi, g, rate_schedule(step))
        if loss, g or candidate parameters are nonfinite:
            reject candidate; retain phi and record failed batch
            save phi, step, attempts and advanced data/random state
            continue
        phi = candidate
        step += 1
        save phi, step, attempts and advanced data/random state
    return {phi, accepted_steps: step, attempts, complete: step == steps}

CORRECTED_RETRIEVAL(q, theta_frozen, phi, tree, leaf_to_document, features, L, B, K):
    require B >= K >= 1 and finite(phi, features)
    if leaf_to_document is empty: return NO_ALLOWED_DOCUMENTS
    beam = [(empty_prefix, 0)]
    for depth in 0 .. L-1:
        candidates = []
        for s, cumulative in beam:
            tokens = sorted keys(tree[s])
            base_lp = log_softmax(next_logits(q,s,theta_frozen))
            for t in tokens:
                residual[t] = dot(phi.w, tanh(phi.W * features[q,s,t] + phi.b))
            scores = base_lp[tokens] + residual[tokens]
            if all scores are negative_infinity: continue  # Drop only this dead prefix.
            lp = log_softmax(scores)
            for t in tokens:
                if finite(lp[t]): candidates.append((tree[s][t], cumulative+lp[t]))
        beam = first B of sort(candidates, descending score, lexicographic prefix)
        if beam is empty: return BEAM_EXHAUSTED
    return [(leaf_to_document[s], s, score) for s,score in first K of beam]

SERVE_CORRECTION(q, theta_frozen, phi, codes, keys, allowed, text, L, decoder_start, B, K):
    built = BUILD_TREE(codes, keys, allowed)
    if built is a failure: return built
    tree, leafmap = built
    features = MAKE_CORRECTION_FEATURES(q,theta_frozen,tree,leafmap,text,L,decoder_start)
    return CORRECTED_RETRIEVAL(q,theta_frozen,phi,tree,leafmap,features,L,B,K)
```

Supply `MAKE_TRAINING_EXAMPLES` to `FIT_CORRECTION` with the state from `INITIAL_CORRECTOR`; feature dimension is the concatenated host/corpus vector width. `SERVE_CORRECTION` uses the same host adapter but needs neither relevance labels nor exact future masses. In an efficient implementation, cache document summaries and compute query/prefix features only for visited nodes. The explicit constructor computes them all for clarity and therefore carries full-tree work. A frozen corrector trained on another corpus may generalize poorly, so a zero-correction fallback remains available.

Choose the corrector's rate and duration on held-out query/corpus pairs by conditional cross entropy and end-to-end recall at a fixed decoding budget. Start with a short logarithmic learning-rate search around a numerically stable rate found by monitoring loss and residual magnitude; keep the frozen host rate at zero. There is no published rate for this proposal. If early residual growth causes very concentrated probabilities or worse held-out calibration, lower the rate or regularize the residual; if only the output layer learns, inspect whether its zero initialization has been escaped before changing warmup. A schedule should span the actual corrector-update budget, counting accepted updates consistently. Compare zero correction, learned correction and exact reference with identical beams and corpus subsets. Retuning benefit is separate from initial behavior preservation.

**Trace.** In the earlier restriction, local root probabilities are $0.5,0.5$ while exact targets favor `B`. At zero residual, the derivative with respect to the two residual logits is local probability minus target probability, positive for `A` and negative for `B`. With distinct hidden features, the output weight moves to favor `B`; hidden-layer weights do not yet move. If the supplied corpus summary is identical for two restrictions that require opposite corrections, no optimization setting can make that fixed input represent both targets.

**Support trace.** For allowed leaves `AA,BA`, root probabilities $0.6,0.4$, and next-token probabilities $(0,1)$ after `A` and $(1,0)$ after `B`, a width-two local or zero-correction beam drops `A` and returns `BA`. Width one can prune `B` first and returns `BEAM_EXHAUSTED`; the exact reference still finds mass $0.4$ and returns `BA`. A positive prefix whose base and target distributions are both $(1,0)$ contributes zero cross entropy because only the first target entry is consumed. It produces no NaN and does not consume a rejected-update attempt.

## Specific limits and candidate improvements

| Concrete limit | Implementable response and rejection comparison |
| --- | --- |
| Boolean prefix validity discards surviving probability mass. | Use the exact reference on small corpora or the proposed correction on larger ones. Reject a learned approximation if it worsens conditional cross entropy or final recall under matched corpus shifts. |
| Prefix sums can hide a strong individual document. | Compare a wider beam with exact enumeration at the same model weights. A max-descendant oracle gives a search target but computing it exactly already requires descendant information; do not call it a free score replacement. [S3] |
| Look-ahead relies on an approximate planner. | Measure both planner candidate recall and guided-decoder recall. For a query perturbation, keep sequential decoding fixed and swap only the plan as a diagnostic; the clean plan is unavailable in ordinary deployment. [S6] |
| Query-specific correction or caches become stale after a corpus change. | Version tree, leaf map, summaries and corrector inputs together. Rebuild changed descendant summaries before accepting requests. A model-version change invalidates model scores even if the tree is identical. |
| A first-step metric can conceal later pruning and code collisions. | Track surviving original document keys at each depth and evaluate final documents. The current fixed-length one-to-one implementation rejects collisions instead of assigning arbitrary credit. |
| Artificial tail weights dominate broad branches in a full corpus. | Repeat the diagnostic with a declared range of tail assumptions and a fully scored subset. Separate uncertainty in unscored relevance from actual decoder error. |

The exact future-mass identity is established prior mathematics, not a novel proposal. The concrete zero-initialized residual and its diagnostics are an engineering proposal here. Existing grammar-aligned sampling and tree-search methods solve neighboring versions of the problem under different output and scorer assumptions; this report makes no novelty claim.

Costs must include both construction and use. A validity tree has at most $1+NL$ nodes before prefix sharing. A straightforward diagnostic scans document rows and groups them by token, requiring work proportional to the examined rows. Beam retrieval makes at most $BL$ prefix scoring calls, but each call's host-model cost and vocabulary projection remain; uncached recomputation increases work further. Exact reference computation scores every internal allowed prefix and stores its mass, so its work can approach a full corpus scan per query. Corrector training additionally pays for exact targets and document representations. Query-specific summaries, tree traversal, validation runs and checkpoint state remain real costs even when the host model is frozen.

## Remaining gaps and sources

The exact conditional reconstruction and finite counterexamples are fully specified. The historical simulation outputs are not reproduced. The report does not certify all asymptotic proof steps, a trained universal relevance oracle, exact original query subsets, unprovided run files, or a general variable-length decoder. The released concentration helper and differing tail/cutoff settings prevent claiming that a default script invocation reproduces every displayed figure. These gaps limit evidence attribution; they do not prevent implementing the scoped diagnostic and decoding mechanisms above.

- **S1 — supplied primary manuscript.** Wu et al., [*Constrained Auto-Regressive Decoding Constrains Generative Retrieval*, arXiv:2504.09935v1](https://arxiv.org/abs/2504.09935v1), SIGIR 2025. Read supplied PDF pages 1–13, with methods and necessary proof material on pages 3–10.
- **S2 — official simulation release.** [Furyton/constrained-generation-in-gr at `d16d6730`](https://github.com/Furyton/constrained-generation-in-gr/tree/d16d6730e5b3a76b8b643a8fd644d733d3583f26). Inspected `synthetic_constraint.py`, `synthetic_constraint_general.py`, `synthetic_recall.py`, `synthetic_recall_temp.py`, `simulation_constraint_10k.py`, `simulation_constraint_full.py`, and `simulation_recall_full.py`, especially the named functions cited above.
- **S3 — predecessor search analysis.** Zhuo et al., [*Learning Optimal Tree Models under Beam Search*](https://proceedings.mlr.press/v119/zhuo20a/zhuo20a.pdf), ICML 2020, §4 and Proposition 1. This report uses its sufficient scorer condition, not its entire training algorithm.
- **S4 — related conditioning mechanism.** Park et al., [*Grammar-Aligned Decoding*, v1](https://arxiv.org/html/2405.21047v1), 2024, §§2–3, Eqs. 2–3. Its adaptive sampling converges toward the desired conditional distribution; it does not imply an exact finite-budget retrieval ranking.
- **S5 — related retrieval adaptation.** Zeng et al., [*Planning Ahead in Generative Retrieval*, v1](https://arxiv.org/html/2404.14600v1), SIGIR 2024, §3.2. Maximum approximate document scores guide prefixes; this is distinct from valid-completion mass.
- **S6 — later empirical qualification.** Mekonnen et al., [*Lost in Decoding?*, v1](https://arxiv.org/html/2604.23396v1), SIGIR 2026, §§3.4, 4–5. Its inference-time robustness study motivates plan-stability controls, not a universal conclusion about all look-ahead methods.

Sources were inspected on 2026-11-18. New external research was conducted using the available research guidance; no training data, model weights or executable implementation was installed.

## Review status

Document acceptance does not establish implementation execution, reproduced model quality or measured benefit from the proposed correction.
