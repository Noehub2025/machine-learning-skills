# Method study: graph convolution for semi-supervised node classification

Notation revision, 2026-11-09: mathematical expressions use LaTeX; executable-style pseudocode remains code. That notation revision changed only the presentation. The new NELL procedure reconstructs the incidence graph and identity expansion.

## Conclusion and scope

Kipf and Welling's graph convolutional network (GCN) combines node features with a fixed graph inside the predictor. Each layer applies the same learned feature transformation at every node, mixes neighboring representations using degree-normalized weights, and optionally applies a nonlinearity. The central engineering decision is whether this mixing preserves information needed by the target. Graph availability, node alignment, normalization, supervision masks, and the deployment graph are part of the method, not incidental data loading.

The useful contribution is a restricted, inexpensive propagation rule and its semi-supervised application. Earlier polynomial graph filters already avoided graph eigenvector computation and supported local, sparse computation. Later work weakens an explanation based only on deep nonlinear feature extraction: smoothing can account for useful behavior on some benchmarks, while also destroying distinctions. This does not establish a universal cause or a universal best graph model.

This study uses the supplied 14-page [paper, arXiv:1609.02907v4, 22 February 2017](https://arxiv.org/abs/1609.02907v4), published at ICLR 2017. All page numbers below are PDF pages. Sources were accessed on 2026-11-09. The supplied PDF has SHA-256 `a654f884db04a317b0f2414a83f2ba32a9f8442d29bcf1cb5f73f7af78a98070`. The official implementation is pinned to [commit 39a4089](https://github.com/tkipf/gcn/tree/39a4089fe72ad9f055ed6fdb9746abdcfebc4d81), dated 2020-09-26; it is evidence about that snapshot, not authentication of the exact 2017 experiments. No model code, numerical experiment, or training was run. Examples below are analytical derivations.

## Method coverage

| Supplied-paper component | Treatment here |
| --- | --- |
| Spectral filter, Chebyshev approximation, first-order restriction, parameter tying, renormalization; Eqs. 3–8, pp. 2–3 | Reconstruct the changes and the predecessor recurrence in “Construction and development.” |
| Two-layer predictor, labeled-node objective, sparse full-graph computation; Eqs. 2, 9–10, pp. 2–4 | Complete data-to-prediction and learning procedure in “Implement the method.” |
| Citation graphs, NELL representation, featureless runtime experiment; pp. 5–7 | Preserve representation and evaluation conditions; explain which settings transfer. NELL's dataset-specific conversion is not presented as a general relation-processing algorithm. |
| Propagation alternatives and depth/residual experiments; Table 3 and Appendix B | Explain what comparisons isolate; define the residual variant and its learning conditions. |
| Weisfeiler–Lehman analogy, Algorithm 1; Appendix A | Explain the update analogy and why it does not establish equal distinguishing power. |
| Random and trained karate embeddings; Eq. 13, Appendices A.1–A.2 | Give the embedding computation and an explicitly reconstructed classification head. Exact historical demo replication remains unverified. |
| Adjustable self-connections; Eq. 11, pp. 8–9 | Complete a positive, learnable version, marking added choices and its limitations. |
| Later explanations and improvements | Use selected primary passages to change attribution, caching, deployment, and extension decisions. This is not an exhaustive graph-learning survey. |

## Construction and development

Let a graph contain $N$ nodes. Let $A_{ij}$ be the nonnegative weight by which sender node $j$ is connected to receiver node $i$. The original method uses an undirected graph, so $A=A^\top$. Each row of $X\in\mathbb{R}^{N\times F}$ describes the corresponding node using the same $F$ feature meanings. A layer's output has one row per node, not one row per edge.

For nodes with positive degree, define $D_{ii}=\sum_j A_{ij}$ and normalized graph Laplacian $L=I-D^{-1/2}AD^{-1/2}$. A spectral filter is $Ug(\Lambda)U^\top X$, where $L=U\Lambda U^\top$: transform features into the eigenvector basis, scale spectral components, and transform back. Explicit $U$ is generally dense. It ties this representation to the particular graph and makes multiplication costly.

[Defferrard et al., 2016, §2.1, inspected v3](https://arxiv.org/html/1606.09375v3) replace that spectral calculation with a polynomial in $L$. For degree $p$, there are $p+1$ coefficient matrices, not $p$:

$$
\begin{aligned}
\bar L&=\frac{2L}{\lambda_{\max}}-I,\\
T_0&=X,\\
T_1&=\bar L X\qquad (p\ge1),\\
T_k&=2\bar L T_{k-1}-T_{k-2}\qquad (k=2,\ldots,p),\\
Y&=\sum_{k=0}^{p}T_k\Theta_k,\qquad
\Theta_k\in\mathbb R^{F\times d_{\mathrm{out}}}.
\end{aligned}
$$

Here $d_{\mathrm{out}}$ is the output width; compute only the terms required by $p$.

Here $\lambda_{\max}$ is the largest eigenvalue of the constructed normalized Laplacian $L$. Obtain it with a symmetric eigenvalue computation for the displayed predecessor and require it to be positive before division. If $L=0$, use the positive upper bound 2 as an explicit scaling convention, giving $\bar L=-I$, rather than dividing by zero. Each multiplication uses sparse edges; a degree-$p$ filter reaches at most $p$ hops. With isolated nodes, define inverse degree as zero and retain the stated $L$ convention. The later GCN derivation uses 2 as an approximation even when the actual largest eigenvalue differs. Defferrard's coefficient-count convention differs from the GCN paper's highest-degree notation; use the explicit index range above when implementing either.

GCN restricts the polynomial to first order. With $\lambda_{\max}\approx2$, this gives independent self and neighbor terms, $\theta_0X-\theta_1D^{-1/2}AD^{-1/2}X$. Tying $\theta_0=-\theta_1$ leaves a single coefficient multiplying $I+D^{-1/2}AD^{-1/2}$. The paper then **replaces** that operator with

$$
\begin{aligned}
\widetilde A&=A+I,\\
\widetilde d_i&=\sum_j\widetilde A_{ij},\\
S_{ij}&=\frac{\widetilde A_{ij}}{\sqrt{\widetilde d_i\widetilde d_j}}.
\end{aligned}
$$

This renormalization is not algebraic equality. It changes both neighbor and self weights. A learned scalar cannot generally undo a node-dependent change in degrees. Stacking first-order layers with nonlinearities is also not the same function as one unrestricted higher-degree polynomial. These restrictions reduce parameter freedom and couple depth to propagation distance. The resulting layer is $H_{\mathrm{next}}=\sigma(SHW)$, with a separate $W$ at each layer and sharing across all nodes (paper §2).

Earlier graph regularization places a smoothness penalty in the loss; this construction places the graph directly in the forward computation. Its core objective does not require a separate Laplacian penalty. Likewise, it propagates features and hidden representations, not supplied class labels.

## What the diagrams establish

All 14 supplied pages were visually inspected, including equations, Algorithm 1, figures, and tables; extracted text was used as a reading aid.

| Location | Visual reading and consequence |
| --- | --- |
| Fig. 1, p. 4 | Successive feature maps share one graph structure. Arrows connect feature computation across layers; observed labels attach to only some output nodes. The t-distributed stochastic neighbor embedding visualization shows Cora representations from a trained model with 5% labeled nodes; colors indicate classes. It illustrates a selected representation, not a quantitative causal comparison. |
| Fig. 2, p. 8 | Logarithmic axes show seconds per epoch against edge count from 1,000 to 10 million. CPU and GPU bars are averages over 100 epochs; the GPU star at the largest graph denotes memory exhaustion. Inputs are identity features, hidden width 32, and dummy labels, without dropout or weight regularization. This establishes measured scaling under those conditions, not real-task accuracy or a universal memory limit. |
| Algorithm 1, p. 11 | Updates repeat synchronously from previous node states until coloring stabilizes. The adjacent Eq. 12 replaces a hash-style neighborhood update with normalized, learned vector aggregation. It motivates a relationship, not an equivalence theorem. |
| Figs. 3–4, pp. 12–13 | Fig. 3 compares the karate graph colored by modularity communities with a selected untrained two-dimensional embedding. Fig. 4 shows iterations 25, 50, 75, 100, 200, and 300; outlined nodes are the four supervised nodes, and gray lines are graph edges. Axes are embedding coordinates, not accuracy; tanh bounds help explain the later corner saturation. |
| Fig. 5, p. 14 | Three panels show accuracy versus 1–10 layers. Solid curves use residual connections; dashed curves do not. Train and test curves differ; shading is standard error across five folds. This uses all labels in cross-validation and 400 epochs without early stopping, unlike the sparse-label main experiment. Better deep-model training does not imply better generalization. |

## Evidence and possible causes

The main citation experiment uses an undirected binary version of each citation graph, bag-of-words features, 20 training labels per class, 500 validation labels, and 1,000 test nodes. All graph features are available during learning. Validation labels count toward the practical labeling requirement even though they do not enter the training loss. Table 2 reports mean test accuracy over 100 random weight initializations on fixed splits: Citeseer 70.3%, Cora 81.5%, Pubmed 79.0%; the best listed Planetoid values are 64.7%, 75.7%, and 77.2%. These results compare complete methods and recipes, not only the propagation equation (paper §§5.1–5.2 and §6.1/Table 2, pp. 5–7).

Table 3 is a closer intervention: it changes propagation in the same two-layer classification setup. The graph-free multilayer perceptron obtains 46.5%, 55.1%, and 71.4%, while the renormalized GCN obtains the values above. However, Chebyshev degree 2 reaches 81.2% on Cora. Different filters also change parameter freedom, receptive fields, and regularization application. The table supports useful graph mixing in this setting; it does not isolate one universal explanation for the complete improvement.

The paper's separate ten-random-split results are Citeseer $67.9\pm 0.5$, Cora $80.1\pm 0.5$, Pubmed $78.9\pm 0.7$, and NELL $58.4\pm 1.7$ percent, with standard errors. NELL's fixed-split result is 66.0% (§6.1/Table 2, p. 7). Do not confuse split variation with the 100 initializations or discard it when selecting deployment expectations. Its entity/relation-node representation expands features to 61,278 columns (§5.1, pp. 5–6). That example establishes a particular transformed-graph application, not native typed-edge reasoning.

**NELL construction.** Use the preprocessing graph's stable entity and relation-role node IDs. Each retained directed fact supplies a subject and an object incidence. If starting from raw triples, the transformation requires the two role-node keys used by the chosen preprocessing scheme. Preserve its sharing of role nodes across facts. Inventing fresh nodes for every occurrence or merging every predicate name into a single node changes the graph. A port can consume the published bipartite adjacency directly. The pinned GCN repository's citation loader does not implement the NELL conversion. [Kipf and Welling §5.1](https://arxiv.org/pdf/1609.02907) · [Planetoid §4.3 and dataset interface](https://proceedings.mlr.press/v48/yanga16.pdf) · [Released data interface](https://github.com/kimiyoung/planetoid#preprocessed-datasets)

~~~text
# keyed_entity_text is sparse; rel_ids and role incidence come from the same graph export.
entities = ordered_entity_ids; R = ordered_relation_role_ids; F = text_feature_count
row = stable_index(entities ++ R); rid = stable_index(R)
A = sparse_zeros(len(row),len(row)); X = sparse_zeros(len(row),F+len(R))
for entity in entities: X[row[entity],:F] = keyed_entity_text[entity]
for role in R: X[row[role],F+rid[role]] = 1
for entity,role in bipartite_incidence:           # both endpoint roles represented separately
    A[row[entity],row[role]] = A[row[role],row[entity]] = 1
label = fill(len(row),unused_label); assigned = all_false(len(row))
for split in [train,validation,test]:
    mask[split] = all_false(len(row))
    for e,class_id in labeled_entities[split]:
        require e in entities and class_id in vocabulary and not assigned[row[e]]
        assigned[row[e]] = mask[split][row[e]] = true; label[row[e]] = index_in(vocabulary,class_id)
A1 = A + identity(len(row)); d = row_sum(A1)
S = diag(d**(-0.5)) @ A1 @ diag(d**(-0.5))
return S,row_normalize_nonempty_rows(X),mask,label,row,rid
~~~

Two role IDs have different feature columns even when their incident entities have identical text. For this dataset $5{,}414+55{,}864=61{,}278$ sparse input columns. The identity coordinate selects a particular first-layer weight row. Reordering roles without permuting those weights changes predictions. A new graph can reuse text columns with the same vocabulary. New role IDs require newly initialized weight rows, zero new optimizer slots on continuation and training evidence. A shared role encoder would be a different inductive model. Exact historical role keys and training masks require matching preprocessing artifacts.

**NELL's labeling budget needs qualification.** Table 1 lists 210 classes, 65,755 total nodes, and label rate 0.001, defined in §5.1 as the fraction of all nodes used as labeled training examples. Yet the NELL paragraph on p. 6 says one example per class. Exactly 210 training labels would imply about 0.319% of all graph nodes, or 2.12% of the 9,891 entity nodes, not 0.1%. The cited [Planetoid protocol, Yang et al., 2016, §4.3, p. 8](https://proceedings.mlr.press/v48/yanga16.pdf) explains that a nominal labeling parameter $\beta$ selects $\max(\beta n_{\mathrm{class}},1)$ examples for each class containing $n_{\mathrm{class}}$ entities. Its minimum makes the realized fraction differ from $\beta$. This helps explain the descriptions but does not authenticate the exact GCN training mask. Preserve the published scores as observations under the stated split; verify actual labeled-node counts, class coverage, and the denominator before making labeling-cost or exact-reproduction claims. The conditional arithmetic above is not a newly verified historical count.

External research addressed three decisions, using `ml-research` to relate methods and assess explanations:

1. **Must nonlinear depth explain the gain?** [Wu et al., 2019, §§2.2 and 5.1, Table 2](https://proceedings.mlr.press/v97/wu19e/wu19e.pdf) remove intermediate nonlinearities and collapse feature matrices into $S^KX\Theta$. Their citation results are competitive under a separately tuned recipe, including a different learning rate and per-dataset regularization search. This supports testing the need for nonlinear transformations; it does not prove their irrelevance under matched tuning. The exact collapse applies to the linear forward expression, not to factorized parameter learning or the original dropout and regularization. Cached propagated features require fixed $S$ and $X$.
2. **Why can more propagation hurt?** [Li et al., 2018, inspected v1, §3, Theorem 1](https://arxiv.org/pdf/1801.07606v1) analyze repeated Laplacian smoothing. For our symmetric $S$ on a connected undirected graph with positive self-loops, a direct check gives $S\sqrt{\widetilde d}=\sqrt{\widetilde d}$. Repeated *linear* propagation approaches that degree-weighted stationary subspace; ordinary row means instead have a constant stationary vector. This is not a theorem that every trained nonlinear GCN collapses identically. It adds an information-loss explanation to the original paper's optimization/overfitting account, with different remedies. The cited theorem displays an inverse-square-root degree exponent, while adjacent prose describes square-root behavior. Our statement follows directly from the defined $S$, rather than copying the inconsistent exponent.
3. **Does useful mixing transfer to every graph?** [Zhu et al., 2020, v2, §3.1.1](https://arxiv.org/html/2006.11468v2) study heterophily, where connected nodes often have different labels or features, and motivate separating a node's own representation from its neighbors before combining them. Their conditional theory and experiments challenge a universal smoothing recommendation. Do not estimate target-graph suitability using hidden test labels. Use the edge-generating mechanism and permitted labeled examples, and compare on a deployment-matched validation split.

A discriminating comparison would hold features, splits, labeling budget, selection effort, and reported resource use fixed while varying graph-free prediction, normalized linear propagation, nonlinear propagation, and self/neighbor mixing. It would inspect both task error and information loss as distance increases. This is a proposed comparison, not a required experiment for accepting this document. Attribution remains conditional; the implementation rules below do not depend on proving one exclusive cause.

## Implement the method

### 1. Establish node identity and usable information

Choose a stable map $\mathrm{node\_id}\mapsto\mathrm{row}\in\{0,\ldots,N-1\}$. Apply it to edge endpoints, feature rows, labels, and boolean training/validation/test masks. Preserve the reverse map for outputs. Check unique identifiers, feature width, class vocabulary, disjoint masks, nonempty labeled training/validation sets, and valid class indices. Unknown labels have no class value and must never become an extra class or a zero-label training target.

The transductive task permits the prediction nodes' features and incident graph edges during training, while withholding their labels. This permission is part of evaluation design. For future-node deployment, construct each training graph from information available at that time instead. A mask cannot repair graph edges derived from future events or held-out labels.

The released [loader and preprocessing](https://github.com/tkipf/gcn/blob/39a4089fe72ad9f055ed6fdb9746abdcfebc4d81/gcn/utils.py) reorder test rows and handle missing Citeseer test indices. Reproducing a file format requires reproducing that alignment, including zero feature rows for isolated nodes; sorting edges without applying the same identifier map everywhere is insufficient.

For the citation-style binary graph, collapse duplicate unordered edges by union, remove raw self-edges, and insert each non-self edge in both directions with weight 1. Then add one unit self-loop per node. This is the taught input contract. For a weighted graph, first define the meaning of duplicate observations and existing self-weights; use nonnegative symmetric weights and record that departure. Do not silently sum reciprocal records or apply self-loop preprocessing twice.

For nonnegative bag-of-words features, match the released row normalization: divide each nonzero row by its feature sum; keep an all-zero row zero. This is not a rule for signed or continuous measurements, whose row sum can vanish through cancellation. A different feature transform must preserve feature meanings and be fitted only on the information allowed by the task.

```text
prepare_citation(node_ids, features_by_id, raw_edges, labeled_splits):
    require distinct node_ids; row = {id: i for i,id in enumerate(node_ids)}
    X = sparse_zeros(count(row), feature_width)
    for id,values in features_by_id:
        require all(values >= 0)
        if sum(values) > 0: X[row[id],:] = values / sum(values)
    unordered = {(min(row[a],row[b]), max(row[a],row[b])) for a,b in raw_edges if a != b}
    A = {(i,j,1) for i,j in unordered} union {(j,i,1) for i,j in unordered}
    for split in [train,validation,test]:
        mask[split] = all_false(count(row))
        for id,class_id in labeled_splits[split]:
            require id was not assigned before and class_id in class_vocabulary
            mask[split][row[id]] = true; label[row[id]] = index(class_id)
    require nonempty train and validation masks
    return X, A, mask, label, node_ids
```

The input uses keyed rows. For the historical Planetoid files, the release first expands missing Citeseer indices and reorders the test rows. A missing feature row represents an explicit zero vector under that loader's contract. The preceding NELL procedure uses its own keyed role-node and feature interface. [Author code at 39a4089, `load_data` and `preprocess_features`](https://github.com/tkipf/gcn/blob/39a4089fe72ad9f055ed6fdb9746abdcfebc4d81/gcn/utils.py)

### 2. Build the sparse propagation operator

Store only nonzero $(\mathrm{receiver},\mathrm{sender},\mathrm{weight})$ entries. The following does not allocate a dense $N\times N$ matrix:

```text
# A already satisfies the symmetric, no-self-edge input contract.
entries = entries_of_A plus (i, i, 1) for every node i
d = zeros(N)
for (i, j, a) in entries:
    d[i] += a
for (i, j, a) in entries:
    S_entry[i,j] = a / sqrt(d[i] * d[j])

mix(S, V):                         # V: N × q
    U = zeros(N, q)
    for (i, j, s) in S_entries:
        U[i,:] += s * V[j,:]
    return U
```

Degrees are computed after adding self-loops. They are positive even for isolated nodes; an isolated node has $S_{ii}=1$. For this symmetric operator $S^\top=S$, but symmetric normalization does **not** generally make each row sum to one. Cache $S$ only while adjacency, edge weights, and self-loop weights remain fixed. Persist its node order with the cache.

### 3. Compute logits and the actual objective

Choose hidden width $h$ and number of classes $C$. Learn $W_0\in\mathbb{R}^{F\times h}$ and $W_1\in\mathbb{R}^{h\times C}$, shared across nodes but not across layers. There are no biases in this taught variant, matching the released layer default. Let $\operatorname{drop}(V,p,\mathrm{training})$ return $V$ in evaluation; otherwise independently keep each element with probability $1-p$ and multiply kept values by $\frac{1}{1-p}$, with $0\le p<1$. For sparse $X$, sample only stored nonzero values. This samples a feature mask, not graph edges. Save sampled masks for differentiation.

```text
forward(X, S, W0, W1, training):
    Xd = drop(X, p, training)           # N × F
    B0 = Xd W0                         # N × h
    T0 = mix(S, B0)                    # N × h
    H  = max(T0, 0)                    # elementwise rectified linear unit
    Hd = drop(H, p, training)          # a new independent mask
    Q  = mix(S, Hd W1)                 # N × C logits
    return Q

supervised_loss(Q, labeled_rows):
    # Only access labels for the supplied nonempty set of rows.
    for i in labeled_rows:
        m = max_c Q[i,c]
        log_normalizer = m + log(sum_c exp(Q[i,c] - m))
        loss_i = log_normalizer - Q[i, label[i]]
    return mean(loss_i)

```

$$
\mathcal{L}_{\mathrm{train}}=\operatorname{supervised\_loss}(Q,\mathrm{train\_rows})+\frac{\lambda}{2}\sum_{f=0}^{F-1}\sum_{j=0}^{h-1}(W_0)_{fj}^2.
$$

$\lambda$ here is the coefficient of the squared-weight penalty, not the adjustable self-loop weight introduced later. The paper's Eq. 10 writes a labeled-node sum. The pinned [metrics](https://github.com/tkipf/gcn/blob/39a4089fe72ad9f055ed6fdb9746abdcfebc4d81/gcn/metrics.py) implement a labeled-node mean and its [model](https://github.com/tkipf/gcn/blob/39a4089fe72ad9f055ed6fdb9746abdcfebc4d81/gcn/models.py) applies the penalty to first-layer variables. Changing sum to mean without adjusting the penalty changes relative regularization. This objective uses an ordinary differentiable penalty, not decoupled optimizer weight decay.

For differentiation, set $G_{i,:}=\frac{\operatorname{softmax}(Q_{i,:})-\operatorname{one\_hot}(\mathrm{label}_i)}{n_{\mathrm{train}}}$ on training rows and zero elsewhere. Softmax subtracts each row maximum before exponentiation and normalizes across $C$ classes. Work backward: $G_{B_1}=S^\top G$, $\nabla_{W_1}\mathcal{L}=H_d^\top G_{B_1}$, then $G_{H_d}=G_{B_1}W_1^\top$. Multiply by the saved hidden dropout mask and scale, then by $\mathbf{1}_{T_0>0}$ (choose derivative 0 at zero). This gives $G_{T_0}$. Set $G_{B_0}=S^\top G_{T_0}$ and $\nabla_{W_0}\mathcal{L}=X_d^\top G_{B_0}+\lambda W_0$. Feature inputs and $S$ are fixed, not optimized. All nodes still participate; unlabelled nodes can affect gradients through paths to supervised outputs. Do not detach their representations or propagate labels as features.

The [released layer](https://github.com/tkipf/gcn/blob/39a4089fe72ad9f055ed6fdb9746abdcfebc4d81/gcn/layers.py) projects features before sparse propagation. Associativity permits $S(XW)=(SX)W$ for that linear substep; moving a nonlinearity or dropout across $S$ is not equivalent. Caching $SX$ would also change training if fresh input dropout is part of the intended computation.

### 4. Initialize, update, stop, and predict

Initialize every $a\times b$ weight matrix independently from uniform $\left[-\sqrt{\frac{6}{a+b}},\sqrt{\frac{6}{a+b}}\right]$, matching [the pinned initializer](https://github.com/tkipf/gcn/blob/39a4089fe72ad9f055ed6fdb9746abdcfebc4d81/gcn/inits.py). Record the random seed and split separately. Use full-graph forward/backward passes with losses restricted by the training mask.

For a fully specified teaching optimizer, use Adam with learning rate $\eta$, moments $m=v=0$ for each trainable parameter, $\beta_1=0.9$, $\beta_2=0.999$, and $\epsilon=10^{-8}$. At update $t=1,2,\ldots$, compute the gradient $g$ at the current parameters, then $m\leftarrow\beta_1m+(1-\beta_1)g$, $v\leftarrow\beta_2v+(1-\beta_2)(g\odot g)$; set $\widehat m=\frac{m}{1-\beta_1^t}$, $\widehat v=\frac{v}{1-\beta_2^t}$ and subtract $\eta\frac{\widehat m}{\sqrt{\widehat v}+\epsilon}$ elementwise. Here $\odot$ denotes elementwise multiplication; square roots and division in these array updates are also elementwise. These explicit optimizer choices complete this tutorial; the original paper specifies Adam but not every numerical convention.

The paper's citation recipe uses $h=16$, $p=0.5$, $\eta=0.01$, $\lambda=5\times10^{-4}$, and at most 200 epochs. NELL uses $h=64$, $p=0.1$, $\lambda=10^{-5}$. These are published settings, not defaults validated for another domain. For the taught loop, validate after each update with dropout disabled, select the lowest validation cross-entropy, stop after ten consecutive epochs without strict improvement or at the epoch limit, and restore that checkpoint. Start best loss at infinity; copy weights when it improves and reset the counter. On a tie, retain the earlier checkpoint. If resuming training, also restore moments, update count, and random-generator state; for prediction only weights, feature transformation, graph contract, and class mapping are required.

This stopping rule is an **explicit teaching choice**, not an exact replication claim. Paper §5.2, p. 6, describes ten-epoch validation stopping; the pinned [training script](https://github.com/tkipf/gcn/blob/39a4089fe72ad9f055ed6fdb9746abdcfebc4d81/gcn/train.py) instead compares the current validation loss with the mean of the previous ten after its warmup condition, includes the regularization term, and evaluates the final weights without restoring the best. Reproducing its numbers requires choosing that historical behavior consistently.

At prediction, use dropout-free $Q$, output row-wise probabilities and $\operatorname*{arg\,max}_c Q_{ic}$, and map rows and classes back to identifiers. Accuracy is the number correct divided by the number of evaluated labeled nodes. Test labels are used only after model selection. For a fixed transductive graph, evaluate the same graph and features used during learning. For a new graph, reconstruct $S$ and recompute representations; copying weights alone does not establish valid generalization.

For a new task, choose settings within a declared resource budget using validation that reflects deployment. If training error remains high while validation tracks it, consider feature quality, hidden width, or optimization before assuming another graph layer is needed. If training improves but validation worsens, examine regularization and label/split mismatch. Increase propagation distance only when relevant evidence lies beyond the current neighborhood; monitor whether nearby nodes become harder to distinguish. Compare settings with equal selection budgets and include validation labels in the resource account.

```text
best = +infinity; stale = 0; selected = none
adam_state = (zeros_like([W0,W1]), zeros_like([W0,W1]), t=0)
for epoch in [1,max_epochs]:
    Q = forward(X,S,W0,W1,true)
    L = supervised_loss(Q, indices(mask[train])) + lambda/2 * sum_elements(W0**2)
    g = gradients(L,[W0,W1]); candidate = Adam([W0,W1], g, adam_state)
    if any nonfinite entry in L, g or candidate: stop with numerical failure
    W0,W1,adam_state = candidate
    Qval = forward(X,S,W0,W1,false)
    val = supervised_loss(Qval, indices(mask[validation]))
    if not finite(val): stop with numerical failure
    if val < best: best = val; selected = copy(W0,W1); stale = 0
    else: stale += 1
    if stale == 10: break
if selected is none: return no_selected_model with termination status
Qtest = forward(X,S,selected.W0,selected.W1,false)
for i where mask[test][i]:
    p = softmax(Qtest[i,:]); output[node_ids[i]] = (p, class_id[first_argmax(p)])
```

Two reversed records for the same citation produce one off-diagonal entry per direction. A third node with no edges gets only its self-loop. If only that node is labeled for training, the classification loss counts one row and the penalty still counts each entry of the first weight matrix once. The checkpoint and stopping rule above are the teaching policy in §4.

### 5. Work through a boundary and account for cost

Take a path $0\!\text{—}\!1\!\text{—}\!2$ plus isolated node $3$, unit edges, and one self-loop each. Then $d=(2,3,2,1)$. The diagonal of $S$ is $\left(\frac12,\frac13,\frac12,1\right)$, and each path edge has weight $\frac{1}{\sqrt6}$. For one feature $X=(1,0,0,2)^\top$, one scalar channel weight equal to 1, and no dropout, the first mixed representation is $\left(\frac12,\frac{1}{\sqrt6},0,2\right)^\top$. It is nonnegative, so ReLU changes nothing. A second such linear propagation gives $\left(\frac{5}{12},\frac{5}{6\sqrt6},\frac16,2\right)^\top$. Thus node 2 receives a two-hop signal, while the isolated node retains its own feature. This scalar example checks propagation, not a multi-class classifier or measured accuracy.

The first row sum is $\frac12+\frac{1}{\sqrt6}$, not 1. With no non-self edges, $S=I$ and the model reduces to a shared two-layer feature predictor. Computing degrees before adding loops, averaging by receiver degree only, or treating an unlabeled node as absent gives a different model. Identical matrix shapes cannot detect an incorrect node permutation.

Let $M=\operatorname{nnz}(S)$, counting both directed storage entries and loops, and $Z=\operatorname{nnz}(X)$. One two-layer **forward pass** costs approximately $T_{\mathrm{forward}}=\mathcal{O}(Zh+Mh+NhC+MC)$ with sparse input projection. Reverse operations on these products have comparable kernel costs. Let $P=Fh+hC$ be the number of learned parameters. A **complete training update** additionally requires $\mathcal{O}(P)$ work to materialize parameter gradients, apply the ordinary whole-matrix penalty, and update every parameter and its Adam moments. Thus its cost is $\mathcal{O}(Zh + Mh + NhC + MC + P)$, not just the sparse propagation expression. The penalty alone processes all $Fh$ first-layer entries; neither sparse features nor a target-node batch restricts it to active rows. The same parameter-work rule applies to every learned variant below, using that variant's full parameter count.

Validation is a separate dropout-free forward pass plus labeled-row loss computation. The taught loop performs it after every update, so add that evaluation cost when estimating a full training run. Storage includes $\mathcal{O}(M+Z+Nh+NC+P)$ for graph, inputs, activations, weights, and optimizer state; Adam keeps two parameter-sized moment arrays, with further constant-factor temporary and gradient buffers. Dense inputs replace $Z$ by $NF$. With identity features, the first parameter matrix is $N\times h$: sparse identity storage removes neither its storage nor its ordinary dense update cost. Full-graph inference has the forward cost and needs weights and activations, but no parameter-update work, gradients, or optimizer moments. This is why “linear in edges” alone is an incomplete resource estimate.

### 6. Reconstruct the appendix procedures without changing their claims

**Color refinement analogy.** The paper's Algorithm 1 is a simplified hash-of-neighbors account. Start from supplied discrete node attributes encoded consistently as integer colors; for an unattributed graph, assign every node the same initial color. These are input descriptors, not the classification targets: do not initialize them with withheld class labels. An implementation of actual one-dimensional Weisfeiler–Lehman refinement should encode the current color and the *multiset* of neighbor colors, assign a shared new integer to each distinct tuple, update all nodes synchronously, and stop when the partition no longer splits. Ordinary sums of arbitrary integer color labels lose information: $\{1,3\}$ and $\{2,2\}$ collide. GCN instead sums normalized real vectors and transforms them; this need not be injective. [Xu et al., 2019, v3, §§2–5](https://arxiv.org/html/1810.00826v3) make the dependence on aggregation expressiveness explicit. Their mean-based example is not a replacement for the precise symmetric normalization above.

**Karate embeddings.** Use the 34-node graph, $X=I_{34}$, and $S$ above. With independently initialized matrices of shapes $34\times 4$, $4\times 4$, and $4\times 2$, compute $E=\tanh\!\left(S\tanh\!\left(S\tanh(SXU_0)U_1\right)U_2\right)$. Elementwise $\tanh(z)=\frac{\exp(2z)-1}{\exp(2z)+1}$ should use a numerically stable primitive; its derivative is $1-\tanh^2(z)$. The random version makes no updates and plots each row's two coordinates. Node order must match identity columns and the initial weights; the plot is a selected example, not an accuracy guarantee.

For a complete *teaching reconstruction* of the trained demonstration, add $V\in\mathbb{R}^{2\times4}$ and $b\in\mathbb{R}^4$, with logits $EV+b$, because two embedding coordinates alone cannot form probabilities over four communities. Initialize $V$ by the same uniform rule and $b=0$. Use one labeled node per class, the mean cross-entropy above, no added dropout or weight penalty, and 300 Adam updates at learning rate 0.01; differentiate through the head and all three tanh layers. Its optimizer work and moments cover all three embedding matrices, the head matrix, and its bias, following the full-parameter rule above; the untrained embedding performs no updates. Plot $E$ with dropout-free inference at the stated iterations. Appendix A.2, p. 12, explicitly adds a softmax layer; the [author's demonstration description](https://tkipf.github.io/graph-convolutional-networks/) describes the embedding and training visualization. Neither specifies this affine head and all training details; these are declared completions, not verified historical settings. Community labels are the supplied modularity partition, not a claim about external ground truth. Without that partition and the exact four selected nodes, the particular figure cannot be reproduced.

**Residual depth variant.** For total depth $L\ge 2$, use input projection $H_1=\operatorname{ReLU}(SXW_0)$, then for hidden layers $l=1,\ldots,L-2$ set $H_{l+1}=\operatorname{ReLU}(SH_lW_l)+H_l$, with every hidden width equal to $h$, and final logits $Q=SH_{L-1}W_{L-1}$. Add the identity path *after* ReLU, as in Eq. 14. For $L=2$ there is no hidden-to-hidden skip; $L=1$ is the separate linear case $Q=SXW_0$. The addition needs equal node order and width. Learn each matrix independently; gradients include the identity path.

To reconstruct Appendix B, apply dropout to inputs of the first and last layers only, the first-layer penalty, width 16, rate 0.5, Adam rate 0.01, and 400 epochs without early stopping. For the one-layer case, apply input dropout once, since first and last are the same layer. Five folds use all available labels across train/test; do not import its accuracy into the main sparse-label setting. The layer-input dropout convention completes unspecified placement details.

Each extra hidden layer adds $h^2$ parameters, $\mathcal{O}(Nh^2+Mh)$ forward work, comparable reverse-product work, and $\mathcal{O}(Nh)$ training activations. Complete updates also include parameter work for $P_L=Fh+(L-2)h^2+hC$ when $L\ge 2$, or $P_1=FC$. Thus dense optimizer work grows with the additional matrices even if propagation is restricted. Evaluation passes are separate, as above. There is no evidence here that residual paths eliminate smoothing.

## Use and adapt the method

| Scenario | Objects, required changes, and decision |
| --- | --- |
| Citation or document graph | Nodes are documents; edges encode known relations; features describe documents; targets are document classes. The original transductive setup fits only when the complete prediction graph is available. A graph built using held-out labels is invalid. |
| Sensor network | Nodes are sensors; current or historical measurements are features; physical links define adjacency; outputs may be sensor-state classes. This reuses spatial propagation. The original static predictor has no temporal state, forecast horizon, or causal time construction; those need a separate design before forecasting claims. Future measurements cannot enter present features. |
| Molecular data | Atoms can be nodes with atom attributes and bonds as edges. A node-level target fits the output shape; molecule-level prediction needs a graph-level readout, graph labels, and splits by independent molecules. Bond types and geometry are absent from the original scalar adjacency rule. This is a proposed mapping, not a complete molecular model taught here. |
| Knowledge graph | Collapsing directed typed relations into undirected adjacency loses distinctions such as subject/object roles. NELL's relation-node transformation does not establish that arbitrary relation semantics survive. Reject the plain mapping when the target depends on those distinctions; investigate an explicitly typed, directed construction. |
| New nodes or new graphs | Shared feature transformations are reusable when feature and class semantics agree. Recompute graph normalization on the permitted graph and validate the arrival conditions. Identity features require an $N\times h$ node-specific table and are not a reusable description of unseen nodes. Architecture reuse is different from reusing learned weights. |

[Hamilton et al., 2017, inspected v4, §3.1 and Appendix A](https://arxiv.org/html/1706.02216v4) provide an inductive sampling-and-aggregation design. Its sampled neighborhoods and aggregation choices are a changed method, not a transparent memory optimization of exact full-graph GCN. This study uses it to identify a relevant alternative; it does not teach its complete training pipeline.

An exact memory-limited evaluation of the taught two-layer model can instead compute only required dependencies. For target rows $B$, form $U$, their neighbors including themselves, then $V$, all neighbors of $U$. Retain global node identifiers and the **full permitted graph's degrees**. Compute $H_U=\operatorname{ReLU}(S_{U,V}X_VW_0)$ and $Q_B=S_{B,U}H_UW_1$, using rectangular sparse slices. This has the same deterministic outputs as full-graph evaluation. Do not renormalize an induced subgraph or omit outer-node degrees.

For training on a batch of labeled targets, instead compute $H_U=\operatorname{ReLU}\!\left(S_{U,V}\operatorname{drop}(X_V,p,\mathrm{true})W_0\right)$ and $Q_B=S_{B,U}\operatorname{drop}(H_U,p,\mathrm{true})W_1$. Use independent input and hidden masks, but one shared sampled value for each node/channel within its respective layer when dependencies overlap. Include the first-layer penalty once per update; a minibatch update is not the same optimization trajectory as one full-batch update. It is exact for that batch's objective and sampled masks.

The dependency-slice **forward cost** is $T_{\mathrm{batch}}=\mathcal{O}\!\left(\operatorname{nnz}(X_V)h+\operatorname{nnz}(S_{U,V})h+\lvert U\rvert hC+\operatorname{nnz}(S_{B,U})C\right)$, plus dependency lookup. Reverse products have comparable local costs, but the complete training update is $\mathcal{O}(T_{\mathrm{batch}}+P)$ with $P=Fh+hC$ and full parameter moments, in addition to dependency lookup. For $X=I_N$, even a fixed-size batch in a bounded-degree graph retains $N\times h$ first-layer parameters and $\mathcal{O}(Nh)$ whole-matrix penalty/Adam work. Sparse feature gathering does not remove that work; avoiding it would require a separately justified change to the optimization/regularization computation. If retaining validation after every update, add its separate evaluation pass, which the base loop computes on the full graph. Training stores local activations plus full parameters, gradients, and moments. High-degree neighborhoods can still approach the full graph.

Graph changes couple multiple decisions. New edges alter endpoint degrees, which alter other incident normalized weights as well; recompute affected normalization and all affected downstream representations before using a cache. A learned edge or self-loop weight likewise invalidates a fixed $S$ cache. A signed or directed adjacency is outside the nonnegative symmetric assumptions; replacing it requires a new normalization and an explicit direction of information flow, not merely a compatible matrix shape.

## Specific limits and candidate improvements

These are restrictions of operations, not just missing experiments. The following extensions are complete local alternatives to the core predictor; their effects remain proposals for a new task.

### Adjustable self-information: develop the paper's own suggestion

Unit self-loops fix a node's self contribution relative to its neighbors. For degree $d_i$ before loops, its self coefficient is $\frac{1}{d_i+1}$, which can be small for a hub even when its own features matter. The paper already proposes $A+\lambda I$ in Eq. 11. Thus learning a self-weight is not a new invention.

To make that suggestion implementable, use one scalar $\rho$ shared by both layers and all nodes; set positive $\tau=\log(1+\exp\rho)$ with a stable softplus primitive and initialize $\rho=\log(\exp(1)-1)$ so $\tau=1$. Each forward pass constructs $(S_\tau)_{ij}=\frac{A_{ij}+\tau\mathbf{1}_{i=j}}{\sqrt{(d_i+\tau)(d_j+\tau)}}$ and substitutes it in both mixes. Keep the same two weights, objective, dropout, and Adam loop; optimize $\rho$ with the same optimizer but do not include it in the first-layer squared-weight penalty. Save and restore it and its moments with the other parameters. Raw $A$, raw degrees, and edge indices can be cached; normalized values cannot.

Differentiate through both the self numerator and degrees. For $b=A_{ij}+\tau\mathbf{1}_{i=j}$ and $r_i=d_i+\tau$,

$$
\frac{\partial(S_\tau)_{ij}}{\partial\tau}=\frac{\mathbf{1}_{i=j}}{\sqrt{r_i r_j}}-\frac{(S_\tau)_{ij}}{2}\left(\frac1{r_i}+\frac1{r_j}\right).
$$

Sum contributions from both layers and multiply by $\frac{\mathrm{d}\tau}{\mathrm{d}\rho}=\frac{1}{1+\exp(-\rho)}$. For an isolated node, $S_{ii}=1$ and this derivative cancels to zero, a useful analytical check. Guard numerical underflow of $\tau$ if extreme values arise; use a documented positive floor if necessary and acknowledge the altered parameterization.

The extra scalar adds negligible parameter state, $\mathcal{O}(M+N)$ normalization and scalar chain-rule bookkeeping, and $\mathcal{O}(M)$ normalization storage. Obtaining its upstream gradient also requires channel-wise products: for $U=\operatorname{mix}(S,V)$ with upstream $G_U$, each entry contributes $\left\langle(G_U)_{i,:},V_{j,:}\right\rangle$ to $(\nabla_S\mathcal{L})_{ij}$. Both layers therefore add $\mathcal{O}(Mh+MC)$ work before contraction with $\frac{\partial S_\tau}{\partial\tau}$; the overall propagation order remains the same as the base model, but its constant cost increases. Complete updates also retain the base model's full parameter work, now with $P+1$ parameters; normalization costs do not replace that term. At inference, compute $S_\tau$ once for a fixed graph and fitted scalar. Larger $\tau$ favors own information; as $\tau$ grows far beyond degrees the operator approaches identity. Inspect validation error by degree and learned $\tau$; a shared value cannot independently choose a weight for every node, relation, or feature channel. The heterophily literature above suggests that preserving self and neighbor channels separately can address a stronger information-loss problem. Reject this scalar extension if it fails to improve deployment-matched validation beyond a fixed self-weight or merely hides graph construction errors.

### More reach without more learned graph layers

A two-layer GCN cannot use a feature beyond two hops. Stacking more learned graph layers also adds transformations, parameters, and smoothing. [Klicpera et al., 2019, inspected v5, §3](https://arxiv.org/html/1810.05997v5) separate node prediction from propagation with restart. The following defines an alternative based on approximate personalized propagation of neural predictions (APPNP), not a new method claim:

```text
# Use the base W0, W1 shapes, initialization, dropout, objective, and Adam loop.
# Replace only the forward procedure. alpha and K are fixed hyperparameters.
H = drop(max(drop(X, p, training) W0, 0), p, training) W1  # N × C logits
P = H
for k = 1,...,K:
    P = (1-alpha) * mix(S, P) + alpha * H
Q = P                                # apply cross-entropy to these logits
```

Choose integer $K\ge 0$ and $0<\alpha\le 1$; $K=0$ or $\alpha=1$ gives the node-only predictor. The restart source is the same differentiable $H$ at every iteration, not labels, previous-epoch logits, or detached predictions. Backpropagate through every iteration and every restart contribution; apply softmax only to final logits. Recompute $H$ and reset $P=H$ on each forward. This version adds no propagation dropout and is not an exact reproduction of every published APPNP training setting. Prediction uses the same loop without dropout.

Larger $K$ increases reachable distance and runtime; larger $\alpha$ retains more own prediction and reduces remote influence. Select them jointly within a graph-memory and latency budget using the task's validation split. A residual change $\lVert P_{\mathrm{next}}-P\rVert$ can diagnose convergence, but the trained and evaluated fixed $K$ must match; stopping earlier changes the taught finite-step model. The restart operator has contraction factor at most $1-\alpha$ in Euclidean norm for the symmetric $S$, so smaller $\alpha$ may need more iterations. Do not assume more distance helps when edges mix incompatible targets.

The node predictor's forward cost is $\mathcal{O}(Zh+NhC)$ and propagation adds $\mathcal{O}(KMC)$. Reverse products have comparable costs; a complete training update additionally processes all $P=Fh+hC$ parameters and has total cost $\mathcal{O}(Zh+NhC+KMC+P)$. Validation is another evaluation pass. Straightforward differentiation stores $\mathcal{O}(KNC)$ intermediate predictions, plus node-predictor activations, graph storage, parameters, gradients, and optimizer moments. Inference has the forward cost without parameter updates; it can use two $N\times C$ working prediction buffers, for current and next values, in addition to the unchanged source logits $H$. This remains $\mathcal{O}(NC)$ propagation state. No dense matrix inverse is needed. Reject the change when added reach costs more than its validation benefit or amplifies harmful neighbor information; compare with the same node predictor at $K=0$ and the core two-layer model under equal selection effort. Restart does not recover distinctions already erased by input construction or resolve typed-edge semantics.

## Remaining gaps and sources

Primary source locations are attached to the claims and procedures above. Later papers were read for the identified questions, not for exhaustive reproduction. The core original figures, algorithm, and appendices were inspected visually; code inspection covered preprocessing, layers, model loss, metrics, initialization, and training in the pinned official snapshot. The supplied PDF is retained in the user's Zotero library; no dataset, weights, or training project was created.

Historical appendix-demo head details, exact selected nodes, the actual NELL training mask/count, and all original experiment artifacts remain unverified. Explicit tutorial choices make the described procedures reconstructable without claiming those missing historical details. NELL's nominal labeling parameter must not be reused as its verified overall labeled fraction. NELL raw-data row identity remains artifact-dependent. Molecular prediction, directed relations, and GraphSAGE are scoped mappings or alternative pointers, not complete additional methods. The main two-layer model, its residual/embedding variants, exact neighborhood computation, and two local extensions are the taught procedures.

The report does not establish model accuracy, speed on current hardware, or usefulness in a new deployment. It supports a reasoned implementation and identifies conditions requiring a project decision. Review acceptance, executable correctness, and measured task benefit remain separate.

## Review status

Independent review judgments and dispositions are retained separately under `review-evidence/`; acceptance applies only when the recorded fingerprint matches this complete report. The original draft remains preserved for comparison. No defects were deliberately planted, and document acceptance does not establish executed correctness or model benefit.
