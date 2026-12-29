# Method study: Graphormer

## Conclusion and scope

Graphormer makes a standard Transformer aware of a graph by adding degree embeddings to node inputs and shortest-path distance and edge-path embeddings to attention logits. Content controls query–key similarity, while explicit relations control which content interacts. Full attention alone does not recover graph structure. The implementation boundary includes preprocessing, path selection, padding, checkpoint identity, and evaluation, not just attention.

This report reconstructs the 2021 two-dimensional molecular method: supervised pretraining, downstream fine-tuning with adversarial feature augmentation, and the small model trained from scratch. The supplied 19-page PDF is arXiv:2106.05234v5, dated 24 November 2021, including Appendices A–D. Its title says “Bad”; the repository citation says “Badly.” Both identify the NeurIPS 2021 work. [P1](https://arxiv.org/abs/2106.05234v5)

The paper, pinned public v1.0 code, and corrected tutorial below are separate specifications. Static inspection found inconsistencies affecting directed graphs, paths, padding, adversarial settings, and model selection. The tutorial resolves them explicitly; it does not claim to reproduce the original checkpoints or scores. No model code or training was executed; no datasets or weights were downloaded.

## Method coverage

| Procedure | Coverage and boundary |
|---|---|
| Degree, distance, and edge-path encodings | Construction, shapes, self/unreachable cases, ties, and gradients. |
| Graph token and pre-normalized encoder | Forward, initialization, graph readout, and inference. |
| PCQM4M-LSC and ZINC training | Complete tutorial and paper settings; paper/release disagreements retained. |
| MolHIV and MolPCBA transfer | Checkpoint mapping, target masks, adversarial updates, validation, and export. |
| Expressiveness | Conditions and a defective proof step distinguished from the valid restricted claim. |
| Important modifications | Depth, width, path budget, directed graphs, node tasks, geometric bias, and invariant path aggregation. |
| Challenge ensemble and later 3D releases | Attribution context only; neither is the single-model method here. Exact ensemble coefficients remain unavailable in the inspected report. |

## Construction and development

Message Passing Neural Networks already organized graph learning as neighbor aggregation followed by readout. Graph Attention Networks learned neighbor weights; Graph Isomorphism Networks related suitable aggregation to the one-dimensional Weisfeiler–Lehman test, abbreviated 1-WL. The relevant saved findings are their local information routes and conditional expressiveness, not a claim that every practical graph network attains that bound. See the maintained [message-passing](mpnn-2017-neural-message-passing.md), [graph-attention](gat-2018-graph-attention.md), and [expressiveness](gin-2019-graph-network-expressiveness.md) reports.

Path-Augmented Graph Transformer Networks already used global molecular attention and shortest-path bond features in 2019. Their additive scorer consumes node and path features, and paths also enter messages; Graphormer instead retains scaled dot-product attention and adds structural bias. Thus global attention with paths is prior art; the particular encoding interface, analysis, and scaled empirical recipe are the contribution here. [R1, §§3.2–3.4](https://graphreason.github.io/papers/37.pdf)

The earlier Graph Transformer of Dwivedi and Bresson combines neighbor-restricted attention, Laplacian eigenvectors, normalization, and edge representations. Graphormer removes the neighbor restriction and replaces an absolute spectral position interface with pairwise distance biases. This changes information access and parameterization together, not just sparse versus dense computation. [R2, abstract](https://arxiv.org/abs/2012.09699v2); [P1, §§3, 5]

Later GraphGPS separates local edge processing from global attention. Its ablations find no benefit from global attention on ZINC in its tested recipe, but benefits elsewhere; removing its local module also removes its edge-feature route. This supports task-dependent choices, not a controlled refutation of Graphormer. Its linear-attention variants avoid dense pairwise bias, and their complexity claim excludes potentially expensive encoding preprocessing. [R3, §§3.3, 4.1](https://arxiv.org/pdf/2205.12454)

Later structural-expressiveness analysis formalizes how encodings bound graph Transformers. In its simple undirected, node-feature setting, shortest-path encoding exceeds 1-WL but still misses distinctions recovered by shortest-path induced subgraphs. This is a representational limit, not just missing evidence. The analysis explicitly excludes Graphormer's edge-feature contribution. [R4, §§3, 5–6, Appendix C](https://arxiv.org/pdf/2305.13987)

## What the diagrams establish

| Inspected location | Operational reading |
|---|---|
| Figure 1, p. 3 | Degrees join node features before projections. Distance and edge biases join scaled query–key scores before softmax. They do not multiply values or form a separate message-passing layer. |
| Figure 2, p. 14 | The displayed pair shares the 1-WL distinction pattern but has different shortest-path distance multisets. This is an example, not universal separation of non-isomorphic graphs. |
| Tables 1–4, pp. 7–8 | Separate pretraining validation, downstream classification with pretraining/augmentation, and small-model regression. Models, metrics, and budgets differ. |
| Table 5, p. 9 | A staged, 100,000-update ablation, not the million-update main experiment or a full factorial comparison. |
| Tables 6–13, pp. 15–18 | Dataset, architecture, bold fine-tuning selections, and supplementary comparisons constrain reconstruction. Table 13 contradicts Table 2's MolPCBA parameter count. |

All supplied text and appendices were read. Both figures and all tables were visually inspected. The graph token, final normalization, path truncation, optimizer, and adversarial loop require prose or code beyond Figure 1. Reading record

## Evidence and possible causes

On original PCQM4M-LSC, the base model has 47.1 million parameters and validation mean absolute error, abbreviated MAE, of 0.1234, versus 0.1395 for the paper's GIN with a virtual node. The small model obtains 0.1264 with 12.5 million parameters. The wide predecessor Graph Transformer has 83.2 million parameters yet obtains 0.1408: size alone does not explain the ranking. This does not isolate encoding from optimization, connectivity, feature handling, and selection. The reported 0.1200 hidden-test result is an ensemble, not the base checkpoint's test score. [P1, Table 1]

The challenge report also describes geometry features, different training duration, multiple folds/seeds, and ExpC models. It says ensemble weights were chosen manually without supplying the full coefficients. Its result cannot validate the plain two-dimensional tutorial or identify one bias term's marginal benefit. [R5, §§3–5](https://arxiv.org/pdf/2106.08279)

Table 5 moves from an unencoded Transformer at 0.2276 to Laplacian position at 0.1483, or shortest-path position at 0.1427; adding degree gives 0.1396. With distance and degree retained, edge information through nodes, aggregation, or attention bias gives 0.1328, 0.1327, and 0.1304. This supports exposing relations and distinguishes the tested edge interfaces. It does not establish universal necessity of degree, independent contributions of all components, or the same ordering after equal-budget retuning elsewhere. [P1, §4.3, Table 5]

MolPCBA uses an 18-layer width-1024 pretrained model plus FLAG augmentation, reaching average precision of 31.39%, with reported run variation of 0.32 percentage points. MolHIV uses the base-sized pretrained model and reaches receiver-operating-characteristic area of 80.51%, with variation of 0.53 points. The additional-feature Morgan-fingerprint/random-forest baseline in Table 12 is 80.60%; Graphormer is not best in every listed comparison. Table 2's 119.5-million MolPCBA count agrees with its architecture; Table 13's 47-million entry conflicts. Use the architecture and Table 2, preserving that discrepancy. [P1, Tables 2–3, 8–9, 12–13]

The larger MolPCBA pretraining model has worse source validation MAE than the base, 0.1253 versus 0.1234, yet was chosen for transfer. Source-task ranking need not rank downstream representations. On ZINC, the 489,321-parameter model trained from scratch obtains MAE 0.122 with variation 0.006. This supports usefulness without large pretraining for that task, but does not separate long-range communication from local structural features. [P1, Table 4, Appendix B.2]

Dataset versions change interpretation. P1 calls PCQM4M's split a scaffold split, but maintainers explain that a preprocessing bug produced a PubChem compound-identifier split. For PCQM4Mv2 they also corrected a graph/target mismatch affecting about 10% of molecules, changed molecule count and split ratios, and added training geometry. Do not relabel the original result as scaffold generalization or compare its MAE directly with v2. MolHIV/MolPCBA retain their own official split contracts. [R6](https://ogb.stanford.edu/docs/lsc/pcqm4mv2/); [original challenge](https://ogb.stanford.edu/kddcup2021/)

Appendix A.2 constructs neighbor means with a hard mask, sums with recoverable degrees, and approximate coordinatewise maxima using enough heads and large temperature. It relies on capacity and approximation conditions; it does not prove that the fixed 32-head implementation with a narrow feed-forward network exactly contains every graph neural network, or that training finds those weights. Figure 2's advantage comes from extra relational inputs, not attention defeating the same-input 1-WL bound.

Appendix A.3 tries to suppress nonconstant structural bias by adding a large common score. That step is invalid: $\operatorname{softmax}(a+c\mathbf{1})=\operatorname{softmax}(a)$. Bias $(0,\log 3)$ retains weights $(1/4,3/4)$ for any shared constant. With equal allowed logits, the attention suboperation averages its value vectors; here those are projections of normalized states. This does not establish Fact 2's stronger full-layer wording, even without structural encodings, because normalization and residual paths remain. In evaluation mode, shifting each input token by its own scalar $a_i\mathbf{1}$ leaves its normalized state unchanged, so a complete pre-normalized residual block's output shifts locally by $a_i\mathbf{1}$, rather than by the common raw-input mean shift $\bar a\mathbf{1}$. Zero query/key scores alone therefore do not repair the full-block claim. Reported depth/width improvements likewise do not guarantee immunity to representation collapse at arbitrary depth. [P1, §3.3, Appendix A; analytical correction]

## Implement the method

### 1. Fix the data and path contract

The base tutorial accepts nonempty, simple molecular graphs with categorical node fields, categorical bond fields, and graph targets. Store each undirected bond in both directions with matching attributes. Validate endpoints, feature ranges, duplicate consistency, targets, and graph identifiers. Do not add physical self-loops: self-attention already includes the node, and a fabricated loop changes degrees and paths. Keep isolated atoms and disconnected components; reject an empty graph explicitly. Chemical parsing and category dictionaries belong in the exported manifest.

Let $n$ denote real nodes, $F_x$ node fields, $F_e$ bond fields, $d$ hidden width, $H$ heads, $d_h=d/H$, and $L$ depth. Require divisibility. For directed extensions, adjacency $A_{uv}=1$ means a physical edge from $u$ to $v$; outdegree is its row sum and indegree its column sum. They agree in the undirected base case.

Compute shortest paths on the physical graph **before adding the graph token**. Breadth-first search from every node suffices for unweighted graphs. Record distance $D_{ij}$ and one predecessor path per reachable ordered pair. Use an absent-predecessor sentinel outside the node-index range. A chosen path contains $D_{ij}$ edges. Self and unreachable pairs have no edge sequence; unreachable is a distinct category, not a huge path length. Cache structure and discrete identifiers, not trainable embeddings.

For historical single-path construction, record the tie rule and preserve selected paths when permuting a cached graph. Recomputing an index-based tie rule after relabeling can change the edge sequence. This construction is therefore not guaranteed permutation-equivariant on edge-labeled tied paths. The invariant alternative below removes that dependence; chemical rings do not guarantee equivalent paths.

Choose retained path length $K$: released molecular recipes use 5; ZINC uses 20. Retain the first $\min(D_{ij},K)$ edges for reachable nonself pairs. This limits bond detail while preserving long-range attention; it differs from masking distant nodes. Keep full distance categories separately. Use named categories for padding, self-distance, finite distances, far-distance overflow, and unreachable pairs. Degree tables reserve padding and overflow too. These are declared tutorial safeguards; finite release tables can fail outside their ranges.

Batch to $N$ real-node slots, then add graph-token slot zero. Real slots are $1,\ldots,n$. For real and graph-token queries, allowed keys are only that graph's token and real nodes. Padded queries may attend to the graph token alone to avoid all-masked softmax; discard their outputs. Graphs are separate batch elements. Zero features do not replace key masks.

### 2. Construct node and pair representations

Sum categorical node-field embeddings and add learned degrees:

$$
h_i^{(0)}=\sum_{f=1}^{F_x}E_f(x_{if})+
E_{\mathrm{in}}(\deg_{\mathrm{in}}i)+E_{\mathrm{out}}(\deg_{\mathrm{out}}i).
$$

Separate field tables are a tutorial presentation of the release's offset-indexed shared table. Import each checkpoint category from its exact saved row: preprocessing and collation both add offsets. New field names, missing values, and unknown categories require explicit rows. Padding is never a trainable unknown category.

Prepend learned graph token $g\in\mathbb{R}^{d}$, with no physical degree or bond path. For each real pair, construct one bias component per head. Let $u_e\in\mathbb{R}^{H}$ be the mean of bond-field embeddings for edge $e$; $W_r^E\in\mathbb{R}^{H\times H}$ mixes components at position $r$. The release factorizes its path term as:

$$
c_{ij}=
\begin{cases}
\displaystyle\frac{1}{\ell_{ij}}\sum_{r=1}^{\ell_{ij}}u_{e_r}W_r^E,
&0<D_{ij}<\infty,\quad \ell_{ij}=\min(D_{ij},K),\\
\mathbf{0},&i=j\ \text{or}\ D_{ij}=\infty.
\end{cases}
\qquad B_{ij}=b_{\operatorname{bucket}(D_{ij})}+c_{ij}.
$$

Without truncation this is the per-head counterpart of P1 Equation 7. Prefix truncation with a clipped denominator is a release convention, not specified by that equation. Mask nonexistent path positions before summation. Disconnected pairs retain learned unreachable-distance bias and zero edge bias; full attention can still join components. Component isolation would require a new mask.

Set token-to-node, node-to-token, and token-self bias to learned vector $b_{\mathrm{virtual}}\in\mathbb{R}^{H}$, following the release. It is independent of physical distance. Biases and embeddings are shared across layers; query/key/value and feed-forward weights are layer-specific. Never cache learned $B$ across updates.

### 3. Apply the encoder and task head

Normalize each token across its $d$ features. Project queries, keys, values and reshape to batch by head by token by $d_h$:

$$
a_{ijh}=\frac{q_{ih}^{\mathsf T}k_{jh}}{\sqrt{d_h}}+B_{ijh}+M_{ij},
\qquad p_{ijh}=\operatorname{softmax}_{j}(a_{ijh}).
$$

Mask $M$ is zero on permitted pairs and negative infinity elsewhere. Apply attention dropout to probabilities, aggregate values, concatenate heads, project to $d$, apply branch dropout, and add the previous state. Then apply a second layer normalization, linear layer, Gaussian Error Linear Unit activation, second linear layer, branch dropout, and second addition. Feed-forward hidden width is $d$, not $4d$. The inspected release has no extra dropout between feed-forward linear layers. Apply final layer normalization and a linear task head to the graph token. [P1, Equations 8–9, Table 7; C1]

Initialize fresh linear weights from $\mathcal{N}(0,0.02^2/L)$ with zero biases, and learned embeddings from $\mathcal{N}(0,0.02^2)$, following the release. Zero and freeze padding rows after initialization, and still mask absent edges. Layer-normalization gain starts at one, offset at zero; tutorial $\epsilon_{\mathrm{LN}}=10^{-5}$. The release's blanket embedding initialization overwrites padding rows with nonzero values, so its padding-index flag alone does not provide a zero forward value. Correcting that can change checkpoint behavior.

~~~text
PREPROCESS(graph, schema, path_budget):
    validate nonempty graph, categories, endpoints, and duplicate bonds
    indegree = column_sums(adjacency); outdegree = row_sums(adjacency)
    for source in physical_nodes:                 # directed, unit edge costs
        D[source,:] = infinity; D[source,source] = 0; pred[:] = NONE
        for v in physical_nodes: cached_path[source,v] = []  # includes self and unreachable
        queue = FIFO([source])
        while queue:
            u = queue.pop_front()
            for v in sorted(out_neighbors(u)):    # portable tie policy: first discovery
                if D[source,v] < infinity: continue
                D[source,v] = D[source,u]+1; pred[v] = u; queue.push_back(v)
        for reachable v != source:
            path = []; w = v
            while w != source: path.prepend(edge[pred[w],w]); w = pred[w]
            cached_path[source,v] = path[:K]
    cache discrete fields, distance buckets, edge IDs, valid-hop masks, graph ID

FORWARD(batch, node_perturbation=None):
    embed and sum real-node categorical fields
    if supplied, add perturbations to real-node feature embeddings only
    add incoming and outgoing degree embeddings; prepend learned graph token
    for real nodes i,j:
        path = cached_path[i,j]; bias[i,j] = distance_embedding[bucket(D[i,j])]
        for r,e in enumerate(path):
            bond = mean_f(edge_field_embedding[f][field_id(e,f)])
            bias[i,j] += (bond @ position_matrix[r]) / len(path)
    bias[token,:] = bias[:,token] = learned_virtual_bias
    for q in {graph_token,real nodes}: allow only {graph_token,real nodes} of q's own graph as keys
    for padded query: allow graph_token alone and discard its output
    current = input_dropout(concatenated_graph_token_and_node_states)
    for each independent encoder block:
        normalized = layer_normalize(current)
        query, key, value = project_and_split_heads(normalized)
        logits = scaled_query_key_product + structural_bias + key_mask
        probabilities = stable_softmax_over_keys(logits)
        message = concatenate_heads(dropout(probabilities) times value)
        current = current + dropout(output_projection(message))
        current = current + dropout(linear2(GELU(linear1(layer_normalize(current)))))
        discard or zero padded query states
    normalized = final_layer_normalize(current)
    return task_linear(normalized[graph_token]), normalized[real_nodes]
~~~

Regression returns one unconstrained scalar per graph. Binary classification returns logits; sigmoid is only needed for probabilities. MolPCBA returns 128 independent logits, not a mutually exclusive softmax. Structural identifiers, search, and masks are nondifferentiable. Gradients reach feature/degree/bond/distance/token embeddings, path matrices, all encoder blocks, and the head. Shared biases accumulate gradients from all layers.

### 4. Train, select, and export

The source model learns a supervised quantum-property prediction task, not an unlabeled graph objective. The highest occupied–lowest unoccupied molecular orbital energy gap, abbreviated HOMO–LUMO gap, is computed by density functional theory. Its units remain electronvolts when reporting error.

| Dataset and supplied protocol | Supervision and outputs | Evaluation meaning |
|---|---|---|
| Original PCQM4M-LSC; fixed released training/validation/hidden-test IDs, not v2 | One energy-gap scalar; training/validation targets available, challenge test targets hidden | MAE in electronvolts. The split is by compound identifier, as qualified above. |
| ZINC benchmark subset; supplied 10,000/1,000/1,000 train/validation/test IDs | One supplied normalized penalized-log-partition score | MAE in the supplied dimensionless score scale. This is a computed proxy, not measured aqueous solubility. |
| MolHIV; official scaffold split | One binary label indicating inhibition of HIV replication; one logit | Receiver-operating-characteristic area over observed labels. |
| MolPCBA; official scaffold split | 128 binary molecular bioassay tasks; 128 logits; missing labels excluded | Mean average precision over eligible observed tasks. |

The ZINC benchmark describes its target as $\log P-\mathrm{SA}-\mathrm{cycle}$: octanol–water partition coefficient with synthetic-accessibility and long-cycle penalties. The historical loader actually reads the stored normalized target field, so use those supplied targets without recomputing or renormalizing a different score. Its shorthand “constrained solubility” does not turn that proxy into an experimental measurement. [P1, Appendix B.1; R6](https://ogb.stanford.edu/docs/lsc/pcqm4mv2/); [R8: molecular tasks](https://ogb.stanford.edu/docs/graphprop/); [R9: benchmark Appendix C.1](https://jmlr.org/papers/volume24/22-0567/22-0567.pdf); [historical loader](https://github.com/pyg-team/pytorch_geometric/blob/1.6.3/torch_geometric/datasets/zinc.py)

Regression minimizes mean absolute error over labeled graphs. Classification minimizes binary cross entropy with logits over observed graph–task entries. Slice observed entries before evaluating loss; multiplying a NaN target's loss by zero does not remove NaN. Globally unlabeled batches perform no optimizer or scheduler update. In distributed training, divide the total loss sum by the total observed count, accounting for whether gradient synchronization averages or sums; do not average unequal local means.

| Paper recipe | Architecture | Schedule |
|---|---|---|
| PCQM4M small | $L=6,d=512,H=32$, feed-forward width 512 | Batch 1024; one million updates; 60,000 warmup updates; peak rate $3\times10^{-4}$. |
| PCQM4M base | $L=12,d=768,H=32$, feed-forward width 768 | Same batch, duration, warmup; peak $2\times10^{-4}$. |
| ZINC slim | $L=12,d=80,H=8$, feed-forward width 80 | Batch 256; 400,000 updates; 40,000 warmup updates; peak $2\times10^{-4}$. |

Attention and branch dropout are 0.1; input dropout is zero. Use AdamW with $(\beta_1,\beta_2)=(0.9,0.999)$, $\epsilon=10^{-8}$, global gradient-norm clipping at 5, and weight decay zero for PCQM4M or 0.01 for ZINC. Table 7 supports $\beta_1=0.9$; §4.1 says 0.99. Code leaves betas at framework defaults, supporting the table but not proving historical run provenance. The PCQM4M example also inherits nonzero input dropout and weight decay unless overridden; set table values explicitly. [P1, Tables 7, 10; C1, C5]

Count optimizer updates, not adversarial passes. For total updates $T$, warmup $T_w$, and completed-update index $t$, the tutorial uses:

$$
\eta(t)=
\begin{cases}
\eta_{\max}(t+1)/T_w,&0\leq t<T_w,\\
\eta_{\min}+(\eta_{\max}-\eta_{\min})(T-1-t)/(T-1-T_w),
&T_w\leq t<T.
\end{cases}
$$

Assume $0<T_w<T-1$. This starts positive, reaches the peak at the boundary, and ends at $\eta_{\min}=10^{-9}$. Record indexing explicitly rather than depending on a private scheduler counter. Shortening training requires changing warmup and decay endpoints, not truncating the old curve.

For ordinary training: zero gradients, compute masked mean loss, backpropagate, unscale if using mixed precision, check finiteness, clip, apply one AdamW update, then advance the successful-update counter. Validate in evaluation mode with dropout disabled. Gather predictions with graph IDs, remove distributed-sampler duplicates, and compute dataset MAE, MolHIV receiver-operating-characteristic area, or MolPCBA average precision with a recorded evaluator version. For MolPCBA, calculate each eligible task's average precision on observed labels, then average tasks; cross entropy is not that metric.

Select minimum validation MAE or maximum relevant classification metric. Fix validation eligibility from labels before evaluating checkpoints: regression needs observed targets; binary ranking tasks need both positive and negative observed labels. If no task qualifies, the evaluation is invalid. Any nonfinite prediction at an eligible observed entry invalidates the whole checkpoint evaluation; do not drop difficult entries. Exact score ties keep the earliest successful-update checkpoint, then the smallest recorded candidate identifier if needed. Undefined or nonfinite metrics never replace the best checkpoint. Keep test labels out of configuration and checkpoint selection.

Declare a finite failed-update retry allowance and total attempt/resource limit before training; save them with the run. Ordinary and adversarial updates use the same rollback rule below. A complete data pass with no labeled update opportunity aborts immediately. Exhausted retries or resources abort the run without promoting the last state. Return the earlier best finite validation checkpoint, if any, explicitly labeled as the result of an incomplete run; otherwise return no selected model and the failure reason. Keep a separate last finite resumable state. A normal budget completion with no valid validation checkpoint also returns no selected model. Report successful updates, skips and failures separately.

Export selected weights, architecture, vocabulary, graph conversion, degree/distance buckets, path tie/truncation policy, head, target units, and preprocessing version. Resume state additionally includes optimizer moments, update count, random states, and data-loader position. Encoder transfer does not imply optimizer-state transfer. At inference use the same encodings, no perturbations, no dropout, and original graph-ID order. Report unsupported inputs instead of silently dropping them.

### 5. Fine-tune with adversarial feature augmentation

FLAG means Free Large-scale Adversarial Augmentation on Graphs. It perturbs continuous node embeddings while retaining topology; it is not random edge deletion. Graphormer adds optional per-node norm projection. [R7](https://arxiv.org/abs/2010.09891); [P1, Appendix B.2; C4]

Load compatible encoder, embeddings, path matrices, graph token, and normalization weights. Replace the source regression head with a fresh task head using the linear initialization above. Inspect every missing/unexpected key: a replacement head is expected; a missing structural encoder is not. Retain feature schema and path policy or explicitly convert them. Start a fresh optimizer and schedule. Historical recipes fine-tune jointly; freezing is an adaptation.

MolHIV uses the base pretrained encoder, 8 epochs, batch 128, peak $2\times10^{-4}$, dropout 0.1, and paper warmup fraction 0.06. Table 9 selects two adversarial passes, step 0.2, and unbounded mode, denoted by paper $\epsilon=0$. MolPCBA uses an 18-layer width-1024 encoder pretrained with attention dropout 0.3 and peak $10^{-4}$, then 10 fine-tuning epochs with global batch 256, peak $3\times10^{-4}$, warmup fraction 0.06, attention dropout 0.3, four passes, step 0.001, and per-node radius 0.001. Its pretraining otherwise follows the base recipe. [P1, Tables 8–9; C5]

For the tutorial's epoch-based recipes, fix the seeded epoch shuffles, global batches, and accumulation windows before training. Count windows with at least one observed target to obtain $T$; exclude entirely unlabeled windows from this count. Set $T_w=\lceil0.06T\rceil$ and require the schedule's earlier validity condition. Retries do not advance this successful-update clock; unresolved numerical failures abort under the declared limit rather than silently shortening the schedule. This is an explicit planning convention, not the shell scripts' approximate dataset-size arithmetic.

Let $m$ be passes, $\alpha$ the step, and $\rho$ the radius, with a separate bounded-mode flag. Initialize each real-node perturbation uniformly in $[-\rho/\sqrt d,\rho/\sqrt d]^d$ when bounded, otherwise $[-\alpha,\alpha]^d$. Padding and the graph token receive none. Each pass uses one $m$th of the same masked objective. Accumulate model gradients but update only perturbations between passes:

$$
\tilde\delta_i=\operatorname{stopgrad}(\delta_i)+
\alpha\,\operatorname{sign}(\operatorname{stopgrad}(\nabla_{\delta_i}\mathcal L)),
\qquad
\delta_i^{\mathrm{next}}=
\begin{cases}
\tilde\delta_i\min(1,\rho/\max(\|\tilde\delta_i\|_2,\varepsilon)),&\text{bounded},\\
\tilde\delta_i,&\text{unbounded}.
\end{cases}
$$

Detach the result and enable its gradient anew; do not differentiate through the attack trajectory or update model weights between passes. Here $\varepsilon$ is a denominator guard. Bounded zero radius means no perturbation; the historical zero-means-unbounded convention is represented separately.

~~~text
ADVERSARIAL_UPDATE(batch, passes, step, mode, radius):
    skip globally unlabeled batches
    zero model gradients; initialize real-node perturbations
    for pass in 1 through passes:
        make perturbation a fresh gradient leaf
        loss = masked_classification_mean(FORWARD(batch, perturbation)) / passes
        backward loss, accumulating model gradients
        if another pass remains:
            update perturbation by detached gradient sign
            project each real-node vector if bounded; zero padding
    unscale if needed; check complete accumulated gradient; clip once
    update model once; advance schedule once; discard perturbation
~~~

Fresh dropout draws on successive passes follow ordinary training behavior; fixed masks would be another choice. In mixed precision, overflow on any pass invalidates the whole accumulated update. Discard gradients and perturbations, lower loss scale, and retry without advancing optimizer or schedule. Require finite gradients before a step; if parameters or moments become nonfinite afterward, restore the previous finite training state before further use. Full-precision adversarial training is the simpler tutorial starting point.

The release does not reliably enact its advertised recipe: its entry point parses but never passes the radius argument, so the HIV shell's zero can become default 0.001. HIV shell warmup is about 10%, while the paper says 6%; PCBA uses roughly one sixteenth. More seriously, PCBA validation logs binary cross entropy under the average-precision metric name, which the checkpoint callback maximizes. The corrected tutorial passes mode/radius explicitly and computes actual average precision. These are static source findings, not observed training failures. [C1, C4–C5]

### 6. Trace boundary cases through the computation

Consider physical chain $1\!-\!0\!-\!2$ and a second graph with one isolated node. The first has $D_{12}=2$ and degrees $(2,1,1)$ in node-index order. Its path from 1 to 2 contains both edges through 0. Add the graph token afterward. For $K\geq2$, the edge bias is $(u_{10}W_1^E+u_{02}W_2^E)/2$; the self-pair edge contribution is zero, while its learned distance bias remains. The isolated graph attends only to itself and its token, not other graphs or padding.

Released Floyd–Warshall reconstruction initializes intermediate indices with zero and treats zero as absent, so this path can become a nonexistent direct edge. A separate sentinel removes the collision. Never allocate a length-510 path for disconnected nodes merely because the code uses that distance sentinel. Explicit hop masks ensure that adding a longer graph to the batch cannot alter an existing graph's path bias. These are analytical checks, not executed experiments. [C2–C3]

For directed edge $0\to1$, outdegrees are $(1,0)$ and indegrees $(0,1)$. The release labels row sums incoming and reads them for both embeddings. This is harmless to degree distinctions on undirected inputs but loses direction here. For a diamond with different edge attributes on its two shortest routes, relabeling intermediate nodes may switch the selected route. Testing only unweighted chains would miss it.

## Use and adapt the method

### Suitable mappings and cost

| Scenario | Mapping, training, and output |
|---|---|
| New molecular property | Atoms/bonds retain their roles; replace the head, define units or masks, and validate on the intended chemical distribution. Weight reuse requires identical feature semantics. |
| Directed workflow failure classification | Nodes are operations, edges directed dependencies, target a workflow label. Use distinct degrees and directed paths. Learn new input tables and classifier; molecular input embeddings have no semantic correspondence. |
| Node-level fault localization | Use final real-node states with a shared classifier, mask loss to labeled nodes, return node IDs and logits. The graph token may remain as context. Split whole workflows for unseen-workflow deployment. |
| Prospective link prediction | Target/future edges leak the answer through degrees and paths. Remove them before all preprocessing and caches. A complete task also needs negative sampling and a pair head; that protocol is excluded here. |

For workflow adaptations, use per-field categorical embeddings and a train-only standardized linear projection for continuous node measurements; add their outputs at width $d$. Encode edge types with bond-style fields, not atom dictionaries. Initialize new tables/projections by the fresh rules; retain the encoder only if evaluating transfer, replace the head, and restart moments for changed tensors. Use cross entropy for exclusive graph classes or masked binary cross entropy for independent classes. For exclusive node classes, average cross entropy over labeled nodes, gather unique node-ID predictions, and select by a predeclared validation metric. Prediction uses only deployment-time information. Architecture reuse is specified; benefit from molecular pretrained weights is unproven.

For $n$ nodes and $e$ directed edge records, repeated breadth-first search costs $O(n(n+e))$; Floyd–Warshall costs $O(n^3)$. Selected prefixes store $O(n^2KF_e)$ integers; dense bias costs $O(Hn^2)$. The release-style path transform costs $O(n^2KH^2)$ after lookup. Each encoder layer costs $O(nd^2+n^2d)$ with feed-forward width $d$, storing or recomputing attention activations. Training adds backward work and optimizer state. Adversarial training multiplies forward/backward passes by $m$, retaining one optimizer update. Validation/inference still incur preprocessing and forward costs. Cache size and padded batch maxima can dominate.

Do not silently filter oversized graphs as the released collator does. Bucket graphs by size, lower graph count per batch, and use accumulation if retaining effective batch size is useful. Record population restrictions and target distributions if filtering is unavoidable. Replacing attention with a linear kernel does not remove a retained arbitrary pairwise bias's quadratic cost.

### Modify depth, width, or the feed-forward ratio

For a fresh smaller model, choose $d$ divisible by $H$; change projections, layer normalizations, feature/degree/token embeddings, and head consistently. Choose feed-forward width separately. Changing $H$ also changes bond embedding width, path matrices, and bias tables. Train from scratch with the new $L$ in initialization. Arbitrary channel slicing cannot preserve a checkpoint: normalization, query/key scaling, head grouping, and path factorization change.

To insert a same-width pre-normalized block, retain old layers and shared structural tables unchanged. Initialize new query/key/value and first feed-forward projections normally, but zero the attention output projection and second feed-forward projection, including biases. The block initially implements identity. New output projections receive first-step gradients; their internal projections are initially blocked and learn after output projections move. Do not zero both sides of a branch. New tensors get fresh moments; preserve old moments only for an actual resumed same-task run. Do not reinitialize retained weights using the new depth.

Train jointly under a declared recovery schedule. Choose old/new rate multipliers through bounded validation search with the same recovery budget, using equal rates and a lower old-layer rate as competing starts. Warm up newly active residual outputs; monitor their norm relative to the residual stream and clipping frequency. Lower peak rate or extend warmup when early updates destabilize the retained network. These are conditional choices, not scaling laws. Validate after new paths become active; initial identity alone proves no benefit.

Deleting blocks changes composition immediately. Keep survivors in order and retain final normalization/head. Compare predictions before recovery. To narrow only the feed-forward hidden width, select first-layer output channels and matching second-layer input rows, retain the output bias, and reset state for changed tensors. This is lossy compression, not preservation. Compare unchanged-recipe performance with budgeted recovery and an equally retuned original. Failed recovery alone does not identify capacity versus optimization as the cause.

### Change path budget or structural inputs

Reducing $K$ retains distances but removes late bond information. Copy retained position matrices and feature tables; regenerate prefixes and denominators. A changed denominator rescales even retained positions on long paths. Compare conversion errors by path length/graph size, then retune learning rate and duration with matched labels and budget.

To extend $K_0$ to $K_1$, retain the old bias and add a gated correction:

$$
B_{ij}^{\mathrm{new}}=B_{ij}^{\mathrm{old}}+
\gamma\big(c_{ij}^{K_1}-c_{ij}^{K_0}\big).
$$

Both terms use the same current shared edge tables and copied prefix matrices. Initialize only new position matrices normally and set scalar $\gamma=0$. Other biases, masks, and categories stay unchanged. Initial output matches the old model. The gate can learn from a nonzero correction while new suffix matrices initially receive zero gradient; they learn after the gate moves. Either export the learned gate or complete an explicit transition to one and validate that final configuration. Do not force it to one after selecting a different model. Reserve updates for active suffixes; compare long-path error, suffix gradients, and equally retuned old-budget performance. Count the two-path transition's extra work.

For a geometry-equipped task, add a separate branch instead of relabeling graph hops as Euclidean distance. Given coordinates $r_i$, compute radial features $z_{ijq}=\exp[-(\|r_i-r_j\|_2-\mu_q)^2/(2\sigma_q^2)]$. Choose centers and positive widths from training-distance coverage. Encode a geometry-availability mask, and set geometric contribution to zero for unavailable pairs. Project radial features through a nonlinear hidden layer and a final $H$-component projection; initialize the hidden layer normally and final projection/bias to zero. Retain the original bias. The new output projection learns first; upstream weights learn after it moves. Copy old weights, start new moments, and search old/new rates under a fixed recovery budget. Compare topology-only, available-geometry, and perturbed-geometry controls. This proposal has unmeasured benefit and cannot depend on equilibrium coordinates available only during training. Distances alone do not encode handedness.

## Specific limits and candidate improvements

### Make tied shortest-path aggregation invariant

A selected path discards alternatives and may depend on numbering. For the linear path average, replace it with the uniform expectation over shortest paths without enumerating them. This is an author-derived adaptation here, not a claim of research novelty.

For reachable pair $(i,j)$, retain directed edge $(u,v)$ when $D_{iu}+1+D_{vj}=D_{ij}$. These edges form a directed acyclic graph ordered by distance from $i$; their position is $r=D_{iu}+1$. Count shortest prefixes $a_u$ from $i$ and suffixes $b_v$ to $j$ by forward/backward dynamic programming, starting $a_i=b_j=1$. A uniform shortest path uses edge $(u,v)$ with probability $a_ub_v/a_j$. Thus:

$$
\bar c_{ij}=\frac{1}{\ell_{ij}}
\sum_{\substack{(u,v)\ \text{on a shortest path}\\D_{iu}+1\leq K}}
\frac{a_ub_v}{a_j}\,u_{uv}W^E_{D_{iu}+1},
\qquad \ell_{ij}=\min(D_{ij},K).
$$

Distances/counts are fixed graph data; gradients reach embeddings and position matrices. Use exact integer counts for modest graphs or log-count addition and exponentiated log-probabilities to prevent overflow. Before using them, require finite, nonnegative probabilities and a layer sum within a declared dtype- and accumulation-aware tolerance of one. Reject material deviations; do not conceal a faulty count calculation by arbitrary renormalization. Self/unreachable pairs return zero. Do not mix different-length paths.

~~~text
EXPECTED_PATH_BIAS(source, target):
    if self or unreachable: return zero vector
    d = D[source,target]; levels[r] = {v : D[source,v]==r and r+D[v,target]==d}
    edges[r] = {(u,v) : u in levels[r], v in levels[r+1], (u,v) is a physical edge}
    pre = zeros_exact_integers(); post = zeros_exact_integers(); pre[source]=post[target]=1
    for r in range(d): for (u,v) in edges[r]: pre[v] += pre[u]
    for r in reversed(range(d)): for (u,v) in edges[r]: post[u] += post[v]
    for r in range(min(K,d)):
        probability[u,v] = pre[u]*post[v]/pre[target] for each (u,v) in edges[r]
        reject nonfinite/negative probabilities or a layer total outside tolerance
        add weighted current edge embedding times that position's matrix
    divide by retained layer count
~~~

Reuse learned embeddings/matrices; no extra learned parameter is required. Unique paths match the selected-path tutorial; ties change predictions immediately. Compare a fixed inference change before recovery, then fine-tune with a restarted optimizer/schedule. Do not claim preservation. Compare relabeling consistency, tie-stratified error, and a fixed-path baseline with matched retuning. A streamed dynamic program avoids exponential path enumeration, but scanning every pair's nodes/edges costs up to $O(n^2(n+e))$ and does not remove dense-attention storage.

### Distinguish structures that distance alone merges

Minimum distance loses the arrangement of parallel routes and cycles. A candidate adds node and edge counts of the subgraph induced by all shortest paths, using the information studied in R4. For a reachable pair, include node $s$ when $D_{is}+D_{sj}=D_{ij}$, then count original edges with both endpoints in that set. Count undirected edges once; give self/unreachable cases explicit categories. Encode log-transformed counts with a small nonlinear layer and a final per-head projection added to the retained bias.

Initialize the hidden layer normally and final projection/bias to zero. Initial behavior is preserved; output weights learn first, then upstream weights. Copy the old model and initialize new optimizer state. Search its rate and recovery length with a matched original-model budget. Compare distance-only and expected-path-only baselines: count encodings and invariant edge-path expectation fix different information losses. Preprocessing may scan all nodes and edges per pair. Retain the change only when task-relevant distinctions justify cost; theoretical discrimination is not guaranteed target accuracy.

### Avoid an incomplete efficient-attention substitution

Dense pair biases and all-pairs paths may dominate after changing the attention kernel. A complete large-graph redesign must choose retained relations: local edge processing, sparse long-range routes, sampled subgraphs, or node structural features. GraphGPS is a nearby implemented alternative, not an unfilled invention slot. Replacing the whole pair interface requires retraining and new information-availability checks. There is no general function-preserving conversion of this molecular checkpoint to that architecture. The existing [BigBird](bigbird-2020-sparse-attention.md) and [linear-attention](linear-attention-2020-autoregressive-transformers.md) reports explain their own route/factorization conditions; neither automatically supports arbitrary Graphormer pair biases.

## Remaining gaps and sources

The corrected tutorial is complete for its declared graph tasks. Historical equivalence remains unresolved where paper, scripts, and code differ; private runs are not silently reconstructed. Exact challenge ensemble coefficients, original checkpoints, chemical preprocessing artifacts, and faithful historical distributed/manual-optimization behavior were not recovered. Adaptations provide implementation guidance with unmeasured benefit. There is no implied guarantee of graph-size extrapolation, invariance for selected edge paths, or pretrained cross-domain transfer.

| Source | Inspected use |
|---|---|
| [P1: supplied paper v5](https://arxiv.org/abs/2106.05234v5) | All 19 pages, figures, experiments, proofs and recipes. |
| [C1: v1.0 model](https://github.com/microsoft/Graphormer/blob/e77e6edddfdb4ca2a905508d2ef78a9e7927c127/graphormer/model.py) | Forward, initialization, bias factorization, losses, validation, optimizer/defaults. |
| [C2: preprocessing](https://github.com/microsoft/Graphormer/blob/e77e6edddfdb4ca2a905508d2ef78a9e7927c127/graphormer/wrapper.py), [collation](https://github.com/microsoft/Graphormer/blob/e77e6edddfdb4ca2a905508d2ef78a9e7927c127/graphormer/collator.py) | Offsets, graph, degrees, padding, filtering. |
| [C3: path algorithms](https://github.com/microsoft/Graphormer/blob/e77e6edddfdb4ca2a905508d2ef78a9e7927c127/graphormer/algos.pyx) | Unreachable sentinel, intermediate-node collision, allocation. |
| [C4: bounded FLAG](https://github.com/microsoft/Graphormer/blob/e77e6edddfdb4ca2a905508d2ef78a9e7927c127/graphormer/utils/flag.py) | Perturbations, sign ascent, projection, one model update. |
| [C5: entry](https://github.com/microsoft/Graphormer/blob/e77e6edddfdb4ca2a905508d2ef78a9e7927c127/graphormer/entry.py), [data](https://github.com/microsoft/Graphormer/blob/e77e6edddfdb4ca2a905508d2ef78a9e7927c127/graphormer/data.py), [scheduler](https://github.com/microsoft/Graphormer/blob/e77e6edddfdb4ca2a905508d2ef78a9e7927c127/graphormer/lr.py), [HIV](https://github.com/microsoft/Graphormer/blob/e77e6edddfdb4ca2a905508d2ef78a9e7927c127/examples/ogb/hiv.sh), [PCBA](https://github.com/microsoft/Graphormer/blob/e77e6edddfdb4ca2a905508d2ef78a9e7927c127/examples/ogb/pcba.sh) | Argument wiring, metric direction, size limits, schedules and fine-tuning. PCQM4M/ZINC example READMEs were also read. |
| R1–R9, linked at claims | Prior path attention, predecessor, later hybrid/expressiveness analysis, ensemble, dataset correction, augmentation origin, and exact supervision contracts. |

The v1.0 pin is dated 22 December 2021 and contains the original implementation family. Current main's later capabilities were not treated as the original method.

## Review status

Acceptance applies only to its exact complete fingerprint. Source inspection, document review, and analytical traces are not implementation success or measured model benefit.
