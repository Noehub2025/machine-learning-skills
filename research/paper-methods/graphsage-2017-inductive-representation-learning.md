# GraphSAGE: Inductive Node Representations, Sampling, and Adaptation

## Conclusion and scope

GraphSAGE learns a shared function that maps node features and accessible neighborhoods to node representations. Its practical contribution is the combination of neighborhood sampling, reusable aggregation functions, and objectives that can train this function on observed nodes and apply it to unseen nodes or graphs. A new node needs meaningful features and accessible relations; it does not need its own trained embedding row. This is a capability of the information and parameter design, not a guarantee of accurate transfer.

This report reads Hamilton, Ying, and Leskovec's *Inductive Representation Learning on Large Graphs*, published at NIPS 2017. The supplied 19-page file is arXiv:1706.02216v4, dated 10 September 2018, including Appendices A–E. The filename's 2018 date identifies a revision, not the publication year. [P1](https://arxiv.org/abs/1706.02216v4)

The tutorial below follows the paper's explicit concatenate-then-project construction, with declared numerical and training choices. A pinned author repository implements consequential alternatives. They are compared rather than silently mixed. No paper implementation, training, or benchmark was executed. Proposed changes are implementable specifications with unmeasured benefits.

## 1. Coverage and what was inherited

| Method component | Coverage |
| --- | --- |
| Shared feature-based embedding function | Inputs, graph visibility, parameter sharing, unseen-node inference, and invalid identity-only transfer. |
| Recursive neighbor sampling | Reverse dependency expansion, forward aggregation, replacement multiplicity, empty neighborhoods, batch ownership, and inference sampling. |
| Mean, convolutional, pooling, and recurrent aggregators | Complete operations, dimensions, initialization, gradients, and differences between paper and release. |
| Unsupervised and supervised learning | Walk pairs, negative distribution, loss normalization, downstream classifier, single-label and multilabel outputs. |
| Theory and empirical comparisons | Conditions and counterexamples, dataset/split contracts, runtime axes, historical recipe, and source inconsistencies. |
| Structural customization and cross-domain use | Fanout, depth, width, aggregation, normalization, directed relations, and missing features; weight/state and training consequences. |
| Improvements | Count-sensitive extension, bounded importance sampling, and an optional gated relation channel with complete construction. |
| Exclusions | Exact historical score reproduction, unavailable licensed citation artifacts, and full implementations of separate variance-reduction or subgraph-training methods. These exclusions do not prevent GraphSAGE implementation. |

**Against a node embedding lookup.** DeepWalk-style objectives learn a separate vector for each observed node from walk co-occurrences. GraphSAGE keeps the neighborhood-context learning signal but replaces the lookup with a shared differentiable encoder. Recomputing a representation for a new node is then a forward computation, provided the feature and relation meanings match. Separately trained lookup spaces can differ by rotations that preserve dot products; a classifier trained in one coordinate system need not work in the other. This issue does not make pairwise dot-product prediction itself invalid. [P1, §§1–3, Appendix D]

**Against graph convolution.** Shared graph propagation predates GraphSAGE. Its convolutional comparator includes self and neighbor states in a mean with one shared transform. Ordinary GraphSAGE-mean instead gives the self and neighbor summaries separate input blocks in a learned transform. The latter can distinguish “my attributes” from “my neighborhood's attributes.” This is not the same operation as an additive residual identity. Nor is a uniform self-inclusive mean exactly the symmetric degree normalization of the original graph convolutional network. Its edge coefficients depend differently on node degrees. [P1, §3.3; retained graph-convolution construction](gcn-2017-graph-convolution.md)

**Against set processing.** Transforming each neighbor before a symmetric maximum is inherited from set-processing ideas, explicitly including PointNet. GraphSAGE applies it repeatedly to graph neighborhoods and combines it with the center node. A shared element transform plus maximum is order invariant for a fixed multiset; a recurrent sequence aggregator is not. Randomizing sequence order changes its training distribution without making each forward pass invariant. [P1, §3.3; R1, §4.2](https://arxiv.org/pdf/1612.00593v2)

Do not interpret the paper's historical comparison as saying that every feature-based graph convolution is inherently incapable of inductive inference. Shared weights and deployable inputs permit applying such a rule elsewhere; the original experiment's visibility and training procedure determine whether its evaluation was inductive.

## 2. What the figures and algorithms establish

| Visually inspected source | Consequence |
| --- | --- |
| Figure 1, p. 2 | Sample outward from the target, then aggregate inward through two learned stages. The final node embedding feeds either graph-context prediction or a label objective; the picture does not require both losses together. |
| Algorithm 1, p. 4 | Each layer reads previous-layer states, concatenates the center and neighbor summary, applies a transform and activation, then normalizes. Parameters belong to layers and are shared across nodes, not across all layers by default. |
| Equations 1–2 and text, p. 5 | Negative sampling is a sum of binary logistic terms, not a softmax over a candidate list. The convolutional comparator has no separate self/neighbor concatenation; the subsequent phrase saying it “does concatenate” contradicts the equation and preceding sentence. |
| Table 1 and Figure 2, p. 7 | Table 1 distinguishes supervised and unsupervised encoders. Figure 2A uses a logarithmic seconds axis, per-batch training versus full-test inference. Figure 2B uses two vertical axes and equal fanouts at both layers, not one total-neighbor budget. |
| Algorithm 2, pp. 12–13 | Dependencies are expanded from layer $K$ down to layer zero before aggregation goes from layer one upward. Features are required for the full expanded set, despite the input header mentioning only roots. |
| Appendix C, p. 14 | Historical fanout operates on preprocessed adjacency, not necessarily the original complete neighborhood. The unsupervised learning-rate correction explicitly concerns an extra batch-size normalization. |
| Theorem and Appendix E, pp. 9, 18 | Existence of a representation under separated features and adequate width is not a learnability or fixed-budget claim. The proof needs its own qualifications; it is not executable pseudocode. |
| Figure 3, p. 19 | Citation micro-F1 falls as Gaussian feature replacement increases. Pooling is more robust than the plotted comparator, but the plot does not establish useful transfer from arbitrary random identifiers to new graphs. |

All three numbered figures, the result table, both algorithms, and relevant mathematical pages were actually viewed. Complete text and appendices were read. Visual and source records do not imply model execution.

## 3. Evidence, conditions, and competing explanations

| Dataset and task | Historical information and evaluation conditions |
| --- | --- |
| Citation subject prediction | 302,424 nodes, six biology-related subjects, undirected citation graph, average degree 9.15. Train on 2000–2004; hold out 2005, with 30% of that period used for validation. Features include degree and abstract representations derived from 300-dimensional word vectors. |
| Reddit community prediction | 232,965 posts from September 2014, graph edges from shared commenters, reported original average degree 492. Train on the first 20 days; later posts form held-out data, with 30% used for validation. Features combine title/comment word-vector averages, score, and comment count. These are not all available at post creation. |
| Protein function prediction | Protein–protein interaction graphs from human tissues, 121 potentially overlapping function labels, average 2,373 nodes and degree 28.8. Train on 20 graphs; two validation and two test graphs. The paper averages the two test graphs' F1 scores. Features are sparse biological annotations; 42% of nodes have all-zero features. |

These are reported dataset conditions, not reconstructed exact split files. The Reddit text says 50 communities, while Appendix B specifies ranks 11–50, which contains 40; the actual class map must settle any dataset reproduction. The released example is a small demonstration subset. Do not infer the full dataset's label count from that subset or from an inconsistent prose count. Citation data require an appropriate Web of Science license. [P1, §§4.1–4.2, Appendices B–C]

Selected Table 1 micro-F1 values illustrate the decisions without hiding the variants:

| Model | Citation unsupervised / supervised | Reddit unsupervised / supervised | Protein unsupervised / supervised |
| --- | --- | --- | --- |
| Raw features | $0.575 / 0.575$ | $0.585 / 0.585$ | $0.422 / 0.422$ |
| GraphSAGE-GCN | $0.742 / 0.772$ | $0.908 / 0.930$ | $0.465 / 0.500$ |
| GraphSAGE-mean | $0.778 / 0.820$ | $0.897 / 0.950$ | $0.486 / 0.598$ |
| GraphSAGE-LSTM | $0.788 / 0.832$ | $0.907 / 0.954$ | $0.482 / 0.612$ |
| GraphSAGE-pool | $0.798 / 0.839$ | $0.892 / 0.948$ | $0.502 / 0.600$ |

“Unsupervised” describes encoder training. Its reported classification still uses a classifier fitted with training labels on frozen embeddings. The fully supervised encoder directly optimizes label prediction. Their difference is not a label-free evaluation. Pooling does not dominate every column, and the mean versus pooling difference is not uniformly large.

The paper controls shared samplers, iterators, losses, and search grids across its aggregation comparisons, but capacity allocation and operations still differ. Relative gains over raw features combine relational information, a learned encoder, and training changes. The pooling theorem does not isolate the cause of those gains. Later analysis of mean and maximum explains concrete information losses when features repeat; it does not predict the best aggregator for every feature-rich classification task. [R2, §5](https://arxiv.org/html/1810.00826v3)

Later variance-reduction research changes both sampling and the learning procedure. Its protein/reddit recipe also changes width, dropout, and layer normalization. Consequently, its stronger results cannot be assigned to a sampler alone or used to freeze the original aggregator ranking into a universal rule. Its distinction between an unbiased linear neighbor estimate and a biased nonlinear output informs the sampling advice below. [R3, §2.3 and supplemental experiment setup](https://arxiv.org/pdf/1710.10568v3)

Historical settings include two layers, $S_1=25$, $S_2=10$, 256-dimensional layer outputs, batch size 512, Adam, and ten supervised epochs. Pool transforms use hidden width 512 or 1,024; recurrent summaries use 128 or 256 hidden units. The supervised learning-rate grid is $\{10^{-2},10^{-3},10^{-4}\}$; the corrected unsupervised grid is $\{2\cdot10^{-6},2\cdot10^{-7},2\cdot10^{-8}\}$. Those values belong to the historical objective scaling and implementation. The released script's different default is not a reason to overwrite the paper or transplant the tiny grid into another loss reduction. [P1, Appendix C]

Appendix C reports a neighborhood cap of 128 and additional edge downsampling of the especially dense Reddit graph before these experiments. Fanout therefore does not describe all information removal. The pinned supervised script defaults to a cap of 128, while its unsupervised counterpart defaults to 100; these are separately recorded release defaults, not a correction of the paper's experimental account.

The runtime advantage over online DeepWalk includes the latter's new walks and optimization for unseen nodes. It is not a comparison of two already available embedding lookups. Figure 2A also compares training batches of 512 with inference for 79,534 test nodes, and Appendix C reports different hardware for DeepWalk. These timings support the operational distinction, not a portable hundred-fold latency promise.

## 4. Reconcile the paper and the pinned release

The [author repository](https://github.com/williamleif/GraphSAGE/tree/a0fdef95dca7b456dab01cb35034717c8b6dd017) was inspected at commit a0fdef95dca7b456dab01cb35034717c8b6dd017. This identifies the inspected release, not a verified winning experimental checkpoint.

| Choice | Paper algorithm | Inspected release and consequence |
| --- | --- | --- |
| Combining self and neighbor | Apply a matrix to their concatenated inputs. | Aggregators separately project the two branches, then normally concatenate their outputs. The output width doubles the per-branch width. With concatenation disabled, adding separate projections is algebraically the paper's joint linear transform. |
| Layer activation/normalization | ReLU and unit normalization at every layer in Algorithm 1. | The aggregate routine uses an identity activation at the final layer and normalizes only final embeddings. These are different functions and optimization conditions. |
| Neighborhood draws | Uniform draws, with replacement when requested count exceeds degree. | Build a fixed-width adjacency reservoir, then shuffle column positions and slice. For low degrees, replace the entire row with draws with replacement; do not retain all original neighbors before filling a deficit. Both high-degree truncation and low-degree replacement can exclude real neighbors until the reservoir is rebuilt. Shared column shuffling also correlates batch draws. |
| Empty neighborhoods | Not fully specified. | Uses a sentinel row; supervised training excludes zero-training-degree roots. The tutorial instead defines an empty summary and allows supervised isolated roots. |
| Recurrent sequence lengths | Randomly permuted neighbors. | Infers lengths from nonzero feature rows. A real all-zero feature is not padding; the tutorial uses explicit masks and lengths. |
| Unsupervised roots and negatives | Expected negative distribution in Equation 1. | Shares a degree-smoothed negative sample list across a batch, uses a summed binary loss divided by the positive-pair batch size, and clips each gradient coordinate to $[-5,5]$. |
| Stochastic encoder reuse | Appendix A defines one sampled state per node and layer within its expanded computation. | The unsupervised build separately samples the first endpoints, second endpoints, and negative roots, sharing parameters but not necessarily their sampled states. The tutorial instead reuses one state per node and layer across all roles; collisions can change loss terms and expected gradients. |
| Inductive inputs | Feature-based encoder. | Optional per-node identity features were added for static settings. Their untrained rows do not provide the claimed unseen-node representation capability. |

Relevant files are the aggregation and sampling modules, model constructors, loss layer, iterators, preprocessing, and training entry points. The tutorial's original pseudocode below is not copied from those files. It deliberately uses explicit layer-indexed neighbor lists, full eligible adjacency rather than a permanent reservoir, and a fully specified paper-style encoder.

For example, a node with two real neighbors $a,b$ and reservoir width three can receive the stored row $[a,a,a]$. Later column shuffles cannot recover $b$. With degree $d>0$ below reservoir width $M$, a particular neighbor's omission probability is $(1-1/d)^M$. This is an analytical consequence of the whole-row replacement rule, not an executed experiment. The tutorial's fresh draws can also miss a neighbor in a batch, but do not make that omission persist through a stored reservoir.

## 5. Implement the encoder

### 5.1 Information and tensor contracts

Represent each graph with stable external node identifiers, a separate identifier-to-row map, feature rows $x_v\in\mathbb R^{d_0}$, and adjacency lists of real neighbor identifiers. Remove duplicate graph edges unless multiplicity has a task meaning. In the default simple undirected construction, store both directions, exclude self from the neighbor list, and supply self exactly once through its own branch. A sampled repeat is different from an accidental duplicate graph edge.

Define a training-visible graph before computing degree features, random walks, negative weights, or adjacency. For a strict unseen-node experiment, training propagation excludes held-out nodes and their incident edges. Validation/inference may use a declared available graph containing new unlabeled nodes; a chronological deployment may use only features and relations available at its cutoff. Never use their labels as features. Newly inferred nodes can communicate with other new nodes if those relations are available at inference; “unseen” does not mean isolated.

Fit numerical feature means and population scales only on training-visible observed values. Impute missing values with those means and add missingness flags; use scale one for a constant column, and reject or drop an entirely unobserved column under a saved schema. Keep truly binary indicators as indicators if that is the declared representation. Real zero vectors remain real nodes. New categorical values use a reserved unknown category. Save all transforms and feature order; no new-graph refitting occurs during inference.

Choose $K=2$, layer widths $d_1=d_2=256$, and mean aggregation as a transparent starting construction, not a proven optimum. The historical fanouts mean **ten immediate neighbors for each final target, then twenty-five first-layer neighbors for each required intermediate node**. All centers also need their own earlier-layer state. Thus the exact dependency bound includes self branches, not merely 250 leaf slots.

### 5.2 Fix the sampled computation before evaluating it

Let $B_K$ be the unique roots required by the current objective. For each $k=K,\ldots,1$ and each $v\in B_k$, store a list $L_k(v)$ of $S_k$ uniformly chosen eligible neighbors. Use no replacement when degree is at least $S_k$ and independent draws with replacement when it is smaller. For degree zero, store an empty list. Form

$$
B_{k-1}=B_k\cup\bigcup_{v\in B_k}\operatorname{unique}(L_k(v)).
$$

Deduplicate computation nodes in $B_{k-1}$, **not entries in $L_k(v)$**. The latter multiplicities determine means and recurrent sequences. Samples are fixed for that forward/backward update and independent across layers and new training batches. Reuse a node's state within a layer of this declared computation; sum all gradient contributions through its uses. Sampling choices are discrete inputs, not differentiable parameters.

The sets must include roots and all needed neighbor features, not just root feature rows. Maintain a row map for every layer and the edge-to-row correspondence when gathering. During activation recomputation, reuse the same lists, recurrent permutations, and any dropout masks; resampling then computes a different gradient.

~~~text
ENCODE(roots, visible_graph, features, parameters, recorded_random_stream):
    required[K] = unique(roots)
    for k from K down to 1:
        for v in required[k]:
            eligible = adjacency_in_visible_graph[v]
            if len(eligible) == 0: lists[k,v] = []
            else if len(eligible) >= S[k]: lists[k,v] = shuffle(copy(eligible))[:S[k]]
            else: lists[k,v] = [uniform_draw(eligible) for draw in range(S[k])]  # S[k] draws
        required[k-1] = required[k] union all identifiers in lists[k,*]
    state[0,v] = features[v] for every v in required[0]
    for k from 1 to K:
        for v in required[k]:
            values = gather state[k-1,u] for every occurrence u in lists[k,v]
            x = state[k-1,v]; values = real occurrences only (retain zero feature rows)
            if kind == convolutional:
                raw = W[k] @ ((x + sum(values, initial=zeros_like(x)))/(1+len(values))) + b[k]
            else:
                if not values: summary = zeros(configured_summary_width[k])
                else if kind == mean: summary = sum(values)/len(values)
                else if kind in [max_pool,mean_pool]:
                    rows = [ReLU(P[k] @ a + c[k]) for a in values]
                    summary = coordinate_max(rows) if kind == max_pool else mean(rows, axis=rows)
                else:                              # LSTM; reuse permutation on recomputation
                    h,cell = zeros(recurrent_width),zeros(recurrent_width)
                    for a in saved_random_permutation(values): h,cell = LSTM_k(a,h,cell)
                    summary = h
                raw = W[k] @ concatenate(x,summary) + b[k]
            activated = ReLU(raw)
            next[v] = activated / max(norm2(activated), epsilon)
        state[k] = next
    return state[K,roots], preserving the requested root-to-output mapping
~~~

The four aggregation families use the following parameter dimensions and gradient conventions. Use $\epsilon=10^{-12}$ in full-precision normalization as a declared numerical floor; compute norm and division in at least 32-bit precision. A zero activated vector maps to zero. Near-zero vectors can amplify derivatives by up to the reciprocal floor, so record their frequency and gradient norms. This safeguard does not turn a dead ReLU into a trainable path.

### 5.3 Aggregators, initialization, and gradients

**Mean.** For a nonempty list of length $s$, use $a_v^k=s^{-1}\sum_{u\in L_k(v)}h_u^{k-1}$, counting repeats; for an empty list use the zero vector of width $d_{k-1}$. Set $W_k\in\mathbb R^{d_k\times 2d_{k-1}}$. Its two blocks learn distinct self and neighbor transforms. Every occurrence receives the mean's derivative divided by $s$; repeated identifiers accumulate those contributions.

**Convolutional comparator.** Replace the concatenate/project step by

$$
r_v^k=W_k\frac{h_v^{k-1}+\sum_{u\in L_k(v)}h_u^{k-1}}{1+|L_k(v)|}+b_k,
\qquad W_k\in\mathbb R^{d_k\times d_{k-1}}.
$$

Then apply the same activation and normalization. Empty neighborhoods still propagate the center. Sampled repetitions change the effective self-to-neighbor weight; this is not automatically the full-neighborhood operator.

**Pooling.** Give layer $k$ a shared transform $P_k\in\mathbb R^{p_k\times d_{k-1}}$ and bias $c_k$. For each real occurrence compute $q_u=\operatorname{ReLU}(P_kh_u^{k-1}+c_k)$, then take the coordinate-wise maximum $a_v^k=\max_u q_u$. Use a zero summary only for an actually empty list. Exclude padding before maximum; a placeholder can otherwise win coordinates. Set $W_k\in\mathbb R^{d_k\times(d_{k-1}+p_k)}$. Start with $p_k=512$ when following the paper's small pool setting; compare smaller widths if the transform dominates cost. Gradients flow through winning elements. For exact ties, split the gradient equally among tied occurrences as a declared symmetric subgradient rule. Mean-pooling is the explicit alternative of averaging the transformed $q_u$; it changes which neighbors receive gradients.

**Long short-term memory (LSTM).** Randomly permute the real sampled list once per forward computation. Reset hidden and cell states $s_0,c_0=0$ separately for every center and layer. With recurrent width $r_k$ and input $h_j$, compute

$$
\begin{bmatrix}i_j\\f_j\\o_j\\g_j\end{bmatrix}
=
\begin{bmatrix}\operatorname{sigmoid}\\\operatorname{sigmoid}\\
\operatorname{sigmoid}\\\tanh\end{bmatrix}
\left(A_kh_j+U_ks_{j-1}+a_k\right),\qquad
c_j=f_j\odot c_{j-1}+i_j\odot g_j,\quad
s_j=o_j\odot\tanh(c_j).
$$

Here $A_k$ is $4r_k$ by $d_{k-1}$ and $U_k$ is $4r_k$ by $r_k$. The summary is the last real hidden state, or zero for an empty list, and $W_k$ has shape $d_k$ by $d_{k-1}+r_k$. Use explicit real lengths; an all-zero real input still advances the cell. Start with $r_k=128$ for the smaller historical summary. Backpropagate through the full local sequence without detachment; states never carry between centers, batches, or graphs.

Initialize each affine matrix independently from a uniform distribution on $[-\sqrt{6/(f_{\rm in}+f_{\rm out})},\sqrt{6/(f_{\rm in}+f_{\rm out})}]$, using its actual input/output dimensions. Set affine biases to zero and LSTM forget-gate bias to one; the latter is a declared teaching choice. Layer parameters are independent but shared across all nodes and all positive/negative roles. Initialize prediction heads similarly. Frozen input features have no optimizer state. Do not zero both a new upstream transform and its downstream projection: that can remove the first learning signal.

### 5.4 An error-revealing trace

Let a root $v$ have neighbors $a,b$ and a requested fanout three. A valid with-replacement list is $[a,a,b]$. If their scalar states are two and eight, the mean is four, not five. Deduplicating only the computation set still computes each state once and gathers it twice where required.

For two layers with $L_2(v)=[a,b]$, first compute layer-one states for $v,a,b$ from their stored layer-one neighbors and raw self features. Only then compute $v$'s layer-two state. Updating $a$ and immediately using its new value while other neighbors still have old values changes the operation with iteration order.

For a real zero-feature protein and a nonzero-feature protein, both are valid sampled neighbors. A feature-derived “padding mask” that removes the zero row changes a mean denominator, can truncate an LSTM sequence, and removes its structural participation. Empty lists and zero vectors must therefore remain distinct.

## 6. Objectives, updates, selection, and final outputs

### 6.1 Unsupervised graph-context learning

Construct positive ordered pairs using only the training-visible graph. A fully specified tutorial follows the inspected walk routine: start 50 independent walks at every nonisolated training node; each walk makes five uniform neighbor transitions. Pair the start with positions one through four when that position differs from the start. Repeated pairs retain their frequency; the fifth transition is not emitted by this routine. Store the walk seed and pair list. This is a precise released-code convention; “length five” alone does not specify a context window. Isolated roots produce no such supervision.

Sample negatives with replacement from eligible training nodes using

$$
p(n)=\frac{\deg(n)^{0.75}}{\sum_{w\in V_{\rm train}}\deg(w)^{0.75}}.
$$

Use degrees in the declared training graph, before any optional reservoir truncation. If the denominator is zero, this objective has no usable graph supervision; return no unsupervised model and use a separately specified supervised or feature-only task. The tutorial takes $Q=20$ negatives per positive pair, independently across pairs. Sharing negative identifiers across a batch preserves the expected negative sum **conditional on fixed embeddings and their differentiation graph**, while changing correlations. That conditional statement does not equate the tutorial's reusable node states with the release's separately sampled objective roles. Do not remove positive collisions or add hard negatives without declaring the changed distribution.

For a batch of $b$ positive pairs $(u_i,v_i)$, compute embeddings for the union of all positive and negative roots with the **same** encoder parameters. Let $\operatorname{softplus}(x)=\log(1+\exp x)$, evaluated stably. Minimize

$$
\mathcal L_{\rm context}=\frac1b\sum_{i=1}^{b}
\left[\operatorname{softplus}(-z_{u_i}^{\top}z_{v_i})
+\sum_{j=1}^{Q}\operatorname{softplus}(z_{u_i}^{\top}z_{n_{ij}})\right].
$$

```text
pairs = []
for u in train_visible_nodes with degree[u] > 0:
    repeat 50 times:
        v = u
        for step in [1,2,3,4,5]:
            v = uniform_draw(train_adjacency[v])
            if step <= 4 and v != u: pairs.append((u,v))
if len(pairs)==0: return no_unsupervised_model
for nonempty batch of pairs from pairs:
    weights = [degree[n]**0.75 for n in train_visible_nodes]
    negatives[i,j] = categorical(weights/sum(weights)) mapped to its node ID
                     for each pair i and j in range(Q)
    z = ENCODE(unique(batch endpoints and negatives), train_graph, features, params, rng)
    numerator = 0
    for i,(u,v) in enumerate(batch):
        numerator += softplus(-dot(z[u],z[v]))
        for n in negatives[i]: numerator += softplus(dot(z[u],z[n]))
    loss = numerator/len(batch)
```

A root with no neighbors uses the configured zero summary or its own state in the convolutional branch. The walk sampler gives it no positive pairs. In the tutorial encoder, a sampled negative can reuse the very same root embedding. The released sampler uses a fixed adjacency reservoir and its loss can share negatives across a batch, as detailed in §4. [Release a0fdef9, `UniformNeighborSampler`, `MeanAggregator`, `MaxPoolingAggregator`, `SeqAggregator`, `run_random_walks`, and `BipartiteEdgePredLayer`](https://github.com/williamleif/GraphSAGE/tree/a0fdef95dca7b456dab01cb35034717c8b6dd017/graphsage)

There is no extra multiplication by $Q$ after explicitly summing $Q$ samples. Both endpoints and negatives receive gradients; none is an exponential-moving-average target or a detached lookup. Duplicate loss pairs still count repeatedly even if embeddings are computed once. With unit-normalized embeddings, dot products are bounded, so a nonzero loss floor is expected; do not infer optimization failure merely because the binary loss cannot approach zero.

The state-reuse difference is visible when a negative identifier equals its start node $u$. Away from the normalization floor, the tutorial uses $z_u^\top z_u=1$, so that individual negative term is constant and has zero parameter gradient. Separate sampled realizations instead yield $z_u(\omega_1)^\top z_u(\omega_2)$, which need not be one and can have a nonzero gradient. Here $\omega_1,\omega_2$ denote distinct sampling plans, not different weights. The tutorial deliberately retains its coherent per-node reuse and collision policy; it does not claim to reproduce the release's joint stochastic objective.

For downstream classification, freeze the selected encoder, generate training embeddings under the declared inference sampling policy, and fit a new affine logistic classifier using training labels only. Use the supervised losses below with encoder updates disabled. P1 used a scikit-learn logistic classifier with then-current defaults; this tutorial's explicit optimizer avoids presenting those historical defaults as recovered. Return encoder, feature schema, classifier, class order, thresholds, and sampling policy together. Raw embeddings alone are not class predictions.

### 6.2 Single-label and multilabel supervision

For a head $o_v=Hz_v+c$, use stable softmax cross-entropy averaged over labeled roots for a single mutually exclusive class. Predict the maximum-probability class, resolving exact ties by the saved class order. For overlapping labels, use independent sigmoid logits and average binary cross-entropy over observed node-label entries:

$$
\mathcal L_{\rm multi}
=\frac{\sum_{v,c}m_{vc}\,[\operatorname{softplus}(o_{vc})-y_{vc}o_{vc}]}
{\sum_{v,c}m_{vc}}.
$$

Unknown labels are masked, not assumed negative. An all-masked batch performs no optimizer update. Use threshold $0.5$ initially; if thresholds are tuned, do so on validation only and save them with the model. Compute micro-F1 from pooled true-positive, false-positive, and false-negative counts over the declared evaluation population, with zero when the denominator is zero. For the historical protein comparison, compute each test graph's micro-F1 then average the two, rather than silently pool differently sized graphs. Use the same aggregation for selection and comparisons.

The supervised route trains encoder and head jointly from the start. The unsupervised-plus-classifier route trains them in two separate stages. An optional combined objective needs a declared relative weight and normalization; neither Figure 1 nor Equation 1 requires combining them.

### 6.3 Training and persistent state

A complete tutorial starts without dropout or weight decay, isolating sampling and aggregation effects. For supervised training, compare constant Adam rates $10^{-3}$ and $10^{-4}$ within ten epochs, selecting by validation. For context training, use one declared pass over the walk-pair list as the initial budget and compare the same two rates under the explicit per-pair mean above; these are teaching candidates, not replacements for historical values or validated optima. Specify the candidate order before selection. If loss or validation is still improving at the budget end, record that observation and compare a longer budget rather than claim convergence.

Use Adam with $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon_{\rm Adam}=10^{-8}$, fresh zero first/second moments and update age for each trainable parameter. The update is

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,\quad
\theta_t=\theta_{t-1}-\eta_t
\frac{m_t/(1-\beta_1^t)}
{\sqrt{v_t/(1-\beta_2^t)}+\epsilon_{\rm Adam}}.
$$

Check inputs, outputs, loss, gradients, candidate moments, and candidate parameters for finite values before committing the update. If any fails, terminate that trial with the last valid selected checkpoint and a failure flag; if none was selected, return no valid model. Do not keep changed parameters with old moments or advance the successful-update schedule after a rejected update. Gradient clipping is initially off in this tutorial; the release's coordinate clipping is a separate choice. If clipping is introduced, record its rule and threshold and apply it before moment computation.

Microbatch accumulation divides summed loss numerators by the total participant count once per optimizer step. Do not average unequal-size microbatch means. Context losses count positive pairs, not all positive-plus-negative terms; multilabel losses count observed entries. Repartitioning sampled computation can change shared random draws even when the loss normalization is unchanged. Hold the sampling plan fixed when claiming exact regrouping equivalence.

After each epoch and at the budget end, evaluate the entire validation target set under a fixed recorded sampling policy. Supervised trials maximize the declared validation F1; ties prefer the earlier checkpoint, then earlier candidate. Context-only encoder selection minimizes held-out validation-context loss with fixed positive pairs and negatives; ties prefer earlier checkpoints. Generate those positive pairs by the same walk procedure on the declared validation-visible graph, restricted to starts in validation nodes, and freeze negatives drawn from that graph's eligible degree distribution. Never place these validation pairs in training. That validates context prediction, not downstream classification. A later logistic head is selected by validation classification F1 with the encoder frozen. If selecting encoders using label performance instead, label that procedure explicitly and charge all classifier fits to tuning cost. Reject a selection setup with no evaluable labels or context pairs before training; if no finite evaluation ever produces a candidate, return no selected model rather than silently use the last state.

Save the selected state separately from the latest resumable state. Exact resume includes parameters, moments and per-parameter ages, epoch/pair position, sampler and permutation random states, feature transforms, visible-graph version, hyperparameters, and selection history. Context-only stages do not consume training labels; head stages do. Replacing the graph or objective starts a declared recovery comparison, not an exact resume.

### 6.4 Inference and reproducibility

For new nodes, attach only eligible observed features and edges, preserve preprocessing and class meanings, expand dependencies, and run the learned encoder without gradient updates. The tutorial stores an inference seed and creates one fixed sampled plan per graph snapshot and layer, independent of output batching. The LSTM route also stores its sequence permutations. This makes repeated inference reproducible under the same node identifiers and graph version; it does not prove invariance to arbitrary identifier changes in a single random draw. Mean and pooling remain invariant to order within the already selected lists.

If inference variance matters, compare one versus several independently seeded plans on validation. Average **probabilities** for class prediction, then threshold or take argmax; record the number and seeds. Averaging normalized embeddings and then applying a head is a different predictor. The embedding-export contract uses one recorded plan by default and preserves external node identifiers alongside every row.

For mean or pooling on a manageable graph, a full-neighborhood, layer-by-layer pass is another deterministic option: compute all needed previous-layer states, aggregate all eligible neighbors, then commit the next layer. This changes the sampled training computation and may change accuracy; select the inference policy on validation. It is not an unbiased reconstruction obtained simply by increasing the sample count.

```text
supervised_fit(mode, eligible_roots, mask):
    if mode == frozen_probe: load selected encoder; freeze its parameters and sampling policy
    initialize affine class head; active = head if frozen_probe else {head,encoder}
    for training batch in declared budget:
        observed = valid class rows if exclusive else observed binary (row,class) pairs
        if len(observed)==0: continue
        z = ENCODE(batch.roots,training_visible_graph,features,encoder,replayed_or_new_plan)
        logits = z @ W + b
        if exclusive: L = mean_i(logsumexp(logits[i])-logits[i,label[i]]) over observed
        else: L = mean_(i,c)(softplus(logits[i,c])-label[i,c]*logits[i,c]) over observed
        use gradients of L only for active parameters in the stated training/selection loop
    return selected encoder, head, class order, thresholds and saved inference plans

predict(nodes, selected, plans):
    require len(plans)>0
    for plan in plans:
        z = ENCODE(nodes, prediction_visible_graph, features, selected.encoder, plan)
        o = z @ selected.W + selected.b
        p[plan] = softmax(o,axis=classes) if exclusive else sigmoid(o)
    P = mean(p, axis=plans)
    return node IDs with P and (first_argmax(P) by class order if exclusive
                               else P>=saved_thresholds elementwise)
```

For binary predictions 0.2 and 0.8 on two plans, the mean 0.5 is positive under the stated inclusive threshold. A frozen probe uses the selected unsupervised encoder; supervised end-to-end training also updates encoder parameters.

## 7. Customize the structure and its training together

The following changes are selected because they alter what information survives, which parameters receive gradients, or how much sampled computation is required. They are more consequential than copying a default fanout or rate across tasks.

| Change | Construction and checkpoint handling | Initial learning and coupled training |
| --- | --- | --- |
| Fanout or reservoir size | Change the stored-list sampler; no matrix shapes change. A persistent capped reservoir must be rebuilt or explicitly retained. Exact resumes require retaining its contents. | Predictions and noise change immediately. Compare the old recipe, then a retuned rate/budget at equal processed-neighbor or wall-clock cost. Higher fanout can reduce sampling noise while reducing the number of updates affordable; it is not a free capacity increase. |
| Depth | Add independently initialized layer parameters with consistent input/output widths, rebuild the dependency plan, and retain the old layers as a warm start. Removing layers requires reconnecting matching widths or a new projection. | A new concatenate/project/ReLU/normalize layer is not an identity. Sample counts multiply and earlier gradients change. Start recovery at the old peak and one-third of it; inspect normalization-floor events and gradient scale. Compare extra depth with larger fanout at existing depth. |
| Hidden or internal width | Resize the layer transform, the next layer's self and neighbor input blocks, pool/LSTM matrices, and final head by semantic coordinates. A fresh smaller model is complete; arbitrary trained-channel deletion is not preserving. | Independently initialize new entries and reset recovery moments. Normalization couples all coordinates, so merely zero-padding a classifier's new input weights does not preserve earlier normalized states when new hidden channels are active. Compare matched-budget recovery and update-to-weight ratios. |
| Mean versus pooling | Replace the mean with the explicit pool transform and resize the neighbor input block. Initialize the pool and affected block freshly; retain unrelated layers if desired. | Max sends gradients only through winners; mean trains every sampled occurrence. Increasing pool width can create more winning paths but adds memory and compute. Inspect winner concentration and training fit before increasing learning rate. Mean-pooling is a separate, fully defined alternative. |
| Recurrent versus symmetric aggregation | Replace the LSTM with mean or pooling and resize the neighbor projection. Drop the removed recurrent parameters and states. | Removing order sensitivity also changes capacity and gradient paths. Compare over multiple evaluation permutations for the old LSTM; do not attribute every gain to invariance. A new aggregator needs recovery, not only shape-compatible loading. |
| Final activation or normalization | To follow the release more closely, remove the final ReLU and normalize only the final embedding, keeping all dimensions. Recheck intermediate magnitudes and the head. | With the paper-style final ReLU, embeddings are nonnegative and negative-pair logits cannot become negative. A signed final layer permits negative affinities. Intermediate normalization removal changes scales; retain weights only as a warm start, reset moments, and retune rate before interpreting loss differences. |
| Input schema | Add or remove semantically named input columns and resize every first-layer path reading those features, including pool or recurrent inputs. | Preserve old columns by name; initialize new columns consistently. Dropping predictive information cannot be fixed by learning rate. Avoid interpreting missing features as a new node identity table. |

For any recovery run, preserve target/class meaning and evaluation conditions, reset Adam moments and ages, and record a new schedule. The constant-rate tutorial needs no warmup by default. If a new layer or scale change causes large early updates, compare a linear warmup over the first 5% of the fixed update budget, then hold the peak through 50% and decay linearly to one-tenth of it by the end. This is a proposed diagnostic recipe, not an empirical law. When the total budget changes, recompute these endpoints instead of truncating a long schedule.

If temporarily training only new parameters, freeze old parameter updates while retaining derivatives through old operations into new inputs. Exclude frozen parameters from momentum and decay updates. On unfreezing, initialize their moments and bias-correction ages together; keep the new module's already accumulated state unless a documented full reset is intended. Comparing separate parameter-group rates, such as equal rates versus a smaller backbone rate, requires a fixed budget and selection rule. There is no general requirement that all new layers use a particular rate multiplier.

A useful diagnostic sequence distinguishes (1) output preservation immediately after conversion, (2) new architecture with the old recipe, and (3) new architecture after bounded retuning. Give the original architecture equal tuning effort where necessary. Failure after retuning does not alone prove a representational limit; use explicit counterexamples or information arguments where available.

## 8. Transfer to another setting

### 8.1 A new tissue or another feature-compatible graph

Objects are proteins, relations are observed interactions, inputs are the same annotation schema, targets are the same function vocabulary, and outputs are per-protein sigmoid probabilities. A frozen encoder can generate new embeddings without per-protein optimization. New graph identifiers need no trained lookup rows. Graph membership must prevent accidental edges across tissues. Evaluate each graph separately when the task values graph-level generalization equally.

Architecture reuse remains possible if feature semantics change, but weight reuse then needs an adapter and evidence. Missing assays, changed annotation definitions, or an entirely new label vocabulary invalidate simple checkpoint application even when array widths match. The original graph split demonstrates one form of held-out-graph prediction; it does not establish transfer across arbitrary organisms or measurement pipelines.

### 8.2 Directed operational networks with node-level classification

For an operational graph, define nodes as devices, directed edges as permitted signal or material flow, features as measurements available before a prediction cutoff, and labels as a specified future failure class. Split by deployment/time boundary before fitting transforms or constructing graph-derived features. This is a proposed use, not an experiment from P1.

Use separate incoming and outgoing sampled lists with their own fanouts. At each layer compute means $a_{\rm in},a_{\rm out}$ using the earlier rules, then

$$
r_v^k=W_k[h_v^{k-1};a_{\rm in};a_{\rm out}]+b_k,
\qquad W_k\in\mathbb R^{d_k\times3d_{k-1}}.
$$

Apply the same activation and normalization, train an affine single-label or multilabel head with the appropriate loss, and return probabilities aligned to the original device identifiers. Empty directions have zero summaries. Incoming and outgoing budgets count separately. If an event can propagate only downstream, omit the outgoing-neighbor influence rather than reverse edges for convenience.

A warm start from a mean encoder can copy its self and incoming-neighbor blocks and set the new outgoing block to zero. At conversion, with unchanged incoming lists and all other choices, predictions are identical. The zero outgoing block can receive a gradient proportional to the existing loss derivative times the outgoing summary. It does not require detaching that summary. Reset recovery optimizer state and compare whether the new route improves the relevant errors without using future measurements. This is preservation relative to the chosen incoming-only model, not to an old undirected graph whose information changed.

### 8.3 Invalid mappings

Predicting a new node from only a fresh learned identity row is not the trained feature-based induction mechanism. New arbitrary identifiers do not carry the feature relationships learned on old nodes. Structural features can support an alternative encoder, but degree alone cannot identify all structures.

Likewise, using a post's eventual comment count, score, or future shared-commenter edges for a prediction required at creation changes the information available to the task. A correct temporal adaptation must rebuild those inputs at the cutoff and retrain or evaluate under that restriction. Relabeling the same retrospective experiment “online” does not supply the missing information.

The graph-context objective also encodes a proximity preference, not a universal notion of task similarity. If neighboring devices have complementary failure roles or adjacent entities should have different labels, the unsupervised dot-product objective may oppose the downstream distinction. Compare the supervised encoder and a feature-only control before assuming graph-context pretraining is useful.

## 9. Operational limits and concrete extensions

### 9.1 Multiplicity and rare-neighbor information can disappear

For identical center states and neighbor vectors $a,b$, the multisets $\{a,b\}$ and $\{a,a,b,b\}$ have equal means and equal maxima after any shared element transform. Pooling also gives the same maximum for $\{a,b\}$ and $\{a,b,b\}$. The first case loses counts under both operators; the second can change a mean while leaving a maximum unchanged. More width in the shared transform does not restore multiplicity after maximum. Repeated identical inputs remain identical inputs. [R2, §5]

A bounded, preserving **node-classification** extension adds the visible degree directly to logits:

$$
o_v=Hz_v+c+a\,\log(1+\deg(v)),\qquad a\in\mathbb R^C,\quad a=0.
$$

Keep the encoder, head, graph, and sampled plans unchanged. Initial predictions are exactly the old ones; the new vector receives $\sum_v\log(1+\deg(v))\,\partial\mathcal L/\partial o_v$, which can be nonzero. Initialize its moments and age to zero. This route survives hidden-state normalization and gives every class its own count response. It does not change exported embeddings, recover arbitrary neighborhood composition, or repair a misleading graph definition. Compare degree-only and encoder-only controls, plus the combined model, stratifying by degree and held-out graph. Reject the extension if it exploits a dataset-specific degree shortcut or fails the deployment objective.

For an encoder that must retain count-sensitive neighborhood content, replace the mean by the explicit full-neighbor sum, or by $\deg(v)$ times a uniform sampled mean, and retrain. The latter estimates the linear sum conditionally on fixed states, but changes magnitude with degree and remains stochastic through later layers. Normalization can still erase a pure scalar count change when all transformed vectors are collinear. Thus neither this modification nor the logit adapter establishes universal graph expressiveness.

### 9.2 Reduce wasted sampling without claiming an unbiased complete network

A bounded alternative for the **mean** aggregator uses fixed, feature-informed sampling probabilities. For each eligible directed neighbor $u$ of $v$, compute a nonnegative score $s_u=\|x_u\|_2$ from saved transformed input features and define

$$
q(u\mid v)=\frac{1-\lambda}{\deg(v)}
+\lambda\,\frac{s_u+\delta}{\sum_{w\in\mathcal N(v)}(s_w+\delta)},
\quad 0\le\lambda<1,\quad \delta>0.
$$

Use $\lambda=0.5$ and $\delta=10^{-3}$ only as declared initial comparison settings; the uniform mixture bounds inverse weights. Recompute the table when graph visibility or features change. Draw $S_k$ neighbors independently **with replacement at every degree** and use

$$
\hat a_v^k=\frac1{S_k}\sum_{j=1}^{S_k}
\frac{h_{u_j}^{k-1}}{\deg(v)\,q(u_j\mid v)}.
$$

For zero degree, return zero without forming probabilities. Keep the same encoder shapes and initialize from the old mean model if desired, but reset recovery moments and sampling state. The feature scores are fixed; no gradient flows through the discrete sampler or probabilities. Store each selected probability with the sampled identifier and use exactly it during backward recomputation. Do not self-normalize the sampled weights or deduplicate occurrences while claiming the displayed estimator.

```text
weighted_mean(v,h,fanout):
    N = eligible_training_or_inference_neighbors[v]; d = len(N)
    if d==0: return zeros(width(h))
    require fanout>0 and 0<=lambda<1 and delta>0
    a[u] = norm2(saved_transformed_features[u])+delta for u in N
    q[u] = (1-lambda)/d + lambda*a[u]/sum(a) for u in N
    draws = sample_with_replacement(N,q,count=fanout)
    return sum(h[u]/(d*q[u]) for each occurrence u in draws)/fanout
```

At degree 2 and draw probability 0.25, that occurrence receives weight 2 before division by fanout. The sampling weights are fixed features in this proposed mean aggregator.

Conditioned on fixed previous-layer states, the expected summary equals the full-neighbor mean by cancellation of $q$. Nonlinearity, normalization, finite sampled earlier layers, and the loss prevent this from proving an unbiased full-network output or gradient. Nor is feature magnitude necessarily a good importance score. Compare uniform and proposed sampling with equal fanouts and complete preprocessing/runtime costs, checking high inverse weights, gradient variance indicators, and validation quality. Lower $\lambda$ if a few weighted observations dominate. Reject it if the added table storage and rebuilding cost exceed the benefit. This is a direct importance-weighted mean proposal, not a reproduction of R3's historical-activation algorithm.

R3 instead uses historical node activations to reduce sampling variance, adding graph-wide state and refresh rules. Its complete method is a separate training algorithm, so this report does not present “cache old embeddings” as an equivalent implementation. Ordinary GraphSAGE hidden caches become stale when parameters, features, or neighborhoods change.

### 9.3 Add a relation-specific route without disturbing the old predictor initially

When the old graph merges semantically different edge types, retain its original computation and introduce one explicitly chosen additional relation list. At layer $k$, use a fresh mean summary $b_v^k$ over that relation's sampled previous-layer states and modify its preactivation by

$$
r_v^k=r_{v,\rm old}^k+\gamma_k R_k b_v^k.
$$

Set $\gamma_k=0$ and initialize $R_k\in\mathbb R^{d_k\times d_{k-1}}$ independently with the earlier affine rule. Keep the original graph paths and normalization placement. Add the relation's dependencies during reverse expansion, including previous states needed for both routes. The new relation is not allowed to replace or delete old neighbors during the preservation comparison.

Initially the old outputs are unchanged. The gate gradient contains the nonzero candidate $R_kb_v^k$ multiplied by the existing downstream derivative; it can be nonzero, although dead activations or an uninformative branch can suppress it. The inner matrix has zero task gradient while its gate is zero and begins receiving one after the gate moves. Do not zero both gate and matrix. Start new optimizer state, preserve derivative paths through any frozen backbone, and compare opening the route jointly against a short new-parameter-only phase under the same total budget.

The additional relation fanout enlarges the dependency expansion and can multiply deeper costs. Choose this extension only for a named missing relation, compare with simply increasing the original fanout, and inspect per-relation errors. A benefit may come from more information or compute rather than a new aggregation principle. This route is an untested proposal and does not establish novelty over relation-aware graph models.

### 9.4 Do not overread the structural theorem

The paper's existence argument assumes distinct, positively separated node features on a compact domain, adequate dimensions that can grow with graph size, and access sufficient to recover the relevant neighborhoods. Appendix E itself calls the result an identifiability argument rather than efficient learnability. Its main theorem is about a given graph; the inductive corollary adds a class-wide distinguishability assumption. It does not show that a fixed-width, two-layer sampled model trained on one set of graphs will count triangles on another.

There is also a concrete algebraic discrepancy in the supplied Appendix E. Under its stated simple loop-free adjacency definitions, $b$ is the center's neighbor indicator and $c$ is the sum of those neighbors' adjacency rows. For a triangle centered at node one,

$$
b=(0,1,1),\qquad c=(2,1,1),\qquad b^\top c=2,\qquad d_v=2.
$$

Its printed Equation 11 gives $2(b^\top c-d_v)/(d_v(d_v-1))=0$, while the clustering coefficient is one. With these definitions the correct local count is $b^\top c/[d_v(d_v-1)]$ for degree at least two; define clustering as zero at smaller degrees. This analytical check identifies a local proof-formula problem, not a refutation of the encoder or every possible existence argument. The tutorial does not use that printed expression. Appendix normalization workarounds and a final scalar readout also must not be confused with literal unit-normalization of a scalar output at every layer.

For a task that actually needs triangle structure, one can compute each node's count by enumerating unordered neighbor pairs and testing adjacency, then expose $\log(1+\text{count})$ through the same explicit logit adapter as degree. This costs $O(\sum_v\deg(v)^2)$ with constant-time adjacency tests and respects graph visibility. It is a concrete alternative to hoping that repeated indistinguishable features will reveal the count. It is not a general graph-isomorphism solution.

## 10. Full costs, retained gaps, and review

Let $b$ be the number of unique objective roots before expansion, and $S_k$ the fanout used by layer $k$. Since centers need their own previous states,

$$
|B_0|\le b\prod_{k=1}^{K}(1+S_k),\qquad
\text{sampled list entries}=\sum_{k=1}^{K}|B_k|S_k
$$

before empty-list and overlap reductions. This bounds the explicit self-and-neighbor dependency construction; it supplements the paper's simplified fanout-product notation. In context training, roots include positive endpoints and negatives, potentially up to $b_{\rm pairs}(Q+2)$ before deduplication. Treating only positive starts as the batch cost hides most of the work.

At layer $k$, means cost $O(|B_k|S_kd_{k-1})$ and the joint transform costs $O(|B_k|d_k(d_{k-1}+a_k))$, where $a_k$ is summary width. Pooling adds $O(|B_k|S_kd_{k-1}p_k)$ and retains activations or winner information for backward. The recurrent aggregator adds $O(|B_k|S_kr_k(d_{k-1}+r_k))$ with sequential dependence and saved gate/cell states. Independent layer parameters, gradients, and two Adam moment arrays add storage. Feature gathers, adjacency access, integer index lists, duplicate handling, padding, and transfer between memory devices also matter.

The complete training cost includes backward computation for all objective roles, walk construction/storage, negative sampling, feature transformations, validation embedding generation, downstream classifier fits, and the hyperparameter search. A persistent reservoir saves adjacency lookup effort but stores extra state and restricts accessible neighbors. The proposal in Section 9.2 adds probability tables; the gated relation can increase dependency growth. Full-neighborhood inference can share each node's state once per layer but needs graph-wide intermediate storage or an exact streaming arrangement. Repeated sampled inference multiplies inference cost and does not establish a free accuracy improvement.

Unrecovered items are exact historical processed graph artifacts, winning hyperparameters/checkpoints, the licensed citation split, and the resolution of the Reddit class-count inconsistency for exact reproduction. The pinned release is read as evidence, not executed or certified against historical dependencies. Its zero-feature length heuristic, objective defaults, and normalization differences are recorded rather than silently endorsed. The theorem's local algebraic discrepancy is bounded and does not block the reconstructed encoder.

The useful external findings are integrated into the preceding decisions: PointNet explains the inherited symmetric construction; later expressiveness work sharpens multiplicity limits; variance-reduction work separates linear-estimator reasoning from nonlinear-network guarantees and motivates accounting for new persistent state. The existing graph-convolution and [message-passing report](mpnn-2017-neural-message-passing.md) supply compatible background, without importing their unrelated application claims.

The original review applies to its recorded fingerprint. Document review, implementation correctness, benchmark reproduction, and measured benefit remain separate. No training or method execution was performed.
