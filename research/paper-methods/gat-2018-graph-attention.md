# Graph Attention Networks: Implementation, Transfer, and Structural Changes

## Conclusion and scope

A Graph Attention Network (GAT) learns how strongly to combine adjacent node representations. Its useful change is an edge-wise, feature-dependent weighting rule inside shared graph propagation, with several independently parameterized heads. It can process a previously unseen graph with compatible features. It does not recover missing relations, preserve neighbor counts automatically, or make every head's neighbor ranking depend on the receiving node.

This report studies Veličković and colleagues' paper from the 2018 International Conference on Learning Representations (ICLR), using the supplied 12-page arXiv:1710.10903v3 manuscript dated 4 February 2018. There is no separate appendix in this file. [P1](https://arxiv.org/abs/1710.10903v3) The source record identifies the supplied file, actual figure inspection, external research, and pinned author code.

The implementation below is an original, framework-neutral sparse construction. It follows the paper's core equations and declares training choices where the equations are insufficient. The released TensorFlow example has additional operations, described separately. No method code, training, or benchmark was executed. Proposed adaptations have implementable operations, not demonstrated benefits.

## 1. Coverage and development

| Component | Treatment |
| --- | --- |
| Masked graph attention | Edge direction, self-loops, scores, stable grouped softmax, aggregation, gradients, padding, and isolated nodes. |
| Multiple heads and layers | Independent head parameters, hidden concatenation, final logit averaging, residuals, and synchronous propagation. |
| Learning and outputs | Transductive and inductive data boundaries, single-label and multilabel losses, optimizer state, selection, failure, and inference. |
| Engineering choices | Dense versus sparse work, preprocessing, dropout placement, regularization, batching, and released stopping logic. |
| Customization | Heads, width, depth, residual insertion, graph support, attention scoring, and count information with initialization and training consequences. |
| Evidence and limits | Original controls, static ranking, count loss, information reach, edge semantics, and cross-domain transfer. |
| Exclusions | Exact historical winning checkpoints, a complete reproduction of every baseline, graph-generation methods, and a universal learned graph-construction rule. None is required to implement the specified node classifier. |

**The nearest graph baseline.** A graph convolutional network combines neighbors with coefficients determined by graph degrees, then applies shared learned transformations. GAT instead predicts edge scores from current endpoint features and normalizes scores within each receiving node's neighborhood. Both reuse local parameters across the graph. GAT's normalized attention is not symmetric degree normalization, even when every learned score is equal: equal scores produce a self-inclusive row mean. [P1, §§1–2; retained graph-convolution construction](gcn-2017-graph-convolution.md)

**The inherited attention idea.** Bahdanau attention already used learned endpoint compatibility, softmax, and weighted aggregation. Its alignment network applies a vector nonlinearity before the final scalar projection; GAT's published scalar LeakyReLU after projection is a consequential change, not an interchangeable spelling. [R1, §3, Appendix A.1.2](https://arxiv.org/pdf/1409.0473v7) GAT combines shared local graph processing, attention, and multiple heads. This report does not claim priority for every ingredient or equate chronological precedence with direct influence.

**Induction and sampling.** GraphSAGE had already made feature-and-neighborhood encoders central to unseen-node inference. GAT uses full available neighborhoods in these experiments, whereas the cited GraphSAGE configurations sample them. [P1, §§2.2, 3.4; retained GraphSAGE report](graphsage-2017-inductive-representation-learning.md) The paper's broad contrast with graph-dependent spectral methods should not be extended to every polynomial or local graph convolution. A shared local rule can run on another graph; available inputs and the evaluation split determine whether transfer was actually tested.

## 2. What the diagrams and tables establish

| Visually inspected location | Implementation or interpretation consequence |
| --- | --- |
| Equations 1–3, p. 3 | The receiver and sender contribute to an edge score; softmax runs over the receiver's neighbors, including itself. This is not a softmax across heads or all graph edges. |
| Figure 1 and Equations 4–6, p. 4 | Three pictured heads are parallel independent computations. Hidden outputs concatenate; output heads average before the task's final nonlinearity. A self-loop participates in the same normalization as ordinary neighbors. |
| Table 1, p. 6 | Citation tasks use one graph with few training labels. Protein–protein interaction (PPI) uses disjoint training, validation, and test graphs with overlapping labels. These are different information contracts. |
| Tables 2–3, p. 8 | Citation results summarize 100 runs and PPI results 10 runs. The constant-attention PPI control is much closer to the learned-attention model than the original GraphSAGE baselines are. |
| Figure 2, p. 9 | The two-dimensional t-distributed stochastic neighbor embedding visualization uses the first layer's 64 features on Cora. Seven colors mark classes. Edge thickness combines head contributions and both directions according to the caption. It is neither one directed head's coefficient nor a causal explanation. |

The Figure 2 text describes averaging over heads, whereas the caption describes summing; these differ by a fixed scale for eight heads, but neither licenses recovering individual directed coefficients from the picture. The original graph mask, formulas, and labels determine implementation. The visualization provides qualitative evidence of representation organization, not an accuracy estimate or an edge-intervention experiment.

## 3. Evidence and competing explanations

| Historical dataset | Nodes / reported edges / input features | Targets and split |
| --- | --- | --- |
| Cora | 2,708 / 5,429 / 1,433 | Seven exclusive classes; 140 training, 500 validation, 1,000 test nodes. |
| Citeseer | 3,327 / 4,732 / 3,703 | Six exclusive classes; 120 training, 500 validation, 1,000 test nodes. |
| Pubmed | 19,717 / 44,338 / 500 | Three exclusive classes; 60 training, 500 validation, 1,000 test nodes. |
| PPI | 56,944 / 818,716 / 50 across 24 graphs | 121 binary labels; 20 training graphs (44,906 nodes), two validation (6,514), two test (5,524). |

These are Table 1's counts, not a claim that stored directed edge records, added self-loops, and published edge counts use the same counting convention. Citation learning sees all node features and the graph, while the loss uses only training labels. PPI training excludes the held-out graphs. Reusing the citation protocol for a system that cannot access future graph structure would leak information. [P1, §§3.1–3.2]

For citation classification, Table 2 reports accuracy in percent: GAT obtains $83.0\pm0.7$, $72.5\pm0.7$, and $79.0\pm0.3$ on Cora, Citeseer, and Pubmed. A 64-feature, retested graph-convolution baseline obtains $81.4\pm0.5$, $70.9\pm0.5$, and $79.0\pm0.3$. The reported variability is across runs; it is not a confidence interval for a new dataset. The equality on Pubmed is an important boundary on a blanket improvement claim. Earlier table entries also come from different reported implementations and tuning efforts. [P1, Table 2]

For PPI, Table 3 gives micro-F1 $0.973\pm0.002$ for GAT and $0.934\pm0.006$ for constant attention. The difference is $0.039$ absolute F1, not a 3.9-fold or necessarily 3.9% relative improvement. The improved GraphSAGE comparator reaches $0.768$, while the original GraphSAGE variants are lower. The constant-attention result supports a contribution from learning weights within this architecture; much of the gap to GraphSAGE remains compatible with depth, width, full-neighborhood information, residuals, or training differences. The table does not separate useful edge selection from all optimization or regularization consequences of making coefficients trainable. [P1, §§3.3–3.4, Table 3]

Brody and colleagues later identify the original scorer's query-independent ranking and move its nonlinearity before scalar projection in GATv2. Their analysis and controlled comparisons support this specific representational diagnosis; they do not retroactively explain every original benchmark gain. [R2, §§3–4](https://arxiv.org/pdf/2105.14491v3) Zhang and Xie separately analyze loss of multiplicity under normalized attention and propose additive or cardinality-scaled aggregation. That limitation concerns aggregation, so changing only the scorer does not resolve it. [R3, §§3–4](https://www.ijcai.org/Proceedings/2020/0194.pdf)

A useful diagnostic comparison preserves the graph, splits, width, depth, parameter budget where possible, training budget, dropout, and validation selection: uniform attention; learned original attention; a query-sensitive scorer; and a count-aware extension. Report both unchanged-recipe and equally budgeted retuned results. If a new configuration only wins after additional tuning, the first comparison measures adoption cost and the second measures achievable performance under that budget. Neither alone identifies a unique cause.

## 4. Implement the method

### 4.1 Define the graph and feature contract first

Let $X\in\mathbb{R}^{N\times F}$ contain finite node features. An edge record $(i,j)$ means that node $i$ receives information from node $j$. Define $\mathcal N_i$ as its permitted senders, with exactly one self-edge $(i,i)$. For undirected data insert both directed records for each distinct non-self pair. Deduplicate records for the taught simple-graph model: repeating an edge changes softmax mass and is not harmless storage duplication. A multigraph requires an explicit relation-instance interpretation instead.

Store graph membership per node and prohibit edges across independent graphs in a disjoint-union batch. No padded nodes or padded edges enter the sparse edge list. An isolated real node still has its self-edge; an empty graph has no prediction and is rejected if the task requires a node output. Validate endpoint indices, masks, class vocabulary, and graph availability before building neighborhoods.

For the citation example, row-normalize nonnegative bag-of-words features by their row sum; keep an all-zero row zero. The pinned release also repairs Citeseer test-index gaps and aligns reordered feature and label rows. These are data alignment operations, not learned attention. Do not use row-sum normalization on arbitrary signed measurements. [C1, `utils/process.py`]

For the proposed continuous-feature transfer, first mark missing entries explicitly and reject any nonfinite entry marked observed. Fit each feature's mean and population standard deviation using only its observed training entries. Omit a feature with no observed training entries and persist the retained-column list; newly observed values in an omitted deployment column remain omitted until a separately trained schema revision. Replace a zero standard deviation by one. Impute a retained missing value with its training mean, then standardize, so it becomes zero. Append one binary observed-value indicator per retained feature, in the same saved order; observed is one and missing is zero. Check saved statistics and final transformed inputs for finiteness. Apply this unchanged transformation to validation and deployment. If no columns remain, this sensor construction has no usable feature schema and returns an input error rather than inventing a feature model. For training mean two and scale one, observed three maps to value one/indicator one, while missing maps to zero/zero. A constant observed feature maps to zero/one; an entirely missing training column contributes neither value nor indicator. This is a declared transfer policy, not recovered historical PPI preprocessing.

### 4.2 One head, then several heads

Use column vectors within formulas. At one layer and head, choose $W\in\mathbb{R}^{D\times F}$ and $a_q,a_k\in\mathbb{R}^{D}$, shared over nodes and edges. The symbols $q$ and $k$ distinguish receiving and sending score terms; they do not import Transformer query/key/value projections or a dimension-based score divisor.

$$
z_i=Wh_i,\qquad u_{ij}=a_q^\top z_i+a_k^\top z_j,
\qquad e_{ij}=\ell(u_{ij}),\qquad
\ell(u)=\begin{cases}u&u\geq0,\\0.2u&u<0.\end{cases}
$$

For each receiver compute its maximum $m_i=\max_{j\in\mathcal N_i} e_{ij}$, then

$$
\alpha_{ij}=\frac{\exp(e_{ij}-m_i)}{\sum_{r\in\mathcal N_i}\exp(e_{ir}-m_i)},
\qquad o_i=\sum_{j\in\mathcal N_i}\alpha_{ij}z_j+b.
$$

The output bias $b\in\mathbb R^D$ is included in this tutorial, matching the released head's output bias; it is omitted from the paper's compact equation. There are no extra score biases in the tutorial. All sums and maxima range over valid edges only. A finite self-score guarantees a nonempty denominator, but cannot rescue a nonfinite projected feature. Reject nonfinite inputs or derived scores before normalization. In a dense implementation, mask invalid scores before the maximum and softmax; a padded all-masked query must be excluded entirely, not converted to a uniform row by a finite sentinel.

A hidden layer has $K$ heads with independent parameters and returns $h_i'=\operatorname{concat}_{k=1}^K\operatorname{ELU}(o_i^{(k)})$, of width $KD$. The exponential linear unit (ELU) here is $x$ for nonnegative $x$ and $\exp(x)-1$ otherwise. Every head and every layer reads the same immutable previous-layer state, not partly updated neighbors. The final layer has $K_o$ heads of width $C$, where $C$ is the class count, and returns logits $s_i=K_o^{-1}\sum_k o_i^{(k)}$. Apply softmax across classes for exclusive labels or a separate sigmoid per label for multilabel predictions. Averaging probabilities instead is a different model. [P1, Equations 3–6; C1, `models/gat.py`]

### 4.3 Dropout, initialization, and the released variant

The taught training head first applies inverted element dropout to its input features, computes projections and scores, and applies independent inverted dropout to normalized attention coefficients. With drop probability $p<1$, retained values are multiplied by $1/(1-p)$. Coefficients are **not renormalized** after dropout. Their row sum need not equal one, and a row can lose every message during training. During evaluation all dropout is disabled. A mask is fixed for one forward/backward calculation and must be replayed if activations are recomputed; it is not redrawn inside backward.

The released head additionally drops projected values after computing attention from them, so coefficients and transmitted features follow different paths. It also uses scalar score-projection biases and an output bias. Its residual path uses the already input-dropped sequence, with a learned projection when widths differ. The pseudocode exposes switches for extra value dropout and score biases; §4.5 specifies the residual construction. The default tutorial has no extra value dropout or score biases and uses a clean input for any added residual. These distinctions can affect optimization and must be included in a reproduction configuration. [C1, `utils/layers.py`]

Initialize each $W$ independently with Glorot uniform, bounded by $\sqrt{6/(F+D)}$. Initialize the combined score vector $[a_q;a_k]$ as a scalar-output linear map with bound $\sqrt{6/(2D+1)}$, and output biases to zero. This explicitly chosen fan convention makes the construction reproducible; the paper specifies Glorot initialization but not every library tensor's inferred fan. Do not initialize every head identically and assume deterministic training will separate them. Fresh heads, layers, and optimizer moments are independent; there are no running normalization statistics in this model.

~~~text
head(H, edge_rows, parameters, training, input_drop, attention_drop,
     extra_value_drop = 0, score_biases = false):
    U = inverted_dropout(H, input_drop) if training else H
    Z = U @ transpose(W)
    q = Z @ a_query; k = Z @ a_sender
    if score_biases: q += query_bias; k += sender_bias
    for each valid edge (receiver, sender):
        score[edge] = leaky(q[receiver] + k[sender], negative_slope=0.2)
    require finite Z and scores
    for each receiver's nonempty edge segment:
        shifted = scores_in_segment - maximum(scores_in_segment)
        alpha_in_segment = exp(shifted) / sum(exp(shifted))
    coefficient = inverted_dropout(alpha, attention_drop) if training else alpha
    value = inverted_dropout(Z, extra_value_drop) if training else Z
    output = zero_matrix(number_of_nodes, head_width)
    for each edge (receiver, sender):
        output[receiver] += coefficient[edge] * value[sender]
    return output + output_bias

network(X, graph, training):
    H = X
    for each hidden layer:
        old_H = H
        outputs = [head(old_H, graph.edges, parameters[k], training, ...)
                   for every head k]
        H = concatenate([ELU(output) for output in outputs], feature_axis)
    logits = mean([head(H, graph.edges, final_parameters[k], training, ...)
                   for every output head k], head_axis)
    return logits
~~~

Backpropagation reaches $W$ both through transmitted values and through score-dependent weights. It reaches both score vectors through the grouped softmax; do not detach weights or reuse coefficients computed under old parameters. Topology and random dropout masks are not differentiable parameters here. For undropped aggregation, writing the received message as $v_i=\sum_j\alpha_{ij}z_j$ gives $\partial v_i/\partial e_{ij}=\alpha_{ij}(z_j-v_i)$. Thus identical messages produce no score-learning signal through this path, even though value weights can still learn. With coefficient dropout, differentiate the actual dropped weighted sum; the undropped identity is not a substitute for its gradient.

### 4.4 Objectives, updates, and final model

Let $M$ be the set of valid training-labeled nodes. For exclusive labels, use the mean negative log probability of the true class. For multilabel data with complete binary labels $y_{ic}$, use

$$
L_{\mathrm{multi}}=\frac{1}{|M|C}\sum_{i\in M}\sum_{c=1}^C
\left[\operatorname{softplus}(s_{ic})-y_{ic}s_{ic}\right].
$$

Evaluate softplus and log-softmax with stable library primitives. If labels are individually missing, replace the denominator by the number of observed node-label entries and sum only those entries; this changes the supervision contract and must be logged. A batch with no observed labels produces no optimizer or schedule step. Do not encode missing labels as negative observations.

The tutorial uses coupled $L_2$ regularization $L=L_{\mathrm{task}}+(\lambda/2)\sum_{\theta\in R}\|\theta\|_2^2$, with an explicit set $R$ containing projection matrices and score vectors, excluding biases. This differs from the decoupled-weight-decay variant of adaptive moment estimation (AdamW). The release filters variables by exact names such as `bias`; scoped names can fail that exclusion, so the actual selected tensor list, not the comment “weight decay,” determines its penalty. [C1, `models/base_gattn.py`]

For PPI-style training, shuffle training graphs and pack two graphs as a disjoint union per batch. The taught loss averages over labeled nodes and labels in that batch, so larger graphs have greater within-batch weight. Averaging graph losses would give a different objective. Across validation batches, accumulate the loss numerator and denominator, and accumulate true positives, false positives, and false negatives globally; do not average batch F1 values. Define micro-F1 as $2TP/(2TP+FP+FN)$, with zero when the denominator is zero. Predict a positive label when its sigmoid probability is at least $0.5$; otherwise predict negative. This inclusive tie rule is a tutorial choice, not a claim about the release's rounding primitive. If matching a historical evaluator, verify its graph aggregation convention; the retained GraphSAGE paper averages graph-level test scores, which need not equal this pooled rule.

Use adaptive moment estimation (Adam) with moments $m,v$, update count $t$, and declared parameters $\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-8}$ as tutorial settings. For task-plus-penalty gradient $g$, compute proposed moments, bias corrections, and parameters:

$$
m'=\beta_1m+(1-\beta_1)g,\quad v'=\beta_2v+(1-\beta_2)g^2,\quad
\theta'=\theta-\eta_t\frac{m'/(1-\beta_1^{t+1})}{\sqrt{v'/(1-\beta_2^{t+1})}+\epsilon}.
$$

Check the loss, gradients, proposed moments, nonnegative second moments, and proposed parameters for finiteness before committing any optimizer state. On failure, stop with the last valid checkpoint and failure reason; do not advertise a failed update as a valid model. A run that has never produced a valid validation result returns “no selected model.” Automatic retry or learning-rate reduction is not part of this specification.

~~~text
initialize parameters, moments=0, committed_updates=0, best=None, stale=0
persist graph/feature/label schemas, data split, random generator states, configuration
for epoch in declared finite epoch budget:
    for training batch in declared order:
        reject graph/schema errors collectively
        local_count = number of observed class rows or observed binary entries
        count = allreduce_sum(local_count over this effective batch)
        if count==0: continue on every worker
        logits = network(batch.features, batch.graph, training=true)
        numerator = 0; count = 0
        if task == exclusive:
            for i in real training rows with observed class:
                numerator += logsumexp(logits[i,:]) - logits[i,label[i]]
                count += 1
        else:
            for i,c in observed binary entries of real training rows:
                numerator += softplus(logits[i,c]) - label[i,c]*logits[i,c]
                count += 1
        global_n = allreduce_sum(count); require global_n>0
        task_grad = allreduce_sum(gradient(numerator)) / global_n  # empty ranks send zeros
        task_loss = allreduce_sum(numerator) / global_n
        R = unique trainable projection matrices (including residual projections) and score vectors
        loss = task_loss + (lambda/2)*sum(sum_elements(w*w) for w in R)
        gradients[w] = task_grad[w] + (lambda*w if w in R else 0) for each parameter
        compute Adam proposal using the next committed update number
        if loss, gradients, moments, or parameters invalid: stop with failure record
        commit parameters, moments, update number, schedule position together
    evaluate validation graph(s) with dropout disabled and no optimizer updates
    aggregate validation loss by its actual denominator; compute task metric
    if validation has no observations or has nonfinite outputs/loss: stop with reason
    if valid loss is strictly below best loss (or best is None):
        prepare selection = {loss, metrics, new_checkpoint_id}; prepare stale = 0
        prepare resume position = start of next epoch, before its shuffle
        snapshot = full current training/deployment state plus these prepared values
        atomically persist snapshot; on write failure stop and retain old checkpoint
        only after successful persistence: commit selection, stale, and best identifier
    else: stale += 1
    if stale reaches declared patience: stop
if best is None: return no_selected_model and reason
restore best parameters and preprocessing for final evaluation/inference
return selected model, validation record, data/configuration fingerprints, stop reason
~~~

This deterministic selection rule uses minimum validation task loss; exact ties keep the earlier checkpoint. It is a declared choice. The released Cora script resets patience when either validation accuracy reaches its historical maximum or loss reaches its historical minimum, including ties; it saves only when both conditions hold on that epoch. Maxima/minima are updated separately. That can leave the saved checkpoint older than either individual best metric. Its ceiling is 100,000 epochs and patience 100. The script controls dropout through explicit probabilities; merely toggling its `is_train` placeholder does not disable dropout. [C1, `execute_cora.py`]

For exact resumption, save optimizer moments, update count, schedule state, epoch/batch position, random generator states, best-selection record, and early-stop counter as well as weights. Store the checkpoint's own identifier rather than a recursively nested best-model object. Selection state is prepared before serialization and committed only with a successful atomic save. With patience three, an improvement after two stale epochs saves stale count zero; both restored and uninterrupted runs then have count one after the next non-improvement. Resuming a selected checkpoint resumes its own state, not moments from a later discarded epoch. Inference needs weights, graph/feature schemas, preprocessing, class order, and the chosen output rule; it does not need Adam moments. Changing the graph requires recomputing every affected layer's states and coefficients. Return node identifiers alongside probabilities and class decisions; exclusive-class argmax ties choose the first class in the saved class order. Multilabel thresholds are fixed here; any alternative must be selected on validation data and frozen before test evaluation.

With one observed entry in the first packed graph and three in the second, their logit derivatives each carry a factor of $1/4$. An unknown entry never reads a label. At zero logits the observed binary terms give $\log 2$ before the parameter penalty. The release uses node masks and name-based variable filtering. The explicit entry mask and parameter set above define the portable extension. [C1 at 5af87e7, `BaseGAttN.training`, `masked_softmax_cross_entropy` and `masked_sigmoid_cross_entropy`](https://github.com/PetarV-/GAT/blob/5af87e7fce2b90ae1cbd621cd58059036a3c7436/models/base_gattn.py)

```text
predict(selected,node_ids,features,graph):
    require selected exists
    logits = network(features,graph,training=false,weights=selected)
    for i,id in enumerate(node_ids):
        p = softmax(logits[i]) if exclusive else sigmoid(logits[i])
        output[id] = (p, class_order[first_argmax(p)] if exclusive else
                         [class_order[c] for c in range(len(p)) if p[c]>=0.5])
    return output
```

A worker with zero labels contributes zero task gradients and joins every collective. If the other worker has two labels each has weight one half. Each replica adds the same first-order penalty gradient after the collective.

### 4.5 Historical configuration and error-revealing traces

| Published setting | Consequence, not a universal default |
| --- | --- |
| Cora/Citeseer: two layers, eight hidden heads of width eight, one output head | Hidden width 64; final width equals class count. ELU is hidden only. |
| Pubmed: eight output heads | Average eight class-logit vectors; do not concatenate into eight times as many classes. |
| Input and normalized-coefficient dropout $0.6$; $L_2$ coefficient $0.0005$, or $0.001$ for Pubmed | Strong regularization in very small-label transductive tasks. Released extra value dropout is an additional distinction. |
| Adam learning rate $0.005$, or $0.01$ for Pubmed | Published task-specific settings, not a monotone rule relating graph size to learning rate. |
| PPI: three layers, first two with four heads of width 256, six output heads of width 121 | Hidden widths 1,024; output remains 121. Intermediate skip connections, no dropout or $L_2$, two graphs per batch. |

For a declared PPI-style residual implementation matching the released hidden-head structure, the residual flags for first hidden, second hidden, and output layers are respectively false, true, and false. The second hidden layer has four separate projections from its 1,024-wide input to 256 outputs. Add each projected input to its head's pre-ELU output, then concatenate. Initialize these projections independently with Glorot and zero bias. This is fully implementable, but not a claim to have recovered an exact private PPI training run. Do not silently substitute a single 1,024-wide identity addition after activation. [P1, §3.3; C1, `models/gat.py`, `utils/layers.py`]

**Direction and dropout trace.** Suppose receiver 0 has permitted senders 0 and 1, projected scalar values 2 and 4, and zero scores. Its coefficients are $(0.5,0.5)$ and its undropped message is 3. A node 2 outside this neighborhood contributes nothing, however large its feature. With coefficient dropout $p=0.5$, retaining only sender 1 gives coefficients $(0,1)$ and message 4; retaining neither gives zero before bias. Renormalizing retained coefficients or adding a fallback message changes the training rule. An isolated node has coefficient one on its self-edge at evaluation, not a division by zero. All of these are analytical traces, not executed tests.

**Shape and output trace.** A batch with five real nodes and four input features, two hidden heads of width three, and two output heads for four classes has shapes $5\times4\to5\times6\to5\times4$. Both final heads produce four logits, their average produces four logits, and softmax produces four probabilities per node. The graph membership mask prevents an edge from a node in the first graph to a node in the second, even though both are adjacent in the packed tensor.

## 5. Use, cost, and adaptation

### 5.1 Where the mapping works

| Scenario | Objects, operations, supervision, and output |
| --- | --- |
| Citation subjects, as studied | Documents are nodes; known citation links provide permitted interaction; word features enter GAT; training labels supervise selected nodes; output is a class distribution for each document. |
| Unseen tissue graphs, as studied | Proteins and their permitted interactions are nodes and edges; compatible biological feature meanings are required across tissues; binary function labels supervise training graphs; sigmoid outputs predict multiple functions. |
| Proposed sensor classification | Sensors are nodes; physical or predeclared communication links are edges; train-only standardized measurements plus missing indicators are features; observed node labels train a classifier. A new site can use the architecture if units, sampling time, relation meaning, and label vocabulary agree. |
| Invalid transfer | Replacing training node identifiers with unseen identifiers, but supplying no shared attributes or meaningful relations, does not preserve a transferable feature space. Likewise, a future edge unavailable at decision time cannot be used merely because it exists in an offline graph. |

The sensor construction reuses architecture, not necessarily pretrained weights. To reuse weights, preserve feature order, units, normalization, widths, relation direction, and label meanings; otherwise reinitialize affected input/output maps and train on the new task. For graph-level prediction, add a separately trained permutation-invariant readout and graph labels; node classification probabilities are not automatically graph predictions. A complete simple extension removes the old node-output layer and its optimizer state, sums final hidden node vectors per graph, and applies a Glorot-initialized linear graph classifier with zero bias and graph-mean cross-entropy. Its input width is the final hidden width and its output width is the new graph-class count. Preserve the hidden encoder. If training only the new head first, freeze encoder parameters, disable its dropout, and do not advance its optimizer state. The new head receives gradients from the fixed graph vectors and has fresh moments. Optional joint training reenables the configured encoder dropout and starts fresh moments for unfrozen encoder parameters with validation-selected rates. At inference disable dropout, softmax graph logits, and return graph identifiers with probabilities and saved-order argmax decisions. Summation exposes graph size; compare a mean plus explicit size feature if size is a nuisance. This is a proposal, not an original GAT experiment.

### 5.2 Count the entire computation

For one layer with $K$ heads of width $D$, $N$ nodes, $E$ directed records including self-loops, and input width $F$, projection work is $O(KNFD)$. Factoring the scalar scorer into per-node terms makes score construction $O(KND+KE)$; message aggregation is $O(KED)$. A sparse implementation stores edge indices, projected values, and edge coefficients rather than a dense node-pair matrix. A naive edge-message tensor adds $O(KED)$ storage; fused grouped reductions can avoid materializing it, but backward still needs saved or recomputed intermediates. Parameters scale as $O(KFD+KD)$, with additional residual projections if used.

Training includes backward through values and normalization, Adam's two parameter-sized moments, gradients, dropout masks or reproducible random state, and activations for every layer. Validation adds full deterministic forwards. An epoch's cost depends on all training graph batches, not one target node. Inference still needs the required receptive field at every layer; graph packing saves padding but does not remove edges. The released dense Cora path materializes node-pair scores and masks, imposing $O(KN^2)$ score storage. Its experimental sparse helper's batch-size-one restriction is an implementation limitation, not a mathematical prohibition on disjoint-union sparse batching. [P1, §2.2; C1]

### 5.3 Modify structure with an explicit transition

**Number and width of heads.** Changing head count at fixed per-head width changes total hidden width and all following projections. Changing it at fixed total width changes the dimension and score capacity of each head. Compare both under a declared compute and parameter budget. Reducing width requires selecting/retraining new projections and cannot generally preserve the old function; discarded value directions and score terms both matter. Reinitialize incompatible tensors, reset their optimizer state, and test whether lower training loss is recoverable before attributing a validation drop to reduced capacity. Existing compatible layers may be copied, but their input distributions have changed.

A special, exact evaluation-time widening is possible by duplicating **every** hidden head equally. Duplicate its parameters and output features, then divide each following projection's corresponding input columns equally among the duplicates. This applies to every downstream map consuming that tensor, including residual maps. At conversion, with dropout disabled, the following projections and complete output remain unchanged. Copying one selected head alone changes relative weighting in an averaged output. Duplicating all final heads equally preserves the average without changing class width. These are algebraic conversion claims, not training equivalence: independent dropout breaks equality, coupled penalties change, and Adam is not invariant to all such parameter rescalings. Start a new optimizer phase for converted tensors. Identical deterministic copies can remain symmetric; independent head dropout, or small explicitly measured perturbations, can separate them at the cost of training-path or exact initial-function equivalence.

**Depth and insertion position.** Removing a layer removes one stage of neighborhood interaction and a nonlinear representation, even if dimensions still fit. Measure which node pairs cease to communicate within the available depth. A fresh deeper model can use Glorot layers, but monitor activation scale, attention concentration, per-layer gradient norms, and oversmoothing of node representations. Reassess peak rate, residuals, and update budget together; copying the old decay endpoint can deny added layers a useful learning phase.

For an existing width-$F$ hidden state, an implementable initially preserving insertion is $h'=h+\gamma B(h,G)$, with a width-$F$ GAT branch $B$, independent nonzero Glorot weights, zero biases, scalar $\gamma=0$, and **no activation or normalization after the addition**. Initially the old function is retained. The task gradient for $\gamma$ is the inner product of the upstream gradient with $B$; branch task gradients are zero until $\gamma$ moves. If that inner product stays zero, the branch may remain inactive: inspect it rather than assuming a zero gate guarantees learning. Exclude the inactive branch from decay while gated off or record that regularization can still move it. Keep old tensors and their moments if continuing the same phase; new gate/branch tensors use fresh moments and their own age for bias correction. On unfreezing a previously frozen tensor, start fresh moments and an explicit local schedule. A projected shortcut or post-addition ELU is not an identity insertion for arbitrary inputs.

~~~text
inserted_block(H):
    branch = concatenate hidden GAT head outputs to the original width
    return H + gate * branch
# gate starts at zero; branch weights are nonzero independent draws
# log gate gradient and branch task-gradient norm before/after gate movement
~~~

**Graph support and sampling.** Adding edges changes each affected softmax denominator immediately, even with copied weights. A new edge with score zero is not an inactive edge. Removing edges can delete a necessary communication route. For large graphs, selecting a subset and renormalizing is an implementable sampled-attention variant, but it is generally a biased ratio estimator of full attention; increasing batch size does not by itself restore full neighborhoods. A bounded tutorial choice samples non-self neighbors uniformly without replacement up to a declared fanout per receiver per layer and always retains self. Set the final needed-node set to the batch's prediction roots. Moving backward through layers, draw one sender list for each needed receiver/layer pair and union those lists to form the preceding needed set. Reuse the same draw and computed state whenever that node/layer pair is reached by another root; all heads share its sampled topology. Then compute forward from features of the outermost needed set. Clear sampled plans after the batch, retain generator state, and draw afresh next batch. This is node/layer sharing, not separate path-specific encoders.

Recompute scores on each sampled support. Prefer full-neighborhood validation and deployment when feasible. Otherwise declare a fixed number of predefined sampling seeds and apply the same policy at validation and deployment: average per-node probabilities across those draws for output, while selecting checkpoints using the mean of the correctly normalized task losses from individual draws. Report the individual-draw metric variation as well as the ensemble metric. Keep label vocabulary and node alignment fixed across draws; the count adapter below reads degrees from the permitted full graph, not from a sampled list. Choose fanout on validation under a fixed edge-processing budget and compare against full neighborhoods on feasible graphs. This is a specified sampled variant, not the original GAT recipe or an exact preservation of old predictions.

**Training settings after any change.** Write parameter-group rates as $\eta_g(t)=r_g\eta_{\mathrm{peak}}s_g(t)$, with $t$ counting successful updates for that group. First compare the unchanged recipe, then vary the mechanism-sensitive choices under equal validation budgets. For changed input/value scales or deeper branches, inspect early loss and gradients and search a finite logarithmic set of peak rates around the old stable value; do not infer a direction from size alone. If transient spikes appear at initialization or unfreezing, compare a short warmup against no warmup while keeping the subsequent budget explicit. New heads may need different rates from a copied encoder; choose group ratios from validation, not a fixed universal multiplier. Refit decay duration to the new update budget rather than truncating an unrelated schedule. Count warmup within that budget and save its position. Attention dropout, feature dropout, and coupled regularization should be reconsidered after head, support, or width changes because they affect different paths. Use activation, score-spread, entropy, gradient, and training/validation-loss diagnostics together; no one diagnostic proves generalization or identifies a unique failure cause.

## 6. Specific limits and implementable improvements

### 6.1 A query cannot reorder common neighbors within an original head

For fixed hidden states, the original score is a strictly increasing function of $q_i+k_j$. Therefore two receivers sharing senders inherit the same ordering of sender scores within one head. Different receivers can have different coefficient magnitudes, neighborhoods, and later-layer representations; the claim is not that every coefficient is globally constant. If all a receiver's preactivations lie on one linear side of LeakyReLU, its additive query term cancels in softmax entirely. Multiple heads offer several fixed rankings, not a query-dependent ranking inside each head. This follows directly from the equations above and is the limitation formalized in GATv2. [R2, §3]

A concrete replacement computes a vector interaction before scalar projection:

$$
e_{ij}=a^\top\ell(W_qh_i+W_kh_j+b_s).
$$

The nonlinearity is elementwise. This is the GATv2 scoring form in block notation. Its main experimental setup states that the two blocks are tied, but Appendix D.3 searches both sharing choices for Pubmed without identifying the winning choice. Do not treat every comparison as verified tied-block evidence. [R2, §§3.3–4, Appendix D.3] The tutorial below instead declares separate scoring blocks and a retained value map, with their full capacity counted. This is an engineering variant, not an exact reproduction of those experiments.

For a head with input width $F$ and value width $D$, choose and record a positive scorer width $S$ under the parameter/edge-memory budget. New matrices $W_q,W_k\in\mathbb R^{S\times F}$ and vector $a\in\mathbb R^S$ are independent per head and layer; initialize them with their declared Glorot fan convention and set $b_s\in\mathbb R^S$ to zero. The original matrix is retained as the same tensor $W_v=W\in\mathbb R^{D\times F}$, not cloned. Its current moments and age remain attached to it. New tensors receive fresh moments/ages. A direct scorer replacement changes old attention.

For a gradual conversion, retain the old score and use $e=(1-\rho)e_{\mathrm{old}}+\rho e_{\mathrm{new}}$ before the same grouped softmax. Start a fixed transition schedule at $\rho=0$, then increase it over a declared number of successful updates. The old scorer still computes its query/key terms from the retained $W_vh$. At zero, the old forward is exact under the same dropout masks, and $W_v$ receives both original value and score gradients. New scoring tensors have zero task gradient; exclude them from decay and optimizer advancement until $\rho>0$. At intermediate fractions, $W_v$ receives value and active old-score gradients in one accumulated gradient and one optimizer update. The new scoring matrices receive their own gradients. Count a shared tensor only once in regularization and optimizer state; matrices and score vectors use the tutorial penalty, biases do not. At $\rho=1$, remove only the old score-specific vectors $a_q,a_k$, any optional old scalar score biases, and their moments. Keep $W_v$, its moments, output bias, and downstream maps: the value path still uses them. New scoring tensors remain active. No old-function equality is promised during or after the transition. Compare direct replacement, transition, and restarted baseline at equal total budget; vector interactions add edge-sized work/memory. Reject the extension when its decision benefit does not justify cost or matched retuning removes the apparent gain.

~~~text
# H here is this head's input after its one input-dropout draw;
# reuse it for old scores, new scores, and values during the transition.
for each edge (receiver, sender):
    old_score = leaky(dot(old_query_vector, W_value @ H[receiver])
                     + dot(old_sender_vector, W_value @ H[sender]), 0.2)
    interaction = W_query @ H[receiver] + W_sender @ H[sender] + score_bias
    new_score = dot(score_vector, leaky(interaction, 0.2))
    score = (1 - transition_fraction) * old_score + transition_fraction * new_score
# keep the same valid-edge softmax and value aggregation
# no detach on either active score path
# retain optional old score biases in old_score if converting that released variant
~~~

### 6.2 Normalization can erase how many neighbors exist

If every input feature equals the same vector and all nodes use the same parameters, every sender transmits the same value. A normalized weighted sum returns that value regardless of neighborhood size. Repeating this operation cannot recover degree from those identical states. This is an information restriction, not a lack of experiments. Cardinality Preserved Attention adds an unnormalized sum or scales attention by a function of neighborhood size; its guarantees have conditions on feature maps and aggregation and do not make every learned finite network injective. [R3, §§3–4]

An explicit lightweight proposal adds a degree channel at the final logits: $s_i'=s_i+u\log(1+d_i)$, where $d_i$ counts distinct permitted non-self neighbors and $u\in\mathbb R^C$ starts at zero. It initially preserves predictions; its first task gradient is the class-logit residual weighted by the count feature and can be nonzero immediately. It needs no new hidden feature extractor, avoids dead zero-product initialization, and costs $O(NC)$ after degrees are counted. Keep encoder state, create fresh moments for $u$, and compare encoder frozen, jointly trained, and the original model under equal tuning. Training-only normalization of the count feature is optional but must be persisted. This adapter exposes count without claiming the full expressiveness of the published attention-plus-sum constructions. It can exploit a spurious degree-label correlation; reject it when validation by graph or degree range fails to support transfer. Query-sensitive scoring alone cannot solve the identical-value counterexample.

### 6.3 Important relations may have information absent from node features

The core paper uses adjacency as a mask, not general typed edge messages. For sensor links whose direction, distance, or capacity matters, a declared extension uses edge features $r_{ij}\in\mathbb R^{F_r}$ available at prediction time. Choose a positive relation-encoder width $R$ under the edge-memory budget; each head and layer has its own $A\in\mathbb R^{R\times F_r}$, $b_r\in\mathbb R^R$, and $c\in\mathbb R^R$, shared over that head's edges. Compute $f_{ij}=\operatorname{ELU}(A r_{ij}+b_r)$ and add $c^\top f_{ij}$ to the original scalar score before LeakyReLU. Initialize $A$ with Glorot, $b_r=0$, and $c=0$. Original attention is initially preserved; $c$ can learn on the first task gradient while $A$ receives a task gradient only after $c$ moves. Treat self-edges with an explicit self-relation feature, normalize continuous edge fields using training data, and preserve edge direction. This is a bounded proposal for relation-dependent weights, not a complete chemical interaction model or a novelty claim; edge-conditioned messages are already treated in the [Message Passing Neural Network (MPNN) report](mpnn-2017-neural-message-passing.md).

The same relation features might need to change message content rather than only its scalar weight. If the intended task requires that, add a separate value correction $V_r f_{ij}$ inside each transmitted message, with $V_r\in\mathbb R^{D\times R}$ zero initially and the same nonzero $A$ retained. In the combined variant, score and value corrections share this head's relation encoder, accumulate both gradients into it, and update it only once; heads/layers do not share that encoder. The correction learns first through $V_r$, then through $A$; do not initialize both maps to zero. This requires per-edge vector storage or recomputation and costs proportional to edges times relation width and message width. Tune new parameters separately from copied node maps, inspect whether either zero-initialized output map receives useful gradient, and compare score-only, value-only, and combined variants under the same available relations. A benefit caused by extra input information must not be attributed only to a better aggregation rule.

## 7. Remaining gaps, sources, and review status

The core method is fully specified here. Exact historical PPI training artifacts and every winning checkpoint were not reconstructed; the author repository inspected is a minimal Cora implementation, and its present README also links other implementations. The supplied paper's full-neighborhood sparse complexity and the released dense execution path describe different resource use. Historical graph-level metric aggregation, tensor initializer conventions, and scoped regularization exclusions must be resolved against a chosen reproduction target rather than silently inferred.

The main evidence is P1 (supplied manuscript, all 12 pages), C1 (author repository commit `5af87e7fce2b90ae1cbd621cd58059036a3c7436`, read-only inspection), R1 (Bahdanau attention, revision 7, alignment equations), R2 (GATv2, revision 3, scorer analysis and matched-comparison conditions), and R3 (IJCAI 2020 cardinality analysis and constructions). [C1 repository](https://github.com/PetarV-/GAT/tree/5af87e7fce2b90ae1cbd621cd58059036a3c7436) Precise locators, file fingerprints, reusable findings, and review evidence are retained in the linked support directory. Reused graph-convolution, GraphSAGE, and MPNN findings retain their recorded limits; this report does not alter them.

Document acceptance does not establish successful implementation, converged training, reproduced scores, or measured benefit from any proposal.
