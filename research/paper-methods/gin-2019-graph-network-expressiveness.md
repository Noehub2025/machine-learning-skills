# Graph Isomorphism Networks: Preserve Counts, Separate Capacity from Learned Behavior

## Conclusion and scope

A Graph Isomorphism Network (GIN) sums neighbor representations, adds a separately weighted center representation, transforms the result with a multilayer perceptron, and combines graph summaries from several depths. Its useful design principle is to preserve multiplicity and distinguish the center from its neighbors before information is irreversibly discarded. It is not a general graph-isomorphism solver, and the theorem does not certify that an arbitrary trained, finite-width implementation is injective or generalizes well.

This report reads Xu, Hu, Leskovec, and Jegelka's *How Powerful are Graph Neural Networks?*, published at the 2019 International Conference on Learning Representations (ICLR). The supplied 17-page manuscript is arXiv:1810.00826v3, dated 22 February 2019, including Appendices A–I. [P1](https://arxiv.org/abs/1810.00826v3) It reconstructs the theoretical argument, GIN-0 and learned-center GIN, complete graph classification, important structural changes, continuous-feature node classification, and bounded relation/count extensions. It does not teach every comparator or a complete hierarchy of graph-isomorphism tests.

The taught implementation makes its numerical and training choices explicit where the paper leaves them to software defaults. No method code, model training or benchmark was executed; proposed adaptations have no measured benefit here.

## 1. What changed and what was already available

Message-passing graph neural networks already updated nodes by aggregating neighbor information. GIN makes the information retained by that aggregation a central design criterion. A **multiset** is a collection that retains repetitions: two neighbors with the same feature count twice. An **injective** map sends distinct permitted inputs to distinct outputs. Permutation invariance alone is weaker: both a constant function and a useful sum ignore ordering, but only one may retain distinctions needed by a task.

The one-dimensional Weisfeiler–Lehman refinement procedure (1-WL) predates GIN. It repeatedly assigns a new color to the pair consisting of a node's old color and the multiset of neighboring colors, using the same color dictionary across compared graphs. Different graph-level color histograms can certify non-isomorphism; equal histograms do not certify isomorphism. The earlier Weisfeiler–Lehman subtree kernel concatenates color-count histograms across rounds and compares them by inner product. GIN replaces discrete refinement/count features with trainable representations and task-supervised transformations. [R1, Algorithm 1, §3.2](https://www.jmlr.org/papers/volume12/shervashidze11a/shervashidze11a.pdf)

Deep Sets had already described encode-sum-decode functions for unordered inputs. GIN specializes that construction to repeated neighborhood updates, introduces a distinguished-center coefficient, relates its capacity to 1-WL, and pools multiple depths in a manner related to earlier Jumping Knowledge networks. Sum aggregation and multilayer perceptrons are inherited components; the contribution is their principled combination and analysis, not invention of summation. [R2, §2.2, Appendix C.1](https://arxiv.org/pdf/1703.06114v3); [P1, §§4, 6]

| Covered component | Decision it supports |
| --- | --- |
| Multiset and 1-WL analysis | Decide whether the required distinction survives the inputs and aggregation. |
| Center-weighted sum and multilayer update | Implement the innovation without counting the center twice or updating nodes asynchronously. |
| Depth-specific graph readout | Preserve which scale produced a feature and define the actual classifier. |
| Training, normalization and evaluation | Separate graph weighting, node-statistic participants, model selection and held-out assessment. |
| Structural changes and transfers | Define initialization, first gradients, retained state and coupled training decisions. |
| Concrete limits and extensions | Address center-role loss, missing edge information or cycle information with explicit operations and costs. |

## 2. Read the theoretical guarantee with its conditions

For the ordinary aggregation framework with matching initial features and shared, permutation-respecting updates, GIN's Lemma 2 bounds graph discrimination by 1-WL. Theorem 3 supplies sufficient conditions to reach that bound: injective neighbor aggregation, an injective combination with the center, an injective graph readout, and enough iterations. The analysis assumes a countable feature universe; the sum construction uses a bound on multiset size. These statements concern possible representations under their hypotheses, not successful optimization of every model using the named layer. [P1, §§3–4, Appendices A–E]

The existence result is that a suitable encoding $f$ can make $\sum_{x\in X}f(x)$ unique for each permitted bounded multiset. Raw summation is not automatically injective: scalar multisets $\{1,3\}$ and $\{2,2\}$ both sum to four. One-hot categorical inputs preserve type counts in their sum; arbitrary numeric feature vectors need a considered encoding. Later layers rely on what their learned transformations retain, not a guarantee supplied by the word “sum.”

For the center $c$ and neighbor multiset $X$, the paper studies

$$
q(c,X)=(1+\epsilon)f(c)+\sum_{x\in X}f(x).
$$

Its proof constructs rational base-power encodings and uses an irrational $\epsilon$ to separate the center contribution. This is an existence argument in exact arithmetic. It is not an instruction to initialize a floating-point parameter with an approximation to an irrational and announce a proof of injectivity. GIN-0 fixes $\epsilon=0$; it loses the distinguished-center role in some cases. A center of type $a$ with one neighbor of type $b$ and the swapped roles produce the same $f(a)+f(b)$. Learning $\epsilon$ can separate those pairs, but need not learn to do so. The paper explicitly calls GIN-0 slightly less powerful while reporting strong empirical results for it.

Mean aggregation loses proportional multiplicity; maximum aggregation loses multiplicity entirely. These are structural losses before the later classifier. The paper's Corollary 8 describes identical distributions using an integer replication factor, which is too narrow: $\{a,a,b,b\}$ and $\{a,a,a,b,b,b\}$ have the same normalized counts, although their multiplicity ratio is $3/2$. Use equality of normalized histograms, not an integer-only replication test. Lemma 7's specific impossibility example concerns a bias-free single linear map followed by ReLU; do not extend that exact proof to every affine, finite-domain construction. [P1, §5, Appendices F–H]

Continuous measurements require additional care. Wagstaff and colleagues show that universal continuous sum decompositions of scalar sets of maximum size $M$ need latent dimension at least $M$. This limits an unrestricted universality claim; it does not prescribe an optimal hidden width or require every practical graph task to use its maximum degree as width. Task restrictions can permit smaller representations, and sufficient capacity still does not imply learnability. [R3, Theorems 4.1–4.4, §4.1](https://proceedings.mlr.press/v97/wagstaff19a/wagstaff19a.pdf)

## 3. Figures, measurements and competing explanations

| Actually viewed primary material | Engineering consequence |
| --- | --- |
| Figure 1, p. 3 | Repeated refinement unfolds a rooted computation tree. Nodes can reappear along several paths; this does not recover the full induced neighborhood or its cycles. |
| Figures 2–3, p. 6 | Counts, proportions and distinct-element presence differ. Matching tensor shapes cannot restore multiplicity after a mean or maximum discarded it. |
| Figure 4, p. 9 | The panels show training accuracy against epochs, with broken vertical-axis regions and no across-run uncertainty bands. GIN fits several datasets strongly; IMDB-BINARY remains imperfect. This combines representational and optimization behavior. |
| Table 1, p. 10 | Some bold values mean the comparison was not distinguished by a paired test at a 10% threshold. They do not establish equivalence or a unique winner. |
| Update/readout equations and Appendices D–H, pp. 5–6, 16–17 | Exact-arithmetic constructions motivate operations; numerical initialization and normalization still need a separate contract. |

The paper uses nine graph-classification datasets. Bioinformatics graphs have categorical node features. REDDIT graphs use a common constant feature; other social datasets use one-hot degrees. Its GIN-0 reports $92.4\pm2.5\%$ on REDDIT-BINARY, while its mean-based variants report $50.0\pm0.0\%$. This fits the predicted loss of structural information with constant inputs and mean aggregation. On NCI1, GIN-0 reports $82.7\pm1.7\%$, below the Weisfeiler–Lehman kernel's $86.0\pm1.8\%$. More trainable expressiveness is not a universal accuracy advantage. Maximum-pooling runs on REDDIT and COLLAB were omitted for memory reasons; absence is not a measured failure. [P1, §7, Table 1]

The experimental construction also differs from the strongest theoretical one. It uses graph **mean** readout on social datasets because that worked better, and sum readout on bioinformatics datasets. GIN-0 slightly outperforms learned-center GIN on several reported averages, despite its weaker formal center distinction. The simplified “GCN” and “GraphSAGE” ablations are not literal reproductions of all their original operations. In particular, the retained [GCN report](gcn-2017-graph-convolution.md) defines symmetric degree normalization; P1's mean comparator is not a replacement for it. Do not attribute every difference to the aggregation operator alone.

Table 1 calls the values test accuracy, but §7 and the author's README specify a model-selection protocol: average the ten validation curves, choose one epoch maximizing that average, and report the fold spread at that selected epoch. The README explicitly says there is no independent test set. The word “test” in the released loop does not change this data role. The reported spread is not ten independent fresh-training seeds or an untouched assessment after all tuning. [C1, README and `main.py`]

Errica and colleagues later separate outer assessment from inner model selection and show that feature-only baselines can be competitive on some graph-classification tasks. Their work changes both protocol and implementation, so its scores cannot isolate one correction to GIN. It does justify checking whether topology adds value beyond node features, and keeping final assessment outside selection. [R4, §§4–6](https://arxiv.org/pdf/1912.09893v3)

For adoption, compare the same graph/splits/features under a no-message baseline, sum versus mean aggregation, GIN-0 versus learned center, and sum versus mean graph readout, with stated capacity and equal tuning budgets. A no-message baseline can encode each node independently, sum its features and classify the sum. Better training fit can reflect usable capacity or easier optimization; lower assessment error can also reflect regularization, graph-size cues, features and selection effort. Failed retuning alone does not identify the cause.

## 4. Implement the complete graph classifier

### 4.1 Establish graph and feature identity before tensor operations

The base tutorial accepts nonempty, simple, undirected graphs with finite node features and one graph class label. Assign a stable local index to every node. Coalesce duplicate undirected pairs, reject out-of-range endpoints, and reject supplied self-loops for this base contract; the center is handled by the update. Store each ordinary edge in both directions, with receiver and source roles explicit. Keep isolated nodes even when the edge list is empty. Real repeated interactions, edge labels and direction must use a declared extension, not accidental duplicate storage.

Node categories are input descriptors, not prediction labels. Save a fixed category vocabulary and one-hot encoding. A domain-provided vocabulary may include categories absent from fitting data; otherwise fit the vocabulary on training data and define an unknown category, acknowledging that it merges unseen types. For degree features, choose a declared supported range and one-hot encode each degree in that range; reject unsupported degrees or explicitly change the schema. Do not silently expand input width by inspecting assessment graphs. A constant scalar one is the complete feature choice for an unattributed graph when no structural input augmentation is intended.

For batching, concatenate node matrices and offset every edge endpoint by its graph's node offset. Save a graph-membership vector for every node. No edge may cross graph boundaries. Avoid padding: only real nodes participate in sums and normalization. An empty graph is invalid for this tutorial; a graph with nodes but no edges is valid. Verify labels, masks and prediction rows use the same saved graph order. The released loader creates dictionaries across the whole dataset before folding and discards parsed continuous attributes from its final one-hot input; the tutorial does not inherit either choice silently. [C1, `util.py`]

### 4.2 Synchronous center-weighted sum

Let $H^{(0)}=X\in\mathbb R^{N\times F}$ for a batch containing $N$ real nodes. For update $k$, read the immutable previous-layer matrix and compute

$$
z_v^{(k)}=(1+\epsilon_k)h_v^{(k-1)}+
\sum_{u\in\mathcal N(v)}h_u^{(k-1)},
\qquad h_v^{(k)}=U_k(z_v^{(k)}).
$$

The neighborhood excludes the center. For an isolated node its neighbor sum is the zero vector. Do not insert an adjacency self-loop and also add the explicit center term. A fixed zero $\epsilon_k$ and exactly one implicit self-loop are algebraically equivalent, but choose one representation consistently. Each layer has its own weights and, when learned, one scalar $\epsilon_k$ shared across all nodes and graphs. It is not one scalar per node, edge or minibatch. GIN-0 treats it as a fixed constant outside the optimizer; learned-center GIN initializes it at zero.

The released two-layer multilayer perceptron (MLP), followed by its outer normalization/activation, has this exact order:

$$
u_v=z_vW_{k,1}+b_{k,1},\quad
v_v=\operatorname{ReLU}(\operatorname{BN}_{k,1}(u_v)),\quad
h_v^{(k)}=\operatorname{ReLU}\!\left(\operatorname{BN}_{k,2}(v_vW_{k,2}+b_{k,2})\right).
$$

Here $W_{k,1}$ maps the previous width to hidden width $D$, and $W_{k,2}$ maps $D$ to $D$. Rectified linear unit (ReLU) means $\max(0,x)$ elementwise. Biases and both normalization sites are real operations, not omitted decorations. Layers are independent; the paper's five layers **including input** mean four such message-passing updates. [P1, §7; C1, `models/mlp.py`, `models/graphcnn.py`]

Batch normalization (BN) computes per-channel moments over all real nodes in the current batch. Larger graphs therefore contribute more entries to those moments, even though the loss below weights graphs equally. Use affine scale/offset and save the numerical convention. The tutorial uses biased batch variance, epsilon $10^{-5}$, scale initialized to one, offset zero, running mean zero and running variance one. Update running moments by $r'=0.9r+0.1\widehat r$ using the same variance convention, only on committed training updates. This explicit convention may differ from a library's unbiased running-variance estimate. Require at least two real nodes for training normalization; evaluation can process one isolated node using saved moments.

Evaluation uses the saved running moments. Training-mode graph embeddings depend on other batch nodes through BN; the theoretical graph function is not a promise of batch-independent training representations. Repacking graphs changes that computation. Gradient accumulation across differently normalized microbatches is not equivalent to a single larger batch. For exact activation recomputation, replay masks and prevent a second update of running statistics.

### 4.3 Pool every depth and return class scores

For graph $g$, pool only its nodes at every depth, including $k=0$:

$$
r_g^{(k)}=\sum_{v\in V_g}h_v^{(k)},\qquad
\ell_g^{(k)}=r_g^{(k)}A_k+b_k,\qquad
s_g=\sum_{k=0}^{K}\operatorname{Dropout}(\ell_g^{(k)}).
$$

Use $A_0\in\mathbb R^{F\times C}$ and $A_k\in\mathbb R^{D\times C}$ thereafter, where $C$ is the class count. The base tutorial uses sum graph pooling. To reproduce the paper's social-graph readout, explicitly replace each sum by a mean over that graph's node count; this changes information and scale. These readout choices are independent of the neighbor aggregator.

During training, apply independent inverted Bernoulli masks to each graph/class/depth logit: keep probability $1-p$, scale surviving entries by $1/(1-p)$, and require $0\le p<1$. These masks are applied **after** the separate heads and before their sum, matching the release. Do not move them onto pooled features or average class probabilities. At evaluation disable dropout. Then the score equals a linear map of concatenated pooled representations with bias $\sum_k b_k$; this explains how the code relates to the paper's concatenated readout. The training noise is not equivalent to every other placement of dropout.

Use stable log-softmax over the summed scores. Return probabilities in the saved class order, optionally a saved-order argmax label, and optionally the concatenated pooled representation. Do not label the class-score vector itself a proven injective graph representation. Preserve input identity and class order with the returned model.

~~~text
graph_classifier(graph_batch, parameters, mode):
    previous = []; graph_membership = []; packed_edges = []; offset = 0
    for g,G in enumerate(graph_batch):
        require distinct local IDs, nonempty graph and finite encoded features of saved width
        row = {id: offset+i for i,id in enumerate(G.node_ids)}
        previous.extend(G.features in G.node_ids order); graph_membership.extend([g]*len(row))
        pairs = empty_set
        for a,b in G.raw_undirected_edges:
            require a,b in row and a!=b
            pairs.add((min(row[a],row[b]),max(row[a],row[b])))
        for i,j in sorted(pairs): packed_edges.extend([(i,j),(j,i)])
        offset += len(row)
    real_node_count_per_graph = frequencies(graph_membership)
    representations = [previous]
    for layer in saved_layer_order:
        neighbor_sum = zeros_like(previous)
        for receiver, source in packed_edges:
            neighbor_sum[receiver] += previous[source]
        aggregate = neighbor_sum + (1 + center_coefficient[layer]) * previous
        first = aggregate @ first_weight[layer] + first_bias[layer]
        hidden = relu(normalize_first(first, mode))
        second = hidden @ second_weight[layer] + second_bias[layer]
        current = relu(normalize_second(second, mode))
        require all current entries and proposed normalization state finite
        representations.append(current)
        previous = current
    scores = zeros(number_of_graphs, number_of_classes)
    pooled_representations = []
    for depth, representation in enumerate(representations):
        pooled = segmented_sum(representation, graph_membership)
        if declared_graph_readout == mean:
            pooled /= real_node_count_per_graph
        pooled_representations.append(pooled)
        logits = pooled @ head_weight[depth] + head_bias[depth]
        scores += replayable_logit_dropout(logits, mode)
    return scores, concatenate(pooled_representations), proposed_normalization_state
~~~

Two two-node graphs, each with an edge between local nodes 0 and 1, produce membership $[0,0,1,1]$ and directed pairs $(0,1),(1,0),(2,3),(3,2)$. These four real rows supply training normalization. Graph pooling reads only the rows with its own membership value. [Author release, `GraphCNN.forward`](https://github.com/weihua916/powerful-gnns/blob/9a2ce8ac3e99278307093a464a95caf0fb04b602/models/graphcnn.py)

The final line's pooled representations are the per-depth values computed in the loop; retain them when that optional output is requested. Every layer reads all old states before writing new states. The packed edge list and membership may be cached for an unchanged graph batch, but activations are recomputed after parameter changes.

### 4.4 Gradients, initialization and complete training

The graph objective is mean cross-entropy over labeled graphs, not mean over nodes. The gradient flows through every depth head, pool, update and earlier layer. The learned center scalar has gradient

$$
\frac{\partial\mathcal L}{\partial\epsilon_k}
=\sum_v\left\langle\frac{\partial\mathcal L}{\partial z_v^{(k)}},h_v^{(k-1)}\right\rangle.
$$

Zero initialization therefore need not block its learning; the gradient depends on nonzero states and downstream sensitivity. Neither node features nor adjacency receive updates in the fixed-input tutorial. Initialize MLP weights independently with He-normal variance $2/\mathrm{fan\_in}$, head weights with Glorot uniform bound $\sqrt{6/(d_{\mathrm{in}}+C)}$, and all biases to zero. These explicit choices replace unrecovered historical framework defaults. Initialize each BN state as above and all optimizer moments/ages to zero. Do not copy identical layers and assume they will automatically develop distinct functions.

Use adaptive moment estimation (Adam) with declared $\beta_1=0.9$, $\beta_2=0.999$, numerical epsilon $10^{-8}$, and no weight decay or clipping in the base tutorial. For gradient $g$ at successful-update count $t$, propose

$$
m'=\beta_1m+(1-\beta_1)g,\quad
v'=\beta_2v+(1-\beta_2)g^2,\quad
\theta'=\theta-\eta_t\frac{m'/(1-\beta_1^{t+1})}
{\sqrt{v'/(1-\beta_2^{t+1})}+10^{-8}}.
$$

All operations are elementwise except the indicated model transformations. In the base run every parameter shares update age $t$. After adding, freezing or resetting parameters, use each parameter object's own committed-update age for its bias correction, while the learning-rate schedule has its separately recorded position. If adding decay or clipping, name the parameter groups and order rather than relying on implicit defaults. Check finite losses, gradients, proposed parameters, moments and BN statistics before committing any of them. A rejected update restores parameters, normalization state, optimizer state, committed-update/schedule counters and random state. Attempt and failure counters are monotone and remain outside rollback. The tutorial stops on its first rejected update; an alternative retry policy needs a finite limit and a recorded control change, rather than indefinitely replaying the same failure.

Return separate fields for terminal status/reason, the **validation-selected model** (or `no_valid_model`), and the **last committed recovery checkpoint**. An aborted run may retain an earlier selected model, but must identify the run as aborted. Never promote an unvalidated or merely finite recovery state to selected output. For example, if update 20 wins validation, update 30 is worse and update 31 fails, return selected update 20 and recovery update 30. If no valid validation candidate exists before failure, return `no_valid_model` alongside the recovery state and failure reason. This contract also governs the node-classification transfer below.

The historical configuration uses Adam rate 0.01, halving every 50 nominal epochs, batch sizes 32 or 128, two-layer MLPs, hidden widths 16 or 32 for bioinformatics and 64 for social graphs, and final dropout zero or 0.5. Its default loop performs 50 randomly selected graph batches per nominal epoch, each sampled without duplicates within that batch but resampled across updates. It is not a shuffled single pass through the dataset. For a concrete tutorial starting schedule, declare 350 nominal epochs of 50 successful updates each and $\eta_t=0.01\,2^{-\lfloor t/2500\rfloor}$; put a finite attempted-update cap alongside that budget. This resolves scheduler call-order ambiguity and is a published-scale starting comparison, not a validated default for another task. Validation may select an earlier checkpoint.

~~~text
fit_graph_model(training_ids, validation_ids, finite_budget, configuration):
    require disjoint fitting and validation labels; freeze feature/class schemas
    initialize parameters, optimizer, normalization, random state and selection record
    initialize monotone attempt/failure counters outside rollback state
    for each permitted training update:
        increment attempt counter; enforce finite attempted-update cap
        snapshot committed training state and random state
        sample the declared graph batch from training_ids with known class labels
        require count(batch) > 0 and every sampled graph has a valid class
        scores, representation, proposed_stats = graph_classifier(batch, training_mode)
        loss = mean_i(logsumexp(scores[i,:]) - scores[i,label[i]]) over sampled graphs
        differentiate all owned trainable parameters
        propose optimizer update and validate every derived state
        on rejection:
            restore snapshot; increment failure counter; mark aborted with reason; stop
        commit parameters, moments, stats, update counters and random state together
        at each declared validation boundary:
            evaluate validation graphs with saved BN moments and dropout disabled
            aggregate correct predictions and graph loss/count globally
            prepare new best checkpoint record before serializing it
    return terminal status/reason, selected model/record or no_valid_model,
           last committed recovery checkpoint
~~~

Require at least one labeled training graph and a nonempty validation set for this selection policy. Select the highest validation accuracy, then lower mean validation loss, then the earlier update on exact ties; persist this rule. Invalid/nonfinite candidates cannot win. Save weights, learned epsilon, BN moments and affine terms, all head parameters, schemas, graph contract and selected version for deployment. Exact resumption additionally needs optimizer state/ages, schedule position, sampling/random state, counters, best-model metadata and failure/selection history. Inference does not need optimizer state.

For a new assessed application, use fitting/selection/assessment sets split at the independent graph entity, with related or duplicated graphs grouped when appropriate. If data require cross-validation, predeclare outer assessment folds; conduct configuration and stopping selection only inside each outer training fold, then evaluate its untouched outer fold. State whether final fitting retains an inner validation set or uses all outer-training graphs for a fixed selected update budget. Reinitialize weights and BN for every trial/fold. After assessment, a deployable model may be fitted on all development graphs for the preselected budget, or retain a development validation set; record that final policy and never adjust it from assessment outcomes. Historical selected-fold scores and this stricter assessment answer different questions.

### 4.5 Follow a boundary case through the computation

Consider a batch containing one two-node edge and one isolated node. Their input rows are $(1,0),(0,1),(1,0)$. Store only directed pairs $(0,1)$ and $(1,0)$; the third node has no neighbors. With $\epsilon=0$, the pre-perceptron rows are $(1,1),(1,1),(1,0)$. The isolated node keeps its own input once. An additional adjacency self-loop would instead double the center. Every row reads the same old input matrix; an in-place update of node zero would corrupt node one's calculation. Pooling uses graph membership, so the isolated node never contributes to the first graph's summary. This is an analytical trace of aggregation, not a claim that the trained perceptron or normalization is the identity.

A second trace reaches the final output without choosing weights. Compare a six-cycle with two disjoint triangles, giving every node the same initial vector $a_0$. All nodes have two neighbors. At each round,

$$
z_v^{(k)}=(3+\epsilon_k)a_{k-1},\qquad
a_k=U_k\bigl((3+\epsilon_k)a_{k-1}\bigr).
$$

With shared parameters and fixed evaluation normalization, every node in both graphs obtains the same $a_k$. Each sum readout is $6a_k$; every depth head, combined logit, probability and predicted class is identical. Additional ordinary GIN layers cannot distinguish this pair. Training dropout might produce different random draws but supplies no structural information; evaluation removes it. By contrast, a six-cycle and seven-cycle can differ under sum readout through $6a_k$ versus $7a_k$, while mean readout loses that count. These traces explain a capacity limit separately from a failed training run.

## 5. Choosing and modifying the method

Use the base construction when nodes and allowed edges are meaningful, neighbor multiplicity may matter, and the task output is associated with a whole graph. Select depth from the interaction paths the task requires, then assess optimization and cost. Greater depth does not recover distinctions excluded by the aggregation family. The base input does not encode bond identity, directed influence, geometry or measurement time. Adding those requirements changes the method's input and message contract.

For every consequential change, compare the old structure and recipe, the changed structure under that recipe, and the changed structure with targeted retuning. When a claim concerns architecture rather than tuning effort, give the old structure a comparable tuning budget. Track fitting loss, selection quality, parameter/gradient scales, graph-size or degree strata, update count and full cost. A valid implementation or improved fitting loss is not sufficient evidence of better generalization. The constructions below are implementable proposals; none was empirically validated here.

### 5.1 Change the center coefficient

To convert a fixed-zero model to learned epsilon, copy all existing weights and normalization state and introduce one scalar per propagation layer, initialized to zero with fresh optimizer moments and age. Initial outputs are unchanged for identical mode, batches and random draws. Its first gradient is the inner product in §4.4; it need not be nonzero on every batch. Keep a separately configurable epsilon learning rate and inspect its updates relative to the center and neighbor terms. The original unconstrained parameter can become negative; at $\epsilon_k=-1$ the center's direct contribution vanishes. A positivity constraint would be a different method, not a hidden implementation safeguard.

Freezing an already learned coefficient at its current value preserves current predictions, but produces GIN-0 only if that value is zero. Remove its optimizer ownership and moments when frozen. Resetting a nonzero coefficient to zero changes the function and requires a recovery comparison. Retain the other optimizer states when continuing the same objective; a restarted optimization run should say so explicitly.

### 5.2 Change depth or width

To append one propagation layer while initially preserving a trained graph classifier, retain every old layer and depth head. Initialize the new perceptron as in §4.4, its normalization from fresh state, and its new class-head matrix and bias to zero. The new head contributes zero initially. On the first update, its matrix can receive a gradient from the new pooled representation; the new propagation layer initially receives zero gradient through that head, then can learn after the head becomes nonzero. Do not zero the whole new perceptron. Keep old and new parameter/state ownership separate, with zero moments and age for new objects. This preserves initial logits, not the later trajectory or final quality.

One practical transition is to train the new head while freezing old weights and **old normalization buffers**, then jointly train all selected parameters. New normalization may accumulate its own statistics during this phase. Set phase lengths and learning rates from a bounded validation comparison; no evidence here establishes a universal warm-up duration or multiplier. Compare gradient norms and finite activation scales before increasing depth. Resuming old normalization updates while claiming a frozen backbone would silently change its behavior.

Deleting the last layer and its head removes that head's contribution unless it was zero. Retaining the earlier layers is a warm start, not a function-preserving transformation. Removing an intermediate layer also changes all later representations and receptive paths. Use a newly initialized target-depth model as the clean comparison, or record each retained layer and assess recovery explicitly. For a width change, the complete default route is fresh initialization of the target-width perceptrons, normalization and heads, with a fresh optimizer; it avoids an unsupported parameter-conversion claim. Reassess learning rate, normalization statistics and update budget, since smaller capacity, larger summed magnitudes and poorer optimization are different possible causes of degradation.

### 5.3 Change graph-size dependence

Sum pooling can represent extensive properties that increase with graph size. Mean pooling can help when the desired response depends on average composition, but removes count information. A complete candidate replaces each depth's linear head with a two-linear-layer head over $[\operatorname{mean}_v h_v^{(k)};\log(1+n)]$, where $n$ is that graph's node count. Use hidden width $D$, ReLU between the layers, the same post-head dropout and depth-logit sum, and a fresh optimizer for the new heads. Initialize each first linear map independently with He-normal weights, the second with Glorot uniform weights as in §4.4, and biases to zero. Retain the backbone only as a declared warm start, including its normalization state; apply the freeze rule above if it is frozen. Train the same graph-level loss. Nonlinear heads can use the extra count but are not guaranteed to learn multiplication or an injective readout. Compare error across graph sizes, not only aggregate accuracy.

If the concern is merely magnitude, dividing every graph sum by one positive **constant** $c$ preserves information. Multiplying the corresponding head matrix by $c$ preserves its initial logits, including bias. Graph-dependent division by $n$ cannot generally be undone by a single fixed linear matrix. For the constant transformation, reset the transformed head's optimizer moments/age and document that subsequent Adam updates are not preserved; reconsider its learning rate and any regularization. Choose $c$ from training information only.

### 5.4 Transfer to continuous sensor-node classification

Consider classifying nodes in a known physical sensor graph. Use only connections and measurements available at the prediction cutoff. Fit each measurement's mean and scale on fitting observations; impute missing values with the fitted mean before standardization and append missingness indicators. Drop wholly unobserved fitting channels and use unit scale for constant channels. Save these decisions. Labels never enter node features or edge construction.

Apply a shared encoder **before** the first neighbor sum: linear, ReLU, linear, ReLU, with width $D$ and the independent initialization in §4.4. It maps the standardized features and indicators to $D$ channels. Initialize a fresh GIN backbone of that width and replace graph pooling and all depth heads with one linear $D$-to-class head on the final node state. Use no additional encoder normalization; the backbone keeps the declared node-wise batch normalization. Fresh nonzero downstream weights allow the head, backbone and encoder to receive gradients from the first update, subject to the actual activations and labels. There is no transferable categorical-input weight conversion assumed here.

For the stated static, transductive use, all permitted nodes and edges, including unlabeled nodes' covariates, participate in propagation and training normalization. Only fitting-labeled nodes contribute to the loss: sum their cross-entropies and divide by their count; require a nonempty set. Selection and assessment label masks remain separate. Use full-graph updates and the optimizer, finite-state checks and checkpoint policy in §4.4, replacing graph accuracy with accuracy over the relevant node mask. Predeclare a successful-update budget; the historical 50-subset epoch convention no longer describes this loop. At inference, freeze normalization and return each node's probability vector and class with its stable node identifier, including isolated nodes.

If future graphs or covariates are unavailable during fitting, split by graph/time and fit statistics and model using only allowed training graphs; the transductive participant rule is then inapplicable. Keep the same saved transforms at deployment. Monitor degree-stratified activation/gradient scales, selection loss and missingness strata when choosing width, learning rate and update budget. Continuous encoding changes the input assumptions; the categorical existence proof does not certify this model. Input truncation, sampled neighborhoods and directed influence require additional explicit methods and are not silently covered by this transfer.

## 6. Concrete limits and bounded improvements

### 6.1 Preserve which relation belongs to which neighbor

Two differently typed edge arrangements can be identical to untyped GIN. Adding a pooled bag of edge labels still loses their association with particular neighbors. Edge-conditioned messages already address this issue in the earlier message-passing framework; the following diagonal construction is a limited specialization, not a new principle. See the maintained [MPNN report, predecessor comparison and message construction](mpnn-2017-neural-message-passing.md).

For a finite vocabulary of undirected relation types, store the same type on both directed records of an edge. Replace each message by

$$
m_{u\to v}^{(k)}=(\mathbf 1+g_{k,r_{uv}})\odot h_u^{(k-1)},\qquad
z_v^{(k)}=(1+\epsilon_k)h_v^{(k-1)}+\sum_{u\in\mathcal N(v)}m_{u\to v}^{(k)}.
$$

Here $g_{k,r}$ is a trainable vector with the incoming layer width, shared by edges of type $r$, and $\odot$ denotes coordinatewise multiplication. Keep every other operation, head and loss unchanged. Fix the relation schema before fitting and reject unsupported types at inference unless a trained unknown-type policy has been explicitly defined. This route retains the simple one-edge-per-pair contract; it does not silently combine multiple relation edges.

```text
typed_aggregate(previous, directed_edges, epsilon, g):
    z = (1+epsilon)*previous
    for sender,receiver,type in directed_edges:    # one entry per direction per simple edge
        require type in saved_relation_vocabulary
        z[receiver] += (1+g[type])*previous[sender]
    return z                                      # input to this layer's original MLP
```

With a zero center, neighbors of values 2 and 5, and scalar gates 1 and 0, the sum is 9. Swapping the relation labels gives 12. Zero gates return 7 with either assignment. This is an extension to the released untyped classifier. [C1, `GraphCNN.forward`](https://github.com/weihua916/powerful-gnns/blob/9a2ce8ac3e99278307093a464a95caf0fb04b602/models/graphcnn.py)

Initialize every $g_{k,r}$ to zero, copy the old model and normalization state, and initialize new optimizer moments/ages to zero. The initial function is exactly the old untyped function for the same graph and mode. If $\delta_v^{(k)}=\partial\mathcal L/\partial z_v^{(k)}$, the new gradient is

$$
\frac{\partial\mathcal L}{\partial g_{k,r}}=
\sum_{(u,v):r_{uv}=r}\delta_v^{(k)}\odot h_u^{(k-1)}.
$$

It can be nonzero immediately, and differs by relation only when the data and gradients support that distinction. Jointly train retained and new parameters, or first fit the new vectors while freezing old parameters and old normalization buffers. Choose the phase and parameter-group rates by selection comparisons; inspect rare-type gradients and relation-shuffled controls. Extra work is linear in stored edges times width, with one vector and optimizer state per layer/type. Diagonal scaling cannot express every full relation-specific matrix or missing geometric interaction. Reject a claimed relation benefit if an equally tuned untyped model or a relation-shuffled control explains it.

### 6.2 Supply information ordinary aggregation cannot infer

The six-cycle/two-triangle collision in §4.5 persists for all ordinary GIN weights. Graph Substructure Networks later introduced structural counts to supply additional invariant information, while charging the cost of finding those structures. Their stronger capacity follows from extra information, not merely a deeper perceptron. [R5, §3, Appendix B.2](https://arxiv.org/pdf/2006.09252v1)

A bounded candidate adds one input channel containing $\log(1+t_v)$, where $t_v$ counts triangles incident on node $v$. On the same simple undirected graph, process each unordered edge $u<v$; for each common neighbor $w>v$, increment the counts of $u,v,w$ once. This enumerates each triangle once. Node indices control enumeration only; counts are invariant to a relabeling of the graph. The cycle has zero counts, whereas every node in two disjoint triangles has count one. These are analytical distinctions, not measured accuracy gains.

```text
triangle_inputs(X, adjacency):                    # symmetric sets, no loops or duplicates
    t = zeros(number_of_nodes)
    for u in nodes:
        for v in adjacency[u] where u < v:
            for w in intersection(adjacency[u],adjacency[v]) where v < w:
                t[u] += 1; t[v] += 1; t[w] += 1
    return concatenate_features(X, log1p(t)[:,None])
```

For a triangle with ordered identifiers $0,1,2$, only edge $(0,1)$ emits the third vertex. All three nodes receive one increment. The six-cycle has no common neighbor on any edge and adds a zero column.

To modify a trained model, expand the **input** feature matrix by this one channel. Expand the input dimension of the first perceptron's first linear map and the raw-input depth head; copy their old coefficients and set coefficients for the added channel to zero. Copy all other parameters, epsilon and normalization state unchanged. The initial function is preserved. New coefficients can receive a first-step gradient because the added feature is nonzero; preprocessing has no trainable parameters. Reset the moments and ages of the two expanded parameter tensors, leaving unchanged parameter states intact. This preserves values but makes no claim about the old optimizer trajectory. Train with the existing loss and a selected recovery budget, optionally separate rates for the touched tensors; monitor their actual updates before changing the backbone recipe.

Precompute counts separately for each allowed graph; never use future edges or labels. Cache them by graph identity, edge content and counting convention, and invalidate the cache after any structural change. Compare against an equally tuned GIN and a count-only classifier to determine whether the new information or its message-passing integration explains a benefit. This is an input-only triangle variant of an established idea, not an exact reproduction of every Graph Substructure Network. Pairs with equal relevant counts may still collide, and larger motifs can make preprocessing prohibitive. The remedy targets missing cycle information, not a generic lack of experimental evidence.

## 7. Account for the full procedure

Let a batch contain $N$ nodes, $M$ stored directed edges, $B$ graphs, $K$ propagation layers and $C$ classes. Write $d_0=F$ for input width and $d_k=D$ for later widths. Neighbor aggregation costs $O(Md_{k-1})$ per layer; its two linear maps cost $O(Nd_{k-1}D+ND^2)$, with normalization and activation work linear in the node-channel count. Pooling all depths costs $O(N\sum_{k=0}^K d_k)$, and heads cost $O(BC\sum_{k=0}^K d_k)$. The input head and per-layer heads remain part of the method even if propagation is inexpensive.

Backpropagation differentiates all these operations and retains node activations, normalization intermediates and dropout masks. A materialized implementation needs storage on the order of $M+N\sum_k d_k+BC(K+1)+P$, apart from constant factors, where $P$ counts parameters; gradients and Adam's two moment arrays add separate multiples of $P$. Saved normalization statistics, graph membership, features and optimizer ages also occupy memory. Checkpoint recomputation trades saved activations for arithmetic and must not update normalization twice. At evaluation, release intermediate node states after their pooled head contribution if no representation output is required. Cost remains dependent on graph degree, sizes, width and number of layers; “as powerful as 1-WL” is not a runtime guarantee.

Triangle enumeration by intersecting hashed neighbor sets costs up to $O(\sum_{(u,v)\in E}\min(\deg u,\deg v))$ expected membership work, plus construction of the sets, count storage and reading the graph. Sorting and representation choices can add costs. Large hubs can dominate. Charge this preprocessing, cache invalidation and added input coefficients to the proposal; do not call the full extension free because the later propagation still scans edges.

Finally include validation passes, trials, outer folds, repeated fits and final fitting in any compute estimate. A nominal epoch with 50 independently sampled subsets is not a single traversal of the data. Record actual successful updates and graph exposures, and report both predictive quality and the relevant memory/time budget. None of these costs or outcomes was measured in this report.

## 8. Evidence and acceptance boundary

The original method and the two variants are reconstructed above. The proposed transfers and extensions have specified input, parameter, gradient, state and output paths, but no measured success. The theoretical distinctions survive only their stated feature, aggregation and readout conditions. Historical selected-fold scores are not an independent assessment of a new application. A cross-domain recommendation should therefore name the required information, the modification and the decision signal, rather than claim that GIN is automatically preferable whenever the input is a graph.

| Identifier | Source and inspected scope |
| --- | --- |
| P1 | [Xu et al., arXiv:1810.00826v3](https://arxiv.org/abs/1810.00826v3), supplied full paper and appendices; all four figures and Table 1 viewed. |
| C1 | [Author implementation at 9a2ce8a](https://github.com/weihua916/powerful-gnns/tree/9a2ce8ac3e99278307093a464a95caf0fb04b602), six files listed with hashes in the source record. |
| R1 | [Weisfeiler–Lehman Graph Kernels](https://www.jmlr.org/papers/volume12/shervashidze11a/shervashidze11a.pdf), refinement and subtree-kernel construction. |
| R2 | [Deep Sets, version 3](https://arxiv.org/pdf/1703.06114v3), countability and encode-sum-decode construction. |
| R3 | [On the Limitations of Representing Functions on Sets](https://proceedings.mlr.press/v97/wagstaff19a/wagstaff19a.pdf), continuous representation conditions. |
| R4 | [A Fair Comparison of Graph Neural Networks for Graph Classification, version 3](https://arxiv.org/pdf/1912.09893v3), model-selection critique and controlled evaluation. |
| R5 | [Improving Graph Neural Network Expressivity via Subgraph Isomorphism Counting, version 1](https://arxiv.org/pdf/2006.09252v1), structural features and costs. |

Review acceptance establishes document completeness and support within the recorded scope; it does not establish implementation success or measured model benefit.
