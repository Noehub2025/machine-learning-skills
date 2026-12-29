# Prototypical Networks for Few-shot Learning

A new class can be recognized from a few labeled examples if their average is a useful reference point. Snell, Swersky and Zemel call this method a Prototypical Network (ProtoNet). They train an encoder to make this work on classes held out from training. Given new labeled examples, the classifier averages their embeddings within each class. It scores an unlabeled query by its squared distance to each average. The new classes require no optimizer step. The paper also learns to produce a reference point from a species description when no labeled image of that species is available. [2017 paper, §§2–3](https://proceedings.neurips.cc/paper_files/paper/2017/file/cb8da6767461f2812ae4290eac7cbc42-Paper.pdf)

The strongest few-shot comparison concerns miniImageNet five-way, five-shot classification. With 20 classes per training episode and the same four-block encoder and squared distance, the authors report 68.20% for class means and 63.66% for Matching Networks. With cosine scoring in the same comparison, Matching Networks leads, 55.77% to 51.48%. The choice of how to combine labeled examples matters together with the distance and its scale. A single mean also discards within-class structure that a sample-based classifier can still exploit. [Supplement, Table 2](https://proceedings.neurips.cc/paper_files/paper/2017/file/cb8da6767461f2812ae4290eac7cbc42-Supplemental.zip)

## How the method developed

An **episode** is a small classification problem. Its **way** is the number of candidate classes. Its **shot** is the number of labeled examples per class in the **support set**. The **query set** contains the examples to classify. Training episodes reveal query labels to the loss. Deployment reveals only labeled support and query inputs. Episodic training repeatedly changes the candidate classes, so an encoder must learn features that remain useful when an entirely new set of labels arrives.

| Predecessor | Operation the authors retain or change |
| --- | --- |
| Mensink and colleagues' nearest class mean classifier | Average features per class and score distances under a learned linear transformation. Linearity lets the transformation commute with averaging. ProtoNet learns a nonlinear encoder, embeds **before** averaging, and recomputes representatives using a sampled few-shot support set for each training loss. [Mensink et al., §3.1, Eqs. 1–6](https://ivi.fnwi.uva.nl/isis/publications/2013/MensinkTPAMI2013/MensinkTPAMI2013.pdf) |
| Matching Networks | Keep episodic sampling and support-conditioned classification. Matching Networks normalizes scores over individual supports and sums their probabilities by label. ProtoNet averages features by label first and normalizes scores over classes. The original Matching Networks paper also develops different and context-dependent embeddings. [Vinyals et al., §§2.1–2.2](https://arxiv.org/pdf/1606.04080#page=2) |
| Bregman clustering | With fixed embedded points assigned to a class and a suitable Bregman divergence from a point to its representative, the class mean minimizes total within-class distortion. Squared Euclidean distance is one case. This result concerns the representative for fixed assignments. It does not select the best encoder or guarantee the best classification accuracy. [Banerjee et al., Proposition 1](https://www.jmlr.org/papers/volume6/banerjee05b/banerjee05b.pdf#page=6) |

For one support per class, a class prototype equals that support embedding. Matching Networks then gives the same probabilities **if both paths use identical support and query embeddings and the same scores, including scale**. For a query at $0$ and sole supports at $0$ and $1$, both normalize $(1,e^{-1})$ with squared distance. With two supports per class, take class A at $-2,2$ and B at $0.5,0.5$. ProtoNet chooses A because its mean is $0$. Matching Networks chooses B because its combined mass is $2e^{-0.25}$ versus $2e^{-4}$. Both decisions follow from the same input features. [Paper, §§2.4–2.6](https://proceedings.neurips.cc/paper_files/paper/2017/file/cb8da6767461f2812ae4290eac7cbc42-Paper.pdf#page=4)

For prototype $c_k$ and query embedding $z$, the score is $-\lVert z-c_k\rVert^2$. Dropping the term $-\lVert z\rVert^2$ shared by every class gives the linear score $2c_k^\top z-\lVert c_k\rVert^2$. For $z=5$ and means $2,6$, the two score lists are $(-9,-1)$ and $(16,24)$, with identical softmax outputs. Decision regions are convex in embedding space. The input-to-embedding mapping can still be nonlinear. A mixture model with equal class priors and spherical Gaussians of common covariance $\tfrac12 I$ gives exactly these probabilities; more support examples in one class do not automatically grant it a larger prior. In the paper's Eq. 6 the printed denominator repeats the unprimed class inside the distance. Eqs. 2 and 5 imply a sum of each candidate's own likelihood. [Paper, §§2.2–2.4](https://proceedings.neurips.cc/paper_files/paper/2017/file/cb8da6767461f2812ae4290eac7cbc42-Paper.pdf#page=3)

## What the figures and experiments establish

- **Omniglot.** Figure 1 draws colored decision regions with one center each. The left panel gathers labeled examples at their class center. The right panel projects one descriptor per class into the same space as the query. Figure 2 shows a two-dimensional projection of a subset of one held-out alphabet. Red boxes and arrows mark mistakes and their correct centers. These positions offer an illustration, not distance measurements in the original embedding. With four convolutional blocks, training on 60-way episodes with five queries per class and matched shot, Table 1 reports 98.8% and 99.7% for five-way one- and five-shot classification, and 96.0% and 98.9% for 20-way tests. These are averages over 1,000 test episodes. Rotations were treated as classes and the training partition included 1,200 character identities plus rotations. [Paper, Fig. 1, §3.1, Fig. 2 and Table 1](https://proceedings.neurips.cc/paper_files/paper/2017/file/cb8da6767461f2812ae4290eac7cbc42-Paper.pdf#page=5)
- **miniImageNet.** Training, validation and test partitions contain 64, 16 and 20 distinct classes. Figure 3 groups training way and distance on the horizontal axis and reports five-way test accuracy vertically with 95% confidence intervals over 600 episodes. Both methods share the one-shot bars. Five-shot differences change sign with the metric. Table 2 reports $49.42\%\pm0.78$ percentage points one-shot and $68.20\%\pm0.66$ percentage points five-shot, training with 30 and 20 classes respectively and 15 queries per class. These intervals describe variation across sampled test episodes. They do not measure variation from retraining. The supplement's Figure 1 and Table 3 show that going from 20 to 30 training classes reduced matched five-shot accuracy from 68.20% to 66.79%. A higher way also changes the number of encoded images and comparisons per update. To test whether harder choices help, vary way while matching images processed and separately matching optimizer steps, with the same split, encoder, evaluation episodes and several training seeds. [Paper, §3.2, Table 2 and Fig. 3](https://proceedings.neurips.cc/paper_files/paper/2017/file/cb8da6767461f2812ae4290eac7cbc42-Paper.pdf#page=6) · [Supplement, Fig. 1 and Tables 2–3](https://proceedings.neurips.cc/paper_files/paper/2017/file/cb8da6767461f2812ae4290eac7cbc42-Supplemental.zip)
- **Distance scale.** The 2017 paper suggests that the compatibility of means with squared distance explains its advantage. Multiplying scores by a positive constant preserves nearest-center decisions for fixed embeddings, but changes confidence and the gradients during encoder training. In a later five-way, five-shot miniImageNet experiment, Oreshkin and colleagues found 54.5% with unscaled cosine and 68.2% with validation-selected scale, compared with 67.7% for their Euclidean implementation (five-way training). Geometry alone does not explain that comparison. To separate these causes, train both metrics with the same budget for scale selection and report validation likelihood as well as top-one accuracy. [TADAM, §§2.1 and 3.2, Table 2](https://proceedings.neurips.cc/paper_files/paper/2018/file/66808e327dc79d135ba18e051673d906-Paper.pdf#page=6)
- **Zero-shot birds.** The Caltech–University of California San Diego Birds 200-2011 experiment uses 100 training species, 50 validation species and 50 test species. With 312 species attributes, the paper reports 54.8% for 50-way classification, compared with 54.7% for synthesized classifiers using the same GoogLeNet feature family and $55.3\%\pm0.8$ for a structured predictor using the 19-layer Visual Geometry Group network (VGG-19). In a separate run, a pretrained character-level description encoder supplied 1,024-dimensional class descriptors. In a 512-dimensional joint space this reached 58.3%, compared with 54.0% for Reed and colleagues' character-based comparator. Descriptor quality, image features and split matter. Reed and colleagues trained their image–text compatibility function with a structured loss. ProtoNet uses episodic class likelihoods on the supplied features. These data concern competition among the 50 named unseen species, with descriptors furnished at prediction. [Paper, §3.3 and Table 3](https://proceedings.neurips.cc/paper_files/paper/2017/file/cb8da6767461f2812ae4290eac7cbc42-Paper.pdf#page=7) · [Reed et al., §3 and Table 1](https://openaccess.thecvf.com/content_cvpr_2016/papers/Reed_Learning_Deep_Representations_CVPR_2016_paper.pdf)

## Implement the training and prediction paths

Each block uses ordinary array operations. Helpers defined here are shared by all callers. The released Omniglot implementation stacks class-aligned rows with fixed counts, concatenates all support images and then all queries for one encoder call, and uses local class indices generated from that order. The reconstruction carries row identifiers (IDs) and an explicit class-to-column map, so it also handles shuffled rows, unequal support counts and unlabeled queries. **Algorithm 1 prints the number of classes under the support sum. Use the number of supports belonging to that class**, as specified by Eq. 1, Figure 1 and the released mean along the support axis. [Paper, Eq. 1 and Algorithm 1](https://proceedings.neurips.cc/paper_files/paper/2017/file/cb8da6767461f2812ae4290eac7cbc42-Paper.pdf#page=3) · [Author code, Protonet.loss](https://github.com/jakesnell/prototypical-networks/blob/c9bb4d258267c11cb6e23f0a19242d24ca98ad8a/protonets/models/few_shot.py#L24-L59) · [Distance reduction](https://github.com/jakesnell/prototypical-networks/blob/c9bb4d258267c11cb6e23f0a19242d24ca98ad8a/protonets/models/utils.py#L3-L14)

### Draw an episode

A pool maps a global class label to distinct (example ID, input) pairs. Splits have disjoint class sets. All row IDs in an episode are unique. Labels need not be integers. Indexing begins at zero and slices exclude their upper end. The support count s[g] and query count q[g] are integers for each eligible class. Constant counts reproduce the paper. A draw uses a fresh uniform permutation without replacement.

```text
draw(pool, K, s, q):
    require K >= 2 and s[g] >= 1 and q[g] >= 1 for each candidate g
    eligible = [g for g in pool if size(pool[g]) >= s[g] + q[g]]
    require size(eligible) >= K
    G = permute(eligible)[0:K]                     # column -> global class label
    S = []                                          # (id, input, global label)
    Q = []                                          # (id, input), in output row order
    Y = {}                                          # training/evaluation truth by query ID
    for g in G:
        rows = permute(pool[g])
        for (id, x) in rows[0:s[g]]: append (id, x, g) to S
        for (id, x) in rows[s[g]:s[g]+q[g]]:
            append (id, x) to Q
            Y[id] = g
    return G, S, Q, Y
```

Real pools must contain enough examples for both roles. If a filtered pool excludes underrepresented classes, its sampling distribution also changes. Split groups by the independent unit the application will encounter. For example, keep images from one capture session together if nearly identical frames would otherwise enter support and query. In the paper's balanced setup every class contributes the same number of queries. The portable loss below weights **queries** equally when counts differ. If one class supplies three queries and another one, their total loss weights are three quarters and one quarter. [Author sampler](https://github.com/jakesnell/prototypical-networks/blob/c9bb4d258267c11cb6e23f0a19242d24ca98ad8a/protonets/data/base.py#L28-L39) · [Within-class draw](https://github.com/jakesnell/prototypical-networks/blob/c9bb4d258267c11cb6e23f0a19242d24ca98ad8a/protonets/data/omniglot.py#L62-L80)

### Build representatives and predict

G is an ordered list of distinct global labels. S may be unordered with unequal counts. Q may contain any order of unlabeled rows. The encoder maps each input row to a real vector of positive width D. The returned rows retain their IDs. A vector w of D positive coordinate weights selects the distance. The published method always uses ones. Reject nonfinite inputs, embeddings, weights or computed scores before using them. The encoder's train mode computes batch normalization over the packed batch and stages updated running statistics. Its evaluation mode uses frozen statistics. Model parameters are shared across rows.

```text
means(G, S, E):                                    # E[i] embeds S[i].input
    require size(G) >= 1 and all G are unique and size(S) == rows(E)
    col = {G[k]: k for k in 0..size(G)-1}
    total = zeros(size(G), D); count = zeros(size(G))
    for i in row_indices(S):
        require S[i].label in col
        k = col[S[i].label]
        total[k] = total[k] + E[i]; count[k] = count[k] + 1
    require all count[k] > 0
    return [total[k] / count[k] for k in column_order(G)]

classify(G, C, Q, Z, w):                           # C[K,D]; Z[len(Q),D]
    require 1 <= size(G) == rows(C) and size(Q) == rows(Z)
    output = []
    for j in row_indices(Q):
        for k in column_order(G):
            logits[k] = -sum_h(w[h] * (Z[j,h] - C[k,h])^2)
        shifted = logits - max(logits)              # at least one component is zero
        logp = shifted - log(sum(exp(shifted)))     # never add the large offset back
        k = first index attaining max(logits)       # exact tie: first column in G
        append (Q[j].id, G[k], logp) to output
    return output                                   # logp columns in G order

few(G, S, Q, encoder, mode, w):
    require every g in G has support, and each support label belongs to G
    inputs = [s.input for s in S] ++ [u.input for u in Q]
    E = encoder(inputs, mode)
    C = means(G, S, E[0:size(S)])
    return classify(G, C, Q, E[size(S):], w)

predict_few(G, labeled_support, new_rows, trained_encoder):
    rows = few(G, labeled_support, new_rows, trained_encoder, EVAL, ones(D))
    return [(id, g, zip(G, exp(logp))) for (id, g, logp) in rows]
```

Consider one draw with columns (ash, elm), support embeddings $0,2,4$ for ash and $6$ for elm, and a disjoint query with ID 27 and embedding $5$. The resulting means $2,6$ give distances $9,1$. The caller returns ID 27, label elm and elm probability $1/(1+e^{-8})$. Dividing both support sums by the two classes gives two means of $3$ and would predict ash by the tie rule. A query at $4$ ties under the correct means, so reordering the candidate list affects only the chosen label of an exact tie. An empty list of queries yields an empty prediction list. A declared class with no support makes the few-shot episode invalid. A new episode rebuilds the map and centers even if its local column numbers repeat. For two equal scores of $-10^8$ in 32-bit arithmetic, first subtract their maximum. Both shifted scores are zero, each log probability is $-\log 2$, and their probabilities sum to one.

### Learn from query errors

Y maps every scored query ID to a known global label in G. A labeled training call requires at least one query and two classes. Optimizer steps below use ordinary reverse differentiation of the scalar loss. A staged step copies any mutable running statistics and optimizer state, checks outputs, gradients, proposed parameters, moments and statistics for finiteness, then commits all updates together. Abort a failed step without advancing its optimizer or schedule. These guards are portable choices.

```text
query_loss(G, rows, Y):
    require rows nonempty and their IDs unique and keys(Y) == set(row.id for row in rows)
    col = {G[k]: k for k in column_order(G)}
    require all Y[id] in col
    return sum(-logp[col[Y[id]]] for (id, prediction, logp) in rows) / size(rows)

one_few_update(pool, encoder, optimizer, K, s, q):
    G, S, Q, Y = draw(pool, K, s, q)
    stage encoder statistics and optimizer; clear gradients
    rows = few(G, S, Q, encoder, TRAIN, ones(D))
    loss = query_loss(G, rows, Y)
    grad = backward(loss, encoder.parameters)        # through query AND support embeddings
    propose optimizer step with grad; validate staged state; commit; return loss
```

For $m$ queries define $\delta_{jk}=(p_{jk}-\mathbf{1}[k=y_j])/m$, where $y_j$ is the local target column. With squared distance the gradient through the query embedding is $\partial L/\partial z_j=2\sum_k\delta_{jk}(c_k-z_j)$. Each center receives $\partial L/\partial c_k=2\sum_j\delta_{jk}(z_j-c_k)$. Each support embedding of class $k$ receives this center gradient divided by its actual support count. The shared encoder accumulates both paths. At $z=4$ in the preceding example, for a single labeled elm query the loss is $\log 2$. The query gradient is $-4$. Both center gradients are $2$. Each of the three ash embeddings receives $2/3$ and the sole elm embedding receives $2$. These are intermediate derivatives. Shared weights and batch normalization affect the final parameter gradient. Detaching centers silently drops the support path. [Paper, Eqs. 1–2](https://proceedings.neurips.cc/paper_files/paper/2017/file/cb8da6767461f2812ae4290eac7cbc42-Paper.pdf#page=2) · [Author update loop](https://github.com/jakesnell/prototypical-networks/blob/c9bb4d258267c11cb6e23f0a19242d24ca98ad8a/protonets/engine.py#L25-L50)

The image encoder repeats a padded $3\times3$ convolution with 64 channels, batch normalization, rectified linear activation and $2\times2$ max pooling four times, then flattens. A $28\times28$ image yields 64 coordinates and an $84\times84$ image yields 1,600. The paper trains with adaptive moment estimation (Adam), beginning at $10^{-3}$ and halving the rate every 2,000 episodes. miniImageNet stops when validation loss ceases to improve. Use one update per training episode for this reconstruction. Start ordinary encoder training with the architecture's initialization. The exact historical initial weights are unverified. Store model parameters and running normalization statistics for prediction. To resume the same training trajectory also retain optimizer moments, schedule position, sampler randomness and stopping state at a committed boundary. The released best-model file alone omits some resume state. Training in separate support/query batches changes normalization statistics and can change gradients. In evaluation with frozen statistics, embeddings can be computed in separate batches or cached per checkpoint. [Paper, §§3.1–3.2](https://proceedings.neurips.cc/paper_files/paper/2017/file/cb8da6767461f2812ae4290eac7cbc42-Paper.pdf#page=5) · [Encoder](https://github.com/jakesnell/prototypical-networks/blob/c9bb4d258267c11cb6e23f0a19242d24ca98ad8a/protonets/models/few_shot.py#L62-L84) · [Training and checkpoint selection](https://github.com/jakesnell/prototypical-networks/blob/c9bb4d258267c11cb6e23f0a19242d24ca98ad8a/scripts/train/few_shot/train.py#L60-L129)

### Substitute class descriptions for support images

V maps each global class to one descriptor. Q contains image features and IDs, never query labels. A and B map image features and descriptors respectively to D coordinates. In this paper-based procedure they are learned linear maps. The norm is the Euclidean vector length. Source visual features and descriptors are fixed. The optimizer and finite-state checks are as above.

```text
zero(G, V, Q, A, B):
    require G nonempty and distinct and every g in G present in V
    for k in column_order(G):
        raw = B(V[G[k]])
        require finite(raw)
        scale = max(abs(raw)); require scale > 0
        u = raw / scale
        C[k] = u / sqrt(sum_h(u[h]^2))              # sum in at least 32-bit float
    Z = [A(u.input) for u in Q]                     # keep query lengths
    return classify(G, C, Q, Z, ones(D))

one_zero_update(pool, V, A, B, K, q, optimizer):
    eligible = [g for g in pool if g in V and size(pool[g]) >= q]
    require q >= 1 and 2 <= K <= size(eligible)
    G = permute(eligible)[0:K]; Q = []; Y = {}
    for g in G:
        for (id, x) in permute(pool[g])[0:q]:
            append (id, x) to Q; Y[id] = g
    rows = zero(G, V, Q, A, B)
    loss = query_loss(G, rows, Y)
    clear gradients; grad = backward(loss, parameters(A, B))
    propose optimizer step with grad; validate staged state; commit; return loss

predict_zero(G_new, V_new, Q, trained_A, trained_B):
    rows = zero(G_new, V_new, Q, trained_A, trained_B)
    return [(id, g, zip(G_new, exp(logp))) for (id, g, logp) in rows]
```

For species (robin, finch), let the projected descriptors be $(3,0)$ and $(0,4)$ and the projected query be $(0,2)$. Normalizing only the descriptors gives squared distances $5,1$. The caller returns finch. With raw descriptors the distances would be $13,4$, giving the same winner but a different probability and loss. The derivative through a normalized descriptor $c=b/\lVert b\rVert$ multiplies its incoming gradient by $(I-cc^\top)/\lVert b\rVert$. Only the component perpendicular to $c$ changes the descriptor map on this example. Both learned maps receive gradients. The pretrained feature extractor and descriptor supplier stay fixed. The paper does not specify a zero-norm recovery or map initialization. A practical start is independent small random weights with nonzero projected norms, checked before training. An all-zero descriptor with a bias-free map requires a different input or explicit modeling choice. A finite descriptor $(10^{30},10^{30})$ has a valid direction even though squaring a coordinate overflows in 32-bit arithmetic. Divide first by the largest absolute coordinate to obtain $(1,1)$, then divide by $\sqrt{2}$.

For the bird attribute experiment the frozen image features have 1,024 coordinates and both maps produce 1,024 coordinates. Training uses five crops and their horizontal flips; evaluation uses the unflipped center crop. The authors used 50 classes and ten query images per class in each training episode, Adam with fixed rate $10^{-4}$ and weight decay $10^{-5}$. Validation loss selects the duration for retraining on the combined training and validation species. Treat the maps' bias convention and feature extraction pipeline beyond these reported details as unverified in the ProtoNet release. [Paper, §§2.7 and 3.3](https://proceedings.neurips.cc/paper_files/paper/2017/file/cb8da6767461f2812ae4290eac7cbc42-Paper.pdf#page=7)

## When to reuse the rule and what to change

A field team adding new tagged product types can reuse the **architecture** if images, trustworthy class labels and a closed candidate list are available. Using existing **weights** requires a compatible image pipeline and evidence that the old embedding separates those product types. Validate on entirely held-out types under the expected support count. A species survey with attributes but no labeled images for new species can use the published zero-shot path if paired images and descriptors of earlier species can train the two maps. A system asked to name arbitrary unknown items from opaque IDs and no exemplars has neither source of class information. Its nearest named class can be confidently wrong.

One important failure persists even with many clean support labels. If A has modes at $-2,2$ and B at $0.5$, a query at $2$ is assigned to B by class means, although an A support lies exactly there. An exemplar classifier can retain this information at a higher lookup cost. Extra prototypes need a rule for partitioning a class with very few supports. Give these alternatives priority when errors consistently occur between modes. The following proposal addresses a different observation: a fixed encoder's coordinates may differ in how reliably they separate a new family's classes. A positive diagonal metric is a restricted Mahalanobis distance. Class means still minimize within-class distortion. A single scalar is the cheaper control. [Mensink et al., §§3.1 and 3.3](https://ivi.fnwi.uva.nl/isis/publications/2013/MensinkTPAMI2013/MensinkTPAMI2013.pdf) · [Metric scaling comparison, Table 2](https://proceedings.neurips.cc/paper_files/paper/2018/file/66808e327dc79d135ba18e051673d906-Paper.pdf#page=6)

### Test unequal coordinate weights with a fixed encoder

This proposed transfer changes only w in classify. Keep a pretrained compatible few-shot encoder in eval mode, including its normalization buffers. Initialize one shared log weight a[h] to zero per coordinate, with fresh optimizer state. D and the ordering of the coordinates must match the checkpoint. Fit on training classes only. The comparison with a single common weight ties all a[h] to one parameter.

```text
one_metric_update(pool, frozen_encoder, a, optimizer, K, s, q):
    G, S, Q, Y = draw(pool, K, s, q)
    w = exp(a)                                      # elementwise; require finite and positive
    rows = few(G, S, Q, frozen_encoder, EVAL, w)
    loss = query_loss(G, rows, Y)
    clear gradients; grad = backward(loss, a)
    propose optimizer step on a only; require proposed exp(a) positive and finite
    validate staged state; commit; return loss

predict_weighted(G, S, Q, frozen_encoder, selected_a):
    rows = few(G, S, Q, frozen_encoder, EVAL, exp(selected_a))
    return [(id, g, zip(G, exp(logp))) for (id, g, logp) in rows]
```

At conversion $w_h=e^{a_h}=1$ preserves every baseline score and probability with the same checkpoint and evaluation statistics. The first gradient is $\partial L/\partial a_h=-w_h\sum_{j,k}\delta_{jk}(z_{jh}-c_{kh})^2$. If a coordinate has the same squared residual for every class in each query, its data gradient is zero. Others can diverge immediately from equal initialization. For $z=(0,0)$, means $(2,0),(0,1)$, and true class A, the original distances are $4,1$. Let $p_B=e^{-1}/(e^{-4}+e^{-1})$. The log-weight gradient is $(4p_B,-p_B)$. A descent step decreases the first weight and increases the second. A wins only once $4w_1<w_2$. Any tied scalar keeps B ahead. The encoder, its running statistics and the unweighted means stay fixed.

Start with the copied checkpoint, fresh zero log weights and no weight decay, so initial shrinkage cannot explain a change. A proposed bounded pilot uses Adam for the added group alone, a constant rate, and no warmup. Compare $10^{-4}$ and $10^{-3}$ over the same preallocated episodes and validation checkpoints for scalar and diagonal controls. Choose a rate and stopping checkpoint on class-disjoint development episodes. Reduce the peak rate if coordinate weights swing across consecutive checks, and test decay or a longer run only if the shared tuning budget allows it and validation continues to improve. Save the selected log weights with the encoder version and predict with that pair. To fall back, set them to zero. Retain episode outputs for the unchanged checkpoint, the unchanged training recipe where applicable, and the budget-matched retuned alternatives separately. This frozen-encoder proposal does not reproduce end-to-end metric scaling experiments.

Compare identity, fitted scalar and fitted diagonal weights on identical held-out episodes, using paired differences in accuracy and query log loss across sampled tasks and independent fits. Decide the smallest worthwhile accuracy gain and any tolerated loss increase before opening the test set. Reject diagonal weights if the scalar achieves equivalent accuracy within that margin at lower cost, if a likelihood gain comes with unacceptable classification loss, or if gains disappear on new classes or acquisition conditions. A positive scalar cannot reverse a nearest-center ordering with fixed features. Confidence alone does not establish calibration. Check predicted confidence against observed accuracy in prespecified bins on held-out episodes, with uncertainty across episodes. Changes in log loss summarize probabilistic performance, while changes in nearest-center assignments test coordinate weighting. Diagonal weights depend on the checkpoint's coordinate basis. An unrelated rotation of that basis preserves Euclidean distance but changes what the fitted diagonal can express.

## Cost, reuse limits and review

For $n$ supports, $m$ queries, $K$ classes and $D$ features, one few-shot episode encodes $n+m$ inputs, builds means in $O(nD)$ and scores in $O(mKD)$. The complete training update also backpropagates through both groups, retains or recomputes encoder activations, and updates optimizer state for trainable weights. The release's expanded distance subtraction can materialize an $m\times K\times D$ temporary. At fixed evaluation weights, cache $K$ means and their labels in $O(KD)$ space. Each subsequent query needs one encoding and $O(KD)$ scoring. Tiled scoring or the linear-score expansion saves temporary storage, subject to rounding near ties. Cache keys must include checkpoint, preprocessing, normalization mode, class mapping and support membership. Validation requires fresh held-out episodes and forward computation, with no gradient or optimizer update.

The zero-shot path embeds $K$ descriptors instead of $n$ support images, with the same scoring cost. The proposed diagonal changes $D$ parameters and their optimizer moments. Caching fixed embeddings saves encoder recomputation during metric fitting at the cost of storing the eligible examples' features. Weights, normalization and package versions used in archived deployments would need separate checks. The supplied 11-page paper is byte-identical to the proceedings version. The code inspection covers the released few-shot Omniglot path, while the zero-shot procedure is reconstructed from the paper. No model was trained, timed or evaluated for this study. Source inspection
