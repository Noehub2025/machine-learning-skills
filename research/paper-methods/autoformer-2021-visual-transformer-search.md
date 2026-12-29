# AutoFormer: Train Shared Vision Transformers, Then Select and Export a Subnet

## Conclusion and scope

AutoFormer turns a family of vision Transformers into one trainable collection of overlapping parameter slices. Each training batch activates one architecture. After training, a constrained evolutionary search selects an architecture using its inherited weights, and those exact slices can become a standalone classifier. Its practical contribution is the combination of a visual search space, extensive within-layer sharing, and evidence that useful classifiers can be exported without mandatory retraining. It does not establish that every inherited ranking predicts independently trained performance, or that the smallest parameter count gives the fastest deployment.

The supplied paper is Chen et al., *AutoFormer: Searching Transformers for Visual Recognition*, published at the 2021 International Conference on Computer Vision. The supplied eleven-page PDF is arXiv:2107.00651v1, dated 1 July 2021; it has no appendix. The separately inspected four-page conference supplement contains Algorithms 1–2 and additional architecture, readout, position and transfer details. This is the visual architecture-search paper, not the similarly named forecasting model. [Paper](https://arxiv.org/abs/2107.00651v1), [publication](https://openaccess.thecvf.com/content/ICCV2021/html/Chen_AutoFormer_Searching_Transformers_for_Visual_Recognition_ICCV_2021_paper.html), [supplement](https://openaccess.thecvf.com/content/ICCV2021/supplemental/Chen_AutoFormer_Searching_Transformers_ICCV_2021_supplemental.pdf).

This report teaches a coherent construction, including search, selection, parameter export, optional recovery training and final predictions. It explicitly separates tutorial choices from the paper and inspected release. No model implementation, training, numerical experiment or hardware benchmark was executed. Proposed modifications are implementable but their benefits are unmeasured.

## Method coverage and development

| Component | Required engineering judgment |
| --- | --- |
| Search space and parameter slicing | Define compatible widths, heads, hidden dimensions and depth; distinguish shared coordinates from independent modules. |
| Image encoder | Preserve normalization, positions, residuals, attention scaling and the actual pooled output. |
| Shared training | Specify architecture probabilities, gradients, optimizer state, inactive coordinates and recovery. |
| Evolution and export | Define legal candidates, scores, parents, termination, ties and the weights returned. |
| Adaptation | Distinguish extracting an already trained subnet from modifying a fixed checkpoint or extending the trained space. |
| Improvement | Address unequal exposure, incompatible objectives, resource proxies and search-space restrictions. |

The nearest construction is a weight-shared Transformer supernet, not merely an isolated Vision Transformer (ViT). Hardware-Aware Transformers (HAT) already shared the front portions of embeddings and feed-forward weights, used prefix depth, sampled subnetworks, and searched with hardware constraints. HAT kept total query/key/value width fixed when changing head count. AutoFormer's searched attention instead keeps each head's width fixed and changes total attention width with head count. HAT also retrained the selected architecture. These differences narrow the contribution more accurately than treating within-layer weight sharing as entirely new. [HAT, §§2.1–2.2 and Figures 3, 5](https://aclanthology.org/2020.acl-main.686.pdf).

BigNAS had already demonstrated direct deployment of child models from shared weights in convolutional search spaces. AutoFormer adapts that objective to visual Transformers with a simpler single-path training procedure; its result does not establish that sandwich training or distillation is universally harmful. [BigNAS primary abstract](https://arxiv.org/abs/2003.11142). ViT supplies patch processing and the encoder; supervised augmentation and optimization draw on DeiT. The maintained [ViT report](vit-2021-vision-transformer.md) supports these inherited operations and retains its own review restrictions. Unlike [DARTS](darts-2019-differentiable-architecture-search.md), AutoFormer does not learn continuous architecture logits or differentiate through validation-based architecture updates. Its search happens after shared training.

## What the inspected diagrams and results establish

| Source location, actually viewed | Consequence for implementation or interpretation |
| --- | --- |
| Main Figure 3, p. 3 | Solid and dashed portions identify active dimensions and inactive suffix blocks. Both attention and the feed-forward branch have residual additions. Normalization must be recovered from adjacent text. The displayed class head is incomplete guidance for the final pooled release. |
| Main Figure 5, p. 4 | Candidates overlap within a layer; they are not separate layers executed in sequence. Sharing is across architectures at the same depth, not across depths. |
| Main Figures 1–2, pp. 1–2 | Accuracy versus model size and one-factor changes concern a fixed recipe. The head-count study fixes total query/key/value width; it is not the later fixed-head-width search rule. A falling validation score alone does not demonstrate overfitting without training evidence. |
| Main Figures 4, 6–7, pp. 4, 6 | Faster convergence, search progress and selected high-performing subnetworks are different observations. Figure 7 is not a uniform sample proving all architectures are good. Figure 6 plots the leading candidates accumulated during search, not independent repetitions with uncertainty intervals. |
| Main Tables 1–6, pp. 5–8 | Search domains, training recipe, inheritance comparisons, resource counts and downstream transfer have distinct conditions. Preserve resolution and training differences. |
| Supplement Algorithms 1–2, p. 1; Figure 1, p. 2; Table 1 and additional comparisons, p. 3 | Training precedes search. Depth and layer dimensions vary. Shortcuts omitted in the architecture drawing still exist. Five ranking examples are limited evidence. Pooling and relative positions contribute separately; they must not disappear from an implementation. |

Main Table 2 compares supernets trained for 500 epochs and subnetworks retrained for 300. At about 23 million parameters, entanglement plus evolutionary search reports 81.7% inherited and retrained accuracy; independent per-choice weights plus evolution reports 71.5% inherited and 80.4% retrained. Entanglement plus random search reports 81.3% inherited and 81.4% retrained. These comparisons support useful shared training and an additional search gain in that setting, while shared-coordinate exposure, training compute and selection effort remain part of the explanation. Random-search results select the best of three runs. Table 4's three selected models show small changes after fine-tuning or retraining; this is not a guarantee for arbitrary subnetworks.

The authors propose regularization, updates transferred from wider networks and supervision of shallower prefixes as explanations. A directly derived mechanism is unequal but increased exposure: a low-index coordinate participates in many sampled architectures, so it receives more task gradients than a weight reserved for one independent choice. That does not prove dropout-equivalent regularization or beneficial gradient agreement. Hold architecture draws, data, compute and final assessment fixed when comparing shared versus independent weights; inspect shared-coordinate gradient agreement and training/validation behavior. Separately compare equal update exposure, since matching epochs does not match updates per coordinate.

Later TangleNAS combines entanglement with gradient-based search. Its AutoFormer experiments distinguish inherited, fine-tuned and retrained outcomes; the relative ranking can change after additional training. Its ImageNet comparison also changes parameter count and floating-point work, so it does not isolate a superior optimizer at an equal deployment budget. Treat it as a known alternative for directing search, not proof that AutoFormer's original cause was identified. [TangleNAS, §§3, 4.3.1, Tables 5–6](https://openreview.net/pdf/a00a743791b80076b990a1f208f1548437156b34.pdf).

## Implement the method

### 1. Establish data, shapes and the finite search space

Use labeled images with a fixed class-to-index mapping and three disjoint sets: weight-training, architecture-selection and final assessment. Keep group-related images together when the deployment unit is a patient, subject or acquisition. The tutorial excludes selection images from weight fitting. The supplied paper instead says both “10,000” examples and “100 images per class”; for 1,000 classes these disagree. The release's `subImageNet.py` copies 100 per class from the training directory, and its training loader still reads that directory. Thus the inspected code does not establish a weight-training holdout. Its search also computes final-set scores for every candidate, although sorting uses the selection score. The tutorial never reads final assessment scores during search. Historical split membership is unresolved; the new split rule is an explicit correction, not a claimed reconstruction.

For an input batch of shape $B\times C\times H\times W$, choose patch side $p$ dividing both spatial dimensions. The core recipe uses $C=3$, $H=W=224$, $p=16$, hence $N=196$ patches and $L=N+1=197$ tokens including a class token. Raster order is row first. Normalize channels with fixed training-derived or checkpoint-required means and positive standard deviations; the release uses ImageNet normalization. Record that transform with exported weights.

An architecture is $a=(d,e,(h_i,r_i)_{i=0}^{d-1})$: active prefix depth $d$, one embedding width $e$ throughout the network, head count $h_i$, and feed-forward expansion ratio $r_i$. Define head width $s=64$, attention width $q_i=64h_i$ and hidden width $m_i=\lfloor er_i\rfloor$. Residual widths are always $e$; $e$ need not equal $q_i$. Do not silently substitute $e/h_i$ for head width.

| Family | Embedding widths | Head counts per layer | Ratios per layer | Depths |
| --- | --- | --- | --- | --- |
| Tiny, main Table 1 | $192,216,240$ | $3,4$ | $3.5,4$ | $12,13,14$ |
| Small | $320,384,448$ | $5,6,7$ | $3,3.5,4$ | $12,13,14$ |
| Base, main Table 1 | $528,576,624$ | $8,9,10$ | $3,3.5,4$ | $14,15,16$ |

The release's Base configuration omits eight heads. Its Tiny and Base backing tensors use embedding capacities 256 and 640, larger than their largest selectable embedding widths, accommodating attention widths up to 256 and 640. The supplement's Tiny diagram includes ratio 3 despite the main table and release Tiny search configuration excluding it. Do not combine that diagram with the Tiny configuration as one verified search run. The complete tutorial below uses the Small domain; other domains require an explicit recorded choice among these source variants.

Sample depth uniformly, embedding width uniformly, then each active layer's heads and ratio independently uniformly. This matches the inspected sampling procedure. It is not uniform over all distinct architectures: deeper networks have more combinations. For Small, a specific architecture of depth $d$ has probability $1/(9\,9^d)$. Fix all random-generator states in checkpoints; synchronize the architecture across training workers while allowing different image batches.

### 2. Allocate and initialize shared parameters once

Allocate the maximum depth $D$, embedding capacity $E$, attention capacity $Q=64\max h$, and hidden capacity $M=\lfloor E\max r\rfloor$. The tutorial stores query, key and value separately for transparent indexing. Each depth has independent matrices; only candidates at that depth share them.

At layer $i$, use $W_Q,W_K,W_V\in\mathbb R^{Q\times E}$, their length-$Q$ biases, output projection $W_O\in\mathbb R^{E\times Q}$ and length-$E$ bias, feed-forward matrices $W_1\in\mathbb R^{M\times E}$ and $W_2\in\mathbb R^{E\times M}$ with biases, and two length-$E$ Layer Normalization affine pairs. The patch projection is $E\times(Cp^2)$; absolute positions have shape $(N+1)\times E$; the class token has length $E$; the classifier is $K\times E$ for $K$ classes. Add final Layer Normalization. Layer Normalization uses population variance over the active $e$ coordinates and denominator $\sqrt{\operatorname{Var}(x)+10^{-5}}$.

For the release-compatible positional variant, each layer additionally has four tables of shape $(2R+2)\times64$: horizontal and vertical tables separately for relative keys and values, with $R=14$. They are shared across heads within a layer, not across layers. Both absolute and relative positions remain enabled.

Initialize linear weights, class/absolute-position vectors and relative tables from a zero-mean normal distribution with standard deviation 0.02, truncated to $[-2,2]$ in parameter units. Linear biases are zero; normalization scales are one and offsets zero. The patch projection follows the release's convolution constructor: weights and biases uniform on $[-1/\sqrt{Cp^2},1/\sqrt{Cp^2}]$. These different initialization rules matter. Draw independent random coordinates rather than identical head copies. Initialize all optimizer moments and counters to zero. No candidate is reinitialized when sampled.

For every affine map, select the needed output rows and input columns; select its bias independently. For example, the active query matrix is $W_Q[0:q_i,0:e]$, and $W_2[0:e,0:m_i]$ returns the residual width. Parameters remain views of shared storage during training. Gradients scatter-add into those owning coordinates, never into detached copies. Layer Normalization computes statistics on the selected width, not on a padded maximum-width vector.

Equation 6's assertion that any two entire candidate blocks are nested is stronger than the product search space guarantees. At fixed embedding width, a five-head, ratio-four block and a seven-head, ratio-three block have opposing attention and hidden sizes. Their whole parameter sets are incomparable, although corresponding coordinate prefixes overlap and fit the common maximum. Implement component-wise slices; do not impose an artificial total ordering on full blocks.

### 3. Compute one selected classifier

Let $u_j$ denote a normalized token, and let query, key and value vectors for head $h$ have length 64. For patch tokens $j,k$, compute row and column differences as key position minus query position, clip each to $[-R,R]$, then add $R+1$ to obtain lookup indices. If either token is the class token, use index zero on both axes. Sum horizontal and vertical lookup vectors separately to obtain $r^K_{jk}$ and $r^V_{jk}$. The attention rule is

$$
A^h_{jk}=\operatorname{softmax}_{k}\!\left(\frac{\langle Q^h_j,K^h_k\rangle+\langle Q^h_j,r^K_{jk}\rangle}{8}\right),\qquad
o^h_j=\sum_k A^h_{jk}(V^h_k+r^V_{jk}).
$$

Normalize across all valid key tokens in that image, including the class token. There is no causal mask in the image classifier. Subtract each row's maximum before exponentiation; reject nonfinite logits or outputs. Accumulate the reductions in at least float32. The relative value term affects output values, not just scores; replacing it with a scalar attention bias changes the method.

```text
SELECTED_FORWARD(images, architecture, shared_parameters, training):
    validate dimensions and architecture membership
    flatten nonoverlapping patches in fixed raster order
    x_patch = affine(patches, selected patch weights and bias)
    x = concatenate(expanded selected class token, x_patch)
    x = x + selected absolute position vectors
    for i from 0 through depth - 1:
        u = layer_norm(x, active width, first affine pair)
        e = architecture.width; q = 64 * architecture.heads[i]
        for t in [0,1,2]:                       # query, key, value
            if storage == released_interleaved:
                W = fused_weight[i][3*arange(q)+t, :e]
                b = fused_bias[i][t*q:(t+1)*q]   # contiguous, unlike weights
            else: W, b = separate_weight[i,t][:q,:e], separate_bias[i,t][:q]
            F[t] = reshape_heads(u @ transpose(W) + b, head_width=64)
        Q,K,V = F
        for token pair (j,k):
            if j == 0 or k == 0: dy,dx = 0,0
            else:
                yj,xj = divmod(j-1,grid_width); yk,xk = divmod(k-1,grid_width)
                dy = 1+R+clip(yk-yj,-R,R); dx = 1+R+clip(xk-xj,-R,R)
            rk[j,k] = key_y[i][dy] + key_x[i][dx]
            rv[j,k] = value_y[i][dy] + value_x[i][dx]
        A[h,j,:] = softmax_k(dot(Q[h,j], K[h,k]+rk[j,k])/8)
        o[j] = concatenate_h(sum_k A[h,j,k]*(V[h,k]+rv[j,k]))
        z = selected output projection of o
        x = x + drop_path(z, layer i, branch 1, training)
        u = layer_norm(x, active width, second affine pair)
        z = selected second affine(GELU(selected first affine(u)))
        x = x + drop_path(z, layer i, branch 2, training)
    x = final layer_norm(x, active width)
    feature = mean of x over patch tokens only
    logits = selected classifier(feature)
    return logits, feature
```

Gaussian Error Linear Unit (GELU) is $x\Phi(x)$, where $\Phi$ is the standard normal cumulative distribution function. The tutorial uses no ordinary dropout, matching the release's default, and stochastic depth with $p_i=0.1i/(D-1)$ for maximum depth $D>1$. In training, each branch and image independently receives multiplier zero with probability $p_i$ and $1/(1-p_i)$ otherwise; broadcast it over that image's tokens/channels. Evaluation uses multiplier one. Preserve the original maximum-depth schedule when selecting a shorter prefix; redefining it over $d$ changes training. The class token remains an attention participant despite exclusion from final mean pooling.

Trace a Small candidate with $d=12$, $e=320$, first-layer $h=7$, $r=3.5$: patch/class tokens are $B\times197\times320$; each query/key/value has width 448; heads are $B\times7\times197\times64$; output projection returns width 320; the hidden layer has width 1,120. Maximum-width normalization or a residual addition at width 448 is wrong. All patches must be averaged after final normalization; averaging before it generally gives a different result.

### 4. Train with explicit update ownership

The supervised objective averages soft-target cross-entropy over actual examples:

$$
\ell=-\frac1B\sum_{b=1}^B\sum_{c=1}^K t_{bc}\log\operatorname{softmax}(z_b)_c.
$$

For ordinary labels, use $t=(1-\epsilon)\operatorname{onehot}(y)+\epsilon/K$ with $\epsilon=0.1$ as the published starting value. Mixup replaces images and these targets by the same convex combination of a batch and its random permutation, with $\lambda\sim\operatorname{Beta}(0.8,0.8)$. CutMix replaces a sampled rectangle from the partner image, and the target coefficient is the retained area after clipping the rectangle to the image, not the uncorrected sampled coefficient. The release chooses Mixup or CutMix with equal probability, uses CutMix concentration one and batch-level mixing. Supervision must follow the actual augmentation.

Main Table 3 specifies AdamW, batch 1,024, peak learning rate $10^{-3}$, 500 epochs, 20 warmup epochs, decay 0.05, stochastic-depth maximum 0.1 and no repeated augmentation. The release defaults to repeated augmentation, 300 epochs and five warmup epochs unless overridden; its base learning rate is scaled by global batch divided by 512. Do not scale the already-global paper learning rate a second time. The paper's RandAugment, random erasing and crop recipe matters for reported accuracy, but exact historical augmentation and scheduler replay is not established here.

A complete teaching start uses random resized crops: sample target area uniformly from 0.08 to 1 of image area and log aspect ratio uniformly between $\log(3/4)$ and $\log(4/3)$, try ten integer rectangles, choose a valid location uniformly, and otherwise take the largest centered rectangle whose aspect ratio lies in that interval. Resize bicubically to the fixed input size and flip horizontally with probability one half. Apply the fixed normalization, then the defined Mixup; omit CutMix, RandAugment and random erasing for this explicitly simpler variant. Do not attach published accuracy to it. Select stronger augmentation only where it preserves the target, and compare it under matched architecture draws and training budget.

The tutorial uses full-precision, coordinate-masked AdamW to implement the paper's literal inactive-weight freeze. Let $S(a)$ include all coordinates selected by the architecture, including whole selected relative tables even if some distances are absent from a batch. For $j\in S(a)$, increment its counter $n_j$, update moments and parameters:

$$
m_j'=0.9m_j+0.1g_j,\quad v_j'=0.999v_j+0.001g_j^2,\quad
\theta_j'=(1-\eta\lambda_j)\theta_j-\eta\frac{m_j'/(1-0.9^{n_j})}{\sqrt{v_j'/(1-0.999^{n_j})}+10^{-8}}.
$$

Counters in this equation are the incremented values. All unselected coordinates, their moments and their counters remain unchanged. The tutorial decays projection/classifier matrices and relative tables; biases, normalization affine parameters, class token and absolute positions have zero decay. This explicit grouping is not a verified reconstruction of every historical library default.

This differs from ordinary tensor-level AdamW on the released sliced tensors. Zero task gradient outside a slice does not prevent momentum or decay from changing the rest of an active parameter tensor. An entirely unused parameter with a missing gradient is skipped, whereas a materialized zero gradient can still update it. The inspected PyTorch 1.7.0 implementation makes these distinctions explicit. [AdamW source](https://github.com/pytorch/pytorch/blob/v1.7.0/torch/optim/adamw.py). Use one declared policy consistently; coordinate masking adds counter storage and changes optimization relative to the release. A faithful release study must preserve its tensor state and zero-gradient lifecycle instead.

For an explicit tutorial schedule, set total successful updates $T$ and warmup updates $U<T$ from the intended training budget. Warm up linearly from $10^{-6}$ to the chosen peak during $U$ updates; afterward decay by half-cosine to $10^{-5}$ at update $T$. If a shorter budget cannot support the published warmup, choose $U$ with validation and record it; do not leave nearly the entire run in warmup. This update-based schedule is a teaching convention, not the release's epoch-indexed scheduler replay.

```text
TRAIN_SUPERNET(training_data, search_space, T, initialized_state):
    until successful_updates == T:
        retain a pre-attempt snapshot including data and random-generator state
        d,e = uniform_choice(depths),uniform_choice(widths)
        architecture = (d,e,[(uniform_choice(heads),uniform_choice(ratios)) for i in range(d)])
        broadcast architecture from one worker; draw one augmented image batch
        compute logits with SELECTED_FORWARD and per-example cross-entropies
        differentiate the unnormalized LOCAL SUM of those cross-entropies
            through all selected operations into shared coordinates
        SUM these gradients across workers; divide once by global example count
        candidate = copy(committed parameters, moments and coordinate counters)
        for coordinate j in the union of all slices read by this architecture:
            n = candidate.age[j] = old.age[j]+1
            m = candidate.m[j] = beta1*old.m[j]+(1-beta1)*gradient[j]
            v = candidate.v[j] = beta2*old.v[j]+(1-beta2)*gradient[j]^2
            candidate.weight[j] = old.weight[j] - rate * (
                (m/(1-beta1^n))/(sqrt(v/(1-beta2^n))+epsilon) + decay[j]*old.weight[j])
        verify finite loss, gradients, candidate parameters and optimizer state
        on failure: restore the snapshot and return FAILED plus last valid state
        commit candidate state; advance schedule and data/random states once
    return final shared parameters, optimizer state, clocks, transforms and space
```

Configure worker reduction as SUM. If an automatic reducer instead returns the mean over $P$ workers, multiply that returned gradient by $P$ before dividing by the actual global example count. Compute a logging mean separately from the global loss sum; do not differentiate that mean and apply the example division again. With one worker and per-example scalar gradients $1,3$, the loss-sum gradient is $4$, and the single division by two yields $2$. With worker one holding gradients $1,3$ and worker two holding $5$, the local sums are $4,5$, and the global mean is $(4+5)/3=3$; averaging the two local means would instead give $3.5$. These are algebraic traces, not executed tests. Both cases perform exactly one optimizer, moment/counter and schedule update. Microbatch accumulation also sums per-example losses across all participating microbatches before this same division.

There is no architecture gradient or teacher in the core method. Checkpoint model, masks/space conventions, optimizer groups, moments, counters, update clock, data cursor and all random generators. Same-schema resume restores all of them. A changed architecture domain or objective starts a documented new phase with fresh optimizer moments/counters and schedule. Failure handling is deliberately fail-stop; silently continuing with partially updated moments would not implement it.

### 5. Search, select, export and predict

Freeze the trained state and use deterministic evaluation transforms: resize the short image edge to $\lfloor256H/224\rfloor$ for square target side $H$, then center crop, normalize and run without stochastic depth. Candidate scores count correct predictions over unique selection examples; padded worker duplicates contribute zero weight. Prediction ties use the lowest class index. Cache scores by architecture, checkpoint fingerprint, transform and dataset manifest. Changing any of these invalidates the cache.

For Small, start with the paper's population 50, 20 evaluated generations and ten parents. Maintain the ten best valid candidates seen so far. Mutate depth with probability 0.2; truncate suffix choices when shrinking, and independently sample appended choices when growing. Mutate embedding width with probability 0.2 as an explicit tutorial choice. Independently resample each active layer's head count and ratio with probability 0.4 each. The release swaps the numerical defaults: `s_prob=0.4` controls depth/embedding, while `m_prob=0.2` controls heads/ratios. Record which convention is used.

For crossover, choose two parents with the same depth, then independently choose each head gene, ratio gene and embedding width from either parent. If no two distinct same-depth parents exist, replace that attempt with mutation. This avoids the release's finite retry followed by potentially mismatched tuple lengths. Reject invalid, duplicate or over-budget candidates before scoring. Use 25 mutation and 25 crossover slots, filling shortfalls with random legal candidates. An explicit finite attempt budget, such as 5,000 proposals per generation, prevents an impossible resource constraint from hanging forever; it is a tutorial control, not an accuracy parameter.

```text
SEARCH(frozen_supernet, space, selection_set, resource_bounds):
    archive = empty map
    population = propose up to 50 random legal candidates within attempt budget
    for generation in 1 through 20:
        evaluate each unseen valid population member on selection_set
        store score, actual resource count and architecture in archive
        if archive has no finite scored member: return NO_VALID_MODEL
        parents = best 10 archive members
        order by decreasing correct count, then smaller resource count,
            then lexicographic (depth, embedding, heads, ratios)
        if last generation: break
        # Portable proposal policy. Draw only from the recorded finite choices.
        new = []
        for each proposal up to the attempt limit and population limit:
            mutation: copy a parent; independently redraw each gene with its configured probability
                      if depth changes, truncate or draw new (head,ratio) suffix genes
            crossover: draw two same-depth parents; independently take each gene from either
            random: draw depth, width and per-layer genes as in TRAIN_SUPERNET
            append only unseen proposals whose actual resource count meets bounds
        population = new
        if no unseen candidate can be obtained within attempt budget: break
    winner = first member under the same archive ordering
    allocate independent compact arrays with winner's active dimensions
    copy patch rows, class/positions, all normalization vectors and classifier columns at width e
    for i < d: copy the three (W,b) views above, four relative tables, output projection [:e,:q],
               expansion [:floor(e*r_i),:e] and reduction [:e,:floor(e*r_i)] with matching biases
    compact_model = these arrays with identical operations and no inactive layers
    require evaluation logits match frozen winner on the same transformed examples
    return compact_model, winner, score provenance, search archive
```

Score failures are recorded as invalid, never as zero-error winners. A partially filled population may proceed; exhaustion returns the best evaluated candidate with its early-stop reason. If no feasible architecture exists or every evaluation fails, return no model. The historical release evaluates an additional population after its last top-list update; the tutorial stops after the declared number of evaluated generations.

Count the actual materialized model, including patch bias, classifier, normalization, class/absolute positions and relative tables. Parameters in a hypothetical largest supernet do not belong in the exported model's deployment size. A count constraint alone says nothing about measured latency.

For the tutorial's separate query/key/value storage, copy the selected row/column prefixes, biases, active layer parameters, selected positions, complete relative tables and classifier into standalone storage. Do not include optimizer state for inference. Use identical geometry, pooling and normalization. This preserves the selected supernet evaluation function, not the largest model's function.

For a released checkpoint with interleaved query/key/value weight storage, export each layer using its actual sampler: for attention width $q$, form weight rows $0,3,\ldots,3q-3$, then $1,4,\ldots,3q-2$, then $2,5,\ldots,3q-1$, with input columns $0:e$. Split that concatenation into the three maps. The released bias sampler instead takes the first $3q$ contiguous entries and splits them into three length-$q$ groups. Do not apply the weight permutation to the bias. This bias layout makes the coordinate's query/key/value role depend on the selected width; a universal canonical-bias conversion for all widths is not generally available. Export separately for the chosen configuration. Replacing this layout during training is a different parameter-sharing policy.

An error-revealing miniature with $q=2$ selects raw weight rows $(0,3)$, $(1,4)$, $(2,5)$ but bias pairs $(0,1)$, $(2,3)$, $(4,5)$. A contiguous six-row weight slice has the right shape and wrong semantics. Compare all evaluation logits of the selected supernet and compact model on identical inputs within a chosen numerical tolerance before accepting an implemented exporter; that comparison is specified, not executed here.

The deployment artifact contains compact weights, architecture, class mapping, transforms, numeric/position conventions and selection provenance. Produce probabilities with stable class softmax and a class index with the stated tie rule. An optional feature output is the final normalized patch mean, not the class token. Assess the frozen selected artifact once on the final set. Further fine-tuning requires new selection evidence and a separately identified artifact.

## Use and adapt the method

### Separate three meanings of a modification

Extracting a narrower/deeper-choice subnet already trained inside the space differs from altering a fixed pretrained classifier. The first has inherited shared-training exposure; the second may introduce untrained combinations. Neither guarantees preservation of a larger model. For every important change compare immediate outputs, the changed structure under an unchanged recipe, and the changed structure with targeted retuning under a fixed total budget. If the latter improves, training compatibility contributed; failure alone does not uniquely identify insufficient capacity.

### Change width, attention heads, ratios or depth inside the trained space

Select and export existing slices; create no new random parameters. Narrowing embedding width also changes every Layer Normalization statistic, classifier input and position vector. Reducing heads at fixed width 64 removes information routes and output-projection columns; it is not mere repartitioning. Reducing a feed-forward ratio deletes hidden nonlinear units. Reducing depth removes complete suffix blocks; it cannot select arbitrary internal layers without changing the search definition.

If recovery training is used, begin from the compact inherited artifact with fresh moments, counters and a new schedule; train all retained parameters. Their first task gradients follow the retained computation and need not resemble the supernet's aggregated history. Preserve the inference function at conversion by changing no numerical conventions. Compare no recovery, unchanged per-step recipe and a validation-selected lower peak/shorter recovery schedule. Keep a fixed recovery budget and select actual saved weights, not merely the epoch's recorded metric. Smaller models may need less regularization, but treat this as a comparison, not a rule. Separate training loss, validation loss, subgroup errors and update-to-weight norms to distinguish optimization symptoms from lost useful routes.

### Extend attention width, hidden width or depth beyond a fixed checkpoint

At fixed embedding width, widening a feed-forward hidden layer can initially preserve its output: copy old $W_1,b_1,W_2$ and output bias; initialize additional $W_1$ rows independently with the stated normal rule and their biases to zero; initialize the corresponding additional $W_2$ columns to zero. Old columns remain unchanged. New hidden features are usually nonzero; their output columns receive gradients on the first step, while new input rows initially have zero task gradient and begin receiving it after those output columns move. Decay can still affect nonzero new input weights. Zeroing both sides would prevent this useful activation path.

Similarly, append independently initialized complete 64-dimensional query/key/value heads, copy old heads and relative tables, and append zero columns to $W_O$. Existing head softmaxes are unchanged, so the output initially matches. New output columns learn first; new query/key/value parameters receive task gradients after those columns become nonzero. This claim assumes the canonical separated layout; first export a released checkpoint to a fixed canonical model. Extending its raw width-dependent bias layout directly can reassign old biases and break preservation.

For extra depth, append a pre-normalized block whose query/key/value and first feed-forward maps are random, whose attention output and second feed-forward weights/biases are zero, and whose normalization scales/offsets are one/zero. Both branches initially return zero, so the entire block is an identity map in evaluation. Output matrices learn on the first step, upstream branch parameters later. Existing final normalization and pooling stay after the new block. Do not zero the new block's normalization scales as well. Independent initialization breaks new-unit symmetry; exact duplicates can remain redundant.

These conversions initialize a fixed model, not a validated larger supernet. Reset optimizer state and the phase clock; use separate retained/new parameter groups, initially with equal learning-rate multipliers. Select the peak learning rate using stability and validation at the larger compute cost; inspect branch-output and gradient scales, then consider a longer warmup or a lower peak if updates spike. Increase a new-group multiplier only when its updates are persistently too small without worsening retained features. Enlarging a supernet requires allocating all new domains, training their combinations and discarding old search scores. Widening embedding width has no simple preservation claim because Layer Normalization mixes coordinates; use fresh wider construction or an explicitly derived normalization conversion, not zero padding as a claimed identity.

### Change image resolution or transfer to another target

At the same patch size, keep patch weights and attention/head parameters. Interpolate only patch absolute-position vectors on their old two-dimensional grid to the new grid with bicubic interpolation and `align_corners=False`; retain the class position separately. Compute relative row/column offsets from the actual new grid width, not the square root of token count. Retaining clipping radius 14 aliases farther separations; increasing it requires copying every old offset's vector into its shifted new index, initializing added offsets from the nearest old boundary vector, and retaining special index zero. Old-grid behavior is preserved by this table remapping, while interpolation and changed inputs do not preserve full image outputs.

New offset entries can receive different gradients because different pairs use them. Reset moments/counters for a new training phase, re-evaluate the memory budget and shorten microbatches if needed; accumulate loss sums with one division by the full example count. Draw one architecture per accumulated update so the larger batch does not silently become an average over multiple architectures. Warmup and decay use optimizer updates rather than microbatches. Restore new positional information through training before interpreting a score decline as lost architecture capacity.

For another classification task, retain the backbone and replace the classifier with independently initialized rows for the new classes, zero biases and a fixed new label mapping. Use either frozen-backbone head training or joint fine-tuning as separate choices. A random nonzero classifier transmits backbone gradients immediately during joint training; a zero matrix delays that path. Head-only training leaves all backbone parameters and state frozen. On unfreezing, create fresh backbone moments/counters and an explicit phase schedule; do not restart only one parameter group's clock by accident. Select old/new learning-rate multipliers on the new selection set rather than prescribing a universal ratio.

For single-channel medical images, one concrete checkpoint reuse route first defines the reference as replication of the same normalized scalar channel into three identical channels. Sum the three patch-kernel channel slices and retain the bias to reproduce that reference exactly at projection. This does not reproduce independently RGB-normalized inputs unless their affine normalization is folded into weights and bias. Use patient-level splits and target-preserving crops; a random crop that removes the diagnostic region changes supervision validity. The backbone, search procedure and final class output remain defined, but inherited natural-image rankings are unverified.

A spectrogram is another valid grid mapping only when patch geometry represents time/frequency resolution and augmentation preserves its labels. Horizontal image flips or vertical translations may be invalid there; replace them with declared signal-valid transforms and retrain/re-rank. An unordered graph is an invalid direct mapping to raster positions: arbitrary node ordering creates spurious distances, and global averaging alone does not fix them. Graph conversion needs an explicit permutation-compatible relation encoder and graph objective, so it is excluded from this image-method implementation rather than advertised as ready transfer. Dense detection likewise needs a separate output and assignment method; image classification scores cannot stand in for detector quality.

### Optional fixed-model distillation

The paper reports a further hard-label teacher variant; it is not necessary for shared training. A concrete tutorial version freezes an identified teacher in evaluation mode, sends it the same augmented images as the student, obtains its highest-probability class with the fixed tie rule, and averages ordinary student soft-target cross-entropy and hard-teacher cross-entropy with equal weights. Stop gradients into the teacher; update only student parameters. Keep the original target and teacher class mapping aligned. Export only the student. Teacher compute belongs in training cost, and a teacher with incompatible classes is not usable without a new target mapping. This defined variant does not claim exact reproduction of the release's label-smoothed teacher loss or every reported distillation score.

## Specific limitations and implementable improvements

### Shared exposure and incompatible learning objectives

Prefix coordinates and shallow layers are sampled more often than outer coordinates and deep layers. Sharing also requires one weight to serve multiple contexts, whose gradients may conflict. These are operational restrictions, not merely missing experiments. A concrete alternative is coverage training with three passes on the same batch: the smallest architecture, the largest architecture and one ordinary random sample. Average the three losses, sum their gradients into shared storage, then perform one optimizer update on the union of their selected coordinates. Advance optimizer and schedule clocks once, not three times. All parameters retain their initialization or copied state at a documented phase boundary; introduce no new model weights.

```text
for each training update:
    draw one data batch and one random architecture
    evaluate smallest, largest and random architectures separately
    local_loss = (loss_sum_small + loss_sum_large + loss_sum_random) / 3
    backpropagate local_loss into shared coordinates
    SUM gradients across workers and divide once by global image count
    commit one checked optimizer update on the union of selected coordinates
```

This changes the training distribution and costs three forwards/backwards; it is a known sandwich-style remedy, not a claimed novel invention. BigNAS is the nearest precedent, and AutoFormer's supplementary comparison cautions that a bundled sandwich/distillation recipe did not transfer automatically. Compare three random passes at the same cost, the three-pass coverage variant without a teacher, and any added distillation separately. Keep gradient averaging and learning-rate clock identical. Reject coverage training if outer-coordinate exposure improves but selected export accuracy or its cost tradeoff worsens. Do not infer success from training loss alone.

### Parameter budgets do not enforce deployment constraints

Add actual target-device feasibility to the candidate gate. Materialize a candidate, compile or prepare it under a fixed runtime, input shape, batch size and precision, warm it up, synchronize the device, measure repeated completed forwards, and compare a declared latency statistic and peak-memory measurement with limits. Cache by architecture and runtime/device configuration, not architecture alone. First apply a cheap parameter bound, then measure candidates before accepting them. Reject failed measurements; never replace them by zero cost. Preserve a held-out set of device measurements if fitting a latency predictor and remeasure finalists. This adds no trained model parameters, but consumes deployment hardware time and may select a different architecture. HAT is a direct predecessor for this principle. Without the target device or trusted measurements, latency-constrained selection remains pending; parameter-constrained search remains implementable.

### A shared score can optimize the wrong final artifact

Direct inheritance is appropriate when the exported shared weights are the intended product. If deployment instead allows substantial recovery or fresh training, a shared-weight winner may not be the best final architecture. A concrete alternative retains the leading feasible candidates plus a predefined random control set, initializes a fresh optimizer for each inherited model, gives each the same recovery budget and schedule-selection allowance, and selects by their actual recovered selection scores. Preserve the exact winning checkpoint. Compare the original inherited winner given the same recovery resources. This increases cost and selection exposure; maintain a separate final assessment set. TangleNAS is a relevant known alternative for learning architecture preferences, but its weight-superposition relaxation is a separate method and cannot be inserted as an undefined “differentiable search” step here.

### Search-space restrictions and complete cost

The space cannot choose arbitrary attention patterns, patch sizes, convolutional stems or internal layer deletions. Enlarging it to heterogeneous operations needs explicit interfaces, independent or deliberately shared parameter ownership, fair sampling and corresponding training; overlapping tensor shapes alone do not justify entangling convolution with attention. The current report supplies complete changes for dimensions within homogeneous operations, not a generic hybrid-search implementation.

For one selected layer, dominant multiply-accumulate work is approximately $4Leq_i+2L^2q_i+2Lem_i$, before relative-position computations and normalization. Relative key/value contractions add work of order $L^2q_i$ and potentially pairwise lookup storage. Training also stores activations/attention, gradients, full shared parameters and optimizer moments/counters; one active subnet does not make persistent optimizer storage the size of that subnet. Selection costs every evaluated example for every scored architecture; repeated generations, invalid proposals and optional recovery add separate work. Final inference stores only the compact model, its temporary activations and transforms. Account for class/position/relative tensors and calibration state if subsequently added. Record multiply-accumulate conventions instead of equating this expression with a release's FLOP helper or measured wall time.

## Remaining gaps, sources and review

The inspected release is [`microsoft/Cream`, commit `4a13c4091e78f9abd2160e7e01c02e48c1cf8fb9`, AutoFormer](https://github.com/microsoft/Cream/tree/4a13c4091e78f9abd2160e7e01c02e48c1cf8fb9/AutoFormer). This is a later pinned repository state, not evidence of the exact experimental commit. Important inspected files are `supernet_transformer.py`, the five model modules, `supernet_engine.py`, `supernet_train.py`, `evolution.py`, the three supernet configurations, `datasets.py` and `subImageNet.py`. Their locations, hashes and inspection coverage are recorded separately. No checkpoint was downloaded or executed.

Historical search split identifiers, the supplied paper's contradictory validation count, Tiny/Base search variants, exact historical library configuration and augmentation/scheduler replay remain qualified. The tutorial's separate query/key/value storage, coordinate-masked optimizer, deterministic failure/tie behavior, disjoint selection data and simplified augmentation are explicit engineering choices. They resolve implementation decisions without pretending to recover historical results. Known primary alternatives were inspected only for the questions and passages recorded; this is not an exhaustive neural architecture search survey.

Document acceptance, successful implementation and measured benefit remain separate.
