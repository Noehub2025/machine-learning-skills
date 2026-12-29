# Method study: Momentum Contrast

## Conclusion and scope

Momentum Contrast (MoCo) makes a contrastive dictionary larger than the current training batch. It stores detached representations from recent batches in a queue and encodes new keys with a slowly updated copy of the trainable encoder. The implementable contribution is this combination of feature storage, encoder updates and positive-pair alignment. Neither instance discrimination nor a contrastive softmax was introduced by MoCo.

Use this report when representation learning needs many comparison examples but cannot retain their encoder activations in one batch. The queue still costs memory and similarity computation; stale features, false negatives and inappropriate augmentations remain real limitations. Export the query encoder before its contrastive projection. Good pretext accuracy alone is insufficient evidence of useful features.

The supplied manuscript is He et al., *Momentum Contrast for Unsupervised Visual Representation Learning*, CVPR 2020, arXiv:1911.05722v3, dated March 23, 2020, 12 pages including Appendix A and references. This report teaches its ImageNet MoCo v1 method, reconciled with a pinned 2020 author release. Later MoCo v2 results and explicit tutorial choices are labeled separately. There was no model execution or training.

## Method coverage

| Component | Treatment and reason |
| --- | --- |
| Instance discrimination, queue and momentum encoder | Complete loss, initialization, update ordering, distributed alignment, state and output. |
| Shuffle batch normalization | Explain the information leak, exact permutation reversal, normalization participants and limitations. |
| ResNet-50 and image transformations | Necessary inherited structure and numerical input contract; distinguish a selected library specification from an unrecorded historical environment. |
| Pretraining, frozen linear evaluation and supervised adaptation | Full procedures, selection, failure handling and returned model. |
| Queue/head/batch changes and non-image transfer | Concrete operations, initialization, first learning signals and coupled training decisions. |
| Published detection, segmentation and other transfers | Preserve conditions and negative results. Reimplementing Faster R-CNN, Mask R-CNN and every downstream benchmark is excluded: these are inherited evaluation systems, not missing MoCo operations. |
| ImageNet and Instagram scales, wider backbones | Interpret their resource and data conditions; no access to the private Instagram collection is assumed. |

## Construction and development

Earlier non-parametric instance discrimination stored a representation for each training image and refreshed entries when visited. Current-batch methods instead encode current examples and differentiate through their features. These are distinct predecessors: MoCo limits the stored dictionary to recent keys and changes how the key-producing network evolves. The saved [SimCLR study](simclr-2020-contrastive-visual-learning.md) and its source inspection establish this bounded history from [Wu et al., §§3.1–3.3](https://arxiv.org/pdf/1805.01978v1) and [Ye et al., §§3.2–3.4](https://arxiv.org/pdf/1904.03436v1); their losses are not interchangeable.

Starting from an ordinary positive-versus-negatives softmax, make four changes:

1. Compute a query from one view and a positive key from a separately augmented view of the same image.
2. Replace current-batch negatives with saved feature vectors. Do not re-encode every negative or retain its computation graph.
3. Copy the query network initially, then update key-network parameters by exponential moving average. Stop gradients through keys.
4. Remove the oldest queue entries as new keys arrive. When using local batch normalization, shuffle key images across normalization groups and restore their original order before pairing.

MoCo v2 subsequently adds a two-layer projection and stronger augmentation. Its temperature sweep matters: adding the projection at temperature $0.07$ gives $62.9\%$ ImageNet linear accuracy versus $60.6\%$; selecting $0.2$ gives $66.2\%$. The complete 200-epoch recipe reaches $67.5\%$, whereas $71.1\%$ uses 800 epochs. Do not attribute that full difference solely to the head. Its augmentation-only variant also improves detection more than the head-only variant despite lower linear accuracy. [R1, §3 and Tables 1–2](https://arxiv.org/pdf/2003.04297)

## What the diagrams establish

All locations below refer to the supplied PDF, with one-based pages.

| Visual | Reading and implementation consequence |
| --- | --- |
| Figure 1, p.1 | Keys pass through a moving encoder into a queue while the query follows a separate path. Figure 2, rather than Figure 1, supplies the explicit backward-gradient arrows. The queue contains features, not a batch of raw images awaiting a joint backward pass. |
| Figure 2, p.3 | End-to-end, memory-bank and MoCo diagrams differ in both dictionary refresh and gradient paths. Replacing just the storage container does not reconstruct the method. |
| Algorithm 1, p.4 | Query/key forward computation precedes query optimization, momentum update and enqueue. Normalization is omitted in the sketch but required by the surrounding text. |
| Figure 3, p.5 | The horizontal axis is logarithmic dictionary size; end-to-end points cover a smaller range. Large-batch learning-rate adjustments and slightly different negative counts limit a pure size-only interpretation. |
| Table 1 and embedded parameter plot, p.6 | Wider encoders improve linear scores with more parameters. The axis counts exported encoder parameters, not both training networks, queue and optimizer state. |
| Tables 2–6, pp.6–8 | Detection configuration, training length and metric affect the comparison. A gain in average precision does not imply a gain at every intersection-over-union threshold. |
| Appendix tables, p.9; Table A.1, p.10 | Include weaker transfer outcomes and longer detector training. Pretraining is not uniformly superior across tasks. |
| Figure A.1, p.10 | Without shuffling, contrastive recognition becomes almost perfect while the nearest-neighbor monitor deteriorates. The solid curves are not the frozen linear-classifier benchmark. |

## Evidence and possible causes

**Observed in the supplied paper.** With the stated ResNet-50 ImageNet recipe, increasing the MoCo dictionary from 256 to 65,536 raises linear top-1 accuracy from $54.7\%$ to $60.6\%$ (Figure 3). The memory-bank comparison also changes its earlier noise-contrastive objective to InfoNCE; its improved baseline cannot all be credited to MoCo. The momentum sweep uses a queue of 4,096, not the default 65,536: zero momentum fails in that setup; values $0.9,0.99,0.999,0.9999$ produce $55.2\%,57.8\%,59.0\%,58.9\%$. This supports a useful moving teacher under those conditions, not a universal optimum or a theorem that a fixed teacher must fail.

For VOC detection with the C4 backbone and the matched fine-tuning recipe, ImageNet MoCo achieves average precision $55.9$ versus $53.5$ for supervised pretraining, and average precision at an intersection-over-union threshold of $0.5$ is $81.5$ versus $81.3$. The separate dilated-C5 configuration gives overall average precision $54.6$ versus $54.0$, but threshold-$0.5$ average precision $81.1$ versus $81.4$ (Table 2, five trials for each configuration). Keep these two backbone comparisons separate. Fine-tuning normalization and schedule are part of the comparison. Table 3 shows other contrastive pretraining methods also benefit under this evaluation setup. Gains therefore do not isolate the queue as the sole cause of detection transfer.

The Instagram source has about 940 million images selected using roughly 1,500 ImageNet-related hashtags. It is unlabeled for this training objective, but not an arbitrary uncurated sample of the web. Its scale and collection rule confound attributing improvements entirely to MoCo. Transfer is not uniformly better: VOC semantic segmentation is $72.5$ mean intersection over union for ImageNet MoCo and $73.6$ for Instagram MoCo, versus $74.4$ for supervised pretraining. Appendix LVIS and iNaturalist results also contain losses. The longer COCO schedules in Table A.1 help scratch training substantially without removing every pretraining gain.

**Author interpretation.** Large dictionaries better cover the representation space; a slowly changing encoder makes historical keys comparable. These are plausible mechanisms, not uniquely identified causes.

**Alternative evidence.** Zhang et al. split the InfoNCE query gradient into an unnormalized vector term and an example-dependent scalar weight. The scalar weight scales the gradient, but the vector also changes its length; this is not an isolated direction-versus-magnitude experiment. Their MoCo v2 experiments find different queue-size and freshness requirements for these factors; the principal dictionary ablations are CIFAR-100, 200 epochs. This provides an optimization-based explanation alongside coverage and emphasizes positive-to-negative encoder consistency. Their dual-temperature and dictionary-free variants are changed algorithms, not evidence that deleting the queue from this report's unchanged recipe is safe. [R2, §§4–5, Figure 2 and Tables 1–3](https://ar5iv.labs.arxiv.org/html/2203.17248)

**Engineering deduction.** For one query, let $p_+$ and $p_j$ be softmax probabilities of its positive and queued negatives. Before differentiating through normalization,

$$
\nabla_q\ell=\frac{1}{\tau}\left[(p_+-1)k^+ + \sum_{j=1}^{K}p_j u_j\right].
$$

Thus queue composition and temperature change both which negatives dominate and how much each query learns. A useful diagnostic records positive probability, negative probability concentration, feature norms and key age, not just loss. When comparing queue sizes, hold image exposures and augmentation fixed, then separately allow equal-budget temperature/learning-rate selection. Distinguish changed objective, changed optimization and changed resource expenditure; none of these comparisons alone proves a unique mechanism.

## Implement the method

### Inputs, encoder and views

Let the global batch contain $N$ source images and their stable identifiers. Each image yields two independent views. The base method uses identifiers only to keep its positive pair aligned; it does not filter same-identity or same-class entries already in the queue. Require a positive integer queue size $K$, feature dimension $d$, temperature $\tau>0$ and momentum $0\leq m<1$. The reference settings are $N=256$, $K=65{,}536$, $d=128$, $\tau=0.07$ and $m=0.999$.

The query network is a ResNet-50 encoder $f_\theta$ followed by a linear projection $g_\theta$; the key network has identical structure with parameters $\xi$. The encoder exports a 2,048-dimensional globally pooled vector. The contrastive projection returns $d$ coordinates. There is no predictor, projection-head batch normalization, or output activation in v1.

For a concrete inherited backbone, use the inspected Torchvision v0.5.0 convention: a $7\times7$ convolution, 64 channels, stride 2, symmetric padding 3; batch normalization and rectified linear activation; a $3\times3$ max pool, stride 2, padding 1. Four bottleneck stages contain 3, 4, 6 and 3 blocks, internal widths 64, 128, 256 and 512, and output widths four times larger. Each block applies $1\times1$, $3\times3$, $1\times1$ convolutions with normalization after each, activation after the first two and after adding the shortcut. First blocks of stages two through four put stride 2 in the $3\times3$ convolution and shortcut projection. Use a projected shortcut whenever resolution or channels change. Convolutions, including shortcut projections, have no bias; the contrastive linear projection has bias. Global spatial averaging follows the last stage. Symmetric padding, stride placement and the post-add activation are part of this specified variant. [L1](https://github.com/pytorch/vision/blob/v0.5.0/torchvision/models/resnet.py)

Initialize convolution weights independently from a zero-mean normal distribution with variance $2/\mathrm{fan\_out}$, where the ungrouped convolution fan-out is its output-channel count times its kernel height times its kernel width. Initialize normalization scale and offset to one and zero, running means to zero, running variances to one, and batch counters to zero. Initialize each linear weight and bias uniformly on $[-1/\sqrt{a},1/\sqrt{a}]$, where $a$ is its input width; this is an explicit conventional linear-layer choice. Copy all query parameters **and initial normalization buffers** into the key network. Key parameters never receive optimizer gradients. Copying rather than independently initializing is essential to the starting state taught here.

For the base photographic input contract, decode to three-channel, unsigned 8-bit RGB. Do not feed byte magnitudes into normalization intended for unit-range tensors. The author release uses PIL-domain transforms, then converts to channel-first floating values by dividing by 255 once, and subtracts channel means $(0.485,0.456,0.406)$ and divides by standard deviations $(0.229,0.224,0.225)$. Other input types require an explicit conversion, not an implicit rescale guess. [C1, `main_moco.py`](https://github.com/facebookresearch/moco/blob/87e36d39aa7aa93be45ba2cb8be93c60adfb0bd3/main_moco.py)

Generate each v1 view in this order:

1. Attempt up to ten crops. Sample area fraction uniformly from $[0.2,1]$, aspect ratio log-uniformly from $[3/4,4/3]$, round the resulting width and height, and choose a uniformly valid integer origin. If none fits, use a centered crop constrained to this aspect-ratio range. Resize to $224\times224$ with bilinear interpolation.
2. With probability $0.2$, convert to grayscale and replicate into three channels.
3. Always apply color jitter in a newly shuffled operation order: brightness, contrast and saturation factors are independently uniform on $[0.6,1.4]$; hue shift is uniform on $[-0.4,0.4]$. In this PIL convention, brightness scales intensity; contrast blends against the image's grayscale mean; saturation blends against the grayscale image; hue rotates the hue channel. Preserve PIL clipping and integer conversion if matching this chosen path. Saturation here is not TensorFlow's HSV saturation multiplier.
4. Flip horizontally with probability $0.5$, then convert and normalize as above.

The precise crop fallback, rounding and PIL behavior come from an inspected library version, not a verified historical environment lock. Record the chosen library version with an implementation. [L2, `RandomResizedCrop` and `ColorJitter`](https://github.com/pytorch/vision/blob/v0.5.0/torchvision/transforms/transforms.py), [L3, color transforms](https://github.com/pytorch/vision/blob/v0.5.0/torchvision/transforms/functional.py)

### Loss, normalization and mutable state

Normalize each projection vector with $\operatorname{unit}(z)=z/\max(\lVert z\rVert_2,\epsilon)$, choosing $\epsilon=10^{-12}$ in this tutorial. This is a **norm** floor, not a squared-norm floor. Below the floor the output is not unit length; count such rows and reject persistent degeneration rather than claiming a cosine interpretation there. Compute normalization, similarities and log-sum-exp in at least float32.

Write the queue as $U\in\mathbb R^{K\times d}$, with rows $u_j$, and its next overwrite position as $r$. Initialize rows from independent standard Gaussian samples and normalize them; initialize $r=0$. This follows the release's initially full random dictionary. Do not silently replace it with an empty queue: a positive-only denominator has zero contrastive loss and zero task gradient. A valid-count warm-start is a different recipe.

For each source image, set $q_i=\operatorname{unit}(g_\theta(f_\theta(v_i)))$ and $k_i=\operatorname{unit}(g_\xi(f_\xi(w_i)))$. Use the **old** queue:

$$
\ell_i=-\frac{q_i^\top k_i}{\tau}+\log\left[\exp(q_i^\top k_i/\tau)+\sum_{j=1}^{K}\exp(q_i^\top u_j/\tau)\right],\qquad
L=\frac{1}{N}\sum_{i=1}^{N}\ell_i.
$$

There are $K+1$ logits per query. The positive is column zero. Other keys from the current batch are not negatives in this v1 objective. All keys and queue entries are stopped; only queries and their upstream parameters receive gradients. With equal local batches, average the local mean gradients across workers to obtain the global mean. Unequal groups require sample-count weighting and a matching shuffle protocol; the taught reference uses equal full groups.

Batch normalization has both learned affine parameters and running statistics. In pretraining, both encoders use training-mode local group statistics. The key affine parameters follow the exponential average, but its running statistics come from its own key forwards; they are not the exponential average of query buffers. For this reference, use batch variance for normalization, the corresponding sample-variance correction for the running variance, buffer update coefficient $0.1$, and denominator offset $10^{-5}$. Require more than one value per channel in each normalization reduction. The reduction includes spatial positions, so the batch-size-one prohibition of a projection head with one-dimensional batch normalization does not transfer automatically to MoCo's linear head.

### Shuffle and restore correspondence

Partition the global batch into $G\geq2$ equal local normalization groups. Query images retain the original group assignment. Gather key images in fixed group order; draw one shared permutation $\pi$ of their global indices; split the permuted images back into equal groups; run the key network separately within those groups. Gather encoded keys in this shuffled order and index by $\pi^{-1}$ to restore original source-image order before positive dot products and queue insertion.

For original identifiers $(a,b,c,d)$ and permutation $(2,0,3,1)$, the key groups receive $(c,a)$ and $(d,b)$. Gathered features are in that order; inverse indices $(1,3,0,2)$ restore $(a,b,c,d)$. Applying the forward permutation twice is wrong. An independently drawn permutation on each worker is also wrong. A random shuffle reduces shared group-statistics cues; it does not guarantee that every pair lands in a different group on every update. Shuffling inside a single globally normalized batch leaves its statistics unchanged and supplies no such protection.

The public distributed wrapper may broadcast rank-zero buffers before forward computation. To make the tutorial explicit, synchronize each encoder's running buffers from group zero at the start of every logical update, then let local query/key forwards update their own buffers; save group-zero buffers as the canonical inference buffers. Do not synchronize the current normalization reductions globally. On one device, separate sequential logical groups can implement the same participant rule; concatenating them into one normalization call cannot. This is a functional specification, not a throughput claim.

### One complete update

This pseudocode uses **paper-phase state**: the key parameters at update start are already ready to encode that update's keys. Define $v$ as query optimizer momentum and initialize it to zero. Gradients include ordinary coupled weight decay on all trainable query parameters, including normalization affine terms and biases, as in the inspected release. There is no key optimizer, gradient clipping or warmup in the base recipe.

```text
initialize query parameters and buffers; copy them to key network
initialize normalized random queue, pointer, zero query momentum, step and epoch
for each prescribed full source batch:
    snapshot all mutable state and random-generator/sampler state
    synchronize canonical normalization buffers as specified
    make two independently randomized views per source identifier
    old_dictionary = immutable queue snapshot
    unit(z) = z / max(norm2(z), 1e-12) per row; count sub-floor projections
    queries = concatenate_in_rank_order(unit(query_net(query_views[r],local_BN)) for r in ranks)
    with no gradients:
        source_order = all_gather_key_images_in_rank_order()
        pi = broadcast_one_permutation_of_range(N); group_size = N / count(ranks)
        require N divisible by count(ranks)
        for r in ranks:
            slots = range(r*group_size,(r+1)*group_size)
            local[r] = unit(key_net(source_order[pi[slots]], local_BN))
        shuffled = all_gather_in_rank_order(local)
        for j in range(N): keys[pi[j]] = shuffled[j]   # restored original source order
    logits = [rowwise query/positive dots, queries times old_dictionary transpose]
    loss = mean stable cross_entropy(logits / temperature, target_column=0)
    differentiate only query parameters; aggregate a global mean gradient
    for every query parameter:
        total_gradient = task_gradient + weight_decay * parameter
        candidate_velocity = momentum * old_velocity + total_gradient
        candidate_query = old_query - learning_rate * candidate_velocity
        candidate_key = teacher_momentum * old_key
                        + (1 - teacher_momentum) * candidate_query
    require 1 <= N <= K and 0 <= pointer < K
    candidate_queue = copy(old_dictionary)
    for i in range(N): candidate_queue[(pointer+i) mod K,:] = keys[i,:]
    candidate_pointer = (pointer+N) mod K
    check loss, keys, queries, gradients, parameters, velocities and all buffers
    check queue finiteness, row-norm contract, pointer range and shared ordering
    if any check fails:
        restore the complete snapshot; return failed status and last valid recovery state
    otherwise commit every candidate and advance the optimizer clock once
require completed all planned updates
return completed status and query encoder before projection, with canonical inference buffers
```

The checks and atomic commit are tutorial safeguards. The release does not implement this failure protocol. Failed attempts do not advance the teacher, queue, schedule, buffer counters or random-state cursor here. Do not silently keep trying the same failing update; change a declared setting in a new run. Activation recomputation must reproduce saved random choices and must not repeat normalization-buffer, queue or teacher writes. Accumulating microbatch gradients is not equivalent to enlarging the normalization groups. Keep one old dictionary and one teacher phase for a logical accumulated update; enqueue its keys only once at commit.

The author code instead performs teacher averaging **before** the key forward, using the current query parameters, and enqueues inside the forward before query backward. Its detached queue **clone** preserves the old negatives for query gradients. Under one forward per optimizer update, constant momentum, copied initialization and no failed steps, the key sequence agrees with paper-phase state after reindexing. At a release checkpoint saved after query optimization, the next teacher averaging has not happened; to convert it to the paper phase, apply that one pending average once, record the converted phase, and do not average again before encoding. Buffers are not included in that parameter conversion. Repeated evaluation forwards through the training wrapper or skipped optimizer steps break this correspondence. [C1, `builder.py`](https://github.com/facebookresearch/moco/blob/87e36d39aa7aa93be45ba2cb8be93c60adfb0bd3/moco/builder.py)

```text
resume_for_paper_phase(checkpoint):
    require checkpoint saved after a completed query optimizer step
    restore query, key, their respective buffers, queue, pointer, optimizer and cursors
    if checkpoint.teacher_phase == release_average_pending:
        key = momentum_teacher*key + (1-momentum_teacher)*query  # parameter tensors only
    else: require checkpoint.teacher_phase == paper_ready
    teacher_phase = paper_ready
    return restored state with converted key and phase
```

For capacity three, start pointer 2 and restored keys $[a,b]$, write $a$ at 2, $b$ at 0 and leave the pointer at 1. The public implementation requires queue divisibility, computes the pending average just before its forward, and stores a transposed dictionary. [C1 at 87e36d3, `_batch_shuffle_ddp`, `_batch_unshuffle_ddp`, `_momentum_update_key_encoder` and `_dequeue_and_enqueue`](https://github.com/facebookresearch/moco/blob/87e36d39aa7aa93be45ba2cb8be93c60adfb0bd3/moco/builder.py)

### Queue boundaries and checkpoint contract

The release asserts that queue size is divisible by global batch size and writes contiguous blocks. For a general ring implementation, require $1\leq N\leq K$ and insert row $i$ at $(r+i)\bmod K$; set the new pointer to $(r+N)\bmod K$. For $K=5$, $N=3$ and $r=4$, write positions 4, 0 and 1, then return pointer 2. All three losses must have read the old five rows. A query's current positive must not enter its own negative set through an early queue write.

Save both parameter sets, both normalization-buffer sets, queue, pointer, optimizer momentum, epoch/update counters, teacher phase, configuration, data order, random states and any sampler cursor. The release's epoch checkpoint saves model and optimizer state but does not establish exact random-stream resumption. Changing world size or normalization grouping changes the computation even if tensor shapes load successfully. A deployment artifact contains only the query encoder, preprocessing specification and any fitted task head; the queue and teacher are training state.

### Published training and complete evaluation

The ImageNet reference trains for 200 epochs with stochastic gradient descent, momentum $0.9$, weight decay $10^{-4}$ and initial learning rate $0.03$ at global batch 256. Multiply learning rate by $0.1$ at epochs 120 and 160. The Instagram run instead uses batch 1,024, initial rate $0.12$, 1.25 million updates and a factor $0.9$ decay every 62,500 updates. They are separate schedules. Historical hardware times are not predictions for another device. The tutorial shuffles distinct training identifiers each epoch and drops an incomplete global batch; the release's distributed sampler can pad its partitions with duplicate identifiers before local dropping, which should be recorded when reproducing its data order.

For frozen evaluation, load only the query backbone and its buffers. Create a class-count linear layer on the unnormalized 2,048-dimensional pooled features, initialize its weights independently from a zero-mean normal distribution with standard deviation $0.01$ and its bias to zero, and initialize a fresh optimizer with zero momentum buffers. For each labeled training example, compute class logits from the fixed pooled feature and minimize mean multiclass cross-entropy against its true class index. Optimize only the head; the contrastive projection, positive-column target and queue play no role. Require valid class indices in a recorded class list with at least two classes. Keep the backbone in evaluation mode during both fitting and prediction: freezing parameters alone still permits batch-normalization buffer changes. The author release trains this head for 100 epochs, batch 256, learning rate 30, momentum $0.9$, no weight decay, with tenfold learning-rate drops at epochs 60 and 80. Training uses random resized crops with area fraction $[0.08,1]$ and horizontal flips; evaluation resizes the shorter side to 256, then center-crops $224\times224$. Both use the same RGB conversion and channel normalization. [C2, `main_lincls.py`](https://github.com/facebookresearch/moco/blob/87e36d39aa7aa93be45ba2cb8be93c60adfb0bd3/main_lincls.py)

Evaluate the frozen classifier after every completed epoch; these checkpoints form the candidate set for the selection rule below. A sensor probe inherits this supervised loss, head initialization, fresh optimizer and evaluation cadence, but uses the sensor input contract.

For a new task, define training, validation and final evaluation partitions by independent entity before fitting transforms or selecting configurations. The original ImageNet validation reporting does not establish this extra holdout protocol. Use mean validation top-1 accuracy for classification, choose earlier checkpoints on exact ties and then the lower predeclared configuration identifier across tied runs. Keep the final evaluation partition untouched until selection ends. A finite run with no improvement can return its best valid checkpoint; a nonfinite run is rejected under this tutorial's failure rule. If no run yields a valid checkpoint, return a failure record rather than the random initial head. Return preprocessing, class order, backbone, head and selection record. Inference is deterministic preprocessing, encoder, linear logits and softmax or class argmax; break equal-logit class ties by recorded class order.

## Use and adapt the method

### Decide what the two views are allowed to forget

For natural-image category recognition, crop and color invariance can be useful. For defect location, crop removal of a tiny fault can convert a positive pair into different target states. For color-coded material classes, aggressive hue invariance can erase the label. Use recorded object identifiers for repeated captures when they denote the same relevant state; a shared device identifier across healthy and faulty periods is not a valid positive identity. Neither tensor-shape compatibility nor temporal proximity settles this mapping.

Keep four questions separate: whether converted weights preserve the current function, whether the old training recipe works unchanged, whether targeted retuning works within a fixed budget, and whether the resulting representation helps the downstream task. For each change below, compare the original recipe, the change with its inherited recipe, and the change with the declared retuning budget; give the baseline the same search effort when judging benefit. Failure after a finite search is not proof of a specific capacity limitation.

### Change queue size, batch size or update frequency

Changing only $K$ leaves the exported encoder function unchanged at conversion but changes its next gradient. A smaller queue can retain the newest entries in chronological order; a larger queue cannot invent historical features. Choose either normalized random fillers, explicitly flagged until replaced, or a fresh queue at a new training stage. Record this choice. Reset the pointer to the resulting chronological layout, preserve the encoder/optimizer when only storage changes, and preserve or reset clocks explicitly rather than mixing both.

With fixed full batches and a filled divisible queue, keys have update ages from 1 to $K/N$. The default horizon is 256 updates. Enlarging $K$ increases comparison work and feature age. Reducing $N$ with $K$ fixed also increases age in update units. The moving average's characteristic parameter-memory scale is approximately $1/(1-m)$ updates; it is not a bound on feature drift. A candidate image-exposure-preserving momentum is $m_{\mathrm{new}}=m_{\mathrm{old}}^{N_{\mathrm{new}}/N_{\mathrm{old}}}$, derived by matching exponential decay across equal numbers of images. This is a starting hypothesis, not a validated scaling rule; changed normalization groups and optimization still matter.

For an image recipe near the reference, compare learning-rate candidates at one-half, one and twice the batch-linearly-scaled inherited rate, with and without warmup over the first $5\%$ of the declared update budget. Compare inherited momentum with the exposure-based candidate and temperatures $0.07,0.1,0.2$; these are a finite proposed search, not universal optima. Use a shared validation protocol and count all search compute. Rescale decay milestones to the new total duration if evaluating a budget-adjusted schedule, while retaining a separately labeled unchanged-schedule arm. Diagnose excessive teacher lag using query/key similarity on fixed unaugmented monitoring inputs and age-stratified queued similarities. A smaller loss caused by easier negatives alone is not an improvement.

### Add a projection layer or change the representation width

For the MoCo v2 head, replace the original projection with linear $2048\rightarrow2048$, rectified linear activation, then linear $2048\rightarrow128$. Initialize both layers independently with the linear initialization above, copy the completed query head into the key head, and retain the pretrained backbone if continuing a run. The exported backbone function is initially unchanged; the contrastive representation and loss are not. Discard the old queue even if its dimension remains 128: it was made in a different feature basis. Recreate a normalized random queue, reset pointer, query optimizer momentum and stage schedule, and copy the full query network and buffers to the key network at the new stage. This deliberately resets teacher lag rather than pretending to continue an equivalent trajectory.

Nonzero random output weights permit task gradients to reach the hidden layer and backbone on the first update except at inactive rectifiers or accidental cancellations. Zeroing both head layers would block that learning path; a zero representation also violates the intended spherical comparison. For a selected $d$ other than 128, resize the final layer and queue consistently and use the same reset procedure. Cost scales with $Kd$ and $NKd$.

Temperature $0.2$ is supported for the v2 head under its reported conditions; retain $0.07$ as the inherited-recipe comparison. The published v2 recipe additionally changes augmentation and uses cosine decay, so add these one at a time before evaluating the combined recipe. In the released stronger augmentation, color jitter is applied with probability $0.8$, hue range becomes $[-0.1,0.1]$, grayscale follows jitter, and Gaussian blur with radius sampled uniformly on $[0.1,2]$ is applied with probability $0.5$. Keep all such changes in the run record. A continuation with new head is a proposal; the reported v2 result is not evidence for that exact continuation.

For stage-based continuation, select peak rate from the finite inherited/scaled-rate grid above; compare warmup fractions zero and $0.05$. Set the warmup length to the floor of that fraction times the stage's update count; zero means none. With positive warmup length $W$, rise linearly to the selected peak over updates 1 through $W$, then use cosine decay to zero at the declared final update. Query parameters all train; the key follows only the moving average. Do not freeze the backbone by merely setting its learning rate to zero while letting buffers drift. If a head-only adaptation stage is needed, put backbone normalization in evaluation mode and freeze both affine parameters and buffers, then explicitly start a new joint stage with reset momentum and declared normalization behavior.

### Reduce similarity-memory use without changing the objective

An exact proposed implementation can process queue rows in chunks. For each query keep a running maximum $a$, exponential sum $s$, and weighted key sum $b\in\mathbb R^d$. Include the positive as the first item; each item has logit $l=q^\top k/\tau$. Initialize from that first item as $a=l$, $s=1$, $b=k$. For a new chunk with maximum $c$, replace $a$ by $a'=\max(a,c)$; multiply old $s,b$ by $\exp(a-a')$, then add chunk contributions $\exp(l-a')$ and $\exp(l-a')k$. The loss is $a+\log s-l_+$ after all chunks, and its query gradient is $(b/s-k^+)/\tau$.

Keep this accumulator computation detached and backpropagate the stated gradient through each query's retained graph, including normalization, with factor $1/N$. The positive/key/queue states receive no gradients. This gives the same first-order query gradient as dense logits up to arithmetic order; it does not supply higher-order derivatives or gradients for a learnable temperature. The queue remains immutable until completion. There are no new learned parameters, initialization or teacher changes. Use the unchanged recipe first, compare dense/chunked loss and query-gradient derivations on a hand-sized dictionary, and reject the optimization if masks or normalization differ. This reduces temporary logits from order $NK$ to order $NC$ for chunk size $C$, while retaining queue storage and similarity work.

```text
chunked_query_loss(q,positive,query_id,old_queue,old_ids,filter_identity,temperature):
    require temperature>0
    pos = dot(q,positive)/temperature
    a = pos; s = 1; weighted = copy(positive); eligible = 0
    for chunk in partition of immutable old queue rows:
        J = [j in chunk where not filter_identity or old_ids[j]!=query_id]
        if empty(J): continue
        scores[j] = dot(q,old_queue[j])/temperature for j in J
        next_a = max(a,max(scores)); f = exp(a-next_a)
        s = f*s; weighted = f*weighted
        for j in J:
            e = exp(scores[j]-next_a); s += e; weighted += e*old_queue[j]
        a = next_a; eligible += len(J)
    if eligible == 0: return rejected_batch
    return a+log(s)-pos, (weighted/s-positive)/temperature

for each real query: evaluate against the same old queue, with stopped keys and temperature fixed
if any worker reports rejected_batch: restore the snapshot and return failure
seed query gradients with returned row derivatives divided by the true global batch count
backpropagate through query normalization and encoder once
on accepted step write (feature,entity_id) in each same ring slot atomically
```

A queue containing only the query's verified identity leaves just the positive. The identity-aware variant rejects that batch, preserving the old dictionary. Random initial queue rows use an ID outside the data vocabulary.

### Transfer to fixed-length sensor windows

This is a complete proposed architecture transfer, not reuse of photographic pretrained weights. Let one example be a finite matrix of $T$ time samples and $C$ named sensor channels, sampled at a fixed recorded interval. Split by device/session before fitting channel means and positive standard deviations on training samples only. Reject missing, nonfinite or constant channels until the input policy is explicitly resolved. Standardize using these saved statistics in all phases; do not use ImageNet normalization, resizing or RGB conversion.

Flatten each standardized window in time-major channel order to $TC$ entries. Define the encoder as linear $TC\rightarrow256$, layer normalization across those 256 coordinates with offset $10^{-5}$, then rectified linear activation. Define the projection as linear $256\rightarrow128$ and the same protected norm. Initialize linear weights with the uniform rule above, biases zero, layer-normalization scale one and offset zero; copy the query network to the teacher. There are no running normalization buffers, no batch-statistics shuffle and no photographic weight mapping. The two networks still have distinct update rules. Export the 256-dimensional activated encoder output.

Use two synchronized measurements of the **same physical interval** as a positive pair only when acquisition metadata establishes that identity. Otherwise use the same window plus independent zero-mean Gaussian noise with per-channel standard deviation supplied by a calibration measurement, converted to standardized units; this requires a justified noise bound. With no calibration or correspondence, do not invent an invariant augmentation. That missing domain dependency bounds this view-construction option, not the queue implementation.

Use the same single-direction queue loss, stopped keys and update sequence. Nonzero head weights let the first task gradient reach encoder weights and normalization affine terms; copied teacher weights still diverge through their moving-average update. Select a positive global batch size from the declared encoder activation and optimizer memory budget. Construct queue candidates as $K=HN$ for residence horizons $H\in\{4,16,64,256\}$, using the selected batch size $N$. These are proposed horizons, not sensor-specific empirical optima. Retain only candidates whose float32 queue storage $4Kd$ bytes per replica fits the reserved queue budget and whose dense logits $4N_{\mathrm{local}}(K+1)$ bytes fit the reserved logit budget; include the rest of the model and communication workspace separately. If no candidate fits, reduce the batch size, explicitly select the chunked computation above, or return an infeasible-resource record; do not silently choose an undeclared queue. Compare the resulting finite set with temperatures $0.07,0.1,0.2$ and count every candidate and probe in the search budget. Because this is a new architecture, use a proposed learning-rate grid $\{10^{-4},10^{-3},10^{-2}\}$, weight decay $\{0,10^{-4}\}$, momentum $0.9$, warmup fraction zero or $0.05$, and the stage schedule above over a predeclared budget. Select with a frozen linear classifier on training-labeled windows and validation by independent devices/sessions. Refit neither statistics nor normalization on validation/test windows. At inference standardize, flatten, encode and apply the selected classifier; save channel order, interval, window length, statistics and class order with the model. A good image classification result does not validate this domain transfer.

### Fit a downstream model and handle new layers

Frozen classification uses the procedure above with feature width 256 for the sensor encoder. For a new photographic classification task, a concrete proposed fine-tuning alternative loads the query backbone, creates a random linear class head, and trains a mean cross-entropy loss. Use a predeclared update budget, momentum $0.9$, head peak rates $\{10^{-4},10^{-3},10^{-2}\}$, backbone/head rate ratios $\{0.1,1\}$, and weight decay $\{0,10^{-4}\}$ on weight matrices only. Select warmup fraction zero or $0.05$ and apply the stage schedule above. These are proposed candidates, not the paper's detector settings. Start with zero optimizer momentum buffers. Train all layers with synchronized normalization statistics across the actual batch if enabling normalization updates; alternatively freeze all backbone normalization parameters and buffers as a distinct candidate. The sensor encoder retains per-example layer normalization.

For a new nonzero random class head, backbone task gradients can flow immediately; with a zero head the first backbone task gradient would vanish although the head could learn. Use a separately labeled head-only first stage only if needed: freeze backbone parameters and buffers, train the head for the first $10\%$ of budget, then reset momentum and stage clocks for joint training using the remaining budget. The unfreeze transition changes the training function if normalization updates are enabled. Use photographic training/evaluation geometry from frozen evaluation only when those invariances preserve the target; the sensor path always retains its fixed physical window. Apply the same partition, tie, failure and return rules. Diagnose training loss, validation quality and representation drift together before attributing a deficit to insufficient encoder capacity.

## Specific limits and candidate improvements

| Actual limitation | Concrete response and cost | Rejection comparison |
| --- | --- | --- |
| Queue entries can be old relative to the current positive encoder. | Reduce queue residence time or refresh its contents at a declared stage; teacher/batch selection above controls the tradeoff. Extra re-encoding costs encoder forwards and cannot reconstruct unknown old augmentation views without saving them. | Compare fixed-exposure runs with equal retuning, and inspect age-conditioned similarity drift. Reject a claimed freshness gain that merely changes evaluation effort. |
| Different records of the same entity may become negatives. | Store a stable entity identifier beside each queued row. Exclude matching identifiers from that query's denominator, while keeping the paired positive. Enqueue identifier and feature atomically and persist both. Random initial rows use a reserved synthetic identifier that never matches data. If a row has no eligible negatives, reject that batch under a declared policy instead of accepting zero signal. | Compare masks based on verified identity against the unmasked baseline. A broad session identifier may mask genuinely different states; semantic class collisions remain unresolved without stronger information. |
| Crop/appearance invariance may discard information needed later. | Replace invalid photographic transforms with domain-valid views; the fixed-window example specifies a full replacement. Changing augmentation alone requires no parameter-shape conversion, but it changes the objective and may justify a new queue stage. | Include downstream tasks requiring the allegedly discarded feature. Better contrastive accuracy with worse target quality rejects the change. |
| Projection space and exported features serve different needs. | Use the explicit two-layer head, discard it for downstream tasks, and retune temperature. This adds projection parameters and computation; it does not enlarge the exported backbone. | Compare equal-budget head-only, augmentation-only and combined changes; select by the intended downstream task. |
| Queue logits consume substantial working memory. | Use exact first-order chunk accumulation above. It removes the dense temporary matrix, not the queue or dot products. | Reject if positive placement, masking, loss scaling or query gradients differ from the dense derivation. |

False negatives are a known problem with existing approaches, not a novel gap discovered here. Debiased contrastive learning uses assumptions about class contamination; it does not supply a trustworthy class prior for arbitrary sensors or images. The identity mask above is a narrower engineering option and is not claimed novel. [Saved SimCLR findings, limits section](simclr-2020-contrastive-visual-learning.md), [Chuang et al., §§3.1 and 5.1](https://arxiv.org/pdf/2007.00224v3)

A complete cost account includes two encoder forward passes per source image, one query backward pass, the moving-average update, query optimizer momentum, two sets of parameters and normalization state, queue storage $O(Kd)$, and similarity work $O(NKd)$ per update. Dense logits use $O(NK)$ memory; each distributed worker may replicate the queue. The explicit rollback pseudocode additionally holds snapshots and candidate parameter, optimizer, buffer and queue arrays; include these peak-memory copies in feasibility checks, or document an equivalent transactional storage implementation. Chunking reduces logit working memory and does not make an unaffordable persistent queue fit. Shuffling also communicates key images and gathers features, beyond ordinary gradient reduction. Validation probes add fitting and inference work. Deployment needs one encoder forward and a task head, with no queue or moving encoder. The historical GPU timing does not include every proposed search or downstream fit.

These are implementation-level limitations and proposals. Missing training measurements limit confidence in benefits, but are not themselves architectural limitations. None of the proposed variants is claimed to beat an existing method without a matched experiment.

## Remaining gaps and sources

The taught ImageNet procedure is fully specified as a paper-based reconstruction with declared library and transactional choices. It is not a bitwise reproduction claim. The exact original software environment and Instagram data access are unavailable here. No supplied-source contradiction prevents the queue method from being reconstructed. Sensor view construction needs physical correspondence or measured noise bounds; using an arbitrary augmentation until those exist would change the problem.

Primary and retained sources:

- **P1:** [Supplied-paper public counterpart, arXiv:1911.05722v3](https://arxiv.org/pdf/1911.05722v3), especially §§3–4, Algorithm 1 and Appendix A. The local supplied PDF identity and hash are recorded separately.
- **C1–C2:** [Author release pinned at `87e36d39`](https://github.com/facebookresearch/moco/tree/87e36d39aa7aa93be45ba2cb8be93c60adfb0bd3), November 19, 2020. Five files were inspected; manifest. The current main branch no longer contains these files; the report uses preserved history, not an assumed current implementation.
- **L1–L3:** Torchvision v0.5.0 source links above specify the selected inherited backbone and transforms. They do not prove the exact training environment used for P1.
- **R1:** [Improved Baselines with Momentum Contrastive Learning](https://arxiv.org/pdf/2003.04297), March 2020, §§2–3.
- **R2:** [Dual Temperature Helps Contrastive Learning Without Many Negative Samples](https://ar5iv.labs.arxiv.org/html/2203.17248), §§4–5; primary paper text rendered as HTML. Used for bounded causal interpretation, not to silently replace v1.
- Earlier instance-discrimination and false-negative findings were reused from the accepted [SimCLR report](simclr-2020-contrastive-visual-learning.md) at its recorded fingerprint; source inspection states the reused scope.

## Review status

Document acceptance is separate from implementation success, benchmark reproduction and measured transfer benefit.
