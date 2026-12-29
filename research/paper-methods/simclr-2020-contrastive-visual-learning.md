# SimCLR: Learn from Paired Views, Preserve the Representation You Need

## Conclusion and scope

SimCLR trains a shared image encoder to bring two transformed views of the same image together while separating them from other images in the batch. A learned projection head absorbs the contrastive objective; the encoder representation before that head is the usual downstream feature. Useful adoption depends on whether the transformations preserve the information the target task needs, whether all candidate representations receive their gradients, and whether normalization, batch size and optimization are changed together.

This report reconstructs Chen, Kornblith, Norouzi and Hinton's *A Simple Framework for Contrastive Learning of Visual Representations*, published at the 2020 International Conference on Machine Learning (ICML). The supplied 20-page manuscript is arXiv:2002.05709v3, dated 1 July 2020, including Appendices A–C. [P1](https://arxiv.org/abs/2002.05709v3) It covers two-view pretraining, distributed semantics, frozen linear evaluation, supervised fine-tuning, important structural changes and two concrete extensions. It does not reproduce every transfer benchmark's search procedure or teach SimCLRv2 as the original method.

All pseudocode below is an original reconstruction. No model implementation or training was executed. Analytical examples establish operation-level properties, not measured accuracy or convergence.

## 1. Coverage, predecessors and the actual contribution

| Component | Engineering question answered |
| --- | --- |
| Two independent views and a shared encoder | What is considered the same instance, and which transformations are permissible? |
| Projection, normalization and contrastive loss | What is optimized, what receives gradients, and what becomes the exported feature? |
| Global batch and normalization | Which examples interact, including examples on other devices? |
| Optimizer, schedule and state | What changes on one successful update, and what is needed to resume? |
| Probe and fine-tuning | How does an unlabeled representation become a classifier without confusing selection and assessment? |
| Modification and extension recipes | Which weights survive a change, how does learning begin, and what must be retuned? |

Instance discrimination predates SimCLR. Wu and colleagues used normalized instance features, temperature-scaled similarities and a memory bank whose entries were refreshed when their images were visited. That trades repeated computation for representations made by older encoder states. [R1, §§3.1–3.3](https://arxiv.org/pdf/1805.01978v1)

Ye and colleagues already computed current-batch features through shared branches, brought augmented versions together and separated different instances. Their objective additionally penalizes other-instance recognition probabilities; its details differ from SimCLR's symmetric cross-entropy. Even both-branch augmentation and within-batch negative examples are therefore not individually new in SimCLR. [R2, §§3.2–3.4](https://arxiv.org/pdf/1904.03436v1)

P1's contribution is a deliberately simple, jointly studied recipe: strong composed transformations; a nonlinear head separating the training space from the transferred representation; and sufficiently large batches and long training, with global batch normalization and an appropriate optimizer. Appendix C acknowledges many inherited ingredients, including the contrastive objective, unit normalization and earlier nonlinear heads. The retained [ResNet report](resnet-2016-residual-learning.md) explains the residual backbone; the precise variant below is specified separately.

The practical novelty is not merely deleting a memory bank. It is establishing which choices make this direct approach useful and showing that the representation used by the contrastive loss need not be the representation exported to a new task.

## 2. Diagrams, measurements and possible causes

### 2.1 What was actually viewed

| Primary material | What it establishes and what it does not |
| --- | --- |
| Figures 1–2, pp. 1–2 | The pipeline exports the encoder feature, not its projection. The headline comparison spans different model sizes. |
| Figure 3 and Algorithm 1, p. 3 | Two crops can be local or global views; both directions are trained, and only self-comparison is excluded from each denominator. |
| Figures 4–6 and Table 1, pp. 4–5 | Composition matters. Figure 5 applies the compared operations asymmetrically after initial cropping; it is not a literal diagram of the final two-branch policy. Two-image color histograms illustrate a possible shortcut, not a population-level causal proof. |
| Figure 7, p. 5; Figure 8 and Table 3, p. 6 | Scale and head design change feature quality. Before-head and after-head features retain different information in the tested settings. |
| Figure 9 and Tables 4–7, pp. 7–8 | Batch size, duration and recipe affect results. Figure 9 has one run per bar. The loss-comparison experiment uses a restricted candidate set described in Appendix B.10. |
| Figures B.1–B.2 and Tables B.1–B.3, pp. 13–14 | Learning-rate scaling changes the apparent batch-size benefit; long training and supervised controls matter. The prose reference to Figure B.3 in the supervised-duration discussion points to the wrong object. |
| Figures B.3–B.4 and Table B.4, p. 15 | The plotted spectrum concerns squared real eigenvalues of a learned linear head; it is not a singular-value spectrum. The feature visualization is qualitative. Table B.4 compares ImageNet top-1 accuracy with few labels. |
| Figures B.5–B.6, p. 16 | Probe and fine-tuning scores correlate in these duration/architecture sweeps; this is not a guarantee for arbitrary target tasks. |
| Figures B.7–B.8, pp. 18–19; Table B.5, p. 18 | CIFAR results depend on temperature and learning rate. Some error bars span different hyperparameters, not repeated seeds of one fixed configuration. Table B.5 reports ordinary-width ResNet-50 transfer results across twelve image datasets. |
| Table 8, p. 8, and Table C.1, p. 19 | Transfer metrics and predecessor combinations differ; neither table licenses a universal superiority claim. |

### 2.2 Separate the measured result from its explanation

The 1000-epoch ImageNet linear-evaluation result is $69.3\%$ top-1 for the ordinary-width ResNet-50 and $76.5\%$ for its four-times-wider variant. The latter uses roughly 375 million parameters versus 24 million in the ordinary model. Matching the usual supervised ResNet-50 score with that larger model is not an architecture- and compute-matched superiority result. Most component ablations instead use 100 epochs. [P1, §§2.3, 6, Table 6]

Nonlinear projection improves the transferred encoder feature relative to linear or absent projection in Figure 8. The transformation-prediction measurements support an information-separation explanation: the encoder can retain details that the projection discards. They do not establish that every detail lost by the projection is useless downstream. Nor does Figure B.3 prove low effective rank: a non-normal matrix can have zero eigenvalues and nonzero singular values, as $\begin{pmatrix}0&a\\0&0\end{pmatrix}$ does when $a\ne0$. Evaluate singular values if the intended diagnostic is numerical rank.

The large-batch story is conditional. Appendix B.1 reports $57.5\%$ versus $62.8\%$ at batch size 256 under linear versus square-root learning-rate scaling after 100 epochs. Longer training narrows some batch-size gaps. Changing batch size also changes optimizer steps per epoch and normalization statistics. Later work finds that a deeper projection head and a suitable recipe further reduce the gap, and constructs controlled datasets where easy shared cues suppress harder useful features. Those findings support checking optimization and competing cues; they do not identify the exclusive cause of every original SimCLR gain. [R3, §2, Table 2, §§4.1–4.3](https://arxiv.org/pdf/2011.02803v3)

Alignment of positive pairs and spread over the unit sphere provide another account. Wang and Isola derive an asymptotic decomposition under normalized features, specified positive-pair marginals, independently sampled negatives and infinitely many negatives at fixed temperature. This does not prove that a finite SimCLR run learns semantic classes or that either statistic alone predicts transfer. [R4, §4.2, Theorem 1](https://proceedings.mlr.press/v119/wang20k/wang20k.pdf)

The transfer result also has a size boundary. The four-times-wider model fine-tunes better on five of twelve tasks, worse on two, and is not statistically distinguished on five. Failure to reject a difference is not proof of equivalence. Appendix B.8 reports weaker transfer for ordinary-width SimCLR relative to its supervised comparison. Its permutation test addresses finite evaluation predictions, not variability over independently trained models. A decision to use SimCLR should compare equivalent encoder sizes, preprocessing, label budgets and tuning effort on the target task.

## 3. Implement the complete method

### 3.1 Fix the taught version and the data roles

The tutorial follows P1's two-layer projection and mean over all views. It uses explicitly stated numerical choices below. The inspected [author repository at commit `383d4143fd8cf7879ae10f1046a9baeb753ff438`](https://github.com/google-research/simclr/tree/383d4143fd8cf7879ae10f1046a9baeb753ff438) contains later defaults: three projection layers, different weight decay and SimCLRv2 brightness processing. Copying its defaults is not a faithful reconstruction of P1. Its root `objective.py` sums the two directional means, giving twice the loss convention taught here. Its released SimCLRv1 checkpoints omit the projection head, so they cannot restore an exact pretraining state. [C1]

Assign each source image an immutable identifier. Split by the entity that must generalize, such as person, patient, video or acquisition session, before fitting preprocessing. Pretraining may use unlabeled images from a declared training pool; an assessment image must not silently enter it. Label-based probe selection is supervised selection even if encoder gradients never see labels. Keep a separate final assessment set.

The base input is finite red-green-blue data in $[0,1]$. The taught preprocessing uses no additional ImageNet mean/standard-deviation transform, matching the inspected root pipeline. A transferred checkpoint must retain its own input contract. Each training step samples $N\ge2$ distinct source identifiers and creates two views per source. This explicit sampling rule avoids accidental duplicate negatives; it differs from the repository's repeat-before-batch stream at epoch boundaries. Do not pad fake examples into either normalization or the contrastive candidate set.

### 3.2 Produce the views before encoding

For each view, independently draw a crop with area fraction in $[0.08,1]$ and aspect ratio in $[3/4,4/3]$, choose its position uniformly among valid positions, and resize to $224\times224$. For a concrete portable tutorial, sample area and aspect uniformly in those intervals, try at most 100 times, then resize the full image if none fits. This is a declared implementation choice: TensorFlow's original distorted-bounding-box sampler also imposes an object-coverage constraint and is not identical to every library's random-resized-crop operation.

Flip horizontally with probability $0.5$. Apply color jitter with probability $0.8$: at strength $s=1$, add a uniform brightness offset in $[-0.8s,0.8s]$, multiply contrast and saturation by independently sampled factors in $[1-0.8s,1+0.8s]$, and rotate hue by a uniform fraction in $[-0.2s,0.2s]$. Use the Appendix A TensorFlow ordering, brightness then contrast then saturation then hue, and clip the resulting red-green-blue values to $[0,1]$ after the sequence. Contrast is around the image's per-channel spatial mean. Saturation follows TensorFlow's hue-saturation-value (HSV) operation: convert to HSV, multiply the saturation component by its sampled factor, clip that component to $[0,1]$, and convert back. Hue adjustment rotates the cyclic hue coordinate modulo one. This is not interpolation toward grayscale: applying saturation factor $1/2$ to $(1,0,0)$ gives $(1,1/2,1/2)$ under the HSV operation. Convert to grayscale with probability $0.2$ and repeat luminance across three channels. These operations follow the [TensorFlow v1.15.4 image-operation definitions](https://github.com/tensorflow/tensorflow/blob/v1.15.4/tensorflow/python/ops/image_ops_impl.py); save the exact conversion and interpolation semantics. P1's fixed order and final clipping differ from C1's later randomized order and per-operation clipping. Do not combine those choices silently.

Finally apply Gaussian blur with probability $0.5$, using independently drawn $\sigma\in[0.1,2]$ for each view. Use a normalized separable Gaussian kernel of odd width 23 at this resolution and zero padding for the taught implementation. The original root code draws a blur scale for a device's view group and then selects images for blur; this tutorial chooses per-view scales, consistent with the independent-transformation intent but not identical random draws. P1 describes kernel width as approximately ten percent of image height. At another resolution, choose the odd support explicitly and reassess whether blur erases the target signal.

~~~text
make_view(image, rng):                          # every draw below uses this view's rng
    H,W = dimensions(image); crop = image
    for attempt in range(100):
        area = uniform(0.08,1)*H*W; ratio = uniform(0.75,4/3)
        h = round(sqrt(area/ratio)); w = round(sqrt(area*ratio))
        if 1<=h<=H and 1<=w<=W:
            r = uniform_integer(0,H-h); c = uniform_integer(0,W-w)
            crop = image[r:r+h,c:c+w,:]; break
    x = resize_bicubic(crop,224,224)
    if Bernoulli(0.5): x = horizontal_flip(x)
    if Bernoulli(0.8):
        x += uniform(-0.8,0.8)
        m = spatial_mean(x, per_channel=true); x = m + uniform(0.2,1.8)*(x-m)
        hue,sat,val = rgb_to_hsv(x)
        sat = clip(sat*uniform(0.2,1.8),0,1); hue = (hue+uniform(-0.2,0.2)) mod 1
        x = clip(hsv_to_rgb(hue,sat,val),0,1)
    if Bernoulli(0.2): x = repeat_channels(0.2989*x.R+0.587*x.G+0.114*x.B,3)
    if Bernoulli(0.5): x = separable_gaussian(x, sigma=uniform(0.1,2), width=23, pad=zero)
    return x

MAKE_GLOBAL_BATCH(distinct_sources):
    require N >= 2 and N distinct real source IDs
    views[t*N+i] = make_view(image[i],independent_rng[t,i]) for t in [0,1] and i in range(N)
    ids = source_ids ++ source_ids
    partner[i] = (i+N) mod (2*N) for i in range(2*N)
    return views,ids,partner
~~~

Different views may contain different parts of an object. That is a deliberate learning assumption, not an automatic correctness property. Inspect actual pairs when moving to small defects, text, orientation labels or color-defined categories.

### 3.3 Encode once with shared parameters and global normalization

Use one encoder $f_\theta$ for every view, not separately trained branches. Batch normalization (BN) normalizes each channel using the participants specified below. The ordinary backbone has a $7\times7$ stride-two convolution with 64 output channels, BN, rectified linear unit (ReLU), and $3\times3$ stride-two maximum pooling, followed by four bottleneck stages with block counts $(3,4,6,3)$. Their internal widths are $(64,128,256,512)$ and output widths are four times those values. A bottleneck applies $1\times1$, $3\times3$, then $1\times1$ convolutions; BN follows each, ReLU follows the first two and the shortcut addition. A stage transition puts stride two in the $3\times3$ convolution and its projection shortcut. The first block in each stage uses a $1\times1$ shortcut convolution followed by BN with no branch-local ReLU; its stride is one in the first stage and two in later stages. Subsequent same-shape shortcuts are identities. Global spatial averaging produces $h_i\in\mathbb R^D$, with $D=2048$ at ordinary width. No base-model dropout, selective kernels or squeeze-and-excitation modules are implied by their presence in the repository.

Preserve C1's spatial convention: for each odd convolution kernel width $k$, pad both sides of each spatial axis with $(k-1)/2$ zeros and use a valid convolution. This equals the source's same padding for stride one and explicit fixed padding for larger strides; a $1\times1$ shortcut has no padding. Maximum pooling separately uses TensorFlow's minimal same-padding convention: for axis length $n$, output length is $o=\lceil n/2\rceil$, total padding is $p=\max((o-1)2+3-n,0)$, and the before/after amounts are $\lfloor p/2\rfloor$ and $p-\lfloor p/2\rfloor$. Ignore padded positions when taking the maximum. At a width-56 stage input, the strided width-three convolution has one zero on each side and its first output is centered on input position zero, aligned with the stride-two shortcut. Minimal convolutional same padding would instead place its one padding position after the input and center that branch output on position one. Equal output shapes would hide this change; copied checkpoint tensors would not preserve the source function.

For a concrete initialization, use independent He-normal convolution weights with variance $2/\text{fan-in}$, no convolution biases, normalization offsets zero and scales one, except that the final normalization scale in every residual branch starts at zero. The zero branch scales follow C1; the explicitly chosen He distribution resolves an otherwise library-dependent initializer. The branch initially contributes zero. Its scale can receive a task gradient immediately, while earlier branch weights receive no task gradient until that scale moves; weight decay can still move those weights. A projection transition is not an identity, and post-addition ReLU preserves an identity shortcut only on nonnegative incoming features.

The two-layer head is

$$
h_i=f_\theta(v_i),\qquad
r_i=\operatorname{ReLU}(\operatorname{BN}_1(W_1h_i)),\qquad
z_i=\operatorname{BN}_2(W_2r_i),\qquad
u_i=\frac{z_i}{\lVert z_i\rVert_2}.
$$

Here $W_1\in\mathbb R^{D\times D}$ and $W_2\in\mathbb R^{128\times D}$. The first batch normalization has scale and offset; the second has scale only. There is no final ReLU. Initialize dense weights independently from a zero-mean normal distribution with standard deviation $0.01$, scales to one and offsets to zero, matching the inspected head's choices. These normalization operations are explicit even though P1's compact head equation omits them. Reject zero or numerically unusable projection norms before division; define the numerical threshold in the run configuration rather than silently treating a zero vector as a valid unit vector.

BN uses all real views across all devices. A convolutional channel pools over views and spatial positions; a head channel pools over views only. For $m$ participants, compute $\mu=m^{-1}\sum_j a_j$ and $v=m^{-1}\sum_j(a_j-\mu)^2$, then output $\gamma(a-\mu)/\sqrt{v+10^{-5}}+\beta$. The taught running buffers start at mean zero and variance one and update with $0.9$ old plus $0.1$ current. Evaluation uses the saved buffers. Gradients pass through training means and variances.

With unequal device populations, combine counts and sums, including the between-device mean differences in the variance. Averaging device variances alone is wrong. Equal-shard implementations may use the corresponding equal-weight formula. Both views of a pair should not gain an artificial identification cue from isolated per-device statistics. Encode all views in one logical batch; two separate branch forwards with separate statistics change the method. A frozen encoder also freezes these buffers.

### 3.4 Construct the loss and preserve both gradient roles

Let $V=2N$, and let $p(i)$ be the paired view's global index. Set $s_{ij}=u_i^\top u_j/\tau$ for a positive temperature $\tau$. The normalized temperature-scaled cross-entropy loss is

$$
\ell_i=-s_{i,p(i)}+\log\sum_{j\ne i}\exp(s_{ij}),
\qquad L=\frac1V\sum_{i=1}^{V}\ell_i.
$$

The denominator contains the positive and $2(N-1)$ negatives. Exclude only the anchor itself. Compute the log-sum-exp stably; do not exponentiate large unshifted scores. Lower temperature sharpens relative candidate weights and changes the explicit gradient scale as well as the softmax distribution; it does not guarantee larger useful gradients or better transfer. All views act as anchors and as candidates. There is no momentum encoder, queue or stop-gradient through a positive or negative candidate in this base method.

For off-diagonal entries let $P_{ij}$ be the row softmax and let $Y_{ij}$ be one at the partner and zero elsewhere; their diagonals are zero. With rows of $U$ equal to $u_i^\top$,

$$
\frac{\partial L}{\partial U}
=\frac{(P-Y)U+(P-Y)^\top U}{V\tau},\qquad
\frac{\partial u_i}{\partial z_i}
=\frac{I-u_iu_i^\top}{\lVert z_i\rVert_2}.
$$

The two matrix terms are the anchor and candidate roles. Omitting the second term by detaching gathered features changes learning even if the scalar loss looks correct. Distributed execution must return candidate gradients to the device owning each feature and differentiate the global normalization statistics. One unambiguous convention is to sum each device's local-anchor losses divided by the global $V$, then sum the parameter-gradient contributions across devices. A library that averages those gradients requires compensating scaling. Never independently divide by the device count twice. Build self and positive masks from global identifiers, not device-local row numbers.

An analytical trace exposes the masks. With $N=2$, order $U=(a,b,a,b)$, where $a=(1,0)$ and $b=(0,1)$; partners are first-to-third and second-to-fourth. Each anchor loss is $\log(1+2\exp(-1/\tau))$. Excluding the positive or keeping the self changes that value. With $N=1$, the only denominator entry is the positive, so the loss and its gradients are zero. If all views collapse to the same unit vector, the loss is $\log(V-1)$ and the exactly symmetric configuration can have zero gradient. Negative examples alone are not a mathematical guarantee against every collapsed stationary state.

### 3.5 Make the optimizer convention explicit

P1's common setting uses $N=4096$, temperature $0.1$, layer-wise adaptive rate scaling (LARS), weight decay $10^{-6}$, ten warm-up epochs and cosine decay. The initial learning-rate scale is $0.3N/256$, giving 4.8 at that batch size. Appendix B also tests $0.075\sqrt N$. These are conditional recipes, not universal batch-scaling laws. C1's later default weight decay is $10^{-4}$; do not silently substitute it.

The taught LARS follows the inspected optimizer's update convention. For a parameter tensor $w$, gradient $g$, momentum buffer $b$ and decay $\lambda$, define

$$
d=g+\lambda w,\qquad
q=\begin{cases}
0.001\lVert w\rVert_2/\lVert d\rVert_2,&\lVert w\rVert_2>0\text{ and }\lVert d\rVert_2>0,\\
1,&\text{otherwise},
\end{cases}
\qquad b'=0.9b+\eta_tqd,\qquad w'=w-b'.
$$

For normalization scales, offsets and all biases, exclude decay and adaptation: use $\lambda=0$ and $q=1$. Initialize buffers to zero. This puts the learning rate inside the accumulated velocity; another optimizer's superficially similar momentum convention may not match when the schedule changes. The zero-norm fallback prevents a zero-initialized tensor from being immobilized by a zero trust ratio. Evaluate norms and accumulated state in adequate precision. The model choices above do not require mixed precision or gradient clipping; adding them is a separate recorded change.

The factor-of-two loss difference in §3.1 does not have one universal learning-rate correction under LARS. Without decay and with nonzero norms, uniform positive gradient rescaling cancels inside the adapted tensor's trust ratio. It does not cancel for excluded BN/bias tensors, and a fixed decay term changes the ratio. The paper-mean tutorial and the quoted historical rates are therefore not asserted to reproduce C1's parameter trajectory or scores. Treat loss scaling and parameter-group behavior as part of the recipe when comparing implementations.

Choose total successful updates $T$ and warm-up updates $W<T$ from the training budget before running. A concrete tutorial schedule, with updates numbered $t=0,\ldots,T-1$, is

$$
\eta_t=\eta_{\mathrm{peak}}
\begin{cases}
(t+1)/W,&t<W,\\
\tfrac12\left[1+\cos\left(\pi\frac{t-W}{T-W}\right)\right],&t\ge W.
\end{cases}
$$

For $W=0$, use only the cosine branch. The last applied rate is positive and the curve reaches zero at the boundary $t=T$; record this convention instead of mixing epoch and step endpoints. For an epoch budget with $n$ training images, one portable choice is $T=\lfloor En/N\rfloor$ and $W=\lfloor E_wn/N\rfloor$, requiring a valid nonempty budget. C1 uses slightly different rounding and an extra step. A shortened run needs a newly specified $T,W$; simply truncating a long-run schedule is a different experiment.

### 3.6 One update, failure behavior and final outputs

~~~text
PRETRAIN(training_pool, fixed_budget, configuration):
    initialize encoder, projection, normalization buffers and LARS buffers
    initialize random streams, sampling state and committed_step = 0
    initialize attempted_steps = 0 and terminal_status = running
    while committed_step < fixed_budget:
        save recoverable state, including random and sampling state
        attempted_steps += 1
        views, ids, partner = MAKE_GLOBAL_BATCH(sample_distinct_sources())
        h = spatial_mean(shared_resnet50_torso(views, global_training_BN), axes=[height,width])
        r = ReLU(global_training_BN(h @ transpose(W1), scale_and_offset))
        z = global_training_BN(r @ transpose(W2), scale_only)
        require every norm2(z[i]) is finite and above the configured minimum
        unit_features[i] = z[i]/norm2(z[i]) for all rows i
        require valid norms, finite activations and valid partner mapping
        loss = global_mean_contrastive_loss(unit_features, partner)
        gradients = differentiate_all_anchor_and_candidate_paths(loss)
        for each trainable tensor w with gradient g and old velocity b:
            direction = g; trust = 1
            if w is neither a bias nor a normalization scale or offset:
                direction = g + weight_decay*w
                if norm2(w)>0 and norm2(direction)>0: trust = 0.001*norm2(w)/norm2(direction)
            candidate_velocity[w] = 0.9*b + learning_rate[committed_step]*trust*direction
            candidate_parameters[w] = w - candidate_velocity[w]
        require finite loss, gradients, parameters, optimizer and BN buffers
        if any requirement fails on any device:
            restore recoverable state on every device
            terminal_status = aborted; record failure and stop
        commit all candidate state together
        committed_step += 1
    if committed_step reaches fixed_budget: terminal_status = completed
    return status, failure_reason, last_committed_recovery_state,
           completed_encoder_or_none
~~~

For a scalar zero-initialized kernel with gradient 2, zero velocity and rate 0.1, the fallback trust factor is one and the candidate weight is $-0.2$. A normalization offset uses the same unscaled update even with a nonzero starting value. The tutorial keeps the paper's view-mean objective, its fixed color-operation order, and independent per-view blur draws. [C1 at 383d414, `preprocess_for_train`, `projection_head`, `add_contrastive_loss`, and `LARSOptimizer.apply_gradients`](https://github.com/google-research/simclr/tree/383d4143fd8cf7879ae10f1046a9baeb753ff438)

The checks include the forward pass, which can mutate normalization buffers before an optimizer step. The tutorial stops on the first rejected attempt; the attempted-step counter remains monotone outside the rollback state. A recovery checkpoint from an aborted run is not automatically a completed or validated model. Its possible reuse must retain that status.

A resumable checkpoint contains encoder and projection parameters, both sets of normalization buffers, optimizer buffers and exclusions, committed schedule position, attempted-step history, random generators, sampling position, data split identifiers and preprocessing configuration. The fixed-budget pretraining output is the last completed encoder with its normalization buffers and feature endpoint; projection state is retained for resumption but omitted from ordinary downstream inference. Choosing a checkpoint by a labeled probe instead is allowed only as an explicitly labeled selection procedure.

### 3.7 Turn the encoder into a selected classifier

For **frozen linear evaluation**, discard the projection, put the encoder in evaluation mode and prevent both gradients and normalization-buffer updates. Compute $h=f_\theta(x)$ and train a new affine classifier $a=Wh+b$. For a single-label task with $C$ classes, minimize mean softmax cross-entropy over labeled training examples. Initialize $W\in\mathbb R^{C\times D}$ and $b$ to zero for this tutorial; label gradients train the classifier immediately. No feature-normalization step is implied: the usual P1 feature is the unnormalized $h$.

For **full fine-tuning**, restore the pretrained encoder, discard the projection, attach the same new classifier and train both encoder and classifier. Enable training normalization on real training examples; use saved running statistics for validation and prediction. Zero classifier weights give the encoder zero task gradient on the first step, although its training normalization buffers can change. The classifier then opens the gradient path. Reset optimizer state for this new objective rather than carrying LARS velocities into supervised learning.

One complete supervised optimizer convention is Nesterov momentum with $m=0.9$: for the gradient including any declared decay, $b'=mb+g$ and $w'=w-\eta_t(g+mb')$, with buffers initially zero. P1's ImageNet fine-tuning uses no weight decay or warm-up, crop-and-flip augmentation, batch size 4096 and peak rate 0.8; its 1% and 10% label settings run for 60 and 30 epochs. Its frozen linear evaluation uses peak rate 1.6 and 90 epochs. These are historical settings for those tasks. A target run must supply its own batch, peak rate and duration; the cosine convention above supplies a complete schedule once those values are chosen. Keep linear-probe and fine-tuning searches separate.

During labeled training use only crop/flip transformations justified for the labels. For the taught image evaluation path, resize the shorter side to 256 while preserving aspect ratio, then center-crop $224\times224$; this is an explicit convention consistent with the transfer appendix, not a claim that every wording or rounding choice in P1 and C1 is identical. Save the exact interpolation and input scaling. Validate after each declared epoch, select highest validation top-1, break ties by lower validation cross-entropy and then earlier epoch, and retain the associated parameters and all buffers. Run final assessment once after selection. If no finite validation candidate exists, return `no_valid_model`; keep any last committed training state separately as recovery. If training aborts after a candidate exists, return that candidate with aborted-run status and the failure reason, not a silently completed run.

~~~text
FIT_DOWNSTREAM(pretrained_encoder, labeled_train, selection_set, mode):
    initialize new classifier and supervised optimizer
    if mode is frozen: freeze encoder parameters and all its BN buffers
    else: allow encoder gradients and training BN updates
    best = none
    for each declared training epoch:
        update on labeled training batches using the stated loss and optimizer
        apply the same finite-state commit/abort policy as pretraining
        evaluate deterministically on selection_set with every BN in eval mode
        if candidate is finite and wins the declared comparison: save candidate
    return terminal_status, best_or_no_valid_model, recovery_state_separately

PREDICT(selected_candidate, images):
    apply its saved deterministic preprocessing
    h = encoder_in_eval_mode(images)
    probabilities = softmax(classifier(h))
    return probabilities and class identifiers in saved vocabulary order
~~~

An optional online probe consumes a detached copy of already-computed $h$ and has its own classifier and optimizer. It must not feed label gradients into the encoder or perform an extra training-mode encoder forward that changes BN state. Its augmented-view accuracy differs from a separately trained deterministic downstream probe. P1's transfer appendix also uses a fixed-feature logistic-regression solver and dataset-specific regularization searches; the supervised loop above is a complete teaching path, not a reproduction of those exact transfer scores.

For multilabel outputs, replace softmax with independent sigmoids and average binary cross-entropy over observed image-class labels only. Preserve an explicit missing-label mask; unknown is not negative. Before sampling labeled training batches, remove images with no observed labels; if none remain, return `no_trainable_labels` without an encoder forward or optimizer update. A distributed batch uses the global sum of observed-label losses divided by the global observed-label count. Do not advance the schedule or mutate BN for an empty-supervision batch. For a concrete selection rule, declare the evaluated class set in advance, require both observed positives and negatives for each of those classes in validation, and maximize their macro mean average precision, breaking ties by lower observed-label cross-entropy and then earlier epoch. If that validation contract fails, return `invalid_selection_data`, not a selected model. Save per-class validation-selected thresholds if hard decisions are needed; otherwise return sigmoid probabilities. A softmax classifier cannot represent several simultaneous positive classes.

## 4. Use and modify the method

### 4.1 Link each important change to its first learning steps

| Change | Weights and initial behavior | Coupled training decisions and diagnosis |
| --- | --- | --- |
| Add a hidden projection layer | Retain $f$ and its buffers. For a function-preserving option, insert an identity affine map and ReLU immediately after an existing nonnegative hidden activation, with no new BN. Initial $z$ is unchanged and the new matrix can receive gradients immediately. This is not C1's extra-BN three-layer head. | Start new optimizer buffers at zero for a new adaptation run, including retained parameters; keep the baseline two-layer run under the same restart policy. Compare both $h$ and $z$, and retune temperature and rate rather than judging only contrastive loss. |
| Replace projection width or adopt an extra-BN head | Preserve $f$; initialize the complete replacement head as in §3.3 at the declared dimensions. This preserves the initial encoder feature in evaluation mode, not the contrastive similarities. Its random head usually supplies an immediate encoder gradient. | Reset optimizer state, choose a short declared transition schedule, and inspect encoder update-to-weight ratios, head norms and feature variance. A frozen-encoder head-only phase is an optional separate arm, not a required cure. |
| Append a same-shape residual block | Insert after a post-ReLU block, initialize its convolutions independently and its last BN scale to zero. Copy existing weights and buffers; initialize new buffers as in §3.3. Its initial contribution is zero on those nonnegative inputs. | The new final scale learns first; earlier task gradients are delayed, while decay may still act. Reset the adaptation optimizer; inspect scale growth and gradients before interpreting slow learning as useless depth. A stage transition or a block inserted before a different activation has no such identity guarantee. |
| Narrow the encoder or remove stages | Width and spatial transitions may invalidate tensor reuse. Construct the full target stage specification, use fresh initialization for incompatible tensors and retain only exactly matched, semantically corresponding tensors. Removing a block changes the composition even if shapes match. | Record the retained mapping. Reset optimizer state; compare fresh-target training with warm-start training. Recheck normalization, learning rate and duration. Do not attribute a poor transplant to insufficient target capacity alone. |
| Change global batch size | Keep parameters if warm-starting; the number of negatives and the BN population change immediately. Ordinary accumulation of separate contrastive minibatches does not recreate the larger candidate set. | Choose a new schedule in successful updates, reset optimizer state for the comparison, and reassess rate, temperature and normalization. Report both examples processed and updates, plus compute. The original linear scaling is one candidate, not a mandated adjustment. |
| Change augmentation strength or composition | Parameters can remain unchanged, but the positive relation and training input distribution change. Evaluation features are initially unchanged only if evaluation preprocessing and buffers are unchanged. | Compare the old recipe, the changed policy with old settings, and the changed policy with bounded rate/temperature retuning. Inspect pairs for lost task signal and compare downstream performance at matched budgets. Recalibrating BN is itself a behavior-changing operation. |

For the identity projection insertion, initialize the added bias to zero and matrix to the identity of the existing hidden width. Backpropagation follows both old and new maps; do not freeze the new map accidentally. Identity insertion cannot widen an arbitrary hidden space without an additional parameter mapping. For all warm-start comparisons above, resetting optimizer state is a declared adaptation choice, not exact continuation of the old run.

There is no universal instruction to lower the rate whenever a model grows. If activations and gradients become nonfinite, first check normalization populations, projection norms, loss scaling and positive masks. If updates are finite but large relative to retained weights, reduce the peak rate or add a declared transition period. If a new branch remains near zero, inspect whether its opening scale receives gradients. If contrastive classification improves while a target probe worsens, examine shortcut cues and the positive relation before increasing model capacity. Similarity entropy and feature variance are diagnostics, not substitutes for task evaluation.

Use four comparisons where feasible: original structure with its recipe; changed structure with that recipe; changed structure with targeted adjustments; and original structure with comparable tuning effort. Existing published comparisons can support these distinctions; this report does not require executing them to explain the method. Failure after a small search does not prove a structural impossibility.

### 4.2 Transfer to grayscale inspection without destroying defect information

For a grayscale intensity image $x$, replicating it into three channels permits the original stem unchanged. An exactly equivalent single-channel stem for that initial input is obtained by summing the three input-channel kernel slices, provided preprocessing is otherwise identical. Preserve the rest of the encoder and its buffers. This equality concerns the initial deterministic forward map, not identical subsequent optimization: the parameterization and gradient updates have changed. Reset the adaptation optimizer and select its rate on development data.

If defects are tiny, a crop may remove them; if their contrast or blur is diagnostic, color/contrast/blur invariance is inappropriate. A complete conservative proposal is two full-field views with label-valid horizontal reflection, sampled independently with probability $0.5$, and additive noise sampled independently per pixel and view from $\operatorname{Uniform}[-\delta,\delta]$. Fix $\delta\ge0$ from acquisition tolerance in the saved $[0,1]$ intensity units, add noise before channel replication or the single-channel stem, and clip to $[0,1]$. No color jitter, grayscale conversion or crop is needed. Initialize or transplant the encoder as above, run the new schedule explicitly, and evaluate defect recall at a fixed validation-selected false-positive threshold, alongside a supervised or frozen-feature baseline. Two identical views are allowed mathematically, but can make instance identification too easy; vary only nuisance factors whose invariance is justified.

### 4.3 Transfer to fixed-length multichannel sensor windows

Consider operating-state classification where the label is constant across a fixed window and small timing offsets and measurement noise are nuisance variation. Split entire recording sessions before forming windows; reject missing or nonfinite samples in this bounded tutorial. Preserve channel identity and physical units in the schema. Fit statistics on the raw training records, counting each measurement once before overlapping windows are made. For the $M_c$ training measurements of channel $c$, use $\mu_c=M_c^{-1}\sum_t x_{tc}$ and the population scale $\sigma_c=\sqrt{M_c^{-1}\sum_t(x_{tc}-\mu_c)^2}$, accumulated in double precision. Require a nonempty fitting set, finite derived means/scales, strictly positive scales and finite standardized training values. A constant channel, underflowed scale or other failed check returns `invalid_preprocessing` before any model training or valid preprocessing artifact is produced. This deliberately bounded route rejects such channels rather than silently adding a floor or dropping them. Save valid means, scales, channel order and units; freeze them for validation and prediction. Standardize by $(x_{tc}-\mu_c)/\sigma_c$ and reject nonfinite transformed views before forwarding them.

Replace the image encoder with three one-dimensional convolutions of kernel width five, stride one and padding two, widths 64, 128 and 256, each followed by channelwise global BN and ReLU. Convolutional BN participants are all real views and their time positions. Average over time to produce a 256-dimensional $h$. Initialize from scratch with the convolution and BN rules above; image-kernel transplantation has no claimed equivalence. Use a $256\to256\to128$ head with the same head rules. For each source window, independently select uniformly among the allowed integer offsets for a declared length-$L$ interval within a slightly longer acquisition window. Add noise sampled independently across channels, time positions and views from $\operatorname{Uniform}[-\delta_c,\delta_c]$ in physical units before standardization, with no image-style clipping. Choose the maximum offset and each finite $\delta_c\ge0$ from the task's tolerance; do not introduce channel permutations or amplitude scaling if channel identity or amplitude defines the state.

The same global pairing, normalized loss, full gradients and optimizer apply. Start with a batch fitting memory and tune peak rate and temperature against a session-separated development probe; recompute update and warm-up counts. Export the encoder's time-averaged feature and fit the downstream classifier exactly as in §3.7. At prediction use the centered length-$L$ interval with no random noise. This is an implementable proposed transfer, not an established SimCLR result. It is unsuitable unchanged for forecasting, transient-event timing or labels that differ within the supposed positive window: the positive relation or pooled output must be redesigned first.

## 5. Specific limits and implementable improvements

### 5.1 False negatives: use a justified positive relation

Different source images may represent the same target class or entity. The base objective still repels them. Debiased contrastive learning addresses same-class contamination using a class-prior assumption and a corrected negative estimate. Its assumptions and tested recipe do not supply a trustworthy prior for every new domain. [R5, §3.1, §5.1](https://arxiv.org/pdf/2007.00224v3)

If reliable labels are available, supervised contrastive learning makes all same-class views positive and averages their log probabilities. That average is outside the logarithm; replacing it with a log of a summed positive probability changes the objective. [R6, §3.2, Equations 2–3](https://arxiv.org/pdf/2004.11362v5)

An implementable adaptation is to define $\mathcal P(i)$ from a verified equivalence relation, exclude self, and set $Y_{ij}=1/|\mathcal P(i)|$ on those positives. Keep all non-self candidates in the denominator and use

$$
L=-\frac1V\sum_i\frac1{|\mathcal P(i)|}
\sum_{j\in\mathcal P(i)}
\log\frac{\exp(s_{ij})}{\sum_{k\ne i}\exp(s_{ik})}.
$$

The paired augmentation ensures a nonempty positive set. Sample at least two distinct relation groups per batch so that separation remains meaningful. Preserve source IDs separately from relation IDs, and test that self is never a positive. The gradient formula in §3.4 still applies with this target matrix. Retain encoder/head parameters if adapting, reset optimizer state, and retune temperature and peak rate under a declared budget; more positives change the gradient distribution immediately. Downstream inference is unchanged. Class labels make this a supervised route. Entity IDs are useful only when the target should be invariant within that entity; treating all recordings from one patient as equivalent can erase disease-state changes. The bounded proposal needs reliable relation metadata, not training compute to be described.

### 5.2 Quadratic score memory: chunk rows without losing candidate gradients

For $V$ views and projection width $d$, the dense score matrix costs $O(V^2)$ storage and $O(V^2d)$ arithmetic. Keeping a larger candidate set is not equivalent to accumulating losses from smaller independent batches. Gradient-cache research separates loss-to-feature and feature-to-parameter derivatives, but its per-example encoder argument does not automatically apply to training BN, which couples examples. [R7, §§3.1–3.4](https://arxiv.org/pdf/2101.06983v2)

The following narrower proposal is exact in real arithmetic for the stated objective: retain the complete encoder/head computation graph and chunk only score rows. Let $c$ be the row-chunk size. For chunk $I$, compute its stable softmax against **all** candidates and form $Q_I=(P_I-Y_I)/(V\tau)$ with the diagonal excluded.

~~~text
ROW_CHUNKED_CONTRASTIVE_BACKWARD(views, partner, verified_relation_ids=None):
    U = full_global_forward_and_unit_normalization(views)  # retain graph
    G = zeros_like(U); total_loss = 0
    for row_indices I in a partition of all view indices:
        scores = dot(U[I], transpose(U)) / temperature
        exclude each row's own global column
        require at least two verified groups when using relation IDs
        logP = log_softmax(scores with self excluded, axis=columns)
        Y = zeros_like(scores); P = exp(logP)
        for r,i in enumerate(I):
            J = [partner[i]] if relation IDs absent else [j for j!=i if relation[j]==relation[i]]
            require len(J)>0
            Y[r,J] = 1/len(J); row_losses[r] = -mean(logP[r,J])
        Q = (P-Y)/(global_view_count*temperature)
        G[I] += Q @ U                  # anchor contributions
        G += transpose(Q) @ U[I]        # candidate contributions
        total_loss += sum(row_losses) / global_view_count
    propagate G through the retained U graph exactly once
    perform one optimizer update and one BN-state commit
    return total_loss
~~~

For two different source images with the same verified identity, each represented by two views, one anchor has three positive columns. Each receives target mass $1/3$. Other identities in the batch still contribute to the denominator and candidate gradient. This extension requires the equivalence labels that ordinary SimCLR does not use.

Here $G$ is the numerical seed for a vector-Jacobian product; do not differentiate the seed construction again and count second-order terms. The retained graph includes unit normalization and BN. Route accumulated feature gradients to their owners and aggregate parameter gradients under the convention in §3.4. This reduces score working storage to $O(cV+Vd)$ while retaining the encoder activation graph and quadratic score arithmetic. It does **not** solve encoder-activation memory. Replaying encoder chunks with different BN statistics would break the equality. Compare dense and chunked losses and gradients on a tiny batch when implementing; the algebra above is the present evidence, and no such implementation check was run here.

### 5.3 View information and feature competition are structural limits

An augmentation that removes the only label-relevant signal cannot teach a projected feature to recover that signal from the transformed input. Increasing width does not reverse this deletion. The encoder before the head may retain more information on uncorrupted inputs, so a failure in $z$ should not automatically be attributed to $h$. The concrete repair is to restrict transformations or use a task-justified relation between views, then compare both feature endpoints and downstream outputs. Another possible repair, region-level matching, would require a specified correspondence rule and aggregation target; without those dependencies it remains a direction, not a completed implementation in this report.

The original pipeline also compresses every image to a global average. A dense localization task needs a spatial output contract, not merely a classifier attached to $h$. SimCLR can learn useful local features, so this is a limitation of the supplied readout, not proof that local information is absent everywhere in the encoder. This report supplies complete global classification routes; a full dense predictor is outside that declared scope.

## 6. Cost, residual gaps and adoption record

Pretraining encodes two views per source and retains their backward state. Beyond the encoder, the two-layer head costs approximately $O(V D^2+V Dd)$ arithmetic and the dense objective $O(V^2d)$. Distributed training communicates embeddings and their gradients, normalization statistics across layers, and parameter gradients. Optimizer buffers and normalization state also occupy memory. A deployment classifier removes the projection and contrastive matrix entirely: one deterministic encoder pass and an affine head produce each prediction. Evaluate that deployment cost separately from pretraining cost.

Important remaining boundaries are explicit. Exact replication of P1's broadened augmentation policy in Appendix B.2 is incomplete because the stated extra operations do not fully specify their probabilities, strengths and order. The complete default policy remains covered. Portable preprocessing and initializer choices are identified as choices rather than hidden historical facts. Transfer scores require their dataset-specific metrics and search protocols; the report teaches complete classifier procedures without claiming those scores. Proposed modifications have no measured benefit here. No missing training dataset or accelerator was treated as a reason to omit the implementation logic.

| Evidence item | Status |
| --- | --- |
| Supplied manuscript and all architecture, algorithm and result figures | Read; page-level record linked above |
| Pinned author-code semantics | Inspected as text; version differences recorded |
| Method and adaptation derivations | Analytical, with explicit state and output contracts |
| Numerical formula parsing and document checks | Recorded in support after author checks |

| Executed model, convergence or target benefit | Not evaluated |

## 7. Sources and review status

P1 is the supplied [SimCLR v3 manuscript](https://arxiv.org/abs/2002.05709v3). C1 is the [pinned author repository](https://github.com/google-research/simclr/tree/383d4143fd8cf7879ae10f1046a9baeb753ff438), particularly `objective.py`, `model.py`, `model_util.py`, `resnet.py`, `lars_optimizer.py`, `data.py`, `data_util.py` and `run.py`; the README and dependency declaration were also read. External sources R1–R7 are linked at the decisions they support.

Document acceptance does not certify an executed implementation or model performance.
