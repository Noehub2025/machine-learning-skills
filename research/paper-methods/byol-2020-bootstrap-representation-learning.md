# Bootstrap Your Own Latent: learning and modifying a moving-target representation

## Conclusion and scope

Bootstrap Your Own Latent (BYOL) learns an image encoder by predicting another augmented view's representation. Its defining construction combines an online encoder, projector and predictor with a separate encoder–projector target, stopped target gradients, and an exponential moving average of online parameters. The loss uses positive pairs without a negative-pair denominator. The exported representation is the **online encoder's** output, before the projector. This is a training method, not a replacement for the encoder architecture. [P1, Sections 3–4](https://arxiv.org/abs/2006.07733v3)

Use it when unlabeled observations are available and two transformations can preserve the information needed downstream. It does not remove the need to choose appropriate transformations, normalization or training scales. In particular, low prediction loss does not establish useful representations: a constant representation can also minimize the objective. The original experiments support a working combination of components; they do not prove that the moving average alone prevents collapse.

This report reconstructs the supplied 35-page arXiv v3, dated 10 September 2020, including Appendices A–J. The filename and publication year are 2020. Later author code is pinned separately. The tutorial makes explicit choices where the manuscript and release differ. No model was implemented or trained for this report.

## Method coverage

| Component | Treatment and reason |
| --- | --- |
| Two augmented views, asymmetric prediction, normalized regression, target update | Reconstructed completely; these determine the learned objective and its gradients. |
| Encoder, projector, predictor, normalization and optimizer | Concrete ResNet-50 construction with declared initialization and state ownership; needed to distinguish operationally different BYOL implementations. |
| Linear evaluation and supervised adaptation | Complete frozen-feature and fine-tuning contracts, including selection, failed runs and final predictions. |
| Changes to batch size, heads, depth, normalization and modality | Implementable changes with initialization, first-gradient behavior, coupled training and comparisons. |
| Original detection, segmentation and depth benchmarks | Evidence for transfer, with exact scope stated. Their complete inherited task systems are not BYOL innovations. A complete dense classification adaptation is supplied below; reproducing every historical detector or depth decoder is outside this report. |
| Optimal-predictor argument and appendix variants | Assumptions and contradictory source details are resolved without treating theoretical simplifications as the actual nonlinear algorithm. |

## Construction and development

Start with a shared encoder that processes two transformations of one image. Simply minimizing the distance between both trainable outputs admits constant solutions. SimCLR adds other images to a contrastive denominator, compares normalized projected features, and differentiates through both views and all participating candidates. BYOL instead makes one side a stopped target, adds an online prediction head, and slowly changes the target's parameters. The encoder, augmented-view pairing, projection head and large-batch optimization are inherited ingredients; their combination and learning dynamics are the contribution. The retained [SimCLR study](simclr-2020-contrastive-visual-learning.md) explains that predecessor's full gradient and normalization contract.

Mean Teacher already updated a teacher from student weights after the student's optimizer step. It combined supervised classification with consistency between perturbed class predictions. BYOL transfers the moving-target idea to unlabeled representation prediction, adds the predictor, and exports the online representation. Chronology alone does not establish exclusive priority for every ingredient. [M1, Section 2 and Appendix B.1](https://arxiv.org/pdf/1703.01780)

Later work changes the causal judgment. SimSiam obtains useful representations without an averaged target, but also changes the heads, optimizer, initialization and loss scale. It is evidence against universal necessity of the moving average, not evidence that setting BYOL's retention to zero preserves performance under its original recipe. [S1, Sections 3–4 and Appendix A](https://arxiv.org/pdf/2011.10566)

A later BYOL study replaces batch-dependent normalization with group normalization and weight standardization, obtaining 73.9% ImageNet linear accuracy versus 74.3% for its standard comparison. It also reports a weaker but noncollapsed normalization-free variant with a data-dependent initialization and longer warm-up. Thus batch statistics are not a necessary source of implicit negatives, while a naive deletion of normalization can still fail. [R1, Sections 3.1–3.3](https://arxiv.org/pdf/2010.10241)

Tian, Chen and Ganguli analyze simplified linear networks and propose DirectPred. Their reduced dynamics require assumptions including proportional target weights, isotropic data/augmentation and a symmetric predictor. The analysis motivates examining predictor speed, decay and target speed together; it does not establish a universal stability theorem for a nonlinear ResNet with batch normalization. [T1, Sections 3–4](https://proceedings.mlr.press/v139/tian21a/tian21a.pdf)

## What the diagrams establish

The supplied figures and adjacent tables were visually inspected, rather than inferred from extracted text.

| Location | What the visual establishes | Engineering consequence |
| --- | --- | --- |
| Figure 2, p. 4; Figure 8, p. 32 | Encoder, projector and predictor are distinct; the target path stops before the predictor; the target receives the opposite view and has no gradient arrow. | Do not average predictions, train the teacher by backpropagation, or deploy the prediction head as the representation. Symmetrization repeats the cross-view comparison. |
| Algorithm 1, p. 16 | Online update precedes target averaging; the two directions contribute to one loss. | Averaging the old online parameters creates an extra delay. Two optimizer steps, one per direction, define another method. |
| Figure 3, p. 8 | Batch-size results and removed augmentations concern particular 300-epoch ablations; the batch experiment uses accumulation to preserve an effective batch of 4,096. | Smaller forward batches are not the same experiment as smaller optimizer batches. Color robustness does not authorize arbitrary semantic changes. |
| Figures 1 and 6, pp. 1 and 21 | Performance is plotted against model scale; Figure 6 also strengthens the supervised comparison. | More parameters, compute and a weaker supervised recipe can change apparent gaps. |
| Figures 4–5, pp. 18–19 | Label fraction changes the benefit of model scale; wider models can lower training loss while raising validation loss. | Diagnose overfitting before adding width or extending fine-tuning. |
| Figure 7, p. 29 | Removing output normalization allows projected norms to grow greatly; the norm axis is logarithmic. | Track magnitude as well as loss and feature variation. This plot concerns loss-vector normalization, not removal of every internal normalization layer. |

Tables 1–22 were inspected in the context of their captions and recipes. These include main classification/transfer comparisons, normalization and head ablations, target/predictor variants, and predictor learning-rate multipliers. Detailed locators are in the source record.

## Evidence and possible causes

The original ordinary-width ResNet-50 obtains 74.3% top-1 and 91.6% top-5 ImageNet linear accuracy after 1,000 pretraining epochs; the paper's SimCLR comparison is 69.3% top-1. This is evidence for the complete systems under their respective recipes, not an isolated effect of removing negatives. The head, objective, optimizer scales, teacher work and augmentation also differ. Larger BYOL models reach higher scores with different capacity and cost. [P1, Table 1 and Appendix E](https://arxiv.org/abs/2006.07733v3)

| Question | Observation | Supported judgment and competing explanation |
| --- | --- | --- |
| Is the predictor incidental? | With the standard recipe, removing or simplifying it can sharply reduce quality; two-layer projector and predictor give 72.5% in the 300-epoch head ablation. | Prediction asymmetry and its optimization matter. This does not identify whether nonlinear capacity, conditioning or relative learning speed dominates. [P1, Tables 5, 14, 19–22] |
| Must the teacher be slow? | Appendix I recovers useful performance without averaging by increasing predictor learning rate; Table 21 reports 66.6% at a multiplier of ten, below the 72.5% reference. | Target speed and predictor speed interact. The manuscript contains different near-chance values for nominally similar no-average conditions, so avoid treating one exact collapse score as universal. [P1, Table 5a versus Table 19; Appendix I] |
| Are negatives intrinsically harmful? | With the BYOL components, a contrastive temperature of 0.1 hurts, while other tested temperatures recover about 72.7%. | A loss replacement changes tuning requirements. The ablation cannot justify rejecting all negative-pair objectives. [P1, Table 5b; Appendix F.4, Table 18] |
| Is batch size irrelevant? | Accumulated forward batches of 256 remain close to the reference; 64 falls to 59.7% in Table 16. A separate 1,000-epoch batch-512 recipe reaches 73.7% with altered learning rate and target retention. | No negative denominator removes one batch dependence, but batch normalization and optimization remain. [P1, Figure 3a; Appendices F.2, G] |
| Are the representations universally superior? | Transfer depends on the dataset and evaluation protocol. Some SimCLR reproductions slightly exceed BYOL on particular Table 3 entries; Table 4 depth relative error is slightly worse than supervised pretraining. | Preserve per-task metrics and conditions. A blanket claim of superiority would overstate the evidence. [P1, Tables 3–4, 11–13] |

The original optimal-predictor argument uses an unnormalized, unsymmetrized squared loss and an ideal conditional expectation. Its general pointwise conditional-variance inequality is too strong. What holds is the expected relation

$$
\mathbb{E}[\operatorname{Var}(T\mid Z,U)]\leq\mathbb{E}[\operatorname{Var}(T\mid Z)],
$$

for a square-integrable target $T$, representation $Z$ and extra information $U$. It follows from total variance; it need not hold at every individual conditioning value. Nor does it prove stability while a finite predictor, encoder and teacher change together. A constant nonzero prediction and matching target have zero normalized regression loss. Successful dynamics must avoid that solution; the objective does not prohibit it. These are deductions, not reproduced experiments.

To distinguish explanations, compare the original system, one changed component under the original recipe, that component with targeted retuning, and the original system with equal tuning effort. Keep data, augmentations, encoder size, probe protocol and total compute visible. Low loss, nonzero feature variance and downstream quality answer different questions. Failure after retuning is still not a unique diagnosis of insufficient capacity.

## Implement the method

### 1. Define views, representation and parameters

Let $N$ be the number of source images per optimizer update in the basic no-accumulation construction. Each RGB image produces independent views $v_i$ and $v'_i$ of size $224\times224\times3$. The online encoder $f_\theta$ returns $y_i\in\mathbb{R}^{2048}$; projector $g_\theta$ returns $z_i\in\mathbb{R}^{256}$; predictor $q_\theta$ returns $p_i\in\mathbb{R}^{256}$. The target has matching $f_\xi,g_\xi$, but needs no predictor. Here $\theta$ contains all online parameters; $\xi$ contains only parameters corresponding to the encoder and projector. Batch Normalization (BN) means normalization using current batch statistics during training and stored statistics during evaluation.

The base image pipeline accepts finite RGB channels in that order, stored as unit-range floating values. Decode ordinary eight-bit RGB images, convert to floating point and divide by 255 **once**, before crop, resize or color operations. Accept already floating images only when their values lie in $[0,1]$, without dividing again. Reject empty images, nonfinite or out-of-range inputs and unsupported channel/range formats before any model-state update; require a recorded conversion for other formats rather than guessing their scale. Reject invalid zero-sized crop geometry as well. All base pretraining, probe and deterministic evaluation paths share this contract. The separate grayscale sensor proposal defines its own physical-range conversion below and does not apply this byte conversion a second time.

The taught ResNet-50 follows the pinned author torso and the explicitly inspected Haiku block: a 64-channel $7\times7$ convolution with stride two, BN, rectified linear unit (ReLU), and $3\times3$ max pooling with stride two. Four stages contain $(3,4,6,3)$ bottleneck blocks with output widths $(256,512,1024,2048)$ and first-block strides $(1,2,2,2)$. Each bottleneck uses $1\times1$, $3\times3$, $1\times1$ convolutions with inner width one quarter of its output. The stage stride is in the middle convolution. BN follows each convolution; ReLU follows the first two and the residual addition. Each stage's first shortcut uses a stride-matched $1\times1$ convolution and BN without a pre-addition ReLU. Other shortcuts are identities. Convolutions have no bias. Global spatial averaging yields $y$. [C1, `utils/networks.py`](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/byol/utils/networks.py), [H1, `BlockV1`](https://github.com/google-deepmind/dm-haiku/blob/0673817149470d19d4c03de4a45e6409f214b61d/haiku/_src/nets/resnet.py)

Use the release's `SAME` geometry: for input length $n$, effective kernel size $k$ and stride $s$, output length is $o=\lceil n/s\rceil$, total padding is $P=\max((o-1)s+k-n,0)$, and left/right padding is $(\lfloor P/2\rfloor,P-\lfloor P/2\rfloor)$. Convolution pads with zero; max pooling ignores padded positions. This differs from fixed symmetric padding at some strided layers. For example, a length-56, kernel-three, stride-two convolution has total padding one and its first window starts at input index zero, rather than at minus one. Do not silently reuse another ResNet implementation's sampling centers.

The projector is affine $2048\rightarrow4096$, BN, ReLU, then bias-free linear $4096\rightarrow256$. The predictor is affine $256\rightarrow4096$, BN, ReLU, then bias-free linear $4096\rightarrow256$. Neither output has BN or ReLU. The first affine bias is retained because the inspected release has it. Initialize convolutional and linear weights from a zero-mean normal truncated at two pre-truncation standard deviations, with scale $1/\sqrt{\mathrm{fan\_in}}$; initialize present biases to zero, all BN scales to one and offsets to zero. The truncated distribution's realized standard deviation is smaller than its scale parameter. This specifies inspected-library semantics, not a claim that every historical run pinned that library version.

**Version choice:** the author README says the paper used final-residual BN scale one and warns about the library's later zero-scale default. Restore scale one for this reconstruction. Initialize the online model once and copy its encoder/projector parameters into the target, matching Appendix J's same-seed construction. The pinned release instead initializes the two networks independently. Both are documented possibilities; the tutorial uses copying. Do not mix the release's independent initialization with a claim of initial equality. [C1, README](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/byol/README.md)

### 2. Construct the two view distributions

For each unit-range input view, sample crop area fraction uniformly from $[0.08,1]$ and aspect ratio log-uniformly from $[3/4,4/3]$. Compute rounded crop width and height from area and ratio, cap them independently at the image dimensions, sample a valid integer offset, and resize the selected crop bicubically to $224\times224$. Clamp only the resulting interpolation overshoot to $[0,1]$; clipping is not a substitute for byte-to-unit conversion. This follows the release's capped crop, rather than an unspecified retry-and-fallback crop. Apply horizontal flip with probability $0.5$.

With probability $0.8$, apply the following four color operations in a uniformly random order, clipping RGB values to $[0,1]$ after each operation: add a brightness offset uniform in $[-0.4,0.4]$; scale contrast around each channel's spatial mean by a factor uniform in $[0.6,1.4]$; multiply the saturation component in hue–saturation–value color coordinates by a factor uniform in $[0.8,1.2]$ and clip that component to $[0,1]$; add a hue offset uniform in $[-0.1,0.1]$ modulo one. Independently convert to grayscale with probability $0.2$, using $0.2989R+0.587G+0.114B$ replicated into three channels. Saturation is not interpolation with that luminance image.

Blur with a normalized separable $23\times23$ Gaussian kernel, standard deviation uniform in $[0.1,2]$ and zero `SAME` padding. Blur probabilities are one for the first view and $0.1$ for the second. Solarization has probability zero and $0.2$, respectively: replace each channel value $x\geq0.5$ by $1-x$. Use independent randomness per image, view and operation. Finally normalize channels by means $(0.485,0.456,0.406)$ and standard deviations $(0.229,0.224,0.225)$. Augmentation and image normalization are separate operations. [P1, Appendix B, Table 6](https://arxiv.org/abs/2006.07733v3); [C1, augmentation](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/byol/utils/augmentations.py) and [dataset](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/byol/utils/dataset.py)

```text
view(image, slot, rng):                            # slot = 1 or 2; independent rng per image
    H,W = dimensions(image); area = uniform(0.08,1)*H*W
    ratio = exp(uniform(log(0.75),log(4/3)))
    h = min(H,round(sqrt(area/ratio))); w = min(W,round(sqrt(area*ratio))); require h,w > 0
    r = uniform_integer(0,H-h); c = uniform_integer(0,W-w)
    x = clip(resize_bicubic(image[r:r+h,c:c+w],224,224),0,1)
    if Bernoulli(0.5): x = horizontal_flip(x)
    if Bernoulli(0.8):
        for op in random_permutation([brightness,contrast,saturation,hue]):
            if op == brightness: x += uniform(-0.4,0.4)
            if op == contrast: m = spatial_mean_per_channel(x); x = m+uniform(0.6,1.4)*(x-m)
            if op == saturation or op == hue:
                h,s,v = rgb_to_hsv(x)
                if op == saturation: s = clip(s*uniform(0.8,1.2),0,1)
                else: h = (h+uniform(-0.1,0.1)) mod 1
                x = hsv_to_rgb(h,s,v)
            x = clip(x,0,1)
    if Bernoulli(0.2): x = repeat_channels(0.2989*x.R+0.587*x.G+0.114*x.B,3)
    if Bernoulli(1 if slot==1 else 0.1): x = separable_gaussian(x,uniform(0.1,2),width=23,pad=zero)
    if slot==2 and Bernoulli(0.2): x = where(x>=0.5,1-x,x)
    return (x-[0.485,0.456,0.406])/[0.229,0.224,0.225]
```

This is an ImageNet recipe. Its asymmetry is configurable, not the definition of BYOL: Appendix F.3, Table 17 also obtains 72.5% with the tested symmetric blur/solarization distribution. Record the exact distribution when changing domains.

### 3. Keep parameters, normalization statistics and optimizer state distinct

Online and target networks own separate BN buffers. During pretraining, each processes view one and then view two, using current statistics for each forward call and updating its own buffers twice. In each view, convolutional BN averages over images and spatial positions; head BN averages over images. Synchronize sufficient statistics across devices for that view, with correct example counts. Do not concatenate both views into a single BN group while claiming the same computation. Target forwards run without an automatic-differentiation graph but still in training mode. [C1, `_forward`, `_loss_fn`, `_update_func`](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/byol/byol_experiment.py)

Before any state-changing forward, require at least two source images in each actual synchronized head-BN group. A device-local batch of one is admissible when synchronization includes other images; a global group of one is not. Two is a necessary configuration condition, not a guarantee of useful variation. Gradient accumulation does not enlarge a forward's BN group. For a genuine singleton requirement, use the separately specified batch-independent recipe below.

For a concrete library-matched buffer convention, maintain a call count $c$ and zero-initialized hidden averages $h_\mu,h_v$ per BN layer. For each training call, compute population mean $\mu$ and variance $v$; set $c\leftarrow c+1$, $h_\mu\leftarrow0.9h_\mu+0.1\mu$, $h_v\leftarrow0.9h_v+0.1v$. Stored evaluation statistics are $h_\mu/(1-0.9^c)$ and $h_v/(1-0.9^c)$. The training output is $\gamma(x-\mu)/\sqrt{v+10^{-5}}+\beta$. Do not count shape-initialization forwards as data updates in this tutorial. Evaluation before a valid statistics update is an invalid model state. The release's actual initialization path may create buffers through a dummy forward; this tutorial's explicit counter-zero policy removes that ambiguity.

The target's trainable BN scale and offset **are** averaged with matching online parameters. Its running means, variances and counters **are not** averaged; they come from target forwards. Stop-gradient is not equivalent to freezing all state. During recomputation for memory savings, replay the same views/statistics and suppress duplicate buffer updates. During a frozen downstream probe, freeze both encoder parameters and its BN buffers and use stored statistics.

### 4. Compute the loss and take one joint update

Define $\nu(a)=a/\sqrt{\max(\sum_j a_j^2,10^{-12})}$ for one feature row and $\operatorname{sg}$ as stop-gradient. The objective is

$$
L=\frac1N\sum_{i=1}^{N}\left[
\left\|\nu(q_\theta(g_\theta(f_\theta(v_i))))-\operatorname{sg}\nu(g_\xi(f_\xi(v'_i)))\right\|_2^2
+\left\|\nu(q_\theta(g_\theta(f_\theta(v'_i))))-\operatorname{sg}\nu(g_\xi(f_\xi(v_i)))\right\|_2^2
\right].
$$

Average over source images after summing directions. Dividing by twice the number of images changes the gradient scale. Squared distance after the stated normalization is authoritative. Only when both squared row norms are strictly above the floor does the identity $\|\nu(a)-\nu(b)\|_2^2=2-2\nu(a)^\top\nu(b)$ have a constant squared-norm term and the same gradient. A negative-cosine alternative must retain the factor two and respect this domain. At or below the floor, retain the variable squared-norm terms or label the replacement a different numerical objective. The floor defines behavior at zero, but is not a remedy for collapse. Log pre-normalization norms and feature variation.

Use Layer-wise Adaptive Rate Scaling (LARS) with momentum $0.9$, trust coefficient $10^{-3}$ and the explicit update below. For a non-bias, non-normalization parameter tensor $w$, form $u=\nabla_w L+\lambda w$; if both norms are positive, multiply $u$ by $10^{-3}\|w\|_2/\|u\|_2$, otherwise use multiplier one. Exclude biases and BN affine parameters from **both** decay and this rescaling. Update velocity $m\leftarrow0.9m+u$ and $w\leftarrow w-\eta(k)m$. These are tensor-wise norms, and decay is included before trust rescaling. They are not AdamW-style decoupled decay. Gradients must represent the global example mean, with no second averaging factor. [C1, optimizer](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/byol/utils/optimizers.py)

Let $k$ count committed optimizer updates, $K$ be the declared total, and $K_w$ be warm-up updates. Require $0\leq K_w<K$. With peak $\eta_p$, use

$$
\eta(k)=\begin{cases}
\eta_p k/K_w,&k<K_w,\\
\frac{\eta_p}{2}\left[1+\cos\!\left(\pi\frac{k-K_w}{K-K_w}\right)\right],&k\geq K_w,
\end{cases}
\qquad
\tau(k)=1-(1-\tau_0)\frac{1+\cos(\pi k/K)}{2}.
$$

For zero warm-up use only the second branch with $K_w=0$. The historical 1,000-epoch settings are $N=4096$, $\eta_p=0.2N/256=3.2$, $\lambda=1.5\times10^{-6}$, ten warm-up epochs and $\tau_0=0.996$. The 300-epoch ablations instead use base learning rate $0.3$, decay $10^{-6}$ and retention $0.99$. Compute update counts from the declared sample stream, rather than rounding each epoch inconsistently. These are published reference settings, not universal defaults. The final performed step is $k=K-1$; schedules attain their mathematical endpoint at $K$. [P1, Section 3 and Appendix F; C1, configs and schedules]

After the online optimizer candidate, update matching target parameters by $\xi_{k+1}=\tau(k)\xi_k+(1-\tau(k))\theta_{k+1}^{f,g}$. The predictor has no teacher counterpart. A retention near one is a slow teacher; do not confuse it with the complementary update fraction used in Appendix J.

```text
initialize online encoder, projector, predictor; copy encoder/projector to target
initialize separate normalization buffers, zero optimizer velocities, k = 0
save architecture, preprocessing, seeds, stream order and total update budget
while k < K:
    snapshot all committed learning state and the sample/random cursors
    read N source images; validate synchronized head-BN group sizes before forwarding
    for t in [1,2]:
        images_t = stack(view(image[i],t,independent_rng[i,t]) for i in range(N))
        for side in [online,target]:           # each side owns BN state; target under no gradient
            y = spatial_mean(resnet50_torso[side](images_t, training_BN), axes=[height,width])
            z = ReLU(BN[side,projector](y @ W1[side] + b1[side])) @ W2[side]
            if side == online: p[t] = ReLU(BN[online,predictor](z @ Wp + bp)) @ Wq
            else: target_z[t] = stop_gradient(z)
    unit(a) = a / sqrt(max(sum_features(a*a), 1e-12)) per row
    numerator = sum_i(sum_features((unit(p[1][i])-unit(target_z[2][i]))**2)
                    + sum_features((unit(p[2][i])-unit(target_z[1][i]))**2))
    L = global_sum(numerator)/global_number_of_images
    for each online tensor w with global mean gradient g:
        u = g
        if w is neither bias nor BN affine parameter:
            u += lambda*w
            if norm2(w)>0 and norm2(u)>0: u = u*(0.001*norm2(w)/norm2(u))
        m_new[w] = 0.9*m[w]+u; online_new[w] = w-eta(k)*m_new[w]
    for each target encoder/projector tensor w:
        target_new[w] = tau(k)*target_old[w]+(1-tau(k))*online_new[matching w]

    check loss, gradients, parameters, velocities, norms and all derived buffers
    if any required value is nonfinite, shapes disagree, or statistics are invalid:
        restore the entire snapshot; record failure outside rollback; stop this run
    commit both parameter sets, both buffer sets, velocities and cursors; k += 1
    checkpoint with k denoting the NEXT update and the complete recovery state
if k == K and state is valid:
    return completed online encoder + its buffers + preprocessing + metadata
else:
    return failed status and last valid recovery state; do not label it a trained model
```

For one cross-view pair of orthogonal unit vectors, the squared distance is 2. Two such directions contribute 4 per source image. At teacher retention 0.5, a target parameter of 2 and a newly updated matching online parameter of 4 give a target candidate of 3. The predictor contributes no matching target tensor. [C1 at f5de0ed, `_forward`, `_loss_fn`, and `_update_func`](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/byol/byol_experiment.py)

This original pseudocode omits the release's optional online supervised monitor. That monitor uses a classifier on stopped encoder features and does not train the representation with labels; it is not needed for BYOL. The release also computes unused target predictor/classifier outputs because it reuses a common forward function. Removing those unused paths leaves the active representation objective unchanged. The tutorial's complete recovery state includes the sampler cursor; the release's checkpoint stores network/optimizer state, step and random key but does not establish exact input-stream replay.

### 5. Trace an error-revealing update

For one image, suppose normalized online predictions are $(1,0)$ and $(0,1)$, and opposite-view normalized targets are $(0,1)$ and $(1,0)$. Each squared distance is two, so the summed-direction loss is four. For the first prediction before normalization, the gradient is $(0,-2)$ when its norm is one; the target gradient is zero. A half-averaged implementation halves that gradient. Other images also affect online gradients through BN statistics, even though the regression terms have no explicit cross-image denominator.

This is one image's contribution within an admissible group, not a singleton BN run. With only one synchronized source image, every hidden head-BN coordinate equals its mean; its normalized output is the zero-initialized offset. ReLU and the bias-free output layer then produce zero projections and predictions on both networks. The squared loss and task gradients are zero; accumulating more such forwards cannot repair them. Decay may still move weights, so detecting finite parameter movement would not establish learning.

For a separate numerical boundary, take prediction $a=(5\times10^{-7},0)$ and detached target $b=(1,0)$. Then $\nu(a)=(0.5,0)$ and $\nu(b)=(1,0)$. Squared distance is $0.25$, with first-coordinate derivative $-10^6$; the substituted expression $2-2\nu(a)^\top\nu(b)$ equals one, with derivative $-2\times10^6$. The protected-norm boundary therefore changes gradients, even though both calculations are finite.

At the first warm-up update, $\eta(0)=0$: parameters do not move, but velocity and two BN updates are committed. With copied encoder/projector initialization, the target parameter average remains equal at that step. The first parameter movement occurs at a later positive learning rate. If a scalar online weight then changes from two to three with target weight two and retention $0.9$, the new target is $2.1$; averaging the old online weight incorrectly leaves it at two. The target BN buffers still reflect its own forwards, not the online candidate. These are analytical traces, not executed tests.

### 6. Produce a usable representation and task prediction

The representation artifact contains the online encoder architecture, parameters, BN buffers, input normalization and crop policy. At inference, do not augment stochastically or update BN. First apply the same RGB unit-range input contract. For the release-style classifier evaluation, center-crop a square of side $\lfloor(224/256)\min(H,W)\rfloor$, with offset $\lfloor(H-\mathrm{side}+1)/2\rfloor$ and its width equivalent, resize bicubically to 224, clamp interpolation overshoot, normalize channels and globally pool the encoder. This produces an unnormalized 2,048-dimensional vector, not a class prediction.

For a complete linear probe, attach affine logits $a=Wy+b$ for the task's $C$ mutually exclusive classes, with a fresh nonzero fan-in initialization for $W$ and zero bias. Freeze encoder parameters and buffers. Train mean softmax cross-entropy with Nesterov momentum: $m\leftarrow0.9m+g$, then $w\leftarrow w-\eta(g+0.9m)$, without weight decay. Use the random crop/flip training transform but no pretraining color/blur/solarization. P1's ImageNet reference uses 80 epochs, batch 1,024, cosine decay without warm-up and a base-learning-rate search over $\{0.4,0.3,0.2,0.1,0.05\}$. This report declares batch scaling by $N/256$, as the release does, and records it as part of the chosen protocol.

Use training labels for fitting and a separate validation split for choosing the rate. Rank valid completed candidates by validation top-1, then lower validation cross-entropy, then a fixed configuration order. Exclude failed candidates; if none remain, return `no_valid_probe` with diagnostic records, not an arbitrary model. Refit the selected configuration on training plus validation only if that policy was declared before assessment, using its selected duration; otherwise retain its training-only classifier. Assess once on the held-out test set. Return encoder/buffers, classifier, preprocessing, class mapping and selection provenance. Final probabilities are softmax of logits and class prediction is argmax with a fixed class-index tie rule. Aggregate accuracy by total correct examples divided by total examples, not the mean of differently sized batch accuracies.

```text
fit_probe(completed_online_encoder, candidate_rates):
    frozen = restore encoder weights, BN buffers, channel transform from completed artifact
    for rate in candidate_rates:
        initialize affine head W,b and zero velocity
        for each scheduled labeled training batch:
            y = spatial_mean(frozen(random_crop_flip(images), eval_BN), axes=[height,width])
            o = y @ W+b; L = mean_i(logsumexp(o[i])-o[i,label[i]])
            g = gradient(L,[W,b]); m = 0.9*m+g; [W,b] -= rate_at_step*(g+0.9*m)
        on validation: use deterministic center crop, saved BN, class-order argmax and actual counts
        retain finite completed head with highest top1, lowest cross_entropy, then first configured rate
    if no such head: return no_valid_probe
    prediction(x) = softmax(spatial_mean(frozen(eval_transform(x), eval_BN)) @ best.W + best.b)
    return frozen, selected head, prediction and saved_class[first_argmax(prediction(x))]
```

The frozen artifact uses the online torso. The target, predictor and projector are training components. [Author evaluation implementation](https://github.com/google-deepmind/deepmind-research/blob/f5de0ede8430809180254ee957abf36ed62579ef/byol/eval_experiment.py)

P1 uses a 10,009-image local training holdout for probe tuning; the later release uses 10,000 and defaults to training on all training images with repeated evaluation on the official 50,000-image validation split, called `TEST` there. Its default monitoring loop does not implement the paper's complete tuning protocol. Unsupervised pretraining can include the local probe-validation images without their labels, which must be disclosed; test images remain excluded. A frozen probe is different from the optional jointly trained online classifier. The optional Appendix C clipped-logit/regularized probe is another evaluation protocol, not the main baseline. [P1, Appendix C; C1, README, `eval_experiment.py`, `utils/dataset.py`]

For fine-tuning, load the online encoder and buffers, replace the head with a fresh task classifier, and allow gradients into the encoder. Choose whether BN statistics update before fitting; small batches often make that a consequential choice. Use the supervised adaptation convention below to select rates, duration and decay, with the probe's final-return rule. A zero classifier gives zero encoder gradient on the first step, while its own weights can learn; a small nonzero classifier lets both paths learn immediately. Neither initialization guarantees preservation of old class predictions. Multi-label targets require independent sigmoid logits and an observed-label mask; do not reuse a mutually exclusive softmax objective for PASCAL VOC labels. A complete multi-label benchmark reproduction is outside this report's worked task proposals.

**Supervised adaptation convention for the proposals below.** Use the probe's Nesterov update with momentum $0.9$, adding coupled decay to convolutional/linear weights before updating velocity; exclude biases and normalization affine parameters from decay. Start with zero optimizer slots. Before fitting, declare batch size, validation cadence, a maximum update budget $K_s\geq20$ and a finite search budget. A concrete proposed search uses actual head peak rates $\{10^{-4},10^{-3},10^{-2}\}$, backbone-to-head rate ratios $\{0.1,1\}$, decay $\{0,10^{-4}\}$, durations $\{\lfloor K_s/2\rfloor,K_s\}$, and warm-up fractions $\{0,0.05\}$, with cosine decay over each selected duration. These are candidate starts, not published optima; a stable optimum at a grid edge motivates an expanded range only within a predeclared equal tuning budget for the baseline. They are actual rates, without hidden batch scaling.

Compare a fully frozen encoder with a two-stage fit. In the two-stage fit, use the first $\max(1,\lfloor0.1K'\rfloor)$ of the selected $K'$ updates for the new head with encoder parameters and buffers frozen, then unfreeze the encoder for the remaining updates. Reset all optimizer velocities at that transition and restart each stage's selected warm-up/cosine schedule over that stage's length. Convert warm-up fraction $r$ to $K_w=\lfloor rK_{\mathrm{stage}}\rfloor$ for each positive stage length; a one-update stage therefore uses the zero-warm-up branch and starts at its peak rate. BN either stays frozen throughout or updates only in the unfrozen stage, as a predeclared candidate; persist that choice. Use one global mean gradient and the base procedure's candidate-state checks and rollback-before-failure return, including buffers and clocks. Validation never updates model state. Keep all completed candidates and selected checkpoints distinct from recovery snapshots; use the task's stated validation ranking and refit policy. No proposal inherits an image crop policy merely by inheriting this optimizer.

## Use and adapt the method

### Smaller batches: change three clocks deliberately

Track forward-group size, optimizer batch size and target-update count separately. With $A$ accumulated microbatches of $b$ source images, the effective optimizer batch is $B=Ab$. Validate each synchronized forward group as above; accumulated $B$ cannot satisfy the minimum on behalf of a singleton forward. Hold online and target parameters fixed during those forwards; accumulate each microbatch's summed loss divided by $B$, and commit one optimizer/teacher update. BN still updates once per view per microbatch, so accumulation does not recreate full-batch BN. Store candidate buffers between microbatches and roll all of them back if the update fails. Retain or recompute activations as required; detach only the target path. An incomplete accumulation group must be completed or explicitly renormalized by its actual image count before any update; this tutorial instead uses a repeated training stream to make groups full.

For constant retention, after seeing $S$ images the old teacher's coefficient is $\tau^{S/B}$. Preserving this coefficient when changing optimizer batch gives the analytical starting point $\tau_{\mathrm{new}}=\tau_{\mathrm{old}}^{B_{\mathrm{new}}/B_{\mathrm{old}}}$. For example, $0.996^{512/4096}\approx0.999499$. This preserves a time scale in images under the stated constant-retention approximation, not an optimization trajectory. For a scheduled teacher, evaluate the retention schedule against processed examples and apply the same exponent locally; save that clock across resume. The original batch-512 recipe uses retention $0.9995$, base learning rate $0.4$ and 1,000 epochs, but its outcome cannot be assigned to retention alone. [P1, Appendix G]

Start from an evidenced recipe closest to the new batch, then adjust peak learning rate for stable online updates, teacher retention for excessive target lag, and warm-up for early scale instability. Keep total seen images and the decay endpoint explicit. Compare unchanged retention, the image-clock conversion, and separately tuned retention at equal compute; inspect predictor error, online/target feature disagreement, feature variance and held-out quality. A slower teacher may reduce volatility while producing stale targets. No fixed retention solves a changing data distribution.

### Change head dimensions or depth without hiding an initialization decision

For a fresh smaller head, replace the projector's last output and both predictor input/output dimensions consistently. Initialize all changed matrices with their new fan-in scale and retain other online weights. Preserve encoder parameters and buffers if starting from a checkpoint; reset all projector/predictor BN counters and hidden averages so changed head distributions do not inherit stale statistics. The projector and predictor outputs must remain nonzero at ordinary inputs; zeroing the whole output head destroys the intended normalized learning signal. First gradients reach changed heads and the retained encoder through nonzero matrices; target parameters still receive only the average update.

For the head and depth conversions in this section, start an explicit new continuation stage: reset all online momentum slots, including new tensors, to zero; reset the committed-update and processed-image clocks; declare a new finite budget and warm-up using the nearest published pretraining recipe as a candidate. Rebuild target encoder/projector parameters from the converted online model and copy valid online encoder BN state at this initial boundary only. For reset head buffers, initialize both copies at counter zero. This deliberate teacher restart is not parameter averaging or a promise to preserve the former teacher output. Record the old checkpoint and conversion settings; reject the candidate conversion before replacement if shapes, parameter mapping or required finite states fail. Keep old historical clocks in metadata, not in the new schedule.

This conversion preserves the encoder's inference representation at the instant of conversion if its parameters and buffers are untouched. It does **not** preserve the training loss, teacher target or subsequent representation. P1's projection-width sweep ranges from 16 to 512 and shows a drop at the smallest dimensions; it does not establish a universal safe minimum. First retune head learning rates and warm-up while tracking output norms and rank, then decay and total duration. Compare reduced heads with the full head at matched encoder, data and update budget, including head compute. [P1, Table 14]

For additional same-width, stride-one residual blocks, insert them after an existing post-ReLU block, initialize their convolutions as above and set only each new block's final BN scale and offset to zero. At conversion the input is nonnegative, so the new block outputs $\operatorname{ReLU}(x)=x$. The old encoder function is preserved in evaluation mode, provided every retained operation and buffer is unchanged. Calibrate only the new BN buffers using a recorded nonempty batch of training images: disable gradients and optimization, keep all retained BN layers in evaluation mode with unchanged stored statistics, and enable buffer updates only in new BN layers. The zero branch scale preserves the block output during calibration. Validate the new buffers before accepting the conversion, then copy the converted online encoder/projector and their valid buffers into the target as the new-stage rule specifies. Subsequent online and target buffers evolve separately.

During the first positive-rate update, final BN scale/offset can receive task gradients; the new branch's preceding convolution task gradients are zero until its scale becomes nonzero. Coupled weight decay can still move those convolution weights, so they are not frozen. All new and retained momentum slots were reset by the explicit stage transition. This staged gradient opening is intentional, unlike zeroing the full projector.

The added block immediately changes training state updates and later changes the function. Do not extend the preservation claim to downsampling, changed widths, blocks before nonnegative inputs, or later optimization. Reduce or retune the peak rate if added depth amplifies update norms; reconsider warm-up and training length rather than automatically retaining the old schedule. Test the unchanged model, the deeper model under the old recipe, and the deeper model with matched retuning effort. Dropping a trained block generally changes the function; reset affected optimizer history and plan recovery training, with no exact-preservation claim.

### Remove batch dependence as a complete, separate recipe

For a concrete fresh-training alternative, replace all BN layers by group normalization with 16 groups, including hidden head normalization; each group normalizes one example over its grouped channels and spatial positions. Standardize every convolutional and linear output row by its weight mean and population variance, using $10^{-4}$ inside the square root. Keep raw weights trainable and differentiate through this standardization. The cited experiment uses base learning rate $0.24$, decay $3\times10^{-8}$ and target retention $0.999$ for 1,000 epochs. [R1, Sections 2 and 3.3](https://arxiv.org/pdf/2010.10241)

Implementation choices for this tutorial: require every normalized width to be divisible by 16 and each group to contain more than one value; otherwise reject the configuration or select a valid divisor before training. Use normalization epsilon $10^{-5}$, affine scale one/offset zero, and the same nonzero raw-weight initialization as the base construction. There are no running BN buffers. Copy the initialized target encoder/projector, average raw parameters rather than standardized effective weights, and compute standardized weights afresh on every forward. A zero-variance raw row is handled by the stated epsilon; monitor it as a possible degenerate feature. These explicit numerical choices complete the variant but are not additional historical claims.

Changing a pretrained BN encoder this way generally changes its function because normalization depends on different participants. Prefer fresh pretraining for a clean comparison; if reusing weights, copy raw tensors and affine parameters, discard BN buffers and reset optimizer slots, label the conversion non-preserving, and use a new warm-up. Under batch-independent normalization and fixed parameter values, loss accumulation can reproduce a larger optimizer batch's mean gradient up to arithmetic order. Verify the whole optimizer step, teacher clock and input randomness before claiming equivalence. Compare ordinary BN, accumulation with BN, and the new normalization at equal effective batch and tuning budget. This addresses a concrete dependency, but adds per-forward weight reductions and does not guarantee better small-batch accuracy.

### Transfer to grayscale inspection images

An image of a manufactured part is a new source observation; two views must preserve the defect that defines the downstream class. For tiny localized defects, independently cropping either view may remove the only useful signal. Heavy blur can erase it, and horizontal flips may change a left/right defect label. The valid mapping is therefore conditional: retain geometry known to preserve the target, and vary nuisance appearance only. The invalid mapping is to treat every same-image crop as semantically equivalent regardless of retained content.

A complete starting proposal keeps the full image on a fixed canvas. Declare canvas height/width and resampling before fitting; a concrete first candidate is $224\times224$ with bilinear half-pixel resampling. Scale by the smaller canvas-to-image dimension ratio, round each resized dimension to at least one pixel and no more than the canvas, center it, and put any odd extra padding on the bottom/right. Save the original/resized sizes and offsets. Select a higher-resolution canvas only if the smallest relevant defect is not retained at the first candidate; include its cost in comparisons. Use this same geometry for pretraining, probe fitting, fine-tuning, validation and inference. Do not inherit the ImageNet random crops, flips or center crop.

For pretraining views, obtain permissible nonnegative bounds $a,b$ from training acquisition calibration: sample one offset uniformly from $[-a,a]$ per image and independent pixel noise uniformly from $[-b,b]$, before resizing, while retaining all pixels. Record the bounds before fitting and clip to the sensor's saved physical range $[L,U]$, with finite $U>L$. For a fresh one-channel model, compute the population mean and standard deviation once over valid raw training pixels using stable higher-precision accumulation, save them, and normalize augmented/resized valid pixels by them; pad the normalized canvas with zero. Reject nonfinite statistics or a zero standard deviation before model initialization. Validation and test never refit these statistics. If acquisition perturbation bounds are unavailable, use two identical deterministic views as an explicit control, not an assumed useful final recipe; select a nontrivial policy only after establishing that it preserves labels. Split by part or acquisition group so views of the same object do not cross assessment boundaries.

For fresh training, change the stem to one input channel and initialize it using its new fan-in. For checkpoint reuse, instead map a clipped sensor value $x$ to $r=(x-L)/(U-L)$, resize that unit-range image, replicate it into three channels and apply the original RGB channel normalization and stem. Pad after normalization with a zero vector; equivalently, the unnormalized RGB padding is the saved RGB mean vector. Do not additionally apply the fresh one-channel mean/standard deviation. Collapsing RGB kernels by summation is not equivalent when channel means and scales differ. This path exactly matches the old encoder on the specified constructed RGB canvas, not the old ImageNet crop pipeline, and says nothing about defect accuracy. Later train both views with the same BYOL update, using identical online/target schemas. Initialize any replaced head as described above; use validation to decide frozen probe versus encoder fine-tuning and its parameter-group rates under the stated supervised convention.

The output is a saved encoder and a task classifier with defect labels and all calibration, canvas and normalization settings. For this mutually exclusive proposal inherit only the softmax probe's classifier, objective, optimizer, selection and return rules; override all image transformations with the full-canvas policy. Use deterministic unperturbed canvases for probe fitting and evaluation; a separately compared fine-tuning candidate may use only the already approved intensity/noise perturbations on training images. Final probabilities are softmax logits and predictions use the saved class-index tie rule. Compare the original view recipe, full-canvas views, and a supervised-from-scratch baseline at a declared label and compute budget. Track rare-defect recall alongside aggregate accuracy; lower BYOL loss with worse rare-defect recall is a reason to reject the augmentation.

### Dense prediction: retain spatial information at the task interface

Global pooling discards where a feature occurs. For pixel classification, retain the online encoder's final spatial feature map before pooling and add a biased $1\times1$ convolution from 2,048 channels to $C$ class logits. Initialize this new weight nonzero with the base truncated-normal fan-in rule and bias zero; discard the pretraining projector/predictor. Bilinearly resize **logits** to the input canvas using a fixed half-pixel, non-aligned-corner convention. Compute training loss on that transformed canvas, aligned to its label and validity maps. For final original-grid prediction, remove recorded padding, resize the remaining logits to the original image dimensions with the same bilinear convention, then apply softmax and argmax. Resize label/validity masks only with nearest-neighbor sampling. This is a complete minimal proposed decoder, not the original Appendix D.4 FCN-16s reproduction.

Use a recorded aspect-preserving resize/pad transform for image, label map and validity mask, following the full-canvas geometry rule above; padding and unknown labels are invalid. A proposed first dense canvas is $512\times512$, with a lower-memory $256\times256$ candidate if needed; select using validation detail retention and the declared budget, not test labels. Training and assessment use the saved deterministic geometry; optional appearance transforms affect only the image and require a separately declared policy. Minimize summed cross-entropy over valid labeled pixels divided by their total count across the batch. If that count is zero, skip before any forward or state change, advance only the data cursor and record the skipped batch; use a declared finite data-attempt limit to avoid an endless stream of empty labels. Fix class IDs and the ignored-label code.

Fit using the supervised adaptation convention: Nesterov, explicit weight-decay exclusions, zero initial velocities, the finite rate/duration search, and either a frozen encoder or the defined head-first/unfreeze stages. No new decoder normalization layers are used. Nonzero head weights permit encoder gradients immediately upon unfreezing; saved BN policy controls the retained encoder's statistics. Rank validation checkpoints by higher mean intersection-over-union, then lower valid-pixel cross-entropy, then earlier committed update, then fixed configuration order. Form dataset-level confusion counts on valid original-grid pixels, and average intersection-over-union only over declared classes with nonzero union; an empty evaluable-class set is invalid. Retain the complete selected encoder, decoder, BN buffers, class/ignore mapping, preprocessing and ranking provenance. Assess once on held-out images and return those components plus the resize/softmax/argmax rule. If no candidate qualifies, return `no_valid_dense_model` and diagnostics; do not substitute a recovery snapshot or the last attempted model. Refitting uses the probe's predeclared policy.

```text
fit_dense(completed_online_state, recipes):
    best_record = none
    for recipe in recipes:
        restore online torso and BN buffers; initialize 1x1 head with nonzero weights and zero bias
        for scheduled labeled batch:
            canvas,targets,valid,boxes = saved_resize_and_pad(images,labels,nearest_label_sampling)
            n = global_sum(count_true(valid)); if n==0: continue before BN and optimizer
            F = torso_spatial(canvas, recipe.encoder_BN_mode)
            logits = bilinear(conv1x1(F,head),size=canvas_size,align_corners=false)
            num = sum(logsumexp(logits[i])-logits[i,targets[i]] for i where valid[i])
            grad = allreduce_sum(gradient(num,recipe.active_parameters))/n
            propose and check scheduled supervised step; commit or restore full prior state
        at each configured validation boundary:
            predict validation images with current torso/head and stored BN in evaluation mode
            accumulate confusion and cross-entropy on valid original-grid pixels
            iou[c] = intersection[c]/union[c] for classes with nonzero union
            if valid: retain best by (-mean(iou),pixel_cross_entropy,update,recipe_order)
    if no best_record: return no_valid_dense_model
    restore its torso, head, BN and label/geometry mapping
    predict_image(x):
        canvas,box = saved_geometry(x)
        o = bilinear(conv1x1(torso_spatial(canvas,eval_BN),head), canvas_size, align_corners=false)
        p = softmax(bilinear(o[box], original_size, align_corners=false),axis=classes)
        return p, class_ids[first_argmax(p,axis=classes)]
    return restored model and predict_image
```

One observed pixel and one ignored pixel give one term and denominator one. The proposed spatial head learns from the online features before global pooling. Validation reuses the original-grid return rule.

The retained encoder has coarse spatial stride, so interpolation cannot reconstruct every lost boundary detail. A concrete next variant takes the stride-eight stage's 512-channel map through a biased $1\times1$ convolution to 256 channels and the final 2,048-channel map through a separate biased $1\times1$ convolution to 256 channels. Resize the deep projection to the lateral grid with the stated bilinear rule, concatenate to 512 channels, apply a biased $3\times3$ convolution to 256 channels with stride one and one-pixel symmetric zero padding, then ReLU and a biased $1\times1$ convolution to $C$ logits. All four new convolution weights use the base nonzero fan-in initialization; all four biases start at zero; the projections have no added activation or normalization. Train all new layers under the same head parameter group and the same fitting/return protocol as the minimal decoder. When the encoder is unfrozen, gradients enter both retained stages and shared earlier layers sum both contributions. This costs additional feature storage and convolution work; compare both decoders at matched encoder, resolution and tuning budget, inspecting boundary quality separately. It is a familiar multi-scale design direction, not a claimed new contribution.

## Specific limits and candidate improvements

| Operational limit | Concrete response | Failure mode and rejection comparison |
| --- | --- | --- |
| The target can lag rapid online changes or a changed data stream. | Express its schedule in processed images and compare converted retention with a separately tuned teacher; save both clocks. | A fast teacher can destabilize learning. Reject a change that reduces disagreement but collapses variation or hurts held-out quality. |
| Predictor optimization must track changing representations. | In the no-average variant, set retention to zero and multiply only predictor updates after LARS adaptation by a chosen multiplier; keep encoder/projector multipliers one. Reset changed-group velocity when starting a new comparison. | A larger rate may create oscillation or magnitude problems. Compare multipliers one, two and ten as P1-inspired candidates, plus the original averaged target, under equal budget. Those are experimental candidates, not universal optima. |
| Batch normalization couples otherwise separate pairs. | Use the complete batch-independent recipe above, with its distinct initialization and tuning. | Replacing normalization without reconditioning can destroy an existing model's function; reject on instability or worse task quality, not just batch-size convenience. |
| Invariance can discard useful defect, pose or location information. | Restrict view transformations and use a spatial downstream decoder where location is required. | Less augmentation may permit shortcuts; compare task-relevant quality and generalization across acquisition groups. |

For the predictor-speed variant, keep a detached target copy equal to the current online encoder/projector at the start of each step; after the online update, copy the new matching parameters into it. Keep separate training-mode normalization buffers, as in the base procedure. This is a specified no-average BYOL variant, not a claim to reproduce SimSiam. Scale the predictor's final optimizer update, including its selected momentum behavior, rather than increasing the projector rate accidentally. No architecture changes occur; existing weights may initialize all arms, but reset optimizer states and target clocks consistently if comparing a fresh continuation. A copied predictor is already nonzero and receives ordinary gradients from both directions. P1's Appendix I motivates the comparison; T1 cautions that faster prediction is not monotonically better under its simplified dynamics.

Do not replace the predictor with an undefined “optimal solver.” Appendix I's least-squares inverse requires a full-column-rank design, while singular features need a stated pseudoinverse or ridge policy. Moreover, a least-squares solution for unnormalized targets is not automatically optimal for the normalized loss above. This report therefore implements the learning-rate intervention rather than promoting that incomplete substitution as an engineering shortcut.

Full training cost includes two online encoder/projector/predictor forwards, two target encoder/projector forwards, online backward computation, synchronized normalization, optimizer work and target averaging per update. If $P_o$ and $P_t$ count online and target parameters, store $P_o$ online parameters, $P_t$ target parameters, $P_o$ momentum values, online gradients and both sets of normalization state, plus online activations and image-pipeline buffers. Target activations can be released without backward storage. Unlike a full contrastive denominator, pairwise loss arithmetic is linear in batch size and feature dimension, but the teacher adds forward work. Head matrices and repeated validation/probe fits can be substantial. Inference keeps only the encoder, its state and the task head; it needs neither teacher nor predictor. Historical TPU timing is not a portable runtime estimate, and the release explicitly notes data-loading differences.

## Remaining gaps and sources

P1 is the supplied manuscript, [arXiv v3](https://arxiv.org/abs/2006.07733v3). C1 is the [author release](https://github.com/google-deepmind/deepmind-research/tree/f5de0ede8430809180254ee957abf36ed62579ef/byol), pinned to commit `f5de0ede8430809180254ee957abf36ed62579ef` from 2 June 2023. H1 is the [Haiku revision linked by that README](https://github.com/google-deepmind/dm-haiku/tree/0673817149470d19d4c03de4a45e6409f214b61d/haiku/_src). Inspected-file manifests distinguish code evidence from unspecified historical dependency versions.

External sources M1, S1, R1 and T1 answer predecessor and mechanism questions above. Research was targeted to decisions, not an exhaustive survey or a novelty certification. The supplied paper contains a reversed composition in Section 5 and inconsistent no-average scores; the tutorial follows the architecture and ordered algorithm and preserves those discrepancies in the source record. The appendix's literal missing-number placeholder for its optimal linear predictor is not repaired by invention. The main method and the explicit variants remain implementable despite these bounded historical uncertainties.

The tutorial has not established benchmark reproduction, model convergence, small-batch equivalence under BN, downstream benefit or bitwise agreement with a particular historical training environment. Proposed domain/depth/decoder changes require their stated comparisons. All suggestions have concrete procedures; their unknown benefit is an evidence limit, not a reason to omit initialization or training guidance.

## Review status

Document acceptance is separate from executing the method and measuring its benefit. This report is a production reference for skill authors; it does not install or modify any skill.
