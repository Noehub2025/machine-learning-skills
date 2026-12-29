# DINO: learning and adapting a self-distilled vision transformer

## Conclusion and scope

DINO (self-distillation with no labels) trains a student to match a moving teacher's distributions across views of the same image. The teacher receives two large crops; the student also receives smaller crops. Teacher logits are centered and sharpened, their gradients are stopped, and teacher parameters follow the updated student through an exponential moving average. The useful exported representation is normally the **teacher backbone**, before the projection head. The output coordinates of that head are learned comparison dimensions, not annotated classes. [P1, Sections 3–4](https://arxiv.org/abs/2104.14294v2)

Use DINO when different views can preserve the information needed by a later task. It is particularly relevant to frozen image features, nearest-neighbor retrieval and inspection of spatial features. Neither low training loss nor an attractive attention map establishes successful learning or a usable segmentation model. Crop semantics, teacher dynamics, initialization and downstream selection are part of the method's operational contract.

This study reads the supplied 21-page arXiv revision 2, dated 24 May 2021, including Appendices A–H. The inspected author release is separately pinned to June 2021. The tutorial below is a declared, implementable configuration, not a claim to reproduce every published score. No model was executed or trained.

## Method coverage

| Component | Treatment |
| --- | --- |
| Views, vision transformer, head, cross-view loss, centering and teacher updates | Complete construction with shapes, initialization, gradients, clocks and recovery. |
| Frozen nearest-neighbor and linear classification; attention maps | Complete output and selection contracts. These are distinct uses of the pretrained backbone. |
| Resolution, patch size, head size, crop count and batch accumulation | Concrete conversions, first-gradient behavior and coupled training decisions. |
| Convolutional backbones and historical benchmark pipelines | Evidence and boundaries. The complete tutorial uses a transformer without batch normalization. Substituting a ResNet also requires a normalization-buffer and optimizer contract; it is not covered by simply replacing the encoder name. |
| DAVIS video propagation, copy detection, logistic-regression benchmarks and supervised full-network fine-tuning | Their information requirements and measurement scope are retained. Complete inherited task pipelines are excluded; their scores must not be attributed to the simple output procedures taught here. |
| Local-feature improvement | A concrete extension using an existing masked-token idea, with explicitly different engineering choices; no novelty or benefit is claimed. |

## Construction and development

The starting point is a transformer producing a class-token representation for each image. A small multilayer perceptron (MLP) projects that representation into comparison coordinates. Cross-view consistency alone admits constant solutions. DINO combines an averaged teacher, stopped target gradients, asymmetric teacher/student views, and teacher centering and sharpening. Unlike ordinary supervised distillation, the teacher is not first trained against class labels.

Mean Teacher already averaged student weights to produce consistency targets, in a semi-supervised setting. SwAV already used cross-view prediction of assignments and multiple crop sizes. These are inherited ideas; DINO's particular loss, head and teacher dynamics form the new combination. [M1](https://arxiv.org/abs/1703.01780), [S1](https://arxiv.org/abs/2006.09882)

The retained [BYOL report](byol-2020-bootstrap-representation-learning.md) supplies a useful operational comparison: BYOL uses normalized regression and a student-only predictor, and normally exports the online encoder. DINO uses cross-entropy between distributions, no predictor in its core recipe, an explicit center, and normally exports the teacher. Removing BYOL's predictor while retaining its other settings is not a reconstruction of DINO. Likewise, DINO's absence of contrastive negatives does not remove optimization or batch-size dependence.

Later iBOT adds supervision on masked patch tokens using an online teacher and couples it to class-token self-distillation; its class and patch heads share parameters. That is an existing solution to the lack of a direct local-token objective, not evidence that DINO's original class-token objective directly trained pixel labels. [I1, Sections 3.1–3.2](https://arxiv.org/html/2111.07832v3)

The later register study finds high-norm spatial artifacts in several transformer families, particularly DINOv2, while its original DINO comparison lacks those artifacts. Added register tokens help the studied models, but the result does not establish a defect in every original DINO backbone or universal improvement on every metric. It changes deployment advice: recheck spatial maps when scaling or replacing a backbone instead of assuming that the original qualitative property transfers. [R1, Sections 2–3](https://arxiv.org/html/2309.16588v2)

## What the diagrams establish

All figures, the algorithm and relevant tables were actually viewed. The source record separates visual inspection from text extraction.

| Location in supplied PDF | Reading and engineering consequence |
| --- | --- |
| Figures 1–2, pp. 1–2; Algorithm 1, p. 3 | Student and teacher are separate states. The stop-gradient boundary is on the teacher distribution. Algorithm 1 shows two views, so multi-crop requires the additional pairing rule below. |
| Figures 3–4, pp. 7–8 | Heads can highlight different regions. Figure 4 retains 60% of attention mass and reports a best-head comparison; Appendix D instead says 80% while quoting the same scores. Do not silently select a historical threshold or a ground-truth-best head at deployment. |
| Figure 5, p. 8; Table 1, p. 4 | Smaller patches improve the reported representation metrics but sharply reduce throughput. ViT-S changes from 1,007 to 180 images per second for patch sizes 16 and 8 under the reported batch-128 V100 measurement. This is not a runtime reduction. |
| Figures 6–7, p. 9; Tables 7–9, pp. 8–10 | Teacher quality, centering, sharpening, views and batch size interact. Entropy and agreement curves are observations under a recipe, not a noncollapse proof. |
| Figures 8–9, pp. 15–16; Tables 13–15 | Patch-query maps differ from class-query maps. The head has three perceptron linear layers plus a final comparison layer, four linear operations in total. Normalization and head ablations change conditioning as well as capacity. |
| Appendix D, p. 17; Appendix E, p. 18 | Temperature, center retention, head count and crop ranges have conditional effects. Some multi-crop comparisons also change training settings. |
| Figure 10, p. 20; Figure 11, p. 21 | Attention examples are selected qualitative evidence. Figure 11 uses labeled class means before dimensionality reduction; it is not a label-free clustering accuracy measurement. |

## Evidence and possible causes

ViT-S/16 obtains 77.0% ImageNet linear and 74.5% nearest-neighbor top-1 accuracy in Table 2; ViT-S/8 obtains 79.7% and 78.3%. The comparison supports the full learned representations and evaluation protocols. Appendix D states different training durations across methods, including 300 epochs for BYOL versus 800 for several others. Equal backbones do not make these equal-budget objective comparisons. [P1, Table 2; Appendix D]

| Decision | Evidence | Judgment and competing explanation |
| --- | --- | --- |
| Keep a moving teacher? | Table 7's no-momentum configuration collapses, while a balanced-assignment variant without momentum can work; Figure 6 compares different target constructions. | Keep it for this reconstruction. Its necessity is conditional on the target construction; weight averaging is also not exactly an ensemble of nonlinear predictions. |
| Center and sharpen? | Figure 7 shows different degeneracies when either component is isolated. Appendix D reports temperature and center-retention failures. | Treat their timescales jointly. These observations do not rule out all nonconstant or constant fixed points. |
| Add more local crops? | Table 8: 300 epochs with two global and ten local crops gives 76.1% at 72.6 hours, versus 72.5% at 45.9 hours for two globals, on the stated two-server setup. A shorter multi-crop run changes the tradeoff. | Local-to-global matching and extra training work are confounded. Compare both fixed-update and fixed-time budgets. |
| Ignore batch size? | Table 9 uses 100 epochs without multi-crop; very small-batch results use other durations. | No negative denominator is helpful, but gradient noise and teacher/center age still change. |
| Deploy without labels? | Nearest-neighbor classification needs a labeled gallery; DAVIS propagation uses a first-frame mask. | Pretraining is label-free; these downstream outputs are not. |
| Expect universal transfer gains? | Tables 3–6 contain task-dependent exceptions, including supervised advantages on some retrieval or classification entries. | Choose the actual deployment task and preprocessing, rather than extrapolating ImageNet ranking. |

The explanation accompanying Figure 7 overstates what zero Kullback–Leibler (KL) divergence implies. Suppose every view of image A produces $(0.9,0.1)$ and every view of image B produces $(0.1,0.9)$ in both networks. Teacher/student KL divergence is zero for every pair, yet outputs vary across images. Conversely, a single constant distribution also gives zero divergence. Agreement alone cannot distinguish these cases.

For a fixed held-out image set and fixed transformations, inspect mean conditional entropy $\mathbb{E}_x H(q_x)$, marginal entropy $H(\mathbb{E}_x q_x)$, their difference, and backbone-feature variance across images. Uniform constant outputs have high values of both entropies but zero difference; one-coordinate constants have low values of both. Also examine the feature covariance spectrum: nonzero total variance can still hide concentration in very few directions. These are diagnostics, not sufficient proofs of downstream usefulness. Keep the image set, teacher temperature and head size fixed when comparing curves; maximum entropy is $\log K$.

## Implement the method

### 1. Choose an explicit recipe and preserve image identity

Use a Vision Transformer Small with patch size 16 (ViT-S/16): 12 blocks, hidden width $D=384$, six attention heads, perceptron width $4D$, and two global crops of $224\times224$ plus $L=8$ local crops of $96\times96$. Set head size $K=65{,}536$, student temperature $\tau_s=0.1$, and center retention $m_c=0.9$. This tutorial combines the release's crop defaults with the paper's teacher-temperature warm-up: $\tau_t$ rises from 0.04 to 0.07 over 30 epochs. Fix comparison-layer scales to one. The release defaults instead use constant teacher temperature 0.04 and 100 epochs; its 300-epoch boosted command makes the scales trainable. These are separate configurations. [C1, main_dino.py, README](https://github.com/facebookresearch/dino/tree/94175993abde84179449d79e22eab7ea28dec14b)

For a concrete starting budget, use 300 epochs and a global batch $B=1024$ distinct images, if resources permit. This is a declared start, not the Table 2 recipe or an optimum. Before training, fix an image manifest, train/validation separation, seed, number of updates per epoch and schedule arrays. Shuffle image IDs each epoch, take full batches, and record any discarded tail. Reject an empty manifest or a configuration producing zero updates. Do not consume class labels in pretraining.

Generate all crops independently from each original red-green-blue (RGB) image, retaining the same image order in every view slot. Slots 0 and 1 are global; slots 2 onward are local. Crop area fractions are uniform in $[0.4,1]$ for globals and $[0.05,0.4]$ for locals; sample aspect ratio log-uniformly in $[3/4,4/3]$, choose a fitting rectangle and uniformly sample its integer origin. Try ten times, then use a centered rectangle clamped to the allowed aspect ratio. Resize bicubically to the slot's size.

For the release's Python Imaging Library (PIL) augmentation convention, independently apply horizontal flip with probability 0.5; apply color jitter with probability 0.8, randomizing operation order, with brightness/contrast factors in $[0.6,1.4]$, saturation in $[0.8,1.2]$ and hue shift in $[-0.1,0.1]$ of the hue cycle; then grayscale with probability 0.2. Apply Gaussian blur with radius uniform in $[0.1,2]$: probabilities 1, 0.1 and 0.5 for first global, second global and locals. Solarize only the second global with probability 0.2, replacing 8-bit channel values at least 128 by $255-v$. Convert to floating RGB in $[0,1]$ and normalize with means $(0.485,0.456,0.406)$ and standard deviations $(0.229,0.224,0.225)$. This specifies the intended operations; exact historical PIL interpolation and rounding are not claimed as portable bit equivalence. [C1, DataAugmentationDINO and utils.py]

Check dimensions, finite values and valid image IDs before forwarding. Require dimensions divisible by the patch size. The release's convolution otherwise drops edge pixels; silently adding padding would introduce new tokens without a corresponding masking policy.

### 2. Build the backbone and head

For a crop $X\in\mathbb{R}^{B\times3\times H\times W}$, a biased convolution with kernel and stride $P$ produces $N=HW/P^2$ patch vectors. Flatten in row-major spatial order. Prepend one learned class token stored as $1\times1\times D$ and broadcast over examples. Store positional vectors as $1\times197\times D$ for the initial $14\times14$ grid plus class position, and add them to the token sequence. Retain the class-position vector and bicubically interpolate only the patch-position grid when the crop grid changes. The tutorial uses explicit target grid sizes and no aligned corners; the release uses a scale-factor offset of 0.1 to avoid rounding errors, so exact interpolation samples can differ.

Each block applies channel-wise layer normalization (LN) before each branch, multi-head attention, then a two-layer perceptron with Gaussian error linear unit activation $x\Phi(x)$, where $\Phi$ is the standard normal cumulative distribution function. Use this exact form rather than a separately chosen approximation. With $d_h=D/6$, each head computes

$$
A=\operatorname{softmax}_{\mathrm{keys}}\!\left(\frac{QK^\top}{\sqrt{d_h}}\right),
\qquad Y=AV.
$$

Biased query/key/value projections jointly map $D$ to $3D$; concatenate heads and apply a biased $D$-wide output projection. There is no causal mask. The two residual updates are $U=X+\operatorname{DropPath}(\operatorname{Attention}(\operatorname{LN}(X)))$ and $Z=U+\operatorname{DropPath}(\operatorname{MLP}(\operatorname{LN}(U)))$. Layer normalization uses population variance across channels and epsilon $10^{-6}$. Each student residual branch independently uses a per-example keep mask, shared across that example's tokens/channels, divided by its keep probability. Drop probabilities increase linearly from zero to 0.1 across blocks. The teacher and inference paths use zero drop probability. Other dropout rates are zero. Apply the shared final layer normalization; its class-token output is the backbone feature $f(X)\in\mathbb{R}^{B\times D}$.

The projection head maps $D\to2048\to2048\to256$, with the same activation after the first two linear layers, then normalizes each vector by $\max(\|h\|_2,10^{-12})$. There is no batch normalization. A bias-free final layer has rows

$$
w_k=g_k\frac{v_k}{\|v_k\|_2},\qquad z_k=w_k^\top \frac{h}{\max(\|h\|_2,10^{-12})}.
$$

Here $v_k$ is a learned 256-dimensional direction and $g_k$ is fixed at one in the taught variant. Validate nonzero finite direction norms before division. The code option called “norm last layer” controls whether $g_k$ learns; it does **not** remove weight normalization when false. Averaging the teacher acts on stored directions and scales, not on the reconstructed effective rows. [C1, vision_transformer.py]

```text
head(f, weights):                            # f is the final normalized class-token row
    r = GELU(f @ W1 + b1); r = GELU(r @ W2 + b2)
    h = r @ W3 + b3; h /= max(norm2(h),1e-12)
    for k in range(K):
        n = norm2(direction[k]); require n > 0 and finite(n)
        logits[k] = scale[k]*dot(h,direction[k]/n)
    return logits                            # scale fixed at 1 on this route
```

Initialize backbone linear layers and the first three head linear layers with a normal distribution of standard deviation 0.02 truncated to the **absolute** interval $[-2,2]$, biases zero; class and positional tokens use that distribution. Layer-normalization scales start at one and offsets at zero. The patch convolution retains constructor initialization: independent uniform weights and biases within $\pm1/\sqrt{3P^2}$. The final head layer is constructed after the head's common initializer: initialize its direction entries uniformly within $\pm1/\sqrt{256}$, then set its scales to one. These different paths matter; do not apply the perceptron initializer to every operation indiscriminately. [C1; L1, reset_parameters](https://github.com/pytorch/pytorch/tree/v1.7.1/torch/nn/modules)

Copy the entire initialized student parameter state into the teacher and disable all teacher gradients. Initialize center $c\in\mathbb{R}^{K}$ to zero. The networks have equal initial parameters but different stochastic-depth behavior. Initialize optimizer moments and per-parameter update counts to zero. This transformer route has no running batch-normalization buffers.

### 3. Form the exact view loss

Let $z^s_{v,b}$ and $z^t_{a,b}$ be student and teacher logits for image $b$, student slot $v$ and global teacher slot $a$. Compute in a numerically stable precision, subtracting the maximum before exponentiation:

$$
p_{v,b}=\operatorname{softmax}(z^s_{v,b}/\tau_s),\qquad
q_{a,b}=\operatorname{stopgrad}\!\left[
\operatorname{softmax}((z^t_{a,b}-c)/\tau_t)\right],
$$

$$
\mathcal{L}=-\frac{1}{2(L+1)B}
\sum_{a=0}^{1}\sum_{\substack{v=0\\v\ne a}}^{L+1}
\sum_{b=1}^{B}q_{a,b}^{\top}\log p_{v,b}.
$$

Use log-softmax directly for the student term. Exclude the same **view slot**, not all geometrically similar crops. There are $2(L+1)$ directed view pairs; a local crop matches both global targets. Neither other images nor a feature queue enters the denominator. Gradient through each student logit is proportional to $(p-q)/\tau_s$; gradients flow through the head and backbone, while teacher logits and the center are not differentiable inputs.

Group equal-resolution crops to save backbone calls, but preserve the view-major permutation when splitting outputs. For rectangular crops group by both height and width. The inspected wrapper groups consecutive inputs by width alone; copying that shortcut outside square crops can misgroup tensors. With no batch normalization, regrouping does not introduce a different normalization population, although random-number assignment can change individual stochastic-depth realizations.

For $B=2,L=1$, arrange each view as images A then B. The pairs are teacher 0 to student 1 and 2, and teacher 1 to student 0 and 2. There are eight image-pair terms. Swapping A and B in only one slot keeps all tensor shapes valid but trains against the wrong image. The center must average four teacher rows, not the six student rows.

### 4. Update every state on one declared clock

For total optimizer updates $T$, learning-rate warm-up updates $W$, peak $\eta_{\mathrm{peak}}=5\times10^{-4}B/256$ and floor $\eta_{\min}=10^{-6}$, use a linear warm-up from zero to the peak over the first $W$ samples, then cosine decay. To match the inspected scheduler's discrete convention, the warm-up includes both endpoints; for the remaining $M=T-W$ updates, index $j$ from zero:

$$
\eta_j=\eta_{\min}+
\frac{\eta_{\mathrm{peak}}-\eta_{\min}}{2}
\left(1+\cos\frac{\pi j}{M}\right).
$$

Set $W$ to ten epochs of updates for the starting recipe. Require $0<W<T$ and at least two warm-up updates. The peak occurs twice across this boundary, and the last executed value is slightly above the floor. Weight decay rises from 0.04 toward 0.4 and teacher retention $\lambda$ rises from 0.996 toward one using the analogous full-$T$ cosine interpolation without warm-up. Teacher temperature uses an epoch-indexed linear interpolation with endpoints 0.04 and 0.07 at epochs 0 and 29, then stays 0.07. Keep every temperature strictly positive; the paper's limiting zero-temperature discussion is not executable division by zero.

Use Adam with decoupled weight decay (AdamW), moment coefficients $(0.9,0.999)$ and denominator epsilon $10^{-8}$. Decay trainable arrays with at least two dimensions except biases; exclude all biases and one-dimensional parameters. This includes class/position tokens and head directions. If scales are made trainable, the release stores them as a two-dimensional array and also decays them; a verbal “exclude normalization parameters” rule would not reproduce that grouping. [C1, utils.py; L2](https://github.com/pytorch/pytorch/blob/v1.7.1/torch/optim/adamw.py)

Implement the global mean exactly once. Each worker backpropagates its local **sum** of allowed image/pair cross-entropies, with no local mean. Sum parameter gradients across workers, then divide once by $2(L+1)B$, where $B$ is the true participating global image count. This equals the gradient of the displayed loss. If a framework automatically averages gradients across $R$ workers, multiply that result by $R/[2(L+1)B]$ instead. Do not additionally divide an already globally averaged loss gradient by $B$. With one and three images on two workers, the correct mean is $(S_1+S_2)/[2(L+1)\cdot4]$, where each $S_r$ is a local sum; the unweighted average of their local means would give each image on the first worker three times the weight.

After that single normalization, multiply each active parameter's gradient by $\min(1,3/(\|d\|_2+10^{-6}))$. This is **per-parameter-tensor clipping**, not one global norm. During epoch zero remove the final layer's gradients entirely, after backpropagation: the fixed output directions still transmit gradients into the perceptron and backbone. Missing gradients mean no decay, moments or counter updates for that parameter. Zero-valued gradients would not have the same behavior.

For an active parameter $\theta$ with its own count $n$, form candidate moments $a'=0.9a+0.1d$, $b'=0.999b+0.001d^2$, and increment $n$. With group decay $\omega$, the candidate parameter is

$$
\theta'=(1-\eta\omega)\theta-
\eta\frac{a'/(1-0.9^n)}
{\sqrt{b'/(1-0.999^n)}+10^{-8}}.
$$

The first newly unfrozen prototype update uses count one, not the global training step. Even at the first warm-up value of zero, active moments and counts advance; parameters do not. At subsequent positive rates the task gradients can change both features and, after unfreezing, directions.

After the student's candidate update, form teacher and center candidates:

$$
\theta_t'=\lambda\theta_t+(1-\lambda)\theta_s',
\qquad
c'=m_c c+(1-m_c)\frac{1}{2B}
\sum_{a=0}^{1}\sum_{b=1}^{B}z^t_{a,b}.
$$

The logits in the center update come from the **old teacher** before the student update. Across workers reduce sums and actual counts; equal-worker-size division is valid only for equal participating batches. Exclude any padding duplicates from both objective and count rather than silently weighting them twice.

~~~~text
Initialize student, copied teacher, zero center, moments, counters and schedules.
Save a validated initial state and random-number/data cursors.
For each scheduled logical batch:
    Save the pre-batch recovery state, including random-number state.
    for each real local image b:
        V[b] = [global_crop_0,global_crop_1] ++ L_local_crops of this image
        for v in range(L+2):
            s[b,v] = head(student_backbone(V[b][v], student_training), student_head)
        for a in [0,1]:
            t[b,a] = stop_gradient(head(old_teacher_backbone(V[b][a], no_drop), old_teacher_head))
    local_ce = 0; local_pairs = 0
    for real local image b and a in [0,1]:
        q = stop_gradient(softmax((t[b,a]-old_center)/teacher_temperature, axis=outputs))
        for v in range(L+2):
            if v == a: continue
            lp = log_softmax(s[b,v]/student_temperature, axis=outputs)
            local_ce -= dot(q,lp); local_pairs += 1
    total_pairs = allreduce_sum(local_pairs); require total_pairs > 0
    loss = allreduce_sum(local_ce)/total_pairs
    grads = allreduce_sum(gradient(local_ce,student))/total_pairs
    for active tensor w:
        if w is fixed scale or (epoch==0 and w belongs to last layer): omit gradient and update
        else: grads[w] *= min(1,3/(norm2(grads[w])+1e-6))
    student_new,moments_new,counts_new = AdamW_proposal(student,active_gradients,old_optimizer)
    teacher_new[w] = retention*old_teacher[w]+(1-retention)*student_new[w] for each matching w
    global_teacher_sum = allreduce_sum(sum(t[b,a] over real local b and a in [0,1]))
    center_new = center_momentum*old_center + (1-center_momentum)*global_teacher_sum /
                 allreduce_sum(2*number_of_real_local_images)

    Check all logits, probabilities, loss, gradients, candidate parameters,
        moments, center, teacher state and reconstructed normalized head rows.
    If a check fails: discard all candidates, restore the pre-batch state,
        mark the run failed at this phase, and stop without consuming the batch.
    Otherwise commit all candidates together and advance the update/data cursor.
At the planned end, return the final teacher backbone and its manifest;
    retain student, heads, center and optimizer state only for resumption.
~~~~

With one real image and one local crop, the allowed teacher–student pairs are $(0,1),(0,2),(1,0),(1,2)$. The loss denominator is four. Two-class student logits of zero give $\log 2$ per pair for any finite centered teacher target. The center still averages two old raw teacher rows. The release updates it inside the loss call. The tutorial commits its candidate only with an accepted student update. [C1 at 9417599, `DINOLoss.forward/update_center` and `DINOHead.forward`](https://github.com/facebookresearch/dino/tree/94175993abde84179449d79e22eab7ea28dec14b)

This full-precision transactional tutorial deliberately differs from release failure behavior. The release updates the center inside loss evaluation and updates the teacher even when a mixed-precision scaler skips the student step. On successful ordinary steps the delayed center commit uses the same old logits; on overflow or failure the state trajectories differ. If mixed precision is added, unscale before clipping and commit teacher/center/schedules only when the student step is accepted. Recomputed forwards must not update the center a second time. Validate normalized rows before storage and subsequent use, since finite raw directions can still have invalid zero norms.

Checkpoint architecture, preprocessing, schedules, image manifest, completed-update cursor, both networks, center, optimizer moments/counts and all random-number states. The release checkpoint does not establish exact replay of data and randomness. A failed run may return its last valid state for diagnosis or explicit continuation, but never label that state a completed final model. If no completed candidate exists, return no selected model. Across completed candidate recipes, use a predeclared held-out downstream measure, with earlier completion order breaking exact ties; do not select by lowest self-distillation loss.

### 5. Produce actual downstream outputs

**Nearest-neighbor classification and retrieval.** Load the recorded teacher backbone, rejecting missing or mismatched trunk keys; the author's convenience loader can fall back to other weights or random initialization, which is inappropriate for an audited result. Set evaluation mode, resize the shorter image side to 256 bicubically, center-crop to 224, and apply the same RGB normalization. Extract the final normalized class-token feature, then normalize its vector to unit Euclidean norm. Reject nonfinite or zero-norm features.

Build a gallery from training images with fixed IDs and, for classification, labels and a fixed class mapping. Deduplicate distributed sampler padding by ID. For each query, rank cosine similarities; ties use gallery ID. Take $k=\min(20,N_{\mathrm{gallery}})$, and sum $\exp(s_i/0.07)$ by neighbor class. Subtract the largest neighbor log-weight before exponentiation; this common rescaling preserves the class ranking. Choose the highest total, breaking exact class ties by class ID. Normalized totals are vote scores, not calibrated probabilities. For retrieval return ranked IDs and cosine scores without class voting. Reject an empty gallery; process queries in positive-sized chunks, including when fewer than 100 queries exist. Gallery storage is $O(N_{\mathrm{gallery}}D)$ and exact query work is $O(N_{\mathrm{gallery}}D)$ per image. A larger search index would be a separately evaluated approximation. [C1, eval_knn.py]

The encoder needs no labels, but this classifier does. Select $k$ or temperature only on a separate validation set if departing from the declared values; use test labels only for final assessment. Fix pretraining checkpoint selection independently of test scores.

**Frozen linear classification.** Freeze the backbone in evaluation mode, with no center or teacher updates. For Small, concatenate class-token outputs of the last four blocks **after applying the same final layer normalization to each**; this gives width 1,536. For a supplied Base backbone, whose width is 768, concatenate the final class token and mean of final patch tokens, also width 1,536. Do not apply the nearest-neighbor feature normalization to this distinct protocol.

Initialize a biased class-linear head with weights drawn from a normal distribution of standard deviation 0.01 and zero biases; initialize its velocity to zero. Fit mean supervised cross-entropy for 100 epochs with stochastic gradient descent, momentum 0.9, no Nesterov term and no weight decay. A declared starting peak is $\eta_0=0.001B_{\mathrm{probe}}/256$; use $\eta(e)=\eta_0[1+\cos(\pi e/100)]/2$ during epochs $e=0,\ldots,99$. The endpoint at epoch 100 is not used for another update. Use training random resized crops to 224 with the same area/aspect sampler but area range $[0.08,1]$, bilinear resize and random horizontal flip; use deterministic validation preprocessing above. This is the released augmented linear-probe route, not Appendix A's fixed-feature logistic-regression route.

For gradient $d$, update velocity $u'=0.9u+d$ and head parameters $\theta'=\theta-\eta u'$, checking candidates before commit. At the end of every completed epoch, evaluate top-1 accuracy on the fixed deduplicated validation set. Save the actual best validation head and its feature/preprocessing contract; ties keep the earlier checkpoint. The release reports the best accuracy while writing the current head checkpoint, so the latest file need not correspond to its best logged number. On an invalid update restore the previous valid state and stop; an earlier valid selected head remains available but the training run is marked incomplete. Without a valid validation candidate return no classifier. Export the selected head, teacher trunk, class mapping and feature construction; inference returns softmax class scores and their argmax, with the smallest class ID breaking exact ties. A learning-rate sweep needs equal candidate budgets and an untouched final test set. [C1, eval_linear.py]

**Attention inspection.** In evaluation mode obtain the last block's attention matrix before value aggregation, select the class-query row, discard its class-key entry and reshape patch entries to the actual grid. Return all heads as heatmaps. For a binary visualization choose and record a finite mass fraction $0<\rho\le1$, normalize positive patch mass, sort decreasingly with patch-index ties and retain the smallest prefix reaching $\rho$. Upsample by nearest neighbor and record any cropping/resizing needed to relate it to the original image. Reject zero/nonfinite patch mass. The source's ascending cumulative rule has the same cutoff in exact arithmetic with consistent ordering; equal-valued patch ordering and floating-point accumulation can change boundary selections. A fixed head or a validation-selected rule is deployable; choosing the best head using each test mask is an oracle diagnostic. The 60% versus 80% manuscript conflict remains unresolved for exact Figure 4 reproduction.

Attention masks are neither class predictions nor automatically calibrated object masks. DAVIS uses first-frame instance labels and patch-feature correspondence with recent-frame memory; no parameter training at inference does not mean no supervision. The inspected script also has task-specific preprocessing and normalization. Its score cannot be claimed for thresholded attention maps.

### 6. Account for the complete cost

For $N$ patches, attention has a quadratic token term $O((N+1)^2D)$ and projections/perceptrons have $O((N+1)D^2)$ work per block. Reducing patch size from 16 to 8 multiplies patch count by four and the attention-score term by about sixteen at fixed resolution. The full update includes student forward/backward on every crop, teacher forward on two globals, head logits, optimizer states, teacher averaging and a distributed center reduction.

The final head alone has $256K$ direction parameters per network, about 16.8 million at the default size. Student gradients and two Adam moments add to student/teacher weights; logits and target probabilities add crop-dependent storage. The paper's backbone parameter counts and throughput omit this training head and multi-crop update. Local crops also consume encoder activations even though only globals reach the teacher. A resumable checkpoint includes both heads and optimizer state; the deployed trunk need not. Validation feature extraction, gallery storage, probe fitting and hyperparameter search are additional work.

## Use and adapt the method

The following changes are implementable proposals, not demonstrated improvements. Compare the original structure/recipe, changed structure/original recipe, and changed structure/targeted retuning under stated update and wall-time budgets. When tuning effort differs, also give the original structure comparable tuning. Recovery after retuning does not prove a unique cause; persistent degradation does not distinguish capacity from optimization by itself.

For every **training restart** below, create a new phase manifest and set its epoch/update/data cursors to zero. Initialize all active optimizer entries with zero moments **and zero per-parameter counts**, including retained parameters; fixed scales remain excluded. Unless a change below says otherwise, freeze all comparison-layer directions for phase epoch zero, while the trunk and preceding perceptron layers can learn. Restart learning-rate, decay, teacher-retention and teacher-temperature schedules from their core starting values. Use the core 300-epoch budget, ten learning-rate warm-up epochs and 30 temperature warm-up epochs as the explicit default. A shorter or otherwise changed budget must record replacement schedule lengths satisfying the core bounds; it is another candidate, not an implicit truncation. Reinitialize the phase's shuffle/randomness from its recorded seed. Keep the pre-conversion checkpoint separately. This is a controlled restart, not exact optimizer continuation. Each change states separately which weights, centers and teacher lag survive.

### Change resolution or patch size

For **frozen inference** at another resolution while retaining $P$, load the selected teacher trunk strictly, keep it in evaluation mode and interpolate its stored patch positions at runtime. There is no head, center, optimizer or teacher update in this operation. Record the new resize/crop dimensions in the downstream contract and refit any downstream head whose task protocol changes. Parameter shapes stay unchanged, but information, token count and attention normalization change, so the image-level function is not preserved.

For **training at another crop resolution**, require a full DINO checkpoint: retain the student trunk/head and its stored positional grid, use runtime interpolation for the new view sizes, copy that modified student state into the teacher and reset the center to zero. Apply the restart policy above, which discards the old teacher lag and optimizer trajectory. Keep patch divisibility and image/view alignment. If only the number of otherwise identical crop slots changes, individual deterministic forwards are preserved but training loss weights change; the crop/batch section below specifies that separate case.

For a concrete patch-16-to-patch-8 continuation, retain all student trunk parameters except the patch convolution; initialize the new kernel and bias using the new fan-in. Interpolate the stored patch-position grid from $14\times14$ to $28\times28$, preserving the class position. Keep the student head, then copy the entire modified student into a new teacher, reset center and all optimizer moments/counts, and start a new declared adaptation schedule. Save the old state separately. This intentionally discards the old teacher lag and is not function-preserving weight conversion.

Random nonzero patch weights immediately transmit different patch information; at positive learning rates gradients can reach them through the retained trunk and fixed head. The new teacher is stopped but changes after accepted student updates. Freeze prototype directions for the first adaptation epoch as in the tutorial, not the new patch projection. Use separate parameter groups for the new projection and retained parameters: begin with the original scaled peak for the new group and compare retained-group multipliers 0.1 and 1 under equal budgets. Warm both groups, restart the teacher-temperature ramp and use full precision first. These multipliers are proposed candidates, not published optima. Check activation/gradient scales and downstream detail-sensitive accuracy before changing more settings.

If random re-embedding destroys useful features, compare training the changed architecture from scratch and an explicitly interpolated-kernel conversion; do not call the latter function preserving. Include a same-patch higher-resolution baseline to separate token count from the embedding-kernel change. Measure memory and actual latency as well as accuracy.

### Reduce comparison-head width

Reducing $K$ addresses head parameter/logit cost; it does not reduce the exported backbone. Choose a fixed seeded subset of prototype rows using training-independent randomness, with $2\le K'<K$. Slice student and teacher directions/scales and the center using the **same ordered indices**. Keep all other weights. For the same input and backbone realization, each retained raw logit and centered value is initially unchanged. At a **fixed temperature**, its probability is the old probability renormalized over the retained set. The new phase also restarts teacher temperature, generally from 0.07 to 0.04, so its first teacher target additionally changes through temperature and is not merely that conditional old distribution. The distribution and gradient objective are not preserved.

Keep the sliced center because the retained raw coordinates still match its meaning. Keep the saved teacher lag, then apply the complete restart policy above, including new retention/temperature schedules, optimizer counts and freeze clock. Keep prototype directions frozen during the first epoch and scales fixed throughout; thereafter every retained direction can receive gradients. Deleted rows cannot learn. No new feature direction has been added, and there is no disconnected zero-initialized branch. Compare unchanged peak and a lower peak if gradient spikes appear, maintaining explicit schedule length and teacher-retention convention. Do not change temperature merely to force the old numerical loss level: the entropy baseline changed to $\log K'$.

Reject the reduction if equal-budget downstream probes or feature-rank diagnostics worsen beyond the predeclared tolerance. Appendix C's output-dimension experiment on p. 16 motivates examining $K$, but does not identify a universal minimum or semantic one-row-per-class interpretation. Appendix D's attention-head-count experiment changes a different dimension.

### Change crops, forward batch or accumulated batch

Without batch normalization, split a logical image batch across microbatches while holding teacher, center, temperatures and schedules fixed. Sum cross-entropy **sums**, divide gradients once by the logical image/pair count, and aggregate only the two global teacher-logit sums per image. Clip after all accumulation; make one student step, one teacher update and one center update. Clear gradients before the first microbatch, not between them. A failure in any microbatch discards the whole logical step and restores its starting randomness/state. This matches the full-batch objective for the same realized views/masks, up to floating-point reduction order; it does not guarantee bitwise equality.

When changing the logical batch, choose whether schedules preserve image exposures or optimizer-update counts and report both. To preserve an approximate moving-average horizon measured in images, a proposed starting conversion is

$$
\lambda_{\mathrm{new}}=\lambda_{\mathrm{old}}^{B_{\mathrm{new}}/B_{\mathrm{old}}},
\qquad
m_{c,\mathrm{new}}=m_{c,\mathrm{old}}^{B_{\mathrm{new}}/B_{\mathrm{old}}}.
$$

This preserves retention over equal image counts for constant coefficients; it does not preserve a changed optimization trajectory or exactly transform the cosine schedule. Recompute warm-up/decay arrays for the chosen budget. Compare the release's linearly scaled peak with an unchanged peak, prioritizing stability, teacher/student drift and feature quality.

Increasing $L$ leaves the center's participant count at $2B$. It changes the local-target fraction of the pair loss to $L/(L+1)$ and adds student work; it is not the same as increasing $B$. First inspect whether local crops contain task-relevant evidence. If they often remove the only diagnostic object, reduce their count or raise their minimum area before attributing failure to learning rate.

### Map the method to another setting

For grayscale industrial inspection, the objects can be images of parts and the views can be crops or rotations that preserve defect identity. Choose a validated **teacher-backbone-only** checkpoint with the same patch size and architecture. Construct the student, load those trunk weights strictly, then initialize a fresh DINO head using the core rules without reinitializing the loaded trunk. Copy this whole student into a new teacher, zero the center, and apply the complete restart policy above. Old heads, centers, teacher lag and optimizer state are neither required nor reused.

Accept 8-bit grayscale values from 0 to 255 for the stated image pipeline; repeat the channel into three channels before augmentation and retain the recorded RGB normalization as a declared starting convention. Higher-bit-depth or calibrated sensors require a recorded physical-range conversion first; do not silently rescale each image independently. This reuses weights, not natural-image semantics. Disable color jitter and solarization when intensity encodes the defect; allow flips only when orientation is irrelevant. Use part/session-level train/validation/test separation to prevent adjacent captures leaking across splits. Keep crop bounds large enough to retain the relevant part, then train with the complete procedure above and fit the frozen classifier or labeled gallery using the few available labels. New classes require a new probe with the specified initialization.

An invalid mapping is to treat arbitrary crops containing different objects or mutually exclusive faults as interchangeable positive views. The loss then explicitly asks the model to suppress useful distinctions; more training or a different warm-up cannot repair that target definition. Likewise, swapping an image sequence into the encoder without a meaningful token order, positional representation and view correspondence is architecture reuse without a complete method transfer.

## Specific limits and candidate improvements

The important limits are operational: view invariance can erase task information; a class-token loss does not directly constrain local correspondence; finer patches increase attention cost; and the comparison head can dominate pretraining state. The adaptation sections address the latter two with explicit tradeoffs. The following extension addresses the local-objective gap.

Use a masked-patch auxiliary objective with an unmasked teacher view and a geometrically identical masked student view. The nearest solution is iBOT, which uses shared class/patch heads and masked student globals for both losses. The tutorial extension below deliberately keeps the original unmasked class-token DINO path and uses a **separate** patch head; it costs extra forward work and does not claim iBOT's results. [I1, Section 3](https://arxiv.org/html/2111.07832v3)

~~~~text
restore validated student, teacher (retaining their lag) and class_center
S.patch_head = copy(S.class_head); T.patch_head = copy(T.class_head)
patch_center = zeros(K); S.mask = draw_from_nonzero_token_initializer(D)
reset moments and per-parameter ages for every student tensor; restart phase clocks
for each scheduled batch:
    snapshot complete committed state and stream/RNG cursors
    form local class loss SUM with same-view exclusion on unmasked crops as in §3
    retain unmasked teacher class logits raw_class[b,a] from both global slots
    patch_sum = 0; patch_n = 0; patch_logits_sum = zeros(K)
    for each real local image b and global slot a in [0,1]:
        crop = global_views[b,a]; N = patch_count(crop); require N>=2
        J = sample_without_replacement(range(N),clamp(round(mask_fraction*N),1,N-1))
        teacher_features = stop_gradient(T.trunk(crop,unmasked,return_final_normalized_tokens))
        e = S.patch_projection(crop); e[J] = S.mask
        x = prepend(S.class_token,e) + S.position_table_for_this_grid
        student_features = S.trunk_blocks_then_final_norm(x)
        for j in J:
            zt = stop_gradient(head(teacher_features[1+j],T.patch_head))
            zs = head(student_features[1+j],S.patch_head)
            q = stop_gradient(softmax((zt-patch_center)/teacher_temp))
            patch_sum -= dot(q,log_softmax(zs/student_temp))
            patch_logits_sum += zt; patch_n += 1
    nclass = allreduce_sum(local_class_pair_count); npatch = allreduce_sum(patch_n)
    require nclass>0 and npatch>0
    g = allreduce_sum(gradient(local_class_sum,S))/nclass
    g += alpha*allreduce_sum(gradient(patch_sum,S))/npatch
    for w in S:
        if fixed_scale(w) or (epoch==0 and w is either head's output direction):
            copy w, moments and age unchanged; continue
        d = g[w]*min(1,3/(norm2(g[w])+1e-6))
        Snew[w],optnew[w] = AdamW_proposal(S[w],d,old_opt[w],active_group_settings)
    Tnew[w] = retention*T[w]+(1-retention)*Snew[matching_name(w)] for teacher parameters
    cnew = m_class*class_center+(1-m_class)*allreduce_sum(sum(raw_class))/global_teacher_row_count
    pnew = m_patch*patch_center+(1-m_patch)*allreduce_sum(patch_logits_sum)/npatch
    if any loss, gradient, center, optimizer or model candidate invalid,
       or any reconstructed normalized head direction invalid:
        restore snapshot on all workers and return failed status
    commit Snew,Tnew,optnew,cnew,pnew,cursors and advance phase once
return completed teacher trunk with original input geometry; exclude heads and mask
~~~~

If workers retain one and three patch rows, the patch gradient and patch center each divide by four. Class pairs retain their own global count. The teacher always reads the same unmasked crop and patch index as its masked student counterpart. This is the separate-head proposal above. [DINO author head and loss](https://github.com/facebookresearch/dino/tree/94175993abde84179449d79e22eab7ea28dec14b)

Choose a mask fraction and positive loss weight $\alpha$ before each candidate run; proposed starting comparisons are fractions 0.15 and 0.4, and weights 0.1 and 1, with equal tuning budgets. Select exactly the rounded fraction of patches clamped between one and $N-1$; reject grids with fewer than two patches. Keep masks aligned to the same crop, not a differently resized global view. Use the restart policy's learning-rate, decay, retention, temperature and freeze clocks. The copied heads receive fresh optimizer entries, not entries copied from the old class head; all continued moments and counts also restart at zero. The teacher need not own a mask token because it only sees unmasked patches; average matching parameters by name, never by positional list order.

Keep **both original class-head and copied patch-head output directions** fixed for the first phase epoch, then release both; all scales remain fixed. The nonzero mask token and copied head allow gradients into the token, patch perceptron and backbone at the first positive learning rate. They do not guarantee that every individual gradient is nonzero. A zero auxiliary weight would prevent this learning, so it is a baseline, not an active warm-up for the new path. Use the core teacher temperature ramp and a separate patch center with retention 0.9 as declared starts; inspect patch-target entropy and masked/unmasked feature variation separately. Do not update that center with class logits or count each visible patch once per unrelated view.

The two denominators differ: image gradients use $2(L+1)B$, while patch gradients use the global number of selected tokens across both global views. Normalize those contributions separately before adding them and applying the single per-tensor clip. If distributed gradients are automatically averaged, undo that worker averaging for each contribution as in the core. There is no additional division after combining the already normalized gradients.

Count the added student global forwards, patch-head work proportional to selected tokens and additional teacher patch-head logits. Compare the untouched DINO recipe, added compute with no patch objective, this separate-head extension, and the established shared-head formulation under comparable budgets. Reject it if local correspondence or the downstream dense task fails to improve, or if global representation quality degrades beyond the task's tolerance. The proposal adds a learning signal; it does not repair invalid crop semantics or guarantee that patch probabilities correspond to human categories.

## Remaining gaps and sources

The exact Figure 4 threshold/best-head protocol remains inconsistent between the supplied manuscript sections. The tutorial's explicit visualization contract resolves implementation, but cannot certify the historical score. Published configurations, release defaults and the chosen recipe differ; checkpoint-specific training arguments were not recovered from the public args endpoint. Historical interpolation/PIL/library numerical equivalence and every inherited benchmark pipeline remain outside the claim. These gaps do not prevent implementing the core method or the declared modifications.

Primary sources: [P1, supplied arXiv v2](https://arxiv.org/abs/2104.14294v2); [C1, pinned author implementation](https://github.com/facebookresearch/dino/tree/94175993abde84179449d79e22eab7ea28dec14b); [L1, PyTorch 1.7.1 layer constructors](https://github.com/pytorch/pytorch/tree/v1.7.1/torch/nn/modules); [L2, AdamW](https://github.com/pytorch/pytorch/blob/v1.7.1/torch/optim/adamw.py); [M1, Mean Teacher](https://arxiv.org/abs/1703.01780); [S1, SwAV](https://arxiv.org/abs/2006.09882); [I1, iBOT v3](https://arxiv.org/html/2111.07832v3); [R1, register study v2](https://arxiv.org/html/2309.16588v2). The source record identifies inspected sections, unrecovered artifacts and their effects on guidance. Prior report reuse is limited to the cited BYOL construction and evidence boundaries.

## Review status

This document's engineering guidance and proposed modifications require their stated task-specific validation. Document acceptance is separate from implementation success, reproduced benchmark accuracy and measured practical benefit.
