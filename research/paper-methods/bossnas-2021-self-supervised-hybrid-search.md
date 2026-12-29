# BossNAS: learning a population target and searching hybrid architectures

## Conclusion and scope

BossNAS makes blockwise neural architecture search (NAS) independent of a fixed pretrained teacher. Several sampled paths learn from an ensemble of a moving target supernet; candidates are then rated against the population's representations without class labels. Its useful engineering contribution is the combination of **a common representation interface, cross-path bootstrapping, and population-relative scoring**. It does not establish that the population center measures task quality, that all architectural bias disappears, or that a greedy sequence of block selections finds the best complete network.

This report reconstructs the supplied 14-page arXiv revision **2103.12424v3, 19 August 2021**, including its supplementary material, and the ICCV 2021 method. The main worked construction uses the hybrid convolution–attention space, HyTra. Mobile inverted bottleneck and channel-width spaces are alternative adapters to the same search procedure. Search weights, a selected architecture, and a final supervised classifier are three different outputs. No model was executed or trained for this study. [P1, Sections 3–4 and Appendix A](https://arxiv.org/abs/2103.12424v3)

The supplied paper and released code differ materially. Below, **P1** means the supplied paper; **C1** means the author repository at `bb8b26a09e3ae7889dd118950b022be6b3ce99a0`; **C2** means its OpenSelfSup dependency at `ab8fc27c6b43679317eaf312b85461ba490606af`. The tutorial declares its operational choices instead of claiming to reproduce every published score. In particular, it corrects attention orientation, isolates scoring statistics, validates legal paths, and specifies transactional state updates. Those corrections have not been tested as a training recipe.

## Method coverage

| Component | Treatment and reason |
| --- | --- |
| Blockwise factorization and inherited teacher distillation | Reconstruct the predecessor, then replace its fixed teacher and target. |
| Ensemble bootstrapping | Full implementation: paired views, population participants, predictor, normalization, gradients and moving target. |
| Population-center search | Full conditional scoring, calibration, legal selection and returned artifact; distinguish the additive paper objective from the released greedy HyTra procedure. |
| HyTra candidate operators and shared weights | Work through spatial transitions, depthwise positional convolution, attention, adapters and initial learning. |
| Mobile and width search spaces | Define their different candidate interfaces and sharing; do not treat their benchmark correlations as direct HyTra evidence. |
| Supervised retraining and inference | Explain architecture materialization, fresh initialization, classifier training and export. Search does not produce a ready classifier. |
| Pretrained conversion, changed population, resolution and blocks | Give concrete modifications with initialization, training dependencies and diagnostic comparisons. |
| Exact historical job replay | Not claimed: manifests, accelerator behavior, full dependency defaults and checkpoint provenance are not recovered. |

## Construction and development

**Closest predecessor.** DNA partitions a supernet into blocks, feeds a fixed teacher's previous feature map into each student block, and trains sampled paths to regress its next feature map. It evaluates blocks separately, then combines their costs under a resource constraint. Its relative absolute-error score also compensates for teacher-feature scale. BossNAS inherits the factorization and proxy-search idea but removes this externally trained teacher. A teacher can influence which functions are easy to imitate without imposing a strict ceiling on the student's final accuracy. [DNA, Sections 3.1–3.4 and 4.4](https://arxiv.org/html/1911.13053v2)

**Changed operation.** For each training image, sample several candidate paths and augmented views. Their target-network projections jointly define a detached target. Every sampled online path predicts that common target through a predictor. The target parameters follow the online parameters by exponential moving average (EMA). At ranking time, replace the sampled population by the declared candidate population. This extends BYOL's moving-target regression across architectures. The [maintained BYOL report](byol-2020-bootstrap-representation-learning.md) supports the inherited distinction between target parameters, target normalization buffers and stop-gradient; it does not establish that BYOL's representation results imply accurate architecture ranking.

**The search space is also a contribution.** HyTra places convolution and attention choices at several resolutions and uses depthwise convolution to supply spatial information in both. It searches where to reduce resolution as well as which operator to use. Its positional operation is not an extra additive embedding outside the residual block. The search space, sampling distribution and training treatment remain inductive biases even without a fixed teacher. [P1, Sections 3.2–3.4, Figures 2–4]

Two external comparisons change engineering decisions. DONNA learns a full-network accuracy predictor from block errors and measured architecture accuracies, typically including second-order terms. This shows a concrete alternative to assuming unweighted block errors alone suffice; it introduces labelled full-network training and cannot be advertised as BossNAS's label-free search. [DONNA, Sections 3.2–3.3](https://arxiv.org/html/2012.08859v2) Contemporaneous Pi-NAS studies cross-path consistency, moving targets and downsample sharing. Its ablations make parameter interference and feature inconsistency competing explanations for improved rankings, alongside removing teacher preferences. Its 13-architecture comparison is narrow; it does not identify the cause of BossNAS's gains. [Pi-NAS, Sections 4.2 and 4.5](https://arxiv.org/html/2108.09671v1)

The later BossNAS Family paper adds masked image modeling and masked population search, explicitly addressing the lack of dense supervision. Only its primary bibliographic abstract was accessible here. It motivates investigating spatially sensitive objectives, but supplies neither a verified implementation in this report nor proof that spatial supervision explains the 2021 results. [BossNAS Family, TPAMI 2025 abstract](https://pubmed.ncbi.nlm.nih.gov/40031006/)

## What the diagrams establish

All figure-bearing pages were inspected as images, not only extracted text.

| Location in supplied PDF | Read from the image | Engineering consequence |
| --- | --- | --- |
| Figure 1, p. 1 | Contrasts complete-path supervision, teacher-guided blocks and the proposed population target. | The supervised teacher is replaced; block partitioning is inherited. The sketch does not specify state-update order. |
| Figure 2, p. 4 | Selected earlier paths feed online and target branches; several current paths and views contribute to a common target. | Preserve image identity through path/view batching. Prefix behavior and normalization require code inspection. |
| Figures 3–4, p. 5 | Spatial alternatives, residual shortcuts, projection and positional convolution inside both candidate types. | A shape match alone does not authorize changing stride or moving positional convolution outside the block. |
| Figure 5 and Table 1, p. 6 | The selected hybrid uses early reductions and both operator types; ablation architectures use the same space. | Compare complete configurations, not simply counts of attention layers. |
| Figure 6, p. 7 | Correlation plots have different score scales; BossNAS/DNA plot negative cost. The mobile comparison has 23 architectures. | Lower raw cost is better. Do not reverse the ranking or mistake correlation for accuracy. |
| Figure 7, p. 8; Figure 9, p. 14 | Ranking correlations rise and then flatten over epochs in the reported runs. | A plateau suggests a stopping diagnostic, not a universal epoch count or uncertainty estimate. |
| Figure 8, p. 13 | Three-thousand-model samples for the two CIFAR datasets. | Do not conflate these panels with the full 32,768-model size-space analysis. |
| Figure 10, p. 14 | Hand-designed ResNet50-T, ViT-T/16 and BoTNet-T layouts; blue convolution and red attention nodes at several scales. | HyTra represents convolution-only, attention-only and mixed designs; the attention-only example requires an initial jump to stride 16. |

## Evidence and possible causes

| Observation from P1 | What it supports | What remains confounded |
| --- | --- | --- |
| Table 3: mobile-space Kendall correlation $0.65$ for BossNAS, $0.62$ for DNA with EfficientNet teacher, $0.23$ with MobileNetV1 teacher; SPOS is $-0.18$. | Teacher choice matters in this comparison; the proposed proxy ranks this small set well. | Teacher quality, feature compatibility, optimization and proxy definition all change. These are not HyTra-wide correlations. |
| Table 5: naive bootstrapping plus unsupervised rating gives $0.12$; ensemble training plus supervised linear rating gives $0.55$; the proposed combination gives $0.65$. | Training and rating choices both matter under these settings. | This is not a complete factorial experiment isolating every component. |
| Table 4/Table 6: size-space CIFAR-100 accuracy $70.86\%$ and Kendall correlation $0.59$; cross-entropy baseline correlation $0.43$. | Evidence extends beyond the mobile operator space. | Shared width slices, dataset, optimization and benchmark lookup protocol differ from HyTra. |
| Table 1: BossNet-T0 without squeeze-and-excitation reaches $80.5\%$; the squeeze-and-excitation/SiLU configuration reaches $80.8\%$ on ImageNet. | A searched hybrid can be competitive under its retraining recipe. | The second comparison changes activation as well as channel gating. Higher-resolution rows and T1 additionally change evaluation or architecture. |
| Table 2: BossNet-M2 reaches $77.4\%$, versus DNA's $77.5\%$. | Gains are conditional, not uniformly superior to the predecessor. | Mobile recipes and resource points are not identical. |

Table 1's milliseconds measure **forward and backward training work**, batch 32 on one RTX 3090. They are not deployment inference latency. Table 3's ten GPU-days versus another method's TPU-days is not a hardware-matched speed ratio. P1's “100%” traversal concerns its candidate proxy search, not guaranteed task-optimal accuracy. No repeated-run uncertainty is supplied for the displayed ranking curves.

Removing a fixed teacher plausibly removes one preference, but a population center can prefer common architectures, low-variance features or readily optimized shared parameters. It is also affected by the relative frequency of convolution and attention paths. To discriminate these accounts, hold the candidate set, training budget, validation images and retraining recipe fixed; compare fixed teacher, one-path moving target, and multi-path target. Separately compare equal-path and operator-balanced sampling, unit-vector and raw-vector ensembles, and joint versus isolated parameters for a small set of candidates. Specify these comparisons without requiring them to write the method report. Failed retuning alone would not prove an architecture has insufficient capacity.

### Reconcile paper and release before implementation

| Boundary | Inspected difference | Tutorial decision |
| --- | --- | --- |
| Whole-network search | P1 Eq. 6 gives a weighted sum of block scores. C1 HyTra fixes a winning prefix and restricts the next stage. | Teach conditional greedy search as the worked route; explain the distinct fixed-boundary additive route below. |
| Prefix training | C1 passes gradients through the selected online prefix. Its target prefix follows EMA; ranking feeds the target prefix to both branches. | Preserve these dependencies; do not call previous blocks frozen or independently trained. |
| Representation ensemble | C1 training normalizes each target vector before averaging; ranking averages raw vectors, then the predictor head normalizes the mean. | Keep both conventions explicit. Normalizing before averaging is a separate ranking modification. |
| Loss scale | C1 backpropagates the sum over sampled paths and both directions, divided only by accumulation intervals. Its log averages paths. | Define the optimized objective separately from the displayed loss. |
| Attention orientation | Search `hytra_ops.py` uses channel-first values multiplied by the attention matrix without transposing it. The December retraining correction uses the transpose. | Teach query-row attention correctly; retain the discrepancy as a source limit. |
| Scoring state | C1 repeatedly resets live batch-normalization buffers, uses momentum one for calibration and later returns to training without restoring that setting. | Score isolated copies with a fully declared calibration policy; never contaminate training state. |
| Training configuration | P1 reports 20 epochs per ImageNet block and a held-out training subset. The released HyTra config uses six epochs per stage and validation-directory paths. | Record manifests and schedules. Neither filename nor configuration proves which job produced a paper result. |

See [C1 training processor](https://github.com/changlin31/BossNAS/blob/bb8b26a09e3ae7889dd118950b022be6b3ce99a0/searching/bossnas/apis/train.py), [HyTra model](https://github.com/changlin31/BossNAS/blob/bb8b26a09e3ae7889dd118950b022be6b3ce99a0/searching/bossnas/models/siamese_supernets/siamese_supernets_hytra.py), [validation hook](https://github.com/changlin31/BossNAS/blob/bb8b26a09e3ae7889dd118950b022be6b3ce99a0/searching/bossnas/hooks/val_hook.py), and [attention correction](https://github.com/changlin31/BossNAS/commit/bb8b26a09e3ae7889dd118950b022be6b3ce99a0). The discrepancy is established by source inspection, not a reproduced failure or a claim about every historical checkpoint.

## Implement the method

### 1. Specify images, population and the shared representation interface

Split search-training, search-validation and final evaluation by image identity. P1 holds out 50,000 ImageNet training images for search validation, then retrains the selected architecture on the full training set and evaluates on the official validation set. Labels are unused in both search phases; they are required for supervised final training. Preserve exact manifests, ordered class names and transform seeds. Do not select architectures on final evaluation results.

Require finite RGB images, convert eight-bit values once to $[0,1]$, and reject unsupported ranges before state changes. Each sampled path receives its own two augmented views of each source image. Keep view-family labels consistent across all paths: an ensemble combines different views of the **same** image, never different images. The released recipe uses random resized $224\times224$ crops, horizontal flips, color jitter, grayscale, blur and solarization, followed by ImageNet channel normalization. Blur probabilities are $0.1$ and $1$, and solarization probabilities $0$ and $0.2$, for the two families. The supplied configuration does not recover every historical transform implementation. A new implementation must version its crop/interpolation/color policies; the remaining procedure accepts those recorded view generators as inputs rather than claiming pixel-exact historical reproduction. [C1 HyTra configuration](https://github.com/changlin31/BossNAS/blob/bb8b26a09e3ae7889dd118950b022be6b3ce99a0/searching/configs/hytra_bs64_accumulate8_ep6_multi_aug_gpus8.py)

At a current block, let $\mathcal A$ be a finite list of legal paths with stable identifiers. A path selects one operator at every layer. Online parameters $\theta$ include the stem, selected prefix, current candidate bank, projector and predictor. Target parameters $\xi$ include matching backbone and projector parameters, without a predictor. Earlier selected paths have fixed identities but trainable online weights. Each stage owns its projector and predictor; unused future-stage weights receive no optimizer update.

Use $P$ distinct paths sampled uniformly from $\mathcal A$ per microbatch, with $1\leq P\leq |\mathcal A|$. C1 uses $P=4$. This is uniform over paths, not equal exposure of each operator. Two families of $P$ views for each of $B$ images form a logical tensor of shape $[B,2,P,3,H,W]$. Store source IDs separately. Distributed target shuffling must record and invert the permutation before averaging; otherwise correct shapes conceal incorrect positive pairs.

A candidate returns a spatial feature map. For HyTra, C1 first converts endpoint channels to 2048: at spatial strides $4,8,16$, apply a depthwise convolution with kernel and stride $8,4,2$ respectively, no padding, then a bias-free pointwise projection and batch normalization; the stride-32 endpoint is already 2048 channels. At the base resolution these maps become $7\times7$. Global spatial averaging is followed by affine $2048\rightarrow4096$, batch normalization, ReLU and affine $4096\rightarrow256$. The online predictor is affine $256\rightarrow4096$, batch normalization, ReLU, affine $4096\rightarrow256$. Both affine layers have biases; neither final output has normalization or activation. Adapters belong to the projector, not the exported classifier. [C1 projector](https://github.com/changlin31/BossNAS/blob/bb8b26a09e3ae7889dd118950b022be6b3ce99a0/searching/bossnas/models/siamese_supernets/boss_necks.py)

### 2. Construct HyTra operators and legal paths

The stem is a 64-channel $7\times7$ convolution, stride two, padding three; batch normalization and ReLU; then $3\times3$ max pooling, stride two, padding one. Output strides $s\in\{4,8,16,32\}$ have widths $C(s)\in\{256,512,1024,2048\}$. Sixteen choice layers are grouped into four search blocks of four. Convolution is available at every scale; attention only at strides 16 and 32. A subsequent layer stays at its incoming resolution or halves it, stopping at stride 32.

For a given layer, operator type and output scale, allocate separate input projection, positional convolution, first normalization and shortcut for its stay/reduce cases; share the subsequent operator body between those cases. Different layer positions and different operator types do not share that body. The tutorial follows P1's broader initial fabric: the first choice may start at any output stride $s\in\{4,8,16,32\}$, with attention still restricted to the last two. Set $r=s/4$. Before that first residual operator, apply a depthwise convolution to the 64-channel stem output with kernel and stride $r$, no padding, then a pointwise projection to **$C(s)/4$** channels and batch normalization. The residual operator now runs at the selected scale, so its positional convolution has stride **one**; do not reduce resolution twice. Its shortcut changes channels to $C(s)$. This adapter follows C1's module construction, whereas P1 describes initial downsampling more briefly as strided convolutions. C1's actually sampled first-block restricted table starts only at stride 4 or 8. The tutorial's broader first choice is therefore not the exact released sampling distribution.

The channel-first input is $[B,C_{\mathrm{in}},H,W]$. Reduce channels to $d=C_{\mathrm{out}}/4$. Apply a depthwise $3\times3$ convolution, padding one and stride equal to the selected transition, then batch normalization and ReLU. This is the positional operation: its output is the convolution itself, not the input plus that convolution. For ResConv, follow with a $3\times3$ convolution at stride one, normalization and ReLU. For ResAtt, use the attention below, normalization and ReLU. Expand with a pointwise convolution to $C_{\mathrm{out}}$ and normalize. Add the shape-matched shortcut, then ReLU. Matching-shape shortcuts are identity. A channel-only transition uses a bias-free $1\times1$ convolution, stride one, normalization and ReLU. A reduction uses a bias-free $3\times3$ convolution, stride two, padding one, normalization and ReLU. Both branches therefore use the same ceiling-halving geometry. No squeeze-and-excitation gate is present in the base search operators.

For a first-choice attention path at stride 16, a $224\times224$ input becomes a $[B,64,56,56]$ stem output. The stem adapter has kernel/stride four and produces $[B,256,14,14]$. The stride-one residual attention operator keeps the $14\times14$ grid, uses four 64-dimensional heads, and expands to $[B,1024,14,14]$; its shortcut projects 256 to 1024 channels without spatial reduction. If the remaining choices in this search block stay at stride 16, the endpoint projector then uses depthwise kernel/stride two, projects to 2048 channels, and averages its $7\times7$ grid before the shared multilayer projector. This separates initial reduction, residual processing and search-head reduction.

For attention, take $h=C_{\mathrm{out}}/(4\cdot64)$ heads of width 64. A pointwise projection creates queries, keys and values. In token-first notation they have shape $[B,h,N,64]$, where $N$ is the post-reduction spatial area. Define

$$
A_{bij}=\operatorname{softmax}_{j}\!\left(\frac{Q_{bi}^{\mathsf T}K_{bj}}{\sqrt{64}}\right),\qquad
O_{bi}=\sum_j A_{bij}V_{bj}.
$$

The omitted head index is independent, not summed across heads. Subtract each query row's maximum before exponentiation; normalize over valid key positions. Reshape the concatenated heads back to the spatial grid in the original row-major order. C1's channel-first layout requires multiplication by $A^{\mathsf T}$. With $A=\begin{bmatrix}0.8&0.2\\0.3&0.7\end{bmatrix}$ and scalar values $[1,3]$, the correct outputs are $[1.4,2.4]$; multiplying channel-first values by untransposed $A$ gives $[1.7,2.3]$. Both have the expected shape. Positional depthwise convolution reduces the cost of the positional mechanism; it does not remove the quadratic attention matrix. [C1 search operators](https://github.com/changlin31/BossNAS/blob/bb8b26a09e3ae7889dd118950b022be6b3ce99a0/searching/bossnas/models/operations/hytra_ops.py), [corrected retraining operator](https://github.com/changlin31/BossNAS/blob/bb8b26a09e3ae7889dd118950b022be6b3ce99a0/retraining_hytra/boss_candidates/bot_op.py)

```text
HYTRA(image,path,bank):
    X=maxpool(relu(BN(conv7(image,64,stride=2,pad=3))),kernel=3,stride=2,pad=1)
    s=path[0].output_stride; r=s/4
    X=BN(pointwise(depthwise(X,kernel=r,stride=r,pad=0),channels=C(s)/4))
    for i,choice in enumerate(path):
        stride=1 if i==0 else choice.output_stride/path[i-1].output_stride
        out=C(choice.output_stride); d=out/4
        branch=bank[i,choice.op,out]; entry=branch.entry[stride]
        U=relu(entry.bn(entry.depthwise3(entry.pointwise(X,d),stride,pad=1)))
        if choice.op==convolution: U=branch.conv3(U,stride=1,pad=1)
        else:
            Q,K,V=split_heads(branch.qkv(flatten_spatial(U)),head_width=64)
            U=restore_grid(concat_heads(softmax(Q@transpose_last_two(K)/8,axis=key)@V))
        U=branch.output_bn(branch.pointwise(relu(branch.body_bn(U)),out))
        if stride==2: skip=relu(entry.shortcut_bn(entry.shortcut_conv3(X,out,stride=2,pad=1)))
        elif channels(X)!=out: skip=relu(entry.shortcut_bn(entry.shortcut_pointwise(X,out)))
        else: skip=X
        X=relu(skip+U)
    return X

PROJECT(X,s,head):
    if s<32: X=head.adapter_bn(head.adapter_pointwise(head.depthwise(X,kernel=32/s,stride=32/s,pad=0),2048))
    return head.linear2(relu(head.mlp_bn(head.linear1(spatial_mean(X),4096))),256)
```

Generate paths by extending a prefix one layer at a time with every legal stay/reduce operator. Reject an extension before computation if its input channels, stride transition, available module bank or endpoint adapter do not match. Also require at least one legal completion through the remaining blocks. C1 uses hard-coded tables with 51, 99, 80 and 16 paths for incoming stride 4, 8, 16 and 32 respectively, but constructs stage-dependent module banks; validate table entries against actual banks rather than trusting a mutable stage-depth index. For the tutorial, construct each stage's bank from the validated incoming boundary and allow only the above transitions. This explicit geometry policy replaces C1's comparison against a hard-coded feature-map size, which is unsafe when input resolution changes.

### 3. Initialize parameters and define normalization state

C1's backbone initialization routine is empty and relies on constructors, while projector linear weights receive Kaiming initialization and predictor weights normal initialization. To make a new implementation determinate, the tutorial uses Kaiming normal convolution/projector weights with variance $2/\mathrm{fan\_in}$, normal predictor weights with standard deviation $0.01$, and zero biases. Batch-normalization scales start at one and offsets at zero, except each residual branch's final scale starts at zero. Copy all matching online backbone/projector parameters and initial buffers to the target. This is an explicit recipe, not a recovered historical random seed or constructor identity.

Zero final scale makes the residual contribution initially zero. Upstream branch weights initially receive zero task gradient; the final scale and offset can receive a gradient, enabling upstream learning on later updates. The shortcut and projector/predictor can learn immediately. Post-addition ReLU means this is an exact identity only for matching shapes and nonnegative input. Projected transitions are not identities. Do not zero both an added branch's gate and its output projection: that can prevent either from receiving a useful first gradient.

Batch normalization uses current microbatch statistics during search training, separately for each path and view call. Spatial layers aggregate over examples and spatial locations; projector/predictor layers aggregate over examples. Require at least two images in each actual head-normalization group. Accumulation increases the optimizer's image count, not this group size. The tutorial uses synchronized groups across workers and documents this departure from C1's local statistics plus target shuffling. Each online and target normalization layer owns its own buffers.

For a declared convention, normalize by population variance with $\epsilon=10^{-5}$; update running mean and sample variance with new-observation weight $0.1$. Initial buffers are mean zero, variance one, count zero. Maintain counts; evaluation requires calibrated or trained statistics. Average sufficient statistics with sample counts when synchronizing; averaging local variances alone omits between-group variation. EMA updates trainable scales and offsets, **not** running buffers. Target forward calls update target buffers without gradients. Recomputed forward calls reuse the same statistics and random draws without committing buffer updates twice.

### 4. Compute the ensemble objective and commit one update

For path $p$, image $i$ and view family $a\in\{1,2\}$, let $z_{ipa}^{\xi}$ be the target projection and $u_{ipa}^{\theta}$ the online prediction after its predictor. Define $\nu(z)=z/\|z\|_2$ on finite vectors with norm greater than a declared floor $\epsilon_z=10^{-12}$. Accumulate norms in sufficient precision. This tutorial treats a vector at or below that floor, or a nonfinite derived value, as an invalid update, rather than silently changing the normalized objective. Define

$$
c_{ia}=\nu\!\left(\frac1P\sum_{p=1}^{P}\nu(z_{ipa}^{\xi})\right),\qquad
L=\frac1B\sum_{i=1}^{B}\sum_{p=1}^{P}\sum_{a=1}^{2}
\left\|\nu(u_{ipa}^{\theta})-\operatorname{sg}(c_{i,3-a})\right\|_2^2.
$$

Here $\operatorname{sg}$ means stop-gradient. C1 uses negative twice cosine similarity rather than squared distance; on the stated unit-norm domain their gradients agree and their losses differ by the constant $4P$. It **sums paths and directions**, averages images, then averages equal-sized accumulation microbatches. A path-averaged displayed loss is not the optimized loss. If microbatches differ in size, weight their contributions by source-image counts; do not average their means equally. Data-parallel gradients represent the global example mean exactly once.

For the tutorial's Layer-wise Adaptive Rate Scaling (LARS) update, each active non-bias, non-normalization tensor $w$ forms $r=g+\lambda w$; multiply by $10^{-3}\|w\|_2/\|r\|_2$ when both norms are positive, otherwise by one. Excluded parameters use $r=g$ without decay or trust scaling. Update velocity $v\leftarrow0.9v+r$, then $w\leftarrow w-\eta v$. Skip entirely parameters unused in this update; following C1, skip exactly zero task-gradient tensors as well, retaining their velocity. These declared semantics avoid depending on uninspected optimizer defaults; they are not an assertion of exact historical equivalence.

P1/C1's proposed starting context is peak rate $4.8$, effective batch 4096, decay $10^{-6}$ and $P=4$, with one warm-up epoch and cosine decay. They are coupled settings, not scale-free constants. Let $k$ count successful updates within the current stage, $K$ its declared total and $K_w<K$ its warm-up updates. Use a linear ramp from $10^{-4}\eta_{\max}$ to $\eta_{\max}$ during warm-up and then cosine to zero over the remaining updates. Specify integer rounding when converting epochs to updates. Set $\tau_k=1-(1-0.99)(1+\cos(\pi k/K))/2$ and, after a successful optimizer update, set $\xi\leftarrow\tau_k\xi+(1-\tau_k)\theta$ for corresponding backbone/current-projector parameters. Update once per optimizer step, not per path, view or microbatch. No predictor is copied to the target.

```text
For each stage, for each scheduled optimizer update:
    Snapshot parameters, optimizer, buffers, counters and random/data state.
    Zero accumulated gradients; keep target parameters fixed for this update.
    B=global_count_of_source_images_in_this_optimizer_window; require B>0
    unit(z)=z/norm(z) with finite norm above 1e-12 on each image's feature axis
    for local microbatch:
        paths=sample_without_replacement(legal_paths,P)
        for p in paths and a in [0,1]:
            image_ids,X=views[p,a]; path=selected_prefix++p; s=path[-1].output_stride
            z=PROJECT(HYTRA(X,path,target_bank),s,target_stage_head)
            target[p,a]=stop_gradient(unit(z)) aligned to image IDs by inverse permutation if shuffled
            q=PROJECT(HYTRA(X,path,online_bank),s,online_stage_head)
            online[p,a]=unit(predictor.linear2(relu(predictor.bn(predictor.linear1(q)))))
        center[i,a]=stop_gradient(unit(sum_p(target[p,a][i])/P)) for each image and view
        loss=sum_(i,p,a) squared_norm(online[p,a][i]-center[i,1-a])/B
        backward(loss) into online stem, prefix, selected operators, projector and predictor
    g=sum_workers(unscale(local_gradients)); next_weight,next_velocity=copy(online,velocity)
    for active tensor w with nonzero task gradient:
        r=g[w] if excluded_from_decay_and_LARS else g[w]+decay*w
        trust=.001*norm(w)/norm(r) if eligible and both norms positive else 1
        next_velocity[w]=.9*velocity[w]+trust*r; next_weight[w]=w-rate*next_velocity[w]
    for paired backbone/projector tensor w: target_next[w]=tau*target[w]+(1-tau)*next_weight[w]
    validate all candidate parameters, velocities and separate online/target running buffers.
    If invalid: restore the snapshot; report failure; do not advance the schedule.
    Otherwise commit optimizer, EMA and forward buffers together; increment k.
```

Store the selected prefix, candidate bank specification, source manifests, weights, per-worker state if local normalization is chosen, optimizer velocities, stage-local update count, EMA schedule, accumulation position and random generators. The simplest resumable policy checkpoints only committed update boundaries. On failure, return the last valid checkpoint and a failure record; do not silently select an architecture from a partially updated model. Mixed precision may lower its loss scale and retry a recorded batch, but it must not advance EMA on a skipped optimizer update.

### 5. Calibrate, score, select and advance stages

Freeze a full stage snapshot. Use fixed validation image IDs and exactly one cached view of each family per image, identical for every candidate. Store actual tensors or deterministic transform seeds outside transient worker caches. Scoring views are not refreshed per candidate. Use a separate fixed calibration set drawn from search-training images; no labels are needed.

The tutorial uses isolated copies and deterministic batch-normalization calibration. First freeze all affine parameters and calibrate the target prefix in evaluation order. For each normalization layer, hold already calibrated predecessors in evaluation mode, stream the fixed calibration inputs, and accumulate that layer's pre-normalization count, sum and squared sum in high precision. Compute population mean and variance, check finiteness and nonnegative variance up to roundoff, and store them. Repeat for each candidate's target block/projector and online block/projector/predictor, using the common target prefix as input to both. Separate candidate copies own separate calibrated statistics even when their trainable weights originate in a shared bank. This layerwise policy is more expensive than C1's single-batch live recalibration but defines a reproducible evaluation function and calibrates the predictor too. Keep dropout and stochastic depth disabled. Never mutate training statistics or EMA during ranking.

For every validation image $i$ and view family $a$, compute the raw target projection $z_{ica}$ for **all** candidates $c\in\mathcal A$ using their calibrated copies. Match image IDs, then compute the released ranking convention

$$
\bar c_{ia}=\nu\!\left(\frac1{|\mathcal A|}\sum_{c\in\mathcal A}z_{ica}\right),\qquad
S(c)=\frac1{N_{\mathrm{val}}}\sum_i\sum_{a=1}^{2}
\left\|\nu(u_{ica})-\bar c_{i,3-a}\right\|_2^2.
$$

Every candidate shares the same center for an image/view. Include the candidate itself in that population. Lower score is better. Sum per-example losses and divide by the number of unique images, rather than averaging unequal batch means. A rank with a duplicated padding example must deduplicate by ID before the final count. A zero or nonfinite center invalidates the common scoring run; dropping that image or candidate after seeing its score would change the objective. Report failure and repair calibration/training under a declared new run.

For memory efficiency, first stream target projections into an accumulator indexed by image and view; then stream online candidates against the saved centers. Storage is proportional to $N_{\mathrm{val}}D$ for projection width $D$, rather than storing every candidate output. Each candidate must reuse its identical calibrated copy and fixed views across passes. Partitioning images into chunks does not change the objective; changing the population within each chunk does.

```text
At the end of the stage's declared training budget:
    paths = [empty path carrying the selected prefix's end stride]
    repeat four choice layers:
        extend each partial path by (s,op) with s in {incoming,2*incoming} intersect {4,8,16,32}
        on the first choice of the whole tutorial instead allow s in {4,8,16,32}
        allow convolution at each s and attention only at s in {16,32}
        keep extensions present in this layer's bank with matching input and output adapters
    A = completed paths with at least one compatible completion through the remaining stages
    require A nonempty; freeze one snapshot and the same scoring views for all A
    for candidate c in A: make private copies of its target and online routes
        for normalization layer in input-to-output order:
            stream fixed calibration examples with previously calibrated predecessors frozen
            mu = sum(inputs)/count; var = sum(inputs^2)/count - mu^2  # per channel
            require finite supported moments; install calibrated buffers on this copy only
    for unique validation image i, view v in {0,1}:
        z[c] = target_projection[c](fixed_view[i,v]) for each c, with common target prefix
        center[i,v] = unit(mean_c(z[c]))   # raw projections; reject nonfinite or zero norm
    for c in A:
        score[c] = sum_(i,v) squared_norm(unit(online_prediction[c](fixed_view[i,v]))
                                         - center[i,1-v]) / number_of_unique_images
        record score, per-image sums, counts and frozen snapshot identity
    Keep candidates satisfying the declared complete-path feasibility rule.
    If none remain, return NO_FEASIBLE_ARCHITECTURE and the valid score table.
    Select minimum score; break exact ties by stable path identifier.
    Append its path identity to the selected prefix.
    Preserve online/target trained weights; discard scoring copies and buffers.
    Construct the next legal candidate bank from the selected endpoint.
    Initialize new weights and matching target copies; use a fresh stage head.
    Reset stage optimizer velocity and stage schedules; continue training.
After the last stage:
    Return architecture specification, all conditional score tables,
    search-state checkpoint, manifests and selection policy.
```

This is a **conditional greedy** route. Earlier choices determine later inputs, population and scores. It can miss a better complete architecture. A fixed-boundary alternative implementing P1 Eq. 6 requires all block tables to have been evaluated under explicitly fixed input/reference states and common scale conventions. Enumerate legal combinations, reject incompatible boundaries or exceeded budgets, and minimize $\sum_b\lambda_b S_b(c_b)$ with declared nonnegative weights. For additive nonnegative costs, partial-cost lower bounds can prune combinations. For measured whole-network latency, evaluate the full combination: summing isolated operator latency is not equivalent. Return no feasible result when appropriate and use the same stable tie rule. Neither route turns a proxy optimum into a guarantee of final accuracy. Do not apply tables from one prefix to a different prefix as though unchanged.

For a concrete contrast, a first block with proxy costs $0.1$ and $0.2$ can lead to best conditional second-block costs $1.0$ and $0.1$. Greedy picks the first branch and total $1.1$; examining both prefixes yields $0.3$. The first block's advantage cannot justify deleting the other prefix when scores depend on it.

### 6. Materialize the architecture and train the returned classifier

The final architecture is not the supernet with unused branches left active. Decode each selected path into operator, width, resolution and stride choices; preserve all required input adapters and shortcuts. Remove search projectors, predictors and EMA teacher. Allocate fresh parameters, with the initialization in step 3, and a fresh affine classifier from global-average-pooled final features to the ordered class list. Use a nonzero random classifier weight matrix so the backbone can receive an immediate gradient; initialize bias zero. Reset optimizer, normalization and schedules. Search weights may be retained as a separate optional artifact, but P1's final result is trained from scratch.

The released BossNet-T0 has convolution/attention choices at successive spatial stages encoded as `[C]`, `[C]`, `[C,C,C,A,C]`, `[A,A,A,C,A,A,A,A,A]`. Its retraining implementation uses average-pool-plus-pointwise projected shortcuts, unlike the activated projections in the search operator. Its T0 variant also adds squeeze-and-excitation and SiLU; `T0_nose` uses ReLU without that gate. T1 keeps the same choice sequence but removes the last downsampling. These are named **retraining variants**, not automatic function-preserving exports of arbitrary search weights. The worked minimal classifier uses the selected base operators without adding the optional gate. [C1 BossNet constructors](https://github.com/changlin31/BossNAS/blob/bb8b26a09e3ae7889dd118950b022be6b3ce99a0/retraining_hytra/boss_models.py)

```text
selected_path=concatenate(winning_paths_in_stage_order)
bank=initialize_fresh_operators_for(selected_path); head=affine(final_width,num_classes)
best=NONE
for training batch X,labels in the declared retraining budget:
    X,q=apply_same_augmentation_to_images_and_smoothed_targets(X,labels)
    logits=head(spatial_mean(HYTRA(X,selected_path,bank)))
    loss=-sum(q*logsoftmax(logits,axis=class))/number_of_images
    commit_checked_AdamW_step(gradients(loss,[bank,head]),staged_BN_buffers)
    if supervised_EMA: update_shadow_from_accepted_weights(); copy_accepted_BN_buffers()
    if validation_due:
        accuracy=mean(predicted_class==gold) over the full held-out split using preselected online_or_shadow
        if accuracy finite and (best absent or accuracy>best.score):
            best=copy(online_or_shadow_model,its_BN_buffers,accuracy)
if best absent: return NO_VALID_CLASSIFIER
X=deterministic_preprocess(inference_images)
logits=best.head(spatial_mean(HYTRA(X,selected_path,best.bank_in_eval_mode)))
require finite(logits); return logits,softmax(logits,axis=class),class_ids[first_argmax(logits,axis=class)]
```

For supervised training, compute logits $\ell_i$, stable log-softmax and mean cross-entropy $-\sum_j q_{ij}\log p_{ij}$ over images. With label smoothing $\varepsilon$, define $q=(1-\varepsilon)\operatorname{onehot}(y)+\varepsilon/C$ for $C$ classes. If mixing images, apply the same mixing coefficient to their target distributions; for patch replacement use the actual replaced area. P1's BossNet-T training uses AdamW, peak rate $10^{-3}$, batch 1024, decay $0.05$, model EMA $0.99996$ and a DeiT-style augmentation recipe. C1's command-line rate is scaled by global batch divided by 512; do not scale the already effective paper rate twice. Its default run length is 300 epochs with five warm-up epochs. These settings describe a starting context, not a guarantee under a new architecture or dataset.

For an explicit minimal training recipe, use the same recorded training-view generator without multi-path targets, mean cross-entropy, AdamW with declared moments $(0.9,0.999)$ and denominator epsilon $10^{-8}$, and the warm-up/cosine construction in step 4. Exclude biases and normalization parameters from decoupled decay; for other tensors apply $w\leftarrow(1-\eta\lambda)w-\eta\hat m/(\sqrt{\hat v}+\epsilon)$ after the usual bias-corrected first/second moment updates. This explicit recipe is a tutorial alternative to the full unexpanded DeiT augmentation stack, not a numerical reproduction claim. Use held-out training data to select peak rate and duration, with the same budget for comparators. The mobile models' reported RMSProp recipe is separate and should not be substituted silently.

Commit parameters, optimizer and normalization buffers atomically after finite-value checks, as above. If keeping a supervised EMA model, update its floating parameters only after a successful step, copy current normalization buffers, and record this tutorial convention; counters are copied, not averaged. Choose ordinary or EMA validation **before** comparing checkpoints. Export exactly the selected model and its own buffers, class mapping, image transform and architecture specification. The search EMA teacher is unrelated to this final-training EMA model.

Inference disables random augmentation and uses a recorded deterministic resize/crop, channel normalization, backbone, spatial average, classifier and softmax. Return logits, class probabilities and predicted class; break equal logits by class index. Aggregate accuracy by examples, not batches. Reject incompatible channels/geometry or nonfinite outputs rather than emitting a class. On interrupted retraining, return the best valid checkpoint only if its held-out selection rule was declared; otherwise return an incomplete-training artifact, not a completed classifier.

### 7. Alternate spaces and cost accounting

The released mobile adapter uses five searched blocks, with the following fixed boundaries. Each layer selects expansion three or six and depthwise kernel three or five. The 18 searched layers are separate from the final fixed stage.

| Part | Input/output channels | Layers and first-layer stride |
| --- | --- | --- |
| Stem | RGB to 32, then 16 | $3\times3$ convolution at stride two, then expansion-one depthwise-separable block at stride one |
| Search block 1 | 16 to 24 | Two layers; first stride two |
| Search block 2 | 24 to 40 | Four layers; first stride two |
| Search block 3 | 40 to 80 | Four layers; first stride two |
| Search block 4 | 80 to 112 | Four layers; first stride one |
| Search block 5 | 112 to 192 | Four layers; first stride two |
| Fixed final stage | 192 to 320 | One nonsearched layer; preserve its declared deployment operator |

For the tutorial stem, follow its first convolution with normalization and SiLU. Its expansion-one block applies a depthwise $3\times3$ convolution at stride one, normalization, SiLU and the declared channel gate, then a pointwise projection to 16 channels and normalization; omit a shortcut across that width-changing fixed stem block. Within a searched block, subsequent layers keep its output width and stride one. Expand pointwise to the input width times the chosen expansion, normalize, and apply SiLU, defined by $x\operatorname{sigmoid}(x)$. Apply the chosen depthwise spatial kernel, symmetric padding $(k-1)/2$, selected stride, normalization and SiLU. Apply squeeze-and-excitation if enabled: spatially average, reduce channels with an affine map and SiLU, expand with an affine map and sigmoid, and multiply the spatial features channelwise. Then project pointwise to the block output width and normalize, without a post-addition activation. Unlike an identity-only MobileNet shortcut, **add a projected residual on transitions**: average-pool with kernel/stride two and ceiling output size for spatial reduction, followed by a pointwise channel projection and normalization if widths differ. Exclude padded positions from pooling's divisor. An unchanged interface uses identity.

C1's four operators at the same layer reference the same transition-shortcut module, so that module's parameters and buffers are shared across them; their main operator bodies are separate. The gated operation dictionary uses squeeze ratio $0.25$, but the exact historical timm rounding/dependency behavior is not recovered. For a complete tutorial operator, choose the squeeze hidden width as $\max(1,\lfloor C_{\mathrm{in}}/4\rfloor)$, affine biases zero, and nonzero randomly initialized weights under step 3; this is a declared input-width convention. Initialize final normalization scale to one for this mobile variant, so its main branch learns immediately, rather than silently inheriting HyTra's zero-final-scale choice. Copy matching target parameters and buffers. A no-gating space removes this operation from every candidate and retrains/re-rates the space; P1 reports both gated and ungated mobile results, whereas this inspected operation dictionary is gated.

Each mobile stage globally averages its endpoint and feeds a stage-specific affine $C_b\rightarrow4096$, normalization, ReLU and affine $4096\rightarrow256$ projector, where $C_b$ is 24, 40, 80, 112 or 192. The predictor and target rules remain those above; no HyTra 2048-channel spatial adapter is needed. Use a new initialized head and reset optimizer at each stage. All four operations at each of its two or four layer positions define the stage candidate Cartesian product. P1/C1's mobile sampling implementation has additional scheduling details; the tutorial deliberately uses its already defined distinct uniform paths, not a claim of exact mobile-run reproduction. For the tutorial's final classifier, explicitly choose a fixed expansion-six, kernel-three transition from 192 to 320, then global pooling and a task head; that fixed tail is a declared completion, not certification of every published BossNet-M wrapper. [C1 mobile supernet](https://github.com/changlin31/BossNAS/blob/bb8b26a09e3ae7889dd118950b022be6b3ce99a0/searching/bossnas/models/supernets/mbconv_supernet.py), [mobile operator](https://github.com/changlin31/BossNAS/blob/bb8b26a09e3ae7889dd118950b022be6b3ce99a0/searching/bossnas/models/operations/mbconv_ops.py), [stage projectors](https://github.com/changlin31/BossNAS/blob/bb8b26a09e3ae7889dd118950b022be6b3ce99a0/searching/bossnas/models/siamese_supernets/siamese_supernets_mbconv.py)

The NATS-Bench size adapter has five channel decisions, each chosen from $\{8,16,24,32,40,48,56,64\}$, giving $8^5=32768$ width sequences. The following reconstructs **C1's search proxy**, whose topology must accompany the widths; a sequence alone is not an executable model. Begin with a bias-free $3\times3$ RGB convolution, stride one, padding one, output width equal to the first decision, then width-specific batch normalization. The five choice modules are normal cell, reduction, normal cell, reduction, normal cell. For the $32\times32$ CIFAR input they produce grids $32,16,16,8,8$. Require even dimensions before each reduction, or reject the changed geometry before forwarding. C1 partitions these modules as $(2,2,1)$ for CIFAR-10 and $(2,1,2)$ for CIFAR-100, rather than using one universal boundary convention. Record the chosen partition and invalidate tables if it changes.

For a normal cell, let $x_0$ be its input. Each $F_{ab}$ is a distinct ReLU, bias-free $3\times3$ convolution at stride one/padding one, and batch-normalization sequence, converting its source width to the chosen output width. Compute

$$
 x_1=F_{01}(x_0),\qquad
 x_2=F_{02}(x_0)+F_{12}(x_1),\qquad
 x_3=S_{03}(x_0)+F_{13}(x_1)+F_{23}(x_2).
$$

Return $x_3$. The input skip $S_{03}$ is identity when widths match; otherwise use ReLU, a bias-free pointwise convolution and normalization. Internal edges take the chosen output width as both input and output width. A reduction module instead applies ReLU, $3\times3$ convolution at stride two/padding one and normalization, then ReLU, $3\times3$ convolution at stride one/padding one and normalization. Add an average-pool $2\times2$ stride-two shortcut followed by a bias-free pointwise projection, without shortcut normalization or a final activation. These are the inspected proxy operations, not HyTra bottlenecks.

Each convolution owns maximum-width weights and selects the leading output and input channel axes for the chosen widths. Different cell edges and positions own different tensors. **Normalization is not a slice of one shared affine vector:** C1 allocates a separate batch-normalization module for each output width at every normalization site, including separate scales, offsets and running statistics. Initialize each module's scales to one, offsets zero, mean zero and variance one; only its selected width branch participates in a forward. Use nonzero convolution initialization from step 3 and copy matching target state. Candidate-specific scoring calibration is still needed because preceding width choices can change a branch's input distribution. The tutorial's LARS rule operates on whole parameter tensors; inactive coordinates inside an otherwise active shared convolution can still move through decay or retained velocity. Do not confuse absent task gradients on those coordinates with coordinate-wise optimizer freezing.

At each search stage and each endpoint width, allocate a separate bias-free pointwise projection to 2048 channels followed by normalization. Then use a stage-specific shared global-average/multilayer projector and online predictor from step 1. Thus a width-eight endpoint and a width-64 endpoint have different channel adapters but comparable 256-dimensional output coordinates. Include these adapters in the online optimizer, target parameter copying, **successful-step target EMA**, checkpoint and calibration scopes. This last instruction corrects a released-state omission: C1 copies target adapters initially but its EMA traversal contains backbone and neck only, excluding the separately stored channel adapters. The tutorial treats them as part of the projector and explicitly disables target gradients. No effect on historical benchmark scores is inferred from this source observation.

For a stage with one or two decisions, enumerate the Cartesian product of its eight width choices, carrying the selected prefix's final width into the first module. Use the base training/scoring/selection procedures with these explicit interfaces. This uniform multi-view tutorial is not a byte-for-byte reconstruction of C1's NATS sampler, which uses a fair-path hook and paired-view dataset. The released CIFAR-100 config uses peak rate $0.48$, 50 epochs per stage and two warm-up epochs, whereas P1 reports 30 CIFAR epochs; do not import the ImageNet rate or silently combine schedules. For new data, record view generators, normalization and split manifests, then select the optimizer context under equal budgets. [C1 NATS proxy](https://github.com/changlin31/BossNAS/blob/bb8b26a09e3ae7889dd118950b022be6b3ce99a0/searching/bossnas/models/supernets/nats_supernet.py), [operators and width-specific state](https://github.com/changlin31/BossNAS/blob/bb8b26a09e3ae7889dd118950b022be6b3ce99a0/searching/bossnas/models/operations/nats_ops.py), [adapters and EMA](https://github.com/changlin31/BossNAS/blob/bb8b26a09e3ae7889dd118950b022be6b3ce99a0/searching/bossnas/models/siamese_supernets/siamese_supernets_nats.py), [configuration](https://github.com/changlin31/BossNAS/blob/bb8b26a09e3ae7889dd118950b022be6b3ce99a0/searching/configs/nats_c100_bs256_accumulate4_gpus4.py)

Return the five widths, proxy topology/partition, conditional score tables and search checkpoint. For a new classifier using this explicit proxy, materialize the selected slices and matching width-specific normalization, discard search heads, freshly initialize, and attach ReLU, spatial average and a class-affine head; train and export under step 6. P1's reported NATS accuracies instead come from **benchmark lookup**. A lookup artifact must record the benchmark release, architecture identifier, dataset, training-budget record and requested evaluation split. Do not label the new proxy classifier's score as that benchmark result, or claim that copying supernet weights reproduces a benchmark-trained network. The full inherited benchmark training implementation and data-release provenance are outside this reconstruction; they are not required to execute the defined search proxy.

Training performs both target and online work for two views of each sampled path, including prefix work. A block with $M$ candidates requires two-view target and online evaluation of all $M$ candidates, plus calibration; small depth does not imply cheap validation. Layerwise calibration adds passes per normalization layer. Online and EMA weights, optimizer velocity, candidate-specific scoring buffers, image/view caches and center storage all count toward memory. Final retraining is an additional full-network training cost. Deployment uses only the selected classifier, but attention still needs quadratic spatial interactions unless separately changed.

## Use and adapt the method

The good fit is architecture selection with abundant unlabeled input from the intended domain, a finite implementable search space and budget for supernet training, exhaustive block rating and final retraining. It is less attractive for one small existing architecture that only needs tuning, or when validation enumerations are already more expensive than training a few independent candidates.

For image classification, objects are images, positive pairs are task-preserving augmentations and output is a class distribution after retraining. For microscopy, replace color transformations with transformations justified by the acquisition process, split by specimen and acquisition batch, and retain spatial details important to the target. For multichannel sensors, replace the stem's input channels, define physical scaling and valid augmentations, and change the final supervised head to the required target. Neither grayscale replication nor arbitrary temporal shuffling guarantees a valid positive pair. A causal forecasting system cannot use future samples in the view, bidirectional candidate or population target; that mapping is invalid until its information contract is rebuilt. Published image results do not validate these proposed transfers.

### Change the number or composition of sampled paths

Keep the shared weights when adding training samples from an unchanged population, but invalidate score caches if the population itself changes. With $P$ paths the summed gradient scale changes; for a path-count comparison introduce an explicit $1/P$ factor in both variants and retune the peak rate rather than assuming LARS removes every scale effect. The target variance, path exposure and normalization call count still change. Compare equal successful updates and separately equal total path evaluations; both are useful, different budgets. Reset or explicitly map optimizer velocity when changing loss scale mid-run.

If attention paths are rarer, stratified sampling is an implementable **changed training objective**. Declare the path probabilities and independently retain a fixed ranking population; do not call a correction of the target mean alone objective preservation. For a precise alternative, let the desired path measure be $q(c)=1/M$ over $M$ candidates, draw target and online paths independently with replacement from positive probabilities $\pi(c)$, and use the importance weight $w(c)=q(c)/\pi(c)$. For training's inner mean, the contribution is the **individually unit-normalized target vector**, so estimate $m=P_t^{-1}\sum_r w(c_r)\nu(z_{ic_ra}^{\xi})$, then set $c_{ia}=\nu(m)$. Independently estimate the outer equal-path mean loss as $P_o^{-1}\sum_r w(d_r)\ell(d_r,c_i)$, where $\ell$ is the two-direction distance averaged over images. This defines a path-mean objective; use the same scale in the baseline and retune the rate. Do not mix this estimator with the base without-replacement sampler or path-summed scale.

The unnormalized inner mean is unbiased for the desired mean; its normalized direction generally is not, because normalization is nonlinear. Conditional on an exact fixed center, the outer weighted mean is unbiased, but the finite sampled-center coupled objective is still a different estimator. Computing the center exhaustively under $q$ removes that particular approximation, at higher cost. For raw-vector ranking, use raw projections instead of unit vectors in the population mean and otherwise preserve its declared measure. A simple counterexample separates the two corrections: losses 1 and 3 sampled with probabilities $0.75$ and $0.25$ average to $1.5$, not the equal-path mean 2, even if the center is exact. Record probability floors, effective sample weights and finite/norm checks; reject a sampling specification that assigns nonpositive probability to any declared population member. Compare original sampling, intentionally changed sampling and both-sided weighting at matched compute; do not infer task benefit from proxy loss alone.

### Add a new operator or alter block depth

Allocate the new operator's required shape-specific projections, normalization and projector adapter. Copy existing compatible tensors; initialize genuinely new tensors as in step 3 and copy them to the target. Give new tensors fresh optimizer velocity. Do not duplicate an old operator and then train both on identical examples with identical parameters and loss: symmetry can keep them identical. Independent initialization or different operator structure permits different functions. A zero final residual scale preserves the appropriate shortcut initially but delays upstream learning; monitor its scale gradient before increasing upstream learning rate.

Warm up new modules on the declared path distribution before comparing rankings; log their exposure and gradient norms. Keeping old paths trainable allows adaptation but also changes the population; freezing them requires evaluation-mode buffers and changes both training and EMA scope. A controlled frozen-prefix alternative copies one trained prefix, fixes its parameters and buffers, uses it for both branches and excludes it from EMA/optimizer updates. This is a new variant; DNA's teacher-prefix construction and C1's trainable-prefix construction are not interchangeable. For deeper blocks, enumerate the new candidates, check the exponential growth, rebuild projectors only when interfaces change, and retrain affected blocks and successors. Reset their score tables. First vary block size with the original schedule, then retune exposure, warm-up and duration under equal total compute.

### Change resolution or move a downsampling step

Use explicit stride flags in every branch and shortcut, then recompute feature geometry and projector adapters. At base image size 224, a stride-16 attention layer has $N=196$ tokens; keeping stride 16 where stride 32 was used changes $N=49$ to $196$ and attention-score storage by a factor of 16. Train-time memory includes gradients and target copies as well. Global pooling makes the final classifier width independent of image size, but finite kernels, rounding and positional convolutions still change the function.

To reuse a trained classifier at a new resolution, copy only shape-compatible convolution, attention and head weights; preserve the new explicit geometry and recalibrate normalization on training-domain images. If replacing a projector's depthwise reduction kernel, center-copy overlapping kernel coefficients into a newly initialized tensor, then copy the result to its target and reset that adapter's optimizer state. This is an initialization proposal, not function preservation. Search again when the deployment geometry changes candidate cost or ranking. Compare immediate output change on matched images, unchanged-recipe performance and budget-matched retuning separately. Adjust batch/accumulation for memory, but retain a valid normalization group; then reconsider peak rate, warm-up and total image exposure. Do not infer “lower learning rate” merely from increased resolution.

### Reuse a pretrained backbone or change the feature interface

BossNAS's published final stage trains from scratch. To propose weight reuse, materialize exactly the selected operators with matching attention orientation and shortcut semantics, copy only compatible search tensors, discard search heads and allocate the task head independently. Recalibrate the exported backbone and reset its optimizer. The final-training shortcut changes in C1 prevent a general function-preservation claim. If the old classifier is retained, compare its logits before and after conversion; if the task head changes, initial class outputs are intentionally different.

Changing projector width alters what agreement can express and the normalization geometry. Reinitialize its final affine layer and the predictor's matching input/output layers, copy the new target projector, and discard all old center caches. Compatible earlier layers may be reused with retained optimizer state; new layers start fresh. Start with separate new/old parameter groups and choose their rates from activation, gradient and update-scale diagnostics, not an unsupported fixed multiplier. The new predictor and projection normally receive gradients immediately; a detached target remains EMA-only. Compare retaining the old width, changing width under the original recipe, and targeted retuning with matched effort. Low ensemble loss without feature variation is a failure signal, not evidence of better architecture quality.

## Specific limits and candidate improvements

**Population agreement can reward the wrong function.** If every path maps every image to the same nonzero vector, the normalized regression objective can be zero while class information is absent. If two target paths emit opposite unit vectors, their center is zero and cannot be normalized. If raw targets are $[100,0]$ and $[0,1]$, the raw ranking center points almost entirely toward the first; averaging their unit vectors instead points diagonally. These are analytical counterexamples, not observed training failures. Monitor per-dimension variation, pre-normalization norms and center norm separately from proxy loss.

A concrete modification is to use unit-vector population means for both training and ranking. Recompute every center and score; preserve trained weights only for an initial comparison, then retrain if this criterion is adopted.

A second modification borrows the variance-floor mechanism from [VICReg v3, Section 4.1](https://arxiv.org/html/2105.04906v3), but places it on BossNAS's **raw online predictor outputs**, separately for each sampled path and view. Let $u_{ipa,j}$ denote dimension $j$ for distinct image $i$, path $p$ and view $a$. Gather differentiable sums across workers within the actual microbatch, without duplicating images; require $B\geq2$. For each path/view/dimension compute its across-image mean $\mu_{pa,j}$ and sample variance $v_{pa,j}=\sum_i(u_{ipa,j}-\mu_{pa,j})^2/(B-1)$. Define

$$
R=\frac1{2PD}\sum_{p,a,j}\max\!\left(0,\gamma-\sqrt{v_{pa,j}+\epsilon_v}\right),\qquad L_{\mathrm{new}}=L+\alpha R.
$$

Use $\gamma=1$ and $\epsilon_v=10^{-4}$ as explicit borrowed starting values in raw-feature units, not a BossNAS optimum; $\alpha\geq0$ is a declared selection parameter. At the hinge boundary use derivative zero. Do not pool path or view identities into the image axis, and do not compute this penalty after vector normalization. Average microbatch penalties by image count; accumulation is not the same objective as computing variance over the combined batch. Gradients flow through both mean and variance to online parameters; no gradient enters the target. Away from exact equality, the derivative below the floor is proportional to $-(u_i-\mu)/((B-1)\sqrt{v+\epsilon_v})$ and can oppose variance contraction. At exact equality it is zero despite the positive penalty. This is therefore not a guaranteed escape from collapse.

Before committing, check finite variance/gradients and record unregularized norms and image variation. If all images have exactly identical predictor vectors, reject the update as collapsed and return the last noncollapsed checkpoint; if none exists, restart the affected online backbone/head from a new recorded nonconstant initialization, copy its target and reset its optimizer. Increasing $\alpha$ alone cannot supply the missing gradient. Compare placements and coefficients with the original and equal-tuning baselines, including task ranking; a variance floor does not guarantee task information. Pi-NAS offers a related contrastive alternative, but adding negatives changes the objective and introduces false-negative risks.

**Global pooling erases spatial correspondence.** A representation can preserve global content while discarding localization useful for detection. A concrete spatial extension uses one shared crop and resize for every path and both view families of an image, then independent **photometric-only** transforms. Disable flips and rotations in this bounded extension. Work in the resized crop's pixel coordinates, with the first pixel center at zero. Propagate each candidate's grid origin $o$ and spacing $j$ through a convolution or pooling layer as $o'=o+((k-1)/2-p)j$ and $j'=tj$, where $k,p,t$ are kernel, left padding and stride. Pointwise operations, normalization and attention preserve that grid. The search-head spatial reduction is not used for this extension.

Before forwarding images, compute the intersection of coordinates covered by all declared candidates at this stage. Choose at most a declared number $J$ of distinct coordinates from a fixed integer pixel grid in that intersection, uniformly without replacement, and reuse them across all paths/views. For each axis map a coordinate $x$ to $(x-o)/j$; require it between zero and the last feature index inclusively. Bilinearly sample the four surrounding feature values; at an exact last index clamp only the neighbor index so its zero-weight outside neighbor is not read. If the common set is empty, reject the geometry configuration before training rather than dropping different positions for different candidates. Store sampled coordinates with the view state for replay; ranking uses fixed saved coordinates.

Add a pointwise affine projection from each endpoint width to a shared width $D$ before sampling, plus a shared online affine predictor $D\rightarrow D$ after sampling. These new heads have no normalization buffers. Initialize their weights nonzero under step 3, biases zero, and copy the endpoint projections to EMA targets; the predictor remains online-only. Both layers receive gradients immediately except at an accidental degenerate output, which triggers the base norm checks. At each common coordinate form the same unit-target population mean and opposite-view prediction loss as step 4. Average coordinates per image, then images, while retaining the same path/direction summation. Add this spatial loss with an explicit coefficient to the global objective; include its projections in the successful-step EMA and all new online weights in the optimizer. The cost grows with $J$, endpoint width and sampled paths. Tune coefficient, coordinate count and duration under matched compute, and reject a gain caused solely by extra budget or loss of required invariance. This is a matched-coordinate proposal, not a claimed implementation of BossNAS++.

**Greedy block selection discards interactions.** A determinate beam variant can compare all extensions at the current depth against **one jointly learned population center**, instead of trying to normalize unrelated conditional score tables. Let $K_b$ be the maximum retained prefixes. Start with the empty prefix. At each stage, enumerate every legal current-block extension of each retained prefix; the union population has identifiers `(prefix ID, extension ID)`. Fork each retained prefix's online/target weights into its own bank; extensions of that prefix share the bank as in the base method, while different retained prefixes have separate copies. Copy compatible prefix parameters and buffers, initialize each new block and its target as above, allocate one common fresh projector/predictor system for the union, and reset optimizer and stage schedules. The common projector includes width-specific endpoint adapters.

Train this entire union with the same image/view manifest and a predeclared total stage budget, sampling uniformly from union members and forming a common cross-prefix target mean. All selected online prefixes remain trainable; target updates include every matching bank and the common projector. This changes the training objective when more than one prefix is retained. Score the union in one frozen snapshot using step 5, with each candidate's own calibrated target prefix and a **single center over the full union**. Cross-prefix alignment is now trained explicitly; scores share the data, output coordinates, head and population. Sort by this current-stage score alone: discard earlier-stage scores rather than adding incomparable quantities. Reject infeasible future completions, keep the best $K_b$ members, and break ties by the complete path encoding. If no member remains, return no feasible architecture and its score record.

Copy each retained complete prefix into the next stage, discarding the prior stage's heads and score caches. At the final stage all members are complete networks; select the lowest current-stage score and retrain it from scratch under step 6. Save beam membership, union measure, exposures, budgets and all copied states so resumption is determinate. With beam width one and identical stage settings this reduces to the tutorial's greedy route. Larger beams require more prefix storage, calibration and path work; compare at equal total compute and also report the additional cost of equal exposure. A common proxy makes the rule defined, not necessarily task-optimal. If this proxy remains unreliable, DONNA's supervised full-network predictor is a different method with labelled training cost, not an unspecified calibration step hidden inside this beam.

**Shared training can favor frequently visited operators.** Record per-tensor exposure and conditional path probabilities. Restrict comparisons to equally trained candidates or adopt a balanced sampling measure explicitly, rather than describing all weights as equally optimized. Separate candidate statistics eliminate one source of interference, but shared trainable parameters still receive conflicting updates. Independent short training of a fixed candidate subset can distinguish sharing effects from population-score effects, if resources later permit; it is a proposed diagnostic, not required evidence for this document.

## Remaining gaps and sources

Historical ImageNet manifests, exact task-generation seeds, some transform/library defaults, exact NATS benchmark training provenance, checkpoint-level operator provenance and hardware measurements were not recovered. The corrected attention and isolated calibration tutorial has not been executed. The official README's T1 checkpoint figures also differ from P1's table; do not silently replace the paper's results with a later checkpoint claim. Unknown benefit of the concrete adaptations above is an evidence limit, not a missing implementation step.

Primary sources inspected include P1's full supplied PDF and supplement; C1's README, HyTra configuration, supernet, operators, projector, Siamese model, path tables, optimizer/path/validation hooks, runner, training processor, data cache and retraining construction; C2's predictor, nonlinear neck and EMA hook; DNA's method and evaluation; DONNA's block-quality/predictor construction; Pi-NAS's ranking/ablation evidence; and the BossNAS Family abstract. Access date: 2026-11-10.

## Review status

This report does not claim implementation success, reproduced accuracy, measured speed or demonstrated skill benefit.
