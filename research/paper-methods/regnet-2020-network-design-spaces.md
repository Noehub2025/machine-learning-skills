# RegNet: designing a population of networks and constructing its members

## Conclusion and scope

RegNet turns a large collection of independently chosen stage widths and depths into a small, interpretable network generator. The generator quantizes a linearly increasing sequence of block widths, groups consecutive equal widths into stages, and makes bottleneck widths compatible with grouped convolutions. The research procedure is equally important: compare distributions of errors from sampled, independently trained networks, refine the space, and only then select particular networks. RegNetX uses residual grouped bottlenecks; RegNetY adds squeeze-and-excitation. Neither residual connections, grouped convolutions nor channel gating originated here.

Use this report to implement the generator, an image classifier, or a controlled design-space study. Choosing a released configuration needs no new architecture search. A new dataset, training budget or accelerator can change which members are good. The report does not prescribe the paper's favored depth, group width or image resolution as universal defaults.

The supplied source is the 12-page arXiv revision 1, dated 30 March 2020, including Appendices A–D. The filename year is the CVPR 2020 publication year. All pages were read; Figures 1–23 and Tables 1–7 were visually inspected. Official code is pinned to 30 April 2020, after this PDF, and resolves several implementation details. This is a document reconstruction, not a reproduced training result.

Evidence labels below distinguish **paper**, **release**, **derivation**, and **proposed procedure**.

## Method coverage

| Component | What must be reconstructed | Coverage and boundary |
|---|---|---|
| Design-space analysis | Sampling measure, resource filtering, training, error distributions, refinement and selection | Complete proposed workflow; historical unspecified sampling details are not invented |
| AnyNet to RegNet | Shared ratios, monotonic trends, linear widths, quantization and stage formation | Complete construction; fitting the historical grid is a bounded diagnostic |
| RegNetX and RegNetY | Stem, projections, groups, normalization, gate and head | Complete forward, initialization, loss and updates |
| Evaluation | Population summaries, fixed-budget selection, independent reruns and hardware cost | Includes failed runs and selection cost; no new measurements |
| Structural changes | Group connectivity, added depth, input resolution and channels | Explicit weight, first-gradient and training contracts |
| Further innovation | More flexible width profiles and hardware-aware selection | Implementable proposals with comparisons; benefits unverified |

The R, V and VR blocks in Appendix D test whether a width rule can transfer to other blocks. They are supporting evidence, not additional fully reconstructed training systems. The inspected release's V and VR classes contain two spatial convolutions, whereas Figure 23 depicts one; do not use those classes to claim exact reproduction of that appendix.

## Construction and development

The closest methodological predecessor is *On Network Design Spaces for Visual Recognition* (2019). Its author repository describes sampling parameterized model spaces and comparing distributions rather than isolated best models. RegNet develops this into an iterative process for producing a simpler space and an explicit width rule. [Author repository](https://github.com/facebookresearch/nds)

Residual learning supplies the additive path; ResNeXt supplies the grouped residual transformation family; squeeze-and-excitation supplies input-dependent channel gates. RegNet's contribution is principally the organization of the family and evidence for its useful constraints, not those individual operators. [ResNeXt](https://arxiv.org/abs/1611.05431), [Squeeze-and-Excitation Networks](https://arxiv.org/abs/1709.01507)

EfficientNet scales a searched baseline jointly in depth, width and resolution. RegNet instead studies distributions of independently parameterized networks before selecting members at different budgets. These are different search and scaling commitments; neither description establishes a universally better network. [EfficientNet](https://proceedings.mlr.press/v97/tan19a.html)

The paper's initial AnyNet space has four stages, each with depth, width, bottleneck ratio and group width. It then shares the bottleneck ratio across stages, shares group width, and investigates increasing widths and depths. These restrictions change both representable architectures and the probability assigned to each architecture. Later RegNet members need not obey every intermediate AnyNet restriction: quantization can produce a shorter last stage.

The exploratory study samples 500 networks per space in the 360–400 million multiply-add band and trains them for 10 epochs. Later analyses use 100 networks and 25 epochs. Final models are selected from 25 candidates per resource setting and evaluated with five 100-epoch reruns. The supplied text does not completely specify every final screening transition; the explicit workflow below declares its own screening and refitting durations. It does not equate a selected candidate with a population-level result. [Paper §§3–5, Appendix C](https://arxiv.org/abs/2003.13678v1)

The early §3 study uses batch 128 and learning rate 0.05; starting in §4 the reference rate becomes 0.1 at batch 128. Keep this change separate from the final large-batch recipe below when interpreting the population results.

## Diagrams and source reconciliation

| Visual source | Reading and implementation consequence |
|---|---|
| Figures 1–2 | Higher cumulative probability at a fixed error threshold is better. A best point cannot describe the whole space. Compute mean error directly; an area under the plotted cumulative distribution is not literally mean error. |
| Figures 3–4 | A stride-two stem precedes four stages. The first block of each stage downsamples. Spatial stride belongs to the grouped convolution and skip projection. The release places no rectified linear unit (ReLU) between the final main-path normalization and addition. |
| Figures 5–9 | Shared ratios simplify the space; quantized linear widths approximate favorable width profiles. Logarithmic plotting does not turn the underlying linear rule into exponential growth in block index. |
| Figures 10–14 | Generalization and width/depth preferences are conditional on the tested data, operator family, training duration and resource range. Inverted bottlenecks and depthwise convolution did poorly under these settings, not under every possible recipe. |
| Table 1 | Summary of design-space parameterization and restrictions, not an averaged final-model result. |
| Figures 15–18, Tables 2–4 | Exact generator values come from configurations, not rounded figure labels. RegNet results summarize reruns; Table 2 also contains originally reported mobile-model results, and Table 4 separately lists original EfficientNet errors. Timing uses a batch of 64 on a V100, not single-image latency. |
| Figure 19, Tables 5–6 | Extra training and ImageNetV2 provide useful checks, including the EfficientNet comparison in Table 6, but some ordering changes remain. Do not claim every RegNet beats every reference after distribution shift. |
| Figures 20–22, Table 7 | Activation, regularization, learning rate and training duration interact. An observed product trend is not independent identification of each hyperparameter's effect. |
| Figure 23 | Alternative block diagrams differ from the pinned release's two-convolution basic classes. This bounded discrepancy does not change the X/Y reconstruction. |

The release uses a bottleneck multiplier equal to the reciprocal of the paper's bottleneck ratio. It also quantizes widths to multiples of eight before group compatibility. Its group setting means **channels per group**, not the number of groups. Finally, RegNetY's squeeze width depends on the block's input width, which can differ from its output width at a stage boundary. These choices affect actual tensors and parameter counts. [Pinned generator](https://github.com/facebookresearch/pycls/blob/cd1cfb185ab5ebef328e2c3a38f68112bbd43712/pycls/models/regnet.py), [pinned blocks](https://github.com/facebookresearch/pycls/blob/cd1cfb185ab5ebef328e2c3a38f68112bbd43712/pycls/models/anynet.py)

## Evidence and competing explanations

The error distribution improves as the authors narrow the space, and random search reaches better candidates with fewer sampled models. This supports the usefulness of the resulting distribution under the tested recipe. It does not isolate “linear widths” from all changes in sampling, compatible groups, capacity allocation, training speed and regularization.

For example, Table 3 reports RegNetX at approximately four billion multiply-adds with 21.4% error, compared with 23.2% for ResNet-50. Yet the listed inference times are 69 and 53 milliseconds respectively. Better accuracy at similar arithmetic cost does not imply faster inference. Table 4's high-budget advantage over EfficientNet uses the authors' shared 100-epoch recipe; the table also lists substantially stronger original EfficientNet accuracies obtained with its different recipe. At the low-budget end, EfficientNet-B0 outperforms RegNetY-400MF in that comparison.

The activation count in Figure 12 is a sum of convolution outputs, an empirical correlate of runtime. It is neither peak live memory nor a hardware-independent latency law. Parameter, optimizer-state, workspace, backward-storage and operator scheduling costs still matter.

Later work by Bello and colleagues provides a concrete countercheck. In their ResNet study, width scaling is preferable at 10 epochs, depth scaling is better at 350 epochs, and 100-epoch results depend on resolution. They tune regularization and measure TPU training time. This does not prove an alternative RegNet configuration is best; it undermines transferring a short-budget width preference unchanged to a longer regime. Their additive training study also shows that regularization combinations can require changing weight decay. The engineering consequence is to compare a small set of depth and width alternatives at the intended training duration, with equal retuning opportunity, before adopting a scaling rule. [Bello et al., §§5–6](https://papers.nips.cc/paper/2021/file/bef4d169d8bddd17d68303877a3ea945-Paper.pdf)

## Implement the method

### 1. Define the population before training it

A design space includes a probability distribution, not only legal bounds. Record the sampler, random seeds, acceptance rules, canonical architecture, resource convention, training recipe, validation split and failure policy for every draw.

The paper says that AnyNet parameters are sampled log-uniformly but does not specify all discretization details in the inspected material. A reproducible **proposed sampler** is: independently sample stage depths from integers 1–16 with mass proportional to the reciprocal depth; widths from $\{8,16,\ldots,1024\}$ with mass proportional to reciprocal width; bottleneck ratios from $\{1,2,4\}$; and group widths from $\{1,2,4,8,16,32\}$, uniformly over their logarithmic indices. Sharing a parameter means drawing it once. For monotonic variants, reject nonmonotonic effective stage sequences instead of sorting them. Sorting changes the induced measure, especially with repeated values.

RegNet sampling is a separate declared distribution. One concrete constrained study can draw depth uniformly from integers 12–28, initial width from $\{8,16,\ldots,248\}$ with reciprocal-width mass, slope uniformly on the positive interval below 256, quantization multiplier uniformly from 2 to 3, and group width uniformly over a declared finite power-of-two list. Fix bottleneck ratio to one; retain exactly four pre-compatibility stages and architectures in the target resource band. This is an implementable study design, not a recovered private historical sampler.

Retain repeated architecture draws and record their multiplicity if estimating the original induced distribution; give independent training seeds to repeats. Alternatively deduplicate, but then declare that changed sampling target. Put a finite bound on proposal attempts; report a shortfall rather than silently widening constraints.

~~~text
study(space, requested_runs, proposal_limit, recipe, resource_band):
    records = []; accepted = []
    for j in range(proposal_limit):
        if len(accepted)==requested_runs: break
        R = draw_proposal(space,constraints_with_resource_band,proposal_rng)
        R.draw_index = j; records.append(R)
        if R.status==rejected: continue
        R.training_seed = independent_training_seed(j)
        outcome = train_new_model(R.stages,recipe,R.training_seed)
        R.error = outcome.final_validation_error if outcome.succeeded and finite(outcome.final_validation_error) else +infinity
        accepted.append(R)                     # even a failed training attempt counts

    report accepted count and rejection counts
    if no architecture was accepted:
        return no_accepted_models, proposal records, and unavailable statistics
    stats = summarize(accepted,declared_thresholds); report failure fraction and error distribution
    if no attempt completed with a finite validation result:
        return no_valid_model, records, failure fraction and error distribution
    report mean finite error separately from failure fraction
    choose the next restriction from recorded evidence; freeze it before the next study
    return records and the declared refined distribution
~~~

~~~text
draw_proposal(space, constraints, rng):
    if space == RegNet:
        depth = uniform_integer(12,28); w0 = weighted_choice([8,16,...,248], weight=1/width)
        wa = uniform_open(0,256); wm = uniform(2,3); g = uniform_choice(configured_group_widths)
        raw = (depth,w0,wa,wm,b=1,g)
        stages = generate_stages(depth,w0,wa,wm,b=1,g=g)
        if len(stages)!=4: return {raw,stages,status=rejected,reason=stage_count,cost=None}
    else:
        for j in range(4):
            depth[j] = weighted_choice([1,...,16],weight=1/depth)
            w[j] = weighted_choice([8,16,...,1024],weight=1/width)
            b[j] = b[0] if j>0 and tied_ratio else uniform_choice([1,2,4])
            g[j] = g[0] if j>0 and tied_group else uniform_choice([1,2,4,8,16,32])
            stages[j] = (compatible_stage(w[j],b[j],g[j]),depth[j])
        raw = copy(depth,w,b,g)                # before effective width/group adjustments
        if increasing_width and any later outer width < preceding width:
            return {raw,stages,status=rejected,reason=width_order,cost=None}
        if increasing_depth and any later depth < preceding depth:
            return {raw,stages,status=rejected,reason=depth_order,cost=None}
    cost = declared_resource_cost(configured_stem,stages,classifier,input_shape)
    if cost < constraints.lower or cost > constraints.upper:
        return {raw,stages,cost,status=rejected,reason=resource_band}
    return {raw,stages,cost,status=accepted,reason=None}

summarize(accepted, thresholds):
    n = len(accepted); if n==0: return unavailable
    failures = number of nonfinite errors; finite_errors = observed finite errors
    for x in finite thresholds:
        F_strict[x] = count(e<x)/n; F_inclusive[x] = count(e<=x)/n
    winners = []; no_winner = 0
    repeat 10000 times:
        sample = uniform_draw_with_replacement(accepted,count=max(1,floor(n/4)))
        valid = records in sample with finite error
        if empty(valid): no_winner+=1; continue
        winners.append(min(valid, key=(error,draw_index)).raw)
    return failures/n, both F tables, mean(finite_errors) if nonempty, no_winner/10000,
           empirical coordinate quantiles [0.025,0.5,0.975] of winners if nonempty
~~~

The paper uses the strict threshold in its figure. For errors 0.2 and $+\infty$, the strict fraction at 0.2 is zero and the inclusive empirical distribution is one half. A quarter-sample here contains one draw. Selecting only the failed draw contributes no winning parameters. Record that probability separately from the conditional winner quantiles. This sampler specifies an alternative to the unrecovered historical discretization. [Paper §3, Eq. 1](https://arxiv.org/abs/2003.13678v1)

A failed accepted training attempt has error mass at positive infinity for finite-threshold distribution comparisons. Never quietly remove unstable architectures and report only successful ones. Infrastructure interruptions can be resumed from complete checkpoints; that differs from replacing a failed architecture. With zero accepted models, the failure fraction, error distribution, means, bootstrap summaries, winner and evidence-based refinement are unavailable. With accepted but entirely failed runs, the failure fraction is one and the finite-threshold distribution is zero; finite mean, winner and refinement remain unavailable. Thus an exhausted proposal limit cannot become a fabricated result, and an all-failed population cannot identify a preferred width.

For errors $e_i$ and $n$ accepted attempts, the empirical distribution is

$$
\widehat F(e)=\frac{1}{n}\sum_{i=1}^{n}\mathbf 1[e_i<e].
$$

The paper's bootstrap diagnostic resamples one quarter of the observed pairs with replacement, chooses the lowest-error pair in each resample, repeats 10,000 times, and summarizes its parameter values by median and 95% quantiles. Declare rounding of the quarter count, for example $\max(1,\lfloor n/4\rfloor)$, and break equal finite errors by recorded draw order. Under the proposed failure policy, a resample with no completed finite-error attempt has no valid winner. Report that fraction; compute parameter quantiles only conditional on having a valid winner, and leave them unavailable when none exists. This describes best-of-a-quarter-sample variability; it is not a confidence interval for the globally optimal hyperparameter. Inspect correlations and controls before assigning a causal interpretation.

### 2. Generate widths and stage boundaries

Let $d$ be the number of blocks, $w_0$ the generator's initial width, $w_a$ its slope, and $w_m$ the geometric quantization multiplier. The stem width, $w_{\mathrm{stem}}=32$, is a separate quantity. With block index $j$,

$$
u_j=w_0+w_a j,\qquad
k_j=\operatorname{round}\!\left(\frac{\log(u_j/w_0)}{\log w_m}\right),
\qquad
\widetilde w_j=8\operatorname{round}\!\left(\frac{w_0w_m^{k_j}}{8}\right).
$$

Require integer positive depth, positive finite $w_0$ divisible by eight, finite nonnegative $w_a$, and finite $w_m>1$. The release permits a zero slope; this yields a constant-width sequence. Use ties-to-even rounding, as in the inspected NumPy/Python implementation. Compute intermediate values in sufficient precision and reject overflow before allocating tensors. The paper's looser positive-multiplier wording alone does not make the logarithm valid.

Run-length encode consecutive equal $\widetilde w_j$ into stage widths and depths. Count actual distinct runs, not the largest exponent plus one: quantization levels can be skipped. Establish stage boundaries **before** group compatibility and retain them afterward, even if compatibility makes adjacent widths equal. Each retained stage still has its own downsampling block.

For stage output width $w$, paper ratio $b$ and group width $g$, the release first forms an internal width by truncating $w/b$, caps group width at this internal width, rounds the internal width to a multiple of the capped group width, and derives the adjusted outer width. Its constructor then rounds the resulting outer width divided by $b$ again. Arbitrary real ratios can disagree across these operations. Use the following checked contract rather than accepting invalid group counts:

~~~text
compatible_stage(w, b, g):
    require finite positive b, integer positive w and g
    h0 = floor(w / b)
    require h0 > 0
    g1 = min(g, h0)
    h1 = round_ties_even(h0 / g1) * g1
    w1 = floor(h1 * b)
    h_final = round_ties_even(w1 / b)
    require w1 > 0, h_final == h1, h_final % g1 == 0
    return outer_width=w1, inner_width=h_final, group_width=g1
~~~

~~~text
generate_stages(depth,w0,wa,wm,b,g):
    require positive_integer(depth) and positive_integer(w0) and w0 mod 8 == 0
    require finite(w0,wa,wm) and wa>=0 and wm>1
    runs = []
    for j in range(depth):
        linear = w0 + j*wa; require positive_finite(linear)
        exponent = round_ties_even(log(linear/w0)/log(wm))
        level = w0*wm**exponent; require positive_finite(level)
        width = 8*round_ties_even(level/8)
        if runs is empty or width != runs[-1].width: runs.append((width,depth=1))
        else: runs[-1].depth += 1
    stages = []
    for width,count in runs:
        outer,inner,group = compatible_stage(width,b,g)
        stages.append((outer,inner,group,depth=count,first_block_stride=2))
    return stages                              # preserve run boundaries after adjustment
~~~

With depth 3, $w_0=24$, $w_a=0$, $w_m=2$, $b=1$ and $g=16$, the exponents are all zero. The three raw widths form a single stage of depth three. Group compatibility rounds 24/16 to the even integer 2 and sets both effective widths to 32. A profile requiring four distinct stages rejects this draw before training. [C1 at cd1cfb1, `generate_regnet`, `adjust_ws_gs_comp` and `RegNet.__init__`](https://github.com/facebookresearch/pycls/blob/cd1cfb185ab5ebef328e2c3a38f68112bbd43712/pycls/models/regnet.py)

This reproduces the release's arithmetic for compatible settings and rejects unsupported fractional cases. The number of convolution groups is $G=h_{\mathrm{final}}/g_1$. Group width one gives depthwise spatial convolution; group width equal to the internal width gives dense spatial convolution.

Two exact release configurations are useful construction checks:

| Model | Generator and group settings | Effective stage widths | Stage depths |
|---|---|---|---|
| RegNetX-400MF | $d=22,\ w_0=24,\ w_a=24.48,\ w_m=2.54,\ g=16,\ b=1$ | $[32,64,160,384]$ | $[1,2,7,12]$ |
| RegNetY-400MF | $d=16,\ w_0=48,\ w_a=27.89,\ w_m=2.09,\ g=8,\ b=1$ | $[48,104,208,440]$ | $[1,3,6,6]$ |

The first X width becomes 32 because compatibility rounds 24 channels to a multiple of 16. The generator's initial width therefore need not be the first effective stage width. These are derived construction checks, not executed models. [X configuration](https://github.com/facebookresearch/pycls/blob/cd1cfb185ab5ebef328e2c3a38f68112bbd43712/configs/dds_baselines/regnetx/RegNetX-400MF_dds_8gpu.yaml), [Y configuration](https://github.com/facebookresearch/pycls/blob/cd1cfb185ab5ebef328e2c3a38f68112bbd43712/configs/dds_baselines/regnety/RegNetY-400MF_dds_8gpu.yaml)

The historical width-fit diagnostic searches a grid over generator parameters, but the inspected paper does not fully define that grid or the precise nonnegative “mean log-ratio” reduction. If fitting observed widths is needed, explicitly choose a finite grid and mean absolute log-ratio,
$d^{-1}\sum_j|\log(\widetilde w_j/w_j^{\mathrm{observed}})|$,
with deterministic ties. That is a proposed approximation diagnostic, not an assertion about the authors' exact fit. Direct construction does not depend on recovering the historical grid.

### 3. Build a complete classifier

Use channel-first tensors $x\in\mathbb R^{B\times C\times H\times W}$. All ordinary convolutions have no bias. The stem uses a three-by-three convolution with stride two, padding one and 32 outputs, followed by batch normalization and ReLU. Each stage's first block has stride two; subsequent blocks have stride one.

The pseudocode uses BN for batch normalization. For input width $c$, output width $w$, internal width $h$ and stride $s$:

~~~text
block(x, c, w, h, g, s, use_gate):
    skip = x
    if c differs from w or s differs from one:
        skip = BN(Conv1x1(x, output=w, stride=s))
    a = ReLU(BN(Conv1x1(x, output=h, stride=one)))
    a = ReLU(BN(GroupConv3x3(a, output=h, groups=h/g,
                           stride=s, padding=one)))
    if use_gate:
        pooled = spatial_mean(a)
        squeeze_width = round_ties_even(c / 4)
        require squeeze_width > 0
        gate = sigmoid(BiasedLinear(ReLU(BiasedLinear(pooled,
                       output=squeeze_width)), output=h))
        a = a * broadcast_over_space(gate)
    a = BN(Conv1x1(a, output=w, stride=one))
    return ReLU(skip + a)

classifier(x):
    a = stem(x)
    for stage in recorded stage order:
        for block_id in that stage:
            a = block(a, current_width, stage_width, inner_width,
                      group_width, first_block_stride_or_one, use_gate)
    representation = spatial_mean(a)
    logits = biased_linear(representation, number_of_classes)
    return logits, representation
~~~

The gate's two biased linear maps are equivalent to one-by-one convolutions after pooling. RegNetY-400MF's first block receives 32 channels and therefore uses a squeeze width of eight, even though its output width is 48. Gradients flow through both the gate computation and the multiplied feature tensor; no branch is detached.

For a 224-pixel input, the stem and four stage entrances reduce spatial sizes to 112, 56, 28, 14 and 7. Odd sizes use the explicit convolution padding formula, not silent cropping. The global mean produces one vector per image and the head returns unnormalized class logits.

Initialize convolution weights independently with zero-mean normal standard deviation
$\sqrt{2/(k_hk_w c_{\mathrm{out}})}$, following the release's fan-out formula, including grouped kernels. Initialize normalization scale to one and offset to zero; running mean to zero and running variance to one. The release's optional zero-final-scale switch is **off** in these configurations. Initialize classifier weights with standard deviation 0.01 and classifier bias to zero.

Initialize the gate reduction matrix with standard deviation $\sqrt{2/c_{\mathrm{squeeze}}}$ and its expansion matrix with $\sqrt{2/h}$, where $c_{\mathrm{squeeze}}$ is the squeeze width. Apply these rules even when implementing the maps as linear layers: their role, not the software class, determines initialization. The first Y-400MF reduction therefore has standard deviation 0.5, not 0.01. Both matrices participate in the first task gradient through the sigmoid and feature multiplication, subject to the sampled ReLU activations and saturation.

The initializer does not reset the gate convolutions' constructor-created biases. Their exact historical draws therefore depend on the framework constructor. For a portable tutorial, explicitly initialize both gate biases to zero and label this difference. Do not claim bitwise equivalence with the historical run. This small gap does not prevent implementing the architecture.

### 4. Preprocess, train, select and return

The pinned image loader uses BGR channel order. It trains with random resized crops, horizontal flips, principal-component color jitter and per-channel normalization. The reference mean is $[0.406,0.456,0.485]$ and standard deviation is $[0.225,0.224,0.229]$ in BGR order, after conversion to floating point and division by 255 exactly once.

For close release matching: draw crop area uniformly from 8% to 100% of the image and aspect ratio uniformly from $[3/4,4/3]$; round dimensions, randomly exchange them, and try up to ten times. The release's integer origin excludes the last possible position when the crop is smaller than the image. Its fallback scales the short side to the crop size and uses a centered crop with upward-rounded offsets. Resize bilinearly and flip with probability one half. Using a library's log-uniform aspect ratio or inclusive endpoint is a different augmentation distribution.

Color jitter draws three independent standard-normal values scaled by 0.1, multiplies them by eigenvalues $[0.2175,0.0188,0.0045]$, and multiplies by the RGB eigenvector matrix

$$
E=
\begin{bmatrix}
-0.5675&0.7192&0.4009\\
-0.5808&-0.0045&-0.8140\\
-0.5836&-0.6948&0.4203
\end{bmatrix}.
$$

Reverse that three-component offset to BGR before adding it; the release does not clamp after jitter. Evaluation scales the short side to 256, floors the other resized dimension, and center-crops 224 using upward-rounded offsets. Fix the training class-name mapping and reuse it for validation and exported predictions. Do not independently reindex a split that is missing classes.

The 400MF release configurations use 100 epochs, global batch 1024 on eight devices, learning rate 0.8, momentum 0.9, weight decay $5\times10^{-5}$, and five warmup epochs. These values implement the reference rate 0.1 at batch 128 with linear batch scaling. A changed batch size also changes local normalization statistics and updates per epoch; accumulation is not equivalent to a larger normalization batch.

The exact release rate is constant within each epoch. For zero-based epoch $e$, duration $T$ and warmup duration $E_w$, it is

$$
\eta(e)=\frac{\eta_{\mathrm{base}}}{2}
\left(1+\cos\frac{\pi e}{T}\right)
\begin{cases}
0.1+0.9e/E_w,&e<E_w,\\
1,&e\ge E_w .
\end{cases}
$$

The expression means multiplication by the piecewise factor, not addition. Its last executed epoch has a positive rate; zero occurs at the unexecuted endpoint. Changing to per-update warmup or an inclusive zero endpoint changes the schedule.

The inspected optimizer enables **Nesterov momentum**, although the paper describes momentum more generally. With mean cross-entropy gradient $g$, coupled decay $\lambda$, momentum buffer $v$ initially zero and coefficient $\mu=0.9$, use

$$
\bar g=g+\lambda\theta,\qquad
v'=\mu v+\bar g,\qquad
\theta'=\theta-\eta(\bar g+\mu v').
$$

Decay applies to all parameters, including normalization and biases, in the selected default configuration. There is no label smoothing, dropout, stochastic depth or weight averaging in this baseline. Ordinary crop, flip and color augmentation still apply. Batch normalization uses epsilon $10^{-5}$ and running-statistic update coefficient 0.1. Declare local-device normalization, require more than one value per channel for variance, and keep its buffers separate from optimized parameters. A portable implementation can use population variance for training normalization and the corresponding unbiased estimate for running variance, matching the usual inspected framework convention; exact original execution requires its environment.

~~~text
fit(architecture, training_split, validation_split, recipe, seed):
    create fresh model, normalization buffers and zero momentum buffers
    validate all initialized parameters and buffers; save complete initial checkpoint
    for epoch in fixed training duration:
        shuffle training indices with the recorded epoch seed
        set model to training mode and set this epoch's learning rate
        for each complete training batch:
            save pre-forward parameters, buffers, momentum and random state
            clear batch-gradient storage
            construct inputs; compute logits and mean class cross-entropy
            backpropagate through all trainable branches
            form candidate momentum and parameters without committing them
            check loss, logits, gradients, candidate parameters, momentum
                  and updated normalization buffers for finite valid values
            on first failure, restore the entire pre-forward state
                and return failed, reason, and last valid restorable state
            otherwise commit candidates and advance the batch cursor
        set model to evaluation mode; disable gradients
        compute total incorrect predictions / total real validation examples
        checkpoint complete state and record the epoch result
    if final validation result is not finite:
        return failed, reason, and last valid restorable state
    return completed, final-epoch checkpoint, and finite validation result
~~~

The release drops incomplete training batches. For distributed validation, count each real example once: exclude sampler padding duplicates by identifier before aggregation. This is an explicit robust evaluation contract, not an assumption about the historical sampler's padding behavior. Validation must not change normalization buffers.

For a new study, fix a screening duration, compare only completed finite-error candidates by final-screening-epoch validation error, break ties by draw order, and retrain the selected architecture from scratch for the intended duration with predetermined independent seeds. Return no valid model if no such candidate exists; a last restorable checkpoint from a failed fit is not a completed candidate. Use a separate held-out assessment split if reporting a new unbiased result after repeated design decisions. Report each rerun and mean with spread; do not select the most favorable rerun. If a predetermined final rerun fails, report it and do not present a full successful-rerun average or substitute a new seed silently. If exporting one model, preselect a seed and export its checkpoint only if it completes, or export the completed run closest to the finite-run mean, as the release model zoo does for its successful runs; break equal distances by predetermined seed order and label any incomplete rerun set. If none completed, export no model. Return the architecture, weights, normalization buffers, class map, preprocessing, recipe, seeds and selection record. Resumable checkpoints additionally need optimizer, epoch, data cursor and random states.

All search runs, rejected proposals, failed training, tuning, final reruns and validation belong in the cost record. This report has executed none of them.

### 5. Count cost after compatibility

A grouped three-by-three convolution with internal width $h$, group width $g$ and output spatial size $H'W'$ has $9hg$ weights and approximately $9hgH'W'$ multiply-adds per image. Include both pointwise convolutions, skip projections, gates and the classifier in totals. The release counts one multiply-add as one “flop”; a convention counting multiply and add separately gives different numbers. Gate biases and classifier biases also enter its count.

The paper motivates an activation proxy from convolution outputs. The inspected release additionally counts both gate convolution outputs and classifier outputs. Runtime memory depends on batch, saved backward values, momentum and workspaces. Profile the target software, device, precision, input size and batch if latency is a real constraint. Report warmup, synchronization and repetitions before comparing timings. No such profiling was performed for this report.

## Use and adapt the method

For ordinary image classification, first choose whether the task is selecting a released member or learning a new design distribution. Use the former when compute does not justify population experiments. Investigate new distributions when the input geometry, training duration, operator efficiency or resource constraints materially differ.

Each modification below is an implementable proposal. Compare the original model and recipe, the changed model under the original recipe, the changed model with targeted retuning, and the original with equal retuning effort. Match useful constraints such as latency, total training work or accuracy, rather than pretending parameter count matches all costs.

### A. Increase group width without changing the initial function

Suppose internal width is unchanged and a new group contains an integer number of adjacent old groups. For example, changing group width from eight to sixteen merges pairs of old groups. Allocate the larger grouped kernel, initialize it to zero, and copy every old within-group weight into the corresponding input/output channel positions of the new kernel. Leave newly allowed cross-group connections at zero. Keep pointwise convolutions, gates, normalization buffers, skips and head unchanged.

This embeds the old block-diagonal convolution in the larger connectivity pattern. Its initial output is algebraically identical; floating-point kernel execution can differ. The new zero cross-group coefficients can receive gradients on the first step because their input features and output error signals need not be zero. They are not a zero-output branch behind another zero multiplier.

Copy old momentum entries into matching positions and initialize new entries to zero if continuing the same optimizer; alternatively reset momentum for all compared continuations. Use one learning rate for the whole enlarged kernel unless implementing an explicitly masked update. Changing groups without this mapping, splitting an old group, or changing internal width lacks this preservation argument.

Doubling group width doubles this spatial convolution's arithmetic, not the entire model's arithmetic. Retain the old schedule for the direct-adoption comparison, then inspect new-connection gradient and update norms, training loss and validation error before retuning the rate and decay. An initially identical prediction does not guarantee the same subsequent trajectory or a useful accuracy gain.

### B. Add blocks inside an existing stage

Insert only stride-one, equal-width blocks after existing post-ReLU outputs; retain all original stage entrances and their stride. Initialize new convolution weights as above, but set the final normalization scale and offset of each inserted residual branch to zero. Its residual output is initially zero, so the post-addition ReLU preserves its nonnegative input. This argument does not apply to inserting a downsampling stage or changing a projection.

On the first backward pass, the final normalization scale and offset can receive gradients; preceding branch weights receive zero task-loss gradient through the zero scale. They retain the baseline decay unless explicitly changed: with zero initial momentum they can still update by $-\eta(1+\mu)\lambda\theta$ on that first step. Zero task gradient therefore does not mean a frozen parameter. Once the scale changes, earlier branch parameters can learn from the task. Running statistics in the new branch still update during training. Copy existing buffers and weights; initialize new running statistics and momentum explicitly.

Compare standard scale-one initialization against this zero-scale continuation. If using separate parameter groups, use a recorded multiplier for new parameters and a candidate multiplier for retained parameters; do not assert a universal ratio. Reset or copy retained momentum consistently, warm up the continuation, and adjust total updates to the intended budget. Inspect branch-output norms, final-scale growth, gradient norms and train/validation gaps. If many added blocks remain near zero, extra depth may be unused rather than intrinsically harmful. Longer training may change the preferred depth, so short-screening rankings are provisional.

### C. Transfer to small grayscale inspection images

Require a real two-dimensional spatial neighborhood and image-level labels. Split by physical object or acquisition group when views of the same object are correlated. This is a proposed classification transfer, not a claim that arbitrary tabular columns have image geometry.

For fully observed 32-pixel images, replace the stem with a one-channel convolution and use stride one in both the stem and first stage; retain stride two at the other three stage entrances. Final spatial size is then four instead of one, preserving more local evidence at higher cost. The stage interface widths remain unchanged. Initialize the new stem and new class head from their stated normal distributions; copy compatible body weights and buffers. There is no exact function-preservation claim.

Fit grayscale mean and standard deviation on training pixels only, use one for a zero standard deviation, and freeze them for validation and export. Do not apply RGB color jitter. Only use flips or crops when labels remain valid; otherwise use deterministic resizing to the declared input size. Fit all supervised parameters with mean cross-entropy. With very small batches, initially keep copied body normalization in evaluation mode while allowing its affine parameters to train; explicitly keep the new stem's normalization statistics fixed at their initialized values during this first phase. This is a fixed affine normalization, not an estimated population normalization.

Then choose, on validation data, either to retain frozen statistics or to recalibrate all normalization buffers on augmentation-free training inputs, without weight updates, before continuing with adequate local batches. For recalibration, use one complete data traversal per normalization layer in topological order. Hold weights fixed, run upstream layers in evaluation mode with already calibrated buffers, and collect that layer's input moments with a stable online mean/variance accumulator. This repeated-forward cost is additional to training; one simultaneous pass is not equivalent because upstream calibration changes downstream inputs. Require positive counts, finite means and finite nonnegative population variances before replacing buffers; on failure retain the previous valid buffers and stop calibration. Do not use labels or validation images in moment estimation. Recalibration changes the function and must precede a new validation measurement. If batches remain too small, keep calibrated buffers fixed.

Use separate stem/head and body rates as tuned candidates, not fixed folklore. Save phase, buffers, optimizer state and preprocessing. Select a complete checkpoint by the declared validation criterion, then report held-out accuracy and per-class errors. Return the resized-input convention and label map with the model. Compare the original downsampling pattern, the gentler pattern under the same recipe, and retuned versions at equal budget. Better spatial retention and higher activation cost are predictable; better task accuracy is unverified.

## Specific limitations and realizable improvements

**The width rule excludes many useful allocations.** A single linear slope followed by quantization cannot independently choose every stage width and depth. A concrete extension uses one breakpoint $j_\star$ and two nonnegative slopes:

$$
u_j=w_0+a_1\min(j,j_\star)+a_2\max(0,j-j_\star).
$$

Apply the same logarithmic quantization, run grouping and compatibility checks. Sample an integer interior breakpoint and bounded slopes from declared distributions, retain the same stage-count and cost constraints, and train each accepted model from scratch with the same initialization and recipe. All weights can learn immediately. Keep the one-slope generator as a nested case when $a_1=a_2$. Compare both equal accepted training counts and equal total search work; altered acceptance rates and duplicated architectures can otherwise explain a gain. This removes a concrete representational restriction without claiming it improves performance.

The nearest existing alternative is the paper's own AnyNet: choose stage widths and depths independently, then apply compatibility and budget checks. AnyNet already removes the single-line restriction and offers more allocation freedom. The two-slope proposal trades that freedom for fewer coupled parameters; it may make a small search more manageable, but acceptance rates and duplicate multiplicities can erase that advantage. Include AnyNet as a comparison, not only the original RegNet generator.

**Arithmetic constraints miss operator efficiency.** Replace a purely multiply-add acceptance band with measured target-device latency and peak-memory limits. First build valid compatible architectures; measure a fixed inference workload; filter before expensive training. Keep the timing harness, precision, batch and software fixed, record rejected members and the resulting sampling measure, and retain an arithmetic-only control. This changes population selection, not the gradient or weight initialization. It requires access to the intended device to produce credible latency values, but its algorithm is implementable without fabricating measurements.

Actual-latency-aware search already exists: MnasNet uses real phone inference latency in its search objective. The proposal here is a hard feasibility filter on independently sampled RegNet members, rather than a learned architecture search balancing accuracy and latency. Choose a hard filter when deployment limits are firm and population training is otherwise simple; use a tradeoff objective when exploring the accuracy/latency frontier is the goal. Both depend on the measured device and workload, and neither grants cross-device rankings. No novelty or superiority is claimed. [MnasNet, primary abstract](https://arxiv.org/abs/1807.11626v3)

**A short training recipe can select the wrong allocation.** Use a prespecified subset of depth/width alternatives at the full intended duration and retune regularization symmetrically. Compare screening and full-duration rankings, train/validation gaps and total work. This addresses optimization and generalization coupling; simply requesting more seeds would not remove the structural dependence.

## Gaps and sources

The exact historical sampler discretization, width-fitting grid, complete screening transitions and gate-bias constructor draws were not recovered. The report supplies explicit alternatives where needed and does not claim the same random trajectory. The release model zoo records framework and accelerator versions, but no environment was reconstructed or executed. Appendix D's alternative-block mismatch remains bounded outside the fully reconstructed X/Y path.

The predecessor PDF could not be fetched through the attempted endpoints; its accessible author repository supports only the stated distribution-comparison lineage. ResNeXt, squeeze-and-excitation and EfficientNet links establish their stated roles, not a fresh reproduction of those systems. The later scaling paper supplies a conditional counterexample, not proof of the optimal RegNet for a new task.

Primary implementation sources are the pinned [generator](https://github.com/facebookresearch/pycls/blob/cd1cfb185ab5ebef328e2c3a38f68112bbd43712/pycls/models/regnet.py), [blocks](https://github.com/facebookresearch/pycls/blob/cd1cfb185ab5ebef328e2c3a38f68112bbd43712/pycls/models/anynet.py), [initialization](https://github.com/facebookresearch/pycls/blob/cd1cfb185ab5ebef328e2c3a38f68112bbd43712/pycls/utils/net.py), [optimizer](https://github.com/facebookresearch/pycls/blob/cd1cfb185ab5ebef328e2c3a38f68112bbd43712/pycls/core/optimizer.py), [schedule](https://github.com/facebookresearch/pycls/blob/cd1cfb185ab5ebef328e2c3a38f68112bbd43712/pycls/utils/lr_policy.py), [image loader](https://github.com/facebookresearch/pycls/blob/cd1cfb185ab5ebef328e2c3a38f68112bbd43712/pycls/datasets/imagenet.py), [transforms](https://github.com/facebookresearch/pycls/blob/cd1cfb185ab5ebef328e2c3a38f68112bbd43712/pycls/datasets/transforms.py), and [model-zoo protocol](https://github.com/facebookresearch/pycls/blob/cd1cfb185ab5ebef328e2c3a38f68112bbd43712/MODEL_ZOO.md).

## Review status

Review acceptance concerns technical completeness and source-supported guidance. It does not establish successful execution, reproduced accuracy or benefit from any proposed modification.
