# Method study: Early Convolutions Help Transformers See Better

## Conclusion and scope

A small stack of overlapping convolutions can make a Vision Transformer (ViT) easier to train under the schedules, optimizers and hyperparameter ranges tested here. The intervention replaces the single non-overlapping patch projection with four or six spatial convolutions, normalization and nonlinearities, followed by a linear channel projection. Most Transformer computation remains unchanged. The paper primarily contributes a controlled empirical investigation and an engineering choice, not a new convolution or attention operator.

Use this construction when the input has a meaningful local grid, early spatial processing is affordable, and training sensitivity matters. It is a candidate, not a necessary condition for successful ViT training. Small-batch normalization, pretrained-weight conversion, input geometry and very large models require separate decisions. In particular, the paper's large-model experiment required additional stabilization and leaves an unresolved width-mapping detail; blindly copying its frozen-stem instruction is unsafe.

This report covers the supplied 16-page NeurIPS 2021 manuscript, arXiv:2106.14881v3, dated 25 October 2021, including Appendices A–G. The filename year agrees with publication. No model, training procedure or numerical experiment was executed. Historical observations, analytical deductions and proposed implementation policies are identified separately.

## Method coverage

| Component | Treatment |
| --- | --- |
| Patch and convolutional stems; inherited encoder and readout | Reconstructed end to end, with exact main stem shapes and a declared tutorial initialization. |
| Training length, optimizer and hyperparameter sensitivity | Operational measurement procedure, failure accounting and comparable selection budgets. |
| Main ImageNet training and larger-data transfer | Published conditions separated from a fully specified tutorial state/update policy; unrecovered augmentation and averaging defaults are qualified. |
| Stem ablations, normalization and deeper models | Evidence and implementable modifications; no unsupported universal scaling rule. |
| Large-model frozen stem | Historical mapping remains partial; an explicit, implementable prefix-transfer alternative is supplied. |
| Cross-domain use and concrete improvements | Smaller grids, dense prediction, changed channels, small batches, pretrained conversion and filtered downsampling. |
| CNN baselines | Preserve comparison conditions; independent ResNet, RegNet and EfficientNet implementations are outside this report's stem-focused scope. |

## Construction and development

The nearest architectural starting point is ViT: a shared linear projection of non-overlapping image patches, positional embeddings, a class token, repeated Transformer encoder blocks and a classifier. A patch projection is already a convolution with kernel and stride equal to the patch width. Calling the baseline “without convolution” therefore obscures the actual change. ViT also studied much deeper convolutional hybrid front ends. The maintained [ViT report](vit-2021-vision-transformer.md), construction and implementation sections, provides the inherited context and its recorded reuse limits.

Here the patch stem, denoted $P$, uses a $16\times16$ kernel with stride $16$. The convolutional stem, denoted $C$, gradually reduces resolution through small overlapping kernels. Local weight sharing is inherited; the changed operations introduce several nonlinear local transformations before global interaction. The authors remove one Transformer block in the main comparisons to roughly compensate for the added stem work. This changes capacity allocation as well as the stem. “Matched computation” does not mean identical parameter count, identical function or isolated overlap alone. The supplied paper §3 contrasts its five-to-seven-convolution stem with the original hybrid's roughly forty convolutional layers and acknowledges contemporary convolution–Transformer combinations.

The methodological predecessor is comparison of distributions over a design space, rather than its single best model. Reuse the sampling/failure distinction in the maintained [RegNet report](regnet-2020-network-design-spaces.md), “Define the population before training it.” In this paper the sampled variables are learning rate and weight decay. A distribution comparison is conditional on their sampling measure and training budget.

External research changes two decisions. First, [Chen et al., §4.2](https://arxiv.org/html/2104.02057v3) found that freezing a random patch projection alleviated instability in self-supervised ViT, while explicitly warning that instability remained at larger learning rates. This is evidence for an optimization alternative, not proof of the mechanism in supervised Early Convolutions. Second, [DeiT III, §§3–4](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136840509.pdf) improved patch-based ViTs through a different training package, including augmentation, LayerScale and stochastic depth. Its results warrant a stronger patch baseline when deciding whether to change architecture; they neither reproduce nor refute the original controlled comparison.

## What the diagrams establish

| Supplied location, visually inspected | Engineering reading |
| --- | --- |
| Figure 1, p. 2; Table 1, p. 4 | Replace the input stem and normally change the encoder repeat count from $L$ to $L-1$. The schematic alone omits normalization within the stem and complete class/position/readout handling; adjacent text and inherited ViT construction supply these. |
| Figures 2–3, p. 6 | Figure 2 subtracts each model's own 400-epoch error. Figure 3 distinguishes AdamW and stochastic gradient descent (SGD) by triangle direction. Dashed curves substitute the best shorter-schedule result when longer SGD training fails; these are not successful long runs. |
| Figures 4–5, p. 7 | Figure 4 has learning-rate, decay and product scatterplots above cumulative error-gap distributions. Vertical lines mark selected values. Figure 5 repeats the distribution comparison for SGD. A steeper curve measures sensitivity within the sampled range, not universal robustness. |
| Figure 6 and Table 2, p. 9 | Compare top-1 error with normalized epoch time, using a logarithmic time axis. ImageNet-1k-only and ImageNet-21k pretraining are separate conditions. The table reports error, not accuracy. |
| Table 3 and Figure 7, p. 10 | The alternative stems change widths and patchifying stages together. Figure 7's normalization distributions use absolute error, unlike Figures 4–5; its small table uses 100 epochs rather than the distributions' 50. |
| Figures 8–9, p. 11; Table 4, p. 12 | A deeper, narrow encoder can remain trainable over suitable rates. Runtime correlations pool models and measure a defined activation count, not peak training memory. Table 4 separates selected rates from sampling intervals. |
| Table 5, p. 13; Figures 10–11, p. 14 | Recipe changes improve both stems. The augmentation table changes several ingredients, including weight decay for some rows. ImageNet-V2 preserves much of the tested ranking but has higher errors; it is not a general distribution-shift guarantee. |

All eleven figures and five numbered tables were inspected as page images, with adjacent text. There is no separate algorithm listing. Appendix C's transfer instruction must be checked against Table 1's widths, not implemented from prose alone.

## Evidence and possible causes

At 400 ImageNet-1k epochs, Table 2 gives patch/convolution top-1 errors of $27.7/24.7\%$ at the nominal 1-gigaflop scale, $19.6/18.6\%$ at 4, $17.9/17.0\%$ at 18, and $18.2/16.8\%$ at 36. Thus the gain is scale-dependent, including a three-percentage-point small-model difference; the abstract's approximate one-to-two-point description is not every row. At the 4 scale, measured epoch times are $3.8$ versus $3.9$ minutes under the paper's normalization, and parameter counts are $18.5$ versus $17.8$ million. The intervention is close in cost, not literally identical.

After ImageNet-21k pretraining and ImageNet-1k fine-tuning, the 18-scale errors are $16.4/15.1\%$ and the 36-scale errors $15.1/14.2\%$. Do not infer that larger-data pretraining improved every configuration: the 4-scale convolutional result is $18.8\%$, versus $18.6\%$ for its 400-epoch ImageNet-1k run. The respective training durations and supervision differ. CNN comparisons also depend on the chosen modern recipe and normalized timing, not only architecture.

Figures 2–5 support faster approach to the paper's 400-epoch reference, a smaller SGD–AdamW gap, and a larger fraction of usable hyperparameters. They do not show repeated-seed uncertainty for every point or establish global convergence. Table 3's controlled-cost stems deteriorate as the patchifying stage becomes more aggressive, but widths, receptive fields and nonlinear processing also change. Figure 7 weakens the explanation that merely adding batch normalization and a rectified linear unit after patching explains the benefit: its 100-epoch patch errors are $23.2$ and $23.3\%$. Replacing stem batch normalization with layer normalization changes the convolutional result from $20.9$ to $21.1\%$ in that setting. This does not prove normalization is irrelevant in small batches or different domains.

A direct follow-up, [Scaled ReLU, version 2, architecture and experiment sections](https://arxiv.org/pdf/2109.03810v2), attributes benefits to the interaction of normalization, nonlinearities and warmup. It uses a different, VOLO-derived stem and retains encoder depth. Its component ablations motivate a same-stem normalization/nonlinearity/warmup control before simplifying this report's front end. They do not isolate the cause of the original results; the theoretical argument is not adopted here as a general convergence guarantee.

A defensible interpretation is that gradual local processing changes the information and optimization problem seen by the encoder. Competing explanations include richer early features, changed gradient conditioning, different capacity allocation and a more compatible training package. The paper does not isolate anti-aliasing, a unique frequency mechanism, or an inherent inability of a patch projection to train. Its own recipe ablations and the external alternatives above prevent those stronger claims.

For attribution, compare four explicitly budgeted arms: old structure with old recipe; new structure with old recipe; new structure with targeted retuning; old structure with the same retuning allowance. Hold data splits, evaluation transformations, selection rule and cost accounting fixed. Then separate stem changes from the removed block with an additional equal-depth control if that distinction affects the decision. Better validation after retuning does not identify which mechanism caused recovery; worse validation does not by itself identify an information bottleneck.

## Implement the method

### 1. Fix the data and geometry contract

Let $X\in\mathbb R^{B\times H\times W\times C_{\mathrm{in}}}$ be a finite, normalized image batch, with batch size $B$, spatial dimensions $H,W$ and channel count $C_{\mathrm{in}}$. The main construction uses red–green–blue images with $C_{\mathrm{in}}=3$ and $H=W=224$. Fix channel order, resize/crop policy, per-channel normalization and class ordering in the artifact. Require fixed positive dimensions divisible by $16$ for the baseline tutorial. This removes accidental partial patches; a later section defines changed-grid handling.

Training receives a probability target $q_b\in[0,1]^K$ for each image, summing to one over the $K$ classes. A single label becomes $(1-\epsilon_y)$ times its one-hot vector plus $\epsilon_y/K$ in each class. Published label smoothing is $\epsilon_y=0.1$. Mixup linearly combines images and smoothed targets with the same coefficient; CutMix replaces a clipped rectangle and mixes targets by its **actual replaced area**, not the sampled unclipped area. Neither operation changes the class vocabulary.

The paper uses AutoAugment, mixup with beta-distribution parameter $0.8$, CutMix with parameter $1.0$, and no repeated augmentation, random erasing or stochastic depth in its main simplified recipe (§5.4, Appendix F). It does not specify every transform implementation/version or mixup-versus-CutMix switch. A reproducible run must save those input-pipeline choices. For an implementable tutorial variant, use already resized fixed-grid images, a random horizontal flip with probability one half, and choose mixup or CutMix with equal probability per batch. Draw its coefficient from the stated symmetric beta distribution and a uniformly random batch permutation; for CutMix draw a uniform center and clip the rectangle to the image. This omits AutoAugment deliberately and makes no claim to reproduce Table 2. At evaluation disable stochastic transformations and mixtures; use the fixed declared resize/center-crop and true labels. Domain adaptations may replace transformations only when target semantics permit them.

Make the CutMix geometry concrete using the area construction in [CutMix, Section 3.1](https://arxiv.org/html/1905.04899v2), with declared integer conventions: for sampled $\lambda$, set $w=\lfloor W\sqrt{1-\lambda}\rfloor$, $h=\lfloor H\sqrt{1-\lambda}\rfloor$. Draw integer center $(c_x,c_y)$ uniformly from image indices. Set untrimmed left/top to $c_x-\lfloor w/2\rfloor,c_y-\lfloor h/2\rfloor$ and right/bottom to left plus $w$, top plus $h$. Clip endpoints to $[0,W]$ and $[0,H]$, then copy that half-open rectangle from an immutable original donor batch. Use donor fraction $\delta=(x_1-x_0)(y_1-y_0)/(WH)$ and target $(1-\delta)q_b+\delta q_{\pi(b)}$. Empty rectangles are no-ops. For $H=W=4$, $\lambda=3/4$ and center $(0,0)$, the intended $2\times2$ rectangle clips to one pixel; the donor fraction is $1/16$, not $1/4$. This integer policy is a tutorial choice, not a recovered historical implementation.

### 2. Build the stems, including the final projection

For a spatial convolution with kernel $k$, stride $s$ and symmetric zero padding $p$, one output dimension is $\lfloor(n+2p-k)/s\rfloor+1$. Use cross-correlation convention: weights multiply offsets without reversing the kernel. The patch stem has kernel/stride $16$, padding zero, and $D$ output channels. Flatten its spatial output in row-major order; that fixes the correspondence to positions.

The convolutional stem consists of the following spatial layers, each with kernel $3$, padding $1$, followed by batch normalization and a rectified linear unit (ReLU). It then has a final kernel-$1$, stride-$1$ linear projection to $D$ channels, with **no following normalization or activation**.

| Nominal model | Spatial output channels | Spatial strides | $D$ | Heads | Feed-forward ratio | Patch / convolutional encoder blocks |
| --- | --- | --- | --- | --- | --- | --- |
| 1 gigaflop | $24,48,96,192$ | $2,2,2,2$ | $192$ | $3$ | $3$ | $12/11$ |
| 4 gigaflops | $48,96,192,384$ | $2,2,2,2$ | $384$ | $6$ | $3$ | $12/11$ |
| 18 gigaflops | $64,128,128,256,256,512$ | $2,2,1,2,1,2$ | $768$ | $12$ | $4$ | $12/11$ |
| 36 gigaflops | Same spatial layers as 18 | Same as 18 | $1024$ | $16$ | $4$ | $14/13$ |

The 36-scale head count follows $D/64$ and the paper's base model convention; model-shape and stem settings are from §3/Table 1. The small models' ratio $3$ and the 36-scale depth $14$ are deliberate study choices, not the usual ViT model-name defaults. Appendix C's 72-scale model uses $D=1152$, $18$ heads, ratio $4$, and $22$ blocks for **both** stems; it does not remove a block.

For one batch-normalization channel, take its mean and population variance over the declared participants: examples and spatial positions. The tutorial synchronizes those statistics across workers, so all workers use the same effective batch. Normalize by $\sqrt{v+\epsilon_n}$, then apply learned scale and bias. Declare $\epsilon_n=10^{-5}$ and running-statistic update coefficient $\alpha=0.1$ as tutorial choices. Update running mean and population variance by $(1-\alpha)$ times the old value plus $\alpha$ times the current value; initialize them to zero and one. These explicit variance semantics need not match an uninspected library's unbiased running-variance convention. In evaluation use the stored statistics, without updates. Accumulating gradients across several independently normalized microbatches is not equivalent to normalizing one large batch.

~~~text
stem_forward(images, mode, staged_buffers):
    D = 384  # Table 1, 4-gigaflop comparison; six heads of width 64
    if stem_kind is patch:
        features = conv(images, kernel=16, stride=16, padding=0, out=D)
    else:
        features = images
        for c in [48,96,192,384]:
            features = conv(features, kernel=3, stride=2, padding=1, out=c)
            features = batch_normalize(features, mode, staged_buffers)
            features = max(features, 0)
        features = conv(features, kernel=1, stride=1, padding=0, out=D)
    return flatten_spatial_in_row_major_order(features)

classify(images):
    x = prepend(class_token,stem_forward(images,mode,staged_buffers)) + positions
    for block in first(12 if stem_kind==patch else 11, encoder_blocks):
        x = x + block.attention(layer_norm(x), heads=6)
        x = x + block.contract(GELU(block.expand(layer_norm(x),hidden=3*384)))
    return class_affine(layer_norm(x)[:,0])
~~~

For the 4-scale model, shapes are $224\to112\to56\to28\to14$ and channels $3\to48\to96\to192\to384\to384$. The last channel-preserving projection is still a learned operation. The resulting $196$ vectors have width $384$; they are not independent raw patches. Analytically, the nominal receptive field is $31\times31$ for four stride-two layers and $55\times55$ for the six-layer pattern. These follow the recurrence $r_{j+1}=r_j+(k_j-1)a_j$, $a_{j+1}=a_js_j$, starting at $r_0=a_0=1$. Actual border support is clipped by padding.

An error-revealing boundary is input size $225$: repeated symmetric stride-two convolutions yield $113,57,29,15$, whereas unpadded patching yields $14$. A position table for $196$ patch tokens cannot be added to $225$ convolutional tokens. Even at size $224$, their nominal token centers differ: the convolutional grid starts at input index zero, whereas the patch grid starts at $7.5$. Equal tensor shapes do not establish equal spatial semantics.

### 3. Complete the inherited encoder and prediction

Prepend a learned class vector, add one learned positional vector per token including the class token, and use sequence length $S=HW/256+1$ on the baseline grid. Every block performs layer normalization over the $D$ features of each token; learned gain/bias are separate in the two branches. For each head, project to queries, keys and values of width $d=D/h$; attention is $\operatorname{softmax}(QK^\top/\sqrt d)V$, with softmax over keys. All image and class tokens can attend to each other; there is no causal mask. Concatenate heads and apply the output projection.

The feed-forward activation is the Gaussian error linear unit (GELU). For block input $Z$, compute $U=Z+\operatorname{Attention}(\operatorname{LN}_1(Z))$ and $Z'=U+W_2\operatorname{GELU}(W_1\operatorname{LN}_2(U)+b_1)+b_2$, using feed-forward hidden width $rD$ and the table's ratio $r$. Each block has independent parameters. Apply a final layer normalization and a linear classifier to the class token. Stable log-softmax gives loss $\mathcal L=-B^{-1}\sum_b\sum_c q_{bc}\log p_{bc}$. Gradients traverse the classifier, every encoder block, position/class vectors, final stem projection and spatial stem parameters. There are no detached targets beyond labels/augmentation coefficients and no hidden teacher.

The following initialization is a declared tutorial, since the paper does not recover every initializer. Spatial convolutions before ReLU use independent zero-mean normal weights with variance $2/(k^2C_{\mathrm{in}})$ and no bias. Final projection, patch projection and all linear maps use independent Xavier-uniform weights with bounds $\pm\sqrt{6/(n_{\mathrm{in}}+n_{\mathrm{out}})}$; their biases are zero. Flatten a convolution's input footprint for this rule. Norm gains start at one and biases zero; class/position vectors use independent normal entries of standard deviation $0.02$. Layer-normalization epsilon is $10^{-6}$. Keep the classifier nonzero at initialization so a nontrivial loss can immediately send gradients into the backbone. No dropout is used in this tutorial. No function-preservation claim follows from these fresh parameters.

### 4. Couple training settings to successful updates

Here AdamW means adaptive moment estimation with decoupled weight decay. Published §5 uses batch size $2048$, five epochs of linear warmup, then a half cosine, SGD momentum $0.9$ or AdamW coefficients $(0.9,0.999)$. Biases and normalization gains receive no weight decay. Table 4's 50-epoch selected AdamW rate/decay for the 4-scale patch model is $(0.002,0.20)$; its convolutional counterpart uses $(0.001,0.24)$. Do not compare the two as a strictly unchanged-recipe experiment. For §6's simplified peak-performance recipe, ViTs share $(0.001,0.24)$ except the 36-scale models' $(0.0006,0.28)$. These are published conditions, not transferable defaults for an arbitrary global batch, loss reduction or dataset.

The tutorial reduces loss as a mean over the effective batch, with distributed gradient reduction exactly once to that mean. AdamW moments begin at zero. At successful update $u$ starting from zero, form first/second moments with the stated coefficients, bias-correct using $u+1$, and use denominator $\sqrt{\widehat v}+10^{-8}$. For decay-eligible parameters, the candidate is $\theta'=(1-\eta_g(u)\lambda)\theta-\eta_g(u)\widehat m/(\sqrt{\widehat v}+10^{-8})$. The classifier, convolutions, linear weights, positions and class vector are eligible in this tutorial; all biases and norm gains are excluded. Frozen parameters are excluded entirely. SGD instead uses a zero-initialized momentum buffer, adds coupled $\lambda\theta$ only to eligible gradients, updates the buffer with coefficient $0.9$, and subtracts the learning-rate-scaled buffer; no Nesterov variant is assumed.

Let $T$ be the planned number of successful optimizer updates and $0<W<T$ the warmup length. Require $T\ge3$ for this schedule. Choose a dataset pass convention and translate epochs to updates before training. A declared discretization is $s(u)=(u+1)/W$ for $u<W$, followed by $s(u)=\tfrac12[1+\cos(\pi(u-W)/(T-1-W))]$ for $W\le u<T$, with $W\le T-2$. The rate for group $g$ is $\eta_g(u)=m_g\eta_{\mathrm{peak}}s(u)$. Base training uses $m_g=1$; transfer sections explain justified group changes. Finite checks include the rate, decay factor, candidate parameters, moments and norm buffers. The final zero-rate update remains a scheduled forward/state update; do not confuse zero parameter movement with an absent observation.

An exponential moving average (EMA) is used for the paper's evaluation, but its coefficient and buffer handling were not recovered. The tutorial chooses coefficient $\rho=0.999$ per successful optimizer update, initializes the shadow from the online model, and updates shadow parameters as $\bar\theta'=\rho\bar\theta+(1-\rho)\theta'$. It copies the committed online normalization buffers to the shadow instead of averaging them twice. This defines an evaluation model but does not guarantee its buffers are perfectly calibrated for its averaged weights. Record that policy and assess its held-out behavior; do not call it a verified historical setting.

~~~text
train(initial_model, fixed_recipe, training_stream, validation_stream):
    initialize optimizer moments, shadow model, counters, data/RNG state
    repeat until the declared number of successful updates is reached:
        snapshot a valid resumable state
        draw one effective batch and probability targets using the saved pipeline
        stage normalization changes; compute stem, encoder, logits, mean loss
        compute gradients through all trainable parameters
        propose optimizer parameters, moments, normalization buffers and EMA state
        if any required value is nonfinite or a variance is negative:
            discard all staged changes; mark this run failed
            return failed status and the last valid checkpoint, not a completed model
        commit the entire proposal and increment the successful-update count
        evaluate at the predetermined epoch boundaries on the fixed validation split
        retain valid checkpoints and validation metrics under the declared rule
    choose a completed valid checkpoint under the selection rule
    return selected shadow parameters, buffers, architecture, input/class contracts,
           recipe, update count, selection evidence and full resumable state
~~~

The default tutorial selects the lowest validation error among scheduled evaluations, breaking ties by the earliest update. This differs from using only the terminal model and must be consistent across compared arms. Validate finite logits and metric denominators; an invalid evaluation is not a candidate. If all evaluations fail, return `no_valid_model`. Training failure remains failure even if an earlier checkpoint is usable for diagnosis. Resume only from a complete checkpoint containing data position, random state, optimizer, online/shadow parameters, normalization buffers, schedule and counters. Recomputed forward activations must not commit normalization twice. This report chooses to stop on numerical failure; an automatic skipped-update recovery policy is not silently implied.

Inference uses the selected shadow in evaluation mode, the saved deterministic preprocessing, class-token classifier and softmax. Return class probabilities and the maximum-probability class, breaking exact ties by class-index order. Reject nonfinite outputs. For logits-only consumers, export the same class ordering and normalization state. Replacing the head for a new label vocabulary requires fresh classifier weights and a new optimizer; label indices do not transfer by shape alone.

ImageNet-21k experiments pretrain for 90 epochs with batch size $4096$ and linearly adjusted rates, using one label per image; then fine-tune for 20 ImageNet-1k epochs with weight decay zero and a learning-rate search (Appendix E). A tutorial transfer loads backbone parameters/buffers, creates a fresh nonzero classifier, copies them into a fresh EMA shadow, resets all optimizer moments/counters, and trains on the new targets with a newly defined schedule. It does not carry pretraining momentum into an unrelated classifier. Exact historical class manifests and fine-tuning augmentation details remain unrecovered.

### 5. Measure optimizability without changing the question

For each architecture/optimizer pair, define the learning-rate/decay distribution, seed allocation, training length, validation rule and failure treatment before sampling. The paper uses 64 draws trained for 50 epochs, with Table 4 ranges; Appendix E describes asymmetric bounds around good family settings, while §5.3 loosely describes per-model optima. The sampling density is not specified. A concrete **new** study can sample the two variables independently and uniformly in log space over Table 4's positive intervals, retaining all draws. This is not a recovered historical sampler.

A portable sampler for the stated comparison uses the same trial budget in every arm.

~~~text
for trial in range(n):                                  # 64 draws in the comparison
    lr = exp(uniform(log(lr_lo),log(lr_hi))); wd = exp(uniform(log(wd_lo),log(wd_hi)))
    result = fit_and_validate(stem,optimizer,lr,wd,assigned_seed[trial],epochs=50)
    errors[trial] = result.error if result.completed and finite(result.error) else +infinity
if n == 0: return UNDEFINED
for finite threshold t: fraction[t] = count(errors <= t)/n
if no finite errors: return fraction,NO_WINNER
return fraction,first_argmin(errors),errors-min(errors)
~~~

For observed errors $e_i$, define $F(t)=n^{-1}\sum_i\mathbf1[e_i\le t]$. Keep numerical failures at $e_i=+\infty$ for finite-threshold curves and report their count separately. Report absolute errors and gaps from the best finite observed result; gap curves alone hide differences in attainable quality. If none is finite, gaps and a winner are undefined. If no runs were attempted, the distribution is undefined, not zero. For finite ties choose recorded draw order. A 400-epoch result is a budgeted reference, not an established optimum. Do not carry a shorter-run score forward and count it as a measured longer-run success; Figure 3's dashed substitution must remain explicitly labeled when discussing the original plot.

Account for full training, validation, search, failed runs and final retraining. Convolution work is approximately $B H_oW_ok^2C_iC_o$ multiply-accumulates per layer. An encoder block has projection/feed-forward work proportional to $BSD^2$ and attention work proportional to $BS^2D$, plus normalization, nonlinearities and data movement. Backward, optimizer moments, EMA weights and running buffers are additional costs. The paper's “activation count” sums convolution/matrix-product outputs and excludes many other live tensors; its runtime correlation is not a memory estimator. Table 2 normalizes timings and batch sizes to eight 32-GB V100 devices. These normalized batch entries are not automatically the original global optimizer batch. Measure actual target-hardware latency before claiming deployment savings.

## Use and adapt the method

### Choose the mapping before copying weights

For ordinary image classification, spatial neighbors and labels retain their natural meanings. For multispectral images, channels represent distinct sensors rather than interchangeable color channels: replace the first convolution's input dimension and normalization contract. Initialize it with the same variance rule for the new fan-in; retain later compatible layers if useful, but expect changed feature statistics. A fresh nonzero classifier and first layer both receive gradients immediately. Start by comparing fresh first layer plus copied suffix against fully fresh training, then retune the new-layer/old-layer learning-rate ratio from update norms and held-out performance. Do not copy red–green–blue means to unrelated measurements.

For small images, four reductions may erase the distinctions required by the label. Choose the stride pattern from the required output grid, not from the name “ViT.” For an ordered spectrogram, two-dimensional locality is meaningful but time and frequency have different units; choose anisotropic kernels/strides and augmentations that respect the target. For a streaming causal task, symmetric time padding and bidirectional attention leak future information and must both be replaced. A bag of unordered graph nodes or tabular columns has no canonical local image grid: applying these convolutions to an arbitrary ordering makes predictions depend on that ordering. Use a structure-aware operator instead; shape compatibility is not a valid transfer argument.

For dense prediction, retain the original class token and its position as attention participants, but read only spatial tokens after the final encoder normalization. Reshape them to their tracked grid, apply a fresh linear class head, and bilinearly resize logits to the training target grid. Use half-pixel coordinates $(i+1/2)n_{\mathrm{in}}/n_{\mathrm{out}}-1/2$ with boundary clamping on each axis. Apply the **same** crop, flip and resize geometry to image/label/mask, nearest-neighbor resampling for categorical labels/masks, and no mixup/CutMix in this baseline. The concrete baseline uses one fixed-size whole-image resize, no tiling, and joint fine-tuning. Nonzero head initialization sends gradients into the encoder immediately. At inference resize logits to original image dimensions with the same half-pixel rule, then take argmax, breaking class ties by index order. Return classes and a coverage mask; this whole-image construction covers every original pixel. Reject nonfinite logits. It cannot recover detail already lost by the stem and is not a reported dense-task result from this paper.

Let $\mathcal V$ be all valid labeled pixels across the effective batch and all workers. Optimize $\mathcal L_{\mathrm{dense}}=|\mathcal V|^{-1}\sum_{v\in\mathcal V}-\log p_{v,y_v}$, with no additional mean over images. All workers first sum valid-pixel counts; a zero local count contributes a zero numerator. Sum local numerator gradients and divide once by the global count; if the framework averages worker gradients, compensate for that averaging once. Any accumulated microbatches share that total count, known from their masks before forward computation. They still have the previously declared separate normalization behavior. Reject a globally empty effective batch before the model forward and return `invalid_supervision` with the unchanged valid model/optimizer state; this tutorial does not silently perform a zero-loss update or keep skipping without a bound. Parameters, moments, decay, normalization, EMA and successful-update counts remain unchanged. For validation aggregate correct-pixel counts and valid counts over the whole split, select by valid-pixel error, and return no valid metric/candidate if that count is zero. Use the base tie and export rules with the dense head and geometry. One image with one valid pixel and another with 99 gives the first pixel weight $1/100$, not $1/2$; two empty masks trigger the pre-forward rejection.

### Change stride, width or depth deliberately

To retain a finer grid, change the last stride-two layer to stride one, keep its kernel and weights, and retain the final projection. At $224$ this changes the four-layer stem's output from $14\times14$ to $28\times28$. Reinitialize or resize the learned spatial position grid; keep the class position separate. The tutorial uses bilinear interpolation with center coordinates $(i+1/2)H_{\mathrm{old}}/H_{\mathrm{new}}-1/2$, clamped at the old boundary, independently along each axis. Flatten again in row-major order. This is index-based positional reuse, not a proof that physical receptive fields align. New token count roughly quadruples and attention-matrix work grows about sixteenfold. Recheck memory and actual batch size first, then the learning rate, warmup and regularization. Reset optimizer state at this conversion; copied weights now encounter a different sampling pattern and receive different gradients. Compare fine-grid changes with increased input resolution under equal total development cost.

To narrow an internal stem layer, define the new channel sequence and rebuild **both** that layer's outputs and its successor's inputs, including normalization gains/buffers. The simplest fully specified option initializes the changed pair and their normalization afresh and copies other compatible modules. The final projection must match the new last width. This is not function-preserving pruning. Select which width to reduce using layer work and target-detail requirements, not a fixed compression ratio; compare unchanged-recipe and retuned results against equally budgeted baseline tuning. Narrowing can create an information bottleneck that extra global attention cannot undo. Changing encoder width is a whole-model edit involving every projection, norm, position and classifier; fresh reconstruction using the table's rules is supported, whereas exact narrower-checkpoint preservation is not claimed.

Adding or removing encoder blocks changes global interaction steps. For a pretrained model, retain an explicit ordered subset when deleting blocks, record the mapping and reset the optimizer; keeping every other block is a candidate, not a guarantee. To add blocks while preserving initial evaluation behavior, place new blocks with independently random query/key/value and first feed-forward maps, but zero attention-output and second feed-forward maps and their biases. Each new residual branch initially returns zero. Its output map can receive a first-step gradient; upstream random maps start learning after the output map becomes nonzero. Do not zero every map, which can suppress learning. Compare this initialization with ordinary fresh blocks and retune depth-sensitive rates/warmup. Figure 8's deeper narrow model finding does not establish that every deeper encoder is more stable.

### Convert an existing patch model without pretending the stems are equivalent

A direct patch-to-convolution replacement cannot generally factor the old linear map through new nonlinear layers and normalization. Keeping the encoder and position arrays provides parameter reuse, not initial function preservation. Removing a Transformer block at the same time further changes the function. Start with an equal-depth conversion when preserving a checkpoint is the priority; perform the cost-matching deletion as a separately measured edit.

An implementable transition keeps the old patch stem $P$ and introduces the fresh convolutional stem $C$ on a fixed grid divisible by $16$. Use $T_a(X)=(1-a)P(X)+aC(X)$, followed by the unchanged original positions and full encoder. Set $a=0$ initially and run the copied model in evaluation mode for the preservation comparison; its logits are exactly those of the copied baseline, up to arithmetic. The new branch can compute and initialize its normalization statistics without changing that output. Match token indices but acknowledge their different receptive-field centers: this is a learned transition, not geometric equivalence.

Choose a total budget $T\ge3$ and transition length $2\le U\le T$ before training, and require validation after the last update as well as the chosen intermediate boundaries. Keep the old stem frozen, keep all original encoder blocks, and set $a_u=u/(U-1)$ for the first $U$ successful updates, then one. The fresh stem's task gradient is zero at the initial update and proportional to $a_u$ thereafter; its weights are independently initialized so distinct channels need not evolve identically. Exclude it from optimizer and EMA parameter updates while $a_u=0$; its first active update starts fresh moments and a local bias-correction count. Do not mistake decay-induced movement for learning. Train the encoder jointly with a separately selected learning-rate multiplier, initialized from the original checkpoint, and reset all original optimizer state at conversion. The original patch stem remains fixed and outside decay. Use online weights without EMA during this transition to avoid averaging different gate phases; this is a declared variant.

Log initial prediction difference, stem feature scale, new/old parameter update norms and validation error. If increasing the gate destroys performance, slow its declared transition or fit the new stem to frozen old-token targets using mean squared error on the same transformed training images before retrying; explicitly budget that extra stage. A complete token-fitting stage freezes the old stem and encoder, trains only the new stem with a fresh optimizer, and selects its checkpoint by held-out token error with finite-value/tie rules above. Then reset moments and begin the supervised transition. At $a=1$, remove the unused patch branch; logits are preserved at that removal because its coefficient is already zero. At intermediate gates it cannot be removed. No guarantee is made about preserved predictions after training or attainable final accuracy. This proposal adds temporary double-stem cost and is not an original-paper experiment.

Override the base checkpoint selection/export for this conversion. A checkpoint after successful update $u$ stores the gate used in that update; validation uses this saved gate, not the next update's gate. Deployable candidates are finite **online** checkpoints whose saved gate is exactly one. Select their lowest validation error, breaking ties by earliest update, and export online weights/buffers with the patch branch removed. Retain earlier gated checkpoints only for diagnostics or resumption, including both stems, gate, counters and optimizer state. If none qualifies, return `no_valid_conversion`; a failed run does not become a completed conversion through an earlier checkpoint. For example, with $T=3$ and $U=3$, the gates are $0,1/2,1$. Even if the middle checkpoint scores best overall, only the last is eligible for the convolution-only result. A request for $T=3,U=5$ is rejected before allocation. A deliberately retained intermediate two-stem artifact must instead be labeled incomplete and include its gate and full inference cost.

### Treat normalization and freezing as state changes

For small or heterogeneous batches, replace each stem batch normalization with per-location layer normalization across channels, learned gain/bias, and epsilon $10^{-6}$. This concrete choice has no running buffers and is not certified as Appendix A's unspecified layer-normalization axes. Copy compatible convolution weights; initialize new norm gains/biases to one/zero, discard batch-statistic buffers, reset optimizer and EMA state, and train the changed stem plus the encoder. Initial output and gradients change immediately because the reduction axes changed. Recheck activation scales, learning rate and warmup before adding clipping. Compare with frozen pretrained batch statistics and with larger synchronized batches where available. Freezing batch-normalization parameters alone does not freeze its running statistics: set evaluation behavior as well, including after any global training-mode switch.

Appendix C lowers weight decay from $0.28$ to $0.15$ for both 72-scale models and initializes/fixes the convolutional stem from a pretrained 36-scale model. Yet the final stem projection's output must change from $1024$ to $1152$. Neither the supplied text nor an identified author implementation resolves which projection was transferred or excluded. Exact historical frozen-stem replication is therefore direction-only, pending that mapping and the frozen-buffer policy. This is a specific implementation dependency, not merely missing performance evidence.

A complete alternative copies and freezes only the six spatial convolutions and their batch-normalization parameters/buffers, which have identical shapes; creates a new $512\to1152$ pointwise projection; and trains a freshly initialized 22-block encoder and head. The frozen prefix runs in evaluation mode and receives no parameter updates; the nonzero fresh projection receives gradients on its first supervised update. Initialize it and the encoder using the declared rules; start a fresh optimizer and EMA shadow. Compare frozen-prefix versus unfrozen-prefix variants with equal tuning allocation. Use the paper's lower decay as one historically motivated candidate, not as a universal solution to spikes. Inspect loss, feature scales and per-group update norms when choosing peak rate/warmup. This alternative does not preserve the old model's output and is not a claim to reproduce its reported $13.6\%$ error.

### Rebuild the schedule when the budget changes

Changing batch size changes the number of updates per epoch and may change normalization. Linear learning-rate scaling is a published choice here, not a law. Fix the loss reduction, optimizer, actual global batch and normalization participants, then compare a bounded set of rates around the previous stable setting. Prefer decisions based on instability and update-to-weight ratios over “larger model means larger rate.” Extend warmup if the newly initialized stem or a newly unfrozen group produces disproportionate updates; monitor whether this only postpones failure.

For a shorter budget, define a new total-update count and cosine endpoint instead of truncating a long schedule at a high rate. Keep warmup below the remaining training length. Weight decay and rate interact through the accumulated shrinkage $\prod_u(1-\eta_g(u)\lambda)$ even when decay is decoupled from gradients; changing duration or group rate changes that effect. For unfreezing, declare a phase boundary, reset moments for newly trainable parameters, assign their own active-update count, and set a remaining-phase schedule. Save phase and counters. Choose new/old group multipliers from the need to learn new features versus disrupt old ones; no universal ratio is supported.

## Specific limits and candidate improvements

**Early reduction can discard target detail.** The final grid cannot encode every input distinction, and nonlinear narrowing can lose information before global attention. Reducing the last stride as above is a concrete remedy with much higher downstream cost; dense tasks may also need earlier feature outputs. Compare against a same-budget wider stem and a finer-input baseline. Reject a finer grid if the required detail metric does not justify memory, latency and training cost. The paper itself already explores alternative stems; this is customization, not established novelty.

**Overlap does not guarantee anti-aliasing or shift invariance.** Learned stride-two filters are not constrained low-pass filters, and absolute positions introduce additional sensitivity. [Zhang's anti-aliasing work](https://proceedings.mlr.press/v97/zhang19a.html) supplies a nearby existing remedy: filtering before subsampling. A concrete proposed stem variant replaces each stride-two convolution by the same learned kernel at stride one, applies its normalization and ReLU, then performs a fixed depthwise low-pass filter followed by sampling every second position. Use separable coefficients $(1,2,1)/4$, reflection padding of one position, and start sampling at index zero; require each filtered spatial dimension to exceed one. Keep stride-one layers unchanged. This changes the operation order and raises early activation/work costs; it is not numerically equivalent to the original.

~~~text
filtered_reduction(features, learned_kernel, norm):
    dense = conv(features, learned_kernel, stride=1, zero_padding=1)
    dense = relu(norm(dense))
    smooth = depthwise_separable_filter(dense, [1, 2, 1] / 4,
                                        reflection_padding=1)
    return smooth[:, even_rows, even_columns, :]
~~~

The filter has no learnable parameters; gradients pass through it to all preceding trainable operations. Copy kernels if converting, reset running statistics and optimizer state, and recalibrate through training; changed normalization now sees a denser grid. Use the original rate as a candidate and retune if activation/update scales shift. Measure both classification quality and prediction change under defined one-pixel shifts, including how borders and position embeddings are handled. Filtering can erase fine discriminative signals and cannot ensure invariance of the full encoder. Reject it if fine-detail quality or total cost worsens despite improved shift consistency. The mechanism is established elsewhere; benefit for this exact stem is a proposal, not a reproduced fact or a novelty claim.

**Normalization depends on the deployment population.** Batch statistics can drift across sensors or small batches; the concrete layer-normalization conversion above avoids that dependency but changes the function and may reduce quality. Evaluate frozen-statistic and converted variants under the intended batch and preprocessing contract, not only training-batch accuracy. No amount of extra parameter freezing repairs incorrectly updated running buffers.

**The stem does not remove global-attention scaling or large-model instability.** Finer grids still incur quadratic attention matrices; very wide encoders still need suitable initialization and training. The 72-scale appendix is a direct counterexample to an unconditional stability claim. Replacing attention or designing a new state-space encoder would require a separate method reconstruction and is excluded here; the actionable changes in scope are grid budgeting, norm selection, prefix reuse and optimizer/schedule coupling. Missing controlled experiments limit certainty about benefit but are not themselves these operational limitations.

## Remaining gaps and sources

The supplied paper [version record](https://arxiv.org/abs/2106.14881) and [NeurIPS publication page](https://proceedings.neurips.cc/paper_files/paper/2021/hash/ff1418e8cc993fe8abcfe3ce2003e5c5-Abstract.html) establish identity. The full local supplied PDF is the primary evidence for all numbered figures, tables and historical settings above. External decisions use only the primary sources linked at the relevant claims and scoped reuse of maintained ViT/RegNet reports.

No author implementation was identified through the paper, author/publication pages and targeted code search. Unofficial implementations were not treated as historical authority. Exact initialization, batch-normalization axes/synchronization and running-statistic conventions, EMA decay/buffers, augmentation switching, sampling density, checkpoint selection and the 72-scale projection transfer remain partly unspecified. Explicit tutorial choices close ordinary construction dependencies; only exact historical large-model transfer remains partial. No pretrained checkpoint or training data was downloaded. The report does not establish measured accuracy, speed, robustness or implementation success.

## Review status

Document acceptance does not establish implementation success, reproduced scores or measured benefit.
