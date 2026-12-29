# MaxViT: implementing local and dispersed attention in a convolutional hierarchy

## Conclusion and scope

MaxViT combines local convolution, attention within contiguous windows, and attention over regularly spaced positions. Its useful engineering contribution is the repeated combination: every resolution stage can mix local detail with information sampled across the image. It does not replace attention with a linear approximation. Each group still uses ordinary softmax attention; small groups make the computation manageable.

Use it when inputs have a meaningful spatial grid, both nearby detail and distant relationships matter, and the deployment system can afford convolution, two attention operations and two feedforward branches per block. The main decisions are group geometry, stage allocation, normalization and training budget. A claim of linear cost requires fixed group sizes. The released higher-resolution configurations enlarge those groups, so they do not follow that fixed-group scaling experiment.

This report reconstructs the backbone and a complete supervised classifier, then teaches resolution transfer, branch removal, depth changes, normalization changes and a pooled-context extension. It also covers the aesthetic-score objective and the changed generator block. Exact historical detection and generative systems are bounded integration cases, not claimed reproductions. No model execution, training or measured benefit was obtained here.

P1 is the supplied 31-page manuscript, **arXiv:2204.01697v4, 9 September 2022**, including Appendices A–C and references. Publication was ECCV 2022. Its SHA-256 is 766d02f577744ae7c2f9361ccf200b406b59b48cb4f62bfd16deb0ff151964ff. Page references refer to this file. C1 is the official TensorFlow release at commit 70a470723b810f9eb05b2aa935cf75db8290c69e, committed in June 2023. It resolves operator details but is not proof of the exact program behind every 2022 result. Sources were inspected on 2026-11-10.

## Method coverage

| Component | Treatment |
| --- | --- |
| Stem, mobile inverted bottleneck convolution (MBConv), channel gate and stage transitions | Complete operations, shapes, normalization and residual paths. |
| Block and grid attention | Explicit coordinate maps, inverse maps, relative bias, numerical conventions and an error-revealing example. |
| Classifier and supervised learning | Initialization, loss, optimizer, running state, validation, selection and final outputs. |
| Structural customization | Weight reuse, initial gradients, training adjustments and diagnostic comparisons. |
| Published transfers | Aesthetic-score distribution and dense-feature interface; generator-specific reversal, normalization and conditioning, with unresolved historical dependencies named. |
| Limitations and improvement | Fixed sparse routes, information discarded by downsampling, and actual device cost; an implementable pooled-context branch. |

The inherited Cascade Mask R-CNN internals, all augmentation variants, private JFT data and the exact historical GAN discriminator are outside this backbone study. Omitting them does not omit a MaxViT attention operation. The generator's missing group/conditioning configuration does limit reconstruction of its reported score and is kept visible below.

## Construction and development

The nearest architectural foundations are already documented in the maintained [CoAtNet](coatnet-2021-convolution-attention.md), [Swin](swin-2021-shifted-windows.md) and [Early Convolutions](early-convolutions-2021-vision-transformer-stems.md) reports. CoAtNet combines early MBConv stages with later global relative attention. Swin uses a hierarchy of local attention and changes window boundaries between blocks. Early Convolutions studies the effect of gradually processing images before the encoder. These support different decisions; none establishes that every MaxViT component is necessary.

MaxViT puts MBConv, block attention and grid attention **in every block**, including the fine-resolution stages. Its grid operation regroups existing positions; it does not average them, predict offsets or cyclically shift the image. Two independent feedforward networks follow the two attention operations. The residual and normalization order matters as much as the choice of groups. P1 Sections 2–3 and Appendix A.1 describe this combination.

Local and dispersed mixing were not new in isolation. [HiT, Sections 3.2–3.3 and Figure 2](https://arxiv.org/pdf/2106.07631), already split heads between regional and dilated attention in parallel and conditioned generator features on projected latent memory. MaxViT instead uses sequential attention branches with their own feedforward transformations and adds MBConv throughout a recognition hierarchy. [MAXIM](https://arxiv.org/abs/2201.02973v2) also uses local/global multi-axis processing, with multilayer perceptrons for image restoration. This history supports attributing MaxViT to a particular combination and allocation of computation, not to the invention of all sparse global interaction.

Two later alternatives sharpen the engineering interpretation. [BiFormer, Section 3.2](https://www.cs.cityu.edu.hk/~rynson/papers/cvpr23a.pdf), chooses relevant regions using coarse content similarity, then gathers their tokens for attention. It addresses content-independent routes, but introduces routing and gather work; it is not a free replacement with the same fixed-linear guarantee. [FasterViT, Sections 3 and 4](https://arxiv.org/html/2306.06189v2), exchanges global information through pooled carrier tokens. Its throughput comparisons use A100 hardware and batch size 128, unlike P1's V100 and batch size 16. These works motivate routing and latency comparisons; their results do not identify the cause of the original MaxViT gains.

## What the diagrams establish

All eight P1 figures were viewed as rendered pages. Equations, algorithm text and consequential table cells were checked against them.

| Location | Observation and engineering consequence |
| --- | --- |
| Figure 1, page 2 | Accuracy versus computation at one resolution and versus parameters across resolutions are different comparisons. Neither panel isolates a component or provides repeated-run uncertainty. |
| Figures 2–3, pages 5–6 | Contiguous and dispersed attention use different partitions. The block orders convolution, block attention and grid attention, with separate residual additions and feedforward branches. The stage hierarchy reduces resolution four times after the stem. |
| Figure 4, page 10 | The large-data scaling panels distinguish ImageNet-21K and JFT pretraining. Different data and resolutions cannot be pooled into one architectural effect. |
| Figure 5, page 14 | Depth layouts are compared over model size; a favorable allocation is not a universal optimal depth ratio. |
| Figure 6 and Algorithm 1, page 17 | Multi-axis attention differs from row/column axial attention. The algorithm is schematic: its attention function is a placeholder and inverse reshaping must retain the original dimensions. |
| Figure 7, page 19 | The generator adds latent cross-attention, reverses the main order to grid, block, convolution, replaces layer normalization with batch normalization, and upsamples. Five displayed resolutions run from $8$ to $128$ pixels. |
| Figure 8, page 22 | Selected generated images show examples, not a diversity estimate or a controlled architecture comparison. |

In Figure 6, “global” means positions distributed across the feature map. It does not mean a query directly attends to every position. Moreover, MBConv's squeeze-and-excitation gate already aggregates the whole map into channel statistics. Distinguish that global dependence from detailed position-to-position attention.

## Evidence and possible causes

The cleanest question is whether the dispersed grouping helps relative to an equally sized local grouping.

| P1 evidence | Supported decision and competing explanation |
| --- | --- |
| Table 7, page 13: replacing grid attention with block attention at stages one, two or three reduces top-1 by $0.13$, $0.22$ or $0.23$ percentage points. | Retaining dispersed mixing is reasonable under this recipe. This preserves parameters and nominal work more closely than deleting the branch. There are no uncertainty intervals proving the small differences stable. |
| Table 9, page 13: deleting MBConv lowers accuracy. | Local processing helps this configuration, but deletion also removes parameters and work. Stage three has five blocks in the Tiny model, while the other stages have two, so stagewise drops are not directly comparable. |
| Table 8, page 13: convolution–block–grid gives $83.62\%$, convolution–grid–block $83.54\%$. | The small order difference is not a general law. Keeping downsampling first while permuting operators changes the transition path too. The generator favors another order. |
| Table 10, page 13, with discussion on pages 13–14: sequential mixing gives $83.62\%$ versus $82.64\%$ for parallel mixing, despite the latter having more parameters and work. | Sequential composition is useful here. The parallel learning rate was separately searched and set to $10^{-3}$ versus $3\times10^{-3}$; this is neither a pure unchanged-recipe comparison nor an exhaustive optimum comparison. |
| Tables 2 and 13: Tiny at $224\times224$ reports $83.62\%$, about 31 million parameters, 5.6 billion operations and 349.6 images/second. | A usable historical operating point, not a performance promise. Throughput is forward inference on a V100 at batch size 16. Training, small-batch inference and memory traffic are different costs. |

Convolution, stage allocation, extra nonlinear transformations, relative bias and optimization compatibility are competing contributors to the complete model's advantage. Deleting a component cannot isolate its information role from lost capacity. The claimed absence of positional encoding means no separate absolute-position embedding in the recognition backbone; learned relative-position bias remains.

P1 Table 4 reports Tiny detection and mask average precision of $52.1$ and $44.6$ on COCO, using $896\times896$ inputs and ImageNet-1K pretraining. Many comparison rows use $1280\times800$ and different complete systems. Table 5's aesthetic correlations compare both architecture and resolution. Table 6's generator Fréchet Inception Distance of $30.77$ versus HiT's $30.83$ is a small difference without uncertainty, using 50,000 generated images; the parameter counts also differ.

Preserve source conflicts rather than silently repairing them. Table 13 lists Large at resolution 384 as $84.40\%$, whereas Table 2 and C1's checkpoint table list $86.40\%$. The abstract's $86.5\%$ differs from the $86.70\%$ Large-512 result in Tables 2/13. Tables 6 and 8 disagree on the generator Inception Score, $22.58$ versus $22.68$. These cells are not used for a fine-grained ranking here. The useful component comparisons above do not depend on resolving them.

For a new domain, compare original structure/original recipe, changed structure/original recipe, changed structure/targeted retuning, and original structure/equal retuning allowance. Fix data, evaluation, selection and total search budget. Inspect training loss, validation, update magnitudes and latency separately. Recovery after retuning suggests recipe sensitivity; it does not uniquely identify a causal mechanism.

## Implement the method

### 1. Establish image, feature and normalization contracts

Use channel-last tensors $X\in\mathbb R^{B\times H\times W\times C}$, with batch size $B$ and positive spatial dimensions. The baseline takes finite red–green–blue images of size $224\times224$. For all four stages, both dimensions must be divisible by the declared block side $P$ and grid side $G$ **after downsampling**. With $P=G=7$ throughout and the stated strides, input dimensions divisible by $224$ are a sufficient condition. Reject incompatible dimensions before reshaping. There is no implicit attention padding in this tutorial or in C1's partition functions.

For a concrete training variant, decode pixels to $[0,1]$, resize to the chosen rectangle with bilinear interpolation and fixed half-pixel sampling, optionally flip horizontally with probability one half, then normalize to $[-1,1]$. At evaluation use the same deterministic resize without flipping. Save the transform and label ordering. This explicit variant omits historical random-crop/RandAugment details and does not claim their accuracy. C1's nonlegacy evaluation also normalizes to $[-1,1]$; its legacy option uses different channel statistics. Check the checkpoint's preprocessing rather than guessing from the model name.

Layer normalization (LN) computes mean and population variance over channels at each position, then applies learned gain/bias with epsilon $10^{-5}$. Batch normalization (BN) pools examples and spatial locations per channel. The tutorial synchronizes over all workers: sum the actual participant counts and values, compute the global mean, then sum squared deviations from that mean and divide by the global count. The collective operations participate in differentiation. Unequal local batch sizes require count weighting, not averaging worker means. Use epsilon $10^{-3}$ and running updates $m'=0.99m+0.01\mu$, $v'=0.99v+0.01\sigma^2$. Initialize running mean/variance to zero/one and gain/bias to one/zero. Evaluation uses frozen running statistics. This states population-variance semantics explicitly; it does not assume every library's running-variance convention is identical. Microbatch gradient accumulation does not recreate large-batch BN.

Convolutions use cross-correlation, not flipped kernels. Match TensorFlow SAME padding: output size is $\lceil n/s\rceil$, total padding is $\max((\lceil n/s\rceil-1)s+k-n,0)$, with the smaller half before and larger half after. At even input size, a stride-two kernel-three operation therefore pads asymmetrically. Replacing it with symmetric padding can shift feature centers despite equal output sizes.

### 2. Build the stem, convolution and hierarchy

The stem is a kernel-three stride-two convolution, BN, Gaussian Error Linear Unit (GELU), then a kernel-three stride-one convolution. There is no second stem BN/activation in C1. Both stem convolutions have bias.

For an MBConv with output width $C_o$ and stride $s$, expand to $4C_o$ channels, not automatically four times its input width. Pointwise means a kernel-one convolution; depthwise means one spatial kernel per channel. Squeeze-and-excitation (SE) averages the expanded features spatially, maps them to $\max(1,\lfloor C_o/4\rfloor)$ channels with a biased linear layer and swish activation, then back to $4C_o$ with a biased linear layer and sigmoid. Broadcast the resulting gate over positions and multiply. C1's SE bottleneck is relative to the **output** width.

~~~text
mbconv(X, output_width, stride, state):
    shortcut = average_pool(X, kernel=stride, stride=stride, SAME) if stride > 1 else X
    if input_width differs from output_width:
        shortcut = biased_pointwise_projection(shortcut, output_width)
    U = BN(X, state)
    U = GELU(BN(pointwise_without_bias(U, 4 * output_width), state))
    U = GELU(BN(depthwise_3x3_without_bias(U, stride, SAME), state))
    a = spatial_mean(U)
    a = swish(linear(a, max(1, floor(output_width / 4))))
    gate = sigmoid(linear(a, 4 * output_width))
    U = biased_pointwise_projection(U * broadcast(gate), output_width)
    return shortcut + stochastic_depth(U)
~~~

Swish is $x\,\operatorname{sigmoid}(x)$. Use the tanh GELU approximation consistently with C1, or record a deliberate replacement. Each stochastic-depth application draws one Bernoulli mask per **original image**, shared across its positions/channels, and divides surviving residuals by their survival probability. Draw independently for separate residual additions. In evaluation the residual is unchanged. Apply attention-branch stochastic depth after restoring the original image layout, not independently to partitioned windows.

Each stage's first block uses stride two in MBConv's depthwise convolution. Subsequent blocks use stride one. All four stages use the complete block:

~~~text
partition_attention(X,mode,L,params):
    H,W = spatial_shape(X); require H%L==0 and W%L==0
    for a in range(H/L): for b in range(W/L):
        coord(u,v) = (a*L+u,b*L+v) if mode==block else (u*(H/L)+a,v*(W/L)+b)
        tokens[u*L+v] = X[coord(u,v)] for u,v in the L by L square
        Q,K,V = split_heads(params.q(tokens)),split_heads(params.k(tokens)),split_heads(params.v(tokens))
        for head h and query i=(u,v):
            s[j] = dot(Q[h,i],K[h,j])/sqrt(head_width) + params.bias[h,j.row-u+L-1,j.col-v+L-1]
            out[h,i] = softmax(s,axis=key) @ V[h]
        for u,v: result[coord(u,v)] = params.out(concat_heads(out[:,u*L+v]))
    return result

maxvit_block(X, stage_width, stride):
    X = mbconv(X, stage_width, stride)
    U = partition_attention(LN_block(X),block,P,block_attention_parameters)
    X = X + stochastic_depth(U)
    X = X + stochastic_depth(FFN_block(LN_block_ffn(X)))
    U = partition_attention(LN_grid(X),grid,G,grid_attention_parameters)
    X = X + stochastic_depth(U)
    X = X + stochastic_depth(FFN_grid(LN_grid_ffn(X)))
    return X
~~~

Every LN, projection, relative table and feedforward network belongs to its own block/branch; there is no sharing between block and grid attention. A feedforward network is a biased linear map from $C$ to $4C$, GELU, then a biased linear map back to $C$. Baseline attention/FFN dropout is disabled in this tutorial. Stochastic depth remains a separate choice.

| Model | Two stem widths | Stage widths | Stage block counts |
| --- | --- | --- | --- |
| Tiny | $64,64$ | $64,128,256,512$ | $2,2,5,2$ |
| Small | $64,64$ | $96,192,384,768$ | $2,2,5,2$ |
| Base | $64,64$ | $96,192,384,768$ | $2,6,14,2$ |
| Large | $128,128$ | $128,256,512,1024$ | $2,6,14,2$ |
| Extra Large | $192,192$ | $192,384,768,1536$ | $2,6,14,2$ |

For Tiny, spatial sizes are $224\to112\to56\to28\to14\to7$. The stem is followed by stages at input strides $4,8,16,32$. Use head width $d=32$ and head count $C/d$; require exact divisibility. “32” is not a fixed number of heads.

### 3. Implement partitions and relative attention

For block attention, let $(a,b)$ index a contiguous block and $(u,v)$ its internal position. For grid attention, $(a,b)$ instead indexes an offset within a coarse cell:

$$
\begin{aligned}
Z^{\mathrm{block}}_{a,b,u,v,c}&=X_{aP+u,\ bP+v,\ c},&
0\le u,v<P,\\
Z^{\mathrm{grid}}_{a,b,u,v,c}&=X_{u(H/G)+a,\ v(W/G)+b,\ c},&
0\le u,v<G.
\end{aligned}
$$

Batch indices are omitted in this equation only. Block offsets range over $H/P,W/P$; grid offsets range over $H/G,W/G$. Thus each block group has $P^2$ tokens and each grid group has $G^2$ tokens. Flatten groups into the batch dimension and their internal coordinates in row-major order. Inverse assignment uses the same coordinate equation and the saved original $B,H,W,C$; every position is written exactly once. No sum, averaging or spatial interpolation belongs in the inverse.

Within one group of side $L$, project its $L^2$ tokens independently to queries, keys and values, each with $C$ channels. Split into heads. For head $h$, use a learned bias table $T_h$ of shape $(2L-1)\times(2L-1)$:

$$
A_{ij}^{h}
=\operatorname{softmax}_{j}\left(
\frac{(q_i^h)^\top k_j^h}{\sqrt d}
+T_h[u_j-u_i+L-1,\ v_j-v_i+L-1]
\right),\qquad
o_i=W_o\operatorname{concat}_{h}\left(\sum_j A_{ij}^{h}v_j^h\right)+b_o.
$$

The offset sign here is **key minus query**, matching C1's lookup. A reversed sign with a correspondingly flipped learned table can represent the same function, but reversing only the indexing corrupts transferred weights. Grid bias describes distances in the sampled group, not actual pixel displacement. That physical displacement changes when $H/G$ or $W/G$ changes.

Use biased query/key/value/output projections. Compute logits and rowwise softmax in float32 with maximum subtraction; cast only as needed for value multiplication. Reject nonfinite logits before softmax. No causal or shift mask is needed because each partition contains only valid image tokens. Cache integer offset indices, but gather from the current trainable table each forward pass so gradients reach it. Inverse partitions and gathers are differentiable permutations/index operations; do not detach features.

An analytical example catches a common error. For $H=W=8$, $P=G=2$, a block at offset $(0,0)$ reads $(0,0),(0,1),(1,0),(1,1)$. Grid offset $(0,0)$ reads $(0,0),(0,4),(4,0),(4,4)$. Grid offset $(1,0)$ reads rows $1,5$, not $0,2,4,6$. Calling the stride “grid size” confuses the number of attended positions with their spacing. In the first stage of Tiny, $H=W=56$ and $G=7$ yield 64 groups of 49 tokens, not 49 groups of 64.

Sparse attention alone does not guarantee dense reach after one pair of operations. With $H=W=16$ and $P=G=2$, an output at $(0,0)$ can receive, through block-then-grid attention, rows $0,1,8,9$ and corresponding column combinations. Other rows are absent from those two attention routes. MBConv expands local support, and SE's pooled gate supplies global channel dependence; neither statement turns these attention matrices into full all-pairs attention. This is a symbolic trace, not an executed experiment.

### 4. Finish prediction and initialize the model

~~~text
X = GELU(BN(conv3(images,64,stride=2,SAME))); X = conv3(X,64,stride=1,SAME)
for width,count in [(64,2),(128,2),(256,5),(512,2)]:   # Tiny, separate parameters per block
    for j in range(count): X=maxvit_block(X,width,2 if j==0 else 1)
logits = classifier(tanh(dense(layer_norm(mean(X,axes=[height,width])))))
return softmax(logits,axis=class),first_argmax(logits,axis=class)
~~~

Average the last stage over spatial dimensions, apply final LN to the pooled vector, then a biased dense layer of the same width, tanh, and a biased dense classifier with $K$ logits. This is C1's default head. Pooling **before** LN differs from normalizing every token before pooling. Return class probabilities from softmax and the highest-probability label; break exact ties by the smallest saved class index. These probabilities are not automatically calibrated across datasets or checkpoints.

For the source-aligned baseline, initialize convolution/dense weights and relative tables independently from a zero-mean normal distribution with standard deviation $0.02$, biases to zero, and normalization as above. The final dense and tanh head are trainable. Initialize Adam moments to zero. This follows C1's model initialization; optimizer constants not recovered from the paper are declared tutorial choices below. Do not silently import a different library's fan-in initialization and claim exact equivalence.

For $D$ total MaxViT blocks numbered $b=0,\ldots,D-1$, C1 sets survival probability $1-rb/D$ for all five residual additions of block $b$, where $r$ is the configured terminal drop rate. The final block is slightly below $r$ in drop probability; replacing the denominator by $D-1$ changes that schedule. Tiny/Small/Base/Large use published rates $0.2/0.3/0.4/0.6$ for ImageNet-1K.

### 5. Connect data, gradients, persistent state and selection

For a single class label, use a smoothed target $q=(1-\epsilon_y)\operatorname{onehot}(y)+\epsilon_y/K$ with published $\epsilon_y=0.1$. Optional mixup draws $\lambda\sim\operatorname{Beta}(0.8,0.8)$ and a random batch permutation, then combines both images and targets with that same coefficient. Read donors from the immutable original batch. Train the model end to end through mean cross-entropy:

$$
\mathcal L=-\frac1B\sum_{b=1}^B\sum_{k=1}^K q_{bk}\log\operatorname{softmax}(\ell_b)_k.
$$

Use stable log-softmax. A gradient path does not imply every parameter receives a nonzero gradient: for example, adding the same key-projection bias to all keys adds a constant to each query's logits and cancels under softmax. An empty batch, nonfinite input, negative target probability or target not summing to one is rejected before the forward pass. Save train/validation/test identities and keep selection separate from the test set. Require a nonempty validation set, at least two classes, valid class indices and a positive training budget. Group sides and widths must be positive integers and stochastic-depth survival probabilities must lie in $(0,1]$. Large-source sigmoid supervision in Table 12 is a different objective and label contract; do not use this softmax formula for multi-label JFT examples.

The published ImageNet-1K recipe is 300 epochs, global batch 4096, AdamW, peak learning rate $3\times10^{-3}$, minimum $10^{-5}$, 10,000 warmup steps, cosine decay, weight decay $0.05$, gradient clipping at one, mixup and RandAugment. Higher-resolution fine-tuning uses 30 epochs, batch 512, constant $5\times10^{-5}$, weight decay $10^{-8}$ and exponential moving average (EMA) decay $0.9999$. P1 lists no EMA during pretraining; C1's ImageNet configuration sets $0.9999$. Choose and record one policy rather than merging them. The tutorial uses no EMA for initial training.

For an implementable optimizer, declare Adam coefficients $(\beta_1,\beta_2)=(0.9,0.999)$ and denominator epsilon $10^{-8}$ as tutorial choices. Sum gradients of per-example loss numerators across workers and divide by the global example count; do not average unequal local batch means. Unscale mixed-precision gradients if used, and clip their global Euclidean norm at one. For the resulting gradient $g_t$ at successful update $t$, use elementwise recurrences

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad
v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,\qquad
\widehat m_t=\frac{m_t}{1-\beta_1^t},\quad
\widehat v_t=\frac{v_t}{1-\beta_2^t}.
$$

Then apply

$$
\theta'=\theta-\eta_t\frac{\widehat m_t}{\sqrt{\widehat v_t}+10^{-8}}-\eta_t\lambda_{\mathrm{wd}}\theta .
$$

Decay convolution/dense weights; exclude all biases, normalization gains and **relative-position tables**. C1's exclusion expression matches names containing “bias,” including its relative table name. This is the source-aligned configuration policy, not proof of every historical run. Apply decay to the pre-update parameter; zero loss gradient does not prevent a decayed weight from changing.

With chosen update budget $T$ and integer warmup count $0\le W<T$, use $\eta_t=\eta_{\mathrm{peak}}t/W$ for $1\le t\le W$. For $T-W>1$, set $u=(t-W-1)/(T-W-1)$ after warmup and use $\eta_t=\eta_{\min}+(\eta_{\mathrm{peak}}-\eta_{\min})(1+\cos(\pi u))/2$. If there is only one post-warmup update, use $\eta_{\min}$ there. Require $0\le\eta_{\min}\le\eta_{\mathrm{peak}}$ and a positive peak. Each parameter group's fixed positive multiplier applies to this schedule. For a smaller budget, select a smaller $W$ on validation; do not let historical warmup consume the run.

~~~text
initialize parameters, BN buffers, Adam moments, update_count = 0
best = none
for each scheduled training batch until the declared update or epoch budget ends:
    save RNG position; create provisional BN buffers
    apply declared training transform and optional mixup
    compute logits, loss, gradients; reduce and clip gradients
    if loss, gradients, buffers, proposed parameters/moments or proposed EMA are nonfinite:
        discard the entire proposed update and provisional BN buffers
        record failure; stop this candidate and retain any earlier valid best checkpoint
    else:
        commit parameters, moments, BN buffers; increment update_count
        update EMA parameters if that declared policy is enabled
    at declared validation intervals, including the final valid update:
        disable all stochastic branches and use frozen BN statistics
        evaluate every validation example once without mixup
        reject a candidate evaluation with nonfinite predictions or metrics
        save state if top-1 improves; on ties retain the earlier checkpoint
return best valid checkpoint plus configuration, class map, preprocessing and validation record
if no valid validation checkpoint exists: return "no selected model", not initialization
~~~

Checkpoint the raw parameters, BN statistics, optimizer moments, successful-update count, data cursor and random-number state for resumption. If EMA is enabled, also save its parameters and update count. In recomputation for memory savings, reuse stochastic masks and do not update BN statistics twice. A failed candidate consumes its attempted data/computation budget; it does not silently retry forever.

If EMA is used, initialize its parameters as a copy of the initial model and propose $\bar\theta'=\rho\bar\theta+(1-\rho)\theta'$ with declared $0\le\rho<1$. Check these proposed values together with the optimizer state before committing; advance the EMA count only on a successful update. Before validating an EMA candidate, copy its parameters into a separate evaluation model and reset that copy's BN buffers to zero/one. Make one forward pass over a fixed nonempty **training** subset in saved order and saved batch partitions, using batch moments and the stated $0.99/0.01$ running updates, without gradients or stochastic depth. Freeze and check the resulting buffers, then evaluate. These are sequential running estimates, not exact whole-dataset moments. Save them with the selected EMA parameters, leaving raw-training buffers unchanged. This is an explicit tutorial policy, not a recovered historical convention. Never let validation images update statistics. A frozen backbone freezes its BN buffers too unless recalibration is deliberately requested.

## Use and adapt the method

### Resolution, shape and pretrained transfer

There are two distinct geometry changes. Keeping $P,G$ fixed preserves group-token counts and changes grid spacing. Enlarging groups changes neighborhoods and the **effective bias array**, but need not enlarge its underlying trainable table. C1 uses $P=G=12$ at input 384 and $P=G=16$ at 512, versus seven at 224. With its scale-ratio setting, it keeps a trainable $13\times13$ table per head and interpolates the effective bias to $23\times23$ or $31\times31$. The last stage remains one full-feature-map attention group. Merely changing the input tensor while retaining seven fails divisibility at these resolutions.

For a concrete transfer, copy stem, MBConv, attention projections, feedforward layers, normalization parameters and buffers when shapes agree. Retain each old relative table as the trainable parameter. At **every forward pass**, bilinearly interpolate it to side $2L'-1$ before the offset lookup. The tutorial aligns interpolation endpoints: destination index $i$ maps to $i(n_{\mathrm{old}}-1)/(n_{\mathrm{new}}-1)$, and a single-entry axis maps to the old center. Blend the bracketing entries along both axes. This preserves the centered offset, but is a declared numerical convention rather than a claim to reproduce TensorFlow's resize defaults.

The gradient of an effective bias entry is distributed back to coarse-table entries by those same interpolation weights; the coarse table remains the only stored learned state. Cache interpolation indices/weights, never detached interpolated values during training. A different valid variant materializes that interpolation once as a new larger trainable table. It agrees initially only under the same interpolation convention, then learns entries independently, with more positional degrees of freedom and larger optimizer state. Label this expanded-table variant explicitly and compare it under equal tuning budgets. In either transfer, this tutorial starts a new optimizer and zeroes all moments; it does not invent a moment interpolation. Both table parameterizations remain excluded from weight decay.

If the class vocabulary changes, replace the final classifier with independent normal-$0.02$ weights and zero bias. If it does not, retain it. C1's fine-tuning configuration names a mode that excludes the classifier; this tutorial's same-label retention is a deliberate alternative.

No immediate function preservation is promised: groups, physical distances, image sampling and possibly labels changed. Nonzero new classifier weights allow gradients into both head and backbone at the first backward pass. Start with the published fine-tuning recipe only for a comparable transfer; otherwise compare a smaller backbone rate against a shared rate with equal budget. Recheck the peak rate, BN statistics and duration before adding stronger regularization. Use warmup when early updates destabilize, not because every resolution change requires it. A small rate can hide an unsuitable interpolation or normalization choice.

For arbitrary rectangles, this report supplies an explicit **resampling** route, not incomplete masked padding. With fixed seven-sized groups, choose positive target dimensions divisible by 224 and resize both image and any dense labels consistently; use nearest-neighbor sampling for categorical labels. Record the coordinate transform and invert it on dense output logits before taking labels. This can distort aspect ratio and erase details. Choose compatible aspect-ratio buckets when that distortion is unacceptable. A native unresampled padded implementation additionally needs consistent validity handling in attention, convolution, SE pooling, BN, loss and stage transitions; adding only an attention mask does not provide that behavior.

### Remove, reorder or relocate branches

To test the role of grid routing at fixed nominal work, replace each selected grid partition/inverse with the block mapping while retaining its projections, relative table, LN and feedforward network when $P=G$. The initial function changes because token identities change; no parameter reset can generally undo that. Compare against removing the complete grid attention plus its following feedforward residual. The removal variant deletes their parameters and optimizer state, while preserving the MBConv transition and remaining branches.

Do not remove the first MBConv of a stage and leave attention at the old resolution/width. Either retain its shortcut pool/projection as the explicit transition, or redesign the full stage contract. That simplified transition loses learned local filtering and SE, even if shapes match. Same-width, stride-one MBConv removal becomes the identity at that location, but is not equivalent to the pretrained MBConv.

Copy retained weights and BN buffers, reset optimizer moments for a newly assembled fine-tuning run, and declare whether existing stochastic-depth probabilities are preserved or reassigned. Initially use the unchanged recipe as a diagnostic, then prioritize learning rate, warmup and BN recalibration. Keep total optimizer steps explicit. Measure early activation/update changes and final validation at equal cost. Loss of trainability, lower capacity and altered routes are different hypotheses.

The paper's classification ordering is a supported starting point. Swapping the block-attention/feedforward pair with the grid-attention/feedforward pair **after MBConv** preserves their shape contracts and reuses their projections; no new projection is required. Composition still changes the function. Moving attention across a downsampling or width-changing MBConv instead requires an explicit transition decision. Concatenating two $C$-wide paths creates $2C$ channels and needs either a declared projection back to $C$ or a downstream-width redesign. These are three different changes.

### Change depth and width

For fewer blocks, remove complete stride-one blocks and keep every stage transition. Save the exact retained indices; “keep half the layers” is not a weight mapping. Surviving weights are usable but their input distributions change. Prioritize a smaller backbone rate, refreshed BN statistics and a schedule fitted to the new budget; compare removal at different stages because their resolutions and repeat counts differ.

For extra same-width stride-one blocks, a useful proposed conversion is to initialize the new MBConv shrink projection, both attention output projections and both feedforward output projections to zero, including their biases. Initialize all internal projections independently as above; use independent parameters for each new block. All five new residuals are then zero, so each inserted block is initially an identity for finite inputs. Keep existing blocks' stochastic-depth probabilities unchanged. This preserves the old evaluation function at conversion, and the training function for matching old random draws; new BN buffers can still accumulate statistics.

On the first backward pass, the new exit weights generally receive gradients, but earlier weights in each zero-exit branch receive zero gradients. After an exit becomes nonzero, the internal weights can learn. A dropped residual gets no gradient on that occurrence, so use nonzero survival probability. Do not also zero every internal layer or introduce a second closed gate. Independent random internals prevent identical new blocks from being forced into identical features. Newly trainable BN gains can be held at their initialization for the first diagnostic run; whether frozen or trainable, their buffers need an explicit policy.

Use separate new/old parameter groups if needed, but select their rate ratio from a small validation-budgeted comparison, including a shared-rate control. Warm up the new branches if their exits grow abruptly; monitor residual-to-shortcut norms and actual parameter updates. Recompute the schedule for the new number of updates. Initial identity does not guarantee matching later optimization or final accuracy.

Changing width is more invasive: all pointwise projections, normalization vectors, relative-bias head counts and the classifier may change. A complete baseline is to rebuild the requested stage widths as positive multiples of 32 and initialize them afresh, retaining only earlier stages whose contracts remain identical. At the first changed stage use the ordinary channel-changing MBConv and newly initialized downstream layers. This is architecture reuse with partial prefix transfer, not arbitrary checkpoint slicing. Initially freeze the reused prefix and its BN buffers, train the new suffix, then compare joint fine-tuning with a smaller prefix rate. Retuning initialization scale, learning rate and training length is necessary to assess the narrower model fairly; preserving head width alone is not a hyperparameter-transfer theorem.

### Change normalization for small batches

For batches too small for stable BN, an implementable alternative replaces every convolutional BN by per-position channel LN, copying gain/bias where their lengths match and discarding running moments. Keep attention LN unchanged. This is not function-preserving: the normalized participants changed. Initialize no extra gates, allow gradients through the new statistics, and restart optimizer moments. Compare unchanged BN with frozen pretrained statistics, recalibrated BN, and the LN replacement under equal tuning effort. Inspect train/evaluation discrepancy and update norms before assuming lower learning rate solves the issue. Do not claim C1's TPU cross-replica behavior from local microbatches.

### Cross-scenario outputs and boundaries

For image classification in another domain, preserve grid adjacency only when it has meaning. For an offline spectrogram classifier, map time and frequency to the two spatial axes. For changed input channels, initialize a new first convolution with normal-$0.02$ weights and zero bias; retain later weights only where shapes agree. Replace the classifier for the new labels. Fit input-channel mean and positive standard deviation on the training set, save them, and use that standardization instead of RGB scaling; reject a zero-variance channel or explicitly remove it before defining the model. Recalibrate BN on training inputs and compare a shared rate with smaller rates for retained layers. Both new stem and head have nonzero weights, so the first loss can propagate through the retained backbone; no initial function preservation is claimed. Use domain-valid augmentations: a horizontal flip reverses time and may change labels. Rectangular groups replace the two sides in the coordinate maps independently and use rectangular relative tables, retaining the same interpolation/parameterization choice described above.

The backbone is not a causal sequence model. Grid attention, spatial BN, centered convolution and SE pooling can all expose future positions. Adding a triangular attention mask alone does not make it suitable for streaming prediction.

For dense prediction, export stages two, three and four at strides $8,16,32$, as P1 Appendix A.2 does for a feature pyramid. The interface includes channel widths and SAME-padding alignment. A simple proposed semantic-segmentation head projects each map with its own biased kernel-one layer to the class count, bilinearly resizes logits to the declared input grid with half-pixel sampling, and averages the three maps. Optimize per-pixel cross-entropy over valid labeled pixels, globally summed and divided by their count; reject a batch with no valid labels. Gradients reach all three projections and the backbone. Initialize projections independently with normal-$0.02$ weights and zero biases; use the same copied-backbone/new-head rate comparison and BN policy as classification transfer. At inference undo the image transform on logits, then take class argmax with the smallest class index winning ties. For selection, accumulate a confusion matrix over all valid validation pixels, compute each class's intersection divided by union, and average over classes with positive union. If none has positive union, there is no valid candidate metric. Retain earlier ties. This is a complete simple transfer baseline, not the paper's inherited detector or its reported score.

For aesthetics, retain the pooled backbone and replace the classification head by a biased ten-output layer and softmax. Normalize each nonempty human-rating histogram to target $p$; reject empty histograms. For predicted distribution $\widehat p$, train with P1 Equation 8:

$$
\mathcal L_{\mathrm{aesthetic}}
=\frac1B\sum_b
\sqrt{\frac1{10}\sum_{k=1}^{10}
\left(\sum_{j=1}^{k}p_{bj}-\sum_{j=1}^{k}\widehat p_{bj}\right)^2}.
$$

At an exactly zero cumulative-difference vector, define the norm subgradient as zero. Return the distribution and expected score $\sum_{k=1}^{10}k\widehat p_k$, not an argmax rating alone. Initialize the new head independently and fine-tune the backbone; gradients pass through the cumulative sum and softmax. P1 used a $0.75$ final dropout, stochastic-depth rate $0.5$, initial rate $10^{-3}$ decayed by $0.9$ every ten epochs, and ImageNet weights. Its “weight and bias momentums” do not uniquely identify a complete optimizer configuration. The tutorial instead uses the explicitly defined AdamW update, choosing peak rate and duration on a held-out training-derived validation set. Select minimum validation loss, earlier ties; compute Pearson and Spearman correlation only when their input variances are nonzero, with average ranks for ties. Do not tune on the paper's test split or interpret correlation as calibration.

### Generator-specific construction and retained dependency

P1 Figure 7 changes the block, not merely the classifier. A standard-normal latent vector of width 256 is projected to an $8\times8\times256$ map. The five stages have spatial sizes $8,16,32,64,128$ and widths $256,256,256,128,128$. Before each stage, query its feature positions against keys/values projected from a latent embedding; use scaled softmax cross-attention, an output projection and a residual, followed by a feedforward residual. Replace the main block's LN operations with BN, then apply grid attention, its feedforward branch, block attention, its feedforward branch and stride-one MBConv. Between consecutive resolutions, project channels to four times the next width and rearrange each four-channel group to a two-by-two spatial cell (pixel shuffle). The final pointwise RGB projection yields the image.

The conditioning memory must contain multiple latent-derived tokens if queries are to choose different mixtures: with one key, softmax is identically one and query/key gradients through the attention probabilities vanish. Gradients must reach the latent projection and generator parameters; sampled latent vectors are inputs, not persistent learned examples. During discriminator updates detach generated images; during generator updates freeze discriminator parameters but retain the derivative of its output with respect to the image. Use the [GAN report](gan-2014-adversarial-learning.md) for the inherited alternating-update construction.

This describes the changed operations, but **the historical generator is partial**. P1 does not provide its per-stage block/grid sides, conditioning-memory token dimensions, exact positional encoding or complete discriminator configuration. Seven-sized partitions cannot operate on the displayed powers-of-two grids. Figure 7's five resolutions imply four spatial doublings, while the prose says upsampling at every stage. C1 supplies the recognition model, not a resolved generator configuration. HiT supplies a predecessor, not proof of the MaxViT-specific choices. P1's logistic-loss notation also does not disambiguate whether its stated R1 coefficient multiplies a logit-gradient penalty with the conventional factor of one half. These missing configuration dependencies prevent claiming its exact generator/score; obtain the authors' generator config or explicitly choose and label a new generative variant. They do not block the complete recognition method above. A direction-only score reproduction is confined to this case.

## Specific limits and candidate improvements

### Fixed routes and compressed global information

Regular grid groups may miss a semantically relevant distant location in one block, while SE compresses global context to a channel gate. A concrete proposed extension keeps all existing routes and adds attention from every position to a fixed small spatial summary:

~~~text
context_branch(X):
    U = new_LN(X)
    partition U into R nonempty rectangular bins with saved deterministic boundaries
    M[r] = mean of every token in bin r
    Q = linear(U); K = linear(M); V = linear(M)
    Z = concatenate_heads(softmax(Q K_transpose / sqrt(head_width)) V)
    return X + new_output_projection(Z)
~~~

Choose a rectangular bin count no larger than the current feature dimensions. Set boundaries by integer floor divisions of each dimension, which cover the map once without empty bins under that condition. Fix the total bin count $R$ as input size grows if linear attention work is required. Use at least two summaries when testing query-dependent selection; $R=1$ is a deliberate pooled-value control whose query/key loss gradients stay zero. Multiple summaries must also contain distinguishable information for useful selection. Use no additional position bias for this explicitly content-only proposal. It can still use spatial information already represented by the backbone, but pooling discards within-bin detail.

Copy all old weights and state. Initialize new query/key/value weights independently with normal standard deviation $0.02$, new LN gain/bias to one/zero, and the new output weights/bias to zero. Insert after a complete stride-one block. The old function is preserved at conversion. The output projection learns first; internal loss gradients through this branch are initially zero. Once the output moves, internal gradients can become nonzero subject to the one-summary and shared-key-bias exceptions described above. Gradients through bin means subsequently distribute to all contributing tokens; do not detach summaries or cache them across images. Use the depth-insertion training procedure: compare shared versus separate new/old learning rates, monitor residual growth, and add warmup if initial exit updates destabilize the old representation. New optimizer moments start at zero.

This is an implementable test, not a novelty claim. Pooled global communication already exists in related architectures; FasterViT's carrier tokens are a nearby, more elaborate solution. This proposal uses a **fixed total** number of summaries, unlike a fixed number per growing set of windows. Compare it against SE alone, additional grid blocks and a matched-parameter feedforward branch. Hold retuning budgets equal, inspect distant-object errors and latency, and reject it if gains disappear after controls or pooling removes the relevant detail. Increase summaries only when that bottleneck is indicated; it increases attention work and does not restore information already lost by downsampling.

### Downsampling and costs

Stride-two convolution is a learned compression. Tiny details may disappear before global mixing. Keeping a high-resolution feature path or reducing an early stride requires rebuilding all later shapes, checking partition divisibility and adjusting the readout. The complete dense head above can use an additional stage-one logit projection without changing backbone strides; initialize and train it like the other heads. This gives supervision access to earlier features, but cannot recover detail already removed by the stem. Compare small-object or thin-boundary metrics and memory cost before making it the default.

Let $N=HW$. For one block, attention mixing costs $O(N(P^2+G^2)C)$ and materialized attention storage $O(BhN(P^2+G^2))$, where $h$ is head count. Projections, feedforward networks and MBConv pointwise operations add $O(NC^2)$ work; expanded MBConv intermediates and both attention paths must be stored or recomputed during training. Parameters and Adam moments persist independently of image size; BN statistics, optional EMA parameters, optimizer count and checkpoint state also consume storage.

If $P$ and $G$ grow in proportion to image side length, their squared token counts grow with $N$, so attention mixing becomes quadratic in $N$ at a fixed stage, even though it remains grouped. Partition transposes, normalization and memory movement also affect latency. Include backward work, optimizer updates, validation, failed candidates, preprocessing and any EMA recalibration in the total budget. Report batch size, precision, device, resolution and whether compilation is included. P1's operation count alone cannot establish an inference service's latency.

## Remaining gaps and sources

The report supplies explicit tutorial policies where the paper leaves optimizer, augmentation, state or selection details unspecified. Their implementation is possible; their accuracy remains untested. BN participant changes, structural conversion and the pooled-context extension need empirical evaluation before adoption. The historical generator configuration remains the named partial path, and the conflicting result cells remain unresolved.

Primary source locations:

- [P1, supplied revision v4](https://arxiv.org/abs/2204.01697v4): Sections 3–4, Figures 1–8, Tables 1–14, Algorithm 1 and Appendices A–C.
- [C1, pinned model](https://github.com/google-research/maxvit/blob/70a470723b810f9eb05b2aa935cf75db8290c69e/maxvit/models/maxvit.py): Attention, SE, MBConvBlock, MaxViTBlock, normalization and MaxViT head.
- [C1, partition-bias lookup](https://github.com/google-research/maxvit/blob/70a470723b810f9eb05b2aa935cf75db8290c69e/maxvit/models/attention_utils.py), [residual operations](https://github.com/google-research/maxvit/blob/70a470723b810f9eb05b2aa935cf75db8290c69e/maxvit/models/common_ops.py), [architecture configurations](https://github.com/google-research/maxvit/blob/70a470723b810f9eb05b2aa935cf75db8290c69e/maxvit/models/hp/vision.py), and [ImageNet configurations](https://github.com/google-research/maxvit/blob/70a470723b810f9eb05b2aa935cf75db8290c69e/maxvit/models/hp/vision_i1k.py).
- HiT Sections 3.2–3.3; MAXIM's stated multi-axis formulation; BiFormer Section 3.2; FasterViT Sections 3–4 and Appendix. Links appear next to the decisions they support. These are operational comparisons, not a literature-count proxy for confidence.

## Review status

Document review and structural checks are separate from model implementation success or measured benefit.
