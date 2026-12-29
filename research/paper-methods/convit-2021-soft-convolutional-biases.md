# Method study: ConViT and soft convolutional biases

## Conclusion and scope

ConViT gives an attention layer a local starting preference while retaining a trainable route to content-based interaction. Its key operation mixes two separately normalized attention distributions: one derived from content, the other from relative coordinates. A per-head gate learns their relative contribution. This is useful when local geometry is meaningful but the appropriate interaction range is uncertain. It is neither an exact convolution at its released initialization nor a method for reducing attention's quadratic cost.

The engineering lesson is to keep the initialization, gate, value projection and class-token path together. Copying only the positional formula can freeze the content path, change head geometry, or remove the classifier's access to the image. This report reconstructs a complete classifier, then teaches changed grids, local-depth choices, pretrained conversion, conditional gates and cheaper positional aggregation. No model implementation, training, performance reproduction or speed measurement was run.

The supplied PDF is **arXiv:2103.10697v2, 10 June 2021**, twenty pages including Appendices A–F, published at ICML 2021. Its filename says 2022, but the actual manuscript is the 2021 version. All paper page numbers below refer to that supplied version.

## Method coverage

| Component | Coverage and reason |
| --- | --- |
| Gated positional self-attention (GPSA) | Complete branch probabilities, coordinate order, head mapping, initialization, gradients and numerical conditions. |
| Inherited Vision Transformer (ViT) | Patch projection, position embeddings, pre-normalized residual blocks, multilayer perceptron, late class token and output head. |
| Learning and evaluation | Complete tutorial objective, optimizer state, schedule, validation selection, failure handling and final artifact. Historical package settings are distinguished. |
| Locality, data efficiency and ablations | Evidence, incompatible experiment descriptions and alternative causes that change engineering decisions. |
| Important modifications | Resolution/geometry, local depth, checkpoint conversion, query-dependent gates, and separable positional computation. Each has weight handling and training consequences. |
| Distillation and alternative stems | Adjacent evidence, not defining GPSA. Reconstructing a teacher training project or every stem family is outside this report. |
| Cross-domain use | Implementable spatial-sensor regression and invalid arbitrary-feature/causal mappings. |

## Construction and development

The inherited baseline is the Data-efficient Image Transformer (DeiT): patch projection, absolute position embeddings, Transformer blocks and supervised image classification. The maintained [ViT report](vit-2021-vision-transformer.md) supplies the earlier context. A patch projection already shares weights over a local grid; ConViT's change concerns interaction between patches, not the invention of local weight sharing.

[Cordonnier et al., Theorem 1 and head-dimension remark, pp. 3–6](https://arxiv.org/pdf/1911.03584), connect relative attention to convolution through displaced positional distributions. Their equivalence has channel-width and boundary conditions. ConViT reuses this positional idea but separates content and position normalization and initializes a finite gate, making content available immediately. It also fixes the coordinate features instead of learning a large relative-position table. These are distinct changes to parameterization and learning, not a proof that every Transformer checkpoint can be converted from a convolutional network.

For one head, let $C_{ij}$ be the content attention probability and $P_{ij}$ the positional probability from query patch $i$ to key patch $j$. With gate logit $\lambda$ and sigmoid $g=\sigma(\lambda)$, GPSA uses $A=(1-g)C+gP$. Adding the **logits** before one softmax gives a different operator, positional self-attention (PSA). Freezing $\lambda=0$ gives an equal mixture; it removes gate learning, not either branch. These distinctions are necessary to interpret the ablations.

Relative features encode squared distance and displacement. Their learned coefficients initially create a concentrated distribution around a displaced neighbor. Content uses independently initialized nonzero query/key matrices. Setting both matrices to zero would make both first derivatives through their product zero, preventing that path from starting to learn. A finite gate and random query/key matrices avoid that dead configuration.

## What the diagrams establish

| Visually inspected location | Consequence for implementation or judgment |
| --- | --- |
| Figures 3–4, p. 4 | Figure 4 has two separate softmax branches, a weighted sum and normalization. Ten GPSA blocks precede two ordinary attention blocks; the class token joins only at that transition. Figure 3 illustrates positional maps, not the actual finite-gate mixture. |
| Figures 1–2, pp. 2–3 | The ceiling schematic is conceptual. The performance panels use data fraction and parameter count; neither establishes equal device cost. |
| Figures 5–6, p. 7 | Average attention distance and gate values measure different things. Their layer trajectories are not monotone in depth. |
| Figure 7, p. 8; Figures 15–17, pp. 17–19 | Heatmaps use logarithmic color and sometimes average images. Class-token attention is omitted. Diverse maps are not causal importance scores. |
| Figure 8, p. 9; Figure 12, p. 14 | Local-depth and locality-strength scans motivate conditional settings, not universal monotonic rules. The experiment descriptions are not fully consistent with Table 3. |
| Figures 9–11, pp. 12–13 | Early learning advantage can disappear; distillation changes locality; prolonged small-data training can overfit. The subsampling axis is epochs multiplied by data fraction. |
| Figures 13–14, pp. 15–16 | Tiny and base models show different numbers of positional heads and different distance trajectories. A gate is shared across input images. |

All seventeen figures and six tables were inspected with adjacent text. No separate algorithm listing is provided. Figure 4 includes attention-row normalization but omits channel layer normalization, residual details, dropout and final selection; these must be supplied by the implementation and declared training policy.

## Evidence and possible causes

The following are historical observations, not results produced here.

| Supplied evidence | Supported reading and competing explanation |
| --- | --- |
| Table 1, p. 6: tiny top-1 is $73.1\%$ versus DeiT's $72.2\%$, both about six million parameters; measured throughput is $734$ versus $1442$ images per second. | A quality improvement in that recipe comes with a substantial speed cost. Counts alone miss the second attention distribution. Timing uses a Quadro GP100 and batch $128$. |
| Small ConViT has width $432$, nine heads and $27$ million parameters; DeiT-S has width $384$, six heads and $22$ million. | The $81.3\%$ versus $79.8\%$ comparison is not isolated GPSA at identical capacity. |
| Matched S+ models have width $576$, nine heads and about $48$ million parameters; top-1 is $82.2\%$ versus $79.0\%$. | This narrows the capacity explanation, but compares chosen recipes rather than equal best attainable quality. The plus runs change batch size and nominal learning rate. |
| Table 2: at five-percent data, $47.8\%$ versus $34.8\%$; at ten percent, $59.6\%$ versus $48.0\%$. | Five-percent improvement is thirteen percentage points, about $37\%$ relative. Epochs increase by $1/f$ for retained fraction $f$, preserving approximate image exposure. Reduced unique data does not mean reduced training cost. The small-model capacity difference remains. |
| Table 3, p. 8: S+ full-data top-1 for learned gate/local initialization, fixed equal gate/local initialization, learned gate/random initialization and fixed equal gate/random initialization is $82.2,82.0,81.4,81.6\%$. Their ten-percent values are $59.7,57.4,56.9,54.6\%$. | Initialization and gate interact. Learning the gate alone does not improve every row. A useful spatial mixture, local initialization, optimization compatibility and regularization remain competing contributions. |
| Tables 5–6, p. 20: removing absolute positions at test time changes tiny ConViT from $73.1$ to $67.1\%$; removing all ten positional branches gives $46.8\%$, removing all content branches $1.3\%$. | A weaker dependence than DeiT is still substantial dependence. Test-time deletion is not evidence about retraining without the component. |

Keep version discrepancies visible. Table 2's ten-percent pair differs from nearby prose's $59.5/46.5\%$. Table 3 says full ImageNet and ten-percent data, while Figure 12's caption says the first hundred classes; it also labels some variants PSA although the table's fixed-gate operation is an equal post-softmax mixture. Use the table's declared conditions for its numbers and avoid treating every curve as the same run. The code's data-fraction flag neither randomizes the subset nor automatically extends its schedule.

The closest later engineering alternatives affect attribution. The maintained [Early Convolutions report](early-convolutions-2021-vision-transformer-stems.md), evidence section, records improvements from an overlapping stem and sensitivity to optimizer and training choices, plus the later DeiT III training alternative. The maintained [CoAtNet report](coatnet-2021-convolution-attention.md), evidence section, records layout effects and later ConvNeXt recipe improvements. Reusing these bounded findings means that neither a fixed convolutional performance ceiling nor a unique causal explanation based on “escaping locality” is warranted. They do not reproduce or negate ConViT's ablations.

Before choosing GPSA, compare original structure/original recipe, changed structure/original recipe, changed structure/targeted retuning, and original structure/equal retuning allowance. Hold input resolution, data split, training updates, selection protocol and measured device budget fixed or explicitly account for their differences. Separate local initialization from branch separation and gate learning. Improved training loss suggests an optimization effect; changed held-out quality at comparable fit suggests other effects, but neither alone proves a mechanism.

## Implement the method

### 1. Inputs, geometry and inherited blocks

Use finite red–green–blue inputs $X\in\mathbb R^{B\times3\times224\times224}$ and $K$ known classes. The original task has $K=1000$. Define the class ordering and image transformation in the artifact. For the explicit tutorial, convert to RGB values in $[0,1]$, resize the shorter side to $256$ with bicubic interpolation, take a $224\times224$ center crop, then normalize channels with means $(0.485,0.456,0.406)$ and standard deviations $(0.229,0.224,0.225)$. Use this same deterministic transform during training and evaluation; this deliberately simpler tutorial does **not** reproduce the paper's augmented recipe.

A shared convolution with kernel and stride $16$, no padding, maps each image to a $14\times14$ grid of width $D$. Flatten row-major, giving $N=196$ patch tokens. The paper's p. 5 prose interchanges patch size and grid size; the released projection resolves this. Add learned patch positions $E\in\mathbb R^{1\times N\times D}$. There is no class position entry.

Let $H_a$ be the number of heads and $d=D/H_a$ the head width, requiring exact divisibility. Release families use $(H_a,d)=(4,48),(9,48),(16,48)$, hence widths $192,432,768$. Plus variants use $d=64$. The official model wrappers multiply their per-head width argument by the head count once. Treating that argument as total width creates a much larger network.

Each of $L=12$ blocks has attention followed by a multilayer perceptron with expansion four. Both use pre-normalization and a residual addition:

$$
U=X+\operatorname{DropPath}(F(\operatorname{LN}_1(X))),\qquad
X'=U+\operatorname{DropPath}\bigl(\operatorname{GELU}(\operatorname{LN}_2(U)W_1+b_1)W_2+b_2\bigr).
$$

Layer normalization operates across each token's $D$ channels, using population variance, epsilon $10^{-6}$ and learned gain/bias. Gaussian Error Linear Units (GELU) use $x\Phi(x)$, with $\Phi$ the standard normal cumulative distribution. The feedforward matrices have dimensions $D\times4D$ and $4D\times D$ under row-vector convention: tokens multiply on the right, giving channel trace $D\to4D\to D$, with biases broadcast across batch and tokens. In the tutorial, ordinary dropout is zero. DropPath drops each residual branch independently for each sample, sharing its Bernoulli multiplier across tokens/channels, and divides a kept branch by its keep probability. The drop probability increases linearly from zero to $0.1$ across twelve blocks; evaluation uses the full branch.

Blocks $0$ through $G-1$, with default $G=10$, use GPSA on patches only. Immediately before block $G$, prepend a learned class token $c\in\mathbb R^{1\times1\times D}$; blocks $G$ through $L-1$ use ordinary scaled dot-product attention on $N+1$ tokens. After the final channel normalization, classify the class token using $W_{\mathrm{cls}}\in\mathbb R^{D\times K}$ and bias. Require $0\le G<L$. Setting $G=L$ in the release never inserts the class token and silently reads the first patch instead.

### 2. Build the relative distribution and initialize it correctly

For flattened token $i$, define horizontal coordinate $x_i=i\bmod W_g$ and vertical coordinate $y_i=\lfloor i/W_g\rfloor$, where the baseline grid has $H_g=W_g=14$. Use key-minus-query differences $\delta^x_{ij}=x_j-x_i$ and $\delta^y_{ij}=y_j-y_i$. Match the code's feature order:

$$
r_{ij}=\bigl(\delta^x_{ij},\delta^y_{ij},(\delta^x_{ij})^2+(\delta^y_{ij})^2\bigr),\qquad
P^h_{ij}=\operatorname{softmax}_{j}\bigl(a^h_x\delta^x_{ij}+a^h_y\delta^y_{ij}+a^h_r\|\delta_{ij}\|_2^2\bigr).
$$

The paper orders squared distance first; permute coefficients as well as features when translating it. A scalar bias added to every positional logit of a head cancels in row softmax, so omit that redundant parameter in the tutorial. All keys are valid in the baseline. If padding is introduced later, mask invalid keys in **both** branches before their separate softmaxes; every retained query must have at least one valid key.

For a square head lattice $s\times s$, where $H_a=s^2$, enumerate head $h=u+sv$ with $u,v\in\{0,\ldots,s-1\}$ and center $q=(s-1)/2$. Set the preferred horizontal/vertical displacement to $\Delta_x=v-q,\Delta_y=u-q$. This reproduces the release's ordering. Initialize $a_x=2\alpha\Delta_x$, $a_y=2\alpha\Delta_y$, $a_r=-\alpha$, with default locality strength $\alpha=1$. Then the positional logit is $-\alpha\|\delta-\Delta\|_2^2$ plus a row-constant term that softmax cancels.

For four heads the released centers are half-integers, such as $(-1/2,-1/2)$, not the integer offsets illustrated in Figure 3. Even an arbitrarily concentrated distribution can split mass between tied nearest grid points. At finite $\alpha$, all valid keys have positive mass in exact arithmetic. At borders, softmax renormalizes over existing keys, unlike a conventional zero-padded convolution. The learned coefficients are subsequently free: if $a_r$ becomes nonnegative, a Gaussian-center interpretation is no longer appropriate.

Initialize each gate logit to $\lambda_h=1$, so $g_h=\sigma(1)\approx0.731$. Initialize the **full** value matrix $W_V\in\mathbb R^{D\times D}$ to identity, then split its output into $H_a$ disjoint groups of $d$ channels. Each head does not receive a full-width identity copy. Initialize query, key and output matrices independently from the declared nonzero distribution below. A random output projection means the overall residual branch is not an identity map.

The standard per-head factor $W_V^hW_O^h$ has rank at most $d$. Thus this split-head construction does not inherit an unrestricted full-width convolution conversion guarantee. That rank statement follows directly from the factor dimensions; an arbitrary pretrained kernel may not admit the required factors.

### 3. Compute the mixture, including gradients

For the normalized block input $Z\in\mathbb R^{B\times N\times D}$, form $Q=ZW_Q,K=ZW_K,V=ZW_V$ and reshape into $B\times H_a\times N\times d$. Query, key and value projections have no bias in the released default or this tutorial; the output projection has a bias. Content probabilities and outputs are

$$
C^h_{ij}=\operatorname{softmax}_{j}\left(\frac{Q^h_i(K^h_j)^\top}{\sqrt d}\right),\qquad
A^h_{ij}=(1-g_h)C^h_{ij}+g_hP^h_{ij},\qquad
O_i=\operatorname{concat}_h\left(\sum_j A^h_{ij}V^h_j\right)W_O+b_O.
$$

The release scales content logits by $1/\sqrt d$ even though its paper's GPSA equation omits that factor. Both branches already sum to one over the same keys, so another row normalization is mathematically redundant; retaining it matches the release and can correct rounding. Normalize **before** optional attention dropout. Never renormalize after attention dropout and call it the same operation.

The gate derivative is $\partial A/\partial\lambda=g(1-g)(P-C)$. Content-logit derivatives are multiplied by $1-g$, positional-logit derivatives by $g$, in addition to their own softmax Jacobians. Hence the initial content route remains trainable, while a saturated gate can suppress one branch. A very large $\alpha$ can also suppress positional changes through a nearly saturated positional softmax. Identity values do not stop learning: attention, value and output parameters receive ordinary backpropagation unless the objective or data happen to produce zero derivatives. A head-wise gate is not conditioned on the query or input image.

Original framework-neutral pseudocode:

~~~text
LOCAL_INIT(head_count, width, alpha):
    side = integer_sqrt(head_count); require side^2 == head_count
    W_value = identity(width); g_logits = ones(head_count)
    for h in range(head_count):
        v,u = divmod(h,side); center = (side-1)/2
        positional_coefficients[h] = [2*alpha*(v-center),2*alpha*(u-center),-alpha]
    return W_value,g_logits,positional_coefficients

GPSA(normalized_patches, grid_height, grid_width, parameters):
    require token_count == grid_height * grid_width
    require width divisible by head_count
    coordinates = row_major_coordinates(grid_height, grid_width)
    relative = key_coordinates - query_coordinates
    features = stack(horizontal_delta, vertical_delta, squared_distance)
    Q, K, V = project_then_split_heads(normalized_patches)
    C = stable_row_softmax(Q @ transpose(K) / sqrt(head_width))
    P = stable_row_softmax(contract(features, positional_coefficients))
    gate = stable_sigmoid(gate_logits)
    A = (1 - gate) * C + gate * P
    A = A / row_sum(A)
    if attention_dropout_enabled_and_training:
        A = independent_inverted_dropout(A)
    mixed = concatenate_heads(A @ V)
    return mixed @ output_matrix + output_bias

CLASSIFY(images):
    patches = shared_patch_projection(images)
    tokens = flatten_row_major(patches) + patch_positions
    for block_index in 0 .. depth-1:
        if block_index == local_depth:
            tokens = prepend_broadcast(class_token, tokens)
        z = channel_layer_normalize(tokens, norm1[block_index])
        branch = GPSA(z, grid_height, grid_width) if block_index < local_depth
                 else ordinary_scaled_dot_product_attention(z)
        tokens = tokens + drop_path(branch)
        z = channel_layer_normalize(tokens, norm2[block_index])
        tokens = tokens + drop_path(second_linear(GELU(first_linear(z))))
    tokens = channel_layer_normalize(tokens, final_norm)
    logits = tokens[:, class_index_zero] @ classifier_matrix + classifier_bias
    return logits
~~~

Ordinary attention uses the same projection/split/content-softmax/value/output steps with no positional branch or gate. Every block has its own parameters; the relative-coordinate tensor can be shared, but learned coefficients and gates cannot. A cache must be keyed by grid height, grid width, coordinate convention, device and numerical type, not only token count. Cache only fixed coordinate features during training; caching detached learned probabilities would prevent positional learning.

An error-revealing example is a $2\times3$ grid. Its first row is indices $0,1,2$; index $3$ starts the next row. From query $2$ to key $3$, the displacement is $(-2,1)$ and squared distance is $5$, not a horizontal neighboring step. A $3\times2$ grid also has six tokens but different distances. A token-count-only cache gives the wrong operator without any shape error.

### 4. Finish initialization, learning, selection and inference

The release initializes linear weights with its truncated-normal helper at nominal standard deviation $0.02$, biases zero, layer-normalization gain/bias one/zero, and class/position embeddings similarly; GPSA then overrides its full value matrix with identity. Patch convolution keeps its framework default. Do not apply a later global initializer that erases the value identity or positional coefficients.

For a self-contained tutorial, initialize all other linear matrices and embeddings by independent zero-mean normal draws of standard deviation $0.02$, rejecting values outside two such standard deviations; initialize patch weights uniformly in $[-1/\sqrt F,1/\sqrt F]$ with $F=3\cdot16^2$, and patch bias zero. This explicit truncation convention is a tutorial choice, not a verified claim about the historical helper's bounds. Then apply the GPSA overrides. Keep all parameters trainable. No running normalization statistics, teacher, queue or recurrent attention state is needed.

Use smoothed targets $q_{bk}=(1-\epsilon_y)\mathbf1[k=y_b]+\epsilon_y/K$, with $\epsilon_y=0.1$. The tutorial loss is

$$
\mathcal L=-\frac1B\sum_{b=1}^{B}\sum_{k=1}^{K}q_{bk}\log\operatorname{softmax}(\ell_b)_k.
$$

Compute log-softmax stably, averaging over images. Gradients flow through the selected class representation, ordinary attention, patch states, all GPSA branches and the patch projection. For unequal worker or microbatch sizes, accumulate summed losses and divide by the actual global image count; averaging local means equally changes the objective. An exact tutorial can use one worker and full precision, avoiding undocumented distributed or mixed-precision behavior.

Historical release settings include AdamW, nominal rate $5\cdot10^{-4}$, weight decay $0.05$, cosine scheduling, five warmup epochs, $10^{-6}$ warmup rate, $10^{-5}$ minimum rate, and $300$ epochs. Actual peak rate in main.py is nominal rate times global batch divided by $512$. Thus the README's global batch $1024$ does not use the nominal rate as its actual rate. The plus-model prose uses nominal $4\cdot10^{-4}$ and batch $512$. Data augmentation includes RandAugment, mixup, CutMix, erasing and repeated augmentation; the delegated historical library internals were not fully recovered. Do not claim the following tutorial produces Table 1.

Choose a finite update budget $T>1$, warmup updates $0\le W<T$, declared batch size and candidate peak rate $\eta_{\mathrm{peak}}$. Rates are decisions based on training stability and validation, not consequences of model size alone. For tutorial update index $t=0,\ldots,T-1$, use linear warmup from $\eta_{\mathrm{start}}$ toward the peak for $t<W$; then use cosine decay:

$$
\eta(t)=
\begin{cases}
\eta_{\mathrm{start}}+(\eta_{\mathrm{peak}}-\eta_{\mathrm{start}})(t+1)/W,&t<W,\\
\eta_{\mathrm{min}}+\frac{\eta_{\mathrm{peak}}-\eta_{\mathrm{min}}}{2}\left[1+\cos\left(\pi\frac{t-W}{T-1-W}\right)\right],&W\le t<T,\ W<T-1.
\end{cases}
$$

Require $W<T-1$ for this formula. With $W=0$, omit the first branch. The tutorial may start from the historical peak scaled by its declared global batch, but must record that as a candidate. It uses AdamW with moment coefficients $(0.9,0.999)$, denominator epsilon $10^{-8}$, and no gradient clipping by default. Exclude biases, normalization parameters, class/position embeddings and gate logits from weight decay; decay remaining matrices, including positional coefficients, at $0.05$. These explicit groups are tutorial choices. Decaying a gate toward zero would pull its mixture toward one half; decaying positional coefficients weakens its logits, so grouping is part of the learning design.

For gradient $g_t$ of parameter $\theta$, update first/second moments $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$ and $v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$, with zero initial moments and bias correction by $1-\beta_1^{t+1}$ and $1-\beta_2^{t+1}$. Apply $\theta'=(1-\eta(t)\omega)\theta-\eta(t)\widehat m_t/(\sqrt{\widehat v_t}+10^{-8})$, where $\omega$ is that parameter's decay. A frozen parameter receives neither moment updates nor decay.

~~~text
TRAIN:
    initialize parameters, zero moments, successful_update_count = 0
    save configuration, class map, data split, input transform and random state
    best = none
    while successful_update_count < total_updates:
        draw the next declared batch; zero all gradients
        logits = CLASSIFY(batch_images, training_mode)
        compute mean smoothed cross_entropy(logits, labels)
        backpropagate to all trainable parameters
        require finite loss, logits and every gradient
        compute proposed AdamW parameters and moments in separate storage
        require finite proposed parameters and moments
        if a requirement fails:
            stop; retain last committed state and selected checkpoint
        otherwise commit parameters and moments together; advance update count
        at declared validation updates, including the final update:
            evaluate held-out images without dropout, using true labels
            compute top1_error and mean hard_label_cross_entropy
            among finite results select smallest top1_error;
            tie-break by smallest cross_entropy, then earliest update
            save an immutable copy if selected
    if no finite validation candidate exists: return no_valid_model
    return selected model plus completed_or_early_failure status and provenance
~~~

Before saving or exporting a candidate, validate that all its parameters and derived logits are finite. If candidate computation fails, keep the preceding committed parameters/moments unchanged; stopping avoids silently changing the schedule through skipped updates. A valid earlier model after failure is explicitly a partial-budget result. Save optimizer moments, successful-update count, random/data-sampler state and configuration for resumption; the tutorial has no exponential moving average. If mixed precision is introduced, also save its scaler and define skipped-step/counter semantics. Those additions are not supplied by the release's checkpoint alone.

Validation uses an immutable model snapshot, all held-out images once, sample-count-weighted totals and deterministic preprocessing; no update or augmentation occurs. Hold the validation set fixed during tuning and reserve independent evaluation for an unbiased final estimate if needed. The exported artifact contains the selected parameters, architecture including $G,H_a,D$, coordinate convention, input transformation and class ordering. Inference returns $K$ logits or their softmax probabilities and the argmax class; resolve equal logits by lowest class index. Probabilities across differently trained models are not automatically calibrated or comparable.

### 5. Measure locality through the actual forward path

Use evaluation mode and capture attention immediately before dropout from the **actual normalized input of each block**, after earlier blocks, positions and class insertion. Compute patch-to-patch expected distance $D_h=N^{-1}\sum_{ij}A^h_{ij}\|\delta_{ij}\|_2$ in GPSA blocks. This is not the norm of an attention centroid. Equal mass at offsets $-1$ and $+1$ has expected distance one and centroid distance zero.

In later ordinary attention blocks, report class-key mass separately. For a patch query with patch-key mass $p_i>0$, conditional patch distance divides its patch-only weighted distance by $p_i$; report excluded rows if $p_i=0$. Do not compare a raw subnormalized distance with GPSA's normalized distance and call it the same metric. Average over a fixed recorded image set and valid patch queries.

The release's end-of-epoch logging feeds the same raw patch embeddings to each attention module without positions, sequential blocks or normalization. It therefore does not measure this forward-path quantity. This code finding does not establish which program produced the paper's figures. Gate values alone also do not measure spatial dependence: learned positional coefficients may broaden, content already includes absolute positions, and value/output projections can suppress an attended signal.

### 6. Budget the complete operation

For one block, projection/feedforward work scales as $O(BND^2)$ and content attention as $O(BN^2D)$. GPSA additionally computes positional scores/probabilities with $O(H_aN^2)$ work and mixes the branches. Its positional parameters are only $3H_a$ coefficients plus gates, but its dense pair arrays still require quadratic storage. The release expands positional computation across the batch; sharing a geometry-only positional distribution can reduce that part's repeated work while preserving gradients summed over all examples.

Training stores activations, gradients, parameters and two Adam moments; dropout masks and recomputation policy add costs. The tutorial's atomic update additionally holds a proposed parameter copy and two proposed moment copies until commit, then releases the old state. Retain the selected checkpoint on host storage or disk; synchronous validation may use the now-immutable current model while updates are paused, avoiding another device copy. If a separate validation/selected snapshot stays on the device, count its parameter copy as well. Backpropagation adds activation-gradient computation and the optimizer traverses all trainable parameters; a complete-update estimate must include both, not only forward work. Validation and inference do not retain backward state but still perform dense attention. There is no streaming state that replaces the patch interactions. Higher resolution at fixed patch size can sharply increase both attention work and memory even when the learned parameter count barely changes.

## Use and adapt the method

### Choose the change by its mechanism

Use GPSA for meaningful coordinate neighborhoods and an affordable patch count. The main changes below address geometry, the class-information path and gate flexibility. Increasing width or changing head count also changes projection dimensions, value rank and the offset lattice: select total width and head count separately, require divisibility, and initialize every head's declared center. For a non-square head count, supply an explicit center list rather than leaving the release's leftover heads random. A changed head partition is generally not function-preserving; retrain or fine-tune with reset moments and compare equal-cost alternatives.

Increasing depth compounds residual updates; recheck initialization, residual branch scales, peak rate and warmup before assuming the original recipe transfers. Reducing depth may remove essential communication stages. Changing normalization or activation alters scales and is outside the selected modifications' claimed preservation conditions; use compatible copied projections only as initialization and evaluate against an unchanged-model control. No universal ratio of new-to-old learning rates is supported.

### A. Change grid shape or coordinate units

For a rectangular input with fixed patch size, require both dimensions divisible by that size, rebuild row-major coordinates from the actual $H_g,W_g$, and reshape/interpolate only patch position embeddings using bicubic interpolation with an explicitly fixed corner convention. For this proposal use align-corners false. Copy compatible projections, gates, norms and class token; initialize no new learned parameters except any genuinely changed input/output projection. Interpolation and changed token competition alter predictions immediately. Reset optimizer moments when fine-tuning; do not interpolate moments and treat them as equivalent state.

If the new coordinate unit is an isotropic factor $s>0$ times the old one, $\delta'=s\delta$, preserve the old positional logits on corresponding coordinates by setting $a'_x=a_x/s$, $a'_y=a_y/s$, $a'_r=a_r/s^2$. This is an exact coordinate reparameterization, **not** a guarantee that a new-resolution image produces the same tokens. With anisotropic units, one shared radial coefficient cannot represent both scalings. Extend features to $(\delta_x,\delta_y,\delta_x^2,\delta_y^2)$; copy old $a_r$ into both quadratic coefficients, then divide the horizontal/vertical coefficients by their respective scale or squared scale. At equal units this extension exactly preserves the positional logits before training. All copied/new coefficient components receive gradients through their coordinate features; symmetries in the data can still make some gradients zero.

Checkpoint the coordinate units and interpolation policy. First compare same-resolution coordinate reparameterization for equality by derivation, then changed-resolution performance under the old recipe and targeted retuning. Inspect token/gradient scales and spatial-distance distributions in **physical units**. If attention cost forces a smaller batch, reconsider actual update count and peak rate rather than copying the nominal rate. Choose new total updates and cosine endpoint; do not merely truncate the old schedule. Padding would require valid-key masks in both branches and a declared treatment of partially observed patches; it is not silently included in this complete-patch variant.

### B. Change the number of GPSA layers or reuse a checkpoint

For training from scratch, choose $G$ with $0\le G<L$, construct exactly $G$ GPSA blocks and insert the class token once before the remaining ordinary blocks. Moving this boundary changes how often the class token communicates with patches. It is not only a different gate count. A model with all blocks positional needs an explicitly redesigned readout, such as mean pooling; that would be another model, not the released class-token path.

For a pretrained ConViT with the same late class boundary, a useful exact conversion is to turn a GPSA block into an ordinary-attention block **without moving the boundary**, retaining the patch-only token sequence at that block. If its gate is exactly zero, copy query/key/value and output projections, normalization and feedforward parameters and remove the unused positional coefficients; logits are preserved in evaluation. Preserve every existing projection bias and bias-free choice; enabling a new nonzero bias breaks the claim. A finite sigmoid gate is not exactly zero. For it, introduce a recorded scalar blend $a$ multiplying the old gate, start at $a=1$, and reduce it to zero over a declared transition. This changes predictions during the transition, even if the first state is preserved.

Represent this converted model with a per-block operator list and a **separate** class-insertion index. Initially the list contains ten GPSA and two ordinary blocks and the insertion index is ten. Change only the selected list entries at conversion completion. During forward computation, insert the class token when the loop reaches the saved insertion index, then dispatch the block using its saved operator entry. Do not infer insertion from the first ordinary block: a converted patch-only block can now precede it. Save this list, insertion index, selected conversion blocks, blend and phase counters in resumable state and the completed list/index in the exported artifact.

A concrete conversion uses $U\ge2$ successful updates with saved per-update blend $a_u=1-u/(U-1)$ for $u=0,\ldots,U-1$. Keep old gates fixed during this phase, train copied projections, norms, positions, class token and classifier; reset their Adam moments and use a remaining-phase warmup/cosine schedule. Positional coefficients may remain trainable until removal, but their gradients shrink with the blend; after the blend is zero, omit their optimizer group and decay. First-step copied parameters can learn because the original branches remain active. Validate using the **saved blend that produced the checkpoint**, not the next blend. Compare each proposed transition against unchanged-model fine-tuning with the same budget and data.

Only finite checkpoints with blend exactly zero are eligible for the converted artifact. Select among them with the base selection rule, then remove the inactive positional state and export the patch-only block sequence plus the original class insertion point. If none qualifies, return no_valid_conversion and retain earlier states only for resumption/diagnosis. The endpoint removal is function-preserving; the preceding optimization trajectory is not guaranteed to preserve accuracy. For $U=3$, blends are $1,1/2,0$, and the middle checkpoint cannot be exported as a fully converted model even if it has the best validation score.

Changing the class boundary at the same time, or importing a standard ViT whose class token was present in every block, breaks this preservation argument. A practical non-preserving initialization copies dimension-compatible projections, feedforward layers, norms and class token, keeps only patch entries of its positions, introduces GPSA coefficients/gates as in the base method, and moves class insertion explicitly. Reset moments and retrain all affected layers. Original value weights may be copied instead of overwritten by identity; that is a declared checkpoint adaptation, not original local initialization. Compare this reuse against fresh initialization and unchanged ViT fine-tuning. Arbitrary CNN-to-GPSA exact conversion is not specified: its missing compatible kernel factorization and token/readout mapping are real implementation dependencies.

### C. Let the gate depend on the query

The original head gate cannot prefer position on one region and content on another except indirectly through branch outputs. A complete proposed extension replaces it with $g_{bi}^h=\sigma(\lambda_h+(z_{bi})^\top w_h)$ using the block's normalized input $z_{bi}\in\mathbb R^D$. Allocate $w_h\in\mathbb R^D$, initialize it to zero, and copy $\lambda_h$ and every old parameter. The initial attention and logits are exactly preserved in evaluation because the new term is zero.

The first gradient to $w_h$ is proportional to $z_{bi}g_{bi}^h(1-g_{bi}^h)(P^h_{ij}-C^h_{bij})$ contracted with the downstream derivative and summed over queries/keys/batch. Thus zero weights do not inherently stall this single linear gate, provided the old gate is not saturated and the branches/learning signal differ. Do not add a zero output projection after a zero hidden gate and assume the same property.

~~~text
QUERY_GATED_GPSA(normalized_tokens):
    C, P, V = compute_original_branches_and_values()
    gate_BNH = sigmoid(old_gate_bias + normalized_tokens @ new_gate_weights_DH)
    gate_BHN1 = transpose_batch_query_head_to_batch_head_query(gate_BNH)[..., None]
    A = (1 - gate_BHN1) * C + gate_BHN1 * P
    return original_value_aggregation_and_output_projection(A, V)
~~~

For this conversion, use fresh moments for all trainable parameters, put new gate weights and gate biases in a no-decay group, and start from the old stable rate as a candidate with a separate recorded multiplier for the gate group. Tune that multiplier and warmup against early gate saturation and update norms, not an assumed mandatory larger rate. Keep total updates/selection fixed against the unchanged-gate fine-tuning control. Added work/parameters scale as $O(BNH_aD)$ and $H_aD$; dense attention cost remains. Reject the extension if matched-budget quality or robustness does not justify this cost, or if gates collapse to extreme values without useful performance. This is an implementable proposal, not a verified novelty or benefit.

### D. Map to a spatial sensor regression task

A valid proposed use is a fixed rectangular array of sensors whose neighboring positions describe nearby physical locations. Let each cell provide $C_s$ finite measurements at one observation time. Fit a mean and positive standard deviation for each measurement channel using training observations only; replace a zero standard deviation by one. Reject missing/nonfinite inputs in this basic variant. Standardize inputs and retain physical coordinates, units and cell order. This is a simultaneous spatial prediction task, not causal forecasting.

Use patch size one and a learned shared linear projection $C_s\to D$; keep the remaining encoder and late class token. Initialize the new projection uniformly with bound $1/\sqrt{C_s}$ and zero bias. Copy compatible pretrained encoder parameters if available, create interpolated patch positions for the sensor grid, and use coordinates/scaling from adaptation A. Image input weights are not reused when channel meanings differ. A new classifier replacement maps the final class state to one scalar, with nonzero small-normal weights and zero bias.

The target is a finite scalar property $y_b$ of the whole observed array, standardized using training-target mean $\mu_y$ and scale $s_y>0$. Train with mean squared error $\mathcal L=B^{-1}\sum_b(\widehat y_b-(y_b-\mu_y)/s_y)^2$. The output derivative is $2(\widehat y_b-y_b^{\mathrm{std}})/B$, propagating through the new nonzero head into the encoder and new input projection from the first update. No teacher or paired image label is implied. Use fresh optimizer moments, record separate input/head and copied-encoder rate groups, and choose their multipliers using validation and update scales. Disable image crops, flips, color augmentation and label smoothing because they need not preserve sensor semantics.

Use disjoint observation groups or time blocks as appropriate to prevent near-duplicate leakage. Select finite checkpoints by lowest validation mean squared error in original target units, tie-breaking by earliest update. Export the selected model with input/target scaling, sensor order and coordinates; output $\mu_y+s_y\widehat y$ in the target's units. The base finite-state/early-failure rules still apply. Compare coordinate-free attention, fixed local mixing and this GPSA extension with equal tuning/time budgets. This is architecture reuse; pretrained image weights may be unhelpful.

An invalid mapping is to reshape unrelated tabular columns into a square and call the neighbors local: arbitrary column order then determines the prior. Another invalid mapping is future prediction using full attention over observations unavailable at prediction time. A causal sequence model requires a different visibility mask, coordinate/readout contract and objective; this report does not claim the unmodified image classifier supplies them.

## Specific limits and candidate improvements

### The positional branch spends quadratic work on a separable kernel

For a full rectangular grid without padding holes, the original positional logit separates into horizontal and vertical parts. Let $U_{x,x'}=\operatorname{softmax}_{x'}(a_x(x'-x)+a_r(x'-x)^2)$ and $V_{y,y'}=\operatorname{softmax}_{y'}(a_y(y'-y)+a_r(y'-y)^2)$. Because the valid-key set is a Cartesian product, $P_{(y,x),(y',x')}=V_{y,y'}U_{x,x'}$. This holds for learned coefficients as well as their initialization, including borders.

Apply that distribution to per-head value tensor $Z_{b,y',x',c}$ in two passes:

~~~text
SEPARABLE_POSITIONAL_VALUES(values, horizontal_coeff, vertical_coeff, radial_coeff):
    hx[x,k] = horizontal_coeff*(k-x) + radial_coeff*(k-x)^2
    vy[y,j] = vertical_coeff*(j-y) + radial_coeff*(j-y)^2
    U = softmax(hx,axis=key_column); V = softmax(vy,axis=key_row)
    temporary[b, y, x, c] = sum_over_xprime U[x, xprime] * values[b, y, xprime, c]
    position_output[b, y, x, c] = sum_over_yprime V[y, yprime] * temporary[b, yprime, x, c]
    return position_output

output_per_head = (1 - gate) * (content_attention @ values)
                  + gate * SEPARABLE_POSITIONAL_VALUES(values)
concatenate_heads_and_apply_original_output_projection()
~~~

No new learned state is required; copy the original weights and coefficients. With attention dropout disabled, the output and exact-arithmetic gradients are the same by linearity and factorization. Do not claim exact equivalence with independent pairwise attention dropout: independently dropping axis factors has a different mask distribution. The inherited tutorial uses zero attention dropout, so it satisfies the condition. Floating-point reassociation can produce small differences. Query-dependent gates from C also work because they multiply the completed per-query positional output.

Positional aggregation now costs $O(BH_aH_gW_g(H_g+W_g)d)$ with axis matrices of size $O(H_a(H_g^2+W_g^2))$. Compare this with the actual baseline: it constructs the dense mixed matrix and performs **one** dense value product, not separate content and positional value products. The proposal keeps one dense content-value product and adds the two axis passes, while avoiding the dense positional-score matrix and its elementwise mixing into content probabilities. It therefore can trade matrix storage for additional value-processing work; no arithmetic or speed improvement is guaranteed. Content attention remains quadratic, and input/output projections remain unchanged. A non-Cartesian valid mask or a cross term $\delta_x\delta_y$ breaks this factorization; use the dense branch in those cases.

For conversion, retain the saved optimizer state because parameters have identical meanings, retain the same schedule, and compare numerical outputs/gradients, full-update memory and end-to-end latency before any retuning. If numerical differences become material, use a stable accumulation type or revert; do not hide them behind accuracy. No such execution was performed here. This elementary separable-kernel construction is not claimed new; nearby alternatives such as local windows or the maintained [Performer method](performer-2021-random-feature-attention.md) change the content operator and require different contracts.

### Other restrictions with concrete remedies

**A fixed gate cannot select a spatial prior by input.** Adaptation C removes that restriction with a fully specified function-preserving initial conversion, but adds saturation risk and computation. Gate plots still do not establish causal explanation.

**One isotropic quadratic cannot model all geometries.** Adaptation A adds separate axis terms for anisotropic units. More general irregular geometry may use actual pairwise coordinates, but its dense cost and semantics must be justified; arbitrary graph-node order is not a spatial coordinate system.

**Coarse patching can discard target detail.** Smaller patches increase token count; changed projection shapes need a fresh input layer or an explicitly designed weight conversion. A concrete fresh variant uses patch size eight, a newly initialized $8\times8$ projection and a $28\times28$ position grid, copies compatible encoder/head weights, resets moments and fine-tunes. It quadruples tokens and roughly multiplies pairwise attention terms by sixteen. The new projection and changed token competition alter the initial function. Compare against higher image resolution and an overlapping stem at matched device cost; reject it if fine-detail quality does not justify that cost. It is not a free extension of the supplied results.

**A local start is not a stable training guarantee.** Large gate logits, saturated positional logits, changed depth and inappropriate rates can impede learning. Inspect branch entropies, gate derivatives, activation scales and per-group update norms before changing rate, warmup or initialization. Compare original and changed structure under both inherited and retuned recipes. Mere absence of a new benchmark is an evidence limit, not the operational restriction being addressed.

## Remaining gaps and sources

The primary paper is [ConViT v2](https://arxiv.org/abs/2103.10697v2); publication identity is confirmed by [PMLR](https://proceedings.mlr.press/v139/d-ascoli21a.html). The inspected [official code](https://github.com/facebookresearch/convit/tree/0a9340aaf50dd101c2d3766e575f24085afc92ed) is pinned to 0a9340aaf50dd101c2d3766e575f24085afc92ed, with file fingerprints. Detailed locators, inspected visuals and the failed dependency-tag retrieval are in the source record.

Exact historical dependency defaults, conflicting experiment descriptions and arbitrary convolution-checkpoint mapping remain unresolved. They limit score reproduction and stronger conversion/attribution claims. They do not prevent the explicit GPSA classifier or the bounded adaptations above from being implemented. Tutorial conventions and proposals are not substitutes for evidence of their quality. No model, pretrained weights or dataset was downloaded or executed.

## Review status

Acceptance applies only to the fingerprint named there. Document acceptance is separate from implementation success, reproduced accuracy and measured benefit.
