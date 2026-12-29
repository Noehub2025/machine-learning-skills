# Method study: Vision Transformer

## Conclusion and scope

Vision Transformer (ViT) makes image classification a sequence-processing problem: project non-overlapping image patches into vectors, add spatial information, process them with a Transformer encoder, and learn an image-level prediction. The important contribution is this simple construction together with evidence that supervised pretraining at scale transfers well. Attention, residual connections, normalization, and image self-attention were inherited.

Use it when a patch grid preserves the information required by the target, a compatible training recipe or checkpoint is available, and token processing fits the deployment budget. Large private datasets are not a universal prerequisite. Input resolution, patch size, model width, pretraining, and adaptation are separate decisions with coupled effects.

This study covers the supplied ICLR 2021 paper, arXiv:2010.11929v2 dated 3 June 2021, all method-bearing appendices, and selected predecessors and later work. It teaches a fully specified classification construction and its principal alternatives; it does not claim reproduction of private JFT experiments. No method code, training, numerical experiment, or benchmark was run. For a structural change, start with [Choose and implement structural changes](#choose-and-implement-structural-changes), then follow its references to the implementation sections.

## Method coverage

| Method or choice | Treatment and reason |
| --- | --- |
| Patch projection, learned positions, class token, encoder, classification head | One dependent method, reconstructed below from Figure 1, Equations 1–8 and Appendix D.3. |
| Supervised pretraining and downstream fine-tuning | Separate objectives, states, head replacement, grid resizing, selection, and costs. Private pretraining details not established by released fine-tuning code are qualified. |
| Hybrid convolutional backbone | Explicit alternative input construction; its normalization, strides, stage layout and parameter reuse differ from raw patches. |
| Frozen-feature few-shot evaluation | Explicit ridge solution; not interchangeable with full fine-tuning accuracy. |
| Masked-patch pretraining | Explicit original corruption and targets, including the two alternative targets; distinguished from later masked autoencoding. |
| Pooling, position and axial-attention ablations | Operational alternatives plus their evidence limits. Unspecified special-token conventions are labeled tutorial choices. |
| Model-shape study and averaged-weight evaluation | Preserve the depth/width/patch comparison and historical result conditions; define a tutorial averaging state without claiming recovery of private settings. |
| Selected structural modifications | Depth/feed-forward compression, spatial granularity, added residual branches and budgeted recovery; immediate behavior is separate from unchanged-recipe and retuned outcomes. |
| Internal representation diagnostics | Explain and define what the inspected figures measure; no causal attribution or exact figure reproduction. |
| Residual Network (ResNet), Big Transfer (BiT), Noisy Student and AxialResNet baselines | Retain comparison conditions; do not teach independent baseline systems unrelated to constructing ViT. |

## Construction and development

The original Transformer supplied content-dependent attention, position information, residual paths and per-token feed-forward processing. ViT uses its encoder concept, not the translation decoder or a causal language-model objective. It uses normalization before each branch, Gaussian Error Linear Units (GELU), learned absolute positions, and an additional class token. The class token and model-size conventions resemble Bidirectional Encoder Representations from Transformers (BERT); they are not new attention mechanisms. Compare the earlier [Transformer study](transformer-2017-attention.md), whose own reuse restrictions remain in force.

ViT §2 identifies Cordonnier et al. as a particularly close image-attention predecessor, describing full attention over small patches at low resolution. The [predecessor's primary abstract](https://arxiv.org/abs/1911.03584) establishes the earlier attention–convolution analysis; its detailed patch setup here is attributed to ViT's account, not independently reconstructed. ViT's practical change is to make moderate-resolution images manageable by larger patch tokens and test scalable pretraining and transfer. Do not equate this with inventing all image attention or all patch representations.

Compared with a convolutional classifier, the pure model removes the convolutional feature hierarchy and its local, translation-sharing structure after patch projection. All patches can exchange information in each attention layer. Patching, raster order, and two-dimensional position interpolation still encode spatial assumptions; “no image assumptions” is too strong.

## What the diagrams establish

Figure 1, p. 3, shows one shared projection for all flattened patches, a separately learned class vector, additive position vectors, repeated encoder blocks, and a head attached to the class output. The right-hand inset places normalization before attention and before the multilayer perceptron, with two distinct residual additions. Equation 4, p. 4, adds the final normalization that is not explicit in the high-level figure. An implementation that uses the original translation Transformer's post-normalization changes this method.

Figures 3–5, p. 7, use different evaluation procedures: Figure 3 reports fine-tuning, Figure 4 frozen five-shot classification, and Figure 5 transfer versus total pretraining computation. They cannot be merged into a single scaling law. Figures 7 and 10–11 show positional patterns and attention distances, not measured task necessity of particular heads. Figures 12–13 distinguish floating-point work from hardware throughput and expose the extra work of axial replacements.

## Evidence and possible causes

| Observation in the supplied version | Interpretation that survives the comparison | What remains unresolved |
| --- | --- | --- |
| Table 2: JFT-pretrained ViT-H/14 reaches $88.55\%\pm0.04\%$ ImageNet top-1; ViT-L/16 reaches $87.76\%\pm0.03\%$. Fine-tuning resolutions are $518$ and $512$, respectively, with weight averaging factor $0.9999$. | Large pretrained pure Transformers can be strong image classifiers. | Architecture alone is not isolated from schedule, optimizer, regularization, resolution or model size. Variation covers three fine-tuning runs, not three independent pretraining runs. |
| Figures 3–4: larger-data settings favor ViT relative to the tested BiT models. Figure 4 keeps the recipe fixed across JFT subsets but selects the best validation result by early stopping. | The tested recipe and model family benefit from data scale. | Data amount, diversity, labels and training choices are not universally separable. Five-shot results do not prove the same ranking after full fine-tuning. |
| Figure 5 and Table 6: ViT has favorable transfer–compute tradeoffs in the tested JFT runs; hybrids help more at lower budgets. | Global patch processing is a viable alternative to the compared convolutional designs. | Neither a universal $2$–$4$ times wall-clock advantage nor superiority over all tuned convolutional models follows. Appendix D.5 uses version-three Tensor Processing Unit (TPUv3) hardware and best batch sizes. |
| D.3, Figure 9: class-token and global-average classifiers become similar with different learning rates. | The class token is a usable learned readout, not a demonstrated necessary cause of success. | Swapping readouts without retuning is a confounded comparison. |
| D.4, Table 8: several positional encodings perform similarly in one ViT-B/16 five-shot study; no positions is worse. | Spatial information matters in that setting. | This does not prove one-dimensional positions extrapolate safely to new geometries. |

Table 2's prose overstates uniform superiority: ViT-L/16 has a Visual Task Adaptation Benchmark (VTAB) mean of $76.28$ versus BiT's $76.29$; ViT-H/14 also does not exceed ViT-L/16 on Flowers. Table 9 contains further task-specific reversals. Preserve task metrics rather than use the mean as a promise for medical, satellite, or geometric tasks.

Later work changes the decision, without uniquely identifying the original cause. [DeiT, Table 5](https://proceedings.mlr.press/v139/touvron21a/touvron21a.pdf) reports a non-distilled Base model at $83.1\%$ with ImageNet-only training and resolution $384$, while the $85.2\%$ distilled result also uses a teacher and a longer schedule. Thus “ViT requires JFT” is untenable, but teacher gains must not be attributed to patching. [Steiner et al., §§3–4](https://arxiv.org/html/2106.10270v2) find interactions between augmentation, regularization, compute and data: longer training with augmentation can match larger-data reference results; more data still improves transfer under their comparisons. This favors a compatible pretrained checkpoint for scarce labels, and a recipe-aware comparison before declaring an architecture unsuitable.

A useful unresolved attribution comparison would hold the task split, compute accounting, evaluation resolution and selection budget fixed, then compare raw-patch and hybrid inputs across both data amount and tuned regularization. No such experiment is executed here. Existing evidence supports the construction, not a unique explanation such as “attention learns the right inductive bias automatically.”

Appendix D.2/Figure 8 is the paper's direct model-shape comparison. Its reference has eight layers, $D=1024$, $M=2048$ and $P=32$. The axes show five-shot accuracy against relative computation on a logarithmic scale, not full fine-tuning or equal parameter counts. In that setting, depth gains were strongest, with diminishing returns already after about sixteen layers; representation-width changes helped least, and smaller patches gave robust gains. The authors favored proportional scaling overall and suggested emphasizing depth over width if choosing one. These are conditioned observations, not a universal architecture order.

Changing depth repeats complete blocks and increases their parameters, activation storage and work. Changing $D$ changes patch/position/readout dimensions, normalization and every attention/feed-forward map; choose a compatible head count or head width. Changing $M$ changes the two feed-forward maps and their activations. Smaller $P$ increases token count while changing the input-projection shape and positional table; it need not increase total parameters even though it increases processing. Section 10's cost expressions make those tradeoffs explicit. Compare candidate changes under the actual task's compute and selection budget rather than convert Figure 8 into an unconditional prescription.

## Implement the method

### 1. Fix the image and label contract

Let the input batch be $X\in\mathbb{R}^{B\times H\times W\times C}$, with batch size $B$, height $H$, width $W$, channels $C$, and square patch width $P$. Require $H$ and $W$ to be positive multiples of $P$ for this tutorial. Record channel order and the meaning of each channel. The original experiments use red–green–blue (RGB) channels. Decode pixels, apply the task's crop/resize, then normalize; the inspected release maps byte-range RGB to $[-1,1]$ with $(x-127.5)/127.5$.

The released training pipeline samples an image crop, resizes it to the chosen square input, and randomly flips horizontally; its evaluation path directly resizes. These are source-specific choices, not safe defaults for orientation-sensitive measurements. A concrete tutorial crop policy is: try up to ten crops with area fraction uniform on $[0.05,1]$ and aspect ratio log-uniform on $[3/4,4/3]$, choose a uniform feasible origin, otherwise use the whole image; bilinearly resize and flip with probability $1/2$ only if labels are invariant. This completes a tutorial policy without claiming recovery of every TensorFlow default or private-run transform.

For a single-label task, labels are integer class identifiers in $\{0,\ldots,K-1\}$. Keep patient, scene, subject or time-related examples together when defining train/validation/test partitions if those relationships determine deployment independence. Fit any data-derived preprocessing on the training partition only. Test examples do not select a learning rate, epoch or checkpoint.

### 2. Turn a patch into a token

Define grid sizes $G_H=H/P$, $G_W=W/P$ and $N=G_HG_W$. Raster index $i=rG_W+c$ identifies grid row $r$ and column $c$. Flatten within each patch in height–width–channel order, preserving this order when importing weights. Let $u_i\in\mathbb{R}^{P^2C}$ be that vector. A shared affine projection produces

$$
e_i=u_iE+b_E,\qquad E\in\mathbb{R}^{P^2C\times D},\quad b_E\in\mathbb{R}^{D}.
$$

The bias follows the inspected implementation; Equation 1 suppresses it. A convolution with kernel and stride both $P$, valid padding and $D$ outputs computes the same map when kernel flattening matches. Do not use stride one or share a different matrix for each location.

Prepend the trainable vector $c_{\mathrm{cls}}\in\mathbb{R}^{D}$, and add the trainable table $T\in\mathbb{R}^{(N+1)\times D}$, whose row zero belongs to the class token. Token count is $S=N+1$:

$$
Z_0=[c_{\mathrm{cls}};e_0;\ldots;e_{N-1}]+T.
$$

The class vector and table are shared across images, not recreated as independently trained values per image. A patch projection is not necessarily a compression: RGB Base/16 maps $768$ values to $768$, Large/16 maps $768$ to $1024$, and Huge/14 maps $588$ to $1280$. Patching itself is a rearrangement under the divisibility contract; information loss depends on projection rank, crop/resize and subsequent operations.

### 3. Define one encoder block

Use $L$ blocks, width $D$, $h$ attention heads with $d=D/h$, and feed-forward width $M$; require divisibility. Layer normalization acts on the last dimension of each token separately:

$$
\operatorname{LN}(z)=\gamma\odot
\frac{z-\mu(z)}{\sqrt{\operatorname{Var}(z)+\epsilon}}+\beta.
$$

Mean and population variance run over the $D$ features, not batch or sequence. Learn one scale and offset per feature for each normalization; use $\epsilon=10^{-6}$ as a stated tutorial convention. There are no running batch statistics.

For a normalized sequence $U$, compute shared affine query, key and value projections to $D$ features each, reshape to $B\times h\times S\times d$, and form

$$
A=\operatorname{softmax}_{\mathrm{key}}\!\left(\frac{QK^{\mathsf T}}{\sqrt d}\right),\qquad
\operatorname{MSA}(U)=\operatorname{concat}_{\mathrm{heads}}(AV)W_O+b_O.
$$

Multi-head self-attention (MSA) mixes every token with every token in the same image. The softmax subtracts each row maximum before exponentiation, normalizes over keys, and uses sufficiently precise accumulation. There is no causal mask, cross-image attention, or supervision on individual heads. The initial equal-valued class vector still has its own position and learns through the image loss.

For a feed-forward input $u$, use two shared affine maps, $D\rightarrow M\rightarrow D$, with $\operatorname{GELU}(a)=a\Phi(a)$ between them, where $\Phi$ is the standard normal cumulative distribution function. A library's approximate GELU must be declared when exact weight compatibility matters. Inverted dropout independently keeps an activation with probability $1-p$ and scales kept values by $1/(1-p)$ during training; inference is the identity.

~~~text
encode(tokens, training):
    z = dropout(tokens + position_table, training)
    for each layer in order:
        u = layer_norm(z, layer.attention_norm)
        q, k, v = affine_projections(u, layer.qkv)
        a = stable_softmax_over_keys(headwise_scores(q, k))
        attention = merge_heads(a @ v)
        z = z + dropout(affine(attention, layer.output), training)
        u = layer_norm(z, layer.feedforward_norm)
        u = dropout(GELU(affine(u, layer.expand)), training)
        z = z + dropout(affine(u, layer.contract), training)
    return layer_norm(z, final_norm)
~~~

Here headwise scores use the scale and shapes above. The input to this function already contains projected patches and the class vector, but not the position table; positions are added exactly once. Dropout in the chosen construction occurs at the input and after both feed-forward dense layers and attention output. Attention-probability dropout is zero, matching the inspected model configurations; a module's nonzero default is not the paper configuration. Residual gradients pass through both the identity and learned branches. No encoder state is detached.

Initialize affine kernels with Xavier uniform entries on $[-\sqrt{6/(n_{\mathrm{in}}+n_{\mathrm{out}})},\sqrt{6/(n_{\mathrm{in}}+n_{\mathrm{out}})}]$, biases to zero, normalization scales to one and offsets to zero. Initialize class vector to zero, position entries independently from $\mathcal N(0,0.02^2)$. These define the tutorial; the release uses tiny random feed-forward biases and some library-specific defaults instead. Loaded checkpoints replace initial values for compatible parameters.

| Published family | $L$ | $D$ | $M$ | $h$ |
| --- | ---: | ---: | ---: | ---: |
| Base | 12 | 768 | 3072 | 12 |
| Large | 24 | 1024 | 4096 | 16 |
| Huge | 32 | 1280 | 5120 | 16 |

These are reported scales, not recommended minima.

### 4. Connect the representation to learning and inference

Let $f$ be the final normalized class state. For the paper's pretraining head use $\tanh(fW_R+b_R)W_C+b_C$, with a declared hidden width $R$; choosing $R=D$ completes this tutorial. Fine-tuning removes both head layers and uses $fW_{\mathrm{task}}+b_{\mathrm{task}}$ with shape $D\times K$. Do not keep a mismatched old label map. Set the new kernel and bias to zero. At the first update this head gives zero loss gradient to the encoder; subsequent learned head weights allow encoder learning. This is not a reason to detach the encoder permanently.

For a single-label example with logits $o$, minimize cross-entropy $\ell(o,y)=-o_y+\log\sum_{k=0}^{K-1}\exp(o_k)$, averaged over examples. If using label smoothing, explicitly replace the one-hot target by $(1-\alpha)\mathbf 1_{k=y}+\alpha/K$ and select $\alpha$ on validation; zero smoothing is this tutorial's default, not a universal original setting.

```text
classify(X, stage, training):
    for b in [0,B):
        raw[b,0,:] = class_vector
        for r,c in [0,H/P) × [0,W/P):
            for dr,dc,ch in [0,P) × [0,P) × [0,C):
                flat[(dr*P+dc)*C+ch] = X[b,r*P+dr,c*P+dc,ch]
            raw[b,1+r*(W/P)+c,:] = flat @ E + patch_bias
    states = encode(raw, training)             # adds position_table exactly once
    f = states[:,0,:]                          # encode applies final layer norm
    if stage == pretraining: return tanh(f @ W_R + b_R) @ W_C + b_C
    return f @ W_task + b_task

single_label_loss(logits, labels, alpha):
    require count(labels) == rows(logits) > 0
    lp = log_softmax(logits, axis=classes)
    return -mean_i((1-alpha)*lp[i,labels[i]] + alpha*mean_c(lp[i,c]))
```

With one input channel, image rows $[0,1,2,3]$ and $[4,5,6,7]$ and $P=2$, the second patch is $[2,3,6,7]$ and occupies sequence row 2. A zero-initialized two-class transfer head returns logits $[0,0]$, loss $\log 2$, and zero encoder gradient on that first step. [Paper Eq. 1 and Fig. 1](https://arxiv.org/abs/2010.11929v2) [Author code at 4711b6d, `VisionTransformer.__call__`, `Encoder` and `AddPositionEmbs`](https://github.com/google-research/vision_transformer/blob/4711b6d19fe638e34bac3dc321d23bcd8b34093c/vit_jax/models.py)

For a genuinely multi-label adaptation with known binary targets, replace softmax by independent sigmoids, sum stable binary cross-entropies $\operatorname{softplus}(o_k)-y_ko_k$ over classes, and average those sums over examples. If some labels are unknown, carry a separate observed-label mask and average over observed entries; unknown is not negative. With all $K$ labels observed, that entry-mean convention equals the class-sum mean divided by $K$. Changing between these reductions changes task-gradient scale: align the reduction or recheck learning rate, clipping and optimizer behavior before comparing recipes. A nominally identical learning rate does not make them equivalent. This is a defined adaptation, not a recovered JFT loss. The inspected fine-tuning repository does not establish the private pretraining label treatment.

For every masked objective, first sum loss numerators and supervised-entry counts across the entire effective batch and all devices. Divide once by the total count; microbatches with no supervision contribute zero numerator and count. If the total count is zero, skip the update: leave parameters, decay, moments, momentum, averaging state and optimizer/update counters unchanged. The input iterator and sampling random state may advance, but the learning-rate schedule advances only on a completed supervised update. Use a finite declared attempt budget and stop with an explicit data/transform failure if too few valid updates are possible. A wholly unknown-label batch therefore causes no division and no momentum-driven drift. Mixing sums and per-microbatch means would weight supervision incorrectly.

The paper pretrains with Adam, batch size $4096$, warmup of $10{,}000$ steps, and dataset-specific settings. Table 3 uses resolution $224$, weight decay $0.1$ and linear decay for JFT, $0.03$ for ImageNet-21k, and $0.3$ with cosine decay for ImageNet-only training. JFT schedules are $7$ or $14$ epochs; ImageNet-only training is $300$ epochs. These are historical conditions, not resource-independent prescriptions.

For an explicit fresh-training tutorial choose Adam with decoupled weight decay: after the batch gradient $g_t$, update $m_t=0.9m_{t-1}+0.1g_t$, $v_t=0.999v_{t-1}+0.001g_t^2$, bias-correct both, then

$$
\theta_{t+1}=\theta_t-\eta_t\frac{\widehat m_t}{\sqrt{\widehat v_t}+10^{-8}}
-\eta_t\lambda\,I_{\mathrm{kernel}}(\theta_t)\theta_t .
$$

Initialize moments to zero; the declared decay mask selects affine/convolution kernels and excludes biases, normalization, class and position parameters. This mask and decoupling are tutorial choices, not confirmed private-run conventions. Do not substitute this update into a purported exact reproduction without resolving the original optimizer contract. Select learning rate, decay, dropout and duration jointly within a declared budget; diagnose training failure separately from overfitting.

For transfer, the inspected code and paper use momentum stochastic gradient descent: reduce gradients over the effective batch, clip their joint norm to $1$, update $v_t=0.9v_{t-1}+g_t$, then $\theta_{t+1}=\theta_t-\eta_t v_t$, without weight decay. Start new momentum at zero; do not import Adam moments. The tutorial stores optimizer state in full precision; the release permits lower-precision momentum. Accumulate unnormalized loss-gradient numerators and the declared denominator across microbatches/devices, divide once, then clip once. The denominator counts examples for ordinary classification, observed entries for partially labeled classification, valid pixels for segmentation, and selected image–patch pairs for patch-averaged reconstruction. Do not average microbatch means or clip each microbatch separately when those counts differ.

Choose total steps $T_{\mathrm{stop}}$ and warmup steps $T_w<T_{\mathrm{stop}}$ before a run. For $0\le t<T_{\mathrm{stop}}$, use $\eta_t=\eta_{\max}(t+1)/T_w$ during nonzero warmup, then a linear or cosine decay as declared: with $q=(t-T_w)/(T_{\mathrm{stop}}-T_w)$, multiply $\eta_{\max}$ by $1-q$ or $(1+\cos(\pi q))/2$. Zero warmup skips that branch. Stop after the declared steps; use validation, not test, for selecting recipes. Save parameters, optimizer moments, completed-update and attempted-batch counts, random state, label map, normalization and original grid metadata.

An optional, fully defined averaging convention maintains a second parameter copy. Initialize $\bar\theta_0=\theta_0$ at the start of fine-tuning. After each completed optimizer update, set $\bar\theta_{t+1}=\rho\bar\theta_t+(1-\rho)\theta_{t+1}$, with $\rho=0.9999$ when illustrating the reported factor. Average every floating trainable parameter, including the new head, class vector, positions and normalization affine parameters; exclude optimizer moments and counters. Continue optimization from live $\theta$, never from $\bar\theta$. Save both copies and the update count; use the averaged copy for all validation and final inference when this recipe is selected, without changing that choice after viewing test results. It adds order $\Pi$ state and work per update. Initialization, start time, eligible parameters and bias correction are not fully specified by the paper; this no-bias-correction convention is a tutorial, not a verified reconstruction of the headline runs. The basic tutorial uses live, unaveraged parameters unless this option is explicitly enabled.

For a historical transfer example, Table 4 uses batch $512$, no decay, global gradient clipping at $1$, and usually resolution $384$. ImageNet uses $20{,}000$ steps and rates $\{0.003,0.01,0.03,0.06\}$; CIFAR uses $10{,}000$ steps and $\{0.001,0.003,0.01,0.03\}$; Pets/Flowers use $500$ steps with that latter grid. The paper selects rates on training-derived holdouts, then refits on the whole permitted training partition. Its VTAB setting is $2500$ steps and rate $0.01$, selected across task validation sets. These are examples of a selection procedure, not defaults for a new batch size or domain. The Table 2 ImageNet exceptions above use different resolutions and averaging; the worked $384$ example below describes ordinary grid adaptation, not their full recipe.

For a new transfer task, begin from a compatible checkpoint and allocate a fixed validation/search budget. Compare a small logarithmic learning-rate bracket at a fixed input geometry and duration; expand it only if its best result is at a boundary. Loss divergence or nonfinite gradients calls for checking input scale, precision and normalization before reducing the rate. Persistently poor training fit can justify a longer schedule or a different rate; good training fit with worsening validation supports earlier stopping or reduced adaptation capacity. Change geometry or regularization in separate comparisons so the cause of a change remains interpretable. Once promising settings emerge, spend the remaining budget on their interactions. No candidate count or rate is universally optimal.

~~~text
fit(training_partition, validation_partition, recipe):
    initialize or load compatible parameters
    replace the complete head when transferring
    initialize the optimizer for this stage
    completed_updates = 0
    attempted_batches = 0
    while completed_updates < update_limit and attempted_batches < attempt_limit:
        obtain training examples and apply training-only transforms
        attempted_batches += 1
        if using masked supervision, check effective-batch label count
        if using masked supervision and that count is zero:
            continue without changing learning state
        logits = classify(images, stage, training=true)
        loss = single_label_loss(logits, labels, alpha) for single-label supervision
        for a masked or multilabel task use its supervised-entry loss below or above as specified
        differentiate through head, encoder and input projection
        reduce loss/gradients over the declared effective-batch denominator
        use the learning rate indexed by completed_updates
        apply the stage's clipping and update rule once
        update the averaged parameter copy if that option is enabled
        completed_updates += 1
        at declared checkpoints, evaluate the validation partition
    if completed_updates < update_limit:
        report a data/transform failure and terminate this candidate
        exclude it from completed-recipe selection and final testing
    choose a recipe using validation results under the fixed search budget
    retrain on the allowed combined training data if the protocol specifies it
    evaluate the held-out test partition with the final fixed model
~~~

All validation and inference disable dropout and augmentation randomness. Count all evaluation examples, including a partial last batch; the tutorial intentionally avoids the release's dropped evaluation remainder. Single-label inference chooses the largest logit; calibrated probabilities or multi-label thresholds require their own validation and are not supplied by the paper's top-1 metric.

### 5. Transfer to a new image grid

Keep $P,C,D$ and the encoder architecture compatible with the checkpoint. Changing image resolution changes $G_H,G_W,N$; it does not by itself change the projection matrix. Split class position $T_0$ from patch positions, reshape the latter using the recorded old two-dimensional grid, interpolate only that grid, flatten in the same raster order, and concatenate the unchanged class position. The class vector is another parameter and is also retained.

For an explicit bilinear convention, new row $r$ maps to old coordinate $a=r(G_H-1)/(G'_H-1)$, or $a=0$ when $G'_H=1$; similarly map column to $b$. Set $a_0=\lfloor a\rfloor$, $a_1=\min(a_0+1,G_H-1)$ and $\delta_a=a-a_0$, with analogous column values. Interpolate the four feature vectors using weights $(1-\delta_a)(1-\delta_b)$, $(1-\delta_a)\delta_b$, $\delta_a(1-\delta_b)$ and $\delta_a\delta_b$. This endpoint-aligned tutorial convention must be matched when importing a library implementation; the release calls order-one SciPy zoom and assumes square grids.

~~~text
adapt_checkpoint(checkpoint, old_grid, new_grid, new_class_count):
    verify width, layers, heads, channels, patch size and parameter layout
    retain projection, encoder, normalization and class-vector parameters
    separate the class-position row from the old position table
    reshape patch positions using old_grid, never a guessed square root
    interpolate each position feature over the two grid axes
    flatten with the original patch order and restore the class-position row
    discard both pretrained head layers
    create zero-initialized linear task head
    create fresh transfer optimizer state
~~~

For Base/16 at $224\times224$, there are $14\times14=196$ patches and $197$ tokens. At $384\times384$, there are $24\times24=576$ patches and $577$ tokens, while each flattened RGB patch still has $768$ values. Each attention head changes from a $197\times197$ to a $577\times577$ matrix. Interpolating all $197$ old rows as one sequence would mix the class position into image geometry.

An input of $230\times224$ violates the chosen divisibility contract. Do not silently discard its last six rows. Choose a documented crop/resize or implement a padding policy with an explicit validity contract. Interpolating positions does not fix dropped pixels. A $12\times16$ old grid and a $16\times12$ grid have equal token counts but different geometry; shape equality cannot identify the right mapping.

### 6. Hybrid features instead of raw patches

The paper uses a ResNet/BiT-style convolutional front end, not unmodified BatchNorm ResNet. For the concrete width-one hybrid, use a $7\times7$ standardized convolution with $64$ outputs and stride $2$, group normalization, rectified linear activation, then $3\times3$ max pooling with stride $2$. Use same padding consistently. Omit biases in all standardized stem, bottleneck and shortcut convolutions, as in the inspected release; the separate final feature projection remains affine with its declared bias. Standardize each convolution output filter over spatial and input-channel axes as $(w-\operatorname{mean}w)/(\operatorname{std}w+10^{-5})$; keep the underlying weight trainable and differentiate through this transform. Group normalization uses $32$ channel groups, computes mean/variance over each group's channels and spatial positions within one image, then applies per-channel learned scale/offset. Use population variance and the tutorial $\epsilon$ above; channels must divide into groups.

A bottleneck of width $b$ performs standardized $1\times1$ convolution to $b$ channels, group normalization and activation; then standardized $3\times3$ convolution to $b$ with the block's stride, normalization and activation; then standardized $1\times1$ convolution to $4b$ and normalization. Add the shortcut and activate. When stride or channel count changes, the shortcut uses a standardized $1\times1$ convolution at that stride followed by group normalization. Initialize the last branch normalization scale to zero, other scales to one. These operations follow the inspected release; they are not interchangeable with the earlier ResNet report's batch-statistic behavior.

For total image stride $32$, stage counts are $(3,4,6,3)$ with bottleneck widths $(64,128,256,512)$. For stride $16$, use counts $(3,4,9)$ and widths $(64,128,256)$: move the final stage's three blocks into stage three, rather than merely delete them. Stage one's first stride is one; later stages begin at stride two. Subsequent blocks use stride one. Apply a shared $1\times1$ feature projection to $D$, flatten its spatial grid, prepend the class token and continue with the same encoder. Train the front end jointly unless explicitly choosing a frozen-feature adaptation.

The hybrid suffix denotes total image downsampling, not a raw-image patch kernel. At $224$, the stride-$16$ hybrid supplies $14\times14$ feature tokens; their channels and receptive fields differ from raw $16\times16$ RGB patches. Raw-patch embedding weights cannot be loaded into this feature projection just because sequence lengths match. The lower-stride hybrid produces four times as many tokens as stride $32$, and about sixteen times the attention-pair count, in addition to a different convolutional workload.

### 7. Frozen-feature few-shot classification

The paper's scaling diagnostics sometimes freeze the encoder and solve regularized least squares, using $k$ labeled examples per class. This is neither gradient fine-tuning nor training a softmax head to convergence.

For a complete tutorial convention, extract final normalized class features with dropout disabled, center each feature using the support-set mean, and center target columns likewise. Let $F\in\mathbb{R}^{n\times D}$ and $Y\in\{-1,1\}^{n\times K}$ before centering; the true class has target $1$, other classes $-1$. For $\lambda>0$, solve

$$
W=(F^{\mathsf T}F+\lambda I)^{-1}F^{\mathsf T}Y
$$

on the centered arrays, using a positive-definite linear solver rather than forming an inverse. Equivalently, if $n<D$, solve $(FF^{\mathsf T}+\lambda I)A=Y$ and set $W=F^{\mathsf T}A$. At prediction, subtract the saved support mean, compute scores and add the saved target mean, then take the largest class score. The means implement an unpenalized intercept; centering is a declared tutorial convention, not verified private evaluation code.

Select $\lambda$ using a disjoint labeled validation partition or nested support-only folds; never select it from query/test labels. Preserve label availability when comparing shot counts. The exact paper selection grid and feature normalization were not recovered, so this teaches the evaluation method without claiming score reproduction. Feature extraction processes the support and evaluation images; solving the smaller system still requires feature storage and multiplication.

A concrete search convention is to use a positive logarithmic bracket around the support-feature scale $\operatorname{tr}(F^{\mathsf T}F)/D$; if this scale is zero, the centered features contain no distinguishing signal, so report that failure rather than infer a useful regularization value. Expand the bracket if the validation optimum remains at an edge. With one support example per class, folds that remove a class are unsuitable for class-preserving selection: use a separately declared validation set or fix $\lambda$ using earlier permitted tasks before inspecting this query set. Extra validation labels count as part of the supervision budget.

### 8. Original masked-patch pretraining

Appendix B.1.2 selects half of patch positions. Among selected positions, replace the projected embedding by a learned mask vector with probability $0.8$, by another patch embedding with probability $0.1$, and leave it unchanged with probability $0.1$. Add positions afterward; retain the class token and the full sequence. Predict targets at every selected position, including unchanged selections. The paper does not remove selected tokens to accelerate the encoder.

For a concrete RGB target convention, keep a copy of the augmented but unnormalized pixels in $[0,1]$. Average each color within the original patch, quantize each mean with $q_c=\min(7,\lfloor8\mu_c\rfloor)$, and map to class $64q_R+8q_G+q_B$. This yields $512$ classes. Bin boundaries and class ordering are tutorial choices; the paper specifies three bits per channel but not these details.

~~~text
masked_patch_step(batch, target_kind):
    numerator = 0; count = 0
    for image in batch:
        pixels = RGB patches from clean augmented unit-range image, in raster order
        clean[j] = flatten(normalize_input(pixels[j])) @ E + patch_bias for every j
        content = copy(clean)                       # a differentiable copy
        require len(clean)>=2
        J = sample_without_replacement(range(len(clean)), floor(len(clean)/2))
        for j in J:
            r = uniform(0,1)
            if r < 0.8: content[j] = mask_vector
            else if r < 0.9:
                k = uniform_choice(all indices except j)
                content[j] = clean[k]               # gather original A even if A was masked
        F = encode(prepend(class_vector, content), training=true)  # adds positions once
        for j in J:
            h = F[1+j]; label_pixels = stop_gradient(pixels[j])
            if target_kind == regression:
                diff = affine_pixel_head(h)-flatten(label_pixels)
                numerator += sum(diff**2); count += len(diff)
            else:
                cells = [label_pixels] if target_kind == mean_color else split_grid(label_pixels,4,4)
                for t,cell in enumerate(cells):
                    q = min(7,floor(8*spatial_mean_RGB(cell)))
                    y = 64*q.R + 8*q.G + q.B
                    o = h @ color_kernel[t] + color_bias[t]       # 512 columns per cell
                    numerator += logsumexp(o)-o[y]; count += 1
    n = global_sum(count); require n>0
    return global_sum(numerator)/n                 # Adam updates all parameters on its path
~~~

If A is masked and B draws A as its replacement, B receives the original projected A and the gradient can reach A's projection. A solid-red clean B has target $64\cdot7=448$ even after replacement. This paper-only pretraining reconstruction uses the source and quantization conventions below. [ViT Appendix B.1.2](https://arxiv.org/abs/2010.11929v2)

Require at least two patches and a nonempty selected set; the tutorial excludes the replacement target itself when sampling another patch. The source does not specify the replacement pool. Take random replacements from the clean projected tensor before corruption, preserving its gradient path; targets and sampling choices are detached, but replacement embeddings are not detached in this chosen implementation. The mask vector is trainable and shared. Use the initialization and Adam update already defined, initialize the mask vector from $\mathcal N(0,0.02^2)$, and choose a fixed schedule. The reported preliminary run used one million steps, batch $4096$, peak learning rate $2\cdot10^{-4}$, $10{,}000$ warmup steps and cosine decay.

Two alternatives in B.1.2 share this corruption/encoder. For the $4\times4$ target, require $P$ divisible by four, average each of sixteen equal spatial cells, quantize each RGB average as above, predict sixteen independent $512$-class distributions from each selected patch state, and average their cross-entropies. Area averaging is the tutorial's explicit downsampling choice. For full-patch regression, project each selected state to $P^2C$ values and minimize the mean squared error over those clean pixel targets, selected patches and images. Neither option changes the number of encoder tokens. After pretraining, remove the patch-prediction head and mask vector from the classification path and use all uncorrupted image patches with the task head.

The mean-color target cannot distinguish two patches with the same quantized average but different internal structures. The paper's $79.9\%$ ImageNet result follows masked-patch pretraining of ViT-B/16 on JFT, with the million-step schedule above, and downstream fine-tuning. It is a preliminary method-specific outcome, not a verdict against all self-supervision. B.1.2 separately reports diminishing returns after approximately $100{,}000$ pretraining steps and similar gains with ImageNet pretraining; those observations are not the exact conditions of the headline run. [Masked Autoencoders, §3](https://arxiv.org/html/2111.06377v3) later use a visible-token encoder, a separate decoder and pixel reconstruction. That changes the objective and computation; importing token removal into the procedure above would create a different method.

### 9. Other ablations and diagnostics

**Global average pooling.** Remove the class vector and its position row. Encode the $N$ patch tokens, normalize them as above, average their final states, and attach the declared pretraining or transfer head. Train all retained parameters and reselect learning rate. This is the concrete readout alternative; it does not imply the class token is faulty.

**Absolute position variants.** With no position information, omit the table; attention and pooling cannot infer the ordering of otherwise identical patch content from token order alone. For factorized two-dimensional positions, require even $D$, learn row and column tables of width $D/2$, and concatenate the corresponding vectors at each patch. Keep a separately learned class-position vector. At a new grid, interpolate each axis table separately. To add positions at each block, define distinct tables per block or one shared table and add it at the start of each block, omitting the once-only stem addition in this variant. Repeated addition is not interchangeable with adding once.

**Relative-position ablation.** D.4 describes a one-dimensional query-dependent relative term, not the later common scalar two-dimensional bias. A complete tutorial form learns $R_\delta\in\mathbb{R}^{h\times d}$ for offsets $\delta\in[-(N_{\max}-1),N_{\max}-1]$, with fixed supported maximum patch count $N_{\max}$. For patch query $i$ and key $j$, add $Q_i\cdot R_{i-j}/\sqrt d$ to that head's content logit before softmax. Set this term to zero for every pair involving the class token; reject grids beyond the declared range rather than invent unseen offsets. Reuse the same table in every layer, initialize its entries from $\mathcal N(0,0.02^2)$, learn it through the task loss and omit the absolute table. Sharing, scale, class handling and range are tutorial conventions where D.4 is silent. Raster offsets confuse some geometric relations: the last patch of a row and the first of the next have adjacent indices but need not be spatial neighbors.

**Axial alternative.** D.6 replaces a global attention-plus-feed-forward block by a row attention-plus-feed-forward block followed by a column attention-plus-feed-forward block. For a fully defined tutorial, use the pooling readout, no class token, and an absolute patch-position table. Reshape to $B\times G_H\times G_W\times D$. Group rows as $BG_H$ independent sequences of length $G_W$, apply a pre-normalized attention residual and feed-forward residual, restore the grid, then group columns as $BG_W$ sequences of length $G_H$ and apply a second independently parameterized block. Restore the grid after each operation, repeat the paired layer $L$ times, normalize, pool, and classify. Train all row/column parameters; each pair has two feed-forward networks. This defines an adaptation consistent with the stated axial ordering, not a recovered exact classifier for Figure 13, whose special-token treatment is not specified.

**Attention distance and rollout.** A reproducible distance convention discards class query/key entries, renormalizes each remaining attention row over patch keys, weights Euclidean distances between patch centers in input-pixel units, then averages over valid query-image pairs separately for each head/layer. Check retained patch mass before dividing: if it is zero in finite precision, mark that query's distance undefined and exclude it from the mean; report the number of valid and excluded query-image pairs for each head/layer. If none remain, report no mean rather than zero distance. Figure 11 used $128$ images; the report's class exclusion and renormalization are declared conventions, not verified figure code. A rollout convention averages heads, adds an identity residual, row-normalizes and computes $R_\ell=\widetilde A_\ell R_{\ell-1}$ from $R_0=I$. Reshape the final class row's patch entries to the grid. These are routing approximations: they omit value transformations, nonlinearities and task-specific causal interventions. The supplied D.8 describes head averaging and recursive multiplication but leaves residual details unstated; [Abnar and Zuidema](https://aclanthology.org/2020.acl-main.385/) supplies the related approximation context.

The other Figure 7 panels show principal components of the learned RGB patch filters and cosine similarity between positional vectors; Figure 10 compares positional-similarity patterns under different training settings. The filter panel concerns directions in patch input space, while each similarity tile compares one spatial position to the grid. They do not measure predictive importance. This report interprets these panels but does not claim a reusable principal-component plotting recipe or recovery of their centering/display conventions.

### 10. Account for the complete cost

Let $\Pi$ be trainable parameter count and retain batch size $B$, token count $S$, width $D$, feed-forward width $M$, head count $h$ and depth $L$. Ignoring lower-order biases and normalization, a forward encoder layer uses work proportional to

$$
B(4SD^2+2S^2D+2SDM).
$$

The terms represent query/key/value and output projection, score/value attention products, and the two feed-forward maps. Raw patch projection adds $BNP^2CD$; the head adds its own dense work. Standard materialized attention stores $BhS^2$ attention values per layer plus token and feed-forward activations. Fused/recomputed implementations can change storage and constants without changing the mathematical method; no particular kernel speed is assumed.

Full training includes backpropagation, gradients for all trainable parameters, optimizer reads/writes across $\Pi$, moments (two for Adam, one for momentum), parameters, and retained activations across layers unless recomputed. Global clipping scans all gradients; optional weight averaging adds a full parameter copy and update. Data loading, augmentation, checkpoint writes, repeated validation and recipe search add work. A wholly frozen encoder feeding only a trained head avoids its backward pass but still computes all feature-extraction forwards. Frozen blocks after an internal trainable branch still need input derivatives, as described in the branch adaptation below. Ridge training adds system construction and solution. For $n<D$, the dual ridge solve has order $n^2D+n^3+nDK$ work in addition to extraction, and stores features plus its system.

At fixed $P$, doubling both image sides approximately quadruples patch count and multiplies attention-pair work by sixteen, while projection/feed-forward work grows about fourfold. That is not sixteen times the total runtime. For $224\rightarrow384$ with Base/16, the exact pair-count ratio is $(577/197)^2$, about $8.58$.

For an axial pair without a class token, attention interaction work is proportional to $2BN(G_H+G_W)D$, versus $2BN^2D$ globally, but projections grow from $4BND^2$ to $8BND^2$ and feed-forward work from $2BNDM$ to $4BNDM$. With small grids and wide representations, the doubled dense work can dominate. D.6's actual replacements cost more in its experiments; fewer attention pairs alone are insufficient for a resource recommendation.

## Use and adapt the method

| Scenario | Preserve | Replace or decide | Invalid shortcut and adjustment signal |
| --- | --- | --- | --- |
| A new natural-image classification task | Shared patch projection, spatial grid, image loss | Replace full head; match checkpoint normalization and patch size; choose resolution and learning rate on validation. | A shape-compatible head does not imply matching class identities. Overfitting with good training fit suggests adapting regularization or freezing decisions, not automatically enlarging the model. |
| Satellite or medical image classification | Token objects must represent spatially meaningful patches | Preserve physical scale/aspect ratio where meaningful; select channels, crop policy, class targets, subject/scene splits and spatial positions. | Orientation or color changes may alter labels. A pretrained RGB projection cannot directly accept arbitrary bands; architecture reuse is easier than weight reuse. |
| Spectrogram classification | Two-dimensional token grid and shared computation | Treat axes as time and frequency, document patch durations/bands, choose label-preserving transforms and normalization. | Square image resizing can distort time/frequency semantics. Equal tensor shape does not establish RGB-weight compatibility. |
| Dense spatial prediction | Patch-aligned outputs and their raster order | Retain final patch states; replace class readout with a per-patch spatial head and explicit output alignment below. | A class-token output cannot itself identify every pixel. Coarse predictions may miss small structures even when classification is good. |

A complete channel adapter for a pretrained RGB encoder can map $C'$ measured channels to three learned channels independently at each pixel with a $C'\times3$ affine map. Initialize it from a known physical RGB mapping if one exists; otherwise initialize and train it jointly, with no claim that its inputs already match pretrained colors. Fit channel scaling on training data. This preserves the original projection shape while creating a new learned input distribution; compare with a newly initialized $P^2C'\times D$ projection under the same training budget. The adapter's three-dimensional output is a real rank bottleneck if the task needs more independent channel combinations.

For a concrete segmentation starting point, require a raw image of size $H_0\times W_0\times C$, a categorical target $Y_0\in\{0,\ldots,K_{\mathrm{seg}}-1\}^{H_0\times W_0}$ and a Boolean observation mask $V_0$ on the same raw pixel grid. Values of $Y_0$ where $V_0$ is false are ignored. If annotations use another coordinate system, obtain its mapping before applying this procedure; matching array shapes alone do not establish alignment.

Sample the crop, resize and optional horizontal flip once per example and apply that geometry to all three arrays. Record the integer crop origin $(r_0,c_0)$, crop size $(h_c,w_c)$ within the raw image, output size $(H,W)$ divisible by $P$, and the flip flag. For destination pixel $(r,c)$ after the optional flip, let $c^*=W-1-c$ if flipped and $c^*=c$ otherwise. The shared source coordinates are

$$
a=r_0+\frac{r(h_c-1)}{H-1},\qquad
b=c_0+\frac{c^*(w_c-1)}{W-1}.
$$

For a singleton output axis, use its crop-origin coordinate instead of dividing by zero. Bilinearly sample image channels at $(a,b)$, then apply the encoder's channel normalization. Sample both $Y_0$ and $V_0$ at the same nearest raw pixel, using $\lfloor a+1/2\rfloor,\lfloor b+1/2\rfloor$ clamped to the crop bounds. Do not interpolate class identifiers or Boolean masks as continuous intensities. Photometric augmentation affects only image channels and must preserve the target meaning. Permit the flip only when the class semantics remain valid; left/right-specific labels may require a separately defined relabeling. This baseline uses an in-bounds crop and resize, without padding. An extension with out-of-field/padded coordinates must mark those output positions invalid and exclude them from the loss.

Remove the image head, retain normalized patch outputs, apply a shared affine map from $D$ to $K_{\mathrm{seg}}$ logits at every grid location, and reshape to the patch grid. Initialize the new head's kernel and bias to zero and create fresh transfer optimizer state. Bilinearly interpolate each class-logit field to $(H,W)$ with Section 5's endpoint-aligned convention. Train encoder and head with Section 4's transfer update and cross-entropy against the transformed categorical target, only where its transformed validity mask is true. Sum the loss numerator and valid-pixel count over the effective batch and use the common skip policy when the count is zero.

At evaluation, disable dropout and random augmentation; the default whole-image resize covers the raw grid. If deliberately evaluating a crop, undo the flip on logit fields, resize them back to $(h_c,w_c)$ using the same coordinate convention and place them at $(r_0,c_0)$ in raw-image coordinates. Return a separate coverage mask that is false outside the crop. Take the largest class logit only after this restoration; missing regions are unpredicted, not background. Evaluate only where raw labels are observed and predictions have coverage. Report the covered fraction of all raw pixels and the covered fraction of observed-label pixels; if no raw labels are observed, the latter fraction is undefined. Whenever no pixels are both observed and covered, the task metric is undefined, even if labels exist elsewhere in the image. A cropped score is not a full-image score. This tutorial supplies no tiling/fusion procedure to recover discarded regions.

For a boundary example, a raw $4\times4$ label grid with its only positive pixel at $(1,1)$ is cropped to rows and columns $1$ through $2$, giving a $2\times2$ output with no resize. That pixel becomes $(0,0)$, or $(0,1)$ after a horizontal flip. The observation mask follows exactly the same mapping. Restored predictions cover only those four original pixels. An entirely unobserved crop contributes no loss/count and triggers no independent division by zero. The smooth logit upsampling defines a coarse baseline, not a published ViT segmentation result; it cannot supply arbitrary fine boundaries. Finer patches or a learned dense decoder change both capability and cost.

Decide architecture and checkpoint reuse separately. Width, head organization, projection flattening, normalization, positions, and label maps are part of a checkpoint contract. Changing $P$ changes projection shape as well as position-grid size. [FlexiViT, §§3.2–3.5](https://arxiv.org/html/2212.08013v2) trains across patch sizes and adapts both kernels and positions; it is a nearest existing remedy, not evidence that arbitrary position interpolation makes an ordinary ViT patch-flexible.

## Choose and implement structural changes

The following choices address three distinct needs: reduce model work without silently changing tensor meaning; change spatial detail while reusing a checkpoint; and add task-specific capacity without initially disturbing an existing predictor. They connect structural edits to training decisions. They are implementable tutorial constructions, not measured improvements. Original Appendix D.2 supports investigating depth, widths and patch size, but does not establish which trained blocks or neurons are safe to remove.

| Need | Selected change and reason | Other changes and scope |
| --- | --- | --- |
| Lower latency, memory or model size | Reduce complete blocks or feed-forward width; these remove different computations. Consider a fresh narrower residual stream if those changes cannot meet the budget. | Changing the number of heads at fixed $D$ repartitions dot products; it does not remove the four dense attention projections. It is not a substitute for shrinking $D$. |
| Preserve useful image detail under a token budget | Distinguish changing resolution from changing patch width; their checkpoint and information contracts differ. | Channel adaptation, coarse segmentation and axial interaction already have complete procedures above. They address different input or output constraints. |
| Adapt while retaining a useful checkpoint | Add a bounded residual branch at selected blocks, with explicit initialization and training phases. | Moving normalization, changing activation or replacing addition with concatenation alters the base method more broadly. No supplied deployment need or ViT comparison establishes a reason to prefer those substitutions here; retain the base operations rather than prescribe every possible replacement. |

The class-token versus pooling choice is already defined in Section 9 and supported by the original learning-rate-sensitive comparison. Apply the comparison and schedule rules below to it too. There is no universal depth/width priority, mandatory expansion ratio, or rule that more adapters are always better.

### Separate three questions before choosing a modification

**At conversion:** for the same input contract, deterministic evaluation mode and compatible output meaning, are the original and converted functions equal, approximately equal, or deliberately different? A retained task head allows direct output comparison. If both heads are newly initialized to zero, equal initial logits say nothing about preserved encoder features; compare the representation entering the head as well. A formal equality concerns the conversion instant, not later optimization. [Net2Net, §§2.2–2.4](https://arxiv.org/html/1511.05641v4) supplies particular widening and deepening transformations; its identity-insertion condition does not generally hold for GELU, and it does not justify deleting trained ViT blocks.

**With the old recipe:** compare original and changed architectures while holding unaffected conditions fixed: permitted data, preprocessing, objective, effective batch, optimizer convention, duration and selection rule. Declare the intended change first; for a resolution experiment, the changed resize geometry is part of that change. If memory limits also force a different effective batch, identify that additional difference instead of calling the recipes identical. Start both recovery runs from their declared converted/copied parameters and fresh optimizer state; compare with the same head replacement if labels changed. This asks whether the edit works with that recipe, not whether its maximum attainable quality is lower. Reusing old moments only in the unchanged control would also change the recovery conditions.

**After retuning:** compare targeted settings within a declared resource and selection budget. If claiming the new architecture is preferable, give the old architecture comparable tuning opportunity or retain that uncertainty. Equal update counts measure a different question from equal training cost when architectures have different per-step work. Include failed candidates and validation in development cost. Persistent degradation after finite tuning can support a practical rejection under that budget, but cannot by itself identify lost capacity, broken information paths or optimization failure. These comparisons are future decision procedures, not experiments performed for this report.

### Reduce depth or width without confusing the operations

For a target of $L'$ complete blocks, with $1\le L'\le L$, a reproducible checkpoint baseline keeps blocks in their original order. For $L'>1$, keep zero-based indices $i_k=\lfloor k(L-1)/(L'-1)+1/2\rfloor$ for $k=0,\ldots,L'-1$; for $L'=1$, keep the last block. This evenly distributed selection is a declared starting convention, not an importance ranking. Copy each chosen block's attention, both normalizations, feed-forward maps and biases; also copy the patch projection, class/position vectors, final normalization and compatible head. Rebuild the block sequence and discard removed blocks and all optimizer state. For $12\rightarrow6$ blocks this keeps $(0,2,4,7,9,11)$; for $L'=L$ it is the original sequence.

Removing a block removes one attention exchange and one nonlinear token transformation. Every retained attention block still has global spatial access, but fewer successive transformations need not solve the same composition. Residual paths do not make deletion function-preserving unless the omitted block actually acts as identity on the required inputs. Neighboring retained blocks now receive different feature distributions; normalization alone does not prove compatibility. Train all retained parameters using the recovery procedure below. From scratch, instantiate $L'$ blocks with Section 3's initialization instead of copying them.

To reduce feed-forward width from $M$ to $M'$ with $1\le M'<M$, retain a recorded subset $J$ of $M'$ hidden coordinates separately for each block. A fixed-seed uniform sample without replacement provides a reproducible baseline that makes no claim to select the best neurons. Sort $J$ and use the same order in every slice. With row-vector inputs, copy $W_1'=W_1[:,J]$, $b_1'=b_1[J]$, $W_2'=W_2[J,:]$ and $b_2'=b_2$; keep $D$, attention, normalizations and all other weights unchanged. Do not slice only the first projection or renormalize the remaining weights without declaring another method change.

For a fixed normalized token $u$, the removed contribution before dropout is $\sum_{j\notin J}\operatorname{GELU}(uW_{1,:,j}+b_{1,j})W_{2,j,:}$. It is generally nonzero. This edits the nonlinear features available at each token; it leaves attention exchanges present. At $M'=M$ with all coordinates retained, the construction recovers the original map. Parameter savings in the two kernels are $2D(M-M')$ per block, with $M-M'$ fewer hidden biases; forward work falls by $2BSD(M-M')$ per block. Complete-block removal also saves that block's attention and normalization work. Both reduce trainable-parameter state; actual latency still depends on hardware and shapes.

If the residual width $D$ itself must shrink, the complete straightforward route is a new model: choose a positive $D'$ and a head count $h'$ dividing it, declare $M'$ separately, and rebuild projection, positions, class vector, all normalizations, query/key/value/output maps and head at those dimensions. Keep the other architecture choices and use the earlier initialization, task objective and fresh-training update. Copying arbitrary coordinates is not a justified checkpoint conversion: layer normalization's mean/variance domain and head partition change too. A claim that a narrower model preserves a given checkpoint would require a valid representation/parameter mapping, which this report does not supply; that checkpoint-preservation request remains direction-only. To proceed, establish how the specific checkpoint's normalization and attention computations can be preserved, or explicitly relax exact preservation and define recovery training. A general exact mapping need not exist. The fresh-model route is fully defined and does not inherit a pretraining benefit.

Change one structural factor first when attribution matters, then test combinations only when the first comparison justifies them. Use measured resource pressure and the work expressions to choose the first factor: fewer tokens mainly attack pair interactions, smaller feed-forward width attacks dense token processing, and fewer blocks reduce both while removing sequential refinement. No observed outcome here establishes which loses the least task quality.

### Change spatial granularity with the right recovery conditions

At fixed $P$, increasing input height or width keeps patch-kernel shape. Copy the kernel and interpolate the spatial position table using Section 5; keep the class position separate. This preserves parameter compatibility, not the function on a different image grid. More tokens allow finer coverage of the resized image and increase attention work; changed cropping or physical scale may instead remove useful content. With a memory-limited microbatch, preserve the effective batch through the earlier numerator/count accumulation if affordable. Otherwise declare the changed batch and reselect training settings; do not treat the old learning rate as automatically equivalent.

Changing $P$ changes each token's pixel support and the projection input width. A complete ordinary-checkpoint baseline initializes a new projection for the new $P^2C\rightarrow D$ map, copies the class vector and encoder, interpolates positions to the new grid, and keeps or replaces the head according to label meaning. Train the new projection and retained encoder jointly with fresh state. This deliberately abandons the old patch projection; position interpolation alone cannot preserve it. Compare with the separately trained front ends in [Specific limits and candidate improvements](#specific-limits-and-candidate-improvements) or an actually compatible FlexiViT checkpoint when that route is available. Do not describe this reinitialization as FlexiViT's kernel transformation.

For either edit, first inspect image/label alignment and the new token count. Then compare learning rate and warmup while holding geometry fixed; a new random projection is a reason to examine early feature/update scale, not a reason to prescribe a universal multiplier. If tiny structures disappear before projection, learning-rate tuning cannot recover those missing pixels; increase retained spatial detail or change the crop/patch construction. If representations are present but loss diverges immediately, inspect scale, clipping and updates before attributing the result to insufficient capacity. Source evidence still does not identify a universal minimum patch size for a new domain.

### Add a residual branch while preserving the initial predictor

A useful related method is [AdaptFormer, §3.2, Figure 2 and §4.5/Table 3](https://arxiv.org/html/2205.13535v3): it adds bottleneck branches alongside feed-forward computation and studies insertion positions, widths and scaling. Its ViT-B/16 results on Something-Something V2 favor later over earlier blocks in the compared six-branch configurations; this does not establish that later insertion is best for medical images. Figure 6 also distinguishes parallel and sequential placement. The tutorial below uses a separate branch after a complete block with GELU and its own normalization; it is not an exact AdaptFormer reconstruction or a novel-method claim.

Choose a nonempty set $\mathcal A$ of block indices and integer bottleneck width $1\le r\le D$. After selected block $\ell$ produces token tensor $z$, apply

$$
a=\operatorname{GELU}(\operatorname{LN}_{a,\ell}(z)A_{\downarrow,\ell}+b_{\downarrow,\ell}),
\qquad
z'=z+\alpha(aA_{\uparrow,\ell}+b_{\uparrow,\ell}),
$$

where $A_{\downarrow,\ell}\in\mathbb R^{D\times r}$, $A_{\uparrow,\ell}\in\mathbb R^{r\times D}$ and bias widths are $r$ and $D$. Use an independent token-wise normalization with the earlier population variance and $\epsilon$, scale one and offset zero. Initialize the down map with the earlier Xavier rule, both biases and the up map to zero, and use fixed $\alpha=1$. Share each branch across tokens but not blocks. Add no branch dropout. Retain the class token, positions, existing block order and final normalization.

The residual addition is exactly identity initially for finite inputs. With the same input processing and original head, the complete deterministic predictor is initially unchanged. With a replaced head, only the encoder-preservation statement remains. For a loss derivative $g$ at $z'$, the up-map gradient is $\alpha a^{\mathsf T}g$, summed over batch/tokens. It can be nonzero at initialization; the task-loss gradients of the down map and new normalization are zero while the up map is zero. They can learn after the up map changes. If the new task head also starts at zero, the earlier head-gradient delay applies first. Do not initialize both projections to zero or add a zero fixed scale: these choices prevent the intended feature-dependent branch from starting to learn. Bias updates alone do not supply that missing feature path.

Begin with a single branch after the last block when the purpose is inexpensive nonlinear adaptation of the final representation. It cannot add another cross-token interaction. If the needed change must influence attention, put a branch before a remaining attention block, which lets subsequent blocks mix the changed features. Record the selected indices and compare placements with the same number and width of branches before claiming a position advantage. More branches add capacity and work; they also alter the optimization problem. There is no fixed recommended $r$: choose a feasible width from the trainable-state budget, and bracket smaller/larger widths only if their quality/work tradeoff changes the decision.

Freeze the original encoder, including normalization affine parameters, positions and class vector, by excluding them from optimizer updates and decay. The task head remains trainable. Disable encoder dropout for this adaptation recipe; keep it disabled during the optional joint phase below to isolate unfreezing. Use the same frozen/dropout-disabled encoder in the head-only control. A comparison with the original full-tuning recipe changes both trainable capacity and training conditions; label it accordingly. A frozen prefix before the first branch may be detached, but frozen blocks after a trainable branch must still propagate derivatives to their inputs. Wrapping the entire encoder in a no-gradient operation would stop learning in earlier branches.

~~~text
z = frozen_patch_class_position_construction(images)
for each original block in order:
    z = block(z, dropout_disabled)
    if this block has a branch:
        a = GELU(affine(layer_norm(z, branch.norm), branch.down))
        z = z + branch.scale * affine(a, branch.up)
z = original_final_norm(z)
logits = task_head(z[:, class_index])
differentiate task_loss(logits, labels) through all needed input paths
update only declared trainable parameters, with the earlier empty-label policy
~~~

Use Section 4's momentum update, zero initial momentum, effective-batch reduction and joint gradient clipping, without weight decay or averaging for this tutorial. Train branch parameters and the task head; a compatible retained head is copied, otherwise initialize a new one as before. Start their learning-rate multipliers at one as a neutral comparison convention, then tune the shared peak rate before considering separate multipliers. Store the exact base-checkpoint identity, branch parameters/locations, head, active parameter set and training state. Resume only with a matching base.

If training fit remains poor after a viable learning-rate/duration comparison, joint training is an additional option. At a declared phase boundary, unfreeze the original parameters, reset momentum for all trainable parameters, start a separately declared remaining-phase schedule and retain the total development-budget accounting. Resetting even the already trained branch momentum defines a deliberate stage transition. Select a smaller old-parameter multiplier only if preservation/validation or update-scale evidence warrants it; no fixed ratio is justified. Save the phase and both its completed-update count and the overall count. Frozen parameters have no evolving momentum merely because their learning-rate multiplier is zero.

Each branch adds $2Dr+r+3D$ parameters, including its biases and normalization. Its dense forward work is $2BSDr$, plus activation/normalization operations, when applied to all tokens. With only a final-block branch and class-token classification, patch-token branch outputs cannot affect the readout; applying that branch only to the class token is equivalent and replaces $S$ by one in its added work. Earlier placement generally requires all tokens and backpropagation through the frozen suffix. Reduced trainable parameters save optimizer state, not the entire frozen-model forward or suffix backward work. Full base weights remain necessary for inference. Reject a branch configuration if task quality and preserved behavior do not justify total training/inference cost against head-only and full-tuning alternatives.

### Retune the settings affected by the edit

Use the three comparisons above to decide what needs retuning; do not search every hyperparameter automatically. For parameter group $g$, write the learning rate as $\eta_g(t)=m_g\eta_{\mathrm{peak}}s(t)$, with nonnegative group multiplier $m_g$, and $t$ counting completed supervised updates. Frozen groups are excluded from optimizer state changes, not merely assigned $m_g=0$.

Fix total updates $T$ and warmup updates $T_w$ before starting a candidate. Section 4's schedule remains the original tutorial convention. For a new budget, an explicit endpoint-inclusive alternative requires $T\ge T_w+2$ and uses

$$
s(t)=
\begin{cases}
(t+1)/T_w, & 0\le t<T_w,\quad T_w>0,\\
s_{\min}+(1-s_{\min})c\!\left(\dfrac{t-T_w}{T-T_w-1}\right), & T_w\le t<T,
\end{cases}
$$

where $c(q)=1-q$ for linear decay or $c(q)=(1+\cos(\pi q))/2$ for cosine decay, and $0\le s_{\min}<1$. With zero warmup use only the second branch. A zero floor is a stated candidate; its final scheduled rate is zero. Use the same schedule convention in compared candidates, and preserve skip/termination behavior from Section 4.

When reducing a planned training budget, retime the decay to the new endpoint instead of silently truncating the old curve. A starting warmup duration can preserve its original fraction, rounded and capped at $T-2$; recheck whether this leaves enough useful optimization after warmup. A smaller budget does not establish that early instability has disappeared. [Budgeted Training, §3.1](https://arxiv.org/html/1905.04753v4) motivates budget-relative schedules; it does not establish the best warmup or floor for this modified ViT. Extending an already decayed run requires a declared continuation/restart policy and comparison, not a claim that changing the denominator recovers uninterrupted long training.

| Observation in the changed model | First discriminating check and adjustment | What it cannot establish alone |
| --- | --- | --- |
| Nonfinite loss or a sharp early spike | Check input/target scale, exact normalization and effective-batch reduction; then compare a lower peak rate or longer warmup at fixed structure. Inspect whether clipping is active nearly every update. | Smaller models do not automatically need a larger or smaller rate; successful stabilization does not prove equal final capacity. |
| New branch or input projection learns slowly | Check the zero-head/up-map delay and whether gradients reach the intended parameters; then inspect their update magnitudes before changing group rates or unfreezing. | A zero task gradient at the first update is not proof of a permanently dead branch. |
| Persistently poor training fit with finite, active updates | Compare rate and duration at fixed structure; inspect which information or nonlinear operations the edit removed. | Underfitting does not uniquely distinguish lost information, insufficient capacity and insufficient optimization. |
| Training improves but validation deteriorates | Revisit adaptation capacity, freezing and regularization with the same data split; compare against unchanged architecture under comparable tuning. | Increasing dropout or decay is not automatically a repair, and extra validation searches are not free. |

Compare update magnitudes for corresponding parameter groups and branch-output scale relative to the residual input when those relationships matter. At zero-initialized parameters, use absolute update magnitudes; a ratio to a zero weight norm is not meaningful. A scale change affects gradients as well as branch outputs. Clipping, gradient reduction, momentum, weight decay and initialization all affect what the same nominal learning rate does. Keep them explicit before interpreting a learning-rate sensitivity result.

Normalization placement is one reason to reopen these checks: [Xiong et al., Figure 1 and §§3–4](https://proceedings.mlr.press/v119/xiong20b.html) connect placement to initialization-gradient behavior and test changed warmup needs in their language-model/translation settings. That finding does not justify automatically removing ViT warmup or moving normalization in a trained checkpoint. No measured recovery, retained accuracy or universally best training recipe is asserted for the proposed edits.

## Specific limits and candidate improvements

These are operational restrictions and concrete changes, not claims of novelty. Each proposal requires a task-specific comparison before adoption.

**Fixed patch representation under a changing compute budget.** A fixed projection cannot accept a different pixel count without changing its weights. A concrete baseline shares the encoder, class vector and task head but learns a projection and position table for each supported patch size. Choose a finite set of sizes that divide both image dimensions; initialize each front end with the earlier projection/position rules. Uniformly select one size per training batch and differentiate through that front end and all shared parameters. Disable weight averaging in this baseline. Use one global learning-rate schedule indexed by completed supervised updates; shared Adam moments and their bias-correction counter advance at each such update. Each front end instead has its own moments and activation counter, advanced only when selected for a valid update. Use that local counter for its Adam bias correction and the current global learning rate for its step.

For inactive front ends, skip parameter changes, weight decay, moment updates and counter increments entirely. Save every front end, moment array and counter with the shared state. An inactive kernel with a nonzero value and nonzero first moment remains exactly unchanged: substituting a zero gradient into a global Adam call would violate this policy. Persistent parameter/moment storage and checkpoint writes cover all front ends, while per-step optimizer work covers only shared and selected parameters; a dense optimizer that scans or decays inactive arrays would have a different work/state contract. Less-used front ends receive fewer updates. At inference, select one fixed front end and omit the others from the deployed model if no switching is needed.

This spends parameters proportional to the number and sizes of front ends. FlexiViT is a known, more parameter-sharing remedy; this baseline is not a newly discovered technique. Reject an adaptive scheme if its selected-budget performance fails to beat separately trained fixed-size models after including training/search costs.

**Mean-color targets ignore within-patch structure.** B.1.2's own finer targets already address part of this restriction, and later masked autoencoders also reconstruct pixels. An untested modification weights full-patch reconstruction toward local intensity changes. Use the same clean augmented RGB targets in $[0,1]$ as the unweighted full-patch baseline, before encoder normalization. For image $b$, selected patch $i$ and its pixel $j$, let $e_{bij}$ be the sum of squared channel differences from that pixel to its existing right and bottom neighbors within the patch; missing neighbors contribute zero. With $J=P^2$, set $\bar e_{bi}=J^{-1}\sum_{j=1}^{J}e_{bij}$ and detached weights $w_{bij}=1+\alpha e_{bij}/(\bar e_{bi}+\epsilon_e)$, where $\alpha\ge0$ and the tutorial uses $\epsilon_e=10^{-8}$ in this pixel scale.

For each selected patch, compute

$$
\ell_{bi}=\frac{\sum_{j=1}^{J}w_{bij}\sum_{c=1}^{C}(\hat x_{bijc}-x_{bijc})^2}
{C\sum_{j=1}^{J}w_{bij}},\qquad
\mathcal L=\frac{1}{|\mathcal M|}\sum_{(b,i)\in\mathcal M}\ell_{bi},
$$

where $\mathcal M$ is the nonempty set of selected image–patch pairs across the effective batch. Every patch contributes equally after its own pixel normalization, even when another patch has stronger edges. A flat patch has all weights one; $\alpha=0$ recovers the same-scale unweighted baseline. Targets, edge scores and weights are detached, so gradients enter only through predictions and the original model path. Keep the original corruption/full-token encoder. Added target preprocessing favors edges, including noise. Select $\alpha$ on downstream validation and reject weighting if fine-structure performance or calibration deteriorates. Novelty is unestablished; the inspected nearest remedies already show that changing targets is not itself new.

**Global interaction cost at fine spatial resolution.** The axial construction above reduces pair interactions but doubles dense sublayers; it is an existing remedy with a measured caveat in the original paper. A concrete lower-cost variant keeps row and column attention with separate residuals but places only one feed-forward residual after both. This removes one $D\rightarrow M\rightarrow D$ map per pair; initialize and train the resulting architecture rather than copy incompatible whole blocks silently. It still introduces a different ordering and interaction restriction. Compare total memory, complete training/inference cost and target quality against both the original global block and the two-feed-forward axial variant at the same resolution and search budget. Reject it if saved work does not compensate for degraded representation or hardware efficiency. No superiority is inferred from the operation count.

## Remaining gaps and sources

The construction is implementable under its declared tutorial conventions. Exact private JFT labels/loss, augmentation defaults, complete original optimizer treatment, and unreleased diagnostic/axial details remain unverified. These limits prevent an exact experimental reproduction claim. Later-source comparisons are selective and do not establish an exhaustive history, causal attribution, or novelty.

Primary source locators: supplied PDF Figure 1 and §§3–4; Appendices A, B.1–B.1.2 and D.1–D.10; [ViT v2](https://arxiv.org/abs/2010.11929v2); [author implementation snapshot](https://github.com/google-research/vision_transformer/tree/4711b6d19fe638e34bac3dc321d23bcd8b34093c), especially models.py, configs/models.py, checkpoint.py, models_resnet.py, input_pipeline.py, train.py and momentum_clip.py. Linked later papers support the specific comparisons adjacent to their citations.

## Review status

Acceptance applies only to the exact reviewed fingerprint. Source reading, document review and analytical reconstruction do not establish implementation success or measured benefit.
