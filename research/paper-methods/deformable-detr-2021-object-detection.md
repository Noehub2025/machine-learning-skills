# Deformable DETR: Sparse Sampling for End-to-End Object Detection

## Conclusion and scope

Deformable Detection Transformer (Deformable DETR) makes image attention practical at several feature resolutions by predicting a small set of continuous sampling locations and their aggregation weights for each query. Its useful engineering unit is the combination of coordinates, interpolation, multiscale features, box-relative prediction and set supervision. Replacing a dense attention call without rebuilding those relationships does not reconstruct the method.

The supplied paper is the sixteen-page ICLR 2021 manuscript, arXiv:2010.04159v4, dated 18 March 2021. This report teaches the public release's one-stage detector with iterative box refinement, then gives the plain and two-stage variants. It explicitly corrects unsafe proposal handling and declares portable numerical, training and selection policies. It does not claim exact equivalence to the internal system behind the paper's scores. [Supplied revision](https://arxiv.org/abs/2010.04159v4); source and visual inspection.

The most consequential implementation checks are: preserve horizontal/vertical coordinate order; normalize against the correct valid and padded extents; normalize attention jointly across levels and samples; keep decoder hidden-state gradients while detaching iterative reference boxes; supervise every refinement stage; and distinguish sigmoid class scores from a softmax background class. Zero-initialized offset weights still learn through spatial interpolation, but points entirely outside the image can lose that gradient.

## Method coverage

| Component | Covered operations and boundary |
|---|---|
| Inherited detector | Image backbone, multiscale adapters, positional encoding, query interaction, one-to-one assignment, classification, box losses and evaluation. |
| Main innovation | Query-dependent offsets and weights, continuous sampling, cross-level aggregation, reference-centered prediction and their initialization. |
| Variants | Plain shared-head detector; independent iterative heads; encoder proposals and two-stage query construction. |
| Engineering changes | Sample count, feature levels/resolution, refinement/depth, query capacity, new classes and one-dimensional event localization. |
| Concrete improvements | Content-dependent weighting at sampled locations and bounded-coordinate sampling; both are implementable proposals, not demonstrated improvements. |
| Exclusions | Instance/panoptic segmentation, stronger private backbones, deformable-convolution backbones and multi-view test augmentation are separate systems, not necessary to implement the reported detection mechanism. Historical kernel speed and checkpoint equality remain unverified. |

The [official code](https://github.com/fundamentalvision/Deformable-DETR/tree/11169a60c33333af00a4849f1808023eba96a931) is pinned to 7 December 2020. References to its files below use this revision. The report provides original pseudocode rather than copied source.

## Construction and development

The closest detector predecessor, DETR, predicts a fixed set of boxes and classes with a convolutional backbone, Transformer encoder-decoder and Hungarian assignment. Assignment pairs each target with one prediction; it does not differentiate through the discrete pairing. Deformable DETR retains this structure and the decoder's dense interaction among object queries. It changes attention over image maps, strengthens image resolution coverage, predicts centers relative to references, switches to sigmoid focal classification and uses more queries. [DETR, Section 3](https://arxiv.org/pdf/2005.12872); supplied paper Sections 3–4.

Learned spatial offsets and differentiable interpolation already appear in deformable convolution. Deformable DETR adds query-predicted normalized aggregation across samples and feature levels within the detection Transformer. The special-case convolution analogy requires compatible channel projections, sampling bases and kernel weights. It is not a license to replace an arbitrary convolution by a default multihead module. [Deformable Convolutional Networks, Section 2.1](https://arxiv.org/pdf/1703.06211).

Nor does sampling every pixel automatically recover dot-product attention. In Equation 3, aggregation logits depend on the query alone; ordinary attention also compares it with each key. Holding a decoder query fixed while changing the image keys can change ordinary attention weights while leaving the deformable module's predicted weights unchanged. Later decoder states can indirectly incorporate image content, but this does not establish operator equality. This deduction qualifies the supplied paper's broad equivalence statement.

Later work exposes several remaining choices. DAB-DETR's matched released refinement comparison changes query formulation and reports COCO average precision (AP) of 46.3 versus 46.8; its original-paper rows are separate baselines. DN-DETR studies unstable target assignment and trains with noisy known targets, so sparse sampling is not the only plausible convergence mechanism. These interventions support inspecting query initialization and matching behavior, rather than attributing every gain to attention sparsity. [DAB-DETR, Appendix C/Table 5](https://arxiv.org/pdf/2201.12329v4); [DN-DETR extended manuscript, Sections 3–4](https://arxiv.org/pdf/2203.01305).

DINO, the later **detector**, differs from the self-supervised model of the same name. It changes query selection, denoising and box-gradient paths. Its Table 4 adds these progressively on an already optimized baseline; it does not isolate the cause of Deformable DETR's original results. Its adjacent-layer box supervision shows that reference detachment is a deliberate optimization policy, not a mathematical requirement of sampling. [DINO detector, Sections 3.4–3.5 and Table 4](https://arxiv.org/pdf/2203.03605).

## What the diagrams establish

All six figures and four tables were actually viewed. Figure 1 separates encoder cross-level sampling, decoder image sampling and dense query-to-query interaction. Its repetition labels are schematic; the release defaults to six encoder and six decoder layers. Figure 2 shows two query projections, one for coordinates and one for weights, and a separate image-value projection. Figure 4 routes raw backbone C5 into the additional stride-two map; it does not first project C5 or build a top-down feature pyramid.

Figure 3 plots AP against epochs for several learning-rate schedules. The jumps at decay points must not be interpreted as one uninterrupted training trajectory or as uncertainty intervals. Figures 5–6 show input-gradient sensitivity and learned sample locations, respectively. Sensitivity is not an attention probability or a causal intervention; overlaid feature levels in Figure 6 cannot reveal each level's separate contribution. The maps support inspecting learned spatial support, not proving why convergence improved.

## Evidence and possible causes

The supplied Table 1 uses COCO 2017 validation, ImageNet-pretrained ResNet-50 and the stated detector recipes. At fifty epochs, the adjusted dense baseline with focal loss and 300 queries reaches 36.2 AP, whereas Deformable DETR reaches 43.8. Iterative refinement reaches 45.4 and the two-stage variant 46.2. The original 500-epoch DETR row reaches 42.0. These observations support a useful detection system under the tested conditions, not an isolated effect of one line of attention code.

Table 2 provides more specific contrasts: multiscale inputs with one point improve 39.7 to 41.4 AP; increasing the point count to four reaches 42.3; cross-level attention reaches 43.8. Adding a feature pyramid network gives 43.8 and a bidirectional pyramid 43.9. These rows separate spatial resolution, sampling capacity and cross-level exchange more effectively than the headline comparison. They do not demonstrate that a pyramid neck never helps another backbone or dataset. Table 3 changes backbone, deformable convolutions and test augmentation; its highest score cannot be assigned to the base attention operator alone.

The authors' explanation is that initially diffuse dense attention makes localization difficult, while local sampling supplies useful early structure. This is plausible, but a distribution of random logits need not produce exactly uniform weights. The comparisons also change resolution, reference coupling and optimization. Later query and denoising work supports competing or complementary accounts. Useful diagnostics therefore include matched-target changes over a fixed validation subset, reference-to-target distance, fraction of samples touching valid pixels, size-stratified AP and losses at each decoder stage. None alone proves causality.

Epoch savings are not wall-clock savings. The supplied table reports 325 training GPU-hours for the base model versus 2,000 for DETR and 7,000 for DETR-DC5, while inference rates are 19, 28 and 12 frames per second on the stated V100 setup. The public port reports different accuracy and speed. Keep accelerator, batch size, preprocessing, native sampler, backward pass and evaluation in any new cost comparison.

## Implement the method

### 1. Declare images, labels and geometry

Use finite RGB images and exhaustive category/axis-aligned-box annotations. Store image identifier, original dimensions, category mapping and every geometric transform. The tutorial maps the task's actual categories to contiguous indices; the release retains COCO category identifiers in 91 output slots. Reusing its classifier requires an explicit row map, not assuming that all 91 slots are real categories.

Training follows the inspected release augmentation structure: horizontal flip with probability $0.5$; equally choose direct resize or resize–crop–resize. Direct/final resize selects a short side from $480,512,\ldots,800$ with maximum long side $1333$. The crop branch first selects short side $400$, $500$ or $600$, then uniformly selects legal crop height and width between $384$ and the smaller of $600$ and that image extent, and a legal top-left corner. Resize preserves aspect ratio using the resulting integer output dimensions; scale boxes by the actual horizontal and vertical ratios. Use bilinear RGB interpolation as an explicit tutorial convention; the historical image-library version is not reconstructed.

Convert annotated top-left/width/height boxes to corners, remove crowd instances from training as the release does, clip to the image, and reject zero-area boxes. Apply the same flip, resize and crop to image and boxes. After cropping, clip again and remove vanished boxes with their labels. Normalize RGB values to $[0,1]$ then channel means $(0.485,0.456,0.406)$ and standard deviations $(0.229,0.224,0.225)$. Normalize boxes to $(c_x,c_y,w,h)$ relative to the transformed **unpadded** image. Empty target sets are legal; partially annotated images require an explicit ignore policy because unmatched predictions otherwise receive negative labels.

Batch images with zeros on the right/bottom after normalization and a Boolean padding mask. Downsample that mask to each feature shape with the release's nearest-neighbor convention: output index $j$ samples source index $\lfloor jH_{\mathrm{in}}/H_{\mathrm{out}}\rfloor$, and similarly horizontally. Derive each level's valid height $h_l$ and width $w_l$ from this actual rectangular mask; do not independently round the image size divided by nominal stride. Check positive extents and rectangular support before division. Arbitrary interior holes do not satisfy this valid-ratio construction.

### 2. Build features, positions and residual layers

Use a compatible ResNet-50 image backbone yielding C3/C4/C5 with strides $8,16,32$ and channels $512,1024,2048$. Its inherited bottleneck stages have $3,4,6,3$ blocks: channel reduction, spatial convolution, expansion and a projected skip when shape changes. The public torchvision variant places stage stride in the spatial convolution, as confirmed in [version 0.6.1's backbone definition](https://github.com/pytorch/vision/blob/v0.6.1/torchvision/models/resnet.py). Load a declared ImageNet checkpoint and its frozen batch-normalization affine/statistical buffers; keep stem and C2 frozen, train C3–C5. The [ResNet reference](resnet-2016-residual-learning.md) explains the inherited residual construction, using a different historical stride placement that must not overwrite this detector's choice. Checkpoint identity is required for reproducing a particular pretrained run, not for understanding the detector; fresh backbone training defines a different experiment.

Project each output to width $C=256$ using a biased pointwise convolution and group normalization with 32 groups. Generate level four from **raw C5** through a biased $3\times3$ convolution, stride two, padding one, followed by the same normalization. Group normalization computes each image/group's mean and biased variance over its channels and spatial positions, including padded positions, with tutorial epsilon $10^{-5}$. Consequently this source-style batching is not exactly invariant to the other image sizes in the batch.

Flatten each level in row-major order and concatenate levels; retain $(H_l,W_l)$ and cumulative start indices. Let $S=\sum_l H_lW_l$. Features have shape $B\times S\times C$, masks $B\times S$. Define valid ratios $\rho_l=(w_l/W_l,h_l/H_l)$. At valid cell $(i,j)$, encode horizontal coordinate $(j+0.5)/w_l$ and vertical coordinate $(i+0.5)/h_l$. For each coordinate, use $C/2$ alternating sine/cosine entries with phase $2\pi u/10000^{2\lfloor a/2\rfloor/(C/2)}$, then concatenate vertical before horizontal and add a learned level vector. This is the valid-region form of the release's mask-cumulative encoding; padded encodings are immaterial as sampled values are masked.

The main architecture uses $M=8$ heads, $K=4$ samples per head per level in both encoder and decoder, $L=4$ levels, and six layers in each stack. Require $C$ divisible by $M$ and by the group-normalization group count; the sinusoidal construction also requires $C$ divisible by four. Initialize learned level vectors independently from a unit normal distribution and every new normalization scale/shift to one/zero.

An encoder layer performs post-normalized attention residual, then a post-normalized feed-forward residual. The latter uses $C\to1024\to C$ affine maps, rectified linear activation, dropout between maps and dropout before the residual sum. A decoder layer first performs ordinary multihead self-attention with query/key equal to hidden state plus query position and values equal to hidden state. After that sublayer's residual and normalization, its updated content plus the fixed query position is the offset/weight query for deformable cross-attention; encoded image memory alone supplies values. The feed-forward block follows. Each sublayer has its own residual and layer normalization. Ordinary attention uses scaled query-key dot products, softmax over query slots and value aggregation. Layer normalization acts across channels with learned scale/shift and epsilon $10^{-5}$. Default dropout is $0.1$, disabled at evaluation. Layers have independent parameters; encoder parameters are shared across feature levels within a layer.

### 3. Implement sampling before using attention

For normalized padded-map coordinate $s=(s_x,s_y)$, convert to continuous array coordinates

$$
x=s_xW_l-\tfrac12,\qquad y=s_yH_l-\tfrac12.
$$

$$
\operatorname{sample}(V,s)=\sum_{a\in\{\lfloor x\rfloor,\lfloor x\rfloor+1\}}\sum_{b\in\{\lfloor y\rfloor,\lfloor y\rfloor+1\}}
V[b,a]\max(0,1-|x-a|)\max(0,1-|y-b|).
$$

Use zero for neighbors outside the array. Require finite transformed coordinates before integer conversion. If $x<-1$, $x>W_l$, $y<-1$ or $y>H_l$, return zero before flooring: no neighbor can contribute, and a huge finite coordinate must not overflow an integer index. First apply the learned value projection to the entire feature map and then zero padded values, including projection bias. This corresponds to zero padding and half-pixel geometry, not corner-aligned interpolation. Do not clamp coordinates to the border or renormalize weights after losing samples outside valid support; either would change the operator.

For $M$ heads, $K$ samples per level and $L$ levels, the query $z_q$ produces offsets $\Delta_{qmlk}\in\mathbb R^2$ and logits $a_{qmlk}$. Each head has width $d=C/M$. Normalize all $LK$ logits together:

$$
A_{qmlk}=\frac{\exp(a_{qmlk}-a_{qm}^{\mathrm{max}})}
{\sum_{l',k'}\exp(a_{qml'k'}-a_{qm}^{\mathrm{max}})},\qquad
o_q=W_o\operatorname{concat}_{m}\left[\sum_{l,k}A_{qmlk}\operatorname{sample}(V_{lm},s_{qmlk})\right]+b_o .
$$

The maximum is taken separately for each query and head. A softmax separately within each level changes both level competition and total scale.

For a point reference $r_q$ in valid-image coordinates, use $s_{qmlk}=r_q\odot\rho_l+\Delta_{qmlk}/(W_l,H_l)$. For a box reference $(r_x,r_y,r_w,r_h)$, use

$$
s_{qmlk}=(r_x,r_y)\odot\rho_l+
\frac{\Delta_{qmlk}}{2K}\odot(r_w,r_h)\odot\rho_l.
$$

These are different offset units: feature cells in the point case; fractions of the current box in the box case. The release applies the box factor every forward pass. The paper describes a scaled initialization; do not multiply by that factor a second time.

~~~text
deformable_attention(query, reference, maps, masks, ratios, point_or_box):
    verify finite query/reference, legal shapes and nonempty valid regions
    for level:
        values[level] = affine_value(maps[level])
        values[level][padding] = 0
        split channels into heads
    offsets = reshape(affine_offset(query), [query, head, level, sample, xy])
    logits = reshape(affine_weight(query), [query, head, level * sample])
    weights = stable_softmax(logits, level * sample)
    for query, head, level, sample:
        extent = (padded_width[level],padded_height[level])
        center = reference.xy * ratios[level]  # ratios = valid width/height divided by padded
        if point_or_box == point: uv = center + offsets[q,h,l,k]/extent
        else: uv = center + offsets[q,h,l,k]/samples_per_level * reference.wh*ratios[level]/2
        p = uv*extent - 0.5; require finite(p); x,y = p
        value = 0
        for i in [floor(y),floor(y)+1]: for j in [floor(x),floor(x)+1]:
            if 0<=j<extent.x and 0<=i<extent.y:
                value += (1-abs(x-j))*(1-abs(y-i))*values[l][i,j,h]
        accumulated[q,h] += weights[q,h,l,k]*value  # starts at zero
    return affine_output(concatenate_heads(accumulated))
~~~

Gradients reach sampled values through interpolation weights, sample locations through local spatial differences, and aggregation logits through softmax. The integer neighbor choice is piecewise constant; at exact cell boundaries use a documented one-sided interpolation derivative. Far outside the map all four values and coordinate derivatives are zero. Do not substitute nearest-neighbor sampling for values: it removes the useful coordinate derivative almost everywhere.

Initialize offset and weight projection matrices to zero; weight biases to zero; and head $m$'s offset bias for sample $k$ to $k\,u_m$, where $u_m$ is $(\cos(2\pi m/M),\sin(2\pi m/M))$ divided by its largest absolute component. Heads use $m=0,\ldots,M-1$ and radii use $k=1,\ldots,K$. Repeat across levels. This supplies distinct directions and radii, while weights start at $1/(LK)$. Use Xavier-uniform value/output matrices and zero biases. Initially the offset/logit projections do not send a gradient to their input through their zero matrices, but their own weights can receive gradients from the nonzero query and differing sampled values. Value, residual and ordinary-attention routes remain active. Identical sampled values, a flat map or all-invalid samples can still make some gradients vanish.

### 4. Construct encoder references and decoder outputs

For encoder query cell $(i,j)$ on level $l_0$, its valid-image reference is $((j+0.5)/w_{l_0},(i+0.5)/h_{l_0})$. Convert it to each destination level with that level's valid ratio. Use content plus spatial/level position as the offset/weight query and content alone as values. Apply six encoder layers by default. Padded query states may exist, but their projected values are zeroed before every use as sampled values.

For one-stage decoding, learn a table of $Q=300$ rows and $2C$ columns, split into a fixed-per-forward query-position vector $p_q$ and initial content $t_q$. Predict a two-dimensional reference $r_q=\sigma(W_rp_q+b_r)$. Initialize the table from a unit normal distribution, reference weights with Xavier-uniform and zero bias. The tutorial initializes other new affine matrices with Xavier-uniform and zero biases unless a special rule is stated; the release's constructor-dependent defaults are not claimed identical.

Each layer yields independent sigmoid class logits and a $C\to C\to C\to4$ box head with rectified linear activations after its first two affine maps. Initialize the final box affine matrix and bias to zero; set the first head's width/height biases to $-2$. Initialize class biases to $\log(0.01/0.99)$, leaving class weights random. Thus the first box has reference center and width/height $\sigma(-2)\approx0.119$, whereas the manuscript uses an initial full box of width/height $0.1$. The release's first cross-attention uses a point; subsequent refinement layers use boxes.

Let $\operatorname{logit}_{\epsilon}(r)=\log(\max(r,\epsilon)/\max(1-r,\epsilon))$ for finite $r\in[0,1]$, with $\epsilon=10^{-5}$. This matches the inspected clamp convention. Saturated coordinates cease to be an exact invertible representation. Keep geometry and losses in at least float32.

~~~text
decode(memory, query_position, content, initial_reference, refine):
    reference = initial_reference
    outputs = []
    for depth:
        content = post_norm_dense_self_attention(content, query_position)
        content = post_norm_deformable_cross_attention(
            content, query_position, reference, memory)
        content = post_norm_feed_forward(content)
        delta = box_head[depth](content)
        if reference has two coordinates:
            box = sigmoid(concat(delta.xy + logit_eps(reference), delta.wh))
        else:
            box = sigmoid(delta + logit_eps(reference))
        logits = class_head[depth](content)
        outputs.append(logits, box)       # retain these attached predictions
        if refine:
            reference = stop_gradient(box)
        # content is never detached between decoder layers
    return outputs
~~~

The first reference has a gradient through its generating query and reference map. Later box references are detached for both sampling and relative prediction. The auxiliary box loss still reaches each layer's own attached prediction; classification and later hidden states also backpropagate through the hidden-state chain. Zero final box weights initially block box-loss gradients into that head's earlier layers, but the final matrix learns first, and classification trains the shared decoder immediately. Detaching the entire decoder state would remove these intended routes.

For the **plain variant**, use the same class and box heads at all layers, keep the original two-dimensional reference unchanged, and do not update it from predictions. It remains attached. Retain auxiliary losses. Converting a trained plain model to refinement is not function preserving: later references, offset units and head sharing all change.

### 5. Add the two-stage variant without hidden proposal rules

Start from the encoded maps. At valid cell $(i,j)$ of zero-based level $l$, construct prior box $a=((j+0.5)/w_l,(i+0.5)/h_l,0.05\,2^l,0.05\,2^l)$. Before any logit operation, keep only unpadded candidates whose four coordinates lie strictly between $0.01$ and $0.99$. The inspected release masks invalid priors with infinity but does not explicitly mask their class scores before top selection; the tutorial filters them before scoring, matching and selection. Reject a configuration/image with fewer than $Q$ eligible proposals rather than silently selecting padded cells. New levels need a legal prior-size rule; blindly continuing the doubling sequence eventually invalidates all their boxes.

Apply an affine map and layer normalization to each retained memory vector. Predict one foreground logit and a box delta; output $\sigma(\delta+\operatorname{logit}_{\epsilon}(a))$. Use a dedicated scalar foreground head in the tutorial. The release instead uses a class-sized head, supervises every target as class zero and ranks by its zeroth logit; the other columns act as negatives. The tutorial's scalar head is a deliberate semantic simplification and changes that loss.

Train these encoder outputs with their own assignment and box losses. For decoder initialization, select the highest $Q$ finite foreground logits, breaking ties by level then row-major cell index. Detach the selected box coordinates. Encode each of their four coordinates with $C/2$ sine/cosine entries using the same frequency rule and $2\pi$ scale, concatenate to $2C$, apply an affine map and layer normalization, then split into query position and content. Feed the selected four-dimensional boxes into the same refinement decoder. Initialize encoder and all decoder final box affine maps to zero, including width/height biases, so the initial predictions preserve their priors. Keep independent heads.

Selection indices and detached coordinates carry no decoder gradient into the proposal head. The encoder proposal loss trains that head; decoder sampling still sends gradients to encoder memory. The coordinate-to-query transform learns from the decoder. Two-stage content is generated from proposal coordinates in this release, not by gathering selected encoder content vectors. If box refinement is disabled, the tutorial rejects the two-stage configuration; this prevents an accidental combination different from the studied variant.

The following proposal path uses the tutorial's scalar foreground head. The release ranks channel zero.

~~~text
for each valid cell (l,i,j):
    prior = ((j+.5)/valid_width[l],(i+.5)/valid_height[l],.05*2^l,.05*2^l)
    if any coordinate outside the open interval (.01,.99): continue
    h = layer_norm(encoder_affine(memory[l,i,j]))
    append (fg_head(h), sigmoid(box_delta(h)+logit(prior)),l,i,j) to proposals
require count(proposals)>=Q and finite(proposals)
boxes = stop_gradient(boxes_of(first_Q(sort(proposals,keys=(-score,l,i,j)))))
for coordinate a of boxes and t in range(C/2):
    phase = 2*pi*a / 10000^(2*floor(t/2)/(C/2))
    code[a,t] = sin(phase) if t is even else cos(phase)
position,content = split_in_half(layer_norm(affine(flatten_per_box(code))))
outputs = decode(memory,position,content,boxes,refine=true)
~~~

### 6. Match targets and compute the actual objective

Require at most $Q$ retained target objects per image. A smaller query budget cannot give every target a distinct prediction; fail this check before training rather than silently dropping targets. For each decoder layer, independently form the target-to-query cost matrix and solve a minimum-cost injective assignment. Fix deterministic target order by annotation identifier and query order by slot index; resolve equal-cost assignments lexicographically. Assignment has no gradient.

For class probability $p=\sigma(z)$, define positive focal cost $f_+(p)=-\alpha(1-p)^\gamma\log p$ and negative focal cost $f_-(p)=-(1-\alpha)p^\gamma\log(1-p)$, with $\alpha=0.25$, $\gamma=2$. Evaluate their logarithms with stable log-sigmoid/softplus operations, not a logarithm of an already rounded probability. The release's matching code uses a small additive log epsilon instead; the tutorial uses stable logits consistently in matching and training.

For target $j$ of class $c_j$ and box $g_j$, use

$$
\mathcal C_{qj}=2\big[f_+(p_{q,c_j})-f_-(p_{q,c_j})\big]
+5\lVert b_q-g_j\rVert_1-2\,\operatorname{GIoU}(b_q,g_j).
$$

Generalized intersection over union (GIoU) equals intersection divided by union, minus the fraction of the smallest enclosing rectangle outside the union. Convert center/size boxes to corners before computing it. Require positive target sizes and finite predicted sizes; floor union and enclosing areas by a declared small positive numerical epsilon if needed, recording how often this safeguard activates.

After matching, construct an all-zero query/class target array and set the matched target class to one. There is **no softmax background column**. Unmatched queries have zero targets in every class. Sum binary focal losses across all queries/classes; sum coordinate absolute error and $1-\operatorname{GIoU}$ only over matched pairs. Normalize each sum by the number of ground-truth objects across the complete optimizer window, floored at one. The weighted objective is $2L_{\mathrm{focal}}+5L_{\mathrm{box}}+2L_{\mathrm{GIoU}}$, summed over all decoder depths, plus the analogous encoder term in the two-stage model. Encoder classification has one foreground target per match. Do not average auxiliary layers silently: that changes their contribution relative to the final layer.

Empty images contribute negative classification but zero box loss; an entirely empty window still produces a finite classification objective. The release normalizes by the world-average target count floored at one and then averages distributed gradients. This agrees with global target normalization when the global count exceeds world size; it differs for very sparse/empty windows. The tutorial deliberately specifies a global sum divided by $\max(1,N_{\mathrm{objects}})$, independent of worker count. For accumulation, precompute the total target count after all window augmentations, sum each microbatch's loss numerator divided by this common denominator, and reduce gradients by **sum**. If a framework averages workers, compensate by world size. Averaging separately normalized microbatch losses is a different objective.

### 7. Train, select and return usable state

The paper's common configuration uses fifty epochs, a tenfold learning-rate reduction after forty epochs, base rate $2\times10^{-4}$, first/second moment factors $0.9,0.999$ and weight decay $10^{-4}$. The inspected release actually uses AdamW, not coupled-decay Adam. Use AdamW explicitly here: update first/second moments from the gradient, bias-correct them, divide by the square root of the corrected second moment plus $10^{-8}$, and separately shrink parameters by learning rate times weight decay. Decay all trainable tensors for this tutorial, matching the release grouping policy.

Use disjoint parameter groups: trainable backbone tensors at $2\times10^{-5}$; reference-point and sampling-offset projections at one tenth of the base rate; remaining parameters at the base rate. Class/box heads and attention-weight projections do not automatically receive the smaller geometry rate. Verify that every trainable tensor belongs to exactly one group. The stated global batch is 32 images; the command-line local batch is two, so an eight-worker launch by itself gives 16. Record actual worker count and accumulation.

For a portable run, plan seeded epoch permutations and optimizer windows in advance, including each last partial window. Preserve that plan and count successful updates. Place the decay after all planned windows in forty epochs and stop after fifty; this is a tutorial clock, not an exact replay of the release's dropped-last batches. No warmup is required by the inspected baseline recipe. If changed geometry or depth makes early updates unstable, compare a smaller geometry rate, a smaller base rate and a short declared warmup under the same total update budget. Do not assume more layers require a fixed multiplier.

Clip the global gradient norm to $0.1$ after unscaling and global reduction. This clipping threshold and the baseline rates are published/released starting settings, not constants defining the method. Check effective update-to-parameter ratios, offset displacement, invalid sample fraction, class loss and box loss before increasing them. Weight decay and clipping interact with these comparisons.

~~~text
train_detector(data_plan, architecture, initial_parameters, limits):
    check splits, category map, target counts, geometry and proposal eligibility
    initialize trainable parameters; retain frozen backbone buffers
    initialize AdamW moments and per-parameter update counters to zero
    best = none; successful_updates = 0
    for planned optimizer window:
        save recoverable model, moments, counters, sampler and random state
        realize augmentations once; count all targets in this window
        zero gradients
        for microbatch:
            features = backbone_and_multiscale_adapters(images, padding_masks)
            memory = encode(features, positions, references)
            outputs, optional_encoder_outputs = initialize_and_decode(memory)
            check finite coordinates, logits, losses and assignment costs
            numerator = 0
            for layer in decoder_outputs + optional_encoder_output:
                for image in microbatch:
                    logits,boxes = layer[image]; p = sigmoid(logits)
                    pos = .25*(1-p)^2*softplus(-logits); neg = .75*p^2*softplus(logits)
                    labels = target_classes or all zeros for the encoder's foreground head
                    C[q,j] = 2*(pos[q,labels[j]]-neg[q,labels[j]]) + 5*L1(boxes[q],gold[j])
                             - 2*GIoU(corners(boxes[q]),corners(gold[j]))
                    pairs = minimum_cost_one_to_one_assignment(stop_gradient(C)) # empty if no gold
                    Y = zeros_like(logits); Y[q,labels[j]]=1 for each (q,j) in pairs
                    numerator += 2*sum(Y*pos+(1-Y)*neg)
                    for q,j in pairs: numerator += 5*L1(boxes[q],gold[j])+2*(1-GIoU(corners(boxes[q]),corners(gold[j])))
            backpropagate numerator / max(1,global_window_target_count)
        globally sum gradients; unscale if applicable; check finite gradients
        clip global norm; compute candidate AdamW parameters and moments
        check candidate parameters, moments and derived coordinate functions
        if any required check fails:
            restore saved state; mark run incomplete; stop
        atomically commit candidate state and advance successful-update clock
        at scheduled evaluation:
            disable dropout; predict all validation images exactly once
            compute declared detection metric; restore training mode
            if metric valid and better than best under the tie rule:
                save immutable inference snapshot as best
        stop at planned budget or declared resource limit
    return selected inference model or NoSelectedModel,
           separate latest resumable state, run status and validation record
~~~

“Derived coordinate functions” means a no-gradient probe using candidate parameters and the already realized optimizer-window inputs, with dropout disabled and random/buffer state preserved. Check finite reference logits, sampling coordinates, prior construction and normalization denominators before any unsafe indexing. This probe does not certify future inputs; repeat the checks in every actual forward. The tutorial aborts after rollback rather than repeatedly skipping a bad batch or advancing the schedule. Evaluate after every completed planned epoch, including the budget's final epoch. A resource stop returns the earlier valid selected model marked incomplete; absent a valid selection, return NoSelectedModel and the last consistent resumable state. Resume requires model tensors, frozen normalization buffers, optimizer moments/counters, gradient-scaler state if used, random states, data/augmentation cursor, successful-update count, schedule, category mapping and preprocessing/configuration versions. The release does not retain all of this state.

~~~text
for image in validation:
    logits,boxes = final_decoder_output(image)
    pairs = sort(all (q,c), by decreasing sigmoid(logits[q,c]), then q,c)
    for q,c in first(min(100,len(pairs)),pairs):
        emit(image.id,class_ids[c],sigmoid(logits[q,c]),corners(boxes[q])*[orig_w,orig_h,orig_w,orig_h])
~~~

Validation uses only deterministic aspect-preserving resize to short side 800 with long side capped at 1333, then normalization. For every image, take the final decoder layer, sigmoid the logits and rank query/class pairs. The release selects 100 pairs, which may include more than one class for the same box; the tutorial selects up to $\min(100,QC_{\mathrm{classes}})$ and breaks score ties by query then class. Map classes back to original identifiers. Convert boxes to corners and multiply by original width/height; with this resize-only validation, normalized geometry maps directly back. Keep raw finite coordinates for benchmark evaluation. Clipping for a display or selecting one class per query is a separate postprocessing policy, not the original metric. No nonmaximum suppression is applied.

COCO AP uses category-specific score ordering, overlap thresholds $0.50,0.55,\ldots,0.95$, interpolated precision at 101 recall points, and its crowd/area ignore rules. It aggregates detections over the full validation set; averaging batch AP is wrong. Retain the original evaluation annotations, including crowd flags, even though crowd instances were omitted from training. The [official evaluator](https://github.com/cocodataset/cocoapi/blob/8c9bcc3cf640524c4c20a9c40e89cb6a2f2fa0e9/PythonAPI/pycocotools/cocoeval.py) defines matching, ignored detections and absent-category exclusion. This report specifies its interface and decision-relevant behavior, not an alternative benchmark implementation.

Select the highest finite validation AP on a fixed image/category set with at least one evaluable ground-truth object. Treat the evaluator's unavailable value as invalid, not a poor valid score. Reject a checkpoint with nonfinite predictions or incomplete image coverage; do not quietly remove those images. Tie preference is earliest successful update, then checkpoint identifier. Do not use test-dev for selection. Return the selected model's architecture, tensors, preprocessing, class map and output policy together; the resumable training state may belong to a later update and must remain separate.

### 8. Trace a boundary that exposes common mistakes

Suppose one level has padded shape $(H_l,W_l)=(4,8)$ and valid shape $(h_l,w_l)=(4,6)$. Its rightmost valid cell center has reference $r_x=5.5/6$. Multiplying by $\rho_{lx}=6/8$ gives $s_x=5.5/8$, and interpolation obtains array coordinate $x=5$. Omitting the valid ratio yields $x\approx6.833$, in padding. An offset of $(1,0)$ means one horizontal cell, requiring division by 8 rather than 4.

For a box reference with valid-image width $0.5$, $K=4$ and horizontal offset 4, the normalized displacement is $(4/8)(0.5)(6/8)=0.1875$, or 1.5 padded-grid cells. If the point count doubles without rescaling copied raw offsets, this displacement halves. For a sample exactly at normalized $s_x=0$, array coordinate is $-0.5$: a half-weight from the first column can survive. A sample sufficiently farther outside has no value or coordinate gradient. Finally, a batch with zero objects must still train negative class scores while producing no fabricated box match.

### 9. Account for complete costs

The implemented value-first sampler pays for all $S$ projected feature vectors. Per layer its work includes approximately $SC^2+N_qC^2+N_qCMLK+N_qLKC$, plus feed-forward work; encoder queries have $N_q=S$ and decoder cross-attention has $N_q=Q$. Decoder self-attention also costs $Q^2C$. Thus the attention scores avoid a dense image-pair matrix, but the actual decoder implementation is not independent of image resolution: it still projects and retains memory. Appendix A.1's alternative sample-first evaluation can move a linear projection after interpolation when algebraically compatible; padding bias and interpolation conventions must remain consistent.

Training retains activations, sampled coordinates/weights, gradient scatter buffers, parameters, gradients and two AdamW moment arrays. It also pays for each layer's matching matrix, assignment solve, all auxiliary losses and backward interpolation, not just forward samples. Validation adds full-dataset prediction gathering and metric sorting. Two-stage training adds dense proposal scoring and assignment; increasing query count increases self-attention quadratically. Actual speed depends on irregular memory access and the native kernel. The public custom function exposes first-order backward only; higher-order optimization needs a separately differentiable implementation.

## Use and adapt the method

Use this detector when objects have meaningful continuous geometry and box supervision, several resolutions are useful, and a fixed query budget covers plausible object counts. It supports variable image sizes through coordinates and masks, but source-style group normalization over padded maps can introduce batch-composition effects. For strict per-image consistency, process backbone/adapters per image before combining features, or define masked normalization and retrain; either changes the released batching behavior.

For a new image domain, preserve object identity through augmentation, assess whether horizontal flips/crops preserve labels, rebuild category rows and calibrate thresholds on target validation data. Copy classifier rows only when category meanings match; initialize new rows with random weights and the negative-prior bias, reset their optimizer moments, and retune head and backbone rates separately. Frozen batch-normalization statistics can be unsuitable after a major sensor shift. A deliberate recalibration/training policy requires its own comparison; simply switching a frozen buffer to training mode does not define one.

An irregular graph with only node identifiers is an invalid direct mapping: array interpolation between adjacent identifiers has no geometric meaning. A spatial point cloud needs a specified neighborhood/interpolation operator and dimensional geometry, not a fabricated image grid.

### Sample count and spatial scale

For fresh models, changing $K$ changes coverage and the offset and attention-logit projection output widths, respectively $2MLK$ and $MLK$. Value and final output maps remain $C\to C$ and are retained during conversion. Keep directions/radii explicit, rescale box-coordinate offsets as needed, and start from the baseline geometry-rate ratio before testing rates. Monitor valid sampled mass and AP by object size. More points consume both projection and interpolation work; match total training budget when comparing accuracy.

For checkpoint conversion with integer expansion $K'=rK$, duplicate each sample $r$ times, copy its logit row and subtract $\log r$ from each copied bias. Copy point-case offset rows unchanged; for box-case modules multiply offset weights and biases by $r$, compensating the new denominator. This preserves that attention operator's evaluation output before numerical rounding. It does not preserve optimizer trajectories. Reset changed moments, retain unchanged parameters, and first confirm equal outputs with dropout disabled.

Identical duplicates have symmetric gradients and can remain identical. To learn new locations, apply small, distinct offset-bias perturbations expressed in physical cells or box fractions, then measure the resulting initial output change. This ends exact preservation but supplies different interpolation neighborhoods and gradients. Choose perturbation scale below the feature detail of interest and check sensitivity, rather than assigning an unsupported universal value. Lower the geometry rate initially if offsets leave valid support. Shrinking $K$ generally loses samples and softmax mass; do not label it function preserving.

Adding/removing feature levels changes both encoder memory and the joint softmax. Reuse existing backbone/adapters and their level embeddings where semantics match; initialize new adapters and attention rows using the declared construction, with distinct new level identity. Removing a level requires deleting all its offset/logit rows and rebuilding masks/start indices; remaining logits renormalize. Adding higher resolution increases encoder tokens sharply. These are fresh modified functions even if tensor shapes can be sliced. Compare old model/original recipe, modified model/original recipe, and both models with equal retuning effort. Prioritize geometry learning rate, memory-feasible global batch, schedule measured in updates and small-object recall before enlarging the feed-forward width.

### Depth, refinement and query capacity

Removing decoder layers removes both computation and intermediate box updates. Keep a contiguous prefix and use its last trained head as the new output; rebuild the auxiliary-loss list and restart optimizer state for the conversion experiment. This is an implementable compressed detector, not equivalent to the old final detector. Re-evaluate confidence and localization before recovery training. Since fewer losses are summed, compare both the original coefficients and an explicitly declared auxiliary-weight adjustment; do not hide that change in an average.

Adding a post-normalized decoder layer with zero attention output is **not** an identity: layer normalization still changes its input. For a conservative conversion, add one freshly initialized decoder layer $F$ after the old last hidden state, with the same dimensions and initialization rules as above. Give it the old query positions, encoded memory, masks and valid ratios, and the detached old final box as its cross-attention reference. It performs self-attention, box-relative cross-attention and feed-forward computation with its own normalization parameters; it shares none of its layer weights with the old stack.

Blend hidden states as $t'=t+g(F(t)-t)$, initially $g=0$, constrained to $[0,1]$. Copy the old final class/box heads onto $t'$, preserving the reference that was fed to the **old final head**, not the old final predicted box. Keep the first five auxiliary outputs in a six-layer baseline; replace the old final supervised output with the blended output. Do not add a second copy of the old final loss. Each retained/replacement output keeps the original class/box coefficients, so conversion preserves the number and weights of supervised terms. The old final head is retained as a frozen reference generator for $F$ and is not separately supervised; it can be discarded only if that reference-generation dependency is replaced explicitly.

~~~text
old_hidden, old_head_reference, earlier_outputs = run_old_stack()
old_box = stop_gradient(frozen_old_box_head(old_hidden, old_head_reference))
candidate_hidden = new_decoder_layer(
    old_hidden, old_query_positions, old_box, encoded_memory, masks, valid_ratios)
blended = old_hidden + gate * (candidate_hidden - old_hidden)
replacement_output = copied_heads(blended, old_head_reference)
supervised_outputs = earlier_outputs + [replacement_output]
loss = original_sum_of_per_output_losses(supervised_outputs)
~~~

At zero gate, evaluation outputs match; this does not promise equal random-number consumption or training trajectories. The gate gradient depends on $F(t)-t$, while branch task gradients vanish. Initialize all new/copied optimizer moments to zero, retain unchanged old state, and exclude frozen tensors from decay and updates. Use projected gradient descent for the gate, without weight decay or momentum, starting with the base learning rate; include its gradient in global clipping. Freeze $F$ while the gate is zero and unfreeze after its first positive committed value. A gradient pointing outward can keep the gate at zero. Predeclare an opening budget, such as the first planned epoch of this conversion run; reject the candidate if it stays closed, rather than claiming it learned extra depth. A new branch seed or positive initial gate is a separate budgeted trial; a new seed at zero gate still preserves initial evaluation outputs, whereas a positive initial gate generally does not. Retain the gate and reference generator in the exported architecture unless the complete replacement is validated. This is a new residual adaptation, not the published depth recipe.

Enabling iterative refinement from a plain checkpoint requires cloning shared heads into independent heads, changing references after each layer and applying box-dependent sampling. Retain an untouched plain baseline; reset moments for cloned/changed tensors. Initially identical heads receive different layer states, references and auxiliary assignments, so their gradients need not remain identical. Start recovery with smaller geometry updates and all intermediate losses. Inspect whether early boxes shrink or expand so much that subsequent samples lose support. Turning off detachment is a separate learning change; do not combine it with head cloning and attribute the outcome to refinement alone.

Increasing $Q$ changes dense self-attention and the pool of negative class examples. Copy existing query rows; initialize new rows independently from the declared distribution, reset their moments, and retain shared network tensors. Copying identical query rows would preserve their symmetry. Existing outputs are not preserved because self-attention now includes the new rows. Use training-set count distributions and the maximum target count to choose legal capacity; also raise the final detection cap and evaluation cap only when the task protocol allows it. Otherwise more training queries cannot increase reported output count beyond that cap. Check assignment churn, duplicate predictions, negative-loss scale and quadratic query memory before changing the base rate.

### Cross-domain example: interval detection in sensor streams

For an offline regularly sampled multichannel signal, map images to time windows, boxes to annotated intervals and image categories to event types. Split by independent acquisition/subject before windowing; preserve event boundary conventions. Use a one-dimensional feature pyramid built from biased convolutions followed by group normalization and rectified linear activation: a width-$C$ stem with kernel 3, stride 2 and padding 1, followed by three such downsampling stages. Take the four stage outputs as levels. This is an explicit proposed encoder, not a transferred ResNet checkpoint. Use only target-appropriate amplitude normalization and training-window sampling; no image flips or crops that erase labels without updating intervals.

Replace spatial positions with temporal sine/cosine positions, offsets with one scalar per sample, and bilinear sampling with two-neighbor linear interpolation at $x=sT_l-\tfrac12$. Use valid temporal ratios and interval references $(c,w)$; point offsets divide by padded level length, interval offsets use $w/(2K)$. Initialize heads with alternating left/right directions and increasing radii. Change reference projection to one output and regression heads to two outputs. Apply the same refinement, sigmoid class losses and injective assignment. For predicted and target intervals, let $I$ be intersection length, $U$ union length and $E$ the length of the smallest enclosing interval. Use $\operatorname{GIoU}_{\mathrm{time}}=I/U-(E-U)/E$ in both the matching cost and regression loss, with the existing finite/positive-size checks and declared denominator safeguard. The enclosing penalty is a fraction, not an unnormalized length. Normalize endpoints to the unpadded window and convert selected predictions back to timestamps at inference.

For overlapping deployment windows, assign each window a disjoint central responsibility interval and retain predictions whose centers fall in it; add context on both sides and record truncated-boundary handling. A target belongs to the window owning its center; include its full interval if context covers it, otherwise mark it unsupported rather than silently clipping training truth into a different event. The window's task is explicitly to detect owned events: visible context events centered outside its responsibility interval remain negative examples, without an undeclared ignore rule. This requires a declared maximum event/context extent; events longer than that remain a concrete limitation.

At inference, score all query/class pairs, filter by the held-out threshold and center ownership, then map normalized endpoints to timestamps using the window origin and duration. Remove the image-specific count cap unless a temporal benchmark defines one. Use the target benchmark's event matching/metric, or predeclare temporal overlap and class-matching rules before selecting a threshold from held-out event precision/recall and boundary error. Do not substitute image COCO AP silently. Different predicted centers can still produce duplicate detections of one event across windows; count these under that matching rule rather than assuming ownership eliminates them. This provides interval outputs, not a claim of causal or streaming operation.

Start fresh nontransferred layers with the stated initializers; any reused feature encoder needs compatible time/channel meaning. Tune peak rate, geometry-group ratio, duration, decay and class imbalance jointly under a fixed update budget. Compare a dense temporal-attention baseline with the same features and loss, then the sparse version with and without retuning. Sparse samples can miss short events already lost in the pyramid; increasing sample count cannot restore information discarded by the stem.

## Specific limits and candidate improvements

### Query-only weights cannot inspect the sampled content before weighting it

A fixed query and reference can assign the same sample weights to different local content. More layers partly compensate after information enters the query; the single operation still has this restriction. Deformable Attention Transformer (DAT) is a related solution using shared deformed keys and query-key scores. Its backbone comparisons alter sampling, projections and cost, so they do not prove that this detector should adopt the same design. [DAT, Section 3.2 and Appendix A](https://arxiv.org/html/2201.00520v1).

An implementable detector-specific proposal keeps query-specific samples but adds content scores. Sample a learned key map at the same coordinates, and set the new logit to $a_{qmlk}+u_{qm}^{\mathsf T}k_{qmlk}/\sqrt d$, where $u=W_qz$. Initialize $W_q$ to zero and the key projection randomly. Retain the old offset, logit, value and output weights. At conversion, content scores are zero, preserving the old forward operator; $W_q$ can receive nonzero gradients immediately from differing keys, while the key projection receives no task gradient through this branch until $W_q$ changes. Do not initialize both to zero.

~~~text
locations, base_logits = original_offset_and_weight_branches(query, reference)
key_maps = reshape_and_split_heads(key_projection(memory))
key_maps[batch_padding_mask] = 0                # after projection, including bias
require finite locations before any integer conversion or indexing
keys = sample_each_head(key_maps, locations, half_pixel_outside_array_zeros)
content_query = new_query_projection(query)     # initially zero matrix
scores = base_logits + dot(content_query, keys) / sqrt(head_width)
weights = softmax(scores, all_levels_and_samples)
return original_output_projection(weighted_original_sampled_values)
~~~

Reset only new optimizer moments; initially keep the old schedule as a comparison and separately test a smaller new-score learning rate if score variance grows rapidly. Track entropy, gradient norms, missed objects and total backward memory. Extra keys cost projected-map storage plus sampled-key activations and dot products. Reject the change if a matched-cost increase in ordinary sampling capacity or depth performs better, or if score saturation harms recall. This is a proposed combination; it does not claim novelty or DAT-equivalent behavior.

### Unconstrained sampling can enter regions with no coordinate gradient

Points far outside all valid feature cells cannot recover through local interpolation gradients alone. Merely clamping the final coordinate creates its own zero-gradient region. Limit the following proposal to **decoder cross-attention**, whose sigmoid reference centers lie in $[0,1]$; leave encoder sampling unchanged. A bounded alternative predicts a logit displacement: for valid-image reference center $r$, set $u=\sigma(\operatorname{logit}_{\epsilon}(r)+d)$ and sample at $s=u\odot\rho_l$. This confines centers to the valid rectangle and gives a nonzero sigmoid derivative away from saturation. It changes the inductive bias: direct box-relative cell displacement becomes a nonlinear coordinate.

For a new model, initialize offset weights to zero and choose finite per-head biases around zero, calibrating their resulting physical displacement at representative image sizes. For checkpoint conversion, retain each decoder sampler's old coordinate branch and introduce a new independent affine displacement map with zero weights and these finite biases. Share the existing value projection, masked value maps, attention-logit map, joint softmax and output projection between both branches; only sample coordinates differ. Blend their **pre-output-projection aggregates** as $(1-g)y_{\mathrm{old}}+gy_{\mathrm{bounded}}$. Give each converted sampler a gate initialized to zero, constrained to $[0,1]$ using the same projected, no-decay/no-momentum update and finite opening-budget rejection rule as the depth proposal. Reset new displacement state, retain unchanged state, and freeze each new displacement map until its gate opens. Its gate initially sees the aggregate difference. Retain exactly the original detector outputs and loss weights. Train with a separate geometry group, testing valid mass and boundary-object AP. Export every gate and active branch, or validate the complete endpoint at one before removing an old coordinate branch.

This scope restriction matters even at zero gate. An encoder query at padded column $j=7$ with valid width six has reference $7.5/6=1.25$, outside the inverse-sigmoid contract. The proposal never evaluates its bounded formula on this encoder row; the unchanged original encoder sampler handles it and masks its values later. Decoder reference centers remain legal, so computing the new aggregate for its gate gradient is defined at conversion.

This proposal avoids the fully out-of-bounds region but cannot guarantee large gradients when logits saturate, nor can it inspect context outside the image. It temporarily doubles sampling work and retains both branches until transition. Reject it if failures were actually caused by incorrect valid ratios, if boundary localization deteriorates, or if lower geometry learning rates solve the problem at lower cost. DAT's bounded-offset construction is a related constraint on displacement; it does not establish this coordinate-sigmoid proposal's benefit.

Other operational limits remain: finite query and output counts cap recall; downsampling can erase small objects; absent or incomplete annotations bias unmatched queries toward background; and irregular sampling can be slow on a device without an efficient backward kernel. More training data is not the definition of these limitations. Each has a different remedy and cost, so report them separately from missing experiments.

## Remaining gaps and sources

Historical pretrained weights, exact image-library behavior, native sampler execution, distributed job manifests, internal implementation and augmented test pipeline were not recovered. The report defines tutorial choices where these do not block an implementable method. It does not promise historical score, bitwise checkpoint or runtime reproduction. New sampling, depth and temporal adaptations have no measured benefit here. No detector implementation, model training or dataset evaluation was executed.

## Review status

Document acceptance, implementation success and measured model benefit are separate claims.
