# Focal loss and RetinaNet for dense object detection

## When this combination helps

A dense detector tests many candidate boxes per image. Even small classification errors on many obvious background regions can outweigh the few examples that tell the model what an object looks like. **Measure the contribution of those negatives, then try focal loss if they dominate.** Keep the original candidate grid for the first comparison. Focal loss changes the gradient each binary decision supplies. It cannot give an object a positive training box if assignment misses it, correct a missing label or save the work of evaluating every location.

Lin, Goyal, Girshick, He and Dollár published [*Focal Loss for Dense Object Detection*](https://openaccess.thecvf.com/content_ICCV_2017/papers/Lin_Focal_Loss_for_ICCV_2017_paper.pdf) at the 2017 International Conference on Computer Vision. Page, figure and table references below use the [supplied revision of 7 February 2018](https://arxiv.org/pdf/1708.02002v2). That revision includes both appendices and an additional ResNeXt result.

The most informative same-network result is **34.0 versus 31.1** box average precision (AP) in Tables 1a–b. The authors selected the positive class weight separately for each focusing strength. This supports trying the pair of settings together. It leaves the separate effects of focusing, class balance and total gradient scale open.

## What changed

The [Single Shot MultiBox Detector](https://arxiv.org/pdf/1512.02325) (SSD, section 2.2) already predicted classes and offsets at multiple resolutions. It matched each object to its best default box and added high-overlap matches. It trained a softmax with a background class, ranking negatives by confidence loss and keeping at most three per positive. [Online hard example mining](https://arxiv.org/pdf/1604.03540) (section 4.1) instead ranks regions by loss, suppresses overlapping regions and backpropagates through a hard subset. This training selection differs from suppressing duplicate predictions at inference.

RetinaNet combines three decisions.

- It reuses the [region proposal network's](https://arxiv.org/pdf/1506.01497) anchors, fixed reference boxes tiled over space. A [feature pyramid network](https://openaccess.thecvf.com/content_cvpr_2017/papers/Lin_Feature_Pyramid_Networks_CVPR_2017_paper.pdf) (FPN) gives high-resolution features access to coarser context. RetinaNet changes the levels and adds intermediate scales. It predicts final classes and boxes directly, without a second proposal classifier.
- One tower of convolutions predicts independent foreground logits, the real values before a sigmoid. A second tower predicts one four-coordinate correction per anchor shared by all classes. Sharing within each tower across levels limits parameters. Separate towers allow the classification and localization features to diverge.
- It sets low initial foreground odds and continuously discounts easy classifications, including easy positives. Every valid anchor still participates. The low initial foreground score changes where optimization starts. Focusing changes what learning favors throughout training. Hard errors due to bad annotations can therefore retain substantial influence.

The [residual network](resnet-2016-residual-learning.md) (ResNet) is an inherited feature extractor. I treat its pretrained stages as a primitive and expand the pyramid, heads, labels, losses, update and decode together. Historical alternatives such as the failed hinge trial and two-stage proposal sampling are comparisons. They are unnecessary to run this detector.

## Read the comparisons before choosing settings

The Common Objects in Context (COCO) experiments used trainval35k, about 80,000 training images plus 35,000 validation images. The remaining 5,000 validation images formed minival. The main test-dev results came from the evaluation server. The [COCO evaluator](https://github.com/cocodataset/cocoapi/blob/8c9bcc3cf640524c4c20a9c40e89cb6a2f2fa0e9/PythonAPI/pycocotools/cocoeval.py) averages interpolated precision over valid categories, recall points and ten intersection over union (IoU) thresholds from 0.50 through 0.95. IoU divides the common area by the union area. The paper reports AP in points. AP at 0.75 alone tests a stricter overlap than AP at 0.50.

| Decision | Reported comparison | What could change the choice |
| --- | --- | --- |
| Initial bias and weighting | Section 5.1 reports early divergence with ordinary initialization and cross entropy. With prior 0.01 the 50-layer detector at a short side of 600 pixels reached 30.2 on minival. Table 1a gives 30.2 at $\alpha=0.50$, 31.1 at 0.75 and 10.8 at 0.25. | Test the prior even for cross entropy. Equal weights of 0.5 halve the unweighted loss. A matching AP number does not establish identical updates. |
| Focusing strength | In Table 1b the selected $(\gamma,\alpha)$ moves from $(0,0.75)$ to $(0.5,0.50)$ and $(2,0.25)$, scoring 31.1, 32.9 and 34.0. Holding 0.25 fixed gives 33.7 at exponent one and 32.2 at five. | Sweep the pair jointly. To test attribution, also hold the class factor fixed and compare both unchanged rates and equal-budget rate searches. |
| Loss shape | Table 3 uses the same 50-layer, 600-pixel setting. The two alternative focal curves at $(\gamma,\beta)=(2,1)$ and $(4,0)$ achieved 33.8 and 33.9 versus 34.0 for standard focal loss. Section 5.1 reports instability with an abrupt hinge on probability. | Similar selected results make the exact curve less compelling. No run-to-run intervals establish a meaningful ranking within tenths of a point. |
| Mining | Table 1d switches to ResNet-101 at 600 pixels on minival. Focal training scored 36.0 versus 32.8 for the best displayed mining setting, 128 examples and overlap threshold 0.5. Enforcing 1:3 in that setting scored 31.1. | The ratio variant also suppresses overlapping examples. It differs from SSD's original rule. Selection, overlap diversity and the number of gradients all change. |
| Anchors | Table 1c uses ResNet-50 at 600 pixels. One square scored 30.3. With three ratios, two, three and four scales scored 34.2, 34.0 and 33.8. | Check how many objects get a positive and measure prediction cost before buying more anchors. Density also changes output channels, negative counts and normalization. |
| Compute | Table 1e uses test-dev. ResNet-101 goes from 36.0 at 600 pixels and 122 milliseconds per image to 37.8 at 800 and 198 milliseconds. Small-object AP moves from 17.4 to 20.2. | Figure 2 spans five scales per backbone and gives no timing intervals. Its 50-layer, 500-pixel inset says 73 milliseconds where Table 1e says 72. On the same M40 device the 600-pixel RetinaNet scored 36.0 versus 36.2 for a two-stage detector taking 172 milliseconds. |
| Longer training and capacity | Table 2 adds scale jitter and 1.5 times the training duration at 800-pixel evaluation, reaching 39.1 with ResNet-101. The supplied revision adds 40.8 with ResNeXt-101, the 32×8d variant named in section 5.3. | The original conference Table 2 ends at 39.1. Separate jitter from duration and backbone. The revision's 40.8 overall also happens to be the 800-pixel baseline's AP at 0.75 in Table 1e. |

Figure 2 omits a fast low-accuracy point and marks one competitor's time as extrapolated. Its 156 milliseconds for the 513-pixel Deconvolutional Single Shot Detector is below the plotted 198 milliseconds for RetinaNet-101 at 800. Table 2 supplies no matched timing to validate section 5.3's speed claim for the longer recipe. The revision itself mentions a subsequent two-stage improvement. Measure the complete input-to-output path again on the target device.

Figure 4 holds a converged 101-layer, 600-pixel model trained at $\gamma=2$ fixed. The authors sampled about ten million negative and one hundred thousand positive windows. Within each group they recomputed losses at several exponents, sorted ascending and divided cumulative sums by that group's total. The background curve for two stays near zero until the final fraction. Positive curves separate much less. These plots show concentration within groups. Normalizing each curve separately hides the absolute balance between groups, and losses cannot show cancellation between parameter gradients. To test the explanation, also record separate sums of absolute logit derivatives and norms of the positive and negative contributions to the same shared layer at initialization, early training and convergence. Match the backbone, initialization, assignment, images and evaluation limits.

## Implement the classifier loss

For one binary logit $x$ and target $t\in\{0,1\}$, write $y=2t-1$, $z=yx$, $p_t=\sigma(z)$ and $q=\sigma(-z)$. The sigmoid $\sigma$ maps a real number to a probability. Set $a$ to $\alpha$ on the positive class and $1-\alpha$ on the negative, or use one for both to disable balancing. Equations 1–5 and 9–10 give

$$
L=-a q^\gamma \log p_t,\qquad
\frac{\partial L}{\partial x}
=a y q^\gamma\left(\gamma p_t\log p_t-q\right).
$$

Dropping the first term in parentheses would detach the modulation from the computation graph. At $p_t=0.9$ and $\gamma=2$ the loss is one hundredth of the corresponding cross entropy, but the gradient ratio is about 0.029. For a very wrong prediction the derivative approaches $-ay$. As the prediction becomes easy its magnitude approaches $a(\gamma+1)q^{\gamma+1}$ to leading order. Figure 1 shows the loss at five exponents. Figures 5–6 use signed logits instead. The unweighted focal derivative can even dip below $-1$ for a wrong positive. The negative derivatives plotted in Figure 6 describe the signed coordinate or a positive label. A negative label reverses the derivative with respect to $x$.

Appendix A's alternative, called focal loss star, uses $\operatorname{softplus}(-\gamma z-\beta)/\gamma$ before class weighting. The shift applies **after** the label sign. The divisor cancels the derivative's slope multiplier, so the derivative including class weighting is $-ay\sigma(-\gamma z-\beta)$. Figure 7 colors curves by whether AP exceeded 33.5 and the appendix reports $\alpha=0.25$ in its sweep. The chart does not identify every setting or establish that every decreasing curve works.

**Inputs.** `x` is a scalar logit and `t` a binary target. `loss` has kind `power` or `star`, finite `gamma`, optional `alpha` in the closed unit interval, and finite `beta` for star. `binary` returns a scalar with its derivative implemented by automatic differentiation through all operations. `softplus(u)` is the stable primitive for the logarithm of one plus the exponential of `u`, with derivative `sigmoid(u)` even at zero. Use stable sigmoid and softplus and at least 32-bit floating-point arithmetic in losses, coordinates and reductions. Reject nonfinite values before use.

```text
binary(x, t, loss):
    require finite(x) and t in {0,1}
    a = 1
    if loss.alpha is present:
        a = loss.alpha if t == 1 else 1 - loss.alpha
    z = (2*t - 1)*x
    g = loss.gamma
    if loss.kind == star:
        require g > 0
        return a * softplus(-(g*z + loss.beta)) / g
    require loss.kind == power and g >= 0
    ce = softplus(-z)
    if g == 0: return a * ce
    return a * exp(-g * softplus(z)) * ce
```

The power branch evaluates the logarithm of $q$ directly, avoiding subtraction from a rounded one and a singular power derivative at zero. Very easy terms can still underflow. At $x=0$, $t=1$, $\alpha=0.25$ and $\gamma=2$, power loss gives $0.25\log(2)/4$ with derivative about $-0.07457$. Freezing the multiplier gives $-0.03125$. The star branch with shift one gives derivative $-0.25\sigma(-1)$ and loss $0.25\operatorname{softplus}(-1)/2$. The star branch recovers cross entropy at $(1,0)$, the power branch at zero focusing, in each case with the same class factors. Neither changes the inference sigmoid.

## Build one prediction grid and retain its identities

Figure 3 draws three examples of head attachment. Use all five levels specified in section 4 and footnote 2. At strides 8, 16 and 32, send the merged features down the pyramid before the final smoothing convolutions. The two coarser levels follow a separate path from the last backbone stage. Omitting stride four saves work. Using only the final backbone layer gave poor preliminary results according to section 4, with no measured effect size there.

**Inputs.** An image record `I` contains a unique image key and finite pixels of size $H_0\times W_0\times3$, with positive dimensions. A training record also contains a possibly empty list `G` of fully annotated, non-crowd boxes with unique object keys, category keys and positive area inside the image. Exclude records with unknown regions from this tutorial. Boxes use continuous edges, left and top included, right and bottom excluded.

**Model.** `D` stores the detector, preprocessing for its pretrained weights, the ordered list of $K>0$ distinct category keys, an ordered list `R` of $A$ positive pairs (scale, height divided by width), the loss choice and a positive evaluation short side `S`. The default pairs iterate $2^{j/3}$ for $j=0,1,2$ in the outer loop and visit ratios $(1,2,0.5)$ inside it. In all procedures `A` is the current full length of `D.R` including disabled entries, `K` is the current length of `D.categories` and category keys must belong to that list. Indices start at zero, ranges exclude the upper bound and ties in rounding go up.

**Coordinates.** `center_size` converts edges to center and dimensions. `edges` is the inverse. For bilinear resize, map horizontal output index $j$ to $(j+0.5)/s_x-0.5$ in input index coordinates and map the vertical index analogously using $s_y$. Clamp each coordinate to the first and last input indices, then interpolate adjacent values without extra filtering. Keep floating-point pixels. The pretrained model's `preprocessing` may only reorder channels, rescale intensities and normalize them. Disable any resize, crop, flip or other change of spatial coordinates in the pretrained transform. Padding is zero after input normalization.

```text
prepare(I, S, flip, preprocessing):
    H0,W0 = image_dimensions(I.pixels)
    s = min(S / min(H0,W0), 1333 / max(H0,W0))
    H,W = max(1,round(H0*s)), max(1,round(W0*s))
    sx,sy = W/W0, H/H0
    U = bilinear_resize(I.pixels, H,W)
    if flip: U = horizontal_reverse(U)
    Z = preprocessing(U)
    require shape(Z) == (H,W,3) and finite(Z)
    X = pad_bottom_right(Z, 128*ceil(H/128), 128*ceil(W/128))
    return X, (I.key,H0,W0,H,W,sx,sy,flip)

transform(G, meta):
    out = []
    for (object,category,l,t,r,b) in G:
        l,t,r,b = meta.sx*l, meta.sy*t, meta.sx*r, meta.sy*b
        if meta.flip: l,r = meta.W-r, meta.W-l
        append (object,category,l,t,r,b) to out
    return out
```

The long-side cap comes from the [Detectron baseline](https://github.com/facebookresearch/Detectron/blob/04155a01a6ea68f22ac27c79a822066457941ece/configs/12_2017_baselines/retinanet_R-50-FPN_1x.yaml). Using measured scale factors after rounding, padding each image independently and masking centers outside the resized image are portable choices. A valid anchor may straddle an edge. Keep its full geometry during matching.

**Inputs.** `C3,C4,C5` are outputs of the pretrained residual network with 512, 1024 and 2048 channels and strides 8, 16 and 32. Keep its batch normalization statistics and affine parameters fixed for all calls. `conv(W,X)` uses the named kernel and its bias. Lateral kernels are one by one. All other new kernels are three by three with one pixel of zero padding. Stride is one unless shown. All intermediate pyramid and tower outputs have 256 channels. The rectified linear unit `relu` takes the maximum with zero and uses derivative zero at zero. `up2` repeats rows and columns twice. `rows` is an ordered map. Iteration over cells is row-major and iteration over `R` includes only active pairs. Output channels retain their original indices even for an inactive pair.

```text
predict(D, X, meta):
    C3,C4,C5 = D.backbone(X)
    M[5] = conv(D.lat5,C5)
    M[4] = conv(D.lat4,C4) + up2(M[5])
    M[3] = conv(D.lat3,C3) + up2(M[4])
    for l in [3,4,5]: P[l] = conv(D.smooth[l], M[l])
    P[6] = conv(D.extra6,C5,stride=2)
    P[7] = conv(D.extra7,relu(P[6]),stride=2)
    rows = {}
    for l in [3,4,5,6,7]:
        u,v = P[l],P[l]
        for i in range(4):
            u = relu(conv(D.class_layer[i],u))
            v = relu(conv(D.box_layer[i],v))
        L = conv(D.class_out,u)                 # H_l by W_l by (A*K)
        B = conv(D.box_out,v)                   # H_l by W_l by (A*4)
        require finite(L,B)
        d = 2^l
        for row,col in cells(P[l]):
            x,y = (col+0.5)*d, (row+0.5)*d
            if x >= meta.W or y >= meta.H: continue
            for a,(scale,r) in indexed_active(D.R):
                side = 4*d*scale
                anchor = (x,y,side/sqrt(r),side*sqrt(r))
                key = (meta.key,l,row,col,a)
                rows[key] = (anchor,L[row,col,a*K:(a+1)*K],B[row,col,4*a:4*a+4])
    return rows
```

At level three, row two, column three, the first anchor has center $(28,20)$ and size $32\times32$. The next ratio doubles height relative to width at equal area. With two categories its logits are channels two and three and its offsets are channels four through seven. At level seven the largest square has side $512\cdot2^{2/3}\approx813$. The same two output convolutions act at both locations, so gradients from all levels add to one parameter set per tower. The two towers each own separate weights.

## Match, supervise and normalize

For a fixed anchor, section 4 uses maximum IoU of at least 0.5 for foreground, below 0.4 for background and leaves a gap in between. I use those thresholds literally. The reference to proposal networks leaves a possible exception for the best anchor per object. The historical implementation makes a different choice, described below. Audit ground-truth objects left without matches before deciding whether to change this rule.

**Inputs.** `rows` contains an anchor in center-size form, $K$ logits and four raw deltas in horizontal, vertical, log-width and log-height order. `G` here is transformed. `iou` takes two edge boxes, intersects each axis with a floor of zero and divides the product by the union area. Require finite positive sizes and union. Object keys have a deterministic total order. `tau` is a positive transition in the regression loss. `quality` defaults to false. Set it to true only for the later experiment. `detach` blocks gradients. `decode` returns an unclipped edge box and rejects invalid sizes.

```text
decode((x,y,w,h), (dx,dy,dw,dh)):
    limit = log(1000/16)
    p = (x+w*dx, y+h*dy, w*exp(min(dw,limit)), h*exp(min(dh,limit)))
    require finite(p,edges(p)) and positive_dimensions(p,edges(p))
    return edges(p)

image_loss(D, rows, G):
    cls,box,n,used = 0,0,0,false
    for key,(a,L,B) in rows:
        best = none
        if G is not empty:
            g = argmax over G of iou(edges(a),g.edges), ties by least object key
            m = iou(edges(a),g.edges)
            if 0.4 <= m and m < 0.5: continue
            if m >= 0.5: best = g
        used = true
        target = zeros(K)
        if best is not none:
            n = n+1
            k = index_of(D.categories,best.category)
            target[k] = 1
            if D.quality:
                target[k] = detach(iou(decode(a,B),best.edges))
            x,y,w,h = a
            X,Y,W,H = center_size(best.edges)
            T = ((X-x)/w,(Y-y)/h,log(W/w),log(H/h))
            require finite(T)
            for j in range(4):
                e = abs(B[j]-T[j])
                if e < D.tau: box += e*e/(2*D.tau)
                else: box += e-D.tau/2
        for k in range(K):
            if D.quality:
                p,t = sigmoid(L[k]), target[k]
                cls += (p-t)^2 * ((1-t)*softplus(L[k]) + t*softplus(-L[k]))
            else:
                cls += binary(L[k],target[k],D.loss)
    return (cls+box)/max(n,1),used
```

A foreground anchor supplies one positive **binary decision** and $K-1$ negatives. Background supplies $K$ negatives and no box. Ignored and padded locations supply neither. If every row is masked or ignored, `used` is false. The image stays in the window size but contributes zero data gradient. Even if no image contributes a data gradient, a valid window still advances the stream, momentum, weight decay and step. For example, a one-pixel-high image after resizing admits no valid center. The count $n$ spans all levels of one image and counts positive anchors once, including in the quality experiment. It can exceed the object count. Section 4.1 states the classification denominator. I use the same one for the sum of all four regression terms and floor it at one. A verified empty image with valid rows still trains background. Empty labels of unknown completeness must never be treated as verified absence.

The target encoding follows [the original region-based convolutional neural network (R-CNN), Appendix C](https://arxiv.org/pdf/1311.2524). For an anchor $(28,20,32,32)$ and the same size box shifted right by eight, IoU is $24/40=0.6$. The target is $(0.25,0,0,0)$. At zero prediction and $\tau=1$, this adds 0.03125 and a derivative of $-0.25$ on the first delta before normalization. Decoding the target restores center $(36,20)$. The inverse holds before clipping and when both size ratios are at most 62.5. I start with the unit transition from [Fast R-CNN, equation 3](https://arxiv.org/pdf/1504.08083) and unit scale factors on raw targets. A smaller transition increases curvature near zero. Check the ratio of classification to regression gradients when changing it.

Suppose two images have combined numerators 2 and 12 and positive counts 1 and 3. Averaging the two returned losses gives 3. Pooling the numerators and counts gives 3.5. Per-level normalization would give even an almost empty level its own denominator. These choices change the training target. A detector using a fixed set of queries, such as [Deformable Detection Transformer](deformable-detr-2021-object-detection.md), has a different matching rule and object denominator.

## Initialize and update one shared detector

Each sigmoid bias starts at $\log(\pi/(1-\pi))$, about $-4.595$ for $\pi=0.01$. At zero feature contribution the initial odds of a positive in **each channel** are one to 99. The sum of 80 such scores is 0.8. These scores need not sum to one and do not define a joint foreground probability. Applying a background softmax would change the model. With unweighted binary cross entropy, the initial background derivative at this bias is 0.01 instead of 0.5. Focusing with $\gamma=2$ reduces the unweighted derivative to roughly three millionths. Both the prior and the loss can affect stability.

**Inputs.** Initialize `D` with an ImageNet-pretrained 50- or 101-layer residual network (ResNet), its matching preprocessing and declared categories. All pyramid and head parameters have the shapes in `predict`. For the default grid, all pairs are active with `S=600`, `quality=false`, `tau=1` and `loss=(power,2,0.25)` in kind, exponent, class-weight order. Use the same notation for other loss settings with the star shift supplied separately.

**State.** The optimizer owns all new parameters and the backbone convolutions from stage three onward. Earlier stages and every batch normalization parameter and buffer are frozen. `state` contains the complete model and metadata, velocities, committed step count, a reproducible stream of shuffled training records and augmentation draws, and the complete plan. The stream reshuffles after each pass. `peek` returns the next records, flip decisions and a tentative successor stream without advancing the committed one. Require a nonempty training set. `plan` specifies window size `N`, peak rate, warmup length `w`, step boundaries and termination `T` with `0 <= w < b1 < b2 < T`.

**Primitives.** `fan_in` and `fan_out` count the input and output channels respectively times the kernel area. The symbol `^` denotes exponentiation. A gradient of a constant loss is an all-zero array, even if no parameters appear in its computation. `atomic_commit` installs and returns the entire next state at once. `valid_and_finite` checks metadata, dimensions and finite numeric contents.

**Conditions.** `pi` defaults to 0.01. Require a positive integer window and positive finite peak rate. All computations reject invalid inputs, nonfinite values or nonpositive box sizes before dependent use. Workers synchronize failure flags before any dependent collective or commit. A failed check aborts the window on all workers and retains the last committed state.

```text
initialize(D, pi, stream, plan):
    require 0 < pi < 1
    for each pyramid kernel W:
        h = sqrt(6/(fan_in(W)+fan_out(W)))
        W = independent_uniform(-h,h)
    for each tower kernel W including both outputs:
        W = independent_normal(mean=0,standard_deviation=0.01)
    zero all new biases
    D.class_out.bias[:] = log(pi)-log(1-pi)
    require valid_and_finite(D)
    return (D,zeros_like(trainable(D)),0,stream,copy(plan))

fit(state,plan):
    require valid_and_finite(state) and state.plan == plan and 0 <= state.step <= plan.T
    while state.step < plan.T:
        D,V,u,stream,saved_plan = state
        window,next_stream = peek(stream, plan.N, flip_probability=0.5)
        rate = plan.peak
        if u < plan.w: rate *= 1/3 + (2/3)*u/plan.w
        if u >= plan.b1: rate *= 0.1
        if u >= plan.b2: rate *= 0.1
        # Process disjoint parts of this exact window on the workers.
        local = zeros_like(V)
        for I,G,flip in this_worker_part(window):
            X,meta = prepare(I,D.S,flip,D.preprocessing)
            rows = predict(D,X,meta)
            loss,used = image_loss(D,rows,transform(G,meta))
            require finite(loss)
            if used: local += gradient(loss,trainable(D),unused_as_zero=true)
        grad = sum_across_workers(local)/plan.N
        require finite(rate,grad)
        candidate = copy(D)
        for p in trainable(D):
            g = grad[p]
            if p is a kernel: g += 0.0001*D[p]
            U[p] = 0.9*V[p] + g
            candidate[p] = D[p] - rate*U[p]
        require valid_and_finite(candidate,U,u+1,next_stream,saved_plan) on every worker
        state = atomic_commit(candidate,U,u+1,next_stream,saved_plan)
    return state
```

The pyramid uses an explicit variance-scaled uniform fill. Detectron calls its own Xavier initializer. The paper refers to the FPN recipe and leaves some output weights ambiguous. The author's [head builder](https://github.com/facebookresearch/Detectron/blob/04155a01a6ea68f22ac27c79a822066457941ece/detectron/modeling/retinanet_heads.py) confirms the 0.01 standard deviation even on output kernels.

Section 4.1 uses synchronized stochastic gradient descent over eight devices, two images each, with peak 0.01, momentum 0.9, decay 0.0001 and horizontal flips. For this paper-based start set $(N,w,b_1,b_2,T)=(16,0,60000,80000,90000)$. Update indices 59,999 and 60,000 use 0.01 and 0.001 respectively. Use 0.0001 from 80,000. The stated 10–35 training hours cover Table 1e models. The code above chooses constant resolution, a half chance of flipping, no bias decay and the same step multiplier on all trainable groups. Warmup is optional. The paper gives no warmup rule or complete jitter schedule.

On the first one-image, one-positive update with one category and logit zero, the class bias receives the derivative $-0.07457$ calculated above if no other rows are valid. With rate 0.01 and zero velocity its value increases by about 0.000746. Box parameters receive only regression gradients by default. A window without positives can still move them through momentum or decay. Both towers send gradients to the same feature maps. Random output kernels allow earlier trainable layers to change on the first update, subject to active rectifiers and nonzero feature gradients.

Save the plan, stream position, augmentation random state, class order, grid, activation flags, frozen state and successful step alongside model and velocities. On resume validate shapes, finiteness and matching metadata before use. Never regenerate biases or count failed attempts toward decay. Recompute a failed window only after addressing the numerical cause, using the same data and draws. Recomputing activations within a successful window must also reuse inputs, with no second gradient accumulation. The fixed normalization and per-image padding make regrouping the same window algebraically equivalent up to arithmetic order. For a worker operation that averages gradients, compensate for its division before applying the single window divisor. Do not update momentum once per microbatch.

## Turn scores into detections

Section 4.1 sets a 0.05 confidence threshold, at most 1,000 candidates per level, then a merged non-maximum suppression threshold of 0.5. Follow the [release's inference path](https://github.com/facebookresearch/Detectron/blob/04155a01a6ea68f22ac27c79a822066457941ece/detectron/core/test_retinanet.py) for class-specific suppression and a final image cap. Preserve the original anchor and category even if many scores tie.

**Inputs.** `detect` receives a frozen model and one unlabeled image. `rank` sorts by decreasing score then increasing row key and class index. `clip` clamps both horizontal edges to the original width range and both vertical edges to the height range. Use stable sigmoid, check finiteness and return an explicit failure for invalid arithmetic. A finite edge box collapsed by image clipping is simply discarded. Inference has no label-dependent branches or mutable training state. `COCO_box_metrics` is the standard Common Objects in Context bounding box evaluator with a possibly empty detection set.

```text
detect(D,I):
    X,meta = prepare(I,D.S,false,D.preprocessing)
    rows = predict(D,X,meta)
    pool = []
    for l in [3,4,5,6,7]:
        candidates = []
        for key,(a,L,B) in rows with key.level == l:
            for k in range(K):
                s = sigmoid(L[k])
                if s > 0.05: append (s,key,k) to candidates
        for s,key,k in rank(candidates)[:1000]:
            a,L,B = rows[key]
            lft,top,rgt,bot = decode(a,B)
            b = clip((lft/meta.sx,top/meta.sy,rgt/meta.sx,bot/meta.sy),
                     [0,meta.W0],[0,meta.H0])
            if area(b) > 0: append (s,key,k,b) to pool
    kept = []
    for s,key,k,b in rank(pool):
        if any(iou(b,c.box) > 0.5 for c in kept if c.class_index == k):
            continue
        append (s,key,k,b) to kept
        if length(kept) == 100: break
    return [(I.key,D.categories[k],s,b,key) for s,key,k,b in kept]

evaluate(D,held_out):
    results = []
    for I in held_out.images:
        results.extend(detect(D,I))
    # Evaluate on the full image list, including those with no detections.
    return COCO_box_metrics(held_out.annotations,held_out.image_keys,
           [(image,category,score,(l,t,r-l,b-t))
            for image,category,score,(l,t,r,b),key in results])

train_and_evaluate(D,pi,stream,plan,held_out):
    state = initialize(D,pi,stream,plan)
    trained = fit(state,plan)
    return trained,evaluate(trained.D,held_out)
```

If the evaluation loader needs a first row to infer type, construct an empty detection set with the evaluation image and category keys. A detector with no hits on an annotated category receives zero AP there. Categories without evaluable targets are excluded.

Consider two overlapping class A predictions at different levels with scores 0.91 and 0.89 and IoU 0.6. The first anchor also has a class B score of 0.90. All three can enter the pool, and the first two by score survive with the same decoded box and different categories. A per-anchor maximum would lose B. A within-level suppression pass alone would keep the second A. A score equal to 0.05 is excluded and overlap equal to 0.5 does not suppress. If a resized edge box is $(20,10,60,40)$ at scale two on both axes, return $(10,5,30,20)$ before converting to the evaluator's width and height. A completely quiet image yields an empty list.

## What an archived checkpoint changes

The source record links the exact functions in Detectron revision `04155a01`. Its ResNet-50 baseline uses short side 800, long-side cap 1333 and 81 configured classes including a background identifier. The default sigmoid head predicts 80 foreground channels per anchor. The configuration's ratio order is $(1,2,0.5)$. The implementation rounds base widths and heights and uses inclusive pixel endpoints. Recreate those conventions and channel order for its weights. A direct copy into continuous unrounded geometry changes the decoded predictions.

- `_get_retinanet_blobs` first marks all anchors tied for any object's highest overlap plus all anchors at or above 0.5. It chooses each anchor's own maximum-overlap object. It records foreground indices **before** overwriting labels below 0.4 with background. Regression locations use the final positive labels. An isolated best match of 0.45 can thus become positive. One at 0.35 can enter the count and still finish as background without a regression row. The count is taken over the precomputed field before the classification crop.
- `add_retinanet_blobs` excludes crowd targets and requires nonempty remaining ground truth. It sums the earlier counts **plus one per image** into the local batch's `retnet_fg_num`. Each level's classification and box operators receive that same argument and a device scaling factor. For counts 1 and 3 the argument is 6. This differs from either 4 or separate per-image divisors. The box transition argument is 0.11. For the [Caffe2 classification kernel](https://github.com/pytorch/pytorch/blob/b31f58de6fa8bbda5353b3c77d9be4914399724d/modules/detectron/sigmoid_focal_loss_op.cu) and [selected regression kernel](https://github.com/pytorch/pytorch/blob/b31f58de6fa8bbda5353b3c77d9be4914399724d/modules/detectron/select_smooth_l1_loss_op.cu) in PyTorch v1.6.0, both forward and backward divide by that argument floored at one. The class kernel maps label zero to all negatives and ignores label minus one. The exact binary used in each historical run is unknown.
- Default solver code warms up linearly from one third for 500 updates, doubles bias gradients without bias decay and handles momentum rescaling at large rate changes. At inference `im_detect_bbox` uses zero as the coarsest level's score cutoff to reduce empty results. A sole level-seven score of 0.03 can therefore survive there. The tutorial consistently applies 0.05.
- Later [Detectron2](https://github.com/facebookresearch/detectron2/blob/8b61e102e7708427e039ecd9691bf159f4d34e5d/detectron2/modeling/meta_arch/retinanet.py) permits low-quality matches and updates a moving denominator on loss calls. Starting at 100, it takes 90 percent of the old value and 10 percent of the local positive count floored at one. Four positives give 90.4 on the first call. Repeated forwards and microbatch splits can therefore change its state. Preserve this scalar explicitly if resuming that implementation. The later [fvcore loss helpers](https://github.com/facebookresearch/fvcore/blob/8363d8d9e048e04a528112a15a50696fe125f97f/fvcore/nn/focal_loss.py) default to no class weighting and no reduction. Its star helper has no shift, so it covers $(4,0)$ directly but cannot express $(2,1)$ with its gamma argument alone.

## Adapt the detector where the error starts

For another box-labeled image collection, preserve category semantics, resize conventions and registration of boxes to pixels. Split related images by acquisition before selecting scales. A road camera with exhaustive vehicle boxes supplies the same kind of supervision. A production line with only whole-image defect tags cannot tell this matcher where the defect is or whether other areas were reviewed. Treating every unmarked anchor there as background can train away the actual signal. For a new category vocabulary, build a new detector with the right output width, load only compatible pretrained backbone parameters and call `initialize`. A binary classifier with many known easy negatives can reuse the same loss, with a denominator chosen for its own labels.

Measure which failure actually occurs before choosing one of the next two proposals. These are independent experiments on the tutorial detector. Each starts from a **copy** of a validated checkpoint with unchanged category order. Compare with a continuation control using the same velocity reset, data stream, number of updates and validation budget.

### If tiny boxes get no positive anchors

Inspect the best IoU available to each object after resizing and the number of positive anchors it actually owns after ties. At the finest level an aligned 16-pixel square inside a 32-pixel square reaches only 0.25. If such cases are frequent, test one extra square with scale 0.5. Using the same expanded head at every level is deliberately simple. It can introduce redundancy at coarser levels. [Adaptive Training Sample Selection](https://arxiv.org/pdf/1912.02424), Algorithm 1, addresses the related problem by selecting nearby candidates per level and deriving an object-specific threshold from the mean and standard deviation of candidate overlaps, with a center constraint. Changing assignment alone cannot add a missing feature resolution.

**Inputs.** `base` is a valid trained tutorial model with nine active anchors and `quality=false`. `append_outputs` concatenates whole output filters and biases on the output axis, leaving old rows in place. Use independent draws for each new coefficient. `plan` and `stream` are new training inputs, with the same start in the control. `panel` is a nonempty fixed set of labeled validation images including the full evaluation annotation record. Close comparisons use exact identities and absolute and relative tolerances of 0.00001 for real values. `normal` takes mean and standard deviation. `run` returns a fitted checkpoint and its metrics. `compare` uses the supplied stream from its start for each call and returns the unchanged control and a single requested intervention.

```text
run(D,stream,plan,panel):
    start = (D,zeros_like(trainable(D)),0,copy(stream),copy(plan))
    result = fit(start,plan)
    return result,evaluate(result.D,panel)

compare(base,mode,stream,plan,panel):
    D = copy(base)
    if mode == small:
        append (scale=0.5,ratio=1,active=false) to D.R
        D.class_out = append_outputs(D.class_out,K,normal(0,0.01),bias=log(1/99))
        D.box_out = append_outputs(D.box_out,4,normal(0,0.01),bias=0)
        require valid_and_finite(D)
        for I,G in panel:
            X,m = prepare(I,D.S,false,D.preprocessing)
            old,new = predict(base,X,m),predict(D,X,m)
            require same_keys_and_close_values(old,new)
            old_loss,old_used = image_loss(base,old,transform(G,m))
            new_loss,new_used = image_loss(D,new,transform(G,m))
            require old_used == new_used and close(old_loss,new_loss)
            require same_identities_and_close_values(detect(base,I),detect(D,I))
        D.R[last].active = true
    else:
        require mode == quality
        D.quality = true
    require valid_and_finite(D)
    return run(copy(base),stream,plan,panel), run(D,stream,plan,panel)
```

Investigate tied cutoffs separately. The disabled extra filters cannot participate in matching, the denominator, suppression or ranking. No training occurs during this check. In exact arithmetic all original outputs survive conversion. Activating the filters leaves the old raw outputs unchanged at that instant, but the new candidates compete for the same caps. New positives can change the loss scale for **old** rows too, once the positive count exceeds the floor of one. A 16-pixel target centered on a finest-level grid point now matches the new square exactly. A target between centers can still miss.

A new classification output can receive gradients on the first update even with only negatives. Filter gradients also depend on nonzero tower features. A new box filter needs a positive and a nonzero residual for a direct data gradient. Independent filters avoid identical parameter starts. Gradients also reach shared features immediately if the paths are active. Removing the last pair and its output slices before training restores the original detector. After joint training this would leave modified shared parameters. Restore the whole saved control to roll back. Reject expansion if unmatched objects fall but final small-object AP or recall at the deployment false-positive budget fails to improve, or if candidate competition damages other sizes. Include a same-budget higher-resolution control when small objects lack visible detail.

### If the wrong box wins suppression

For same-class overlaps, check how often the top score chooses the worse localized candidate when a better candidate reached the pool. The original target is one on a matched class regardless of how well the model's decoded correction fits. `compare` in quality mode adapts [Quality Focal Loss, equation 2](https://arxiv.org/pdf/2006.04388) to the same anchors and regression loss. The `D.quality` branch in `image_loss` substitutes the detached IoU of the **current decoded box** on its matched class and zero elsewhere. It uses squared prediction error times binary cross entropy with this soft target, without an extra class factor. It leaves the box loss, positive count and inference sigmoid intact. This is a component trial, separate from that later paper's full distributional box model.

There is direct transfer evidence. [Li and colleagues, Table 1b](https://arxiv.org/pdf/2006.04388#page=6), report 35.6 AP for RetinaNet and 36.4 with the joint score and quality loss in their ResNet-50 comparison on COCO minival using MMDetection. Use that comparison to prioritize a ranking test. It does not establish the gain from this particular continuation schedule, choice of box targets or optimizer reset.

For a positive with IoU 0.5 and logit zero the classification term and derivative vanish, while a hard positive would still push the score up. A poor initial box with no overlap can supply a zero quality target while remaining a positive for regression. Starting from a working regressor reduces this risk. On the first update classification can change its tower and the shared trunk. Detaching the target prevents a direct gradient into box outputs, although later shared features can move. Check an unweighted power-loss control at exponent two to isolate the loss of class weighting. This control coincides mathematically with the quality expression for strictly binary targets. In floating-point arithmetic a sigmoid can round to one for a logit of 20. On a positive target the squared error then vanishes while the power branch can still retain a small term. Monitor strict-overlap AP, recall before and after filtering, and the ordering of competing candidates. Reject a change that depresses useful scores below the cutoff without a compensating ranking gain. Reassess thresholds on validation after the fixed-threshold comparison. This score now targets localization quality as well as presence.

### Choose the training budget and check cost

For either proposal, first run the continuation control and change with the same successful update schedule. For a concrete trial on a similar-sized collection with 16 images per update, use a continuation peak of 0.001, one tenth the fresh peak, for an initial comparison after a reset. Let $T$ be the agreed number of affordable updates, at least 100. Place the two drops at $\lfloor2T/3\rfloor$ and $\lfloor8T/9\rfloor$, and use no warmup in the unchanged pair. Preserve the trainable groups and momentum rule. These are proposed starts to limit disturbance to existing features. They have no published performance claim.

Then allow the same number of trials and the same compute ceiling for each treatment. Try half and twice the continuation peak. If early shared-layer updates spike relative to parameter norms, try the linear warmup in `fit` over the smaller of 500 steps and the first five percent of training, rounded down. If new rows are still improving when the rate drops, compare a longer duration for **both** models within the budget and rescale both drop points. Use the same validation checkpoints and seeds, choose by the prespecified deployment metric under the cost limit and confirm on untouched acquisitions. A failure within this search bounds the recommendation to that budget. It does not identify the cause.

With $F=\sum_l H_l W_l$ padded cells and $M$ objects, prediction emits $FA(K+4)$ scalars. The last two convolution kernels contain $9\cdot256\cdot A(K+4)$ weights plus biases. One extra pair adds $F(K+4)$ values and one ninth to those output kernels at the default density. It leaves the two four-layer towers intact. Naive assignment takes order $FAM$ comparisons, which can stream one object's overlaps at a time while retaining each anchor's best match and tie key. Dense classification costs order $FAK$ even when many terms are tiny. The quality trial adds one decode and overlap per positive, without a new inference branch.

Budget decoded pixels, padding, transformed labels, feature maps for backpropagation, gradients, velocities, synchronization and tentative parameter copies. Processing an image at a time reduces activation storage while retaining a full update's gradient. A validation sweep still runs the complete detector and evaluator for every image. Filtering can retain at most 5,000 candidates per image before suppression. Ranking, coordinate transforms and overlap checks cost time beyond the network. Comparing to only the 100 kept rows bounds suppression work in this implementation. No arithmetic here predicts end-to-end latency.

## Remaining gaps and review

The supplied paper leaves exact matching exceptions, empty-image handling, some initialization and optimizer details, and the extended run's scale distribution unresolved. The portable procedure makes explicit choices. It is unsuitable for claiming exact recovery of the historical weights or timings. The analytical traces and source inspection do not establish implementation success, measured benefit on new data or an advantage from using the authoring skill.
