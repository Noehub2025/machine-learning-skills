# U-Net preserves fine detail while predicting a whole image tile

A pixel on a faint boundary can look like background in isolation. U-Net gives the classifier both a fine-scale image feature at that location and a feature computed from a much wider neighborhood. The decoder learns how to combine them. Training assigns a class to each supervised output pixel. When touching objects must remain separate, the authors also teach a background line between them. That second decision needs instance annotations or another source of reliable separation labels.

Ronneberger, Fischer and Brox reported strong results with few annotated microscopy images. Their comparisons evaluate a system that includes augmentation, training and inference choices. They do not isolate the gain from a skip connection, a border weight or an elastic deformation. This study reconstructs the supplied May 2015 paper and the October 2015 Freiburg phase-contrast model. [Paper, Figures 1–4 and Tables 1–2](https://arxiv.org/pdf/1505.04597v1) · [Freiburg release](https://lmb.informatik.uni-freiburg.de/people/ronneber/u-net/)

## What changed in the network

Cireșan and colleagues classified a pixel from the square patch centered on it. Neighboring patches repeated much of the same computation. Long, Shelhamer and Darrell shared convolutions over the image. Their fully convolutional network projected finer features to class scores and **added** those scores to upsampled coarse scores. U-Net instead keeps many feature channels on the way up, **concatenates** cropped encoder features with decoder features at four resolutions, then learns two convolutions at each merge. The classifier sees the result after all four refinements. The copied features also carry gradients back to the encoder. [Cireșan et al., method](https://proceedings.neurips.cc/paper/2012/hash/459a4ddcb586f24efd9395aa7662bc7c-Abstract.html) · [Long et al., §4.2 and Figure 3](https://arxiv.org/html/1411.4038v2#S4.SS2) · [U-Net, §§1–2](https://arxiv.org/pdf/1505.04597v1)

**Inputs and primitives.** Tensors use height, width, channels. Indices start at zero and ranges exclude the upper endpoint. Each named convolution has its own kernel and bias, shared across spatial positions. `conv` uses unit stride and no padding. `up2` is a learned transposed convolution with a 2-by-2 kernel, stride two and no padding. Each input vector supplies four output vectors, each through a different learned channel matrix. A rectified linear unit (ReLU) returns the larger of its input and zero. `drop(x,p,rng)` independently drops activations with probability p and divides survivors by 1−p. The code adopts the release's ReLU after each up-convolution and its two dropout positions for both profiles. “Figure” selects the published widths, “PhC” selects the released model. `theta` owns all filters and biases indexed below. A batch dimension can wrap the single-image call.

```text
double_conv(x, pair, width):
    x = relu(conv(x, pair.first, kernel=3, out=width))
    return relu(conv(x, pair.second, kernel=3, out=width))

forward(image, theta, profile, training, rng):
    for n in spatial_shape(image):
        require n >= 188 and (n - 60) mod 16 == 0
    widths = [64, 128, 256, 512, 1024]
    x = image
    for level in 0..4 inclusive:
        x = double_conv(x, theta.down[level], widths[level])
        if training and level in {3,4}: x = drop(x, 0.5, rng)
        if level < 4:
            skip[level] = x
            x = max_pool(x, window=2, stride=2)
    for level in [3,2,1,0]:
        channels = 128 if (profile == PhC and level == 0) else widths[level]
        x = relu(up2(x, theta.up[level], out=channels))
        (h,w) = spatial_shape(x)
        (dh,dw) = spatial_shape(skip[level]) - (h,w)
        require dh,dw are even and nonnegative
        s = skip[level][dh/2:dh/2+h, dw/2:dw/2+w, :]
        x = double_conv(concat_channels(x, s), theta.decode[level], widths[level])
    return conv(x, theta.head, kernel=1, out=number_of_classes)
```

For a 572-pixel side, the four saved maps have lengths 568, 280, 136 and 64. The bottom goes from 32 to 28. On the way up, 56, 104, 200 and 392 are the sizes **before** the two convolutions at each level. Crop 4, 16, 40 and 88 pixels from each corresponding skip edge. The final two convolutions reduce 392 to 388. In the last PhC merge the concatenation has 128 decoder plus 64 encoder channels, compared with 64 plus 64 in Figure 1. The serialized PhC checkpoint confirms a 64-by-192-by-3-by-3 kernel at that merge and contains 31,100,354 coefficients across its 23 parameterized layers. Reversing their order preserves shape but changes the predictions of the supplied checkpoint. The original graph contains 18 ordinary 3-by-3 convolutions, four up-convolutions and one output convolution. The release computes crop offsets from layer coordinates. The centered slice above gives those offsets for this graph. Modern same-padding layers change these sizes and the edge context. [Figure 1 and §2](https://arxiv.org/pdf/1505.04597v1) · [Release, phseg_v5-train.prototxt and crop_layer.cpp](https://lmb.informatik.uni-freiburg.de/people/ronneber/u-net/u-net-release-2015-10-02.tar.gz)

## Place each output at the correct image coordinate

If the bottom map enters its first convolution with length $b$, reversing the four pooling stages gives input length $I=16b+60$. The decoder produces $O=16b-124$ for $b\ge8$. Choose each axis independently. The output grid has stride one. Coordinate zero in the output corresponds to input coordinate 92 because $(I-O)/2=92$. This border width locates the grid. The exact contributing input interval depends on pooling phase. For example, tracing output index 0 backward along the deepest path gives inclusive input indices 0 through 187. Index 4 reaches 0 through 203. The corresponding target positions are 92 and 96.

**Inputs and primitives.** The image has positive height H and width W. Each tile edge I satisfies the forward contract. For compactness the pseudocode uses square tiles. `mirror` returns a zero-based reflected index without repeating the endpoint. Scores are logits. `flips` is either the identity alone or the four combinations of horizontal and vertical reflection. Each is its own inverse, applied on spatial axes. Set step to the output side for adjacent output tiles, or to a positive multiple of 16 no greater than the output side for a common pooling origin. Use the same step for both axes.

```text
mirror(i, n):
    if n == 1: return 0
    t = i mod (2*(n-1))                         # nonnegative remainder
    return min(t, 2*(n-1)-t)

segment(image, theta, profile, I, step, flips):
    require I >= 188 and (I-60) mod 16 == 0
    O = I - 184
    require 1 <= step <= O and (step == O or step mod 16 == 0)
    scores = array(H,W,number_of_classes)
    for top in range(0,H,step):
        for left in range(0,W,step):
            for i,j in [0,I) x [0,I):
                tile[i,j,:] = image[mirror(top+i-92,H), mirror(left+j-92,W), :]
            local = zeros(O,O,number_of_classes)
            for flip in flips:
                z = forward(flip(tile), theta, profile, training=false, rng=unused)
                local += flip(z) / count(flips)
            h = min(step,H-top)
            w = min(step,W-left)
            scores[top:top+h,left:left+w,:] = local[0:h,0:w,:]
    probabilities = softmax(scores, axis=classes)
    return probabilities, argmax(scores, axis=classes, tie=lowest_class)
```

On a width of 401 with $I=572$, step 388 writes columns 0–387, then local columns 0–12 to global 388–400. The second input starts at global 296. Its local input index 92 is global 388. Input tiles overlap by 184 pixels; each output pixel is written once. For comparison against one larger forward pass, use identity inference, identical boundary extension, and aligned origins, e.g. step 384. Ordinary step 388 shifts the four-pool grid by four pixels. Boundary context and complete coverage alone cannot ensure identical scores. A larger reference tile must also cover the same coordinates with the same preprocessing and evaluation mode.

Freiburg's MATLAB tiler handles the entire first axis and splits the second into strips. It chooses both valid sizes by rounding up, builds a 92-pixel mirror border, zero-fills any unused tail of its input buffer and clips the last score strip. The caller averages **logits** from the unflipped, horizontal, vertical and doubly flipped tiles after undoing each flip. It selects the maximum class and passes the binary masks to a separate greedy tracker. The portable code extends the mirror repeatedly, including on very small images, and can use two-dimensional tiles. The example script disables optional normalization and resizing and requests two strips. For exact PhC replay use its geometry, tail filling, transposes and preprocessing. [Release, segmentAndTrack2.m and mycaffe_tiled_forward5.m](https://lmb.informatik.uni-freiburg.de/people/ronneber/u-net/u-net-release-2015-10-02.tar.gz)

## Teach a separator between touching objects

Figure 3 starts with separate annotated instances and shows the binary target and its spatial weight map. A high weight amplifies the gradient for the target already assigned there. It cannot split a contact whose target still says foreground. The paper specifies the two distances and a morphological separation operation. It leaves the kernel and line width unspecified. The example below labels both sides of each direct contact as background. A contact between two one-pixel objects can erase both. Diagonal neighbors remain joined under an eight-neighbor component rule. Check the resulting object count and boundaries against annotated examples using the connectivity rule intended for prediction. [Figure 3 and equations 1–2](https://arxiv.org/pdf/1505.04597v1)

**Inputs and primitives.** Use this binary example for complete instance masks. Positive IDs distinguish individual objects, zero means background. Measure Euclidean distance between pixel centers on the original square-pixel grid. N4 contains the four axial neighbors inside the annotated image. For recording borders touching its outer edge, treat the exterior as background. This is a convention for fully annotated imagery. Choose finite positive class weights from training data, e.g. equal weights or inverse class frequencies for classes that are present. The paper uses $w_0=10$ and $\sigma\approx5$ pixels. Compute maps on the full image before taking tiles.

```text
make_targets(ids, class_weight, w0, sigma):
    require complete instance annotations, w0 >= 0, sigma > 0
    for each positive ID k:
        B[k] = {u with ids[u]==k and some axial neighbor (including exterior) != k}
    for x in image:
        k = ids[x]
        contact = k > 0 and any(ids[q] > 0 and ids[q] != k for q in N4(x))
        y[x] = integer(k > 0 and not contact)
        distances = sorted(min(euclidean(x,u) for u in B[j]) for each distinct ID j)
        extra = 0
        if count(distances) >= 2:
            d1,d2 = distances[0], distances[1]
            extra = w0 * exp(-(d1+d2)^2 / (2*sigma^2))
        weight[x] = class_weight[y[x]] + extra
    return y, weight

objects_from_binary_prediction(image, theta, profile):
    _, labels = segment(image, theta, profile, I=572, step=388, flips=[identity])
    return label_connected_components(labels == 1, neighbors=four_axial,
                                      background_id=0)
```

For this portable binary target, two foreground squares touching only at their corners get separate IDs under four-neighbor labeling. Freiburg’s tracker calls MATLAB’s default two-dimensional connected-components routine, which uses eight neighbors and would merge them. If eight-neighbor objects are required, inspect or redesign the separator with that consumer in place. [MATLAB connectivity definition](https://www.mathworks.com/help/images/ref/bwconncomp.html)

The distance loops define an exact reference calculation. For larger images, compute one Euclidean distance transform per instance border and update two running minimum maps pixelwise. Keep equal distances as separate candidates when they come from different instances. This needs two running maps and one temporary distance map, with work proportional to image area times instance count for a linear-time transform. Two equally close objects occupy two slots. Two equally close points on the *same* object occupy one. With one object, the bonus is zero even where its contour passes on both sides of a pixel. With two distinct borders one pixel away, $w_0=10$ and $\sigma=5$, the bonus is $10e^{-4/50}\approx9.23$. Equation 2 applies the term as written at all pixels. Restricting it to background is an alternate loss. For semantic labels alone, use their given classes and ordinary class weights. For partial annotations, carry a separate known-pixel mask and omit the distance bonus where neighboring instances are uncertain. Do not invent missing IDs or mark the unlabeled field as background.

## Train with aligned images, targets and weights

The paper interpolates a smooth displacement from independent Gaussian samples with a 10-pixel standard deviation on a 3-by-3 grid. The method needs one common spatial warp for image, labels and weights. The example below precomputes the target and weight map as the paper describes, then transports both with the label. It chooses nearest-neighbor sampling of the pair so a high weight stays with its target. Computing distances *after* a warp would instead express the distance scale in the warped image. Brightness changes apply only to the input. [§§3–3.1](https://arxiv.org/pdf/1505.04597v1)

**Inputs and primitives.** Supply an annotated image, its precomputed class labels Y and weights W at image resolution, a Boolean known-pixel mask M, a valid tile side I and a transform A from output tile coordinates to source-image coordinates. A can include the chosen shift and rotation. Select gray-value changes that preserve the desired labels. For this reconstruction, the three sample positions on each axis are 0, (I−1)/2 and I−1. Use separable Keys cubic convolution with kernel parameter −0.5, repeating the nearest control value outside the 3-by-3 grid. This is a portable interpolation choice; the paper gives no kernel coefficients. Ties in nearest-neighbor rounding go toward the larger index. The example uses normalized weighted loss and momentum in parameter-update units, with no weight decay. A scalar base rate applies at each update. Each coefficient has a nonnegative rate multiplier (one by default) and an enabled flag (true by default). Expanded below, these maps allow the new channel to use a different rate within the same kernel. Frozen entries retain their parameters and velocity. `theta` includes all trainable convolutions, `velocity` initially contains zeros, and `step_number` counts committed updates. `grad` differentiates only with respect to model parameters.

```text
training_tile(image,Y,W,M,A,I,gray,rng):
    for each node on the 3-by-3 grid:
        D[node] = two independent Normal(mean=0, std=10, rng=rng) draws
    for i,j in [0,I) x [0,I):
        s = A(i,j) + bicubic(D, tile_point=(i,j))
        X[i,j] = gray(bilinear_sample(image, s, boundary=mirror))
        q = floor(s + 0.5)                         # componentwise
        if q is inside image and M[q]:
            label[i,j] = Y[q]
            weight[i,j] = W[q]
        else:
            label[i,j], weight[i,j] = 0,0
    keep = [92:I-92,92:I-92]
    return X, label[keep], weight[keep]

train_step(state, sampled_tile, rate, mu, profile, rng):
    X,Y,W = sampled_tile
    require all W finite and nonnegative
    D = sum(W)
    if not finite(D): return state, failed
    if D == 0: return state, skipped
    z = forward(X, state.theta, profile, training=true, rng=rng)
    require spatial_shape(z) == shape(Y) == shape(W)
    if any nonfinite(z): return state, failed
    L = 0
    for each output pixel x with W[x] > 0:
        require 0 <= Y[x] < number_of_classes
        a = z[x,:] - max(z[x,:])
        L += (W[x]/D) * (log(sum(exp(a))) - a[Y[x]])
    g = grad(L, state.theta)
    next_v, next_theta = copies(state.velocity, state.theta)
    for each enabled parameter coefficient a:
        next_v[a] = mu*state.velocity[a] + rate*state.multiplier[a]*g[a]
        next_theta[a] = state.theta[a] - next_v[a]
    if any nonfinite(L,g,next_v,next_theta): return state, failed
    next_state = copy_record(state, theta=next_theta, velocity=next_v,
                             step_number=state.step_number+1)
    return next_state, L
```

A training caller selects an annotated image and transform, calls `training_tile`, passes the resulting triple to `train_step`, and installs the returned state. An empty tile changes neither parameters nor momentum. With weights 1 and 3, identical binary logits and distinct labels, each target logit receives a gradient of −1/8 or −3/8. An unlabeled pixel receives zero. The gradient at a supervised logit is $w_x(p_k-\mathbf{1}_{k=y_x})/\sum w$. Equation 1 prints the positive weighted log likelihood. Minimize its negative. Its raw sum gives a gradient larger by $\sum w$ than the example. If pooling unequal tiles into one update, sum their loss numerators and weights before division to retain this pixel objective. Equal averaging of per-tile means gives each tile equal voting power.

For example, a unit bias gradient with zero velocity, base rate 0.1 and bias multiplier 2 changes the bias by −0.2. A multiplier of zero still carries existing momentum, so use the enabled flag to freeze a coefficient.

The paper uses one large tile per stochastic gradient descent update, momentum 0.99, and Gaussian weights with standard deviation $\sqrt{2/N}$ for an ordinary convolution with $N$ incoming coefficients. For a 3-by-3 filter on 64 channels, $N=576$. A from-scratch portable build can use independent zero-mean draws and zero biases. For nonoverlapping up2, each output location receives one vector of incoming channels. Check activation scales at each merge. The PhC file names a filler called Xavier. This fork implements it as the same zero-mean Gaussian, using $N$ equal to the stored tensor size divided by its first dimension. That gives $9C_{\mathrm{in}}$ for ordinary 3-by-3 convolution and $4C_{\mathrm{out}}$ for its transposed 2-by-2 kernel. Loading its fitted weights bypasses initialization. The PhC graph doubles the bias learning-rate multiplier, uses two output classes, and ignores label 2. Its training loss takes **scores and labels only**. The Caffe fork also contains a separate weighted-loss branch with a third input and an optional normalization by total weight. The shown CPU path indexes its third input by spatial index alone, which reuses the first weight map across a batch. Index weights by image as well as position when extending the single-tile recipe. The supplied PhC job selects the two-input path. The historical peak rate, schedule, precise class-weight construction and deformation preprocessing for each challenge cannot be recovered from these files. For exact resumption a portable trainer also saves its learning-rate position, sampler and random generator state. Rejected updates can consume a sample and random draws; replay requires restoring those states. [§3 and §3.1](https://arxiv.org/pdf/1505.04597v1) · [Freiburg model and softmax_loss_layer.cpp](https://lmb.informatik.uni-freiburg.de/people/ronneber/u-net/u-net-release-2015-10-02.tar.gz)

## Read the historical comparisons

| Test conditions | Reported measurement | Interpretation |
| --- | --- | --- |
| Electron microscopy, 30 fully annotated 512-by-512 training sections, hidden test labels. The organizers evaluated membrane probabilities at ten thresholds. U-Net averaged seven rotated inputs, with no further preprocessing or postprocessing reported for that submission. | March 6, 2015 table, lower is better. U-Net warping/Rand/pixel errors were 0.000353, 0.0382 and 0.0611. The earlier sliding-window entry had 0.000420, 0.0504 and 0.0613. | U-Net led on warping error. Other entries had lower Rand or pixel error. The paper does not specify the seven angles or the exact averaging domain. |
| Two 2015 transmitted-light segmentation datasets with partially annotated training images, 35 for phase contrast (PhC-U373), 20 for differential interference contrast (DIC-HeLa). | Average intersection over union (IoU) was 0.9203 and 0.7756, respectively. The second-best 2015 entries scored 0.83 and 0.46. | These are segmentation scores. A new imaging domain still needs suitable labels and independent evaluation. Tracking also requires association across time. |
| Hardware reported by the authors. | About ten hours of training on a 6 GB NVIDIA Titan graphics processor. The abstract reports under one second for a 512-by-512 image. | The timing does not specify all transforms, throughput or complete deployment overhead. |

The segmentation benchmark scores each reference object separately. A predicted object matches when it covers more than half of that reference object. Its score is their intersection divided by their union, or zero for a missed object. The video score averages over annotated objects. A single prediction that merges two equal-sized reference objects exactly covers all foreground pixels but scores only 0.5 for each object. [Maška et al., segmentation accuracy](https://pmc.ncbi.nlm.nih.gov/articles/PMC4029039/) · [Organizer definition](https://public.celltrackingchallenge.net/documents/SEG.pdf)

Figure 4 overlays predicted masks on manual outlines. It illustrates what the two IoU scores evaluate. Neither the images nor the tables give uncertainty across training seeds or a matched removal of a single component. For a new application, split by original specimen, scene or sequence before generating tiles. Compare identical labels, transforms, output grids and test-time budget. Remove the separator weight with the *same* separator labels to test weighting. Compare elastic warps with the same number of training updates and draws. Compare skip routes with a decoder of similar capacity. Measure IoU along with object merges and splits if separation drives the decision. [Paper, §4, Figure 4 and Tables 1–2](https://arxiv.org/pdf/1505.04597v1)

## Adapt a fitted model when an aligned image channel is available

Consider adding a registered depth channel to a fitted appearance model for surface-defect segmentation. This is an engineering proposal. It requires depth at both training and prediction, the original channel semantics and scaling, unchanged output classes, and alignment at boundary resolution. Adding a zero-initialized input slice preserves the old first convolution and all downstream outputs at conversion. The new slice can learn on the first update because it sees measured depth. Long et al. investigated related early fusion on RGB-depth data and observed little benefit in that setting. A second stream cost more but could retain modality-specific features. [Long et al., §5 and Table 4](https://arxiv.org/html/1411.4038v2#S5)

**Inputs and primitives.** Use a finite, fitted model with the same class head and the displayed momentum update, including its enabled flags and multipliers. This continuation excludes weight decay and any other optimizer-specific state update. For a checkpoint with model weights alone, initialize the old and expanded velocities to zero and treat both runs as fresh optimization. Use an independent copy of the entire old graph and its optimizer state. The first kernel stores output channel, input channel, row and column. Serialize parameter names, flags, multipliers, velocities and step number with the expanded model. Depth is finite, normalized using fixed training-set statistics, and registered to the old input. The new kernel is the parameter actually referenced by the first encoder convolution. The displayed conversion preserves the existing coefficients and their optimizer settings. Set the new slice explicitly to multiplier one and enabled.

```text
add_channel(old):
    new = independent_copy(old)
    K = old.theta.down[0].first.kernel
    V = old.velocity.down[0].first.kernel
    new.theta.down[0].first.kernel = concat_input(K, zeros_like(K[:,0:1,:,:]))
    new.velocity.down[0].first.kernel = concat_input(V, zeros_like(V[:,0:1,:,:]))
    for map in [new.multiplier, new.enabled]:
        S = map.down[0].first.kernel
        # The added slice starts enabled with unit learning-rate multiplier.
        map.down[0].first.kernel = concat_input(S, ones_like(S[:,0:1,:,:]))
    return new

adapt_and_use(old, X, depth, Y, W, evaluation_pair, profile, rate, mu, rng):
    require all channels finite and spatially registered in both image pairs
    new = add_channel(old)
    Xplus = concat_channels(X, depth)
    z0 = forward(X,old.theta,profile,false,unused)
    z1 = forward(Xplus,new.theta,profile,false,unused)
    require z0 agrees with z1 at every pixel to numerical precision
    new, status = train_step(new, (Xplus,Y,W), rate, mu, profile, rng)
    if status is failed or skipped: return new, status
    image, registered_depth = evaluation_pair
    P,mask = segment(concat_channels(image,registered_depth),new.theta,profile,
                     I=572,step=388,flips=[identity])
    return new, P, mask
```

Here X is an augmented input tile with Y and W on its valid output grid. To prepare it, apply the same spatial map to both modalities, with a physically meaningful intensity transform per modality. With a scalar feature value 2 at a kernel tap and nonzero upstream gradient 3, that tap's added gradient is 6 even when its initial weight is zero. An upstream learnable depth encoder would initially receive zero gradient through this slice. Original features and gradients still use the retained paths. Once training changes those weights, removing or zeroing the depth channel generally cannot restore the old model. A constant new channel provides no useful spatial cue. Independently drawn filters earlier in the fitted network already distinguish output channels.

Test three questions separately. Compare old and converted logits before updates, compare fitted accuracy and cost under the unchanged recipe, then give each alternative the same retuning budget. Start with the fitted rate and its remaining schedule if continuing the same objective. For a fresh fitting phase without a usable rate, bracket the peak on a few fixed training tiles with a short geometric rate search, selecting a rate below sustained loss growth. Compare rates with the same number of accepted updates and foreground exposure. If the new slice barely moves and its gradients are finite, raise the added slice of the first-kernel multiplier map, leaving all retained entries at their previous rates. If retained features drift before the new channel contributes, lower their rate or ramp it up over an initial fixed fraction of the trial; if freezing them, disable those entries so their velocities stay fixed. With a different optimizer that applies weight decay, its decay must also honor the freeze. Decay once held-out improvement stalls and extend only if validation continues to improve at the comparison budget. Reject the added channel if a shuffled-depth control does as well or registration errors outweigh any boundary gain.

For large satellite or inspection images with per-pixel land-cover or defect labels, reuse the geometry and retrain on the new class definitions. Fine edges can be preserved by skips, but an object larger than the effective context can still require an additional scale. If only an image-level pass/fail label is available, the pixel loss has no observed target. If a volume needs through-plane context, the published 3D U-Net replaces the spatial operations with volumetric operations and masks unlabeled voxels during training. That model also changes its widths and normalization. Slice-wise reuse cannot supply missing adjacent slices. [Çiçek et al., §§2–3](https://arxiv.org/html/1606.06650)

A valid convolution costs approximately output area times kernel area times incoming and outgoing channels in multiply-accumulates. The finest decoder merge retains high-resolution features and often dominates activation memory. Training additionally holds saved activations, gradients, parameters and momentum; inference can discard training intermediates but must keep skips until their merges. Four flipped passes multiply network forward work by four. The 572-to-388 example reads about 2.17 input pixels per predicted pixel by area before counting the internal layers. Training tiles, supervised pixels and independent source scenes are different units of exposure. Count full updates and validation forwards when choosing a tile size or comparing methods. An added depth slice costs nine extra coefficients per first-layer output channel plus one extra input plane per tile. Confirm peak memory, latency and conversion error at the deployment tile size.

## Source and review records

No network was run and no model performance was reproduced.
