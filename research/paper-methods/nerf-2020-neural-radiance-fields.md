# NeRF learns a scene by rendering its training views

**A neural radiance field (NeRF) fits one static scene from calibrated photographs.** At a point in space it predicts how strongly light is attenuated and what color a camera ray would see there. Several points can contribute to one pixel. Photographs from overlapping viewpoints constrain the same field, even though the training set supplies neither density nor depth. The result can render a new camera pose within the observed scene. Recovering a unique surface, material or lighting model is a different problem. [Mildenhall et al., §§3–5](https://arxiv.org/pdf/2003.08934v2)

On eight realistic synthetic objects, the full system reached 31.01 dB peak signal-to-noise ratio (PSNR) on held-out views. With the direction input removed it reached 27.66 dB. On eight real forward-facing scenes it scored better than Local Light Field Fusion (LLFF) on PSNR and structural similarity (SSIM), while LLFF scored better on learned perceptual image patch similarity (LPIPS, lower is better). For a new scene, the immediate decisions are whether the cameras, overlap and scene stability support a shared field, and whether per-scene fitting and hundreds of evaluations per ray fit the budget. [Paper, Tables 1–2 and Appendix B](https://arxiv.org/pdf/2003.08934v2)

## What changed

Scene Representation Networks had already learned a continuous scene function from posed images. Their ray marcher repeatedly queries a position-dependent feature, uses a recurrent network to predict the next step, and decodes one color from the final estimated surface point. NeRF replaces that last-point decision with a set of color and density predictions, ordered along the ray. A partly transparent foreground can pass weight to a background sample. A direction-dependent color head can explain a moving highlight while sharing density across views. The optical model comes from classical emission–absorption volume rendering. The paper credits earlier volume sampling work, the DeepSDF skip connection, and precedents for sinusoidal inputs. Its contribution combines the continuous directional field, differentiable rendering, a fixed multiscale encoding and a learned two-stage sampling procedure for per-scene reconstruction. [Sitzmann et al., Algorithm 1 and §3.2.2](https://arxiv.org/pdf/1906.01618) · [NeRF, §§2–5 and Fig. 7](https://arxiv.org/pdf/2003.08934v2)

In Figure 2 the same network serves samples along both illustrated rays. Each ray yields its own color residual against its own pixel. Figure 3 holds two positions on a ship and water fixed while changing the view. Its hemispheres visualize the model's predicted colors. Figure 4 shows a tread highlight missing without the direction input and a blurred tread without positional encoding. Figure 7 places the position skip at the fifth activation and the direction join after the density branch. The diagram labels the two inputs 60 and 24, while the released encoder also appends the raw triples, yielding 63 and 27. Sections below follow the author code for checkpoint-sensitive details. [Figures 2–4 and 7](https://arxiv.org/pdf/2003.08934v2) · [Released encoder and network](https://github.com/bmild/nerf/blob/14c55567a6d0fbd75d3fd12b0411f98160ba3237/run_nerf_helpers.py#L29-L116)

## Reconstruct the renderer

These blocks describe the two-network, view-dependent configuration. Operations on a single ray or sample can be batched. Use floating point with enough range for the terminal distance, at least float32 for the illustrated renderer. Each affine layer uses its own weight and bias. The pseudocode writes a kernel as [output, input]. Transpose Keras kernels when importing them in this convention. A position is in the same scene frame used for all training and prediction views. A direction points from the camera into the scene. All arrays use zero-based indices, slices exclude their upper bound and a range written with two dots includes both ends.

### Keep the viewing direction when changing ray coordinates

The release uses a centered pinhole camera, one focal length in pixels, integer pixel coordinates and a camera facing negative $z$. Its camera-to-world rotation $R$ maps camera vectors into the scene, and its translation $o$ is the camera center. Calibrate or undistort images to this model first. Update intrinsics when resizing. A bounded 360-degree capture uses world-space rays and scene-specific bounds. Appendix A scales synthetic content into a cube of side two centered at the origin. Apply the same similarity transform to camera centers and the scale factor to ray intervals. The released Blender cameras use ray parameters 2 and 6. These values depend on the supplied scene scale. [Blender bounds](https://github.com/bmild/nerf/blob/14c55567a6d0fbd75d3fd12b0411f98160ba3237/run_nerf.py#L615-L630)

Real forward-facing scenes use one common, recentered frame and normalized device coordinates (NDC). Their near projection plane is at $z=-1$ in scaled scene units. NDC ray time runs from 0 there toward 1 at world infinity. The field measures density per unit of length in its chosen coordinate system. [Appendices A and C](https://arxiv.org/pdf/2003.08934v2) · [Ray helpers](https://github.com/bmild/nerf/blob/14c55567a6d0fbd75d3fd12b0411f98160ba3237/run_nerf_helpers.py#L123-L178) · [Direction saved before projection](https://github.com/bmild/nerf/blob/14c55567a6d0fbd75d3fd12b0411f98160ba3237/run_nerf.py#L293-L324)

```text
camera_ray(cam, row, col):
    H, W, f, R, o = cam.height, cam.width, cam.focal, cam.rotation, cam.center
    require H > 0, W > 0, f > 0 and in-bounds pixel
    d = R @ [(col - W/2)/f, -(row - H/2)/f, -1]
    v = d / norm(d)                       # appearance direction, always in world frame
    if cam.space == "world":
        require cam.near < cam.far
        return (o, d, v, cam.near, cam.far)
    require cam.space == "forward_ndc" and d.z safely negative
    n = 1
    p = o - ((n + o.z) / d.z) * d        # p.z = -n
    scale = [-2*f/W, -2*f/H]
    xy0 = scale * (p.xy / p.z)           # elementwise product
    origin = [xy0.x, xy0.y, 1 + 2*n/p.z]
    xy1 = scale * (d.xy/d.z - p.xy/p.z)
    direction = [xy1.x, xy1.y, -2*n/p.z]
    return (origin, direction, v, 0, 1)
```

For an identity camera at the origin, $H=W=2$, $f=1$ and pixel $(1,1)$, NDC returns origin $(0,0,-1)$ and direction $(0,0,2)$. Color still receives $(0,0,-1)$. With $t=0.5$ the queried point is $(0,0,0)$ in NDC, corresponding to $z=-2$ in this world example. Normalizing the NDC direction before generating points would also change the sampled range. Apply the transform only in a frame where its depth axis and near plane describe the capture. Rays parallel to the projection plane make the division undefined.

### Query the same field at every point

The encoder supplies sinusoids at geometrically increasing frequencies. The network learns what to do with those values. Equation 4 uses $2^j\pi$ and lists only the sinusoidal coordinates. The pinned release uses $2^j$ with raw coordinates first. Its fourth raw output is a density logit. The color sigmoid and density rectifier live inside the renderer in the code. Independent copies of all learned parameters serve coarse and fine queries. [Paper, Eq. 4 and Fig. 7](https://arxiv.org/pdf/2003.08934v2) · [Released field](https://github.com/bmild/nerf/blob/14c55567a6d0fbd75d3fd12b0411f98160ba3237/run_nerf_helpers.py#L29-L116)

```text
encode(a, L):                             # a is a triple
    parts = [a]
    for j in 0..L-1:
        append sin(2^j * a), then cos(2^j * a), to parts  # three entries each
    return concatenate(parts)

field(net, x, v):
    pos = encode(x, 10)
    h = pos
    for j in 0..7:
        h = relu(net.trunk[j](h))         # independent learned affine maps, 256 outputs
        if j == 4:
            h = concatenate([pos, h])     # next layer sees 63 + 256
    raw_density = net.density(h)[0]      # linear head, one output
    feature = net.feature(h)              # linear head, 256 outputs
    angle = encode(v, net.angle_bands)    # 4 in each original network
    k = relu(net.view(concatenate([feature, angle])))  # 128 units
    return (net.rgb(k), raw_density)      # three color logits, one density logit
```

Figure 7 of the supplied version and the code agree on one 128-unit view layer. Changing $v$ at fixed $x$ leaves both the feature and the density logit unchanged. It can change the three color logits. Random independent affine kernels break symmetry at initialization. A fresh implementation can use Glorot-uniform kernels and zero biases. The release delegates initialization to its Keras dense layers. A checkpoint also requires the original ordering at both concatenations, coordinate scale and frequency convention. [Network construction](https://github.com/bmild/nerf/blob/14c55567a6d0fbd75d3fd12b0411f98160ba3237/run_nerf_helpers.py#L78-L118)

### Turn an ordered list of predictions into one color

For interval length $\delta_i$ and nonnegative density $\sigma_i$, the opacity is $\alpha_i=1-\exp(-\sigma_i\delta_i)$. Light reaches sample $i$ with transmittance $T_i=\prod_{j<i}(1-\alpha_j)$. Thus $w_i=T_i\alpha_i$ can be small even where density is high, if nearer material blocks the ray. A unit step in ray time measures $\lVert d\rVert$ in the field's coordinates. Within world space this converts the release's nonunit pinhole ray to world distance. Within NDC it gives NDC length. The finite-interval equation and the release's very long final segment imply different background behavior if the field remains occupied at the far bound. [Paper, Eqs. 1–3](https://arxiv.org/pdf/2003.08934v2) · [Released compositing](https://github.com/bmild/nerf/blob/14c55567a6d0fbd75d3fd12b0411f98160ba3237/run_nerf.py#L93-L160)

```text
composite(net, ray, times, noise_sd, background):
    o, d, v, lo, hi = ray
    T, color, mass = 1, [0,0,0], 0
    for i in 0..length(times)-1:          # nondecreasing times, including any ties
        rgb_logit, s = field(net, o + times[i]*d, v)
        delta_t = times[i+1] - times[i] if i+1 < length(times) else 1e10
        sigma = max(0, s + (noise_sd * standard_normal() if noise_sd > 0 else 0))
        alpha = -expm1(-sigma * delta_t * norm(d))
        weight[i] = T * alpha             # T excludes the current sample
        color += weight[i] * sigmoid(rgb_logit)
        mass += weight[i]
        T *= 1 - alpha                    # exact optical recurrence
    return (color + (1 - mass)*background, weight, mass)
```

The block uses an accurate small-opacity primitive and the exact optical recurrence. The release computes one minus the exponential directly and adds $10^{-10}$ inside each survival factor of its exclusive product. Set the background to $(1,1,1)$ for white or zero for black. Composite the training targets against the same background, including transparent synthetic pixels. Gaussian noise is added to the density logit on training data where configured, with standard deviation 1 for the published real scenes. It is disabled for evaluation. If all logits after noise are nonpositive, weights and opacity vanish and the output is the background. A conditional mean-depth diagnostic $\sum_i w_i t_i/\sum_i w_i$ is undefined there. Mark that pixel missing before division. Even where defined it is in ray-parameter coordinates and mixes visible depths.

In an analytical two-contributor example, an interval with optical thickness $\log 2$ followed by an opaque blue sample gives weights $(0.5,0.5)$. Limiting red and blue sample colors give $(0.5,0,0.5)$. Putting the opaque blue first gives blue. A positive weight sends a color derivative through that sample's sigmoid. Changing foreground density changes both its own opacity and the amount of blue that survives. If the colors on both sides are identical and the ray is opaque overall, color supervision supplies no gradient to move that boundary.

### Allocate extra samples and evaluate the fine field

The published recipe uses $N_c=64$ coarse points and $N_f=128$ additional points. The code jitters around an endpoint-inclusive grid using neighboring midpoints, while Eq. 2 describes equal-width strata. At test time the code keeps the coarse grid fixed. For the second draw it puts mass on the intervals *between coarse midpoints*, using only the interior coarse weights. That excludes the terminal segment's potentially huge weight, as well as the first weight. Additional samples are detached and the fine network evaluates the sorted **multiset** of old and new positions. A repeated position gives a zero-width interval. Its later occurrence can still contribute. [Paper, §5.2](https://arxiv.org/pdf/2003.08934v2) · [Released two passes](https://github.com/bmild/nerf/blob/14c55567a6d0fbd75d3fd12b0411f98160ba3237/run_nerf.py#L179-L229) · [Inverse sampler](https://github.com/bmild/nerf/blob/14c55567a6d0fbd75d3fd12b0411f98160ba3237/run_nerf_helpers.py#L181-L211)

```text
extra_times(z, w, count, train):          # one ray, n>=3, count>=1
    edges = (z[1:] + z[:-1]) / 2          # n-1 edges define n-2 intervals
    p = w[1:-1] + 1e-5
    cdf = [0] concatenated with cumulative_sum(p / sum(p))
    cdf[-1] = 1                          # fix roundoff at the endpoint
    for k in 0..count-1:
        u = uniform(0,1) if train else (k/(count-1) if count>1 else 0)
        last = length(edges)-1
        hi = min(upper_bound(cdf, u), last)    # first index with cdf > u, or length
        if u == 1:
            samples[k] = edges[-1]
        else:
            lo = max(0, hi-1)
            gap = cdf[hi] - cdf[lo]
            frac = (u - cdf[lo]) / (gap if gap >= 1e-5 else 1)
            samples[k] = edges[lo] + frac*(edges[hi]-edges[lo])
    return stop_gradient(samples)

render_one(coarse, fine, ray, Nc, Nf, train, real_noise_sd, background):
    require Nc>=3 and Nf>=1
    o, d, v, lo, hi = ray
    z = linspace(lo, hi, Nc)              # inclusive endpoints, linear ray time here
    if train:
        edges = concatenate([[lo], (z[1:] + z[:-1])/2, [hi]])
        z = [edges[j] + uniform(0,1)*(edges[j+1]-edges[j]) for j in 0..Nc-1]
    noise = real_noise_sd if train else 0
    C0, w0, _ = composite(coarse, ray, z, noise, background)
    added = extra_times(z, w0, Nf, train)
    sorted_times = sort(concatenate([z, added]))
    C1, _, opacity = composite(fine, ray, sorted_times, noise, background)
    return C0, C1, opacity
```

An empty coarse ray still has a proposal. With coarse times $(0,1,2,3)$, both interior masses zero and three deterministic draws, the midpoints are $(0.5,1.5,2.5)$ and the returned times are those same three values. The fine field now evaluates seven points and can contribute foreground even if the coarse field emitted only background. Adding the constant supplies equal probability **per interval** in the empty case. With unequal intervals this differs from uniform density per unit depth. The coarse rendering receives its own photometric loss. The fine loss cannot flow into coarse parameters through the sampled positions. There is no inverse-probability division in the fine rendering. It uses the new spacings to integrate the field.

### Fit a scene and place predictions back into the image

The training inputs are camera records and paired red, green and blue (RGB) images in $[0,1]$. Sample training views only. The iterator below emits records carrying the camera, row, column and target together. For Blender's published release configuration, draw distinct pixels from one randomly chosen training image per step. For LLFF, shuffle training rays across all images and traverse batches, reshuffling on exhaustion. In the released LLFF loader every eighth image is held out and the validation index is set equal to the test index. For a new study that selects rates or stopping times, reserve separate validation poses from the remaining training images and use the deterministic prediction path. Record the reduced training-view count in all comparison arms. Alternatively fix the recipe in advance and evaluate on the every-eighth set once. [Released LLFF split](https://github.com/bmild/nerf/blob/14c55567a6d0fbd75d3fd12b0411f98160ba3237/run_nerf.py#L595-L605) · [Loss and settings, §5.3](https://arxiv.org/pdf/2003.08934v2) · [Release training path](https://github.com/bmild/nerf/blob/14c55567a6d0fbd75d3fd12b0411f98160ba3237/run_nerf.py#L757-L827)

```text
train_step(state, batch, cfg):              # batch holds actual B>0 paired rays
    sq = 0
    for camera, row, col, target in batch:
        ray = camera_ray(camera, row, col)
        C0, C1, _ = render_one(state.coarse, state.fine, ray, cfg.Nc, cfg.Nf,
                               true, cfg.noise_sd, cfg.background)
        sq += sum_channels((C0-target)^2 + (C1-target)^2)
    loss = sq / (3 * length(batch))
    grad = differentiate(loss, [state.coarse, state.fine])
    rate = cfg.peak * 0.1^(state.step/cfg.decay_steps)
    candidate = adam_update_on_copy(state, grad, rate)  # advance both sets in one optimizer step
    if loss, grad, candidate.weights and candidate.optimizer_state are all finite:
        return candidate, loss
    return state, FAILED                  # on failure the caller stops with the incoming state

predict_image(state, camera, cfg):
    image = empty(camera.height, camera.width, 3)
    for row, col in all pixels:            # may tile independent rays
        ray = camera_ray(camera, row, col)
        _, C1, _ = render_one(state.coarse, state.fine, ray, cfg.Nc, cfg.Nf,
                              false, 0, cfg.background)
        image[row, col] = C1
    return image
```

For a red target $(1,0,0)$, coarse black and fine $(0.5,0,0.5)$, the one-ray loss is $(1+0.25+0.25)/3=0.5$. Swapping two pixel targets can change the loss. If their target colors are identical, the swap leaves it unchanged. Moving complete ray records between memory chunks preserves it if partial sums use the global channel count and the optimizer steps once, with the same random draws for corresponding rays. Summing independent chunk means gives unequal weighting for a short last chunk. With no batch normalization or cross-ray attention the field itself couples rays only through shared parameters.

The paper gives adaptive moment estimation (Adam) with $(\beta_1,\beta_2,\epsilon)=(0.9,0.999,10^{-7})$, a peak of $5\times10^{-4}$, exponential decay toward $5\times10^{-5}$, and about 100,000–300,000 updates, typically one to two days on a V100 graphics processor. The Blender reproduction file sets 1,024 rays per update from one image and a tenfold decay over 500,000 steps. Its comment identifies 500,000 updates as the target for comparison. The LLFF file sets 4,096 rays across images and a tenfold decay over 250,000 steps. Its comment identifies 200,000 updates as the target. The pinned runner loops to a limit of one million iterations. Implement an explicit stop at the intended number of completed updates or select the corresponding saved state. [Released loop limit](https://github.com/bmild/nerf/blob/14c55567a6d0fbd75d3fd12b0411f98160ba3237/run_nerf.py#L746-L758) Both specify 64+128 samples. The top-level demonstration files use smaller settings. These differences affect compute and learning-rate comparisons. [Paper §5.3](https://arxiv.org/pdf/2003.08934v2) · [Blender paper settings](https://github.com/bmild/nerf/blob/14c55567a6d0fbd75d3fd12b0411f98160ba3237/paper_configs/blender_config.txt) · [LLFF paper settings](https://github.com/bmild/nerf/blob/14c55567a6d0fbd75d3fd12b0411f98160ba3237/paper_configs/llff_config.txt)

For a new scene initialize independent coarse and fine fields, zero Adam moments and step zero. Consume successive training batches with `train_step`, retaining each accepted state until the chosen update budget or validation stopping point. The update guard is a proposed implementation choice. For reproducible continuation save both networks, Adam moments and iteration, sampler permutation and cursor, random-generator state, camera normalization and image conventions at the same completed update. The release reloads two weight files and reconstructs the loop index, then constructs a fresh optimizer. Its reload path does not restore the previous optimizer trajectory. [Release reload and optimizer creation](https://github.com/bmild/nerf/blob/14c55567a6d0fbd75d3fd12b0411f98160ba3237/run_nerf.py#L436-L459) · [Optimizer and step](https://github.com/bmild/nerf/blob/14c55567a6d0fbd75d3fd12b0411f98160ba3237/run_nerf.py#L704-L713)

## Read the evidence at the scale of the decision

Table 1 evaluates four diffuse synthetic objects (479 input views), eight realistic synthetic objects (100 training and 200 test views per object), and eight real scenes (20–62 captured views, every eighth held out). Average NeRF PSNR was 40.15, 31.01 and 26.50 dB respectively. On the real split, NeRF versus LLFF was 26.50 versus 24.13 dB, 0.811 versus 0.798 SSIM, and 0.250 versus 0.212 LPIPS. LLFF uses a network pretrained across scenes and incurs a different cost before seeing these images. Appendix B reports lower evaluation resolution for the Scene Representation Network baseline. Figures 5–6 show ship rigging, tread detail, fern leaves and an orchid edge in selected test crops. Still crops alone cannot settle temporal consistency or metric depth accuracy. [Paper, §§6.1–6.4, Figs. 5–6, Tables 1–2 and Appendix B](https://arxiv.org/pdf/2003.08934v2)

| Decision on the eight realistic synthetic scenes | Result under the reported training recipe | What remains open |
| --- | --- | --- |
| Remove sinusoidal encodings or remove view dependence | Without encoding, 28.77 dB. Without direction, 27.66 dB. Full model, 31.01 dB. | Encoding changes the input basis and layer dimensions. Removing direction changes the available information. The crops support different mechanisms, but an ablation does not isolate every change in capacity or optimization. |
| Replace hierarchical sampling with one uniform network | 30.06 dB at 256 queries versus 31.01 at 64 coarse plus 192 fine queries. | Point-query counts match. The number of networks, loss terms, sampled positions and parameter count change. To isolate depth allocation, retain both networks and losses, replace only the 128 additions with uniform draws, then match update and rendering time. |
| Change training views or bandwidth | 25, 50 and 100 views gave 27.78, 29.79 and 31.01 dB. Using 5, 10 and 15 position bands gave 30.59, 31.01 and 30.81 dB, with direction bandwidth scaled proportionally. | Camera coverage can matter more than view count alone. This sweep cannot select the best direction bandwidth independently, or identify an optimal frequency for a scene at another scale. |

The measurements above are from Table 2. It reports scene averages and the appendix gives scene-specific scores. These are different objects, without repeated-seed uncertainty for each treatment. [Original ablation and per-scene breakdown, Tables 2 and 6](https://arxiv.org/pdf/2003.08934v2)

The published renderer uses 256 point evaluations per pixel. At $800\times800$ this gives 163.84 million field evaluations per frame. A 4,096-ray update entails 1,048,576 evaluations plus gradients through both networks, and carries activation and optimizer memory. Validation still pays both forward passes, with training noise and gradients disabled. Appendix A reports about 30 seconds per frame on a V100. The quoted 5 MB for scene weights excludes images, camera data, temporary activations and training state. Tiling limits inference memory. To reduce peak training memory, accumulate gradients over ray chunks before one optimizer update and release each chunk's graph. [Paper, §6.3 and Appendix A](https://arxiv.org/pdf/2003.08934v2)

## Adapt a fitted field only where the residual supports the change

**Proposed localized change.** Suppose a fitted bounded scene has accurate diffuse structure, stable opacity and narrow highlights that drift or broaden on held-out nearby views. First check camera registration, exposure, pixel alignment and sampling resolution. If residuals vary primarily with direction at the same surface, extend the **fine color head** by one additional band of the unit direction, keeping density and sampling fixed. This tests a specific missing angular basis at little cost. A shiny scene with very sparse angular coverage can just as easily overfit it. Compare to continued training of the original head and to a change of pixel footprint if the error tracks distance or resolution. [Original view and frequency ablations](https://arxiv.org/pdf/2003.08934v2) · [Ref-NeRF, reflection direction and roughness](https://dorverbin.github.io/refnerf/) · [Mip-NeRF, §4](https://arxiv.org/pdf/2103.13415)

```text
extend_fine_view(state):                    # field() above, columns are inputs
    model = copy(state.coarse, state.fine)
    W, b = model.fine.view.kernel, model.fine.view.bias  # [out,in] here, W is [128,283]
    model.fine.view.kernel = concatenate_columns(W, zeros([128,6]))
    model.fine.view.bias = b
    model.fine.angle_bands = 5              # in field(), use encode(v,5) only for fine
    model.coarse.angle_bands = 4           # all other field() calls use encode(v,4)
    return model

fit_added_columns(model, batch, cfg, opt): # opt: fresh Adam state for the six columns
    require length(batch) > 0
    W = model.fine.view.kernel             # exact parameter read by the fine forward affine
    Q = copy(W[:, -6:])                    # values for masked Adam, not a gradient target
    sq = 0
    for camera, row, col, target in batch:
        r = camera_ray(camera, row, col)
        _, color, _ = render_one(model.coarse, model.fine, r, cfg.Nc, cfg.Nf,
                                 true, cfg.noise_sd, cfg.background)
        sq += sum_channels((color-target)^2)
    loss = sq / (3 * length(batch))         # require nonempty batch
    gradient = differentiate(loss, W)[:, -6:]  # only these entries enter the update
    next_Q, next_opt = adam_candidate(Q, gradient, opt, cfg.rate(opt.step))
    if loss, gradient, next_Q and next_opt are finite:
        W[:, -6:] = next_Q                 # the original model object used by predict_image
        opt = next_opt
    else:
        return model, opt, FAILED
    return model, opt, loss                 # predict_image reads the extended fine field
```

At conversion the eight trunk layers, density heads, coarse proposal, old color weights and both outputs are preserved for the same rays and draws because the new inputs multiply zero columns. Each added column has a fixed distinct sine or cosine input. Its first derivative can be nonzero given nonzero rendering weight, a residual, an active view unit and a nonsaturated color head. The old columns and biases cannot move in this experiment. The implementation obtains the gradient from the full kernel used by the forward pass and selects its six added columns. Adam keeps moments only for that selected block. After fitting, coarse weights, density and fine sample positions remain identical at matched randomness. Fine RGB can change in diffuse regions too, since the head is shared. The extension adds 768 fine weights and six inputs per fine query, no extra volume samples. Dropping the new columns after fitting discards their learned effect. Retain the baseline checkpoint for rollback.

As a proposed starting comparison, freeze both backbones, reset Adam for each new head-fitting run and use the same ray streams, scene splits and update budget. Compare (a) continued training of the original fine color head, (b) six new columns alone and (c) the extended and original color weights trained jointly, with the same choice of legacy trainable weights in (a) and (c). Check immediate deterministic render agreement before training. Run the inherited schedule once in comparable arms, then grant each arm the same small search over rate and duration. For fine-tuning, try the previous end rate and one order of magnitude below and above it, decaying each over the chosen update budget. Select the step and rate using separate validation poses and record elapsed time. On LLFF use the revised split above for every arm. Keep the original every-eighth test views untouched until final scoring. Start without warmup if early update norms and held-out residuals are stable. If the first steps disrupt diffuse regions, lower the peak or ramp it over an observed stabilization interval. Reset moments together with the schedule when comparing fresh starts. Reject added bands if matched held-out highlights do not improve or diffuse regions or intermediate views visibly deteriorate. A failed limited search establishes only the result within that budget.

| Observed setting | Choice and boundary |
| --- | --- |
| Same static object, many overlapping calibrated views, nearby new poses | Fit a fresh per-scene field with bounded world coordinates. Reuse architecture and renderer. Weights from an unrelated object assign density and color to different points. Use validation residuals, opacity and coarse versus fine renders to distinguish missed geometry from a color-head error. |
| Large resolution changes or distant views | Point samples ignore the pixel footprint. Mip-NeRF replaces points by conical frusta, approximates each with a Gaussian and attenuates a sinusoid of frequency $\omega$ by $\exp(-\omega^2 s^2/2)$ for marginal variance $s^2$. Its multiscale Blender ablations separate the footprint change from pixel centering, area loss and sharing one field. Try a multiscale validation split before attributing aliasing to too few angular bands. [Barron et al., §§3–4, Table 1](https://arxiv.org/pdf/2103.13415) |
| Reflections move sharply even under dense angular coverage | Ref-NeRF parameterizes appearance with reflected direction, an estimated normal and roughness. This introduces geometry and normal estimation dependencies. Adding angular frequencies alone supplies none of them. Use per-view highlights and surface-normal evidence to choose a comparison. [Verbin et al., method overview](https://dorverbin.github.io/refnerf/) |
| One or a few views of unseen objects | PixelNeRF learns across posed multi-view scenes, projects query points into source-image feature grids, and combines the retrieved features with coordinates. A suitable pretrained model supplies a prior. The resulting unseen texture is a prediction. A single fitted original NeRF carries no such source-image conditioning. [Yu et al., §§3–5](https://arxiv.org/pdf/2012.02190) |
| A moving object, unknown camera poses, or a request for the actual appearance of an entirely hidden face | A single fixed density field cannot track motion. Inconsistent camera rays corrupt shared geometry. Recalibrate or model motion before using this objective. Even calibrated rays supply no color observations of an unseen face. More compute or a richer directional branch cannot identify its true texture. |

## Source and review records

All numerical experiments cited here are the source authors' results. The worked examples are analytical and the proposed checkpoint extension has no measured outcome in this report.
