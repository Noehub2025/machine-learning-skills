# Fourier features for learning a continuous field from sparse observations

A multilayer perceptron (MLP) can represent one image by learning the function from pixel position to color. Tancik and colleagues found that feeding the network sine and cosine values of the position let it recover finer detail between observed pixels. A basic mapping already helped. Sampling frequency vectors in many directions and selecting their scale on held-out images improved the result further. On natural images, mean peak signal-to-noise ratio (PSNR, in decibels) rose from 19.32 with raw coordinates to 24.95 with tuned on-axis features and 25.57 with Gaussian features. Increasing frequency scale beyond the best setting could keep improving the fit to the observed pixels while degrading interpolation. [Paper, §§4–6 and Table 1](https://proceedings.neurips.cc/paper_files/paper/2020/file/55053683268957697aa39fba6f231c68-Paper.pdf)

## What changes at the input

Let $x\in\mathbb R^d$ be one position in a known coordinate system. A row $b_j^\top$ of $B\in\mathbb R^{m\times d}$ gives the direction and spatial frequency of one plane wave. Its phase changes by $2\pi b_j^\top\Delta x$ radians for a displacement $\Delta x$. The row entries are cycles per coordinate unit. For example, $(3,4)$ oscillates five times per unit distance along $(3,4)/5$. Its amplitude $a_j$ multiplies both members of the pair. Each individual wave is periodic along its direction. A joint map repeats at a nonzero displacement $t$ only if $Bt$ has integer entries for every active row. A collection of Gaussian rows need not have a common spatial period. The unnormalized map in Eq. 5 contains $2m$ real values. In the image experiments $a_j=1$, and the Gaussian choice draws every entry of $B$ independently from $\mathcal N(0,\sigma^2)$ once. The fitted model stores the realized matrix. A fresh draw at inference would assign a different meaning to the first layer's weights. [Paper, Eqs. 5–8 and §6.1](https://proceedings.neurips.cc/paper_files/paper/2020/file/55053683268957697aa39fba6f231c68-Paper.pdf#page=4)

| Choice | What reaches the first dense layer | When the difference matters |
|---|---|---|
| Raw | $x$, with $d$ entries | Keeps absolute positions distinct, but a plain rectified linear unit (ReLU) MLP can take many updates to learn fine variations. |
| Basic | One row of the identity matrix per axis, giving $2d$ features | Each axis wraps after one coordinate unit. This can impose a false seam if opposite edges must have different values. |
| On-axis positional encoding | A bank of frequencies along each coordinate axis | A band can directly follow stripes perpendicular to one of those axes. The MLP must combine inputs to describe oblique stripes. |
| Gaussian | $m$ random vectors with components at a common scale | Rotating the coordinates preserves the distribution of an isotropic draw. Individual finite draws can favor particular directions. |

The paper's Eq. 5 interleaves cosine and sine for each frequency. Section 6.1 groups cosines then sines. The released image and demo code groups **all sines, then all cosines**. These permutations yield the same feature dot products. A fitted MLP requires the corresponding permutation of the input rows of its weight matrix. The image notebook also uses $2^{s t}-1$ on each axis with $t$ equally spaced from zero to one, giving a zero-frequency pair at the start. The supplement's frequency table uses $2^{s t}$, and the main text writes the geometric sequence with another scale convention. A value of six in that notebook is an exponent span, not a Gaussian standard deviation. [Image experiment, cells 7 and 14](https://github.com/tancik/fourier-feature-networks/blob/9c110c31ce3794222fff408ac27bbf74d8fe8993/Experiments/2d_image_regression.ipynb) · [Proceedings supplement, §B.2 and Table 2](https://proceedings.neurips.cc/paper_files/paper/2020/file/55053683268957697aa39fba6f231c68-Supplemental.zip)

### The mechanism and the limits of its explanation

Rahimi and Recht used random features to approximate a stationary kernel for a linear learner. Neural radiance fields (NeRF) had already used deterministic, axis-aligned sinusoids before an MLP. Tancik et al. combined fixed features with a nonlinear coordinate network, analyzed its effective kernel, and tested how width, orientation and scale of the frequency distribution affect regression. No Fourier transform of the input image is needed to encode a position. The MLP can introduce combinations of the sampled frequencies. [Random Features for Large-Scale Kernel Machines](https://proceedings.neurips.cc/paper/2007/hash/013a006f03dbc5392effeb8f18fda755-Abstract.html) · [Original NeRF](https://www.matthewtancik.com/nerf) · [Paper, §§2–5](https://proceedings.neurips.cc/paper_files/paper/2020/file/55053683268957697aa39fba6f231c68-Paper.pdf)

For fixed $a$ and $B$, the paired map has constant squared norm $\sum_j a_j^2$. The cosine difference identity gives its exact dot product for any two positions:

$$
\gamma(x)^\top\gamma(x')=\sum_{j=1}^m a_j^2\cos\big(2\pi b_j^\top(x-x')\big).
$$

Translating both points together preserves this dot product. For the isotropically initialized fully connected model considered in the paper, the limiting neural tangent kernel (NTK) on a sphere is a function of the dot product. Its composition with this mapping therefore depends only on the displacement. With unit amplitudes and independently sampled Gaussian rows, the expectation of the feature dot product **divided by $m$** is $\exp(-2\pi^2\sigma^2\lVert x-x'\rVert^2)$. This Gaussian is the expected input similarity. For general fixed amplitudes, divide by $\sum_j a_j^2$ to obtain the same expression whenever that sum is positive. The downstream nonlinear network applies a further kernel function. Increasing $\sigma$ narrows the spatial similarity and generally broadens its spectrum. It sets no sharp frequency cutoff.

In the paper's wide-network, small-step squared-error approximation, an error component along an eigenvector of the training kernel with eigenvalue $\lambda$ decays as $\exp(-\eta\lambda t)$ for learning rate $\eta$ and time $t$ under its normalization. Large eigenvalues allow faster fitting. Fourier modes have a particularly direct interpretation on a regular periodic grid. Irregular samples and boundaries change the finite matrix and its eigenvectors. A finite, trained MLP with Adam can change its features and its empirical tangent kernel. A stationary limiting kernel does not make its individual fitted predictions invariant to translation. The exact feature identity above holds independently of this training approximation. [Paper, Eqs. 2–9](https://proceedings.neurips.cc/paper_files/paper/2020/file/55053683268957697aa39fba6f231c68-Paper.pdf#page=3) · [Jacot et al., limiting NTK](https://arxiv.org/abs/1806.07572)

In a small one-dimensional experiment the authors fixed the dense frequencies $b_j=j$ and optimized the amplitudes against validation signals using the predicted finite-time kernel solution. A sweep of power-law amplitudes performed comparably. This is a validation study in tractable one-dimensional problems. In a distinct image experiment, jointly training $a,B$ and the MLP on the observed pixels did not improve test quality over leaving the map fixed across the tested initial scales. These results justify fixing the map in the practical recipe without ruling out other learned encoders or training objectives. [Supplement, §§A.1–A.3 and Figs. 5–8](https://proceedings.neurips.cc/paper_files/paper/2020/file/55053683268957697aa39fba6f231c68-Supplemental.zip) · [Amplitude optimization notebook, `optimize`](https://github.com/tancik/fourier-feature-networks/blob/9c110c31ce3794222fff408ac27bbf74d8fe8993/Experiments/1d_ntk_opt.ipynb)

## Implement the field

Citations to the proceedings supplement use the numbered appendices in the archive member `final_supp.pdf`. This reconstruction uses row-major arrays and the released image feature order. Matrix multiplication contracts the last coordinate or feature axis. Positions are floating point. A direct image has height $H$, width $W$, and color values in $[0,1]^3$. A scalar volume uses a one-channel output. Each affine layer has its own weights and bias, shared over all positions of a single field. Shapes below use zero-based indices. The Gaussian draw and a two-dimensional notebook-style positional alternative are implemented together so that the forward pass can use exactly the same stored state.

```text
# Numeric contract for every procedure: overflow or a nonfinite arithmetic result returns
# FAILED from that procedure before the result is used or any proposed state is committed.
# f(...)? means: if f returned FAILED, return FAILED here; otherwise use its value.
make_map(kind, d, m, scale, feature_rng):
    require d >= 1
    if kind == "raw": return RAW
    if kind == "basic": B = identity(d)
    if kind == "gaussian":
        require m >= 1 and finite(scale) and scale > 0
        B = scale * standard_normal(feature_rng, shape=(m,d))  # one draw per matrix entry
    if kind == "image_axis":
        require d == 2 and m is even and m >= 4 and finite(scale) and scale > 0
        k = m / 2
        B = zeros(m,d)
        for t in 0..k-1:
            frequency = 2^(scale*t/(k-1)) - 1
            B[t,0] = frequency
            B[k+t,1] = frequency
    require kind in {"basic","gaussian","image_axis"}
    if any_nonfinite(B): return FAILED
    return (B, ones(number_of_rows(B)))

encode(X, map):                               # X [n,d], a [m], B [m,d]
    if map == FAILED or any_nonfinite(X): return FAILED
    if map == RAW: return X
    B, a = map
    phase = (2*pi) * (X @ transpose(B))       # [n,m], in radians
    if any_nonfinite(phase): return FAILED
    return concat_columns(sin(phase)*a, cos(phase)*a)

field(X, map, weights):
    h = encode(X, map)?
    for (W,b) in all_but_last(weights):       # W [input_width,output_width]
        h = maximum(0, h @ W + b)
    W,b = last(weights)
    return stable_sigmoid(h @ W + b)         # [n,3] color or [n,1] volume
```

A shared row of the first matrix receives contributions from all queried positions, summed through the loss. A fixed matrix of frequencies receives no optimizer update. The initial weight routine below can use independent Glorot-normal draws for dense matrices with variance $2/(n_{\rm in}+n_{\rm out})$ and zero biases as a portable choice. The author image code uses JAX's historical `stax.Dense` initializer defaults. Saving the fitted matrices eliminates dependence on replicating those defaults. The random key numbered 10 is reused by the image experiment to draw one standard matrix and to initialize each model. Each scale multiplies the same matrix. The demonstration uses key 0 and scales 1, 10 and 100. Its scale illustrations do not select a setting for a new dataset. Separate feature and weight streams are convenient for new comparisons. Save the realized rows, their order, amplitudes, normalization, coordinate axes/units, weights, and, for training continuation, the optimizer moments, step and pending data-sampler state. [Image experiment, cells 3, 7, 9 and 14](https://github.com/tancik/fourier-feature-networks/blob/9c110c31ce3794222fff408ac27bbf74d8fe8993/Experiments/2d_image_regression.ipynb) · [Demo, `input_mapping`](https://github.com/tancik/fourier-feature-networks/blob/9c110c31ce3794222fff408ac27bbf74d8fe8993/Demo.ipynb)

Each image below gets a fresh model. `init_dense(widths, rng)` creates one matrix and bias per adjacent pair in `widths`. `K` is a prescribed count of accepted full-batch updates. Adam uses the gradient of the stated objective, a fixed rate, moment coefficients 0.9 and 0.999, and epsilon $10^{-8}$. The same choice of $K$ and observation mask applies to each scale. A rejected numerical update ends the trial before the proposed state is committed. The caller excludes failed trials. The portable selection rule caps PSNR using a positive, predeclared squared-error floor appropriate to the target precision. This prevents an exact fit on one validation image from dominating the entire average. The paper notebook uses uncapped PSNR. A stream identified by a seed and purpose deterministically draws fresh arrays; resetting the weight stream reproduces its initial state for each fit.

```text
fit_image(observed, H, W, map, weight_rng, K, rate):
    # observed is a nonempty list of distinct (row,column,RGB) with valid indices
    if map == FAILED: return FAILED
    require H,W >= 1 and K >= 1 and rate > 0
    X = [(c/W,r/H) for (r,c,color) in observed]       # endpoints excluded
    Y = [color for (r,c,color) in observed]
    require all_finite(Y) and colors_in_unit_interval(Y)
    feature_width = 2 if map == RAW else 2*rows(map.B)
    weights = init_dense([feature_width, 256, 256, 256, 3], weight_rng)
    state = Adam.initial(weights)
    repeat K times:
        pred = field(X,map,weights)?
        loss = sum((pred - Y)^2) / (2 * len(X) * 3)
        g = gradient(loss, weights)
        w_next, s_next = Adam.propose(weights, state, g, rate)
        if any_nonfinite(loss,g,w_next,s_next): return FAILED
        weights,state = w_next,s_next
    return (map,weights,state)

query_image(trained, H, W, requested_pixels):
    rgb = empty local array indexed by requested positions
    for (r,c) in requested_pixels:                    # preserve each requested index
        pred = field([(c/W,r/H)], trained.map, trained.weights)?
        rgb[r,c] = pred[0]
    return rgb indexed by requested pixels

score_image_trial(s, base, seed, im, obs, targets, K, rate, mse_floor):
    B = s * base
    if any_nonfinite(B): return FAILED
    map = (B, ones(rows(B)))
    fit = fit_image(obs,im.H,im.W,map,reset_stream(seed,"weights"),K,rate)?
    pred = query_image(fit,im.H,im.W,targets)?
    mse = sum((pred[r,c] - im[r,c])^2 over targets and RGB) / (3 * len(targets))
    if any_nonfinite(mse): return FAILED
    return -10*log10(max(mse, mse_floor))            # numeric contract covers the score

select_image_scale(scales, validation_images, m, K, rate, seeds, mse_floor):
    require nonempty(scales,validation_images,seeds) and distinct positive finite scales
    require m >= 1 and 0 < mse_floor < 1
    for seed in seeds:                         # separate reproducible feature and weight streams
        base_matrix[seed] = standard_normal(stream(seed,"features"), shape=(m,2))
    score = empty dictionary
    for s in ascending(scales):
        eligible = true; scores = []
        for im in validation_images:
            obs = all even-row, even-column pixels with their RGB
            targets = all odd-row, odd-column indices of im; require targets nonempty
            for seed in seeds:
                value = score_image_trial(s,base_matrix[seed],seed,im,obs,targets,K,rate,mse_floor)
                if value == FAILED: eligible = false; break out of both inner loops
                scores.append(value)
        if eligible: score[s] = mean(scores)           # average finite capped scores in float64
    if score is empty: return FAILED
    return smallest scale attaining largest score

fit_new_image(s, seed, m, obs, H, W, K, rate, requested):
    if s == FAILED: return FAILED
    map = make_map("gaussian",2,m,s,stream(seed,"features"))?
    fit = fit_image(obs,H,W,map,reset_stream(seed,"weights"),K,rate)?
    return query_image(fit,H,W,requested)            # FAILED or the complete indexed result
```

On a $2\times2$ validation image, the only training coordinate is $(0,0)$. A finite row $(1.5\times10^{38},0)$ in 32-bit floating point gives phase zero there. At the held-out $(1/2,1/2)$ coordinate its phase exceeds the largest finite representable value. The query returns a failure, the trial discards this scale's partial scores, and another eligible scale can still win. On a new image the same query failure returns a failure for the entire requested output. A nonfinite row at construction is rejected before either fit.

A hand check distinguishes an axis swap from an incorrect sine/cosine order. Set $W=4,H=2$, $B=[(1,0),(0,1)]$, and request row zero, column two. Its position is $(1/2,0)$ and the encoded row is $(0,0,-1,1)$ up to roundoff. A first unit with weights $(1,2,4,8)^\top$ and bias 10 produces 14 after ReLU. If subsequent units pass this value unchanged and the red output weight is $1/10$ with all other output coefficients and biases zero, the color stored at row zero, column two is $(\operatorname{sigmoid}(1.4),0.5,0.5)$. Interleaving sine and cosine per frequency gives $(0,-1,0,1)$ and a red logit of 1.6. Swapping the coordinate axes alone gives $(0,0,1,-1)$ and a red logit of 0.6. Both mistakes survive a test at the origin with uninformative first-layer weights.

For a $512\times512$ image, the supplement specifies $256\times256$ even-even training pixels, an equally sized odd-odd test grid and 16 tuning images separate from 16 test images per dataset. The main text uses the broader phrase “remaining pixels.” The paper-experiment cell uses the offset grid. Its interactive display can query all pixels, and the paper cell reports its last logged diagnostic every 25 steps (index 1975 after that update in a 2000-update run). The pseudocode evaluates after the final update. Report which protocol produced a number. [Supplement, §E.1 and Table 3](https://proceedings.neurips.cc/paper_files/paper/2020/file/55053683268957697aa39fba6f231c68-Supplemental.zip) · [Image experiment, cells 7, 11 and 14–15](https://github.com/tancik/fourier-feature-networks/blob/9c110c31ce3794222fff408ac27bbf74d8fe8993/Experiments/2d_image_regression.ipynb)

### Fit a field when observations are measurements of many positions

In the simulated magnetic resonance imaging (MRI) task a value at one voxel is not a training label. The measurements are a subset of complex coefficients from the Fourier transform of the whole volume. A suitable caller must assemble all field values in acquisition order before applying this measurement operator. The portable version below follows the unnormalized forward discrete Fourier transform (DFT). Its loss divides by the full voxel count to match the gradient scale of the released notebook. Only measured coefficients are needed by the caller. The release masks the prediction and subtracts a full target transform. Contributions outside the mask are constant in the weights, so its reported scalar objective can differ by a constant. Changing the denominator to the number of measurements scales the gradient. [Supplement, §D and §E.4](https://proceedings.neurips.cc/paper_files/paper/2020/file/55053683268957697aa39fba6f231c68-Supplemental.zip) · [MRI notebook, `compute_mri`, `model_loss_mri` and `run_model`](https://github.com/tancik/fourier-feature-networks/blob/9c110c31ce3794222fff408ac27bbf74d8fe8993/Experiments/3d_MRI.ipynb)

```text
volume(weights, map, H, W, D):
    ids = all triples (r,c,z) in row-major array order
    X = [(c/W,r/H,z/D) for (r,c,z) in ids]           # notebook meshgrid order
    pred = field(X,map,weights)?
    v = pred[:,0]
    for i in 0..len(ids)-1: image[ids[i]] = v[i]
    return image

fit_measured_volume(H,W,D, measured, map, weight_rng, K, rate):
    # measured consists of distinct unshifted DFT indices k paired with complex y[k].
    if map == FAILED: return FAILED
    require H,W,D >= 1 and K >= 1 and rate > 0 and measured nonempty
    require all indices valid and targets finite
    weights = init_dense([3 if map == RAW else 2*rows(map.B), 256,256,256,1], weight_rng)
    state = Adam.initial(weights)
    repeat K times:
        V = volume(weights,map,H,W,D)?
        F = DFT(V, axes=(0,1,2), sign=negative, forward_scale=1)
        loss = sum(abs(F[k]-y)^2 for (k,y) in measured) / (2*H*W*D)
        g = gradient(loss, weights)                   # includes adjoint of the masked DFT
        w_next,s_next = Adam.propose(weights,state,g,rate)
        if any_nonfinite(loss,g,w_next,s_next): return FAILED
        weights,state = w_next,s_next
    restored = volume(weights,map,H,W,D)?
    return restored, (map,weights,state)
```

For two voxels with predictions $(0.3,0.5)$ and only the zero-frequency coefficient measured at $1.0$, the prediction is $0.8$, the loss is $0.01$, and the derivative to each voxel is $-0.1$. A perturbation $(+0.1,-0.1)$ leaves the prediction for this coefficient unchanged. No change to $B$ supplies that missing constraint. The reference MRI fit used 1,000 Adam updates at $2\times10^{-3}$. The toy experiment used approximately 13% of the coefficients of $96^3$ volumes, six validation and six separate evaluation volumes, and scored the reconstructed volume against full reference data available for the study. This does not establish clinical performance. For a different acquisition, supply its actual forward operator, coordinate conventions and available validation target. [Supplement, §§D and E.4, Table 6](https://proceedings.neurips.cc/paper_files/paper/2020/file/55053683268957697aa39fba6f231c68-Supplemental.zip)

## What the comparisons establish

Main Figure 1 places the encoder before the shared MLP and illustrates four outputs. Figures 2–3 tie the wider kernel spectrum to faster high-frequency error decay on a sampled one-dimensional signal. Fitting the 32 training values fastest did not recover the best function between them. Figure 4 plots held-out error against the *empirical* spread of sampled one-dimensional frequencies, with one dot per fitted network. Four sampled distribution families follow similar curves there. The supplement's rotation experiment is more discriminating for orientation. The on-axis mapping does well when stripe normals align with its axes and deteriorates near diagonals. The Gaussian draw covers more directions. The supplement's depth plots show another way to fit fine structure: deeper networks reached similar image quality with fewer input frequencies. [Main Figs. 1–4](https://proceedings.neurips.cc/paper_files/paper/2020/file/55053683268957697aa39fba6f231c68-Paper.pdf) · [Supplement, Figs. 6, 7 and 11](https://proceedings.neurips.cc/paper_files/paper/2020/file/55053683268957697aa39fba6f231c68-Supplemental.zip)

| Training signal and task | Raw | Basic | On-axis | Gaussian |
|---|---:|---:|---:|---:|
| Natural image, observed colors | 19.32 | 21.71 | 24.95 | 25.57 |
| Text image, observed colors | 18.40 | 20.48 | 27.57 | 30.47 |
| Shape, inside/outside labels, near-surface evaluation | 0.864 | 0.892 | 0.960 | 0.973 |
| Computed tomography (CT), simulated projections of phantoms | 16.75 | 23.31 | 26.89 | 28.33 |
| CT, simulated projections of ATLAS brain images | 15.44 | 16.95 | 19.55 | 19.88 |
| MRI, sampled coefficients of ATLAS volumes | 26.14 | 28.58 | 32.23 | 34.51 |
| Simplified NeRF, posed photographs of one Lego scene | 22.41 | 23.16 | 25.28 | 25.48 |

These are published means. Shape uses intersection over union of predicted and true occupied points; all other rows use PSNR. The shape comparison tuned on Lucy and tested on three other meshes, fitting each separately. On uniform points the on-axis and Gaussian results were 0.987 and 0.988. CT used 20 projection angles. Lego used 100 training, seven validation and 13 test views; it predicts color and density from position and integrates them along a ray before comparison with pixel color. It omits view dependence and hierarchical sampling. On the original axis-aligned scene the supplement reports **26.27** for tuned on-axis encoding, exceeding the Gaussian mean in the main table's orientation comparison. The 0.20 dB gap in the main Lego row therefore gives little basis for a universal preference. The supplement reports variation over examples or views. A cross-scene confidence bound would require independent scenes. [Main Table 1](https://proceedings.neurips.cc/paper_files/paper/2020/file/55053683268957697aa39fba6f231c68-Paper.pdf#page=8) · [Supplement, Tables 3–7](https://proceedings.neurips.cc/paper_files/paper/2020/file/55053683268957697aa39fba6f231c68-Supplemental.zip)

### Choose a scale in the correct coordinate system

- **Images.** The reference Gaussian scales are 10 for natural and 14 for text on $[0,1)^2$, using 256 rows, three hidden layers of width 256, a sigmoid color head and 2000 full-batch Adam updates. The rate was $10^{-3}$ for Gaussian and on-axis. The raw and basic natural-image baselines used $10^{-2}$, and all text baselines used $10^{-3}$. These values anchor a comparison with similar sampling, image size and signal content. [Supplement, §E.1](https://proceedings.neurips.cc/paper_files/paper/2020/file/55053683268957697aa39fba6f231c68-Supplemental.zip)
- **CT and MRI.** The CT feature grid and MRI voxel grid exclude the upper endpoint, use cycles and do not divide the features by their norm. The CT projection routine separately centers its rotation grid before resampling. Gaussian scales were 4 for phantoms, 5 for ATLAS CT, and 5 for ATLAS MRI. These are per unit field of view. [CT experiment, cells 8, 12, 14 and 20](https://github.com/tancik/fourier-feature-networks/blob/9c110c31ce3794222fff408ac27bbf74d8fe8993/Experiments/2d_CT.ipynb) · [MRI experiment, cells 8, 12 and 20](https://github.com/tancik/fourier-feature-networks/blob/9c110c31ce3794222fff408ac27bbf74d8fe8993/Experiments/3d_MRI.ipynb)
- **Occupancy.** The notebook centers mesh vertices, divides by the largest absolute centered component, then shifts and scales into the unit cube. It samples training points from the padded bounding box. Its Gaussian scale is 12, and its encoder divides by $\lVert a\rVert_2$. Its raw branch maps coordinates to $2x-1$. The Gaussian rows come from NumPy's random generator; setting the JAX key alone cannot reproduce them. [Shape notebook, `load_mesh`, `input_encoder`, `run_training` and `embed_tasks`](https://github.com/tancik/fourier-feature-networks/blob/9c110c31ce3794222fff408ac27bbf74d8fe8993/Experiments/3d_shape_occupancy.ipynb)
- **View synthesis.** The simplified NeRF notebook feeds world-space ray points into $\sin(Bx)$ and $\cos(Bx)$ without $2\pi$. Its paper-experiment cell sets Gaussian scale 26 radians per scene unit, or $26/(2\pi)\approx4.14$ cycles per scene unit. The cell sets the iteration argument to 50,000. Its inclusive loop applies 50,001 updates. The proceedings supplement reports a scale of 6.05 and 500,000 updates. Converting radians does not reconcile the two values. Treat each as a distinct source setting. The original NeRF release also includes the raw coordinates and interleaves sine and cosine blocks by band. Loading its first layer into a paired-only encoder requires preserving those raw paths wherever consumed, the frequency units and the column order. [Simplified NeRF, cells 8, 11 and 18](https://github.com/tancik/fourier-feature-networks/blob/9c110c31ce3794222fff408ac27bbf74d8fe8993/Experiments/3d_simple_nerf.ipynb) · [Supplement, §E.5](https://proceedings.neurips.cc/paper_files/paper/2020/file/55053683268957697aa39fba6f231c68-Supplemental.zip) · [Original NeRF implementation study](nerf-2020-neural-radiance-fields.md)

For a concrete port, suppose physical coordinates $u$ map to training coordinates $x=Du+c$ with $D$ a known matrix and $c$ an offset. Here $u$ and $x$ are column vectors. The old phase is $2\pi(BD)u+2\pi Bc$. Store $2\pi BD$ as angular-frequency rows and $2\pi Bc$ as phase offsets when the receiving encoder takes radians. The existing first-layer weights carry over if feature order and amplitudes match. For a normalized horizontal coordinate $x=c_{\rm pixel}/512$, a row of 10 corresponds to $10/512$ cycles per pixel. If the receiving code divides by 511 or uses pixel centers, recompute the slope and offset. A half-pixel change is a frequency-dependent phase shift. To port an image checkpoint to the normalized shape-style encoder **with the same frequencies and coordinates**, multiply every first-layer input weight by $\lVert a\rVert_2$, leaving its bias unchanged; subsequent layers then see the same preactivations. These weight changes preserve the immediate prediction. Resuming Adam after a parameter rescaling also changes gradient units. Use a fresh, explicitly tuned optimizer for the converted parameters unless the update rule and stored moments have been converted for the same trajectory. The shape task still needs its own occupancy head and supervision.

For a new task, pick a scale in physical units and convert it once. When the signal class and sample spacing resemble the image study, compare the reference scale with smaller and larger multiples using the same standard-normal draws. Widen the range if the best scale lies at the edge and held-out quality continues to improve. Reduce scale if the observation loss improves while held-out pixels become noisy. Raise it if both observed and held-out detail remain smooth after optimization has converged. When only certain orientations fail, rotate the test signals or compare a known period's harmonic rows against Gaussian rows at equal count. A day-of-week cycle can justify integer harmonics of elapsed weeks. An arbitrary patient identifier or shuffled category index supplies no meaningful distance or period. If identical input coordinates correspond to different signals, add a genuine identifying condition or fit separate fields.

At large phase magnitudes, rounding can lose subpixel displacement before the trigonometric evaluation. Work in a centered local coordinate system with the compensating phase offset, check units, and compare representative phases at higher precision if nearby positions collapse. A regular training lattice spaced $\Delta$ cannot distinguish an axis frequency $f$ from $f+1/\Delta$ on its samples. In multiple dimensions, directional projections and the actual observation operator determine which differences are visible. A random Gaussian has tails, so $\sigma$ cannot enforce a strict band limit. Preserve the observation spacing and masks when validating. Check new regions or scenes separately if deployment asks for them. Comparing raw coordinates to 512 Fourier inputs changes the first-layer size and the optimization problem. A comparison of on-axis and Gaussian at matched row count, backbone, update count, observation mask, initialization policy and per-method learning-rate search is more informative about direction. A linear head on the same features tests whether the nonlinear layers matter. Compare at matched elapsed time as a separate question.

## Add a band to an existing image model

Suppose a calibrated image field fits the sampled colors, but held-out images show a repeated, resolved directional pattern that its current rows miss. First test continued training and a new fixed-scale fit. If these controls leave the pattern, a small bank of additional frequency rows can be tried without changing the original predictions at conversion. Choose the rows from a known physical periodicity or from training/validation signals only. Avoid zero, duplicate, and opposite frequency rows when the purpose is to add distinct features. This proposed adaptation uses the unnormalized image encoder, with a single consuming first layer and no direct input skip. A host with additional consumers or feature normalization needs a corresponding conversion of each consumer.

```text
extend_image(fitted, C, amplitudes):
    # C [q,d] contains chosen finite cycles/unit, q>0; amplitudes [q] finite, nonzero
    require fitted.map != RAW               # use only the sequential field defined above
    B,a = fitted.map; m,d = shape(B); q = rows(C)
    require q > 0 and columns(C) == d and count(amplitudes) == q
    require all_finite(C,amplitudes) and all(amplitudes != 0) and images_use_unnormalized_map
    A,b = fitted.weights[0]                       # A [2m,h], sine block then cosine
    B2 = stack_rows(B,C); a2 = concatenate(a,amplitudes)
    A2 = zeros(2*(m+q),columns(A))
    A2[0:m] = A[0:m]                            # old sine weights
    A2[m+q:m+q+m] = A[m:2*m]                    # old cosine weights move right
    fixed = copy(fitted.weights); fixed[0] = (A2,copy(b))
    new_rows = [m..m+q-1] followed by [2*m+q..2*(m+q)-1]
    delta = zeros(2*q,columns(A))
    new_state = Adam.initial(delta)              # old checkpoint and its state remain available
    return (map=(B2,a2), fixed, new_rows, delta, new_state)

adapt(addition, observed_X, observed_RGB, steps, rate):
    # observed_X already uses fitted training coordinates; run on a private candidate
    require rows(observed_X) == rows(observed_RGB) > 0 and steps >= 0 and rate > 0
    for i in 0..steps-1:
        candidate = copy(addition.fixed)
        candidate[0].W[addition.new_rows,:] = addition.delta  # differentiable row insertion
        y = field(observed_X, addition.map, candidate)?
        loss = sum((y-observed_RGB)^2) / (2 * rows(y) * 3)
        g = gradient(loss, addition.delta)
        proposed,state = Adam.propose(addition.delta, addition.new_state, g, rate)
        if any_nonfinite(loss,g,proposed,state): return FAILED
        addition.delta,addition.new_state = proposed,state
    weights = copy(addition.fixed)
    weights[0].W[addition.new_rows,:] = addition.delta
    return (addition.map, weights, addition.new_state)   # query_image consumes this pair of map and weights
```

With one old row, one new row and old first-layer weights $(2,3)$, the new sine–sine–cosine–cosine weights are $(2,0,3,0)$. Appending two zeros to the old weight array would make the old cosine coefficient multiply the **new sine**. At conversion the expanded array gives the same color at any input up to rounding. On the first update the derivative to the new weights is $Z_{\rm new}^\top G$, where $G$ is the loss derivative to the first preactivations and $Z_{\rm new}$ contains the added features in the same sine-then-cosine order. Nonzero, distinct features can receive different gradients even though their weights start at zero. Dead ReLUs, saturated outputs, exact interpolation or cancellation across observations can leave the gradient zero. The old path, downstream weights, biases, frequencies and original optimizer state stay fixed. After adaptation their combined output may change anywhere the new waves are active. Do not drop the new rows to deploy an adapted field. Keep the original checkpoint for rollback.

Reject the conversion immediately if old and new outputs differ at the same nonsymmetric coordinates beyond a tolerance set for the numeric precision. Compare the expanded model against the untouched field, equal-budget continuation of the old model, and equally many extra random rows at the old scale. Start the new-row Adam run at the validated image rate if the loss convention and feature amplitude match. Keep the old schedule frozen. If the first parameter step swamps the retained first-layer preactivations, lower the rate or ramp it up over a short, validation-budgeted interval. If the gradient stays near zero, inspect residuals and feature correlations before increasing the rate or duration. Select rates, training length and any decay on independent validation signals with the same search budget for each trainable control. Report unchanged-recipe and retuned results separately. Reject the extension if held-out directional error and overall reconstruction quality fail to improve per the predeclared accuracy and resource budget, or if the apparently recovered detail disappears with a different observation mask. A failed comparison alone cannot identify aliasing, optimization, or the chosen direction as the cause.

For $n$ queried positions, the projection takes $O(ndm)$ multiply-adds, the feature array holds $2nm$ scalars if materialized, and the first layer requires $2mh$ weights and $O(2nmh)$ work at hidden width $h$. Subsequent dense layers still run for every position. Backpropagation and Adam add activation storage, gradients, moments and update work. The fixed map needs $md$ frequency entries plus amplitudes and metadata, no frequency optimizer. Adding $q$ rows adds $2qh$ first-layer weights, $qd$ fixed coefficients and $2nq$ feature values per evaluation. Inference can chunk independent output queries; the masked DFT loss still needs the assembled volume or an equivalent distributed transform with consistent gradients. Its transform costs $O(N\log N)$ for $N=HWD$ voxels. Scale search multiplies complete fits across signals, initializations and candidates. Include validation queries and full-resolution inference in timing.

The central limitation is information. A wider kernel can fit variation the observations never distinguish, and increasing the number of rows increases cost without supplying missing labels. If a pixel actually averages a footprint, a point query is also a mismatch. Mip-NeRF's later integrated positional encoding accounts for footprints in a different rendering model. It gives a concrete competing explanation to test when artifacts follow resolution. It was outside the 2020 comparisons. [Mip-NeRF, §3](https://arxiv.org/pdf/2103.13415)

## Verification and reuse

The report reconstructs the fixed mapping, image fitting, an MRI measurement caller and a proposed checkpoint extension. The CT, occupancy and view-synthesis rows establish the scope of the authors' experiments; their full task pipelines are outside this implementation. Exact historical random arrays and the reason for the supplement/notebook differences in view synthesis remain unknown. The evidence and independent review cover document and source correctness. No model, acquisition or benchmark was executed. Source inspection and figure notes
