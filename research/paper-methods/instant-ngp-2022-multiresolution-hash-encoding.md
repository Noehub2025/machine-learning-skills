# Instant Neural Graphics Primitives with a Multiresolution Hash Encoding

Thomas Müller, Alex Evans, Christoph Schied and Alexander Keller, *ACM Transactions on Graphics*, July 2022, article 102. This study follows the 15-page published paper, including its five appendices. [Author PDF](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf)

## What changes when the network can look up a location?

A small network can represent one detailed image or scene if each coordinate comes with trainable local features. Lay several grids over the same space. At coarse resolutions, each corner has its own feature vector. At fine resolutions, many corners share a row of a fixed-size table. Interpolate nearby corner features within each level, then give the network the separate results from all levels. Locations that share one row can still have different neighbors and different features at other scales. No operation checks for a duplicate key or recovers a uniquely stored feature for each corner. [Paper, §§2–3 and Fig. 3](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf#page=4)

This is a way to **fit a particular spatial field**. Moving most adjustable values from an expensive dense network into tables makes updates local and bounds storage independently of the finest grid volume. On eight synthetic neural radiance field (NeRF) scenes the authors' hash system averaged 31.407 decibels after 15 seconds, compared with 30.056 after five minutes for their fast frequency-encoding baseline. The latter also had a larger network and a different learning rate. A graphics processing unit (GPU) implementation, the number of rays that fit into an update, and the ray marcher all matter for the wall-clock result. [Paper, Table 2 and Apps. D–E](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf#page=10)

### What the method inherits and adds

| Starting point | What enters the computation | What changes here |
| --- | --- | --- |
| A coordinate multilayer perceptron (MLP) with fixed sine and cosine features | Periodic functions give each coordinate a richer description. Network weights hold the learned scene. | Interpolated rows hold scene-specific information and receive a direct gradient. A much smaller decoder often suffices. [NeRF](https://www.matthewtancik.com/nerf) |
| Dense multilevel features, or Neural Geometric Level of Detail (NGLOD) | Dense grids can interpolate features anywhere. NGLOD puts features on a mesh-derived octree and combines levels hierarchically. | Store each level separately with a hard cap and concatenate all levels. The authors' NGLOD comparator also concatenates, whereas the original sums features across levels. The comparator has privileged access to the mesh and limits the query domain. [NGLOD](https://research.nvidia.com/labs/toronto-ai/nglod/) · [Paper, App. B](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf#page=13) |
| A spatial hash and differentiable volume rendering | Integer vertex coordinates can select buckets. Ordered attenuation and emission along a ray determine a pixel. | Accept storage collisions and learn features jointly across scales. NeRF retains position-only density and direction-dependent color. A separate occupancy estimate skips evaluations of the field. [Paper, §§2–5 and App. E](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf) |

Figure 3 shows two overlapping grids, each with its own table. The same integer label in red and blue belongs to different storage. Each set of four arrows supplies one interpolated vector. The green auxiliary input enters **after** spatial interpolation. The figure illustrates a general decoder. Section 5.4 places the view direction later for NeRF, after the density network. Figures 4–5 plot quality against seconds under different table budgets and feature widths. Their points cannot be read as performance at the same number of parameters, GPU instructions or seconds unless those conditions are explicitly matched. [Paper, Figs. 3–5](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf#page=4)

## Build one encoding and backpropagate through it

Use the paper's coordinate convention for the following implementation. Map a known physical bounding box affinely to $[0,1]^d$ with strictly positive side lengths. Here $d$ is 2 or 3. A level with $N$ intervals has $N+1$ vertices on each axis. $L$ is the number of levels, $F$ the number of channels per row, and $T$ a **per-level** budget in rows. The paper takes $N_l=\lfloor N_{\min}b^l\rfloor$ with $b=(N_{\max}/N_{\min})^{1/(L-1)}$. The first axis changes fastest in the dense address. We fix the integer endpoints of the geometric sequence explicitly to avoid floating-point rounding at the endpoints. Upper-face queries use the last valid cell with a fraction of one. Use wide arithmetic for the dense-size test and unsigned 32-bit products for the hash. Table budgets in the examples are powers of two. [Paper, Eqs. 2–4](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf#page=4)

```text
make_levels(d, L, F, T, Nmin, Nmax):
    require d in {2,3}, F,T,L,Nmin,Nmax positive integers, Nmax >= Nmin
    if L == 1: require Nmax == Nmin
    levels = []
    for l = 0 .. L-1:
        if l == 0: N = Nmin
        else if l == L-1: N = Nmax
        else: N = floor(Nmin * exp(l * log(Nmax/Nmin) / (L-1)))
        rows = min(T, (N+1)^d)
        theta = uniform_independent(rows, F, -0.0001, 0.0001)
        levels.append({N, T, d, F, theta})
    return levels

address(level, vertex):
    S = level.N + 1
    if S^level.d <= level.T:
        return sum(vertex[a] * S^a for a = 0 .. level.d-1)
    h = uint32(0)
    prime = [1, 2654435761, 805459861]
    for a = 0 .. level.d-1:
        h = bitwise_xor(h, uint32(vertex[a] * prime[a]))
    return h mod level.T

encode(x, levels):
    require length(x) == levels[0].d and each x[a] finite and in [0,1]
    z = empty vector; tape = []
    for l, level in level order:
        q = x * level.N
        lo = elementwise_min(floor(q), level.N-1)
        f = q-lo
        value = zeros(level.F)
        for c in all length-d tuples of zeros and ones:
            w = product(f[a] if c[a]==1 else 1-f[a] for each axis a)
            j = address(level, lo+c)
            value += w * level.theta[j,:]
            tape.append((l,j,w))
        append all channels of value to z
    return z, tape

scatter(tape, gradient_of_z, G, F):
    # G has a separate array, initially zero per batch, for each level.
    for l,j,w in tape:
        G[l][j,:] += w * gradient_of_z[l*F : (l+1)*F]
    # Concurrent writers require an atomic sum or a reduce-by-key.
```

Here $z\in\mathbb{R}^{LF}$. The table gradient for one row sums all visits from all corners, samples and rays. The caller has already scaled the upstream derivative by the loss reduction. Dividing again by the number of visits would change the objective. Two identical contributions from two different vertices are both valid. Shared rows can receive opposing gradients. Coarse coordinates and other levels can let the decoder separate regions, but neither hashing nor independent tables guarantee that learned features distinguish every point. Within a cell the interpolation is differentiable in the coordinate. Across cell faces it is continuous and can have a kink. Fixed input coordinates and cameras in the examples need no coordinate gradients. [Paper, §§3–4 and App. A](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf#page=5)

**An address collision you can check by hand.** Set $d=2$, $L=2$, $N=(1,2)$, $F=1$, $T=4$. At $x=(1/4,1/4)$, the fine fractions are $(1/2,1/2)$. The fine vertices $(0,0),(1,0),(0,1),(1,1)$ address rows $0,1,1,0$ because the second multiplier is one modulo four. Values 2 and 6 give a fine feature of 4. A derivative of 3 for this feature adds 1.5 to each row. The coarse level is dense and independent. At $x=(1,1)$ only its vertex $(1,1)$ contributes, from row 3. A constant table at any level yields that constant everywhere, including faces, because the weights sum to one.

### Which convention does the released GPU code use?

At the inspected publication-era revision the library uses $s_l=N_{\text{base}}b^l-1$, allocates using $R_l=\lceil s_l\rceil+1$ lattice positions per axis and computes the lower vertex from $\lfloor s_l x+0.5\rfloor$. Per-level row counts are padded to a multiple of eight before capping at $T$. The address routine chooses dense or hash addressing, then applies a modulus by the *allocated* row count in both branches. There is no last-cell clamp in this kernel. A paper implementation with $N_{\min}=16$ uses 17 vertices on each axis at level zero. The code with base resolution 16 budgets for 16. Both compute multilinear corner weights, concatenate by level and sum weighted corner gradients. To load the actual binary weights, preserve the original coordinates, padding, offsets, channel layout and modulo behavior. Matching the output width is insufficient. [Level setup, addressing and kernels](https://github.com/NVlabs/tiny-cuda-nn/blob/cb06141d71ddec7c1478c7d4c88099397168306a/include/tiny-cuda-nn/encodings/grid.h) · [Coordinate conversion](https://github.com/NVlabs/tiny-cuda-nn/blob/cb06141d71ddec7c1478c7d4c88099397168306a/include/tiny-cuda-nn/common_device.h#L404-L432)

## Choose the caller from the training signal

For a supervised point query, let the target supply a color or a signed distance directly. All layers below are ordinary dense matrix multiplies. The rectified linear unit is $\operatorname{ReLU}(u)=\max(0,u)$. This portable decoder uses weight matrices with no bias. Initialize them with Glorot uniform. The two hidden layers have 64 units in the paper. Images and signed distances need no auxiliary channels. A radiance cache takes a renderer's existing per-point material and direction features as an additional, fixed input. It can predict radiance directly or factor out known reflectance. In the factored variant, the caller multiplies the raw output by the sum of diffuse and specular reflectance, channel by channel, before evaluating radiance loss or returning a result. The report covers the **interface** to that renderer. Its path tracer and mesh-distance oracle are separate data producers. [Paper, §§4–5.3 and App. C](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf#page=6) · [Cache inputs and loss, Table 1 and Eq. 5](https://d1qx31qr3h6wln.cloudfront.net/publications/mueller21realtime.pdf)

```text
network(input, weights):
    a = input
    for W in weights except last: a = relu(W @ a)
    return weights.last @ a

point_batch(rows, task, levels, weights, training, cache_mode=direct):
    # Each row has a stable output key, a normalized x, encoded auxiliary xi
    # (empty for image/SDF), and, in training only, a target. Cache targets are
    # always radiance. Factored cache rows also carry fixed diffuse/specular RGB.
    require rows nonempty, one row per output key, task in {image,sdf,cache}
    for row in rows:
        z, tape = encode(row.x, levels)
        raw = network(concat(z, row.xi), weights)
        if task == cache and cache_mode == factored:
            p[row.key] = (row.diffuse + row.specular) * raw  # componentwise
        else: p[row.key] = raw                         # direct radiance for direct cache
        require all components of raw and p[row.key] finite
        store graph with z and tape per row
        if training:
            if task == image: error[row.key] = mean_channels((p[row.key]-row.target)^2)
            if task == sdf:
                error[row.key] = abs(p[row.key][0]-row.target)/(abs(row.target)+0.01)
                # For this absolute loss choose zero subgradient at equality.
            if task == cache:
                lum = dot([0.2126,0.7152,0.0722], p[row.key])  # linear RGB convention
                error[row.key] = mean_channels((p[row.key]-row.target)^2)/(stop_gradient(lum)^2+0.01)
    if training: update(mean(error.values), graphs, levels, weights)
    return p  # scatter to image/cache pixels by key, or a signed scalar per 3D query
```

- **Image.** Sample pixel coordinates with their red, green and blue (RGB) values. A portable choice is $(u+0.5)/W,(v+0.5)/H$ for a pixel in a $W$ by $H$ image. Inference queries those same locations and places three outputs back at $(u,v)$. This fits one observed image. It supplies no supervision for a new photograph. [Paper, §5.1 and Fig. 6](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf#page=7)
- **Signed distance function (SDF).** Inside is negative, outside positive and zero is the surface. The paper samples one eighth of points uniformly in the volume, four eighths on area-weighted mesh triangles, and three eighths close to the surface with independent logistic perturbations of standard deviation $r/1024$ for bounding radius $r$. In this bounded implementation, reject an out-of-cube perturbed point and redraw the perturbation before computing its target. This portable boundary choice conditions the paper's logistic draw near faces. Its oracle computes nearest-triangle distance and signs it using 32 rays for general meshes. The caller can classify a query with $p<0$ or extract the zero level set. At a surface target of zero a prediction of 0.02 gives loss 2 in the stated units. Target noise or an unreliable sign changes what the field learns. [Paper, §5.2 and App. C](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf#page=13)
- **Online neural radiance caching.** A renderer supplies a world location, encoded view and material information, and occasional noisy estimates of reflected radiance. Update from those estimates each frame, then apply the same learned field to the current feature-buffer queries. The model predicts one RGB vector per query. Figure 9 directly displays estimates at the first vertex to expose errors usually masked by indirect transport. Sparse training targets do not become dense ground-truth labels for the rendered image. A channel with zero total reflectance returns zero in the factored branch and carries no gradient to that raw channel. All targets and predictions entering the loss use compatible linear RGB units. [Paper, Figs. 8–9](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf#page=8) · [Original path-tracer integration](https://research.nvidia.com/labs/rtr/publication/muller2021nrc/)

### A field query is not yet a NeRF pixel

A posed image provides the color of a **ray**, not the colors or densities at its sampled points. In the next algorithm, coordinates, ray distances and densities use one consistent length unit. Cameras are calibrated pinhole cameras using positive camera $z$, rightward $x$, downward $y$ and camera-to-world rotation; convert source poses to this convention first. One grid covers a synthetic unit-cube scene. Training and evaluation here use the same fixed background and RGB space. The pseudocode uses one full ray per pixel and fixed ray counts for clarity. The paper packs a variable number of complete rays toward a sample budget. Spherical harmonics are a standard fixed primitive; evaluate the 16 real, orthonormal basis functions of orders 0 through 3, ordered by increasing order then increasing $m$, with the same basis conventions throughout training and inference. Tiny-cuda-nn calls this four bands, `degree=4`. Its input wrapper maps direction coordinates to $[0,1]$ before the basis kernel maps them back. [Paper, §5.4 and App. E](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf#page=9) · [Network wiring](https://github.com/NVlabs/instant-ngp/blob/61a4bca385db6b6c9307a57ace6fc7eec3cd92d5/include/neural-graphics-primitives/nerf_network.h) · [Direction basis](https://github.com/NVlabs/tiny-cuda-nn/blob/cb06141d71ddec7c1478c7d4c88099397168306a/include/tiny-cuda-nn/encodings/spherical_harmonics.h)

```text
density_query(x, levels, WD):
    z, tape = encode(x, levels)
    h = network(z, WD)               # LF -> 64 -> 16
    require all h finite
    sigma = exp(h[0]); require finite(sigma)   # reject overflow before compositing
    return sigma, h, z, tape         # h[0] is log density; h includes it unchanged

field_query(x, dir, levels, WD, WC, color_mode):
    sigma, h, z, tape = density_query(x, levels, WD)
    aux = real_spherical_harmonics(dir, orders=0..3)
    u = network(concat(h,aux), WC)    # 32 -> 64 -> 64 -> 3
    require all u finite
    rgb = sigmoid(u) if color_mode == bounded_RGB else exp(u)
    require all rgb finite
    return sigma, rgb, graph(z,tape) # record both uses of h; fixed camera directions

render(pixels, levels, WD, WC, bits, bg, color_mode):
    # Owner r identifies this ray even when separate rays share a pixel or camera.
    # pixels contains (camera, pixel, output key); bg is one RGB background.
    # WD, WC and all tables are held fixed throughout this call.
    require finite(bg), valid calibrated cameras, color_mode in {bounded_RGB,HDR}
    dt0 = sqrt(3)/1024; epsilon = 0.0001; packed = []
    groups = [empty list for each input ray]
    for r, pixel in enumerate(pixels):
        cam = pixel.camera
        o = cam.center
        dir[r] = normalize(cam.rotation @ inverse(cam.K) @ [pixel.u+0.5,pixel.v+0.5,1])
        near, far = intersect_ray_box(o, dir[r], unit_cube)  # empty on miss
        if miss or far <= max(near,0): continue
        t = max(near,0)
        while t < far:
            dt = min(dt0, far-t)
            x = clip(o + t*dir[r], 0, 1)     # handle roundoff at a face
            cell = min(floor(128*x),127)     # per axis
            if bits[cell]: packed.append((r,t,dt,x))
            t = t + dt                       # also advance through an empty cell
    for (r,t,dt,x) in packed:
        sigma, rgb, graph = field_query(x, dir[r], levels, WD, WC, color_mode)
        append (t,dt,sigma,rgb,graph) to groups[r]
    for each r in original ray order:
        C = [0,0,0]; trans = 1; terminated = false
        for t,dt,sigma,rgb,graph in groups[r] sorted by increasing t:
            if trans < epsilon: terminated = true; break
            a = -expm1(-sigma*dt)            # 1-exp(-sigma*dt)
            C += trans*a*rgb
            trans *= exp(-sigma*dt)
        pred[r] = C if terminated else C + trans*bg
        require finite(pred[r]) before returning any frame or training loss
    return pred, graph of pred with each consumed z and its tape

nerf_batch(pixels, training, state):
    require at least one pixel
    if training and state.step mod 16 == 0:
        staged_grid = refresh(state, state.step)
    else: staged_grid = state.grid
    pred, graphs = render(pixels, state.levels, state.WD, state.WC,
                          staged_grid.bits, state.bg, state.color_mode)
    if training:
        loss = sum((pred[r,c]-pixels[r].target[c])^2 for all r,c)/(3*len(pixels))
        update(loss, graphs, state.levels, [state.WD,state.WC])
        commit staged_grid and advance step after a successful update
    return [(pixels[r].key, pred[r]) for each r]  # evaluation scatters to the requested frame
```

For two samples on a ray, each with $\sigma\Delta t=\ln 2$, red then blue, and a white background, the pixel is $(0.75,0.25,0.50)$. Reversing the samples changes it to $(0.50,0.25,0.75)$. An empty ray returns white. If a packed sample is omitted because its cell is empty, its interval contributes zero assumed density. The next occupied sample uses its own local step size, not the distance over the entire gap. During backpropagation a sample's log density affects its own emission weight, the transmission to every later sample, and the color network through the first component of $h$. Each path contributes to the same density-network weights and table entries. No gradient passes through the stored occupancy decision. The pre-sample cutoff and conditional background follow the pinned training compositor. If the last consumed sample alone crosses the cutoff, the residual background is still added. If another sample remains, the tail is dropped. Appendix E.1 describes immediate termination when transmission falls below the cutoff. A dropped tail carries at most that transmission per channel for colors and background in $[0,1]$; unbounded high-dynamic-range (HDR) radiance has no such absolute error bound. The portable path rejects nonfinite exponentials and differentiates the finite exponential normally. The GPU revision clamps exponential color logits to $[-10,10]$ and uses $\exp(\operatorname{clip}(h_0,-15,15))$ as the density backward factor despite its unclamped density forward pass. [Activation functions](https://github.com/NVlabs/instant-ngp/blob/61a4bca385db6b6c9307a57ace6fc7eec3cd92d5/src/testbed_nerf.cu#L207-L248)

### Why a second grid is necessary for the accelerated renderer

The learned tables store **features** and use optimizer gradients. Occupancy stores a conservative, lagged estimate of which regions should receive field queries. A black but opaque object can be occupied. The auxiliary array in Appendix E.2 stores maximum recent sampled **density**, decayed every 16 updates. For the single synthetic grid below, a portable warm start uses all bits true before the first refresh and retains that all-true fallback when a refresh detects no occupied cells. That last fallback is a teaching choice that allows gradients at initialization. Uniform refresh probes can discover regions even when their bits are off. [Paper, App. E.2](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf#page=15)

```text
refresh(state, step):
    # Non-differentiated snapshot. Initially D=0, bits=true, both shaped [128,128,128].
    # This procedure is only for the synthetic, single-grid caller above.
    old = state.grid; cells = all 128^3 integer triples
    if step < 256: candidates = all cells once in random order
    else:
        k = len(cells)/4
        on = [cell for cell in cells if old.bits[cell]]
        candidates = sample_with_replacement(cells,k)
        candidates += sample_with_replacement(on if on nonempty else cells,k)
    D = 0.95 * copy(old.D)
    for cell in candidates:
        x = (cell + uniform_vector_in_half_open_unit_cube())/128
        sigma, _, _, _ = density_query(x, state.levels, state.WD)
        require finite(sigma); D[cell] = max(D[cell], stop_gradient(sigma))
    bits = D > (0.01/(sqrt(3)/1024))
    if no bits true: set all bits true
    return {D, bits}
```

The publication uses up to five $128^3$ grids for larger scenes. Each successive cube doubles its width around $(0.5,0.5,0.5)$. Among grids covering the sample, the marcher selects the finest whose cell side exceeds its step. Away from the camera, the proposed step is $t/256$ clamped between the minimum step and the scene-scaled maximum. The GPU code can advance directly toward the next cell boundary, compact rays into contiguous batches, and stop work behind opaque samples. The readable loop above evaluates all retained samples before compositing, so it gives up some of that speed. At the pinned revision, the GPU refresh measures optical thickness $\sigma\Delta t_{\min}$ and thresholds against the smaller of 0.01 and a grid mean; it also handles unseen cells and pools across cascades. The NeRF base file selects Huber pixel loss and an exponential moving average wrapper, while the paper specifies squared error. Results from the paper do not certify the exact settings of this revision. [Ray traversal and update kernels](https://github.com/NVlabs/instant-ngp/blob/61a4bca385db6b6c9307a57ace6fc7eec3cd92d5/src/testbed_nerf.cu) · [Base configuration](https://github.com/NVlabs/instant-ngp/blob/61a4bca385db6b6c9307a57ace6fc7eec3cd92d5/configs/nerf/base.json)

## Train the tables and decoder together

The following full-precision update spells out the sparse Adam convention of the pinned library with the paper's regularization. $m$, $v$ and $k$ are a first moment, second moment and update count **for each scalar parameter**, initialized to zero. Here $\beta_1=0.9$, $\beta_2=0.99$ and $\epsilon=10^{-15}$. The library places epsilon next to the square root of the uncorrected second moment and corrects the rate. Zero data gradient skips a table scalar even when it has old momentum. Network matrix elements receive the decay term and still advance their clocks. The portable version has no moving-average inference copy. All gradients and optimizer state must support these small values. [Paper, §4](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf#page=6) · [Pinned Adam kernel](https://github.com/NVlabs/tiny-cuda-nn/blob/cb06141d71ddec7c1478c7d4c88099397168306a/include/tiny-cuda-nn/optimizers/adam.h#L48-L123)

```text
update(loss, graphs, levels, matrices):
    # matrices denotes all decoder weight matrices, flattened if given as two stacks.
    # Each z is a separate leaf at the decoder interface. The table adjoint is manual.
    # The calling trainer supplies the current positive group rates and saved m,v,k.
    require finite(loss)
    matrix_grads, z_grads = reverse_gradient(loss, wrt=(matrices, all used z))
    # Empty rays or disconnected parameters get zero data gradient.
    G = zero arrays matching all level tables
    for z,tape in all used encoder calls:
        scatter(tape,z_grads[z],G,levels[0].F)
    candidate = copy(parameters and optimizer state)
    for each scalar i in matrices and tables:
        g = matrix_grads[i] if matrix else G[i]
        require finite(g)
        if table and g == 0: continue
        if matrix: g += 0.000001 * parameter[i]
        m = 0.9*m_old[i] + 0.1*g
        v = 0.99*v_old[i] + 0.01*g*g
        k = k_old[i]+1
        step_size = group_rate[i] * sqrt(1-0.99^k)/(1-0.9^k)
        w = parameter[i] - step_size*m/(sqrt(v)+1e-15)
        candidate[i] = (w,m,v,k)
    require candidate parameters and moments finite, v >= 0, counters valid
    commit candidate as a unit; failure leaves previous parameters and clocks intact
```

The paper reports a peak rate of $10^{-4}$ for SDFs and $10^{-2}$ for the other hash applications. It used $2^{14}$ samples for the online cache and $2^{18}$ otherwise. For NeRF the latter counts **field samples**, not labeled rays. Section 5.4 reduces the hash NeRF rate by a factor of 0.33 after 20,000 steps and every 10,000 thereafter. Under different scene sizes, sampling distributions, architectures or precision, compare rates on actual held-out errors and wall time. The paper stores active parameters in half precision and updates a full-precision master. Saving a resumable portable trainer requires both tables and decoder, level metadata, coordinate transform, observer conventions, sparse moments and clocks, group-rate schedule, update index, sampler and random-generator state, and occupancy state. Stage random draws with the rest of the transaction when a failed step must be replayable. Save the inference averages too if a release wrapper uses them. [Paper, §§4–5.4](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf#page=6)

## What the experiments establish

| Comparison and conditions | Observed result | What it distinguishes |
| --- | --- | --- |
| Figure 2, one scene, 11,000 steps in the authors' NeRF renderer | Frequency plus a 438,000-weight decoder gives 22.90 dB in 12:45. Small hash, roughly 494,000 encoding parameters and 10,000 decoder weights, gives 22.61 dB in 1:48. Increasing $T$ from $2^{14}$ to $2^{19}$ raises the result to 24.58 dB in 1:47. | The small hash fit took 108 seconds against 765 seconds for frequency, giving a speed ratio of about $765/108=7.1$; the figure caption says over eight. The project page lists different times. Both the representation and decoder changed. The two hash panels more directly compare table budgets at fixed steps. [Published Fig. 2](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf#page=3) · [Project page](https://nvlabs.github.io/instant-ngp/) |
| Figures 4–5, three applications, same RTX 3090 | Larger tables often improve quality, but per-level cache pressure reduces throughput. Figure 5 trades $F,L,T$ at roughly fixed $FLT$; $F=2,L=16$ does well across their tasks. The scalar $F=1$ case misses an efficient pairwise half-precision atomic update. | A measured operating point depends on the GPU, lookup distribution and actual allocated rows. The image/NeRF axes report peak signal-to-noise ratio (PSNR); the SDF plots report mean absolute percentage error on a decibel scale. [Figs. 4–5 and §4](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf#page=5) |
| Table 2, eight synthetic scenes, held-out views | Full method reaches 33.176 dB in five minutes; optimized frequency reaches 30.056. It takes roughly 6 versus 30 milliseconds per update. The cited original NeRF and mip-NeRF report 31.005 and 33.090 dB respectively after hours. On Materials the full method records 29.78 versus mip-NeRF's 30.71. | Frequency also benefits from the authors' efficient marcher and implementation. With a fixed sample budget the two encodings produce different occupancies and rays per batch (Table 3). Larger dense matrix work, local parameter updates, sampling and unequal numbers of training steps remain plausible causes. External baselines also differ in renderer and hardware or software conditions. [Table 2 and Apps. D–E](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf#page=10) |
| SDF and online caching | Fig. 7 gives cow intersection-over-union 0.9812 for hash and 0.9777 for the authors' NGLOD comparator; the lizard reverses that order (0.9872 versus 0.9911). Shaded normals reveal grain. Fig. 9 shows sharper shadows but 133 versus 147 frames per second at 1920 by 1080, including online training. | Volume overlap can hide rough normals. In the cache application encoding overhead costs frame time. Neither result implies an unconditional speedup or better geometry. [Figs. 7–9](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf#page=8) |
| Image fit and decoder ablation | Tokyo reaches the cited adaptive coordinate network's 38.59 dB in 2.5 minutes versus 36.9 hours across implementations. In Fig. 11 the learned decoder restores specular detail and reduces visible noise compared with a linear readout after one minute. | The reported image comparison includes fused kernels and a smaller MLP. The microphone crop supports a nonlinear readout on that scene; it does not measure how many collisions the MLP resolves. [§5.1 and Fig. 11](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf#page=7) |

For a discriminating comparison, keep the renderer, rays, sampler seed, color space, loss, GPU and precision fixed. First change table capacity at fixed resolution and decoder. Then cross the encoding choice with decoder width, measuring both quality at equal field-query counts and time to the same held-out error. Replay fixed ray intervals (or a common occupancy grid) to isolate field evaluation; subsequently let each system rebuild occupancy and report the end-to-end result. Record actual sample and ray counts, validation render cost, memory peak, and variance across scenes or seeds. The paper reports no uncertainty interval for the headline eight-scene comparison. These proposed controls have not been run.

## Adapt an existing fit without discarding the scene

First ask whether two coordinates retain the same physical meaning. An atlas with stable coordinates, direct supervision and many repeated queries can use the image or SDF construction. A calibrated multi-view capture can share a 3D field across rays. A new unrelated scene can reuse the code and budget search; its feature rows encode the previous scene. Start new tables and decoder unless a deliberate transfer comparison justifies reusing them. Unordered category identifiers and raw high-dimensional observations do not imply a coordinate metric or meaningful interpolants. Hashing those identifiers cannot supply those missing relationships. Interpolating $2^d$ corners per level also makes a high-dimensional joint grid expensive. Encode a small spatial part and pass meaningful auxiliary variables separately when the task permits it.

The paper's usual $L=16,F=2,N_{\min}=16$ starts from a collision-free coarse grid when $(N_{\min}+1)^d\le T$. It set $N_{\max}$ to half the gigapixel image width, to 2048 times scene size for NeRF and SDF, and to $2^{19}$ for the radiance cache. Choose a finest spacing in physical units that the observations and renderer can resolve. Finer grids add no missing camera views or subpixel supervision. First inspect errors by spatial region, viewing distance and direction. For validation use fresh views in NeRF, reserved positions or sign/normal probes for SDF, and an agreed pixel split or full-image reconstruction measure for a fitted image. Report the distinction. [Paper, Table 1 and §§4–5](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf#page=6)

### Increase table capacity while preserving predictions at conversion

Suppose the fitted field uses exactly the **paper-convention** address function above, unchanged bounds and decoder, and a power-of-two budget $T$. Double it when distant high-error vertices alias and the GPU has memory. A larger hash row $j$ has old row $j\bmod T$ because the same unsigned hash is reduced modulo $2T$ or $T$. If the enlarged level becomes dense, enumerate each real vertex and copy from its old address. This proposed conversion splits ties without a discontinuity at the conversion point. It cannot preserve the optimizer trajectory once gradients go to different descendants. Use the original checkpoint if memory for conversion, validation probes or finite-value checks fail.

```text
double_capacity(old_state):
    require paper coordinate/address convention, common power-of-two T,
            fixed bounds, fixed resolutions, F, decoder and auxiliary order
    new = private copy of old_state; new.T = 2*T
    for l, old in old_state.levels:
        S = old.N+1; n = S^old.d
        new.levels[l].T = 2*T
        if n <= T: continue                # already dense: keep values, moments and clocks
        allocate table[min(n,2*T),F] and zero m,v,k of that shape
        if n <= 2*T:                        # switches from hashed to dense
            for vertex in all tuples in {0,...,S-1}^old.d:
                j = address(new.levels[l],vertex)
                table[j,:] = old.theta[address(old,vertex),:]
        else:                               # remains hashed
            for j = 0 .. 2*T-1: table[j,:] = old.theta[j mod T,:]
        replace new.levels[l].theta and its m,v,k with those new arrays
    # Same schedule step, clocks for unchanged weights, occupancy, sample/RNG state.
    # This caller uses master weights, without averaged inference weights.
    require all parameters and derived arrays finite and every expected shape valid
    require matched dense/hash/boundary probes and full fixed-ray predictions
            agree with old_state within chosen numeric tolerance
    publish new atomically; return new
```

Example: an old hash row 1 holding value 6 becomes rows 1 and 5 at budget eight if the level remains hashed. Both predict 6 there initially. Two samples with equal and opposite gradients previously canceled. If they now reach different rows and the learning rate is positive, the new rows can move apart on the first update. Unchanged levels and matrices keep their moments. Resetting moments and clocks at split levels avoids assigning a collision's mixed history to each descendant. Use a control that resets the same old levels without growing them to distinguish optimizer restart from capacity. If the runtime maintains averaged inference parameters, apply the same row mapping to that copy or explicitly initialize and validate a new inference snapshot. Binary GPU checkpoints need a separate mapping and boundary test for their own layout.

### Add a finer level when the existing intervals are too wide

Changing $N_{\max}$ in the geometric formula with fixed $L$ moves intermediate grids too. Blindly copying their weights then attaches values to different locations. Instead, preserve every old interval count, append a new finer grid and extend only the first decoder matrix that consumes the encoding. This is a separate proposed route when residual maps show localized fine detail that the observations resolve. Its fitted sequence need not match the original geometric schedule. For NeRF only the density decoder consumes the position encoding. Keep the entire color decoder. Direct point decoders can have auxiliary columns after the original features.

```text
append_finer(old_state, Nextra):
    require Nextra > max(existing interval counts), paper convention, unchanged scene
    new = private copy of old_state
    # Generate the new table with an independent recorded initialization seed.
    # No call here consumes a random number from the training sampler.
    new.levels.append(make_levels(d,1,F,T,Nextra,Nextra)[0])
    initialize all new table m,v,k to zero
    W = first matrix of density network for NeRF or direct point decoder otherwise
    j = old number of spatial columns (number_of_old_levels * F)
    replace W in new with concat_columns(W[:,:j], zeros(W.rows,F), W[:,j:])
    apply that column insertion, with zeros, to the matrix moments and step counters
    preserve all other weights, clocks, occupancy, sampling state and rate schedule
    require new arrays finite and dimensions valid; compare old/new predictions
            on fixed point/ray probes (including auxiliary inputs and boundary cases)
    publish only on success; return new
    # On later calls encode concatenates the appended random features before xi.
    # Train with the ordinary point_batch or nerf_batch and update.
```

Zero incoming columns leave the preactivation unchanged for every coordinate at conversion. The new table's independent small values break symmetry. On the first step the zero columns can receive a gradient equal to the downstream derivative times those features. The new rows receive zero through those columns until a column acquires a nonzero value. If the sampled rows, loss gradients or hidden activations make every such product zero, the new path stays inactive. Inspect the derivative of the added columns and their subsequent norm. Preserving old weights alone would also fail if the consumer normalized across the enlarged feature vector; this construction contains no such normalization. Removing a level only preserves the field if its contribution is zero or has been absorbed exactly by retained inputs.

**Rate and budget.** Resume an unchanged-schedule control from the same checkpoint. For the split or appended state, first use the control's positive rate for retained groups and test the same rate for changed groups; compare on an equal number of labeled points/rays and record wall time. If a mature schedule has decayed too far for changed groups to move, bracket rates around the original task peak using short, equal update budgets and identical sample streams. Select using held-out error and the relative update size on frequently and rarely visited rows. If early errors spike, lower the new-group peak or ramp it linearly over a measured interval until updates stabilize. Set the later decay and run length by validation improvement per unit time, keeping retained-group settings fixed during this diagnostic. Give all candidates the same tuning budget; report immediate preservation, unchanged-recipe continuation and the tuned result separately. Stop if the unchanged or reset-only controls explain the improvement, or if texture gains do not meet the application's memory, latency or flicker limits.

## Operational limits and closest alternatives

Tables need $F\sum_l\min(T,(N_l+1)^d)$ learned scalars in the portable variant. For $B$ spatial evaluations the forward pass visits at most $BL2^d$ rows and combines $F$ channels per visit. The backward pass adds weighted gradients to those rows. Parallel contention, cache locality and memory bandwidth affect time, and a dense optimizer kernel can still scan all allocated scalars to test whether their gradients are zero. The paper's mixed-precision model includes master parameters and optimizer moments in addition to inference values. Validation and inference still pay all lookups, decoder calls and, for NeRF, every retained sample plus the occupancy traversal. Shrinking the MLP shifts some cost to memory traffic. Training-camera storage, ray buffers, activations and the separate $128^3$ occupancy arrays also matter. The reference update's private full copy is an explicit correctness choice, with additional peak memory.

| Observed failure | Decision and discriminating check |
| --- | --- |
| Thin geometry disappears completely | Render identical rays through the frozen field twice. First enable skipping under its stored occupancy mask. Then treat every cell as occupied while keeping the ray step fixed. Vary the step separately. False-negative occupancy removes supervision as well as samples. Increasing table capacity cannot teach a surface the renderer never visits. |
| Fine SDF normals show grain | Separate collisions from insufficient resolution with the capacity split and the appended-level control. Check held-out signed distance **and** normals under grazing light. If a reference mesh is available and near-surface queries suffice, compare a geometry-aware octree at matched memory. |
| A camera zoom produces flicker | Point samples contain no pixel footprint. Multiresolution storage alone cannot prefilter them. A later method, Zip-NeRF, averages grid features at six frustum samples and handles scale explicitly. Compare motion and multi-scale views at matched render time before taking on that separate renderer. [Zip-NeRF](https://jonbarron.info/zipnerf/) |
| Appearance changes strongly with view | Evaluate direction-dependent error on held-out angles. Hold position tables fixed and increase color-network capacity before adding more spatial rows. Figure 10 sweeps width/depth on Lego; Materials in Table 2 is a reason to test this diagnosis elsewhere. [Paper, Fig. 10 and Table 2](https://nvlabs.github.io/instant-ngp/assets/mueller2022instant.pdf#page=9) |

Appendix A's inexpensive smoothstep option replaces each interpolation fraction $f$ by $f^2(3-2f)$ before multiplying corner factors and offsets levels to avoid aligned stationary points. Within each level this gives a smoother encoding with the same corner count. A rectified decoder may still introduce kinks. The authors report poorer reconstruction with smoother interpolation and use ordinary linear interpolation for results. A learned hash, a general-purpose generator over unordered table rows, full cascaded traversal, GPU kernel scheduling, triangle tracing and the preliminary cloud experiment in Figure 13 are outside the reconstruction here. The first two are research directions; the others add application or hardware machinery without changing the learned coordinate encoding. The preliminary cloud model uses path-tracing supervision and a different demonstration budget. It supplies no extra NeRF benchmark.

## Review boundary

The numerical examples trace equations and data flow by hand. This study did not train a scene, load a binary checkpoint, benchmark GPU kernels or test the proposed capacity and resolution conversions.
