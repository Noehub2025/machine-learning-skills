# DUSt3R reconstructs two images in one camera frame

Dense and Unconstrained Stereo 3D Reconstruction (DUSt3R) uses a pointmap to give each image pixel a position in three-dimensional space. It predicts two such maps from a pair of photographs. Both use the first camera's axes and origin, so two pixels that see the same physical point should predict the same coordinates. This makes the raw maps useful even before fitting a camera model. For a collection of images, a second procedure fits one camera and depth map per image to the overlapping pair predictions. Physical scale still needs an external measurement or a learned metric prior. [Paper, §§3.1–3.4](https://arxiv.org/html/2312.14132v3#S3)

Consider a keyboard photographed from two angles in an office. Its pixels have different positions in the two image grids. A point predicted for a key in the second photograph can be compared directly with every point predicted for the first. Its third coordinate, however, measures depth along the *first* camera's optical axis. Reading this coordinate as the second camera's depth gives the wrong answer as soon as the cameras translate along or rotate about an appropriate axis.

## What changed and where it helps

Classical structure from motion matches features, solves for cameras and triangulates points. Multi-view stereo then densifies geometry using calibrated cameras. A bad initial match or a weak baseline can leave little evidence for later stages. CroCo v2 learned features by completing masked patches using another view and transferred them to stereo matching and optical flow. DUSt3R inherits its pretrained transformer and cross-view attention. Scene-coordinate regression already associated pixels with 3D locations in visual localization. DUSt3R trains separate readouts on both views, in a common frame, using supervised scene coordinates. The predicted points can extend beyond the overlap. Their agreement there depends on what the network learned about shapes, viewpoint and appearance. An image can support several plausible shapes. [Paper, §§2–3 and Appendix C](https://arxiv.org/html/2312.14132v3#S2) · [CroCo v2](https://arxiv.org/abs/2211.10408)

Figure 2 ties the weights of the encoders and draws a two-way connection between the decoders. The red and blue clouds land in the same axes. Figure 3 puts a raw pair at left and an aligned multi-view example at right. Figures 4–8 show the geometry the pair predictor can propose under changing focal lengths and nearly opposite views. Appendix B describes confidence filtering and sky removal for display. Figure 9 shows four kitchen images and a joint reconstruction with partial surfaces. These images have no numerical error scale. Visual reading of all nine figures and eight tables

## Form training examples with the right camera and pixel labels

Use an ordered pair of images of a static scene. Each valid label needs depth measured along the camera's optical axis, intrinsics mapping rays to pixels and a relative pose. If the dataset supplies distances along *unit rays*, convert them to optical-axis depth before this calculation. One rigid transform cannot explain people or objects moving independently between exposures.

The paper sampled equally from eight datasets during each epoch. The approximate pair pool in thousands was Habitat 1,000, CO3Dv2 941, ScanNet++ 224, ARKitScenes 2,040, StaticThings3D 337, MegaDepth 1,761, BlendedMVS 1,062 and Waymo 1,100. Their sum is 8.465 million. The authors used retrieval and matching to verify pairs where the datasets supplied no pair list. These counts describe available pairs. Sampling proportional to them would give ARKitScenes about nine times the exposure of ScanNet++. [Paper, §4 and Appendix F, Tables 7–8](https://arxiv.org/html/2312.14132v3)

Inputs are RGB images and stable image IDs. Training additionally needs optical-axis depths, validity maps, intrinsics $K$ and camera-to-world rigid transforms $T$. Here “original” means the full-resolution, orientation-corrected image. Express any supplied calibration in that raster. Decode orientation once at the input boundary. If an image came with a rotated raster, first orient its RGB and reconcile any accompanying labels and calibration, or reject inconsistent auxiliary inputs; retain the distinct encoded-raster transform if output in file coordinates is needed. Pixel $p=(u,v)$ indexes array row $v$, column $u$. Homogeneous transforms act on column vectors. $A$ maps original pixel coordinates to processed coordinates and includes the chosen resampler's pixel-center offset. The same geometry must be used for image, depth and $K$. In the pseudocode, rigid transforms on 3-vectors implicitly append and remove the homogeneous coordinate.

```text
prepare_pair(a, b, size, training):
    for i in [a,b]:
        require orientation-corrected full-resolution RGB; assign or retain its stable image ID
        if training:
            require matching depth, validity, intrinsics and pose with consistent orientation
            choose a crop centered on the calibrated principal point and the batch aspect ratio
            resize and crop RGB and depth together; sample depth and its mask with nearest neighbors
            color-jitter only RGB
        else:
            at 512, resize RGB preserving aspect ratio to long edge 512;
            center-crop to patch multiples (released loader uses 4:3 for square inputs by default)
            at 224, resize short edge to 224 and center-crop a 224 square
        save actual original-to-processed transform A[i], image ID and true height/width
        I[i] = 2 * RGB_in_0_to_1 - 1
        if training:
            Kprocessed = A[i] @ K[i]
            for each processed pixel (u,v):
                valid = resampled_validity[v,u] AND isfinite(depth[v,u]) AND depth[v,u] > 0
                if valid:
                    local = depth[v,u] * inverse(Kprocessed) @ [u,v,1]
                    world[i,v,u] = T[i](local)
                    valid = all coordinates of world[i,v,u] are finite
                mask[i,v,u] = valid
    if training:
        for (first,second) in [(a,b),(b,a)]:
            slots = []
            for i in [first,second]:
                target = inverse(T[first])(world[i]) only at valid pixels of mask[i]
                append (id=i, image=I[i], mask=mask[i], target=target, pixel_map=A[i]) to slots
            emit row(slots[1],slots[2])                  # one-based slots, ordered by role
    else:
        return processed view records containing original ID, I, A and true shape
```

If $T_b$ translates the camera center by two units along world $z$, $T_a$ is identity, and the central pixel in $b$ has depth three, the label on grid $b$ is $(0,0,5)$ for order $(a,b)$ and $(0,0,3)$ for order $(b,a)$. Reversing tensor order alone cannot generate the second target. Use one augmentation per captured view for the two orders. The release constructs world points during loading and transforms both through the inverse of the first pose inside its loss. Dataset base and loss sources

## Predict the maps

The documented large configuration uses $16\times16$ patches, a 24-layer encoder of width 1,024 with 16 attention heads, and 12 layers per decoder stream, width 768 with 12 heads. Two-dimensional rotary positional embeddings (RoPE) use base 100 for this configuration. The feed-forward layers expand the channel width fourfold, use a Gaussian error linear unit (GELU) and project back to the input width. Both directions of an image pair may reuse encoder outputs. The decoders still run twice because the first-view role changes. The two decoder block stacks can start from the same CroCo weights and then learn independently. The input projection into the decoder and final decoder normalization are shared in the release. Author model and CroCo decoder

Inputs are two processed RGB views from one ordered pair and parameters of one shared encoder, two decoder stacks and two heads. Height and width are divisible by 16. Standard multi-head attention projects queries, keys and values, applies two-dimensional rotary positions to queries and keys, forms scaled dot products, normalizes over key positions and mixes values. Each normalization and projection uses its own learned parameters unless explicitly shared. Spatial operation names describe ordinary convolutions, transposed convolutions, interpolation and elementwise nonlinearities. RCU is defined below. Return pixel maps in original view order on each processed grid.

```text
pair(first, second, head):
    for s in [1,2]:
        image[s] = processed RGB of [first,second][s]      # slots are one-based here
        g[s] = flatten_row_major(shared_stride16_patch_convolution(image[s]))
        pos[s] = matching two-dimensional patch positions
        repeat 24 encoder blocks with shared weights across slots:
            g[s] += self_attention(layer_norm(g[s]), pos[s])
            g[s] += feedforward(layer_norm(g[s]))
        tap[s,0] = shared_encoder_final_norm(g[s])
        g[s] = shared_decoder_projection(tap[s,0])
    for k = 1..12:
        old = (g[1],g[2])                               # immutable until both branches finish
        for s in [1,2] using its own block at layer k:
            h = old[s] + self_attention(norm1(old[s]), pos[s])
            mem = memory_norm(old[3-s])
            h += cross_attention(norm2(h), mem, mem, pos[s], pos[3-s])
            g_next[s] = h + feedforward(norm3(h))
        g = g_next
        for s in [1,2]: tap[s,k] = g[s]
    for s in [1,2]:
        tap[s,12] = shared_decoder_final_norm(tap[s,12])
        if head == linear:
            in each patch linearly project tap[s,12] to 4*16*16 scalars
            channel c, local pixel (y,x) uses projection index (c*16+y)*16+x
            scatter four channels to the corresponding image pixels to form raw
        else:                                            # Dense Prediction Transformer (DPT)
            regrid taps [0,6,9,12] to their own patch grids in that order
            project with 1x1 convolutions to widths [96,192,384,768], respectively
            resample with transposed convolutions (kernel=stride=4 and 2), identity,
                and a 3x3 convolution (stride 2, padding 1), respectively
            apply separate 3x3 convolutions to give four maps L[0..3] of width 256
            RCU(x) = x + conv3(ReLU(conv3(ReLU(x))))   # different weights in each call site
            up(x) = conv1(bilinear_upsample_2x(RCU(x),align_corners=true))
            path = crop_to_shape(up(L[3]), L[2])       # trim trailing row/column if needed
            for j in [2,1,0]: path = up(path + RCU(L[j]))
            h = conv3(path,256->128); h = bilinear_upsample_2x(h,align_corners=true)
            raw = conv1(ReLU(conv3(h,128->128)),128->4)
        for pixel p:
            z = raw[p,0:3]; r = Euclidean_norm(z)
            X[s,p] = z * expm1(r) / max(r,1e-8)
            C[s,p] = 1 + exp(raw[p,3])
    return (first, X[1], C[1]), (second, X[2], C[2]), (tap[1,12],tap[2,12])
```

The final token taps are exposed here for the adaptation below. The author's public forward call returns just the pixel maps. The four-channel transform scales the *radius* of a signed vector. The $z$ coordinate of a point can be negative. For a zero vector the result is zero, and a zero confidence logit maps to two. A point at pixel $(x,y)=(15,0)$ belongs to the first patch while $(16,0)$ takes a different token. Treating the projected channels as a single low-resolution image would erase this distinction. For the 512 setup, retain true portrait/landscape shapes with each output when grouping images for batching. Linear head, DPT head and postprocessing

## Learn shape and confidence together

For one ordered pair, calculate the mean Euclidean radius $z$ of *all valid predicted points in both maps*, measured from camera one. Separately calculate $\bar z$ from the targets on the same masks. Neither scale uses confidence. The per-pixel error is $e=\|X/z-\bar X/\bar z\|_2$. The paper sums $Ce-\alpha\log C$ over valid pixels. For fixed $e>0$, the unconstrained optimum is $C=\alpha/e$. When this falls below one, the constrained infimum is at the lower limit. For zero error there is no finite optimum for confidence in isolation. This score expresses a model-dependent error tradeoff. It has no interpretation as a probability of a correct match. [Paper, Eqs. 2–4](https://arxiv.org/html/2312.14132v3#S3.SS2)

Inputs are ordered training rows from the first block, each with two views, masks and targets; $\alpha=0.2$ in the released training command. Implement the release's two batch-wide side means. This example uses one process and no gradient accumulation. The caller may resample an empty batch as a tutorial safeguard.

```text
train_step(rows, state):
    S,N = zero counters indexed by slot 1 or 2
    for row in rows:
        X,C = take ordered pixel maps from pair(row.slot[1],row.slot[2],state.head)
        for s in [1,2]: target[s],valid[s] = row.slot[s].target, row.slot[s].mask
        count = number of valid pixels across both slots of this row
        if count == 0: continue
        z  = max(sum(norm(X[s,p])      over valid (s,p)) / (count+1e-8), 1e-8)
        zb = max(sum(norm(target[s,p]) over valid (s,p)) / (count+1e-8), 1e-8)
        for each valid (s,p):
            e = norm(X[s,p]/z - target[s,p]/zb)
            S[s] += C[s,p]*e - alpha*log(C[s,p])
            N[s] += 1
    if sum(N) == 0: return no_update
    loss = sum(S[s]/N[s] for nonempty slots)
    clear gradients; backpropagate loss including gradients through predicted z
    verify finite loss and gradients before stepping; otherwise discard this update
    advance AdamW on trainable parameters using this update's scheduled rate
    return updated state and detached loss
```

For one pair with predicted radii $(1,1)$ in the first image and $4$ in the second, the normalization is $2$. The first two lengths after normalization are $0.5$, the third is $2$. Per-image normalization would make all three one and destroy information about how the two surfaces compare. For fixed side means of 1 and 3 over respectively two and one valid pixels, the released loss is $1+3=4$, whereas pooling pixels would give $5/3$. When counting the derivative of a point, include its effect on the denominator used by *other* points. Above the numerical floor, scaling all predictions uniformly leaves the normalized error unchanged. Repeated gradient accumulation of local means can weight rows differently from pooling all valid pixels into one large batch. Regr3D, ConfLoss and normalization source

The published recipe used Adam with decoupled weight decay (AdamW), peak learning rate $10^{-4}$, weight decay $0.05$, momentum coefficients $(0.9,0.95)$ and cosine decay in all three stages. The release exempts biases and normalization parameters from decay. Each stage of the published schedule starts from the preceding network, with CroCo v2 initializing the first. Initialize matching backbone tensors, duplicate the CroCo decoder blocks if the second stack is absent and initialize unmatched output layers with their ordinary module initializers. On conversion from linear to DPT, retain the backbone and initialize the two DPT readouts. This transition changes the function even before an update. The released commands pass weights to a new run, constructing a fresh optimizer; resuming an interrupted stage instead requires its optimizer moments, schedule position and any precision-scaler state. [Appendix F, Table 7](https://arxiv.org/html/2312.14132v3)

| Table 7 stage | Pairs per epoch | Batch | Epochs / warmup | Input and head |
| --- | ---: | ---: | ---: | --- |
| 1 | 700,000 | 128 | 50 / 10 | $224\times224$, linear |
| 2 | 70,000 | 64 | 100 / 20 | Long edge 512, linear |
| 3 | 70,000 | 64 | 90 / 15 | Long edge 512, DPT |

The short edges at 512 are 384, 336, 288, 256 and 160 pixels, chosen at batch level. Table 7 implies 48.3 million source-pair draws across the stages before interpreting the two input orders. The public README's full commands request eight 100,000- or 10,000-draw sources per epoch and 100 epochs in the first stage. They name an internal unreleased dataset in the eight-way mix where Table 8 lists Waymo among the eight. Both records are available, but their equivalence and the private data content cannot be established. Keep the small public demonstration recipe separate again. [Full training commands](https://github.com/naver/dust3r/blob/4c24a6ebf04809f2cfe59915e51779c8984aaa40/README.md#our-hyperparameters)

## Read depth, matches and cameras from one pair

Calling the network on $(A,A)$ provides monocular relative depth $X^{A,A}_z$. Calling it on $(A,B)$ provides a cloud and dense correspondences without fitting a camera. A pinhole camera can subsequently be fitted to those points. With square pixels and a known principal point $c$, write $q=(x/z,y/z)$ and $u=p-c$. The best focal length in pixels approximately satisfies $u=fq$. Section 3.3 minimizes the sum of confidence-weighted two-dimensional residual lengths. The release's spanning-tree focal initializer omits confidence and runs ten iteratively reweighted least-squares updates. Both versions use the same update below. Pass the confidence map for the paper objective and a constant weight of one for the unweighted fit.

Inputs are same-frame pointmaps from one ordered pair, confidences on their own grids, camera calibrations if known, and optional reference world points keyed by database pixel. Euclidean nearest neighbor means exact minimum over the supplied set; break ties by the lowest original row-major pixel index. Perspective-n-point (PnP) with random sample consensus (RANSAC) fits a perspective camera from 3D to 2D correspondences by random sampling and inlier scoring. Use a calibrated solver with the indicated pixel convention. The estimate uses square pixels, zero skew and a centered principal point. All spatial coordinates below use the processed grid unless mapped back explicitly. The shorthand pair(a,b) selects the checkpoint’s head; each ordered slot exposes its ID, X, C and optional tokens. For distinct images, ab[a] below denotes the slot carrying ID a; for repeated-image monocular inference, read slot one explicitly. The centered principal point is (width/2,height/2). For a relative pose, K_b(f_b) uses this center and the same focal on both axes.

```text
focal(own_grid_points, c, weight):
    select finite points with nonzero z and finite positive weight
    q = xy/z; u = grid_xy - c
    solve(w) = sum(w * dot(q,u)) / sum(w * dot(q,q))
    if sum(weight * dot(q,q)) is zero or nonfinite: return unavailable
    f = solve(weight)
    repeat 10 times:
        w = weight / max(norm(u-f*q) per pixel,1e-8)
        f = solve(w)
    return f if finite and positive else unavailable

mutual(XA, allowedA, XB, allowedB):
    A = row-major (original grid pixel, point) pairs in allowedA with finite XA
    B = same for allowedB and XB; if either is empty: return []
    for i in A: forward[i] = argmin_j in B norm(XA[i]-XB[j])
    for j in B: backward[j] = argmin_i in A norm(XB[j]-XA[i])
    return [(i,forward[i]) for i in A if backward[forward[i]] == i]

two_views(a,b):
    ab = pair(a,b); ba = pair(b,a)                 # each order has its own scale and frame
    f_a = focal(ab[a].X,center_of_a,1); f_b = focal(ba[b].X,center_of_b,1)
    # choose order a,b here; choosing the more confident order is the PairViewer alternative
    pairs = mutual(ab[a].X,ab[a].C >= 3,ab[b].X,ab[b].C >= 3)
    P = finite (ab[b].X[p],p) from grid b with ab[b].C >= 3
    if f_b available and at least 4 suitable P: fit a-to-b = PnP-RANSAC(P,K_b(f_b))
    if the fit was attempted and succeeds:
        T_a = identity; T_b = inverse(a-to-b)
        depths = (ab[a].X.z, (a-to-b applied to ab[b].X).z)
    else: keep first depth ab[a].X.z; mark relative pose and common-scale second depth unavailable
    return ab's two raw maps, confidences, pairs, focals, pose/depth results with their status

locate(query, retrieved_database, known_original_query_K):
    correspondences = []
    for db in retrieved_database:
        pred = pair(query,db)
        for (p,q) in mutual(pred[query].X, pred[query].C >= 3,
                              pred[db].X, pred[db].C >= 3 AND has_world_label[db]):
            correspondences.append((world_label[db,q], inverse(A[query])(p)))
    if insufficient nondegenerate correspondences: return unavailable
    fit world-to-query with PnP-RANSAC using original query K and its distortion convention
    return inverse(successful fit) as query-to-world, or unavailable
```

Consider two passing points on grid $A$ with coordinates $(0,0,2)$ and $(0.1,0,2)$, and one on grid $B$ at $(0.02,0,2)$. Both $A$ pixels pick the same $B$ pixel. Only the first survives the return trip. Localization uses the *database's known world coordinate* at that pixel. Feeding the predicted $B$ point into the absolute solver would keep the result in the unknown pair frame. The release applies half-pixel offsets around the resize transform for conversion between its pixel conventions. Real-scale localization needs a world map. Pairwise relative translation inherits the selected order's arbitrary scale. For two equal rays with $q=(1/2,0)$ and centered pixel offset $(100,0)$, focal recovery yields 200 pixels independently of the scale of the 3D points. [Paper, §3.3 and Appendix E](https://arxiv.org/html/2312.14132v3#S3.SS3)

The paper also considers aligning predictions of the *same pixel grid* obtained in opposite orders, using a weighted rigid transform with free scale. This can use the similarity fit below. It is sensitive to points that disagree across orders. For example, pair points on grid $a$ in the order $(a,b)$ with points on grid $a$ in $(b,a)$ at identical pixel indices. Weight each pair by the product of its two confidence scores. FitSim maps coordinates from camera $a$ to camera $b$ as $sRx+t$; the translation $t$ is in the destination prediction’s units. For a depth-only benchmark with several predictions of the same image, §4.4 first aligns their scales and confidence-averages them. The authors do not specify a full scale-fitting rule there. A reproducible alternative is the camera-constrained global fit below. A per-image median ratio to *ground truth* belongs only to benchmark scoring.

## Build one scene from many ordered pairs

A raw map $X_{v,e}$ is indexed by pixels in image $v$, expressed in the first camera of edge $e$, in units private to that edge. Every incident edge contributes another estimate on the *same* pixel grid of $v$. This gives a way to compare two edge predictions with thousands of fixed associations and no pixel search. Introduce one similarity transform per edge and one world pointmap $Y_v$ per image. Equation 5 sums $C_{v,e,p}\|Y_{v,p}-s_e(R_e X_{v,e,p}+t_e)\|_2$. Both sides of an edge use exactly the same transform. The constraint $\prod_e s_e=1$ prevents the zero-size solution. Relative translations, distances and the whole scene still need a choice of coordinate frame and length unit.

The pinhole form represents $Y_v$ using positive per-pixel depth, one focal and one camera-to-world pose. This makes the output useful to a renderer or camera pipeline. The release defaults to fixed image-center principal points, an independent focal for every view, log confidence and a geometric mean edge scale of 0.5. It divides each ordered slot's accumulated residuals by that slot's total *real* pixel area over all edges. Filtering a cloud for display occurs after fitting. [Paper, §3.4](https://arxiv.org/html/2312.14132v3#S3.SS4)

### Initialize the scene using shared image grids

Inputs are finite ordered predictions indexed by (edge ID, view ID, pixel) on a connected graph. Build both image orders in this tutorial. FitSim uses a weighted squared-error *initializer*; the refinement below uses unsquared distances. A stable edge ID breaks equal-score ties in this tutorial. PnP uses only pixels of its own target image. Work in a temporary world frame until gauge normalization.

```text
FitSim(X,Y,w):                                   # paired same-grid observations, seeks Y=s R X + t
    keep finite pairs with positive w; if none remain: return failure
    divide weights by their sum
    mx=sum(w*X); my=sum(w*Y); A=X-mx; B=Y-my
    U,d,Vt = svd(sum(w * outer(B,A)))
    require nonzero weight, at least two independent centered directions and positive variance
    J=diag(1,1,sign(det(U@Vt))); R=U@J@Vt
    s=sum(d*diagonal(J))/sum(w*dot(A,A)); t=my-s*R@mx
    if s<=0 or any output invalid: return failure
    return (s,R,t) mapping x to s*R@x+t

initialize(E):
    score[e] = mean(C[first,e])*mean(C[second,e]) for each ordered edge
    construct a maximum spanning tree by adding edges from highest score down
        whenever they connect different components (reverse directions compete)
    if all views are not reached: return separate components or report insufficient links
    root = highest-score selected edge (a,b)
    W[a],W[b] = both root maps; camera[a]=identity
    while an unplaced view remains:
        e=(i,j) = highest-score tree edge with exactly one placed endpoint k
        l = its unplaced endpoint
        s,R,t = FitSim(X[k,e],W[k],C[k,e]); if failed: return failure
        W[l] = s*R@X[l,e]+t
        if camera[i] unset: camera[i]=(R,t)      # e's original first camera is at its origin
    for each v:
        if v has no retained outgoing edge: return failure
        e_star=highest-score retained edge starting at v, with stable edge-ID tie-break
        f[v]=focal(X[v,e_star],(width[v]/2,height[v]/2),1)
        if f[v] unavailable: return failure
        if camera[v] unset:
            mask = pixelwise_max_of_incident_confidences[v] > 3
            estimate world-to-v by PnP-RANSAC using W[v], own pixel coordinates,
                mask and f[v]; invert accepted fit for camera[v]
        if a required camera or focal cannot be estimated: return failure
    for every ordered e=(i,j), including edges outside the tree:
        s[e],R[e],t[e] = FitSim(X[i,e],W[i],C[i,e]); require success
    g = 0.5 / geometric_mean(s)
    for v: W[v] *= g; camera[v].translation *= g
    for v: D[v] = z of inverse(camera[v])(W[v])
    for each v: replace nonfinite or nonpositive entries in D[v] by its median finite positive entry
        fail if none exists; preserve a mask of filled entries for diagnostics
    for e: ell[e]=log(s[e]); u[e]=t[e]/s[e]     # before common normalization, no extra g
    return cameras, focals, logD=elementwise_log(D), edge rotations R, edge translations u, edge logs ell
```

The initializer follows the release's confidence spanning-tree and all-edge fit with two deliberate simplifications. It chooses the strongest own-frame focal source for every image; the release can keep the first focal assigned during the tree traversal. For a missing pose the release tries several focal candidates only when no focal is available. With a known focal it tries that single value. A remaining missing pose can fall back to identity. Here a failed pose is reported. For unsupported initial depth the implementation can convert undefined log depths to finite placeholders. One conservative option is to require at least one valid depth in a view and fill invalid values with that view's median positive depth **for initialization only**, marking them separately for diagnostics. A disconnected graph has one independent frame per component. Arbitrarily joining them can yield an attractive but meaningless cloud. [Spanning-tree initialization and PnP](https://github.com/naver/dust3r/blob/4c24a6ebf04809f2cfe59915e51779c8984aaa40/dust3r/cloud_opt/init_im_poses.py)

### Refine all selected edges and read back the result

Inputs are frozen predictions, a connected scene returned by initialization, the original image IDs and true image grids. In this tutorial give each image and each edge a unit-quaternion rotation (normalize on evaluation), use direct translations, log depths and log focal lengths. At initialization logF is the log of the fitted focal; unit quaternions represent the fitted proper rotations. The released solver scales its log-focal parameter by 20 and represents translations through a signed logarithm, which changes Adam's step sizes. Keep the original parameterization when reproducing its trajectory. All recalculations below use the *current* trainable state.

```text
scene_geometry(state):
    for each image v, pixel p=(x,y):
        D[v,p]=exp(logD[v,p]); f[v]=exp(logF[v]); c=(width[v]/2,height[v]/2)
        Xlocal = D[v,p] * [(x-c.x)/f[v], (y-c.y)/f[v], 1]
        Y[v,p] = camR[v] @ Xlocal + camT[v]
    return D,f,Y

fit_collection(images, candidate_pairs):
    for each candidate unordered pair (from retrieval or exhaustive enumeration), evaluate both orders
    keep all candidates or apply a declared overlap-score cutoff, retaining the edge IDs
    E = retained directed predictions from pair(); keep grid, source ID and RGB of each endpoint
    require one connected component with >=2 images; run initialize(E); propagate failure
    detach all X,C; set a fresh Adam state for this scene's camera and edge parameters
    for k = 0..299:
        D,f,Y = scene_geometry(state)
        s[e]=0.5*exp(ell[e]-mean_over_all_edges(ell)) for every e
        S=[0,0]; area=[0,0]
        for each e=(a,b):
            for slot,v in enumerate([a,b]):
                for each real pixel p of v:
                    Z = s[e]*(R[e] @ X[v,e,p] + u[e])
                    S[slot] += log(C[v,e,p])*norm(Y[v,p]-Z)
                    area[slot] += 1
        L=S[0]/area[0]+S[1]/area[1]
        propose Adam step on logD, logF, camera rotations/translations and R,u,ell
            using grad(L), betas (0.9,0.9), cosine rate from 0.01 toward 1e-6 at k/300
        if proposal has invalid parameters, rotations, scales or derived geometry:
            discard proposed parameters and moments; stop and flag partial optimization
        otherwise commit proposed parameters and moments
    D,f,Y = scene_geometry(accepted_state)        # recompute after final update
    for each original view v:
        K[v] has (f[v],f[v]) and centered principal point
        confidence[v,p] = maximum raw incident confidence for this pixel
        deliver ID, RGB, K, camera-to-world, D, Y, confidence, original pixel transform A
        for visible cloud: emit (Y[v,p],RGB[v,p],v,p) where confidence[v,p] > threshold
    return per-view records and colored cloud in the single reconstructed scene frame
```

This solver uses the fully specified tutorial parameterization above. Map the initialization's $\log s_e$ to $\ell_e$, its camera translations to the view parameters, and its positive focal to $\log f_v$. The release's learning-rate defaults are starting settings for this version of the pseudocode. Finite-state rejection is a tutorial guard; abort and report the last valid state if it fails. The caller may re-express the result in a chosen camera's coordinates by applying its inverse rigid pose to **all** world points and camera poses. For a scalar example let two fitted edge scales before normalization be 1 and 4. Their adjusted values are 0.25 and 1; the ratio is four and the geometric mean is 0.5. If the shared pixel's two transformed locations differ by one unit, they both act on the same $Y_{v,p}$. Separate copies per edge could fit each perfectly while leaving no single scene.

All-pairs processing grows to $N(N-1)$ directed pair evaluations. The paper describes 45 unordered pairs for ten frames. The README example explicitly evaluates both orders. The edge cache stores two 3D maps and two confidence maps per directed edge, and each refinement step visits their pixels. Image-depth state grows with the sum of the image areas. The pair network stays frozen during this optimization; there is no need to save decoder activations across all edges. The paper reports approximately 40 ms for one pair on an H100 accelerator. Table 3 reports 0.13 s for a particular 512 depth evaluation; neither number covers an arbitrary collection end to end. Restrict candidate pairs when the cache or pair evaluations dominate, and check connectivity after filtering. [Paper, §§3.4, 4.2 and Table 3](https://arxiv.org/html/2312.14132v3)

## What the experiments change about a deployment choice

| Decision | Observation and interpretation |
| --- | --- |
| Choose a pose readout | On ten random images, CO3Dv2 global alignment scored 96.2% relative rotation accuracy at $15^\circ$ versus 94.3% with PnP. Translation-direction accuracy at $15^\circ$ was 86.8% versus 88.4%, and mean average accuracy to $30^\circ$ was 76.7 versus 77.2. On RealEstate10K the last measure favored alignment, 67.7 versus 61.2. This is a dataset-dependent tradeoff for the same 512 model. No RealEstate10K data entered DUSt3R training. Appendix D reports a small CO3Dv2 training subset and some approximate borrowed baselines. |
| Choose resolution for relative depth | Table 3 averages five sets after ground-truth median scaling. The ScanNet column includes an in-domain contribution because scenes from the ScanNet training split were included through Habitat (§4.4). Mean absolute relative error (percent) goes 9.37 for 224 without CroCo, 6.85 for pretrained 224, then 4.73 for 512. The fraction within a ratio of 1.03 rises from 40.39% to 54.59% to 64.52%. DTU moves the other way from pretrained 224 to 512, 2.76 to 3.52 relative error. An operating point should match the scene distribution. |
| Use the monocular fallback | With duplicate input, Table 2 reports 6.50% absolute relative error and 94.09% within a ratio of 1.25 on NYU Depth v2 for the zero-shot 512 model. SlowTv reports 11.59% and 87.23% there but beats DUSt3R on DDAD relative error, 12.63% versus 13.88%. The duplicate image adds no stereo observation. |
| Estimate a query's world position | With known query intrinsics, Table 1 uses the top one retrieved image indoors and top 20 on Cambridge Landmarks. At Great Court the 512 result is 38 cm and $0.16^\circ$. Appendix E's unknown-focal, scaled-relative-pose route gives 245 cm and $1.08^\circ$. It changes the pose route as well as the calibration input. Sparse world points on Cambridge are the authors' explanation for unstable scaling. The tables do not independently isolate the effect of focal error. |
| Require accurate measured surfaces | On DTU, Table 4 reports 2.677 mm accuracy (reconstruction to reference), 0.805 mm completeness (opposite direction) and a reported 1.741 mm overall. Table 4 marks ground-truth cameras as absent for DUSt3R. For scoring, §4.5 says the authors fix parameters as constants in the §3.4 optimization to align the reconstruction to the ground-truth coordinate system. They do not specify every fixed parameter there. GeoMVSNet, trained for that domain with given cameras, reports 0.295 mm overall. The benchmark registration is part of the comparison. The raw unknown-camera network does not export metric units. |

The 224 pretraining comparison supports starting a limited-label task from CroCo-trained weights. The 512 comparison also changes training duration, the later readout and available pixel detail. A plausible cause is finer localization of edges; extra supervised optimization or decoder capacity could produce a similar aggregate gain. Compare the two released 512 heads first, then match optimization steps and head at both resolutions; report both output resolution and peak memory. Camera ablations should reuse the same selected pairs and networks. Evaluate failures as failures across all scenes and stratify by overlap, available reference points and focal range. The paper gives no variability estimates for the table differences used here. [Paper, Tables 1–8 and §4.6](https://arxiv.org/html/2312.14132v3#S4)

## Adapt a frozen pair model to predict a length scale

Suppose a calibrated inspection system needs pointmaps in metres for *one pair*, and has representative training pairs with depth and relative pose in metres. The relative network may already give useful surface shape. Test whether the same features can estimate one multiplicative correction for the whole pair. This proposed head is small and leaves every original readout available. A known camera baseline or a measured scene dimension at deployment is stronger direct evidence for scale; compare with that calculation when available. A model trained on one fixture may simply learn that fixture's typical size.

Inputs are a frozen pretrained checkpoint in evaluation mode, pairs with common-frame metric targets for training, and pairs of RGB images alone for deployment. Both branches end with 768-channel tokens. Here $h$ concatenates both pooled branches in order. For each training pair require both frozen full maps to be finite and cache $M$, the maximum absolute coordinate across both full maps in the deployment numeric type. A finite product with this bound checks every scaled coordinate for overflow. Stop gradients at the old model. Fit one vector $w$ and bias $b$. The training budgets below are tutorial trial settings.

```text
metric_pair(first,second,w,b):
    old = pair(first,second,pretrained_head)
    h = concat(mean_over_patches(old.tokens[1]),mean_over_patches(old.tokens[2]))
    log_s = dot(w,detach(h))+b
    s = exp(log_s)
    X1,X2 = old.slot[1].X,old.slot[2].X
    return old maps and confidences, [s*detach(X1),s*detach(X2)], log_s

initialize w=0 (1536 entries), b=0; freeze all original weights and running state
for one complete training update:
    for ordered labeled pair in batch:
        relative,metric,log_s = metric_pair(first,second,w,b)
        x = detached valid coordinates from both relative maps, concatenated
        y = corresponding coordinates from both metric target maps, in first camera
        if no labels or sum(dot(x,x)) <= epsilon: skip this pair
        s_target = sum(dot(x,y))/sum(dot(x,x))     # one least-squares factor across both grids
        if nonpositive or nonfinite: skip this pair and count it
        Lpair = 0.5*(log_s-log(s_target))^2
    if no usable pairs: skip update
    propose w_new,b_new and AdamW moments from grad(mean(Lpair)) on w,b only
    for each usable pair in the batch, using its frozen h and full-map coordinate bound M:
        new_log_scale = dot(w_new,h)+b_new
        new_scale = exp(new_log_scale) evaluated in the deployment output dtype
        require finite positive new_scale and finite new_scale*M in that dtype
    if parameters, proposed moments and all these checks are finite/valid: commit them together
    otherwise discard the entire proposal; report failed update
deploy(first,second):
    original,metric,log_s = metric_pair(first,second,trained_w,trained_b)
    require finite positive exp(log_s) and finite metric coordinates
    return both metric maps in metres in the first camera frame, with original confidences and IDs
```

At conversion $s=1$, so the new maps are numerically equal to the old maps. Their initially assigned units have not been established by that equality. If a training pair has $y=2x$, the initial bias gradient is $-\log 2$ and the weight gradient is $-(\log 2)h$. Both parameters can change on update one if their average gradients are nonzero. The frozen decoder, head and confidences cannot change. Applying the original scale-normalized shape loss to the new maps would cancel $s$ and remove the intended learning signal. A new pair-scale head also does not set the scale of the global optimizer: its free edge scales and gauge can discard the units. A metric collection requires separate constraints, for example a known nonzero inter-camera baseline with a rigidly registered scene.

For a first comparison, split by physical scene and sensor, then fit a constant log-scale baseline on the same training pairs. Cache one 1,536-value feature, one scalar target and one full-map coordinate bound per usable ordered pair to avoid backbone backpropagation. The initial feature pass still runs the full frozen model; for raw coordinates at deployment the model must still run. With $N$ labeled pairs (count source pairs before ordering), try a batch of 64 ordered pairs, no weight decay, peak rate $10^{-3}$, one epoch of linear warmup and cosine decay over ten epochs total. Keep the baseline, target, exposure and validation scenes fixed while testing $10^{-4}$ and $3\times10^{-3}$ at the same number of complete updates. If ten epochs are shorter than a few updates at this batch size, reduce batch size or define the budget in updates. Validate pair-median absolute log-scale error, metric depth error, and normalized shape error under the same masks, plus failure and coverage rates. Reject the head if a constant performs as well on held-out devices or if tails worsen where correct scale matters. Report conversion equality, fixed-recipe results and budgeted selection separately. No adaptation was run for this report.

## Limits and competing changes

- **Precise matches on repeated or thin structures.** Two different pixels can predict nearby 3D locations, especially on a compressed surface. Mutual search can keep a wrong but reciprocal match. MASt3R adds a learned descriptor and descriptor matching, and uses subsampled reciprocal search to reduce work. For localization, compare inlier coverage, pose failures and latency against DUSt3R on identical retrieved pairs. Trying a stricter confidence threshold on DUSt3R is cheaper and may sacrifice coverage. [MASt3R, §§3.1–3.3](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/09080.pdf)
- **Large collections.** Omitting view pairs can reduce the edge cache and total forward work, but one omitted bridge can disconnect the scene. Preserve the strongest connected tree in the candidate graph, then add independent overlap edges up to the memory budget. Run the identical refinement and reject the sparse graph if loop consistency or held-out camera accuracy deteriorates. A graph constructed only from adjacent frames can have very different errors from one with long-range loops. VGGT allows images to exchange information before decoding; that alternative changes the model and its memory profile. [DUSt3R, §3.4](https://arxiv.org/html/2312.14132v3#S3.SS4) · [VGGT study](vggt-2025-visual-geometry.md)
- **Unobserved metric scale and nonrigid surfaces.** For a calibrated pinhole camera, scaling scene points and camera translations together leaves projected pixels unchanged. Images of an unknown-size replica can match those of a larger original. Without training support, a known length, or a baseline, the proposed head cannot establish which size is real. A single point per ray also cannot represent two translucent layers with different depths. A higher resolution or longer scene fit cannot supply either missing measurement. [Paper, §§3–3.4](https://arxiv.org/html/2312.14132v3#S3)

## Review and scope

This is an engineering reconstruction of the published procedure and a static reading of a pinned implementation. The examples trace arithmetic and information flow. They do not measure training, timing or reconstruction quality on a new dataset. The release-specific initialization, reductions and data recipe matter when comparing an independent implementation with the paper. Source versions and inspected components
