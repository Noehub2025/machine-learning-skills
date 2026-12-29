# VGGT learns a shared coordinate system for multiple views

The Visual Geometry Grounded Transformer (VGGT) takes photographs of one scene and estimates a camera and dense geometry for each photograph. When queried with a pixel in the reference image, it can also return its corresponding pixel and visibility score in each view. For a relative point cloud, the strongest route in the paper's ETH3D comparison was to predict camera and depth separately and unproject the depth. The direct point head remains useful during training. Ten randomly sampled views gave overall distance 0.677 by unprojection versus 0.709 from the direct head after alignment to ground truth. These results concern shape up to a similarity transform. They do not measure absolute scale or establish which head wins on a new sensor. [Conference paper, §§3–4 and Table 3][paper]

## What changed

DUSt3R predicts two pixel-aligned point maps in the coordinate system of the first image in a pair. With more views, it builds pairs and optimizes their alignment. VGGT keeps that first-view convention but lets tokens from *all* views interact before decoding. A camera head, two dense geometry heads and a query-conditioned tracker share the resulting representation. Predicting redundant quantities creates several training signals for features that must encode both scene shape and viewpoint. At inference each head can be used separately. Fast3R also processes many views jointly. The distinguishing choices here are the within-view and joint attention stages and the particular combination of supervised outputs. [DUSt3R, §§3.2–3.4][dust] · [Fast3R][fast] · [VGGT, §§2–3][paper]

Figure 2 gives each view its own strip of image tokens. A colored stack spanning all strips denotes joint attention. Separate outlined boxes denote within-view attention. The figure orders global before frame attention. The released weights use **frame first, then global** in each pair. The camera token goes to a separate head. The dense prediction transformer (DPT) produces tracking *features*. To turn these into coordinates the tracker also needs query pixels. Figures 1 and 3 illustrate reconstructed scenes, including a painting and a pair with no common visible region. Those examples demonstrate an output under weak observations. Different physical scenes can produce the same images. Source inspection, figures and tables · [Aggregator][agg] · [Heads and caller][model]

## Pack views without losing the pixel coordinates

Use zero-based indices. An image is indexed as `image[y,x]`, a pixel vector as `(x,y)`. Store one permanent view ID per image and one query ID per requested point, even when coordinates repeat. Group rectangular batches by common number of views and processed shape. Padding a batch with fake frames would add keys to the released unmasked attention. Below, `S` counts views of *one* scene. A batch runs the same procedure independently for each scene. The square path follows the COLMAP demo's pad-before-resize convention. The transform $A$ uses its continuous scale-and-offset coordinates. At subpixel precision, match the chosen resampler's pixel-center convention in both directions.

```text
prepare(views, ordered_ids, L=518):
    require ordered_ids is a nonempty permutation of the supplied view IDs
    for i, id in enumerate(ordered_ids):
        rgb = composite_alpha_on_white_and_convert_to_RGB(views[id])
        h,w = rgb.height,rgb.width
        side = max(h,w)
        l,t = floor((side-w)/2), floor((side-h)/2)
        square = black_image(side,side)
        square[t:t+h,l:l+w] = rgb
        I[i] = bicubic_resize(square, (L,L)) / 255
        a = L/side
        A[id] = [[a,0,a*l],[0,a,a*t],[0,0,1]]
        region[id] = [a*l,a*(l+w)) x [a*t,a*(t+h))
    return I, ordered_ids, A, region

# Projective 2-D operations use homogeneous column vectors [x,y,1].
# project2 returns the first two coordinates divided by the third.
# Use originals for user inputs and output the pixel coordinates in the original view.
pack_queries(requests, qid, A, region):
    rows = []
    for unique_request_id, original_xy in requests[qid] in supplied order:
        p = project2(A[qid] @ homogeneous(original_xy))
        if p in region[qid]: rows.append((unique_request_id,p))
    return rows
```

Training in the supplement resizes the long side to 518 and crops the shorter side around the principal point to a multiple of 14 between 168 and 518. Apply the same crop/resize to labels, masks and camera intrinsics ($K'=AK$) and to track coordinates. Color augmentation can vary independently by view. The quick-start loader is another route. Its default fixes the width at 518, rounds the scaled height to a multiple of 14, crops tall images and pads differing output shapes to the batch maximum. Its `pad` mode rounds the shorter dimension then adds white padding. Record each actual axis scale, crop and pad when using that loader. The COLMAP demo uses a black-padded 1024 square, then resamples to 518 for VGGT. Exclude padding and any discarded source pixels from exported matches, supervision and geometry. [Supplement, Appendix B][sup] · [Loaders][load] · [COLMAP demo][demo]

## Exchange information and decode per-view features

Let $H,W$ be processed sizes divisible by 14, $P=5+(H/14)(W/14)$ and $C=1024$. For a transformer block, `self_block` denotes a pre-normalized residual multihead self-attention and residual feed-forward layer with the specified stage's weights. Each of 16 heads normalizes query/key channels, applies two-dimensional rotary positions to queries/keys and takes a softmax across the *key tokens of this group*. Values go through this weighted sum and output projection. LayerScale weights the residual branches. The rotary implementation reads grid coordinates in (row, column) order and rotates the vertical half of each head first. For a head of width 64, split each query/key into 32 vertical and 32 horizontal channels. Within each half, split the channels into two length-16 vectors and rotate each paired channel by its axis position times $100^{-m/16}$ for $m=0,\ldots,15$. The DINOv2 image encoder's own special tokens are excluded from the returned normalized patch tokens. The aggregator creates its own learned special tokens. [Backbone][agg] · [Attention][attn]

```text
encode(I):
    S,H,W = I.view_count,I.height,I.width
    for i in 0..S-1:
        patches = pretrained_DINOv2_L14_register_encoder(
            (I[i]-[.485,.456,.406]) / [.229,.224,.225]).normalized_patch_rows
        role = 0 if i == 0 else 1
        T[i] = concat_rows(camera_token[role], four_registers[role], patches)
        pos[i] = concat_rows(five_zero_pairs, [(y+1,x+1) for y in patch_rows for x in patch_columns])
    cache = {}
    for k in 0..23:
        F = stack([self_block(frame_weights[k], T[i], pos[i]) for i in 0..S-1])
        G = self_block(global_weights[k], reshape(F,[S*P,C]), reshape(pos,[S*P,2]))
        T = reshape(G,[S,P,C])
        if k in {4,11,17,23}: cache[k] = concat_channels(F,T)
    return cache

dense(cache,head,H,W):
    # Separate trained weights for head in {depth, point, track}. Loop each view.
    # residual_two_conv_ReLU_unit(x) = x + conv2(ReLU(conv1(ReLU(x)))).
    # The xy grid for an h by w feature map has coordinates
    # ((2*(x+0.5)/w-1)*a, (2*(y+0.5)/h-1)) / sqrt(1+a*a), a=W/H.
    # For D channels use D/4 frequencies 100**(-m/(D/4)), m=0..D/4-1.
    # Concatenate sin(x*freq), cos(x*freq), sin(y*freq), cos(y*freq) in groups.
    for i in 0..S-1:
        for j,k in enumerate([4,11,17,23]):
            x = reshape_rows_to_grid(layer_norm(cache[k][i,5:]), H/14,W/14)
            x = conv1x1[j](x)
            if head != track: x += 0.1 * sinusoidal_xy_grid(aspect=W/H,shape=x.shape)
            # Learned 4x4 stride-4 and 2x2 stride-2 transpose convolutions, identity,
            # then a 3x3 stride-2 convolution with padding 1 (37 -> 19 for this last scale).
            f[j] = conv3x3_to_common_width[j](stage_resampler[j](x))
        h = f[3]
        for j in [3,2,1,0]:
            if j < 3: h = h + residual_two_conv_ReLU_unit[j,skip](f[j])
            h = residual_two_conv_ReLU_unit[j,main](h)
            size = spatial_shape(f[j-1]) if j > 0 else 2*spatial_shape(h)
            h = conv1x1_out[j](bilinear_resize(h,size,align_corners=true))
        size = (H/2,W/2) if head == track else (H,W)
        h = bilinear_resize(conv3x3_out(h),size,align_corners=true)
        if head == track: result[i] = h; continue
        logits = conv1x1(ReLU(conv3x3(h + 0.1*sinusoidal_xy_grid(aspect=W/H,shape=h.shape))))
        value,c = logits[...,:-1], logits[...,-1]
        result[i] = (exp(value) if head == depth else sign(value)*expm1(abs(value)), 1+exp(c))
    return result
```

The cache stores two states per selected stage, concatenated to width 2048. Each new stage receives the last *global* state at width 1024. With two views of one patch each, each frame block sees six tokens, the global block sees twelve, and each dense head reads one 2048-wide row per view per tap. The resolution in this counting example is illustrative. With one real view, both blocks attend to the same token set with distinct weights. Running the backbone separately on each view would lose cross-view information. Splitting only the per-frame DPT decoding after the joint cache preserves it in evaluation mode, up to numerical differences. [Aggregator][agg] · [Dense head][dpt]

## Turn camera encodings and depth into comparable points

Extrinsics map a world column vector to camera coordinates as $X_i=R_i X+t_i$, with rightward $x$, downward $y$ and forward $z$. Each depth is the local forward coordinate, not distance along a unit ray. The world frame is the first camera's training frame. Its ground-truth extrinsic is identity. The pinned forward pass predicts even that pose and does not clamp it. Direct point maps already give world coordinates. The paper writes the camera variables in a different order from the saved nine-channel release.

```text
camera(cache,H,W):
    z = layer_norm(cache[23][:,0,:])                 # S camera tokens
    states = []
    for r in 0..3:
        prev = learned_empty9 if r == 0 else stop_gradient(raw)
        shift,scale,gate = split3(modulation_MLP(linear_embed(prev)))
        u = z + gate * (affine_free_layer_norm(z)*(1+scale)+shift)
        for k in 0..3: u = attention_residual_block(cam_trunk[k],u,axis=views)
        delta = camera_MLP(layer_norm(u))
        raw = delta if r == 0 else prev + delta
        states.append(concat(raw[:,:7],ReLU(raw[:,7:9])))
    return states                                  # intermediate supervision possible

decode(g,H,W):
    t = g[0:3]
    q = g[3:7]                                     # (x,y,z,w), scalar last
    ty,tx = g[7],g[8]                              # vertical, horizontal angle in radians
    if any_nonfinite(g) or norm(q) <= epsilon or not (0<ty<pi and 0<tx<pi): return INVALID
    R = quaternion_to_rotation_matrix(q/norm(q),scalar_last=true)
    fy,fx = (H/2)/tan(ty/2), (W/2)/tan(tx/2)
    K = [[fx,0,W/2],[0,fy,H/2],[0,0,1]]
    if any_nonfinite(K) or min(fx,fy) <= 0: return INVALID
    return R,t,K

cloud(I, ids, A, region, cache, use_depth):
    H,W = I.height,I.width
    cams = [decode(g,H,W) for g in camera(cache,H,W)[-1]] if use_depth else None
    return emit_cloud(I,ids,A,region,cache,cams,use_depth)

emit_cloud(I,ids,A,region,cache,cams,use_depth):
    H,W = I.height,I.width
    D,cD = unzip(dense(cache,depth,H,W)) if use_depth else (None,None)
    P,cP = unzip(dense(cache,point,H,W)) if not use_depth else (None,None)
    rows = []
    for i,id in enumerate(ids):
        for (x,y) in integer_pixels(region[id]) intersect processed_image:
            if use_depth:
                if cams[i] is INVALID or not finite_positive(D[i,y,x]): continue
                R,t,K = cams[i]
                X = transpose(R) @ (D[i,y,x] * solve(K,[x,y,1]) - t)
                score = cD[i,y,x]
            else:
                X,score = P[i,y,x],cP[i,y,x]
            if all_finite(X,score):
                rows.append((id,project2(inverse(A[id])@[x,y,1]),X,I[i,y,x],score))
    return rows
```

The `decode` guards and source-pixel records are portable caller choices. Inference requires no labels, scene-scale statistic or optimizer. For $R=I$, $t=(1,0,0)$, $f_x=f_y=2$ and principal pixel $(2,1)$, depth 4 at $(3,1)$ unprojects to $(1,0,4)$ in the reference world. Using the camera-to-world translation with the wrong sign gives $(3,0,4)$. The release uses the processed pixel center $(W/2,H/2)$ for its principal point even though pixels are indexed from zero. If a downstream system insists on exact first-camera coordinates, apply the *same* rigid change $X'=R_0X+t_0$ to both clouds and compose every extrinsic with the inverse of the first pose. Replacing only pose zero changes the relative reconstruction. Original-image intrinsics are $A^{-1}K$. Geometry confidence $1+\exp(c)$ is a learned weight without a calibrated probability interpretation. [Camera head][cam] · [Pose encoding][pose] · [Rotation][rot] · [Unprojection][geom] · [Head activations][act]

For a no-query inference call, run `I, ids, A, region = prepare(views, ordered_ids)`, then return `cloud(I, ids, A, region, encode(I), use_depth)`. Depth and camera estimates drive one branch, and the point estimate alone supplies geometry in the other. The direct branch skips the camera calculation.

## Query pixels and keep their identity through tracking

`tracks` takes a nonempty list of query coordinates on image zero in **processed pixels**, and cached features from the *same ordered scene*. The released feature head uses 128 channels at half resolution and seven correlation levels. It needs enough feature pixels for six successive $2\times2$ pooling steps. The default code uses four refinement steps, no temporal-order encoding and no persistent tracker state between calls. Bilinear sampling uses pixel centers, border padding for the initial feature, and zero padding for correlation lookups. The pinned sampler converts each pixel-axis coordinate $u$ to $2u/\max(n-1,1)-1$ for axis length $n$, then uses its align-corners grid sampler. This specifies even the coarsest one-pixel axis. The update input has 128 motion channels, four raw scaled displacement channels, 128 learned correlation channels and 128 current feature channels. The following loops over a scene with implicit vectorization over query rows and views. Learned modules carry the pinned weights.

```text
tracks(cache, query_xy, H,W):
    if len(query_xy) == 0: return empty_tracks_and_scores(S,0)
    F = channel_layer_norm(dense(cache,track,H,W))
    require min(spatial_shape(F)) >= 64
    pyramid = [F]
    repeat 6 times: pyramid.append(average_pool_2x2_stride2(pyramid[-1]))
    p0 = query_xy/2
    # D is the width passed to the position encoder. Each axis uses D/2 channels.
    # Absolute-position grid: for each integer (x,y), concatenate [sin,cos] groups
    # for x then y at frequencies 10000**(-m/(D/4)), m=0..D/4-1.
    # Evaluate this 388-channel grid by bilinear sampling at the fractional p0.
    for i,j: p[i,j] = p0[j]; h[i,j] = bilinear_sample(F[0],p0[j],border)
    for r in 0..3:
        p = stop_gradient(p)
        for i,j:
            v = []
            for level,M in enumerate(pyramid):
                corr = dot_over_channels(h[i,j], M[i]) / sqrt(128)
                for a in -4..4: for b in -4..4:
                    v.append(bilinear_sample(corr,p[i,j]/2**level + [a,b],zero_padding))
            flow = p[i,j] - p[0,j]
            waves = [fn(component*2*m*1000/64) for component in [flow.x,flow.y]
                     for m in 0..31 for fn in [sin,cos]]
            motion = concat(waves,flow/518,flow/518)
            x[j,i] = concat(motion,correlation_MLP(v),h[i,j])
            x[j,i] += bilinear_sample(absolute_position_grid_388,p0[j],border)
            x[j,i] += learned_role_vector[0 if i == 0 else 1]
        original = linear(layer_norm(x))
        seq = concat_track_rows(original,64_learned_virtual_rows_repeated_over_views)
        for k in 0..5:
            seq = self_attention_block[k](seq,axis=views)
            real,virt = split_real_and_virtual(seq)
            for i:
                virt[:,i] = cross_block[k,read](queries=virt[:,i],keys_values=real[:,i])
                virt[:,i] = self_block[k,virtual](virt[:,i])
                real[:,i] = cross_block[k,write](queries=real[:,i],keys_values=virt[:,i])
            seq = concat_track_rows(real,virt)
        d = transpose_track_view_axes(linear(layer_norm(real + original)))
        p += d[...,:2]
        h += GELU(linear(group_norm_per_feature_vector(d[...,2:])))
        p[0,:] = p0
    return 2*p, sigmoid(vis_linear(h)), sigmoid(conf_linear(h))

track_requests(views, original_view_order, requests, visibility_cut):
    records = []
    for query_view in original_view_order with nonempty requests[query_view]:
        ids = [query_view] + [v for v in original_view_order if v != query_view]
        I,ids,A,region = prepare(views,ids)
        row = pack_queries(requests,query_view,A,region)
        if row is empty: continue
        T,V,C = tracks(encode(I),[p for (key,p) in row],H=I.height,W=I.width)
        for i,id in enumerate(ids):
            for j,(key,_) in enumerate(row):
                if finite(T[i,j],V[i,j],C[i,j]) and V[i,j] > visibility_cut and T[i,j] in region[id]:
                    records.append((query_view,key,id,project2(inverse(A[id])@homogeneous(T[i,j])),V[i,j],C[i,j]))
    return records
```

For original order `[A,B,C]` and queries in B, run `[B,A,C]`. Track row 1 describes A. Two equal query coordinates still produce two distinct request IDs. Reordering the features of an old backbone run would keep the wrong learned reference role. An empty request leaves geometry available. Splitting a large query set into smaller sets changes which other tracks the virtual rows read. Its result need not equal the full-set prediction. For Table 4 the authors detect ALIKED keypoints in the query image, track them to the second view, estimate an essential matrix with outlier rejection and decompose it to score relative pose. The tracker itself outputs 2-D observations. [Tracker][tracker] · [Correlation and update blocks][tb] · [Track head][th] · [CVPR §4.4][paper]

## Assemble supervision and make one update

For a rigid scene with world-to-camera extrinsics $E_i$, transform the labels *before* encoding the cameras. Normalize each scene separately, counting valid pixel observations across its views. No unit normalization is applied to predictions. Here the original camera model requires a centered principal point and valid pinhole intrinsics on the processed grid. Camera labels with other principal points require rectification or the explicit extension below. The pseudocode below specifies one portable realization of the supplement's objective. Its means, Huber threshold, edge weights and mask conventions make the caller reproducible. The supplement supplies the loss families and tracking weight but does not fix all these reduction conventions or provide an original full training script. Budgets and absolute weights depend on the chosen reductions. $\epsilon$ is a positive numerical tolerance. `mean0` returns zero for an empty list. Real targets and masks are detached. A masked-out value is never read in an arithmetic expression.

```text
targets(E,K,depth,valid,H,W):
    # E,K and valid depth are on the transformed pixel grid; E is homogeneous 4x4.
    if any E is non-rigid/nonfinite or any K is nonfinite/singular: return INVALID
    for i in views:
        M[i] = E[i] @ inverse_rigid(E[0])
        for u=(x,y) with valid[i,y,x] and finite_positive(depth[i,y,x]):
            v = depth[i,y,x] * solve(K[i],[x,y,1])
            U[i,y,x] = transpose(M[i].R) @ (v-M[i].t)
    mask = keys of finite U
    if mask is empty: return INVALID
    s = mean([norm(U[key]) for key in mask])
    if not finite(s) or s <= epsilon: return INVALID
    for i:
        M[i].t /= s
        g[i] = concat(M[i].t, unit_quaternion_xyzw(M[i].R,nonnegative_scalar=true),
                      2*atan(H/(2*K[i].fy)), 2*atan(W/(2*K[i].fx)))
    return g, depth[mask]/s, U[mask]/s, mask, M, K    # retain (i,y,x) keys

make_track_labels(M,K,D,U,mask,query_rows,tolerance):
    # Rows are selected valid reference pixels, with unique IDs. Image size is H by W.
    # Known visibility needs depth evidence or a point provably behind/outside this view.
    for j,(key,x,y) in enumerate(query_rows):
        X = U[0,y,x]
        for i:
            v = M[i].R @ X + M[i].t
            if v.z <= 0: target[i,j] = KNOWN_HIDDEN; continue
            xy = project2(K[i] @ v)
            if xy outside image: target[i,j] = KNOWN_HIDDEN; continue
            z = [D[i,y1,x1] for valid masked neighbors of xy in its floor-based 2x2 footprint]
            if z is empty: target[i,j] = UNKNOWN; continue
            visible = any(abs(v.z-d) < tolerance * min(v.z,d) for d in z)
            target[i,j] = (VISIBLE,xy) if visible else KNOWN_HIDDEN
    return target

dense_loss(pred,c,truth,mask,alpha):
    pixel,edge = [],[]
    for key=(i,y,x) in mask:
        err = pred[key]-truth[key]
        pixel.append(c[key]*norm(err)-alpha*log(c[key]))
        for n in [(i,y+1,x),(i,y,x+1)] intersect mask:
            edge.append(c[key]*norm((pred[n]-truth[n])-err))
    return mean0(pixel)+mean0(edge)

paper_step(scenes,optimizer):
    terms = []
    for scene in scenes:
        H,W = scene.processed_shape
        labels = targets(scene.E,scene.K,scene.depth,scene.valid,H,W)
        if labels is INVALID: continue
        g,D,U,mask,M,K = labels
        Z = encode(scene.I)
        gs = camera(Z,H,W)
        dhat,cD = unzip(dense(Z,depth,H,W))
        phat,cP = unzip(dense(Z,point,H,W))
        loss = mean(Huber(gs[-1]-g,delta=chosen_delta))        # frames and 9 components
        loss += dense_loss(dhat,cD,D,mask,alpha) + dense_loss(phat,cP,U,mask,alpha)
        pool = [(x,y) for (i,y,x) in sorted(mask) if i == 0]
        picks = uniform_sample_without_replacement(pool,min(query_budget,len(pool)))
        row = [(j,x,y) for j,(x,y) in enumerate(picks)]
        target = make_track_labels(M,K,D,U,mask,row,tolerance)
        if any target in a nonreference view is VISIBLE:
            xy,vis,_ = tracks(Z,[(x,y) for (key,x,y) in row],H,W)
            loc = [norm(xy[i,j]-target[i,j].xy) for (i,j) where target is VISIBLE]
            cls = [binary_cross_entropy(vis[i,j],target[i,j] is VISIBLE)
                   for (i,j) where target is known]
            loss += 0.05*(mean0(loc)+mean0(cls))
        terms.append(loss)
    if terms is empty: return SKIPPED
    clear_gradients(); backward(mean(terms)); clip_global_grad_norm(1.0)
    optimizer.step(); scheduler.advance(); return UPDATED
```

All points, depths and camera translations receive the same scale factor. A camera centered at $x=-2$ in the first frame with $R=I$ has raw $t_x=2$. If the mean valid point radius is 4, the target translation is 0.5 and a raw depth of 8 becomes 2. Changing units from metres to centimetres cancels in both labels. Pooling the mask across unrelated scenes would teach a scale that depends on batch composition. In joint training, each enabled head sends gradients through its own readout into the shared backbone. Camera raw-state feedback and tracker coordinates stop gradients between iterations, while the tracking feature updates remain connected. A new scene resets these inference states. [Supplement, Appendix B, Eq. 1][sup] · [Normalization][norm] · [Track labels][labels]

For the nonnegative scalar quaternion convention, $q$ and $-q$ represent the same rotation. Use one convention on all labels before applying a componentwise loss. At exactly 180 degrees, a zero last component still leaves a sign tie. A portable encoder can use the largest-magnitude quaternion component as a positive pivot when the scalar is zero, resolving equal magnitudes by the first component in a fixed order. The pinned matrix-to-quaternion routine chooses the numerically strongest branch before scalar-sign standardization. [Quaternion conversion][rot]

The publication reports approximately 1.2 billion parameters, 160,000 AdamW steps with 8,000 warmup steps, peak learning rate 0.0002, cosine decay and norm clipping at 1.0. The published sampler excludes source sequences shorter than 24 frames, samples 2–24 frames per selected scene and packs 48 frames per batch. It excludes frames judged too dissimilar to the query; no numerical similarity cutoff is given. The portable training step takes already sampled scenes. The material comes from synthetic and real collections with sensor, rendered or reconstructed geometry. The authors report nine days on 64 A100 accelerators using bfloat16 and activation checkpointing. Recovering a run requires weights, optimizer moments, scheduler position, random-generator and sampler state. Recompute the same sampled view order during checkpointed backpropagation. Scene grouping also determines attention, scale and supervision. Accumulating gradients from independent views cannot reproduce a joint forward pass. [Supplement, Appendix B][sup]

The **later released fine-tuning example** calls the model with images and feeds its output dictionary to `MultitaskLoss`. It freezes the aggregator, enables only camera and depth, and weights camera loss by 5. The first frame must have more than 100 valid points to admit that scene's cameras. It averages absolute translation, quaternion and angle errors separately, with group weights 1, 1 and 0.5. It weights the four stages by $0.6^{3-r}$ and divides by four, not the weight sum. Dense loss is skipped below 100 valid pixels pooled across the batch. Its implementation adds a raw norm loss, confidence-weighted norm minus a log penalty, and configured multiscale spatial error with separate residual filtering. The release computes scale with a small count offset and clipping. If tracking predictions reach the released loss, it raises `NotImplementedError`. The callable inference head and positive-label generator do not complete the original training recipe. An inactive string in the loss file sketches a confidence target for final pixel errors below three. Its code is outside the public training path, so it cannot verify the original checkpoint's confidence objective. [Example configuration][cfg] · [Training caller][trainer] · [Loss functions][loss] · [Normalization][norm]

## Decide whether to refine and what to measure

For cameras, the conference paper randomly samples ten views of each scene, scores pairwise relative rotation and translation direction by area under the accuracy-threshold curve up to 30 degrees, and times a single H100. Feed-forward VGGT achieves 85.3 on unseen RealEstate10K and 88.2 on CO3Dv2 at about 0.2 s. Adding bundle adjustment (BA), which refines shared points and cameras to reduce reprojection error, gives 93.5 and 91.8 at about 1.8 s. On the Image Matching Challenge, the supplementary Table A reports 71.26 versus 84.91 at 10 degrees. VGGSfMv2 scored 76.82. Some benchmark scenes overlap the MegaDepth training scene list, even though the photographs differ. These comparisons favor different routes at different latency and accuracy requirements. [Conference Table 1][paper] · [Supplement C, Table A][sup]

For a finite scalar-depth example in the released fine-tuning path, suppose 101 valid pixels belong to frame zero of scene A and 100 to frame zero of scene B. Only A contributes camera errors across its views. Both scenes contribute to the pooled depth terms. In a 100-pixel batch with exactly 100 reference pixels, the dense branch is active and the camera branch is zero. The per-stage camera reduction is over the retained examples, views and coordinates in each parameter group. The default depth spatial term averages four grid strides (1, 2, 4, 8). At each stride it sums horizontal and vertical absolute residual differences over valid endpoint pairs, clips each to 100 and divides by the number of valid depth pixels, including isolated pixels. Raw and confidence-weighted value terms use separate 98th-percentile filters when large enough. These details matter if approximate batches have unequal label counts. [Loss functions][loss]

The later COLMAP demo's feed-forward branch takes its cloud from `cloud(use_depth=true)`'s geometry, filters by depth confidence (default $\geq5$) and samples at most 100,000 positions, using the same mask for view/pixel IDs, colors and points. Its BA branch uses the separate **VGGSfM tracker**, at the higher loaded resolution, with initial world points sampled at its query locations. For each detected pixel in the 1024 grid it looks up depth confidence and XYZ at `round(query_xy * 518/1024)` in the corresponding 518 view. The helper keeps query, XYZ and color rows together when filtering and restores the original view axis before concatenating query columns from different reference images. It rescales intrinsics by 1024/518, gates on visibility and initial reprojection error, and passes compacted correspondences to the solver. Before calling PyCOLMAP with default bundle-adjustment options, the demo's default SIMPLE_PINHOLE builder averages the two predicted focal lengths and omits observations for points failing its coordinate upper bound. The portable solver below retains separate fixed focal lengths. The demo does not identify the exact solver recipe behind Table 1. [Demo][demo] · [Reconstruction builder][ba]

```text
refine_optional(initial_xyz, matched_xy, visibility, R,t,K518, min_per_view=64):
    # j is the original tracker column; world point j and xy[i,j] refer to the same query.
    # matched_xy is in the 1024 square. This caller adds an explicit positive-depth check.
    K = diag(1024/518,1024/518,1) @ K518
    for i,j:
        v = R[i] @ initial_xyz[j] + t[i]
        good[i,j] = finite(v,visibility[i,j],matched_xy[i,j]) and v.z>0 and visibility[i,j]>0.2
        if good[i,j]: good[i,j] = norm(project2(K[i]@v)-matched_xy[i,j]) < 8
    if count(views)<2 or min(sum_over_queries(good)) < min_per_view: return NO_REFINEMENT
    kept = [j for j in original_query_order if count(good[:,j]) >= 2]
    obs = [(i,k,matched_xy[i,j]) for k,j in enumerate(kept) for i if good[i,j]]
    if kept is empty or any view has fewer than min_per_view retained observations: return NO_REFINEMENT
    # Use the bipartite graph with a vertex for each view and kept point, edges from obs.
    if breadth_first_search(obs,start=view0) does not visit all vertices: return NO_REFINEMENT
    centers = [-transpose(R[i])@t[i] for i in views]
    (j0,axis) = first lexicographic maximizer of abs(centers[j]-centers[0])[axis] over j>0,axis
    if abs((centers[j0]-centers[0])[axis]) <= baseline_epsilon: return NO_REFINEMENT
    # Portable fixed-intrinsics BA. Keep R[0], centers[0] and centers[j0][axis] fixed.
    # All other rotations (local three-vectors), free center coordinates and kept XYZ are variables.
    # All solver sums run over obs; K and the input correspondence coordinates are constant.
    residual(i,k,u) = project2(K[i] @ R[i] @ (X[k]-centers[i])) - u
    old = (R,centers,initial_xyz[kept])
    # Do not mutate old. Use an ordinary sparse least-squares solver from this initial state.
    fit = trust_region_least_squares(residuals_for(obs), initial=copy(old), fixed=above,
                                    iteration_limit=budget, tolerance=solver_tolerance)
    if not fit.converged or not finite(fit.parameters,fit.residuals): return NO_REFINEMENT
    if any observed fitted camera depth <= 0 or squared_norm(fit.residuals) > squared_norm(residuals_at(old)):
        return NO_REFINEMENT
    J = residual_jacobian_at(fit) restricted to free variables
    if numerical_rank(J,relative_tolerance=rank_tolerance) < number_of_free_variables: return NO_REFINEMENT
    return [(fit.R[i],-fit.R[i]@fit.centers[i],K[i]) for i in views], [(j,fit.X[k]) for k,j in enumerate(kept)]
```

The graph and rank checks, fixed intrinsics, fixed gauge, tolerances and solver budget are a portable example. They do not describe the exact benchmark solver. Set tolerances for the solver precision, image residual units and scene scale. The largest baseline component makes a single scale constraint possible without changing the initial pose. A zero-baseline example exits before fitting. The optimizer is a standard sparse geometric solver. Each observation constrains the projection of its point by its camera. For example, original track IDs 2 and 9 can become solver indices 0 and 1. An observation of 9 must reference 1 even if index 0 has no observation in that image. `NO_REFINEMENT` leaves the feed-forward result available. The demo's command-line defaults and its optional simple pinhole camera model do not establish suitable thresholds or camera models for another lens. [COLMAP demo][demo] · [Solver inputs][ba]

On ETH3D, the authors randomly choose ten views, remove invalid points with official masks and align the predicted cloud with ground truth using the Umeyama algorithm. Overall distance averages the two directed nearest-point distances. With the same parameter count and number of layers, cross-attention, only-global attention and alternating attention score 1.061, 0.827 and 0.709 respectively on direct points. Removing camera, depth or track supervision yields 0.834, 0.727 or 0.790 versus 0.709 with all terms. These experiments support alternation and retaining extra supervision in that training setup. They do not isolate data diversity, better conditioning of each task, optimization time or tuning across alternative designs, and the tables give no run-to-run variation. Compare fixed compute, training mixture, scene split and several seeds before attributing a gain to shared geometric reasoning. On DTU, VGGT scores 0.382 overall without supplied cameras, versus DUSt3R at 1.741. GeoMVSNet has 0.295 with supplied cameras. On ScanNet-1500, Table 4 measures relative pose *after* matching and robust estimation, not per-track pixel accuracy. [Conference Tables 2–6][paper]

Global attention compares $(SP)^2$ token pairs per scene per layer, while frame attention compares $SP^2$. Flash attention reduces materialized intermediate storage. Distinct choices of number of views and resolution change both evidence and compute. Supplement Table B measures *backbone only*, with 336 by 518 images on one H100 with FlashAttention v3. Ten, 100 and 200 views took 0.14, 3.12 and 8.75 s with 3.63, 21.15 and 40.63 GB peak memory. Each dense head adds about 0.03 s and 0.2 GB per frame under the reported conditions. Track queries add correlations, feature pyramids and refinement. BA adds data-dependent sparse solves. Warm-up, image input, backward passes, optimizer state, validation decode and any export or refinement belong in a deployment or training budget. Prefer streaming the dense outputs after one joint encode to reduce head memory. A windowed backbone changes context and gauge and requires explicit alignment between windows. [Supplement F, Table B][sup]

## Adapt the camera model when the principal point can move

A plausible use is a static interior captured by a camera moving through several overlapping views. A direct cloud requires only the images. A metric ruler, surveyed baseline or stereo calibration can supply an external scale when metres are required. If a known nonzero baseline is $b$, compute the corresponding predicted camera centers $C_i=-R_i^Tt_i$, divide $b$ by their separation, and multiply every point, depth and camera translation by that ratio. Reject near-zero or unreliable estimated separation. One unknown-size object photographed once cannot determine metric scale from projective geometry. Strong non-rigid deformation, panoramas and fisheye optics also violate this pipeline's shared rigid, centered-pinhole model. Rectification with known calibration is a simpler choice when it retains enough image area. [Supplement A and F][sup]

For otherwise pinhole images with unknown off-center optics, consider a **proposed** two-component correction to the principal point. It enters after camera decoding and before unprojection. COLMAP offers another comparison: a final global BA can refine a shared principal point after camera registration, when enough views constrain the solution. [COLMAP guidance](https://colmap.github.io/faq.html#principal-point-refinement)

If the offset was introduced by a *known crop of a calibrated image*, use the transformed calibration directly. Learning the same known coordinate change would discard available information. For unknown optics, use training cameras with measured principal points, consistently transformed to each processed grid. Hold out physical cameras/scenes and crop patterns. The geometry with an off-center $K$ provides a useful oracle for testing whether the existing depths and poses can benefit from that correction at all.

```text
convert(checkpoint):
    retained = exact_copy(all original model parameters and buffers); freeze(retained); set_eval(retained)
    Wc = zeros(2,2048); bc = zeros(2); opt = fresh_AdamW([Wc,bc],no_weight_decay)
    return retained,Wc,bc,opt

corrected_camera(I,H,W,Wc,bc):
    Z = encode(I)                                # all parameters of encode and camera are frozen
    G = camera(Z,H,W)[-1]
    for i:
        base = decode(G[i],H,W)
        if base is INVALID: cameras[i] = INVALID; continue
        R,t,K = base
        f[i] = stop_gradient(layer_norm_from_camera_head(Z[23][i,0,:]))
        if any_nonfinite(f[i]): cameras[i] = INVALID; continue
        delta[i] = Wc @ f[i] + bc
        K[0,2] += W*delta[i,0]; K[1,2] += H*delta[i,1]
        cameras[i] = (R,t,K) if finite(delta[i],K) else INVALID
    return cameras,Z

fit_offset(batch):
    losses = []
    for scene with trusted processed-grid calibration:
        H,W = scene.processed_shape
        cameras,Z = corrected_camera(scene.I,H,W,Wc,bc)
        for i with valid camera and finite measured center (cx,cy):
            losses.append(mean(Huber([(cameras[i].K.cx-cx)/W,(cameras[i].K.cy-cy)/H],delta=chosen_delta)))
    if losses is empty: return SKIPPED
    clear_gradients(); backward(mean(losses))
    if any nonfinite gradient: clear_gradients(); return SKIPPED
    candidate = AdamW_step_on_copy(Wc,bc,opt.moments,opt.step,schedule.current_rate)
    if any nonfinite candidate weight or moment: clear_gradients(); return SKIPPED
    commit(candidate.weights,candidate.moments,candidate.step); schedule.advance(); return UPDATED

predict_offset_cloud(scene):
    H,W = scene.processed_shape
    cameras,Z = corrected_camera(scene.I,H,W,Wc,bc)
    return emit_cloud(scene.I,scene.ids,scene.A,scene.region,Z,cameras,use_depth=true)
```

The retained token and original camera, depth, point and track parameters have the same values throughout this frozen experiment. At conversion, corrected and base $K$ are identical for every finite feature vector. Both callers use the same point emitter, including the original pixel, color, score and validity filter. The first bias gradient is proportional to the mean Huber derivative of the normalized center residual in each channel. For the weight rows, sum each derivative times its feature vector before averaging. Opposite clipped derivatives can cancel even with a nonzero mean raw error. The two zero-initialized output rows can separate on the first update if their bias or feature-weighted derivative sums differ. Different raw labels alone do not guarantee different gradients. After learning, an unchanged depth at a given pixel may unproject to a different point, while the direct point head is still the old estimator. A single correction to $c_x$ by $e$ pixels changes camera-frame $x$ by $-De/f_x$. Independently measured distortion or focal errors need other parameters. An uncalibrated scalar loss on a self-generated cloud cannot identify the true principal point.

First check exact output preservation on finite held-out examples with the new weights zero. Then compare unchanged pretrained inference, transformed known/oracle calibration where available and frozen-head fitting under the same validation schedule. Use both normalized center error and aligned cloud error plus retained pose/depth metrics. For a new linear readout on fixed normalized features, select the peak rate with short equal-budget trials around the released fine-tuning example's $5\times10^{-5}$, for example one quarter, one and four times that rate. Use its 5% warmup then cosine decay as a proposed first schedule, match the number of *optimizer updates*, and extend duration only if validation still improves. If the first updates overshoot, reduce the rate or lengthen warmup. If training plateaus far above the calibration noise floor, compare longer head training before unfreezing the last backbone block at a smaller separately tuned rate. Unfreezing would relinquish exact preservation of the other outputs and require testing them again. For fair retuning, give baselines the same validation budget. Reject the extension if the oracle cannot improve the desired cloud or if held-out geometry regresses despite a center-label gain. Save the new weights, moments, step, split and schedule; restore them jointly to resume. [Released example settings][cfg]

For novel-view synthesis, the authors add tokens for the target camera rays to the source image tokens and train a dense RGB readout on the target view. Source poses can be unknown; the target rays specify where to render. Table 7 compares configurations with different image sizes and training data. For dynamic video, CoTracker2 consumes VGGT features in place of its usual image features, and the combined tracker is fine-tuned on Kubric sequences. Table 8 reports higher visible-point accuracy on RGB-Stacking (78.9 to 84.0), while the dynamic DAVIS set improves less on this metric (76.1 to 77.5) and its average Jaccard score also changes (61.8 to 64.7). These are measurements of the adapted model. The present implementation covers static multi-view geometry and the original correspondence head. The uncertainty in reconstructing the full training objective, the optional solver recipe and any gains from the principal-point proposal remain open. [Conference §4.6 and Tables 7–8][paper]

The linear readout adds 4,098 trainable scalars and their optimizer state. Its matrix multiply is small beside a joint backbone forward. Frozen features can be cached per scene and view order for this head-only fit. Cache invalidation is necessary after a crop, scene regrouping or backbone change. Cloud validation still requires depth decoding and output storage.

## Review record

Pseudocode traces and document review do not reproduce the published models or scores.

[paper]: https://openaccess.thecvf.com/content/CVPR2025/papers/Wang_VGGT_Visual_Geometry_Grounded_Transformer_CVPR_2025_paper.pdf
[sup]: https://openaccess.thecvf.com/content/CVPR2025/supplemental/Wang_VGGT_Visual_Geometry_CVPR_2025_supplemental.pdf
[dust]: https://arxiv.org/html/2312.14132v3
[fast]: https://arxiv.org/abs/2501.13928v2
[agg]: https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/models/aggregator.py
[attn]: https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/layers/attention.py
[model]: https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/models/vggt.py
[load]: https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/utils/load_fn.py
[demo]: https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/demo_colmap.py
[dpt]: https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/heads/dpt_head.py
[cam]: https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/heads/camera_head.py
[pose]: https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/utils/pose_enc.py
[rot]: https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/utils/rotation.py
[geom]: https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/utils/geometry.py
[act]: https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/heads/head_act.py
[tracker]: https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/heads/track_modules/base_track_predictor.py
[tb]: https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/heads/track_modules/blocks.py
[th]: https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/heads/track_head.py
[norm]: https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/training/train_utils/normalization.py
[labels]: https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/training/data/track_util.py
[cfg]: https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/training/config/default.yaml
[trainer]: https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/training/trainer.py
[loss]: https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/training/loss.py
[ba]: https://github.com/facebookresearch/vggt/blob/a288dd0f14786c93483e45524328726ab7b1b4ce/vggt/dependency/np_to_pycolmap.py
