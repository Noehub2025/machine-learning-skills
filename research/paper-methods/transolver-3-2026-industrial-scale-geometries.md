# Transolver-3 on industrial-scale geometries

Hang Zhou, Haixu Wu, Haonan Shangguan, Yuezhou Ma, Huikun Weng, Jianmin Wang and Mingsheng Long, International Conference on Machine Learning, 2026. How can one predict a field at every cell of a mesh that exceeds device memory, while letting every cell influence the prediction?

## What fits, and what changes

A mesh divides a shape or surrounding space into small elements called **cells**. A **field** gives a physical quantity, such as pressure or velocity, at each location. Transolver-3 moves two learned projections from mesh cells to a small collection of weighted averages called **slices**. Returning information from slices to individual cells is called **deslicing**. The model can process a mesh in pieces. Within a layer, each piece contributes to the same numerator and denominator for each slice. Training goes one step further and samples cells, which changes the learning objective. At inference, visiting all reference cells at every layer restores the full mesh's influence. Once those states are cached, a user can query an individual cell or decode the entire field in chunks. [Paper, §§3–4][paper]

The authors report field predictions on DrivAerML car geometries with volumes reaching roughly 160 million cells. Their capacity test for a **single training pass** on one 40 GB A100 graphics processing unit (GPU) reached about 2.9 million cells. Their usual DrivAerML training example contained 100,000 cells. The approximately 8.8 million *surface* cells were used for force integration. These numbers describe different operations. The released volume loader visits at most 20 of the usual 400 parts at evaluation, including when no cache cap is specified. Use the layer-wise algorithm below to reconstruct the full-resolution procedure. [Paper, Figures 1, 5–6 and Appendix A.1][paper] [Volume loader][vdata]

### Where the method comes from

Wu et al.'s 2024 Transolver assigns each cell to several slices, takes a weighted **mean over cells** for each slice, applies attention between slices, and sends the updated slices back using the original assignments. Luo et al.'s Transolver++ adds local adaptive assignments and parallelizes across devices. Zhou et al. describe the ++ implementation as omitting the separate value projection to save memory. Transolver-3 retains that projection and changes where it runs. The independently studied formulation by Hu et al. separates gather and return assignments and tests removing attention between slices. Transolver-3 needs neither of Hu's changes. It retains tied assignments and attention between the slices. Full-mesh repetition with bounded device memory is a system contribution. [2024 method and release](transolver-2024-physics-attention-on-general-geometries.md) [Transolver++](https://arxiv.org/abs/2502.02414) [Hu study](transolver-linear-2026-physics-attention-as-linear-attention.md) [Zhou, §§3–4][paper]

Figure 2(a) shows the two projections crossing matrix multiplies. The softmax that assigns cells stays in place. Panel (b) shows sequential tile accumulation followed by one attention operation and a return pass. Panel (c) shows one subset for the entire training pass, with residual connections around attention and the feed-forward network. Figure 3's arrows connect each layer to its own cache. To build layer two's state, a cell first needs the *global* state from layer one. A complete forward run on each isolated piece followed by concatenation misses this dependency. [Figures 2–3][paper]

## Reconstruct the operator

A **reference** is one case at one operating condition. It has unique cell identifiers and a feature row per valid cell. **Queries** have the input features available at prediction time, including the surface normal when required. Cell identifiers, areas and labels stay aligned through every reorder. Exclude padding before all reductions. Never merge different cases. In the released DrivAerML surface model, the inputs are three coordinates and three normal components, and outputs are pressure and three wall-shear components. The separate volume model maps three coordinates to one pressure coefficient and three velocity components. Those coordinate-only volume inputs assume the benchmark's operating conditions. Both pinned DrivAerML loaders pass raw cell coordinates (and raw surface normals) to the network and standardize the targets using training statistics. Appendix A.2 describes min–max position normalization and optional scaling as a general practice. Match the chosen checkpoint when preparing reference and query rows. [Surface entry point][surface] [Volume entry point][volume]

Let $N$ denote the number of cells participating in one pass, $M$ slices per head, $C$ hidden channels, $H$ heads, and $d=C/H$ channels per head. For one head with assignment matrix $W\in\mathbb{R}^{N\times M}$, $D=\operatorname{diag}(W^\top\mathbf{1})$. With positive masses and no numerical offset, the original projected mean is $D^{-1}W^\top(XA+\mathbf{1}b^\top)=(D^{-1}W^\top X)A+\mathbf{1}b^\top$. Dividing applies to **each slice row**. Read Equations 3–4 in this orientation for row-major tensors. The return identity is $(WS')B=W(S'B)$. Different heads may have different assignments. Split the original output matrix into head blocks, sum the contributions, and add its bias once. These equalities require the same inputs, assignments, weights, axis, and normalization. Moving a nonlinear activation, cellwise dropout, or an arbitrary bias across an unnormalized sum can change the function. [Equations 1–5 and Algorithm 1][paper] [Projection and bias implementation][model]

Below, the input to each attention sublayer is already normalized **per cell across channels**; the two layer normalizations have separate learned scales and offsets. A row softmax subtracts the row maximum before exponentiation. Affine maps have their indicated biases. Parameters belong to one layer and are shared over cells, tiles and calls. Within the released layer the routing map from head coordinates to slice logits and the three attention maps are shared across heads. Each head has its own input projections, temperature and part of the output matrix. Use finite inputs, a nonzero finite temperature, nonempty active cells, positive tile size, and a width divisible by the number of heads. The release initializes each temperature to 0.5 and uses it directly. The portable arithmetic below accumulates in at least 32-bit floating point.

```text
weights(U, l):                                  # U[t,C], l is one layer
    for head h:
        # Equivalent to (U @ A[h] + a[h]) @ R + r. Fuse for this parameter version.
        logit[h] = U @ (A[h] @ R) + (a[h] @ R + r)
        require finite logit[h] and finite nonzero temperature[h]
        W[h] = softmax_rows(logit[h] / temperature[h])     # t rows, each sums over M
    return W

stats(U, l):                                    # one tile of one case
    W = weights(U, l)
    for h:
        mass[h,:] = sum_rows(W[h])                         # [M]
        raw = transpose(W[h]) @ U                          # [M,C]
        num[h] = raw @ Vinput[h] + mass[h,:,None] * v_bias[h]   # [M,d]
    return num, mass

finish(num, mass, eps, l, mode):                # summed over every participating tile
    require finite num and mass, mass >= 0, eps >= 0, every mass + eps > 0
    S = num / (mass[:,:,None] + eps)                       # [H,M,d]
    for h:
        q,k,v = S[h] @ Q, S[h] @ K, S[h] @ V
        P = softmax_rows(q @ transpose(k) / sqrt(d))       # over source slices
        T[h] = dropout(P, l.p, mode) @ v
        E[h] = T[h] @ O[h]                                 # [M,C]
    require finite S and E
    return S, E

advance(F, E, l, mode):                          # F[t,C]; IDs keep their order
    W = weights(LayerNorm1_l(F), l)
    G = F + dropout(sum_over_heads(W[h] @ E[h]) + out_bias_l, l.p, mode)
    return G + affine2_l(GELU(affine1_l(LayerNorm2_l(G))))

block(F, tiles, l, eps, mode):                    # disjoint lists of local row indices
    num = zeros(H,M,d); mass = zeros(H,M)
    for I in tiles covering each row of F once:
        a,b = stats(LayerNorm1_l(F[I]), l); num += a; mass += b
    _,E = finish(num, mass, eps, l, mode)
    for I in the same partition: G[I] = advance(F[I], E, l, mode)
    return G
```

The pseudocode uses the released **chunk** convention. The forward primitives GELU (Gaussian error linear unit) and layer normalization act on individual rows. The published training optimizer is AdamW (Adam with decoupled weight decay). The chunk path adds $10^{-5}$ to each slice-mass denominator and the value bias is multiplied by mass before division. Thus for mass $m$ the bias contributes $mb/(m+\epsilon)$. The released single-tensor branch instead applies the affine projection *after* division, adding $b$ directly. Their difference is $b\epsilon/(m+\epsilon)$, potentially visible in a nearly empty slice. The mathematical equivalence in the paper uses ideal normalization and linear maps. With a positive offset, a zero-mass row has zero gathered value in the chunk path and still participates in slice attention. To reproduce ideal normalization, fail or recompute in higher precision if a mass vanishes. Appendix A.4 describes 32-bit accumulation. An overflow bound does not control cancellation or rounding. [Algorithm 1 and Appendix A.4][paper] [`forward`, `chunk_stats`, and `chunk_deslice_to_out`][model]

**Hand check.** Take one head, one slice, normalized feature projections yielding scalar inputs 2, 4 and 10, with identity value and output maps, zero biases and zero offset. Tiles of sizes two and one contribute $(6,2)$ and $(10,1)$. Both dense evaluation and global tiling return $16/3$ to every cell before the residual. Averaging local means returns $(3+10)/2=6.5$. For a learned value bias of 1 and an illustrative offset of 1, the first route yields $(16+3)/4=4.75$, while adding the bias after dividing yields 5. A gradient from even the last output can reach the value projection and the features in the first tile through the global mean. Rebuilding the weights for the return pass must preserve both gradient paths.

For checkpointed training, discard the tile's intermediate weights, recompute them for deslicing and again as needed in backward, and retain the computation graph through the global sums. Reuse the original random draws when replaying a stochastic operation for backward. The default DrivAerML configuration has zero dropout. All sums, feature transformations and residuals must be differentiable in training. At evaluation, disable dropout and gradients. One device can accumulate tiles sequentially. If a programmer splits **one reference** over devices, sums of both numerator and mass across those devices must complete before attention. Distributed data parallel training of independent examples instead reduces **parameter gradients**. The release uses the latter in its training launcher. [Figure 2 and Algorithm 1][paper] [Training blocks][model] [Training entry points][repo]

## Train on whole cases or random subsets

Split by simulation case before sampling cells. A new subset on each training visit changes both the field labels entering the loss and the contextual states used to predict them. Even for uniformly drawn rows, the gradient of the expected subset loss generally differs from the gradient on the full mesh. A rare region can be absent from an entire update. Favor a larger subset only if its extra context lowers held-out field or force error sufficiently for the cost. [§3.2, Table 6 and Appendix A][paper]

```text
embed(x, c, net):                               # rowwise; base model has no condition branch
    pre = x @ Win + bin
    if net.has_condition: pre += broadcast_rows(c @ J, len(x))
    return GELU(pre) @ Wembed + bembed + learned_placeholder

head(F): return LayerNormLast(F) @ Wfield + bfield

train_step(net, case, n, tile_size, eps, objective, opt, current_lr):
    IDs = case.valid_cell_IDs; require 0 < n <= len(IDs)
    I = uniform_draw_without_replacement(IDs, n)     # retain drawn order
    F = embed(case.x[I], case.condition, net)
    tiles = consecutive_groups(0 .. n-1, at_most=tile_size)
    for l in net.layers: F = block(F, tiles, l, eps, train)
    pred = head(F)                                  # standardized output [n,Cout]
    target = (case.physical_y[I] - train_center) / train_scale
    if objective == squared: loss = sum((pred-target)^2) / number_of_elements(pred)
    else:                                           # relative norm on this standardized case
        require norm(target) > 0
        loss = norm(pred-target) / norm(target)
    gradients = backward(loss, trainable_parameters_only)
    require finite loss and gradients
    gradients = clip_global_norm(gradients, 1)
    candidate = AdamW_candidate(opt, trainable_parameters_only, gradients, current_lr)
    require finite candidate parameters and moments and all candidate temperatures != 0
    # Check critical derived quantities before replacing the live parameters (portable guard).
    for l in candidate.layers: require finite fused routing matrix and bias for every head
    verify = embed(case.x[I], case.condition, candidate)
    for l in candidate.layers: verify = block(verify, tiles, l, eps, eval)
    require finite head(verify) before commit; on failure discard candidate and stop this trial
    commit(candidate); assign new immutable model version; discard caches of the old version
    return loss, I, pred
```

Here `norm` is the Euclidean norm over selected rows and output channels. The portable relative-loss route makes the target units and aggregation explicit; the paper specifies relative $L_2$ and standardized targets, without resolving all optimization details per field. Evaluate physical fields after reversing the target scaling. Positive training scales are required. In the worked example, drawing IDs $[7,2]$ produces predictions ordered $[7,2]$; pairing them with labels ordered $[2,7]$ changes the optimization even though both refer to the same cells. All layers see the same subset. Each iteration draws again. The optimizer candidate contains updated moments and a complete candidate model with unchanged frozen parameters. Start from trainable parameters, optimizer moments and schedule position suitable for the chosen recipe. For exact resumption retain the sampler and random-generator states as well. A rejected update leaves parameters, optimizer moments, schedule position and existing caches intact. Stop the failed trial. If a retry is chosen, reuse the saved rows and random draws at the same update index, recording any change of rate. Advance the schedule only when the update commits. The extra candidate forward pass is a portable safeguard and adds one subset evaluation per attempted update; the released trainers step after clipping without this check.

For fresh training the released model's final initialization pass draws every linear weight from a truncated normal with standard deviation 0.02 and zeros linear biases, overriding the slice map's earlier orthogonal initializer. Layer normalization starts at scale one and offset zero. The learned embedding offset is separately drawn uniformly from zero to $1/C$ and the routing temperatures start at 0.5. A trained checkpoint replaces those initial values. [Model initialization][model]

Table 9 gives 500 epochs, batch size one, AdamW, initial rate $10^{-3}$, 5% warmup then cosine decay to $10^{-6}$, weight decay 0.05 and gradient clipping at 1. Hidden width is 256, with eight heads and 64 slices. National Aeronautics and Space Administration Common Research Model (NASA-CRM) uses the full surface and 24 layers. AhmedML and DrivAerML use 100,000-cell subsets and respectively 16 and 24 layers. For its own DrivAerML code the author provides two different paths. [Appendix A.3][paper] [Release configuration and scripts][repo]

| Detail | What the pinned release actually does |
| --- | --- |
| Geometry | Offline striding writes rows in part $k$. Recover the original zero-based cell ID of local row $j$ as $k+jK$ within its run. After training subsampling with offset $r$, sampled row $j$ maps to $k+(r+4j)K$. No explicit ID array is written. The preparation scripts use $K=20$ for the surface and $K=400$ for the volume. Training picks one part randomly, then takes every fourth row from a random offset. Surface offsets are 0–3. Volume uses inclusive 0–4, so offset 4 repeats residue 0 after dropping its first row. This is structured sampling and can depend on original cell order. |
| Optimization | Both trainers sum squared residuals over all standardized target elements, divide once by their count, clip at 1 and step AdamW. Both use an epochwise cosine scheduler down to 1% of the initial rate; these functions do not implement the Table 9 warmup. Scripts request 800 surface epochs with one launched process despite four visible devices, and 600 volume epochs with four processes. Volume uses 16 layers; surface uses 24. |
| Identity and validation | Loaders derive labels and features from matching parts. The supplied split file contains 399 training entries and 50 test entries. The training loader returns a one-element tile list per example; the model also accepts multiple tiles for one case. The training entry points construct a loader from the split's test list and periodically call it for evaluation. For a new comparison, reserve a separate validation split for selection and evaluate held-out cases once. |

[Data preparation at the pinned revision](https://github.com/thuml/Transolver-3/tree/ef4fee9fa08dbfc5af13f9d9b42202dfb34dba37/data) [Training blocks][model] [Surface trainer][strain] [Volume trainer][vtrain] [Surface loader][sdata] [Volume loader][vdata] [Launch scripts][scripts]

## Build and use an inference cache

Freeze the complete model and its preprocessing. At layer $l$, re-embed one reference chunk and replay earlier layers with their **completed global** states, accumulate its contribution to layer $l$, then release it. Only after visiting the entire reference can the next cache entry be published. This trades repeated computation for low device storage. Alternatively, spill every cell's hidden state to host storage between layers; that saves prefix replay and costs storage and transfers proportional to $NC$. Neither implementation requires concurrent residency of the whole mesh on one GPU. [§3.3 and Figure 3][paper] [Caching and decoding models][cache]

```text
build(net, ref, selected_IDs, eval_spec):
    # IDs are unique active IDs of ONE case; all for exact, a specified subset for estimated states
    require selected_IDs nonempty, all in ref, and model frozen in evaluation mode
    key = (net.version, ref.case_ID, tuple(ref.condition), ref.input_revision, identity(selected_IDs),
           eval_spec.preprocessing_revision, eval_spec.eps, eval_spec.arithmetic, "projected")
    local = []
    for l in 0 .. L-1:
        num = zeros(H,M,d); mass = zeros(H,M)
        for I in disjoint_bounded_groups(selected_IDs):
            F = embed(ref.x[I], ref.condition, net)
            for j in 0 .. l-1: F = advance(F, local[j], net.layers[j], eval)
            a,b = stats(LayerNorm1_l(F), net.layers[l]); num += a; mass += b
        _,E = finish(num, mass, eval_spec.eps, net.layers[l], eval)
        append(local, E)
    publish_complete(key, local); return Cache(key=key, entries=local, kind="projected")

decode(net, ref, queries, cache, selected_IDs, eval_spec):
    expected = (net.version, ref.case_ID, tuple(ref.condition), ref.input_revision, identity(selected_IDs),
                eval_spec.preprocessing_revision, eval_spec.eps, eval_spec.arithmetic, "projected")
    require cache.key == expected and net still frozen in evaluation mode
    require cache.kind == "projected", length(cache.entries) == L, all entries finite
    for (query_IDs, x) in bounded_groups(queries):   # same case, condition and preprocessing
        F = embed(x, ref.condition, net)
        for l in 0 .. L-1: F = advance(F, cache.entries[l], net.layers[l], eval)
        y = head(F) * train_scale + train_center
        require finite y; yield (query_IDs, y)      # physical field in original cell identity

predict_field(net, ref, query_map, mode, k, eval_spec):
    if mode == exact: R = all_valid_IDs(ref)
    else: R = uniform_draw_without_replacement(all_valid_IDs(ref), k)   # 0 < k <= N
    cache = build(net, ref, R, eval_spec)
    for ids,y in decode(net, ref, query_map, cache, R, eval_spec):
        write_each_by_ID(output, ids, y)             # require each requested ID exactly once
    return output in requested order
```

An exhaustive, disjoint traversal yields the same mathematical states as the corresponding dense operator with the same denominator and biases. This follows layer by layer from equal global sums and identical rowwise transformations. Floating-point summation order may differ. Here model version identifies the architecture and exact weights, and input revision identifies all referenced feature rows. The preprocessing revision includes feature and condition transformations and target units. Immutable snapshots allow repeated calls to reuse a cache with matching identifiers. A change to any conditioning input, weights, normalization, or reference coverage invalidates a dependent cache. Query order alone does not change it. Construct a replacement privately and publish only after the whole build succeeds. Predictions beyond the training domain remain unvalidated.

The smaller-reference branch is an explicit **Monte Carlo estimate** proposed here for a budgeted alternative. It samples a fixed subset for the entire build and decodes the requested full mesh from its states. At zero offset a common expansion factor cancels in the ratio of estimated totals. With positive offset, the code implements normalization on the **subset**; to estimate the full totals for fixed layer inputs and equal inclusion probability $k/N$, multiply *both* totals by $N/k$ before adding the offset. Even unbiased totals do not make their ratio, the nonlinear attention, or the final field unbiased. Coverage of rare high-gradient regions matters. The author's optional `max_ref_chunks` instead takes the first enumerated parts per run and layer. It does not implement uniform Monte Carlo sampling. [Figure 9(a)][paper] [Evaluation loop][vtrain]

The paper caches a projected, post-attention state for efficient decoding. The release's outer loop accumulates `chunk_stats` per run, divides once and caches **pre-attention** $S$ at each layer. Its decoder must run `slice_attend(S)` and the output projection again on each query batch. In a frozen deterministic model this yields the same result as caching each head's projected $E$, with a different cost and cache layout. The cached paths both load the same checkpoint. The volume loader first slices the *lexicographically* sorted filenames to 20 parts, then sorts that retained set numerically. The same loader feeds cache building and query decoding. Thus the default volume evaluation covers at most about 5% of the usual prepared rows. A faithful full-mesh evaluation needs all parts in both passes and an inventory by case and original ID. The scripts return error summaries; the field-emitting caller above is a reconstruction. [`_CachingBlock`, `_DecodingBlock` and their callers][cache] [Volume loader][vdata] [Volume entry point][volume]

**Hand check.** For one slice with prior scalar features 2, 4 and 10, a reference containing only the 10 yields a value of 10 for *all three* queries under the simplified identity maps. Decoding more queries cannot change that statistic. An exhaustive reference gives $16/3$. In a second layer, computing statistics from the original untouched inputs omits the first layer's residual and transformations. For stride-two output parts $[0,2]$ and $[1,3]$, emitting them in file order would silently turn cell 1's prediction into cell 2's. Scatter by original identifiers before comparison or force integration.

### Measure fields and forces separately

```text
evaluate_case(pred_by_ID, truth_by_ID, groups, optional_surface):
    require identical nonempty ID set and physical units, all predictions and truth finite
    for each field g in groups:
        err[g] = sqrt(sum_over_IDs_and_components((pred[g]-truth[g])^2)
                      / sum_over_IDs_and_components(truth[g]^2))    # positive denominator
    if surface integration requested:
        F = zeros(3)
        for i in all_surface_IDs:
            # p in pressure units; tau is signed wall traction vector in the chosen convention
            F += area[i] * (-(pred.p[i]-p_infty) * outward_normal[i] + pred.tau[i])
        denom = 0.5 * density * speed_infty^2 * reference_area; require denom > 0
        return Evaluation(error=err, coefficient={drag: dot(F,drag_unit)/denom, lift: dot(F,lift_unit)/denom})
    return Evaluation(error=err, coefficient={})
```

Average each case's relative error across test cases, then multiply by 100 for the reported percentages. Compute coefficient $R^2$ against the reference coefficients **across cases**, requiring positive reference variance. Mean absolute coefficient error has different units and aggregation. For a two-cell surface with areas 1 and 3, parallel outward normals, pressure deviations 1 and 2, and zero shear, the normal component of force is $-7$ in consistent units. A cell count or unsigned shear magnitude cannot replace the signed, area-weighted field. The release's evaluation computes relative errors on inverse-scaled scalar pressure and **vector magnitude**, and averages per-query-batch ratios. A reversed velocity vector can yield zero magnitude error. Unequal chunk denominators make the mean of their ratios differ from the whole-case ratio. The release does not compute the paper's surface force coefficients in these trainers. [Appendix A.2, Equations 7–12][paper] [Surface metrics][strain] [Volume metrics][vtrain]

## Evidence, costs, and possible explanations

| Measurement | Conditions and result |
| --- | --- |
| Field error | Table 4 reports the lowest relative error for Transolver-3 in nine of ten fields. NASA-CRM surface pressure and skin friction are 8.71% and 5.85%. AhmedML volume pressure favors Anchored-Branched Universal Physics Transformers (AB-UPT), 2.07% versus 2.16%. On DrivAerML, surface pressure, volume velocity, wall shear and volume pressure are 3.71%, 4.14%, 5.85% and 5.72%. Table 10 gives three-repeat standard deviations for Transolver-3 (0.01 to 0.05 percentage points) and lists 8.72% for NASA-CRM pressure. It supplies no paired differences across methods. |
| Data and operating range | NASA-CRM has 105 training and 44 test cases with roughly 400,000 surface cells. AhmedML has 400/50/50 train/validation/test cases and about 1 million surface and 20 million volume cells per case. DrivAerML starts from 400/50/50, with only 34 validation cases carrying results. Appendix A.1 describes roughly 140 million volume cells per case and 8.8 million surface points, while Table 3 and Figure 9 use roughly 160 million for the upper volume workload. An additional aircraft pressure comparison on roughly 300,000 points with 100,000-cell training subsets gives 5.80% versus 6.40% for ++. This does not measure shock location or transient stability. |
| Resolution and force | Figure 5 plots reference against predicted DrivAerML coefficients. The left **drag** panel gives $R^2=0.972$, the right **lift** panel 0.985; reported AB-UPT values are 0.963 and 0.975. Figure 9(a) varies the number of volume reference cells and plots pressure/velocity relative errors. The curves flatten as coverage grows. Panel (b) varies the number of surface evaluation cells and reports absolute coefficient errors, generally decreasing with more cells. The latter changes the numerical integration as well as its sampling of field errors. Table 6 reports field results from changing *training* subset size: volume pressure improves from 7.94% at 1,000 to 5.72% at 100,000. |
| Memory and time | For 800,000 training inputs, changing the tile from 800,000 to 100,000 to 5,000 cells gives 22.16, 12.28 and 11.04 GB, with 404, 429 and 1,307 ms latency (Table 5). Figure 8 compares attention compute and A100 inference latency at increasing cell counts. The paper summarizes about 20% less arithmetic and 60% lower attention latency. Table 8 compares complete DrivAerML costs on one A100: Transolver-3 versus AB-UPT uses 12.5 versus 10 GB and 36 versus 40 GPU-hours in training, then 6.0 versus 11.2 GB and 260 versus 220 seconds at inference. An isolated attention speedup does not predict the time for building and using the cache. |

[Tables 3–10, Figures 5–9 and Appendices A–B][paper]

Figures 7 and 11–15 show selected cases with signed error colors or velocity cross-sections. Figure 10 plots first-layer assignment weights on one surface: different regions carry high weight for different slices. These figures locate regional differences and possible trouble spots. They do not identify a unique physical law for each learned slice. The starred baselines in Table 4 use chunk-independent inference on large inputs; some baselines come from prior studies with different recipes. Dense global context, retention of a value projection, different depth, training and data exposure can all affect field error. A discriminating test would hold parameters, training subset, budget, cases and loss fixed, switch only reference coverage at evaluation, then separately retrain with and without the value projection. Compare forces and fields on the same geometry splits. [Table 4 footnote and Appendix A.3][paper]

For fixed head count, moving the two dense channel projections changes their leading work from $O(NC^2)$ to $O(MC^2)$ in the paper's idealized layer. Routing and both weighted multiplies still visit cells, requiring $O(NMC)$ in the paper's single-head notation. Attention between slices costs $O(M^2d)$ per head for mixing plus projections. With $t$ cells per tile, the release's weight buffer is $O(HtM)$ and per-tile raw sums have shape $H\times M\times C$. Its chunk loop projects slice values and computes output projection per tile; include repeated small multiplies, two routing passes and backward replay in time estimates. Residuals, feed-forward activations, optimizer state, parameters, gradients, raw data, transfer buffers and requested field outputs still need storage. Weights are shared over tiles, so reducing tile size does not reduce parameter count. For perspective, one $10^8\times128$ array at four bytes per entry is 51.2 decimal GB before any gradient storage. The replay cache builder above visits all reference cells at every layer and executes $L(L-1)/2$ earlier layer applications per reference chunk across its build; decoding uses $L$ more per query chunk. Caching projected head states costs $O(LHMC)$ values per case versus $O(LHMd)$ for normalized tokens. Validation with a full cache can dominate a small-subset training step. Track end-to-end peak device and host memory, data reads, cache build, decode and optimizer time separately. [Tables 1–2, 5, 8][paper] [Chunk methods][model] [Cache implementation][cache]

## Transfer to changing flow conditions

Direct reuse requires the corresponding task checkpoint, input coordinates, normal convention, field units and target scales. A fixed-condition volume checkpoint cannot distinguish identical geometry at two freestream conditions if it sees only the same coordinates. A force-only dataset supplies no cellwise supervision for the published objective. A transient trajectory additionally requires state/history and time information. AB-UPT offers a nearby alternative when separate geometry, surface and volume branches with sampled anchors fit the available inputs. That architecture changes the information pathway and requires its own training. [Release and checkpoint descriptions][repo] [AB-UPT, Figure 4](https://openreview.net/pdf?id=nwQ8nitlTZ)

**Proposed adaptation.** If new operating conditions and matched field labels are available, add a scalar or vector of measured conditions to the first affine map, using the `J` branch in `embed`. Choose a training-only reference condition (for example the original freestream speed) and positive training-only scales. Center conditions relative to that reference. Keep their units and inference-time availability fixed. The original rows still take their existing path. This exposes a cause of field variation without requiring a new mesh representation.

```text
case_view(case, transform, supplied_condition):
    c = (supplied_condition - transform.reference) / transform.positive_scales
    require finite c and same dimension and units as training
    view = shallow_copy(case); view.condition = c
    view.ref = shallow_copy(case.ref); view.ref.condition = c       # used by build AND decode
    return view

score_cases(model, cases, condition_by_ID, transform):
    snapshot = frozen_eval(model); out = {}
    for case in cases:
        v = case_view(case, transform, condition_by_ID[case.ID])
        y = predict_field(snapshot, v.ref, v.queries, exact, unused, spec)
        out[v.ID] = evaluate_case(y, v.truth, fields, v.optional_surface)
    return out

passes(cases, scores, control_scores, limits):
    require nonempty cases, identical IDs/units, finite candidate and control scores; include base control
    error = mean(scores[v.ID].error[limits.primary_field] for v in cases)
    best = min(mean(ctrl[v.ID].error[limits.primary_field] for v in cases)
               for ctrl in control_scores.values())
    retained = cases at reference condition; require nonempty
    ok = error + limits.minimum_gain <= best
    for metric in limits.retention_metrics:
        cand_err = []; base_err = []
        for v in retained:
            for out, buf in [(scores[v.ID], cand_err), (control_scores["base"][v.ID], base_err)]:
                if metric is a field: append(buf, out.error[metric])
                else: append(buf, abs(out.coefficient[metric] - v.truth_coefficient[metric]))
        ok = ok and mean(cand_err) <= mean(base_err) + limits[metric]
    return ok

condition_trial(base, train_cases, validation, transform, budget, rate, limits, validation_controls):
    net = copy(base); net.has_condition = true; assign distinct version to changed architecture
    J = zeros(num_condition_features, first_affine_width); attach J to net
    freeze all base parameters and existing scalers; mark only J trainable
    opt = fresh AdamW over J only, weight decay 0
    for case in preservation_cases including zero and nonzero standardized conditions:
        v = case_view(case, transform, case.measured_condition)
        old = predict_field(frozen_eval(base), v.ref, v.queries, exact, unused, spec)
        new = predict_field(frozen_eval(net), v.ref, v.queries, exact, unused, spec)
        require same IDs, finite fields, and elementwise abs(old-new) <= limits.numeric_tolerance
    enable training mode on live net with only J trainable
    for update in 1 .. budget:
        case = next_case_from(train_cases)
        v = case_view(case, transform, case.measured_condition)
        train_step(net, v, n, tile_size, eps, squared, opt, rate[update])
    scores = score_cases(net, validation, measured_values_by_ID, transform)
    # validation_controls already scored the fixed controls on these validation cases
    if passes(validation, scores, validation_controls, limits): return net, scores
    return base, scores

confirm_locked_model(base, selected, fixed_controls, untouched_test, transform, limits):
    if selected is base: return base, "validation rejected change"
    scores = score_cases(selected, untouched_test, measured_values_by_ID, transform)
    for name,model,condition_by_ID in fixed_controls:        # includes base; defined before testing
        ctrl[name] = score_cases(model, untouched_test, condition_by_ID, transform)
    if passes(untouched_test, scores, ctrl, limits): return selected, scores
    return base, scores
```

Here `frozen_eval` makes a read-only evaluation snapshot of the current parameters. It preserves the trainability of the live trial model. A failed preservation or numerical check aborts the trial, returns the intact base model, and records the failed case or update. Each control uses the same scoring loop and cell identifiers. Compute base scores with the copied checkpoint before fitting. Run each control with its assigned condition values, score the same validation cases, and pass the resulting tables into the trial. When $J=0$, every old preactivation and field is preserved for finite conditions. At the first update $\partial\mathcal{L}/\partial J=c^\top\sum_i (\partial\mathcal{L}/\partial\mathrm{pre}_i)$ for a single broadcast condition row. Only $J$ can change, and differing conditions can drive different responses immediately when the summed residual gradient is nonzero. At the reference condition $c=0$ the frozen base path is preserved even after training. With constant, missing or case-identifier-like metadata this experiment cannot establish transferable condition dependence. The added parameters cost one condition-width by first-layer-width matrix, with one condition projection per case and a row addition. Cache keys must now distinguish conditions on the same geometry.

Compare frozen-checkpoint predictions, an identically trained control given the same nonzero constant condition for every case, and a control with condition assignments shuffled between cases. Apply each control's condition rule in training and validation, with identical geometry splits, update counts and subset IDs; fixed permutations and random seeds make repeats comparable. Include repeated geometries measured under different conditions, hold out whole geometries, and report field errors by condition and signed force error when applicable. Declare minimum gains and maximum acceptable original-condition regressions from engineering tolerances before fitting. Run the original recipe first; then give each trainable alternative the same budget to select a rate. For the new zero-initialized matrix, start the rate search from the base training rate and smaller candidates. Choose warmup length by initial update-to-activation size and instability; cap duration by held-out improvement at equal processed-cell budgets, then decay the rate as improvement stalls. Record the full chosen schedule, validation frequency, storage and cache-rebuild cost. Use validation to select one candidate (lowest primary error among those passing all limits, break ties by fewer updates). Lock it, the controls, their condition assignments and the limits before calling `confirm_locked_model` once on untouched test geometries. A failure there ends the comparison. If improvement vanishes when conditions are shuffled, that supports a role for the measured conditions; if true and shuffled conditions perform alike, or force/retention limits fail, reject deployment of the change. This adaptation has no measured result here.

## Source and review record

The supplied 22-page proceedings file matches the publisher's PDF byte for byte. Page numbers above are internal PDF pages. The author's June 26, 2026 code snapshot covers DrivAerML; the precise runs behind the paper's tables, full-volume release results, and NASA-CRM/AhmedML training pipelines cannot be reconstructed from those scripts alone. No model, checkpoint, benchmark or proposed adaptation was run for this study. Source inspection and versions Independent review record

[paper]: https://proceedings.mlr.press/v306/zhou26ay.html
[repo]: https://github.com/thuml/Transolver-3/tree/ef4fee9fa08dbfc5af13f9d9b42202dfb34dba37
[model]: https://github.com/thuml/Transolver-3/blob/ef4fee9fa08dbfc5af13f9d9b42202dfb34dba37/models/Transolver_chunk_opt_matrix_mul.py
[cache]: https://github.com/thuml/Transolver-3/blob/ef4fee9fa08dbfc5af13f9d9b42202dfb34dba37/models/Transolver_chunk_opt_matrix_mul_amortize.py
[surface]: https://github.com/thuml/Transolver-3/blob/ef4fee9fa08dbfc5af13f9d9b42202dfb34dba37/main_drivaerml_surface.py
[volume]: https://github.com/thuml/Transolver-3/blob/ef4fee9fa08dbfc5af13f9d9b42202dfb34dba37/main_drivaerml_volume.py
[strain]: https://github.com/thuml/Transolver-3/blob/ef4fee9fa08dbfc5af13f9d9b42202dfb34dba37/train_surface.py
[vtrain]: https://github.com/thuml/Transolver-3/blob/ef4fee9fa08dbfc5af13f9d9b42202dfb34dba37/train_volume.py
[sdata]: https://github.com/thuml/Transolver-3/blob/ef4fee9fa08dbfc5af13f9d9b42202dfb34dba37/dataset/dataset_drivaerml_surface_numpy_chunk.py
[vdata]: https://github.com/thuml/Transolver-3/blob/ef4fee9fa08dbfc5af13f9d9b42202dfb34dba37/dataset/dataset_drivaerml_volume_numpy_chunk.py
[scripts]: https://github.com/thuml/Transolver-3/tree/ef4fee9fa08dbfc5af13f9d9b42202dfb34dba37/scripts
