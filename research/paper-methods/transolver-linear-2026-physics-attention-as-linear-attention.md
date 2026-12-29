# What Transolver keeps when slice attention is removed

Wenjie Hu, Sidun Liu, Peng Qiao, Zhenglun Sun and Yong Dou, *Transolver Is a Linear Transformer: Revisiting Physics-Attention Through the Lens of Linear Attention*. The supplied paper occupies pages 408–416 of the 2026 proceedings of the Association for the Advancement of Artificial Intelligence (AAAI) conference. The authors' January 7, 2026 preprint includes the appendices. [Proceedings][paper] · [Preprint and revision history][history]

## Conclusion and scope

A point on a mesh can receive information from distant points without directly comparing every pair. One set of weights gathers point values into a few summaries. A second set mixes those summaries back into the prediction at each point. Hu et al. show how to write the 2024 Transolver in this form **with its learned attention between summaries still present**. They then train a different model, the Linear Attention Neural Operator (LinearNO), with independently learned gather and return weights and no attention between summaries. Its reported field errors are lower on all six main partial differential equation (PDE) benchmarks. The experiment that unties the weights also changes how they are normalized. Removing slice attention has mixed effects when the weights remain tied. [Main paper, pp. 410–414][paperpdf] · [Full ablations, Table 10][ablation]

For a large mesh, this gives two practical decisions. A trained Transolver can be re-expressed exactly while keeping its weights, denominators and intermediate attention. Replacing that attention with the identity and learning new weights calls for a comparison on the intended task. Linear cost counts points at fixed model size. The map from geometry and input fields to the predicted field is nonlinear. The results do not establish conservation of mass, momentum or energy. [Eqs. 1–9 and Theorem 1][main] · [Original Transolver study](transolver-2024-physics-attention-on-general-geometries.md)

## The change in one head

Consider one independently processed mesh with $N>0$ points. Every point has coordinates and the input information available at prediction time. The hidden representation has width $C$. A head works with $d$ channels and $M>0$ summaries, called slices. A row represents one point throughout the calculation. Its identifier (ID) stays attached to predictions and labels. Let $Q,K\in\mathbb R^{N\times M}$ denote *normalized weights*, not the raw logits, and $V\in\mathbb R^{N\times d}$ the projected point values. The gather gives $S=K^\top V$ of shape $M\times d$. The return gives $Y=QG(S)$ of shape $N\times d$.

| Construction | Return weights $Q$ | Gather weights $K$ | Intermediate operation $G$ |
| --- | --- | --- | --- |
| Wu et al., as expressed by Hu, Eqs. 1–7 | Slice softmax $W$ at each point | $W_{ij}/\sum_n W_{nj}$ | Scaled dot-product attention among the $M$ slice rows, including its value projection |
| Wu's irregular-mesh release | Same $W$, using learned routing and temperature | $W_{ij}/(\sum_n W_{nj}+10^{-5})$ | Same learned token operation, including attention dropout during training |
| Hu, tied ablation in Tables 4 and 10 | $W$ | Softmax of the **already normalized** column $W_{:j}$ across points | Token attention in row 1, identity in row 3 |
| Hu, untied ablation and final LinearNO | Softmax of query logits across slices | Softmax of **independent key logits** across points | Token attention in row 2, identity in row 4 |

With fixed finite logits, the original ideal gather is also the point softmax of $\log W_{:j}$. Applying point softmax to $W_{:j}$ itself changes the weights. Adding the release's denominator offset shrinks each gather column sum below one. Copying the query weight matrix into a new key scorer alone does not reproduce these operations. The paper's factorization of the original is exact for the corresponding definition of $K$ and $G$, including the same inputs and dropout realization if compared in training. Rounding can differ with evaluation order. [Hu, Eqs. 7–9 and ablation definition][main] · [Wu, irregular head, lines 6–57][wuhead]

With $G$ the identity, the induced point-mixing matrix is $P=QK^\top$. Under Hu's chosen axes it has nonnegative entries, unit row sums and rank at most $\min(N,M)$ per head for a fixed input. Constant values survive this *head average*. For fixed $Q,K$ the average is linear in $V$. The values also help determine weights through a shared input feature in the real network. Even the original tied, ideal, identity-middle kernel $W\,\mathrm{diag}(W^\top\mathbf1)^{-1}W^\top$ can mix **all** points with overlapping positive weights. Its symmetry constrains which mixtures it can express. Untying permits directed interactions. A general row-stochastic matrix need not preserve an area-weighted total, and learned value/output projections, residuals and nonlinearities change the field further. Figure 4's numerical ranks cannot count verified physical states. [Hu, pp. 411–414][paperpdf]

The following is framework-neutral pseudocode. Each matrix uses rows for items. A projection is a row-vector matrix product, plus a bias only when specified. All parameters belong to the current layer unless explicitly shared. `softmax_over` subtracts the maximum on the indicated axis before exponentiation and divides by the sum on the same axis. Operate on finite, nonempty, active rows separately for each mesh and head. Underflow in an ideal zero-offset gather needs higher precision or a log-space normalization. The released offset defines a different result.

```text
mix(Qlog, Klog, V, route, token_attention, token_params, mode, eps, record=none):
    # Qlog[N,M], V[N,d]; independent Klog[N,M] needed only for route="free".
    require N,M,d positive; require finite active inputs and nonnegative finite eps
    Q = softmax_over(Qlog, slices)
    if route == "mass":                      # paper eps=0; 2024 release eps=1e-5
        for j in 1..M:
            D = sum(Q[:,j]) + eps; require finite D > 0
            K[:,j] = Q[:,j] / D
    else if route == "tied_ablation":
        K = softmax_over(Q, points)
    else:                                    # route="free"
        K = softmax_over(Klog, points)
    S = transpose(K) @ V
    if record is supplied: record(copy(S))    # read-only diagnostic, before token attention
    if token_attention:
        A = softmax_over((S @ Tq) @ transpose(S @ Tk) / sqrt(d), source_slices)
        A = dropout(A, token_params.p, mode)  # Tq,Tk,Tv belong to token_params
        S = A @ (S @ Tv)
    return Q @ S                             # N,d in the same point order
```

Tables 4 and 10 define the ablations mathematically. Their exact trained projection parameters and implementation of the ablated token layer are not supplied in the inspected standard model. The pseudocode uses Wu's bias-free token projections to instantiate this comparison. To express Wu's actual irregular head, form `Qlog` by projecting the normalized point stream into head features, applying the shared slice affine and dividing by the head's raw learned temperature. Use a *separate* affine on the point stream for $V$. The structured version uses two spatial convolutions for these streams and clamps its routing temperature to $[0.1,5]$. The irregular numerator and denominator require finite routing logits, including division by a nonzero temperature. For a release comparison, preserve the original head output projection and caller. For Hu's irregular LinearNO, project once to head features and reuse those features for the three separate query, key and value matrices. [Wu, head implementation][wuhead] · [Hu, standard head variants, lines 10–162][heads]

**An arithmetic check.** Choose two point IDs, 7 and 41, values 0 and 4, and return rows $(3/4,1/4)$ and $(1/4,3/4)$. Both slice masses are 1. Identity $G$ with exact mass division pools $(1,3)$ and returns $(1.5,2.5)$. With the release offset all four values shrink by $1/(1+10^{-5})$. The tied ablation pools about $(1.5102,2.4898)$ and returns about $(1.7551,2.2449)$. Independent keys can reverse the two pool values to $(3,1)$ and give $(2.5,1.5)$. In a token-attention example set token query and key matrices to zero and token value to identity. Both summary rows then become their mean, 2 in the zero-offset examples. A one-number readout that subtracts 2 from the returned value distinguishes the five cases at ID 7. In the residual field model below the same check is possible: give the monitored point equal residual channels, make the head output affine write $(Y_{7,1}-2,0)$, zero the feed-forward contribution, and read the first channel after final layer normalization. With unit gain and zero offset its sign follows the head difference. The token-attention case yields zero. These are hand traces, not trained predictions.

## Build and train a field predictor

For two-dimensional Elasticity the released example takes 972 coordinates for one material geometry and predicts scalar stress at those same positions. The boundary/load convention comes from the dataset. Repeating geometry under different loads would require supplying the load. In the Darcy benchmark the permeability at each point is an essential input. The structured Airfoil example maps coordinates to Mach number. AirfRANS instead uses position, inlet velocity, distance to the airfoil and outward normals (zero off the surface) for a multidimensional flow field. Shape-Net Car uses position, signed distance and normals. Normalizing over all points from several geometries would make a prediction depend on other cases in the batch. Splitting a single mesh into independent chunks also changes the gather. [Appendix B, data, evaluation and Table 8][data]

Here is the complete irregular Elasticity path. `mode` controls dropout. `LN` normalizes channels **within one point**, with trained gain and offset and variance offset $10^{-5}$. Each multilayer perceptron (`MLP`) below applies an affine map, a Gaussian error linear unit (GELU), then a second affine map. The two normalizations in each block have separate parameters. Each block owns its own head projections. The query, key and value matrices inside a block are shared across head indices. Head-specific channels and temperatures still allow the heads to differ. The copied parameter set `P` determines every named projection.

```text
field(P, mesh, stats, mode, pool_log=none):
    # mesh rows have ID, valid flag, xy; stats=(train_mean,train_scale)
    I = indices of valid rows, in original order
    require I nonempty; require unique IDs and finite xy on I
    H = MLP_input(mesh.xy[I]) + P.offset     # one learned C-vector for no field input
    for layer in P.layers:
        X = split_channels(affine(layer.input, LN(layer.ln1,H)), heads)
        for h in 1..heads:
            Z = X[h]                         # N,d; d=C/heads
            q = (Z @ layer.Wq) / clamp(layer.tau_q[h],0.01,1)
            k = (Z @ layer.Wk) / clamp(layer.tau_k[h],0.01,1)
            V = Z @ layer.Wv
            record = none if pool_log absent else (S -> pool_log[layer.index,h] = S)
            Y[h] = mix(q,k,V,"free",false,unused,mode,0,record)
        H = H + dropout(affine(layer.out,concat_channels(Y)),layer.p,mode)
        H = H + MLP_layer(LN(layer.ln2,H))
    raw = stats.mean + stats.scale * affine(P.readout,LN(P.final_ln,H))
    require finite raw
    return pairs(mesh.ID[I],raw)             # exactly one scalar per active ID

fit(P, train, stats, epochs, rate0, control, accept = always_true):
    # control(k) supplies trainable parameter coordinates, decay and clip for update k.
    opt = fresh AdamW state; k = 0
    for e in 0..epochs-1:
        rate = rate0 * (1 + cos(pi*e/epochs)) / 2
        for B in shuffled_batches(train):
            loss = 0
            for mesh in B:
                pairs = field(P,mesh,stats,train_mode)
                y = gather_by_ID(mesh.raw_stress, pairs.ID)
                require finite y and norm2(y)>0
                loss += norm2(pairs.values-y) / norm2(y)
            active,decay,clip = control(k)
            g = gradient(loss,active); require finite loss and g
            g = clip_global_norm(g,clip)     # clear previous gradients each update
            P1,opt1 = AdamW_candidate(P,opt,active,g,rate,decay)
            require finite P1 and opt1; frozen entries, moments and per-entry ages stay fixed
            if not accept(k,P1,B,stats): stop with rejected candidate; no state or counter commit
            P,opt,k = P1,opt1,k+1
    return P,stats

train_elasticity(train):
    require at least two finite active scalar labels across train
    stats = (mean(all active train stresses), sample_std(all active train stresses)+1e-8)
    initialize P with the Elasticity settings below
    return fit(P,train,stats,500,0.001,all_parameters_with_decay_1e-5_and_clip_1)

predict(P,stats,mesh):
    return field(P,mesh,stats,eval_mode)     # no labels, gradients or statistics update
```

The input hidden layer has width $2C$. The feed-forward hidden layer has width $C$. The release sets linear weights with a truncated normal of standard-deviation parameter 0.02, biases to zero, normalization gain to one and offset to zero. The shared point offset starts uniform on $[0,1/C)$ and both temperatures start at 0.5. The Elasticity launcher selects 8 blocks, 8 heads, $C=128$, $d=16$, $M=64$, batch size 1 and zero dropout. Its `--eval 1` selects checkpoint evaluation. The training branch uses adaptive moment estimation with decoupled weight decay (AdamW), a cosine schedule over 500 epochs, global gradient norm limit 1, peak rate 0.001 and weight decay $10^{-5}$. The optimizer's standard defaults here are moment coefficients 0.9 and 0.999 and epsilon $10^{-8}$. Fresh state means zero moments and a zero step counter per newly updated parameter. Train on the first 1,000 cases and evaluate on the last 200 in the released split. Stored train targets are encoded and decoded; comparing to raw training labels above is equivalent up to rounding. For held-out accuracy, average the per-mesh relative errors. For a new tuning study keep a geometry-disjoint validation split separate from the test set. [Model and initialization][outer] · [Launcher][elaslaunch] · [Train and evaluate][elas] · [Label scaling][stats] · [Relative loss][rel] · [PyTorch 2.4 optimizer][adamw]

With predicted standardized stress 0 at two real points, training mean 2 and scale 3, `predict` returns stress 2 for each supplied ID. A padded third row, even with a large placeholder label, contributes to neither the gather nor the loss. Against labels $(2,4)$ the loss is $2/\sqrt{20}$ and its derivative with respect to the standardized readout bias is $-3/\sqrt{20}$. A nonzero readout normally propagates gradients into the residual branches, both independent scorers, value and input projections and trainable temperatures. A clamped temperature strictly outside the permitted interval has zero gradient through that clamp. Softmax over a singleton has zero logit gradient. With $M=1$ all query gradients vanish; with one valid point all key gradients vanish. An empty mesh cannot define the point softmax. A zero true field needs a separately declared scoring rule. The release saves model weights only. Save input convention and training statistics for deployment, and optimizer, epoch, batch position, adaptation step, data order and random states for exact continuation. The checks before commit are portable safeguards.

On structured grids, the published release reshapes the full ordered rectangular mesh, applies a padded $3\times3$ convolution before splitting channels, and uses affine–GELU–affine after merging heads. Compacting arbitrary holes before this convolution changes the spatial neighbors. A masked irregular point block and a structured convolution must be treated as different input interfaces. The structured launchers include both temperature and temperature-free branches. Navier–Stokes uses a point projection, coordinate-to-reference distances and a rolling ten-frame input. The released step loss uses the next true frame to advance each training window. During evaluation it appends the predicted frame for ten steps. Errors in that rollout are not the teacher-forced training loss. These paths have different losses and schedules. [Standard head and grid implementation][heads] · [Task launchers][launchers] · [Time-series caller, lines 120–228][ns]

## Predict at different coordinates

Appendix E supplies a second trained architecture. In its Burgers completion task, a few measured solution values inside a time interval help predict the full field throughout the same interval. It is interpolation with partial observations; the requested output includes observed locations. A causal forecast beyond all observation times has a different information budget. Wang and Wang's 2024 Latent Neural Operator (LNO) provides the completion benchmark and a related decoder for separate query locations. Hu et al. instead process the observed set with self-attention in factored form and use one cross-attention block to answer the query set. [Appendix E and Figure 5][completion] · [Wang and Wang, §§3–4][lno]

There is a consequential difference between Appendix E and the release. Equation 30 forms the cross keys from the final observed states $H_K^{(L)}$, but writes the value projection on the initial observed embeddings $H_K$. Figure 5 draws the processed observed stream entering the cross block. The code normalizes that final stream and uses it for both keys and values. With one observation the key softmax is one, so a projected initial value of 1 versus a projected processed value of 3 reaches every query as 1 versus 3 before its output projection. The code path lets the loss train the self blocks through the values even with that single observation. The equation's initial-value path gives the self blocks no gradient through either values or that singleton key. The reconstruction follows the release. The source does not establish which value path produced Table 14. [Appendix E, Eq. 30 and Figure 5][completion] · [CrossLinearNO.forward and its caller][cross]

The release uses the same coordinate encoder for observed and query coordinates, different linear input projections for cross queries and cross keys/values, and independent parameters for each self block. Its cross block shares one layer-normalization module between the observed input to the gather and the query stream before its feed-forward sublayer. The pseudocode below uses affine–GELU–affine for embeddings, feed-forward modules and the attention output projections. Coordinates contain $(x,t)$, stored in time-major grid order. In the supplied configuration, the data transformer is the identity.

```text
burgers_attention(A, query, source, cross):
    U = split_channels(affine(A.in_query,query),heads)
    B = split_channels(affine(A.in_source,source),heads) if cross else U
    for h in 1..heads:
        Q = softmax_over(U[h] @ A.Wq, slices)        # query_count,M
        K = softmax_over(B[h] @ A.Wk, source_points) # observed_count,M
        V = B[h] @ A.Wv
        out[h] = Q @ (transpose(K) @ V)
    return MLP_out_A(concat_channels(out))           # release dropout zero

complete(P, query_ID, query_xy_time, observed_ID, observed_xy_time, measured_u):
    require both sets nonempty, finite and aligned; IDs unique within each set
    S = P.coord_MLP(observed_xy_time) + P.value_MLP(measured_u)
    for L in P.self_blocks:
        Z = LN(L.ln1,S)
        S = S + burgers_attention(L.attn,Z,Z,false)
        S = S + L.feed_forward(LN(L.ln2,S))
    R = P.coord_MLP(query_xy_time)
    A = P.cross
    R = R + burgers_attention(A.attn,LN(A.ln1,R),LN(A.ln2,S),true)
    R = R + A.feed_forward(LN(A.ln2,R))
    return pairs(query_ID,affine(P.readout,LN(P.final_ln,R)))

train_completion(P, batches, epochs, ratio):
    T = epochs * number_of_batches_per_epoch; peak = 0.001; mid = 0.3*T - 1
    require 0 < mid < T-1                      # true for the published schedule
    cosine(a,b,f) = b + (a-b)*(1+cos(pi*f))/2
    opt = fresh Adam; update = 0                # second moment coefficient .999; epsilon 1e-8
    for epoch in 1..epochs:
        for B in batches(epoch):
            # Released 128-by-128 grid, zero-based time rows [32,96), columns [0,128).
            J = flattened IDs in that rectangle, time first then spatial column
            K = floor(ratio * length(J)); require 1 <= K <= length(J)
            O = one uniform subset of K distinct indices from J, shared by this batch
            loss = 0
            for case in B:
                pairs = complete(P,J,case.coords[J],O,case.coords[O],case.u[O])
                target = case.u[pairs.ID]
                loss += mean((pairs.values-target)^2) / length(B)
            g = gradient(loss,all P); require finite loss and g
            if update <= mid:
                f = update/mid
                lr = cosine(peak/1e4, peak, f); beta1 = cosine(.95,.85,f)
            else:
                f = (update-mid)/(T-1-mid)
                lr = cosine(peak, peak/1e8, f); beta1 = cosine(.85,.95,f)
            P1,opt1 = Adam_candidate(P,opt,clip_global_norm(g,1000),lr,beta1)
            require finite P1 and opt1; P,opt,update = P1,opt1,update+1
    return P

use_completion(P,queries,observations):              # actual observations only
    return complete(P,queries.ID,queries.coords,observations.ID,
                    observations.coords,observations.values)
```

For example, take observations (IDs 9 and 4) with one-head projected values 0 and 6, and gather columns $(1/4,3/4)$ and $(3/4,1/4)$ in the given order of observations. The cross summaries are 4.5 and 1.5. If query IDs 4, 22 and 9 have return rows $(3/4,1/4)$, $(1/2,1/2)$ and $(1/4,3/4)$, the cross results are 3.75, 3 and 2.25 in **query** order. There is no substitution of measured values at matching IDs. A scalar contribution can pass through the released output MLP in two hidden coordinates since $\mathrm{GELU}(a)-\mathrm{GELU}(-a)=a$. Thus a readout that writes $(a-3,0)$ from this branch, takes equal incoming residual channels at the monitored row, has zero feed-forward contribution and reads normalized channel one, gives zero at ID 22. Returning the second observed value 6 for that query gives a positive field instead. The metric compares complete predictions to labels at the query IDs. For reporting relative mean absolute error take the ratio of mean absolute error to mean absolute true field per case with a nonzero denominator, then average over cases. With no measurements the example has no defined gather.

**Paper and code differ here.** The appendix lists 8 layers, $M=256$, width 96, 8 heads, batch 4, 500 epochs, mean squared error and Adam with a one-cycle peak of 0.001. The inspected completion config sets four self blocks, plus the one cross block. Although it declares `n_mode=256`, the factory omits this argument. The attention code's default multiplier 4 gives $M=4(96/8)=48$ per head. Its default feed-forward expansion is 3. The one-cycle builder forwards the initial-rate divisor $10^4$. PyTorch 2.4 supplies its default warmup fraction 0.3 despite 0.2 in the config, its default final divisor $10^4$ and its inverse cycle for Adam’s first moment coefficient. Updating only the learning rate gives a different optimizer. The two-phase reconstruction uses the release’s successful-update index, default cosine interpolation and ordinary PyTorch Adam bias correction with the current coefficients. [PyTorch 2.4, OneCycleLR][cycle] The observed subset is resampled each call, with $\lfloor r\cdot8192\rfloor$ distinct points in the $64\times128$ region of a $128\times128$ grid. The neural network starts with the same linear and normalization initialization described above. Training uses 4,096 examples, with 128 each for validation and test. For a faithful rerun first establish which model generated Table 14. At observation fractions 20%, 10%, 5%, 1% and 0.5%, the reported relative mean absolute errors are respectively 0.73%, 0.71%, 0.78%, 1.24% and 1.51%. LNO has the lower reported error at 10% (0.48%). [Architecture and shared normalization][cross] · [Factory, configuration and optimizer][factory] · [0.5% configuration][config] · [Training][crossfit] · [Evaluation][crosseval]

## What the measurements establish

| Per-mesh relative field error | Airfoil | Pipe | Plasticity | Navier–Stokes | Darcy | Elasticity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hu's reproduced Transolver, Table 1 | .0053 | .0030 | .0013 | .0882 | .0055 | .0065 |
| Hu's tied ablation, with slice attention | .0067 | .0029 | .0016 | .1261 | .0064 | .0069 |
| Untied, with slice attention | .0054 | .0032 | .0013 | .0711 | .0061 | .0062 |
| Tied ablation, no slice attention | .0071 | .0030 | .0015 | .1229 | .0052 | .0064 |
| LinearNO, untied and no slice attention | .0049 | .0024 | .0011 | .0699 | .0050 | .0050 |

Removing slice attention improves all six reported errors under the independently learned routing. With tied routing it hurts Airfoil and Pipe in the controlled table. Untying with slice attention hurts Pipe in this table. Neither the tied controls nor Figure 1 should be substituted for the reproduced 2024 baseline. The comparison of tied and free keys changes both score normalization and parameterization. Parameter count, preprocessing, readout capacity, number of updates, tuning and run variation can also affect the main-model comparison. Appendix B says three runs on an RTX 4090. Tables 1 and 10 give no spread by seed or paired differences, so the confidence of a small gap cannot be reconstructed. Transolver and LNO carry the authors' reproduction mark; they rebuilt Transolver++ from the description. [Table 1][main] · [Tables 8 and 10][ablation]

The standard meshes range from 972 points (Elasticity) to 16,641 (Pipe). In the main six-task recipes, widths are 128 or 256, with 8 heads and 8 blocks. The default reported slice count is 64 except for 32 on Navier–Stokes. In its sweep, Navier–Stokes improves from .0771 at 16 slices to .0563 at 256. Airfoil reaches .0047 at 128, then .0050 at 256. Darcy reaches .0048 at 96. There is no single best count here. Among four normalization-axis combinations evaluated on Airfoil, Darcy and Elasticity, the authors' query-over-slices/key-over-points combination has the lowest error. Changing an axis can change both the scale of the output and its gradients. These comparisons do not isolate row normalization as the cause. [Tables 5–6][main] · [Tables 7–8 and 11][ablation]

Table 3 and Appendix Table 9 report average relative reductions of **40.0% for the parameter measure and 36.2% for floating-point operations**. Table 9 uses batch size 1. On Elasticity it prints 0.71 to 0.59 under “Parameter (GB)” and 0.76 to 0.69 billion floating-point operations. On Navier–Stokes it prints 11.23 to 3.38 and 46.16 to 15.53 respectively. The printed parameter-unit label is inconsistent with the scale of these released networks. For example, the 8-block, width-128 Elasticity model has 585,217 scalar parameters from its layer shapes, consistent with 0.59 million. The relative reduction uses the table's numbers; neither a byte size nor measured speed follows from that label. Backpropagation, optimizer steps, validation, data loading and memory traffic need their own measurements. [Tables 3 and 9][cost]

For approximately 32,000-point AirfRANS, the reproduced Transolver and LinearNO respectively give lift coefficient errors .1230 and .0491, with design rank correlations .9978 and .9992. On the 32,186-point car data the drag errors are .0117 and .0106, and the rank correlations .9914 and .9925. Volume and surface pressure, lift and its ranking are distinct AirfRANS outcomes. For the car, volume velocity and surface pressure feed the aerodynamic evaluation. A coefficient derived from forces on a surface answers a different question from average point error. In the shifted Reynolds-number test, lift error **worsens** from .1622 to .2400 while its rank correlation improves from .9904 to .9951. These data support different decisions depending on whether the application needs an accurate absolute load or an ordering of designs. [Table 2][main] · [Appendix B and Tables 12–13][ood]

**Reading the figures.** In Figure 2, the original upper path uses the same point-to-slice weights for both directions, with point-sum normalization on the gather and attention between the two sets of blue tokens. The lower path introduces a separately projected key and removes the middle operation. Both paths rejoin a point residual stream. Figure 1 plots a *relative improvement*, not an error or confidence interval; the removal curve lies above the reference on four axes and below it on Airfoil and Plasticity. These are different controls from Table 10. Figures 3–4 show sample weight maps and selected prediction errors. Figure 4(d) plots a separate mean over heads at each of eight layers for $M=64$, and 4(e) plots nonmonotone relative error against slice count. The rank metric depends on singular-value threshold and precision. Neither the threshold nor a repeatability interval is provided there. In supplementary Figure 5 the shared coordinate projection points to two paths with different row counts, and only the observed stream passes through the repeated self blocks. Figures 6–10 show distinct query/key maps and selected error patterns on several geometries. No state labels or whole-test error quantiles accompany those maps. [Main figures][paperpdf] · [Supplementary figures][completion]

## Why this is a linear-attention construction

Katharopoulos et al. use associativity to gather key–value statistics before applying queries, with a normalized kernel formulation. Shen et al. use separate channel and spatial softmaxes for efficient image attention. That latter operation already gives the two axes in LinearNO after renaming channels as slices and spatial sites as mesh points. Hu's contribution is the relationship to Physics-Attention, the change in how a neural operator routes field information, and the comparative PDE evidence. The independent softmax factors generally differ from applying one softmax to a dense dot-product matrix. Wang and Wang compress through learned latent anchors. With fixed anchor vectors, the anchor–point dot products can be written as linear functions of point keys; normalization across points pools features into the anchor rows. The reverse cross-attention normalizes across anchors, and transformations of the latent tokens remain an intermediate $G$. Different sources of positional and field features or a different $G$ still yield distinct operators. [Katharopoulos et al., §3.2][kath] · [Shen et al., §3][shen] · [Wang and Wang, §3][lno] · [Hu, Appendix F][latent]

For one head with $N$ inputs, the two contractions require work of order $NMd$ and summary storage $Md$. Dense output factors for all heads ordinarily occupy order $HNM$ entries per mesh and layer, where $H$ denotes head count. The original middle also has order $M^2d$ work per head for its two token contractions plus token projections of order $Md^2$. The linear branches still pay for scoring, values, the point projections and feed-forward layers, typically including order $NC^2$ work for fixed expansion. A cross layer with $K_o$ observations and $N_q$ query rows requires order $(K_o+N_q)Md$ work per head for gathering and returning. Keeping groups, widths and block count fixed gives linear growth in total points. Widening groups with mesh size changes that cost. A fixed set of observed summaries can serve separate query chunks in the completion decoder. Independently normalizing keys over chunks would produce different summaries. Training needs saved activations or recomputation plus gradients and optimizer state. Validation and serving omit those updates.

For a fixed learned feature field and distribution of sampled locations, the gather for slice $j$ is a ratio of sample averages with terms $e^{k_j(x_i)}v(x_i)$ and $e^{k_j(x_i)}$. With independent samples from the specified measure, integrable bounded terms and positive denominator, the ratio approaches the corresponding ratio of integrals. The softmax query weights then mix these limits. This gives the Monte Carlo interpretation of Theorem 1 for the block with fixed features and weights. It supplies neither the correct physical measure for every adaptive mesh nor a bound on error against the true PDE solution. For example, duplicating a cell with value 6 next to one with value 0 changes a uniform-key summary from 3 to 4. For arbitrary meshes the represented measure, boundary data, sampling density and local geometry matter. [Theorem 1 and Appendix A][proof]

Later, Wen and Mishra compared token attention with a per-token learned linear map on nine three-dimensional flow benchmarks. Their Table 1 uses best validation relative absolute error in standardized units, matched update budgets, and three seeds for the two main arms. The replacement was competitive on most tasks, with exceptions such as DrivAerML surface. They also found strong losses from removing repeated nonlocal mixing on several tasks. In their own comparisons tied weights can suffice. This narrows the hypothesis that untied weights are a prerequisite for omitting token attention. They trained different models on different data and metrics. Those experiments cannot isolate Hu's normalization change or revise Hu's reported values. [Wen and Mishra, §3, Table 1 and Appendix E][later]

## Adapt a trained LinearNO when its slice count is too small

Suppose a trained irregular Elasticity model misses small high-stress regions, and larger-from-scratch models improve the held-out field at a feasible cost. A narrow slice budget is one candidate cause; missing loads, material properties, undersampled interfaces or insufficient local features can produce similar errors. The following **proposal** widens the independently learned factors in a trained, identity-middle block without an initial prediction jump. Select one or more target layers on validation data. Duplicate **all** slice coordinates in each selected layer. Duplicating just one would alter its share of the query softmax. The new query probabilities in each equal pair are half the parent's. Point-normalized keys remain full copies. Their two identical summaries therefore give exactly the same return in exact arithmetic. The output widths, embeddings, residuals, temperatures, normalizations and decoder all retain their values. This conversion uses a compatible LinearNO checkpoint with the same input contract, target and field statistics. A 2024 checkpoint with a learned token-attention path cannot be loaded by this procedure.

```text
widen_and_fit(base,stats,layers,train,validation,epochs,peak,test_mesh,atol,rtol,split_tol):
    # Choose finite nonnegative tolerances before conversion, in field or summary units.
    require all three tolerances finite and nonnegative and validation nonempty
    P = copy_all(base)
    for L in layers:
        # Columns correspond to slices; both new matrices contain independently stored copies.
        P[L].Wq = concatenate_columns(base[L].Wq,copy(base[L].Wq))
        P[L].Wk = concatenate_columns(base[L].Wk,copy(base[L].Wk))
    newK = second half of Wk columns in every selected layer
    require nonempty selected layers and at least two updates
    for mesh in validation:
        old,wide = predict(base,stats,mesh),predict(P,stats,mesh)
        require old.ID == wide.ID and all(abs(wide.values-old.values) <= atol+rtol*abs(old.values))
    control(k):
        if k == 0: return newK,0,1            # all other entries and moments frozen
        return all_parameters,1e-5,1
    accept(k,candidate,B,stats):
        if k > 0: return true
        separated = false for each selected layer
        for mesh in B:
            pools = empty mapping
            field(candidate,mesh,stats,eval_mode,pools)    # finite outputs in field()
            require all logged summaries finite
            for L in layers:
                m = number of original slices in L
                for h in 1..heads:
                    S = pools[L.index,h]
                    if max_abs(S[1:m,:] - S[m+1:2*m,:]) > split_tol: separated[L] = true
                    # The two slices here use inclusive, one-based row ranges.
        return all(separated)                # false stops fit before committing step zero
    P,stats = fit(P,train,stats,epochs,peak,control,accept)
    return predict(P,stats,test_mesh)
```

At conversion identical children can remain identical under identical updates. Train only the **new key columns** on the first update, using a separate parameter group or an indexed optimizer that also suppresses decay and moment updates on the frozen entries. A zeroed gradient alone is insufficient. For a one-slice scalar head, let its projected input be 0 and 1, values 0 and 2, both initial key weights 0, and effective temperature 1. Both initial summaries are 1. A new key weight $b$ gives returned value $1/2+\operatorname{sigmoid}(b)$, whose derivative at zero is $1/4$. If the physical loss has a nonzero derivative at that return, only the new key can move on the first update. From the second update all parameters train. It is then possible for queries to distinguish the two summaries. A constant projected value across points or a zero upstream gradient can prevent the split. Inspect the gradient and the difference between child summaries. The acceptance check compares each pair of summaries using a predeclared tolerance above numerical noise. If a widened layer still has no separated pair on the first batch, discard the proposal before replacing weights, optimizer moments or update count. The source checkpoint and its statistics survive either a failed validation comparison or a failed candidate check. The caller returns a rejection and does not deploy that candidate. A different first batch would be a separately specified retry from that checkpoint. Once released, trainable upstream weights and temperatures receive gradients from both copies. Keep per-entry optimizer ages correct when releasing old columns. At inference use all children with their trained weights.

The wider layers approximately double routing storage and contraction work, and add two sets of projected columns, while point width and output width stay fixed. First measure conversion error with dropout disabled, then compare same-data, same-update continuations of the original checkpoint, the duplicate model with ordinary symmetric updates and the proposed one-step split. Give the controls fresh optimizer state too. Compare a larger model trained from scratch when the total budget allows. Use the original stable continuation rate and cosine duration first, counting the first restricted update in that budget. If opening all groups produces clipping or a sharp field error increase, compare a lower peak or a short ramp on the newly released groups with equal total updates. Reserve enough updates after the split before decay reaches zero. Keep a separately budgeted tuning comparison and report measured validation/serving memory and time. Retain this change only if it improves a predefined high-stress-region measure without unacceptable held-out global error or cost across geometry-disjoint cases and seeds. Failed retuning does not identify the cause. For changing sampling density with fixed physical area, weighting integration by cell measure addresses a different problem and requires trustworthy cell measures. For missing boundary conditions collect the defining inputs before widening. [Slice sweep][ablation] · [Original study's mesh-density analysis](transolver-2024-physics-attention-on-general-geometries.md)

This study used the supplied proceedings version, its author appendix, released source inspection and arithmetic. It did not execute a method, fit a model or measure the proposed conversion. The reviews assessed the reconstruction and its evidence. Source inspection

[paper]: https://doi.org/10.1609/aaai.v40i1.37003
[paperpdf]: https://ojs.aaai.org/index.php/AAAI/article/download/37003/40965
[history]: https://arxiv.org/abs/2511.06294
[main]: https://arxiv.org/html/2511.06294v3#Sx3
[ablation]: https://arxiv.org/html/2511.06294v3#Sx10.T10
[cost]: https://arxiv.org/html/2511.06294v3#Sx9.T9
[ood]: https://arxiv.org/html/2511.06294v3#Sx10.T13
[data]: https://arxiv.org/html/2511.06294v3#Sx9
[completion]: https://arxiv.org/html/2511.06294v3#Sx12
[latent]: https://arxiv.org/html/2511.06294v3#Sx13
[proof]: https://arxiv.org/html/2511.06294v3#Sx8
[wuhead]: https://github.com/thuml/Transolver/blob/881efde9e294c69cc0bc3dfc822b424f94744746/PDE-Solving-StandardBenchmark/model/Physics_Attention.py#L6-L116
[heads]: https://github.com/HiPRL/LinearNO/blob/3f2b80df13c17a09e250f2ebe4d4ecdfd4acf269/Standard_PDE_Benchmark/model/LinearAttnNeuralOperator.py#L10-L162
[outer]: https://github.com/HiPRL/LinearNO/blob/3f2b80df13c17a09e250f2ebe4d4ecdfd4acf269/Standard_PDE_Benchmark/model/LinearAttnNeuralOperator.py#L198-L396
[elaslaunch]: https://github.com/HiPRL/LinearNO/blob/3f2b80df13c17a09e250f2ebe4d4ecdfd4acf269/Standard_PDE_Benchmark/scripts/LinearNO_Elas.sh
[elas]: https://github.com/HiPRL/LinearNO/blob/3f2b80df13c17a09e250f2ebe4d4ecdfd4acf269/Standard_PDE_Benchmark/exp_elas.py#L13-L229
[stats]: https://github.com/HiPRL/LinearNO/blob/3f2b80df13c17a09e250f2ebe4d4ecdfd4acf269/Standard_PDE_Benchmark/utils/normalizer.py#L31-L54
[rel]: https://github.com/HiPRL/LinearNO/blob/3f2b80df13c17a09e250f2ebe4d4ecdfd4acf269/Standard_PDE_Benchmark/utils/testloss.py#L31-L46
[cycle]: https://github.com/pytorch/pytorch/blob/v2.4.0/torch/optim/lr_scheduler.py#L1926-L2112
[adamw]: https://github.com/pytorch/pytorch/blob/v2.4.0/torch/optim/adamw.py#L26-L45
[launchers]: https://github.com/HiPRL/LinearNO/tree/3f2b80df13c17a09e250f2ebe4d4ecdfd4acf269/Standard_PDE_Benchmark/scripts
[ns]: https://github.com/HiPRL/LinearNO/blob/3f2b80df13c17a09e250f2ebe4d4ecdfd4acf269/Standard_PDE_Benchmark/exp_ns.py#L120-L228
[cross]: https://github.com/HiPRL/LinearNO/blob/3f2b80df13c17a09e250f2ebe4d4ecdfd4acf269/Super-Resoltion-AppendixE/module/LinearAttentionNeuralOperator.py#L11-L268
[factory]: https://github.com/HiPRL/LinearNO/blob/3f2b80df13c17a09e250f2ebe4d4ecdfd4acf269/Super-Resoltion-AppendixE/module/utils.py#L617-L724
[config]: https://github.com/HiPRL/LinearNO/blob/3f2b80df13c17a09e250f2ebe4d4ecdfd4acf269/Super-Resoltion-AppendixE/configs/LinearNO_completer_random_Burgers_ratio0005_cycle_Adam.jsonc
[crossfit]: https://github.com/HiPRL/LinearNO/blob/3f2b80df13c17a09e250f2ebe4d4ecdfd4acf269/Super-Resoltion-AppendixE/train.py#L46-L100
[crosseval]: https://github.com/HiPRL/LinearNO/blob/3f2b80df13c17a09e250f2ebe4d4ecdfd4acf269/Super-Resoltion-AppendixE/test.py#L12-L79
[kath]: https://proceedings.mlr.press/v119/katharopoulos20a/katharopoulos20a.pdf
[shen]: https://arxiv.org/pdf/1812.01243
[lno]: https://papers.neurips.cc/paper_files/paper/2024/file/39f6d5c2e310a5a629dcfc4d517aa0d1-Paper-Conference.pdf
[later]: https://arxiv.org/html/2609.32525v1#S3
