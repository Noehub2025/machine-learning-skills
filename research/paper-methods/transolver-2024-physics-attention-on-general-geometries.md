# Transolver on general geometries

Haixu Wu, Huakun Luo, Haowen Wang, Jianmin Wang and Mingsheng Long, International Conference on Machine Learning, 2024. How can a model predict a field at every mesh point when comparing all pairs of points is too expensive?

## Conclusion and scope

Each point sends part of its representation to several learned groups, called **slices**. Each slice takes a weighted mean. The model exchanges information between those means, then returns a mixture to each point using that point’s original weights. A small number of slices lets distant points communicate without storing one score for every pair of points. A path around the operation preserves each point’s own features. This is useful when many meshes have simulated or measured target fields and the input describes the conditions that produced them. The Elasticity benchmark used 1,000 training shapes and 200 test shapes, each with 972 points. Positions alone were the supplied inputs under its fixed setup. If load varies independently and is hidden from the model, the same positions can require different stress fields. No choice of slice count resolves that ambiguity. [Wu et al., §§3–4 and Appendix B.1](https://proceedings.mlr.press/v235/wu24r.html)

The published results support this design as a supervised surrogate for a partial differential equation (PDE). Slice maps sometimes highlight familiar regions. There are no slice labels, conservation constraints or equation-residual losses in the original Elasticity model. Even the benefit of explicit attention *between* slices depends on the task. Keep learning how points share information separate from assuming that a token corresponds to a uniquely identified physical state. [Original, Remarks 3.1–3.3](https://raw.githubusercontent.com/mlresearch/v235/main/assets/wu24r/wu24r.pdf#page=4) · [Hu et al., Eqs. 7–9 and ablations](https://arxiv.org/html/2511.06294v3)

## Where the method came from

A standard Transformer lets each point query all other points. Wu et al. retain its residual connections, channel normalization, feed-forward layers and scaled dot-product attention. What changes is the set of objects on which that last operation acts. Each layer builds fresh tokens from its current point features. These tokens are temporary activations and can cover disconnected parts of a mesh. The token count is a model setting. The projection matrices learned during training persist across meshes. They generate new membership weights on every forward pass. [Original, Eqs. 1–6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/wu24r/wu24r.pdf#page=4)

Two predecessors help distinguish the change. In the authors’ 2023 Latent Spectral Model, learned query vectors gather information from coordinates in patches at multiple scales. A spectral block processes the resulting latent vectors and a second attention map projects them back. In Ryoo et al.’s visual TokenLearner, separate spatial maps gather image features into tokens. Its optional TokenFuser learns a new mapping back to pixels. Transolver instead makes the groups compete for each point, normalizes each group by the mass it receives, and reuses the first map on the way back. A pointwise assignment network works on an unordered set. The structured-grid version can also exploit known neighbors. These are comparisons of operations, without a claim of historical priority. [Latent Spectral Models, §3.1, Eqs. 3–4](https://proceedings.mlr.press/v202/wu23f/wu23f.pdf) · [TokenLearner, §§2.1–2.2](https://proceedings.neurips.cc/paper_files/paper/2021/file/6a30e32e56fce5cf381895dfe6ca7b6f-Paper.pdf)

## Read the figures and the results together

- **Figures 2 and 3.** Several colored overlays occupy the *same* car surface. Each has a corresponding token. In the layer diagram, the curved arrow carries slice weights straight from slicing to deslicing. Green arrows aggregate and broadcast. The dense red connections join tokens, not mesh points. Each of the two additions on the left also needs its own pointwise input. The drawn stack of weighted meshes explains the sum. The implementation contracts two arrays directly.
- **Figures 5–7.** Figure 5 shows final-layer slice maps on an Elasticity mesh and on a random half of its points. Regions remain visible in this example. The adjacent Transolver and Galerkin attention maps compare tokens to points and use different color scales. Figure 6 plots seconds per epoch against device memory, with bubble size indicating parameters. It fixes batch size at one and counts 1,000 iterations per epoch. Figure 7 shows *signed* field errors on individual meshes. Smaller errors in some regions motivate checking boundaries separately. None of these panels measures invariance to arbitrary remeshing or verifies a physical conservation law.
- **Tables 2, 3 and 15.** The authors report relative field error of 0.0064 for Elasticity versus 0.0086 for the General Neural Operator Transformer and 0.0053 for Airfoil versus 0.0059 for the Latent Spectral Model. The headline 22% averages relative reductions against each of six benchmarks’ own runner-up. Table 15 reports variation over three runs. On Shape-Net Car they report 0.0103 relative drag error and 0.9935 Spearman rank correlation. Drag comes from predicted fields and geometry. Ranking designs and predicting their absolute loads answer different questions. Baseline results include both earlier publications and new runs with different model families and tuning histories.
- **Tables 4, 9 and 10 and Figure 8.** With one slice the mixing branch returns a global summary. Elasticity error falls from 0.0148 with one slice to 0.0064 with 64 and 0.0054 with 256, then rises to 0.0068 with 1,024. The experiment changes capacity and cost together. On Darcy with 484 points, full attention slightly leads, 0.02017 versus 0.02019. At 7,225 points Transolver leads, 0.0059 versus 0.0081. The reference full-attention implementation exhausts its 40 GB device at the next tested size. Figure 8 retrains at each resolution. Neither result estimates what a fixed checkpoint will do after local mesh refinement. [Original, Figures 2–8, Tables 2–4, 9–10, 15, Appendices B.3 and E](https://raw.githubusercontent.com/mlresearch/v235/main/assets/wu24r/wu24r.pdf)

## From point features to updated point features

The following reconstruction uses the irregular-mesh Elasticity path in the authors’ October 2024 release. A point’s assignment features and its features to be pooled come from two different projections. Their output channels split by head. Within a layer, the subsequent slice-logit projection and token query, key and value projections use the **same parameter arrays across heads**. The routing temperature is a separate learned scalar for each head. Layers have independent parameters. [Attention class, lines 6–57](https://github.com/thuml/Transolver/blob/881efde9e294c69cc0bc3dfc822b424f94744746/PDE-Solving-StandardBenchmark/model/Physics_Attention.py#L6-L57)

```text
Conventions for every block:
    One call processes one mesh, with N>=1 real points in original row order.
    Batch multiple meshes independently; sums over points never cross meshes.
    G[N,2] holds coordinates and ID[N] uniquely identifies the rows of this mesh.
    U is absent for Elasticity; a configured additional field must align with G by ID.
    C channels, H heads, d=C/H integer, M>=1 slices, L>=1 blocks.
    affine(X,P) applies one learned matrix and its bias to each row (or head-row).
    matmul is @; T denotes transpose. Dot is an inner product over d channels.
    layernorm acts only on a point's C channels, with learned gain/offset and
    variance epsilon 1e-5 (population variance across channels). GELU is the Gaussian error linear unit.
    softmax(row) rejects nonfinite logits, subtracts max(row), exponentiates and divides
    by their sum. Every required check raises an error on failure, before the caller
    returns a field or commits an update. The caller publishes values only after validating the whole field.
    dropout is inverted dropout in train mode, identity in eval; Elasticity uses p=0.
    params.slice, params.Q, params.K and params.V are shared across heads within this
    layer. The two input projections have H*d output columns, d adjacent columns per head.
    Reshape the output with head first and channel within head, in that same order.
    r[N] are fixed positive integration weights, all ones in the original.
    Inputs, weights and statistics are finite. Use at least float32 for reductions.
    Reject an empty mesh or invalid active rows before calling a block.

mix(X, r, params, mode):                         # X[N,C] already normalized
    J = reshape(affine(X,params.assignment), [N,H,d])
    F = reshape(affine(X,params.feature),    [N,H,d])
    for h in 1..H:
        t = params.tau[h]; require finite t > 0                # portable check; raw release divides directly
        for i in 1..N:
            W[i,:] = softmax(affine(J[i,h,:],params.slice) / t)  # over M
        for j in 1..M:
            mass[j] = sum_i r[i]*W[i,j]
            require finite mass[j]
            Z[j,:] = sum_i r[i]*W[i,j]*F[i,h,:] / (mass[j] + 1e-5)
        require all Z finite
        Q = Z @ params.Q; K = Z @ params.K; V = Z @ params.V       # no biases
        for j in 1..M:
            A[j,:] = softmax([dot(Q[j,:],K[k,:])/sqrt(d) for k in 1..M])
        A = dropout(A, mode)                     # all stochastic draws local to this call
        S = A @ V                                # [M,d]
        Y[:,h,:] = W @ S                        # [N,d], original W, no second softmax
    return dropout(affine(reshape(Y,[N,H*d]),params.output),mode)
```

For one head let $W$ be the $N\times M$ assignment matrix, $F$ the point-value matrix and $D_{jj}=\sum_i W_{ij}+10^{-5}$. For the original uniform point weights the pooled matrix is $Z=D^{-1}W^\top F$. Row sums of $W$ equal one. Column sums generally differ. Dividing the numerator for slice $j$ by its own column sum produces a mean. The numerical offset pulls a nearly empty slice toward zero. Such a slice still participates in token attention. Equal logits yield equal probabilities without a tie-breaking rule. The paper omits the offset and describes its features more abstractly. A softmax permits uniform weights even when the temperature is finite. [Original, Eqs. 1–4](https://raw.githubusercontent.com/mlresearch/v235/main/assets/wu24r/wu24r.pdf#page=4) · [Release, lines 35–55](https://github.com/thuml/Transolver/blob/881efde9e294c69cc0bc3dfc822b424f94744746/PDE-Solving-StandardBenchmark/model/Physics_Attention.py#L35-L55)

**Two-point check.** At the entrance to a scalar head take $W=((0.75,0.25),(0.5,0.5))$ in row order, $F=(0,6)^\top$ and unit integration weights. These assignments can be produced by logits $(\log 3,0)$ and $(0,0)$ after temperature scaling. The two numerators are both 3, but the denominators are $1.25+10^{-5}$ and $0.75+10^{-5}$. With unit query, key and value projections, the two updated means are approximately 3.96628 and 3.99729. Deslicing sends 3.97403 to the first point and 3.98178 to the second before the head output projection. Replacing each return row by uniform weights would send 3.98178 to both. At evaluation, permuting the point rows permutes these updates in the same way. The mesh identifier goes with its row through the field caller below.

The separate structured two-dimensional class restores the supplied row order to a height-by-width grid. Its routing and value inputs use padded $3\times3$ convolutions and its temperature is clipped to $[0.1,5]$ before division. The final route to $M$ slice logits remains pointwise. An arbitrary permutation destroys these grid neighborhoods. The rest of this study implements the irregular branch. [Structured class, lines 60–116](https://github.com/thuml/Transolver/blob/881efde9e294c69cc0bc3dfc822b424f94744746/PDE-Solving-StandardBenchmark/model/Physics_Attention.py#L60-L116)

## Train a field predictor and use its output

The paper draws a linear input and output map. The pinned Elasticity code uses a two-layer input network, adds a learned vector to every point and applies a final layer normalization before projecting to stress. Its input is the list of positions under fixed conditions. No reference-grid encoding or time embedding is enabled in the published launcher. The generic network can also accept observed fields if it was built with that input width. [Model, lines 40–71, 95–125 and 140–158](https://github.com/thuml/Transolver/blob/881efde9e294c69cc0bc3dfc822b424f94744746/PDE-Solving-StandardBenchmark/model/Transolver_Irregular_Mesh.py#L40-L158) · [Elasticity launcher](https://github.com/thuml/Transolver/blob/881efde9e294c69cc0bc3dfc822b424f94744746/PDE-Solving-StandardBenchmark/scripts/Transolver_Elas.sh)

```text
field(P, ID,G,U, r, stats, mode):
    X = G if U is absent else concatenate_columns(G,U)
    X = affine(GELU(affine(X,P.input1)),P.input2) + P.offset    # N x C
    for b in P.blocks in order:                                 # distinct b for each layer
        X = X + mix(layernorm(X,b.norm1), r, b.mix, mode)
        X = X + affine(GELU(affine(layernorm(X,b.norm2),b.ff1)),b.ff2)
    normalized = affine(layernorm(X,P.final_norm),P.head)        # [N,1] for stress
    stress = stats.mean + stats.scale * normalized[:,0]          # physical units, [N]
    require all stress finite; return ID,stress

Training data per mesh contain (ID,G,raw_stress) in identical row order.
stats.mean = mean of all scalar train stresses; stats.scale = sample_std + 1e-8
using all train examples and point rows together; require >=2 finite observations
and finite mean and positive finite scale. Use the checkpoint’s scalar decoder only with its original target and units.
Freeze these scalars for train and deployment. norm2(v) is Euclidean over a mesh.
Fresh P: C=128,H=8,M=64,L=8 for the published Elasticity recipe, input hidden width
2*C, feed-forward hidden width C. Initialize linear weights with truncated normal
of std parameter 0.02, linear biases 0, normalization gains 1 and offsets 0.
Initialize tau=0.5 per head per layer and P.offset with uniform [0,1)/C.

fit(P, train_meshes, stats, epochs, initial_rate, policy):
    # policy(mesh,k) returns ones(N) for the original; k counts committed updates
    opt = fresh AdamW moments at zero; k = 0    # beta1=0.9, beta2=0.999, eps=1e-8
    # Decoupled weight decay 1e-5 on the single all-parameter group for this recipe.
    for e in 0..epochs-1:
        rate = initial_rate * (1 + cos(pi*e/epochs)) / 2
        for batch in shuffled_batches(train_meshes):
            loss = 0
            for mesh in batch:
                require nonempty finite aligned rows; y = mesh.raw_stress
                require finite norm2(y)>0       # relative loss undefined at zero target norm
                r = policy(mesh,k)
                ids,pred = field(P,mesh.ID,mesh.G,absent,r,stats,train)
                require ids equal mesh.ID
                loss += norm2(pred-y)/norm2(y)  # batch sum of per-mesh ratios
            require finite loss
            gradients = differentiate(loss,P)   # includes both uses of W; clear old gradients
            require finite gradients; gradients = clip_global_norm(gradients,0.1)
            candidate_P,candidate_opt = AdamW_step_on_copies(P,opt,gradients,rate)
            if any nonfinite in loss, gradients, candidate_P, candidate_opt
               or any candidate temperature <= 0: stop before committing this update
            P,opt = candidate_P,candidate_opt; k = k+1
    return P,stats

predict(P,stats,mesh,policy,step):              # no stress label or gradient tape
    ids,stress = field(P,mesh.ID,mesh.G,absent,policy(mesh,step),stats,eval)
    return pairs_in_input_order(ids,stress)
```

For example, if the two final normalized predictions are zero, with training mean 1 and scale 2, the returned field is 1 at each point. Against targets $(1,3)$ in this order the loss is $2/\sqrt{10}$. A unit increase in the scalar readout bias shifts both physical predictions by 2. The loss derivative for that bias at the stated point is $-2/\sqrt{10}$, before clipping. If the head weights were all zero, that first loss gradient could change the head but could not yet reach the routing layers through the head. Decoupled weight decay can still move nonzero upstream weights. The released nonzero random weights normally let gradients reach the embeddings, both routing uses, temperatures, value projections and both residual paths from the outset. With IDs 23 and 9, inference returns the pairs $(23,1)$ and $(9,1)$ at the starting settings. Fitting a normalization scale on deployment labels would change this prediction without changing the model.

For a complete deslicing check with the scalar head above, let a second scalar head produce zero and let the first point enter a final block with residual channels $(1,-1)$. Choose the output projection to return $(a-5.977,0)$ for first-head return $a$, and let the feed-forward branch contribute zero. Read the first channel after final normalization with gain 1, offset 0 and variance offset $10^{-5}$. With identity physical-unit decoding, the prediction for ID 23 is about $-0.425$. Substituting the uniform return row changes it to about $+0.603$. The input rows and upstream affine maps can produce the specified two assignments and two projected values from distinct point features. This numerical example uses chosen readout weights to make the error visible.

The benchmark pins PyTorch 1.10.1. Its AdamW supplies the two moment coefficients and optimizer epsilon in the block above. [Pinned dependencies](https://github.com/thuml/Transolver/blob/881efde9e294c69cc0bc3dfc822b424f94744746/PDE-Solving-StandardBenchmark/requirements.txt) · [Optimizer defaults](https://github.com/pytorch/pytorch/blob/v1.10.1/torch/optim/adamw.py)

The launcher sets batch size one, eight heads, eight blocks, 64 slices, peak rate $10^{-3}$ and gradient norm limit 0.1. The script defaults to 500 epochs and AdamW weight decay $10^{-5}$. It encodes train labels, then decodes both predictions and labels for the loss. Passing raw targets above is the same calculation up to roundoff. Use a zero subgradient for the Euclidean norm of a zero error vector. The test labels in the release are already in physical units. Its scheduler construction refers to an undefined bare `epochs` at line 102. The reconstruction uses the parsed epoch count and the intended epochwise cosine decay. The full model reinitializes every linear weight, overwriting the slice constructor’s earlier orthogonal initialization. Copying the stand-alone layer alone gives a different initialization. The positive-temperature and finite-state checks are portable choices. The irregular release uses the raw learned scalar. The published model files save weights only. For deployment retain the training statistics and input convention. For exact continuation also retain the optimizer, epoch and batch position, shuffle and dropout state, and any adaptation counter. [Training caller, lines 54–104 and 157–204](https://github.com/thuml/Transolver/blob/881efde9e294c69cc0bc3dfc822b424f94744746/PDE-Solving-StandardBenchmark/exp_elas.py#L54-L204) · [Normalizer, lines 30–53](https://github.com/thuml/Transolver/blob/881efde9e294c69cc0bc3dfc822b424f94744746/PDE-Solving-StandardBenchmark/utils/normalizer.py#L30-L53) · [Loss, lines 31–45](https://github.com/thuml/Transolver/blob/881efde9e294c69cc0bc3dfc822b424f94744746/PDE-Solving-StandardBenchmark/utils/testloss.py#L31-L45)

Keep losses tied to the task. Table 8 also includes a Darcy spatial-gradient penalty and different surface and volume losses for the two aerodynamic tasks. The Elasticity training loop does not implement those tasks. Relative error with a zero true norm needs a different predeclared scoring rule or separate handling. With padding, remove invalid rows and keep their identifiers before computing features, masses, losses or output pairs. Dividing by a count of padded rows or mixing independent meshes would change the operator.

## Which part carries the global information?

In evaluation, a head with unit point weights has an exact factorization. Write $A(Z)$ for attention probabilities and $V_p$ for the token value projection. Before the head output projection the branch returns

$$
Y=W\,A(Z)\,D^{-1}W^\top F V_p,\qquad Z=D^{-1}W^\top F .
$$

For fixed input the induced point-mixing matrix factors through $M$ columns, so its rank is at most $M$. The input also determines $W$ and $A$. This rank bound concerns the mixing matrix of one head on that input. It does not bound the full nonlinear residual network in this way. Multiplying the factors in the displayed order from the right avoids constructing an $N\times N$ matrix. Replacing $A$ by the identity still lets two points exchange information through shared slice membership. With $M=1$ and identity value projection the two-point example above would give both points $6/(2+10^{-5})$. The residual stream still carries their differences.

For a tiny mesh the following hand-check computes the same return in both orders, assuming evaluation, unit integration weights and the original layer’s bias-free value map. The dense version is for checking the algebra on small inputs.

```text
check_factorization(W,F,A,value_matrix):          # A is the same token map from mix for this F,W
    for j in 1..M:
        D[j] = sum_i W[i,j] + 1e-5
        G[j,:] = W[:,j]^T / D[j]
    Z = G @ F
    by_tokens = W @ (A @ (Z @ value_matrix))
    by_points = ((W @ A) @ G) @ (F @ value_matrix)
    return by_tokens, by_points                   # compare each point and channel
```

For two points, one slice, unit value map, and features 0 and 6, the dense mixing matrix has every entry $1/(2+10^{-5})$. Both orders return $6/(2+10^{-5})$ at each point. Replacing the normalization by an unnormalized sum returns 6 at both.

Hu et al. express the same operation as a form of linear attention with an intervening nonlinear token operation. Their **Linear Attention Neural Operator (LinearNO)** then learns separate write and read maps and removes that intervening attention. These last two steps change the model. Figure 1 of their study separately compares Transolver with and without token attention. Their tied-map control in Table 10 applies a point-axis softmax to the already normalized return map. The 2024 implementation instead divides each column by its mass plus the numerical offset. In Hu et al.’s control, removing token attention improves Darcy error from 0.0064 to 0.0052 and worsens Airfoil from 0.0067 to 0.0071. The comparison leaves open how much of the 2024 result came from the repeated global pooling alone. A comparison that replaces $A$ with the identity while keeping slicing, values, residuals and training comparable can test whether the token interaction earns its cost on another task. Luo et al.’s **Transolver++** addresses large meshes with local adaptive routing temperature, a Gumbel-based reparameterization and a parallel reduction design. Its million-point results belong to that later system. [Hu et al., Eqs. 7–9 and Appendix Table 10](https://arxiv.org/html/2511.06294v3) · [Luo et al., §§3–4 and Algorithm 1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/luo25o/luo25o.pdf)

A September 2026 preprint provides a complementary control on different three-dimensional tasks. Wen and Mishra replace token self-attention with a learned channel map applied to each token in an otherwise matched backbone. On SHIFT-Wing volume, the two versions both record 0.127 best validation relative $L^1$ error, averaged across standardized fields and three seeds. On DrivAerML surface the changed version records 0.096 versus 0.089 for the original backbone. The tolerance for that difference belongs to the intended application. [Wen and Mishra, §3 and Table 1](https://arxiv.org/html/2609.32525v1)

Theorem 3.4 of the original interprets the block as a discrete approximation to a learned integral. Appendix A introduces a change of variables between domains, a Monte Carlo approximation, and a simplifying unit Jacobian determinant. The release computes finite sample sums, with no explicit cell areas in those sums. The integral interpretation by itself supplies neither a conserved numerical flux nor equality under every mesh refinement. To test conservation, a caller would need the relevant fluxes, integration measure and boundary conditions and would have to evaluate their balance. [Original, Theorem 3.4 and Appendix A](https://raw.githubusercontent.com/mlresearch/v235/main/assets/wu24r/wu24r.pdf#page=13)

## Adapt pooling when the mesh sampling density changes

Suppose the user needs pressure on a fixed physical surface, but the mesher repeatedly refines selected regions. A physical patch can contribute many more points without representing more surface. Equal-point pooling then changes the slice token. If each point has a reliable tributary area, use that area when forming both sums in the pooled token. Keep the row weights used for deslicing as the point’s own blend. This is a proposed change to the original irregular branch. Monte Carlo convolution uses density corrections for a related sampling problem. For a triangular surface or a triangular two-dimensional domain, one available measure assigns each vertex one third of every incident triangle’s area, then sums those contributions by vertex ID. This requires valid connectivity and a mesh that covers the intended domain. The convolution paper’s local kernels solve a different problem from a global learned slice mean. [Hermosilla et al., §4](https://arxiv.org/abs/1806.01759)

Reuse a checkpoint only when coordinate conventions, field inputs, units, target head and channel shapes are compatible. For the concrete example below, continue a compatible scalar stress predictor on a two-dimensional material with known area per vertex. Copy all network parameters, including the learned offset, layer-normalization scales, head weights and temperatures. Retain the output normalization statistics. The adaptation changes where the model integrates values. It adds no learned parameter. Initialize a fixed transition counter to zero and use fresh optimizer state for both the continued-checkpoint control and the candidate. Evaluate both copies before taking an update. Distinct trained slice projections remain distinct. If two slice columns have equal logits at every point of a head, the two columns have equal probabilities, masses and pooled numerators. They stay identical after area weighting, even with the denominator offset. Area weighting alone cannot create different groups.

```text
original(mesh,k): return ones(number_of_real_rows(mesh))

# A mesh supplies a certified positive area a[i] for each active row, in ID order.
# R is a fixed positive reference count common to both samplings (e.g. 972 for
# Elasticity-size meshes); it keeps epsilon in comparable units. K>=1 is a
# chosen count of successful updates. Both constants persist in the checkpoint.
area_policy(mesh,k):
    a = mesh.area_in_ID_order
    require all a finite and positive; total = sum(a); require finite total > 0
    w = R * (a / total); require all w finite and positive
    lambda = min(1,k / K)
    return (1-lambda)*ones(length(a)) + lambda*w

adapt_and_deploy(original_P,stats,train_meshes,test_mesh,epochs,rate):
    P = exact_copy(original_P)
    # train_meshes supply the same physical targets used by fit, plus aligned areas
    require total scheduled optimizer updates > K     # includes training at full weight
    P,stats = fit(P,train_meshes,stats,epochs,rate,area_policy)
    # successful completion implies k>=K; on a failed update stop, no deployment
    return predict(P,stats,test_mesh,area_policy,K)
```

**Split one cell on paper.** Let two rows have equal area, one slice, projected values 0 and 6, identity token value projection, and reference count 2. Replace the second row by two coincident copies with identical inputs, each representing half its old area. Without the correction the numerator goes from 6 to 12 and the mass from 2 to 3. The return at *every* point changes from about 3 to about 4. With full area weighting, the three integration weights are 1, 0.5 and 0.5. Numerator, mass, token and return match the unsplit case, including the numerical offset. In the pointwise irregular network in evaluation mode, identical copies also have identical pre-normalized features. Applying the same argument in successive blocks gives the same decoded stress at the old rows and the same value on both copies. Assign the duplicate a new row ID. This equality is algebraic. Floating-point summation in a different order can change the last digits. A real refinement can introduce new positions and field values, so this exact argument does not extend to it. Nor does it extend to independent dropout draws during training. Duplicating training labels can still change the original sample-count loss.

At the first update, the interpolation factor $\lambda=0$ gives the very same integration weights as the control. Under the same batch, stochastic draws, optimizer and rate the old parameters get the same gradients, including both routes through the assignment matrix. There is no gradient for areas or the schedule. When $\lambda>0$, each point’s contribution to a slice and its gradient through pooling change with its area. The deslice weight still receives a direct readout gradient. At completion $\lambda=1$ persists in evaluation. An immediate jump to full area weighting usually changes the checkpoint’s output before learning. Inspect that change separately; an exact copy at conversion says nothing about the result after fitting.

Use the same raw targets and batch-summed relative loss in the control and candidate first. If the target metric measures physical area, also score $\sqrt{\sum_i a_i(\hat y_i-y_i)^2/\sum_i a_i y_i^2}$ on each held-out mesh with nonzero denominator. Report the original point-count metric, thin-region or boundary error, and disagreement between predictions on corresponding locations of paired remeshes. In a comparison that changes the *training* loss to use area too, make it a separate factor. Split by original geometry before making mesh variants. Use identical geometry pairs for evaluation. Never treat area and volume as interchangeable weights on a mixed surface/volume representation. If the task cares about worst local stress, lightly sampled critical regions may matter more than their area.

Use the unchanged continuation recipe as the first comparison. For a separate budgeted retuning comparison, allocate the same updates and validation choices per arm. Use the control’s stable continuation rate as the first peak. If the first area-weighted batches cause large prediction drift or persistent gradient clipping, test a smaller peak or a longer transition as separate changes. If early steps already remain stable, extra warmup uses updates that could train at full weighting. Keep some full-weight updates before cosine decay makes updates negligible. Select the duration and peak on geometry-disjoint validation pairs, then evaluate once on unseen geometries. Stop pursuing the area adaptation if it misses the predeclared remeshing or field-error tolerance, loses unacceptable boundary accuracy, or the data cannot supply reliable areas at deployment. Poor results after one recipe do not identify the cause.

## Cost, alternatives and remaining limits

For $H$ heads of width $d=C/H$, one block’s routing, pooling and deslicing cost on the order of $NMC$ and token comparisons cost $M^2C$. Dense point projections and the feed-forward network also cost on the order of $NC^2$ for a fixed feed-forward expansion ratio. Token query, key and value projections add work on the order of $HMd^2$. The release stores assignments of size $HNM$ and token scores of size $HM^2$ per mesh and block. The illustrated stack of $M$ whole weighted feature maps is unnecessary. Training stores intermediate activations or recomputes them and keeps gradients and optimizer state. Validation and deployment use a forward pass per mesh, without updates. Variable mesh sizes and batching set actual peak memory. The area variant adds one scalar per point and multiplies the existing pooling weights, without another learned projection. Fixed $M,C,H$ gives linear growth in $N$. Increasing $M$ with $N$ changes that conclusion.

Start with the published 32 or 64 slices only if field size and resource limits resemble the benchmark. Look for low-mass slices, nearly equal token features and errors concentrated at fine interfaces. Compare a larger slice count if meaningful distinctions appear to be compressed away and the memory budget permits. If the mesh is small, compare full attention directly. If performance depends on boundary labels, material identity, loads or connectivity absent from positions, first supply that information or select a mesh method that has it. Increasing the number of groups does not distinguish identical observed inputs. Appendix E.4 reports a complementary use on WaterDrop. A graph model with an added parallel Transolver layer reduced position mean squared error from 0.0182 to 0.0069 in the authors’ 2,000-particle experiment. That comparison retains the local message-passing path. It supports a combined architecture under the reported conditions. [Original, Appendix E.4 and Table 14](https://raw.githubusercontent.com/mlresearch/v235/main/assets/wu24r/wu24r.pdf#page=23) For exactly imposed boundary values or global conservation, use a solver or formulation that explicitly enforces the required constraint and check it in physical units.

The version examined here is the attached 25-page proceedings PDF including Appendices A–F. The independent reviews address the written algorithms, evidence and calculations. No checkpoint was trained, no released model was executed and the area-weighted proposal has no measured benefit in this study. Source inspection
