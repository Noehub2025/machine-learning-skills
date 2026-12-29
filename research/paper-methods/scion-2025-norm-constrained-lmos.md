# Scion: choosing the geometry of an optimizer layer by layer

Pethick, Xie, Antonakopoulos, Zhu, Silveti-Falls and Cevher study a practical question. If a matrix maps a hidden vector into another hidden vector, how large a change to the matrix should count as one step? **Scion chooses that unit from the layer's job.** An embedding can give each word vector its own movement budget. A hidden matrix can limit the largest amplification of any input direction. A classifier can bound how much each logit changes. The same global step size then has a more consistent meaning across widths. This is a choice of training algorithm. Prediction still uses the trained network's ordinary forward pass. [ICML 2025 paper, sections 2–3](https://proceedings.mlr.press/v267/pethick25a.html)

The strongest practical case in the paper is language-model pretraining with a small proxy for tuning. At a fixed 3-billion-parameter target, the reported validation losses were 2.882 for unconstrained Scion, 2.890 for constrained Scion, 2.909 for Muon and 3.024 for Adam. These are results for complete recipes transferred from a 124-million-parameter model. A strict layer-norm limit requires checking both the starting weights and the oracle. The fast matrix approximation in the released training code can exceed the nominal radius. [Paper, Table 5 and Appendix E](https://raw.githubusercontent.com/mlresearch/v267/main/assets/pethick25a/pethick25a.pdf#page=9) · [Conference-era reference implementation](https://github.com/LIONS-EPFL/scion/blob/7dd2396b43d7ebbe6c94ff422bb0fd06a4f42525/scion.py#L369-L396)

## Where the update comes from

A **linear minimization oracle** (LMO) returns a point in a permitted set that minimizes the inner product with its input. For a ball of radius $\rho$, a descent oracle $S$ satisfies $\langle g,S(g)\rangle=-\rho\lVert g\rVert_*$, where the dual norm $\lVert g\rVert_*$ is the maximum of $\langle g,u\rangle$ over the unit ball. Doubling a nonzero gradient preserves the chosen direction and distance, provided ties are resolved consistently. At zero every feasible point ties. The implementation below selects zero. A normalized direction can still be noisy. Even an unbiased gradient need not give an unbiased normalized direction. [Paper, Eq. 2, Table 1 and Appendix A.1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/pethick25a/pethick25a.pdf#page=2)

| Predecessor or alternative | Operation to carry over or change |
| --- | --- |
| Stochastic conditional gradient (SCG) | Mokhtari et al. average noisy gradients, minimize the resulting linear function over a set, then move partway toward that point. Scion keeps these operations for trained weights inside a ball. Its unconstrained version adds the point as a displacement. Pethick et al. supply the nonconvex analysis and layer-specific choices. [Mokhtari et al., section 3, Eqs. 3–5](https://www.jmlr.org/papers/volume21/18-764/18-764.pdf) |
| Stochastic spectral descent and modular duality | A matrix gradient's singular vectors identify a direction useful for an operator norm. A steepest step under a squared norm also multiplies the normalized direction by the gradient's dual norm. Scion omits that magnitude. The scaled spectral and embedding-column directions have precedents. Scion assembles them with output sign/row choices, constrained updates and a proxy-tuning recipe. [Paper, section 4 and Eq. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/pethick25a/pethick25a.pdf#page=6) · [Bernstein and Newhouse, sections 3–4](https://proceedings.mlr.press/v267/bernstein25a.html) |
| Muon | On a hidden matrix, take $M_k=g_k+\beta M_{k-1}$. With zero initial state, constant $\alpha=1-\beta$ and the same gradient sequence, Scion's average equals $\alpha M_k$. An exact scale-invariant spectral oracle gives the same update as **non-Nesterov** Muon if matrix scaling, rate and decay also match. The empirical comparator looks ahead using the current gradient and momentum, uses its own shape scaling, and uses Adam-family updates on the ends. Finite-precision normalization also perturbs exact equivalence. [Paper, sections 4, 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/pethick25a/pethick25a.pdf#page=6) · [Jordan's Muon description](https://kellerjordan.github.io/posts/muon/) |
| Normalized gradient descent, SignSGD and Signum | A Euclidean ball gives $-\rho g/\lVert g\rVert_2$ and a coordinate box gives $-\rho\,\mathrm{sign}(g)$. With $\alpha=1$ these use the current gradient. With an exponential moving average they use its history. A product of differently sized layer balls permits simultaneous moves by every layer. A single flattened Euclidean constraint would make layers compete for one budget. [Paper, Tables 1–4 and Eq. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/pethick25a/pethick25a.pdf#page=2) |

The norm in Eq. 6 is the largest of the individual layer norms divided by their radii. Its unit ball is a Cartesian product, so the linear objective separates across **distinct weights**. A tied embedding and readout share one weight and one gradient accumulator. They do not get two independently chosen points. For a nonzero direction the exact unconstrained step spends the block's prescribed budget. The constrained step spends a fraction of the distance from the current weight to the selected point, so its displacement need not have that length.

## Make a layer's unit explicit

Write a dense matrix in forward order $W\in\mathbb R^{m\times n}$, with $n$ inputs and $m$ outputs. A vector's root mean square (RMS) is its Euclidean norm divided by the square root of its length. The hidden-layer norm is $\sqrt{n/m}\lVert W\rVert_2$, where the matrix $2$-norm is the largest singular value. A bound of one ensures $\mathrm{RMS}(Wh)\leq\mathrm{RMS}(h)$. As a result the corresponding matrix oracle must multiply the unit spectral direction by $\sqrt{m/n}$. The factor belongs in initialization and updates whenever reproducing the boundary-initialized recipe. [Paper, section 3.1 and Appendices B.1–B.3](https://raw.githubusercontent.com/mlresearch/v267/main/assets/pethick25a/pethick25a.pdf#page=4)

| Role and assumed input | Shape of oracle ball, before multiplying by layer radius $\rho$ | Consequence |
| --- | --- | --- |
| Hidden dense matrix, RMS input and output | Spectral norm at most $\sqrt{m/n}$ | The polar direction normalizes each supported singular direction. |
| First dense image layer, pixel scales comparable across widths | Spectral norm at most $\max(1,\sqrt{m/n})$ | The floor avoids shrinking preactivations in a narrow proxy with $n>m$. It enlarges the RMS-to-RMS ball in this case. |
| Untied token embedding, one-hot token | Every column has Euclidean norm at most $\sqrt m$ | A token selects one column. Zero-gradient columns may stay zero in the oracle. If the table is stored as vocabulary by width, transpose before and after computing this direction. Alternatives include a spectral radius $\sqrt m$, and an entrywise cap of one. These bound the selected columns differently for general matrices. |
| Output matrix | Row length at most $1/\sqrt n$, or each entry at most $1/n$, or spectral cap $\sqrt{m/n}$ | The row bound controls the largest logit for RMS-bounded features. An entrywise cap $1/n$ also ensures it since $\lVert h\rVert_1\le n\,\mathrm{RMS}(h)$. This explains the factor even though one displayed intermediate norm inequality in section 3.1 prints its reciprocal. |
| Embedding tied to output | One stored matrix, sign direction with output fan-in $n$ | In the released deep language model the head's single $\rho/n$ scale applies to the combined gradient. An independent input-layer scale would apply a second update. |
| Vector bias, or an explicitly declared vector parameter | RMS ball with Euclidean radius $\sqrt m$, or a coordinate box of radius one for a sign-based bias | Start a bias at zero. Specify the vector's coordinates explicitly for higher-rank tokens or normalization parameters. The root reference implementation reduces `BiasRMS` along dimension 0, which has different behavior on a tensor with leading singleton dimension. |

The paper recommends Spectral → Spectral → Sign for images, ColNorm → Spectral → Sign for untied one-hot inputs, and Sign → Spectral → Sign when the endpoint weights are tied. These are candidate configurations. Table 6 also scales a column-only network by $\sqrt m/n$ in the non-token layers, a row-only network by $1/\sqrt n$ there, and a sign-only network by $1/n$. Using the unscaled sign of every flattened gradient loses that width adjustment. The row-only one-hot first layer uses row length one. A token input's one-hot norm identities do not make the full matrix operators or their updates identical. [Paper, Tables 2–4 and 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/pethick25a/pethick25a.pdf#page=4)

### 1. Compute the block oracle and its bound

Inputs are a finite real gradient `G` in *forward* layout, a family and its cap `c>0` in ordinary matrix or vector units (already includes the role factor and $\rho$ from the table), and a spectral backend. `SPECTRAL` uses the largest singular value, `COLUMN` the largest column length, `ROW` the largest row length, `BOX` the largest absolute entry, and `VECTOR` Euclidean length of a declared vector. `LENGTH` and `FROB` are Euclidean and Frobenius norms. `REDUCED_SVD` returns aligned singular triplets in descending order; exact arithmetic uses all strictly positive singular values. `sign(0)=0`. Each block has positive dimensions. `BF16` denotes bfloat16, and `@` matrix multiplication. `BOUND` and `DESCENT` return results in the same layout as their inputs when the result is a tensor. An overflow, nonfinite intermediate, failed factorization or invalid reduction in these routines signals NUMERIC_FAILURE to the enclosing optimizer. A checked operation signals this failure before its value is consumed. CERTIFIED_WITHIN treats each finite stored entry and the configured positive finite cap as its exact binary rational value. To enforce an analytic cap with an irrational width factor, supply an exact squared cap or round the representable cap downward. An ordinary working-precision norm is only an estimate.

~~~
BOUND(W, family):
    if family == SPECTRAL: return largest_singular_value(W)
    if family == COLUMN:   return max_j LENGTH(W[:,j])
    if family == ROW:      return max_i LENGTH(W[i,:])
    if family == BOX:      return max_i abs(W flattened at i)
    if family == VECTOR:   return LENGTH(W)

CERTIFIED_WITHIN(W, family, c):
    if W or c contains any nonfinite value: return false
    # The following comparisons, sums and products are exact on represented values.
    r = c*c
    if family == BOX: return all entries have absolute value <= c
    if family == VECTOR: return sum_i W[i]^2 <= r
    if family == ROW: return every row has sum of squared entries <= r
    if family == COLUMN: return every column has sum of squared entries <= r
    # Largest singular value <= c iff this symmetric matrix is positive semidefinite.
    gram = W @ transpose(W) if rows(W) <= columns(W) else transpose(W) @ W
    A = r*identity(rows(gram)) - gram
    while A has at least one row:
        if any diagonal entry is negative: return false
        if all diagonal entries are zero: return every entry of A is zero
        k = first index with positive diagonal
        J = all remaining indices
        A = A[J,J] - outer(A[J,k], A[k,J]) / A[k,k]
    return true

UNIT_POLAR(G, backend):
    if all entries of G are zero: return zeros_like(G)
    if backend == EXACT:
        U, s, Vt = REDUCED_SVD(G)
        J = indices where s > 0
        return U[:,J] @ Vt[J,:]
    # RELEASE5 reproduces the published implementation's polynomial.
    # CAPPED5 adds a proposed conservative hard-bound step.
    require backend in {RELEASE5, CAPPED5}
    X = BF16(G)
    tall = rows(X) > columns(X)
    if tall: X = transpose(X)
    X = X / (FROB(X) + 1e-7)
    repeat 5 times:
        A = X @ transpose(X)
        B = (-4.7750*A) + (2.0315*A) @ A
        X = 3.4445*X + B @ X
    if tall: X = transpose(X)
    if not all_finite(X): signal NUMERIC_FAILURE
    if backend == CAPPED5:
        X = promote_to_working_precision(X)
        u = max_j sum_i abs(X[i,j])
        v = max_i sum_j abs(X[i,j])
        bound = sqrt(u)*sqrt(v)            # checked working-precision product
        X = X / max(1, bound)
    return X

DESCENT(G, family, c, backend):
    if family == SPECTRAL: return -c * UNIT_POLAR(G, backend)
    if family == BOX: return -c * sign(G)
    S = zeros_like(G)
    # The following slices partition G. Each index is visited exactly once.
    if family == COLUMN: slices = all columns
    if family == ROW:    slices = all rows
    if family == VECTOR: slices = [the whole vector]
    for t in slices:
        a = LENGTH(G[t])
        if a > 0: S[t] = -c * G[t] / a
    return S
~~~

For $G=\operatorname{diag}(3,1)$, $c=2$, the exact spectral point is $\operatorname{diag}(-2,-2)$. Its inner product with $G$ is $-8$. A rank-one answer gives $-6$ and belongs to a different oracle, one for a nuclear-norm ball. For a rank-deficient gradient, the canonical partial polar factor used above produces no change on null singular spaces. Filling them with compatible orthogonal directions can be another optimizer of the same linear problem, but gives different training updates. Use a documented numerical rank tolerance in floating-point singular value decomposition when verifying near-zero spectra. A deliberate truncation of a genuinely positive mode is approximate. [Paper, Table 2 and Lemma C.5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/pethick25a/pethick25a.pdf#page=17)

The release's functions return **positive** directions and the optimizer subtracts them once. Here `DESCENT` returns a negative direction and the caller adds it once. Adding an extra minus sign would ascend. The release adds an epsilon in the column, row and bias denominators. Its polynomial replaces singular values by a rapidly computed approximation, which can undershoot or overshoot one. Even a one-dimensional positive input gives a quintic value other than one. The theory applies to the exact LMO. `CAPPED5` is a proposed modification: $\lVert X\rVert_2\le\sqrt{\lVert X\rVert_1\lVert X\rVert_\infty}$ makes this point feasible in exact arithmetic. It can shrink useful modes, and feasibility alone does not restore the oracle's optimal inner product. For a strict target, certify the stored candidate after casting. For example, a stored row $(1,1/128)$ exceeds a unit cap because its squared length is exactly $1+2^{-14}$; computing its norm in bfloat16 can report one. The strict reference rejects it. The spectral test uses the equivalence between a bound on singular values and positive semidefiniteness of the shifted Gram matrix. Eliminating a strictly positive diagonal pivot preserves this test through its Schur complement. A symmetric matrix with all-zero diagonal is positive semidefinite only if it is zero. [Reference oracles and exact-helper convention](https://github.com/LIONS-EPFL/scion/blob/7dd2396b43d7ebbe6c94ff422bb0fd06a4f42525/scion.py#L18-L190) · [Polynomial kernel](https://github.com/LIONS-EPFL/scion/blob/7dd2396b43d7ebbe6c94ff422bb0fd06a4f42525/scion.py#L369-L401)

### 2. Choose a feasible start or retain a checkpoint

Inputs are a physical saved tensor and its block specification `b`. `b.view` maps stored coordinates to forward layout, `b.store` is its inverse, `b.bias` identifies a bias, and `b.family` and positive `b.c` define the ball in forward coordinates. A transposed embedding uses matrix transposition in both directions. `KEEP` reads a pretrained weight or an ordinary host initialization. `BOUNDARY` is the paper's initialization for matrices. Its bias convention is zero. `QR` is a thin QR factorization. `Gaussian` draws independent standard normals, and coin flips are independent. A saved parameter retains its original storage dtype. `strict` requests a hard norm limit and `rescale` explicitly permits a change to the imported function. A rejection leaves the original checkpoint intact.

~~~
START(saved, b, mode, strict, rescale):
    on NUMERIC_FAILURE anywhere in START: return REJECT
    family,c = b.family,b.c
    template = b.view(saved)
    if mode == KEEP:
        W = copy(template)
    else if family == VECTOR or b.bias:
        W = zeros_like(template)
    else if family == SPECTRAL:
        m,n = shape(template)
        repeat:
            Q,R = QR(Gaussian(max(m,n), min(m,n)))
        until diagonal(R) has no zeros
        Q = Q @ diag(sign(diagonal(R)))
        if m < n: Q = transpose(Q)
        W = c * Q
    else if family == BOX:
        W = c * array_of_independent_uniform_choices([-1,1], shape(template))
    else:
        # Matching column or row normalization of a random Gaussian matrix.
        W = Gaussian(shape(template))
        W = DESCENT(-W, family, c, EXACT)
    if not all_finite(W): return REJECT
    if strict and not CERTIFIED_WITHIN(W,family,c):
        if not rescale: return REJECT
        W = W * (c / BOUND(W,family))
    stored = cast_to_dtype(b.store(W), dtype(saved))
    if not all_finite(stored): return REJECT
    if strict and not CERTIFIED_WITHIN(b.view(stored),family,c): return REJECT
    return stored
~~~

For an untied table saved as three token rows $(1,0),(1,0),(0,0)$, transposing first gives three forward columns of lengths $1,1,0$. A column cap of one accepts the table and returns it in its original storage layout. Checking stored columns would instead reject it at $\sqrt{2}$. For a two-coordinate checkpoint row $(3,4)$ with cap $2$, `KEEP` preserves it exactly in an unconstrained run. A strict run must enlarge the cap, reject the import, or explicitly permit the changed row $(1.2,1.6)$. Those decimal coordinates are the real-arithmetic target. If their stored rounding puts the row outside the cap, START rejects it. The rescaling changes predictions and should have its own baseline. Run the start operation once per unique parameter, then attach its views. Initialize optimizer state to zero only for a new run. A resume restores the accepted weights and state directly. The paper's shallow models used boundary initialization. The deep NanoGPT and DeiT configurations list “No” for it. This distinction matters even before approximating an oracle. [Paper, Appendix B.3 and Tables 7–11](https://raw.githubusercontent.com/mlresearch/v267/main/assets/pethick25a/pethick25a.pdf#page=16)

## Training, checkpoints and inference

### 3. Advance the state once per accepted batch

Inputs are the stored weights `W`, one state tensor `D` per unique trainable parameter, an averaged gradient `g` in the same storage coordinates, and a layout map `view` with exact inverse `store` for each block. A transposed embedding view has a transposed inverse. A square spatial kernel can use a flatten/unflatten pair. Each physical parameter has exactly one group, family and cap `c`. FIT passes STEP only the groups active at the current accepted step. All other entries of W and D are preserved. `SCG` is constrained, `USCG` unconstrained, and `ALMOND` averages signed oracle outputs. Initialize `D` to zeros once. All groups here use the same mode. `MISSING` marks no computation path from the batch loss to that weight; a connected zero gradient is a tensor. `alpha` is the weight on the **new** observation, `gamma` the step size, and `strict` requests verified feasibility at stored precision. The numbered algorithm boxes use $0<\gamma<1$. The portable code includes zero for a schedule position with no weight movement and one for a full constrained move. Use `strict` only with SCG, feasible starts and exact or capped directions. Rejections return the previous full state.

~~~
STEP(W, D, g, groups, mode, alpha, gamma, backend, strict):
    require 0 < alpha <= 1 and 0 <= gamma <= 1
    if strict: require mode == SCG and backend in {EXACT, CAPPED5}
    on NUMERIC_FAILURE anywhere before commit: discard candidates and return REJECT
    candidates = empty map
    for b in groups in a stable order:
        if g[b] is MISSING: continue
        w = b.view(W[b]); prev = b.view(D[b]); grad = b.view(g[b])
        if not all_finite(w, prev, grad): return REJECT
        if mode == ALMOND:
            point = DESCENT(grad, b.family, b.c, backend)
            d = (1-alpha)*prev + alpha*point
            next = w + gamma*d
        else:
            d = (1-alpha)*prev + alpha*grad
            point = DESCENT(d, b.family, b.c, backend)
            if mode == SCG:  next = (1-gamma)*w + gamma*point
            if mode == USCG: next = w + gamma*point
        ws = cast_to_weight_dtype(b.store(next))
        ds = cast_to_state_dtype(b.store(d))
        if not all_finite(point, ws, ds): return REJECT
        if strict and (not CERTIFIED_WITHIN(point,b.family,b.c)
                       or not CERTIFIED_WITHIN(b.view(ws),b.family,b.c)): return REJECT
        candidates[b] = (ws, ds)
    commit all candidates together into W,D
    return ACCEPT(W,D)
~~~

With a one-dimensional box $[-1,1]$, $w_0=0.8$, $d_0=0$, $\alpha=\gamma=0.5$ and two gradients $+3,-1$, the first average is $1.5$, the second $0.25$. Both select $-1$. SCG produces $-0.1,-0.55$; unconstrained Scion produces $0.3,-0.2$. ALMOND (averaged LMO directional descent) selects $-1,+1$ first, averages those points to $-0.5,+0.25$, and produces $0.55,0.675$. The second ALMOND movement reverses direction while the other two keep moving down. Appendix D.3 explains why averaging *after* this nonlinear operation leaves a noise term in its bound even with momentum. Algorithm 4 specifies a constant $0<\alpha<1$. The endpoint and scheduled values supported by the shared code are engineering extensions of that algorithm. No separate ALMOND benchmark appears in section 6. With a connected zero gradient, residual momentum may still move the weight. With zero residual state as well, constrained Scion still shrinks a nonzero weight by $1-\gamma$, whereas a missing gradient skips the weight entirely in the reference code. [Paper, Algorithms 1–4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/pethick25a/pethick25a.pdf#page=28) · [Reference step](https://github.com/LIONS-EPFL/scion/blob/7dd2396b43d7ebbe6c94ff422bb0fd06a4f42525/scion.py#L260-L283)

For exact SCG, the next weight is a convex combination of two feasible points. The proof needs a feasible starting point, a feasible oracle point and $0\le\gamma\le1$. For USCG the triangle inequality gives $\lVert W_T\rVert\le\lVert W_0\rVert+\rho\sum_{t=1}^T\gamma_t$ in the chosen layer norm. Adding decoupled decay $-\gamma\mu W$ to that update gives a constrained step with fraction $\gamma\mu$ toward a point of radius $\rho/\mu$ when $\mu>0$ and $\gamma\mu\le1$. The enlarged ball requires initial feasibility too. Adding an $L^2$ penalty **inside** the gradient changes the oracle's input and need not give the same recurrence. [Paper, section 3 and Insight 3.1](https://raw.githubusercontent.com/mlresearch/v267/main/assets/pethick25a/pethick25a.pdf#page=3)

### 4. Supply the gradient, finish the run and use the result

Inputs are an initialized differentiable host network with one stored weight per group, batches of inputs and aligned targets, and per-position loss `ell`. `HOST` evaluates the declared model with the supplied weights and mode, including its normalization and stochastic layers. `GRAD` differentiates with respect to unique physical parameters. `TRAIN` may use stochastic layers, and `EVAL` disables training-only randomness and state updates. `T` counts accepted optimizer steps, `T>=1`. `THEORY` samples one of the T pre-update states uniformly. `LAST` deploys the weights after the Tth update (Algorithm 3 calls this state $x^n$ after $n-1$ updates). The host provides stable minibatches with at least one valid target across all shards; it may supply a padding mask. The scheduler supplies one pair of scalars per accepted step. Each group has a static frozen flag or a fixed schedule of flags indexed by accepted step. Frozen weights still take part in the forward pass and can transmit gradients to other weights. Their own weights and optimizer history stay untouched. On unfreezing, a block resumes its saved history; a block frozen since initialization starts from zero. Set the storage mode to ORDINARY for the separate average or LIGHT for the dense, constant-alpha path below. A CHECKPOINT is an independent deep snapshot or an equivalent recoverable replay point. It contains the manifest (total horizon, complete rate and freeze schedules, group IDs/layouts/caps, backend, storage and output modes, strict policy, model and optimizer definitions), weights, mutable host buffers, optimizer tensors, next step, data cursor, all random generator states, the preselected theory index and the sampled model if already captured. RESTORE reinstates these fields before drawing data or random numbers. Retries reuse the original total horizon and schedule indices.

~~~
FIT(host, W, state, stream, groups, T, output, schedule, mode, backend, strict,
    storage=ORDINARY, resume=NONE):
    spec = manifest_of_all_arguments_and_group_layouts_excluding_mutable_state()
    if resume exists:
        require resume.manifest == spec
        (W,state,k,chosen,sample) = RESTORE(resume, host, stream, all_random_streams)
    else:
        k = 1
        sample = NONE
        chosen = UniformInteger(1,T) if output == THEORY else NONE
        # Initial W from START; state is zero D in stored layout or zero H in forward layout.
    boundary = CHECKPOINT(spec,host,W,state,stream,all_random_streams,k,chosen,sample)
    while k <= T:
        old = boundary
        on NUMERIC_FAILURE in this batch, or REJECT below:
            RESTORE(old, host, stream, all_random_streams)
            return FAILED_AT(k, old)
        if output == THEORY and k == chosen: sample = snapshot_model(host,W)
        shards = stream.peek_next_logical_batch()
        N = sum over all shards of count(valid target positions)
        if N == 0: activate the batch rejection handler
        alpha,gamma = schedule[k]
        # Resolve frozen flags from the checkpointed schedule at this accepted-step index.
        active = [b in groups whose frozen flag at k is false]
        if storage == LIGHT:
            result = LIGHT_BATCH(host,W,state,shards,N,active,alpha,gamma,mode,backend,old,strict)
        else:
            initialize fresh_sum[b]=0 and present[b]=false per active block on each worker
            for shard in each worker's local portion of shards:
                logits = HOST(host, W, shard.inputs, TRAIN)
                loss_part = sum(ell(logits[i],shard.targets[i]) for valid i) / N
                for (b,v) in connected gradients GRAD(loss_part, W restricted to active physical parameters):
                    fresh_sum[b] += v; present[b] = true
            for each b in active:
                g[b] = SUM_workers(fresh_sum[b]) if ANY_worker(present[b]) else MISSING
            result = STEP(W,state,g,active,mode,alpha,gamma,backend,strict)
        if result == REJECT: activate the batch rejection handler
        W,state = result.weights,result.state
        stream.consume_peeked_batch()
        k = k+1
        boundary = CHECKPOINT(spec,host,W,state,stream,all_random_streams,k,chosen,sample)
        if a durable checkpoint is requested at this boundary: save(boundary)
    model = sample if output == THEORY else snapshot_model(host,W)
    return model, boundary

PREDICT(model, inputs):
    return HOST(model.structure_and_buffers, model.weights, inputs, EVAL)
~~~

“Fresh” above means zero accumulation for each new logical batch. Sum gradients already divided by the global valid-target count. With a framework that averages across workers, compensate for the worker count or equivalently use a correctly weighted global mean. For two shards with one and three valid tokens, the shard means have weights $1/4$ and $3/4$. Normalize once and call the oracle once. Averaging an oracle result from each worker or microbatch defines a different optimizer. A retry passes the returned boundary back to FIT as resume. For example, if $T=3$, the sampled index was 2, and step 3 fails, resuming starts at step 3 and returns the already captured pre-step-2 model on success. A change of backend starts an explicitly labeled comparison from the accepted weights and state, outside the identical-replay claim. A block that has never been active starts with zero state. A temporarily frozen block resumes with its saved state. A newly added trainable path requires a new manifest; zero is a clean initial state for it. Evaluation and activation recomputation must never call `STEP`. Implementations can stage candidates, replay from a checkpoint or make failure fatal before deploying any partially updated model. The transactional checks here are portable design choices, not features promised by the release. [Reference NanoGPT batch and step caller](https://github.com/LIONS-EPFL/scion/blob/7dd2396b43d7ebbe6c94ff422bb0fd06a4f42525/examples/modded-nanogpt/train_gpt_scion.py#L524-L548)

For the scalar SCG example above, a host with output $wh$ gives $-1.1$ on $h=2$ at the last iterate. With two updates, the theoretical output is drawn from the pre-update weights $0.8,-0.1$, giving $1.6$ or $-0.2$. Selecting an average of these weights, or sampling the final one, would change the reported random-iterate quantity. Algorithms 1, 2 and 4 analyze the random choice. Algorithm 3 and Appendix E.4 use the last model. The paper's nonconvex analysis assumes a lower-bounded smooth objective in the chosen geometry, unbiased stochastic gradients and bounded Euclidean noise variance. With $\alpha_k=1/\sqrt{k}$ and horizon-scaled $\gamma$ of order $T^{-3/4}$, Theorems 5.5 and 5.7 yield a leading $T^{-1/4}$ rate. The former measures expected dual gradient norm. The latter bounds the expected linearized constrained gap against each fixed feasible comparator; the theorem's printed quantifiers alone do not move a maximization inside the expectation. For constant $\alpha$ (first observation given full weight in the analysis) and $\gamma=T^{-1/2}$, the bounds retain a noise floor. These results concern stationarity and specific schedules. They give no last-iterate validation-loss forecast. [Paper, Theorems 5.4–5.7 and Appendix D](https://raw.githubusercontent.com/mlresearch/v267/main/assets/pethick25a/pethick25a.pdf#page=8)

### 5. Reuse the gradient buffer when memory is scarce

Inputs are the list of active dense blocks selected by FIT for this step, the complete stored weights and history, a fixed $0<\alpha\le1$, the same family, cap, layout and backend as `STEP`, and the host, shards and global valid-target count from `FIT`. Exact equivalence of ordinary and Light steps assumes a scale-invariant oracle and exact arithmetic. Every block on the active list must be connected on at least one shard in this batch. A connected zero-valued gradient counts. A frozen block is absent from the list; neither backward accumulation nor the optimizer writes to its history. The host still uses its weight in the forward pass. `H` is stored where backward accumulates gradients. It starts at zero and holds the **decayed** raw accumulator between steps, in forward layout. `LIGHT_BATCH` replaces both gradient accumulation and `STEP` for SCG or USCG in `FIT`. Its single-device notation assumes distributed callers first arrange that only fresh contributions are summed globally, never multiple copies of old history. `old` is a restorable pre-batch boundary; consistent rollback can cost extra storage or replay.

~~~
LIGHT_BATCH(host,W,H,shards,N,active,alpha,gamma,mode,backend,old,strict):
    on NUMERIC_FAILURE anywhere in this batch:
        restore every field of old, including ALL blocks and their pre-backward H
        return REJECT
    require mode in {SCG,USCG} and 0 < alpha <= 1 and 0 <= gamma <= 1
    if strict: require mode == SCG and backend in {EXACT,CAPPED5}
    # All backward contributions use the same pre-step weights W.
    # For masked losses, weight each shard's loss sum by 1/global_valid_count.
    seen = empty set of active block IDs
    for shard in shards:
        logits = HOST(host,W,shard.inputs,TRAIN)
        loss_part = sum(ell(logits[i],shard.targets[i]) for valid i) / N
        # On distributed workers reduce only each new contribution across workers.
        for (b,v) in connected gradients GRAD(loss_part, W restricted to active parameters):
            H[b] += b.view(v)
            seen.add(b.id)
    if any active ID is absent from the global union of seen:
        restore(old); return REJECT
    for b in active:
        G = H[b]
        if not all_finite(G): restore(old); return REJECT
        P = DESCENT(G,b.family,b.c,backend)
        base = (1-gamma)*b.view(W[b]) if mode == SCG else b.view(W[b])
        ws = cast_to_weight_dtype(b.store(base + gamma*P))
        hs = cast_to_buffer_dtype((1-alpha)*G)
        if not all_finite(P,ws,hs): restore(old); return REJECT
        if strict and (not CERTIFIED_WITHIN(P,b.family,b.c)
                       or not CERTIFIED_WITHIN(b.view(ws),b.family,b.c)):
            restore(old); return REJECT
        W[b] = ws
        H[b] = hs
    return ACCEPT(W,H)
~~~

Consider a frozen scalar with cap one, $w=1$, a zero Light buffer and $\gamma=1/4$, alongside a dense active block. The frozen block contributes no accumulator entry and receives no update; its weight is still 1. Iterating over all blocks would shrink it to $3/4$ even with zero history. If its saved buffer was $H=1/2$ before freezing, that value also survives unchanged. On the first unfrozen step with gradient $-1$, $\alpha=1/2$ and the same rate, the accumulated input is $-1/2$. Its signed box point is $+1$, so the new constrained weight is 1 and the saved buffer becomes $-1/4$. A retry or resume uses the same freeze flags at the same step index.

If a later block overflows in the polynomial after an earlier block has written weights and history, the numerical-failure handler reloads the complete pre-batch checkpoint. Retrying sees the old weights and old decayed history on both blocks, with no gradient from the failed attempt. With constant $\alpha$, the ordinary average is $\alpha G_k$, where $G_k=(1-\alpha)G_{k-1}+g_k$. The exact oracle ignores that positive factor. For $\alpha=0.5$ and gradients $3,-1$, the pre-oracle values are $3,0.5$, twice the ordinary averages $1.5,0.25$. The signs, parameter updates and inference predictions agree. If the buffer is cleared between steps, the second direction reverses. At $\alpha=1$ the stored buffer must become zero after each step. The conference-era `ScionLight.step` decays only when `momentum != 1`. Without an explicit clear at one, gradients accumulate across batches. Variable $\alpha_k$, loss scaling applied to old history, or normalization with an additive epsilon can also invalidate exact equivalence. Use separate ordinary state for varying $\alpha$, sparse/missing paths, uncertain loss scaling or unsupported collectives. For the approximate release backend, assess agreement numerically instead of assuming algebraic identity. [Paper, Appendix E.2](https://raw.githubusercontent.com/mlresearch/v267/main/assets/pethick25a/pethick25a.pdf#page=31) · [ScionLight.step](https://github.com/LIONS-EPFL/scion/blob/7dd2396b43d7ebbe6c94ff422bb0fd06a4f42525/scion.py#L338-L356)

Serialize `H` explicitly between completed batches at this pin. An ordinary parameter checkpoint does not include pending `.grad` buffers. A later reference revision adds save/load hooks. In the example using equal-size microbatches, the caller multiplies the existing history by the accumulation count before adding microbatch gradients, then divides the whole buffer by the count. This preserves the historical coefficient. Unequal counts require weighting the new terms as in `FIT`. If a gradient overflows after being added into the only persistent buffer, zeroing that buffer discards valid history. Restoring a known boundary or terminating the run is required before making fresh predictions from an accepted checkpoint. [Conference-era Light caller](https://github.com/LIONS-EPFL/scion/blob/7dd2396b43d7ebbe6c94ff422bb0fd06a4f42525/examples/modded-nanogpt/train_gpt_scionlight.py#L555-L585) · [Later state hooks](https://github.com/LIONS-EPFL/scion/blob/756fa8bfda8883873ce5654f6c290d8e4274f997/scion.py#L336-L404)

## Where to use it and how to transfer a recipe

For pretraining, keep the attention, residual, loss and data choices of the host design visible. For fine-tuning a model, keeping weights and forward operations preserves its initial predictions exactly, up to numerical implementation. Starting an optimizer with a fresh zero average changes subsequent training. Converting an Adam second moment into a Scion direction has no defined meaning. Retain a compatible Scion state only for a true continuation with the same groups, layouts, roles and state interpretation. Changing normalization, squaring an activation, untying weights or projecting a checkpoint changes the comparison; none is required just to change the optimizer.

### 6. Use one sign update for a tied token table

Inputs are a vocabulary of size `V`, hidden width `h`, token batches `X` with at least one context token, shifted targets `Y` and a validity mask for next-token prediction. `E[V,h]` is one physical array. `CORE` is the existing differentiable causal network from embedding sequences to final hidden states of width `h`, including its normalizations. `theta` comprises the distinct hidden dense matrices in this example. All are trainable. `GATHER` preserves token order and repeats. `HEAD` means matrix multiplication by the transpose of `E` in row-vector convention. `FIT` supplies a global mean of the masked cross-entropy; `PREDICT` returns logits without target access. `rho_hidden` and `rho_tied` are per-role radius multipliers.

~~~
TIED_HOST(E,theta,X,mode):
    Z = GATHER(E, rows=X)                  # [batch, time, h]
    H = CORE(theta,Z,mode)                 # [batch, time, h]
    return H @ transpose(E)                # [batch, time, V], same E

TIED_GROUPS(E,theta,rho_hidden,rho_tied):
    groups = [(E, family=BOX, c=rho_tied/h, view=identity, store=identity, bias=false, frozen=false)]
    for distinct K in theta:               # K maps n input coordinates to m outputs
        m,n = shape(K)
        append (K, family=SPECTRAL, c=rho_hidden*sqrt(m/n),
                view=identity, store=identity, bias=false, frozen=false) to groups
    require each trainable physical parameter occurs exactly once
    return groups

TIED_RUN(loaded, stream, targets_and_masks, T, schedule, mode, radii, backend, strict):
    groups = TIED_GROUPS(loaded.E,loaded.theta,radii.hidden,radii.tied)
    for b in groups:
        w[b] = START(loaded[b],b,KEEP,strict,rescale=false)
        if w[b] == REJECT: return REJECT
    D = one zero tensor per unique b
    result = FIT(TIED_HOST,w,D,zip_batches(stream,targets_and_masks),
                 groups,T,LAST,schedule,mode,backend,strict)
    if result is FAILED_AT: return result
    return result.model, result.checkpoint

NEXT(model, context):
    logits = PREDICT(model,context)[last context position for each example, :]
    return lowest vocabulary index attaining each row's largest logit
~~~

Both appearances of $E$ contribute to one derivative. For a one-token, width-one host with identity core, $E=(1,2)^\top$, input token 0 and target token 0, the logits are $(1,2)$. Put $q=e^2/(e+e^2)$. The head gradient is $(-q,q)^\top$. The embedding path adds $(q,0)^\top$ because $(-q)\cdot1+q\cdot2=q$. Their sum is $(0,q)^\top$. At cap one, unconstrained rate $0.25$ and zero history, the result is $(1,1.75)^\top$; the next-token decision remains token 1. Two separate sign steps would cancel at the first row in this particular example, but two constrained shrinkages would change it twice. More generally, with unequal opposing contributions (e.g., $+3,-1$), combining signs can cancel a nonzero total. Tied weights require a single combined derivative even on the first update. The release ties the same arrays, groups only the head and hidden blocks, and applies the head on just the last position for generation. [Reference forward](https://github.com/LIONS-EPFL/scion/blob/7dd2396b43d7ebbe6c94ff422bb0fd06a4f42525/examples/modded-nanogpt/train_gpt_scion.py#L224-L259) · [Reference groups](https://github.com/LIONS-EPFL/scion/blob/7dd2396b43d7ebbe6c94ff422bb0fd06a4f42525/examples/modded-nanogpt/train_gpt_scion.py#L415-L430)

For an untied embedding table stored as $V\times h$, first transpose its gradient to $h\times V$ and use a column cap $\rho_{\rm in}\sqrt h$. Restore storage order afterward. The readout keeps its own group. With tokens appearing several times, scatter-add their gradient contributions into the same row **before** normalization. In a connected dense block with zero history and a zero-gradient token row, USCG leaves that row alone, while SCG multiplies the old row by $1-\gamma$. A sparse optimizer that updates only visited rows would therefore alter the constrained algorithm. A memory-limited recommender with millions of mostly unseen tokens is a poor match for an unmodified dense constrained implementation. A model accessible only through inference provides no per-parameter gradients at all.

For convolution, the conference-era helper reshapes a square two-dimensional kernel $(m,n,k,k)$ into $(m,nk^2)$, applies a polar approximation and multiplies by $\rho\sqrt{m/n}/k^2$ before restoring its shape. This is a particular filter-tensor recipe. The spectral norm of that flattened matrix is different from the norm of a convolution on an entire image with overlapping patches and padding. The reference boundary initializer instead orthogonalizes every spatial offset separately. Do not infer feasibility of a hard **flattened** cap from that initialization alone. Test the actual plain norm if a constraint matters. Grouped, non-square and higher-dimensional convolutions need an explicit layout and radius decision. Image classifiers with learnable positional tokens likewise need an explicit reduction axis; an unexamined default can turn a vectorwise norm into per-coordinate signs. [Conference-era convolution helper](https://github.com/LIONS-EPFL/scion/blob/7dd2396b43d7ebbe6c94ff422bb0fd06a4f42525/scion.py#L108-L129) · [DeiT grouping](https://github.com/LIONS-EPFL/scion/blob/7dd2396b43d7ebbe6c94ff422bb0fd06a4f42525/examples/deit/main_scion.py#L392-L418)

### What to tune on a smaller model

1. Fix the task, loss denominator, architecture family, model grouping and width rule. Use the same data split and initialization policy across optimizers. Choose constrained and unconstrained as different candidates. Starting from pretrained weights, first compare their forward predictions to the source model. For a strict run either match the initial per-block caps or report the separately evaluated rescaling.
2. Tune input, hidden and output radius multipliers on the proxy, then sweep the common peak rate and pick the best **held-out** loss at a specified budget and checkpoint rule. For tied tables tune only two independent multipliers. For USCG the products $\gamma\rho_b$ determine displacements at fixed gradients. Fix one reference radius before tuning relative radii. In SCG $\gamma$ also controls shrinkage, so identical products need not give identical training.
3. Use the paper configurations as starts only in matching settings. Deep NanoGPT used $\alpha=0.1$, hidden $\rho=50$, tied head $\rho=3000$, 5,100 updates, batch 512 sequences of length 1,024, no warmup and linear decay during the last 28.5%. The example program sets peak rate 0.00036; the README also illustrates $2^{-12}$. These are different records, not a unique recovered winning rate. For shallow Shakespeare the paper used radii $1,3,10$, batch 32 and 122 updates; for the short CIFAR-10 convolutional runs it used $\alpha=0.5$. Small $\alpha$ smooths a noisy estimate but slows changes after the gradient reverses. Watch directional stability and early progress. Revisit peak rate, warmup or depth scaling if hidden-activation changes grow with width or if a pretrained representation degrades on the first steps. [Paper, Tables 7–10](https://raw.githubusercontent.com/mlresearch/v267/main/assets/pethick25a/pethick25a.pdf#page=35) · [Example configuration](https://github.com/LIONS-EPFL/scion/blob/7dd2396b43d7ebbe6c94ff422bb0fd06a4f42525/examples/modded-nanogpt/train_gpt_scion.py#L341-L364)
4. Transfer the recipe unchanged to one held-out larger width and separately allow each candidate a matched local retuning budget. Record validation loss, processed tokens, updates, wall time, peak memory, layer norms and preactivation RMS changes. A transferred loss tests direct reuse. A gain after retuning selects a new recipe. If the direct transfer fails, inspect which layer or scale drifted before attributing it to geometry. Doubling depth, changing sequence length, changing the sample budget or adding a residual branch goes beyond changing width alone.

## Experiments and the decisions they support

| Trial and source | What was compared | What a practitioner can infer |
| --- | --- | --- |
| FineWeb, Figures 1, 8 and Table 5 | Across 12-layer widths 512, 768, 1,280 and 2,560 (64M to 1B parameters), the red rate minima line up much more closely in the two Scion panels. Authors note a small 124M advantage across three runs. At 1B, tuned Muon 2.988 versus unconstrained Scion 2.984. The 3B transfer increased depth to 36 and used width 2,560. | There is direct evidence for trying a shared proxy rate in this family. Differences of a few thousandths have no reported uncertainty at 1B or 3B. The practical Muon uses Nesterov and an Adam head, and Scion uses scaled squared ReLU, $2\max(x,0)^2$. The experiment cannot apportion the loss difference among them. |
| FineWeb large-batch run, Figure 2 and section 6 | Fixed total tokens at 124M and fewer updates as batch increased. Each optimizer/batch pair swept peak rates from $2^{-17}$ through $2^{-5}$. Validation loss rises less for the two Scion lines. In an additional shortened run at batch 6,144, the authors report 25% less wall time to match Muon's larger loss. | This compares best tested rates at each batch. It supports testing time to a target, with data loading, communication and validation included on the target hardware. The paper suggests gradient-noise geometry and rank as possible explanations. At batch one a single dense-layer outer product has rank one, but a sequence with many training positions can still have a higher-rank gradient. Neither explanation was isolated. |
| ImageNet-1k DeiT-base, Figures 3, 12 and Table 11 | The target was 81.8% accuracy. AdamW used 300 epochs, batch 1,024, LayerNorm, GELU and five warmup epochs. Scion used 200 epochs, batch 4,096, parameter-free RMS normalization, scaled GELU and no warmup. Peak rates were 0.001, 0.00024 and 0.0004 for AdamW, unconstrained Scion and Scion. The paper reports about 30% fewer epochs and over 40% wall-clock speedup. Constrained Scion overtakes its unconstrained counterpart late. | The saving belongs to this combination. Match architecture, batch and schedule in a crossed comparison before crediting the oracle, then allow matched retuning. A shorter run can favor the method with better early progress and reverse the endpoint ordering. |
| Shallow models and long runs, Figures 4–7 and 9–11 | Figure 4 checks first-layer preactivation RMS at initialization. Figure 5 plots CIFAR-10 **training** loss across six multilayer perceptron widths for three readouts. Figures 6–7 show shallow Shakespeare validation loss for scaled sign, row, column and spectral choices. Figures 9–11 show layer norms over steps or epochs and CIFAR-10 accuracy sweeps. | Multiple scaled choices can transfer; the plots do not establish uniquely optimal layer geometry. Constraining weights curbed norm growth and helped in some longer runs, even when unconstrained Scion improved faster early. A norm plateau on its own is insufficient reason to choose a constrained recipe. Inspect the held-out loss at the intended horizon. |

The paper has no network-wiring figure. Its four algorithm boxes show the order of averaging, direction selection and weight updates. In the experimental plots, each colored width curve is a different model. The red rate markers identify discrete tested minima. The appendix includes modest shifts even in the scaled configurations. No confidence bands appear in the large-model sweep. Figure 11's left and middle panels have different vertical scales; similar slopes by eye cannot substitute for checking the displayed norm values. [Experimental figures and tables](https://raw.githubusercontent.com/mlresearch/v267/main/assets/pethick25a/pethick25a.pdf#page=9)

The one-step width argument in Lemma C.6 uses batch one, $\alpha=1$, a feed-forward multilayer perceptron, fixed input dimension with the first hidden width at least as large, suitable initialization and a Lipschitz activation vanishing at zero. The gradient of one dense layer is then an outer product, which makes the spectral direction explicit. Proper scaling keeps a typical hidden coordinate's change of order one under the paper's nondegeneracy reasoning. The argument also treats contributions as not perfectly canceling. For finite simultaneous changes, the exact identity is $\Delta(Wh)=\Delta W h + W\Delta h + \Delta W\,\Delta h$. The displayed expansion on p. 18 omits the mixed term when both right-hand factors refer to their old values. A complete finite-step proof would need to control that term as well. Multi-step optimal validation loss, momentum, tied token weights, attention, depth transfer and arbitrary pretrained checkpoints require separate evidence. [Paper, Appendix C.1–C.2](https://raw.githubusercontent.com/mlresearch/v267/main/assets/pethick25a/pethick25a.pdf#page=17) · [Saved study of maximal-update parametrization](tensor-programs-iv-2021-infinite-width-feature-learning.md)

## Costs and checks before adoption

Let $P$ count distinct trainable scalars. Training performs the host forward and backward passes plus one update per accepted batch. The ordinary Scion update can store weights, a fresh gradient and one average, each $O(P)$; $\alpha=1$ can omit the separate average. The Light arrangement retains weights and one gradient/history buffer between steps. A safety snapshot or a distinct full-precision master copy uses extra storage. Activations, gradients being reduced, validation, checkpoint copies and matrix workspaces contribute to peak memory. The paper's two-buffer count cannot be substituted for a measured accelerator peak. Native evaluation and deployment use only host weights, buffers, activations and ordinary prediction work. Training data, optimizer averages and oracle work do not enter a prediction. [Appendix E.2 and reference implementation](https://github.com/LIONS-EPFL/scion/blob/7dd2396b43d7ebbe6c94ff422bb0fd06a4f42525/scion.py#L260-L356)

For an $m\times n$ dense matrix, elementwise sign, row and column oracles cost $O(mn)$. Write $p=\min(m,n)$ and $q=\max(m,n)$. For $K$ polynomial iterations, the matrix products cost $O(K(p^2q+p^3))$ and require temporary matrices of order $pq+p^2$. A thin dense singular value decomposition has work of order $p^2q$ with different kernels and constants. The strict reference certifies each proposed direction and stored candidate. For spectral blocks its exact Gram and Schur-complement test costs $O(p^2q+p^3)$ arithmetic operations, with potentially expensive rational operands. This is a correctness reference. A faster guard can accept using an outward-rounded certified upper bound and fall back to the reference on undecided cases. Certification can erase the approximate kernel's speed advantage. Timing just one matrix kernel misses storage reads, full-model gradient aggregation and optimizer synchronization. Working with untied one-hot columns can avoid a vocabulary-scale matrix polar decomposition. Reducing the sign of each worker's local gradient instead of the raw combined gradient changes the training rule.

Prioritize three decisions. **For a hard cap**, compare EXACT, RELEASE5 and CAPPED5 on identical matrices with wide, narrow, rank-deficient, tiny and all-zero spectra. Record $\langle G,S\rangle$, the cap violation after casting and the difference from the exact dual objective. Repeat over several updates from a feasible boundary. Reject the polynomial for a strict deployment if it violates the cap; reject conservative capping for a performance target if the shrinkage costs more matched-budget validation loss or wall time than exact or ordinary Scion. **For proxy transfer**, compare a correct $\sqrt{m/n}$ hidden rule with a fixed matrix scale and use the same shapes, budgets and seeds. Inspect held-out minima and first-step coordinate changes across widths. **For memory**, compare Light versus separate state on the same two consecutive batches and after save/resume, including $\alpha=1$, mixed precision, padding, and a simulated overflow. Reject the Light route if direction drift or recovery makes the memory saving unusable. These are proposed discriminating tests; the numerical examples above are analytical traces. No optimizer or training experiment was run for this report.

## Sources and independent review

The supplied conference PDF, appendix, historical repository pin, later code differences, Muon record, and scope of the primary-source comparisons are documented in the source record. The paper and code provide no controlled estimate of the isolated effect of the oracle in the ImageNet speed result, strict feasibility of every approximate run, or transfer to unrelated architectures.
