# SPlus (2025): when can a training optimizer reuse old gradient directions?

SPlus keeps historical axes for each weight matrix, but decides how far to move along each axis from the **sign of the current smoothed gradient**. A large gradient along an axis that used to be quiet can no longer produce an enormous step through division by a small historical eigenvalue. The optimizer also scales each matrix update by its dimensions and maintains a second set of weights for evaluation. Across nine 10,000-step transformer training windows, the authors report an average of **0.439 times Adam's steps and 0.617 times its wall time** to reach Adam's endpoint validation loss. The strongest reason to try SPlus is the combination of infrequent matrix decompositions and good validation performance with weight averaging. An equally averaged SOAP optimizer won two of the three language-model comparisons. On all six restarts from trained weights, schedule-free Adam needed fewer wall-clock seconds than SPlus, while SPlus needed fewer updates. [Frans, Levine and Abbeel, NeurIPS 2025, Fig. 6 and Table 2](https://proceedings.neurips.cc/paper_files/paper/2025/file/fe722dac731f46d30b043c6b0db9a3ef-Paper-Conference.pdf#page=8)

## From Shampoo to SPlus

The input is an ordinary minibatch gradient of the original training loss. For an $m$-by-$n$ dense weight matrix, flattening its gradient produces $mn$ numbers. A full table of their pairwise second moments would contain $(mn)^2$ entries. Shampoo instead learns two smaller tables from the gradient $G$. The entries of $GG^T$ compare rows by summing over columns, and the entries of $G^TG$ compare columns by summing over rows. SPlus smooths these **uncentered** products across steps. Form the products after accumulating the minibatch gradient. Averaging individual examples' outer products gives a different statistic. The factors can be singular, including at initialization. They do not require a Hessian, extra training labels or samples drawn from the model. Appendix A.4's ideal exact-whitening argument requires an invertible second moment on the supported space. Correlated signs in a historical factored basis need not have identity covariance. [Paper, §§3–4 and Appendix A.4](https://proceedings.neurips.cc/paper_files/paper/2025/file/fe722dac731f46d30b043c6b0db9a3ef-Paper-Conference.pdf#page=3)

| Starting point | What changes and why it matters |
| --- | --- |
| Shampoo | Let $L,R$ be the two gradient-product averages. The reference direction is $L^{-1/4} M R^{-1/4}$ for momentum $M$, with damping or support restrictions needed for singular factors. Each pair of axes inherits the product of two eigenvalue powers. A cached small eigenvalue can amplify a later gradient. SPlus retains the eigenvectors of $L,R$ and discards their eigenvalues when computing the step. [Gupta et al., original Shampoo](https://proceedings.mlr.press/v80/gupta18a.html) |
| Sign descent and momentum | In the original coordinates, the sign of momentum assigns each nonzero entry magnitude one. SPlus first rotates the momentum into the factor eigenbases, takes the sign of **each entry**, and rotates back. It keeps momentum in the model's coordinates across basis changes. [Paper, Eqs. 10–15](https://proceedings.neurips.cc/paper_files/paper/2025/file/fe722dac731f46d30b043c6b0db9a3ef-Paper-Conference.pdf#page=4) |
| SOAP and eigenvalue-corrected Shampoo | These methods also reuse a factored basis. They estimate a separate historical second moment at each pair of axes and divide the rotated momentum by its estimated root mean square. SPlus needs no such array or rule to transport it when the basis changes. Only with an instantaneous denominator equal to the absolute value of the *same numerator*, compatible zero handling and no damping does that quotient reduce to sign. [SOAP paper](https://proceedings.iclr.cc/paper_files/paper/2025/hash/e988664070e9591f93fdcf605f7dc623-Abstract-Conference.html) · [Purifying Shampoo study](purifying-shampoo-2025-preconditioner-decomposition.md) |
| Muon and Scion's spectral update | A matrix polar factor replaces a nonzero singular value by one. This acts on singular values of the **current matrix**. Entrywise sign in **historical axes** generally gives another direction. For identity cached axes and $M=((1,1),(1,2))$, SPlus returns all ones before scaling, while the exact polar factor is identity because $M$ is symmetric positive definite. Both use only first-order training gradients, but their update matrices even have different ranks in this example. [Muon, method definition](https://kellerjordan.github.io/posts/muon/) · [Scion study](scion-2025-norm-constrained-lmos.md) |
| Shape-dependent scaling and weight averaging | Width-aware rates and parameter averaging both predate SPlus. The authors combine a transpose-symmetric factor $2/(m+n)$ with their signed direction and evaluate a moving average while differentiating at live weights. The averaging weights and training points differ from schedule-free Adam. [Paper, §§4.2–4.3](https://proceedings.neurips.cc/paper_files/paper/2025/file/fe722dac731f46d30b043c6b0db9a3ef-Paper-Conference.pdf#page=6) · [Schedule-free study](schedule-free-2024-the-road-less-scheduled.md) |

### What the bound buys

Write $Z=Q_L^TMQ_R$ and $U=Q_L\operatorname{sign}(Z)Q_R^T$. Each basis has orthonormal columns. A missing basis acts as an identity. Then $\|U\|_F^2$ equals the **number of nonzero entries of $Z$** in exact arithmetic, at most $mn$. The largest singular value cannot exceed the Frobenius norm. Thus the scaled direction has norm at most $2\sqrt{mn}/(m+n)\leq1$ for an ordinary matrix. A square dense nonzero sign array attains this bound in Frobenius norm. If $m$ and $n$ both grow by a factor $c$, the maximum unscaled norm grows by $c$ and the scaling shrinks by $c$. Transposing a $256\times1024$ matrix gives the same multiplier $2/1280$ in both orientations. The paper's $1/m$ alternative differs fourfold between these two layers. Neither algebra nor the plot guarantees the same best rate across depth, batch size or aspect ratios outside the experiment. Weight decay contributes an additional update. [Paper, Eqs. 12, 14–15 and Appendix A.3](https://proceedings.neurips.cc/paper_files/paper/2025/file/fe722dac731f46d30b043c6b0db9a3ef-Paper-Conference.pdf#page=5)

Equation 12 also prints an infinity-norm bound of $\max(\sqrt m,\sqrt n)$. Orthogonality alone does not imply this bound, even for the largest absolute entry. Take $Q_L=Q_R=2^{-1/2}\left(\begin{smallmatrix}1&1\\1&-1\end{smallmatrix}\right)$ and $M=\left(\begin{smallmatrix}2&0\\0&0\end{smallmatrix}\right)$. All four entries of $Z$ are one, so rotating its signs back returns $M$, whose largest entry is $2>\sqrt2$. The Frobenius bound still holds exactly. It controls a single direction's size. Loss divergence, large decay, overflow while computing Gram matrices and an unsuitable global rate remain possible.

## Implementing the published update

The primary path below reconstructs the **released benchmark**. Two selectable profiles reconstruct its standalone Optax and PyTorch updates. A fourth uses the paper's stated layer roles with the benchmark's execution order. These distinguish genuine implementation differences that change outputs. All operations on optimizer state are outside automatic differentiation. For a tied weight, sum all contributions to the same physical tensor before making one update. [Benchmark transform](https://github.com/kvfrans/splus/blob/d96bd16bc6c937256e2a28e5bf2cbd8c4984da68/experiments/optimizers/splus.py#L18-L106) · [Benchmark caller](https://github.com/kvfrans/splus/blob/d96bd16bc6c937256e2a28e5bf2cbd8c4984da68/experiments/train.py#L283-L349)

### Choose the axes and scale separately

Inputs are a finite live weight tensor $W$, its canonical parameter path, the layer role assigned by the model owner (`hidden_dense` or `other`), a positive integer dimension limit $D$, and positive fallback multiplier $k$. Profiles are `BENCH` (the symmetric-scaling experiment), `OPTAX`, `TORCH` and `ROLE` (paper roles with the benchmark step order). An absent matrix costs no storage and is omitted from multiplication. The return stores both the group multiplier and which factors actually exist. Initialize one record per physical trainable tensor; frozen weights remain available to the forward pass. Time starts at zero. Require finite initial model parameters and state.

```text
initialize_block(W, path, role, profile, D, k):
    matrix = (rank(W) == 2)
    use_left = false
    use_right = false
    scaled_as_matrix = false
    if matrix:
        m, n = shape(W)
        require m > 0 and n > 0
        use_left = m < D
        use_right = n < D
        if profile == ROLE:
            # Portable cap policy for the paper's backbone-only grouping.
            eligible = role == hidden_dense and use_left and use_right
            use_left = eligible
            use_right = eligible
            scaled_as_matrix = eligible
        elif profile == BENCH:
            scaled_as_matrix = no substring of ["TokenEmbedder", "ClassifierOutput",
                                                "TimestepEmbedder"] occurs in path
        elif profile == OPTAX:
            scaled_as_matrix = use_left and use_right and
                               no substring of ["embed", "layernorm"] occurs in lower(path)
        elif profile == TORCH:
            scaled_as_matrix = (m <= D and n <= D)
        else: reject unknown profile
    s = k
    if scaled_as_matrix: s = 2 / (m + n)
    L, QL = (zeros(m,m), identity(m)) if use_left else (absent,absent)
    R, QR = (zeros(n,n), identity(n)) if use_right else (absent,absent)
    return record(W=copy(W), M=zeros_like(W), A=zeros_like(W), L, R, QL, QR,
                  t=0, scale=s)
```

A vector always follows ordinary sign of momentum. A $D\times2$ matrix in the PyTorch release has **only the right basis** and still receives $2/(D+2)$ because its scale test is inclusive. Standalone Optax uses $k$ for this same shape. A small two-dimensional classifier tensor with `ClassifierOutput` in its name gets both historical bases and the fallback *scale* in the benchmark. Section 5.1 describes plain sign for excluded heads. To follow this wording use `ROLE`; reproducing the released experiment requires its actual shape and name tests. The benchmark also masks decay separately when the lowercase path contains `bias`, `embed` or `layernorm`. Optax accepts a caller-supplied decay mask and nonstandard-name list. PyTorch accepts decay per parameter group. A shared weight used both as a head and a lookup needs one declared group. [Paper, §5.1](https://proceedings.neurips.cc/paper_files/paper/2025/file/fe722dac731f46d30b043c6b0db9a3ef-Paper-Conference.pdf#page=9) · [Benchmark grouping](https://github.com/kvfrans/splus/blob/d96bd16bc6c937256e2a28e5bf2cbd8c4984da68/experiments/train.py#L289-L306) · [Standalone Optax grouping](https://github.com/kvfrans/splus/blob/d96bd16bc6c937256e2a28e5bf2cbd8c4984da68/optax/splus.py#L119-L136) · [PyTorch grouping](https://github.com/kvfrans/splus/blob/d96bd16bc6c937256e2a28e5bf2cbd8c4984da68/torch/splus.py#L81-L96)

### One gradient updates one physical tensor

Inputs are a block record from `initialize_block`, dense unscaled gradient $G=\partial\ell/\partial W$ of the live weights, current global rate $a\ge0$, nonnegative group decay $\lambda$ (zero if masked), old-state retention coefficients $0\le b_1,b_2,r<1$ for momentum, factors and weights, positive integer refresh period $N$ and nonnegative finite damping $\epsilon$. All scalars must be finite. `@` is matrix multiplication; `sign` maps positive, zero and negative values to $1,0,-1$ entrywise. `eigh` solves the real symmetric eigenproblem and returns eigenvalues and paired orthonormal columns. Both axes use the same pre-step caches. Candidate records are private until the owner commits a complete successful update. All finite checks, solver checks and atomic rollback in this reconstruction are proposed safeguards. They cover arithmetic and conversion to the chosen storage precision. Accumulate Gram products in sufficient precision and form symmetric matrices for the solver.

```text
candidate(B, G, a, lambda, b1, b2, r, N, eps, profile):
    require G has shape B.W and all stored values, inputs and G are finite
    t = B.t + 1
    M = b1 * B.M + (1-b1) * G
    Z = M
    if B.QL exists: Z = B.QL.T @ Z
    if B.QR exists: Z = Z @ B.QR
    if profile == BENCH: Z = Z / (1 - b1**t)
    require M and Z finite before taking signs
    U = sign(Z)
    if B.QL exists: U = B.QL @ U
    if B.QR exists: U = U @ B.QR.T

    L, R, QL, QR = B.L, B.R, B.QL, B.QR
    if L exists: L = b2 * L + (1-b2) * (G @ G.T)
    if R exists: R = b2 * R + (1-b2) * (G.T @ G)
    require every present candidate factor L and R finite, even between refreshes
    if t == 1 or t modulo N == 0:
        for (F,Q) in [(L,QL),(R,QR)] with F present:
            E = (F + F.T) / 2 + eps * identity(rows(F))
            require E finite
            d, V = eigh(E)
            require solver success, d and V finite, V.T @ V close to identity
            replace the corresponding candidate Q with V
    h = a * B.scale
    if profile == TORCH:
        P = B.W - h * U
        A = r * B.A + (1-r) * P
        W = (1 - h * lambda) * P
    else:
        A = r * B.A + (1-r) * B.W
        W = B.W - h * (U + lambda * B.W)
    require U and every proposed stored array finite in its destination precision
    return record(W, M, A, L, R, QL, QR, t, scale=B.scale)
```

Each raw minibatch gradient goes into $L,R$ even when the eigensolve waits. A cache refresh changes the next step. The stored $M$ always retains model coordinates, so a new basis needs no transport of cached projected momentum or elementwise variance. Eigenvector sign flips and column permutations cancel between rotation, sign and inverse rotation in exact arithmetic. A rotation inside a repeated-eigenvalue subspace can change the sign pattern. Save actual bases on resume. Damping shifts the eigenvalues by a constant in exact arithmetic, preserves the eigenspaces and does not resolve degeneracy. The benchmark's positive first-moment bias correction cannot change the sign in exact arithmetic. A zero projected entry stays zero and a very small nonzero entry can take a full signed step. [Experiment state and refresh](https://github.com/kvfrans/splus/blob/d96bd16bc6c937256e2a28e5bf2cbd8c4984da68/experiments/optimizers/splus.py#L60-L106) · [PyTorch weight order](https://github.com/kvfrans/splus/blob/d96bd16bc6c937256e2a28e5bf2cbd8c4984da68/torch/splus.py#L96-L122)

**Check the first two steps by hand.** Use a $2\times1$ hidden matrix, $W_0=(3,3)^T$, $G_1=G_2=(1,2)^T$, $b_1=b_2=0$, $r=1/2$, $a=0.3$, $\lambda=0$ and $N=100$. Then $h=0.2$. The initial bases are identities, so the first update subtracts $(0.2,0.2)^T$ and $W_1=(2.8,2.8)^T$. The left factor is $\left(\begin{smallmatrix}1&2\\2&4\end{smallmatrix}\right)$. Choose columns $(-2,1)^T/\sqrt5$ and $(1,2)^T/\sqrt5$. The next projection is $(0,\sqrt5)^T$. Its sign rotates back to $(1,2)^T/\sqrt5$, so $W_2=W_1-0.2(1,2)^T/\sqrt5$. Using the fresh axes on step one or signing values after rotation back gives a different trajectory. This is an exact-arithmetic example. A numerical projection can leave a tiny residual where the first coordinate is mathematically zero.

**Check decay and averaging on a fallback vector.** Choose $W=(2,3)$, $G=(4,0)$ and $b_1=0$, $h=0.1$, $\lambda=0.5$, $r=0.5$. The benchmark gives $W_1=(1.8,2.85)$ and corrected evaluation weights $(2,3)$. PyTorch first obtains $P=(1.9,3)$, averages $P$, then decays to $(1.805,2.85)$. Its corrected evaluation weights are $(1.9,3)$. A zero gradient on the second coordinate did not prevent weight decay. An absent gradient in a frozen PyTorch group does prevent both updates.

### Connecting training, evaluation and resume

Inputs are a live model, its unique block records, the fixed profile and hyperparameters, loss and data. Immutable model buffers (non-parameter tensors such as fixed masks) accompany either parameter view. The benchmark uses LayerNorm without running mean/variance. For a proposed transfer with batch normalization, the caller must supply representative **training** inputs for recalibration and isolate its buffers from live training. `forward` denotes the existing model, including its usual loss head, with tied parameters rebound to the same physical value. `detach` stops gradients into optimizer state. A checkpoint contains all live values and the next update position. The two loops below use the same block identifiers and state. The atomic failure policy, frozen-block behavior and zero-step evaluation guard are portable additions for a general caller.

```text
training_update(run):
    boundary = snapshot of live model, buffers, optimizer, schedule, data cursor,
               sampler, and random states before drawing the next batch
    batch = draw next training batch using the run sampler
    in training mode, compute the task loss at {id: B.W}, with live buffers
    differentiate the loss once; aggregate tied uses and reduce the minibatch
    if loss scaling is used, unscale before checking or accumulating Gram products
    if loss or reduced gradients nonfinite: restore boundary and return failure
    staged = copy of block map
    for each unique block id with a trainable parameter and a gradient:
        staged[id] = candidate(run.blocks[id], detach(gradient[id]),
                               rate(run.accepted_steps), decay[id], b1,b2,r,N,eps,profile)
    # Missing gradients retain their entire block in this portable caller.
    if a candidate fails or updated live buffers are nonfinite:
        restore boundary and return failure
    commit staged, updated buffers, consumed batch and random states together
    run.accepted_steps += 1
    return run  # its W values feed the next training forward

evaluation_model(run, calibration_inputs):
    for each unique parameter id:
        B = run.blocks.get(id)
        if B is absent or B.t == 0: E[id] = copy(live weight[id])
        else: E[id] = B.A / (1 - r**B.t)  # use this group's r
    require all E finite
    model = separate model view, with tied occurrences bound to the same E[id]
    copy immutable buffers and live non-parameter state into this view
    if model uses running batch-normalization statistics:
        require representative calibration_inputs and valid batch sizes for each normalization
        reset running means to 0, running variances to 1, batch counters to 0
        disable dropout and gradients; enable batch statistics only in normalization modules
        for j, x in equal-sized calibration batches, starting j at 1:
            set running-statistic new-batch weight to 1/j in those modules
            forward(model, x) using the host normalization variance convention
        require all recalibrated statistics finite
    switch the view to evaluation mode
    return model
evaluate_or_export(run, samples):
    model = evaluation_model(run, designated training-only calibration inputs if needed)
    predictions = forward(model, samples.inputs) without gradients or buffer writes
    return predictions and, if labels supplied, the task metric; export this model if needed
resume(checkpoint):
    require same block identities/roles, shapes, tied mapping, profile and arithmetic policy
    restore live weights, buffers, M,A,L,R,QL,QR,t, multipliers and all group settings
    restore accepted_steps, rate schedule and horizon, data/sampler/random states
    restore mixed-precision scaling and pending accumulation if checkpointed mid-update
    rebind shared tensors, enter training mode, and continue with the original next batch
```

For the $2\times1$ example, after step one benchmark validation uses $W_0$. After step two the normalized average is $(rW_0+W_1)/(1+r)=(2.866\ldots,2.866\ldots)^T$, irrespective of the second step's direction. A new training forward still sees $W_2$. Evaluating at $t=0$ must return the live initialization before attempting division. The benchmark has one shared step counter when every gradient is present. Individual block counts extend the procedure to freezing. For a fully frozen interval, choose explicitly whether the host schedule advances. In standalone Optax the optimizer state is a tuple. Pass `train_state.opt_state[0]` to `splus_get_eval_params` after a positive update count, then replace only the parameter field in a separate evaluation state. The next training call receives the original live state. [Benchmark evaluation](https://github.com/kvfrans/splus/blob/d96bd16bc6c937256e2a28e5bf2cbd8c4984da68/experiments/train.py#L319-L354) · [Standalone Optax caller](https://github.com/kvfrans/splus/blob/d96bd16bc6c937256e2a28e5bf2cbd8c4984da68/optax/train.py#L160-L170)

**PyTorch swaps have two different failure points.** After a successful `optimizer.eval()`, the release has stored live backups and marked the groups as swapped. If the validation forward then fails, call `optimizer.train()` in cleanup and restore the model's own mode. If the *swap itself* fails halfway through a group, the flag still says “training.” Calling `train()` then skips that group. For example, a first parameter can change from live value 2 to averaged value 3 before a never-used second parameter raises a missing-state error. Without explicit recovery, the next training forward uses 3. The separate evaluation view above can evaluate such a mixed group while preserving every live parameter. The following optional wrapper gives the in-place reference a recovery boundary when its initialized groups are eligible for swapping. [Release mode methods](https://github.com/kvfrans/splus/blob/d96bd16bc6c937256e2a28e5bf2cbd8c4984da68/torch/splus.py#L40-L66)

Inputs are a model in its ordinary live training state, the PyTorch reference optimizer, validation inputs, and a computation of predictions without gradients. A coherent entry state has no pending `param_buffer` and no group with `train_mode` false. In an all-cold group the release skips the group, which leaves its weights at their initial values. For a mixed group use the earlier pure evaluation view, with a live fallback for an untouched parameter. All backups below are independent copies made before the release can change any tensor. For the pure view, a parameter with no optimizer state maps to an absent block; otherwise map the release's `ema` to the uncorrected `A` and read its per-parameter count. The snapshot covers all groups and preserves absence of a field or state entry.

```text
evaluate_with_reference_swap(run, inputs):
    require coherent live entry state and no concurrent training or evaluation
    use_pure_view = model requires normalization-buffer recalibration
    for each group and each unique parameter in it:
        S = optimizer state lookup without inserting a missing entry
        if S absent or empty or (S has a step and S.step == 0):
            if this group has train_mode present: use_pure_view = true
            continue
        require S has positive integer-valued step, matching finite ema, valid group r
        require train_mode present and S.ema / (1-r**S.step) finite
    if use_pure_view:
        view = evaluation_model(run, designated calibration inputs if needed)
        return forward(view, inputs) without gradients or buffer writes
    snapshot = copies of all live parameter values, model buffers, module mode flags,
               each group train_mode value or absence, and each parameter's
               pre-swap optimizer state or absence
    try:
        optimizer.eval()  # may change only part of a group before raising
        model.eval()
        result = forward(model, inputs) without gradients
        optimizer.train()  # valid after complete swap; also may raise
    finally:
        restore every original parameter by direct copy, preserving tied identities
        restore model buffers and module modes
        restore every optimizer state entry and group flag from snapshot,
                deleting entries and backup fields that did not exist on entry
        # Restoration uses no group flag as a test for whether to restore.
    return result only after successful evaluation and restoration
```

Before a checkpoint, restore the coherent live training state. The wrapper's independent backup costs extra memory; the pure evaluation view needs no in-place transaction and supports recalibrating its own batch-normalization buffers. If validation fails after a partial swap in the example, restoring all three kinds of state (weights, optimizer, model) returns the first weight to 2, drops its transient backup and restores the group's training flag. The next training forward then sees 2.

**Numerical failure.** Between refreshes a finite $G$ can generate an infinite $GG^T$ while the old-basis signed update is finite. The released benchmark can commit that factor and advance the live weights, average and count. Its next eigensolve may then fail or return invalid values. The proposed `candidate` instead checks **both** updated factors before scheduling any eigensolve on the block, including when the block has no solve due. The proposed training owner rejects the entire update on any failure and restores the pre-batch state. Retry with wider factor accumulation if the unscaled Gram overflowed. Lower the loss scale if overflow occurred earlier in scaled backpropagation. Persistent overflow of an already unscaled gradient calls for inspection of the loss, model activations and rate. A failed in-place PyTorch training step may already have changed earlier tensors; full training rollback needs their state as well. Saving only averaged weights can preserve predictions but cannot recover a training trajectory. [Released factor update](https://github.com/kvfrans/splus/blob/d96bd16bc6c937256e2a28e5bf2cbd8c4984da68/experiments/optimizers/splus.py#L70-L87) · [Released state commit](https://github.com/kvfrans/splus/blob/d96bd16bc6c937256e2a28e5bf2cbd8c4984da68/experiments/train.py#L305-L337)

### Reading the different listings

Algorithm 2 prints an additive update next to a positive loss gradient, uses inconsistent subscripts for the incoming averaging coefficients, and places the refresh before constructing the direction. It also averages the newly updated live weights. The recurrence above defines $b_1,b_2,r$ as **fractions of the old state retained** and subtracts the scaled descent direction. The benchmark uses old axes on every step, updates the average from the old live weights and refreshes after the step. Its warmup schedule begins at zero, so the first update can establish factors without moving weights even though a real signed direction was produced. Neither that zero rate nor a zero gradient implies skipping initialization. The PyTorch standalone uses the same old-axis direction but averages the intermediate weight $P$ as traced above. Appendix A.1 prints `1 / (m+n) / 2`, one quarter of the multiplier in Eq. 15. The benchmark's symmetric branch and both standalone implementations use $2/(m+n)$. [Paper, Algorithm 2 and Appendix A.1](https://proceedings.neurips.cc/paper_files/paper/2025/file/fe722dac731f46d30b043c6b0db9a3ef-Paper-Conference.pdf#page=15) · [Standalone Optax transform chain](https://github.com/kvfrans/splus/blob/d96bd16bc6c937256e2a28e5bf2cbd8c4984da68/optax/splus.py#L102-L136) · [Optax sign convention](https://github.com/google-deepmind/optax/blob/v0.2.4/optax/_src/transform.py#L938-L963)

## What the experiments measured

The main comparison used approximately 160 million parameters, 12 layers, width 768, 12 attention heads and batches of 1,024. The OpenWebText language model predicts the next token over length-256 sequences. The ImageNet vision transformer classifies raw images and minimizes cross-entropy. The diffusion transformer predicts the flow velocity of encoded ImageNet images and minimizes mean squared error. Figure 6 specifies 256 image patches. For classification, the implementation places a learned class token before the patches and feeds its final representation at position zero (`x[:, 0]`) to the classifier. The common backbone uses pre-layer normalization and reduced-precision training. Validation loss means a different quantity for each task. Calculate ratios within a task and a starting checkpoint before averaging ratios. Classification accuracy, sample quality and downstream language performance were not the basis for the time-to-target comparison. [Paper, §5](https://proceedings.neurips.cc/paper_files/paper/2025/file/fe722dac731f46d30b043c6b0db9a3ef-Paper-Conference.pdf#page=7) · [Class-token insertion](https://github.com/kvfrans/splus/blob/d96bd16bc6c937256e2a28e5bf2cbd8c4984da68/experiments/model.py#L229-L232) · [Classifier readout](https://github.com/kvfrans/splus/blob/d96bd16bc6c937256e2a28e5bf2cbd8c4984da68/experiments/model.py#L265-L268) · [Task definitions and losses](https://github.com/kvfrans/splus/blob/d96bd16bc6c937256e2a28e5bf2cbd8c4984da68/experiments/train.py#L220-L270) · [Released trials](https://github.com/kvfrans/splus/blob/d96bd16bc6c937256e2a28e5bf2cbd8c4984da68/experiments/run_trials.py#L5-L35)

Each optimizer started a fresh 10,000-update run from one of three sets of Adam **weights** (initial, after 10,000, after 50,000 steps). Optimizer history and the rate schedule restarted even for the Adam baseline. The experiment used 200 warmup steps and then a constant rate. Each method selected its own rate on a multiplicative grid spaced about $10^{1/3}$. The step denominator is 10,000 additional Adam steps for that same task/start, and the time denominator is the time for that Adam reference window. The numerator measures the steps or time to match its final held-out loss. The implementation repeatedly evaluates one fixed validation batch; for diffusion the evaluation's noise and time sample also use the current random key. A ratio of 0.487 means about 4,870 steps to the target; it is neither a loss ratio nor a 48.7% reduction. [Paper, Tables 3–4](https://proceedings.neurips.cc/paper_files/paper/2025/file/fe722dac731f46d30b043c6b0db9a3ef-Paper-Conference.pdf#page=17) · [Weights-only checkpoint load](https://github.com/kvfrans/splus/blob/d96bd16bc6c937256e2a28e5bf2cbd8c4984da68/experiments/train.py#L190-L213)

| Objective | Steps / Adam at initial, 10k, 50k | Wall time / Adam at initial, 10k, 50k |
| --- | --- | --- |
| Language modeling | 0.487, 0.422, 0.348 | 0.651, 0.547, 0.447 |
| Image classification | 0.586, 0.475, 0.452 | 0.832, 0.674, 0.628 |
| Latent flow matching | 0.459, 0.359, 0.371 | 0.707, 0.523, 0.545 |

Figure 6 reports the cross-setting means 0.439 and 0.617. Its upper headline percentages of approximately 58% and 83% align with the slowest reported setting (initial image classification). They are not confidence limits. The nine tabulated ratios span 0.348–0.586 and 0.447–0.832. Minor differences in recomputing a reported mean from rounded cells should not be overinterpreted. In the same summary, SOAP reaches 0.575 and 0.807, and schedule-free Adam reaches 0.679 and 0.654 under the table's reporting conventions. Some comparator cells never reached Adam's target, so a finite aggregate can conceal failures. Ordinary Shampoo's 0.699/2.426 aggregate is explicitly conditional on successful comparisons. The paper's checklist reports one run per optimizer, objective, checkpoint and rate, with a common seed. There is no between-seed uncertainty estimate. [Paper, Fig. 6, Tables 3–4 and checklist question 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/fe722dac731f46d30b043c6b0db9a3ef-Paper-Conference.pdf#page=8)

The ranking changes with the starting checkpoint. **Schedule-free Adam misses the 10k-step Adam target in all three fresh starts, but reaches it sooner in wall time than SPlus in all six weights-only restarts.** At the 10k and 50k starting checkpoints its time fractions are 0.480/0.440 for language, 0.593/0.441 for classification and 0.475/0.459 for diffusion. The corresponding SPlus fractions are 0.547/0.447, 0.674/0.628 and 0.523/0.545. SPlus still takes fewer gradient steps in each of the six comparisons. If restarting from trained weights and optimizing elapsed time, measure schedule-free Adam alongside SPlus on the intended hardware. The language-model 50k difference is only 0.007 of Adam's reference time. These are single-seed results on the authors' v3-32 setup, with no uncertainty estimate for the ordering. [Paper, Tables 3–4](https://proceedings.neurips.cc/paper_files/paper/2025/file/fe722dac731f46d30b043c6b0db9a3ef-Paper-Conference.pdf#page=17)

| Visual or ablation | Observation and decision it supports |
| --- | --- |
| Fig. 1 | Three paths cross the same tilted contour plot. Elementwise normalization zigzags in model coordinates; the rotated path follows the slanted valley. These are illustrations, without measured neural-network loss or proof of exact whitening. |
| Fig. 2 and Table 1 | For the language model, the plot overlays 1,000-step loss curves for four rates and five cache intervals from 5 to 500. The two panels have different vertical ranges. SPlus curves avoid the severe blowups seen with Shampoo in that sweep. In the separate 1,000-step initial-language table, SPlus's best listed step fraction was 0.71 at period 5, yet its best time fraction was 0.65 at 250; the time fraction at period 1 was 16.21. Shampoo diverged at periods 100, 250 and 500 in Table 1. These Table 1 numbers do not use the main 10,000-step target. |
| Figs. 3 and 7 | Across widths 8 to 512 on log-spaced rate axes, the minima shift in the Adam and unscaled SPlus panels and cluster for symmetric scaling. The panels show different rate ranges. At each of three language checkpoints, the best red symmetric curve lies below the grey $1/m$ curve in Fig. 7. The dotted reference is the best unscaled run. This supports using a proxy width for a **related** model with similar layer aspect ratios. The explanation involving low-rank gradients is a hypothesis. |
| Fig. 4 and Table 2 | The three plots compare loss at averaged and live weights against log learning rate; circled minima move to a higher rate for averaged evaluation. Averaging leaves the live path alone for a fixed rate and data sequence. For the three language starts, SPlus without averaging took 0.729, 0.662, 0.685 of Adam's steps. With averaging it took 0.487, 0.422, 0.348. SOAP plus averaging took 0.513, 0.416, 0.317. This supports testing the readout on **the same** live trajectory and retuning the rate for each readout. |
| Figs. 5–6 | Fig. 5 uses a shared Adam trajectory with three marked branch points and separate enlarged 10k windows below. The dotted target belongs to that start. Other objectives only enter the summary in Fig. 6. A mid-training restart changes optimization stage while reusing a common set of weights, so it cannot demonstrate the outcome of uninterrupted SPlus training over 60k steps. |

[Paper, Figs. 1–6 and Tables 1–2](https://proceedings.neurips.cc/paper_files/paper/2025/file/fe722dac731f46d30b043c6b0db9a3ef-Paper-Conference.pdf#page=3) · [Fig. 7 and full table](https://proceedings.neurips.cc/paper_files/paper/2025/file/fe722dac731f46d30b043c6b0db9a3ef-Paper-Conference.pdf#page=17)

**Which cause survives the controls?** A stale inverse can amplify a rare direction. Taking signs removes that particular amplification by construction. Figure 2 demonstrates a difference between complete recipes, not the proportion of failures attributable to this cause. The released Shampoo comparator also normalizes gradients elementwise, uses inverse square roots and suppresses its first 29 directional updates. The paper describes both a naive fourth-root algorithm and a half-power variant. The repository does not identify a plotted run's revision and settings for every cell. Table 2 changes the comparison once SOAP receives the same readout. A controlled follow-up would hold axes, period, parameter groups, decay, data order and precision fixed, compare cached inverse powers, signs and a rotated second moment, and record update norms **before** divergence. Cross these options with live/averaged evaluation, constant/decayed schedules, and equal rate-search budgets. Report step and time to a fixed target plus failed seeds. [Benchmark Shampoo](https://github.com/kvfrans/splus/blob/d96bd16bc6c937256e2a28e5bf2cbd8c4984da68/experiments/optimizers/shampoo.py#L60-L100) · [Paper, Table 2](https://proceedings.neurips.cc/paper_files/paper/2025/file/fe722dac731f46d30b043c6b0db9a3ef-Paper-Conference.pdf#page=9)

A separate workshop study by the same authors tested a 162-million-parameter OpenWebText model, independently tuned rate, decay and both moment retentions, gave nonstandard parameters a common Adam optimizer, used cosine decay after warmup and omitted iterate averaging. With refresh period 100, SPlus took 0.80–0.83 of Adam's steps and SOAP 0.71–0.74. That study found better per-step performance for variance adaptation in its setting. Changing the schedule, readout and tuning together prevents assigning the gap from the original benchmark to any one choice. This makes **SOAP with matched averaging and a tuned schedule** a consequential alternative when precision near convergence matters. [Frans et al., OPT 2025 workshop, §3 and Table 1](https://www.opt-ml.org/papers/2025/paper20.pdf#page=3)

## Using SPlus on a new training run

**What transfers.** The backbone's forward function, inputs, labels and architecture stay the same. In the published language case a hidden weight $W$ enters a projection such as $H=XW$, contributes to logits and cross-entropy, and receives $G=X^T(\partial\ell/\partial H)$ over the minibatch and positions. Its live update changes the next forward pass. The same interface worked for a patch classifier with class labels and for a diffusion velocity predictor with a known training target. SPlus consumes only the resulting parameter gradients. Its averages and bases receive no loss gradient. For a pretrained classifier, start with the exact pretrained weights and buffers, including any tied tensor identities, attach empty optimizer history, and verify the original predictions before the first update. If introducing a new head for new classes, initialize that head by the host's ordinary scheme and preserve the old backbone. Only the old task with its retained head can preserve the original logits; a new output space changes their meaning. The new head can receive a gradient on step one. A zero-initialized linear head initially sends zero upstream through that path, and a frozen backbone stays fixed. With trainable existing weights and nonzero gradients, a nonzero first rate can move weights immediately. A frozen inference-only system with no differentiable loss supplies neither training gradients nor weight updates to average. A discrete lookup service exposing only prediction results supplies no such interface either.

**Optimizer migration and resume serve different purposes.** Switching Adam to SPlus can preserve the starting function by copying the model and resetting new optimizer state. Adam's diagonal second moment does not determine either matrix Gram factor: gradients $(1,1)^T$ and $(1,-1)^T$ have the same elementwise squares but opposite off-diagonal products. The paper's restart comparison resets momentum as well. When continuing an existing SPlus run, restore its live weights, average numerator and count, factors, actual cached axes and the next scheduled update. A final export of corrected averaged parameters alone cannot recover these. Copying an unrelated model of a new width changes parameter shapes and the represented function; the paper transfers a candidate **rate**, without specifying a function-preserving widening or state mapping. A practical width trial initializes the target architecture normally and rebuilds appropriately shaped state. [Paper, §§4.2, 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/fe722dac731f46d30b043c6b0db9a3ef-Paper-Conference.pdf#page=7)

**Starting settings and adjustment signals.** For a related transformer, the README suggests trying a global peak of 0.2 or about $2d$ times a tuned Adam rate for hidden width $d$. These are sweep centers. The benchmark trial list spans 0.01 through 10 at approximately three rates per decade; its run configuration passes $b_1=0.9$, $b_2=0.95$, $r=0.999$, $N=100$, $k=0.001$ and decay 0.1 with the path mask. In contrast the single-file functions default to $b_2=0.999$ and decay 0.01. For an end-to-end comparison, keep model, batches, budget, initialization and validation target paired. First run the unchanged baseline and include an averaged version of it. For a weights-only restart with time as the constraint, include schedule-free Adam and record its time and steps to the same validation target. Then tune each method's peak and weight decay with the same validation budget. A multiplier $h=a\,s$ changes both the direction and decay in these implementations, so equal numerical global decay or rate need not mean equal shrinkage. [Benchmark settings](https://github.com/kvfrans/splus/blob/d96bd16bc6c937256e2a28e5bf2cbd8c4984da68/experiments/train.py#L61-L82) · [Trial grid](https://github.com/kvfrans/splus/blob/d96bd16bc6c937256e2a28e5bf2cbd8c4984da68/experiments/run_trials.py#L19-L35) · [Authors' rate guidance](https://github.com/kvfrans/splus/blob/d96bd16bc6c937256e2a28e5bf2cbd8c4984da68/README.md#L63-L76)

If live loss moves rapidly but averaged loss lags at the end of a short run, $r=0.999$ remembers roughly 1,000 updates at steady state. Compare a shorter averaging window or decay the rate near the end, scoring the final averaged model as well as the live one. If both losses spike early, lower the peak or extend warmup and check gradient and factor precision. If only the head stalls, inspect its effective $a\,k$, routing and gradient before changing every layer's rate. If frequent decomposition improves steps but worsens time, trial periods 100 and 250 against the same target on the deployment hardware. If stale directions hurt held-out progress, shorten the period or compare SOAP with matched readout and decay. The authors' 200-step warmup is tied to the 10k window; match token budget and update count explicitly when changing batch size. An unsuccessful run cannot distinguish a bad group mapping, unsuitable averaging window and inadequate rate tuning.

### When do the matrix operations pay for themselves?

Two Gram products and rotations into and out of the cached axes cost order $mn(m+n)$ work for a two-sided matrix **every update**. A dense symmetric eigensolve costs order $m^3+n^3$ when scheduled; the amortized contribution divides by $N$, but peak workspace and synchronization still occur on refresh. The benchmark gathers factors, assigns same-shaped matrices round-robin to local devices, and distributes eigenvectors back. Collector memory, data movement and load imbalance can dominate a single largest matrix. The published time ratios are specific to the authors' v3-32 Tensor Processing Unit setup. Their training loop even calls `next(dataset)` to supply a slow-update argument that SPlus ignores; algorithms without a slow routine, or with another period, need not see identical sequences despite the common seed. A replication should preselect identical training batches and avoid consuming an extra training batch for a basis-only refresh. The source provides no evidence that this discrepancy explains the measured gap. [Released refresh and loop](https://github.com/kvfrans/splus/blob/d96bd16bc6c937256e2a28e5bf2cbd8c4984da68/experiments/train.py#L319-L349) · [Distributed factor solve](https://github.com/kvfrans/splus/blob/d96bd16bc6c937256e2a28e5bf2cbd8c4984da68/experiments/optimizers/splus.py#L83-L106)

Counting only persistent scalar entries in a two-sided parameter block gives $3mn+2(m^2+n^2)$ (live weight, momentum, slow numerator, two factors and two bases), versus $3mn$ for ordinary Adam including its live weight. For square blocks this is **seven versus three** entries per parameter, or about **133% extra** at equal precision. Section 6's “60% more” cannot be obtained from those counts; no measured workload-wide peak justifies substituting that figure. A missing side removes two square arrays, and different precisions or temporary storage change bytes. Count activations, gradients, solver scratch space, copies during evaluation, sharding and any host-level additional averages separately. Serving only an exported evaluation model costs an ordinary forward pass and its weights and buffers; keeping a resumable training checkpoint costs the full stored state. Validation needs a forward pass at the averaged weights; the released benchmark happens to call its gradient-producing evaluation helper, an avoidable overhead in a standalone deployment. [Paper, Table 2 and §6](https://proceedings.neurips.cc/paper_files/paper/2025/file/fe722dac731f46d30b043c6b0db9a3ef-Paper-Conference.pdf#page=9)

**A bounded-memory proposal.** If a large hidden matrix makes both-sided factors unaffordable, first compare the released one-sided route with plain sign and with an untiled matrix that fits. A further trial is to tile the gradient and fit separate small bases. This removes cross-tile correlations and increases the number of solves. Retain the **original layer scale** on every tile so that a lower loss cannot simply be credited to a larger step. The algorithm below uses the already defined benchmark-style update and evaluation paths. Ordinary Grams and the relative order of entries inside a tile keep their meanings. The separate histories and reduced cross-tile coupling make this an approximation. This proposal has no reported result here.

Inputs are a single existing hidden weight $W$ of shape $m\times n$, maximum tile edge $b$ with $1\le b<D$, and the same training hyperparameters and model data as above. Ranges use zero-based, half-open indices. Each element belongs to exactly one tile, including shorter final tiles. The host owns one logical matrix used by all tied consumers. For each training minibatch, the gradient of that full matrix comes from its ordinary live forward. `candidate` is the block calculation above with `BENCH` order; the parent's group decay is applied exactly once per entry. Commit only if all tiles succeed. Preserve all tile axes, averages, counters and the index mapping for continuation.

```text
on conversion, for i = 0,b,2b,... < m and j = 0,b,2b,... < n:
    I = [i,min(i+b,m)); J = [j,min(j+b,n))
    T[I,J] = initialize_block(W[I,J], "hidden", hidden_dense, BENCH, D, k)
    T[I,J].scale = 2/(m+n)
on each accepted training opportunity:
    Wlive = assemble T[I,J].W into original rows I and columns J
    G = gradient of ordinary minibatch loss with respect to Wlive, summing tied uses
    for each (I,J): P[I,J] = candidate(T[I,J], G[I,J], a, lambda, b1,b2,r,N,eps,BENCH)
    atomically replace T by P only when all P pass their checks
    use the reassembled live matrix in the next ordinary model forward
on evaluation:
    for each (I,J):
        E[I,J] = T[I,J].W if T[I,J].t == 0 else T[I,J].A / (1-r**T[I,J].t)
    bind the assembled E to every use of W in the evaluation model
    return forward(evaluation model with its evaluation buffers, requested inputs)
```

For $W$ of shape $3\times2$ with $b=2$, the last $1\times2$ tile still receives $2/5$, as does the $2\times2$ tile. An unchanged initial matrix reconstructs exactly and the first identity-basis direction agrees entrywise with the full update when the same conventions and rate apply. Subsequent comparisons are meaningful because the full $GG^T$ can couple row 3 to the earlier rows, while tile factors cannot. At evaluation, joining corrected tile averages preserves their entry positions. With full square $b\times b$ tiles the order of per-step work falls to $O(mnb)$ and refresh work to $O(mnb)$ per refresh; persistent factor-plus-basis storage is $O(mn)$, versus $O(m^2+n^2)$ for an untiled matrix. For a square matrix this changes the cubic work but may not lower the total number of persistent factor entries; the largest single factor shrinks. Many tiny solves may erase any wall-time gain. Reject tiling if the lower peak or shorter refresh leaves time to the target worse, if convergence needs the discarded correlations, or if the simpler one-sided/plain-sign route is as good within variation.

## Scope and review

Hand calculations establish operation order and disprove two numerical implications of the printed formulas. They provide no runtime verification, checkpoint equivalence test, seed variance estimate or new training measurement.
