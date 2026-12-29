# Purifying Shampoo (2025): which parts of a preconditioner can wait?

A training run can reuse Shampoo's coordinate axes for many steps while updating the scale along each coordinate at every step. On two Imagewoof image classifiers, this change matched or improved on borrowing Adam's update length and made Adam's tuned learning rate a useful starting point. Choosing *when to recompute the axes* is a separate decision. A test of each factor's approximation error saved time on one small vision transformer, while the same setting took longer on the larger ImageNet transformer. Use time to a validation target and the fraction of runs that reach it when deciding whether the extra matrix work pays. [Eschenhagen et al., NeurIPS 2025, §§3–4, Tables 1 and 3](https://proceedings.neurips.cc/paper_files/paper/2025/hash/f14f4eda29a74c02c803699a09529bb9-Abstract-Conference.html)

## What changes in the optimizer

A preconditioner transforms a gradient before the optimizer moves the weights. For a weight matrix with $m$ rows and $n$ columns, the covariance-like second moment of its flattened gradient has $(mn)^2$ entries. Shampoo stores two smaller second moments. $L$ measures how gradient rows vary together, summing over columns. $R$ measures how columns vary together, summing over rows. The data are the **minibatch gradients of the training objective**. The optimizer needs neither an additional label nor derivatives of the gradients. The matrices estimate raw second moments. Subtracting a mean, averaging individual examples' outer products, or substituting a Fisher matrix would change what they estimate. Appendix A explains what additional sampling would be needed for the Fisher interpretation. [Paper, §§2–3 and Appendix A](https://proceedings.neurips.cc/paper_files/paper/2025/file/f14f4eda29a74c02c803699a09529bb9-Paper-Conference.pdf#page=3)

Let the columns of $Q_L,Q_R$ be orthonormal eigenvectors of the two factors. $Q_L^T G Q_R$ expresses a gradient in the two new sets of axes. Ordinary Shampoo multiplies it by the inverse fourth roots of the left and right eigenvalues, then transforms it back. **Adam grafting** preserves this direction and chooses its length from Adam's update for the same block. **Eigenvalue-corrected Shampoo (EShampoo)** instead learns one scale for each of the $mn$ pairs of axes. It updates all the scales from the transformed gradient on every step, even when both sets of axes stay fixed. Its first moment (the smoothed gradient) remains in the model's coordinates. A third alternative, **trace-scaled Shampoo squared**, keeps the product form, changes the two exponents, and divides the product preconditioner by a common trace. [Paper, Eqs. 3–7, Table 2](https://proceedings.neurips.cc/paper_files/paper/2025/file/f14f4eda29a74c02c803699a09529bb9-Paper-Conference.pdf#page=4)

Adam (adaptive moment estimation) smooths gradients and their elementwise squares. Shampoo introduced tensor factors and inverse powers for accumulated gradients. Grafting established the direction/magnitude comparison. Eigenvalue-corrected Kronecker-factored natural gradient descent had already fitted a diagonal in a factored basis. SOAP (Shampoo with Adam in the preconditioner's eigenbasis) applied a closely related update to language modeling. Eschenhagen et al. compare these choices against a full-matrix Adam reference, test what grafting compensates for, and use a factor-specific approximation error both to skip decompositions and to terminate an iterative solver. They also test a way to carry old second moments into a changed basis. [Original Shampoo](https://proceedings.mlr.press/v80/gupta18a.html) · [Grafting](https://arxiv.org/abs/2002.11803) · [Eigenvalue correction for a factored Fisher](https://proceedings.neurips.cc/paper/2018/hash/48000647b315f6f00f913caa757a70b3-Abstract.html) · [SOAP](https://proceedings.iclr.cc/paper_files/paper/2025/hash/e988664070e9591f93fdcf605f7dc623-Abstract-Conference.html) · [Shampoo's approximation to full-matrix statistics](https://arxiv.org/abs/2406.17748)

## The reference calculation and its limits

For $g=\operatorname{vec}(G)$ stacked by columns, $Q=Q_R\otimes Q_L$. Full-matrix Adam here means an idealized inverse square root of a second moment $A$, applied to the gradient. With $Q$ fixed, orthogonal invariance makes the closest matrix of the form $Q\operatorname{diag}(d)Q^T$ in Frobenius norm easy to find. Set $d=\operatorname{diag}(Q^TAQ)$ and discard only the off-diagonal entries. The Frobenius norm is the square root of the sum of squared matrix entries. Proposition 2 and its corollary compare the **second-moment matrices** with that norm. Agreement of small eigenvalues after inversion, a smaller training loss, or a tighter regret bound requires separate evidence. [Paper, Appendix D.1, Prop. 2 and Cor. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/f14f4eda29a74c02c803699a09529bb9-Paper-Conference.pdf#page=21)

Inputs to this small reference calculation are the gradients $G_1,\ldots,G_t$ of the same matrix along its actual trajectory, with $t\ge1$, $0\le b<1$, positive damping $e$, current weights $W$ and learning rate $a>0$. Each gradient has shape $m\times n$. `eigh` returns eigenvalues in ascending order and the associated eigenvectors as columns. `square`, square root and division below act entry by entry. $L$ and $R$ start at zero. This reconstructs the exponential-average version of idealized Algorithm 1 without momentum, bias correction or weight decay. To run several steps, pass each returned weight matrix to the next forward pass, compute its gradient, and append that gradient to the history.

```text
exact_step(W, history[1..t], b, a, e):
    L, R = zeros(m,m), zeros(n,n)
    for H in history:
        L = b*L + (1-b)*H@H.T
        R = b*R + (1-b)*H.T@H
    require finite L and R before either eigensolve
    _, QL = eigh(L)
    _, QR = eigh(R)
    require finite orthonormal QL and QR before projecting history
    D = zeros(m,n)
    for H in history:
        D = b*D + (1-b)*square(QL.T@H@QR)
    Z = QL.T@history[t]@QR
    return W - a * QL@(Z / (sqrt(D)+e))@QR.T
```

The second loop uses the same final basis for every historical gradient. A sum-form AdaGrad reference would sum each reprojected square with coefficient one. Equation 23 and the projection and reconstruction in Eq. 18 fix two transpose omissions in printed Algorithm 1, Eq. 14 and line 8. The full covariance or the entire gradient history is usually too large to keep. This reference explains what the online method approximates. [Paper, Algorithms 1–2 and Eqs. 23–25](https://proceedings.neurips.cc/paper_files/paper/2025/file/f14f4eda29a74c02c803699a09529bb9-Paper-Conference.pdf#page=18)

There is also a scale argument. With all coordinate scales positive, for exponent $p>0$ the update norm is between $\|G\|_F/(\max D)^p$ and $\|G\|_F/(\min D)^p$. For full-matrix Adam, diagonal Adam and the ideal correction, the extreme eigenvalues of positive-definite $A=\mathbb E[gg^T]$ give common bounds. With independent, zero-mean gradient entries of bounded second moment, vanilla Shampoo's bounds acquire an extra $(mn)^{-p/2}$ factor when its preconditioner is $(R\otimes L)^{1/2}$. At $p=1/2$, that factor is $(mn)^{-1/4}$. One learning rate cannot generally absorb a different multiplier for every layer shape. The **bounds** are independent of the choice of orthogonal basis for given extreme scales. The actual update length of a particular anisotropically scaled gradient can change when its direction moves between axes. Stale online scales, damping, gradient smoothing and dependent entries fall outside this idealized comparison. [Paper, Lemma 1, Prop. 1, Appendix C](https://proceedings.neurips.cc/paper_files/paper/2025/file/f14f4eda29a74c02c803699a09529bb9-Paper-Conference.pdf#page=20)

## Refresh one factor independently

The test asks how much of the current factor is off-diagonal in the old coordinates. If $B=Q^TAQ$, dropping its off-diagonal terms approximates $A$ with relative error $\|B-\operatorname{diag}(\operatorname{diag}B)\|_F/\|B\|_F$. For a nonzero factor, a positive rescaling of $A$ cancels. QR denotes orthogonal–triangular factorization. The error concerns a **factor matrix**. In a repeated eigenspace it can be zero even for very different eigenvectors. It measures neither the angle between individual vectors nor the change in validation loss. [Paper, §4.1, Eq. 11](https://proceedings.neurips.cc/paper_files/paper/2025/file/f14f4eda29a74c02c803699a09529bb9-Paper-Conference.pdf#page=7)

Inputs to `basis` are a finite, symmetric positive-semidefinite factor $A$ of size $k\times k$, the previous orthogonal $k\times k$ matrix $Q$, a Boolean `due`, and one of the three named solvers. Failed requirements abort the tentative update. `fixed_eigh` recomputes on schedule. `adaptive_eigh` and `adaptive_qr` test only on scheduled steps with tolerance $0\le\tau\le1$. The integer $I\ge1$ caps iterations for QR, a factorization into an orthogonal matrix and an upper triangular matrix. `off(B)` copies $B$ with its diagonal set to zero. `eigh` returns an orthonormal basis, ordered by ascending eigenvalue, with any fixed solver convention for ties. Use one convention throughout a run and checkpoint the actual basis. This block follows Eq. 11 and the paper's unsorted QR recurrence. A check skipped by the schedule provides no certificate. A basis is orthonormal to the accuracy of the chosen solver.

```text
close_enough(B, tau):
    require finite B
    scale = max(abs(B))
    if scale == 0: return true
    Z = B/scale
    total = sqrt(sum of square(Z) in wide precision)
    residual = sqrt(sum of square(off(Z)) in wide precision)
    require finite total and residual before comparing
    return residual <= tau*total

basis(A, Q, due, solver, tau, I):
    require finite A and finite orthonormal Q before solving
    if not due: return Q, "unchecked"
    if solver == fixed_eigh:
        _, Q = eigh(A)
        require finite orthonormal Q
        return Q, "decomposed"
    B = Q.T@A@Q
    if close_enough(B, tau): return Q, "satisfied"
    if solver == adaptive_eigh:
        _, Q = eigh(A)
        require finite orthonormal Q
        return Q, "decomposed"
    for i = 1..I:
        U, T = qr(B)                # B = U@T
        require finite orthonormal U and finite T
        B = T@U                    # U.T@B@U in the new coordinates
        Q = Q@U
        require finite orthonormal Q
        if close_enough(B, tau): return Q, "satisfied"
    return Q, "iteration limit"
```

**Why the inequality matters.** An exactly diagonal factor passes the test before any QR iteration, including the all-zero factor where multiplying by the norm avoids $0/0$. With $Q=I$ and $A=\left[\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right]$, the relative error is $1/\sqrt5\approx0.447$. At $\tau=0.4$ the algorithm must refine. Choosing the first QR column proportional to $(2,1)$ gives the next diagonal entries $2.8,1.2$ and off-diagonal magnitude $0.6$. The ratio becomes about $0.268$, so the new axes can be used immediately. At $\tau=0.2$ and $I=1$ the same new axes are usable, but the requested tolerance has not been met. Algorithm 4 line 3 in the supplied PDF prints the opposite loop condition. Equation 11, the surrounding text and the authors' code agree on continuing **while the error exceeds** the threshold. The release sorts QR's final estimated diagonal stably in ascending order and applies the same permutation to the columns, even after zero iterations. Its adaptive `eigh` leaves the columns untouched on a successful check, and a zero tolerance selects unconditional `eigh` on due steps in that release. [Paper, p. 19](https://proceedings.neurips.cc/paper_files/paper/2025/file/f14f4eda29a74c02c803699a09529bb9-Paper-Conference.pdf#page=19) · [Author implementation, criterion, QR and eigendecomposition branches](https://github.com/facebookresearch/optimizers/blob/655f640d49c8ca60e524916e266155b5d5498dce/distributed_shampoo/preconditioner/matrix_functions.py#L749-L882)

## Update weights in the practical method

Inputs to `corrected_step` are finite, current $m\times n$ weights $W$, their minibatch gradient $G$ after any unscaling and clipping, and a private copy of block state. At initialization $M,D,L,R$ are zero matrices of sizes $m\times n,m\times n,m\times m,n\times n$, with $Q_L=I_m,Q_R=I_n$ and both counters at zero. $t$ counts updates to $M,D$ and $k$ counts gradient observations since initializing the active factors. For the paper runs, $t=k$ on every active-factor step. To transfer compatible AdamW state, instead initialize $t$ from the Adam update count, copy its uncorrected $M,D$ by original parameter slice, and leave $k=0$, $L=R=0$ and both bases identity. The active-axis set stays fixed for this transfer. Learning rate $a$ comes from the training schedule, $w\ge0$ is decoupled weight decay, $e>0$ is added **after** the square root, $F\ge1$ is the check interval, and $b_1,b_2,b_D\in[0,1)$ are smoothing coefficients. Set $b_D=b_2$ and `transport=false` for Algorithm 2. Only Figure 6 varies $b_D$ (called $\beta_3$ there) or enables transport. Independent axis flags select which bases can change. A vector of length $m$ is an $m\times1$ column with only its left axis active. Disable both flags for Adam with decoupled weight decay (AdamW). Disabled factors need no stored statistics and retain identity. The `basis` routine above handles both factors separately. The most recent check status for each axis is diagnostic state, initially “disabled” or “unchecked” according to the axis flag. Failed requirements discard the tentative state through the caller.

```text
corrected_step(W, G, state, a, w, e, b1, b2, bD, F, solver, tau, I,
               left_active, right_active, transport):
    t = state.t + 1
    k = state.k + 1 if (left_active or right_active) else state.k
    M = b1*state.M + (1-b1)*G
    L, R, QL, QR = state.L, state.R, state.QL, state.QR
    left_status, right_status = "disabled", "disabled"
    due = (k > 0 and k mod F == 0)
    if left_active:
        gram = G@G.T
        require finite gram
        L = b2*L + (1-b2)*gram
        QL, left_status = basis(L/(1-b2^k), QL, due, solver, tau, I)
    if right_active:
        gram = G.T@G
        require finite gram
        R = b2*R + (1-b2)*gram
        QR, right_status = basis(R/(1-b2^k), QR, due, solver, tau, I)
    require finite orthonormal QL and QR before transporting state
    oldD = state.D
    if transport and (QL differs from state.QL or QR differs from state.QR):
        TL = QL.T@state.QL
        TR = QR.T@state.QR
        oldD = square(TL)@oldD@square(TR).T
    require finite nonnegative oldD
    Z = QL.T@G@QR
    require finite Z before squaring
    D = bD*oldD + (1-bD)*square(Z)
    require finite M and finite nonnegative D
    numerator = QL.T@(M/(1-b1^t))@QR
    denominator = sqrt(D/(1-bD^t))+e
    require finite numerator and finite positive denominator
    S = numerator / denominator
    direction = QL@S@QR.T
    Wnext = (1-a*w)*W - a*direction
    return Wnext, (t, k, M, D, L, R, QL, QR, (left_status, right_status))
```

**Which state changes coordinates?** The default accumulates squared entries using the basis available at each past step. When either basis changes, its old $D$ stays at the same array indices. The filtered gradient $M$ stays in physical weight coordinates and is projected anew for each update. The optional transport instead treats the past covariance as diagonal in the old basis. It multiplies its diagonal by the **squared entries** of the transition matrices, carrying rows on the left and columns on the right. This preserves a pure axis permutation when applied consistently. If the basis actually rotates, unknown past off-diagonal covariance can contribute to the correct new diagonal. The transport only approximates the reference calculation above. Changing an eigenvector's sign alone leaves the squared scales and the reconstructed step invariant. Tied eigenvalues do not select unique axes, and general rotations or permutations can matter for a diagonal history. [Paper, Eqs. 18, 24–27](https://proceedings.neurips.cc/paper_files/paper/2025/file/f14f4eda29a74c02c803699a09529bb9-Paper-Conference.pdf#page=22) · [Author implementation, state and online correction](https://github.com/facebookresearch/optimizers/blob/655f640d49c8ca60e524916e266155b5d5498dce/distributed_shampoo/preconditioner/shampoo_preconditioner_list.py#L1601-L1712)

For example, with a two-entry column, an old diagonal $(9,1)$ and a pure swap of the left axes, transport supplies $(1,9)$ before the new square is added. The practical default supplies $(9,1)$. With a new projected gradient $(2,0)$ and $b_D=1/2$, the resulting uncorrected $D$ values are $(2.5,4.5)$ and $(6.5,0.5)$ respectively. The different first denominators change the physical update for a nonzero numerator along that axis. In the exact history calculation, every prior gradient is seen in the final coordinates.

The first update can move weights. With $F=2$, $W=(2,-1)^T$, $G=(3,0)^T$, $a=0.1$, $e=1$, $w=0$, identity bases and zero moments, the bias-corrected first direction is $(3/4,0)^T$ for any admissible smoothing constants with $b_D=b_2$. The output is $(1.925,-1)^T$. An input $(1,0)$ to the linear predictor $x^TW$ now returns $1.925$. Until $t=F$ the bases remain identity. At $t=F$ the left factor can change while the right factor passes the test. With $F=1$ a scheduled solve can already influence the first gradient's projection. At $\tau=1$ the error test always passes in exact arithmetic. Using identity throughout recovers the operation of AdamW with matching settings. Retaining a *nonidentity* first-step basis instead yields Adam-like updates in those fixed coordinates. [Paper, Algorithms 2 and 4, Fig. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/f14f4eda29a74c02c803699a09529bb9-Paper-Conference.pdf#page=18)

## Reconstruct the grafting and trace-scaled comparisons

Inputs to `factor_step` are one trainable matrix or fixed block, its gradient, and a private state copy. $L,R,M,V$ start at zero in the shapes used above ($V$ matches $G$), cached inverse factors $P_L,P_R$ start at identity, the scale $s=1$ and $t=0$. A step with no damping can be singular, so this practical illustration takes a positive factor ridge $h$ and a separate $e>0$ for Adam. `power(A,r)` uses $A=Q\operatorname{diag}(v)Q^T$ and returns $Q\operatorname{diag}((\max(v,0)+h)^{-r})Q^T$, with the maximum and power applied elementwise to account for roundoff in positive-semidefinite factors. The three modes are plain Shampoo, graft, and trace_squared. The trace-scaled arm below requires $F=1$, as in Fig. 2. The other arms can cache roots for $F$ steps. The example uses Algorithm 2's first-moment filter and bias correction for a matched practical comparison. For a *damped illustration* of Algorithm 3 use $F=1$, raw $G$ as numerator, uncorrected $L,R,V$, and $w=0$. For its literal undamped inverse-root formula on positive-definite factors set $h=0$ in that illustration and keep $e>0$ in the donor. The appendix leaves the singular root solver unspecified and §2.1 permits a ridge or pseudoinverse. `a,w,b1,b2` have the meanings above.

```text
factor_step(W, G, state, mode, F, a, w, h, e, b1, b2):
    t = state.t + 1
    GL, GR = G@G.T, G.T@G
    require finite GL and GR
    L = b2*state.L + (1-b2)*GL
    R = b2*state.R + (1-b2)*GR
    require finite L and R
    M = b1*state.M + (1-b1)*G
    H = M/(1-b1^t)
    V = state.V
    if mode == graft:
        V = b2*V + (1-b2)*square(G)
        donor = H/(sqrt(V/(1-b2^t)) + e)
    PL, PR, s = state.PL, state.PR, state.s
    if t mod F == 0:
        A, B = L/(1-b2^t), R/(1-b2^t)
        require finite A and B before either root computation
        if mode == trace_squared:
            PL, PR, s = power(A,1/2), power(B,1/2), sqrt(trace(A))
        else:
            PL, PR, s = power(A,1/4), power(B,1/4), 1
    require finite PL, PR, s and H before applying the cached roots
    Hsh = s*(PL@H@PR)
    require finite Hsh
    if mode == graft and t < F:
        U = donor
    else if mode == graft:
        n_sh, n_ref = normF(Hsh), normF(donor)
        require finite n_sh and n_ref before using them
        U = zeros_like(Hsh) if n_sh==0 else (Hsh/n_sh)*n_ref
    else:
        U = Hsh
    return (1-a*w)*W - a*U, (t, L, R, M, V, PL, PR, s)
```

The trace is $S=\operatorname{tr}L=\operatorname{tr}R$ at matched bias correction. Dividing the product preconditioner by $S$ multiplies its inverse-square-root update by $\sqrt S$. When the population second moment is itself a single Kronecker product, trace normalization reconstructs it exactly before damping. If the trace and gradient history are zero, set the trace-scaled direction to zero. The published experiment does not specify every detail of damping the trace-scaled arm. The factorwise ridge above is a portable choice. Adam's $e$ and a ridge inside a matrix inverse root have different effects on small directions. The release protects the graft ratio by adding $10^{-16}$ to its denominator. Its norm is per actual block when blocking is enabled. [Paper, §3 and Algorithm 3](https://proceedings.neurips.cc/paper_files/paper/2025/file/f14f4eda29a74c02c803699a09529bb9-Paper-Conference.pdf#page=5) · [Distributed Shampoo, grafting and the preconditioning start](https://github.com/facebookresearch/optimizers/blob/655f640d49c8ca60e524916e266155b5d5498dce/distributed_shampoo/distributed_shampoo.py#L877-L922)

A scale check uses a one-entry matrix $G=2$, zero moments, one step, no decay, and negligible ridges. The bias-corrected factors both equal $4$. Ordinary Shampoo gives $2\cdot4^{-1/4}\cdot4^{-1/4}=1$, trace-scaled Shampoo squared gives $\sqrt4\cdot2\cdot4^{-1/2}\cdot4^{-1/2}=1$, and the Adam donor has magnitude $1$. For a less symmetric graft, suppose the two already-computed directions are $H_{sh}=(3,4)$ and donor $(0,2)$. Starting from zero, the new weights are $-a(1.2,1.6)$, with Adam's length and Shampoo's direction. Grafting the elementwise donor directly would change the direction.

Appendix B also sketches using the residual test in ordinary Shampoo without fitting $D$. When a scheduled check passes, retain the basis and use the diagonal entries of $Q^TAQ$ as the current factor eigenvalues. With left/right values $l_i,r_j$, use the Shampoo multiplier $(l_i+h)^{-1/4}(r_j+h)^{-1/4}$ in the rotated coordinates. This differs from reusing two fully stale inverse roots and preserves the separable scale restriction. The paper gives no experimental results for this combination. [Paper, Appendix B, p. 19](https://proceedings.neurips.cc/paper_files/paper/2025/file/f14f4eda29a74c02c803699a09529bb9-Paper-Conference.pdf#page=19)

## How the closest predecessor orders a step

The authors describe the low-cost comparison in Fig. 3 as SOAP's default basis schedule, one warm-started QR iteration every ten steps. That figure labels all configurations EShampoo. The historical SOAP release has additional differences. Its first gradient initializes the factors and basis, then returns without changing weights or Adam moments. Later gradients are projected with the basis from the preceding call. The release stores its first moment in that basis and transports it after changing axes. It permutes its second moment with an estimated eigenvalue ordering before rotating the axes. This is different from the transport experiment in Appendix D. [Paper, §4.1, Fig. 3, Appendix B](https://proceedings.neurips.cc/paper_files/paper/2025/file/f14f4eda29a74c02c803699a09529bb9-Paper-Conference.pdf#page=17) · [SOAP release cited in the supplied paper](https://github.com/nikhilvyas/SOAP/blob/f42d296cb4146a67fbe811371e6badb9a39cc54d/soap.py#L119-L218)

Inputs to `soap_step` are one eligible dense matrix $W$, its gradient $G$, step size $a$, decay $w$, Adam coefficients $b_1,b_2$, factor coefficient $c$, interval $F\ge1$, and $e>0$. Restrict this predecessor example to its defaults of bias correction on, gradient normalization off and dimension merging off. Both axes are eligible. $L,R$ start at zero, projected first and second moments $P,V$ at zero and update count $j=0$. `initialized=false` marks a new block. `desc_eigh` reverses the ascending columns of the symmetric eigensolver (the release adds a $10^{-30}$ ridge). `argsort_desc` orders estimated eigenvalues from largest to smallest, and the same indices must be used on the corresponding basis and state axis. The historical release does not require stable ties in this sort. To reproduce a tie, retain its library ordering. In a portable implementation, choose the earlier column on ties. The arrays below are private state copies. Each matrix operation requires finite operands and results. Failed numerical checks return control to the training caller before any state is committed.

```text
soap_step(W, G, state, a, w, b1, b2, c, e, F):
    unpack state as (initialized, j, L, R, QL, QR, P, V)
    if not initialized:
        L, R = (1-c)*G@G.T, (1-c)*G.T@G
        QL, QR = desc_eigh(L), desc_eigh(R)
        return W, (true, 0, L, R, QL, QR, P, V)
    j = j+1
    Z = QL.T@G@QR
    P, V = b1*P+(1-b1)*Z, b2*V+(1-b2)*square(Z)
    U = QL@(P/(sqrt(V)+e))@QR.T
    Wnext = (1-a*w)*(W - a*sqrt(1-b2^j)/(1-b1^j)*U)
    Mmodel = QL@P@QR.T
    L, R = c*L+(1-c)*G@G.T, c*R+(1-c)*G.T@G
    if j mod F == 0:
        i = argsort_desc(diagonal(QL.T@L@QL))
        k = argsort_desc(diagonal(QR.T@R@QR))
        V = V[i,:][:,k]
        QL, _ = qr(L@QL[:,i])
        QR, _ = qr(R@QR[:,k])
    P = QL.T@Mmodel@QR
    return Wnext, (true, j, L, R, QL, QR, P, V)
```

The release's bias correction multiplies the step size while leaving $e$ in the uncorrected denominator. It also applies weight decay to the just-updated weights. Those details matter if comparing bitwise with Eq. 18. In the preceding one-column example, the first SOAP call returns the original $W$; the first EShampoo call returned $(1.925,-1)^T$. On later SOAP calls, a permutation of the two columns of $Q_R$ also permutes the two **columns** of $V$. Swapping its rows would attach the old denominator to the wrong gradient. [SOAP, projection, state update and QR](https://github.com/nikhilvyas/SOAP/blob/f42d296cb4146a67fbe811371e6badb9a39cc54d/soap.py#L255-L315) · [SOAP, sorting and reindexing](https://github.com/nikhilvyas/SOAP/blob/f42d296cb4146a67fbe811371e6badb9a39cc54d/soap.py#L375-L431)

## From returned blocks to a trained predictor

Inputs are a model with an existing loss, a sequence of training batches, and an optimizer choice and initial state for every trainable parameter. A fixed list maps each block to one nonoverlapping slice and reshape of its physical parameter, including a vector's column shape. An AdamW-only vector uses `corrected_step` with both axes disabled. A fresh optimizer starts with the states defined above. For the optional compatible AdamW handoff, initialize each corrected block from its mapped moment slices and saved Adam age, set its factor age to zero, and retain the continuation schedule. Resume a saved EShampoo run with both of its saved ages. Each block sees a gradient for the same pre-update model. Tied parameter uses share one physical gradient, state and update. For this example every active block has a gradient each accepted step. Frozen parameters are excluded. $a_t$ denotes a supplied nonnegative schedule, $C>0$ an optional global clipping threshold, and $T$ counts accepted batches. The caller uses ordinary model training and evaluation modes, including model buffers such as normalization statistics. This is a portable caller for the practical algorithms above. Every primitive, including a reduction, eigensolve or state cast, must produce finite results before they feed the next operation. Abort the tentative batch on any failed requirement. Wide norm reductions below can use 64-bit floating point.

```text
for t = 1..T:
    save pre-batch training buffers and compute forward with a private buffer copy
    evaluate the next minibatch loss at current weights in training mode
    obtain all trainable gradients and unscale them if using mixed precision
    if loss, gradients or tentative training buffers are nonfinite: discard and stop
    if clipping is enabled:
        scale = largest absolute entry over all trainable gradients (zero if empty)
        if scale > 0:
            r = sqrt(sum of (entry/scale)^2 over all gradients in wide precision)
            require finite r >= 1 before scaling
            if scale > C/r: replace each entry by (entry/scale)*(C/r)
        require finite clipped gradients before constructing any factors
    for (parameter, slice, matrix_shape, recipe) in the fixed block map:
        W = reshape(parameter[slice], matrix_shape)
        G = reshape(gradient[parameter][slice], matrix_shape)
        Wnew, Snew = selected corrected_step, factor_step or soap_step(
                           W, G, private_state[parameter,slice], recipe using a_t)
        if the step raises or a derived value is nonfinite: discard proposals and stop
        stage reshape(Wnew, original_slice_shape) for parameter[slice]
        stage Snew for the same (parameter,slice)
    if any gradient, staged weight, state or training buffer is nonfinite:
        discard proposals; restore the pre-batch weights, state and training buffers
        stop for numerical diagnosis before using a derived value
    commit all staged slices, states and training buffers together
return trained model weights and buffers; save optimizer states for continuation
predict(x) = forward(x, trained weights, trained buffers, evaluation mode)
```

For a single finite gradient of $10^{30}$ in 32-bit precision and clipping threshold 1, the scale is $10^{30}$ and the normalized norm $r=1$. The resulting gradient is 1. Squaring the raw gradient in that precision could overflow before any factor was formed. An inference call needs no factors, moments, gradients or labels. Exact continuation needs the optimizer state, block map, scheduler step, model buffers, and the normal training checkpoint information (batch order, random state and precision state). Mixed precision is an implementation choice here. The pinned Meta library defaults the factors, basis and corrected scales to 32-bit floating point and can retry a failed symmetric eigensolve in 64-bit precision. An added ridge shifts the spectrum without changing the exact eigenvectors but can change the denominator of the **relative error** test. The paper gives no all-run mixed-precision policy. In a port, check finite raw gradients *before* squares, reject nonfinite tentative factors/bases before decomposing or projecting, and preserve the last valid weights and state on failure. An absent gradient should leave a frozen block and its step counter untouched. A genuine zero gradient on an active step still advances the moments, decay and schedule. [Author implementation, precision settings](https://github.com/facebookresearch/optimizers/blob/655f640d49c8ca60e524916e266155b5d5498dce/distributed_shampoo/shampoo_types.py#L395-L455) · [Decomposition and retry](https://github.com/facebookresearch/optimizers/blob/655f640d49c8ca60e524916e266155b5d5498dce/distributed_shampoo/preconditioner/matrix_functions.py#L702-L748)

## Evidence from the experiments and figures

**Imagewoof.** The two 100-epoch image-classification experiments use cross-entropy, batch size 128, random crops and flips, 353 linear warmup steps, then cosine decay. The simple vision transformer has patch size 16, width 384, 12 layers, six heads, and feed-forward width 1,536. Its clipping threshold is 1 and its weight decay is $10^{-4}$. ConvNeXt V2 uses weight decay 0.05 and drop-path rate 0.1. The stated moving-average coefficients are $(0.9,0.999)$. Figure 2 fixes $e=10^{-10}$ after an AdamW rate/damping sweep. Figures 3–5 give EShampoo a peak rate of $6\times10^{-4}$ and that same $e$. Appendix E.1 lists different rate grids by method and architecture, including a repeated $3\times10^{-3}$ in the printed ungrafted transformer grid. Model weight initialization, the exact end rate and all run scripts are not specified there. [Paper, Appendix E.1](https://proceedings.neurips.cc/paper_files/paper/2025/file/f14f4eda29a74c02c803699a09529bb9-Paper-Conference.pdf#page=24)

| Figures | What was compared | What the panels support |
| --- | --- | --- |
| 1–2 | At fixed $F=100$, ungrafted Shampoo across four rates and three damping values, then AdamW, grafted Shampoo, vanilla Shampoo with fresh roots, trace-scaled Shampoo squared with fresh factors, and EShampoo with stale axes. | Log training loss over epochs in Fig. 1 shows several failed or unstable ungrafted settings. In Fig. 2 both axes are logarithmic, the line styles distinguish refresh intervals and the stars identify selected rate minima. The trace correction or dense online scales match or beat grafting on these two tasks. Fresh ordinary Shampoo closes the gap on the transformer, but struggles on ConvNeXt V2. The same Adam rate was useful for grafting and EShampoo. Transfer to the trace-scaled arm was unresolved. |
| 3 | EShampoo on the small transformer. Left compares bounded QR, adaptive symmetric eigendecomposition and a SOAP-style schedule. Right varies $F$ and $\tau$ for fixed/adaptive eigendecomposition. | With $F=1$, $\tau=0.2$, small QR caps accumulated more work over training. Direct adaptive eigendecomposition was faster here. The annotated fixed $F=100$ endpoint took 23.2 minutes at loss 0.032, versus 19.3 minutes at 0.028 for adaptive $F=50,\tau=0.1$. Fixed took about 20% longer relative to adaptive, or adaptive took about 17% less time relative to fixed. These are two final endpoints. |
| 4, 7, 8 | Cumulative eigendecompositions by parameter type/factor against training step, with error bars across factors. Fig. 7 removes learnable layer-normalization parameters or switches to ConvNeXt V2. Fig. 8 uses a 324-million-parameter Llama 3 trained on 3.2 billion C4 tokens. | Bias and normalization bases in the small transformer changed quickly. Left and right factors kept different rates even when learnable layer normalization was removed. Llama's left linear factors frequently changed faster than its normalization factors. Left/right embedding counts were similar, unlike the final output layer. The Fig. 4 caption gives $\tau=0.01$ and the adjacent §4.3 text gives $0.1$; $F=1$ is consistent. These are counts and variability across matrices, not independent seed-level quality results. |
| 5 | Strict then loose tolerance, the reverse order, nearly fixed first-step bases, and matrix/vector parameter groups with either original or adapted axes. | Strict tolerance for the first 10% followed by loose for 90% ended near loss 0.04. Strict only in the last 10% ended near 0.09–0.10. At $\tau=0.99$, five of 172 factors recomputed once after the first step. Using Adam for vectors and EShampoo for matrices matched the all-EShampoo loss at lower cost. Strict EShampoo on all parameters took 2.9 times as long as the mixed choice on this run. |
| 6 | Six settings each for factor decay $b_2$ (rows) and diagonal decay $b_D$ (columns), $F=100$ or 10, with and without Eq. 27 transport. | At $F=10,b_2=0.5,b_D=0.999$, the cell rises from 0.0278 without transport to 0.1071 with transport. A correction motivated by a closer covariance approximation can worsen training. These losses do not identify the cause. |
| 9–11 | Training/validation curves for FastMRI image reconstruction, ImageNet classification and Open Graph Benchmark graph prediction (OGBG), plotted against both steps and elapsed time. | Dashed target lines use validation structural similarity, accuracy, and mean average precision, respectively. Steeper progress per step can cost more per minute. Fig. 10 reports hours, Figs. 9 and 11 minutes. |

All comparisons above use the supplied figures. The authors do not report variation across independent runs for the Imagewoof sweeps in Figs. 1–3. Their optima are selected on final **training** loss. Layer geometry, unequal rate grids, damping placement and per-step cost also affect the observations. In particular, the sweep supports trying Adam's learning rate under similar conditions, without establishing interchangeability on a new task. [Paper, Figs. 1–6](https://proceedings.neurips.cc/paper_files/paper/2025/file/f14f4eda29a74c02c803699a09529bb9-Paper-Conference.pdf#page=5) · [Appendix E, Figs. 7–11, checklist item 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/f14f4eda29a74c02c803699a09529bb9-Paper-Conference.pdf#page=24)

**AlgoPerf.** The authors took the best grafted Shampoo settings for three workloads that share a configuration and have the fastest factor moving average among the winning submission's settings. They changed the preconditioner, $F$ and $\tau$. The table reports target hits first and mean time in minutes **among runs that hit**. It also gives the reported mean steps in parentheses. An unsuccessful run does not enter those means. [Paper, Tables 1 and 3 and Appendix E.3](https://proceedings.neurips.cc/paper_files/paper/2025/file/f14f4eda29a74c02c803699a09529bb9-Paper-Conference.pdf#page=26)

| Workload | Grafting, fixed 100 | EShampoo, fixed 100 | EShampoo, adaptive 50, tolerance 0.1 |
| --- | --- | --- | --- |
| FastMRI | 4/5, 13.96 ± 0.44 min (4,301) | 5/5, 10.44 ± 0.21 min (2,536) | 5/5, 10.81 ± 0.72 min (2,468) |
| ImageNet vision transformer | 1/1, 894.27 min (79,907) | 1/1, 894.85 min (76,226) | 1/1, 935.89 min (77,459) |
| OGBG | 2/5, 39.20 ± 1.88 min (12,574) | 3/5, 33.02 ± 4.05 min (8,320) | 5/5, 27.55 ± 3.49 min (7,117) |

The uncertainty shown is the standard error among successful runs. At matched $F=100$, adaptive ImageNet with tolerance 0.1 took 852.66 minutes versus 894.85 for fixed, each from one successful run. At adaptive $F=50$, the ordering reversed. On FastMRI, fixed $F=1$ reached the target in 2,101 steps on average but took 35.34 minutes, versus 10.44 at fixed $F=100$. On OGBG the fixed-$50$ setting hit 5/5 in 26.17 minutes, also competitive with adaptive $50$. The $F=1$ OGBG attempt has a reported benchmark implementation failure, and the authors flag a timing anomaly in one FastMRI setting. The reported experiments used one 80 GB NVIDIA A100 per run, except four for ImageNet. The authors estimate about 1,440 GPU-hours for the reported work and mention additional exploratory runs. [Paper, Appendix E and Table 3 footnotes](https://proceedings.neurips.cc/paper_files/paper/2025/file/f14f4eda29a74c02c803699a09529bb9-Paper-Conference.pdf#page=23)

## Use the results in a new training run

**A dense matrix model with a working AdamW recipe.** Preserve the architecture, weight initialization, training objective, batch size, clipping, parameter groups, warmup, duration and decay schedule. Initialize new optimizer statistics. Try the existing peak rate and epsilon together first for EShampoo. A direct paper-backed starting comparison is fixed $F=100$ against adaptive eigendecomposition with $F=50,\tau=0.1$. For an Imagewoof-like transformer the published 100-epoch settings above supply a closer recipe. Measure held-out quality and wall-clock time under the same target and budget. If larger/smaller per-block update norms coincide with stalls or loss spikes, retune rate and damping jointly with the same budget afforded the comparator. If expensive basis solves dominate with no reduction in steps, use the fixed comparison or reduce the set of active axes. The studies used dense gradients from a known training loss. A serving-only predictor with no gradient source cannot make these updates. [Paper, §3, §4.2 and Appendix E](https://proceedings.neurips.cc/paper_files/paper/2025/file/f14f4eda29a74c02c803699a09529bb9-Paper-Conference.pdf#page=8)

**A checkpoint or a new parameter shape.** Loading the same neural-network weights and buffers into this optimizer preserves the first prediction exactly under the same evaluation settings. A fresh optimizer reset discards momentum, covariance and the previous schedule position unless you explicitly retain that position. Choose and record the schedule on restart. Adam's raw first moment and diagonal second moment can initialize identity-coordinate EShampoo when parameter identities, bias-correction counts, coefficients and preprocessing all match. Adam does not store the off-diagonal second moments needed to reconstruct historical $L,R$. The warm-start initialization in `corrected_step` keeps the old age $t$ for $M,D$ and starts $k$ at zero for $L,R$. For example, an AdamW block imported at $t=99$ with $F=2$ uses $t=100,k=1$ on its first new call. Its factor correction divides by $1-b_2$, its axes remain identity, and its moments produce the next ordinary AdamW update if rate, decay and epsilon also match. At $t=101,k=2$ the first scheduled factor check can change axes. Save both counts and carry the new $D$ by index for default EShampoo. The paper did not test this proposed transition. A clean, explicit comparison restarts both optimizers at the imported weights and gives each its declared schedule. Exact EShampoo resume requires every saved factor, column ordering, corrected diagonal, first moment, both counts and the block mapping. Splitting a parameter into blocks removes cross-block correlations, so an old state is generally incompatible. Preserve the trained weights and initialize new per-block state when testing that change.

**Vector and language-model parameters.** On Imagewoof, leaving vectors in their original basis saved substantial computation. An implementation can give all vector blocks identity axes and let both matrix axes use the adaptive rule. For a vector whose basis must change, use $A\leftarrow b_2A+(1-b_2)gg^T$ once, then rotate with that one matrix. A small matrix may instead be flattened into a single vector under the implementation's dimension-merging limit. That choice changes the factors. In the Llama study the vocabulary-related gradient blocks have maximum dimension 8,192, there are no bias parameters, and the measured quantity is how often each factor recomputes. The study provides no evidence that the vision model's speed/quality result transfers to language-model validation loss. A frozen backbone contributes no gradients and needs no state. An adapter-only fine-tune has smaller trainable matrices and different opportunities to amortize matrix work. [Paper, Fig. 5, footnote 8 and Appendix E.2](https://proceedings.neurips.cc/paper_files/paper/2025/file/f14f4eda29a74c02c803699a09529bb9-Paper-Conference.pdf#page=25)

**What to vary if time is limiting.** The trajectories suggest an inexpensive proposal for a long run: use the strict setting on trainable matrix blocks early, then relax it; keep vectors on AdamW. Both operations appear separately in Fig. 5. Their joint use on another model is a proposal. In `corrected_step`, set both flags false for original vector parameters, set $F=1$ for the eligible matrices, and pass $\tau=0.01$ when $t\le\lfloor0.1T\rfloor$, otherwise $0.8$. Keep $M,D,L,R,Q_L,Q_R$ through the switch; relaxing tolerance preserves the axes until a later failed check. Reject this combination if it takes longer to the same held-out target or reduces hit rate against the better fixed or adaptive setting at an equal tuning budget. If $mn$-entry scale storage is the actual bottleneck, per-factor scale correction is a closer alternative than a different QR cap. It retains about $m+n$ correction entries and imposes a separable scale. Lin et al. study that alternative with different factor updates, so its measurements do not isolate the benefit of replacing $D$ here. [Paper, §§3, 4.4 and Appendix B](https://proceedings.neurips.cc/paper_files/paper/2025/file/f14f4eda29a74c02c803699a09529bb9-Paper-Conference.pdf#page=9) · [Lin et al., conference-era preprint](https://arxiv.org/abs/2509.03378v5)

For a dense $m\times n$ matrix the two factors and bases take order $m^2+n^2$ storage, in addition to the weights, first moment and $mn$ corrected scales. The latter buffer costs as much additional storage as an Adam-grafting second moment. Computing the two Gram matrices or rotating a gradient through both axes costs order $m^2n+mn^2$. A dense solve of the two symmetric eigenproblems costs order $m^3+n^3$. Checking a factor can itself require two dense square matrix products, also cubic in its dimension. The check can win through lower constants and skipped solves. It still has to run on every *scheduled* check. Include synchronization, blocking and sharding, validation and training's forward/backward passes in end-to-end timing. Nothing in the optimizer adds inference operations. [Paper, §§3 and 4.2](https://proceedings.neurips.cc/paper_files/paper/2025/file/f14f4eda29a74c02c803699a09529bb9-Paper-Conference.pdf#page=6)

## Source and review boundaries

The paper's authors released optimizer implementations and pointed to the historical AlgoPerf submission. In checklist item 5 they explicitly say that they did not release all code needed to reproduce the experiments. The benchmark's five-entry search file plus the paper's shared, lowest-$\beta_2$ description imply the second entry for the three reported workloads: peak rate approximately 0.001438, $\beta_1\approx0.974662$, $\beta_2\approx0.974920$, damping and grafting epsilon $10^{-8}$, decay approximately 0.0001972, maximum dimension 1,024, and warmup of 5% of a horizon scaled by 0.6 of the workload's step hint. This is an inference from the archived submission, which enables NAdam filtering and bias correction, followed by cosine decay. The paper provides no run manifest certifying this reconstruction or an exact mapping of every experiment to a code revision. Factor residual quality, wall-clock speed in one setting, and reduction in held-out loss answer different questions. No optimizer, model training or benchmark was executed for this report. [Checklist, p. 31](https://proceedings.neurips.cc/paper_files/paper/2025/file/f14f4eda29a74c02c803699a09529bb9-Paper-Conference.pdf#page=31) · [Archived benchmark search space](https://github.com/mlcommons/submissions_algorithms/blob/4e27e014379d779c9f5bd783426df26693f8fdee/previous_leaderboards/algoperf_v05/submissions/external_tuning/shampoo_submission/tuning_search_space.json)
