# OptNet turns a constrained decision into a neural network layer

**Use OptNet when a small continuous decision has interacting constraints and a downstream loss can teach the model how to choose among feasible answers.** The layer predicts the solution of a quadratic program (QP). A parameter can change the preferred decision, the shape of its cost, or the feasible set. During training, one linear solve carries the output error back to all six kinds of problem data. At prediction time the solver still has to find a solution for each input.

The clearest numerical gain in the paper came from starting with a working denoiser. Test mean squared error fell from 16.5 for tuned total variation to 14.4 for its learned refinement. A randomly initialized OptNet reached 53.3. On generated $4\times4$ Sudoku puzzles, the layer generalized better than the reported convolutional network under the authors' scoring procedure. That procedure can accept an invalid board. Neither experiment establishes that arbitrary constraints can be recovered from examples, or that a QP improves an ordinary image classifier. [Paper, §§4.2–4.4](https://proceedings.mlr.press/v70/amos17a/amos17a.pdf) · [Supplement, §§A–B](https://proceedings.mlr.press/v70/amos17a/amos17a-supp.pdf) · [Released Sudoku scoring](https://github.com/locuslab/optnet/blob/5f0ed75de5d96633f87f382a92f42b1ad18329f8/sudoku/train.py#L232-L260)

## What the layer adds

The earlier argmin construction of Gould and colleagues takes a solution $z^\star$ as a function of parameters. For an unconstrained differentiable objective it differentiates the stationarity equation and solves with the Hessian. Exact linear equalities add multipliers. Their treatment of inequalities introduces a logarithmic barrier and differentiates the modified, unconstrained objective at finite barrier strength. OptNet directly differentiates feasibility and complementarity of the target QP. Its numerical solver also takes interior steps, but its derivative is aimed at the converged solution. Unrolling a fixed number of steps would instead differentiate the map produced by those steps, including their initialization and stopping choices. [Gould et al., §§3–4](https://arxiv.org/pdf/1607.05447) · [OptNet, §§2–3.1](https://proceedings.mlr.press/v70/amos17a/amos17a.pdf)

The prediction and derivative share one piece of numerical machinery. A primal-dual interior-point method moves the decision and its constraint multipliers together. The predictor, corrector and backward pass use related linear systems. Mattingley and Boyd had already specialized interior-point solvers for small structured problems. OptNet combined that idea with implicit derivatives of the QP data and batched dense solves across examples. Neither a new optimization algorithm for every input nor a learned sequence of solver steps is required. [Mattingley and Boyd, §§5.2–5.3](https://web.stanford.edu/~boyd/papers/pdf/code_gen_impl.pdf) · [Paper, §§3–3.1.1](https://proceedings.mlr.press/v70/amos17a/amos17a.pdf)

### Problem, signs and conditions

For one example the layer returns $z^\star\in\mathbb R^n$ (or specified coordinates) from

$$
\min_z\ \tfrac12 z^\top Qz+q^\top z
\quad\text{subject to}\quad Az=b,\qquad Gz\le h .
$$

$Q$ is $n\times n$, $q$ has $n$ entries, $A$ has $m$ rows, and $G$ has $p$ rows. The right-hand sides $b$ and $h$ have $m$ and $p$ entries. A batch contains independent QPs with the same sizes. In the pseudocode, $n,m,p$ are inferred from the coefficient shapes for the current example. Arrays can be shared across examples or produced per example. The paper allows positive semidefinite $Q$ in the definition. The solver taught here uses symmetric positive definite $Q$ and full row rank $A$ and requires a feasible problem. Positive curvature gives a unique primal optimum when a feasible point exists. It cannot make inconsistent constraints feasible.

Use $\nu$ for equality multipliers, $\lambda\ge0$ for inequality multipliers and $s=h-Gz\ge0$ for slack. The Lagrangian adds $\nu^\top(Az-b)+\lambda^\top(Gz-h)$. At the solution,

$$
Qz+q+A^\top\nu+G^\top\lambda=0,\quad
Az=b,\quad Gz+s=h,\quad s\odot\lambda=0 .
$$

A row with positive slack exerts no force. A tight row can have a positive multiplier, or it can sit exactly at a change of active set with zero multiplier. For a stable classical derivative, assume the equality and active inequality rows are jointly independent and active multipliers are strictly positive. These are sufficient local conditions. Repeated active normals can give a unique decision but nonunique multipliers. The supplement's proof itself uses independence of the combined rows. Full row rank of $A$ alone does not ensure it. The paper describes generalized derivatives at exceptional points. A single finite interior solve does not identify a unique derivative there. [Paper, Eqs. 2–6 and Theorem 1](https://proceedings.mlr.press/v70/amos17a/amos17a.pdf) · [Supplement, §C.1](https://proceedings.mlr.press/v70/amos17a/amos17a-supp.pdf)

## Build the forward and backward passes

The blocks use column vectors. Products with `*` or `/` on vectors are elementwise, `@` is matrix multiplication, `outer` forms a matrix and `T` transposes. `factor` builds a numerical factor, and `solve(F,r)` applies it to one or several right-hand sides. Inputs are finite, use consistent units, and empty matrix blocks have the shapes given above. A factorization failure, nonfinite result, failed solve-residual check or failed precondition returns `FAIL` to the calling batch before an output or update is accepted. The implementation can vectorize the independent per-example operations. It must preserve their indices, step sizes, residuals and return order. For a checked solve with matrix $M$, computed result $v$ and right-hand side $r$, reject nonfinite values or a scaled residual $\|Mv-r\|_\infty/\max(1,\|M\|_\infty\|v\|_\infty+\|r\|_\infty)$ above the chosen linear-solve tolerance. Choose this tolerance sufficiently below the forward tolerances in the working precision. A small residual can still accompany a large solution error in an ill-conditioned system. Monitor conditioning and check directional derivatives in a stable active set.

### Construct learnable data without losing feasibility

A useful design from the supplement parameterizes the right-hand sides through a witness $w$. It satisfies every equality by construction. A positive margin then puts it strictly inside every inequality. The witness is an available feasible point even when the optimum is tight. The unconstrained slack head in the released image classifier can produce negative margins. The positivity transform below is an engineering choice to enforce the intended property. A fixed full-rank $A$ is sufficient. When learning equality rows from scratch, the optional coordinate form below makes their independence explicit within one choice of pivot columns. It restricts the chart of subspaces the model can represent. [Supplement, §A](https://proceedings.mlr.press/v70/amos17a/amos17a-supp.pdf) · [Released classifier](https://github.com/locuslab/optnet/blob/5f0ed75de5d96633f87f382a92f42b1ad18329f8/cls/models.py#L128-L173)

```text
witness_data(features, theta, positive_floor, curvature_floor):
    # All heads are affine maps with learned weight and bias, or fixed arrays.
    # Lraw[n,n], G[p,n], w[n], v[p], q[n] and H[m,n-m] are in physical coordinate order.
    L = lower_triangle(theta.Lraw)
    Q = L @ L.T + curvature_floor * eye(n)       # curvature_floor > 0
    A = concatenate_columns(eye(m), theta.H)     # 0 <= m <= n, fixed pivot order
    G, w, v, q = theta.G, theta.w(features), theta.v(features), theta.q(features)
    margin = positive_floor + softplus(v)        # positive_floor > 0
    b, h = A @ w, G @ w + margin
    return (Q, q, A, b, G, h)
```

Under an outer gradient, both uses of $G$ receive derivatives, once from the constraint normal and once through $h=Gw+\text{margin}$. The same holds for $A$ and $b$. Fixed bounds from a real task can be passed directly when their feasibility has been established. Tying them to a freely learned witness would change those physical bounds. For a warm start, $L=0$ makes $Q$ depend quadratically on $L$ and the first curvature gradient vanishes. A nonzero diagonal in $L$ avoids this stall. Equal rows or a saturated margin head can still impede learning.

### Factor the part of the Newton system that stays fixed

Scale the complementarity row by $1/s$. The symmetric system then has block rows $(Q,0,G^\top,A^\top)$, $(0,D,I,0)$, $(G,I,0,0)$ and $(A,0,0,0)$, with $D=\operatorname{diag}(\lambda/s)$. Its unknowns are $(\delta z,\delta s,\delta\lambda,\delta\nu)$ in that order. The following elimination is equivalent at positive $s,\lambda$. It exposes which factor changes without forming an inverse or a dense matrix of derivatives.

```text
prepare(Q,A,G):
    Fq = factor(Q)
    Xg = solve(Fq, G.T)
    R = G @ Xg
    if m > 0:
        Xa = solve(Fq, A.T)
        Fe = factor(A @ Xa)
        C = G @ Xa
        R = R - C @ solve(Fe, C.T)
    else:
        Fe, C = empty, empty
    return Fq, Fe, C, R

direction(P, Fd, d, A, G, t1, t2, t3, t4):
    # Four signed right-hand sides of the symmetric system; p > 0.
    Fq, Fe, C, R = P
    v = solve(Fq,t1)
    g = G @ v + t2/d - t3
    if m > 0:
        a = A @ v - t4
        g = g - C @ solve(Fe,a)
    dl = solve(Fd,g)                            # Fd factors R + diag(1/d)
    dn = solve(Fe,a-C.T@dl) if m > 0 else empty
    dz = solve(Fq,t1-G.T@dl-A.T@dn)
    ds = (t2-dl)/d
    return (dz,ds,dl,dn)
```

Each $Q,A,G$ triple defines its own fixed factors. $q,b,h$ can vary without changing them. The changing $p\times p$ factor depends on the current slack and multiplier of this example. Independence of examples permits parallel solves, including when their active sets differ. It does not justify sharing their last factor. [Paper, §3.1, Eqs. 9–11 and footnote 3](https://proceedings.mlr.press/v70/amos17a/amos17a.pdf) · [qpth, pre_factor_kkt, factor_kkt and solve_kkt](https://github.com/locuslab/qpth/blob/528e9f629c7d0cfeef766bbcf4902e2fe264c61c/qpth/solvers/pdipm/batch.py#L345-L485)

### Take an affine step, then correct it before updating

The affine predictor aims to cancel present residuals. Its full boundary step estimates the remaining complementarity. The corrector accounts for that estimate and for the cross term between the affine slack and multiplier changes. The corrected step leaves both positive. Tolerances below are given in scaled units for a problem with equilibrated inputs and are chosen against the task's allowed violations. For a simple implementation use 64-bit arithmetic, check feasibility, stationarity and complementarity separately, and measure how much the output changes when the tolerance tightens. The code supports empty equality or inequality sets. It uses an infeasible starting point with positive slack and multipliers. This initialization and per-example acceptance policy are portable choices.

```text
boundary(v,dv):
    return min({-v[j]/dv[j] for j with dv[j] < 0}, default=infinity)

qp(Q,q,A,b,G,h, tol, max_steps):
    require finite coefficient arrays, Q symmetric positive definite, rank(A)=m
    # Numerical rank: count singular values above max(m,n)*machine_epsilon*largest(A).
    # With no rows rank is zero. The matrices have already been scaled to comparable units.
    require finite positive tolerances, max_steps a nonnegative integer
    P = prepare(Q,A,G)
    Fq, Fe, C, R = P
    if p == 0:
        v = solve(Fq,-q)
        nu = solve(Fe,A@v-b) if m > 0 else empty
        z = solve(Fq,-q-A.T@nu)
        require norm_inf(A@z-b) <= tol.eq and norm_inf(Q@z+q+A.T@nu) <= tol.dual
        return z, tape(Q,A,G,z,empty,empty,nu,P,empty,empty)
    z, s, lam, nu = zeros(n), ones(p), ones(p), zeros(m)
    for k from 0 through max_steps:
        dual = Q@z + q + A.T@nu + G.T@lam
        eq, ineq = A@z-b, G@z+s-h
        mu = dot(s,lam)/p
        require finite residuals, s > 0, lam > 0, mu > 0
        d = lam/s
        require finite d > 0 and finite 1/d > 0
        Fd = factor(R + diag(1/d))
        if norm_inf(dual) <= tol.dual and norm_inf(eq) <= tol.eq and
           norm_inf(ineq) <= tol.ineq and max(s*lam) <= tol.comp:
            return z, tape(Q,A,G,z,s,lam,nu,P,d,Fd)
        if k == max_steps: return FAIL
        az,as_,al,an = direction(P,Fd,d,A,G,-dual,-lam,-ineq,-eq)
        aa = min(1,boundary(s,as_),boundary(lam,al))
        sigma = (dot(s+aa*as_,lam+aa*al)/(p*mu))^3
        cz,cs,cl,cn = direction(P,Fd,d,A,G,zeros(n),
                                  (sigma*mu-as_*al)/s,zeros(p),zeros(m))
        ds, dl = as_+cs, al+cl
        alpha = min(1, 0.999*boundary(s,ds), 0.999*boundary(lam,dl))
        z, s, lam, nu = z+alpha*(az+cz), s+alpha*ds, lam+alpha*dl, nu+alpha*(an+cn)
        require finite updated state
```

The infinity norm of an empty vector is zero. Validation at the current iterate precedes return. The public solver initializes with a linear solve and shifts its slack and multiplier estimates. It keeps the best combined residual per example and can return that iterate upon stagnation or budget exhaustion. The later wrapper has defaults of 20 iterations, three nonimproving batch iterations and a combined residual tolerance of $10^{-12}$. They do not certify task accuracy. Use an explicit failed result when a required tolerance is missed. [2017 batch solver](https://github.com/locuslab/qpth/blob/aa839b61850ae946a8e9ab3c95d11460adf449f6/qpth/solvers/pdipm/batch.py) · [Later batch solver](https://github.com/locuslab/qpth/blob/528e9f629c7d0cfeef766bbcf4902e2fe264c61c/qpth/solvers/pdipm/batch.py#L47-L219)

For $Q=1,q=-2,G=1,h=1$ with no equalities, the unique optimum is $z=1,\lambda=1$. At the block's starting point $(z,s,\lambda)=(0,1,1)$, the stationarity residual is $-1$. The affine direction is $(1,-1,0)$, the boundary fraction is one, $\sigma=0$, and the corrector is zero. The final fraction $0.999$ leaves positive slack for the next division. Returning the full affine step would set the slack to zero. The caller receives a value only after the residual tests pass.

### Send the output derivative back to the data

Let $u=\partial\ell/\partial z$ come from the next layer, including any loss averaging already applied. With a negative upstream right-hand side, the following block returns the derivatives directly. The positive-interior system approaches the solution sensitivity at a regular optimum. A finite returned iterate gives a numerical approximation. The tape belongs to its own forward call and is detached from the solver iteration history. Standard reverse-mode differentiation connects the returned coefficient derivatives to all heads, inputs and shared parameters.

```text
pullback(tape, u):
    Q,A,G,z,s,lam,nu,P,d,Fd = tape
    if p > 0:
        x, _, l, v = direction(P,Fd,d,A,G,-u,zeros(p),zeros(p),zeros(m))
    else:
        Fq, Fe, _, _ = P
        base = solve(Fq,-u)
        v = solve(Fe,A@base) if m > 0 else empty
        x, l = solve(Fq,-u-A.T@v), empty
    dQ = (outer(x,z) + outer(z,x))/2
    dq = x
    dA, db = outer(v,z) + outer(nu,x), -v
    dG, dh = outer(l,z) + outer(lam,x), -l
    require finite derivatives
    return (dQ,dq,dA,db,dG,dh)
```

The signs can be checked without trusting a printed transpose. At the regular active solution $z=1$ in the scalar example above, increasing the bound increases the output by the same amount. With $u=1$, the limiting backward values are $x=0,l=-1$, hence $dq=0,dh=1,dG=-1$. If the upper bound becomes 3 with the other data unchanged, $z=2$, the constraint is inactive and $dq=-1,dh=0$. If there are no inequalities and $A=1,b=4,Q=1,q=0$, $z=4$, $\nu=-4$, and $db=1$. These outcomes follow by differentiating the original problem. The signed convention and two outer products for $G$ agree with both released wrappers. Copying Eq. 7's positive upstream sign directly into these coefficient formulas or multiplying the second outer product by another $\lambda$ fails simple checks. [Paper, Eqs. 5–11](https://proceedings.mlr.press/v70/amos17a/amos17a.pdf) · [Historical backward](https://github.com/locuslab/qpth/blob/aa839b61850ae946a8e9ab3c95d11460adf449f6/qpth/qp.py#L124-L167) · [Later backward](https://github.com/locuslab/qpth/blob/528e9f629c7d0cfeef766bbcf4902e2fe264c61c/qpth/qp.py#L128-L184)

Reusing the exact accepted factor still costs a solve and the outer products. A factor from before an update, from a subsequently rejected iterate or from a different ratio cannot be reused unchanged. Both pinned wrappers refactor the changing block for the returned state's ratio. The later wrapper also floors each numerator and denominator at $10^{-8}$ before division, so its derivative may differ near a boundary. A row with $s=\lambda=0$ at the limiting solution admits no such ratio. For $z=\max(t,0)$ at $t=0$ the two directional slopes differ. Compare gradients on each side, report ambiguity at the switch, and check whether the actual task suffers from switching. An arbitrary floor does not resolve the mathematics.

## Turn a solution into the task output

These three tasks use the same solver and different coefficient maps. An example retains the reverse-mode graph of its coefficient tuple with respect to its input and every trainable head parameter, including the saved affine activations. This graph ends at the six QP inputs and excludes the numerical iterations. The task configuration supplies the positive penalty, auxiliary ridge, margin floor and curvature floor when their branch uses them. All data at inference come from the input and learned parameters. The clean signal, completed puzzle and digit label enter only the training loss or evaluation. A digit axis is always last in the puzzle input and output. `affine` includes a bias. `log_softmax` operates over the ten classes. `argmax_first` picks the lowest index among exact ties. In floating-point work record the margin between the top two scores as well. Identical inequalities or tight near-ties can make predictions sensitive to tolerances.

```text
initialize_tuned_tv(N,rng):
    # Reconstruct the released tvInit branch. Each noise array is a fresh draw.
    k, n = N-1, 2*N-1
    D0 = zeros(k,N)
    for j in range(k): D0[j,j],D0[j,j+1] = 1,-1
    G0 = [[D0,-eye(k)],[-D0,-eye(k)]]
    L0 = block_diagonal(eye(N),1e-4*eye(k))       # L0@L0.T has aux diagonal 1e-8
    offset = ones(2*k) + 1e-6*normal(rng,2*k)
    witness = -solve(factor(G0.T@G0 + 1e-5*eye(n)),G0.T@offset) + 1e-6*normal(rng,n)
    W = 1e-3*normal(rng,n,N)
    W[0:N,:] -= eye(N)
    bias = concat(zeros(N),21.21*ones(k))
    return trainable(Lraw=L0,G=G0,offset=offset,w=witness,W=W,bias=bias)

example(task, input, theta, tol, max_steps):
    if task == "denoise_tuned":
        # Unconstrained learned offset matches the release. Check each solve.
        N = length(input)
        L = lower_triangle(theta.Lraw)
        Q = L@L.T + curvature_floor*eye(2*N-1)
        q = theta.W@input + theta.bias
        A,b,G = empty_rows(2*N-1),empty,theta.G
        h = G@theta.w + theta.offset
        z,t = qp(Q,q,A,b,G,h,tol,max_steps)
        return scores=z[0:N], prediction=z[0:N], tape=t, coefficients=(Q,q,A,b,G,h)
    if task == "denoise":
        # Input y of length N>=2. Variables z=(signal, epigraph), lengths N, N-1.
        y, N = input, length(input)
        D = theta.D                       # (N-1) by N
        G = [[D,-eye(N-1)],[-D,-eye(N-1)]]     # stack two block rows
        q = concat(-y, penalty*ones(N-1))       # penalty > 0
        Q = block_diagonal(eye(N), aux_ridge*eye(N-1))  # aux_ridge > 0
        A,b,h = empty_rows(2*N-1), empty, zeros(2*N-2)
        z,t = qp(Q,q,A,b,G,h,tol,max_steps)
        return scores=z[0:N], prediction=z[0:N], tape=t, coefficients=(Q,q,A,b,G,h)
    if task == "sudoku":
        # Input [4,4,4], one clue digit or all zeros per cell. theta.A has 64 columns.
        q = -flatten(input, order=(row,column,digit))
        Q, A, b = 0.1*eye(64), theta.A, ones(rows(theta.A))
        G,h = -eye(64), zeros(64)
        z,t = qp(Q,q,A,b,G,h,tol,max_steps)
        scores = reshape(z,[4,4,4], order=(row,column,digit))
        board = 1 + argmax_first(scores,axis=digit)
        return scores=scores, prediction=board, tape=t, coefficients=(Q,q,A,b,G,h)
    if task == "digits":
        # Variant of the supplement with positive margins. Input is a 28 by 28 image.
        a = relu(affine(theta.first,flatten(input)))       # 784 -> 600
        f = relu(affine(theta.second,a))                   # 600 -> 10
        Q,q,A,b,G,h = witness_data(f,theta.qp,positive_floor,curvature_floor)
        # Here m=0, theta.qp.q is fixed identity, q=f.
        z,t = qp(Q,q,A,b,G,h,tol,max_steps)
        return scores=log_softmax(z), prediction=argmax_first(z), tape=t,
               coefficients=(Q,q,A,b,G,h)
    fail unsupported task
```

**Denoising.** In the tied-operator branch, the two block rows require $t_i\ge |(Dz_{\rm signal})_i|$, where $z_{\rm signal}$ is the candidate clean signal. With a positive linear cost on $t$, the optimizer chooses its smallest permissible value. Equivalently the unregularized epigraph form minimizes $\tfrac12\|z_{\rm signal}-y_{\rm observed}\|_2^2+\rho\|Dz_{\rm signal}\|_1$. The small auxiliary ridge $\varepsilon_t$ in the block makes the dense factorization possible and adds $\tfrac12\,\varepsilon_t\,\|Dz_{\rm signal}\|_2^2$ to this objective. It is an explicit approximation to pure total variation (TV). A direct convex solver can express the unmodified baseline exactly to numerical tolerance. For $N=2$, $D=[1,-1]$, observations $(0,2)$ and $\rho=2$, the two fitted values coincide at 1, the auxiliary variable is zero and the caller returns only $(1,1)$. A continuous output from the auxiliary coordinates would be meaningless as a denoised prediction. Eq. 12 prints an unsquared fidelity norm. The baseline code uses a squared error and the lifted quadratic construction agrees with it. [Paper, §4.2](https://proceedings.mlr.press/v70/amos17a/amos17a.pdf) · [Baseline objective and sweep](https://github.com/locuslab/optnet/blob/5f0ed75de5d96633f87f382a92f42b1ad18329f8/denoising/main.tv.py#L55-L91)

For fixed TV set $D_{j,j}=1,D_{j,j+1}=-1$ and all other entries to zero. One learning path keeps the signed block structure and learns only $D$. The release initializes it with $0.3$ times standard normal entries and uses a linear penalty of 13 on each auxiliary variable. Its optional entrywise absolute-value penalty on $D$ enters the outer training objective. For the TV-initialized run, a separate class initializes both constraint blocks around the differencing structure, constructs a nearly TV linear term (auxiliary bias 21.21, a perturbed negative identity for the observations) and can update the linear map, curvature, constraint normals, witness and raw offset. The two constraint blocks are independently trainable after initialization. The released default curvature floor is $10^{-4}$, and the tuned branch uses mean squared error without the extra operator penalty. The reported training script sets the Adam learning rate to $10^{-4}$ for this initialization and $10^{-2}$ for the random operator-only branch. The original run command, exact selected hyperparameters and checkpoint have not been verified. This distinction matters when interpreting the tuned score. It does not isolate the benefit of learning $D$ alone. The portable constrained variant above can initialize $D$ at the TV operator, freeze all other coefficients, and test that narrower claim. [Released denoising models](https://github.com/locuslab/optnet/blob/5f0ed75de5d96633f87f382a92f42b1ad18329f8/denoising/models.py#L38-L159) · [Outer loss and optimizer](https://github.com/locuslab/optnet/blob/5f0ed75de5d96633f87f382a92f42b1ad18329f8/denoising/main.py#L129-L178)

**Sudoku.** Section 4.4 calls the linear term the one-hot input. The released head negates it. Its negative sign rewards a high coordinate for the given digit in a minimization problem. A clue contributes a preference in the objective. The constraints do not fix it to its given value. The released dense model initializes $A$ at random with the shape of a linearly independent subset of the known Sudoku equations. Its coefficient values start without those rules, while the number of equations comes from rule knowledge. It keeps $b=\mathbf1$ and $z\ge0$. This setup has no built-in witness for arbitrary updates of $A$. Enforce the residual check on every returned solution. To change the model to guarantee feasibility one can instead learn the right-hand side from a strictly positive witness. That changes the family and no longer reproduces the released parameterization. The released comparator receives a tensor ordered as (batch, row, column, digit) without an axis permutation. Its channels-first convolution therefore treats rows as input channels and slides its filters over columns and digits. Its final channel axis is interpreted as the row axis, and its output normalization is over digits. A board-spatial comparator would transpose input to (batch, digit, row, column) and transpose output logits back before digit normalization. The axes all have width four, which hides this distinction in shape checks. The source archive is not a manifest linking an exact baseline invocation to Figure 5. The training script selects Adam rates of 0.1 for the dense QP and 0.001 for the convolution. The output comprises 16 separate decisions made from continuous scores. A feasible continuous point can yield inconsistent digits after rounding. [Paper, §4.4](https://proceedings.mlr.press/v70/amos17a/amos17a.pdf) · [OptNetEq and the equality-matrix dimension](https://github.com/locuslab/optnet/blob/5f0ed75de5d96633f87f382a92f42b1ad18329f8/sudoku/models.py#L85-L132)

```text
score_boards(predictions, puzzles, solutions_optional):
    require same length and original example order on every supplied collection
    N = length(predictions)
    has_ref = (solutions_optional exists)       # an empty supplied reference list is available
    release_bad = strict_bad = 0
    unequal = 0 if has_ref else unavailable
    for i in range(length(predictions)):
        board, clues = predictions[i], puzzles[i]
        groups = four rows + four columns + four nonoverlapping 2-by-2 boxes of board
        release_ok = all(min(g)==1 and max(g)==4 and sum(g)==10 for g in groups)
        rules_ok = all(sorted(g)==[1,2,3,4] for g in groups)
        clues_ok = all(board[r,c]==1+argmax_first(clues[r,c,:])
                       for cells (r,c) with sum(clues[r,c,:])==1)
        release_bad += int(not release_ok)
        strict_bad += int(not (rules_ok and clues_ok))
        if solutions_optional exists:
            unequal += int(any(board != 1+argmax_first(solutions_optional[i],axis=digit)))
    return counts(n=N, release_bad=release_bad, strict_bad=strict_bad,
                  ref_n=(N if has_ref else 0), ref_bad=unequal, has_ref=has_ref)

board_rates(parts,with_references):
    # Each part comes from a disjoint evaluation batch, including possibly empty batches.
    require all(part.has_ref == with_references for part in parts)
    n = sum(part.n for part in parts)
    ref_n = sum(part.ref_n for part in parts)
    rate(k,n) = k/n if n > 0 else undefined
    return release=rate(sum(part.release_bad for part in parts),n),
           strict=rate(sum(part.strict_bad for part in parts),n),
           reference=(rate(sum(part.ref_bad for part in parts),ref_n)
                      if with_references else unavailable)
```

For instance, alternate rows $(1,4,1,4)$ and $(4,1,4,1)$ twice. Every row, column and box has minimum 1, maximum 4 and sum 10. The released rule accepts the board. The strict check rejects all groups because digits 2 and 3 are absent. Even a valid completion can disagree with clues. The release's `computeErr` accepts only predictions as arguments, so its “error” counts boards rejected by its group test. The prose reverses the direction when calling error the percentage solved correctly. Report the paper's plotted error in its original sense, and use the stricter measures when checking correctness on a new task. Accuracy against one reference has a different meaning if a puzzle has multiple valid completions. [Release, computeErr](https://github.com/locuslab/optnet/blob/5f0ed75de5d96633f87f382a92f42b1ad18329f8/sudoku/train.py#L232-L260)

**Digits.** A QP replaces the last fully connected $10\to10$ transform. Its ten outputs are logits. Log-softmax and the labeled negative log-likelihood give it a gradient even when the predicted class stays unchanged. At inference the class with the highest logit wins and no label is needed. Supplement A says the previous activations enter the linear objective and describes trainable offsets. The pinned class also predicts its witness and raw slacks from the preceding activations and optionally uses batch normalization. The block above deliberately fixes the lack of positivity on the latter path and omits the optional normalization. It gives a reproducible specification of that variant. [Supplement, §A](https://proceedings.mlr.press/v70/amos17a/amos17a-supp.pdf) · [Classifier forward](https://github.com/locuslab/optnet/blob/5f0ed75de5d96633f87f382a92f42b1ad18329f8/cls/models.py#L128-L173) · [Classifier supervision](https://github.com/locuslab/optnet/blob/5f0ed75de5d96633f87f382a92f42b1ad18329f8/cls/train.py#L216-L254)

### Update the model once per logical batch

The following caller uses the portable forms above. The vector–Jacobian product (VJP) of the elementary coefficient construction accumulates every chain-rule path with coefficient derivatives from `pullback` as its seeds. This includes $D$ in both signs, the lower-triangular mask on $L$, and the same witness in both bounds. The VJP here excludes the QP itself. Differentiating an argmax would discard the training signal.

```text
batch(task, inputs, targets_or_none, state, train, tol, max_steps, beta):
    # No mutable normalization or dropout in these portable heads.
    # state holds theta, optimizer moments and update counter. B = length(inputs).
    if B == 0: return empty predictions, no loss, unchanged state
    if train: require B aligned finite targets with the task's shape and valid class labels, beta >= 0
    records = [example(task,x,state.theta,tol,max_steps) for x in original input order]
    if any record failed: return FAIL with unchanged state
    predictions = [r.prediction for r in records]
    if not train: return predictions, no loss, unchanged state
    loss = 0
    grad_theta = zeros_like_trainable(state.theta)
    for i in range(B):
        r = records[i]
        if task == "digits":
            label = targets_or_none[i]                   # integer in [0,9]
            loss -= r.scores[label]/B
            u = (exp(r.scores)-one_hot(label,10))/B
        else:
            delta = r.scores - targets_or_none[i]        # aligned clean signal or one-hot board
            loss += sum(delta*delta)/(B*num_elements(delta))
            dscores = 2*delta/(B*num_elements(delta))
            if task in {"denoise","denoise_tuned"}: u = concat(dscores,zeros(length(inputs[i])-1))
            if task == "sudoku": u = flatten(dscores,order=(row,column,digit))
        coeff_grad = pullback(r.tape,u)
        grad_theta += reverse_autodiff(r.coefficients, state.theta, seed=coeff_grad)
        # Runs on the retained coefficient graph. Shared leaf contributions are summed.
    if task == "denoise" and beta > 0:
        loss += beta*sum(abs(state.theta.D))
        grad_theta.D += beta*sign(state.theta.D)         # choose zero subgradient at zero
    require finite loss and gradients or return FAIL with unchanged state
    trial = optimizer_step_on_copy(state,grad_theta)     # includes new moments and counter
    require finite trial parameters and optimizer state or return FAIL with unchanged state
    # Rebuild all input-dependent coefficients and validate the next candidate before commit.
    if any example(task,x,trial.theta,tol,max_steps) fails for x in inputs:
        return FAIL with unchanged state
    return predictions, loss, commit(trial)
```

Validation uses the same inputs and row order. The caller keeps the scores for continuous losses and integer predictions for the task metrics. A failed solve invalidates the metric for that complete evaluation set. The caller records the failure count separately.

```text
evaluate(task,inputs,targets,theta,tol,max_steps):
    B = length(inputs)
    require B aligned finite targets with valid task shapes and labels
    if B == 0: return sample_count=0, failed=0, metrics=undefined
    rec = [example(task,x,theta,tol,max_steps) for x in inputs]  # fixed parameters
    failed = count(r == FAIL for r in rec)
    if failed > 0: return sample_count=B, failed=failed, metrics=undefined
    if task == "digits":
        return mean(-rec[i].scores[targets[i]] for i in range(B)),
               mean(rec[i].prediction != targets[i] for i in range(B))
    mse = mean(mean((rec[i].scores-targets[i])^2 over all coordinates) for i in range(B))
    if task in {"denoise","denoise_tuned"}: return mse
    counts = score_boards([r.prediction for r in rec],inputs,targets)
    return mse, board_rates([counts],with_references=true)
```

At batch size two, if each example would contribute derivative $-1$ for a shared scalar in its own unreduced loss, averaging the loss supplies two $-1/2$ seeds. Their sum gives $-1$. Averaging those already-scaled contributions again gives $-1/2$. The pinned wrappers average the gradients of certain arrays they expand internally across examples. The later wrapper applies this to all six when internally expanded. Explicitly expand each shared input with a differentiable broadcast so that its adjoint sums, or implement the sum yourself with per-example arrays. Verify it against summed single-example gradients under the identical loss. Microbatches with different lengths need weights proportional to their number of examples to reproduce this objective. Charge the $D$ regularizer once per logical update. [Historical gradient reduction](https://github.com/locuslab/qpth/blob/aa839b61850ae946a8e9ab3c95d11460adf449f6/qpth/qp.py#L124-L167) · [Later gradient reduction](https://github.com/locuslab/qpth/blob/528e9f629c7d0cfeef766bbcf4902e2fe264c61c/qpth/qp.py#L128-L184)

Record parameters, fixed task constants, optimizer state, learning-rate schedule, update count and data order at a checkpoint. The portable update returns pre-update predictions and loss. Proposal verification adds a forward solve on the same batch and limits which bad updates can enter the checkpoint. It does not ensure unseen examples are feasible. At validation or inference, hold parameters and any host normalization buffers fixed. Discard tapes after use and rebuild factors after coefficient changes or resume. Freezing the QP parameters still permits gradients to its input if that input comes from a trainable encoder. To replay a failed step in a host with random layers or moving statistics, restore their pre-step values as well as the data cursor before retrying. Report failures as failures rather than dropping failed examples from a metric denominator.

## What the figures and experiments support

| Setting | Observation | Interpretation and comparison that would change the decision |
| --- | --- | --- |
| Random dense QPs | Figure 1 compares linear and QP forward/backward times on a logarithmic axis at 10, 50, 100 and 500 variables, equal numbers of inequalities, batch 128. The QP forward dominates its backward and is slower than the linear layer throughout. Figure 2 compares Gurobi, serial qpth and batched qpth across batches 1, 64 and 128 at $n=p=100$. At 128, mean times are 4.7 s for Gurobi and 0.18 s for batched qpth (about $26\times$). Ten trials, Titan X for qpth, CPU i7-5960X for Gurobi. | These are elapsed times for whole batches, not per-example latency on equal hardware. Batching, hardware and solver engineering all change. Compare end-to-end update time, numerical accuracy and peak memory at the intended batch/size; do not infer a universal $100\times$ or a backward pass of zero cost. |
| Piecewise-constant 1D signals with independent Gaussian noise | Table 1 gives train/test mean squared error of 18.5/29.8 (fully connected), 52.9/53.3 (pure OptNet), 16.3/16.5 (TV) and 13.8/14.4 (TV-initialized OptNet). Figure 3 shows a dense noisy initial $D$ and a learned matrix with local opposite-sign pairs after row reordering. The panels use different color scales. Supplement Figures 7–8 show training/test curves, over different epoch spans. | Adjacent differences match how the data were generated. A recognizable $D$ coexists with poor prediction. Over-regularization is the authors' explanation. Random versus structured initialization, trainable degrees of freedom, loss penalty and rate also differ. Hold these constant in a same-capacity comparison. The released TV sweep evaluates $0$ through 100 on the test set; use validation for choosing $\rho$ on new data. |
| Handwritten digits | Supplement Figure 6 compares train and test error by epoch, with a fully connected head above and the QP head below. Their test curves largely overlap around the late epochs. The authors describe at most a marginal gain. | Demonstrates integration and gradient propagation. The plot shows within-run variation rather than a confidence interval across seeds. Use matched paired runs and report complete update and inference costs before paying for the QP on this task. |
| Generated mini-Sudoku | Figure 4 pairs the clue board with a completed board. Figure 5 uses log axes for loss and error over roughly 18 epochs. The QP test error drops sharply within about three epochs and fluctuates later, while convolutional training loss continues to fall. The study uses 9,000 train and 1,000 held-out puzzles, squared error and Adam. The convolutional comparator has ten 512-filter $3\times3$ hidden layers. | The learned equalities share global information across cells, a plausible reason for faster generalization. Objective sign, number of available equality rows, optimizer rates, dataset generator and loose board checker affect the comparison. Repeat with the strict clue-aware decoder metric; match training budget and sweep the equality count without using rule-derived rank. Evaluate separate generators or held-out puzzle families and include a convolution with filters sliding over rows and columns before claiming rule discovery. |

The plots and table are measurements from the authors. This report did not train or time a model. The numerical quotient $4.7/0.18$ and the approximate relative reduction $(16.5-14.4)/16.5$ are calculations from their rounded numbers. The historical comparator timings and plotted values do not establish performance on present hardware. [Paper, Figures 1–5 and Table 1](https://proceedings.mlr.press/v70/amos17a/amos17a.pdf) · [Supplement, Figures 6–8](https://proceedings.mlr.press/v70/amos17a/amos17a-supp.pdf) · [Release dataset generator](https://github.com/locuslab/optnet/blob/5f0ed75de5d96633f87f382a92f42b1ad18329f8/sudoku/create.py)

**Expressiveness.** The supplement constructs an elementwise rectified linear unit (ReLU) by projecting its preactivation onto $z\ge0$. It builds a piecewise-linear function from sums of rectifiers and contrasts a three-piece maximum with the full straight creases of a single hidden ReLU layer in Figure 9. Scope matters. The comparison is with a particular shallow class, and a maximum primitive already represents that example. Also Eq. 24 minimizes $z^2$ under lower bounds; if all three linear forms are negative, its minimum is zero. To obtain their raw maximum over the whole input space, minimize $z$ under those bounds, or on a bounded input domain shift all the lower bounds above zero and subtract that shift after the solve. The first version is a linear program outside the positive-definite solver taught here. This geometry is a representation result rather than evidence for easier optimization or better generalization. [Supplement, §C.2–C.3 and Figure 9](https://proceedings.mlr.press/v70/amos17a/amos17a-supp.pdf)

## Adapt a trained model while preserving its initial predictions

**Proposed change for an existing ReLU layer.** Replace one affine-plus-ReLU operation by projection of the *same* preactivation onto the nonnegative orthant under a learned quadratic metric. Keep the original affine weights, bias, downstream head, normalization placements and running statistics. Add only a lower-triangular factor $L$. With $Q=LL^\top+\epsilon I$ and $q=-Qa$, the objective differs from $\tfrac12(z-a)^\top Q(z-a)$ by a constant. Set $0<\epsilon<1$ and $L=\sqrt{1-\epsilon}\,I$. At conversion $Q=I$, so the exact new output is $\max(a,0)$ coordinate by coordinate. The finite solver must match that output to the required tolerance. With a learned off-diagonal, pressure on one coordinate can change a different coordinate. The output still respects nonnegativity after training. [Supplement, Eq. 21](https://proceedings.mlr.press/v70/amos17a/amos17a-supp.pdf)

```text
convert(old, eps):
    require 0 < eps < 1 and an affine-then-ReLU layer with n outputs
    new = copy(old, including normalization buffers, optimizer slots and schedule)
    replace only its ReLU with metric_project
    new.Lraw = sqrt(1-eps)*eye(n)
    set new parameter's optimizer moments and age to zero
    retain all surviving parameters' moments, ages and current schedule position
    return new

metric_project(a,Lraw,eps,tol,max_steps):
    L = lower_triangle(Lraw)
    Q = L@L.T + eps*eye(length(a))
    q = -Q@a
    z,t = qp(Q,q,empty_rows(length(a)),empty,-eye(length(a)),zeros(length(a)),tol,max_steps)
    return z,t

converted_forward(inputs,host,Lraw,eps,tol,max_steps,mode):
    features = host.prefix(inputs,mode)                 # entire batch, original normalization order
    a = host.retained_affine(features)
    for i in original row order:
        z[i], t[i] = metric_project(a[i],Lraw,eps,tol,max_steps)
    z_leaf = detached_stack_with_grad(z)              # independent input leaf for the suffix VJP
    logits = host.retained_suffix(z_leaf,mode)         # per-example multiclass logits in this caller
    return logits, (features,a,z_leaf,t)               # retain prefix/affine/suffix autodiff graphs

converted_backward(u_at_z,a,t,Lraw):
    dQ,dq,_,_,_,_ = pullback(t,u_at_z)
    Q = t.Q
    da = -Q.T@dq
    dQ_total = dQ - outer(dq,a)                         # q and Q share the same learned metric
    L = lower_triangle(Lraw)
    dLraw = lower_triangle((dQ_total+dQ_total.T)@L)
    return da,dLraw

converted_batch(state,inputs,labels_or_none,train,eps,tol,max_steps):
    B = length(inputs)
    if B == 0: return empty predictions, no loss, unchanged state
    if train: require B aligned integer labels in the host's class range
    work = copy(state)                                 # parameters, buffers, moments, counters, RNG
    mode = training if train else evaluation
    logits,(features,a,z,t) = converted_forward(inputs,work.host,work.Lraw,eps,tol,max_steps,mode)
    require finite logits or return FAIL with unchanged state
    classes = argmax_first(logits,axis=class)
    if not train: return classes, no loss, unchanged state
    loss = mean(-log_softmax(logits[i])[labels_or_none[i]] for i in range(B))
    dlogits = (softmax(logits,axis=class)-one_hot(labels_or_none,num_classes))/B
    uz, gsuffix = reverse_autodiff(logits,(z,work.host.suffix_parameters),seed=dlogits)
    for i in range(B):
        ua[i], gL[i] = converted_backward(uz[i],a[i],t[i],work.Lraw)
    gearly = reverse_autodiff(a,work.host.prefix_and_affine_parameters,seed=stack(ua))
    grads = sum_by_parameter_identity(gsuffix,gearly,{work.Lraw:sum(gL)})
    require finite loss and all trainable gradients or return FAIL with unchanged state
    trial = optimizer_step_on_copy(work,grads restricted to trainable parameters)
    require finite parameters, buffers and optimizer state or return FAIL with unchanged state
    # Evaluate on the same inputs with updated parameters, fixed buffers and no RNG draws.
    verify_logits,_ = converted_forward(inputs,trial.host,trial.Lraw,eps,tol,max_steps,evaluation)
    require finite verify_logits or return FAIL with unchanged state
    return classes,loss,commit(trial)
```

The concrete host caller above uses a classification head with cross-entropy. Other hosts require the upstream derivative of their own loss and their original decoder. Errors propagate from either forward call to an unchanged original state, including its random-number generator (RNG), moving statistics, optimizer ages and counters. Training on the copy advances these only once when the update succeeds. Evaluation of the candidate uses the retained buffers without modifying them. If a host has shared parameter groups across the cut, contributions must be summed once per parameter identity. The task head propagates its gradient back to $z$. `converted_backward` sends `da` through the retained affine map and prefix. For $a=(1,-1)$, $Q=I$ gives $(1,0)$. Perturb the symmetric off-diagonal to $\eta$ with $|\eta|$ small. Keeping the second coordinate at zero yields $z_1=1-\eta$. A loss sensitive to $z_1$ can therefore update the new lower off-diagonal on the first step. A diagonal-only metric gives the original rectifier for every positive diagonal, so a trainable diagonal alone adds no functional freedom. If all examples are strictly interior, $z=a$ and the metric receives no task signal. At exact zero preactivations different subgradient choices may give different encoder gradients even when the forward predictions match. Upper-triangular raw entries are masked. Keep them out of weight decay and optimization, or store only trainable lower entries. This conversion needs no random asymmetry between copies.

Use the unmodified head to measure the initial output and gradient tolerance on the same examples. Compare (1) conversion at zero updates, (2) both models trained under the existing recipe for the same number of updates, and (3) both retuned under equal wall-time or trial budgets. Preserve old parameter groups and their weights. Start a separate metric group without weight decay so identity is not moved just by regularization. For a controlled rate trial, record the in-scale change of $\|Q-I\|$ after a prospective first step and the resulting activation changes on mixed-sign examples. Choose a peak rate small enough to keep solver residuals, conditioning and first output changes within the task tolerance. If the solver fails or a few examples dominate the gradient, lower the rate or use a short ramp through accepted updates. If the head is insensitive because all examples have the same active pattern, a higher peak rate will not create the missing signal. Check a window covering a variety of active patterns before lengthening training. If validation benefit plateaus while the metric drifts, stop or decay the new group, using the same selection rule on both models. Charge any warmup or retries to its budget.

For the first update, task gradients for the prefix, retained affine transform and suffix are the old gradients away from switches at the identity metric, to solve tolerance. Their weights can move if unfrozen. A staged trial may freeze them while assessing the new metric. Set frozen parameters aside from optimizer updates and weight decay, and freeze normalization statistics if preservation is required. On unfreezing, retain their saved optimizer slots and declare the schedule position used. After learning there is no general identity with the old network, only the structural guarantee that returned coordinates are nonnegative to tolerance. Preserve the original checkpoint separately. Neither the conversion nor the warmup/rate choices have measured task benefits in this paper.

## Where the same construction transfers

| Decision and information | Coefficients and returned output | Evidence and boundary |
| --- | --- | --- |
| Paired noisy and clean signals with meaningful adjacency | Set up the difference penalty using the order in the input. The clean signal supervises only the fitted signal coordinates. | Published in §4.2. Changing the ordering, noise, dimensions or units changes what a neighboring difference means. Refit the penalty and match that ordering before considering learned weights. |
| Allocation of a continuous total across several bins | For known total $c>0$ and observed preference vector $a$, project onto $z\ge0$, $\mathbf1^\top z=c$. Set $Q=I,q=-a,A=\mathbf1^\top,b=c,G=-I,h=0$. Return amounts $z_i$ in the original bin order. Train a preference predictor from example allocations or a differentiable downstream cost. | Proposed use. At $a=(2,0),c=1$, the projection is $(1,0)$. With both bins interior, their sensitivities are coupled because their sum stays fixed. A missing total at inference leaves this map unspecified. A nonnegative total of zero implies the known all-zero decision; handle it directly, with a separate boundary policy if the total is trainable. The supplement uses the unit-simplex special case. |
| Decisions coupled across time | Known linear dynamics become equality rows between adjacent states and actions. Quadratic costs and known linear action bounds define a finite-horizon QP, and the consumer applies its first action. Future observations that are unavailable when acting cannot enter its bounds. | Later differentiable model predictive control extends fixed-point differentiation to a local approximation of a nonlinear control problem. It uses trajectory structure and converged solver assumptions. Its results concern that controller. The mini-Sudoku and denoising weights have no semantic correspondence to dynamics or constraints. |
| Exact integer selection, puzzle legality or other exclusively discrete outputs | A continuous optimum followed by rounding can violate a budget, indivisibility or combinatorial rules. With two unit-cost indivisible choices and one available slot, $(0.5,0.5)$ obeys the relaxation but does not identify a unique permitted selection. | Invalid as a guarantee of an exact discrete answer. Use a task-specific discrete solver or certified decoding if that property is indispensable. The QP derivative alone cannot supply gradients for an arbitrary discrete decoder. |

Recover a new ordering, objective scale, constraint direction and label meaning explicitly before reusing weights. Reusing the solver and the constraint pattern often requires fresh task-specific parameters. For an allocation example, validation should track the distribution of budget residuals, per-bin errors and complete prediction latency. A simplex-only head also has a direct projection algorithm, which is an appropriate cost comparator. [Supplement, Eq. 25](https://proceedings.mlr.press/v70/amos17a/amos17a-supp.pdf) · [Amos et al., Differentiable MPC, §§3–4](https://arxiv.org/pdf/1810.13400)

### Compute, limits and an alternative when matrices are sparse

For dense $n$-variable problems with $m$ equalities and $p$ inequalities, preparing $Q$ and the equality factor takes cubic work in $n$ and $m$ plus the matrix solves and products building $GQ^{-1}G^\top$, $GQ^{-1}A^\top$ and their reduction. Each Newton iteration factors a dense $p\times p$ block and solves for two right-hand sides. The backward pass needs one further direction and coefficient products, plus a changing-block refactor if the accepted ratio was not retained. The memory per example includes the coefficients and factors, on the order of $n^2+(m+p)n+(m+p)^2$ scalars. Parameters that depend on an example and its tape consume memory per example even with shared head weights. The core backward need not store all Newton iterates. Larger batches can increase throughput but also multiply tape/workspace requirements. Inference can discard adjoint state, yet it still pays for the forward solve. Validation additionally pays for the task decoder and checks. A complete update also needs the upstream network, optimizer moments and, for the guarded portable update, an extra candidate forward. In 2017 the authors found dimensions below roughly 1,000 practical in their implementation and substantially smaller ones necessary for real time. Measure the actual tail latency at the target precision, tolerance, dimensions and batch size. [Paper, §§3.1–3.3](https://proceedings.mlr.press/v70/amos17a/amos17a.pdf)

When there is a fixed sparse pattern, an alternative with measured evidence is to canonicalize a disciplined parametrized convex problem once and apply an affine map from each new parameter vector to the cone-program data. After a solve, extract task variables through the corresponding retrieval map, and apply the transpose maps around the solver derivative. This can exploit sparsity and accommodate objectives or constraints outside the QP family. Agrawal et al. measured a dense $n=p=128$ batch of 128, and a sparse $n=m=p=1{,}024$ batch of 32 with 1% nonzeros. Their CPU implementation was competitive on the dense comparison and roughly five times faster on the sparse comparison with qpth CPU; qpth's dense GPU path did not fit the latter problem. The hardware, software and sparse patterns are part of that result. A model that learns dense constraint normals loses the structure that made the alternative attractive. [Agrawal et al., §§4–5 and 7, Figure 3](https://arxiv.org/pdf/1910.12430)

For a concrete fixed-mask experiment, store the row and column of every permitted nonzero in $G$. Build its values from learnable coefficients, compute the same witness-based $h$, and keep the observation, loss and precision fixed. Compare dense and sparse backends at matched forward feasibility, stationarity and adjoint residuals. Measure canonicalization, forward, backward and retrieval time together, including the effect of fill during factorization. If the mask prevents the task from recovering essential interactions, lower solve time cannot repair the lost predictive information. If finite-difference checks away from active switches fail or the sparse path misses the latency budget, reject the substitution. Learning a sparse pattern from scratch, designing a discrete solver and optimizing a large program are different investigations.

## Sources and review

The 10-page supplied paper matches the publisher's PDF byte for byte. The three-page supplement is separate. The paper names the `icml2017` experiment branch. The June 2017 experiment revision and an August 2017 qpth snapshot are cited above, alongside a later 2024 qpth revision where behavior differs. Neither solver revision is a verified binary manifest for the published timings. The raw measurements, exact historical invocation and original checkpoints were not verified. The method descriptions, hand examples, conversion and comparison designs did not execute a model. [Proceedings record](https://proceedings.mlr.press/v70/amos17a.html)
