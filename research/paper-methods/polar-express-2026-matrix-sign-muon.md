# Polar Express (2026): how accurately does Muon need a matrix direction?

Muon (momentum orthogonalized by Newton–Schulz) updates a hidden weight matrix using its momentum's singular vectors. Ideally it gives each nonzero singular direction the same strength. Polar Express approximates this operation with a short sequence of matrix multiplications. Its contribution is a way to **choose a different polynomial for each iteration before training starts**. In the exact-arithmetic construction, the sequence minimizes the largest possible error on a specified interval. The implementation used for training relaxes that objective to cope with rounding. [Amsel, Persson, Musco and Gower, International Conference on Learning Representations (ICLR) 2026, §§1–3](https://proceedings.iclr.cc/paper_files/paper/2026/file/df88b275bef31ac96c85f0c4013734fc-Paper-Conference.pdf)

Five iterations were enough to make a practical difference in the authors' GPT-2 language models. On one billion FineWeb tokens, their 774-million-parameter model reached validation loss **3.340**, against **3.398** with Jordan's polynomial at the same rate. On ten billion tokens with weight decay, the corresponding results were **2.913 and 2.921**. In a separate small-model test, an exact singular value decomposition (SVD) roughly doubled step time and brought no further validation gain. The image experiments gave no consistent accuracy advantage. One public experiment entry point also gives Polar Express a different shape-dependent step size from its competitors. This matters when attributing the loss difference to coefficients alone. These are results for the supplied 38-page conference edition. [Figures 1, 5, 6 and 14–16](https://proceedings.iclr.cc/paper_files/paper/2026/file/df88b275bef31ac96c85f0c4013734fc-Paper-Conference.pdf)

## From momentum to a matrix update

Suppose a dense layer maps $n$ inputs to $m$ outputs. Write the rank-$r$ decomposition of its smoothed gradient as $M=U_r\Sigma_r V_r^\top$, retaining only positive singular values. For a unit input along the $i$th column of $V_r$, $M$ moves in the corresponding output direction with strength $\sigma_i$. Its canonical polar factor $P=U_r V_r^\top$ makes that strength one. On the unused input subspace it gives zero. For a full-column-rank tall matrix $P^\top P=I$. With deficient rank this product is the projector $V_rV_r^\top$. For a symmetric square matrix the operation is the matrix sign, with zero mapped to zero. An elementwise sign would act in the original coordinates and give a different update. In basic Muon with learning rate $\eta$, $W\leftarrow W-\eta P$ minimizes the momentum-based linear objective $\langle M,\Delta W\rangle_F$ over $\|\Delta W\|_2\le\eta$. Momentum can point against the current minibatch gradient, so this statement concerns the direction selected from its history. Sections below distinguish this ideal from the training caller's scaling and decay. [Equations 1–5, §1.1 and rank-reduced convention on p. 4](https://proceedings.iclr.cc/paper_files/paper/2026/file/df88b275bef31ac96c85f0c4013734fc-Paper-Conference.pdf#page=2)

The underlying multiplication trick predates the paper. A real odd quintic $p(x)=ax+bx^3+cx^5$ acts on singular values while preserving their left and right axes. The matrix expression $aX+bX(X^\top X)+cX(X^\top X)^2$ works on a rectangle. Classical quintic Newton–Schulz repeats $(15,-10,3)/8$, which converges rapidly near one but increases small values slowly. Jordan repeats $(3.4445,-4.7750,2.0315)$ to increase them quickly, at the cost of residual oscillation. You and colleagues searched over six different triples. Changing the triple at each step was already possible. Polar Express chooses it by the **worst singular-value error** the next step could make. [Paper, §§1.2, 2 and Appendix B](https://proceedings.iclr.cc/paper_files/paper/2026/file/df88b275bef31ac96c85f0c4013734fc-Paper-Conference.pdf#page=3) · [Jordan's optimizer](https://kellerjordan.github.io/posts/muon/) · [Cesista, You and Jordan on coefficient search](https://leloykun.github.io/ponder/muon-opt-coeffs/)

Chen and Chow's scaled cubic for a Hermitian matrix sign already moves the bottom of the spectrum faster. Up to rescaling, it gives the degree-three case here. Nakatsukasa and Freund compose optimal *rational* approximations for high-accuracy decompositions, with factorizations and solves. Polar Express makes a polynomial composition accessible to low-precision matrix-multiply hardware. Concurrent Chebyshev-accelerated Newton–Schulz also computes optimal stage polynomials by alternation. Its published NanoGPT experiment used 0.8 billion tokens and a different normalization and schedule. This comparison establishes related mechanisms, without an empirical ranking between the two studies. [Chen and Chow, §§3–4](https://faculty.cc.gatech.edu/~echow/pubs/chen-chow-2014.pdf#page=10) · [Nakatsukasa and Freund](https://www.math.ucdavis.edu/~freund/zolosirev.pdf) · [Grishina, Smirnov and Rakhuba, §§3–4](https://arxiv.org/html/2506.10935v1)

## Build the coefficient table once

After dividing a nonzero matrix by its Frobenius norm (square root of the sum of squared entries), every singular value is at most one. Let $0<\ell\le u$ bound the positive singular values of the normalized matrix. The spectral-norm error on its support is the maximum of $|1-p(\sigma_i)|$. The ideal construction minimizes $\max_{x\in[\ell,u]}|1-p(x)|$ over odd polynomials of the chosen degree at each stage. If $p$ is that minimizer, its output interval is $[p(\ell),2-p(\ell)]$. Use this as the next input interval. Theorem 3.1 proves greedy selection is optimal **among compositions of the specified stage degrees** on the original interval. The comparison concerns the maximum over possible inputs, not measured training loss. For degree $2q+1$ and initial upper bound one, Theorem 3.3 gives the exact-arithmetic bound $(1-\ell^2)^{(q+1)^T}$ after $T$ stages. If a positive singular value falls below the assumed $\ell$, it loses this finite-step guarantee. An exact zero stays zero. The choice $\ell=10^{-3}$ in training is a design guess, not a lower bound supplied by the bfloat16 format. [Theorems 3.1 and 3.3, §§3.1–3.3 and Appendix E](https://proceedings.iclr.cc/paper_files/paper/2026/file/df88b275bef31ac96c85f0c4013734fc-Paper-Conference.pdf#page=5)

Inputs to the offline procedure are the interval endpoints for the quintic solver. The fixed conference table uses $L_0=0.001$ and initial upper endpoint one. The block reconstructs the degree-five Appendix A profile for GPT. For its eight stored triples the last is the limiting quintic. All scalar work uses 64-bit floating point. Indices start at one. The solver alternates four errors of equal magnitude: $p(l),p(q),p(r),p(u)$ should be $1-E,1+E,1-E,1+E$. The extra limit of 100 refinements and the failure checks are portable safeguards. A failure produces no usable table. For exact-arithmetic reasoning remove the cushion, rescaling guards and safety factor and use the true interval minimizer at each stage.

~~~text
fit_quintic(l, u):
    require 0 < l <= u and finite(l,u)
    if l/u >= 1 - 0.000005:
        return (15/(8*u), -10/(8*u^3), 3/(8*u^5))
    q = (3*l + u)/4
    r = (l + 3*u)/4
    old_error = absent
    repeat at most 100 times:
        for (i,x,sign) in [(1,l,+1),(2,q,-1),(3,r,+1),(4,u,-1)]:
            A[i,:] = [x, x^3, x^5, sign]
        (a,b,c,E) = solve_linear_system(A, [1,1,1,1])
        roots = both real roots of 5*c*y^2 + 3*b*y + a = 0
        require a successful solve, finite coefficients/error and two positive roots
        (q,r) = increasing_order(sqrt(roots))
        require l < q < r < u
        if old_error exists and abs(E - old_error) <= 1e-15: return (a,b,c)
        old_error = E
    fail table construction

conference_table():
    (L,U) = (0.001,1)
    H = []
    for j = 1 to 7:
        (a,b,c) = fit_quintic(max(L,0.02407327424182761*U), U)
        f(x) = x*(a + x^2*(b + c*x^2))
        left = f(L); right = f(U)
        s = 2/(left + right)
        require s positive and all quantities finite
        # Recenter on the pre-cushion endpoints. Propagate BEFORE coefficient damping.
        next_L = s*left
        append (s*a/1.01, s*b/1.01^3, s*c/1.01^5) to H
        (L,U) = (next_L, 2-next_L)
    append (15/8,-10/8,3/8) to H
    return H
~~~

The table above implements the reported eight-triple release at its fixed lower estimate. A substantially different lower estimate may need more than seven generated stages before the limiting triple is appropriate. In that case propagate the chosen profile until the interval has contracted or generate the whole requested horizon. When $l/u$ approaches one, the four interpolation rows nearly coincide. The close-interval branch uses the limiting polynomial in $x/u$ and avoids an unreliable solve. With $l=u=1$ it returns $(15/8,-10/8,3/8)$ and maps one to one. At the opposite extreme the GPT first solve starts at about 0.02407, but its next lower estimate uses the value at 0.001. Propagating the artificial cushion as the true lower endpoint would determine the wrong second polynomial. [Appendix A, Implementations 1–2, and Appendix F, Eq. 19 and Algorithm 2](https://proceedings.iclr.cc/paper_files/paper/2026/file/df88b275bef31ac96c85f0c4013734fc-Paper-Conference.pdf#page=16)

Rounding can push a value above the planned upper endpoint, where the quintic can grow sharply. A large oscillation can also push a previously large value almost to zero, destroying information in low precision. The cushion reduces that oscillation, and dividing the coefficients by successive odd powers of 1.01 evaluates $p(x/1.01)$. Only the last **stored** polynomial is undamped: a five-step call uses five damped triples. Algorithm 1 sketches a different cushion ($u/10$) and denominator ($\|M\|_F+10^{-2}$). The training file uses Appendix A's eight triples and runtime denominator below. The later standalone library instead generates ten stages with cushion 0.02 and propagates the **already damped** polynomial. Pin the desired table and its normalization together. [Figure 7 and Appendix G](https://proceedings.iclr.cc/paper_files/paper/2026/file/df88b275bef31ac96c85f0c4013734fc-Paper-Conference.pdf#page=26) · [Benchmark constants and kernel](https://github.com/modichirag/GPT-opt/blob/cf8f059c790a7351843cbf1e6b12a03910bd122a/gptopt/optim/polar_express.py#L14-L41) · [Later standalone generator](https://github.com/NoahAmsel/PolarExpress/blob/f717e2c6b3ef6f67a5e00ab7f5371a85377e6fbe/polar_express.py#L52-L99)

### A closed-form cubic for a smaller multiplication budget

Inputs to the offline routine are a positive integer count $T$ and a positive lower bound $L_0\le1$ on the nonzero singular values after exact Frobenius normalization. The online routine takes a finite nonempty real matrix $M$ and the nonempty list of coefficient pairs returned by the offline routine. This is the ideal interval construction in Appendix F, implemented here in high precision. There is no training evidence in the main GPT comparison for substituting it. The online result is used as $P$ in the same hidden-weight update below. Its cheaper stage needs two matrix products.

~~~text
ideal_cubic_table(L0,T):
    require 0 < L0 <= 1, T >= 1
    L = L0; U = 1; C = []
    repeat T times:
        alpha = sqrt(3/(U^2 + L*U + L^2))
        beta = 4/(2 + L*U*(L+U)*alpha^3)
        a = (3/2)*alpha*beta
        b = -(1/2)*alpha^3*beta
        append (a,b) to C
        next_L = L*(a + b*L^2)
        (L,U) = (next_L, 2-next_L)
        require finite(a,b,L,U)
    return C

ideal_cubic_polar(M,C):
    X = cast_float64(M); N = Frobenius_norm(X)
    require finite(N)
    if N == 0: return zeros_like(M)
    turned = rows(X) > columns(X)
    if turned: X = transpose(X)
    X = X/N
    for (a,b) in C in order:
        A = X @ transpose(X)
        X = a*X + b*(A @ X)
        require finite(A,X)
    return transpose(X) if turned else X
~~~

For $0<L<U$, the two endpoints map to the same minimum, $1-E$. The interior point $1/\alpha$ maps to the maximum, $\beta=1+E$. Using the upper endpoint's *value* as the next upper bound would collapse the interval. Consider the same positive one-by-one momentum under two tables. In both cases the normalized input is one. With initial bound $L_0=1$, every interval is $[1,1]$, each pair is $(3/2,-1/2)$, and the caller sets $W_{\rm new}=(1-\eta\lambda)W_{\rm old}-\eta$. With $L_0=1/2$ and $T=1$, the endpoint conditions give $b=-4a/7$ and $p(1)=p(1/2)=3a/7=1-E<1$. The caller now sets $W_{\rm new}=(1-\eta\lambda)W_{\rm old}-\eta(1-E)$. This cubic approximates the whole interval. The optional cubic in Appendix I solves a different interpolation problem for a spectrum with a known gap. [Appendix F, Eqs. 16–17](https://proceedings.iclr.cc/paper_files/paper/2026/file/df88b275bef31ac96c85f0c4013734fc-Paper-Conference.pdf#page=24) · [Standalone optimal_cubic](https://github.com/NoahAmsel/PolarExpress/blob/f717e2c6b3ef6f67a5e00ab7f5371a85377e6fbe/polar_express.py#L9-L18)

## Apply the polynomials to one matrix

Inputs are a finite, nonempty real matrix $M$ of shape $m\times n$, a nonempty ordered triple table $H$, and a positive integer $T$. Use $T=5$ for the main comparison. For a batch, call independently on each final-two-axis matrix, preserving its identity and its own norm. The arithmetic for the direct benchmark kernel uses bfloat16 (BF16), a 16-bit floating-point format. The finite checks and explicit zero branch below are portable. A caller requesting the separately described double-precision Gram variant supplies the original $M$ to that routine instead. The helper for an already normalized wide matrix never normalizes again.

~~~text
direct_stages(X,H,T):
    for j = 1 to T:
        (a,b,c) = H[min(j,length(H))]
        A = X @ transpose(X)
        B = b*A + (c*A) @ A
        X = a*X + B @ X
        require finite(A,B,X)
    return X

polar(M,H,T):
    X = cast_bfloat16(M)
    require finite(X)
    turned = rows(X) > columns(X)
    if turned: X = transpose(X)
    norm = Frobenius_norm(X)
    require finite(norm)
    if norm == 0: return zeros_like(M)
    denominator = 1.01*norm + 1e-7
    require finite positive denominator
    X = X/denominator
    X = direct_stages(X,H,T)
    return transpose(X) if turned else X
~~~

For $M=(3,0)^\top$, the work array is a $1\times2$ row. The first triple maps its first component $x$ to $ax+bx^3+cx^5$; the second stays zero. Transposing back puts the movement on the first original row. Normalizing two matrices jointly, building the larger Gram matrix, or using the transposed dimensions for the optimizer's learning-rate multiplier would change the result or cost. A null singular direction cannot be recovered by iterating. For a rank-deficient SVD reference retain only singular values above a declared tolerance. The release's unthresholded SVD comparator forms the product of all *thin* SVD vectors and can choose an arbitrary extension on a nullspace. [Rank-reduced definition on p. 4](https://proceedings.iclr.cc/paper_files/paper/2026/file/df88b275bef31ac96c85f0c4013734fc-Paper-Conference.pdf#page=4) · [Released SVD comparator](https://github.com/modichirag/GPT-opt/blob/cf8f059c790a7351843cbf1e6b12a03910bd122a/gptopt/optim/muon.py#L76-L88)

## The training caller and its fallback

Inputs are the trainable weights $W$, original layer roles and shapes, optimizer state and token stream. Use one record per physical tensor, including tied input/output weights. The fallback is adaptive moment estimation with decoupled weight decay (AdamW). The reference profile is the released Hydra caller with root-mean-square shape scaling on, nuclear scaling off, Nesterov momentum $\beta=0.95$, fallback moment decays $b_1=b_2=0.95$, and $\epsilon=10^{-8}$. Initialize matrix buffer $B=0$ and fallback moments $m=v=0$, step $k=0$. The rate $\eta$ and decay $\lambda$ are shared here. Each field indexed by a weight has that weight's shape. A missing gradient skips decay and state for that tensor. A present zero gradient can still move a weight through past momentum or decay. The benchmark's eligible matrices are hidden two-dimensional weights. The released name exclusions include token/position embeddings and language-model head. The portable grouping uses the equivalent layer roles for this model. The BF16 training branch differentiates unscaled cross-entropy. For equal-size worker microbatches, the release averages the valid-token mean of each microbatch, then averages over accumulation and workers. Its FineWeb batches are full and unpadded. The optional pooled reduction gives equal weight to each valid token when a port has unequal counts. The ignored label is $-1$. A selection of the ideal cubic supplies $C$ from the offline cubic table and replaces only the direct matrix direction. The standard GPT profile uses the conference quintics. The optional routines later in this report can replace the direct polar call for specified matrices.

~~~text
train_update(weights,state,stream,schedule,H,T,solver=quintic,C=absent,reduction=microbatch_mean):
    read a full update's microbatches from a tentative stream position
    for each sequence use tokens [0:S] as inputs and [1:S+1] as targets
    for each worker microbatch j among the K microbatches in this update:
        logits_j = causal_transformer(weights, inputs_j, all_positions=true)
        V_j = positions whose next-token target differs from -1
        n_j = size(V_j)
        if n_j > 0:
            s_j = sum(-log_softmax(logits_j)[i,target_j[i]] for i in V_j)
            g_j = gradients(s_j, unique_trainable_weights)
        else: s_j = 0; g_j = zero contribution
    if reduction == microbatch_mean:                 # released BF16 update, unscaled
        require K > 0 and every n_j > 0
        loss = sum_j(s_j/n_j)/K; G = sum_j(g_j/n_j)/K
    else if reduction == pooled_tokens:              # portable masked-batch alternative
        N = sum_j(n_j); require N > 0
        loss = sum_j(s_j)/N; G = sum_j(g_j)/N
    else: fail unknown reduction
    # Sums above include all workers exactly once; preserve unused gradient absences.
    require finite(loss,G,global_norm(G)) before clipping
    G = global_norm_clip(G, 1.0)                       # absences remain absent
    eta = schedule[current_successful_update]
    work on private candidates outside differentiation:
        for each distinct trainable tensor with a present gradient g:
            Wold = current value
            if this is an eligible hidden matrix of shape (m_out,n_in):
                Bnew = beta*B + g
                D = g + beta*Bnew
                if solver == quintic: P = polar(D,H,T)  # standard unsplit case
                else if solver == cubic: P = ideal_cubic_polar(D,C)
                else: fail unknown solver
                Wnew = (1-eta*lambda)*Wold - eta*sqrt(m_out/n_in)*P
                stage Wnew,Bnew for this tensor
            else:
                t = k+1
                mnew = b1*m + (1-b1)*g
                vnew = b2*v + (1-b2)*g^2               # entrywise square
                gain = sqrt(1-b2^t)/(1-b1^t)
                Wnew = (1-eta*lambda)*Wold - eta*gain*mnew/(sqrt(vnew)+epsilon)
                stage Wnew,mnew,vnew,t for this tensor
    require finite loss, original/reduced gradients, norm and every candidate in storage precision
    on failure discard candidates, retain old model/state/schedule/stream and retry or report failure
    on success commit all candidates and stream position, clear gradients, advance schedule once
    return updated weights and state

predict_next(weights,prefix):
    logits = causal_transformer(weights, last_context_window(prefix), all_positions=false)
    return softmax(logits_at_last_position)             # probabilities over the vocabulary
~~~

For two microbatches with one and three valid tokens and summed scalar gradients 0.4 and 0.3, the release-style reduction gives $(0.4+0.3/3)/2=0.25$. Pooling gives $(0.4+0.3)/4=0.175$. If this is the only nonzero gradient entry, clipping leaves both unchanged, so a cold matrix buffer stores 0.25 or 0.175 respectively. For equal counts they coincide. A finite unclipped gradient of 0.5 enters a cold momentum buffer as 0.5. BF16 training here has no loss-scaling or unscaling step. The caller gives the gradient of the ordinary prediction loss to both groups. In the released model, embeddings and positions enter a stack of causal attention and feed-forward blocks, then the tied vocabulary projection makes logits. Weights start with the model's usual initialization, including a 0.02 standard deviation for embeddings and ordinary linear weights, $0.02/\sqrt{2N}$ for residual output projections at depth $N$, and zero linear biases. Polar Express introduces no trainable parameters or new forward path. The atomic checks and retry semantics in the pseudocode are proposed for a portable caller. The release updates buffers and weights in place. A retry after an actual in-place failure needs a consistent checkpoint, including the data cursor, random state and schedule. [Forward and initialization](https://github.com/modichirag/GPT-opt/blob/cf8f059c790a7351843cbf1e6b12a03910bd122a/gptopt/gpt_model.py#L96-L158) · [Optimizer grouping and update](https://github.com/modichirag/GPT-opt/blob/cf8f059c790a7351843cbf1e6b12a03910bd122a/gptopt/optim/muon.py#L119-L328) · [Training loop](https://github.com/modichirag/GPT-opt/blob/cf8f059c790a7351843cbf1e6b12a03910bd122a/gptopt/train_distributed.py#L52-L105)

Section 1.1's explanatory Muon instead uses $M_t=\beta M_{t-1}+(1-\beta)G_t$, $W_{t+1}=W_t-\eta\,\mathrm{polar}(M_t)$ and cites 0.9 as a default. The released caller's first nonzero matrix gradient gives $B_1=G_1$ and $D_1=1.95G_1$. On the next update $D_2=1.95G_2+0.95^2G_1$. Thus a zero $G_2$ still supplies $0.9025G_1$ to the polar kernel. At the same time, a cold fallback bias with scalar $g=1$ gives $m=0.05$, $v=0.05$ and a first displacement approximately $-\eta$ before decay. A shared embedding receives both gradient contributions and a single fallback update. Freezing it suppresses both updates. Restoring the existing group state on resume preserves this history. [Paper, §1.1](https://proceedings.iclr.cc/paper_files/paper/2026/file/df88b275bef31ac96c85f0c4013734fc-Paper-Conference.pdf#page=2) · [Pinned caller](https://github.com/modichirag/GPT-opt/blob/cf8f059c790a7351843cbf1e6b12a03910bd122a/gptopt/optim/muon.py#L210-L328)

## What the experiments establish

The main comparison used GPT-2 Small (124 million parameters, width 768, 12 blocks and 12 heads) and Large (774 million, width 1,280, 36 blocks and 20 heads). Both used 50,257 vocabulary entries, context length 1,024, mixed precision and five quintic iterations in each Muon method. Section 4.2 gives one epoch, batch size 32 and four H100 graphics processors for the billion-token comparison. In the pinned FineWeb configuration, **32 is sequences per device per microbatch**. At four devices, four such microbatches make 524,288 tokens per optimizer step. The schedule holds the peak rate for the first 40% of updates, then decays linearly. The released scheduler floors the multiplier at 0.1. Its configuration field called “warm up” specifies the constant phase. [Paper, §4.2](https://proceedings.iclr.cc/paper_files/paper/2026/file/df88b275bef31ac96c85f0c4013734fc-Paper-Conference.pdf#page=9) · [Training configuration](https://github.com/modichirag/GPT-opt/blob/cf8f059c790a7351843cbf1e6b12a03910bd122a/hydra_conf/training_data/fineweb.yaml) · [Scheduler](https://github.com/modichirag/GPT-opt/blob/cf8f059c790a7351843cbf1e6b12a03910bd122a/gptopt/optim/utils.py#L213-L240)

| FineWeb training condition | Polar Express | Jordan | You |
| --- | ---: | ---: | ---: |
| Small, 1 billion tokens, zero decay | 3.588 (0.005) | 3.639 (0.01) | 3.629 (0.01) |
| Large, 1 billion tokens, zero decay | 3.340 (0.02) | 3.398 (0.02) | 3.399 (0.02) |
| Small, 1 billion tokens, decay 0.1 | 3.587 (0.005) | 3.638 (0.01) | 3.641 (0.005) |
| Large, 1 billion tokens, decay 0.1 | 3.344 (0.02) | 3.401 (0.02) | 3.390 (0.02) |
| Small, 10 billion tokens, zero decay | 3.231 (0.005) | 3.233 (0.005) | 3.234 (0.005) |
| Large, 10 billion tokens, decay 0.1 | 2.913 (0.002) | 2.921 (0.002) | 2.919 (0.002) |

Entries are the **reported best final validation losses, with selected peak rates in parentheses**. Figures 11–13 also plot training loss and elapsed time; the short-budget gain is visible there. Changing the token budget also changes the duration before decay. Comparing rows across budgets cannot isolate one cause. The paper gives no seed interval for these language-model differences. Small margins at ten billion tokens warrant paired seeds at the budget that matters. [Figures 1, 4, 6 and 11–13](https://proceedings.iclr.cc/paper_files/paper/2026/file/df88b275bef31ac96c85f0c4013734fc-Paper-Conference.pdf#page=31)

- **Worst-case matrix accuracy.** Figure 3 uses a synthetic matrix with log-spaced singular values from $10^{-6}$ to 1. With the correct bound, the new method reaches low spectral error after about 11 iterations; classical quintic Newton–Schulz barely moves for its first 17. A guess off by a factor of 100 delays the crossover against Jordan until iterations 13–14. On a fourth-block projection gradient from a randomly initialized GPT-2, the ordering also changes with the bound. The shaded region covers 90% of 20 input batches. It measures variation of matrix approximation across batches. [Figure 3, §4.1](https://proceedings.iclr.cc/paper_files/paper/2026/file/df88b275bef31ac96c85f0c4013734fc-Paper-Conference.pdf#page=8)
- **Loss versus solver accuracy.** On GPT-2 Small with one billion tokens and decay 0.1, two or three steps lost to five or six. Extending to 30 steps or using the SVD brought no visible further validation improvement. The exact SVD roughly doubled median training step time. In Figures 8 and 10, retaining only directions above $10^{-3}\sigma_{\max}$ made the approximation look much better by five or six steps. Figure 9 deliberately keeps, deletes or reverses weak directions. Reversal barely matters at a $10^{-4}$ cutoff and hurts sharply at $10^{-2}$ (loss 4.884). Together these observations justify spending the short iteration budget where this task was sensitive. Figures 5 and 9 specify rate 0.05; the released scripts specify **0.005** for both. Figure 9 prints “bfloat32”; the released SVD casts to ordinary float32 and treats equality at the cutoff as retained. Exact run metadata resolving the rate mismatch is unavailable here. [Figures 5 and 9](https://proceedings.iclr.cc/paper_files/paper/2026/file/df88b275bef31ac96c85f0c4013734fc-Paper-Conference.pdf#page=10) · [Iteration sweep](https://github.com/modichirag/GPT-opt/blob/cf8f059c790a7351843cbf1e6b12a03910bd122a/sweeps/num_iters.sh) · [Cutoff sweep](https://github.com/modichirag/GPT-opt/blob/cf8f059c790a7351843cbf1e6b12a03910bd122a/sweeps/supression.sh)
- **Transfer to image classification.** With 50 epochs, constant rates, batch size 128 and three seeds, best validation accuracy on CIFAR-10 with ResNet-20 was 0.893 for Polar Express and 0.891 for Jordan. On CIFAR-100 with ResNet-110 it was 0.663 versus 0.665 for You. On the CIFAR-10 vision transformer (200 epochs, batch 512), Polar Express had favorable loss but accuracy 0.860; classical Newton–Schulz reached 0.874. Prediction accuracy and training loss can prefer different solvers. [Appendix H.3 and Figures 14–16](https://proceedings.iclr.cc/paper_files/paper/2026/file/df88b275bef31ac96c85f0c4013734fc-Paper-Conference.pdf#page=34)

The hidden size, data, loss and nominal matrix multiplications were matched within Muon comparisons, which makes a changed spectral response a plausible explanation. The benchmark variants also differ in normalization safety factors. More importantly, the conference supplement’s legacy configuration enables the shape multiplier only for Polar Express by default. For a fourfold expansion, this doubles its matrix rate, while for the reverse projection it halves it. The later Hydra sweep passes the same shape-scaling default to all three solvers. The archive does not map each plotted run to a complete configuration. A matched scalar rate alone cannot establish matched per-layer rates. [Conference supplement, optimizer factory and Large configuration](https://proceedings.iclr.cc/paper_files/paper/2026/file/df88b275bef31ac96c85f0c4013734fc-Supplemental-Conference.zip) · [Hydra sweep](https://github.com/modichirag/GPT-opt/blob/cf8f059c790a7351843cbf1e6b12a03910bd122a/sweeps/sweep1.sh)

The polynomials change both the overall step length and the relative weights of singular directions. To distinguish these effects, log the norm and cosine of competing updates on the *same* momentum matrices. Then compare ordinary runs against runs matched for per-matrix update norm, with the same peak-rate search budget, grouping, fallback, initialization, tokens and schedule. A gain that survives norm matching supports a direction effect. The original loss comparisons alone establish a recipe choice.

## Two optional changes for special matrix shapes

### Reuse the small Gram matrix on long rectangles

The direct path transposes to keep the work matrix wide. With short side $k$ and long side $b$, each stage needs two products costing order $bk^2$ and one costing order $k^3$. Appendix J collects many stages on the small side: write the current tall iterate as $XQ$, with $X$ fixed within a segment. Its Gram matrix is $Q^\top(X^\top X)Q$. Only the start and end of the segment touch the long rectangle with a matrix product. For an unshifted segment this is the same polynomial in exact arithmetic. A Gram matrix **shift** or altered coefficients change the finite-step output. [Appendix J, Algorithm 3](https://proceedings.iclr.cc/paper_files/paper/2026/file/df88b275bef31ac96c85f0c4013734fc-Paper-Conference.pdf#page=36)

Inputs are the original finite nonempty matrix $M$, conference table $H$, iteration count $T\ge1$, positive integer restart length $s$ and an evaluation profile. The training variant uses double precision, $s=3$, a first-segment shift of $10^{-3}$, and the extra scaling below. The release stores the transposed, wide representation of the tall derivation. In exact arithmetic its square multipliers are polynomials in the same Gram matrix and commute. The unshifted identity check starts from the same normalized matrix and uses the same triples as the direct iteration in common precision. Both forms return the original shape. The norm check followed by direct recomputation is a portable recovery choice. The release logs a warning and returns its result.

~~~text
gram_polar(M,H,T,s,profile):
    if profile == training_fast:
        X = cast_float64(M)
        denominator = 1.02*Frobenius_norm(X) + 1e-7
        coefficient_scale = 0.99; shift = 0.001
    else:                                      # identity check, common precision
        X = cast_to_comparison_precision(M)
        denominator = 1.01*Frobenius_norm(X) + 1e-7
        coefficient_scale = 1; shift = 0
    require finite positive denominator
    turned = rows(X) > columns(X)              # release stores the short side first
    if turned: X = transpose(X)
    X = X/denominator
    I = identity(rows(X))
    for first = 1, 1+s, ... up to T:
        Y = X @ transpose(X)
        if first == 1: Y = Y + shift*I
        Q = I
        for j = first to min(first+s-1,T):
            (a,b,c) = coefficient_scale * H[min(j,length(H))]
            R = transpose(Q) @ Y @ Q
            Q = Q @ (a*I + R @ (b*I + c*R))
        X = Q @ X                              # next segment starts here, with Q reset
        if any intermediate is nonfinite or Frobenius_norm(X) > 5*rows(X):
            return polar(M,H,T)                # discard the full candidate and restart
    return transpose(X) if turned else X
~~~

For two unshifted stages on a column $X$ with $X^\top X=y$, the segment first builds $Q_1=h_1(y)$ with $h_j(y)=a_j+b_jy+c_jy^2$. The second stage sees $Q_1^2y$ and returns $XQ_1h_2(Q_1^2y)$. A restart after the first step builds the same Gram matrix from $XQ_1$. Reusing $y$ unaltered for step two would compute a different polynomial. Appendix J describes normalization by $\|X\|_F+10^{-3}$; the training branch's additional stabilizers are shown above. The first shift offsets spurious negative eigenvalues. Restarts limit the growth of $Q$ on tiny singular directions. [Appendix J, pp. 36–37](https://proceedings.iclr.cc/paper_files/paper/2026/file/df88b275bef31ac96c85f0c4013734fc-Paper-Conference.pdf#page=36) · [FastApplyPolarExpress](https://github.com/modichirag/GPT-opt/blob/cf8f059c790a7351843cbf1e6b12a03910bd122a/gptopt/optim/polar_express.py#L44-L78)

For an uninterrupted segment of $s>1$ stages, Appendix J’s operation count favors the Gram form when $b/k>1.5s/(s-1)$. At $s=3$ that is an aspect ratio above 2.25. Check the final shorter segment separately and use direct evaluation for a single stage when minimizing these counted products. This analytical threshold ignores bandwidth and kernel overhead. The experiment’s dispatch below selects rectangular weights by shape; profile actual end-to-end time before using it as a performance rule.

### Give each attention head its own update

Head splitting changes the geometry. In a packed query/key/value projection of shape $3d\times d$, take each consecutive row block of height $d/h$ separately, for $h$ heads per projection. In the output projection of shape $d\times d$, each head occupies **columns**. Process the corresponding pieces and write them back before using the scaling for the original weight.

Inputs are $D$ from the matrix branch of the training caller, layer role, model width $d$, head count $h$ dividing $d$, and two switches. The callable replaces the line that calculates $P$ in that caller. The momentum buffer remains the original tensor. This portable policy uses the direct kernel on square pieces when acceleration is selected only for rectangular weights, as in the Appendix J.1 description. The pinned factory dispatches its fast function for every call when selected.

~~~text
attention_direction(D,role,d,h,split,fast,H,T):
    regions = [all rows and columns]
    if split and role == packed_query_key_value:
        require shape(D) == (3*d,d) and d divisible by h
        regions = [rows i*d/h through (i+1)*d/h exclusive, all columns
                   for i = 0,...,3*h-1]
    if split and role == attention_output:
        require shape(D) == (d,d) and d divisible by h
        regions = [all rows, columns i*d/h through (i+1)*d/h exclusive
                   for i = 0,...,h-1]
    for region in regions:
        piece = D[region]
        if fast and rows(piece) != columns(piece):
            P[region] = gram_polar(piece,H,T,3,training_fast)
        else: P[region] = polar(piece,H,T)
    return P                                   # original row and column order
~~~

For an output projection with top row $(1,1)$ and bottom row zero, the exact whole-matrix direction has top row $(1/\sqrt{2},1/\sqrt{2})$. Splitting its two columns gives $(1,1)$ instead. Independent normalization and singular axes change the step even with an exact polar solve. Appendix J.1 tested all four combinations on GPT-2 Small, one billion tokens, decay 0.1 and rates 0.003, 0.005 and 0.01. Best losses were 3.59 (whole/direct), 3.55 (split/direct), 3.60 (whole/Gram) and 3.56 (split/Gram). All twelve training runs took nearly the same time. Figure 18 separately shows almost a twofold *kernel* speedup at aspect ratio four and fivefold at 32 for six stages without a mid-course restart. Whole-step savings depend on the fraction of time the optimizer occupies. [Figure 18 and Appendix J.1](https://proceedings.iclr.cc/paper_files/paper/2026/file/df88b275bef31ac96c85f0c4013734fc-Paper-Conference.pdf#page=37) · [Head layout and restoration](https://github.com/modichirag/GPT-opt/blob/cf8f059c790a7351843cbf1e6b12a03910bd122a/gptopt/optim/muon.py#L247-L293)

### Exploit one separated leading singular value

Appendix I asks a different question. If a Frobenius-normalized matrix has one dominant singular value, a polynomial can overshoot in an interval containing **no** singular values. A unit vector $v$ gives a lower bound $z=\|Xv\|_2\le\sigma_1$. Because the squared singular values sum to one, all remaining values are at most $t=\sqrt{1-z^2}$. If $t<z$, an odd cubic $p$ satisfying $p(t)=p(z)=1$ boosts the tail while keeping the isolated value in its allowed range. In Figure 17 the spectrum was $\sigma_j=j^{-5}$ for a synthetic $32\times32$ matrix. It improved convergence counting its own application as a step. There is no GPT loss result for this initializer. [Appendix I, Eqs. 24–25 and Figure 17](https://proceedings.iclr.cc/paper_files/paper/2026/file/df88b275bef31ac96c85f0c4013734fc-Paper-Conference.pdf#page=35)

Inputs are one finite nonempty matrix $M$, ordered conference triples $H$, number $T$ of subsequent direct stages, a reproducible unit vector $v$ with length equal to the number of columns of $M$, power-iteration count $J\ge1$, and small positive margin $\delta$ (a portable choice, e.g. $10^{-6}$ in float64). This optional high-precision variant replaces the direct polar call in the same training caller for an experiment. It uses one power estimate for one outlier. The direct fallback restarts from the original matrix.

~~~text
gap_polar(M,H,T,v,J,delta):
    N = Frobenius_norm(cast_float64(M))
    if N == 0: return zeros_like(M)
    require finite positive N
    X = cast_float64(M)/N
    repeat J times:
        w = transpose(X) @ (X @ v)
        if norm2(w) == 0 or nonfinite(w,norm2(w)): return polar(M,H,T)
        v = w/norm2(w)
    z = norm2(X @ v)
    if not finite(z) or z <= 1/sqrt(2)+delta or z >= 1-delta:
        return polar(M,H,T)
    t = sqrt(1-z^2)
    (a,b) = solve_linear_system([[t,t^3],[z,z^3]], [1,1])
    if solve failed or coefficients are nonfinite: return polar(M,H,T)
    turned = rows(X) > columns(X)
    if turned: X = transpose(X)
    Z = a*X + b*((X @ transpose(X)) @ X)
    if nonfinite(Z): return polar(M,H,T)
    U = direct_stages(Z,H,T)                    # Z already has the intended scaling
    return transpose(U) if turned else U
~~~

For $X=\mathrm{diag}(0.8,0.6)$ and $v=(1,0)^\top$, $z=0.8$ and $t=0.6$. Both diagonal entries map to one, so the subsequent schedule receives the identity. A rank-one input with $z=1$ takes the fallback before the singular two-point solve. The $J$ power steps cost $J$ forward/transpose matrix-vector pairs. Computing $z$ on the **updated** vector takes one more forward product, for $2J+1$ matrix-vector products in total. Applying the cubic then takes two matrix-matrix products. For instance, with a starting vector proportional to $(1,1)$ in this diagonal example, one power step produces a vector proportional to $(0.64,0.36)$. The final norm must use that new vector. Conditioning degrades near either boundary. First compare its full cost with spending the same time on more direct stages.

## Moving the method to another training run

**Existing Muon run.** Keep the same model, optimizer groups, momentum convention, orientation, dimension multiplier, decoupled decay and fallback. Swap only the approximation and record its table. A saved checkpoint predicts identically immediately after this substitution. The next gradient is identical on the same batch and random state. The first subsequent matrix update can change, and later gradients then follow different weights. No new trainable parameters require symmetry-breaking initialization. A tied embedding must keep its shared storage and fallback state. For a cold switch from AdamW to Muon, preserve model weights and unchanged fallback moments, initialize new Muon buffers to zero, and record the transition. Historical second moments have no role in the polar update. Converting first moments would require matching the two accumulation and bias-correction conventions. Treat a cold switch as a separate experiment.

**Choose the effort that serves the task.** For a comparable GPT run, use the conference table with five stages and the existing Muon peak rate and schedule for the first comparison. Use the rates above only with matching shape scaling, token budget and fallback. Then give both solvers the same local search, for example half, equal and twice the incumbent peak rate with matched seeds and token order. Keep duration, decay and any ramp fixed at first. If early losses spike with finite directions and much larger update-to-weight ratios, try a lower peak or a short ramp as a separately matched retune. If both runs are still improving at the endpoint, compare longer at a common budget. Track validation loss at matching tokens and wall time, per-group update norms and end-to-end step time. Better spectral accuracy buys little when held-out loss is flat from five to six steps. Increasing $T$ or changing $\ell$ becomes more interesting when sampled momenta miss task-relevant singular directions. Compare against a higher-precision rank-aware SVD on a small sample. At deficient rank use the support projector when checking orthogonality. A comparison to a full identity would show an irreducible false error.

**Resources and unsuitable inputs.** The solver receives one whole dense matrix or a declared block. A matrix-shaped slice from a tensor-sharded layer generally has different singular vectors from the full layer. Gather the logical gradient, use a mathematically equivalent distributed product, or explicitly evaluate blockwise Muon as a different optimizer. A scalar bias, sparse lookup row and embedding whose meaning comes from its index lack the hidden linear map assumed by this recipe. The fallback keeps these parameters trainable. Forward, backward, validation and inference retain the original model's costs at a fixed shape and batch. The optimizer stores one momentum matrix per eligible weight, two moments and a step counter per fallback tensor, and a small shared table. The direct solver needs order $bk+k^2$ work space per active matrix, in addition to gradients and weights. Staging an entire candidate update for rollback can require another model-sized allocation. Measure memory for the chosen concurrency and precision. The paper supplies no peak-memory measurement for the direct kernel. Inference serves the updated model's logits without optimizer state.

No implementation or training run was executed for this study.
