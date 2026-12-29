# Learning Fast Approximations of Sparse Coding

Karol Gregor and Yann LeCun, International Conference on Machine Learning, 2010. When can a learned sequence of shrinkage steps replace a sparse inference solver?

## Conclusion and scope

When many inputs share the same dictionary and inference must finish on a fixed budget, train an encoder to imitate accurate solutions on representative inputs. Its first layer proposes coefficients. Feedback lets a coefficient that already explains the input change its competitors. On normalized natural-image patches with 400 dictionary columns, the paper reports that one learned feedback step matched the code error of 35 accelerated solver iterations. The steps have different costs. On handwritten digits, cheaper codes yielded useful classification features, with a remaining accuracy gap to converged inference. A new dictionary, penalty, distribution or target accuracy changes the decision. [Paper, §4, Figure 3 and Tables 1–3](https://icml.cc/Conferences/2010/papers/449.pdf)

## What changed

A dictionary $D$ has $m$ columns called atoms. For an observation $x$ of length $n$, the coefficients $z$ reconstruct $x$ as $Dz$. A positive penalty $\alpha$ encourages zeros. The teacher minimizes

$$
E_x(z)=\tfrac12\lVert Dz-x\rVert_2^2+\alpha\lVert z\rVert_1.
$$

The iterative shrinkage-thresholding algorithm (ISTA) takes a gradient step on reconstruction and moves each resulting coefficient toward zero. Its fast variant (FISTA) also uses momentum. Greedy coordinate descent instead chooses the coefficient whose proposed value changes most and recomputes the affected correlations. Predictive sparse decomposition already used a learned, one-pass encoder. Its original predictor applies a biased linear map, a hyperbolic tangent and a learned gain. It has no route from one predicted coefficient back to another. [Daubechies et al., iterative thresholding](https://arxiv.org/abs/math/0307152) · [Beck and Teboulle, accelerated shrinkage](https://epubs.siam.org/doi/10.1137/080716542) · [Li and Osher, §§2.1–2.3](https://ww3.math.ucla.edu/camreport/cam09-17.pdf) · [Kavukcuoglu et al., 2008 technical report, §2, Eq. 3](https://arxiv.org/html/1010.3467)

Gregor and LeCun learned the input filter, feedback matrix and thresholds of two finite predictors against a fixed teacher. Learned ISTA (LISTA) updates the whole code in parallel. Learned coordinate descent (LCoD) propagates just one selected column of the feedback matrix per update. Both share parameters across their repeated steps. The paper also compares pointwise nonlinearities, sparse feedback and low-rank feedback. Dictionary fitting and the downstream classifier supply training targets and a use for the codes, respectively. They are inherited parts of the experiment. The basic encoder has no momentum, despite the comparison with FISTA and the wording of the conclusion. [Paper, §§2–4, Algorithms 1–6](https://icml.cc/Conferences/2010/papers/449.pdf)

## What the figures and experiments establish

- **Figure 1.** The upper loop feeds a code back through $S$. Below, one input projection fans out to every addition. Three feedback matrices and four shrinkages are drawn. Following Algorithms 1 and 3 and Eqs. 2–3, add $Sz$ with $S=I-D^\top D/L$ for ISTA. Using the caption’s unscaled subtractive shorthand as the recurrence loses the identity contribution and the step size. The diagram’s lower input-box lettering is also inconsistent with the input encoder defined in Algorithm 3.
- **Figure 2 and Table 1.** Plain tanh crosses the origin steeply. Double tanh has a flatter center and shrinkage has an exactly zero interval. The plot shows function shapes. The paper also fitted Gaussian radial basis functions and piecewise-linear curves. Both fits gave a shape close to softened shrinkage, with little additional gain. At 100 and 400 units, respectively, published squared code errors were 8.6 and 10.7 with plain tanh, 3.33 and 4.62 with double tanh, and 3.29 and 4.82 with shrinkage. A pointwise change already explains part of the gain over earlier predictors.
- **Figures 3–5.** The horizontal axes are iteration count (3 and 5) or fraction of feedback work retained (4). The vertical axes are code error. Read labeled ticks on the nonlinear scales. Red and blue distinguish 100 and 400 atoms in Figures 3 and 5. Crosses are conventional solvers, filled circles learned encoders, and open circles in Figure 5 mark solver-based initialization at high counts. Figure 3’s single learned feedback step matched 18 FISTA iterations for 100 atoms and 35 for 400, according to the caption. Figure 4’s removal points generally sit below the low-rank points at comparable operation fractions. In Figure 5 the text gives five learned updates versus about 100 conventional ones at a comparable early error. At high counts randomly initialized LCoD lost to ordinary coordinate descent. Initializing from its prescribed solver matrices improved this regime. Continuing either learned encoder beyond its training depth has no convergence guarantee. The figures show neither measured latency distributions nor uncertainty bars. [Paper, pp. 2, 4, 6–7](https://icml.cc/Conferences/2010/papers/449.pdf)

The patch study used $10\times10$ Berkeley image patches, subtracted their means, scaled their variance, discarded low-contrast patches and used $\alpha=0.5$. Table 1’s code errors for LISTA at one and seven feedback steps are 1.50 and 0.52 (100 atoms), and 2.45 and 1.62 (400). The targets are converged coordinate-descent codes. The loss measures agreement with the teacher’s coefficient choices. Multiple optimal codes can reconstruct the same signal, for example when the dictionary repeats an atom. Record the sparse objective and reconstruction error alongside coefficient error to catch this distinction. [Paper, §4, Table 1](https://icml.cc/Conferences/2010/papers/449.pdf)

For recognition, the authors trained a logistic classifier on the extracted codes for the Modified National Institute of Standards and Technology (MNIST) digit dataset. Each whole image produced 784 coefficients. The patch version concatenated 25 ordered 256-coefficient codes from $16\times16$ crops at stride three. At ten LCoD updates, test errors were 2.32% and 1.42% respectively, compared with 2.15% and 1.33% for converged conventional features. The tables include conventional short inference, and a control that also shortened inference while fitting the dictionary. The test errors need not decrease monotonically with the number of updates. The normalized times use assumptions about an optimized input projection relative to the coordinate search. Classification gains from jointly training a recognition system through this encoder were not established by these comparisons. [Paper, §4, Tables 2–3 and footnote 1](https://icml.cc/Conferences/2010/papers/449.pdf)

## Implement the dictionary, teacher and predictors

These blocks reconstruct the paper in column-vector notation. Each observation has its own state. Training loss is half the sum of squared coefficient errors, averaged over observations if batched. Named iteration counts in the two original algorithms differ, so use the number of feedback operations $R$ here. Analytical examples below use one-based indexing.

```text
Definitions for every block: D[n,m] has finite unit-norm columns. x[n] and code z[m]
are columns; m,n >= 1. E[m,n], S[m,m], t[m] are the encoder's input map, feedback
and nonnegative thresholds. Transpose is ^T, * is scalar or elementwise multiplication,
@ is matrix multiplication. Outer products explicitly use a column times a row.
soft(v,t) = sign(v) * max(abs(v)-t, 0), coordinatewise; sign(0)=0.
active(v,t) = 1 if abs(v)>t, otherwise 0, coordinatewise (zero derivative at equality).
first_max(v) selects a maximum in the original atom priority order (lowest original index).
Keep these unique priorities with their atoms if storage order changes. All tapes are snapshots.
L > largest_eigenvalue(D^T @ D); alpha>0. No batch, time or coordinate axis is averaged
inside soft. All indices, columns and tie decisions refer to the same atom ordering.
```

### Build reliable supervision

With unit columns, the coordinatewise proposals vector is $h_\alpha(z+D^\top(x-Dz))$. Changing coordinate $k$ by $d$ changes its input by column $k$ of $I-D^\top D$ times $d$. This is why the teacher can update a cached vector in linear time per selection. The paper stops on a change threshold and applies a final shrinkage. The explicit tolerance check on the returned vector, finite cap and failure branch below are portable safeguards. Choose accuracy sufficiently tight that further solving changes validation code error less than the differences under study. [Paper, §1.1, §2.2, Algorithm 2 and §4](https://icml.cc/Conferences/2010/papers/449.pdf)

```text
teacher(D, x, alpha, start, tol, cap):          # tol>0; cap>=0 coordinate updates
    z = copy(start)                            # zero for the paper's targets
    H = I - D^T @ D                            # reuse only while D is identical
    b = z + D^T @ (x - D @ z)
    for count = 0 .. cap:
        q = soft(b, alpha); k = first_max(abs(q-z))
        if abs(q[k]-z[k]) <= tol:
            r = q + D^T @ (x-D @ q)
            if max(abs(soft(r,alpha)-q)) <= tol: return (q, true)
        if count == cap: return (none, false)
        d = q[k]-z[k]; b = b + H[:,k]*d; z[k] = q[k]

fit_dictionary(D, examples, alpha, tol, cap):   # finite stream and preset rate schedule
    step = 1
    for x in examples:
        u, ok = teacher(D,x,alpha,zeros(m),tol,cap)
        if not ok: continue                     # log failure, retain D and step counter
        V = D - rate(step) * ((D @ u-x) @ u^T)  # u held fixed; rate decays ~1/step
        if V nonfinite or any column norm is zero or nonfinite: continue
        next_D = V divided columnwise by its column norms
        if next_D finite: D = next_D; step = step+1   # step starts at 1
    return D
D = fit_dictionary(unit_column_initial_D, dictionary_examples, alpha, tol, cap)
freeze D; use this exact D and alpha for subsequent teacher calls and decoding
```

For $D=I$, $x=(2,1)$, $\alpha=1$ and a zero start, only the first proposed coefficient moves. Its new value is 1. At that point the proposed vector equals the committed code $(1,0)$ and passes the residual check. The dictionary gradient has first column $(-1,-1)$ and zero second column. At rate $a>0$ the new first column is $(1+a,a)$ divided by its length, and the second remains $(0,1)$. Labels generated with the old dictionary can no longer be reused. With duplicate unit columns, the deterministic tie rule picks one of several valid codes. Keep it fixed across splits. Coordinate ties in a trained finite encoder can even separate two different branch outputs.

### Predict and backpropagate

During training, each block saves the state its reverse pass needs. Deployment can discard that tape. For a solver-based initialization copy independent trainable arrays from $(D^\top/L,I-D^\top D/L,\alpha\mathbf1/L)$ for LISTA or $(D^\top,I-D^\top D,\alpha\mathbf1)$ for LCoD. Keeping those arrays fixed recovers the corresponding truncated solver with the same readout convention. Training permits them to depart from the dictionary formulas. Across recurrence steps each array remains one shared parameter. In Algorithm 3, $R=T$ counts feedback additions after the first shrinkage. Algorithm 5 does $R=T-1$ selected updates and then one full shrinkage. Both give the one-pass encoder at $R=0$. [Paper, §§3.2–3.4, Algorithms 3–6](https://icml.cc/Conferences/2010/papers/449.pdf)

```text
predict(kind, E,S,t, x,R):                      # R>=0; kind = LISTA or LCoD
    b = E @ x; tape = empty list
    if kind == LISTA:
        z = soft(b,t)
        repeat R times:
            c = b + S @ z; append (c,z) to tape; z = soft(c,t)
        return z, (b,tape)
    z = zeros(m)
    repeat R times:
        q = soft(b,t); k = first_max(abs(q-z)); d = q[k]-z[k]
        append (k,b[k],d) to tape
        b = b + S[:,k]*d; z[k] = q[k]
    return soft(b,t), (b,tape)                  # full readout, even for R=0

reverse(kind,E,S,t,x,output_gradient,cache):
    b,tape = cache; dS = zeros_like(S); dt = zeros_like(t)
    if kind == LISTA:
        g = output_gradient; db = zeros(m)
        for (c,previous_z) in reversed(tape):
            a = active(c,t)*g; dt -= sign(c)*a; db += a
            dS += a @ previous_z^T; g = S^T @ a
        a = active(b,t)*g; db += a; dt -= sign(b)*a
    else:
        db = active(b,t)*output_gradient; dt -= sign(b)*db; dz = zeros(m)
        for (k,old_bk,d) in reversed(tape):      # hold the selected branch fixed
            de = dot(db,S[:,k]); dS[:,k] += db*d
            a = active(old_bk,t[k])*(dz[k]+de)
            db[k] += a; dt[k] -= sign(old_bk)*a; dz[k] = -de
    return db @ x^T, dS, dt, E^T @ db           # gradients for E, S, t and input x

train_one(kind, E,S,t, D,x,alpha,R,tol,cap,step):
    target, ok = teacher(D,x,alpha,zeros(m),tol,cap)
    if not ok: return E,S,t,step,unavailable
    z, cache = predict(kind,E,S,t,x,R)
    loss = 0.5 * sum_over_coordinates((z-target)^2)
    dE,dS,dt,dx = reverse(kind,E,S,t,x,z-target,cache)
    e1 = E-rate(step)*dE; s1 = S-rate(step)*dS; raw_t = t-rate(step)*dt; t1 = max(0,raw_t)
    if loss, any gradient, any raw update or any candidate is nonfinite: return E,S,t,step,unavailable
    return e1,s1,t1,step+1,loss
if kind == LISTA: E,S,t = copy(D^T/L), copy(I-D^T @ D/L), (alpha/L)*ones(m)
else:             E,S,t = copy(D^T),   copy(I-D^T @ D),   alpha*ones(m)
step = 1                           # fresh run; supply eta0,c>0 and rate=eta0/(1+c*(step-1))
# To continue a run, restore its dictionary, parameters, successful step and stream position.
for x in training_stream: E,S,t,step,loss = train_one(kind,E,S,t,D,x,alpha,R,tol,cap,step)
for x in deployment_stream:
    z,_ = predict(kind,E,S,t,x,R); deliver code z and reconstruction D @ z
```

The threshold projection is an implementation choice. Eq. 6 uses single-example stochastic gradient descent and a rate decaying as $1/j$. A finite schedule can use a positive initial rate divided by $1+cj$ with $c>0$. Record rates, example order, successful-update count, fitted dictionary, penalty and encoder parameters when resuming. The original patch samples have no gradient consumer upstream. The returned input gradient is available if the encoder is deliberately inserted into a differentiable host. Never backpropagate through the reference codes in this objective. A batch mean divides the summed parameter gradients by the number of valid examples, skips an empty batch, and makes one optimizer update. The resulting training trajectory differs from successive online updates.

**Checking the output gradients.** For scalar $D=1$, $x=3$, $\alpha=1$, the target is 2. With $E=1/2$, $S=1/2$, $t=1/2$ and one LISTA feedback, the first code is 1 and the second is 1.5. The loss is 0.125. The two uses of shrinkage give $dt=0.75$, the reused drive gives $dE=-2.25$, and $dS=-0.5$. All three parameters can move on this update. With the same input and $R=0$ in LCoD, the output is 1, its error derivative is $-1$, $dt=1$, $dE=-3$ and $dS=0$. Algorithm 6 in print gives the final input derivative but omits initialization of the final shrinkage’s threshold derivative. Dropping it would give zero threshold learning in this case. The complete chain rule above includes it. [Paper, p. 6, Algorithm 6 compared with Algorithm 5 on p. 5](https://icml.cc/Conferences/2010/papers/449.pdf)

For a coordinate example, let $E=D=I$, $x=(3,2)$, $\alpha=1$, $t=(1,1)$ and let the learned $S$ have first column $(0,-1/4)$ and second column zero. One selected update commits $(2,0)$, shifts the drive to $(3,1.5)$ and returns $(2,0.5)$. The teacher gives $(2,1)$. Thus the second row of the first feedback column has gradient $(-0.5)\times2=-1$. Returning the committed vector would lose this training signal. For a tie with $b=(2,2)$, $t=(1,1)$ and off-diagonal feedbacks of $-0.5$ with zero diagonal, choosing the first or second coordinate yields $(1,0.5)$ or $(0.5,1)$ after one update. Near a switch the branch derivative is usable away from the tie. The selection can be discontinuous at the tie, despite §3.4’s continuity language. A fixed choice makes its handling reproducible and does not define a unique derivative there.

## Budget, alternatives and adaptations

Dense LISTA pays $O(mn)$ for the first projection and $O(Rm^2)$ for feedback. Its tied parameters occupy $O(mn+m^2)$ and training activations use $O((R+1)m)$ per example. With $k$ active entries, a code-sparse multiply can cost $O(mk)$ per step on suitable hardware. LCoD pays $O(mn+Rm)$ forward because searching all entries and adding one column both take $O(m)$. Its compact training tape costs $O(m+R)$ beyond the weights, gradients and input. Backward uses one selected column per update, but zeroing dense gradients and stepping a dense optimizer can still take $O(mn+m^2)$. A factorized conventional ISTA or FISTA iteration costs $O(mn)$ without a stored dense Gram matrix. Forming the dense Gram matrix costs $O(nm^2)$ and takes $O(m^2)$ space. It can be reused across labels after freezing $D$. Rebuilding it after every dictionary update can dominate fitting. A Gram-free teacher can instead form $e_k-D^\top D_{:,k}$ on demand in $O(nm)$ work per selected coordinate, where $e_k$ is the unit vector for atom $k$. Accurate targets, dictionary fitting, storage or regeneration of targets, validation, and training time must enter a deployment comparison. Benchmark single samples and batches including the initial projection, serial selection and synchronization. [Paper, §§2.1–2.2, 3.3–3.4, 4](https://icml.cc/Conferences/2010/papers/449.pdf)

**Cheaper feedback, as tested in the paper.** Rank entries of the paper’s prescribed reference matrix $I-D^\top D$ by absolute magnitude and keep a fixed fraction, or parameterize $S=U_1^\top U_2$ with $q$ rows per factor and normalized rows of $U_1$. The latter needs about $2qm$ multiply-adds per feedback. Figure 4 tests both after training. The ranking matrix specified in §4 differs from the scaled LISTA initialization in Eq. 3, including on the diagonal. For a trained dense model, masking or reducing its rank generally changes its first prediction. Measure the immediate loss before comparing retuned models. A deterministic implementation of the masking experiment follows. [Paper, §4, Figure 4](https://icml.cc/Conferences/2010/papers/449.pdf)

```text
mask_feedback(D,old_S,K):                  # 0<=K<=m*m, including diagonal entries
    A = I-D^T @ D
    order = all (i,j) sorted by (-abs(A[i,j]),original_priority[i],original_priority[j])
    M = zeros(m,m); for (i,j) in first K entries: M[i,j]=1
    return M, M*old_S
M,S = mask_feedback(D,S,K); keep M fixed; step=1       # fresh refit of a supplied encoder
# To resume this refit, restore M, all parameters, counter, rates and stream position instead.
for each (x,target) with a validated frozen teacher target:
    z,cache = predict(LISTA,E,S,t,x,R); dE,dS,dt,_ = reverse(LISTA,E,S,t,x,z-target,cache)
    raw_e=E-rate(step)*dE; raw_s=S-rate(step)*(M*dS); raw_t=t-rate(step)*dt
    if gradients and raw updates finite: E,S,t=raw_e,M*raw_s,max(0,raw_t); step += 1
z,_ = predict(LISTA,E,S,t,query,R); deliver D @ z
```

With $D=I$, all reference scores tie. In a two-atom model $K=1$ keeps position $(1,1)$ by this specified ordering, so a previously active off-diagonal weight contributes neither to the first output nor to its next update. This is a poor ranking when ties dominate. At equal density compare learned versus fixed weights and magnitude versus random or diagonal masks. Match the sparse kernel and include its indices in the memory total. A dense matrix multiplied by zeros supplies an arithmetic ablation but cannot substantiate a deployment speedup. For low rank, count both factors and their row-normalization work. The additional tied-factor experiment specifies a transpose that conflicts with the declared shapes. The two independent factors have compatible shapes.

A portable low-rank conversion starts from a truncated singular value decomposition of a trained dense $S$. It gives the closest rank-$q$ matrix in Frobenius norm, which need not minimize prediction error. To implement the factorized model, substitute these operations for the dense feedback in LISTA. This conversion and normalized-gradient update specify a reproducible choice. The paper only identifies the factor shapes and the row constraint.

```text
# 1<=q<=m; P diag(sigma) Q^T is a singular value decomposition of the old S, descending.
# Use one-based inclusive slices. Save the chosen factors when singular values tie.
U1=P[:,1:q]^T; U2=diag(sigma[1:q]) @ Q[:,1:q]^T; copy old E,t; step=1
factor_predict(E,U1,U2,t,x,R):
    b=E @ x; z=soft(b,t); tape=[]
    repeat R times:
        h=U2 @ z; c=b+U1^T @ h; append (h,c,z) to tape; z=soft(c,t)
    return z,b,tape
for each validated (x,target):
    z,b,tape=factor_predict(E,U1,U2,t,x,R); g=z-target
    initialize dU1,dU2,dt,db to zero with the shapes of U1,U2,t,b
    for (h,c,previous_z) in reversed(tape):
        a=active(c,t)*g; db+=a; dt-=sign(c)*a; dh=U1 @ a
        dU1+=h @ a^T; dU2+=dh @ previous_z^T; g=U2^T @ dh
    a=active(b,t)*g; db+=a; dt-=sign(b)*a; dE=db @ x^T
    V1=U1-rate(step)*dU1; V2=U2-rate(step)*dU2
    E1=E-rate(step)*dE; raw_t=t-rate(step)*dt
    if any gradient, raw update or candidate nonfinite: continue
    if any row norm of V1 zero or nonfinite: continue
    V1=V1 divided rowwise by its row norms
    if V1 finite: E,U1,U2,t=E1,V1,V2,max(0,raw_t); step+=1
z,_,_=factor_predict(E,U1,U2,t,query,R); deliver z and D @ z
```

For $S=\operatorname{diag}(2,1)$ and $q=1$, the conversion keeps the first axis. With previous code $(0,1)$, the dense feedback is $(0,1)$ and its rank-one replacement is zero. If the gradient arriving at the feedback output is $(1,0)$, the retained second factor receives $(0,1)$ while the first factor receives zero. The second input coordinate can influence later predictions once that update is applied. At full rank the product preserves the dense forward map initially, but updates of the factors define a different optimization trajectory. Both forward and backward use $O(qm)$ feedback work per repeat. Compare against masking at matching inference cost, identical teacher labels and equal retuning budgets.

**A proposed correction when the penalized sparse objective matters.** Start with an already trained encoder and append one genuine dictionary-based ISTA step before decoding. A scalar gate interpolates between the old code and the corrected code. This is a bounded extension of the authors’ suggestion to initialize a solver with a learned estimate. Both endpoints use exactly the old atom ordering, preprocessing and penalty. The gate at zero preserves old outputs and requires no new labels. Fitting it against coefficient error still needs teacher targets. The underlying dictionary and copied encoder remain frozen throughout this comparison. The analytic correction itself is never trained. [Paper, conclusion](https://icml.cc/Conferences/2010/papers/449.pdf)

```text
hybrid(x,g):                              # copy frozen E,S,t,kind,R,D,alpha; g in [0,1]
    z,_ = predict(kind,E,S,t,x,R)
    u = soft(z + D^T @ (x-D @ z)/L, alpha/L)
    return z + g*(u-z), z, u
initialize g=0, new scalar update counter=1; retain the original encoder checkpoint
for each finite validated (x,target):
    y,z,u = hybrid(x,g); dg = dot(y-target,u-z); raw = g-gate_rate(step)*dg
    if dg and raw finite: g=clip(raw,0,1); step += 1
for (x,request) in deployment_stream:        # mode: fixed_budget, fixed_point, or teacher_reference
    if request == teacher_reference:
        y,ok = teacher(D,x,alpha,zeros(m),tol,cap)    # same reference settings and atom priorities
    else:
        y,_,_ = hybrid(x,g); ok=true
        if request == fixed_point: y,ok = teacher(D,x,alpha,y,tol,cap)
    if ok: deliver y and D @ y
    else: report unavailable
```

For scalar $D=1$, $x=3$, $\alpha=1$, $L=2$, suppose the frozen encoder returns 1 and the teacher returns 2. The correction proposes 1.5. At conversion $y=1$, $dg=-0.5$, so a gate rate of 0.2 yields $g=0.1$ and the next output for this input is 1.05. No old weight moves. For every gate in $[0,1]$, convexity and the ISTA descent bound give $E_x(y)\le E_x(z)$ in exact arithmetic. The reconstruction term alone may rise. For example, with $D=1$, $x=z=2$, $\alpha=1$ and $L=2$, a full correction returns 1.5. Squared reconstruction error rises from 0 to 0.25 while the penalized objective falls from 2 to 1.625. Measure each quantity the task requires, including classifier performance or agreement with a particular teacher. A shared scalar can stay at zero when the proposed coefficient movement poorly matches targets. Unit errors, a stale dictionary norm bound or a changed preprocessing scale invalidate the comparison. Reject the extension if it loses to a fixed full correction, unchanged encoder, one more learned step or a directly warm-started solver at comparable latency and target accuracy.

The teacher checks the size of a fixed-point update at the code it returns. A small update gives no general numerical bound on the objective gap or the distance to a particular minimizer. For duplicate unit atoms $D=[1,1]$, $x=2$ and $\alpha=0.5$, a warm start $(0,1.5)$ passes with zero residual, while the zero-start reference returns $(1.5,0)$. The squared difference is 4.5. Use the cold reference branch, preserving tolerance, initialization, tie rule and arithmetic when reference coefficients are required. Its cost includes the cold solve.

This tail adds two dictionary multiplications per example and one learned scalar. An inference implementation can skip both when the deployed gate is exactly zero. Training must evaluate both to obtain its first gate gradient. For this frozen scalar and squared loss, the batch curvature is the mean of $\lVert u-z\rVert^2$. If positive, a full-batch rate up to its reciprocal is a conservative starting point. With all displacements zero keep the old encoder. For noisy online updates, shorten the peak rate if projections bounce between endpoints. Record the number of effective examples and selection metric. Compare conversion before training, an identical fixed training budget, then equal-budget retuning of rate and duration. A scalar fit needs no encoder warmup or weight decay. For the full trainable encoder, choose initial rate using finite update sizes and held-out early code error. Compare solver and random starts under the same search budget, length and decay. Report failure rates and distributions for dense, highly correlated and low-contrast inputs as well as means.

**Scope across tasks.** Digit classification is a measured transfer of learned feature extraction. A fixed, calibrated sensing matrix with many similarly distributed measurements could reuse the architecture and refit it on correctly paired targets. Under a permutation of the atom order, transport coefficient labels, input-filter rows, feedback rows and columns, thresholds and dictionary columns together. Transport the teacher and LCoD tie priorities and both axes of the fixed mask. A rebuilt mask needs the original row and column priorities for tied scores. Otherwise the first-index rule can change the selected physical atom, as in the two-way tie above. Under an unknown per-sample dictionary, identical measurements can require different codes. An encoder of $x$ alone cannot identify which code is intended. If the application needs exact feasibility or a tolerance certificate, explicitly verify its criterion after refinement. A training-depth prediction alone supplies no certificate. The fixed-point branch promises only its stated residual.

## Why learning can help and what would distinguish explanations

A learned encoder can use correlations among likely active atoms to suppress competing explanations early. It can also fit preprocessing, the coefficient distribution, or the teacher’s tie conventions. Added parameters, greater compute and better initialization can all reduce early code error. Compare fixed solver matrices, learned input and thresholds alone, and learned dense feedback at the same number of shrinkages. Also compare learned diagonal and full feedback with shared input and threshold budgets, matching actual per-query compute or a capacity-matched feedforward baseline in separate comparisons. Run all on the same fixed dictionary and evaluation examples, stratify by active-atom correlation, and repeat with the test distribution shifted. Choose between methods on the measured accuracy–latency curve. A bare iteration count cannot resolve this choice.

Moreau and Bruna show how certain dictionaries admit a change of coordinates that nearly diagonalizes their Gram matrix without greatly distorting the sparsity penalty. Their analysis and constructed difficult dictionary predict that acceleration can depend strongly on dictionary geometry. Chen et al. later coupled feedback to the input matrix and dictionary, and studied support selection under assumptions about sparse signals and noise. Liu et al.’s analytic LISTA precomputes a matrix from the known dictionary and learns steps and thresholds, reducing the demand for fitted matrix weights. Their recovery target and assumptions differ from imitating a penalized sparse-code teacher. These are meaningful controls for parameter count and operator structure. None supplies a convergence result for the unrestricted 2010 weights. [Moreau and Bruna, §§2–3, especially §3.2](https://arxiv.org/pdf/1609.00285) · [Chen et al., §2, Eqs. 9–10](https://arxiv.org/pdf/1808.10038) · [Liu et al., §2, Eqs. 15–16](https://par.nsf.gov/servlets/purl/10191388.pdf)

## Sources and review

The supplied eight-page PDF matches the conference copy byte for byte. The conference and authors’ project listings did not identify a separate supplement or attributable 2010 code release. The reverse passes above follow the displayed forward equations, including the documented correction. The later ALISTA authors’ repository shares input weights, optionally shares feedback, and creates layer-specific thresholds in its LISTA baseline. Its separate ALISTA implementation applies an analytic matrix to a measurement residual, then uses its support-selection shrinkage. These details belong to the later implementation. Training data splits, precise teacher tolerance, platform timings and the original full training configuration limit reproduction. [2010 conference record](https://icml.cc/Conferences/2010/abstracts.html#449) · [Authors’ project listing](https://cs.nyu.edu/~yann/research/sparse/index.html) · [Later LISTA baseline, lines 66–115](https://github.com/uclaopt/alista/blob/fe6569ada02a247c862e8da1825a63f0fc916e16/models/LISTA.py#L66-L115) · [ALISTA, lines 57–105](https://github.com/uclaopt/alista/blob/fe6569ada02a247c862e8da1825a63f0fc916e16/models/ALISTA.py#L57-L105)

All examples are hand calculations. No model was run or benchmark reproduced.
