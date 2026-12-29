# ConFIG for training with competing losses

## When to use it

A network can match a differential equation closely and still predict the wrong solution because it misses the initial state. When the equation gradient dominates the sum, measure what a proposed step does to each condition. **Conflict-Free Inverse Gradients (ConFIG)** first chooses a direction with equal projections onto the unit gradients, when that system has a solution. It then projects the ordinary sum onto this direction. The result can be much shorter when losses disagree.

Start with the full method on a few well-defined losses that share parameters. Keep a sum baseline with the same grouping. Try the alternating momentum version (M-ConFIG) if separate derivatives dominate elapsed time. It trades fresh information for speed. A positive dot product with a stored average says little about a missing current gradient. Even with fresh gradients, **test the step that will actually be subtracted** if simultaneous local descent matters. Adaptive moment estimation (Adam) can reverse an individual sign after aggregation. At prediction time only the trained network is needed.

This study covers the [2025 conference paper by Qiang Liu, Mengyu Chu and Nils Thuerey](https://proceedings.iclr.cc/paper_files/paper/2025/file/94e85561a342de88b559b72c9b29f638-Paper-Conference.pdf) and [official code at revision 9486243](https://github.com/tum-pbs/ConFIG/blob/94862437f451f175673bce9c85f3e14bd9182c21/README.md). The examples below are analytical. The portable algorithms add checks and make ambiguous choices explicit. I did not run the authors' software or train a model.

## What the construction changes

For loss $L_i$ write $g_i=\nabla_\theta L_i$ on the same $p$ parameters. A step $\theta'=\theta-\eta d$ changes the loss to first order by $-\eta g_i^\top d$. A positive dot product predicts local improvement for a small positive rate $\eta$. Finite steps, resampling, different parameters and changes to persistent model statistics can all change that conclusion.

[Gradient normalization (GradNorm)](gradnorm-2018-adaptive-loss-balancing.md) learns scalar coefficients from measures of magnitude and training progress. [Projecting conflicting gradients (PCGrad)](https://proceedings.neurips.cc/paper_files/paper/2020/file/3fe78a8acf5fda99de95303940a2420c-Paper.pdf#page=4) instead edits each gradient against original peer gradients in random order, removing the component along a peer only for a negative dot product. A later edit can undo an earlier one. The [released comparison](https://github.com/tum-pbs/ConFIG/blob/94862437f451f175673bce9c85f3e14bd9182c21/conflictfree/grad_operator.py#L290-L380) uses fixed order. [Impartial multi-task learning with gradient balancing (IMTL-G)](https://openreview.net/pdf?id=IMPnRXEWpvr#page=4) chooses an affine combination of original gradients, with coefficients summing to one, that projects equally on the unit gradients. Its Algorithm 1 computes the coefficients from shared features after loss scaling. The ConFIG comparison uses parameter gradients for the same trainable block throughout. For example, two unit coordinate gradients in feature space receive equal affine weights. A diagonal feature Jacobian with entries 10 and 1 maps their average to $(5,0.5)$. Solving directly on the parameter gradients $(10,0)$ and $(0,1)$ instead yields $(10/11,10/11)$. Even equal projections can have the wrong sign.

[Sections 3.1–3.2](https://proceedings.iclr.cc/paper_files/paper/2025/file/94e85561a342de88b559b72c9b29f638-Paper-Conference.pdf#page=3) combine a **positive target**, a minimum-norm solve and an adaptive length. Put the unit gradients in the rows of $A\in\mathbb R^{m\times p}$ for $m$ objectives and let $w$ contain the desired positive projection ratios. With the Moore–Penrose pseudoinverse, compute

$$
z=A^\dagger w,\qquad u=\frac{z}{\|z\|_2},\qquad
s=\sum_i g_i^\top u,\qquad h=su.
$$

For an exact solution, $g_i^\top h=s\|g_i\|_2 w_i/\|z\|_2$. Every term is positive. Equal $w_i$ equalize the projections of $h$ onto **unit** gradients. Raw slopes are proportional to the gradient norms. The claim of equal dot products in the repository overview fails with unequal norms. Section 3.1's additive normalization constant also perturbs exact equalities. The derivations and guarded implementation here use true units. Scaling one loss positively can preserve the direction while changing $s$, and Adam then sees a different history.

With two noncollinear unit vectors $a,b$ and $c=a^\top b$, the perpendicular remainders $a-cb$ and $b-ca$ both have length $r=\sqrt{1-c^2}$. Their normalized sum is proportional to $a+b$. More generally the weighted sum of the two **unnormalized** unit-input remainders divided by $r^2$ solves $Az=w$ and is in the row span, hence is the minimum-norm solution. For equal targets the resulting update is

$$
h=\frac{\|g_1\|_2+\|g_2\|_2}{2}(a+b).
$$

IMTL-G gives $\|g_1\|_2\|g_2\|_2(a+b)/(\|g_1\|_2+\|g_2\|_2)$ under these conditions. PCGrad sums the two original, differently scaled perpendicular remainders in a conflict. For $(2,0)$ and $(-3,4)$ this gives $(1.28,4.96)$, while ConFIG gives $(1.4,2.8)$ and IMTL-G gives $(4/7,8/7)$. Without conflict PCGrad keeps the sum. The claim in Section 3.2 that all three share one direction therefore fails in general. A PCGrad comparison changes more than length. [Figure 2](https://proceedings.iclr.cc/paper_files/paper/2025/file/94e85561a342de88b559b72c9b29f638-Paper-Conference.pdf#page=4) and [Appendix A.2](https://proceedings.iclr.cc/paper_files/paper/2025/file/94e85561a342de88b559b72c9b29f638-Paper-Conference.pdf#page=17) expose the distinction. Figures 13–14 show one ordering that conflicts again and an affine solution with negative common cosine. Figure 1 illustrates a different basin on a toy surface. None establishes unique access to a shared minimum.

### When the solve or proof fails

- Full row rank is sufficient. The exact criterion is that appending $w$ leave the rank unchanged. With many parameters one can still have two opposite gradients or a zero row. Local dependence does not require a global linear relation among losses. Equal parallel rows admit equal targets via the general solve, even though the two remainders vanish.
- For rows $(1,0),(0,1),(1,1)/\sqrt2$, the first two equalities force $z=(1,1)$ and the third gives $\sqrt2$ instead of one. That same $z$ has positive dots with all three. Thus failure to match the prescribed ratios does not prove that common descent is impossible. Conversely, for rows $a,a,-a$ with unit $a$, least squares gives $a/3$ and the third dot is negative. A solver returning a vector certifies neither property. [Appendices A.3–A.4](https://proceedings.iclr.cc/paper_files/paper/2025/file/94e85561a342de88b559b72c9b29f638-Paper-Conference.pdf#page=19).
- For the sum $F=\sum_i L_i$, the projection length alone implies $\nabla F^\top h=\|h\|_2^2$. For an $L$-Lipschitz gradient of $F$ this yields
  $F(\theta-\eta h)\le F(\theta)-\eta(1-L\eta/2)\|h\|_2^2$.
  [Appendix A.1](https://proceedings.iclr.cc/paper_files/paper/2025/file/94e85561a342de88b559b72c9b29f638-Paper-Conference.pdf#page=15) includes $\eta=2/L$. For losses $x^2/2$ and $y^2/2$ in coordinates $(x,y,z)$, the sum has $L=1$. Start at $(1,1,0)$. The full-row-rank solve gives $h=(1,1,0)$. Rate 2 sends the point to $(-1,-1,0)$, where $h=(-1,-1,0)$ sends it back. Equation 14's coefficient $\eta/2$ follows for $\eta\le 1/L$. For a fixed $0<\eta<2/L$ and lower-bounded sum, telescoping gives $\|h\|_2\to0$ along an infinite such trajectory. To infer a vanishing sum gradient by Equation 18 one needs control of the common cosine over time, for example a positive uniform lower bound. A positive minimum on each finite prefix can tend to zero. This argument supplies no general convergence of parameter values, Adam, alternating estimates or test accuracy.

## Implement the direction and its controls

The following sections form one implementation. They distinguish a proposed strict numerical policy from exact reproduction. The release's [function](https://github.com/tum-pbs/ConFIG/blob/94862437f451f175673bce9c85f3e14bd9182c21/conflictfree/grad_operator.py#L81-L141) defaults to least squares and replaces undefined normalized entries. The operator class takes a separate shortcut for two rows. Zero inputs make the package shortcut divide by a zero norm. Exact parallel inputs can cause a zero divided by zero in [coefficient transfer](https://github.com/tum-pbs/ConFIG/blob/94862437f451f175673bce9c85f3e14bd9182c21/conflictfree/utils.py#L193-L229). Appendix A.6 describes singular value decomposition. A [current PyTorch least-squares driver on NVIDIA devices](https://docs.pytorch.org/docs/2.15/generated/torch.linalg.lstsq.html) assumes full rank. The [separate experimental helper](https://github.com/tum-pbs/ConFIG/blob/94862437f451f175673bce9c85f3e14bd9182c21/experiments/PINN/lib_pinns/gradient_operation.py#L50-L73) returns zero if either input vanishes and returns the sum at cosine one. I use a rank-revealing decomposition and reject an inaccurate target fit. This can discard a positive but unequal direction.

**Definitions.** All indices begin at zero. `G` is a finite $m\times p$ array of detached row gradients, $m\ge 2$, $p\ge1$. Vector norms are Euclidean unless marked otherwise. `unit` divides by the exact positive norm. `tau` is a dimensionless tolerance in $(0,1)$, with $10^{-8}$ a trial for double precision. `floor[i]` is a nonnegative absolute row threshold, zero for the examples. Use positive thresholds only if gradient noise warrants them. `require` aborts the candidate on failure. All blocks reject nonfinite inputs or arithmetic results, invalid shapes, failed solves and invalid denominators before use. The caller handles rejection atomically.

```text
merge(G, w, shortcut):
    require length(w) == m and every w[i] > 0
    w = w / max(w)
    require min(w) > tau
    for i in 0..m-1:
        require norm(G[i]) > floor[i]
        A[i] = unit(G[i])
    fast = false
    if shortcut and m == 2:
        a, b = A[0], A[1]
        c = dot(a,b)
        r2 = 1 - c*c
        if r2 > tau:
            z = (w[0]*(a-c*b) + w[1]*(b-c*a)) / r2
            fast = max_abs(A @ z - w) <= tau
    if not fast:
        U, sigma, Vt = thin_singular_value_decomposition(A)
        J = [j for j in decreasing singular value order if sigma[j] > tau*max(sigma)]
        require J nonempty
        z = sum(Vt[j,:] * dot(U[:,j], w) / sigma[j] for j in J)
    require max_abs(A @ z - w) <= tau and norm(z) > 0
    u = unit(z)
    require min(A @ u) > tau
    h = sum(G @ u) * u
    require min(G @ h) > 0
    return h
```

For the conflicting pair above $z=(1,2)$ for either solve. Its unit direction times the signed sum of projections gives $(1.4,2.8)$. With $w=(1,2)$ the unscaled right-hand side gives $z=(1,3.25)$, so halving both weights leaves the direction unchanged. Near opposition makes the equal-target length shrink to zero. A rejected short row calls for diagnosis of units, gradients or grouping. Dropping it silently changes the problem.

### Optional direction weights and comparisons

[Figure 8 and Tables 10–13](https://proceedings.iclr.cc/paper_files/paper/2025/file/94e85561a342de88b559b72c9b29f638-Paper-Conference.pdf#page=29) compare equal weights with learning rate annealing (LRA), relative loss balancing with random lookback (ReLoBRaLo) and MinMax. A positive target controls projected ratios. Multiplying original losses by coefficients in a scalar objective has different effects. [The experimental weighters](https://github.com/tum-pbs/ConFIG/blob/94862437f451f175673bce9c85f3e14bd9182c21/experiments/PINN/lib_pinns/loss_weighter.py) show controller states, but the precise adapter that fed every table entry into the direction solve is uncertain. In particular, the MinMax helper returns its underlying scores. I use the positive softmax values from its objective. The [standalone LRA trainer](https://github.com/tum-pbs/ConFIG/blob/94862437f451f175673bce9c85f3e14bd9182c21/experiments/PINN/lib_pinns/trainer_basis.py#L226-L246) passes 0.999 for smoothing. Below I use the weighter's 0.9 default. These adaptations are proposed reconstructions.

**Definitions.** `L` contains current detached scalar losses in row order. `ctrl` is fixed to `equal`, `LRA`, `ReLo` or `MinMax`. Controller state `C` starts with `fresh=true`, weights one, scores one and zero Adam state. `softmax` subtracts the largest input and normalizes exponentials across losses. `adam` returns a direction to subtract and the updated triple of first moment, second moment and count. All Adam and alternating calculations below use $b_1=0.9,b_2=0.999,\epsilon=10^{-8}$ unless specified. Products, squares, roots and divisions act coordinatewise. Candidate state may be mutated only in a private copy.

```text
adam(g, (a,v,t)):
    t = t+1
    a = b1*a + (1-b1)*g
    v = b2*v + (1-b2)*g^2
    return (a/(1-b1^t)) / (sqrt(v/(1-b2^t))+epsilon), (a,v,t)

targets(G,L,C,ctrl):
    if ctrl == equal: return ones(m), C
    if ctrl == LRA:
        w = ones(m)
        for i in 1..m-1:
            require mean(abs(G[i])) > 0
            w[i] = max_abs(G[0]) / mean(abs(G[i]))
        C.w = 0.9*C.w + 0.1*w
    if ctrl == ReLo:
        if C.fresh: C.base = copy(L)
        else:
            require min(C.prev) > 0 and min(C.base) > 0
            local = m*softmax(L / (0.1*C.prev))
            ref = C.w
            if Bernoulli(0.999) == 0: ref = m*softmax(L / (0.1*C.base))
            C.w = 0.999*ref + 0.001*local
        C.prev = copy(L)
    if ctrl == MinMax and not C.fresh:
        prob = softmax(C.scores)
        grad = -m * prob * (L - dot(prob,L))
        change, C.opt = adam(grad,C.opt)
        C.scores = C.scores - 0.001*change
        C.w = m*softmax(C.scores)
    C.fresh = false
    return C.w, C
```

The ReLo controller compares each loss to its own previous value and occasionally to its initial value. With previous and initial $(1,1)$, current $(2,1)$ and saved weights one, the local proposal is nearly $(2,0)$ and the usual smoothed target nearly $(1.001,0.999)$. MinMax starts with uniform probabilities. At the same second call its score gradient is $(-0.5,0.5)$, raising the first target after descent. For LRA on $(2,0),(0,1)$ the second raw ratio is 4 and the first smoothed pair is $(1,1.3)$. In each case the solver receives the **new** target, held constant during the model step.

## Build the loss rows

### A coordinate network for Burgers' equation

A physics-informed neural network (PINN) maps coordinates to a field. A partial differential equation (PDE) supplies a residual at interior points. The network must also satisfy the observed initial and boundary values. [Equations 6–9 and 37–38](https://proceedings.iclr.cc/paper_files/paper/2025/file/94e85561a342de88b559b72c9b29f638-Paper-Conference.pdf#page=23) identify the constraints. The [Burgers trainer](https://github.com/tum-pbs/ConFIG/blob/94862437f451f175673bce9c85f3e14bd9182c21/experiments/PINN/lib_pinns/burgers/trainer.py#L37-L67) takes means of squares and pools the supervised points in its two-loss mode. A raw sum of signed residuals could cancel errors.

**Definitions.** The host `field` has one parameter group `S` and empty private group `H`. `S` stores $D$ independent affine hidden layers of width 50 and a scalar affine output. Inputs are paired coordinates, never mixed between examples. `N`, `B` and `I` denote interior, boundary and initial groups. Row order is `[N,BI]` or `[N,B,I]`. All counts are positive. `latin(n,d)` independently permutes the integers from zero to $n-1$ in each of $d$ columns, adds independent uniform jitter in $(0,1)$ and divides each entry by $n$. `diff` is a coordinate derivative with its computation graph kept for higher derivatives and parameter differentiation.

```text
field(S,x,t):
    h = columns(x,t)
    for j in 0..D-1: h = tanh(h @ S.W[j] + S.bias[j])
    return flatten(h @ S.W[D] + S.bias[D])

physics_rows(S, order, selected):
    for i in selected:
        kind = order[i]
        if kind == N:
            q = latin(nN,2)
            x,t = 2*q[:,0]-1, q[:,1]
            enable coordinate derivatives for x,t
            f = field(S,x,t)
            fx = diff(sum(f),x)
            r = diff(sum(f),t) + f*fx - (0.01/pi)*diff(sum(fx),x)
            L[i] = sum(r^2)/nN
        else:
            errors = empty vector
            if kind in {B,BI}:
                t = latin(nB,1)[:,0]
                x = concatenate(repeat(-1,floor_integer(nB/2)),repeat(1,ceil(nB/2)))
                append all field(S,x,t) to errors
            if kind in {I,BI}:
                x = 2*latin(nI,1)[:,0]-1
                append all (field(S,x,zeros(nI)) + sin(pi*x)) to errors
            L[i] = sum(errors^2)/length(errors)
    return L
```

Taking the derivative of the output sum works because each prediction depends only on its own coordinates. A layer that mixes samples would add cross-derivatives. For $f=ax+t$ at $x=1,t=0.5,a=1$, the residual is $2.5$, with derivative $2.5$ in $a$. The squared residual is $6.25$. Its derivative with respect to $a$ is $12.5$ before averaging. This is a derivative check at a coordinate, outside the open interior sampler. Detaching $f_x$ would omit part of the gradient. For two boundary errors of 1 and one initial error of 2 the pooled loss is 2, versus separate means 1 and 4. Its gradient is $(2g_B+g_I)/3$. A positive dot for this row need not protect each component.

The [published settings](https://proceedings.iclr.cc/paper_files/paper/2025/file/94e85561a342de88b559b72c9b29f638-Paper-Conference.pdf#page=34) use four hidden layers. [BurgersNet](https://github.com/tum-pbs/ConFIG/blob/94862437f451f175673bce9c85f3e14bd9182c21/experiments/PINN/lib_pinns/burgers/networks.py#L42-L60) adds an input hidden layer before four repeated ones. Treat $D=4$ and $D=5$ as separate recipes. For odd boundary counts the [released sampler](https://github.com/tum-pbs/ConFIG/blob/94862437f451f175673bce9c85f3e14bd9182c21/experiments/PINN/lib_pinns/burgers/data_sampler.py#L76-L81) creates two floor halves but a full time vector. The split above preserves the count, including 125 in Table 26. Its exact historical allocation is unknown.

### A shared encoder with private classifiers

The published multi-task transfer uses the CelebA face attribute data. The [variable-task script](https://github.com/tum-pbs/ConFIG/blob/94862437f451f175673bce9c85f3e14bd9182c21/experiments/MTL/experiments/celeba/trainer.py) takes the first $m$ labels and [the backward method](https://github.com/tum-pbs/ConFIG/blob/94862437f451f175673bce9c85f3e14bd9182c21/experiments/MTL/methods/weight_methods.py#L1231-L1349) separates shared gradients from all private gradients. Computing a fresh forward per attribute would change batch normalization statistics repeatedly. Reuse one graph.

**Definitions.** The `faces` host has shared parameters `S`, stored normalization statistics `R` and $m$ independent affine heads `H[i]`. Match aligned red, green and blue images to split and label files by filename, reject mismatches or missing labels, use partition codes 0, 1 and 2 for training, validation and test. Convert bytes to floating point and divide by 255. Resize to $64\times64$ using bilinear interpolation without antialiasing. On an axis of length $n$, map output index $j$ to $(j+0.5)n/64-0.5$, clamped to $[0,n-1]$. For each example, encode label $+1$ as one and $-1$ as zero. `X` is a batch of images, `Y` a batch by $m$ label matrix. Require at least two training images in the partition. Training batches have at least two images, merging any singleton tail into its predecessor.

**Definitions.** Both shared dense layers have width 512. Every hidden linear map has no bias. `normalize` uses unique scale, offset and running statistics per layer and channel. Training uses channel means and population variances over batch and spatial axes, adds $10^{-5}$ to variance before the square root, applies scale and offset, and moves the running mean and variance 10% toward those batch values once. Evaluation uses frozen running statistics. These are portable choices.

```text
faces(S,H,R,X,mode):
    h = X
    for j,width in enumerate([64,128,128,256,256,512,512]):
        h = convolution(h,S.W[j],output_channels=width,kernel=3,stride=1,padding=1)
        h,R[j] = normalize(h,S.norm[j],R[j],mode)
        h = max(h,0)
        if j in {0,2,4}: h = max_pool(h,window=2,stride=2)
    h = spatial_mean(h)
    for j in [7,8]:
        h,R[j] = normalize(h @ S.W[j],S.norm[j],R[j],mode)
        h = max(h,0)
    for i in 0..m-1: Z[:,i] = h @ H[i].weight + H[i].bias
    return Z,R

face_rows(S,H,R,X,Y):
    Z,R = faces(S,H,R,X,train)
    for i in 0..m-1:
        L[i] = mean_over_images(softplus(Z[:,i]) - Y[:,i]*Z[:,i])
    return L,R
```

The logit loss is the stable binary cross-entropy form of the released sigmoid and probability loss for nonsaturated predictions. At zero logit a positive label supplies derivative $-0.5$ before averaging. Even when the shared derivative of that task is skipped, its head still receives this gradient. Only the selected tasks send fresh gradients into the common aggregation.

## Combine rows and advance the model

### Three placements of the moments

[Algorithm 3](https://proceedings.iclr.cc/paper_files/paper/2025/file/94e85561a342de88b559b72c9b29f638-Paper-Conference.pdf#page=21) first combines all current rows and then applies Adam. [Algorithm 1](https://proceedings.iclr.cc/paper_files/paper/2025/file/94e85561a342de88b559b72c9b29f638-Paper-Conference.pdf#page=5) instead maintains separate moving means. It combines their bias-corrected values and infers a synthetic gradient whose exponential average would equal the required combined first moment. A single second moment tracks squares of that synthetic gradient. Algorithm 4, called MA-ConFIG, puts a separate second moment inside each row before combining. This changes the input angles and requires more state.

**Definitions.** `mode` is `sum` (ordinary sum with Adam), `plain` (ConFIG with direct subtraction), `full` (ConFIG with Adam), `M` or `MA`. `policy` is `observe` or `guard`. Reject `guard` unless the host is `field` and the mode is `full`. The optional weight controllers apply only to `full` or `plain`. `k` is the number of distinct rows refreshed per call for `M` and `MA`, between 1 and $m$ inclusive. Other modes take all rows. `T` stores a circular cursor, counts `n[i]`, first moments `a[i]`, optional second moments `v[i]`, a combined clock `t`, previous synthetic first moment `f` and one second moment `vGlobal`. Each moment is a vector of length $p$. All moments and counts start at zero. Set the initial cursor to 1 for `field` and 0 for `faces`. `G[i]` retains the original row identity even in a partial call. `merge` always receives rows in full original order.

```text
alternate(G,selected,T,mode):
    for i in selected:
        T.n[i] += 1
        T.a[i] = b1*T.a[i] + (1-b1)*G[i]
        if mode == MA: T.v[i] = b2*T.v[i] + (1-b2)*G[i]^2
    if min(T.n) == 0: return zeros(p), T, waiting
    for i in 0..m-1:
        A[i] = T.a[i] / (1-b1^T.n[i])
        if mode == MA:
            A[i] = A[i] / (sqrt(T.v[i]/(1-b2^T.n[i])) + epsilon)
    h = merge(A,ones(m),shortcut)
    T.t += 1
    if mode == MA: return h, T, ready
    fNext = (1-b1^T.t)*h
    synthetic = (fNext-b1*T.f)/(1-b1)
    T.f = fNext
    T.vGlobal = b2*T.vGlobal + (1-b2)*synthetic^2
    return h/(sqrt(T.vGlobal/(1-b2^T.t))+epsilon), T, ready
```

Follow a two-row field example. Let both decay factors be $1/2$ for illustration and ignore tiny denominator offsets in the arithmetic. The first call records row 1 as $(0,4)$ and produces no shared move. Row 0 then supplies $(2,0)$. The corrected means give $h=(3,3)$, $f_{\rm next}=(1.5,1.5)$ and synthetic gradient $(3,3)$. The corrected second moment is $(9,9)$, so subtract approximately $\eta(1,1)$. Refresh row 1 with $(0,1)$. Its corrected mean becomes $(0,2)$, row 0 stays fixed, $h=(2,2)$ and the synthetic gradient becomes $(1.5,1.5)$. The corrected second moment is now $(4.5,4.5)$. The next direction is $(2,2)/\sqrt{4.5}$. Squaring $h$ instead would give a different update. MA first rescales each row, so at this third call the second row's nonzero component is $2/\sqrt6$, giving both merged coordinates $(1+2/\sqrt6)/2$.

The [released pseudo operator](https://github.com/tum-pbs/ConFIG/blob/94862437f451f175673bce9c85f3e14bd9182c21/conflictfree/momentum_operator.py#L231-L264) waits for coverage before division and advances its combined clock only then. The printed loops omit this guard. The separate operator has initialization and attribute errors recorded in the source notes, so MA here reconstructs the paper. [The physics trainer](https://github.com/tum-pbs/ConFIG/blob/94862437f451f175673bce9c85f3e14bd9182c21/experiments/PINN/lib_pinns/trainer_basis.py#L177-L200) uses plain stochastic gradient descent without extra momentum for M. So does the variable-task script. [The top-level face script](https://github.com/tum-pbs/ConFIG/blob/94862437f451f175673bce9c85f3e14bd9182c21/experiments/MTL/trainer.py#L68-L101) applies Adam to every method, which would transform M again. The [ordered selector](https://github.com/tum-pbs/ConFIG/blob/94862437f451f175673bce9c85f3e14bd9182c21/conflictfree/utils.py#L261-L302) can return a scalar tensor for one selected loss where the multi-task caller iterates it. The loop below always uses an index list. I cannot assign a specific script or repair to the reported runs.

### Check the applied step

A first Adam step already supplies a counterexample. Let $g_1=(1,-2)$ and $g_2=(0,1)$. Their unit sum is $(1/\sqrt5,1-2/\sqrt5)$. Both components of $h$ are positive and $g_1^\top h>0$. Adam initially divides each component by nearly its own magnitude, producing approximately $(1,1)$. The first dot becomes approximately $-1$. A coordinate mask that keeps every sign shared with $h$ also keeps **both** coordinates.

Two later preprints address this problem. [Hattler, Liu and Thuerey, Algorithm 1](https://arxiv.org/pdf/2610.31855#page=6) mask coordinates where Adam disagrees with the combined gradient and rescale using the retained count. The example above shows why matching signs with a single aggregate cannot certify all tasks. Their sampling and duration differ from the original. [Xiao et al., Appendix B.7](https://arxiv.org/pdf/2609.01558#page=25) project the optimizer proposal onto the intersection of nonnegative-gradient half-spaces under a chosen metric, with a separate optimizer-state correction. This can admit zero projections.

For a small deterministic PINN, try a simpler **proposed guard**. Check the actual displacement after rounding. If a task would lose, try the original combined direction with the proposal's length. Keep Adam's tentative moments for the observed combined gradient on success. This deliberately leaves history uncorrected, so count repeated interventions. Reject both proposals if neither passes. There is no promise about finite loss decrease. Compare immediate proposal signs against plain subtraction, unguarded Adam, sign masking and projection from the same frozen state with identical fresh gradients. Separately compare trajectories with matched initial conditions, sampling rules and elapsed-time budgets. Their gradients can diverge after the first distinct move. Drop the guard if it frequently stalls or fails to improve independent field errors despite fewer wrong signs.

**Definitions.** `state` holds `S,H,R,T,C`, an Adam triple for each parameter group, the random streams including sampling and training order, completed call count `j` and a best validation snapshot. Flatten trainable tensors once per group in a fixed list of unique identities, shapes and row-major offsets. `grad` returns a separate derivative in that order, with zeros for unused entries, no accumulation, and the graph kept through the last request. `vec` and `restore` pack and unpack using that same list. `stored` rounds a candidate to the parameter storage type. Measurements use higher precision after reading those values back. `eta` is a positive scalar. No weight decay, clipping, loss scaling, extra optimizer or other transform follows the candidate. `begin copy` isolates every mutation including input advancement and random draws. Rejection anywhere discards the copy and stops the run, reporting the reason with the last intact state.

```text
step(state,eta):
    B = begin copy(state)
    alt = mode in {M,MA}
    selected = [0,...,m-1]
    if alt:
        selected = [(B.T.cursor+r) mod m for r in 0..k-1]
        B.T.cursor = (B.T.cursor+k) mod m
    if host == field:
        L = physics_rows(B.S,order,selected)
    else:
        X,Y = next training batch from B
        L,B.R = face_rows(B.S,B.H,B.R,X,Y)
    status = ready
    if mode == sum:
        h = detach(grad(sum(L),B.S))
    else:
        for i in selected: G[i] = detach(grad(L[i],B.S))
        if alt:
            d,B.T,status = alternate(G,selected,B.T,mode)
        else:
            w,B.C = targets(G,detach(L),B.C,ctrl)
            h = merge(G,w,shortcut)
    if mode in {sum,full}: d,B.sharedOpt = adam(h,B.sharedOpt)
    if mode == plain: d = h
    if host == faces:
        e = detach(grad(sum(L),B.H))
        if mode in {sum,full}: e,B.privateOpt = adam(e,B.privateOpt)
        B.H = restore(stored(vec(B.H) - eta*e))
    old = vec(B.S)
    new = stored(old - eta*d)
    obs = {rows:copy(selected), status:status, proposal:unavailable,
           applied:unavailable, intervened:false}
    if mode != sum and status == ready:
        obs.proposal = [dot(G[i],old-new) for i in selected]
        if policy == guard and min(obs.proposal) <= 0:
            require norm(d) > 0
            obs.intervened = true
            new = stored(old - eta*norm(d)*unit(h))
        obs.applied = [dot(G[i],old-new) for i in selected]
        if policy == guard: require min(obs.applied) > 0
    B.S = restore(new)
    B.j += 1
    require all parameters, moments, controller values and statistics in B finite
    return B,obs
```

For the counterexample the fallback multiplies $h$ by a positive scalar, restoring both signs in exact arithmetic. If storage rounding erases the move, the recheck stops the run without advancing Adam. A committed record stores the row list, coverage status, both dot lists in that order and the intervention flag. Count flags among measured calls. On a rejected fallback, report its failed comparison separately from committed history. The default `observe` reports violations and lets finite updates proceed. For M or MA only refreshed rows are measured. For faces these diagnostics concern the shared group alone. On fixed inputs with model statistics held constant, add $g_{i,H}^\top(H_{\rm old}-H_{\rm new})$ for each disjoint head to its shared dot to estimate that task's decrease. Negate the sum for the predicted loss change. In a waiting call with faces, the head step and the one normalization update still occur. Their effects can make even the first stored shared rows stale. For the field example the waiting call changes only stored history, stream positions and the schedule clock.

### Training, selection and prediction

**Definitions.** Supply disjoint nonempty training, validation and test partitions for faces. For field fitting use the equation and boundary data for training, with separate fixed validation and test sets of coordinates and reference values. Each set has unique row identifiers. The attribute identifier list fixes label, head, loss and prediction order. `Q` contains any requested inputs with identifiers and needs no labels. Choose a positive number of calls `J` and validation points in the schedule before fitting. For the field use $J>100$ and validate every call that reaches full coverage.

**Definitions.** Each trial fixes its own schedule with positive peak and end rates and an integer warmup $0\le W<J$. Here the field defaults are peak 0.001, end 0.0001 and $W=100$. Faces use peak and end 0.0003 with no warmup. Bind each trial's settings to its state and reject mismatches on resume. For faces choose 15 shuffled epochs with batches of 256, $J$ equal to the total batch count, and validate each epoch.

**Definitions.** Scores are maximized. `TP, FP, FN` count true positives, false positives and false negatives for a single attribute across the entire partition. F1 is the harmonic mean of precision and recall. A zero denominator in its count formula gives zero. `snapshot` copies weights and running statistics, with the host specification, parameter shapes, preprocessing and the fixed input and task mapping. It contains no training graph.

**Definitions.** A trial specifies a unique name, initial or verified resumed state and the full configuration used by its calls. Compare trials on the same host, outputs and validation set in a predetermined order. Report a failed trial with its last intact state and exclude it from selection. For a fresh run start with `j=0`, an empty `history`, no best snapshot, fresh controller state as defined above and all optimizer histories zero. Initialize weights independently from a zero-mean normal distribution with variance twice the reciprocal of the sum of input and output fan counts, including kernel area. Field biases start at 0.001, face head biases at zero, normalization scales and running variances at one, offsets and running means at zero.

```text
predict(model,Q):
    require Q nonempty
    if host == field:
        y = field(model.S,Q.x,Q.t)
        return [(Q.id[r],y[r]) for r in input order]
    Z,_ = faces(model.S,model.H,model.R,Q.images,evaluate)
    P = sigmoid(Z)
    return [(Q.id[r],attribute[i],P[r,i],P[r,i]>0.5)
            for r in input order for i in 0..m-1]

score(model,data):
    predictions = predict(model,data.inputs)
    join predictions to all targets by identifier and, for faces, attribute
    require complete one-to-one alignment
    if host == field: return -mean_over_rows((prediction-target)^2)
    for i in 0..m-1:
        TP,FP,FN = counts for attribute[i] using returned decisions
        den = 2*TP + FP + FN
        F[i] = 0 if den == 0 else 2*TP/den
    return mean(F)

fit(trial, validation):
    bind the trial configuration including J, peak, endRate, W
    state = trial.state
    while state.j < J:
        n = state.j+1
        if n <= W: eta = peak*n/W
        else: eta = endRate + (peak-endRate)*(1+cos(pi*(n-W)/(J-W)))/2
        B,obs = step(state,eta)
        if n is a scheduled validation call and obs.status == ready:
            snap = snapshot(B)
            value = score(snap,validation)
            require finite(value)
            if B.best absent or value > B.best.score:
                B.best = {score:value,snap:snap,call:n}
        append (n,eta,obs) to B.history
        commit B as state
    require state.best present
    return state.best,state.history

develop(trials,validation):
    winner = absent
    for trial in trials in declared order:
        try: best,history = fit(trial,validation)
        on trial rejection: record failure and continue
        save best and history under trial.name
        if winner absent or best.score > winner.best.score:
            winner = {name:trial.name,best:best}
    require winner present
    return immutable_copy(winner)

final_evaluation(locked,test,optionalQ):
    model = locked.best.snap
    bind model's saved host and input, output and parameter maps
    result = score(model,test)
    outputs = absent
    if optionalQ supplied: outputs = predict(model,optionalQ)
    return model,result,outputs
```

Use `develop` to select a named configuration by validation score. Pass that locked result once to `final_evaluation`. Later queries call `predict` directly with its saved model and maps. The test set stays outside fitting and selection. For instance, with one correct positive, one false positive and no missed positives, an attribute scores $2/3$. A probability of exactly 0.5 is negative. Equal validation means keep the earlier snapshot including its normalization statistics. On a Burgers grid the caller can restore the time-by-space layout with the saved identifiers. The release uses 100 times and 256 spatial cell centers. [Its evaluation helper](https://github.com/tum-pbs/ConFIG/blob/94862437f451f175673bce9c85f3e14bd9182c21/experiments/PINN/lib_pinns/burgers/run_test.py) computes a pointwise square map followed by a global mean.

These initial values follow the field model’s [released Xavier initializer](https://github.com/tum-pbs/ConFIG/blob/94862437f451f175673bce9c85f3e14bd9182c21/experiments/PINN/lib_pinns/network_initialization.py). Face initialization and inclusive schedule endpoints are portable choices. For resume save the entire committed state, configuration, tensor and row maps, batch order, observations and best snapshot. Verify them before continuing. The [physics checkpoint loop](https://github.com/tum-pbs/ConFIG/blob/94862437f451f175673bce9c85f3e14bd9182c21/experiments/PINN/lib_pinns/foxutils/trainerX.py#L253-L334) omits the momentum handler and calls a pretraining hook after loading. That hook can reinitialize weights. Loading its ordinary optimizer alone cannot reproduce an alternating continuation.

## What was measured

The experiment introduction specifies three seeds and the best **test** checkpoint per run unless stated otherwise. New evaluation points do not remove this selection bias. Treat means and standard deviations as descriptions of those runs. [Appendix A.9](https://proceedings.iclr.cc/paper_files/paper/2025/file/94e85561a342de88b559b72c9b29f638-Paper-Conference.pdf#page=27) separates the same number of epochs from the same elapsed time. This table gives mean squared error, lower is better. Apply the multiplier in each row to every value. Two rows of gradients combine the boundary and initial conditions where both exist.

| Case and multiplier | Losses | Adam, fixed epochs | Full, fixed epochs | M, fixed epochs | Adam, fixed time | Full, fixed time | M, fixed time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Burgers $10^{-4}$ | 2 | 1.484 | 1.308 | 1.277 | 1.515 | 1.330 | 1.277 |
| Burgers $10^{-4}$ | 3 | 1.484 | 1.291 | 1.296 | 1.546 | 1.665 | 1.296 |
| Schrödinger $10^{-4}$ | 2 | 3.383 | 0.643 | 4.292 | 21.69 | 5.86 | 4.29 |
| Schrödinger $10^{-4}$ | 3 | 3.383 | 1.455 | 15.217 | 58.32 | 46.36 | 15.22 |
| Kovasznay $10^{-7}$ | 2 | 1.044 | 0.126 | 0.098 | 4.037 | 0.631 | 0.098 |
| Beltrami $10^{-4}$ | 2 | 1.112 | 0.617 | 0.795 | 2.318 | 1.130 | 0.795 |
| Beltrami $10^{-4}$ | 3 | 1.112 | 0.571 | 0.910 | 3.648 | 1.451 | 0.910 |

Tables 2, 3 and 5 each print one fixed-epoch Adam reference shared across columns. I repeated it and converted Table 7 from $10^{-3}$ units. A shared reference is a potential confound when pooling changes the baseline objective. On three-term Burgers at equal time M's $1.296\pm0.013$ is close to PCGrad's $1.300\pm0.023$. At equal epochs PCGrad has $1.279\pm0.008$ and full ConFIG $1.291\pm0.039$. For three-term Schrödinger at equal epochs PCGrad gives $0.931\pm0.028$, versus $1.455\pm0.455$ for full ConFIG. These three comparisons use $10^{-4}$ units. For steady flow, IMTL-G reaches $0.096\pm0.012$ in units of $10^{-7}$ at equal epochs.

[Figures 4–10](https://proceedings.iclr.cc/paper_files/paper/2025/file/94e85561a342de88b559b72c9b29f638-Paper-Conference.pdf#page=6) plot relative improvements $100(1-E/E_{\rm Adam})$, training losses or test error over time. The negative bar range is compressed. Lower initial-condition loss can accompany higher residual error. In Burgers, Figures 16–17 locate much of the error near the steep transition. Figure 10's long Beltrami run uses constant $10^{-4}$, with 500,000 alternating epochs against 171,026 full epochs. This supports an elapsed-time tradeoff. It cannot isolate a benefit from stale estimates.

**Limits on comparisons.** In Table 11 the equal-weight two-term Schrödinger entry is $6.429\pm2.269$ versus $0.643\pm0.227$ in Table 3, both labeled $10^{-4}$. The first would reverse the comparison to ReLoBRaLo's 1.048, and Figure 8 favors equal weights. Leave this ranking unresolved. For Kovasznay the lookback variant has 0.104 versus 0.126 for equal weights in $10^{-7}$ units. [Table 1](https://proceedings.iclr.cc/paper_files/paper/2025/file/94e85561a342de88b559b72c9b29f638-Paper-Conference.pdf#page=21) gives failures for MA on Kovasznay and split Schrödinger. On two-term Burgers MA gives $1.549\times10^{-3}$ versus M's $1.277\times10^{-4}$. The order of scaling changes the vectors themselves. Numerical trouble in these runs does not isolate a particular matrix solver as its cause.

[Tables 20–22](https://proceedings.iclr.cc/paper_files/paper/2025/file/94e85561a342de88b559b72c9b29f638-Paper-Conference.pdf#page=32) show why a favorable mean alone is insufficient. The five-dimensional Poisson mean for M is $0.415\pm0.052$ versus full $0.461\pm0.141$ in $10^{-6}$ units. In anisotropic heat, M reaches $5.978\times10^{-3}$ in the two-term case but Figures 24–25 still miss the oscillations. In the chaotic Kuramoto–Sivashinsky case no method resolves the transition. Three-term M gives 1.118 versus 1.094 for Adam. Check derivative accuracy and spatial resolution before investing further in weights.

### How many gradients to refresh

On 40 attributes [Tables 14–19](https://proceedings.iclr.cc/paper_files/paper/2025/file/94e85561a342de88b559b72c9b29f638-Paper-Conference.pdf#page=30) report a best mean rank of $5.508\pm0.392$ for full ConFIG against $5.833\pm0.342$ for M refreshing 30 tasks. Rank averages positions across tasks, with smaller better. The best mean F1, the harmonic mean of precision and recall computed per task and averaged, is $0.694\pm0.005$ for M at 30 versus $0.686\pm0.006$ for full and $0.686\pm0.004$ for Fast Adaptive Multitask Optimization (FAMO). Table 15 gives respective last-five means of 0.655, 0.671 and 0.673. Table 18 prints 0.678 for M at 30. The code records the best validation epoch and every test vector. The choice used in every published summary cannot be recovered from that alone.

At one refreshed task, best mean F1 is just 0.423. Table 18's 20 updates give 0.681 at $1185.667/2090.618\approx57\%$ of the full time in Table 19. Figure 12 puts time on a second axis. Do not mix that denominator with Table 17's 1179.000 for full training at 40 tasks. The timing units and exact measurement window are unclear. The [variable-task script](https://github.com/tum-pbs/ConFIG/blob/94862437f451f175673bce9c85f3e14bd9182c21/experiments/MTL/experiments/celeba/trainer.py#L251-L302) saves the latest epoch's training duration. Its default 15 epochs, batch size 256 and rate $3\times10^{-4}$ motivate the example. These comparisons also change the optimizer for the heads in that script. To isolate stale shared history, hold the private optimizer fixed and compare refresh counts 1, 20, 30 and 40 at matched calls and at matched time. Even refreshing all rows keeps the combination of moving means, which can differ from Adam on current combined gradients.

## Transfer, tune and budget

1. **Validate the information.** Use a smooth coordinate model, a correctly signed residual, and compatible conditions or independent reference measurements. The zero field solves the Burgers interior equation and the homogeneous boundary. Omitting the initial signal leaves the target ambiguous. Changing the gradient rule cannot recover missing data. A frozen shared encoder also has no shared parameter update to reconcile.
2. **Preserve the host first.** For an existing compatible network, copy all trained tensors, preprocessing, heads and normalization buffers unchanged. Check evaluation outputs before any update. Reset optimizer, controller, counters and sampler when changing schemes, including the paired baseline. Retain all old outputs and types. The first full step can change every active group. Regrouping objectives or changing the number of heads invalidates history indexed by row. No weights transfer directly from the scalar coordinate model to the image encoder.
3. **Match the physics.** [Appendix A.7 and Table 23](https://proceedings.iclr.cc/paper_files/paper/2025/file/94e85561a342de88b559b72c9b29f638-Paper-Conference.pdf#page=35) give 10,000 interior and 250 each boundary and initial samples for 30,000 Burgers calls. For Schrödinger the counts are 20,000, 500 and 500. Its two outputs encode a complex field. The [released combined loss](https://github.com/tum-pbs/ConFIG/blob/94862437f451f175673bce9c85f3e14bd9182c21/experiments/PINN/lib_pinns/schrodinger/trainer.py#L53-L76) adds the periodic value and initial means, and logs a periodic derivative discrepancy without training on it. Kovasznay uses 20,000 interior and 1,000 boundary points with no transient term. Beltrami uses 25,000, 5,000 and 5,000. The [steady](https://github.com/tum-pbs/ConFIG/blob/94862437f451f175673bce9c85f3e14bd9182c21/experiments/PINN/lib_pinns/kovasznay/trainer.py#L49-L71) and [transient](https://github.com/tum-pbs/ConFIG/blob/94862437f451f175673bce9c85f3e14bd9182c21/experiments/PINN/lib_pinns/beltrami/trainer.py#L68-L106) flows group momentum and divergence residuals, with velocity and pressure targets. Those three cases run 100,000 epochs. They establish transfer of the aggregation rule. Their source terms, domains and channels require separate hosts.
4. **Separate an unchanged recipe from tuning.** Try the paper schedule with 100 warmup calls, a peak of $10^{-3}$ and cosine decay to $10^{-4}$ for Adam and the alternating rule. Keep one parameter group rate and zero decay to preserve the proposed geometry. Track per-row norms, fit residual, minimum applied dot, actual displacement, held-out error and time to a fixed validation target. If early steps overshoot despite good dots, lower the peak and end together by ten as in Table 24, then compare a longer warmup at equal total cost if initialization dominates. A small displacement with stale rows suggests increasing refresh count before extending duration. For the field with direct subtraction, Adam's rate is not calibrated for the raw norm. Use separate validation trials with peak rates $10^{-3},10^{-4},10^{-5}$, end rate one tenth of each peak and $W=100$ as a proposed search, holding initialization and sample streams fixed across starts. Reject a run on nonfinite updates. If all trials stall or overshoot, inspect actual displacements and gradient scales before extending the range. The face settings above apply to its published-style full and alternating paths. A plain face control would need separate rate selection. Compare validation results after equal tuning budgets. Failure after retuning alone does not identify the cause.
5. **Check sample sensitivity.** Tables 24–25 repeat a full column across different schedules. Table 25's smallest constant rate gives poor results for full ConFIG. Tables 26–27 vary the Burgers interior count from 5,000 to 20,000 at proportional or fixed supervision. M's fixed-supervision means move from 1.289 to 1.265 in the table's units. Revisit spatial coverage near steep gradients and hold the effective boundary weight constant when changing counts. Increasing points also changes derivative cost.

A summed loss can use one joint reverse pass. The diagnostic `sum` path requests separate shared and private blocks on faces, which can be collected together for the timing baseline. Full physics training evaluates each requested group and does one parameter reverse pass per group in addition to building the coordinate derivatives. For $p\ge m$, the thin decomposition costs order $pm^2$ arithmetic and the rows order $pm$ storage. The two-term shortcut is linear in $p$. Adam adds two $p$-vectors. M retains $mp$ first-moment entries plus two $p$-vectors, MA retains $2mp$ entries. Both may need temporary normalized matrices and solver workspace. Count the copied state or equivalent rollback buffers, graphs, validation snapshots and all private parameters separately.

Alternation saves selected forward and reverse work for the field. It still solves with all rows after initialization. The face script keeps the whole forward, all heads and a private backward pass even when it skips shared derivatives. [Figure 15](https://proceedings.iclr.cc/paper_files/paper/2025/file/94e85561a342de88b559b72c9b29f638-Paper-Conference.pdf#page=22) gives average M iteration costs of 0.712 and 0.557 times Adam with two and three physics losses on the reported hardware. These are time ratios, not universal speedups. Count warmup, coverage, fitting, validation passes, checkpoints and failed attempts in total cost. Validation and field prediction require ordinary forward passes for the requested points, without coordinate derivatives unless evaluating residuals. Face prediction uses one shared pass and the requested outputs. No loss history is needed for either deployment.

## Review status

Document review does not establish execution, numerical stability or benefit on a new task.
