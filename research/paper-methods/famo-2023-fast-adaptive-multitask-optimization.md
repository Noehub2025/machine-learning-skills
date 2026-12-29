# Fast Adaptive Multitask Optimization with one model backward pass

## When to try it

When an image supplies many labels, a shared encoder may improve some predictions while others stall. **Fast Adaptive Multitask Optimization (FAMO)** asks how much each loss fell, relative to its distance from a lower bound, **on the very batch that produced the update**. One set of weights combines the tasks for training. Another measurement after the model step changes how much influence each task gets next time. At prediction time use the trained model alone.

Try this if all tasks have defensible lower bounds, their losses can be measured twice per step, and storing a separate model gradient per task is expensive. Compare first with equal coefficients and with the same inverse-loss normalization but fixed logits. A lagging training loss can reflect noise, an unsuitable representation or conflicting objectives. Giving it more influence can hurt validation performance. The [published timing](https://proceedings.neurips.cc/paper_files/paper/2023/file/b2fe1ee8d936ac08dd26f2ff58986c8f-Paper-Conference.pdf#page=10) ranges from 1.02 to 3.43 times the equal-weight baseline per supervised epoch.

I studied Bo Liu, Yihao Feng, Peter Stone and Qiang Liu's [2023 conference paper](https://proceedings.neurips.cc/paper_files/paper/2023/hash/b2fe1ee8d936ac08dd26f2ff58986c8f-Abstract-Conference.html), all five appendices and the [authors' implementation](https://github.com/Cranial-XIX/FAMO/tree/0a6ad06dbdd55fce73ec01e3a175c2498cd1e5e9). The procedures below reconstruct the weighting mechanism, its supervised caller and its distinct use in a robot critic. The underlying networks and data collection remain host choices. The numerical examples are hand checks.

## From separate gradients to one observed step

The [multiple gradient descent algorithm](https://arxiv.org/pdf/1810.04650#page=5) finds a convex combination of task gradients with the smallest Euclidean norm. Sener and Koltun's Algorithm 2 treats private parameters separately and solves for shared weights using gradient inner products. Their representation-level upper bound already reduces shared backward work. [Dynamic Weight Average](https://arxiv.org/pdf/1803.10704#page=5) already uses loss changes alone, applying a temperature-scaled softmax to ratios of successive epoch averages. [GradNorm](gradnorm-2018-adaptive-loss-balancing.md) measures gradients at shared parameters and compares progress since initialization.

FAMO changes both the quantity being balanced and how the combination is learned. Use the following notation for [Sections 3.1–3.3 and Algorithm 1](https://proceedings.neurips.cc/paper_files/paper/2023/file/b2fe1ee8d936ac08dd26f2ff58986c8f-Paper-Conference.pdf#page=3).

* For each of $K$ tasks, reduce the valid observations to one loss $L_i$. Set $D_i=L_i-b_i+\epsilon$ with a **fixed** lower bound $b_i$ and $\epsilon>0$. The log always applies to this positive gap. The paper suggests the infimum when known. Zero works for nonnegative losses. The lowest observed batch loss is unsafe because the next loss may be lower.
* Let $G$ have $K$ columns $g_i=\nabla_\theta\log D_i$ on the same $p$ model parameters. Thus $G$ has shape $p\times K$. This orientation makes the products in Equations 6–9 conform even though the display in Equation 6 stacks rows.
* For a small step $\theta'=\theta-\alpha d$, fractional improvement divided by $\alpha$ approaches $g_i^\top d$. Maximizing $\min_i g_i^\top d-\|d\|^2/2$ amounts to minimizing $\|Gz\|^2/2$ over nonnegative $z$ summing to one. For fixed mixing weights the maximizing direction is $Gz$. At an optimum $z^*$, moving mass toward any vertex cannot reduce the squared norm. Thus $g_i^\top Gz^*\geq\|Gz^*\|^2$, with equality on the positive support since the weighted average equals that bound. This derives the interior equality in Proposition 3.2 without relying on the printed inequality multiplier sign. It concerns infinitesimal improvement at an exact solution. Even a zero direction can satisfy it.

**The practical step.** Start unconstrained task scores, called logits, at $\xi=0$. Define

$$
z=\operatorname{softmax}(\xi),\qquad
S=\sum_i z_i/D_i,\qquad c=1/S,\qquad
w_i=\frac{z_i/D_i}{S}.
$$

For the model, hold $c$ and $z$ fixed and differentiate $c\sum_i z_i\log D_i$. The gradient is $cGz=\sum_i w_i\nabla_\theta L_i$. A detached linear sum $\sum_i w_i L_i$ gives the same first derivative at this point. Keep the scalar values distinct in logs. The $w_i$ sum to one, so the combined gradient norm is bounded by the largest individual norm. Uniform $z$ still favors small gaps in the **raw** coefficients. Both trunk and participating private parameters receive weighted gradients. A private head's contribution can dominate measured improvement even if the shared representation barely changes.

**The feedback.** After the actual model optimizer step, compute $D'_i$ on the same examples. Use the old softmax to obtain

$$
q_i=\log D_i-\log D'_i,\qquad
h_i=z_i\left(q_i-\sum_j z_jq_j\right),\qquad
\xi'=\xi-\beta(h+\gamma\xi).
$$

Here $h$ is the softmax Jacobian transposed times the detached differences. Positive $h_i$ lowers that logit under the plain feedback step without decay. Equal proportional changes give zero feedback. Momentum, decay and changing denominators can still change the next coefficients. Applying the sign backward encourages a fast improver. A new batch replaces part of the measured progress with a difference in sample difficulty.

The dual gradient at $z$ would be $G^\top Gz$. For a plain normalized step $q\approx\alpha cG^\top Gz$. Algorithm 1 uses the actual $q$, without dividing by $\alpha$ or $c$. A general displacement gives $q\approx G^\top(\theta-\theta')$ for smooth losses and matched measurements. Adaptive moment estimation (Adam), clipping and optimizer history can change that displacement. One observed vector does not determine all pairwise inner products or solve the current optimization problem. For a direct test of gradient geometry see [ConFIG](config-2025-conflict-free-training.md). Appendix B allows the same shortcut on raw losses for ordinary multiple gradient descent. Raw differences supply approximate directional derivatives for each task, without solving the exact minimum-norm problem. Its alternative sketches for conflict-averse descent and Nash bargaining require other directions. One observed step cannot measure those additional changes.

Equation 12 weights previous feedback geometrically by $1-\beta\gamma$ under fixed-rate plain descent, with zero initial logits. The decay acts on logits. For the smooth dynamics **as written** in Equations 13–14 with positive decay, stationarity requires $Gz=0$ and $\xi=0$, hence $\sum_i g_i=0$. This neither proves convergence of the discrete procedure nor describes Adam's moving moments. With zero decay a nonuniform stationary mixture is possible.

## Implement the paired measurement

### Losses, weights and controller

The next blocks form one portable implementation. Checks, atomic updates and the optional controls are design choices. [Algorithm 2](https://proceedings.neurips.cc/paper_files/paper/2023/file/b2fe1ee8d936ac08dd26f2ff58986c8f-Paper-Conference.pdf#page=17) uses Adam with coupled decay on the logits. Its local rate named $\alpha$ plays the role of $\beta$ above. Its printed last line references the step method. The [working call in the source](https://github.com/Cranial-XIX/FAMO/blob/0a6ad06dbdd55fce73ec01e3a175c2498cd1e5e9/famo.py#L25-L45) invokes it.

```text
# All task vectors follow a fixed ordered list of K >= 2 unique task keys, indexed from 1.
# Arithmetic is elementwise unless explicitly reduced. log is natural.
# norm is Euclidean over all selected entries, concatenating tensors before the norm.
# Require finite operands and results at every operation before dependent use.
# Require positive log inputs and divisors, nonnegative square roots' arguments,
# valid shapes and keys, finite initial parameters and nonnegative second moments.
# Any violation, unavailable derivative or skipped optimizer step raises failure.
# stop makes an independent constant copy. grad differentiates only named tensors.
# softmax subtracts the largest logit before exponentiating, over all tasks.
# O is a separate optimizer state per parameter group. Initially n=0, m=v=zeros_like(x).
# rate > 0, decay >= 0. The model uses decay zero here. Updates return new values.
advance(x, gradient, O, rate, decay):
    u = gradient + decay * x
    if O.kind == plain:
        return x - rate * u, O
    require O.kind == Adam
    n = O.n + 1
    m = 0.9 * O.m + 0.1 * u
    v = 0.999 * O.v + 0.001 * u^2
    a = m / (1 - 0.9^n)
    b2 = v / (1 - 0.999^n)
    return x - rate * a / (sqrt(b2) + 1e-8), (Adam,n,m,v)

gaps(L, b, eps):
    require eps > 0 and all L >= b
    D = (L - b) + eps
    require all D > 0
    return D

# mode is mean, sum, logsum, frozen, frozenProbe, adaptive or criticMultiply.
# mean/sum are raw. logsum uses the same positive gaps as the other log modes.
# frozen and frozenProbe hold xi at zero. Only adaptive and criticMultiply update xi.
combine(L, xi, b, eps, mode):
    if mode == mean: return mean(L), none
    if mode == sum: return sum(L), none
    D = gaps(L,b,eps)
    if mode == logsum: return sum(log(D)), none
    require mode in {frozen,frozenProbe,adaptive,criticMultiply}
    z = stop(softmax(xi))
    require all z > 0
    S = stop(sum(z / D))
    require S > 0
    factor = S if mode == criticMultiply else 1/S
    objective = factor * dot(z,log(D))
    return objective, (z,stop(log(D)))

# C holds xi, its own optimizer O, beta, gamma, b, eps and mode.
# beta > 0, gamma >= 0. No logit derivative of the model objective enters this update.
feedback(C, saved, Lafter):
    z, logBefore = saved
    q = logBefore - stop(log(gaps(Lafter,C.b,C.eps)))
    h = z * (q - dot(z,q))
    xi2, O2 = advance(C.xi,h,C.O,C.beta,C.gamma)
    require all softmax(xi2) > 0
    return copy of C with xi=xi2, O=O2
```

[PyTorch 1.12.1 Adam](https://github.com/pytorch/pytorch/blob/v1.12.1/torch/optim/adam.py#L248-L307) adds the penalty before the moment updates. Decoupled parameter shrinkage has different dynamics. In [the supervised class](https://github.com/Cranial-XIX/FAMO/blob/0a6ad06dbdd55fce73ec01e3a175c2498cd1e5e9/methods/weight_methods.py#L101-L145), `w` stores $\xi$, `weights` returns $z$ and the local `c` is $S$. The code divides by it. The backward pass can also populate a logit gradient, but the base class exposes no FAMO parameters to the model optimizer and `update` clears and replaces that gradient. The portable version blocks it up front. The source stores one previous loss vector. Calling its loss builder for the second measurement would overwrite the reference.

### One supervised update and its caller

Use a differentiable encoder that supplies one feature vector per object or per output site. This simple host makes masking, reuse of private heads and prediction explicit. The benchmark networks use their own encoders and decoders. The same controller can accept their scalar losses.

```text
# B consists of inputs, ordered unique (object,site) keys, and during training
# a per-task validity mask and labels aligned to those keys. One site for a vector.
# A prediction query is the same keyed batch structure without masks or labels.
# Encoder is the supplied host forward operation, mapping inputs to [sites,f].
# It returns candidate buffers and random stream state as well as features.
# It is deterministic given parameters, buffers, mode, inputs and random stream.
# eval reads buffers without writing or drawing randomness. train may update both.
# theta contains encoder E and one private affine head (A_i,a_i) per task.
# The task specification fixes kind and width. Class labels use 1..width.
# For normal tasks after augmentation, among annotated vectors y mark zero vectors
# invalid and replace all remaining valid y by y/norm(y) once before both calls.
# For fresh heads draw A_i[width,f] independently with standard deviation 1/sqrt(f)
# from a centered normal and set a_i to zero. The host supplies E and initial buffers.
# square, absolute and binary have width one. normal has width three.
# Only the five specified kinds are valid. v[1] below means the single scalar.
# softplus and log_softmax are stable primitives. Abs has zero slope at zero.
forward(theta, U, R, B, phase):
    H, U2, R2 = Encoder(theta.E, copy(U), copy(R), B.inputs, phase)
    require H rows aligned with B.keys and width f
    for task i:
        for key p in B.keys:
            v = theta.A[i] @ H[p] + theta.a[i]
            if kind[i] == class:
                require width[i] >= 2
                P[p,i] = log_softmax(v, axis=classes)
            else if kind[i] == normal:
                require norm(v) > 0
                P[p,i] = v / norm(v)
            else:
                P[p,i] = v[1]
    return P,U2,R2

losses(P,B):
    for task i:
        V = keys p in B with valid[p,i]
        require size(V) > 0
        for p in V:
            y = B.label[p,i]
            v = P[p,i]
            if kind[i] == square: e[p] = (v-y)^2
            if kind[i] == absolute: e[p] = abs(v-y)
            if kind[i] == class: require y in 1..width[i] and set e[p] = -v[y]
            if kind[i] == binary:
                require y in {0,1}
                e[p] = softplus(-v) if y == 1 else softplus(v)
            if kind[i] == normal:
                require y is a unit vector
                e[p] = 1 - dot(v,y)
        L[i] = sum(e[p] for p in V) / size(V)
    return L

# State X holds theta, model optimizer O, buffers U, stream R, controller C
# and completed update count t. All operations use copies until commit.
# Failure before fit (e.g. calibration) returns the unchanged initial state.
# Failure during prediction returns an error without a partial prediction.
# clip is absent or a positive limit for a named shared parameter subset J.
# period is a positive integer. paired and release are alternative probe policies.
step(X,B,rate,clip,period,policy):
    C = X.C
    require C.mode != criticMultiply
    P,U1,R1 = forward(X.theta,X.U,X.R,B,train)
    F,saved = combine(losses(P,B),C.xi,C.b,C.eps,C.mode)
    g = grad(F, X.theta)                       # fresh, shared and private together
    if clip present and norm(g[J]) > clip:
        g[J] = g[J] * (clip / norm(g[J]))
    theta2,O2 = advance(X.theta,g,X.O,rate,0)
    U2,R2,C2 = U1,R1,C
    if C.mode in {adaptive,frozenProbe} and X.t mod period == 0:
        without gradients:
            if policy == paired:
                P2,discard,discard = forward(theta2,X.U,X.R,B,train)
            else:
                require policy == release
                P2,U2,R2 = forward(theta2,U1,R1,B,train)
            candidate = feedback(C,saved,losses(P2,B))
            if C.mode == adaptive: C2 = candidate
    return (theta2,O2,U2,R2,C2,X.t+1)

# Optional training-only calibration for a larger common offset, before fit.
# Cal is a fixed nonempty list of complete training batches in model units.
# losses produces one scalar per task per batch. Calibration reads no held-out data.
# Use the ordinary median (mean of central pair for even size). No model state changes.
calibrated(X,Cal):
    for task i: A[i] = []
    for B in Cal:
        P,discard,discard = forward(X.theta,X.U,X.R,B,eval)
        d = stop(losses(P,B)) - X.C.b
        require all d >= 0
        for task i: append d[i] to A[i]
    candidates = positive values among [median(A[i]) for task i]
    if candidates empty: return X
    return copy of X with C.eps = max(X.C.eps,min(candidates))

# Plan is a finite ordered sequence of realized batches and positive model rates.
# Keep task keys, preprocessing and configuration fixed and stored with the run.
# On resume use the last complete state and its next plan entry. No pending pair.
fit(X,Plan,clip,period,policy):
    for j from X.t+1 to length(Plan):
        B,rate = Plan[j]
        try:
            Z = step(X,B,rate,clip,period,policy)
            require valid finite Z including buffers, moments and counters
        on failure: return failed, X, j
        X = Z
    return complete, X, end

predict(X,query):
    P,discard,discard = forward(X.theta,X.U,X.R,query,eval)
    for (p,i) in P:
        if kind[i] == class: output[p,i] = smallest index maximizing P[p,i]
        else if kind[i] == binary:
            r = sigmoid(P[p,i])
            output[p,i] = (r, integer(r > 0.5))
        else: output[p,i] = P[p,i]            # in model units
    return output in original object, site and task order

# Initialize X once, with xi=zeros(K), t=0 and separate empty optimizer histories.
# At deployment retain model, buffers, task specification and input/output transforms.
if fresh and calibrate: X = calibrated(X,Cal)
status,X,j = fit(X,Plan,clip,period,policy)
if status == failed: return failure at j with last complete X
return predict(X,query)
```

### Check the order by hand

Use one site, two absolute-error tasks, $b=(0,0)$ and an exaggerated $\epsilon=1$ for arithmetic. Let the encoder return one trainable scalar initially zero. Both head slopes are one, both biases zero and the labels are $(-1,3)$. With uniform $z$, gaps $(2,4)$ give $S=3/8$ and $w=(2/3,1/3)$. Both scalar constructions give a shared gradient $2/3-1/3=1/3$, bias gradients $(2/3,-1/3)$ and zero slope gradients because the feature is zero. A plain model step of $0.3$ makes the feature $-0.1$ and biases $(-0.2,0.1)$. Prediction at this point returns $(-0.3,0)$.

Now the same batch yields gaps $(1.7,4)$. The feedback is $(u,-u)$ with $u=\log(20/17)/4\approx0.04063$. A plain unit logit rate yields $(-u,u)$ while Adam at $0.025$ gives approximately $(-0.025,0.025)$ from zero history. On the repeated batch, the plain controller gives task two more softmax mass, yet its raw coefficient is $1/(1+(4/1.7)e^{-2u})\approx0.3155$, **below** its former third. Checking just the printed softmax would miss this. Reusing pre-step losses would give $h=0$. On a different batch with labels $(-2.3,1)$ at the same new model, gaps become $(3,2)$, exaggerating the apparent advantage of task two and reversing the feedback sign.

**Training mode matters.** The [scene trainer](https://github.com/Cranial-XIX/FAMO/blob/0a6ad06dbdd55fce73ec01e3a175c2498cd1e5e9/experiments/nyuv2/trainer.py#L115-L155) and [attribute trainer](https://github.com/Cranial-XIX/FAMO/blob/0a6ad06dbdd55fce73ec01e3a175c2498cd1e5e9/experiments/celeba/trainer.py#L85-L109) run a second training forward with gradients disabled. [Batch normalization](https://github.com/pytorch/pytorch/blob/v1.12.1/torch/nn/modules/batchnorm.py#L139-L177) can still update its buffers. For a running mean initially zero with momentum $0.1$, two observed means of 10 then 12 give $1$ then $2.1$. A deployment model retaining only the first update uses $1$. Independent dropout masks, if present, add a second source of variation. Merely switching the second call to evaluation changes the measurement function.

Use `release` for that source behavior and `paired` to test one persistent statistics update with identical random draws. The latter starts from the original buffers, recomputes batch statistics at the new weights, discards the probe's writes and advances the stream once. It requires reproducible draw order and no hidden mutable state. Use the same already augmented batch, valid labels and reduction on both calls. With running means the two policies need not preserve later predictions. Compare both against a fixed-logit run with matched extra buffer updates to separate feedback from statistics changes.

**Errors and resume.** If a task has zero valid pixels, fail before dividing. If the first loss is $-2$ and the known bound is $-3$, the gap is $1+\epsilon$. If the post-step loss violates that bound, reject both updates and all buffer writes. A zero loss at its bound is legal with representable $\epsilon$. Use at least 32-bit floating point for gaps, log differences, moments and normalization. Check near-cancellation in higher precision. Never repair an invalid bound by silently clipping gaps. If no reliable finite bound exists, use a raw objective outside this controller.

Save model, buffers, both optimizers including counters, logits, ordered task definitions, bounds, scales, scheduler, random streams and data position together at a completed step. If an in-place implementation cannot keep candidates private, restore all from the last valid checkpoint and replay to the failure boundary. Do not apply feedback after a skipped model step. This recovery policy costs memory or replay time. The source trainers' saved statistics alone do not implement it.

## A different caller in reinforcement learning

The authors' [Soft Actor-Critic adaptation](https://github.com/Cranial-XIX/FAMO/blob/0a6ad06dbdd55fce73ec01e3a175c2498cd1e5e9/mtrl_files/famo.py#L333-L430) balances **critic errors across environments**. A critic predicts expected return for an action. Two predictors share one target, held fixed through both measurements. Policy and entropy-temperature losses use ordinary row averages. This avoids taking logs of possibly negative actor losses.

The released critic **multiplies** the weighted log sum by $S$, whereas Equation 11 and the supervised code divide. Thus the raw coefficients sum to $S^2$. For equal logits and gaps $(1,4)$ the normalized weights are $(0.8,0.2)$ and the released coefficients are $(0.3125,0.078125)$. They share a direction, with a ratio $25/64$ in magnitude. A plain step on raw gradients $(1,-1)$ along one coordinate subtracts $0.6$ times the rate versus $0.234375$ times the rate. Different gaps across steps and Adam history preclude assuming equivalent updates. Preserve this switch for a controlled comparison. The paper does not establish which revision generated Table 4.

```text
# One replay batch B has transition keys and rows (env,state,action,reward,
# next_state,live), where live is zero at a terminal and one otherwise.
# env indexes fixed tasks 1..K. No trainable encoder is shared with the actor here.
# The host supplies deterministic twin scalar critics Q(W,s,a,env) per row,
# and a reparameterized actor draw(A,s,env,R) returning bounded actions,
# their scalar log densities per row, and the advanced random stream.
# actorCenter is the host actor's deterministic action in the same coordinates.
# W, target Wbar (initial copy), actor A, log temperature l (initial zero)
# and their separate optimizers OW, OA, Ol persist. Wbar has no optimizer.
# C has b=zeros, eps=1e-8, Adam logits starting at zero, mode criticMultiply
# for the release or adaptive for Equation 11. Model rates and discount fixed here.
# d is action dimension, discount in [0,1], tau in (0,1]. Row operations are aligned.
criticLoss(W,B,target,before):
    Q1,Q2 = Q(W,B.state,B.action,B.env)
    e = (Q1-target)^2 + (Q2-target)^2
    if before: require mean_rows(e) <= 1e8
    for i in 1..K:
        I = row indices with B.env == i
        require size(I) > 0
        L[i] = sum(e[j] for j in I) / size(I)
    return L

robotStep(Y,B):
    unpack Y into W,Wbar,A,l,OW,OA,Ol,C,R
    require all and only configured tasks occur in B
    temp = exp(l)
    require temp > 0
    without gradients:
        nextAction,nextLog,R1 = draw(A,B.next_state,B.env,R)
        Q1,Q2 = Q(Wbar,B.next_state,nextAction,B.env)
        target = B.reward + B.live * discount * (min(Q1,Q2) - temp*nextLog)
    F,pair = combine(criticLoss(W,B,target,true),C.xi,C.b,C.eps,C.mode)
    W2,OW2 = advance(W,grad(F,W),OW,criticRate,0)
    without gradients:
        C2 = feedback(C,pair,criticLoss(W2,B,target,false))
    action,logp,R2 = draw(A,B.state,B.env,R1)
    a,b = Q(stop(W2),B.state,action,B.env)     # retain derivative through action
    actorLoss = mean_rows(stop(temp)*logp - min(a,b))
    A2,OA2 = advance(A,grad(actorLoss,A),OA,actorRate,0)
    tempLoss = mean_rows(exp(l)*stop(-logp+d))
    l2,Ol2 = advance(l,grad(tempLoss,l),Ol,tempRate,0)
    require exp(l2) > 0
    Wbar2 = (1-tau)*Wbar + tau*W2
    return (W2,Wbar2,A2,l2,OW2,OA2,Ol2,C2,R2)

# min on two critics is per row, splitting ties equally for differentiation.
# Each successful step updates actor, temperature and target once.
# All host-provided parameters, optimizer states and model rates follow advance.
# low and high are vectors of environment action limits in the actor's coordinates.
# Saved target, sample keys and environment indices are identical on both critic passes.
for B in a finite recorded replay sequence:
    try:
        Z = robotStep(Y,B)
        require finite valid Z including moments and counters
    on failure: return failure with unchanged Y and replay position
    commit Y = Z and advance replay position
for query key p with known environment:
    action[p] = clamp(actorCenter(Y.A,state[p],env[p]), low, high)
return actions in query key order
```

Here the caller assumes a fixed replay sequence for inspection. For live training also persist the replay buffer, sampler and environment state needed for continuation. The [launch script](https://github.com/Cranial-XIX/FAMO/blob/0a6ad06dbdd55fce73ec01e3a175c2498cd1e5e9/mtrl_files/run.sh#L3-L8) uses ten environments, batch 1,280, two million steps, shared temperature, identity encoder, $\beta=0.025$ and $\gamma=0.01$. The [configuration](https://github.com/Cranial-XIX/FAMO/blob/0a6ad06dbdd55fce73ec01e3a175c2498cd1e5e9/mtrl_files/famo_state_sac.yaml#L19-L26) gives discount $0.99$, target mixing $0.005$ and both update frequencies one. Its controller defaults are overridden. The host supplies model learning rates. The [release guard](https://github.com/Cranial-XIX/FAMO/blob/0a6ad06dbdd55fce73ec01e3a175c2498cd1e5e9/mtrl_files/famo.py#L377-L385) checks the mean twin error over rows before the step. The portable caller also checks finiteness at both measurements. The source compresses losses to present environments but keeps all logits. Require complete coverage in fixed order. For environment keys $(2,1,2)$ with summed twin errors $(9,4,1)$ feed $(4,5)$ into `combine`. Supplying $(4,10)$ changes the weights merely because the sampler repeated an environment. Omitting task one leaves no progress measurement for it.

## What the experiments establish

[Figures 1–2 and Appendix D](https://proceedings.neurips.cc/paper_files/paper/2023/file/b2fe1ee8d936ac08dd26f2ff58986c8f-Paper-Conference.pdf#page=2) show why relative progress might matter. Two surfaces over the same two coordinates have very different ranges. The average resembles the larger surface. The paper reports that five FAMO paths reach the plotted tradeoff frontier, while one equal-loss Adam run misses. The broken time axis labels 50,000 steps at 33 seconds for Adam, 39 for FAMO and 995 for Nash multitask learning (Nash-MTL). Read the labels cautiously. The lower plots put task one on the larger range, although Appendix D scales task one by $0.1$. The raw functions can be negative. Bounds $(-2,-20)$ are safe by inspection because the two gates are nonnegative, at most one is active, the quadratic branches are bounded below by $-20$ and the floored log branches exceed $-20$. These are derived choices. The historical shift is unclear.

[Tables 1–3 and 5–7](https://proceedings.neurips.cc/paper_files/paper/2023/file/b2fe1ee8d936ac08dd26f2ff58986c8f-Paper-Conference.pdf#page=8) report three-seed supervised means. A negative relative drop $\Delta_m$ improves over separate single-task models. Average the signed percentage differences from each positive single-task reference, negating for higher-is-better metrics. The [scene calculation](https://github.com/Cranial-XIX/FAMO/blob/0a6ad06dbdd55fce73ec01e3a175c2498cd1e5e9/experiments/nyuv2/utils.py#L62-L82) weights nine metrics equally, giving normals five votes, depth two and segmentation two. It yields $-4.10\%$ from the printed means. Mean rank gives a different comparison and depends on the roster.

| Supervised task set | Equal-weight drop | FAMO drop ± standard error | Nash-MTL drop | Printed mean rank, FAMO vs Nash-MTL |
|---|---:|---:|---:|---:|
| NYU-v2 indoor scenes, three tasks | 5.59% | −4.10 ± 0.39% | −4.04% | 3.44 vs 2.11 |
| QM-9 molecular properties, eleven | 177.6% | 58.5 ± 3.26% | 62.0% | 3.27 vs 2.09 |
| Cityscapes street scenes, two | 14.11% | 8.13 ± 1.98% | 6.82% | 6.25 vs 2.00 |

The small advantage over Nash-MTL on indoor relative drop coexists with lower segmentation mean intersection over union, 38.88 versus 40.13. On molecules, the sum-of-logs baseline already brings the drop to 77.8%. This makes normalization a plausible contributor. Table 2 still leaves a large deficit relative to separate models. Cityscapes uncertainty weighting scores 5.89%. The reported standard errors belong to FAMO alone. Appendix E attributes baseline numbers to prior work. [Nash-MTL](https://arxiv.org/pdf/2202.01017v2#page=8) covers these three sets and robot learning. The numbers do not constitute matched paired tests.

**The printed ranks need care.** Ranking all multitask rows by each column of the printed means reproduces 3.44 on NYU-v2. For QM-9 even the best place in a tie gives FAMO $46/11\approx4.18$ under the stated one-based convention. The eleven reported mean ranks sum to 54.99, close to 55 for ranks starting at zero and far from 66 for ranks starting at one with averaged ties. On Cityscapes the printed task means give FAMO 5.75 instead of 6.25. Raw seeds, rank convention and aggregation order are needed before using small rank differences.

For CelebA's 40 binary attributes, Table 3 prints 1.21 under mean rank and 4.72 under percentage drop for FAMO. Another row has rank 0.84, impossible under the stated one-based definition. Figure 5 and Table 7 instead label 1.21 as drop, the latter reporting a standard error of 0.24. The entries headed percentage drop sum to 78, the expected sum of ranks 1 through 12 with averaged ties. The entries headed rank sum to 47.92. A column reversal is plausible. The checked Nash-MTL paper provides no corresponding CelebA table. Do not use these columns to certify a margin without per-attribute scores and a recomputation.

[Table 4 and Figure 3](https://proceedings.neurips.cc/paper_files/paper/2023/file/b2fe1ee8d936ac08dd26f2ff58986c8f-Paper-Conference.pdf#page=9) cover ten Meta-World manipulation tasks. Mean success over ten runs is $0.83\pm0.05$ for FAMO and conflict-averse gradient descent, versus $0.49\pm0.07$ for the shared baseline. Nash-MTL every step reports $0.91\pm0.03$ originally and $0.80\pm0.13$ in the authors' reproduction. The training curves overlap. The time bars show relative costs 11, 2 and 1.5 for Nash-MTL applied every 1, 50 and 100 steps versus 1 for the plotted FAMO run. The table does not justify attributing the gap to feedback alone.

### Cost in the actual training loop

[Figure 4](https://proceedings.neurips.cc/paper_files/paper/2023/file/b2fe1ee8d936ac08dd26f2ff58986c8f-Paper-Conference.pdf#page=10) reports FAMO epoch times of 1.07, 1.02, 1.17 and 3.43 times linear scalarization on Cityscapes, NYU-v2, QM-9 and CelebA. The molecule timing panel says nine tasks while the table and released list have eleven. The comparison changes architecture and workload along with task count. It cannot provide a scaling curve at fixed model size.

For a forward with all heads costing $F_K$ and a joint model backward costing $B_K$, budget approximately $2F_K+B_K$ plus the model optimizer and $O(K)$ controller work. The one backward pass avoids a materialized $p\times K$ gradient matrix. The constant count assumes that all task losses can come from the same input pass, as in footnote 1. Activations, labels, heads, logits, bounds, histories and moments still consume space. Immutable candidate model and optimizer copies can add $O(p)$ storage. Retaining every batch loss for $T$ steps, as some trainers do, adds $O(TK)$. Validation needs one ordinary forward per batch and metric accumulation. Inference needs only the requested trained outputs and their dependencies.

A later [MFTCoder account, page 16](https://arxiv.org/pdf/2311.02303#page=16) reports substantially higher cost without commensurate benefits, despite the positive [FAMO repository note](https://github.com/Cranial-XIX/FAMO/blob/0a6ad06dbdd55fce73ec01e3a175c2498cd1e5e9/README.md#L8). Its description of double backpropagation does not identify two necessary **model** backward passes. The authors' supervised code differentiates a second time only through a length-$K$ softmax. Measure full updates, peak memory and validation quality at equal elapsed time before transferring a speed claim.

## Choose a starting configuration and test changes

The [experiment options](https://github.com/Cranial-XIX/FAMO/blob/0a6ad06dbdd55fce73ec01e3a175c2498cd1e5e9/experiments/utils.py#L119-L137) pass the logit rate and decay explicitly. The [standalone example](https://github.com/Cranial-XIX/FAMO/blob/0a6ad06dbdd55fce73ec01e3a175c2498cd1e5e9/famo.py#L10-L21) defaults to $\gamma=0.01$, the benchmark class to $10^{-5}$ and Algorithm 2 to $0.001$. Use the actual launch settings as historical anchors. The four supervised scripts default to Adam on both parameter sets, logit rate $0.025$, loss offset $10^{-8}$ and the following model settings. None explicitly warms up.

| Host and measured supervision | Model rate, batch, duration | Logit decay |
|---|---|---:|
| [NYU-v2](https://github.com/Cranial-XIX/FAMO/blob/0a6ad06dbdd55fce73ec01e3a175c2498cd1e5e9/experiments/nyuv2/trainer.py), attention over SegNet, classification, depth absolute error and one minus normal alignment | $10^{-4}$, 2, 200 epochs, halve after 100 | 0.001 |
| [Cityscapes](https://github.com/Cranial-XIX/FAMO/blob/0a6ad06dbdd55fce73ec01e3a175c2498cd1e5e9/experiments/cityscapes/trainer.py), same host family without normals | $10^{-4}$, 8, same schedule | 0.01 |
| [QM-9](https://github.com/Cranial-XIX/FAMO/blob/0a6ad06dbdd55fce73ec01e3a175c2498cd1e5e9/experiments/quantum_chemistry/trainer.py), graph encoder, standardized squared errors for fitting, absolute errors in reporting units for evaluation | $10^{-3}$, 120, 300 epochs, validation drop plateau factor 0.7, patience 5, floor $10^{-5}$ | 0.001 |
| [CelebA](https://github.com/Cranial-XIX/FAMO/blob/0a6ad06dbdd55fce73ec01e3a175c2498cd1e5e9/experiments/celeba/trainer.py), shared convolutional features, 40 binary cross-entropies | $3\times10^{-4}$, 256, 15 epochs, constant | 0.001 |

The standalone helper clips supplied shared gradients **after** backward. Its demonstration passes no subset. [The benchmark base method](https://github.com/Cranial-XIX/FAMO/blob/0a6ad06dbdd55fce73ec01e3a175c2498cd1e5e9/methods/weight_methods.py#L68-L81) invokes clipping **before** backward. With cleared model gradients it cannot limit the new FAMO gradient. Set `clip` absent for that comparison. If testing clipping, apply it after backward on a named subset, optionally starting at the helper's norm limit of one. The portable rule uses a single exact Euclidean cutoff. The [library helper](https://github.com/pytorch/pytorch/blob/v1.12.1/torch/nn/utils/clip_grad.py#L34-L56) adds $10^{-6}$ to the norm in the divisor. Track clipping frequency and private gradient sizes.

**Transfer an existing model first.** For aligned regression outputs, use one valid observation per object and task. For dense outputs keep separate pixel masks and normalize per task. In a new scene implementation use annotation validity, since the release's nonzero channel-sum mask can reject a valid normal such as $(1,-1,0)/\sqrt2$. The [NYU-v2 loader](https://github.com/Cranial-XIX/FAMO/blob/0a6ad06dbdd55fce73ec01e3a175c2498cd1e5e9/experiments/nyuv2/data.py#L23-L53) also interpolates normals, which can change their lengths. The portable host expects unit labels. Normalize valid nonzero vectors after augmentation and mark zero vectors invalid before loss reduction. For graph targets fit each mean and positive standard deviation on explicitly indexed training rows only. The released `train_dataset.data.y` can refer to full storage under [PyTorch Geometric subset semantics](https://pytorch-geometric.readthedocs.io/en/latest/_modules/torch_geometric/data/in_memory_dataset.html). Check the installed version and row membership before claiming isolation. Undo scaling for predictions as below.

```text
# For the standardized scalar regression host only. Training rows precede any
# transformations. Fit once on valid training labels for each original task key.
# Start with kind=square, b=zeros and untransformed labels in each batch copy.
if fresh:
    for task i:
        V = valid raw training labels of task i, each original key counted once
        require size(V) >= 2
        mu[i] = mean(V)
        sd[i] = sqrt(sum((v-mu[i])^2 for v in V) / (size(V)-1))
        require sd[i] > 0
else: restore X,mu,sd and the same original plan with its position
for batch copy B in Plan and, if calibrating, in Cal:
    for each valid key p and task i:
        B.label[p,i] = (rawTrainingLabel[p,i]-mu[i]) / sd[i]
if fresh and calibrate: X = calibrated(X,Cal)
status,X,j = fit(X,Plan,clip,period,policy)
if status == failed: return failure at j with last complete X
Z = predict(X,query)
for each (p,i) in Z:
    raw[p,i] = sd[i]*Z[p,i] + mu[i]
return raw in original object and property order, storing mu and sd with the model
```

For training labels $(1,3)$, the scale is $\sqrt2$. A prediction of one returns $2+\sqrt2$ in input units. For images, `predict` instead returns classes, depth or unit normals by site or per-attribute probabilities and decisions. The classification cutoff in the attribute trainer is strict. Do not transfer if only one task is observed per batch and other losses cannot be evaluated. Padding them with zeros would allocate large inverse-gap coefficients to absent tasks. Combining microbatch averages after taking logs also changes the objective. Pool the sums and counts by task before the transform and retain the gradient graph or recompute with globally fixed coefficients. For losses 1 and 9, the log of their mean is $\log 5$ while the mean log is $\log 3$. Different normalization groups can also change the forward itself.

**Controlled adoption.** Keep the deployed input transforms, trunk, heads, keys and running statistics intact. Switching only the optimizer preserves evaluations immediately. For a fair branch from a checkpoint copy the same model and optimizer history to all candidates, or restart the model optimizer in every branch if the objective scale changes substantially. Initialize new controller state independently. Uniform logits do not preserve the first equal-weight gradient. Distinct gaps, gradients or feedback can break symmetry immediately. Perfectly identical tasks remain symmetric under matched deterministic updates. No additional network or head is needed. A new target requires its own head, aligned labels and a fresh weighting problem. Exclude that capacity change from the initial test.

1. Match data order, duration, peak model rate, any host warmup, learning-rate schedule, decay and clipping. Compare `mean`, `logsum`, `frozen` and `adaptive` with period one. Use `sum` when matching the [released linear baseline](https://github.com/Cranial-XIX/FAMO/blob/0a6ad06dbdd55fce73ec01e3a175c2498cd1e5e9/methods/weight_methods.py#L296-L337). Its unshifted log control coincides with `logsum` only when gaps equal raw positive losses. Use `frozenProbe` for an extra forward with discarded feedback in the frozen control when matching running statistics and compute. This isolates the learned controller from raw gradient rescaling.
2. On development data select first by required task floors, then by a declared metric such as smallest relative drop, then by lower measured training cost and earlier checkpoint. If none qualifies keep the incumbent. Evaluate the locked selection on untouched test data. The paper says it selected $\gamma$ by validation loss. The released scene trainers show test reporting, the attribute trainer selects epochs by mean validation F1 score (the harmonic mean of precision and recall for each attribute, averaged across attributes) and the graph trainer uses validation drop. The exact historical selection cannot be reconstructed from those scripts alone.
3. Retune under equal budgets separately. In Figure 5, moving $\gamma$ from $10^{-4}$ through $10^{-3}$ to $10^{-2}$ changes Cityscapes drop from 36.08 to 19.62 to 8.13%, while QM-9 gives 91.03, 58.50 and 86.86%. Try those values first for similar scales. Record $D,z,w,q$, validation per task, update norms and elapsed time. If $z$ oscillates with batch noise, test half the logit rate or stronger decay separately. If all branches overshoot, halve the model peak before extending the schedule. If only early steps are unstable, compare the host warmup with a linear ramp over the first 5% of the same steps. These are proposed tests. A failed retuning budget cannot identify the cause.

### Select a complete training run

For a new comparison keep validation data separate from the training-only calibration batches. Use a fixed finite set of candidate recipes and checkpoints, record individual task outcomes and declare hard requirements in advance. The following optional rule uses fixed, strictly positive single-task references. A positive signed change means deterioration. Supply a maximum allowed deterioration per metric. This code operates on the portable supervised host. It leaves the original historical validation procedures separate.

```text
# Trials are ordered by a unique recorded identifier. Each gives a fresh X and its own Plan
# with fixed batch order, completed-step checkpoints and a positive base rate for
# each step. An optional ramp multiplies that rate by j/warm on steps 1..warm.
# Model transforms and the held-out split are identical across these trials.
# For standardized tasks invert output scaling before scoring against raw targets.
# metrics is the host's fixed vector of scalar validation or test measures,
# computed over the whole keyed split. All values, references and limits are finite.
# sign[k] = -1 for a higher-is-better metric, +1 otherwise. ref[k] > 0.
# Cost is elapsed training time including calibration through that snapshot.
# Store candidate records with fields (score,cost,j,id,X,M). All use the same scales.
# If a calibration or development score fails, stop this trial. Keep earlier valid
# snapshots. Failure of the locked test evaluation yields no test result or reselection.
select(trials, validation, test):
    candidates = []
    for trial in trials:
        X,Plan,clip,period,policy,warm = trial.settings
        if trial.calibrate: X = calibrated(X,trial.Cal)
        for j in 1..length(Plan):
            if j <= warm: Plan[j].rate *= j / warm
        for j in trial.checkpoints in increasing order:
            status,X,k = fit(X,Plan[1..j],clip,period,policy)
            if status == failed: break
            cost = cumulative training time for this trial excluding scoring
            P = predict(X,validation.inputs_with_keys)
            if standardized: P = P*sd + mu               # by property
            M = metrics(P,validation.raw_labels)
            change = 100 * sign * (M - ref) / ref
            if all change <= limit:
                append (mean(change),cost,j,trial.id,copy(X),M) to candidates
    if candidates empty: return keep_incumbent
    pick = candidate with smallest first four fields in lexicographic order
    P = predict(pick.X,test.inputs_with_keys)
    if standardized: P = P*sd + mu
    return pick.X, pick.M, P, metrics(P,test.raw_labels)

# Each trial's Plan and Cal already use model units. References come from validation.
return select(trials,validation,test)
```

For example, an error falling from 2 to 1 and an accuracy falling from 0.8 to 0.7 give changes of $-50\%$ and $+12.5\%$. Their average looks favorable. A 10% accuracy deterioration limit rejects this candidate before test evaluation. The score gives each listed metric one vote. Use one declared measure per task if a nine-column scene average overweights normals for the intended application.

### Two focused changes worth testing

* **A nearly solved task monopolizes the raw coefficient.** Moving the common positive offset in `gaps` changes both weighting and feedback. For nonnegative losses try a fixed larger offset in training units, chosen using only training gap quantiles, for example the smallest positive task median on a fixed training sample. Compare with the same offsets in `frozen`. At excess losses $(0,1)$ before the offset, equal logits and an offset of $0.1$ give the first share in this example as $1.1/1.2$. This costs one calibration pass if no training statistics exist. It can erase meaningful late progress. Reject it if task floors or validation decline. A multiplicative change of loss units preserves the unnormalized log gradient only if bounds and offset scale too. Even then $S$ and the plain step length can change.
* **The probe dominates cost.** Try `period=2` in `step` against period one. At $t=0$ measure both sides and update the logits. At $t=1$ use fresh gaps and the saved logits, leaving their moments and decay untouched. At $t=2$ measure a new pair. Never compare against $t=0$. The average forward count tends to 1.5. This weakens feedback and changes its time scale. Reject the change if task regressions outweigh the measured savings. A cheaper epoch-ratio method is also a meaningful control when a second measurement is impossible.

## Remaining gaps and review

The toy shift, exact historical training states and seed aggregation, inconsistent ranks, CelebA metric labels, molecule timing task count and correspondence between robot code and Table 4 remain unresolved. The portable safeguards and trial settings have no measured advantage here. Sources and hand traces establish what to implement and what to check. They cannot establish successful execution or generalization.

Source and visual checks
