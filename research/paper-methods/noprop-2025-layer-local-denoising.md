# NoProp: train a classifier by denoising its labels one block at a time

A NoProp classifier can fit its seventh block before running any of its first six. For a labeled training image it constructs the seventh block's input directly by adding a specified amount of Gaussian noise to the class embedding. The block sees the image, predicts the clean embedding and receives an ordinary local gradient. At prediction time the true class is unavailable. The first block starts with noise and each subsequent block must consume the state its predecessor actually produced. This asymmetry trades training dependencies for a prescribed representation and a sequential prediction cost.

This was demonstrated on image classification. Under the fixed one-hot setting on CIFAR-10, discrete NoProp obtained 79.25% test accuracy against 79.92% for the authors' end-to-end comparator, with 0.64 GB versus 1.17 GB of allocated training memory. The study did not compare against a tuned, conventional image classifier at matched deployment cost. It also did not time a distributed implementation. Use the method when local training or the memory of a complete update is a real constraint and the prediction chain can meet the inference budget. [Li, Teh and Pascanu, sections 3–4, Tables 1–4](https://arxiv.org/pdf/2503.24322v2#page=7)

## What changed, and what stayed local

The antecedents suggest three different engineering choices. Variational diffusion already gives a closed-form noisy observation of a clean vector at any time, and a reverse transition trained by denoising. CARD already diffuses a supervised response conditional on the input, including one-hot classification, with a pretrained conditional-mean estimator guiding the process. Flow Matching already trains a vector field using a sampled time and endpoints without solving an ordinary differential equation during fitting. NoProp uses a noise-to-label clock, gives the raw image directly to every trainable block, and explores separate parameters for discrete noise levels as an alternative to end-to-end credit assignment. Local classifiers on the successive activations of an ordinary network still require the preceding forward computations. [Variational Diffusion Models, sections 2–4](https://arxiv.org/pdf/2107.00630), [CARD, section 2](https://arxiv.org/html/2206.07275v4#S2), [Flow Matching, sections 3–4](https://arxiv.org/pdf/2210.02747v2), [NoProp, Figs. 1–2](https://arxiv.org/pdf/2503.24322v2#page=6)

| Variant | What one example teaches | Trainable state and deployment |
| --- | --- | --- |
| Discrete-time diffusion (DT) | A block assigned to step $k$ estimates a clean class vector from the image and the state at $k-1$. | Distinct block parameters, fixed cosine schedule, shared output head and optional shared trainable embedding. Apply the blocks in order using a stochastic residual transition. |
| Continuous-time diffusion (CT) | One time-conditioned network estimates a clean class vector at a sampled time. Different times can appear in the same batch. | A common network, trainable noise schedule, shared head and optional trainable embedding. Simulate a diffusion using the same network at many times. |
| Flow matching (FM) | One network estimates the velocity from a noise vector toward a class vector along an interpolating path. A learned codebook also receives a class-separation signal. | Common time-conditioned field. Integrate it from initial noise and classify by the closest final embedding. A linear training head is used for the optional anchor. |

Figure 1 shows the prediction chain, including the skip around each block and the image injection at every step. Figure 2d still has vertical activation arrows even though labels reach each block. Those arrows disappear in Fig. 2e during NoProp training. The representation **between** blocks has prescribed semantics, while a convolutional network **inside** a block can still learn a hierarchy of image features. The architecture makes ordinary local derivatives possible. Neither biological plausibility nor resistance to catastrophic forgetting was measured. [sections 2.1–2.3, 3.1–3.3 and 5](https://arxiv.org/pdf/2503.24322v2#page=3)

## Implement the local predictors

Use $m$ classes, a codebook $E$ of shape $m\times d$, and zero-based class IDs. A training row contains an image $x$ and its class $y$, whose code is $u=E_y$. A training batch preserves row alignment. A fixed one-hot codebook is $I_m$, so $d=m$. For a learned codebook the paper uses orthogonal initialization where feasible or random initialization. For image-size codes its prototype option begins with the training image having the smallest median within-class distance. Compute that choice only within training data. Comparing all class pairs costs quadratic distance work per class; ties can use the earliest training ID. The paper also evaluates random and orthogonal image-size initialization. Figure 3 shows recognizable initial images and much noisier learned pixel arrays. An embedding that can be displayed as an image need not remain a recognizable representative. [sections 2.2–2.3, Figs. 3, 5 and 7](https://arxiv.org/pdf/2503.24322v2#page=17)

**A block consumes a state, then returns either an embedding or a velocity.** Figure 5 distinguishes the two families in more detail than a generic denoising-network label. The following construction gives a reproducible convolution and time-frequency convention where the figure is silent. Parameters with different block or branch names are distinct. In particular, “processed similarly” for image-shaped labels does not establish weight sharing. A row of class logits has length $m$, including when $d\ne m$. For learned embedding rows, use orthonormal rows when $m\le d$; when $m>d$, mutual row orthogonality is impossible. A reproducible fallback is an independent random matrix scaled to give each row expected squared norm one.

Inputs are an image batch `x`, a matching state batch `z` of shape `[B,d]`, optional row times `t`, the codebook, and parameters for one selected block. For DT and the DT hybrid, form batches of at least two rows by merging any single leftover row into the preceding batch. This tutorial requires at least two fitting examples; inference and calibration with frozen statistics accept a single row. This avoids a singleton at the dense batch-normalization layers. Dense and convolution layers include a bias. Tutorial convolutions have stride 1 and no padding. This reproduces the Fig. 5/Table 5 CIFAR-10 count under the stated conventions. `BN` is batch normalization, `drop` uses probability 0.2 during fitting only, and `pool` is $2\times2$ max pooling with stride 2. Distinct occurrences denote separately parameterized layers. `softmax` is across classes. `image_code` requires a matching spatial shape and channel order for the class code.

```text
IMAGE_TOWER(q, family, tiny_DT, branch):
    for c in [32, 64, 128]:
        q = ReLU(conv3x3(q, c))
        if c in [32, 128]: q = pool(q)
        q = drop(q)
    if tiny_DT: q = drop(pool(ReLU(conv3x3(q, 256))))
    q = dense(flatten(q), 256)
    return BN(q) if family == DT else ReLU(q)

BLOCK_LOGITS(x, z, t, family, image_code, tiny_DT):
    h = IMAGE_TOWER(x, family, tiny_DT, image_branch)
    if image_code:
        g = IMAGE_TOWER(reshape_like_image(z), family, tiny_DT, latent_branch)
    else if family == DT:
        s = ReLU(BN(dense(z, 256)))
        g = s + BN(dense(ReLU(BN(dense(s, 256))), 256))
    else:
        g = ReLU(dense(z, 256))
    v = concat_features(h, g)
    if family != DT:
        for j = 0..31:
            angle = t * 10000^(-2*j/64)
            p[:,2*j] = sin(angle); p[:,2*j+1] = cos(angle)
        v = concat_features(v, ReLU(dense(p, 256)))
    for width in [256, 128]:
        v = dense(v, width)
        if family == DT: v = BN(v)
        v = ReLU(v)
    return dense(v, m)

PREDICT(block, x, z, t, family, E):
    l = BLOCK_LOGITS with block's parameters, shapes and flags (x, z, t, family)
    if family == FM: return l @ E
    return softmax(l) @ E
```

Gulrajani and Hashimoto previously used a softmax-weighted sum of learned token embeddings in the Plaid language model. Under squared error the population-optimal output for a given image and noisy state is $\mathbb E[E_y\mid x,z]=\sum_j p(y=j\mid x,z)E_j$. This explains why a normalized mixture is a natural denoiser. The weights themselves need not be unique for affinely dependent codes. NoProp conditions that construction on an external image, with level-specific predictors in DT. The earlier work trains its interior noise schedule to reduce variance of the bound estimate. Algorithm 2 of NoProp updates the schedule in its stated joint objective. [Gulrajani and Hashimoto, sections 2.4 and 3.1–3.2](https://proceedings.neurips.cc/paper_files/paper/2023/file/35b5c175e139bff5f22a5361270fce87-Paper-Conference.pdf#page=3)

The diffusion predictions lie in the convex hull of the embeddings. FM permits signed coefficients, so its output lies in their linear span. A rank-deficient $E$ with $d>m$ cannot represent every velocity in $\mathbb R^d$. This matters particularly for image-size codes, where Gaussian source noise generally has components outside that span. A direction orthogonal to every embedding contributes equally to all squared distances to those embeddings for a given state, so it need not by itself defeat nearest-class decoding. It still prevents exact matching of the full sample velocity in that direction. [Section 2.3.2 and Eq. 11](https://arxiv.org/pdf/2503.24322v2#page=5)

## Derive and fit discrete diffusion

Write $A_k=\bar\alpha_k$ for the cumulative signal fraction, **increasing toward the label**. The paper writes $A_k=\prod_{s=k}^T\alpha_s$. The marginal sampler and signal-to-noise ratio (SNR) are

$$
z_k=\sqrt{A_k}u+\sqrt{1-A_k}\,\epsilon,\qquad S_k=\frac{A_k}{1-A_k}.
$$

For a move from cumulative fraction $P=A_{k-1}$ to $Q=A_k$, put $r=P/Q=\alpha_{k-1}$. Gaussian conditioning of the corruption chain gives the mean $a u+bz_{k-1}$ and variance $cI$. Replacing the unknown $u$ by the network estimate gives the model transition. Equal covariance in the true and model conditionals cancels all terms of their Kullback–Leibler (KL) divergence except the squared mean difference. Its coefficient is $a^2/(2c)=(S_k-S_{k-1})/2$. The noisy endpoint also trains a classifier, and a separate KL term penalizes the difference between the initial label-conditioned Gaussian and the standard normal prior. The negative evidence lower bound has denoising weight one; the tunable $\eta$ changes that relative weight. [Eqs. 3–8, Appendix A](https://arxiv.org/pdf/2503.24322v2#page=14)

Inputs are cumulative fractions $0<P<Q<1$, class vectors `u` and independent standard-normal draws of matching shape on each call. `CE(logits,y)` is negative log softmax at the true class, per row, `sq` sums squared coordinates per row, `mean` averages across examples. `H(z)` is an affine map to $m$ logits. `mode` selects the ordinary linear or the optional equal-prior radial readout, with externally selected $\sigma_h>0$. The latter maps a probability mixture into embedding space before measuring distances. The tutorial keeps endpoints interior, for example $A_k=\delta+(1-2\delta)\sin^2(\pi k/(2T))$, $0<\delta<1/2$; the paper does not specify its cosine endpoint handling. For a first tutorial run set $\delta=0.01$, a starting trial, then tune it together with $\eta$ since near-one fractions enlarge SNR. If the measured initial KL or last-step loss dominates, compare larger and smaller endpoint margins at fixed budget.

```text
NOISE(u, A): return sqrt(A)*u + sqrt(1-A)*normal_like(u)
SNR(A): return A/(1-A)
PRIOR_KL(u, A): return (A*sq(u) + d*(-A-log(1-A))) / 2
COEFF(P,Q):
    require 0 < P < Q < 1
    r = P/Q
    return sqrt(Q)*(1-r)/(1-P), sqrt(r)*(1-Q)/(1-P), (1-Q)*(1-r)/(1-P)
HEAD(z, E, H, mode, sigma_h):
    l = H(z)
    if mode == linear: return l
    require mode == radial and sigma_h > 0
    mix = softmax(l) @ E
    return [-sq(mix - E[j])/(2*sigma_h^2) for each class j]   # per row

FIT_DT(epochs, training_rows, E, A[0..T], blocks[1..T], H, eta, mode, sigma_h):
    for epoch in 1..epochs:
        for k in 1..T:
            for batch (x,y) from a shuffled pass, merging a final singleton as above:
                u = E[y]
                z_in = NOISE(u, A[k-1])
                z_end = NOISE(u, A[T])
                uhat = PREDICT(blocks[k], x, z_in, absent, DT, E)
                rowloss = CE(HEAD(z_end,E,H,mode,sigma_h), y) + PRIOR_KL(u,A[0])
                rowloss += (T*eta/2)*(SNR(A[k])-SNR(A[k-1]))*sq(uhat-u)
                groups = {blocks[k],H}; if E is trainable: add E to groups
                step mean(rowloss) on groups
    return blocks, H, E, A, mode, sigma_h
```

“Step” clears the participating gradients, differentiates once and commits one optimizer update. Every listed parameter group except a fixed codebook is eligible. No other block, including its running normalization statistics or optimizer counters, takes this step. Preserve gradients through a trainable lookup, its noisy input, softmax mixture and target. A lookup in the target produces a direct derivative in addition to the predictor derivative. With fixed $E,A$ the prior KL is constant with respect to all trainable parameters. The affine head can train separately on independently generated endpoints at fixed $E,A$. Its repeated updates in the published sequential schedule still affect the optimizer trajectory.

The $(k,\text{batch})$ order follows Algorithm 1 inside each epoch. Its displayed sampling line names $z_k$ alone, although Eq. 8 requires $z_{k-1}$ and $z_T$. Here each is drawn from its required marginal. Independent draws give the correct expected sum. No sampled earlier block appears in either term. Drawing a uniform $k$ per batch with factor $T$ also estimates the sum, but one pass through the data then gives about $1/T$ as many updates per block as an epoch above. On $J$ batches the displayed loop makes $TJ$ complete local updates per epoch. With a fixed codebook and schedule, serializing private blocks also allows one active block’s optimizer state and activations to reside on an accelerator while the remaining blocks are kept elsewhere. Parameter transfers and final all-block evaluation still count. A simultaneous update of trainable shared parameters should accumulate all contributions on a common parameter snapshot and then update once for that parallel objective. It does not reproduce $T$ sequential Adam updates. With fixed codes, schedule and disjoint private blocks, those private updates need no inter-block activations or gradients. A shared trainable encoder would add another dependency.

**A local hand check.** At $P=0.2,Q=0.5$ the SNR increment is $1-0.25=0.75$. For two classes, $E=I_2$, $y=1$ and equal class logits, $\hat u=(0.5,0.5)$ gives squared error $0.5$. With $T=2,\eta=1$ the denoising contribution is $0.375$ before adding the endpoint and prior losses. Feeding the cleaner fraction $Q$ instead of $P$ would change what information the block can use, even if the scalar multiplier stayed correct.

## Fit one network across continuous time

CT makes a different capacity decision. A single time-conditioned network must estimate clean vectors across every noise level. A learned monotonic schedule changes both the state and the example's loss weight. Choose $\gamma$ decreasing with time, $A(t)=\operatorname{sigmoid}(-\gamma(t))$ and $S(t)=\exp(-\gamma(t))$. Then $S'(t)=-\gamma'(t)S(t)\ge0$. The schedule endpoints in the paper's Eq. 67 occur in reversed subscript order on evaluation. The pseudocode names the actual starting and ending values by their times. It uses a smooth positive-weight network and ordered finite endpoints to implement Appendix B's constraints. These numerical choices are the tutorial's. [Eq. 9, Appendix B, Algorithm 2](https://arxiv.org/pdf/2503.24322v2#page=16)

Inputs are a batch of paired rows, a time-conditioned block, affine head and codebook. `a`, `b`, `c`, `gamma_end` and `gap` are learned schedule parameters; `softplus` means $\log(1+e^s)$ evaluated stably. The strictly increasing network is shared across the batch. Derive its time derivative per example and keep the derivative calculation differentiable with respect to schedule parameters. `squared_norm` and `sq` have the same rowwise meaning. The equations require finite positive variance at both ends and a resolvable positive normalization denominator. Reject an invalid parameter state before using it.

```text
SCHEDULE(t, psi):
    g(s) = sum_j softplus(c[j]) * softplus(softplus(a[j])*s + b[j])
    den = g(1) - g(0)
    require finite(den) and den > 0
    q = (g(t)-g(0))/den
    gamma_start = gamma_end + softplus(gap)
    gamma = gamma_start + (gamma_end-gamma_start)*q
    A = sigmoid(-gamma)
    w = -derivative_wrt_t(gamma)*exp(-gamma)
    require 0 < A < 1 and finite(w) and w >= 0
    return A, w

FIT_CT(batch, block, H, E, psi, eta):
    x,y = batch
    u = E[y]
    t = independent_uniform_times_for_rows(0,1)
    A, w = SCHEDULE(t,psi)
    A0,_ = SCHEDULE(0,psi); A1,_ = SCHEDULE(1,psi)
    zh = NOISE(u,A)                     # each row uses its own fraction
    z1 = NOISE(u,A1)
    uhat = PREDICT(block, x, zh, t, CT, E)
    L = mean(CE(H(z1), y) + PRIOR_KL(u,A0) + (eta/2)*w*sq(uhat-u))
    groups = {block,H,psi}; if E is trainable: add E to groups
    step L on groups
    return updated block, H, E, psi
```

For an explicit tutorial start choose eight hidden units, independent raw $a,b,c$ entries drawn from a zero-mean normal of standard deviation 0.1, an actual $\gamma(0)=\log 99$ and $\gamma(1)=-\log 99$. Set the stored gap to the inverse softplus of their positive difference. These give fractions 0.01 and 0.99 at the boundaries. They do not identify the experimental initialization. Monitor positivity, the minimum difference of adjacent inference fractions, and per-time loss contribution before shrinking the endpoint margin.

The outer CT caller repeats `FIT_CT` once per nonempty training batch per epoch and retains its returned state for the next call. Unlike DT's endpoint sampling, the code for the selected block is the same for every time. Multiplying the **mean** schedule weight by the **mean** squared error changes the objective. For two rows with weights $(1,3)$ and squared errors $(4,0)$, the correct average of products is $2$. The product of means is $4$. Optimizing the schedule also requires derivatives through the sampled state's scale, the endpoint terms and $S'(t)$; treating $S'$ as a constant removes a schedule gradient. A single random time across all rows can estimate an expectation, but has a different variance from the experiment's per-row draws.

## Fit a flow with a velocity target

FM replaces the diffusion target with an endpoint displacement. Draw Gaussian $z_0$, use $u=E_y$ and choose the straight path with mean $(1-t)z_0+tu$. A constant path standard deviation $\sigma_p$ is allowed by Eq. 10. Its derivative target is still $u-z_0$ since the additive noise scale is constant. The paper does not give its experimental value. The tutorial uses $\sigma_p=0$ for a straight conditional path whose endpoints exactly match the sampling prior and clean code. A positive value smooths **both** endpoints; after marginalizing over $z_0$, the training start then has covariance $(1+\sigma_p^2)I$. For this optional smoothed training path, use that larger Gaussian variance when deploying the fitted field. Nearest-code decoding then assigns a noisy endpoint to a class. Even an exact field transports to the blurred distribution. The default tutorial path and reported pure-noise description are distinguished in the classifier below. [Eqs. 10–13 and Algorithm 3](https://arxiv.org/pdf/2503.24322v2#page=20)

Inputs are one batch and the FM field, $E$ and an anchor head $H$. Use the previously defined signed-weight `PREDICT`. The head exists for learning a trainable embedding. The endpoint extrapolation is a training estimate computed at the current time.

```text
FIT_FM(batch, field, E, H, sigma_path=0):
    x,y = batch
    u = E[y]
    z0 = normal_like(u)
    t = independent_uniform_times_for_rows(0,1)
    z = (1-t)*z0 + t*u + sigma_path*normal_like(u)
    v = PREDICT(field, x, z, t, FM, E)
    per_row = sq(v - (u-z0))
    if E is trainable:
        endpoint_guess = z + (1-t)*v
        per_row += CE(H(endpoint_guess),y)
        step mean(per_row) on field, E, H
    else:
        step mean(per_row) on field
    return updated field, E, H and saved sigma_path
```

Repeat `FIT_FM` on successive batches. For scalar $z_0=-1$, $u=1$, $t=1/4$, $\sigma_p=0$, the state is $-0.5$, the target velocity is $2$, and perfect velocity extrapolates to $1$. The anchor distinguishes classes and discourages collapse of jointly learned embeddings. The velocity regression target $E_y-z_0$, the path input and the predicted velocity all depend on a learnable $E$. The anchor uses the fixed integer class $y$. Its gradient reaches the codebook through the extrapolated endpoint and its inputs. With fixed $E$ Algorithm 3 omits it. Signed weights matter even with one-hot codes; a source coordinate above the target needs a negative velocity. A positive-weight mixture as used for diffusion cannot express that. The result on conditional-flow gradient equivalence assumes a fixed path, so it does not by itself characterize the effects of also learning the endpoint codebook. [Flow Matching, Theorem 2](https://arxiv.org/pdf/2210.02747v2)

## Predict without labels

The DT classifier uses the learned posterior mean **and** the schedule's skip coefficient and innovation at every step. An endpoint head consumes the resulting state. For CT the paper describes 1,000 diffusion steps, but gives no solver code. The finite-grid transition below follows from the same Gaussian conditioning as DT applied to the learned schedule between any two grid times. In the continuous limit it gives the diffusion sampler, subject to smoothness and a sufficiently accurate denoiser. It is a reconstruction, not an identification of the original numerical solver. FM uses an ordinary differential equation. Euler's method is a tutorial discretization. It uses the current time step size; reusing the training extrapolation to the endpoint at every step integrates a different path. [Eqs. 3, 6–7 and 10–12, sections 2.3.1 and 4](https://arxiv.org/pdf/2503.24322v2#page=8)

Inputs are an ordered batch of images, saved fitted parameters, and independent standard Gaussian draws, with no labels. Use evaluation mode for every block, with stored normalization statistics and dropout disabled. `N` is a positive inference grid size for continuous methods, with `N=1000` in the published experiments. A tutorial tie policy chooses the lowest class ID. In the diffusion head `mode=linear` for CT. Each image keeps its input row through the chain.

```text
CLASSIFY(x, family, model, N):
    z = standard_normal([number_of_rows(x),d])
    if family == FM:
        require N >= 1 and saved sigma_path >= 0
        z = sqrt(1+sigma_path^2)*z  # equals the standard prior for sigma_path=0
        for i = 0..N-1:
            t = i/N
            v = PREDICT(field, x, z, t repeated across rows, FM, E)
            z = z + v/N
        return per_row_argmin_j(sq(z-E[j]), ties=lowest_ID)
    if family == CT: mode,sigma_h = linear,unused
    else: mode,sigma_h = saved DT readout configuration
    K = T if family == DT else N
    require K >= 1
    for i = 1..K:
        if family == DT:
            P,Q = A[i-1], A[i]
            uhat = PREDICT(blocks[i], x, z, absent, DT, E)
        else:
            t = (i-1)/K
            P,_ = SCHEDULE(t,psi); Q,_ = SCHEDULE(i/K,psi)
            uhat = PREDICT(block, x, z, t repeated across rows, CT, E)
        a,b,c = COEFF(P,Q)
        z = a*uhat + b*z + sqrt(c)*normal_like(z)
    scores = HEAD(z,E,H,mode,sigma_h)
    return per_row_argmax_j(scores, ties=lowest_ID)
```

On the optional positive-width FM path the change to the initial variance is a tutorial extension of Eq. 10. The reported evaluation does not identify the experimental path width. The paper specifies a nearest-embedding decision for FM with no anchor head at deployment.

At $P=0.2,Q=0.5$, the three coefficients are $a\approx0.5303$, $b\approx0.3953$, $c=0.375$. With old state zero, estimate one and a zero realized innovation, the next coordinate is about $0.5303$. Passing one directly to the next block would discard both the transition scale and the stochastic model. For a two-step FM chain with $z_0=0$, constant velocity $1$, codes $(1,2)$ and $\Delta t=1/2$, Euler visits $0.5$ and $1$, returning the first class. Repeating the anchor extrapolation would visit $1$ and $1.5$, a different endpoint. In production fix the number of draws and evaluation policy in advance. The paper repeated inference to estimate variation; five runs per seed are not a five-model vote.

**Optional deterministic CT integration.** Section 2.2.2 identifies an ordinary differential equation with the same one-time distributions as the ideal diffusion. To reconstruct its velocity, differentiate the marginal interpolation $z(t)=\sqrt{A(t)}u+\sqrt{1-A(t)}\epsilon$ holding the sampled pair $(u,\epsilon)$ fixed. Taking the conditional mean given $(x,z,t)$ replaces $u$ by its mean, which an ideal squared-error denoiser estimates. The resulting velocity is
$$
v(z,t\mid x)=\frac{A'(t)}{2(1-A(t))}
       \left(\frac{\hat u(z,x,t)}{\sqrt{A(t)}}-z\right).
$$
The SNR derivative $w$ returned by the schedule gives $A'=w(1-A)^2$. This derives a probability-flow sampler, an alternative to the reported diffusion simulation. Sharing marginals requires an exact denoiser and a matching initial law, and concerns the continuous solution. For finite $A(0)>0$, the distribution given each class is one Gaussian. Given an image, the starting law is a mixture of those Gaussians with class weights $p(y\mid x)$. Deployment instead starts from the standard normal. The objective averages the component-to-prior KL divergences, which upper-bound the image-conditional mixture-to-prior divergence. Their average difference over images is the conditional mutual information $I(Y;Z_0\mid X)$. As the initial signal fraction tends to zero for fixed finite embeddings, the components approach the same prior. A finite grid, approximate denoiser or wrong starting law can all break exact equivalence. [Eq. 9 and §2.2.2](https://arxiv.org/pdf/2503.24322v2#page=4)

Inputs are the fitted CT model with finite increasing schedule, independent Gaussian initial states per input and an integer $N\ge1$. This alternative uses Euler integration; no Gaussian innovations follow the initial draw. The classifier returns one class per image.

~~~text
CLASSIFY_CT_ODE(x, block, H, E, psi, N):
    require N >= 1
    use frozen evaluation parameters and buffers
    z = standard_normal([number_of_rows(x),d])
    for i = 0..N-1:
        t = i/N
        A,w = SCHEDULE(t,psi)
        uhat = PREDICT(block, x, z, t repeated across rows, CT, E)
        v = (w*(1-A)/2)*(uhat/sqrt(A)-z)
        z = z + v/N
    return per_row_argmax_j(H(z), ties=lowest_ID)
~~~

For a single coordinate at $A=1/4,w=2,z=0,\hat u=1$, the velocity is $1.5$. A step of length $1/4$ advances to $0.375$, with no innovation. The stochastic sampler in the main algorithm has a conditional variance at a finite step.

**A code audit that changes the implementation decision.** No release attributable to the original three authors was identified in the supplied paper or proceedings. A public independent reconstruction calls its DT denoiser as the state update and calls its FM endpoint extrapolator at successive times, then applies a learned classifier. The mismatches above are reasons to implement Eqs. 3 and 10–13 and the stipulated inference readouts directly. They provide no evidence that Li et al. used that public code. A subsequent peer-reviewed comparison also explicitly describes having to rebuild the architecture. [Pinned independent implementation](https://github.com/anindex/noprop/blob/2f10b34065ed34a564399b43c9cdc73ba784e35d/noprop/model.py), [DiffusionBlocks, Appendix E.6.1](https://proceedings.iclr.cc/paper_files/paper/2026/file/994c9bc68bc30954f6e5995864f1d92d-Paper-Conference.pdf#page=19)

## What the comparisons support

The following are reported test accuracies in percent. The paper reports means and standard errors over 15 values, from three trained seeds and five inference runs per seed. Those repeats share trained weights. A significance claim based on 15 independent training runs would overstate the evidence. [Tables 1–3](https://arxiv.org/pdf/2503.24322v2#page=9)

| Matched code choice and dataset | NoProp | Authors' comparator | What changes the decision |
| --- | ---: | ---: | --- |
| DT, one-hot, CIFAR-10 | $79.25\pm0.28$ | End-to-end $79.92\pm0.14$ | Useful under a memory constraint. Table 3 reports 0.64 versus 1.17 GB. |
| DT, image-size prototype, CIFAR-10 | $80.54\pm0.20$ | End-to-end $79.58\pm0.44$ | The gain reverses on CIFAR-100, $46.06\pm0.25$ versus $47.80\pm0.19$. |
| DT, prototype, Tiny ImageNet | $25.65\pm0.19$ | End-to-end $31.26\pm0.10$ | A larger case favors end-to-end training for this configuration. Fixed one-hot gives $26.55\pm0.40$ versus $23.83\pm6.7$, a much more variable comparator. |
| CT, one-hot, CIFAR-100 | $33.66\pm0.50$ | Adjoint $25.03\pm0.70$ | Table 3 gives 0.50 versus 6.45 GB. Training epochs, work per update and optimizer differ. |
| FM, one-hot, CIFAR-100 | $6.38\pm4.90$ | CT one-hot $33.66\pm0.50$ | Learned 20-dimensional FM reaches $31.14\pm0.52$ and image-size FM $37.57\pm0.32$. The code geometry, anchor supervision and sometimes encoder structure all change. |

For its ten-block end-to-end control the paper uses the same block and head structures but learns a signed scalar $g_k=\tanh(w_k)$ on the deterministic update $z_k=z_{k-1}+g_k(\hat u_k-z_{k-1})$ after an initial Gaussian draw. A negative gate moves the state away from the prediction. Its gradients pass through the full chain from the supervised output. DT changes both the transitions and the training objective. CIFAR-10 one-hot train accuracy is 95.02% for DT versus 99.98% for end-to-end. Regularization, different transition noise and stochasticity, fewer training dependencies, or incomplete optimization could affect the gap. Compare the same architecture and fixed transition coefficients trained end to end with coupled noise draws, and also report the learned-gate baseline; inspect training and validation together. Comparing DT to historical Forward-Forward, Difference Target Propagation and local forward-gradient rows does not control backbone size or training budget. [§4 and Eqs. 17–19](https://arxiv.org/pdf/2503.24322v2#page=8)

Figure 4 plots test accuracy against cumulative training seconds within each dataset on the same GPU type. The CT line rises rapidly on CIFAR-100, the FM one-hot curve remains low, and the adjoint curve continues improving for longer. These illustrate time to a given accuracy for the shown settings. Table 4 gives batch 128, learning rate and weight decay 0.001, DT AdamW with $\eta=0.1$, CT and FM Adam with CT $\eta=1$. DT trains for 100 epochs on MNIST or 150 on CIFAR. CT/FM train for 100, 500 and 1,000 epochs on MNIST, CIFAR-10 and CIFAR-100. The adjoint uses AdamW for only two, four and four epochs with 1,000 training and inference steps. A claim about the best achievable accuracy at fixed wall time would need separately budgeted tuning, matched devices and validation with a common inference cap. “Time conditioning hurts” is an author hypothesis. CT also shares parameters, removes batch normalization, changes the state pathway and uses a different optimizer. [Fig. 4 and Tables 3–5](https://arxiv.org/pdf/2503.24322v2#page=17)

Figure 6 shows that a radial head can improve the CIFAR-10 prototype result while ranking differently elsewhere. Figure 7 changes initialization at fixed image-size embeddings and finds no stable winner. Switching from one-hot to prototypes changes more than initialization, including embedding dimension, the state encoder, learnability and parameter count. A focused comparison would hold dimension, encoder, steps and data fixed, vary fixed versus learnable codes, and add a matched auxiliary class loss where possible to isolate anchoring. Report actual resident parameters alongside the number updated, peak process allocation, input broadcasting, validation and complete prediction latency. Table 5 lists 1.22M and 1.99M for the CIFAR-10 one-hot and prototype DT entries. The caption leaves the counting unit implicit. A CIFAR-10 input with no padding goes through spatial sizes 32, 30, 15, 13, 11 and 5, giving 819,200 weights in the image projection. Including biases and trainable normalization scale/offset, the image branch has 913,216 parameters, the one-hot latent branch 135,936, and the fusion layers 166,282. One private block therefore has 1,215,434, rounding to the reported 1.22M. With ten such blocks and a shared $10\times 10$ affine head with ten biases, the tutorial has 12,154,450 trainable parameters. The one-hot table is fixed. These counts favor a per-block reading; they are derived from the diagram and do not establish the original allocation measurement. [Figs. 5–7, Table 5](https://arxiv.org/pdf/2503.24322v2#page=18)

A later publication, *DiffusionBlocks*, uses continuous-time experts specializing in intervals of noise. Its Table 6 gives 46.88% on CIFAR-100 against 46.06% DT, 21.31% CT and 37.57% FM for the original prototype comparisons. Only 46.88% is new in that table. The authors rebuilt a time-conditioned DT-style architecture with three overlapping blocks, used AdamW at $10^{-4}$ for 1,000 epochs and evaluated with 1,000 Euler steps. Their public helper partitions the truncated lognormal noise distribution by quantiles. This provides an alternative when a single shared field lacks capacity. It does not isolate the contribution of interval specialization to the 2025 results. [Shing et al., §3.3, Table 6, Appendix E.6.1](https://proceedings.iclr.cc/paper_files/paper/2026/file/994c9bc68bc30954f6e5995864f1d92d-Paper-Conference.pdf#page=9), [official partition helper](https://github.com/SakanaAI/DiffusionBlocks/blob/ade0b08cf7a761b487948921fe2a14eb29039bd1/dblock_modules.py#L6-L47)

## Adapt the method to a deployed classifier

Consider an existing classifier with a frozen encoder $F(x)$ and a trusted affine head $H_0$. A memory limit prevents retraining that encoder. Labels are available for fitting, the class set and order are stable at deployment, and a held-out group of labeled items is available for fitting a small correction. One proposal is to condition discrete denoisers on $F(x)$ and keep the existing logits as an additive path. This is a new hybrid. The reported NoProp results use raw image conditioning and a head trained on label-conditioned endpoints. The hybrid's correction instead sees actual **generated** terminal states. This makes the evaluation question concrete: do the denoisers add predictive value beyond the existing representation and head?

**Conversion.** Copy $F,H_0$ unchanged, including inference normalization buffers, preprocessing and class order. Start with $E=I_m$ and a fixed schedule. Replace the image-tower branch of each new block by its own affine projection of the detached $F(x)$ into 256 features and a rectifier. Use the DT vector state branch and fusion head above. These new weights can use independent variance-scaled random matrices (for example variance $2/\text{fan-in}$ for layers followed by a rectifier), zero biases, unit batch-normalization scales and zero offsets. Initialize a correction matrix $C$ to zero. The old model's logits are then preserved exactly on the same input before training, independent of any noise realization. No original classifier hidden state needs to be embedded in label coordinates.

Inputs are a fitted original model with fixed `F,H0`, disjoint labeled `fit` and `cal` splits, a further validation split for model/step selection, the fixed one-hot code and an increasing schedule. `DRAW` below receives features and keeps independent Gaussian innovations at all transitions. `LOCAL` uses the indicated block's own parameters in the DT code above. Here training omits the constant prior and the independent endpoint-head loss because neither can affect the new blocks under fixed `E,A`. `C` has shape `[m,d]` and acts on the terminal vector without a bias.

```text
LOCAL(k, h, z):
    Hx = ReLU(dense_k(h,256))
    # Use Hx in place of IMAGE_TOWER(x,...) in BLOCK_LOGITS.
    # Run the DT vector z branch, concatenate, and run the same 256,128,m head.
    logits = BLOCK_LOGITS with h-image branch overridden by Hx, z, DT, block k
    return softmax(logits) @ E

DRAW(h):
    z = standard_normal([number_of_rows(h),d])
    for k = 1..T:
        a,b,c = COEFF(A[k-1], A[k])
        uhat = LOCAL(k,h,z)
        z = a*uhat + b*z + sqrt(c)*normal_like(z)
    return z

FIT_HYBRID(fit, cal, F, H0, E, A):
    keep F,H0 in frozen evaluation mode throughout
    initialize new local blocks as specified; C = zeros([m,d])
    for each local-training epoch, then each k=1..T, then each batch (x,y) of fit:
        h = stop_gradient(F(x)); u = E[y]
        estimate = LOCAL(k,h,NOISE(u,A[k-1]))
        step mean((T*eta/2)*(SNR(A[k])-SNR(A[k-1]))*sq(estimate-u)) on block k
    freeze all local blocks and their normalization state in evaluation mode
    for each calibration epoch, then each batch (x,y) of cal:
        h = F(x); z = stop_gradient(DRAW(h))
        scores = H0(h) + z @ transpose(C)
        step mean(CE(scores,y)) on C
    return F, H0, blocks, E, A, C

HYBRID_CLASSIFY(x, fitted):
    restore fitted state in evaluation mode
    h = F(x)
    scores = H0(h) + DRAW(h) @ transpose(C)
    return per_row_argmax_j(scores, ties=lowest_ID)
```

On the first local update, the active block's nonzero inputs and random fusion weights permit gradients within that block. Dead rectifiers or coincident predictions can still give individual zero gradients. $F$, $H_0$, $C$, and all other blocks stay fixed. With $C=0$ the local fitting phase leaves the served logits unchanged. On the first calibration update, the row gradient on $C$ is $(\operatorname{softmax}(H_0(h))-e_y)z^\top$. For $m=d=2$, equal host logits, class 1, and $z=(1,0)$, gradient descent lowers $C_{0,0}$ and raises $C_{1,0}$. This permits a first-step correction despite the zero initialization; the denoisers stay frozen. Before that update a host tie still uses its original tie policy, which the example takes to be the lowest ID. After calibration, predictions can change in both directions.

Fit the host and local branches on training data, reserve separate rows or groups for calibration and subsequent validation, and compare the same test or held-out groups without feeding any labels to `DRAW`. Match the calibration data with a simple additive linear correction directly on $F(x)$ and include the unmodified host. This linear comparator can have a different parameter count. To test whether fitting the denoisers helps, also calibrate the same $C$ on terminal states from randomly initialized, weight-frozen copies of the same blocks. Use the same initialization seeds, calibration split, draw count and compute allowance. Estimate their normalization buffers on the same training inputs in matching active-block order, without parameter updates, then freeze them for calibration and testing. For a local-update budget fixed in advance, first use $T=2$ or $4$ if both fit the measured inference cap; compare these as tutorial trials, not accuracy settings. Hold training-example visits per block constant in one comparison and total elapsed time constant in a separate one. A deeper chain cannot satisfy both budgets for free. Report total local updates, memory, validation passes, calibration passes, prediction draws and encoder calls. A host feature cache may save work only for the exact preprocessing/view and frozen encoder revision; image augmentations require fresh matching features.

Start the new blocks with the historical DT AdamW learning rate and $\eta$ as one control, use fresh optimizer moments, and separately fit $C$ with a validation-selected learning rate. Begin with a constant learning rate; the original Table 4 provides no warmup or decay schedule. Under a fixed retuning budget, try a lower peak rate or short linear warmup if the first high-SNR gradients destabilize fitting. Compare a decay late in training only if validation has stopped improving at steady training loss. Revisit the code scale, endpoint and $\eta$ before extending a run whose final steps dominate all earlier losses. Keep weight decay off the frozen host and, for the calibration control, compare a regularized $C$ against $C=0$ under the same split. Restore optimizer moments, shuffle/noise generator state, current block and batch position, schedule, codebook, heads and normalization buffers for an exact resumed training trajectory. If a proposed update introduces nonfinite parameters, derived schedule values or running statistics, discard that update including its moments/buffers and recover the last finite checkpoint before another draw.

**A lower-risk inference change for the published CT or FM architecture.** Its image branch takes only $x$ and uses the *same* weights at every time. At evaluation, compute that branch once per image and reuse its output at the concatenation in every evaluation. Leave the state and time branches live. For deterministic evaluation and identical Gaussian draws and arithmetic, the concatenated features at time zero are identical, and equality at each subsequent time follows from the same update and innovation. This converts $N$ image-tower calls to one per image at the cost of retaining one 256-feature vector. The state branch, fusion and $N$ integrations still run. DT has separately parameterized towers, and training dropout, normalization updates, augmentations or a changed encoder revision invalidate a naive shared cache. Check logits for identical seeded trajectories and time complete predictions before changing the service. If inference still exceeds budget, compare several finite grids using matched images and starting noise; changes in trajectory and accuracy make fewer steps a quality tradeoff. [Section 2.3 and Fig. 5](https://arxiv.org/pdf/2503.24322v2#page=17)

A frozen feature discards any image detail that $F$ did not encode. No number of label-space steps can recover differences between images with identical $F(x)$ except through random variation, which carries no information about the label. Tasks with no training targets or no deployment-time input accessible to the blocks lack essential inputs. Integer encodings of unrelated classes have arbitrary distances; do not diffuse those scalar IDs as though nearby classes were semantically similar. A changing label inventory requires a new codebook, matching output dimensions and recalibration. Distributed training must account for repeated input dissemination, model copies, normalizer state, shared parameter updates and prediction latency. The published results give no energy, interconnect, exact peak-residency or large-scale throughput measurements.

## Source and review records

The supplied 2025 conference manuscript provides the method, appendix algorithms and reported runs. The 2026 bibliographic record lists a shortened title; the publisher PDF retains the full title and has the same extracted technical text as the supplied arXiv revision. Numerical conventions explicitly labeled as tutorial choices enable implementation without claiming a reproduction of the original training software. The code inspection and independent review concern the document; no model was trained or benchmarked for this report.
