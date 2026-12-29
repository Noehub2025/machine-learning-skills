# Mean Flows for One-step Generative Modeling

## Decision and scope

A generator can cross a curved trajectory in one model call if it learns the **average velocity over the requested interval**. The network receives the current state, the current time and the earlier time. Training uses a derivative to infer the interval target from individual data–noise pairs. Sampling simply subtracts the predicted displacement. This is useful when the serving budget allows one generator call and training can afford forward-mode differentiation. One generator call in latent space still leaves an image to decode.

Geng, Deng, Bai, Kolter and He report a Fréchet Inception Distance (FID) of **3.43** on 50,000 class-conditioned ImageNet samples at $256\times256$, with one generator evaluation, fixed guidance learned in training and a pretrained image codec. The 676-million-parameter generator trained from scratch for 240 epochs. The number measures distributional resemblance in Inception features. It gives neither the time to deliver one image nor the accuracy of any individual transport path. This study reconstructs the original conference paper including its appendix, distinguishes its official JAX implementation from later work, and proposes one conversion for an existing velocity model. [Conference paper, Tables 2 and 4](https://papers.nips.cc/paper_files/paper/2025/file/6d13e085b79d454da5910e4ca82a3d9d-Paper-Conference.pdf)

## From a tangent to a displacement

In the paper's clock, $x$ is clean data at time zero and $e$ is independent standard Gaussian noise at time one. Training can draw a point $z_t=(1-t)x+te$ and its **pair velocity** $q=e-x$ without running a differential-equation solver. Multiple pairs can yield the same $z_t$. Under squared error their mean $v(z,t)=\mathbb E[q\mid z_t=z,t]$ is the marginal instantaneous velocity. The corresponding ordinary differential equation advances along $dz_t/dt=v(z_t,t)$. Straight lines between individual pairs can produce curved marginal trajectories. Integrating a single tangent for a whole unit of time can therefore miss the endpoint even with a correct instantaneous field. [Flow Matching, §§3–4](https://arxiv.org/html/2210.02747v2) · [Earlier repository study](flow-matching-2023-generative-modeling.md)

For two times $0\le r<t\le1$, define the field along that marginal trajectory by

$$
u(z_t,r,t)=\frac{1}{t-r}\int_r^t v(z_s,s)\,ds,
\qquad z_r=z_t-(t-r)u(z_t,r,t).
$$

The continuous diagonal limit is $u(z_t,t,t)=v(z_t,t)$. Keep $r$ fixed and differentiate the displacement with respect to the upper time. The product rule gives

$$
u+(t-r)\big[D_z u\,v+\partial_t u\big]=v .
$$

Here $D_z u\,v$ is the derivative with respect to changing the state in direction $v$. The second term is the partial derivative with respect to $t$ at fixed state and fixed $r$. Integrating this identity along a trajectory recovers the displacement because $(t-r)u$ vanishes at the diagonal for bounded $u$. A network need only predict the finite velocity there. The product supplies the zero-distance boundary. Exact displacement also composes through an intermediate state $z_s$, as the integral splits at $s$. Approximate learned displacements need not compose exactly. [Paper, Eqs. 3–12 and Appendix B.3](https://papers.nips.cc/paper_files/paper/2025/file/6d13e085b79d454da5910e4ca82a3d9d-Paper-Conference.pdf)

Flow Map Matching already learned maps between two times, including an Eulerian map equation with a directional derivative and a direct-training formulation. In its notation, the backward map for this problem is $X_{t,r}(z)=z-(t-r)u(z,r,t)$. Substitution into the Eulerian equation yields the identity above. The parameterization, sampled target and stopped update specify what an engineer must change. Shortcut Models instead train an interval prediction against two shorter predicted moves, the second evaluated at the first move's endpoint. MeanFlow can construct its target at the *current* state. Neither two timestamps nor single-call generation alone identify this method. [Boffi, Albergo and Vanden-Eijnden, §§3.2–3.4](https://arxiv.org/html/2406.07507v1) · [Frans et al., §3 and Algorithm 1](https://arxiv.org/html/2410.12557v1)

## Implement the ImageNet path

The algorithms below use four interfaces. `field` maps one noisy state to a velocity. `loss` supervises it on a batch. `train` commits a parameter update and an exponential moving average (EMA). `sample` uses the averaged parameters to generate images. Linear layers, multihead self-attention, layer normalization, automatic differentiation and the Adam optimizer are standard primitives. The activations are the sigmoid linear unit (SiLU) and the Gaussian error linear unit (GELU). All model operations act independently across examples. ImageNet inputs and labels are shuffled together before assignment of batch roles. All noise draws below are independent unless a draw is explicitly reused.

### 1. Two-time field

Shapes use channels last. One latent $z$ has shape $[H,W,C]=[32,32,4]$. Each $P\times P$ patch becomes one token. $P$ divides both spatial dimensions. Token width $D$ is divisible by four for the two-dimensional position grid and by the number of attention heads, and $H=W$ in the release. Times are real scalars in $[0,1]$. Label $y$ is a class index or the dedicated null index $K$ for $K$ classes. Weights with different subscripts are independent. A fixed two-dimensional sine/cosine grid carries patch positions. `features` below uses 256 scalar components. `linear` includes bias unless a bias is explicitly excluded. For a batch, apply the same field to all rows.

~~~text
features(s):
    f[j] = exp(-log(10000) * j / 128) for j = 0,...,127
    return concatenate(cos(s*f), sin(s*f))

field(theta, z, r, t, y):
    h = t - r
    c_t = linear_t2(SiLU(linear_t1(features(t))))
    c_h = linear_h2(SiLU(linear_h1(features(h))))
    c = c_t + c_h + class_embedding[y]                       # [D]
    patches = nonoverlapping_patches(z, P, row_major=True)   # [HW/P²,P²C]
    a = linear_patch(patches) + fixed_position_grid          # [HW/P²,D]
    for block in theta.blocks in order:
        b1,s1,g1,b2,s2,g2 = split6(block.mod(SiLU(c)))
        k = layer_norm(a) * (1+s1) + b1                     # broadcast over tokens
        a = a + g1 * block.attention(k)
        k = layer_norm(a) * (1+s2) + b2
        a = a + g2 * block.linear2(GELU(block.linear1(k)))
    b,s = split2(final_mod(SiLU(c)))
    packed = output_linear(layer_norm(a) * (1+s) + b)       # [HW/P²,P²C]
    return place_patches_back(packed, P, H, W, C, row_major=True)
~~~

The final projection returns one velocity per input coordinate. The released diffusion transformer uses separate two-layer time embeddings, normalizes each token across features without learned affine parameters (offset $10^{-6}$), and transforms the same conditioning vector separately in every block. Each time embedding maps 256 features to $D$ hidden units and then $D$ outputs. The block's feedforward network uses $4D$ hidden units and an approximate GELU. Its modulation projections and output projection start at zero. The initial field is zero, so a nonzero training residual can train the final projection before gradients reach earlier blocks. Subsequent updates can reach modulation and then the branches as their gates open. These are generator parameters. The pretrained variational autoencoder (VAE) stays frozen. [Official field, lines 31–69 and 108–230](https://github.com/Gsunshine/meanflow/blob/d70cb55d298ee03c53bf6da67bec281082e4e2d9/models/models_dit.py#L31-L230) · [Paper, Appendix A](https://papers.nips.cc/paper_files/paper/2025/file/6d13e085b79d454da5910e4ca82a3d9d-Paper-Conference.pdf)

### 2. Sample the interval and build a stopped target

Each shuffled local batch has $B>0$ examples. Cached training inputs store a posterior mean and **standard deviation**, each $[B,H,W,C]$, plus $B$ original labels. $a=0.18215$ is the released codec scale. For raw continuous data already in model coordinates, omit the posterior draw and scaling. Hyperparameters are the normal time sampler's mean $\mu$ and standard deviation $\sigma>0$, the diagonal fraction $d\in[0,1]$, null-label probability $p_0$, fixed guidance coefficients $\omega,\kappa$ with $0\le\kappa<1$, an inclusive active time interval, loss exponent $p$ and offset $\delta>0$. To disable guidance, choose $(\omega,\kappa)=(1,0)$. `stop` preserves a numeric value while giving it zero parameter derivative. The Jacobian–vector product (JVP) computes the effect of changing all indicated inputs together without forming a Jacobian matrix. The primitive `JVP(f, point, direction)` returns the function output with its usual parameter gradient and the input-directional derivative at fixed parameters. The network has no internal dropout for this ImageNet path.

~~~text
loss(theta, mean, std, original_label, settings, velocity_field):
    x = a * (mean + std * standard_normal(shape(mean)))
    e = standard_normal(shape(x))
    number_null = sum(independent_Bernoulli(p0, count=B))
    for i = 0,...,B-1:
        A, F = sigmoid(normal(mu,sigma)), sigmoid(normal(mu,sigma))
        t, r = max(A,F), min(A,F)
        if i < floor(B*d): r = t
        h = t-r
        z = (1-t)*x[i] + t*e[i]
        q = e[i] - x[i]
        y = original_label[i]
        omega_i, kappa_i = omega, kappa
        if t outside active_interval: omega_i, kappa_i = 1, 0
        g = omega_i * q
        if kappa_i != 0: g += kappa_i * velocity_field(theta,z,t,t,y)
        if 1-omega_i-kappa_i != 0:
            g += (1-omega_i-kappa_i) * velocity_field(theta,z,t,t,K)
        if i < number_null: y, g = K, q
        f(z0,r0,t0) = velocity_field(theta,z0,r0,t0,y)
        pred, slope = JVP(f, (z,r,t), (g,0,1))
        target = stop(g - h*slope)
        energy[i] = sum_over_H_W_C((pred-target)^2)
        term[i] = energy[i] / stop((energy[i]+delta)^p)
    return sum(term) / B
~~~

Why can the implementation use the sampled $q$ in both places? In the unguided case with fixed live parameters, condition on $z,r,t$ (and the class for a labelled field). The sampling of times is independent of the data–noise pair. Write $A=D_z u_\theta$ and $b=\partial_t u_\theta$ for the derivatives at this input, and $h=t-r$. The sampled target is $(I-hA)q-hb$, which is affine in $q$. Its conditional mean is $(I-hA)v-hb$. Thus with ordinary squared loss and a stopped target, the expected parameter gradient of the loss before the optimizer equals the gradient obtained with the plug-in target based on the marginal velocity $v$. The random target still adds residual variance. This calculation does not show that a finite network learns the exact average field or that residual-dependent weights preserve this equality. Adam also transforms sampled gradients nonlinearly, so the equality of gradients does not extend to its expected parameter step. [Paper, Eqs. 9–11](https://papers.nips.cc/paper_files/paper/2025/file/6d13e085b79d454da5910e4ca82a3d9d-Paper-Conference.pdf)

The guided direction $g$ enters **both** the instantaneous target and the state tangent. The diagonal calls use the current network and the true class or null index, before condition dropout. A dropped row uses the raw pair direction and predicts from the null label. For ordinary fixed guidance $\kappa=0$. With conditional and unconditional diagonal predictions mixed in, the ideal effective guidance is $\omega/(1-\kappa)$ inside the active interval, derived by moving the conditional diagonal term to the left in the field equation. Training teaches a different average field for a different fixed guidance rule. A user cannot select an arbitrary new strength by changing an inference argument on this checkpoint. The pseudocode skips terms with zero coefficients. The released vectorized implementation may still evaluate a whole branch. [Paper, §4.2 and Appendix B.1](https://papers.nips.cc/paper_files/paper/2025/file/6d13e085b79d454da5910e4ca82a3d9d-Paper-Conference.pdf) · [Released target, dropout and loss](https://github.com/Gsunshine/meanflow/blob/d70cb55d298ee03c53bf6da67bec281082e4e2d9/meanflow.py#L138-L246)

The paper describes drawing a proportion of diagonal pairs and dropping conditions at random. The release puts exactly $\lfloor Bd\rfloor$ diagonal rows first and uses a binomial **count** to put null labels first too. Consequently the two roles overlap. At $B=4,d=0.75$ with two nulls, rows 0 and 1 are null diagonal examples, row 2 is a labelled diagonal example and row 3 is a labelled interval example. Independent row masks would change how often the null field sees intervals. Regrouping examples across devices can change floors and mask overlap even if gradient averaging is correct. The release orders its derivative inputs $(z,t,r)$, so its direction is $(g,1,0)$. The report uses $(z,r,t)$ throughout. Internally $h=t-r$ has tangent one. Holding $h$ fixed instead of $r$ drops part of the derivative. [Official training forward](https://github.com/Gsunshine/meanflow/blob/d70cb55d298ee03c53bf6da67bec281082e4e2d9/meanflow.py#L147-L246)

For an arithmetic check, take one scalar unguided row with $x=0$, $e=2$, $r=1/4$, $t=3/4$ and toy field $u_\theta=\theta z+t+2(t-r)$. At $\theta=1$, $z=1.5$, $u=3.25$ and the slope is $1\cdot2+1+2=5$. The target is $2-0.5\cdot5=-0.5$. For ordinary squared loss ($p=0$, one row), the parameter gradient is $2(3.25+0.5)\cdot1.5=11.25$. Differentiating the target would incorrectly add another $0.5\cdot2$ to the residual derivative. On the diagonal the target is exactly $q$ in the unguided case, even if the slope is large. The target has a zero gradient *by construction* on both paths. Ordinary squared loss can still have positive numerical value at the population solution because the sampled $q$ varies at the same $z_t$. Adaptive weights depend on that residual and need not preserve the same population estimating equation.

### 3. Update and generate

Adam maintains the first and second moments for each trainable parameter with bias correction. All reductions below use actual sample counts. Equal local batch sizes permit the release's mean of local gradients. A teaching implementation can stage and validate an entire update to handle nonfinite derivatives. The release does not document this failure policy. The constant schedule in Table 4 uses a learning rate $10^{-4}$, moment decays $(0.9,0.95)$, batch 256, zero weight decay and EMA decay $\rho=0.9999$. Use zero warmup for this constant-rate reconstruction. For generation, $T$ is a strictly descending list starting at one and ending at zero. Requested labels are valid classes, or are drawn uniformly to reproduce the released class mixture. The fixed decoder accepts unscaled latents in its expected axis order and returns normalized red, green and blue channels.

~~~text
train(theta, batches, settings, velocity_field):
    initialize Adam moments to zero, step = 0, ema = copy(theta) on a fresh run
    on resume restore theta, moments, step, ema, sampler position and random state
    for the prescribed number of batches:
        draw the next shuffled batch and random draws
        L = loss(theta, batch.mean, batch.std, batch.labels, settings, velocity_field)
        G = gradient_wrt_theta(L)                         # count-weight across workers
        theta1, moments1 = Adam_candidate(theta, moments, G, step+1, settings)
        ema1 = rho*ema + (1-rho)*theta1
        if any value in (L,G,theta1,moments1,ema1) is nonfinite:
            record the batch and halt with the last committed model and optimizer state
        theta, moments, ema, step = theta1, moments1, ema1, step+1
        save these together with the next data and random positions at checkpoints
    return ema

sample(ema, labels, T, velocity_field):
    require T[0] == 1, T[last] == 0 and T strictly descends
    z = standard_normal([len(labels),H,W,C])
    for j = 0,...,length(T)-2:
        t,r = T[j],T[j+1]
        for each row i: z[i] = z[i] - (t-r)*velocity_field(ema,z[i],r,t,labels[i])
    rgb = frozen_decoder(channels_first(z/a))             # [B,3,256,256]
    require z and rgb to be finite before converting pixels to bytes
    return uint8(clip(127.5*channels_last(rgb)+128, 0, 255))

weights = train(initial_generator, training_batches, settings, field)
images = sample(weights, requested_labels, [1,0], field)          # same row order as labels
~~~

To see why a caller must update the state between steps, take the toy field $u(z,r,t)=z$ with initial $z=4$. The list $[1,0.5,0]$ gives $4\to2\to1$, while $[1,0]$ gives zero. Here the toy field does not give mutually consistent displacements for the two grids. A real learned field can also disagree across grids. In the one-call case no derivative, null-branch evaluation, class mixing, training image or noise schedule integration is needed at serving time. EMA weights affect evaluation, while all training target branches share live generator parameters. [Released sampling loop](https://github.com/Gsunshine/meanflow/blob/d70cb55d298ee03c53bf6da67bec281082e4e2d9/meanflow.py#L9-L53) · [Optimizer and decoding caller](https://github.com/Gsunshine/meanflow/blob/d70cb55d298ee03c53bf6da67bec281082e4e2d9/train.py#L56-L184) · [Codec scale](https://github.com/Gsunshine/meanflow/blob/d70cb55d298ee03c53bf6da67bec281082e4e2d9/utils/vae_util.py#L84-L95)

## Evidence and operating costs

| Observation | Decision it supports and limit |
| --- | --- |
| Table 1a, unguided Base model with $4\times4$ patches (B/4), 80 epochs. One-call FID was 328.91 with only diagonal times, 61.06 with 25% unequal times and 67.32 with 100% unequal times. | Reserve some training probability for finite intervals. The diagonal-only model also lacks training support for its full-interval condition. This comparison changes both target and input coverage. It cannot isolate a unique best mixture for another backbone. |
| Table 1b, same ablation. Correct tangent gives 61.06. Omitting upper-time motion gives 268.06. Moving the lower time instead gives 329.22, and moving both yields 137.96. | Direction and coordinate order matter even though the times are just two scalars. These destructive controls share an architecture and evaluation budget. |
| Tables 1c–f and 5. Embedding $(t,t-r)$ gave 61.06, compared with 61.75 for $(t,r)$. Uniform times gave 65.90. The reported logit-normal choice $(-0.4,1.0)$ gave 61.06. Using $p=0$ gave 79.75 versus 61.06 at $p=1$. Fixed ordinary guidance scale 3 gave 15.53, versus 20.15 at scale 2 and 20.75 at 5. At effective scale 2, mixing with $\kappa=0.9$ gave 18.63. | JVP correctness has stronger direct comparative evidence here than the choice between the two complete time embeddings. A learned guidance field and loss weighting affect absolute FID. The paper reports single runs with no variance estimates, which limits close rankings. |
| Figure 4 and Tables 2/4. At 240 epochs, B/2, M/2, L/2 and XL/2 end at 6.17, 5.01, 3.84 and 3.43. Figure 1 uses a logarithmic training-compute axis; bubble size denotes parameter count. The highest-capacity Shortcut entry gives 10.60 with one call. Inductive Moment Matching gives 7.77 with two calls in one guided step. | These are useful quality/cost coordinates. Model families differ in optimization and training compute. Even among MeanFlow sizes, guidance scale and its time window change. Scales and cross-paper ranks do not isolate the identity's effect. |
| Table 2. XL/2 with two calls gives 2.93. XL/2+ gives 2.20, with 1,000 epochs and different guidance settings. Table 3. Pixel-space, unconditional CIFAR-10 at $32\times32$ gives 2.92 with one call, compared with 2.83 for improved Consistency Training under different preconditioning. | Compare one and two calls on the same checkpoint for a serving decision. The longer run cannot isolate inference steps. The second dataset establishes a published pixel-space use with a U-Net and a different recipe, including 75% unequal times, dropout and a 10,000-update warmup. |

Figures 2 and 3 show why the target changes. Crossing pair directions at a state collapse to a single marginal tangent, whereas a chord from a later point to an earlier point follows the displacement and generally points in a different direction from the tangent. The panels for $t=0.5,0.7,1.0$ change the endpoint defining the chords. Figure 4 traces FID against training epochs for each size without uncertainty bands. Figure 5 is a curated image grid and cannot estimate failure frequency or diversity. [Paper, Figs. 1–5 and Tables 1–5](https://papers.nips.cc/paper_files/paper/2025/file/6d13e085b79d454da5910e4ca82a3d9d-Paper-Conference.pdf)

Training needs a network forward and its input-directional derivative, then an ordinary parameter backward pass through the prediction. It needs no dense image-by-image Jacobian and no second parameter derivative. Guidance can add one or two diagonal forwards. EMA adds a parameter copy and Adam holds two moment arrays. ImageNet also requires a frozen codec and stored posterior statistics or encoder computation. The authors timed B/4 on a v4-8 Tensor Processing Unit system at 0.052 seconds per iteration versus 0.045 for Flow Matching in their JVP comparison. That 16% is specific to this setup. Serving one latent prediction still costs the full backbone forward, noise generation and a decode. Validation requires repeated generation and image feature extraction. The released evaluation loop may overproduce on the last device batch. Use exactly 50,000 generated images and identical reference statistics, feature processing and label proportions for a comparable FID. [Paper, Appendix B.4](https://papers.nips.cc/paper_files/paper/2025/file/6d13e085b79d454da5910e4ca82a3d9d-Paper-Conference.pdf) · [Released evaluation collector](https://github.com/Gsunshine/meanflow/blob/d70cb55d298ee03c53bf6da67bec281082e4e2d9/utils/sample_util.py#L11-L30)

For the published 3.43 XL/2 row, use $2\times2$ latent patches (256 tokens), 28 blocks, width 1152, 16 heads and 1,000 classes plus the null slot. Use $d=0.75$, $p_0=0.1$, $(\mu,\sigma)=(-0.4,1.0)$ and $p=1$. The active window is $[0,0.75]$, with $\omega=0.2$, $\kappa=0.92$ and effective scale 2.5. Dropout inside the block is zero. The optimizer settings above apply for 240 epochs. The exact offset for that run is unverified. For example, a finite reconstruction can explicitly choose the released 0.01 and record it. The table reports 119 billion floating-point operations for this network versus 5.6 billion for B/4. [Paper, Appendix A, Table 4](https://papers.nips.cc/paper_files/paper/2025/file/6d13e085b79d454da5910e4ca82a3d9d-Paper-Conference.pdf)

The release's B/4 example runs **240** epochs. Its default loss offset is 0.01, whereas the paper gives $10^{-3}$ as an example. It defaults to $\omega=1,\kappa=0.5$, effective scale 2. The paper's unguided 80-epoch rows and large-model results use other configurations. Its source spells out exactly which axes to sum before adaptive weighting. Switching to a per-pixel mean with the same offset changes the effective weights. In particular $p=1$ makes a numerical loss near one for large errors, yet the stopped denominator continues to supply a gradient. Record the raw per-example energy separately. [Released defaults](https://github.com/Gsunshine/meanflow/blob/d70cb55d298ee03c53bf6da67bec281082e4e2d9/configs/default.py#L37-L89) · [Released B/4 example](https://github.com/Gsunshine/meanflow/blob/d70cb55d298ee03c53bf6da67bec281082e4e2d9/configs/run_b4.yml)

## Adapt an existing instantaneous-velocity model

**Proposed transfer.** Suppose an existing class-conditioned generator already accepts the same latent, clock, noise sign and class table, uses the same frozen codec, and feeds a width-$D$ time-plus-class vector into its transformer blocks. Preserve that trained starting function while giving it access to the missing interval. The conversion adds 64 fixed interval features and a trainable matrix with $64D$ parameters. Omitting the output bias keeps the added signal zero on the diagonal. It applies to a generator that predicts only the velocity channels. A noise or score head first needs an independently verified output conversion, including both endpoints.

For this proposal, $\psi(h)$ contains sine and cosine responses at 32 fixed frequencies, $f_j=(j+1)\pi$ for $j=0,\ldots,31$. Centering each response at zero makes the added path vanish on every diagonal call for every learned matrix. `host_from_condition` denotes the existing trained patch, block and output operations in the field algorithm above, with the supplied conditioning replacing its three-term sum. `host_time` and `host_class` are the copied modules that supplied the original sum. `loss`, `train` and `sample` use their preceding definitions with the supplied field. Cached posterior and codec conventions must match.

~~~text
convert(host):
    old = copy(host.parameters)                       # copy trained, nonzero output head
    W = zeros([64,D])
    return (old, W)

transfer_field((old,W), z,r,t,y):
    h = t-r
    f[j] = (j+1)*pi for j=0,...,31
    b = concatenate(sin(h*f), cos(h*f)-1)             # [64]; b(0) is zero
    c = host_time(old,t) + host_class(old,y) + b @ W
    return host_from_condition(old,z,c)

start = convert(compatible_velocity_checkpoint)
ema = train(start, new_shuffled_batches, settings, transfer_field)
images = sample(ema, requested_labels, [1,0], transfer_field)
~~~

At conversion, $W=0$ so every interval returns the host's instantaneous prediction. The original many-step *instantaneous* solver is preserved if it uses that prediction at the same states and times. A full-interval call is initially just one Euler step. After training begins the old weights may change, so the original diagonal output need no longer be preserved. The new branch still contributes exactly zero on each diagonal. In the first update the new matrix can change on an off-diagonal row if the host responds to conditioning and the residual has a nonzero projection through that response. Copied weights can also change, including on diagonal rows. At $h=0$, even a large direct residual has zero derivative with respect to $W$ through the prediction. For a toy scalar host that returns $c$, the first sine feature at $h=1/2$ equals one. Increasing its projection by $0.1$ increases the learned velocity by $0.1$ and shifts the sampled state for that half-interval by $-0.05$. Starting from zero does not force the 64 feature rows of $W$ to stay identical, since different intervals produce different basis values. Its $D$ columns feed distinct output channels. First updates need not reach every coordinate if the training batch lacks such variation.

Copy the selected host weights into both live parameters and the new EMA. Start fresh Adam moments and a fresh update count for the changed objective, including for the copied parameters. Keep the original host checkpoint for comparison. At equal downstream data exposure and with the host schedule held fixed, compare the copied host with a randomly initialized host using the **same** centered features, zero $W$ and two-time loss. This isolates the checkpoint initialization from the interval architecture. Add a standard from-scratch MeanFlow with its own two-layer interval embedding as a deployment alternative. Record host pretraining separately from the adaptation budget. If a checkpoint must first be created for this use, include that cost in the adoption comparison. A separate bounded retune can test the host's validated peak rate and a lower copied-weight rate, holding the new projection's rate fixed, particularly if diagonal predictions drift before interval quality improves. Retain the host's warmup or an explicitly recorded zero warmup and compare at the same number of updates before varying duration or decay. Log per-group update norms, diagonal error, interval error versus length, end-to-end serving time, and one- and few-call FID on the same seeds and reference. Check agreement of the unchanged host and converted network at initialization across diagonal and off-diagonal inputs to numerical tolerance, then run the original multi-step host and a one-step Euler host as separate controls. Reject the added training cost for this deployment if the best allowed one-call result misses the predeclared quality/latency threshold or a cheaper control meets it. A failed retune alone cannot establish the reason.

The published CIFAR-10 result supports transferring the **method** to a different pixel backbone with a new training recipe. It supplies no evidence for transferring ImageNet weights into that U-Net. For hard categorical tokens with integer-only states, the interpolation and state directional derivative are undefined in the deployed representation. A proposed continuous embedding and decoder would require new category supervision and discrete-output evaluation. Direct substitution of numeric token identifiers into this algorithm has no justified state geometry.

## A specific limit and later remedy

With independent pairs, examples at the same noisy point can have very different $q$. A network's state Jacobian can amplify that variation in the interval target. Log per-example residuals separately for equal and unequal times. A low aggregate loss or good diagonal fit can hide poor full-interval samples. For a direct control with no guidance, keep the architecture, intervals, extraction of the stopped slope, and final sampler identical. In the JVP change only its state direction from $q$ to the diagonal network prediction $u_\theta(z,t,t)$. Keep $q$ as the direct instantaneous target. This adds a training forward and leaves serving cost unchanged. In the scalar check above, the diagonal prediction is $2.25$, giving slope $5.25$ and target $-0.625$ instead of $-0.5$. The change can reduce dependence on the sampled pair while introducing bias from a poor diagonal predictor. Reject it if matched-budget full-interval sample quality or the deployment measure deteriorates, even when training loss becomes smoother.

For the unguided control, use ordinary squared error by setting $p=0$ in both comparison arms. All variables and the calling interfaces are defined in the field, loss, update and sampling definitions above. The following block replaces the lines from the JVP through the assignment of the per-example loss term. It shares the live field across calls.

~~~text
g_hat = velocity_field(theta,z,t,t,y)
pred, slope = JVP(f, (z,r,t), (g_hat,0,1))
v_pred = pred + h*stop(slope)
energy[i] = sum_over_H_W_C((v_pred-q)^2)
term[i] = energy[i]                                 # same ordinary squared loss as control
# The enclosing loss averages term, train updates and returns ema.
# sample(ema, labels, [1,0], field) calls only the average-velocity field for each row.
~~~

This specific replacement was published in **Improved Mean Flows**. Moving the stopped slope algebraically to the prediction side with the *same* tangent preserves both residual and parameter gradient. Replacing the tangent, learning a separate velocity head, supplying guidance scale as an additional condition, or changing conditioning architecture changes the method. The later study's Figure 3 compares loss on unequal-time samples under ordinary squared loss and no guidance. The original model's off-diagonal loss had high variance and did not decline, while the later model's loss declined. Table 1a separately measured one-call FID for unguided B/2 after 240 epochs. It moved from 32.69 to 29.42 with the diagonal prediction, or to 30.76 with an auxiliary velocity head. These FID runs use the table’s recipe, separately from the unweighted loss diagnostic. Equal epochs do not equalize the extra training computation. The 1.72 ImageNet FID is a combined later system result, not an isolated gain from the tangent or a reproduction of the original model. This report covers the original fixed-guidance procedure. It does not reconstruct the later full trainer or infer a universal quality ceiling from either benchmark. [Improved Mean Flows, §4.1 and Algorithm 1](https://arxiv.org/html/2512.02012v2#S4.SS1) · [Table 1a and §5.1](https://arxiv.org/html/2512.02012v2#S5.SS1)

## Review and evidence

The appendix proof, hand cases, official source and independent reviews support an implementation reading of the original method. The report contains no model execution, validation run, measured deployment speed, or trial of the proposed weight conversion. Source inspection
