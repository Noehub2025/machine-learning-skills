# Flow Matching for Generative Modeling

## Conclusion and scope

Flow Matching trains a continuous-time generator by regressing a neural velocity field against targets obtained directly from sampled data, noise and time. The main engineering gain is removing differential-equation simulation and divergence estimation from the **training loss**. Sampling still integrates a learned ordinary differential equation (ODE); likelihood evaluation additionally requires its divergence. A cheap regression target does not make generation a single network evaluation.

The useful design object is the entire contract: data coordinates, source distribution, conditional probability path, velocity target, time sampling, neural output meaning and numerical solver. Change one and check the others. The paper's optimal-transport construction gives straight **conditional** paths to individual noisy data endpoints. Its learned marginal flow need not have straight trajectories or globally optimal transport cost.

This report reconstructs [Lipman et al., Flow Matching, P1](https://arxiv.org/abs/2210.02747v2), the supplied 28-page revision dated February 8, 2023, including Appendices A–F. The publication year is 2023. The engineering procedure below is an explicitly specified teaching implementation; unspecified historical choices are not silently supplied. A pinned [official later library, C1](https://github.com/facebookresearch/flow_matching/tree/14f99df2f12c7add6e1ad1b203953fff39a950d3) supplies useful implementation checks but belongs to the 2024 *Flow Matching Guide and Code*, not the original experimental release.

No model was executed or trained.

## Method coverage

| Component | Reconstructed scope and boundary |
| --- | --- |
| Conditional Flow Matching (CFM) | Conditional-to-marginal argument, Gaussian path and original affine transport target; fixed-path assumptions and irreducible regression variance |
| Relationship to diffusion | Variance-preserving path, score/noise/velocity conversion and an appendix sign inconsistency; not a reproduction of every comparison trainer |
| Generator | Complete time-conditioned backbone convention, gradient flow, optimizer state, schedule, checkpoint selection and failure handling |
| Sampling | Gaussian source, deterministic velocity, explicit midpoint integration, output transformation and network-evaluation accounting |
| Density | Backward integration, fixed trace probe, log-density sign, coordinate Jacobian and dequantization; numerical estimates, not guaranteed exact likelihoods |
| Super-resolution and other uses | Explicit aligned conditioning procedure and weight expansion; latent and continuous-vector transfer; exact historical super-resolution degradation recipe remains unavailable |
| Modifications | Depth, width, conditioning, endpoint noise, time parametrization, solver budget and pair coupling with initialization and training consequences |
| Exclusions | Discrete flows, manifold-specific constructions, later classifier-free guidance recipes and exact benchmark reproduction are separate methods or require specified dependencies |

## Construction and development

**Inherited foundation.** A continuous normalizing flow moves a source random variable through $\dot x_t=v_\theta(t,x_t)$ and obtains a density through change of variables. Score-based diffusion already supplied deterministic probability-flow ODEs: their field is $f-\frac12g^2\nabla_x\log p_t$ in the forward diffusion clock, where $f$ is its drift and $g$ its scalar noise scale. Thus ODE sampling and ODE likelihood are inherited capabilities, not Flow Matching inventions. [Song et al., §4.3 and Appendix D, R1](https://arxiv.org/html/2011.13456v2)

**Closest simulation-free predecessor.** Probability Path Divergence trains against the residual of logarithmic mass conservation,
$\partial_t\log p_t+\langle\nabla\log p_t,v_\theta\rangle+\operatorname{div}v_\theta$.
It already avoids training-time ODE solves. Flow Matching replaces this density-derivative/divergence objective with vector-field regression and derives tractable conditional targets. Do not attribute the whole category of simulation-free flow training to P1. [Ben-Hamu et al., §§3.1–3.2, R2](https://arxiv.org/html/2207.04711v1)

**Core change.** Although the marginal target field is generally unavailable, a conditional path towards a sampled data point has a computable velocity. Regressing these conditional targets has the same expected parameter gradient as marginal field matching when the path is fixed and the required integrability conditions hold. It does not require evaluating the posterior over data points. P1, Eqs. 5–9, Theorems 1–2.

**Related development.** Rectified Flow describes straight-pair regression and teacher-generated reflow pairs. Its exact-flow transport statements are not finite-network guarantees, and straight interpolants need not yield straight learned trajectories. [Liu et al., §2 and Algorithm 1, R3](https://arxiv.org/html/2209.03003v1)

Stochastic Interpolants derives a related regression/continuity construction from differentiable interpolants, including nonlinear choices. This supports treating path choice as a modeling decision rather than fixing a diffusion schedule by necessity. [Albergo and Vanden-Eijnden, §§1.1–2, R4](https://arxiv.org/html/2209.15571v3)

A later generalization allows joint endpoint couplings and studies minibatch optimal transport. It separates the conditional-path construction from the choice of endpoint pairing; true optimal-transport conclusions need additional conditions and limits. The endpoint-coupling subsection below gives a bounded implementation proposal based on that distinction. [Tong et al., §§3.1–3.2 and Algorithm 1, R5](https://arxiv.org/html/2302.00482v4)

## What the diagrams establish

All 17 figures and all four tables in the supplied PDF were visually inspected. The paper has vector-field/path illustrations and experimental plots, but no full backbone diagram or training algorithm. The procedure below is reconstructed from equations, text, tables and separately identified later code.

| Locator | Visual reading | Engineering implication |
| --- | --- | --- |
| Figures 2–3, p. 6; Figure 8, p. 19 | Figure 2 contrasts diffusion **scores** with transport **velocities**. Figure 8 supplies the diffusion-velocity comparison. Figure 3 shows conditional trajectories. | Comparing arrow magnitudes in Figure 2 alone mixes different predicted quantities. Straight conditional lines do not prove straight marginal ODE solutions. |
| Figure 4, p. 7; Figure 9, p. 19 | Generation-time density trajectories of already trained models; Figure 4 right varies the midpoint evaluation budget. | Earlier pattern formation concerns sampling-path evolution, not faster training. Training-progress evidence comes from Figures 5 and 10 under their stated conditions. |
| Figures 5–6, p. 8 | Quality versus training **epochs**, and generation paths from the same initial noise under different models. | Epoch curves are not wall-clock curves. The same noise need not encode the same semantic object across trained models. |
| Figure 7, p. 9 | Left: trajectory endpoint error against a 1,000-evaluation reference over 256 draws. Right: quality versus network evaluations for Euler, midpoint and Runge–Kutta. | Numerical fidelity and distribution quality are different measurements. Count evaluations rather than equating solver steps. |
| Figure 10, p. 21 | Adaptive evaluation counts vary through training; some score baselines show large excursions. | Solver cost depends on the learned field as well as the named path. |
| Figures 1, 11–13, pp. 1, 22–24 | Selected opening samples and appendix image grids at several resolutions. | Illustrative quality does not replace distribution or memorization assessment. |
| Figures 14–15, pp. 25–26 | Low-resolution inputs beside detailed super-resolved outputs. | Added plausible detail is not evidence that an individual source image has been faithfully recovered. |
| Figures 16–17, pp. 27–28 | Same-seed generations with progressively more evaluations can change object structure as well as sharpness. | A smaller budget is a changed generator approximation. The final 256-pixel illustration does not supply a full corresponding training recipe. |

## Evidence and possible causes

P1 Table 1 compares several objectives with a common architecture family and specified training configurations. For unconditional ImageNet at $64\times64$, transport Flow Matching reports negative log-likelihood of $3.31$ bits per dimension, Fréchet Inception Distance (FID) $14.45$ and average $138$ network function evaluations (NFE); the diffusion-path Flow Matching row reports $3.33$, $16.88$ and $187$. This is useful evidence for path choice within Flow Matching. It is not evidence that conditional straightness alone caused every improvement.

The paper attributes gains partly to simpler paths and vector-field targets. Competing explanations include time weighting, target scaling, approximation difficulty, backbone compatibility, optimization settings and adaptive-solver behavior. The controlled comparison is closer than comparing unrelated generators, but main-text and appendix descriptions of training exposure are not a substitute for exact run manifests. The $128\times128$ comparison also changes model size and training exposure; it does not isolate one algorithmic operation. P1 §§6.1–6.2, Tables 1 and 3.

Likelihood numbers depend on evaluation conventions. Table 4 changes transport Flow Matching on CIFAR-10 from $3.11$ at one dequantization draw to $2.99$ at 50 draws. Do not compare these as if they used the same estimator budget. The paper's evaluators also differ between small and larger images. The report does not infer statistical significance from tables without uncertainty intervals.

For $64\rightarrow256$ super-resolution, Table 2 reports FID $3.4$ against SR3's $5.2$, but peak signal-to-noise ratio $24.7$ against $26.4$ and structural similarity $0.747$ against $0.762$. Better distribution quality accompanies worse reported pixel fidelity. This directly changes which metric should select a checkpoint for restoration.

Useful comparisons distinguish: original structure/original recipe; modified structure/original recipe; modified structure/retuned recipe; and, when needed, the original structure with comparable tuning effort. Record total examples, optimizer updates, coupling/teacher preparation, evaluation budget and wall time separately. Lower regression loss under a different path or time distribution is not a fair quality comparison.

## Implement the method

### 1. Fix the mathematical and data contract

Let $y\in\mathbb R^d$ denote a training datum in model coordinates, $\epsilon\sim\mathcal N(0,I_d)$ independent noise and $t\sim\mathcal U(0,1)$ a time sampled independently for each example. Time zero is noise; time one is the data-side endpoint. A conditioning input $c$, when present, must also be available at generation time. Conditioning on $y$ to construct a training target is a different operation: the generator never receives the unknown target $y$.

For a differentiable Gaussian conditional path with positive scalar standard deviation,
$$
x_t=\mu_t(y)+\sigma_t(y)\epsilon,\qquad
u^*(t,y,\epsilon)=\dot\mu_t(y)+\dot\sigma_t(y)\epsilon.
$$
The corresponding Eulerian field is
$u_t(x\mid y)=\dot\mu_t(y)+\frac{\dot\sigma_t(y)}{\sigma_t(y)}(x-\mu_t(y))$.
Use the first, directly sampled expression in training; it avoids division by a small standard deviation.

The marginal field is the posterior-weighted conditional average
$\bar u_t(x)=\mathbb E[u^*\mid x_t=x]$.
For fixed paths and square-integrable targets,
$$
\mathbb E\|v_\theta(t,x_t)-u^*\|^2
=
\mathbb E\|v_\theta(t,x_t)-\bar u_t(x_t)\|^2
+\mathbb E\|u^*-\bar u_t(x_t)\|^2.
$$
The final term is independent of $\theta$. Thus expected gradients agree; individual sampled gradients do not, and the conditional training loss need not reach zero. This identity alone does not say that a finite trained model has exact target marginals, maximum likelihood, or an optimal transport map. Jointly learning the path invalidates the simple fixed-target argument unless its derivatives and objective are reconsidered. P1 Theorems 1–2 and Appendix A.

For P1's affine conditional transport path, choose a fixed endpoint standard deviation $\delta>0$:
$$
a=1-\delta,\qquad b(t)=1-at,\qquad
x_t=b(t)\epsilon+ty,\qquad u^*=y-a\epsilon.
$$
At zero the source is exactly standard Gaussian; at one the target is $q*\mathcal N(0,\delta^2 I_d)$, where $q$ is the data distribution. The report's illustrative $\delta=10^{-3}$ is a teaching choice, **not a recovered experiment setting**. Store it in the checkpoint. P1 §§4.1–4.2, Eqs. 20–23.

For a scalar trace, take $y=2$, $\epsilon=-1$, $\delta=0.1$ and $t=0.5$. First compute $a=0.9$, then $b=0.55$, then $x_t=0.45$ and target $u^*=2.9$. The same conditional path ends at $1.9$, not $2$. This is a target-construction check, not a generator that can use the unknown datum at inference.

Later C1 uses $\delta=0$. The sampled target remains computable there, but the conditional Gaussian field's divided form is singular at the endpoint. Positive-density assumptions must not be casually carried to a discrete empirical endpoint; a regular invertible finite-time flow cannot turn continuous mass into a finite set of point masses exactly. Use continuous/dequantized data when making continuous-density claims.

For images, define training coordinates explicitly. The density-compatible convention here maps an integer pixel $u\in\{0,\ldots,255\}$ to
$y=(u+r)/128-1$, with independent $r\sim\mathcal U(0,1)$ per channel and pixel. Center cropping, resizing, orientation and channel order are fixed before this transform. Store them. The generation display transform is separate; never clip training paths or intermediate ODE states to the image range.

### 2. Choose an explicit velocity network

The network returns an unconstrained tensor with the same shape as its state input. It does not return noise, a score, a clean image or a normalized probability. Use per-example normalization so an example's vector field does not depend on other batch members. Disable dropout and all parameter updates during generation and density evaluation.

P1 inherits a diffusion U-Net and lists widths and attention resolutions, but does not recover every initialization or implementation choice. The following deterministic convention is sufficient to build a teaching image model. It is informed by C1 and the saved [DDPM reconstruction](ddpm-2020-denoising-diffusion.md), without claiming checkpoint equivalence.

- Use four resolutions for a $64\times64$ image: widths $(192,384,576,768)$, three residual blocks per down level, and attention at spatial sizes $32,16,8$. All convolutions below are stride one with padding preserving size unless stated otherwise. Group normalization has 32 groups, affine scale one and bias zero; all widths must be divisible by 32. Normalize each sample/group over its channels and spatial positions using population variance plus $10^{-5}$. Sigmoid linear unit activation is $\operatorname{SiLU}(z)=z/(1+\exp(-z))$.
- Embed time with 192 features. For $j=0,\ldots,95$, use $\omega_j=10000^{-j/96}$ and concatenate $\cos(1000t\omega_j)$ with $\sin(1000t\omega_j)$. Apply a $192\rightarrow768$ dense map, SiLU, then a $768\rightarrow768$ dense map. The factor $1000$ is a declared teaching convention; it must remain fixed when reusing weights.
- A residual block from width $C$ to $C'$ applies group normalization, SiLU and a $3\times3$ convolution. A SiLU-plus-dense projection of the time embedding produces scale and shift of width $C'$. Normalize the spatial result, multiply by one plus the broadcast scale, add the shift, apply SiLU and a second $3\times3$ convolution, then add an identity or $1\times1$ projected shortcut. Dropout is zero here.
- An attention block normalizes and flattens spatial sites, projects queries, keys and values, splits heads with 64 channels each, computes row-wise $\operatorname{softmax}(QK^\top/\sqrt{64})V$, concatenates heads and projects back before residual addition. Accumulate softmax in float32. Head count is $C/64$; the paper's simultaneous table entries for four heads and 64 channels per head do not uniquely fix behavior at every width.
- Begin with a $3\times3$ input projection and push its output on a skip stack. At each down level, run three residual blocks, each followed by attention where specified, and push each result. Except at the deepest level, average-pool by two then apply a $3\times3$ convolution at the current width and push the result.
- The middle is residual block, attention, residual block. Traverse levels upward; at each level pop four skip tensors, one for each of four residual blocks, concatenate the popped tensor with the current state, and map to that level's width. Apply its attention after each block. After each nonfinal up level, nearest-neighbor upsample by two and apply a $3\times3$ convolution. Assert each skip's spatial dimensions match and the stack is empty at the end. The final group-normalization, SiLU and $3\times3$ projection returns three velocity channels.
- Initialize ordinary convolution/dense weights with Xavier uniform, biases zero. Zero the last convolution of each residual branch, each attention output projection and the final velocity projection. Projected shortcuts use ordinary initialization. These are explicit implementation conventions, not a claim about all historical runs.

The initial velocity is zero because of the final projection, so its first data gradient reaches that projection while the upstream network receives zero data gradient through it. Once it changes, upstream learning starts; zero residual exits can delay their branch interiors further. This staged start is not a permanently dead branch. Zeroing **every** weight, or multiplying an already zero branch by a zero gate, can create a different, nonlearning construction. Inspect layer gradient norms before interpreting an initial delay as optimization failure.

For continuous vectors, a simpler alternative concatenates $x_t$ with the same time features, passes through five 512-wide dense-SiLU layers and a linear projection to $d$. Initialize hidden weights with Xavier uniform and the output projection to zero. This is a fully specified teaching alternative; P1 only states the depth and width of its two-dimensional multilayer perceptron, not these exact details.

### 3. Generate targets and update parameters

~~~text
Inputs:
    training records in fixed coordinates, held-out validation records
    velocity parameters theta, fixed delta, total committed updates U
    explicit Adam and learning-rate schedule configuration
State:
    Adam first/second moments and per-parameter update ages, all initially zero
    committed update count j = 0; selected checkpoint = NONE
    random-generator state, data-order cursor, preprocessing and path configuration

For each logical batch:
    snapshot the pre-batch random/data cursor alongside last committed model state
    clear all parameter gradients
    for each microbatch in that logical batch:
        y = transform records, including fresh dequantization if configured
        draw independent standard Gaussian epsilon and one uniform time per example
        b = 1 - (1 - delta) * time, broadcast over all data dimensions
        x = stop_gradient(b * epsilon + time * y)
        target = stop_gradient(y - (1 - delta) * epsilon)
        predicted = velocity(theta, time, x, optional fixed condition)
        contribution = sum_squared_error(predicted, target)
                       / total_number_of_scalar_targets_in_logical_batch
        check finite x, target, prediction and contribution; otherwise abort update
        backpropagate contribution through theta only
    aggregate gradients across workers consistently with the global denominator
    reject nonfinite gradients before forming candidate optimizer state
    form candidate Adam moments, ages and parameters using schedule(j)
    check finite candidate moments/parameters and nonnegative second moments
    atomically commit all candidate state, then increment j
    at declared validation updates, evaluate the selection rule below
    save resumable state after successful committed updates
    stop when j equals U; return the selected validated checkpoint or NO_VALID_MODEL
~~~

The denominator refers to the **global** logical batch. If distributed gradient reduction averages over workers, multiply local globally normalized contributions by the worker count before reduction; if it sums, do not. Unequal microbatch sizes must not receive equal arbitrary weights. Include a partial final logical batch using its actual denominator or explicitly drop it before starting the update. A skipped/aborted update advances neither the schedule nor optimizer age. The teaching procedure stops and records the offending batch; it does not silently keep a partly mutated optimizer. Return FAILED_RUN plus the previously selected validated checkpoint if one exists, otherwise NO_VALID_MODEL. Keep that selected checkpoint distinct from the last committed resume state. The resume record uses the captured pre-batch random/data cursor, not the cursor advanced by the failed batch. Record failed-batch identifiers separately; replay without a corrected configuration may reproduce the same failure.

Use Adam with $\beta_1=0.9$, $\beta_2=0.999$, numerical constant $\varepsilon_{\rm opt}=10^{-8}$ and zero weight decay, matching P1 Appendix E.2's optimizer settings below Table 3. For a parameter with gradient $g$ and next age $k$:
$$
m'=\beta_1m+(1-\beta_1)g,\quad
s'=\beta_2s+(1-\beta_2)g^2,\quad
\theta'=\theta-\eta\frac{m'/(1-\beta_1^k)}
{\sqrt{s'/(1-\beta_2^k)}+\varepsilon_{\rm opt}}.
$$
There is no teacher or persistent sample queue. Exponential moving average weights are not required by the mathematical method and are omitted from this teaching baseline; optional later-library averaging is a separate evaluation configuration. Start fresh optimizer moments when beginning an explicitly new adaptation phase.

For a schedule with warm-up, define the rate at each committed-update index $j\in\{0,\ldots,U-1\}$. Let $\eta_{\min}=10^{-8}$, peak $\eta_{\max}$ and warm-up length $W$. With $2\leq W<U$, interpolate linearly from $\eta_{\min}$ at $j=0$ to $\eta_{\max}$ at $j=W-1$, then linearly to $\eta_{\min}$ at $j=U-1$. With $W=0$, either use the declared constant rate or decay linearly across all updates; with $U=1$, use a declared single rate. Require integer $U\geq1$ and allow only the cases just specified; reject $W=1$ or $W\geq U$ before training. Do not divide by zero for these boundary cases.

| P1 configuration | Global batch | Updates, approximately | Peak rate | Warm-up |
| --- | --- | --- | --- | --- |
| CIFAR-10 | 256 | 391,000 | $5\times10^{-4}$ | 45,000 updates |
| ImageNet $32\times32$ | 1,024 | 250,000 | $10^{-4}$ | 20,000 updates |
| ImageNet $64\times64$ | 2,048 | 157,000 | $10^{-4}$ | None; constant rate |
| ImageNet $128\times128$ | 1,536 | 500,000 | $10^{-4}$ | 20,000 updates |

Table 3 calls the decaying schedule polynomial; Appendix E describes linear warm-up and linear decay. These are historical configurations, not minimum resource requirements or universal defaults. Under a smaller training budget, define the new total updates and warm-up before training rather than truncating an unrelated long schedule. Check update-to-weight ratios and held-out progress before retaining the original peak rate.

Table 3 also lists 1,000 CIFAR-10 epochs. With its stated effective batch 256 and the [dataset authors' 50,000 training images](https://cave.cs.toronto.edu/kriz/cifar.html), that is approximately 195,000 updates under an ordinary epoch definition, not the listed 391,000. The original counting convention is unrecovered. The tutorial therefore takes committed updates as an explicit budget and does not infer exact historical exposure from all three entries.

C1's later AdamW configuration, conditioning, dropout and default betas are different; do not merge them into Table 3.

For the default teaching selection rule, freeze held-out records, their preprocessing/dequantization draws and a reproducible list of noise/time draws, evaluate mean scalar velocity error in deterministic mode, and retain the finite checkpoint with lowest error, breaking ties in favor of the earlier update. Validate the final update too. This selects among checkpoints of the **same path and representation**; it does not establish best image quality. For a quality-driven task, declare a different primary criterion before training: for example, FID under a fixed evaluator, reference split, sample count, seeds and solver budget, subject to finite generation; restoration can instead prioritize paired distortion. If likelihood is primary, use fixed probe/dequantization budgets and report estimator variability. Never select on test data. Save the selected parameters, complete configuration, selection metric, rejected-run reasons and state needed to resume; a run without a valid candidate returns no deployable model.

### 4. Generate with a bounded numerical solver

A sample uses fresh source noise only once. It does not use a target data point or resample noise at each step. For a fixed number $K\geq1$ of midpoint steps, set $h=1/K$:

~~~text
set network to deterministic evaluation mode; freeze parameters
x = one standard Gaussian draw per requested sample
t = 0; evaluations = 0
repeat K times:
    k1 = velocity(t, x, condition); evaluations += 1
    validate finite k1
    midpoint = x + (h / 2) * k1; validate finite midpoint
    k2 = velocity(t + h / 2, midpoint, condition); evaluations += 1
    candidate = x + h * k2
    validate finite k2 and candidate before committing x
    x = candidate; t = t + h
on failure:
    return FAILED with last committed time/state and evaluation count
on success:
    return raw model-coordinate endpoint and evaluations = 2 * K
~~~

Integrate the final step to exactly the declared endpoint despite floating-point time accumulation. Keep the condition constant throughout. Output raw endpoints for numerical and density work; separately compute byte-valued display pixels as $\lfloor\operatorname{clip}(128(x_1+1),0,255)\rfloor$, then cast to an unsigned byte. Check the transformed continuous values for overflow before clipping. Record the fraction outside $[0,256)$ before clipping; preserve the original raw endpoints. This quantizer is a teaching convention tied to the stated data coordinates. A failed solve is not a generated image.

P1 also uses adaptive Dormand–Prince integration with absolute and relative tolerances $10^{-5}$. A library implementation must pin its solver version, time direction, tolerance norm, precision, maximum evaluations and failure behavior. A tolerance value is not a guarantee of distribution accuracy. Compare same-seed low-budget endpoints with a tighter reference and then assess the selected task metric. Count all neural calls: midpoint costs two per step, and a guided field that invokes conditional and unconditional networks costs two network calls per field evaluation. C1's wrapper counter counts field calls, so it cannot be compared blindly with raw network-call budgets.

### 5. Evaluate continuous density and image probabilities

Freeze parameters, but enable gradients with respect to the current state to compute divergence. Define reverse integration time $s=1-t$, start $z(0)=y$, $c(0)=0$, and integrate
$$
\frac{dz}{ds}=-v_\theta(1-s,z),\qquad
\frac{dc}{ds}=\operatorname{div}_z v_\theta(1-s,z).
$$
At $s=1$, return
$\log p_\theta(y)=\log\mathcal N(z(1);0,I_d)-c(1)$.
The Gaussian log density includes both $-\|z\|^2/2$ and $-d\log(2\pi)/2$. For a checkable sign example, $v(t,x)=\alpha x$ expands volume by $\exp(\alpha d)$, so the density correction must be $-\alpha d$.

~~~text
log_density(y,K):
    z,c=y,0; h=1/K; probe=independent_Rademacher(shape(y))  # fixed across all stages
    rhs(s,z):
        x=input_gradient_leaf(z); v=velocity(1-s,x)
        trace=dot(grad_x(dot(v,probe)),probe)
        return stop_gradient(-v),stop_gradient(trace)
    for i in range(K):
        s=i*h; dz,dc=rhs(s,z); mid_z=z+h*dz/2; mid_c=c+h*dc/2
        require finite(mid_z,mid_c); mz,mc=rhs(s+h/2,mid_z)
        new_z,new_c=z+h*mz,c+h*mc; require finite(new_z,new_c); z,c=new_z,new_c
    return -.5*(sum(z^2)+numel(z)*log(2*pi))-c
for draw in range(num_dequantization_draws):
    y=(integer_pixels+uniform01_like(integer_pixels))/128-1
    l[draw]=log_density(y,K)
log_mass=logsumexp(l)-log(len(l))-numel(y)*log(128)
return log_mass,-log_mass/(numel(y)*log(2))
~~~

For large inputs, draw a Rademacher vector $\xi$ with independent entries in $\{-1,+1\}$ **once per example and solve**. Let $J_v$ be the Jacobian of velocity with respect to the state. Approximate the trace by $\xi^\top J_v\xi$: differentiate the scalar inner product $\langle v,\xi\rangle$ with respect to the flattened state, then dot that gradient with $\xi$. Fix the same probe at every solver substage; do not redraw inside its right-hand side. For small inputs, exact divergence sums diagonal derivatives over all flattened dimensions. Parameter freezing does not justify disabling input autograd. Batch-dependent normalization would also invalidate the per-example calculation.

Use the same explicit midpoint loop on the augmented state $(z,c)$, with both derivatives evaluated at its stage time and state. Count vector-field calls and trace work separately; validate candidate position and accumulator before committing either. At each stage, create a detached state leaf for input differentiation, compute the trace, then detach the returned velocity/trace before numerical accumulation. Release that stage's graph; no gradient through the full integration is needed for this evaluation. A failed solve yields no likelihood. Refining steps and averaging independent complete probe solves can diagnose numerical and trace error; no such experiment was run here.

P1 Appendix C calls its procedure an unbiased estimator of a probability, but its trace argument concerns **log density** under ideal integration assumptions. Exponentiating an unbiased noisy log estimate does not yield an unbiased density estimate. Finite adaptive solves add another source of error. Report estimates and their settings, not exact likelihoods.

For integer images under the stated coordinate transform, compute $K_q$ independent dequantized continuous log densities $\ell_k$ and form
$$
\widehat{\log P(u)}
=\operatorname{logsumexp}_{k=1}^{K_q}(\ell_k)-\log K_q-d\log128,\qquad
\widehat{\mathrm{bpd}}=-\frac{\widehat{\log P(u)}}{d\log2}.
$$
Here bpd means bits per dimension. This uses a log of the mean **density**, not a mean of log densities. The coordinate factor gives an additive seven bits per dimension; a different normalization changes the Jacobian. With exact densities, the finite-draw expected log estimate is a lower bound on the true bin log mass. Substituting noisy exponentiated trace estimates does not preserve that statement automatically. Store $K_q$, trace probes, integration budget and all normalization constants. These are masses of the unbounded continuous model in the declared image bins. Tail mass outside the image cube is not included; clipping display samples assigns it to edge pixels and defines a different discrete output distribution.

A complete resource estimate separates operations. For a batch of $B$ states of dimension $d$, path/target construction costs $O(Bd)$; training adds one network forward and its parameter backward pass. At an attention layer with $n$ spatial sites and width $C$, ordinary dense attention uses $O(n^2C)$ arithmetic and $O(n^2)$ attention storage per head. Optimizer state holds two moments per trainable parameter, plus parameters and gradients; the transactional update above also needs candidate state or an equivalent rollback mechanism. Activations and skip tensors usually dominate image-training memory. There is no training-time ODE trajectory to retain. Validation regression needs forward passes; sample-based selection additionally pays the complete solver and evaluator costs. Midpoint sampling pays $2K$ forwards per batch; density also pays input vector-Jacobian products at every stage. Fixed-state inference can release each stage's activations rather than storing a trajectory. These are operation counts, not measured speed or peak-memory results.

### 6. Reconcile diffusion targets and the appendix signs

For a variance-preserving diffusion schedule, write
$\mu_t(y)=\alpha(1-t)y$ and $\sigma_t=\sqrt{1-\alpha(1-t)^2}$,
where $\alpha(r)=\exp[-\frac12\int_0^r\beta(a)\,da]$. P1 Appendix E uses $\beta(r)=0.1+19.9r$. In the noise-to-data clock,
$\dot\mu_t=\frac12\beta(1-t)\mu_t$ and
$\dot\sigma_t=-\beta(1-t)\alpha(1-t)^2/(2\sigma_t)$.
The direct sampled target remains $\dot\mu_t+\dot\sigma_t\epsilon$.

Define the score with its standard sign:
$s_t(x)=\nabla_x\log p_t(x)$.
The marginal velocity and noise-prediction relation are
$$
v_t(x)=\frac{\beta(1-t)}2\bigl(x+s_t(x)\bigr)
=\frac{\beta(1-t)}2\left(x-\frac{\widehat\epsilon_t(x)}{\sigma_t}\right).
$$
The equality with a noise predictor requires the matching conditional expectation, path, coordinate scale and time convention.

P1 Appendix E Eq. 42 defines a score as a log-density gradient, while Eq. 43 writes the positive Gaussian residual and Eq. 46 uses the sign appropriate to a **negative** score. Its stated noise conversion follows that negative-score convention. The formulas above follow the standard gradient definition and agree with the main-paper velocity expression and Appendix D. This is a documented notation conflict, not evidence that the unseen historical training code used the wrong field.

A finite variance-preserving schedule also starts at $t=0$ with a small but generally nonzero data-dependent mean, not exactly standard Gaussian. Account for that source approximation when comparing it with the affine transport path, whose Gaussian source is exact. Endpoint divisions at $\sigma_t=0$ need analytic limits or an explicit cutoff with a changed endpoint. Do not label a diffusion noise head an affine transport velocity merely by changing its name.

## Use and adapt the method

### Decision table

| Situation | Decision and reason | First diagnostic |
| --- | --- | --- |
| Unconditional continuous generation | Use direct velocity output and a declared source/path/solver contract. | Finite fields, held-out error by time and same-seed solver convergence |
| Restoration or super-resolution | Condition on the actual observation and choose fidelity versus sample plausibility explicitly. | Paired distortion and conditional diversity, with matched degradation |
| Continuous-vector forecasting | Make the whole future vector the generated state; past observations are the fixed condition. Standardize using training statistics only. | Calibration and joint-horizon errors; one sample is not a conditional mean |
| Latent image generation | Freeze a specified encoder/decoder and latent scaling; train a flow in that coordinate system. | Decoded quality and compressor reconstruction ceiling |
| Faster inference | First reduce and compare solver evaluations; then consider coupling or teacher-based changes. | Endpoint deviation and task quality versus total network calls |
| Categorical or manifold output | Euclidean interpolation may leave the valid state space. | Establish a valid path, field domain and output measure before implementation |

Every adaptation below is a concrete teaching proposal unless identified as historical. None has been tested here.

### A. Change depth, width or attention placement

For **extra depth**, insert a same-width residual block after an existing block, with ordinary random internal weights and a zero final branch convolution; keep all pre-existing weights. Insert the operation within an existing stage without adding a saved skip tensor; retain the original save/pop sites and their order. At initialization it adds zero and preserves the old deterministic vector field. Its final branch convolution normally receives data gradient immediately once the inherited downstream map transmits gradient; its interior learns only after that exit changes. Do not additionally zero a multiplicative gate. Keep existing time features and normalization unchanged. Start fresh Adam state for the adaptation phase, use declared old/new parameter groups, and initially compare equal rates before trying a lower old-network rate if its outputs drift too quickly.

For **removal**, replace an entire same-width residual block by the identity at an identified resolution, retaining its skip-stack push and surrounding spatial transitions. Removing a downsampling stage or skip tensor is a different topology change requiring corresponding decoder edits. Measure the pretraining field discrepancy on fixed $(t,x_t)$ draws; a branch is not disposable merely because its input/output dimensions match. Compare its norm, held-out regression error by time and fixed-budget sample quality. Retune training duration and peak rate if the retained model is underoptimized; a broken communication path will not be repaired by warm-up alone.

For **width changes**, construct the full new width schedule, valid group divisibility and attention head count, then train it from the stated initialization. Do not copy arbitrarily sliced GroupNorm or attention tensors and claim function preservation. A smaller randomly initialized student can optionally match a frozen teacher's velocity on the same fixed-path training states before ordinary CFM: use a declared weighted sum of teacher mean squared error and CFM, with a fixed coefficient and teacher detached. Changing that coefficient is an experiment. Reset optimizer state and reconsider rate, target scale and training duration; depth and width are not guaranteed substitutes.

Moving attention from fine to coarse levels reduces the number of spatial interactions but also removes a direct fine-scale communication stage. Move the whole attention block, check its width/head contract, initialize new projections as above, and treat unavailable shape-compatible weights as new parameters. Evaluate large-scale structure separately from high-frequency detail. For all these changes, compare the three structure/recipe combinations described earlier at matched exposure and report tuning cost.

### B. Add observation conditioning without initially destroying a trained field

For a concrete super-resolution adaptation, start from an unconditional model at the target image size. Fix a training degradation operator: derive the low-resolution observation from the same cropped high-resolution image using bicubic antialiased resizing; upsample the normalized observation to the target size with bilinear interpolation and aligned-corners disabled. For a low-resolution floating pixel value $u_{\rm low}$ in the original byte scale, use $c=u_{\rm low}/128-1$ without extra dequantization; the high-resolution training target follows the original dequantization contract. Keep these declared choices identical at validation and inference. They specify this proposal, not the unrecovered original degradation pipeline. At a $256\times256$ input, the four-level teaching network has spatial sizes $256,128,64,32$ and attention at size 32 plus the middle block; this is not asserted to be P1's super-resolution architecture.

Concatenate the upsampled observation with $x_t$ along channels. Expand the first convolution by copying its old state-channel kernels and initializing the new observation-channel kernels to zero. Copy its bias and all remaining weights. Initially the field equals the unconditional field for every condition. The new kernels can nevertheless receive nonzero gradient because the observation channels are nonzero and the inherited downstream network is trained. This differs from zeroing both a new branch's output and its gate.

Use paired high/low records, the same affine target and independent noise/time draws, with gradients through all declared trainable parameters; the resizing operation and observations are fixed inputs. Start fresh Adam moments. Compare equal old/new learning rates with a smaller old-network rate only if preserving existing quality conflicts with learning conditional dependence. Monitor new-kernel gradients, predicted-field differences when conditions are swapped, held-out paired fidelity, diversity and same-seed unconditional drift. A low loss with no response to changed conditions is not successful conditioning.

At generation, supply only the observed low-resolution image and new Gaussian noise. Repeat the same observation at each ODE stage, then return the raw high-resolution endpoint and its display transform. A different real degradation process requires observed training pairs or a specified forward model. If either is absent, adaptation to that process remains direction-only for that named dependency; synthetic bicubic training does not resolve it. No guidance weight or null-conditioning scheme is silently added.

For latent generation, reuse the fixed-compressor and scaling contract in the [Latent Diffusion report](latent-diffusion-2022-high-resolution-synthesis.md). Cache or sample its explicitly chosen latent representation without updating compressor weights. Set the flow input and velocity-output channels to the latent channel count, such as four in that report's worked case; three-channel image-flow weights are not automatically compatible. Initialize a fresh flow unless a specific compatible mapping is supplied. Preserve a pretrained compressor's stored scalar scale. Any additional per-channel affine normalization is a separately fitted training-only transform with its own saved inverse; do not overwrite that stored scale. Apply these transforms in the declared order, run the flow, undo them in reverse order and decode after integration. Select by decoded metrics, include decoder cost, and acknowledge irreversible compression loss. A latent density is not an exact image density through a lossy decoder.

For a concrete **forecasting** transfer, assume a regular time grid with $F$ observed continuous features, a fixed past length $L$ and future horizon $H$. Split raw time ranges into training, validation and test before constructing windows; a window's entire target interval must remain in its assigned split. At cutoff $k$, take past observations at indices $k-L+1,\ldots,k$ as $c\in\mathbb R^{LF}$ and future values at $k+1,\ldots,k+H$ as $y\in\mathbb R^{HF}$. Flatten in time-major then feature order. Missing or irregular observations require a specified imputation/time representation and are excluded from this fixed-grid example.

Fit each feature's mean and standard deviation from training observations only, replacing a zero standard deviation by one. Save these statistics and apply them to both past and future; no future validation observation contributes to them. The dense network's first layer now consumes $[x_t,\operatorname{time}(t),c]$ with width $HF+192+LF$, while its output remains $HF$. To expand a trained unconditional vector flow, copy the existing state/time columns and bias, append zero context columns, and copy the remaining layers. The initial field is unchanged, but context columns can receive gradients through the trained downstream map. From scratch, use the earlier Xavier/zero-output convention and expect its staged initial learning.

Keep the same CFM target and update procedure, reset Adam state, and declare the adaptation update budget and warm-up. Equal old/new parameter-group rates are the first comparison; reduce the old-group rate only if drift harms held-out predictions before conditional sensitivity develops. Validate fixed context/target windows and fixed path draws. During sampling, keep the same $c$ at all ODE stages, reshape each endpoint to $H\times F$, and invert feature standardization without image clipping. Return joint future samples. With $L=4$, $H=2$ and $F=3$, context width is 12, generated state width is 6, and the conditioned first-layer input width is 210; the solver always evolves only six coordinates. Multiple independent source draws can estimate a mean or quantiles under the learned conditional model; one draw is neither a mean nor a calibrated forecast. Compare fixed-budget forecast errors, interval coverage and responses to changed past context using the same sample count and seeds.

### C. Change path or inference budget

Changing $\delta$ changes the endpoint distribution, even with unchanged shapes. Reuse weights only as a warm start; keep the direct target $y-(1-\delta)\epsilon$, recompute the path, reset optimizer state and reassess error near time one. Smaller endpoint noise may demand a sharper field and more solver evaluations. There is no inference operation that subtracts the unknown training noise from an arbitrary generated sample to restore the unsmoothed data distribution.

A pure clock change can preserve the ideal flow without retraining. Choose a differentiable increasing $\tau:[0,1]\to[0,1]$ with matching endpoints, and deploy
$\widetilde v(s,x)=\tau'(s)v_\theta(\tau(s),x)$.
For example, $\tau(s)=[\exp(\kappa s)-1]/[\exp(\kappa)-1]$ for finite nonzero $\kappa$, with identity at $\kappa=0$. Reuse all weights; change both the time fed to the network and the output multiplier. This has the same exact ODE endpoint, but a finite-step solver can change its error substantially. Check derivative extremes, time range, endpoint accuracy and overflow before accepting a proposed $\kappa$. No optimizer or initialization change is needed for this inference-only wrapper.

If instead training under a new path or biased time sampler, define the new target and objective explicitly. Sampling time from a positive density $\rho(t)$ without correction reweights the loss. To estimate the original uniform-time objective, multiply each example's loss by $1/\rho(t)$, and diagnose its variance. Clipping those weights changes the objective again. C1's optional skewed sampling is therefore not an interchangeable implementation of uniform-time CFM.

### D. Change endpoint coupling with both endpoint laws accounted for

Independent noise/data pairing can produce crossing conditional paths and large target variance at the same state. A concrete minibatch transport proposal is to draw $B$ standard Gaussian source vectors $a_i$ and $B$ data vectors $y_i$, form costs $C_{ij}=\|a_i-y_j\|^2$ in declared standardized coordinates, and solve the finite one-to-one assignment minimizing $\sum_i C_{i,\pi(i)}$, with deterministic tie handling. Treat the assignment as fixed, without gradients through its discrete solver. It preserves each sampled marginal while changing the joint pairing. It is a minibatch assignment, not the global data-distribution optimum. [R5, §3.2.3](https://arxiv.org/html/2302.00482v4)

~~~text
a=normal_like(batch); permutation=lexicographically_first_minimum_cost_assignment(squared_distances(a,batch))
zeta=normal_like(batch); t=uniform01_per_example(); partner=batch[stop_gradient(permutation)]
x=(1-t)*a+t*partner+gamma*zeta; target=partner-a
loss=mean((velocity(t,x)-target)^2)
# Inference for this proposal: start from N(0,(1+gamma^2)I), matching a+gamma*zeta.
~~~

To retain a positive conditional Gaussian density, draw **additional independent** $\zeta_i\sim\mathcal N(0,I_d)$ and set
$$
x_t=(1-t)a_i+t y_{\pi(i)}+\gamma\zeta_i,\qquad
u^*=y_{\pi(i)}-a_i,\qquad \gamma>0.
$$
The source is now $\mathcal N(0,(1+\gamma^2)I_d)$ and the endpoint is $q*\mathcal N(0,\gamma^2I_d)$. Sample and evaluate likelihood with that changed Gaussian source. Reusing the earlier standard-Gaussian sampler would be wrong. Likewise, adding the original $\delta a_i$ to a matched endpoint does not produce independent Gaussian smoothing because $a_i$ and its assigned target are correlated. These endpoint checks are derivations of the specified proposal.

Keep the velocity architecture and use its prior weights only as a warm start. Start fresh optimizer state and compare independent versus matched pairing at the **same** $\gamma$, source law, network and training budget. Hold assignment-batch size separate from microbatch accumulation: splitting one computed assignment for loss accumulation preserves the pairs, recomputing separate assignments changes the method. Quadratic cost storage and assignment work are real costs; cap $B$ before allocating and record pairing time. Assignment failure aborts the update. For conditional tasks, matching across incompatible conditions is not allowed; this proposal is scoped to unconditional training unless a valid within-condition sampling rule is supplied.

## Specific limits and candidate improvements

| Concrete limitation | Implementable response and what could falsify it |
| --- | --- |
| Conditional velocities conflict at shared states; the marginal trajectory can remain curved. | Implement the coupling proposal above. Compare conditional target variance estimates, held-out quality and solver convergence, accounting for assignment cost. A lower assignment cost without better generated results does not establish benefit. |
| Low-budget numerical integration can change semantic content, not merely pixel error. | Compare midpoint budgets with a tighter reference on fixed source draws. The clock wrapper can redistribute effort without changing exact dynamics; accept it only if it improves the chosen accuracy/cost tradeoff. |
| Positive endpoint smoothing changes the desired distribution; zero smoothing can create difficult endpoint geometry. | Sweep explicitly recorded endpoint noise with the direct target and assess both data fidelity and near-endpoint solver cost. Do not use a singular divided field at the endpoint. |
| The network's useful capacity may be misplaced across spatial or temporal scales. | Use the depth/attention edits above; stratify velocity error by time and assess global structure versus local detail. A cheaper model with the original training recipe is only the first comparison. |
| Repeated ODE sampling remains expensive even with simple targets. | Freeze a teacher and predeclare source draws. Integrate all draws at a reference budget; apply the complete collection failure policy below before training. Fit a student to linear interpolants with target endpoint minus source. Retain the source law, reset optimizer state and compare low-budget outputs. Include teacher sampling cost and inherited error. [R3, Algorithm 1](https://arxiv.org/html/2209.03003v1) |
| Euclidean paths do not enforce categorical validity, molecular constraints or manifold support. | Direction-only until the state space, admissible interpolant, tangent field or transition mechanism, measure and output constraints are specified. Clamping the ODE at each step changes its dynamics and density formula; it is not a completed extension. |

For reflow, freeze the teacher identity and solver settings, and draw the complete requested training and held-out source collections in advance. Store their seeds or values. If any teacher solve fails its finite-state or completion checks, abort the pairing stage and return NO_REFLOW_MODEL; completed pairs may remain as diagnostics but must not train or select a student. A repair may change the reference solver configuration and recompute the entire original source collection. It must not replace failed sources with fresh draws or keep only successful pairs. Begin student training only after every predeclared training and held-out pair is valid. Record all attempts and their cost. If repair is unavailable, retain the previously validated teacher separately; no student from the failed stage is accepted.

This rule preserves the declared source collection. As an analytical counterexample, if positive draws from a scalar standard Gaussian always fail, keeping survivors trains on a negative half-Gaussian while deployment still assigns half its mass to positive draws. A similarly filtered held-out set cannot detect that distribution change.

After valid collection, copy a compatible teacher or use the baseline initialization, recording which. Apply the regression/selection procedure to the fixed pairs and assess real-data metrics separately. A refreshed teacher starts a new recorded stage. None of these proposals is claimed as this report's novel result.

## Remaining gaps and sources

The historical endpoint-noise number, full original trainer snapshot, precise U-Net initialization, checkpoint identities and complete benchmark preprocessing/evaluator manifests were not recovered. The original super-resolution conditioning implementation and degradation recipe are also not fully specified. These prevent exact reproduction of the reported numbers, not construction of the documented method. Appendix score notation and probability-estimator wording are reconciled above. No downstream maintained report was found to require correction from these checks.

The later official library is useful evidence for affine path sampling, derivative targets, deterministic ODE integration, trace estimation and inherited U-Net components. Its zero endpoint noise, optional conditioning/guidance, model configurations, optimizer and evaluation behavior must remain separately identified. The report's explicit teaching choices close implementation gaps without being attributed to the historical experiment.

Primary sources and exact read scope:

- **P1:** [Flow Matching for Generative Modeling, supplied v2](https://arxiv.org/abs/2210.02747v2), all 28 pages, including proofs, optimizer/evaluation appendix, all figures and tables.
- **C1:** [Official library at 14f99df2f12c7add6e1ad1b203953fff39a950d3](https://github.com/facebookresearch/flow_matching/tree/14f99df2f12c7add6e1ad1b203953fff39a950d3), path/scheduler, solver, image train/evaluation/configuration and targeted U-Net/helper inspection; file manifest.
- **R1:** [Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/html/2011.13456v2), §4.3 and relevant Appendix D probability-flow discussion.
- **R2:** [Matching Normalizing Flows and Probability Paths on Manifolds](https://arxiv.org/html/2207.04711v1), §§3.1–3.2.
- **R3:** [Flow Straight and Fast](https://arxiv.org/html/2209.03003v1), §2, Algorithm 1 and conditional-expectation interpretation.
- **R4:** [Building Normalizing Flows with Stochastic Interpolants](https://arxiv.org/html/2209.15571v3), §§1.1–2.
- **R5:** [Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport](https://arxiv.org/html/2302.00482v4), §§3.1–3.2.3, Table 1 and Algorithm 1.
- Saved project findings reused only for inherited backbone and frozen-compressor contracts: [DDPM](ddpm-2020-denoising-diffusion.md) and [Latent Diffusion](latent-diffusion-2022-high-resolution-synthesis.md). Their observed results were not refreshed or generalized.

## Review status

Independent document review does not establish model execution, reproduction, measured speed or adaptation benefit.
