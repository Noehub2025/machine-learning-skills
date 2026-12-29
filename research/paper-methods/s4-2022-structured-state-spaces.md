# S4: trainable long filters with a recurrent deployment form

## Conclusion and scope

The Structured State Space Sequence model (S4) makes a particular family of continuous state-space models practical to train on long sequences. Its key change is a numerically usable diagonal-plus-low-rank representation of a structured memory matrix, together with a frequency-domain algorithm for constructing its convolution kernel. The same discrete linear system supports parallel convolution during training and a fixed-size recurrent state during generation. These are two evaluations of one operator, provided that discretization, readout conversion, state initialization and the surrounding network agree.

S4 is useful when long temporal filters and bounded streaming state fit the task. Its linear core uses the same filter for every input; it does not perform content-dependent retrieval like attention. Nonlinear layers and feature mixing make the complete network nonlinear, but they do not turn each core into an adaptive transition. Structured initialization, discretization, numerical stability and the training recipe all matter. The paper's evidence does not establish that the low-rank correction is universally necessary, or that any state-space layer will inherit S4's results.

This report reconstructs the supplied 32-page **arXiv 2111.00396v3, 5 August 2022**, including Appendices A–D. The publication year is ICLR 2022. The revision incorporates later stability advice and updated results; they are identified below. The main tutorial teaches a **stable tied rank-one variant** explicitly distinguished from the original independently learned low-rank factors. It supplies a complete causal layer, training wrapper, recurrent export and consequential adaptations. It does not claim to reproduce every benchmark-specific backbone.

## Method coverage

| Unit | Treatment and engineering consequence |
| --- | --- |
| Continuous, discrete, recurrent and convolutional forms | Reconstructed together; the readout and state convention must agree across forms. |
| Structured initialization and normal-plus-low-rank decomposition | Derived before the fast algorithm; diagonalizing the original nonnormal matrix is not an interchangeable implementation. |
| Frequency kernel and gradients | Four scalar reductions, Fourier convention, finite-length correction, conjugate pairs, padding and backward storage are explicit. |
| Deep network, objectives and returned model | Complete proposed wrapper for classification, causal token prediction and forecasting; published task recipes remain separate. |
| Stable parameterization | Later tied-factor correction is used deliberately; original untied form and its risk are retained. |
| Length, sampling interval, state capacity, depth and bidirectionality | Implementable changes include weight conversion, first gradients, optimizer state and comparisons. |
| Alternative HiPPO measures and exact benchmark reproductions | LegS is the implemented initialization. Other measures require their own matrices and rank; the multiscale image generator and adaptive language head are not silently substituted by the tutorial. |

Here, a **state-space model** is a dynamical system with an internal vector updated as inputs arrive. **HiPPO**, High-order Polynomial Projection Operators, provides structured memory constructions. “Normal” means a matrix commutes with its conjugate transpose; it admits a unitary eigenbasis. “Diagonal plus low rank” describes the matrix representation, not a separate training objective.

## Construction and development

The immediate precursor, [Linear State-Space Layers](https://arxiv.org/html/2110.13985v1), already connects continuous dynamics, recurrence and convolution. Section 3.1 identifies the expensive operations: applying a discretized state matrix and generating the finite sequence of impulse responses. Learning the dynamics prevents treating these as permanently cached preprocessing. S4 changes the matrix representation and kernel-construction algorithm; convolutional training and recurrent evaluation were not invented here.

[HiPPO](https://arxiv.org/html/2008.07669v1), Section 3, motivates a polynomial-memory initialization. Its scaled Legendre construction has time-dependent dynamics. S4 uses a time-invariant matrix initialized from that construction and then learns its parameters. The original projection interpretation and scale properties are not automatic guarantees for the learned S4 network.

For one scalar channel, write the continuous system as

$$
\frac{dx(t)}{dt}=Ax(t)+bu(t),\qquad y(t)=cx(t)+Du(t).
$$

The state is a column $x\in\mathbb C^N$, $A\in\mathbb C^{N\times N}$, $b\in\mathbb C^N$, **$c\in\mathbb C^{1\times N}$ is a row**, and $D$ is a real scalar. A star denotes conjugate transpose; $cx$ already includes the chosen row coefficients and receives no extra conjugation.

With positive interval $\Delta$, bilinear discretization gives

$$
\bar A=(I-\Delta A/2)^{-1}(I+\Delta A/2),\qquad
\bar b=(I-\Delta A/2)^{-1}\Delta b.
$$

Use $x_t=\bar A x_{t-1}+\bar b u_t$, $y_t=cx_t+Du_t$, with $x_{-1}=0$. Unrolling gives $K_j=c\bar A^j\bar b$ and $y_t=\sum_{j=0}^{t}K_j u_{t-j}+Du_t$. The first impulse coefficient is $c\bar b$, not $cb$ or $c\bar A\bar b$.

The difficulty is generating these coefficients repeatedly while learning $A$. For zero-based $n,k$, S4's LegS initialization is

$$
(A_0)_{nk}=
\begin{cases}
-\sqrt{2n+1}\sqrt{2k+1},& n>k,\\
-(n+1),&n=k,\\
0,&n<k,
\end{cases}
\qquad (b_0)_n=\sqrt{2n+1}.
$$

Set $(p_0)_n=\sqrt{n+1/2}$. Then $A_0+p_0p_0^\top=-I/2+S$, where $S^\top=-S$. This normal matrix has a well-conditioned unitary eigenbasis $V$, unlike an arbitrary eigenbasis of $A_0$. In that basis,

$$
A=V^*A_0V=\Lambda-pp^*,\qquad b=V^*b_0,\qquad
p=V^*p_0,\qquad c=c_0V.
$$

The original method learns a more general $A=\Lambda-pq^*$. The supplied revision's Section 3.4 credits the subsequent [SaShiMi work](https://proceedings.mlr.press/v162/goel22a/goel22a.pdf), Section 4.1, for the tied-factor repair. SaShiMi proves a sufficient negative-real-diagonal condition, but reports stable experimental solutions without explicitly restricting that diagonal. The pinned implementation supports an exponential constraint, which this tutorial deliberately enforces; its benefit is not separately established by the cited experiment:
$\lambda_n=-\exp(\alpha_n)+i\omega_n$, $\Delta=\exp(\delta)$ and $A=\Lambda-pp^*$. For any nonzero $v$,
$\operatorname{Re}(v^*Av)=\sum_n\operatorname{Re}(\lambda_n)|v_n|^2-|p^*v|^2<0$.
Thus the continuous system is stable in exact arithmetic, and bilinear discretization maps its eigenvalues inside the unit disk. Overflow, underflow and poorly conditioned calculations still require checks.

Later [diagonal state-space work](https://arxiv.org/html/2206.11893v2) shows that carefully initialized diagonal models can perform strongly without S4's learned low-rank term. Its Section 4 relates a normal-part diagonal initialization to S4 in an infinite-state limit; this is not a guarantee that deleting the correction from a finite trained checkpoint preserves its function. This changes the engineering conclusion: compare structured alternatives and their training conditions rather than treating the low-rank term as the sole explanation of accuracy.

## What the diagrams establish

| Visual location in supplied PDF | Direct reading and implementation consequence |
| --- | --- |
| Figure 1, p. 2 | The continuous, recurrent and convolutional views share the state-space operator. The diagram does not specify how a learned finite-length readout becomes a recurrent readout; Appendix C is necessary. |
| Algorithm 1, p. 6 | Diagonal/low-rank factors feed Cauchy reductions, a rank-one correction and an inverse transform. The truncated readout is an input to the algorithm, not the physical readout used unchanged at every length. |
| Figure 2, p. 8; Figure 6, p. 32 | Figure 2 shows Path-X filters reshaped from $16{,}384$ positions to a $128\times128$ image; Figure 6 is captioned Pathfinder. Early-layer filters concentrate near short lags, while later filters include broader row-aligned patterns. These are filters plotted over sequence positions, not per-example attention maps or causal ablations of individual coefficients. |
| Figures 3–4, p. 12 | Training and validation curves separate memorizing training examples from generalization. Structured initialization and trainability are varied; adding dropout changes the recipe again. |
| Figure 5, p. 30 | Forecasting uses a context followed by a prediction region, with outputs taken over that region. Implementers must specify what enters unknown future positions and which outputs receive loss. |
| Tables 1–14 and adjacent text, pp. 7–12, 26–32 | Complexity, kernel microbenchmarks, task quality, original versus revised scores and task-specific training choices require different interpretations. They cannot be merged into one universal speed/accuracy claim. |

Two typesetting inconsistencies are resolved by algebra rather than copied: Appendix C.1's prose gives the wrong sign for the diagonal of the normal part, whereas the displayed matrix and Equation 2 give $-1/2$. Algorithm 1 and Appendix C use different signs for Fourier nodes. This report fixes the forward transform to negative-exponent nodes and the inverse to its matching positive-exponent convention.

## Evidence and possible causes

**Practical kernel construction is a substantial contribution.** Table 2 reports a single-layer forward/backward benchmark on an A100. At feature width $512$, the reported LSSL/S4 times are $140.7/4.75$ ms and memory $13{,}140/33.5$ MB. The comparison matches parameter counts by using different state sizes: LSSL uses $N=H$, S4 uses $N=H/4$. It is not a same-state-size experiment or an end-to-end optimizer-step timing. Appendix A says the implementation computes Cauchy sums using a direct arithmetic algorithm with specialized memory handling. Its arithmetic is $O(NL)$, despite the existence of near-linear theoretical algorithms.

**Initialization affects more than training loss.** In Figure 3, several trainable initializations fit the training set, yet validation accuracies remain separated by over fifteen points. Figure 4 finds that random normal-plus-low-rank matrices do not recover the structured initialization's result; dropout $0.1$ further changes the comparison. This supports a useful inductive bias under that small sequential-image recipe. It does not establish that polynomial-memory semantics survive arbitrary learning, or that a random real diagonal baseline rules out all complex diagonal models.

**Updated scores must retain their recipes.** Appendix D.2/Table 10 preserves an original Long Range Arena average of $80.48\%$ and Path-X accuracy of $88.10\%$. The revised Table 4 includes later results, averaging $86.09\%$ with Path-X $96.35\%$. The pinned updated Path-X configuration changes bidirectionality, gating, initialization interval, regularization, schedule and training duration. Attribute the updated result to that later system, not merely the original frequency algorithm.

**Generation quality and speed are separate rows.** In Table 7, base S4 has $2.92$ bits per dimension and a reported $65.1\times$ generation-speed ratio; the larger model has $2.85$ bits per dimension and $10.5\times$. Do not attach the base model's speed to the large model's quality. Timings use the largest fitting batch and include cross-implementation comparisons. Appendix D.3 also notes differences in what language-model timings include. They do not establish single-stream latency on another device.

**Transfers are conditional.** The reported Speech Commands results use the ten-class subset later named SC10, not the full 35-class dataset. The raw-waveform model's reported half-rate result demonstrates a particular transfer, not arbitrary rate invariance. Forecasting Tables 13–14 include settings where S4 is worse; for example, multivariate ETTh1 at horizon $336$ has mean squared error $1.407$ versus Informer's $1.128$. Input representation, normalization, future information and task recipes remain alternative explanations.

**A changed training horizon can change the result.** Appendix D.5 updates WikiText-103 test perplexity from $21.28$ to $20.95$ after changing per-device batch/context from $8/1024$ to $1/8192$. This retains the token count but changes available context. S4 and the reported Transformer also use different optimizers and schedules. Neither comparison isolates the effect of the state-space operator.

For adoption, compare the existing model, an S4 replacement under the unchanged recipe, and a retuned S4 model under a declared compute budget. If the latter wins, include a baseline with comparable tuning effort. Record loss, validation quality, full update cost, memory and deployment cost separately. These comparisons help distinguish direct substitutability, training mismatch and practical value; poor performance after retuning still does not uniquely identify a causal mechanism.

## Implement the method

### 1. Fix shapes, real-valued semantics and initialization

Inputs are real arrays $U\in\mathbb R^{B\times L\times H}$. Each of $H$ channels has an independent state of positive even size $N$ and scalar input/output. Parameters may be tied across channels, but the primary tutorial does not tie them. Mixing across features happens outside the core. Choose a positive integer reference kernel length $L_0\geq L$ for all training batches; shorter nonempty inputs use a prefix of that kernel.

Construct $A_0,b_0,p_0$ above in adequate precision. Form $S=A_0+p_0p_0^\top+I/2$. Diagonalize the Hermitian matrix $-iS$ to obtain real frequencies and unitary eigenvectors; then $\Lambda=-I/2+i\operatorname{diag}(\omega)$. Arrange eigenvectors in conjugate pairs, verifying the reconstructed real matrices and unitary basis. Transform $b_0,p_0,c_0$ in the same basis. Do not independently sort eigenvalues without permuting all corresponding coordinates.

As an explicit proposed initialization, draw independent real $c_0$ entries from a zero-mean Gaussian with variance $1/N$, set $D=1$, and sample $\delta$ uniformly between $\log(0.001)$ and $\log(0.1)$ independently per feature. The interval is a historical starting range, not a physical time unit or universal optimum; longer contexts may need smaller intervals. The historical code instead initializes its direct path randomly. A published common state size is $N=64$; select it against memory, state cost and validation quality.

Store one member of each conjugate pair as independent real and imaginary coordinates. Reconstruct the full arrays with conjugation before the following formulas. Keep $\alpha,\omega,p,b,c$ pairing consistent, and optimize only the independent coordinates. All sums below cover the **full** $N$ coordinates; do not add another factor of two. For a real input, the reconstructed state and output have conjugate symmetry, so the output is real up to numerical error.

After discretization, initialize the trainable row
$\widetilde c=c(I-\bar A^{L_0})$ **before creating optimizer state**. Learn $\widetilde c$ directly at fixed $L_0$, as allowed by Appendix C.3. Keep $L_0$ in the checkpoint. A learned $\widetilde c$ is not a physical readout independent of $\bar A$ and length.

### 2. Derive the finite kernel without a sequence of dense matrix powers

Let $z_k=\exp(-2\pi i k/L_0)$ for $0\leq k<L_0$. The discrete Fourier transform of the finite kernel is

$$
F_k=\sum_{j=0}^{L_0-1}K_jz_k^j
=c(I-\bar A^{L_0})(I-z_k\bar A)^{-1}\bar b.
$$

The equality uses $z_k^{L_0}=1$. Replacing the first two factors by $\widetilde c$ gives a frequency-domain resolvent. The Woodbury identity reduces its inverse to four scalar sums.

For a formula that also handles $z=-1$, define

$$
s=\Delta/2,\quad \beta=s(1+z),\quad
r_n(z)=\frac{1}{1-z-s(1+z)\lambda_n}.
$$

Compute

$$
\begin{aligned}
a_{00}&=\sum_n\widetilde c_n r_n b_n,&
a_{01}&=\sum_n\widetilde c_n r_n p_n,\\
a_{10}&=\sum_n p_n^*r_n b_n,&
a_{11}&=\sum_n p_n^*r_n p_n,\\
F(z)&=\Delta\left(a_{00}-\frac{\beta a_{01}a_{10}}{1+\beta a_{11}}\right).
\end{aligned}
$$

Here $p_n^*$ means the conjugate of that scalar. Away from $z=-1$, this is an algebraic rescaling of the paper's Cauchy formula. At $z=-1$, $\beta=0$ and $r_n=1/2$, giving the finite value $F(-1)=\Delta\widetilde c b/2$ without dividing by $1+z$. For the original untied form, replace conjugated $p$ in the last two sums by conjugated $q$.

~~~text
initialize_one_feature(N,L0):
    b0[n] = sqrt(2*n+1); p0[n] = sqrt(n+0.5) for n in range(N)
    A0[n,k] = -b0[n]*b0[k] if n>k else (-(n+1) if n==k else 0)
    omega,V = hermitian_eigh(-i*(A0+outer(p0,p0)+I/2))
    align conjugate eigenvectors/phases and carry that permutation through all coordinates
    c0=independent_normal(N,variance=1/N); D=1
    lambda = -.5+i*omega; b = V^H @ b0; p = V^H @ p0; c = c0 @ V
    Delta = exp(uniform(log(.001),log(.1))); A = diag(lambda)-outer(p,conj(p))
    Abar = solve(I-Delta*A/2,I+Delta*A/2)
    ctilde = c @ (I-matrix_power(Abar,L0))
    store independent conjugate halves, alpha=log(.5), log(Delta), and trainable ctilde

make_kernel(independent_parameters, reference_length):
    L0=reference_length; F=empty_complex(num_features,L0)
    full(v)=concat(v,conj(v))
    for h in range(num_features):
        par=independent_parameters[h]
        b,p,ctilde=full(par.b_half),full(par.p_half),full(par.ctilde_half)
        alpha=concat(par.alpha_half,par.alpha_half); omega=concat(par.omega_half,-par.omega_half)
        lambda=-exp(alpha)+i*omega; Delta=exp(par.log_interval)
        require finite(b,p,ctilde,lambda,Delta) and Delta>0 and all(real(lambda)<0)
        for k in range(L0):
            z = -1 if 2*k==L0 else exp(-2*pi*i*k/L0)
            beta = Delta*(1+z)/2; r = 1/(1-z-beta*lambda)
            a00=sum(ctilde*r*b); a01=sum(ctilde*r*p)
            a10=sum(conj(p)*r*b); a11=sum(conj(p)*r*p)
            den=1+beta*a11; require finite_nonzero(den)
            F[h,k]=Delta*(a00-beta*a01*a10/den); require finite(F[h,k])
    kernel=ifft(F,axis=frequency,normalization=1/L0)
    require finite(kernel) and imaginary_residual_within_tolerance_per_feature(kernel)
    return real(kernel), independent_parameters, transform_metadata_for_backward
~~~

Reject a zero or numerically unusable denominator instead of adding an undocumented epsilon that changes the operator. Small residuals and scale-aware tolerances must be set for the chosen precision; retrying in higher precision is a separate logged attempt using the same parameters. If it still fails, no kernel or backward context is valid. Stable dynamics alone do not certify every finite-precision reduction.

### 3. Apply a linear convolution and differentiate the actual algorithm

Crop the kernel to $K_0,\ldots,K_{L-1}$. Pad input and kernel to a transform length at least $2L-1$, multiply their transforms, invert and keep the first $L$ outputs. This is a **linear causal convolution**. The length-$L_0$ transform used to construct the kernel does not authorize circular convolution of an unpadded input.

~~~text
ssm_sequence(U, valid_lengths, parameters, reference_length):
    B,T,H = shape(U); require 0<T<=reference_length and all(0<=valid_lengths<=T)
    valid = arange(T)[None,:] < valid_lengths[:,None]
    X = where(valid[:,:,None],U,0)
    K,independent,transform_context = make_kernel(parameters,reference_length)
    Lfft = next_power_of_two(2*T-1)
    for h in range(H):
        fft_k = rfft(K[h,:T],length=Lfft)
        for b in range(B):
            linear = irfft(rfft(X[b,:,h],length=Lfft)*fft_k,length=Lfft)[:T]
            Y[b,:,h] = where(valid[b],linear+parameters.D[h]*X[b,:,h],0)
    return Y,(X,valid,K,independent,transform_context,Lfft)  # retain graph or replay for adjoints
~~~

The loss gradient flows through the kernel, the four sums, $\widetilde c,b,p,\alpha,\omega,\delta$, the direct path and the inputs. For one real channel with upstream gradient $g_t$, the kernel derivative is
$g_{K_j}=\sum_b\sum_{t=j}^{L-1}g_{b,t}u_{b,t-j}$, and the direct-path derivative is
$g_D=\sum_{b,t}g_{b,t}u_{b,t}$.
The input derivative is the reverse correlation with $K$ plus $Dg$. Set padded loss gradients to zero. These sums include all batch participants before the optimizer update.

Pad $g_K$ to $L_0$. With the real differential convention
$d\mathcal L=\operatorname{Re}\sum_k h_k^*\,dF_k$, the adjoint of the normalized inverse transform is $h=\operatorname{FFT}(g_K)/L_0$. Recompute each frequency chunk's four sums from the saved independent parameters and differentiate its scalar contribution $\operatorname{Re}\sum_k h_k^*F_k$. Accumulate parameter gradients across chunks, including both occurrences of $p$ and the conjugate expansion. Differentiating real and imaginary coordinates avoids ambiguity about complex-gradient conventions. The chain rules include $\partial\lambda/\partial\alpha=-\exp(\alpha)$ and $\partial\Delta/\partial\delta=\Delta$.

Ordinary automatic differentiation of a fully materialized state-by-frequency tensor can store $O(HNL_0)$ intermediates. Chunked forward alone does not eliminate that storage if backward retains every chunk. Save parameters and frequency adjoints, then recompute and release each chunk during backward. This changes storage and arithmetic, not the objective; it is an implementation design, not a claim that an arbitrary tensor library fuses it automatically.

### 4. Export the recurrent form without changing the learned operator

For a frozen checkpoint, build $\bar A$ and solve the row equation
$c(I-\bar A^{L_0})=\widetilde c$ for $c$. Use a linear solve, not an explicit inverse. Check the residual, finiteness and conditioning before publishing the export. The exact matrix is invertible under strict stability; a matrix close to singular can still make export unusable in the selected precision.

For a linear-time rank-one update, precompute $d_n=(2/\Delta-\lambda_n)^{-1}$ and $\rho=1+p^*(d\odot p)$. Then

$$
v=(2/\Delta+\lambda)\odot x-p(p^*x)+2bu,\qquad
x'=d\odot v-(d\odot p)\frac{p^*(d\odot v)}{\rho},\qquad
y=cx'+Du.
$$

~~~text
stream_step(u, old_state, frozen_export):
    validate export identity, interval and feature/state dimensions
    # Frozen export solves transpose(I-Abar^L0) @ transpose(c) = transpose(ctilde).
    d=1/(2/Delta-lambda); rho=1+sum(conj(p)*d*p); require finite_nonzero(rho)
    v=(2/Delta+lambda)*old_state - p*sum(conj(p)*old_state) + 2*b*u
    t=d*v; candidate_state=t-d*p*sum(conj(p)*t)/rho
    candidate_output=sum(c*candidate_state)+D*u
    if any computed value is invalid: return failure and leave old_state unchanged
    return real(candidate_output), candidate_state
~~~

Each layer retains its own state per stream. Reset every layer at a new independent sequence. Continuing a chunk carries state; resetting at each chunk changes the function. With nonzero initial state, a convolution also needs the homogeneous response $c\bar A^{t+1}x_{-1}$; a zero-state convolution cannot substitute for it. Recurrent training must retain the graph across chunks for full backpropagation, or explicitly declare truncated backpropagation and its boundary detachment. The pinned code's detached state helper is not evidence of full cross-chunk gradients.

Use the same feature mixing, normalization and heads in recurrent mode. Cache derived quantities only for a frozen parameter/version/interval combination. Invalidate them after parameter updates, length-coordinate conversions or rate changes. The historical release defaults to a dense recurrent mode; explicitly choosing a structured linear update is required for the $O(N)$ core arithmetic.

**Analytical boundary trace.** In a one-dimensional real system with $A=-1$, $b=c=1$, $\Delta=1$, $D=0$ and $L_0=2$, the discrete parameters are $\bar A=1/3$, $\bar b=2/3$, so $K=(2/3,2/9)$. The trained coordinate is $\widetilde c=8/9$. Fourier values are $(8/9,4/9)$ and their inverse is exactly that kernel. Forgetting the finite-length correction gives $(3/4,1/4)$ instead. Copying $\widetilde c$ into the recurrent readout produces first output $16/27$ rather than $2/3$. This scalar example checks algebra and ordering; it does not execute the method or use the paired LegS initializer.

### 5. Complete the surrounding model and learning loop

The following is a **proposed complete wrapper**, not an exact reproduction of every paper experiment. Project numerical input features to width $H$. For token identifiers, instead look up a learned table $E\in\mathbb R^{V_{\mathrm{ocab}}\times H}$, including beginning/end symbols; initialize its entries independently from $\mathcal N(0,1/H)$. In each residual block: normalize across features independently at each token, apply the S4 core, apply the Gaussian error linear unit activation, project from $H$ to $2H$, split into $a,b$, produce $a\odot\sigma(b)$, apply dropout and add the residual. The split operation is a gated linear unit. Use per-token layer normalization with learned scale/bias initialized to one/zero and positive numerical epsilon, for example $10^{-5}$. For the numerical input projection, block projection and task heads, draw independent weights uniformly from $[-a_0,a_0]$, where $a_0=\sqrt{6/(d_{\mathrm{in}}+d_{\mathrm{out}})}$, and use zero biases. These are proposed starts; inspect activation and gradient scales when changing widths or modalities. Zero padded representations after input projection, before each S4 call and after each residual block; projection biases must not create a padded history.

Dropout uses a saved random stream during training and is disabled during evaluation. A sequence-constant feature-dropout mask is a reasonable declared choice; its inverse keep-probability scaling and mask sharing must match recomputation. The wrapper uses no time-aggregating batch normalization, which would prevent a causal training/inference equivalence.

Choose a head and supervision that match the objects:

| Scenario | Inputs, objective and final output |
| --- | --- |
| Sequence classification | Project observed per-step features, mean-pool only valid final tokens, then a linear class head and cross-entropy. Average over nonempty labeled examples. Return class probabilities and the smallest class identifier on an exact argmax tie. Empty examples return an explicit unavailable prediction. |
| Causal token modeling | At position zero feed a beginning token; at position $t>0$ feed the previous target token. Predict the current token with a vocabulary head. Sum cross-entropy over valid target tokens and divide by their total count, including across accumulation/distributed partitions. At inference carry states through the prompt and generated prefix, select argmax with a fixed tie rule or a declared seeded sampling rule, and stop at an end token or length limit. Return generated tokens and updated stream states. |
| Forecasting | Fit per-channel location/scale on training observations only; define a safe scale for constant channels. Feed context values plus observation indicators and genuinely known future covariates. Fill unknown future values with zero in normalized coordinates and mark them unobserved. Process context plus horizon; apply a numerical prediction head to the horizon only. Average squared error over valid target scalars, then invert scaling for returned forecasts. Never feed unknown future targets. |

An internal missing observation is not right padding: time still passes. Include an observation indicator and a declared imputation rule, or use the irregular-time extension below. A missing entire target batch produces no optimizer step. For classification, splitting a sequence and averaging window predictions is not equivalent to mean-pooling its full-context token representations.

Use an explicitly constructed optimizer group for the state-space parameters. The paper reports AdamW and a maximum state-space learning rate of $10^{-3}$ in several tasks. The pinned code attaches special optimizer metadata to dynamics, input and interval parameters but not to its readout; merely copying those attributes does not make an arbitrary optimizer honor them. For this tutorial, use real-coordinate AdamW, zero decay on all core parameters, and a separately chosen core peak rate capped at that published starting value; include $\widetilde c$ explicitly. This is a conservative proposed grouping. Choose dense-weight decay and dropout against validation; do not decay normalization scales or biases by accidental group inheritance.

For each group $g$, define $\eta_g(t)=m_g\eta_{\mathrm{peak}}s(t)$ using **successful optimizer steps**. Record peak rate, multipliers, warmup length, total steps and terminal rate. A linear warmup followed by cosine decay is one complete proposed schedule: for warmup $W>0$, use $s(t)=(t+1)/W$ while $t<W$; subsequently decay continuously from one to a specified terminal fraction by the planned final step. With no warmup, start at the peak. Shortening the run requires a newly declared schedule rather than truncating the original decay by accident. The original paper also uses plateau schedules; these are alternative recipes, not one combined default.

~~~text
train(model, training_stream, validation_set, optimizer_plan):
    initialize transformed readouts before optimizer creation
    initialize real-coordinate moments, update counter, RNG and data cursor
    best_checkpoint = none
    for each planned effective batch until its declared budget is exhausted:
        form the global valid-loss denominator before accumulating gradients
        if denominator is zero: consume the batch, record it, do not update
        compute predictions, normalized loss and gradients at one parameter version
        reject nonfinite forward values or gradients; clear partial gradients
        optionally clip the complete gradient; check its computed norm before use
        construct tentative AdamW moments and parameter update
        check tentative moments, corrected moments, denominators and increments
        require nonnegative second moments and strictly positive update denominators
        check tentative raw parameters AND derived diagonal, intervals and kernels
        if any check fails: discard tentative update, moments and step increment
        otherwise commit parameters, moments and successful-step counter together
        invalidate all derived kernel/recurrent caches
        at scheduled validation points:
            evaluate all valid examples without dropout or parameter updates
            aggregate sums and counts, not unweighted averages of unequal batches
            retain a full checkpoint only when the declared metric improves
    return the best valid checkpoint and its metric, or an explicit no-valid-result
~~~

For completeness, real-coordinate AdamW uses first/second moments
$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$ and
$v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$,
bias corrections for that parameter's actual update age, and
$\theta_t=(1-\eta_t w)\theta_{t-1}-\eta_t\widehat m_t/(\sqrt{\widehat v_t}+\epsilon)$.
Declare $\beta_1,\beta_2,\epsilon$ and clipping threshold if used; ordinary starts such as $0.9,0.999,10^{-8}$ are proposed, not identified paper settings. A frozen parameter's moments/age do not advance. Newly introduced parameters start with zero moments and age zero.

The shared candidate-update check requires **finite first and second moments, finite bias-corrected moments, finite positive update denominators, finite increments and finite raw parameters**, in addition to the method-specific derived-state checks. Second moments must be nonnegative before taking square roots. Validate computed clipping norms/scales before using them, and reject invalid optimizer state under the same atomic failure rule in every training variant. Restore checkpoints only after checking their saved parameters, moments, nonnegative integer ages and schedule state; a corrupt saved optimizer state is not a valid resume point.

An analytical failure case explains the extra check. In a finite-precision format, a finite gradient can be large enough that $(1-\beta_2)g^2$ overflows. The first moment can remain finite while the second becomes infinite. Dividing the first moment by its infinite denominator can yield a zero increment, leaving the parameter and its kernel finite. Checking only gradients, parameters and kernels would then commit a corrupt optimizer state. Reject the attempted update before storing any candidate moment or advancing its age; no numerical experiment is needed to identify this failure path.

Failure consumes the attempted batch and its random draws under this tutorial's policy, but leaves the last committed model, moments and successful-step schedule unchanged. A repeated failure terminates at a predeclared attempt limit and returns the best valid checkpoint, if any, together with the failure reason. Save data position, random state, optimizer groups/ages, schedule, preprocessing, $L_0$, best metric and all parameters for resumption. Restore them together; do not reuse stale generated kernels. Ties in validation retain the earlier checkpoint. If validation has no valid targets, it cannot select a model; a last committed checkpoint may be retained for diagnosis but is not a selected result.

For deployment, return the selected full network, preprocessing, label/token maps, masking and timing conventions, interval metadata and either trainable convolution coordinates or a verified physical-readout export. A classification stream additionally accumulates valid-token sums and counts. A state vector alone is not a model or a complete prediction.

## Use and adapt the method

### Choose the mapping before choosing the state size

Waveform samples, sensor readings and ordered tokens can each become sequence positions, but their spacing and available information differ. A waveform channel has a physical sampling interval; token positions usually do not. Flattened image pixels impose a scan order and discard explicit two-dimensional locality unless the representation restores it. A graph's arbitrary node enumeration is an invalid replacement for graph connectivity: changing enumeration changes a sequential S4 model unless another mechanism enforces the required symmetry. Use the maintained [graph-network report](gin-2019-graph-network-expressiveness.md) for that different requirement.

Supervised labels or targets remain necessary for the tutorial objectives. Reusing S4's architecture on a new modality does not supply a compatible pretrained input projection, vocabulary, head or preprocessing. Compare training from scratch with any justified weight transfer. State size controls memory dynamics; feature width controls representation/mixing; depth adds nonlinear transformations. They are not interchangeable capacity units.

### A. Change execution form while preserving the checkpoint

To replace full convolution with streaming recurrence, freeze the selected checkpoint, recover physical readouts, build the structured recurrence and disable dropout. Preserve the input projection, block order, normalization, direct terms and heads. Initialize all states to zero and process the identical inputs in identical order. Check complete outputs and several chunk boundaries, including a one-token chunk; compare tolerances appropriate to precision. This is an analytical equivalence and a proposed acceptance check, not a test performed here.

No parameter training is required for the frozen conversion, and optimizer state remains untouched. A failure before any training suggests conversion, state, padding, numerical or wrapper mismatch rather than a need to retune learning rate. Batch normalization across time, bidirectionality and inconsistent dropout prevent the simple streaming equivalence.

**Resuming training requires a different setup from frozen export.** To retain the same optimizer coordinates, keep $\widetilde c,\alpha,\omega,p,b,\delta,D$ as the trainable parameters at fixed $L_0$. At every parameter version, differentiably construct $\bar A$, its power, the solve for physical $c$, and the recurrence factors. Use that live graph throughout the effective batch; do not detach the recovered readout or call the historical inference-only step setup. Writing $M=I-\bar A^{L_0}$, its differential is
$dc=(d\widetilde c+c\,d(\bar A^{L_0}))M^{-1}$.
Both terms must reach the original parameters. Restore their unchanged optimizer moments/ages only under this unchanged-coordinate procedure.

~~~text
one_recurrent_training_update(current_parameters, complete_sequences):
    construct live discrete matrices, matrix powers and readout solve
    check derived values and solve residuals before processing inputs
    reset states for independent sequences
    process all chunks in order with one parameter version and retained graph
    aggregate the declared global loss and backpropagate through recurrence and solve
    build tentative moments and original-coordinate parameters
    apply the shared complete optimizer-state check to all tentative update values
    check tentative derived dynamics, kernels and physical-readout solve
    commit atomically or reject under the main failure policy
    discard derived graphs/caches; rebuild from committed parameters on the next attempt
~~~

Do not update parameters halfway through the retained sequence graph. If truncating backpropagation, explicitly detach boundary states and acknowledge the changed learning procedure; states computed before an update are not the exact current-model history. Replay the prefix under the new parameters when that exact state is required. Resumption restores original-coordinate parameters, optimizer ages, data position and random state, then rebuilds the differentiable conversion; a frozen physical-readout export cannot substitute. With a dense differentiable matrix-power/solve implementation, charge roughly $O(HN^3\log L_0)$ work per rebuilt parameter version and $O(HN^2\log L_0)$ retained power intermediates, plus recurrent activations; these are repeated training costs.

### B. Change maximum length or sampling interval

These changes have different meanings. A longer sequence at the same sampling rate gives the model more time/history. A different sampling rate changes the spacing between observations. Neither operation is implemented by resizing a parameter array.

~~~text
convert_length_or_rate(frozen_checkpoint, new_reference_length, rate_ratio):
    recover physical readout c from the old reference length and old discretization
    keep continuous diagonal, low-rank factor, input vector and direct path
    set new interval = old interval times rate_ratio
    discretize again; compute new transformed readout at new_reference_length
    validate solve residuals, finite derived parameters and resulting kernel
    publish a new checkpoint identity only after all checks pass
    discard every old convolution/recurrent cache and active stream state
~~~

For a pure length change, set the rate ratio to one and
$\widetilde c_{\mathrm{new}}=c(I-\bar A^{L_{\mathrm{new}}})$.
For doubling, this reduces to
$\widetilde c_{2L}=\widetilde c_L(I+\bar A^L)$.
The physical system and its outputs on shared input prefixes are preserved in exact arithmetic. Extending beyond the training horizon exposes learned dynamics that may generalize poorly; it does not guarantee quality at new lengths.

For old/new sample rates $f_{\mathrm{old}},f_{\mathrm{new}}$, use
$\Delta_{\mathrm{new}}=\Delta_{\mathrm{old}}f_{\mathrm{old}}/f_{\mathrm{new}}$ and recompute the transformed readout using the new $\bar A$. Preserve physical $c$, not its old finite-length coordinate. Resample observations with an appropriate anti-aliasing policy before reducing their rate; keep targets and known covariates aligned. The continuous parameterization is retained, but discrete outputs at different rates need not be identical because discretization, observations and nonlinear layers also change.

If fine-tuning after either conversion, reset moments and update ages for the **whole core group** as a declared conservative policy: the readout transformation depends jointly on dynamics and interval, so copying its old moments is not a valid coordinate transport. Preserve unaffected dense-layer moments and ages. Compare with an unchanged checkpoint receiving the same core-state reset and budget. Start converted core rates below the previous effective rate if kernel/gradient scales shift; increase only after checking loss, state norms, kernel tails and readout-solve residuals. Replan warmup and decay for the fine-tuning budget. Inspect matching-prefix outputs before training, unchanged-recipe transfer, and budgeted retuning separately.

The pinned release performs readout length transformations in a no-gradient helper, without transporting optimizer moments there. This report's explicit conversion avoids silently changing coordinates during an ordinary training forward pass.

### C. Add memory capacity without pretending a larger HiPPO basis is a prefix

Changing $N$ changes the initializer and eigenbasis. Copying the first coordinates of a trained system into a newly diagonalized larger one has no general preservation guarantee. A concrete preserving alternative is to add an **independent parallel S4 branch inside the same core sum**, before the existing nonlinear activation:

$$
y=\operatorname{S4}_{\mathrm{old}}(u)+\operatorname{S4}_{\mathrm{new}}(u).
$$

Initialize the new branch's dynamics, input vector and intervals normally, but set its transformed readout and direct term to zero. Retain every old parameter and its optimizer state. The new branch initially contributes zero for any zero-state sequence, so the old layer function is preserved. New readout and direct-path gradients can be nonzero on the first backward pass; dynamics, input-vector and interval gradients are initially zero through the zero readout. After the readout updates, those parameters can learn. Do not also add a zero multiplicative branch gate, which would block both entry points.

Create zero moments and fresh update ages for new parameters. Use a separate new-readout rate and a capped dynamics rate; optionally train only the new readout/direct term for a short, declared stage before enabling dynamics. Frozen old parameters retain their ages. At transition, use a short warmup for newly active groups, not a reset of unrelated schedules. Compare full old-model fine-tuning under the same budget, added branch with frozen dynamics, and added branch with learned dynamics. Monitor branch-output scale, first nonzero gradients, long-lag kernel changes and validation; a gain may come from extra parameters or tuning rather than memory order alone.

This construction increases state and kernel work by the new branch's state size. It is not the same parameterization as one larger LegS system. For a strict smaller model, initialize a smaller complete model or explicitly remove a trained branch, measure the immediate output change, and retune. There is no general exact truncation rule for arbitrary trained coordinates. A fresh smaller system remains fully implementable; function-preserving compression of an arbitrary checkpoint would additionally require a specified reduction criterion and acceptable approximation error.

### D. Add depth or change feature width

Insert a residual block as $h'=h+\gamma F(h)$, with $\gamma=0$ and a normally initialized nonzero branch $F$. The initial function is unchanged in deterministic evaluation; for a training comparison, preserve the old layers' dropout masks by giving the new branch its own random stream. The scalar gate learns first, while branch gradients are zero until the gate becomes nonzero. Initialize new optimizer state separately, use no decay on the gate, and monitor its gradient and branch scale. A zero final branch projection **and** zero gate would prevent either from learning on the first step. Once the gate moves, check activation/gradient scales and use a lower branch peak rate or longer warmup if updates destabilize the existing network. Match old-model fine-tuning and total training exposure in comparisons.

Removing a block deletes nonlinear interactions and generally changes the function immediately. A gradual gate reduction is a trainable compression experiment, not a guarantee that the remaining blocks compensate. Keep the gate in the forward graph throughout the transition, train against the original task, then evaluate the exact removed-block model at completion.

Changing $H$ requires resizing input/output projections, every state-space copy, normalization and feature-mixing layers. Initialize a complete new-width model with the same recipes and select its core interval/state size independently. The simple proposal is training from scratch, with a separately selected peak rate and regularization. Copying channel prefixes through layer normalization does not preserve the old model, because normalization statistics change. Architecture reuse is available; an arbitrary exact pretrained-width conversion is not supplied.

### E. Add future context only where the task permits it

For offline classification, define an explicit bidirectional variant by applying a second causal core to the reversal of each **valid** sequence and reversing its outputs back:
$y_t=(K^{\mathrm f}*u)_t+\operatorname{reverse}(K^{\mathrm b}*\operatorname{reverse}(u))_t+Du_t$.
Each directional convolution excludes its own direct term; add $D$ only once. This proposed convention includes the current token in both filters. The pinned release constructs a different strict-future alignment for its backward kernel; do not transfer its learned backward weights without accounting for that shift.

To augment a causal checkpoint, retain its forward parameters and initialize the backward transformed readout to zero, with normally initialized backward dynamics/input. The initial function is causal and unchanged; backward-readout gradients arrive first, followed by dynamics gradients. Use fresh group state and a staged or smaller backward rate, then joint fine-tuning with a declared schedule. Compare against equal-budget causal fine-tuning and inspect both initial equality and learned future dependence. This roughly doubles core state/kernel work; it needs the full valid sequence. It is invalid for forecasting or online prediction when that future information is unavailable.

### F. Use irregular observation times

A fixed convolution assumes a fixed interval. For positive gaps $\tau_t$ relative to a reference physical gap $\tau_{\mathrm{ref}}$, a concrete extension keeps the continuous parameters and sets
$\Delta_t=\Delta\,\tau_t/\tau_{\mathrm{ref}}$ in the structured recurrent update. Recover physical $c$ once from the trained fixed-rate checkpoint and use it at every step. Recompute the scalar recurrence factors per gap. Declare an input-hold convention: in this proposal, input $u_t$ is the value assigned to the interval ending at time $t$. If only the previous observation is available during that interval, use that previous value and predict before ingesting the new observation. Do not use an unseen endpoint measurement for a pre-measurement forecast.

Reject nonpositive gaps or define a separate simultaneous-event aggregation rule. Repeated equal gaps recover the original recurrence when the ratio is one. General gaps lose the fixed-kernel convolution path. For this extension, explicitly replace $\widetilde c$ by an **independent trainable physical readout $c$** after the initial checked conversion. Retain the continuous dynamics, input vector, base interval and direct term, but reset the complete core group's optimizer moments/ages; preserve unaffected dense-layer state. The new optimization coordinates do not preserve the old training trajectory.

At each effective batch, recompute recurrence factors differentiably from the current dynamics and each observed gap, use the current trainable $c$ directly, and retain the graph through all included chunks at one parameter version. Gradients update $c$ and the other core parameters independently; no repeated finite-length readout solve is needed. Apply the shared complete optimizer-state check, then validate tentative positive intervals, recurrence factors and finite outputs on the batch before atomically committing parameters/moments. On rejection retain committed state, consume the failed attempt under the declared policy, and rebuild on the next attempt. Checkpoints identify physical-readout coordinates and store the gap/input convention; never reinterpret $c$ as $\widetilde c$ on resume. State resets, truncation and prefix replay follow the preceding recurrent-training rules.

Zero padding is not a gap. Adjust learning rate/warmup using state and gradient scales, and compare against an equal-rate model converted to the same physical-readout coordinates with the same optimizer reset. Also compare uniform resampling under the same data-information boundary and include discretization sensitivity. This extension is a proposal, not a reported S4 result or an exact continuous-time solution.

## Specific limits and candidate improvements

**Content-independent temporal interaction.** A fixed core cannot change which earlier events it retains based on the current input. [Mamba](https://arxiv.org/html/2312.00752v2), Sections 3.2–3.3, makes interval/input/readout parameters input-dependent and consequently replaces fixed convolution with a scan implementation. It establishes a relevant alternative design, not a reason to assume selective dynamics improve every modality.

A smaller implementable experiment retains S4's fixed filter but gates the input entering its state:
$g_t=2\sigma(W_gu_t+b_g)$ and
$y=\operatorname{conv}(K,g\odot u)+Du$.
Initialize $W_g=b_g=0$, so $g_t=1$ and the pretrained function is initially preserved. The gate's derivatives are generally nonzero because the existing filter is nonzero. Keep the direct term ungated, and use the same gated input in recurrent mode. Retain old state/weights, add fresh optimizer state for the gate, and begin with a modest gate-group rate while monitoring saturation and state magnitudes. Compare an identity gate, a trained gate and equal-budget old-model fine-tuning. The additional dense gate costs $O(BLH^2)$ unless made channelwise. It changes what enters memory but still cannot reset the transition based on content; it is not equivalent to a selective state-space model and is not claimed as a new invention.

**Kernel construction and numerical conditioning.** The tutorial's direct four sums cost $O(HNL_0)$ arithmetic each time parameters change. Specialized reductions can avoid materializing the full pairwise tensor but do not by themselves remove that work. The theoretical fast Cauchy algorithms require another algorithm/backend and accuracy analysis. A practical competing simplification is a diagonal model: set the low-rank factor permanently to zero, initialize stable paired diagonal dynamics, and use
$\bar a_n=(1+\Delta\lambda_n/2)/(1-\Delta\lambda_n/2)$,
$\bar b_n=\Delta b_n/(1-\Delta\lambda_n/2)$ and
$K_j=\sum_n c_n\bar b_n\bar a_n^j$.
Generate powers by recurrence from one and sum coordinates. Train physical $c$ directly, with the same losses and paired-coordinate gradients. This is a complete fresh-model construction derived from the discrete equations, not a conversion of learned S4 weights. Use the normal-part frequencies as one declared starting choice, retune interval/rate under the same budget, and compare quality, kernel cost and conditioning. The later diagonal literature motivates that comparison; its benefits are not assumed.

**Finite state and fixed discretization.** Long streams are compressed into $HN$ state values per layer; distinguishable histories can produce the same state. Stable eigenvalues prevent unlimited growth in exact arithmetic but can also damp useful history. Increasing parallel state capacity or adding a content gate offers different tradeoffs; neither guarantees recovery of discarded information. Check long-delay tasks, state norms, kernel tails and sensitivity to $N,\Delta$ before blaming optimizer failure.

**The efficient core may not dominate the system.** For one layer, direct kernel generation is $O(HNL_0)$, convolution is $O(BHL\log L)$, and dense mixing is $O(BLH^2)$. Parameters and optimizer state scale with $HN+H^2$; activations include $BHL$ per retained layer. Recomputed reduction backward saves pairwise storage but repeats arithmetic. Full training also includes projections, loss, gradient reduction, optimizer moments and the declared tentative-kernel validation. Validation incurs its own kernel construction and complete forward passes.

Structured recurrent inference uses $O(BHN+BH^2)$ arithmetic per token and $O(BHN)$ persistent state per layer; vocabulary heads can dominate. Dense recurrent mode instead incurs $O(BHN^2)$. Recovering physical readouts with dense matrix powers/solves has a separate one-time frozen-export cost of roughly $O(HN^3\log L_0)$ and $O(HN^2)$ workspace in a straightforward implementation. Recurrent training in transformed-readout coordinates repeats that work and retains or recomputes its derivative intermediates, as specified above. Training in independent physical-readout coordinates avoids repeated conversion but changes the optimization problem's parameterization. Full recurrent backpropagation can retain $O(BLHN)$ states per layer before checkpointing, in addition to feature activations. Export cost should be amortized and recorded, not hidden in a per-token claim. Padding, batch size, precision, fusion and actual memory traffic determine latency.

## Remaining gaps and sources

The supplied PDF is the primary source for Equations 1–3, Section 3, Algorithm 1, Appendices A–D and the reported comparisons. The [version record](https://arxiv.org/abs/2111.00396v3) and [historical official repository](https://github.com/state-spaces/s4/tree/1f39234851ab1a242b3bea30abe07993172ef4a9) identify the inspected revision and implementation. Code is pinned to commit **1f39234851ab1a242b3bea30abe07993172ef4a9**, dated 4 August 2022, rather than today's defaults.

Consequential code locators are [the core implementation](https://github.com/state-spaces/s4/blob/1f39234851ab1a242b3bea30abe07993172ef4a9/src/models/s4/s4.py), especially the initialization, four-sum forward, readout setup and recurrent modes; [HiPPO matrices](https://github.com/state-spaces/s4/blob/1f39234851ab1a242b3bea30abe07993172ef4a9/src/models/hippo/hippo.py); and the [updated Path-X configuration](https://github.com/state-spaces/s4/blob/1f39234851ab1a242b3bea30abe07993172ef4a9/configs/experiment/lra/s4-lra-pathx.yaml). File fingerprints and precise inspection bounds are in the supporting record.

The old Path-X configuration and paper Table 11 differ in plateau patience; the updated configuration is a separate recipe. The full inherited configuration tree was not resolved here, so the visible YAML is not presented as a complete runnable benchmark specification. The paper's image-generation multiscale backbone additionally needs its exact causal pooling/upsampling alignment to reproduce the reported model; the tutorial instead gives a complete plain causal sequence model. The exact adaptive language-head implementation and preprocessing/splits of every forecasting dataset are also outside the reconstructed core. These are historical-reproduction boundaries, not reasons to withhold implementation of the central method.

The code inspection is static. Some fallback paths, optional gates and state helpers have different contracts from the main convolution path. In particular, half-spectrum storage requires an explicitly symmetric reduction; the inspected naive fallback does not visibly expand the conjugate pairs. The tutorial therefore defines full-pair sums rather than endorsing that fallback. Optional wrapper gates/bottlenecks are not automatically reproduced by the pinned step routine. No backend, numerical tolerance, full model, benchmark score or adaptation benefit was executed or validated here.

## Review status

Document acceptance does not establish implementation success or measured model benefit.
