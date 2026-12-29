# Tensor Programs VI — how to scale residual branches and their updates with depth

Greg Yang, Dingli Yu, Chen Zhu and Soufiane Hayou, International Conference on Learning Representations, 2024. [Published paper](https://proceedings.iclr.cc/paper_files/paper/2024/file/f2ce452a4a7352feb7a9fb885267ff24-Paper-Conference.pdf)

## Conclusion and scope

Adding a residual block adds another random contribution at initialization and another learned contribution after every update. The first contributions can cancel across blocks. The learned contributions can align. To keep both visible as the number of blocks $L$ grows, the paper scales each one-layer residual branch by $L^{-1/2}$ and its **effective parameter update** by $L^{-1/2}$ on top of the width scaling. The hidden raw gradient already contains the forward multiplier. Plain stochastic gradient descent (SGD) therefore keeps its hidden learning rate constant in depth. Adam approximately removes the gradient's scale, so its hidden learning rate needs the explicit inverse-square-root factor. The paper calls the resulting single-layer construction **Depth-$\mu$P**, the depth extension of the maximal update parametrization.

In the paper's family of centered, biasless, independently initialized one-layer residual branches, this choice preserves finite signals and order-one feature updates while maximizing the difference between nearby layers. An entire network can still learn when the interactions between weights *within* each multi-layer branch become approximately linear. That distinction explains why the simple architecture offers a much clearer depth-transfer result than the transformer. The reported CIFAR-10 evidence concerns training loss. The large-width and large-depth analysis takes those limits successively at a fixed training horizon. [§§3–6 and Appendices K–L](https://openreview.net/pdf/a2d69b77708b87f741baac0303581cfb7924d0b7.pdf)

## Method coverage

| Decision | What determines it |
|---|---|
| Initialize the three matrix types and scale the residual | The width convention fixes their different variances. Depth changes the residual multiplier while each preactivation continues receiving an order-one signal. |
| Train the hidden matrices | The pair of depth exponents specifies the branch scale and the scale *after* gradient processing. Raw SGD and Adam rates differ. The CIFAR experiments fix both boundary matrices. |
| Calculate a limit for a deep linear model | Track coefficients of Gaussian variables and their covariance, including correlations from reusing weights in forward and backward propagation. Increase numerical depth after taking width to infinity. |
| Discriminate candidate scalings | Measure changes across nearby fractional layer positions and compare the locations of loss minima at shallow and deep settings. Time in training and the number of matrices inside each residual update matter. |

## Construction and development

A skip connection carries the previous state forward exactly. The additional branch still changes its variance. Stable ResNet studied depth scalings that control signal and gradient propagation at initialization. Widthwise $\mu$P subsequently provided rules for initializing and updating different parameter shapes, so settings tuned on a narrow network could transfer to a wider one. Increasing depth introduces *independent matrices on successive residual paths*. Scaling a matrix for greater fan-in leaves this additional accumulation untouched. Rescaling the forward paths alone also leaves open how their contributions combine after training. [Stable ResNet](https://proceedings.mlr.press/v130/hayou21a.html) · [Width-transfer predecessor](https://proceedings.neurips.cc/paper/2021/hash/8df7c2e3c3c3be098ef7b382bd2c37ba-Abstract.html)

Take width $n$, fixed input and output dimensions $d,e$, and a sample $\xi$. The construction in §§4–6 is

$$
x^0=U\xi,\qquad h^\ell=W_\ell x^{\ell-1},\qquad
x^\ell=x^{\ell-1}+aL^{-\alpha}\left(\phi(h^\ell)-\mathbf1\,\frac{\mathbf1^\top\phi(h^\ell)}{n}\right),\qquad f=V^\top x^L .
$$

Subtracting the mean **after** the nonlinearity removes a component in the same all-ones direction in every block. An uncentered rectifier can accumulate just such a drift at initialization. Each sample uses its own feature mean. Section 4.2 uses no normalized variance, learned affine transformation, or cross-sample state. The scalar $a$ and base learning rate $\eta$ determine constants that powers of width and depth leave unspecified.

In §4.1 a coordinate gradient $g_t$ goes through an entrywise function $Q_t$ of its history. Write $s=n^dL^\delta$ for the multiplier that gives the input to $Q_t$ its natural order-one scale, using $d$ here as a width exponent. Write $k=\eta n^{-c}L^{-\gamma}$ for the effective rate. The update is $-kQ_t(sg_0,\dots,sg_t)$. For the direct matrix coordinates in the displayed network, the orders are as follows. The hidden row uses $\delta=\alpha$. The boundary gradient orders follow by differentiating $V^\top x^L$ through a fixed-dimensional loss. The rates for trainable boundary matrices extend the finite implementation beyond the paper's fixed-boundary comparison.

| Tensor | Shape | Initial entry standard deviation | $s$ | $k$ | Native SGD rate $ks$ |
|---|---|---:|---:|---:|---:|
| Input $U$ | $n\times d_{\rm in}$ | $1$ | $n$ | $\eta$ | $\eta n$ |
| Hidden $W_\ell$ | $n\times n$ | $1/\sqrt n$ | $nL^\alpha$ | $\eta/(nL^\gamma)$ | $\eta L^{\alpha-\gamma}$ |
| Readout $V$ | $n\times e$ | $1/n$ | $1$ | $\eta/n$ | $\eta/n$ |

The original §4.1 definition of Adam has bias correction and $\sqrt{\widehat v+\varepsilon}$, where $\widehat v$ estimates the mean square of *normalized* gradients. With $s>0$ constant throughout a run, an otherwise identical raw-gradient implementation uses $\varepsilon_{\rm raw}=\varepsilon/s^2$ **under** the root and rate $k$. If using $\sqrt{\widehat v}+\varepsilon_{\rm out}$ instead, keep that different convention fixed and use $\varepsilon_{{\rm out,raw}}=\varepsilon_{\rm out}/s$. A single substitution of a constant cannot make the two denominator functions identical for all gradients. Base-width libraries may put reciprocal width in the readout forward pass and expose rates relative to a base width. Inspect actual tensors and forward multipliers before combining rate tables. Microsoft's predecessor optimizer already divides Adam's matrix-group rate by its width multiplier. [Definition 4.1 and §4.2](https://openreview.net/pdf/a2d69b77708b87f741baac0303581cfb7924d0b7.pdf) · [Pinned width optimizer](https://github.com/microsoft/mup/blob/19814971934ef91dd546f88e913fc963e096d11c/mup/optim.py#L38)

**Why the two halves appear.** At initialization, $L$ centered contributions of scale $L^{-\alpha}$ have root-sum-square order $L^{1/2-\alpha}$. At a training step, correlated changes of scale $L^{-\alpha-\gamma}$ can add to order $L^{1-\alpha-\gamma}$. In the paper's one-layer setting, stability at initialization requires $\alpha\geq1/2$. Given this condition, stability of one-step changes requires $\alpha+\gamma\geq1$, while a potentially nonconstant limiting function driven by the hidden stack (hold $U,V$ fixed to isolate it) requires $\alpha+\gamma\leq1$. Keeping preactivations of order one throughout training further constrains $\alpha\leq1$ on the line $\alpha+\gamma=1$. A stable function can therefore learn even for $\alpha=1,\gamma=0$. When $\alpha>1/2$, hidden-layer initialization noise disappears from the limiting residual stream and its path smooths. At $\alpha=1/2$ it survives alongside learned drift.

**What uniqueness measures.** The feature diversity exponent $\kappa$ is the largest exponent for which nearby residual-stream features differ by at least order $\epsilon^{1-\kappa}$ in Euclidean norm divided by $\sqrt n$, at positions $\lfloor\lambda L\rfloor$ and $\lfloor(\lambda+\epsilon)L\rfloor$ within the network. Width tends to infinity first, depth second and $\epsilon$ finally tends to zero. On the admissible line the paper assigns $\kappa=1/2$ to $\alpha=1/2$ and $\kappa=0$ to $1/2<\alpha\leq1$. The second case can move an order-one distance over an entire network while showing only order-$\epsilon$ movement over a short interval. This is a statement about local variation across depth, distinct from between-sample diversity and finite validation accuracy. Section 5 labels the general nonlinear classification as claims with heuristic proofs in Appendix G. Appendix H supplies the linear case. The argument assumes ordinary width scaling, independent initial weights, nondegenerate dynamics, and an entrywise update with suitably normalized gradients. Correlated or tied residual weights change the accumulation calculation. [Definitions 5.1–5.6 and Claims 5.1–5.5](https://openreview.net/pdf/a2d69b77708b87f741baac0303581cfb7924d0b7.pdf)

## What the diagrams establish

- Figure 1 plots $\alpha+\gamma$ vertically. The viable horizontal segment spans $\alpha=1/2$ through $1$, with the roughest feature path at its left endpoint. Reading the ordinate as $\gamma$ would produce the wrong optimizer powers.
- In Figure 2 the darker curves for deeper one-layer models have nearby minima with Depth-$\mu$P. Both standard rows show greater horizontal movement. Figure 11 adds a more direct control that keeps the forward multiplier the same and omits depth scaling in the Adam rate. Its minima also drift. Figures 21–24 display further time slices.
- Figures 5–8 locate a different failure. At equal total layer count, two-layer ReLU branches catch up with longer training in one comparison, while two-layer absolute-value branches with layer normalization retain a gap. The low-loss region in the two-coordinate $(\eta,a)$ heatmaps rotates as the network deepens. A shift of either log-coordinate alone cannot undo a rotation.
- Figure 18 sets the distance at $\epsilon=1/256$ to one for each curve. As $L$ increases from $2^8$ to $2^{13}$, the $\alpha=1$ curves approach the linear reference, while $\alpha=1/2$ stays nearer the square-root curve. Absolute raw scale is lost at that normalization. Figures 19–20 reveal residual slope and training-time effects, even for $\alpha=1/2$. Figures 15–17 change dataset, architecture, and horizontal coordinate to examine a different question about late versus mid-training transfer. [Figures and appendices](https://openreview.net/pdf/a2d69b77708b87f741baac0303581cfb7924d0b7.pdf)

## Evidence and possible causes

**Single-layer residual networks.** The main CIFAR-10 sweep uses width 256, $L=8,16,\ldots,1024$, one rectified linear layer per branch, frozen random $U,V$, Adam with batches of 64 for 50 epochs, and confidence intervals across five seeds. Appendix L.2 replaces every $L$ in the parametrization by $r=L/8$. In Figure 11 the base-depth tune gives $a=2,\eta=10^{-3}$ in the authors' convention. The training-loss optimum settles around $10^{-3}$ for depths from 64. Earliest and latest panels average steps 0–999 and 37,000–37,999. Figure 2 uses small branch constants $2^{-3}$ and $2^{-4}$ for the two standard baselines. Figure 11 holds the base settings across its three arms, including the $\alpha=1/2,\gamma=0$ arm. Figure 12 exhibits movement of the optimum for $\alpha=1,\gamma=0$ despite its feature-learning limit. Pre-layer normalization and an absolute-value activation provide additional tested variants in Figure 13. Width, activation, budget and frozen boundaries condition all these observations. The sweep compares more work as depth rises at fixed steps. [§6, Figures 2 and 11–14](https://openreview.net/pdf/a2d69b77708b87f741baac0303581cfb7924d0b7.pdf)

**Why ordering matters.** With $\phi(W_\ell x)$, hidden gradients include $\phi'(W_\ell x)$, bringing a new per-block gate. ReLU uses a zero-or-one gate. Absolute value uses a sign, centered under a symmetric zero-mean input. The authors argue this decorrelates gradients particularly well among positively homogeneous activations. Moving the nonlinearity before the matrix yields $W_\ell\phi(x)$ and removes that fresh gate on the output side of the matrix gradient. In Figure 3 tuning still transfers for preactivation but additional depth above eight adds little training benefit. Figure 4 finds lower optimized training loss for post-matrix absolute value than for ReLU at large depths. Reversing placement and changing activation alter the model as well as gradient correlations. Figure 20 supports the predicted directional change in a measured feature statistic, while the causal share of the final loss difference remains unmeasured. [Appendix J and Figure 20](https://openreview.net/pdf/a2d69b77708b87f741baac0303581cfb7924d0b7.pdf)

**Multiple matrices inside a branch.** Even a linear two-matrix branch $W_2W_1x$ is nonlinear jointly in its parameters. Updating both matrices adds first-order terms and the mixed term $\Delta W_2\Delta W_1x$. In Appendix K's fixed-step width limit, each weight update acting on a feature has depth order $L^{-1/2}$ under the square-root rule. The mixed term gets one additional factor $L^{-1/2}$ relative to the linear response. The sum across branches can retain first-order learning but lose the within-branch interaction. At $\alpha=1,\gamma=0$ the interaction can survive while the residual stream becomes smoother. This tradeoff is why the authors reserve the name Depth-$\mu$P for the block-depth-one optimum. In the Common Crawl Megatron experiment, each transformer layer contains an attention branch and a multilayer perceptron branch. The runs used sequence length 4,096, batch 256, 3,900 updates and 500 warmup steps under cosine decay, about four billion tokens each. The preferred native rate appeared roughly constant across depths midway and closer to $L^{-1/2}$ at the end. A range of viable rates and the loss-minimizing rate are different measurements. [Appendices K and L.3](https://openreview.net/pdf/a2d69b77708b87f741baac0303581cfb7924d0b7.pdf)

**A later comparison changes the design criterion.** Dey et al. seek *complete feature learning*, requiring layer representations to retain nonlinear dependence on relevant parameter subsets as width and depth grow. Their pre-layer-normalized transformer uses $m_L=L/L_{\rm base}$ and $m_n=n/n_{\rm base}$. Table 1 scales both residual outputs by $m_L^{-\alpha}$, hidden AdamW rates by $m_n^{-1}m_L^{\alpha-1}$, and residual layer-normalization and hidden-bias rates by $m_L^{\alpha-1}$. The hidden weight-decay coefficient scales by $m_n$ and residual-block AdamW epsilon by $m_n^{-1}m_L^{-\alpha}$. Their $\alpha=1$ choice, CompleteP, performed better in their compute-efficiency comparisons. Their base model uses $n=256,L=2$ and their comparisons include validation loss versus learning rate, model shape and training budget. Their Figure 7 demonstrates the effect of correcting bias and normalization rates. In the pinned code, the training scheduler reapplies each group's rate multiplier on every step. The earlier maximization of between-block diversity and this later demand for nonlinear learning *inside* every block favor different endpoints in the same range of exponents. Dey et al.'s results support testing their complete recipe on a transformer. Applying only its forward exponent to the original CIFAR-10 classifier gives a different experiment. [Dey et al., Table 1 and §§4–6](https://pehlevan.seas.harvard.edu/sites/g/files/omnuum6471/files/2025-11/Dey_etal_NeurIPS_2025.pdf) · [Pinned model](https://github.com/EleutherAI/nanoGPT-mup/blob/88458c3f063b5c3c573f87435dc91f680174f0da/model.py#L305) · [Training caller](https://github.com/EleutherAI/nanoGPT-mup/blob/88458c3f063b5c3c573f87435dc91f680174f0da/train.py#L297)

## Implement the method

### 1. Build the finite model and apply one consistent update

Inputs are positive integers $L,L_0,n,d_{\rm in},e$, signed finite exponents $\alpha,\gamma$, positive finite $a,\eta$, an initialization seed, an ordered stream of nonempty labeled batches (an empty stream requests initialization only) and a differentiable scalar loss averaged over examples. Use $n\geq2$ in centered models. Set $L_0=1$ for bare powers and $L_0=8$ for the CIFAR convention. The default here is the published one-layer post-matrix rectifier with both boundary matrices frozen. Each call below owns an independent model and optimizer. A checkpoint includes initialization settings and all current matrices. A resumable checkpoint also includes moments, step count, data position and random state. All sums and norms use sufficient precision. If any required loss, intermediate, gradient, moment or proposed parameter is nonfinite, return a failed run and its last fully committed state. Such a run cannot supply a completed score.

~~~text
BUILD(config, seed):
    draw independent standard normal arrays with a seeded generator
    U = normal(n, input_dim)
    V = normal(n, output_dim) / n
    W[1..L] = independent normal(n,n) / sqrt(n) for each block
    r = L / L0
    train = all W, plus U or V only when explicitly enabled
    set step to zero and Adam moments to zero for each trainable array
    return model, train, optimizer state

FORWARD(model, input_rows):
    X[0] = input_rows @ U.T
    for j in 1..L:
        H = X[j-1] @ W[j].T
        Z = activation(H)
        Z = Z - mean(Z, axis=features, keep_dimension=true)
        X[j] = X[j-1] + a * r^(-alpha) * Z
    return X[L] @ V, X[0..L]

TRAIN(config, seed, batches, requested_step_numbers):
    model, train, state = BUILD(config, seed)
    retain a copy at step 0 if requested
    on a failed operation return failed(last committed model, optimizer state, retained copies)
    for each nonempty labeled batch in order:
        logits, cached_features = FORWARD(model, inputs)
        if any forward intermediate or logit is nonfinite: return failed as above
        loss = mean_example_loss(logits, labels)
        if loss is nonfinite: return failed as above
        gradients = differentiate loss with respect to train on this forward pass
        if any trainable gradient is absent, wrong-shaped or nonfinite: return failed as above
        for each trainable tensor P and its gradient g:
            if P is hidden: s = n*r^alpha; k = eta/(n*r^gamma)
            if P is input:  s = n;         k = eta
            if P is output: s = 1;         k = eta/n
            z = s*g
            if optimizer is plain SGD:
                direction = z
            if optimizer is Adam (0 <= beta1,beta2 < 1, epsilon > 0):
                next_m = beta1*m[P] + (1-beta1)*z
                next_v = beta2*v[P] + (1-beta2)*z*z
                t = state.step + 1
                direction = (next_m/(1-beta1^t)) / sqrt(next_v/(1-beta2^t) + epsilon)
            stage P - k*direction and, for Adam, next_m and next_v
        if any scale, normalized gradient, direction, moment or proposal is nonfinite:
            discard the entire stage and return failed as above
        commit all staged tensors and state together; increase step by one
        retain a copy at this step if requested
    if a requested step was never reached: return incomplete
    return success(model, retained copies, per-batch losses)
~~~

With $L=32,L_0=8,\alpha=\gamma=1/2$, both the branch and the hidden Adam rate shrink by a factor of two from the base-depth values. The raw hidden-gradient normalizer doubles. For plain SGD, $ks=\eta$ at both depths. An activation row $(0,2)$ gives a centered residual $(-1,1)$ before multiplying by $a/2$. Its row mean is conserved through this addition. At width one centering would delete every branch; the uncentered scalar linear example in §3 is a separate construction. A frozen *zero* readout would send zero gradient into every hidden matrix. The Gaussian draw in BUILD avoids this failure almost surely. If the second batch has no gradient for one trainable matrix, the failure record contains the preceding step and every moment from that step. A real zero gradient still goes through the optimizer. Normalization by an adaptive optimizer with a nonzero moment can still move a coordinate after its current gradient is zero. [§§3–4 and Appendix L.2](https://openreview.net/pdf/a2d69b77708b87f741baac0303581cfb7924d0b7.pdf)

### 2. Reconstruct the linear infinite-width calculation

The linear benchmark in §3 and Appendix C omits activation and mean subtraction, freezes $U,V$, uses scalar inputs/outputs, sets native SGD rate and $a$ to one, and sets $L_0=1$. It permits a deterministic finite-depth solver for the width limit. Each hidden feature or normalized adjoint is represented by a vector of coefficients of zero-mean Gaussian base symbols. For two coefficient vectors, $I(y,z)=y^\top C z$ is the limiting normalized inner product. A new multiplication by an initialization matrix gets a symbol for the Gaussian part and a linear correction for weight reuse. Replacing every multiplication by independent noise would already lose the covariance between two passes using the same matrix.

Inputs are an integer $L\geq1$ and a finite nonempty ordered sequence of scalar inputs $\xi_t$ and differentiable losses $\ell_t$. Use exact real arithmetic as a reference or sufficient precision with explicit failure for nonfinite outcomes. Allocate $2+2LT$ formal coordinate slots in advance for $T$ steps. The first two unit vectors $u,v$ represent $U,nV$. Their covariance block is the identity; all as-yet unused entries of $C$ are zero. Every evaluation of $I(y,z)$ in this block means the scalar $y^\top C z$ using the current symmetric covariance matrix. A key $q=(j,+)$ represents the original $W_j$ and $(j,-)$ its transpose. Opposite keys share a matrix, while their Gaussian base symbols have zero cross-covariance. Each key has an initially empty ordered log of pairs (symbol index, input coefficient vector). Coefficient vectors in the log are immutable. Access $y[i]$ means the coefficient of formal base symbol $i$, including when two symbols are perfectly correlated.

~~~text
APPLY_INITIAL(q, y, C, logs):
    i = next unused symbol index; e_i = unit coefficient vector at i
    for each (k, z) already in logs[q]:
        C[i,k] = C[k,i] = I(y,z)
    C[i,i] = I(y,y)                  # y uses only earlier slots
    if any new value is nonfinite or the extended same-key covariance block
       is not positive semidefinite: return failed
    correction = zero coefficient vector
    for each (k, z) in logs[opposite(q)]:
        correction += y[k] * z
    append (i, copy(y)) to logs[q]
    if correction has any nonfinite coefficient: return failed
    return e_i + correction

LINEAR_WIDTH_LIMIT(L, samples):
    initialize fresh symbols, C and logs as above; b = 1/sqrt(L)
    on any failed APPLY_INITIAL, nonfinite coefficient, pairing, predictor, loss
       derivative or result, or negative squared norm: abort this depth, return failed
    for t from 0 to T-1:
        X[t,0] = samples[t].input * u
        for j from 1 to L:
            x = X[t,j-1]
            w = APPLY_INITIAL((j,+), x, C, logs)
            for each earlier step h < t:
                w -= b * D[h,j] * I(X[h,j-1], x)
            X[t,j] = x + b*w
        f[t] = I(X[t,L], v)
        D[t,L] = derivative_of_loss_t_at(f[t]) * v
        for j from L down to 1:
            d = D[t,j]
            w = APPLY_INITIAL((j,-), d, C, logs)
            for each earlier step h < t:
                w -= b * X[h,j-1] * I(D[h,j], d)
            D[t,j-1] = d + b*w
        rms[t,j] = sqrt(I(X[t,j], X[t,j])) for every j in 0..L
    return success(f, rms)

DEPTH_SEQUENCE(depth_list, samples, requested_fractions):
    for each positive L in the given increasing list:
        run = LINEAR_WIDTH_LIMIT(L, samples)
        if run failed: record failure at L and continue without plotting it
        record run.f and run.rms[:,floor(fraction*L)] at the requested fractions in [0,1]
    return depth-indexed records on the same fractions and sample sequence
~~~

For $L=1$, two inputs equal to one and $\ell(f)=(f-1)^2/2$, the first state is $u+A$ with $A$ independent of $u,v$ and variance one. Thus $f_0=0$, hidden root-mean-square is $\sqrt2$, and $D_{0,1}=-v$. On the next forward pass the input is again $u$, so the second positive-orientation symbol has covariance one with $A$. The SGD history term adds $v$. The caller records $f_1=1$ even with the boundary matrices frozen. A singular covariance block from using the same input twice is valid. A negative squared norm, an indefinite covariance block, or a nonfinite loss derivative invalidates the computed depth and excludes all its partial statistics. A higher-precision rerun can diagnose roundoff. The time history and the transpose correction enter for distinct reasons. For example, if an input has coefficient $c$ on a previous opposite-orientation symbol formed from $z$, APPLY_INITIAL contributes $cz$ in addition to its fresh formal Gaussian symbol.

The coefficient arrays implement the finite-depth counterpart of the paper's $\Gamma$ and within-orientation covariances $C$. Scaling the interior coefficients by $\sqrt L$ and interpolating at fractional layer indices lets their sums converge to the coupled integrals in Proposition C.4. Appendix D gives the convergence argument for dyadic depths and Appendix C states the sufficient-regularity assumption for the functional solution. DEPTH_SEQUENCE can approximate the trend with dyadic $L$. It does not evaluate a continuum solution exactly. A dense implementation allocates order $(LT)^2$ scalar storage, making this primarily a short-horizon check. Figures 9–10 compare layer root-mean-square values after 1, 5 and 10 steps, first across widths $2^7$ to $2^{13}$ at $L=64$ on MNIST and then across width-limit models of depths $2^4$ to $2^9$. [Program 1, Definition C.1, Lemma C.3, Proposition C.4, and Appendix L.1](https://openreview.net/pdf/a2d69b77708b87f741baac0303581cfb7924d0b7.pdf)

### 3. Measure how features vary across depth

Inputs are a successful finite-model checkpoint, a fixed nonempty probe set, a starting fraction $0\leq\lambda<1$, and a strictly increasing list of positive fractions $\epsilon\leq1-\lambda$ that includes the normalization reference $\epsilon_0$. Use the same probe examples and positions for every depth. The paper measures a hidden-vector distance and rescales the curves. The root-mean-square across samples and features below is an explicit engineering aggregation. With one sample it differs from the unnormalized Euclidean distance only by a constant at fixed width. Specify all fractions exactly when converting to integer layers.

~~~text
LAYER_DISTANCE(model, probe, lambda, offsets, reference):
    _, X = FORWARD(model, probe)
    j = floor(lambda*L)
    for e in offsets:
        k = floor((lambda+e)*L)
        raw[e] = sqrt(mean over all samples and features of (X[k]-X[j])^2)
        record (j,k,(k-j)/L,raw[e])
    if any raw value is nonfinite: return failed
    if raw[reference] == 0: return raw records, normalized curve unavailable
    for e in offsets:
        scaled[e] = raw[e]/raw[reference]
        corrected[e] = scaled[e]/sqrt(e/reference)
    if any scaled or corrected value is nonfinite:
        return raw records, normalized curves unavailable
    return raw records, scaled, corrected
~~~

For $L=256,\lambda=1/4,\epsilon_0=1/256$, the reference compares layers 64 and 65. If the distance at offset $4/256$ is twice the reference, its normalized value is two and its square-root-corrected value is one. A fourfold increase would instead give corrected value two. For $L=8$ at the same start and reference fraction, both floor indices are two. The procedure preserves the observable zero and declines to normalize by it. Even with finite raw distances, a binary64 reference of $10^{-160}$ and another distance of $10^{150}$ imply a ratio of $10^{310}$, beyond the format. Keep both raw values and mark the normalized curves unavailable. Plot the realized separation when fitting finite-grid slopes and exclude duplicate or zero separations; choose aligned grids when comparing across depths. Measuring the same saved checkpoint on the same probe prevents training-time or input changes from masquerading as depth variation. [Definition 5.6 and Appendix L.4](https://openreview.net/pdf/a2d69b77708b87f741baac0303581cfb7924d0b7.pdf)

## Use and adapt the method

For a fixed-width family of one-layer residual classifiers, start by matching the original matrix convention, output centering, frozen boundary choice and base depth. Tune the pair $(a,\eta)$ on a shallow member, then evaluate the same constants at an intermediate depth and the intended depth, including the intended training horizon. A learning-rate schedule can scale the base $\eta_t$ once before applying the role-specific factors at each step. A scheduler that overwrites all native group rates erases the rule. Increasing $L$ with constant $n$ increases both memory and computation. A dense hidden stack has $Ln^2$ weights and order $BLn^2$ multiply-adds for a batch of $B$ examples. Adam keeps two additional arrays per trainable tensor. Storing all layer activations for backpropagation costs order $BLn$, apart from implementation temporaries. Inference runs the same forward branches, mean subtraction, $a$ and $r^{-\alpha}$ with the fitted tensors; it needs no optimizer state. Resuming training at a different $L$ requires a new architecture and an explicit weight-transfer rule. The paper transfers **settings** between independently trained models.

### 4. Test a shallow setting on a deeper model

Inputs are the specified one-layer model family, distinct base/target depths, a fixed ordered nonempty grid of $(a,\eta)$ and a nonempty list of paired seeds. The common requested horizon $T$ is a nonnegative integer (zero denotes initialization). Compare arms $(1/2,1/2),(1/2,0),(1,0)$, with $(0,0)$ optional. Each arm uses the same base depth $L_0$, width, initialization streams for shared shapes, example stream per seed, optimizer, stopping time, checkpoint step $T$, independent, nonempty validation and evaluation sets, and exact scoring rule (mean example loss, lower is better). The target-depth oracle below uses validation only. A candidate is valid at a depth only if every scheduled seed completes with finite validation loss. Break ties by grid order. Loss and distance measurements run in deterministic evaluation mode with the same preprocessing. No selection uses the evaluation set. This is a proposed trial inspired by the published training-loss sweeps.

~~~text
CHECK_TRANSFER(arms, grid, seeds, base, target, validation, evaluation, probe):
    if validation, evaluation, or probe is empty: return invalid input before training
    for arm in arms:
        for L in [base,target], for pair in grid, for seed in seeds:
            run = TRAIN(config(arm,L,pair), seed, first T common_batches(seed), [T])
            if run succeeded:
                M = immutable checkpoint run.retained[T]
                store M and its mean loss on validation, or mark invalid if nonfinite
            else: mark run invalid
        for L in [base,target]:
            compute each pair’s mean validation loss across the complete seed set
                in sufficient precision; missing, failed, or nonfinite results are ineligible
            eligible[L] = pairs with valid records for every seed and a finite mean
            best[L] = first argmin of those means, or unavailable if eligible[L] is empty
        transferred = best[base]; retuned = best[target]
        if either is unavailable or transferred is outside eligible[target]:
            record failed transfer and all validation scores/statuses; continue to next arm
        for seed in seeds:
            A = saved target model for transferred and seed
            B = saved target model for retuned and seed
            read held-out mean losses for A and B on identical evaluation examples
            store both losses and their difference (A minus B)
            store LAYER_DISTANCE(A, probe, lambda, offsets, reference)
        if any held-out loss or difference is nonfinite: mark paired result unavailable
        record both chosen pairs, seed scores, paired differences, distance statuses and curves
    return records for all arms, including failures
~~~

If the shallow model selects $a=2,\eta=0.001$ and the deep validation sweep selects the same pair, both references for a given seed point to the same checkpoint and the held-out difference is exactly zero. If a run with the transferred pair diverges at the target, preserve that failure, even if the target validation sweep finds a usable alternative. If step one is requested from a longer data source, the caller consumes exactly its first batch and scores the retained step-one copy. With $T=0$ it scores the initialization copy. The evaluation difference can be negative because validation selected the comparator and the evaluation examples are disjoint. Inspect absolute target loss as well as transfer loss. An arm can transfer accurately while all its solutions underperform. Report both equal-token/step and equal-compute comparisons where the investment decision depends on cost. Keep their separate training budgets visible.

## Specific limits and candidate improvements

For a transformer, count the residual additions and declare what $L$ means before constructing the depth ratio. Two additions per transformer layer cancel in the ratio only when the base and target count the same way. Changing branch depth changes the architecture, potentially its feature-learning regime, and the available tuning budget. A useful next experiment compares the two complete transformer recipes at equal base width, base depth, schedule, tokens and seed streams. Then change only the exponent with all *dependent* group rates and epsilon conventions updated, and ablate normalization/bias group corrections separately. Compare validation loss at the intended horizon and the compute needed to reach a common loss. Early training speed alone favored shallower models in the original transformer results.

An inexpensive diagnostic can show where a two-matrix branch uses a joint update. For a fixed input and two saved sets of weights, evaluate the four corners of the old/new weight choices. The mixed finite difference is zero for an additive dependence on the two updates. This diagnostic is an adaptation of Appendix K's expansion. It records one specific interaction and cannot certify Dey et al.'s stronger criterion for every parameter subset.

Inputs are a deterministic, pure two-weight branch function $G(x;A,B)$, a fixed nonempty batch of branch-input features, and two compatible finite checkpoints $(A_0,B_0),(A_1,B_1)$ from the same branch. Branch-input features and all other weights, normalization statistics and randomness are held fixed for all four evaluations. Use unscaled branch outputs, or fix the identical external residual multiplier in all four calls and record it. Let RMS denote the root-mean-square over the same entries in every tensor.

~~~text
MIXED_RESPONSE(G, x, old, new):
    y00 = G(x, old.A, old.B); y10 = G(x, new.A, old.B)
    y01 = G(x, old.A, new.B); y11 = G(x, new.A, new.B)
    mixed = RMS(y11-y10-y01+y00)
    singles = RMS(y10-y00) + RMS(y01-y00)
    if any evaluation or magnitude is nonfinite: return failed
    if singles == 0: return mixed, singles, ratio unavailable
    ratio = mixed/singles
    return mixed, singles, ratio if finite else ratio unavailable

COMPARE_BRANCHES(paired successful two-weight-model checkpoints, probe inputs, positions):
    for each run and requested block:
        use its initialization model on the same probe inputs to get this block's input x
        compare this block at initialization and the selected training step with MIXED_RESPONSE
        retain run ID, depth, position, seed, magnitudes and ratio/status
    return all per-block and per-run results alongside independently measured task losses
~~~

For scalar $G(x;A,B)=BAx$, $x=1$, old weights $(1,1)$ and new weights $(1+u,1+v)$, the four outputs give mixed magnitude $|uv|$ and individual-change sum $|u|+|v|$. With $u=v=L^{-1/2}$, the ratio is $1/(2\sqrt L)$. Starting from two zero weights can give nonzero mixed response and zero individual responses, so retaining the numerator matters. Four branch evaluations cost four forward calls on the fixed probe without extra training. Use the measurement to distinguish a disappearing interaction from an architecture that simply receives tiny updates, and interpret both against absolute validation performance. The experiment remains unrun.

## Remaining gaps and sources

The original CIFAR-10 sweep code and numerical limit solver were not identified in the conference materials or authors' linked resources. Exact augmentation, Adam constants, seed identities and details of the plotting pipeline are consequently unspecified here. The finite routines reconstruct the mathematical parameter coordinates and label their additional implementation choices. I inspected the published figures, the earlier width optimizer and the later transformer implementation. No training run, numerical reproduction of the curves, or new improvement in validation performance is claimed. Source and figure record

## Review status

Independent final review and manuscript fingerprint
