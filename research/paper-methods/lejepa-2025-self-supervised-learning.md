# LeJEPA and sliced Gaussian regularization for self-supervised learning

Randall Balestriero and Yann LeCun, *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics*, arXiv v3, 14 November 2025. [Paper](https://arxiv.org/pdf/2511.08544v3)

## Conclusion and scope

LeJEPA learns from two kinds of variation. Crops of one image should give similar vectors. Different images, observed through the same crop policy, should collectively populate the embedding space. The first requirement tells the model what to retain across views. The second gives it a reason to distinguish images even when a constant output would make every pair agree. The authors call the distributional penalty Sketched Isotropic Gaussian Regularization (SIGReg). It tests the distribution of raw feature projections along fresh random directions, using a known standard-normal characteristic function as a reference. Training uses a shared encoder and a projector. A downstream user can discard the projector and run the backbone on one image.

This is a candidate for unlabeled, in-domain pretraining when the proposed views preserve the information a later task needs. The Gaussian target is justified under specific probe, geometry and scale assumptions. Its fit alone cannot choose between a useful object identity, a persistent watermark or another stable nuisance. The paper reports image classification, transfer and qualitative spatial findings. It does not establish that every downstream task prefers this distribution. [Paper §§3–6 and Appendices A–B](https://arxiv.org/pdf/2511.08544v3)

## How the method was constructed

Joint-Embedding Predictive Architectures (JEPAs) learn targets in feature space. I-JEPA builds a predictor to infer the representations of masked spatial regions from visible context. One could instead match two augmented images, but a shared constant output minimizes that objective. Variance-Invariance-Covariance Regularization (VICReg) already used an explicit per-coordinate variance floor and a covariance penalty to address collapse. Its second-order constraints leave many joint distributions possible. For example, let $U$ be standard normal and $S$ an independent fair sign. The pair $(U,SU)$ has standard-normal marginals and identity covariance, yet lies on two crossing lines. On the diagonal direction its projection is exactly zero half the time. This example identifies a reason to examine oblique directions and moments beyond covariance. The authors relate a sliced mean-and-variance penalty to VICReg-like constraints in §5.2 and Appendix B.14. The finite losses and weights of the two methods differ. [VICReg](https://arxiv.org/abs/2105.04906) · [I-JEPA](https://arxiv.org/abs/2301.08243) · [LeJEPA §§4–5](https://arxiv.org/pdf/2511.08544v3)

**What the theory buys.** With equal column spans and a fixed total feature energy, anisotropy creates a weak direction. For positive ridge regularization there exists a target aligned with that direction for which the coefficient estimate has greater bias. With full column rank, unregularized least squares and isotropic observation noise, $\sigma^2\operatorname{tr}[(X^\top X)^{-1}]$ is minimized at equal eigenvalues for fixed trace. This comparison constrains the covariance spectrum. It cannot distinguish the crossing-lines example from a Gaussian on second moments. For radial-neighborhood regression, the paper assumes smooth density and target, finite Fisher information and covariance, training-distributed queries, mean-zero isotropic target gradients, and fixed overall covariance scale. The local expansion brings in $J(p)=\mathbb E_p\|\nabla\log p\|^2$. The corresponding kernel-regression result uses a symmetric isotropic kernel, smooth bounded target class and a small bandwidth. The isotropic Gaussian minimizes the density-dependent Fisher-information term of the integrated-bias bound at fixed trace. Fixing the center and units gives the training target $\mathcal N(0,I)$. These arguments concern particular probes, local asymptotics or bounds. They do not prove that the learned encoder retains label information or that the optimizer finds a noncollapsed solution. [Paper §3, Appendix A and proofs B.1–B.7](https://arxiv.org/pdf/2511.08544v3)

**From a distributional statement to a loss.** A probability law is determined by all its one-dimensional projections. A finite set of directions and a finite set of frequencies test only part of that condition. The paper distinguishes rejection by a maximum directional statistic from training with a mean, which supplies gradients on many slices. Theorem 5's directional error bound includes $M^{-2\alpha/(K-1)}$ for $M$ perfectly matched directions under its smoothness and coverage assumptions, with a dimension- and regularity-dependent constant and norm. Learning with nonzero sampled errors and approximate quadrature does not certify that bound. Redrawing directions over updates makes it harder to hide in a fixed untested subspace. Matching finitely many moments can miss dependence and high powers amplify outliers. Rank- and empirical-distribution-based tests have alternative sensitivity and sorting or gradient costs. Epps–Pulley uses bounded trigonometric functions, smooth gradients and sums that can be reduced across workers. The paper's scale and differentiability bounds for the unscaled discrepancy must be adjusted when the implementation multiplies by the batch count. [Paper §§4.1–4.3, Theorems 2–6 and Appendix F](https://arxiv.org/pdf/2511.08544v3)

## What the figures and experiments establish

Figure 2 follows a nonlinear representation through several one-dimensional projections. A good fit on one axis leaves visible errors along others. Figures 5 and 6 show the crossing-lines construction and how the projected statistic unfolds it, including a low-dimensional defect within a wider vector. These experiments directly optimize the points. In Figure 17 the legend identifies the tighter blue coefficient clouds as isotropic, but the caption assigns blue to the anisotropic case. The fixed-trace variance calculation above provides the direction of the comparison. Figure 7 evaluates new directions after optimization and shows that resampling can outperform a much larger fixed bank. This supports a direction-refresh policy. It does not measure a neural encoder's downstream semantic accuracy. Figures 13–14 show attention thresholds and principal-component colors for particular images. Per-image color coordinates can change across examples, and coherent patches give no quantitative segmentation score. [Paper Figs. 2, 5–7, 13–14 and 16–18](https://arxiv.org/pdf/2511.08544v3)

| Decision | Reported observation | Engineering interpretation |
|---|---|---|
| Balance the two losses | ImageNet-100, ResNet-50, 400 epochs. Four views peak at 84.68% frozen top-1 in the reported grid at $\lambda=0.02$. Eight reach 84.32% at $0.05$. | Tune balance with view policy and reduction held fixed. Figure 8 shows a favorable range rather than a universal optimum. |
| Choose global views and batch size | Table 1, ImageNet-1K, Vision Transformer (ViT) Large/14, 100 epochs. For ten total views, one/two/four global views give 68.97/74.06/75.08%. In a separate sweep, 128/256/512/1,024 images give 72.20/74.15/74.72/74.07%. | Global views determine the target for each object. More images per statistic can help, but the measured order is nonmonotonic. |
| Budget slices and frequencies | Table 1a, 17 knots. On $[-5,5]$, 512/2,048 slices give 74.21/74.80%. Narrowing to $[-1,1]$ with 512 gives 72.13%. | Count, range, architecture and projector width jointly determine the cost and what deviations the loss can detect. |
| Decide whether to add another network | Table 4, ImageNet-100. With a three-layer projector and no predictor, the ViT-Small obtains 81.07% without weight averaging and 84.12% with it. The corresponding ResNet-50 gives 83.93/83.50%. | The base recipe can train without a teacher or predictor. The optional averaged target has architecture-dependent results. |
| Compare transfer investments | Table 2, eight frozen one-shot transfer tasks, ImageNet-1K pretraining. LeJEPA ViT-L (304M parameters, 100 epochs) averages 29.55%, ConvNeXtV2-H (660M, 100) 31.58%, I-JEPA ViT-H (632M, 300) 30.20%, and its STOP variant 32.05%. Section 6.4 separately reports ImageNet online linear accuracy of 77.1/78.5% for the two LeJEPA models. | Average transfer ranks depend on the backbone, probe, label count and comparator. Epoch counts alone cannot recover dollar cost or floating-point operations per view. |

Figure 9's roughly 50 small models span eight families on ImageNet-10, with learning rate and weight decay subject to selection. Figure 12 and Tables 3/5 separate in-domain Galaxy10 pretraining, frozen transfer, and full fine-tuning. Table 5's frozen ResNet-34 trained in-domain obtains 77.29% on Galaxy10, against 62.93% for the listed large pretrained I-JEPA. Domain exposure, crop suitability, architecture and optimization all changed. For a deployment decision include a frozen off-the-shelf model and an in-domain self-supervised comparator with identical unlabeled data. [Paper §§6.1–6.4 and Tables 1–7](https://arxiv.org/pdf/2511.08544v3)

A later controlled comparison weakens any universal reading of the global Gaussian target. On the same 128-pixel Euclidean ViT-S/8, LocaLeJEPA Table 2 reports ImageNet frozen linear top-1 of $44.6\pm0.23$% for LeJEPA's published settings, $51.6\pm0.28$% for LeJEPA with the authors' new optimization settings, $59.7\pm0.22$% for centered uniform-ball matching with one neighborhood, and $62.1\pm0.27$% for four neighborhoods. These small-ViT rows use three pretraining seeds and one probe seed. The first gain leaves the Gaussian objective intact. The next changes centering and reference law together. Increasing neighborhood count also changes effective regularization strength; the study includes an additional weight control. These results motivate testing geometry on a new task while preserving the original method as a matched baseline. [Tandon et al., pp. 8–9, Table 2 and Appendix C](https://arxiv.org/pdf/2610.28458v1)

## Implement the method

### 1. Draw the directions and define the test grid

Inputs are the projected feature width $K\ge1$, direction count $M\ge1$, a committed update index $s$, upper frequency $T>0$, and knot count $Q\ge2$. A unit direction has Euclidean norm one. All views and workers use the same draw for this step. A synchronized broadcast is a portable alternative to identical device generators. The paper algorithm sets $T=5,Q=17,M=256$; §6.1 recommends $M=1024$ as a starting point. The $t$ coordinate is a Fourier frequency.

~~~text
GRID_AND_SLICES(K, M, s, T, Q):
    on a designated worker, initialize a fresh normal generator from s
    for m = 1..M:
        draw g[K] with independent standard-normal coordinates
        redraw if norm(g) is zero
        A[:,m] = g / norm(g)
    broadcast A to all participating workers
    delta = 2*T / (Q-1)
    for q = 0..Q-1:
        t[q] = -T + q*delta
        phi[q] = exp(-t[q]^2 / 2)
        w[q] = delta * phi[q]
        if q is the first or last knot: w[q] = w[q] / 2
    return A, t, phi, w
~~~

For $T=1,Q=3$, the frequencies are $-1,0,1$ and the weights are $(e^{-1/2}/2,1,e^{-1/2}/2)$. The middle term contributes zero discrepancy for every batch because every characteristic function equals one at zero. The endpoints still detect scale or mean errors. [Paper Algorithm 1 and Fig. 20](https://arxiv.org/pdf/2511.08544v3)

### 2. Measure Gaussianity separately for each view

Inputs are projected features $Z[v,i,k]$ for $V$ views, local images $i$ and $K$ coordinates, and the grid from block 1. Each view contains one crop per object across $N>0$ total objects. Workers own disjoint image shards. GLOBAL_SUM sums matching entries across workers and is the identity on one worker. All workers participate in the same collectives. The algorithm describes one logical global loss, differentiated once. A distributed implementation must produce the same summed chain-rule contributions to shared parameters as that global graph. Use raw projected values without per-batch whitening, centering or row normalization.

~~~text
SLICED_LOSS(Z, A, t, phi, w):
    N = GLOBAL_SUM(local number of images)
    require N > 0
    total = 0
    for each view v:
        P = Z[v,:,:] times A                         # local images by M
        for each direction m and frequency q:
            angles = P[:,m] * t[q]
            C = GLOBAL_SUM(sum(cos(angles))) / N
            S = GLOBAL_SUM(sum(sin(angles))) / N
            total += w[q] * ((C - phi[q])^2 + S^2)
    return N * total / (V*M)
~~~

A view observed on two ranks with single projections $+\pi/2,-\pi/2$ has $C=S=0$ at $t=1$, giving squared discrepancy $e^{-1}$. Squaring each rank's error before reducing adds one. Conversely, if *one entire view* always gives $+\pi/2$ and *a second view* always gives $-\pi/2$, the correct average of the two view discrepancies is $e^{-1}+1$. Pooling views hides that difference. Multiplying by $N$, averaging over $V,M$, and weighting frequencies are separate operations. The count-aware sum also works for unequal nonempty shard sizes. Algorithm 1's mean of local means and local count times worker count require equal shards. [Paper Algorithms 1–2](https://arxiv.org/pdf/2511.08544v3) · [Release statistic](https://github.com/galilai-group/lejepa/blob/c293d291ca87cd4fddee9d3fffe4e914c7272052/lejepa/univariate/epps_pulley.py#L62-L99)

### 3. Train the shared encoder and export the backbone

Inputs are unlabeled object batches, stochastic crop policies for $1\le G\le V$ global and total views, encoder $f$, projector $h$ with output width $K$, optimizer, schedule, $\lambda\in[0,1]$, and the grid settings. Every worker retains the same ordered view identities and owns all crops of each of its local images. ENCODE groups compatible shapes into batches, applies the same train-mode $h(f(\cdot))$, and restores the original view and image indices. Specify these groups when batch normalization is used. We cache global outputs for the center in this realization. The center receives gradients. The parameter-gradient contract is that of a single global objective, including any chosen cross-worker normalization inside the encoder.

~~~text
PRETRAIN(batches, f, h, optimizer, schedule, lambda, G, V, K, M, T, Q):
    s = 0
    for each nonempty global minibatch:
        X[v,i] = one designated crop of local image i for every v = 1..V
        Z = ENCODE(X, f, h)                            # [V, local images, K]
        for each local image i:
            center[i] = sum(Z[1:G inclusive,i,:]) / G
        D = sum over local i, all v,k of (Z[v,i,k] - center[i,k])^2
        N = GLOBAL_SUM(local number of images)
        inv = GLOBAL_SUM(D) / (N*V*K)
        A,t,phi,w = GRID_AND_SLICES(K,M,s,T,Q)
        reg = SLICED_LOSS(Z,A,t,phi,w)
        L = (1-lambda)*inv + lambda*reg
        set current learning rate from schedule(s)
        clear parameter gradients, differentiate global L once, update f and h
        record inv, reg, L, N and grid settings; advance s
    return trained f with its inference buffers, and separately h for diagnostics

EMBED(f, image, preprocessing, readout):
    switch f to evaluation mode
    return readout(f(preprocessing(image)))            # selected backbone layers/tokens
~~~

For one object with scalar views $(0,2,4)$ and the first two global, the center is 1 and the mean squared discrepancy is $11/3$. With $\lambda=0.05$ the caller combines $0.95(11/3)+0.05R$, where $R$ is block 2's batch statistic. The three gradients from the invariance term alone are $(-5/3,-1/3,2)$. Detaching the center changes the first two. At $\lambda=0$ a constant encoder solves invariance. At $\lambda=1$ the per-view law gives no incentive to preserve object-wise correspondence. Even an exactly zero encoder can have zero instantaneous feature-gradient for both terms despite a positive Gaussian penalty. A nontrivial loss value is insufficient evidence of successful optimization. [Paper §§5.1–6.1 and Algorithm 2](https://arxiv.org/pdf/2511.08544v3)

There is an algebraic discrepancy in the paper. For the *same* global outputs, global-to-all pairwise squared distance (Eq. 5) equals the center-based expression plus $G^{-1}\sum_{g}\|z_g-\mu\|^2$ per image. Appendix B.6 Eq. 21 drops this generally positive term. In the example the pairwise mean is $14/3$, and the extra one depends on the trainable global features. Algorithm 2 uses center-based coordinate-mean squared error, which also divides a squared norm by $K$. Its listing shows separate global and all-view forward calls, with a reuse comment for identical view sets. Literal recomputation and cached centers can differ with stochastic depth, dropout or batch-dependent statistics. Declare the batching convention when reproducing a result. The release minimal example computes the entire same-resolution stack once. [Paper §5.1, Algorithm 2 and Appendix B.6](https://arxiv.org/pdf/2511.08544v3) · [Minimal caller](https://github.com/galilai-group/lejepa/blob/c293d291ca87cd4fddee9d3fffe4e914c7272052/MINIMAL.md#L166-L181)

### 4. Compare candidate encoders under a fixed readout

Inputs are candidate checkpoints with recorded mean training loss $\bar L$ over the same training window, training weight $\lambda>0$, and a prespecified exponent $\alpha$. A fixed labeled split for probe fitting, a disjoint selection split, and a final untouched test split are available for validating the proxy. A probe is a trainable linear classifier on frozen backbone features. TRANSFORM and READOUT are chosen once per architecture and kept fixed within comparisons. PROBE_FIT minimizes multiclass cross-entropy on the fitting split under an identical optimization and label budget. RANK assigns average ranks to ties. This is a portable evaluation caller for the paper's §6.2 diagnostic.

~~~text
CHECK_PROXY(candidates, fit, selection, test, alpha):
    for c in candidates:
        require matching loss reductions, N, view and frequency policies for comparison
        features = image -> EMBED(c.f,image,TRANSFORM,READOUT)
        probe[c] = PROBE_FIT(features(fit.images), fit.labels)
        acc[c] = fraction of correct probe[c] predictions on selection
        score[c] = -c.mean_training_loss / c.lambda^alpha
    if ranks of either score or accuracy are constant: rho = undefined
    else: rho = PearsonCorrelation(RANK(score), RANK(acc))
    choose c_star with highest score, resolving ties by a fixed candidate order
    evaluate its fitted probe once on test using the same feature path
    return c_star, rho, test accuracy
~~~

If two matched candidates both have $\lambda=0.05$ and losses $0.20,0.18$, the second ranks first for every fixed $\alpha$. If their validation accuracies are respectively $73,75$%, the rank correlation is $+1$ in this two-point arithmetic illustration. The paper's Eq. 8 prints loss against accuracy, while the prose describes lower loss as better and Fig. 11 shows positive correlation strengths. The explicit minus sign here fixes the reported orientation. Across different $\lambda$, the fitted exponent near $0.4$ improves the reported correlation in some sweeps. Fitting it with downstream labels already uses supervision. Prespecify it or estimate it on separate development tasks, then verify on new tasks. For genuinely unlabeled selection use the scalar scores only and omit the probe calculation until independent evaluation is possible. A shift in crops, batch size, loss scaling or encoder feature quality can break this proxy. [Paper Eq. 8 and Figs. 10–11, 19 and 21](https://arxiv.org/pdf/2511.08544v3)

## Use and adapt the method

**Published and released settings.** The paper's Experiment Details 1 uses eight total views (two 224-pixel globals and six 96-pixel locals), AdamW, learning rates in $\{5\times10^{-3},5\times10^{-4}\}$, weight decays in $\{10^{-1},10^{-2},10^{-5}\}$, linear warmup and cosine learning-rate decay. Section 6.1 separately recommends two globals *plus eight locals*, $\lambda=0.05$, at least 128 images, 1,024 slices and 17 knots on $[-5,5]$ as starting values. Non-ViT backbones may treat all views as global. Reducing the view count changes both the centroid and the variance of the minibatch loss. Changing projected width also changes the coordinate-mean invariance loss, estimator behavior and cost. Report the backbone output width and projector output width separately. [Paper Algorithm 2, §6.1 and Table 1](https://arxiv.org/pdf/2511.08544v3)

The later author release has three distinct interfaces. Its library class uses 17 nonnegative knots on $[0,3]$ by default and doubles trapezoid weights to integrate the even discrepancy. For a fixed $T$, $Q$ equally spaced nonnegative knots correspond to $2Q-1$ symmetric knots, so changing the bound or spacing also changes the approximation. Its wrapper takes an explicit slice count, advances a buffer **per forward call** and shares the resulting directions across leading dimensions. Pass one $[V,N_{\rm local},K]$ tensor per step to share directions across views, and restore the counter when resuming. The minimal single-device Imagenette example instead draws 256 directions in one call, uses four same-resolution views, $\lambda=0.02$, projection width 16 and batch size 256 in its example command. Its supervised monitor acts on detached pre-projector features. The README documents two global and six 98-pixel local crops, a $5\times10^{-4}$ starting learning rate and architecture-specific weight decay. The constructor keyword is **n_points**. A public launcher references a training entry point and configuration directory absent from this snapshot, so these artifacts do not establish bitwise replay of every reported run. [Release recipe](https://github.com/galilai-group/lejepa/blob/c293d291ca87cd4fddee9d3fffe4e914c7272052/README.md#L49-L117) · [Minimal example](https://github.com/galilai-group/lejepa/blob/c293d291ca87cd4fddee9d3fffe4e914c7272052/MINIMAL.md#L54-L218) · [Slicing wrapper](https://github.com/galilai-group/lejepa/blob/c293d291ca87cd4fddee9d3fffe4e914c7272052/lejepa/multivariate/slicing.py#L119-L153)

**Cost and deployment.** Beyond the encoder's multi-crop workload, projections cost $O(VNKM)$ and frequency evaluations $O(VNMQ)$. A dense batched implementation can materialize $O(VN_{\rm local}MQ)$ trigonometric values; direction matrices require $O(KM)$. One can batch all workers' sufficient statistics into two $V\times M\times Q$ real reductions or one stacked reduction. Worker traffic depends on the collective and group size. For fixed $V,K,M,Q$ the statistic scales linearly with image count. Table 6 reports 0.465 ms for $N=512,M=512,Q=16$ and 6.188 ms for $N=8192$ at the same $M,Q$, on a Tesla V100-SXM2-16GB, ten runs. Page 10 identifies these as timings of the loss forward and backward passes. Measure the full multi-crop encoder update, peak memory and network communication locally. Export evaluation buffers, deterministic preprocessing and the downstream readout with the backbone. The release's ViT linear-probe recipe uses the last two class tokens concatenated and layer normalization, with averaged patch tokens as a fallback for models lacking class tokens. Probe cost and feature selection belong in transfer comparisons. [Paper Table 6](https://arxiv.org/pdf/2511.08544v3) · [Release evaluation recipe](https://github.com/galilai-group/lejepa/blob/c293d291ca87cd4fddee9d3fffe4e914c7272052/README.md#L77-L86)

**A matched trial.** On an unlabeled microscopy-image archive, a plausible engineering decision is whether small local crops improve specimen morphology recognition. Split by specimen and acquisition site before fitting anything. Keep identity-preserving crop pairs within one specimen image, reserve held-out sites, and check that scale or stain changes do not erase the intended endpoint. Compare the existing frozen encoder, in-domain VICReg and LeJEPA under the same architecture, images, view policy, update budget, optimizer search and fixed downstream feature readout. Compare all-global against mixed-scale crops at matched image and compute budgets, reporting both when unequal. Record fresh-direction discrepancy, per-view variance, per-site frozen accuracy and performance for rare morphologies. Replace aggressive crops if the per-site or rare-class evaluation deteriorates despite a smaller loss. Sweep the Gaussian target or locality only after accounting for optimization settings. A collapse check alone cannot select the winning representation. This trial is proposed and has no measured result.

## Specific limits and candidate improvement

Batch noise matters when $N$ is small or contains many related samples. For independent projected samples $\psi_i=e^{itp_i}$, the plug-in estimate $\lvert N^{-1}\sum_i\psi_i\rvert^2$ includes diagonal self-pairs. The paper's Theorem 6 bounds a gradient bias of the *unscaled* minibatch discrepancy; Algorithm 1 multiplies its statistic by $N$. Immediately after Theorem 6 the authors propose U-statistic debiasing and sample splitting as unexplored alternatives. The explicit diagonal-exclusion formula and matched trial below develop their first suggestion. It uses the same communicated sums, avoids enumerating pairs and changes the finite-sample training objective. The paper's reported experiments use the original statistic. [Paper §5.1, Theorem 6 and Appendix B.13](https://arxiv.org/pdf/2511.08544v3)

Inputs are the global real and imaginary sample means $C,S$, count $N\ge2$, and target $\phi$ at one view, direction and frequency in block 2. For this alternative block 2 replaces only its squared discrepancy by DEBIASED_CELL and keeps the quadrature, slice/view average and $N$ multiplier. Comparisons below hold $N$ fixed.

~~~text
DEBIASED_CELL(C, S, N, phi):
    if N < 2: report unavailable
    cross = (N*(C^2 + S^2) - 1) / (N-1)
    return cross - 2*phi*C + phi^2

TRIAL_DEBIASED(train, probe_fit, probe_eval, audit_images, settings, repeats):
    precommit probe protocol, deterministic audit crops/batches, and audit grid
    draw an independent audit direction bank with a seed reserved from all training
    for each paired training seed r in repeats:
        for mode in [original squared discrepancy, DEBIASED_CELL]:
            f,h = PRETRAIN(train, settings) with the selected discrepancy cell;
                  replay the same initialization, crops, training directions and batches
                  in both arms of r; require at least two global images in every batch
            freeze f and h, including their evaluation-mode normalization buffers
            read(x) = EMBED(f,x,TRANSFORM,READOUT)
            classifier = PROBE_FIT(read(probe_fit.images), probe_fit.labels)
            acc[mode,r] = accuracy of classifier(read(probe_eval.images)) on probe_eval.labels
            for each fixed audit batch of N distinct images:
                Z[v,i,:] = h(f(fixed_audit_crop[v,i])) in the shared evaluation protocol
                record SLICED_LOSS(Z, audit_A, audit_t, audit_phi, audit_w)
                    using the ORIGINAL squared cell for both trained models
            loss[mode,r] = mean over those equal-size audit batches
    return each arm's per-seed (acc,loss) and paired differences
           (debiased minus original) for accuracy and audit loss
~~~

With $N=2$, projections $+\pi/2,-\pi/2$ and $t=1$, the proposed cell is $-1+e^{-1}$ instead of $e^{-1}$. Negative minibatch values are valid for this unbiased estimate, so clipping would undo the stated property. At $t=0$ it is still zero. If the backbone readout has width 512 and the projector has width 16, the linear classifier takes 512 coordinates and the fresh direction bank has 16 rows. Identical projected audit features in both arms must return the same audit statistic, even when the training estimators differed. The audit set and downstream evaluation examples are held out from training; audit images and crop identities, batch count $N$, grid, directions, feature readout, probe fitting and normalization protocol are shared across arms. Independence is a within-view assumption; repeated specimens, highly dependent crops pooled as independent images, and sample-coupled encoders can violate it. At fixed sample count and training budget, define the minimum worthwhile gain in frozen-probe accuracy before the trial. Use the per-seed accuracy differences to compare both the mean gain and its consistency with that threshold. Retain the original when the paired results do not support the prespecified gain. A negative paired difference in the common audit loss indicates closer agreement with the sampled Gaussian reference and helps explain the accuracy result. This trial leaves gradient variability unmeasured. Proxy exponents calibrated on the original objective would need separate validation.

The study leaves open dense prediction accuracy, what happens on non-Euclidean or highly anisotropic feature manifolds, and how much of a transfer advantage survives matched backbone, data and end-to-end compute. Direction counts, frequency range and probe choices have finite empirical coverage. The supplied appendix, author source and later study support the reconstruction and comparisons above. No training or performance reproduction was undertaken. Source record
