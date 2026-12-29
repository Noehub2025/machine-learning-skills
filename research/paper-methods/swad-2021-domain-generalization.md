# SWAD: choosing which training weights to average for an unseen domain

## Conclusion and scope

Stochastic Weight Averaging Densely (SWAD) trains one classifier on labeled source domains. While the optimizer moves the live model, SWAD collects a separate average of its weights. Source validation loss determines which part of the trajectory contributes. At deployment, one network with the selected weights predicts the label. This makes SWAD a practical choice to test when individual checkpoints fluctuate and labels from the deployment domain are unavailable.

Cha et al. report 66.9% mean held-out-domain accuracy across five image benchmarks, versus 65.6% with constant-rate stochastic weight averaging and 64.2% for their reproduced empirical risk minimization baseline. More frequent sampling and an interval selected from validation both mattered in the two-dataset ablation. The measurements leave open how much of the gain came from reducing checkpoint noise, avoiding overfit weights, or finding a wider low-loss region. The paper's main text, appendix, and later public implementation also differ on interval boundaries. The choice changes the exported weights. [Paper, §§3–5 and Tables 2, 4–5](https://proceedings.neurips.cc/paper/2021/file/bcb41ccdc4363c6848a1d760f26c28a0-Paper.pdf)

## Where the change enters the training process

| Component | Origin and role |
|---|---|
| Image encoder, linear classifier, cross-entropy, optimizer | Inherited. The main experiments fine-tune an ImageNet-pretrained 50-layer residual network (ResNet-50). Each source contributes the same number of images per update. |
| One arithmetic mean of weights from the same training run | Inherited from stochastic weight averaging (SWA). In the predecessor, a high constant or cyclical learning rate explores a late part of training and weights are sampled at fixed intervals. |
| Sample every optimizer update and choose the averaging interval from source loss | The SWAD contribution. Dense sampling controls which parameter vectors enter; loss monitoring determines when to start and end. The running average supplies no training gradients. |
| Robust empirical risk, random-direction probes and two-dimensional loss plots | The first motivates the choice; the other two analyze it after training. None are inputs to the deployed predictor. |
| Add the averaging rule to another training objective | A tested composition with correlation alignment (CORAL) and sharpness-aware minimization (SAM). These hosts retain their own loss and optimizer steps. |

DomainBed had already shown how much a strong empirical risk minimization (ERM) baseline and a specified model-selection rule matter. Ordinary SWA supplied a low-cost alternative to evaluating many ensemble members at prediction time. SWAD brought the choice of *which part of one trajectory* under source validation control. A later domain-generalization study also found value in simple moving averages and combined independently trained averaged models in a prediction ensemble. That is a distinct resource and deployment choice. [DomainBed](https://arxiv.org/abs/2007.01434) · [Original SWA](https://proceedings.mlr.press/r16/izmailov18a.html) · [Arpit et al., 2022](https://proceedings.neurips.cc/paper_files/paper/2022/file/372cb7805eaccb2b7eed641271a30eec-Paper-Conference.pdf)

### Why flatness enters the argument

Let $\widehat R_D(\theta)$ be mean training loss across source domains. The paper considers the worst training loss in a parameter-space ball, $\widehat R_D^\gamma(\theta)=\max_{\|u\|_2\leq\gamma}\widehat R_D(\theta+u)$. A narrow empirical minimum can have low loss at its center and high loss only a short distance away. Theorem 1 bounds the target risk by this robust source risk, a source-to-target discrepancy, and a finite-sample complexity term. Theorem 2 bounds the excess target risk of an *optimizer of robust risk* by its robust empirical loss above the best ordinary empirical loss, plus discrepancy and complexity terms. The derivation assumes a common labeling function across domains, a bounded loss, equal source sample counts in the stated model, and a covering argument over parameter space. Its confidence term deteriorates as the radius approaches zero. Ordinary unbounded cross-entropy and the SWAD average do not directly satisfy every step of that conclusion. SWAD never evaluates the inner maximum and need not minimize it. [Paper, §2 and §5](https://proceedings.neurips.cc/paper/2021/file/bcb41ccdc4363c6848a1d760f26c28a0-Paper.pdf) · [Supplement, C](https://proceedings.neurips.cc/paper_files/paper/2021/file/bcb41ccdc4363c6848a1d760f26c28a0-Supplemental.pdf)

## What the figures show

- **Figures 1–2.** In Fig. 1 the green risk curve has two minima. Its blue worst-neighborhood envelope favors the broad one at the chosen radius. In Fig. 2, triangles mark selected iterates. Sparse SWA keeps late points even as validation loss rises. The SWAD illustration places many points near the low region and draws a separate red tolerance line. Exact patience and inequalities come from the algorithm.
- **Figure 3.** On PACS, horizontal position is perturbation radius (0–60), vertical position is mean change in loss across 100 directions. The upper panels average training or test domains. The lower panels separate the four held-out domains. SWAD's blue curve rises less on average at larger radii. Axis ranges change across panels. These are sampled directions in one parameterization, while the theorem takes a maximum over an entire ball.
- **Figure 4.** Each column holds out a different PACS domain. Three triangles identify weights at updates 2,500, 3,500 and 4,500. Their centroid is marked with a cross. The upper plot evaluates source loss and the lower one target loss on the same plane, with separately labeled color scales. The source low-loss patch is comparatively broad and the target patch changes position and width. The cross often lies closer to the low target region than the vertices. This is the average of three display checkpoints. It does not locate the entire dense SWAD trajectory.
- **Figure 5.** Each panel plots the *source* domains' validation accuracies, with the excluded domain in its title. Individual curves fluctuate after rising quickly. The vertical dotted lines mark the two chosen boundaries. The selection rule uses loss, so the accuracy curves alone cannot reconstruct those lines. [Paper, Figs. 1–5](https://proceedings.neurips.cc/paper/2021/file/bcb41ccdc4363c6848a1d760f26c28a0-Paper.pdf)

## Implement the method

### 1. Update the live network and form dense segments

Inputs and primitives. A source domain supplies matched image and class-index rows. Each image batch has shape $[b,3,H,W]$ and each target vector $[b]$. The model outputs $[b,K]$ logits, with the same $K$ class meanings across domains. Within each source domain, reserve a nonempty labeled validation set whose examples are disjoint from that domain’s training examples. Training and validation share the class mapping. Hold out a separate target domain throughout training and interval selection. At deployment, pass its images to the classifier without labels. `NEW(model)` clones parameters and buffers, sets count to zero and start/end to undefined. `PUT(A, model, lo, hi)` averages matching parameter tensors only, records the first accepted start and latest end, and leaves buffers untouched. A cloned average is unwrapped to its underlying model before a new count is started. All averaging is detached from gradients. `CE` is the negative true-class log probability after a stable log-softmax. `C` and `E` are positive patience lengths in *validation checks*, $r\geq1$ is a multiplier, and all losses must be finite.

```text
PUT(A, model, lo, hi):
    for each matching parameter p in fixed name, shape and class order:
        if A.count == 0: A.p = detached_copy(model.p)
        else: A.p += (detached(model.p) - A.p) / (A.count + 1)
    if A.count == 0: A.first = lo
    A.last = hi
    A.count += 1

TRAIN_AND_PREDICT(live, source_train, source_val, target_images, stride, nominal_last, C, E, r):
    require stride >= 1, nominal_last >= 0, and at least one labeled source domain
    # Match the outer release caller, which ends on a validation check.
    last = floor(nominal_last / stride) * stride
    S = NEW(live)
    V = {C, E, r, short: empty, smooth: empty, start: none, dead: false, F: none}
    for t = 0 .. last inclusive:
        X, y = concatenate aligned minibatches of b examples per source domain
        logits = live.classifier(live.encoder(X))                  # live training mode
        step the live optimizer on mean_i CE(logits[i], y[i])       # one complete update
        PUT(S, live, t, t)
        if t modulo stride != 0: continue
        in evaluation mode without gradients:
            L = mean over source domains d of (sum over i in val[d] CE(live(x_i), y_i) / size(val[d]))
        restore live training mode and its prescribed normalization settings
        OBSERVE(V, immutable_copy(S), L)
        if V.dead: break
        S = NEW(live)
    selected = FINISH(V)                                          # call once
    if training used changing batch-normalization statistics: RECALIBRATE(selected, source_train, 500)
    put selected.model in evaluation mode
    return [first_argmax(selected.model(x)) for x in target_images]   # preserve input row order
```

The released caller scores the **live endpoint** and attaches that loss to the mean of all post-update weights since the preceding checkpoint. `t=0` therefore forms a one-update segment. On later checks the segment contains `stride` updates. Released logging also computes target metrics and a separate oracle row. Neither enters `LossValley`. For example, at stride 2, endpoint weights after updates 0, 1, 2 of 4, 6, 10 create means 4 and 8. The second record carries the loss of weight 10. With source validation means 0.2 and 1.0 from domains of 1 and 9 examples, it carries 0.6. A pooled example mean of 0.92 would move the boundary. [Training caller](https://github.com/khanrc/swad/blob/252190eb881169e736beccf51af5caaa5c5cf666/domainbed/trainer.py#L151-L303) · [Validation](https://github.com/khanrc/swad/blob/252190eb881169e736beccf51af5caaa5c5cf666/domainbed/evaluator.py#L13-L121)

### 2. Select the interval in the author release

State and primitives. `S` holds a segment mean, start, end, and its endpoint loss. `append_bounded(Q,S,n)` appends and drops the oldest element only if the length exceeds `n`. All indexing is zero-based, slices exclude the final index, and the queues run oldest to newest. `PUT(F,s,s.first,s.last)` from block 1 treats the segment as **one** observation even if it contains multiple updates. `NEW(s)` copies its model and resets the outer count to zero. The final model therefore retains parameters from that copy only until the first outer update. `first_argmin` resolves ties by earliest queue position. The entrypoint guarantees at least one validation check. The three branches below include the cases where patience lengths differ and training ends with an open valley.

```text
OBSERVE(V, S, loss):
    if V.dead: return
    S.loss = loss
    append_bounded(V.short, S, V.C)
    append_bounded(V.smooth, S, V.E)
    if V.start is none:
        if len(V.short) < V.C or first_argmin(s.loss for s in V.short) != 0: return
        seed = V.short[0]
        V.start = seed.last
        V.F = NEW(seed)
        V.limit = V.r * mean(s.loss for s in V.short)
        if V.E < V.C:
            for s in V.short[1 : 1 + V.C - V.E]: PUT(V.F, s, s.first, s.last)
        if V.E > V.C:
            prefix = V.smooth[0 : V.E - V.C + 1]
            bad = indices j in prefix with prefix[j].loss > V.limit
            begin = 0 if bad is empty else last(bad) + 1
            for s in prefix[begin + 1 : end]: PUT(V.F, s, s.first, s.last)
        return
    if V.smooth[0].last < V.start: return
    if min(s.loss for s in V.smooth) > V.limit:
        V.dead = true
        return
    s = V.smooth[0]
    PUT(V.F, s, s.first, s.last)

FINISH(V):
    if V.start is none: return V.short[-1]                # most recent segment mean
    if not V.dead:
        remove_oldest(V.smooth)
        while V.smooth is nonempty and min(s.loss for s in V.smooth) <= V.limit:
            s = remove_oldest(V.smooth)
            PUT(V.F, s, s.last, s.last)                    # release uses endpoint for the log
    return V.F
```

**Trace through prediction.** Set $C=E=2$, $r=1.2$, and give four consecutive segments scalar weights 1, 3, 5, 7 and endpoint losses 1, 1, 1.8, 1.8. The tie opens the valley at the first segment. Its copied weight 1 initially has outer count zero. At the third observation the pending losses are $[1,1.8]$, so the release commits weight 3, overwriting the copy. At the fourth observation both pending losses exceed 1.2. The final weight is 3. For input 1 and logits $[0,w-2.5]$, deployment returns class 1. An implementation that counted the seed immediately would instead export 2 and predict class 0. For a still-open run with losses $[1,1,1.2]$ and the same first three weights, the final drain includes the equality case, yielding $(3+5)/2=4$. If losses decrease on every check, no valley opens and the release returns the last segment mean. Calling `FINISH` twice can mutate an already drained queue; save the finished model once. [Selector](https://github.com/khanrc/swad/blob/252190eb881169e736beccf51af5caaa5c5cf666/domainbed/swad.py#L83-L162) · [Average constructor and update](https://github.com/khanrc/swad/blob/252190eb881169e736beccf51af5caaa5c5cf666/domainbed/lib/swa_utils.py#L9-L80)

### 3. Reconstruct the appendix version when exact per-update weights matter

Inputs and primitives. This is an explicit-history reading of supplement Algorithm 1, with one validation loss after each update, kept separate from the segmented release. `W[0]` is initialization, `W[i]` are complete updated parameter vectors through $T\ge1$, and `L[i]` are finite live validation losses for $1\le i\le T$. All parameters share coordinates and buffers are fixed for this block. The initial zero start follows the printed fallback when no start is detected; restrict checks to complete windows. Here `first_argmax` returns the lowest class index at a tie.

```text
APPENDIX_PREDICT(W[0..T], L[1..T], C, E, r, model, images):
    start = 0
    stop = T
    limit = none
    for i = 1 .. T:
        if limit is none:
            if i >= C and L[i-C+1] == min(L[i-C+1 .. i]):
                start = i-C+1
                limit = r * mean(L[start .. i])          # computed once
        else if i >= E and min(L[i-E+1 .. i]) > limit:
            stop = i-E
            break
    require stop >= start
    model.parameters = sum(W[j] for j = start .. stop) / (stop - start + 1)
    put model in evaluation mode
    return [first_argmax(model(x)) for x in images]
```

For post-update weights $[1,3,5,7]$ and losses $[1,1,1.8,1.8]$, the appendix sets start 1 and stop 2. It exports weight 2 and gives class 0 in the preceding example. With no detected start, the printed initialization includes $W[0]$. Main §3.2 instead describes a tolerance relative to the loss *at the start* and describes the first failing index as the end; Algorithm 1 uses the **mean of the start window** and ends **before** the failed run. For a start window $[1,1.4]$ with $r=1.2$, the two thresholds are 1.2 and 1.44. A subsequent window with minimum 1.3 distinguishes them. The release uses the mean-based threshold but its queue rules above change how segment weights enter. Reporting “SWAD” alone leaves this distinction unresolved. [Paper, §3.2](https://proceedings.neurips.cc/paper/2021/file/bcb41ccdc4363c6848a1d760f26c28a0-Paper.pdf) · [Supplement, Algorithm 1](https://proceedings.neurips.cc/paper_files/paper/2021/file/bcb41ccdc4363c6848a1d760f26c28a0-Supplemental.pdf)

### 4. Finish normalization and measure local flatness

Inputs and primitives. `A.model` has fixed selected weights. A batch-normalization layer can have trainable scale and offset plus separate running mean, running variance and batch counter. Published domain-generalization runs freeze the running statistics throughout, and keep the existing buffers on export. For a host that trained with changing statistics, the pinned trainer instead calls the following calibration procedure. `source_train` yields the same fixed-size batch per source. Standard batch-normalization training updates running mean and unbiased batch variance per channel, reducing over examples and spatial positions. The caller uses the result for evaluation.

```text
RECALIBRATE(A, source_train, n):
    layers = all batch-normalization layers with running statistics in A.model
    if layers is empty: return A
    require n >= 1
    save model training mode and each layer's momentum
    set model to training mode
    for layer in layers:
        layer.running_mean = zeros; layer.running_variance = ones
        layer.batch_count = 0; use cumulative batch averages
    with gradients disabled:
        repeat n times: A.model(concatenate(one input batch from each source))
    restore saved momenta and mode
    return A
```

If two equal-size batches have channel means 2 and 6, cumulative averaging gives a running mean of 4 after recalibration. Deployment centers that channel at 4 before applying its stored scale, variance and offset. Using stale buffers with mean 2 changes predictions even if the averaged trainable weights match. The paper configuration uses frozen statistics and therefore avoids this pass. The unfrozen release branch uses 500 batches (10 in debug mode). [Normalization utility](https://github.com/khanrc/swad/blob/252190eb881169e736beccf51af5caaa5c5cf666/domainbed/lib/swa_utils.py#L98-L126) · [Frozen backbone behavior](https://github.com/khanrc/swad/blob/252190eb881169e736beccf51af5caaa5c5cf666/domainbed/networks.py#L94-L116)

Inputs and primitives for the two diagnostics. Flatten matching parameter tensors into $P$ coordinates and retain their ordering for restoration. `R(split,w)` runs the unperturbed architecture with parameters `w` and fixed evaluation buffers, averages per-example losses within each domain and averages the selected domain means. A held-out target is available here only for retrospective analysis. For each comparison use the same examples, parameter scale, radii, and positive repeat count $M$. A rectangle of two-dimensional coordinates is chosen to contain the three projected vertices. The plane procedure follows the appendix's orthonormal interpretation and the author code's Gram–Schmidt subtraction. Draw one direction per repeat within a diagnostic run. Expose the same perturbation to every split and radius on that repeat.

```text
DIAGNOSE(w, radii, M, w1, w2, w3, splits, grid):
    baseline = {split: R(split,w) for split in splits}
    total[split,radius] = 0 for every split and radius
    repeat M times:
        draw z of length P with independent standard normal entries; redraw if norm(z) == 0
        direction = z / norm(z)
        for radius in radii:
            q = w + radius * direction                    # same ray throughout this repeat
            for split in splits:
                total[split,radius] += R(split,q) - baseline[split]
    curve = total / M                                     # elementwise across all split/radius pairs
    a = w2 - w1
    if norm(a) == 0: return curve, none, none
    u = a / norm(a)
    b = (w3 - w1) - dot(w3 - w1, u) * u
    if norm(b) is numerically zero: return curve, none, none
    v = b / norm(b)
    for (x,y) in grid:
        q = w1 + x*u + y*v
        for split in splits: surface[split,x,y] = R(split,q)
    for p in [w1,w2,w3,(w1+w2+w3)/3]:
        marker[p] = (dot(p-w1,u), dot(p-w1,v))
    return curve, surface, marker

curve, surface, marker = DIAGNOSE(w, radii, M, w1, w2, w3, splits, grid)
for split in splits:
    plot (radius, curve[split,radius]) in radius order with the split label
    if surface exists: overlay marker on the contour plot of surface[split]
```

For one repeat starting at $(0,0)$, suppose the sampled unit direction is $(1,0)$. Let source loss at $(a,b)$ be $a^2$ and target loss be $2a^2+b^2$. At radii 1 and 2 the plotter receives source gaps $(1,4)$ and target gaps $(2,8)$. Redrawing direction $(0,1)$ at radius 2 would give $(0,4)$ for the source/target pair there. Redrawing only for the target at radius 1 could give 1 in place of 2. Both variants destroy the pairing. With $w_1=(0,0),w_2=(2,0),w_3=(1,3)$, the projected centroid is $(1,1)$. If the third point instead lies on the first axis, the routine still returns the measured curve and has no unique two-dimensional plane. For Fig. 3 the paper samples 100 directions; the released diagnostic draws once per repeat and evaluates every split at each point along the resulting ray. Its offset is $\|w'-w\|=\gamma$, resolving the paper's unusual printed radius notation. The authors identify the visualization files as reference code. Neither contour area nor the random-direction mean is a worst-case certificate. [Paper, §3.3](https://proceedings.neurips.cc/paper/2021/file/bcb41ccdc4363c6848a1d760f26c28a0-Paper.pdf) · [Diagnostic loop](https://github.com/khanrc/swad/blob/252190eb881169e736beccf51af5caaa5c5cf666/visualization/local_flatness_test.py#L73-L141)

## Evidence and competing explanations

Each domain becomes the target in turn. In the main comparison, 20% of each source is held out for validation. Table 2 reports an average over target domains and three train/validation splits. Its five-dataset average gives each dataset one vote. Reported variation is standard error across trials where supplied. The reproduced baseline reaches 64.2%, compared with 63.3% for the earlier DomainBed ERM row. DomainNet alone moves from 40.9% to 44.0% when the authors reproduce ERM with a longer horizon and revised search protocol. Comparing SWAD to that reproduction gives 2.7 percentage points overall. The advertised 1.6-point gain in Table 1 compares 66.9% to 65.3%, a composite of the best previously reported method **per dataset**. [Paper, §§4.1–4.2, Tables 1–2](https://proceedings.neurips.cc/paper/2021/file/bcb41ccdc4363c6848a1d760f26c28a0-Paper.pdf) · [Supplement, B.1–B.3 and E](https://proceedings.neurips.cc/paper_files/paper/2021/file/bcb41ccdc4363c6848a1d760f26c28a0-Supplemental.pdf)

| Comparison | Published result | Decision it supports |
|---|---|---|
| SWAD on PACS, VLCS, OfficeHome, TerraIncognita, DomainNet | 88.1, 79.1, 70.6, 50.0, 46.5% held-out accuracy | The complete recipe improved all five dataset means over reproduced ERM. This says little about the worst individual domain. |
| Table 5, PACS/VLCS mean only, constant learning rate | 81.6% sparse fixed tail; 81.7% dense fixed tail; 82.2% sparse selected interval; 83.0% dense selected interval | Compare density *within* an interval policy. The larger gain with a selected interval suggests interaction; two datasets and three runs limit precision. |
| Table 5, dense from selected start through final iteration | 82.4% against 83.0% with selected end; PACS 87.1% for both | Excluding the tail helped the average, with most visible benefit on VLCS in this comparison. |
| Table 3, separate PACS 60/20/20 source train/validation/test protocol | Out-of-domain/in-domain accuracy: ERM 85.3/96.6, ordinary SWA 85.9/97.1, SWAD 87.1/97.7, CutMix 83.8/97.6 | Better source-domain accuracy alone does not predict the ordering on this target. These PACS numbers describe a different split from Table 2. |
| Table 4, combined objectives | CORAL+SWAD 67.3%, SAM+SWAD 65.5%, ERM+SWAD 66.9% | The wrapper works on different trajectories. Retuning allowances differ between baseline and combination rows; SAM+SWAD falls below ERM+SWAD on the five-set average. |
| Table 6, ImageNet robustness | ERM/SWA/SWAD mean corruption error 57.6/56.8/55.7 (lower is better); ImageNet-R accuracy 36.7/37.5/38.8% | A separate recipe used dense averaging after 80% of training with a constant final rate. This does not test loss-based stopping on ImageNet. |

The proposed geometry is plausible when a single trajectory explores a connected low-loss region. Temporal smoothing can also reduce prediction variance; early stopping can remove late overfit states. Both can raise accuracy while the measured flatness changes as a by-product. ReLU networks allow parameter rescalings that leave predictions fixed while changing Euclidean sharpness. Compare endpoint, fixed-tail sparse/dense averages, validation-selected averages and a prediction ensemble of the *same* iterates on identical trajectories. Keep initialization, update count, validation cadence, buffers, tuning allowance and target masking fixed. A rescaling check at identical predictions separates scale dependence of the probe from a change in function. A target-blind source split that favors one variant and an untouched target that favors another count as different results. [Paper, Tables 3–5](https://proceedings.neurips.cc/paper/2021/file/bcb41ccdc4363c6848a1d760f26c28a0-Paper.pdf) · [Dinh et al. on parameterization](https://proceedings.mlr.press/v70/dinh17b.html)

## Use, adaptation and operational limits

**Reproduce the domain-generalization starting point.** Use the pretrained ResNet-50 encoder, a new linear $K$-class head, and Adam at a constant $5\times10^{-5}$, with 32 images per source, zero dropout and weight decay, and frozen batch-normalization statistics. The pretrained encoder and randomly initialized head can both change on the first optimizer step; frozen running statistics do not freeze scale and offset. The paper reports 5,000 iterations, or 15,000 for DomainNet. It searched $C=3,E=6$ on PACS and chose $r=1.2$ on VLCS or $1.3$ elsewhere. Evaluate every 50 updates on VLCS, 500 on DomainNet, and 100 elsewhere. The reproduction commands set these intervals explicitly. The released loop counts steps from zero through the last check, inclusive. Its `tolerance_ratio` is the *increment* ($0.2/0.3$), so the selector adds one to obtain $r$. [Supplement, B.1](https://proceedings.neurips.cc/paper_files/paper/2021/file/bcb41ccdc4363c6848a1d760f26c28a0-Supplemental.pdf) · [Release instructions](https://github.com/khanrc/swad/blob/252190eb881169e736beccf51af5caaa5c5cf666/README.md)

**Retrofit an existing classifier.** Preserve the live parameters, optimizer history, shared parameter identities, normalized inputs, label order, and host training objective. Attach a detached accumulator; adding it at a step boundary leaves live predictions and the next gradient unchanged at conversion. When exporting, route the same encoder/head forward through the selected weights and the proper buffers. No parameter shape or branch changes. An adapter-only fine-tune can store and average just the changing tensors if the frozen base and all untracked buffers are bitwise identical across the interval and the same parameterization is deployed. This is a proposed storage saving. If batch statistics evolve, recalibrate or carry the requisite buffers. Connecting independently initialized encoders or permuted class rows invalidates the direct average even when shapes match.

**A different domain or schedule.** The same mechanism can use labeled hospitals, devices or seasons as source groups, provided the classes mean the same thing and source holdouts support the intended metric. A totally unlabeled stream with no labeled source validation cannot supply the loss-based selector. Pure class-definition shifts also violate the common-label assumption. For a well-tuned existing optimizer, first apply averaging without changing rates, warmup, decay, parameter groups or maximum updates. If a rapid decay collapses movement before the valley opens, compare a constant-rate tail and the original schedule at matched compute; use only source validation to select the tail rate. If the head starts from scratch and warms more slowly than the encoder, measure its validation convergence before shortening warmup. If validation decisions fluctuate with batch composition, increase validation coverage or patience in units of updates; if checks miss a short valley, shorten the interval. A larger multiplier tolerates larger sustained *relative* rises. None of these new settings are paper defaults. For the separate ImageNet transfer, supplement B.6 uses momentum 0.9, base rate 0.1 with linear batch scaling, five warmup epochs, batch 2,048 and a 90-epoch horizon. Polynomial decay reaches one twentieth of the scaled rate by epoch 72. SWAD holds the tail rate constant and averages every subsequent update.

**Resources and recovery.** For $P$ parameters, each dense update adds $O(P)$ arithmetic and memory traffic after ordinary forward/backward/optimizer work. A source validation sweep costs one forward per validation batch at each check. In the release, one live segment and one final model accompany up to $\max(C,E)$ distinct queued segments, since both queues reference overlapping records. Device placement, cloning of the underlying model and optimizer object, host transfers, and calibration can add to actual memory and time. The final prediction costs one ordinary forward. Supplement G estimates 1.07–1.27 times ERM runtime under its assumptions; its single-P40 figures cover *all* leave-one-domain-out fits for a dataset, about 4 hours for PACS and 56 for DomainNet. For exact continuation, save live weights and optimizer, scheduler, random generators and data position, normalization buffers, in-progress sum/count and endpoints, both ordered queues, threshold, convergence/dead flags, final accumulator and validation cadence together. The release's optional base-model snapshot does not contain this whole state. With gradient accumulation, take one sample per successful optimizer update; numerical overflow and skipped steps must not move the selector clock. A portable port should reject nonfinite weights/losses before publishing a new state, and retain the last complete recoverable state. This is a proposed recovery policy.

### A bounded change for unequal segment lengths

Inputs and primitives. This proposed alternative keeps the release's selection decisions for a recorded run and changes only how its *accepted observations* are combined. For this offline replay, retain the parameter mean and actual post-update count of each distinct segment that receives an outer PUT. Keep one ordered identifier **for each outer PUT**, including repeated identifiers if the selector emitted them; resolve the identifier to the stored segment each time. Retain the release result and its fixed buffers for exporting. If no outer PUT occurred, use the same model as the release's `FINISH` result. Counts refer to optimizer updates, not examples. All means and counts must be finite and counts positive. Reuse the same frozen-buffer policy as the parent model.

```text
EXPORT_BY_UPDATE(accepted, release_result, images):
    candidate = deep_copy(release_result.model)
    if accepted is nonempty:
        n = 0
        for s in accepted:
            if n == 0: W = detached_copy(s.mean)
            else: W += (s.mean - W) * (s.count / (n + s.count))
            n += s.count
        candidate.parameters = W
    put candidate in evaluation mode
    return [first_argmax(candidate(x)) for x in images]
```

Two accepted segments with counts 1 and 3 and means 2 and 6 become 5 instead of the release's equal-segment 4. With logits $[0,w-4.5]$ at input 1 the predictions differ. If the second segment is committed twice, its three represented updates count twice in the ordered replay: $(2+3\cdot6+3\cdot6)/7=38/7$. An empty commit log returns predictions from the release result, including the no-convergence fallback. Uniform lengths give algebraically equal averages for the same commits, up to rounding. This addresses the unit of weighting; it cannot repair a poor source validation proxy or align independent runs. The offline comparison must keep records after the release would evict them. With $J$ distinct accepted means of $P$ parameters and $U$ outer commits, the archive costs $O(JP+U)$ storage, including counts and ordered references. Replaying the archive costs $O(UP)$ parameter arithmetic and one $O(P)$ working copy. Predictions still take one forward. An online implementation could instead update a second $P$-parameter mean at every outer commit and retain one cumulative count, for $O(P)$ extra storage alongside the release. Replacing the release accumulator entirely would add only scalar count state to its working storage, but would lose the original model for a side-by-side comparison. Both online cases require identical commit events, including repetitions and the no-commit fallback. Compare both exports from identical accepted records; reject the change for the task if source-based selection and held-out transfer do not justify it. If all relevant segments have equal length, it offers no arithmetic benefit. When the question is whether losses or early stopping help, prioritize an ordinary fixed-tail average on the same run over a new architecture or a new flatness penalty: the former isolates the decision without changing the optimizer trajectory.

## Sources, checks and review

The arithmetic cases above were traced on paper. Reproducing benchmark results, comparing recovery implementations and measuring benefit from the proposed adaptation require execution.
