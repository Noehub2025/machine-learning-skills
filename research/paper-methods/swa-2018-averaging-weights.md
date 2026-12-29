# Stochastic weight averaging turns a late training trajectory into one predictor

## Conclusion and scope

Stochastic weight averaging (SWA) averages the **parameters** of several models visited by one training run. First train a useful model. Then keep the learning rate high enough for its weights to keep moving, collect checkpoints with the same parameter coordinates, and take their arithmetic mean. Re-estimate any batch-normalization statistics at the averaged weights before predicting. The optimizer always follows the live model. The average is a separate candidate for deployment.

On the 100-class CIFAR image benchmark, the paper's preactivation 164-layer residual network reaches 79.77% test accuracy with SWA versus 78.49% with conventional stochastic gradient descent (SGD), both within 150 epochs. A prediction ensemble reaches 79.84% at the same training budget and runs multiple networks per prediction. SWA reaches 80.35% when allowed 225 epochs. These comparisons distinguish the benefit observed at the same epoch budget from the benefit of training longer. They do not establish that wide optima invariably generalize better. [Supplied paper, §§3–4 and Table 1](https://arxiv.org/pdf/1803.05407v3)

## What changed

Fast geometric ensembling (FGE) uses a changing learning rate to obtain several high-performing checkpoints from one training trajectory. For each new input it averages their predicted class probabilities. Izmailov et al. ask whether the mean **location of those checkpoints in weight space** can produce similar predictions in one forward pass. They combine a relatively high constant rate or a short decreasing cycle with an equal-weight average, and recalibrate the resulting network. Earlier stochastic approximation work already averaged iterates. The contribution here lies in how to explore and sample the late trajectory of a deep network, the single-model comparison to FGE, and the geometric and empirical analyses. A fixed exponential average gives later weights more influence. Ordinary momentum averages information from gradients and uses it to move the live model; SWA does not feed the averaged weights back into optimization. [Paper, §§2–3](https://arxiv.org/pdf/1803.05407v3) · [FGE](https://proceedings.neurips.cc/paper_files/paper/2018/file/be3087e74e9100d4bc4c6268cdbe8456-Paper.pdf)

| Object | How it participates | What survives deployment |
|---|---|---|
| Live parameters, optimizer momentum and current learning rate | Compute supervised gradients and the next state | The live checkpoint remains available for continuation or comparison |
| Equal-weight mean and integer count | Updated only at selected post-training-step boundaries | Mean parameters |
| Normalization parameters and running statistics | The affine scale and offset enter the weight average. Running moments are estimated on representative training inputs after averaging | Calibrated buffers and mean parameters |
| Multiple-model prediction average, random rays and plane plots | Used to study why a single averaged model might work | The deployed SWA classifier needs none of these |

## How to train and export the model

### Follow the live weights and choose when to capture them

Inputs and primitives. All snapshots have identical architecture, parameter names, shapes, sharing, class order and input preprocessing. A minibatch pairs images $X$ with integer class indices $y$; the live network returns one vector of $K$ logits per image. Here $i$ counts completed parameter updates in the tail, starting at 1. `c` is an integer cycle length in minibatch updates, `S` an integer capture-start epoch, and `k` an integer capture spacing in epochs. `capture` updates only detached floating-point parameters. `live_step` below assumes dense SGD with momentum $\mu$, coupled quadratic regularization $\lambda$, no dampening or Nesterov correction, and carries an existing momentum buffer across a continuous training run. Start momentum at zero only for a fresh optimizer. The code below distinguishes the printed Algorithm 1, the constant-rate capture rule of the narrative, and the released CIFAR program.

```text
LIVE_STEP(live, momentum, X, y, rate, mu, lambda):
    in training mode compute logits = live(X)
    data_loss = mean_i (-log_softmax(logits[i])[y[i]])
    grad = derivative(data_loss, live.parameters)
    for each participating unique parameter p:
        momentum[p] = mu * momentum[p] + grad[p] + lambda * live[p]
        live[p] -= rate * momentum[p]

CAPTURE(A, n, w):
    for each matching unique parameter p:
        if n == 0: A[p] = detached_copy(w[p])
        else: A[p] += (detached(w[p]) - A[p]) / (n + 1)
    return A, n + 1

PAPER_TAIL(w0, momentum, batches, mode, high, low, c, seed_policy, mu, lambda):
    require c >= 1 and high >= low >= 0
    live = copy_model(w0); A = matching_parameter_storage(); n = 0
    if seed_policy == "printed Algorithm 1": A,n = CAPTURE(A,n,w0)
    completed_tail_epochs = 0
    for i, (X,y,is_end_of_epoch) in enumerate(batches, start=1):
        if mode == "Shake-Shake Appendix A.1":
            # Tail begins after 1800 complete host-training epochs.
            phase_epoch = completed_tail_epochs modulo 100
            rate = 0.1 * (1 + cos(pi * (1600 + phase_epoch) / 1800))
            take = is_end_of_epoch and phase_epoch == 99
        else if mode == "decreasing cycle":
            phase = (((i - 1) modulo c) + 1) / c
            rate = (1 - phase)*high + phase*low
            take = (i modulo c == 0)
        else:                                         # constant rate
            rate = high
            take = true if seed_policy == "printed Algorithm 1" else is_end_of_epoch
        LIVE_STEP(live, momentum, X,y,rate,mu,lambda)
        if take: A,n = CAPTURE(A,n,live)
        if is_end_of_epoch: completed_tail_epochs += 1
    return A,n                                         # export only through EXPORT below

RELEASE_RUN(live, momentum, epochs, initial_rate, tail_rate, S, k, mu, lambda):
    require S >= 1, k >= 1, initial_rate > 0, tail_rate >= 0
    A = matching_parameter_storage(); n = 0
    for zero_based_epoch e = 0 .. epochs-1:
        t = e / S
        if t <= 0.5: rate = initial_rate
        else if t <= 0.9: rate = initial_rate + (tail_rate - initial_rate)*(t - 0.5)/0.4
        else: rate = tail_rate
        for X,y in this epoch:
            LIVE_STEP(live,momentum,X,y,rate,mu,lambda)
        if e+1 >= S and (e+1-S) modulo k == 0:
            A,n = CAPTURE(A,n,live)
    return A,n

A,n = selected training procedure with fixed mu, lambda and its matching inputs
predictor = EXPORT(template, A, n, calibration_plan)
if predictor is unavailable: return "no exportable averaged model"
return [first_argmax(predictor(x)) for x in deployment_inputs]  # preserve input order
```

**Why the seed policy is explicit.** Algorithm 1 starts its mean at the pretrained weight and uses $i/c$ as the previous count at each cycle end, so the initial weight gets one vote. With a constant rate it says $c=1$ and its stated iteration is a minibatch. Section 3.2 instead describes averaging the captured networks and collecting at epoch ends for the constant rate. The public program starts its counter at zero, collects after a completed epoch, and gives the first eligible live checkpoint full weight. Its `swa_c_epochs` controls sampling frequency; it does not turn the released constant-rate tail into a sawtooth. For Shake-Shake, Appendix A.1 identifies the 1600–1700 portion of the 1,800-epoch cosine schedule. The portable branch counts fully completed passes before the update, so the last epoch in a cycle uses the cosine at 1699, then captures that epoch’s final update before resetting to 1600. A continuously interpolated within-epoch phase would approach 1700. The published equation and figure do not establish how the original code rounded a fractional pass, and the pinned CIFAR program omits this branch. With captured-only initialization the average of two completed 100-epoch cycles uses the states after tail epochs 100 and 200; the intervening reset does not add a weight. The paper's decreasing cycle jumps back up after the low-rate step. Its discrete formula reaches the low bound exactly; the first step has phase $1/c$, just below the conceptual upper endpoint when high exceeds low. [Paper, Eq. in §3.1 and Algorithm 1](https://arxiv.org/pdf/1803.05407v3) · [Released schedule and caller](https://github.com/timgaripov/swa/blob/411b2fcad59bec60c6c9eb1eb19ab906540e5ea2/train.py#L85-L159)

**Trace.** Start at scalar weight 0. With gradient $-10$ at each update, zero momentum and regularization, upper/lower rates 0.3/0.1, and a two-update cycle, the rates are 0.2, 0.1, 0.2, 0.1. Live weights become 2, 3, 5, 6. The printed algorithm averages $[0,3,6]$ to 3. The captured-only interpretation averages $[3,6]$ to 4.5. With logits $[0,w-4]$ at input 1, they predict different classes after export. The analogous release test has completed epoch weights $[1,3,5,7]$, $S=2,k=2$. It captures 3 and 7, giving 5. One epoch alone gives count zero, and the export guard rejects the uninitialized average. None of these calculations change the live weight used by the next gradient.

### Recalibrate batch normalization before inference

Inputs and primitives. `template` supplies the same architecture, fixed non-normalization buffers, and input/class mapping as training. `A` contains finite averaged parameters and `n` counts captured models. A replayable calibration plan supplies fixed ordered training inputs and batch boundaries (or deterministic regeneration of the same transformed inputs), plus an initial state for every source of randomness in the model forward, including dropout and stochastic depth. Each EXPORT creates a private replay from the beginning. It uses the same numerical implementation and deterministic kernels for comparisons, then restores the caller’s generator states on all exits. The inputs need no labels. This is a portable control for comparing models. The historical script simply iterates over its shuffled training loader in training mode. For two-dimensional batch normalization, channel statistics reduce over images and spatial positions; each channel needs more than one activation for its unbiased batch variance. `forward_train` computes normal batch-normalized activations using the current batch mean and biased variance. It updates running mean and running variance using the supplied momentum and the unbiased within-batch variance. Affine scale and offset stay fixed. A failed calibration leaves the old predictor intact because all writes are to a private copy.

```text
EXPORT(template,A,n,calibration_plan):
    if n == 0 or any averaged parameter is nonfinite: return unavailable
    candidate = copy_model(template)
    install A into matching parameters, preserving ties
    layers = batch-normalization layers that track running mean and variance
    if layers is nonempty:
        put candidate in training mode                         # release also enables dropout if present
        save each layer's ordinary momentum
        for L in layers: L.running_mean = zeros; L.running_variance = ones
        seen = 0
        inside private copy of calibration_plan's initial data and model generator states:
            for inputs in replay(calibration_plan.fixed_batches) without gradients:
                b = number of images in inputs
                if b == 0: continue
                if any normalized channel lacks sufficient entries: return unavailable
                for L in layers: L.momentum = b / (seen+b)
                candidate.forward_train(inputs)                # all stochastic layers use private generators
                seen += b
        if seen == 0: return unavailable
        restore saved momenta
        if any running mean/variance is nonfinite or any variance < 0: return unavailable
    put candidate in evaluation mode
    return candidate
```

If batches of four and two images have channel means 1 and 7, the released update gives a final running mean of $1+(2/6)(7-1)=3$. Weighting both batches equally would give 4. For a second check, pass inputs $[1,3]$ through 50% inverted dropout before a normalization layer. Masks that keep only the first or only the second input give activation means 1 and 3, even at identical weights. Replaying the same mask fixes this difference in two exports whose weights and inputs match. The running variance is a weighted average of *within-batch* estimates; it does not add the between-batch mean term of a pooled dataset variance. A test activation equal to 3 consequently normalizes to zero before the affine transformation when the calibrated mean is 3. If the head's logits are $[0,z]$ for normalized activation $z$, an activation of 3.5 yields class 1 with mean 3 and class 0 with mean 4, assuming unit scale, zero offset and positive variance. Calibration runs one forward over training data without optimizer steps. The released utility leaves its model in training mode and its evaluation caller switches to evaluation mode. The explicit export above packages both actions and rejects missing calibration data. In the training script intermediate calibration only runs on epochs that satisfy both the capture and evaluation conditions; calibrating the final selected weights before export also covers a last capture between evaluations. [Author averaging and calibration utilities](https://github.com/timgaripov/swa/blob/411b2fcad59bec60c6c9eb1eb19ab906540e5ea2/utils.py#L74-L135) · [Batch-normalization estimators](https://docs.pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html)

### Check how closely the average approximates an ensemble

For a fixed input, let $f(w)$ be one class probability, $\bar w$ the mean of the captured weights and $d_j=w_j-\bar w$. The deviations sum to zero. When the prediction is twice differentiable with bounded curvature in their neighborhood, the linear terms in a Taylor expansion about $\bar w$ cancel. The probability difference between the ensemble and the mean-weight model is then of order $\max_j\|d_j\|^2$. This is a local argument about a smooth prediction under consistent model state. Hard class labels can still change near a tie. In the 20-epoch FGE comparison on CIFAR-100, the mean norm of the class-probability difference was 0.079 between the weight average and the prediction ensemble, against 0.126 between successive proposals. The average and ensemble agreed on 95.26% of labels. [Paper, §3.5](https://arxiv.org/pdf/1803.05407v3)

Inputs and primitives. The same $J\ge1$ captured checkpoints enter both alternatives with equal weights. For this controlled comparison, export each member with its own weights and with the same replayable calibration plan used for the weight average. Each export restarts the fixed transformed inputs and model random streams; the resulting buffers belong to that specific model. All members use the same class ordering, evaluation preprocessing and input row identifiers. `softmax` acts on the class axis. `first_argmax` picks the lowest index among equal probabilities.

```text
COMPARE_PREDICTIONS(members, inputs, template, calibration_plan):
    A = empty; n = 0; ready = []
    for member in members:
        one = EXPORT(template, member.parameters, 1, calibration_plan)
        if one unavailable: return unavailable
        append one to ready
        A,n = CAPTURE(A,n,member)
    single = EXPORT(template,A,n,calibration_plan)
    if single unavailable: return unavailable
    for id,x in inputs:
        ensemble = sum(softmax(member(x)) for member in ready) / n
        averaged = softmax(single(x))
        emit id, first_argmax(ensemble), first_argmax(averaged), norm(ensemble-averaged)
```

For a binary classifier with logits $[0,w]$ and captured weights 0 and 2, the single model gives positive-class probability $\sigma(1)\approx0.731$, while the ensemble gives $(\sigma(0)+\sigma(2))/2\approx0.690$. Both choose class 1. An implementation averaging logits before softmax would erase the very difference the comparison is meant to measure on this example. The FGE baseline in Table 1 used 6–12 networks and its own cyclic training recipe; the same-member comparison isolates the aggregation rule.

## What the geometry and experiments establish

Figures 1–3 concern a preactivation residual network trained on CIFAR-100. In Fig. 1, three FGE weights surround a point with lower test error in their affine plane. The middle and right panels compare SGD and SWA from a common branching point after 125 epochs and show different shapes for training loss and test error. Fig. 2 marks the ends of the declining learning-rate cycles with circles; resetting the rate raises the instantaneous model's test error before it declines again. In Fig. 3, only the three black crosses lie on the measured plane by construction. The other dots show perpendicular projections of the trajectory. The contour height under a projected dot need not equal that checkpoint's actual loss.

Fig. 4 uses ten random unit directions from each trained weight on matched directions. The horizontal axis is Euclidean distance, with blue SWA and green SGD curves for test error and regularized training loss, including a magnified near-origin region. The green curves generally rise sooner. Fig. 5 chooses the direction that actually joins the two models. The tests and training losses use separate vertical axes; circles mark SWA, squares mark SGD. Training loss can be lower at SGD even as test error is lower at SWA. These plots describe sections through two relatively nearby solutions in a fixed parameterization. Reparameterizing some rectified-linear networks can change Euclidean flatness while preserving the predictor. [Paper, Figs. 1–5](https://arxiv.org/pdf/1803.05407v3) · [Dinh et al.](https://proceedings.mlr.press/v70/dinh17b.html)

Inputs and primitives for a portable reconstruction. `E(w)` returns two values: sample-mean training cross-entropy plus the specified $L_2$ penalty, and test misclassification rate on fixed examples. For this proposed visualization convention, copy the template, install `w` and recalibrate it on the same fixed ordered training batches via `EXPORT(template,w,1,calibration_plan)` before each evaluation. Reset data and model-forward randomness on each call as specified under EXPORT. If any export fails, the diagnostic returns unavailable and its caller discards the private partial results before plotting. This defines the state of a new plot; the paper does not specify the original buffer handling at every grid point. Flatten named parameters consistently. Let `radii` be nonnegative distances, `distances` signed distances, and `grid` two-dimensional coordinates in an orthonormal basis. `F, M, L` are the first, middle and last selected trajectory vectors. A numerical zero test uses a declared tolerance in the same parameter units.

```text
GEOMETRY(wSWA, wSGD, F, M, L, trajectory, radii, distances, grid):
    start empty private results; E(w) aborts GEOMETRY with unavailable on failed export
    for j = 1 .. 10:
        draw standard Gaussian vector z in parameter space; redraw if norm(z) == 0
        d = z / norm(z)
        for origin in [wSWA,wSGD]:
            for r in radii: save_ray(j, origin, r, E(origin+r*d))
    delta = wSGD-wSWA
    if norm(delta) exceeds tolerance:
        for s in distances: save_line(s, E(wSWA+s*delta/norm(delta)))
    a = M-F
    if norm(a) <= tolerance: return saved rays and any line, no plane
    u = a/norm(a)
    b = L-F-dot(L-F,u)*u
    if norm(b) <= tolerance: return saved rays and any line, no plane
    v = b/norm(b)
    for x,y in grid: save_contour(x,y,E(F+x*u+y*v))
    for id,w in trajectory: save_marker(id,dot(w-F,u),dot(w-F,v))
    return saved rays, any line, contours, markers

collect GEOMETRY results; if unavailable, report failed diagnostic and skip all plots
plot each ray separately against its radius, grouping by origin
plot each available line against signed distance from wSWA
overlay markers by their two coordinates on the corresponding loss or error contour if present
```

If $F=(0,0,0), M=(1,0,0), L=(0,2,0)$, a trajectory weight $(1,1,3)$ produces a marker at $(1,1)$. For a squared-norm test function the grid point has value 2 and the true trajectory point 11. If $L$ instead lies on the first axis, there is no unique plane. Rays still return values. Every additional probe can require a calibration pass plus training/test evaluation under the stated reconstruction; none is necessary for ordinary SWA deployment.

A second interpretation assumes constant-step SGD settles into a stationary Gaussian distribution near one optimum. In high dimension, individual draws can lie away from its center while an average estimates the center. This uses restrictive assumptions on curvature, noise and local dynamics, plus enough exploration for a time average to be informative. Correlated checkpoints can offer far fewer effective samples than their raw count. Classical convex convergence results do not transfer unchanged to neural-network losses. The paper offers both this analogy and empirical measurements; it does not show the Gaussian explanation is necessary for a gain. [Paper, §3.6](https://arxiv.org/pdf/1803.05407v3) · [Mandt et al.](https://arxiv.org/abs/1704.04289)

| Comparison | Observation | What remains conditional |
|---|---|---|
| CIFAR-100, one training budget | VGG-16 72.55% SGD versus 73.91% SWA; Wide ResNet-28-10 80.82% versus 81.46%. Published FGE reaches 74.26% and 82.27%, respectively. | Equal epoch limits include different schedules and averaging. The extra calibration pass and FGE inference have different costs. |
| CIFAR-10, one budget | The preactivation ResNet rises from $95.28\pm0.10$ to $95.56\pm0.11$%; FGE reports 95.45%. Variations for SWA and SGD are standard deviations across three runs. | The observed gap is smaller here. The architecture, label set and data determine the comparison. |
| Full baseline followed by extra cycles | PyramidNet on CIFAR-100 rises from 83.41 to 83.93% at 1.25 budgets and 84.16% at 1.5. Shake-Shake on CIFAR-10 rises from 96.93 to 97.16%, then 97.12%. | Table 1 contains no one-budget SWA result for these models. A longer tail helped PyramidNet; the longer Shake-Shake run did not improve its reported mean. |
| ImageNet, public pretrained models followed by ten more epochs | ResNet-50 76.15→76.97%, ResNet-152 78.31→78.94%, DenseNet-161 77.65→78.44% top-1 accuracy. | These gains include the additional optimization. Table 2 does not show a ten-extra-epoch matched SGD endpoint. |
| Constant training rate from random initialization | Fig. 7 uses rate 0.05 for 300 epochs and starts averaging Wide ResNet at epoch 140. The individual iterates are around 65% accurate, while their final mean gives 81.7%. Appendix Fig. 9 shows a second trajectory, with rate 0.1 and averaging after epoch 200. | The paper favors starting from a conventionally pretrained model for faster, more stable convergence. A poor single checkpoint can still belong to a useful collection. |

In Fig. 6, starting from the same pretrained ResNet, the intermediate constant rate 0.05 improves test error promptly, while the larger rate 0.1 levels off higher. Fig. 8 separately draws the long repeating cosine-tail cycle used for Shake-Shake. None of these curves is a rate prescription for a new model. A decisive comparison saves matched checkpoints from one trajectory, then evaluates its last member, arithmetic weight mean, and probability ensemble after consistent calibration. A second comparison changes the tail schedule while holding the averaging period, updates, architecture, regularization, starting state and tuning allowance fixed. Together they help distinguish sampling, temporal variance reduction, calibration, longer optimization and schedule effects. They cannot identify width as the sole cause. [Paper, Tables 1–2, Figs. 6–9 and Appendix A](https://arxiv.org/pdf/1803.05407v3)

## Adapting the recipe

**Choose the time scale before the rate.** In the main CIFAR recipe the authors first train VGG and the two residual families for roughly three quarters of the conventional budget, then use a constant-rate tail with one capture per epoch. Appendix A gives 0.01 for VGG and Wide ResNet, and 0.01/0.05 for the preactivation ResNet on CIFAR-10/100. The later repository README's Wide ResNet command uses 0.05. Its released schedule uses the capture-start epoch as the time scale for the warm phase and reaches the tail rate before collecting, whereas §3.2 describes stopping the ordinary pretraining schedule early. State which path a run follows. PyramidNet uses a three-epoch declining cycle with bounds 0.05 and 0.001. Shake-Shake repeats the late part of its original cosine schedule over 100-epoch cycles, after a full 1,800-epoch baseline. ImageNet uses one-epoch cycles, upper 0.001 and lower $10^{-5}$. Convert a cycle measured in epochs to its actual minibatch updates; a one-epoch cycle generally contains many updates. [Paper, §4 and Appendix A](https://arxiv.org/pdf/1803.05407v3) · [Pinned README examples](https://github.com/timgaripov/swa/blob/411b2fcad59bec60c6c9eb1eb19ab906540e5ea2/README.md)

**Convert a working training run.** Preserve the live weights, optimizer buffers, current preprocessing and head. Attaching a detached accumulator at an update boundary leaves current predictions and the next gradient unchanged. Switching the learning rate can change the next update even if the gradient is identical. Keep any existing warmup and group multipliers for a first unchanged-host comparison, collect after the model has learned useful representations, and compare with the same trajectory's endpoint. For a second trial, allocate a fixed number of remaining updates to a constant-rate tail, testing rates between the converged and earlier stable rates on held-out validation. If snapshots hardly differ, collect farther apart or test a higher stable rate. If both the calibrated mean and individual validation losses deteriorate persistently, try a smaller tail rate or a shorter collection window. Hold out test data for the final comparison. A changed schedule or a search over start points uses a separate training or validation budget.

**Other architectures and targets.** A transformer with a frozen shared backbone and an aligned task head can average only the changing head parameters. If the whole backbone and its buffers are invariant and all head coordinates match, this gives exactly the same predictor as averaging the full model with the same captures. For head vectors 2 and 6 atop a constant additive base 10, both routes give 14. A shared tensor must receive one update and retain its sharing at export. When an encoder is unfrozen midway, its new trajectory must be represented at all accepted captures, including its identical earlier copies. Neither raw weights from independently permuted hidden units nor different class orders are compatible just because shapes match. In a continual-learning stream with drifting labels, a long uniform average can deliberately restore obsolete behavior. A source-validation-selected interval such as SWAD addresses temporal selection in a different protocol; any transfer gain needs its own test. [SWAD study](swad-2021-domain-generalization.md)

**Cost and recovery.** With $P$ parameters and $J$ captures, averaging costs $O(JP)$ arithmetic and one detached $O(P)$ parameter copy beyond conventional training. There are still a forward, backward and optimizer update per live minibatch. A calibrated export with batch normalization needs a training-data forward pass. Repeated evaluations can repeat this cost. Inference needs one ordinary model and one forward per batch. FGE requires the members' predictions, either resident together or evaluated serially. Save the live parameters and buffers, momentum, average, count, capture/schedule phase and data/random state at a committed update boundary for exact continuation. An inference-only mean cannot recover the live endpoint. The release saves epoch, both networks' state dictionaries, momentum optimizer state and count; exact replay across stochastic augmentation also requires generators and loader state. With mixed precision, use successful optimizer updates for the tail clock and accumulate in adequate precision. Recalibrate after the last change to averaged weights and before exposing the predictor.

### A bounded extension for combining averages of unequal checkpoint groups

Inputs and primitives. This proposed alternative combines two completed summaries of the **same selected trajectory** without storing every checkpoint. Each summary records its parameter mean, capture count and a contiguous range of ordinal capture identifiers, plus a run identifier, parameter layout and seed-counting convention. Captures are numbered consecutively when accepted, rather than on every SGD step. A valid nonempty group contains exactly one contribution per ordinal in its range, has finite parameters and satisfies $n=last-first+1$. Require identical model semantics, nonparameter state policy and run identity. For both merged and sequential models call EXPORT with the same replayable plan, fixed transformed inputs, layer randomness and numerical settings. The inputs are immutable.

```text
MERGE_AND_PREDICT(left, right, inputs, template, calibration_plan):
    require both summaries are valid nonempty groups with the same identities and seed convention
    sort the two summaries by first ordinal into a,b
    if a.last + 1 != b.first: return invalid                 # reject gap or overlap
    total = a.n + b.n
    W = a.mean + (b.mean-a.mean)*(b.n/total)
    if any W is nonfinite: return invalid
    predictor = EXPORT(template,W,total,calibration_plan)
    if predictor unavailable: return invalid
    return [first_argmax(predictor(x)) for x in inputs]
```

For captures $[2,4]$ and $[9]$, group means 3 and 9 with counts 2 and 1 give 5, the full three-member mean. An unweighted mean of group means gives 6. With logits $[0,w-5.5]$, the two methods choose opposite classes. If the ordinal ranges overlap, the function returns without replacing either input or publishing a predictor. This merge costs $O(P)$ once per pair, plus calibration. The archive holds $O(P)$ per retained group. In exact arithmetic identical captures with the same multiplicities guarantee equivalence to a sequential mean. Summaries from separate runs cannot certify the common trajectory, and rounding or different masks drawn by dropout in front of batch normalization can change small margins. Replaying all model and data randomness makes equal weights on an identical computation yield equal buffers; a changed execution path or nondeterministic kernel may prevent exact replay. Reject the optimization if comparison against sequential averaging with the same ordered captures and calibration reveals an unexplained prediction difference. The change saves checkpoint processing or transfer in segmented training; it predicts no accuracy gain over a correct sequential mean.

## Sources, checks and review

Arithmetic traces are analytical. No training, runtime recovery test or new benchmark result was produced.
