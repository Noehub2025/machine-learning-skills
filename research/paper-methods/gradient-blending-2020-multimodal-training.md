# Gradient-Blending: weight supervision by measured generalization and overfitting

## Conclusion and scope

Gradient-Blending is a training method for a model that predicts the same label from several input modalities. Attach a classifier to each modality's encoder and another classifier to their fused features. Estimate how much each isolated training path improves held-out loss and increases the training-to-validation gap. Then train the shared model with a weighted sum of those losses. The weights are training coefficients, not prediction-mixture coefficients. The fused classifier supplies the deployed prediction.

The useful contribution is a way to choose auxiliary supervision from held-out behavior. In the paper's Kinetics audio-video experiment, offline Gradient-Blending reaches 74.7% video top-1 accuracy, versus 72.6% for the visual model; online re-estimation reaches 75.8%. These are published results under the stated data, backbones and evaluation, not a guarantee that adding a modality improves a new application. The theory minimizes an idealized local ratio under restrictive assumptions; the implemented finite-window estimate does not certify each optimizer update. [S1, §§2-3, Table 2]

This study reconstructs the supplied 16-page arXiv v5 paper, including Appendices A-G, the separately published supplement, and the official Caffe2 release. It teaches classification, multi-label prediction, offline and online weight estimation, deployment, a conversion from an existing visual model, and two bounded engineering improvements. It does not train a model, execute the released method, install a skill, or establish new measured performance.

## Method coverage

| Component | What changes and who contributes it | Treatment here |
|---|---|---|
| Separate encoders, feature concatenation, auxiliary classifiers | Inherited network operations, assembled for the paper's training question | Forward pass and gradient ownership are explicit |
| Overfitting-to-generalization ratio | Paper's diagnostic and local optimization criterion | Derivation, assumptions, signed quantities, finite-window estimate |
| Loss weights proportional to generalization gain divided by squared excess fitting | Paper's principal learning contribution | Probe isolation, numerical policy, normalization and caller |
| Offline and online schedules | Paper's training procedures | Both complete through final model and prediction |
| Small-data weight estimation | Paper's cost reduction experiment | Published scope and proposed selection procedure |
| Multi-label subsampling | Supporting benchmark construction in Appendix E | Explicit optional sampler with original-object identifiers |
| Mid-level fusion and channel/attention gates | Comparison architectures using inherited fusion and attention operations | Explain what comparisons test; they are not required parts of Gradient-Blending and are not reimplemented |
| Correlated-error extension | Mathematical direction already present in Appendix C | Correct matrix derivation and proposed finite-data implementation, with its limits |

This grouping keeps the head construction, probe measurement, weight computation, shared training, and prediction together. Copying only the weight formula would omit most of the implementation decisions that determine its meaning.

## Construction and development

### Start from the actual predecessor

A naive late-fusion model computes one feature vector per modality, concatenates them, and optimizes one classification loss. A model with independently trained modality classifiers instead fits each encoder separately; combining their predictions cannot learn new cross-modal interactions inside the encoders. Adding equal-weight auxiliary classifiers is a closer architectural control: it has the same extra supervision paths as Gradient-Blending but no held-out criterion for their strengths. These are distinct comparisons. [S1, Eqs. 1-2, Figure 2, Table 5]

Gradient-Blending retains the fused path and adds a label loss at every unimodal representation. The visual encoder consequently receives gradients from both its visual classifier and the fused classifier. Its auxiliary loss does not train the audio encoder. The fused loss trains both encoders and the fusion classifier. Equal weights change the objective; learned weights change it again. This is more than assigning an independent learning rate to each encoder, because the method changes the directions and the training of the heads as well as the encoder update magnitudes.

### What the ratio measures

Use the same unweighted measurement loss before and after a probe. For head $i$, define training loss $T_i^0,T_i^1$ and held-out loss $V_i^0,V_i^1$. Lower is better. The measured gain and excess fitting are

$$
G_i=V_i^0-V_i^1,\qquad
D_i=(V_i^1-T_i^1)-(V_i^0-T_i^0)
    =(T_i^0-T_i^1)-G_i.
$$

Here $D_i$ is a change in the gap, not its final magnitude. A positive $D_i$ means that fitting the training set improved more than fitting held-out examples. A negative $D_i$ means the gap shrank. The diagnostic ratio is $|D_i/G_i|$ when $G_i\ne0$. The proposed weight direction is

$$
q_i=\frac{G_i}{D_i^2},\qquad
w_i=\frac{q_i}{\sum_jq_j}.
$$

Do not replace the numerator with $|G_i|$. A probe that worsens held-out loss has a negative gain even though its absolute ratio can look small. Squaring $D_i$ also means that equal-magnitude gap growth and shrinkage receive the same denominator. The formula does not mean that the largest train-validation gap gets the smallest weight. [S1, Eq. 3, Algorithm 1, Appendices B-C]

For the idealized derivation, let $v_i$ be a candidate gradient direction, $g_i=\langle\nabla L^*,v_i\rangle$, and $e_i=\langle\nabla L^T-\nabla L^*,v_i\rangle$. The target loss $L^*$ is hypothetical; it is not directly observed. With positive descent convention $\theta^+=\theta-\eta\sum_iw_iv_i$, the gain is approximately $\eta g^\top w$ and excess fitting approximately $\eta e^\top w$. If $g$ is treated as fixed and $Q=\mathbb E[ee^\top]$, the expected squared ratio becomes

$$
\frac{w^\top Qw}{(g^\top w)^2}.
$$

For diagonal positive $Q$, minimizing the numerator under $g^\top w=1$ gives $w\propto Q^{-1}g$, hence $w_i\propto g_i/\mathbb E[e_i^2]$. This is a second moment, not necessarily a centered variance. Rescale to sum one only when the sum is nonzero and the desired descent orientation remains valid. The unconstrained result permits negative weights. A finite probe's $D_i^2$ is only a proxy for the expected squared local quantity. The theory assumes negligible cross terms, a usable generalization direction, and a local approximation. It does not prove that an accuracy-based, multi-epoch estimate with momentum or adaptive updates is optimal. [S1, Proposition 1; Appendix C, Eqs. 12-19]

### Resolve source inconsistencies before implementation

The supplied manuscript contains several consequential notation mismatches. Figure 3 labels generalization as later minus earlier validation loss, while Eq. 3 and the supplement's gain definition use earlier minus later. This study uses positive improvement $G_i=V_i^0-V_i^1$. The absolute diagnostic hides that sign mismatch; the weight numerator does not.

Equation 6 prints a normalizer with a factor of two inconsistent with its numerator and the stated sum-one constraint. Appendix C's stationary condition is linear in $g_i$, but a following expression inserts an extra square; its correlated formula also uses the wrong free index in the inner product. The derivation above follows the objective and stationary condition, then normalizes the actual weight vector by its sum. This is an algebraic reconciliation, not evidence about which unpublished estimator the authors ran.

Algorithms 2-3 write $k$ weights although Algorithm 1 and Eq. 7 require $k+1$, including the joint head. Algorithm 3 also passes the endpoint $N_i+n$ where Algorithm 1 defines a duration. The reconstruction always uses all heads and a duration of $n$ additional epochs, clipped to the remaining budget. A second segment starting at epoch 10 and ending at 15 probes for 5 epochs, not 15. [S1, pp. 3-4, 12-13; S2, §3]

## What the diagrams establish

The architecture and result figures were rendered and visually inspected, not inferred from extracted captions.

| Visual evidence | Reading and supported conclusion | What it does not establish |
|---|---|---|
| Figure 2, supplied p. 3 | Two encoder feature paths join at a concatenation. Panel c has three classifiers, including one joint classifier. Auxiliary and joint losses share the encoders. | Three separate encoders per modality or three prediction mixtures at deployment |
| Figure 3, p. 3 | Training and validation loss curves define two checkpoint gaps; a gap difference and a validation-loss difference drive the ratio. | A rule based only on the final gap; the sign annotation is inconsistent as noted above |
| Figures 4-5, p. 6 | Training/validation error curves and stacked head weights use epoch on the horizontal axis. Visual, audio, and fused weights vary sharply at some boundaries. The comparison panel starts both alternatives from the same Gradient-Blending checkpoint. | Independent full-trajectory controls, all possible tasks, or a proof of a theorem from finitely many points |
| Figure 6, p. 7; Figures 10-12, p. 16 | Class-specific bars separate visual, audio and joint outcomes. Some classes improve while others fall. Audio relevance is a plausible explanation for selected examples. | A pre-specified causal test or universal protection of every class |
| Figure 7, p. 11; supplement Figure 1 | Weights remain broadly similar for 25%, 50%, 75% and all of the Kinetics training data in this setup. | Constant estimates at arbitrary sample sizes, rare-class coverage, or measured end-to-end wall-clock savings |
| Figure 8, p. 14; supplement Figure 2 | Non-local gate routes visual queries to keys/values built from fused features, then adds a residual path. | The topology of Gradient-Blending itself; this is a comparison architecture |
| Figure 9, p. 15 | Three iteration budgets change both fitting and validation curves. Shortened training can underfit. | A complete comparison against every modern stopping or regularization strategy |

## Evidence and possible causes

### Preserve the experimental conditions

The main ablation uses 50-layer visual ResNet3D and audio ResNet backbones, aligned video and log-Mel audio, 16-frame $224\times224$ visual inputs and $100\times40$ audio arrays. Fusion uses two fully connected layers with rectified linear unit activations, then a classifier. The authors reserve 8% of training data for weight estimation on Kinetics and mini-Sports, and 13% on mini-AudioSet. The official Kinetics validation split is used as the reported test set; it is not the internal weight-estimation holdout. Main ablation prediction averages ten uniformly sampled clips with center crops. [S1, §3.1]

| Published comparison | Result | Useful interpretation |
|---|---|---|
| Kinetics audio + RGB, Table 2 | Visual 72.6%; offline 74.7%; online 75.8% video top-1 | Both schedules improve this setup; online adds 1.1 percentage points over offline |
| Four modality combinations, Table 4 | Offline beats the best unimodal model in all four; audio + optical flow rises from 62.1% best unimodal to 66.3% | More than two modalities are supported; the useful weight is task-dependent |
| Kinetics equal auxiliary loss, Table 5 | Equal auxiliary 70.8%, Gradient-Blending 74.7% | The presence of extra heads alone does not explain this comparison |
| mini-Sports, Table 5 | Visual 62.7%, Gradient-Blending 62.8% | Large improvement over naive fusion does not imply a large gain over the best single modality |
| mini-AudioSet, Table 5 | Mean average precision: equal auxiliary 37.7%, Gradient-Blending 37.8%; mean area under the receiver operating characteristic curve: 92.3% versus 92.2% | The method does not win every metric; near-equal weights leave little difference from equal auxiliary supervision |
| Full AudioSet, Table 7 | Naive audio-video 0.402 and Gradient-Blending 0.418 mean average precision | Joint training can already beat unimodal training and still improve |
| Kinetics larger ip-CSN-152 backbone, Table 6 | From scratch: visual 77.8%, Gradient-Blending 79.1%; with visual IG-65M pretraining: 82.5% and 83.3% | Retains benefit under those larger architectures; pretraining comparisons include additional audio pretraining |

Table 2 reports naive fusion at 71.7%, whereas Table 4 reports 71.4% for the audio-RGB combination. Do not silently combine these into one exact baseline delta. Table 9 reports three-initialization summaries and calls the quantities after the plus/minus sign “variances”; it does not establish that they are standard deviations or confidence intervals. Historical leaderboard positions are also internally inconsistent between Table 8's caption and surrounding prose, so this study uses the task-specific measurements rather than a rank claim. [S1, Tables 2, 4, 8-9]

### Explanation, alternatives, and discriminating comparisons

Higher training accuracy with lower held-out accuracy supports the paper's overfitting diagnosis for the tested naive models. It does not uniquely isolate increased parameter count as the cause. Mid-level fusion reduces parameter count and changes information exchange at the same time. Auxiliary heads change regularization, gradient directions and learning speed together. Weight probing also adds training and held-out selection effort. A useful reproduction compares the same architecture and splits with fused-only loss, equal auxiliary losses, estimated weights, and a similarly budgeted fixed-weight search. Compare at both equal final-model updates and equal total training work; those answer different investment questions. [S1, Figure 1, Tables 1 and 5; deductions from the training procedure]

The paper's local comparison in Figure 5 is stronger than comparing unrelated random initializations: both continuations start at the same checkpoint, and classifiers are fitted with fixed backbones to compare representation quality. It remains a finite experiment along a selected trajectory. The phrase “empirically proving proposition 1” overstates what that plot can establish.

There are competing mechanisms. A low joint classification loss can reduce the incentive to learn a difficult modality, even if the joint model improves overall. Later work evaluates frozen encoders with new linear classifiers and finds that Gradient-Blending can still learn weaker unimodal features than separate training. Du et al.'s Table 1 gives, for example, VGG-Sound visual-encoder top-1 of 17.69% for Gradient-Blending versus 23.17% for unimodal training. That later protocol is evidence of a remaining failure mode, not a matched explanation of the 2020 Kinetics gain. Its Uni-Modal Teacher method adds feature supervision from separately trained, frozen teachers; its ensemble alternative combines independent predictions. [S5, §§3.1-3.3, Table 1]

Two other nearby methods answer different questions. GradNorm adjusts loss weights toward target gradient norms based on relative training-loss progress, using a shared parameter subset. It does not directly measure held-out gap growth, and disjoint modality trunks complicate the choice of a common subset. On-the-fly Gradient Modulation with Generalization Enhancement (OGM-GE) uses training-batch modality scores to attenuate the stronger encoder's gradient and add noise. It avoids Gradient-Blending's separate probes, but its scores are not estimates of generalization gain. These are useful cost and mechanism controls, not interchangeable implementations. [S3, §3; S4, §§3.1-3.3]

## Implement the method

### Inputs, state, and explicit conventions

There are $k\ge2$ aligned modalities and $H=k+1$ heads, indexed $1,\ldots,k,J$ with $J=H$ for the joint head. A training row has a stable object identifier, all modality inputs, and one shared target. Single-label targets are integers in $1,\ldots,C$; multi-label targets are binary vectors of length $C$. Measurement and prediction iterate unique object identifiers. Each deterministic view explicitly has a batch dimension of size one; measurement wraps its object's target into that same batch dimension. Missing modalities and unknown labels are outside this base path. Do not encode an unknown label as zero or silently substitute an absent modality.

Encoder $E_i$ returns $h_i\in\mathbb R^{B\times d_i}$. Auxiliary logits have shape $B\times C$; the fused head consumes the feature-axis concatenation of all $h_i$. The supplied architecture has equal $d_i=d$ and joint hidden width $d$. Different widths are a portable extension because concatenation has width $\sum_i d_i$. Encoders are standard differentiable modules, including their selected pooling; they are not method-specific hidden operations. The release uses visual average pooling and audio max pooling, so replacing both by average pooling changes the host architecture. [S1, Appendix F.1; S6, `create_av_resnet`]

Persistent state consists of model parameters, normalization buffers, optimizer momentum, absolute update/epoch counters, data-order and augmentation random-generator states, current weights, segment boundary, split identifiers, and the measurement configuration. Probes own private copies. Validation never updates parameters or normalization buffers. The estimator is not differentiated through; weights are constants during a training segment.

The original sources leave optimizer inheritance for probes, nonpositive gains, zero denominators and several initialization details unspecified. The following portable policy makes these choices explicit: probes copy parameters and normalization buffers from the boundary, start with zero momentum, and follow the schedule at the current absolute epoch. Main training preserves its own momentum. All heads use the same loss units. Positive gains are retained, a positive squared-denominator floor is applied, and the previous valid weight vector is kept if no positive gain remains. This conservative policy is an engineering addition, not the unconstrained theorem. A fresh run starts with uniform previous weights. Single-label cross-entropy is averaged over examples; multi-label binary cross-entropy is averaged over examples and classes. The latter convention is portable, not a claim about undocumented Caffe2 reduction defaults.

The pseudocode computes and stores blending weights in binary64 precision. Every weight-sum check uses the same tolerance $\tau_w=64H\epsilon_{64}$, where $\epsilon_{64}=2^{-52}$ is binary64 machine epsilon. This is a portable numerical policy, not a paper hyperparameter; it accepts roundoff without silently accepting an unnormalized vector. The pseudocode uses ordinary matrix multiplication, stable `logsumexp`, `softplus`, `softmax`, `sigmoid`, automatic differentiation, and seeded random draws as standard primitives. All arrays use the head order above. An epoch means one traversal of the chosen training subset, including its final nonempty partial batch. Measurements use fixed deterministic views for every object at both endpoints. The arithmetic below uses a common global example mean; a distributed implementation must sum loss numerators and counts, not average unequal worker means.

### Forward pass, loss, and one complete update

`M` contains encoders `E[1:k]`, auxiliary affine maps `U[1:k]`, and joint affine maps `F1,F2,F3`. Rectified linear units act elementwise. Joint dropout is disabled in this reconstruction to keep the architecture fixed. `active` is a set of requested heads; only required encoders execute, exactly once per forward call. Train mode updates their normalization buffers; evaluation mode reads those buffers without changing them. `decay_set` is an explicit caller-supplied subset of trainable parameter names; the portable default contains matrix/kernel weights and excludes biases and normalization parameters. The source's generic decay setup is not asserted to use that partition.

```text
FORWARD(M, X, active, mode):
    needed = {1, ..., k} if J in active else active
    for i in needed in ascending order:
        if i in M.frozen_encoders:
            h[i] = detach(E[i](X[i], eval))      # fixed parameters AND normalization buffers
        else:
            h[i] = E[i](X[i], mode)             # B by d_i; keep graph in train mode
    z = empty map
    for i in active excluding J:
        z[i] = h[i] @ U[i].W + U[i].b           # B by C
    if J in active:
        hcat = concatenate(h[1], ..., h[k], axis=features)
        a1 = ReLU(hcat @ F1.W + F1.b)
        a2 = ReLU(a1 @ F2.W + F2.b)
        z[J] = a2 @ F3.W + F3.b
    return z

ROW_LOSS(z, y, task):                         # returns length B, never a head sum
    if task == single_label:
        return logsumexp(z, axis=classes) - z[row, y[row]]
    if task == multi_label:
        return mean(softplus(z) - y * z, axis=classes)
    fail("unknown target type")

UPDATE(S, batch, w, eta, mu, lambda, task, decay_set, rate_multiplier):
    require finite eta >= 0, 0 <= mu < 1, lambda >= 0
    require length(w) == H and finite w >= 0 and abs(sum(w) - 1) <= tau_w
    require every rate_multiplier entry is finite and nonnegative
    require rate_multiplier covers every trainable parameter name
    active = {i : w[i] > 0}
    saved_buffers = copy(S.M.normalization_buffers)
    z = FORWARD(S.M, batch.X, active, train)
    L = 0
    for i in active:
        L = L + w[i] * mean(ROW_LOSS(z[i], batch.y, task), axis=examples)
    grads = differentiate(L, parameters_on_executed_paths)
    if L or any grads or updated normalization buffers are nonfinite:
        restore S.M.normalization_buffers from saved_buffers
        return FAILURE                             # no parameter/momentum/counter commit
    next_theta = copy(S.M.parameters)
    next_velocity = copy(S.velocity)
    for p in parameters_on_executed_paths:
        g = grads[p]
        if p in decay_set: g = g + lambda * S.M.parameters[p]
        next_velocity[p] = mu * S.velocity[p] + g
        next_theta[p] = S.M.parameters[p] - eta * rate_multiplier[p] * next_velocity[p]
    if next_theta or next_velocity contains nonfinite values:
        restore S.M.normalization_buffers from saved_buffers
        return FAILURE
    S.M.parameters = next_theta
    S.velocity = next_velocity
    S.update = S.update + 1
    return {state: S}
```

This is classical momentum stochastic gradient descent (SGD), chosen for a transparent portable implementation. The inspected release uses Nesterov momentum with coefficient 0.9, so its exact update trajectory differs. The portable default sets every parameter's `rate_multiplier` to one and `frozen_encoders` to an empty set; the conversion experiment below can assign different fixed multipliers to retained encoders and new heads. Selecting another optimizer changes `UPDATE`, its state and the empirical result; it does not change the loss-gradient identity. An inactive head's private parameters, momentum and decay are untouched here. An encoder can still update through the joint path when its auxiliary weight is zero. Frozen encoders run in evaluation mode and their features are detached, so they have no parameters on the executed gradient paths. Freezing therefore excludes their gradient, optimizer state and decay as well as buffer writes; setting a rate to zero alone does not do this.

For the visual encoder, the gradient is $w_v\nabla_{\theta_v}L_v+w_J\nabla_{\theta_v}L_J$. With auxiliary gradient 2, joint gradient 3, and weights $(w_v,w_a,w_J)=(0.6,0.1,0.3)$, its data gradient is 2.1. With zero momentum, no decay, learning rate 0.1 and scalar parameter 1, the next parameter is 0.79. Scaling the joint gradient by the visual weight would instead give 1.8 and a parameter of 0.82; that is a different algorithm. Two independent backward calls are equivalent to one weighted backward call only if they use the same forward graph, coefficients, reductions and accumulation, with no intermediate optimizer or normalization update.

### Measure a probe and compute weights

`Tfit` is the fitting set; `Tmeasure` is a fixed nonempty subset of it; `Vweight` is a nonempty disjoint held-out set. Their immutable manifests and deterministic measurement views travel with the run. `EVAL_MEAN` returns an average of per-view losses within each object, then a mean across objects. It does not compute a loss of averaged probabilities. The main task metric can still use aggregated predictions at deployment. `schedule(epoch, batch_index)` is a frozen learning-rate schedule; it does not restart at each probe or segment.

```text
EVAL_MEAN(M, D, head, task, measure_views):
    require D nonempty
    total = 0
    count = 0
    for object in D in fixed identifier order:
        losses = []
        for X in measure_views[object.id]:          # fixed, aligned, nonempty views
            z = FORWARD(M, X, {head}, eval)[head]   # no gradients or buffer writes
            y_batch = add_batch_axis(object.y)      # [1] for single label, [1,C] for multi-label
            losses.append(ROW_LOSS(z, y_batch, task)[1])
        total = total + sum(losses) / length(losses)
        count = count + 1
    return total / count

FIT_SEGMENT(S, Tfit, w, start_epoch, duration, schedule, optimizer, task):
    require duration positive integer and Tfit nonempty
    for epoch in start_epoch .. start_epoch + duration - 1:
        batches = seeded_shuffled_batches(Tfit, S.data_rng, optimizer.batch_size)
        for batch_index, raw_batch in batches:
            batch = aligned_augmentation(raw_batch, S.augmentation_rng)
            result = UPDATE(S, batch, w, schedule(epoch, batch_index),
                            optimizer.mu, optimizer.lambda, task, optimizer.decay_set,
                            optimizer.rate_multiplier)
            if result is FAILURE: return FAILURE
            S = result.state
        S.epoch = epoch + 1
    return S

PROBE_DELTAS(boundary, start_epoch, duration, probe_seed,
             Tfit, Tmeasure, Vweight, measure_views, schedule, optimizer, task):
    probe_updates = 0
    for i in 1 .. H:
        P = independent_copy(boundary)            # no arrays alias boundary or other probes
        P.velocity = zeros_like(P.M.parameters)   # deliberate probe-state policy
        P.data_rng, P.augmentation_rng = seeded_generators(probe_seed)
        Ti0 = EVAL_MEAN(P.M, Tmeasure, i, task, measure_views)
        Vi0 = EVAL_MEAN(P.M, Vweight, i, task, measure_views)
        if Ti0 or Vi0 is nonfinite: return FAILURE  # reject before fitting depends on these values
        single = zeros(H); single[i] = 1
        before = P.update
        P = FIT_SEGMENT(P, Tfit, single, start_epoch, duration, schedule, optimizer, task)
        if P is FAILURE: return FAILURE
        probe_updates = probe_updates + (P.update - before)
        Ti1 = EVAL_MEAN(P.M, Tmeasure, i, task, measure_views)
        Vi1 = EVAL_MEAN(P.M, Vweight, i, task, measure_views)
        if any of [Ti0, Vi0, Ti1, Vi1] is nonfinite: return FAILURE
        G[i] = Vi0 - Vi1
        D[i] = (Vi1 - Ti1) - (Vi0 - Ti0)
        discard P                               # main model and its optimizer survive unchanged
    return {G: G, D: D, updates: probe_updates}

SAFE_WEIGHTS(G, D, previous, delta):
    require finite delta > 0                     # same loss units as D
    require length(previous) == H and finite previous >= 0 and abs(sum(previous) - 1) <= tau_w
    if any G or D is nonfinite: return previous, "invalid estimate"
    positive = {i : G[i] > 0}
    if positive is empty: return previous, "no usable positive gain"
    logq = [-infinity, ..., -infinity]
    for i in positive:
        logq[i] = log(G[i]) - 2 * log(max(abs(D[i]), delta))
    if any logq[positive] is nonfinite: return previous, "invalid estimate"
    offset = max(logq[positive])
    for i in 1 .. H:
        scaled[i] = exp(logq[i] - offset)          # zero for nonpositive gains; at least one is one
    total = sum(scaled)
    if total is nonfinite or total <= 0: return previous, "invalid estimate"
    w = scaled / total
    return w, "estimated"
```

The paper also reports using classification accuracy for measurement. For that variant, replace `EVAL_MEAN` in every before/after probe call with `EVAL_CLASS_ERROR` below, while keeping cross-entropy in `UPDATE`. This is an explicit measurement binding, like the forward binding in the later conversion. It supports single-label classification only; no multi-label accuracy convention is inferred. Positive gain then equals the increase in held-out accuracy, and excess fitting equals the increase in training accuracy minus that held-out increase. Error units and the denominator floor must be consistent across all heads and endpoints.

```text
EVAL_CLASS_ERROR(M, D, head, task, measure_views):
    require task == single_label and D nonempty
    total_error = 0
    for object in D in fixed identifier order:
        mistakes = 0
        require length(measure_views[object.id]) > 0
        for X in measure_views[object.id]:           # batch of one, same fixed views at both endpoints
            z = FORWARD(M, X, {head}, eval)[head][1]
            if z contains nonfinite values: return NaN  # probe caller rejects before dependent fitting
            predicted = smallest_class_index_among_maxima(z)
            mistakes = mistakes + (1 if predicted != object.y else 0)
        total_error = total_error + mistakes / length(measure_views[object.id])
    return total_error / length(D)
```

`seeded_shuffled_batches` is ordinary sampling without replacement per epoch; `aligned_augmentation` preserves row identity and temporal correspondence while applying the caller's host-model augmentation. Neither draws labels from the holdout. A one-hot probe runs one encoder plus its auxiliary head, or all encoders plus the joint head. It must not continue a previously trained probe or estimate all heads from a jointly trained continuation: those produce different counterfactual measurements. The all-head model can remain in the copy for naming and initialization, but unused paths neither execute nor update.

An illustrative two-modality probe yields $(G_v,D_v)=(0.10,0.10)$, $(G_a,D_a)=(0.02,0.20)$, and $(G_J,D_J)=(0.08,0.20)$. With a floor smaller than 0.10, raw scores are $(10,0.5,2)$ and weights $(0.80,0.04,0.16)$. The main model then uses those coefficients in `UPDATE`; none of the probe parameters are imported. If the audio gain becomes $-0.02$, the portable policy assigns zero audio auxiliary weight, while the joint path still trains the audio encoder. If all gains are nonpositive, it keeps `previous`; this does not establish that continued training is useful. It returns an explicit diagnostic so a caller can investigate the schedule or stop a separately specified run.

The denominator floor controls a real instability. With $G=0.01$ and $D=0$, the unguarded expression divides by zero. A conditional starting procedure is to repeat endpoint measurements on a few fixed grouped resamples and use a small positive loss-unit scale comparable to the observed variation in gap differences. Keep the chosen scale fixed within an estimate and record it. Sweep it only on tuning data; sensitivity of the winning head to that scale is evidence that the estimate is unreliable. Do not treat an arbitrary universal machine epsilon as a statistical uncertainty estimate.

### Offline and online callers, checkpointing, and deployment

Initialization is either the same architecture's loaded checkpoint or seeded host-model initialization for all encoders and heads, with normalization buffers initialized by that host. New affine heads use independent seeded Xavier weights and zero biases in this portable reconstruction. Main momentum starts at zero for a fresh run. All training configurations, head order and splits are fixed before probing. `initialize` below performs exactly those operations; it does not train a network. An already complete segment is never replayed after resume.

```text
CHECK_STATE(S, N):
    require integer 0 <= S.epoch <= N and integer S.update >= 0
    require S.phase in {"needs_weights", "main_segment"}
    require length(S.w) == H and finite S.w >= 0 and abs(sum(S.w) - 1) <= tau_w
    require keys(S.velocity) == keys(S.M.parameters)
    for p in S.M.parameters:
        require S.M.parameters[p] and S.velocity[p] have equal shapes and finite entries
    require all numeric normalization-buffer entries are finite
    if S.phase == "main_segment":
        require integer S.epoch < S.segment_end <= N
    return VALID

TRAIN_GBLEND(initial_model, N, mode, Tfit, Tmeasure, Vweight, measure_views,
             schedule, optimizer, task, delta, seed):
    require positive integer N
    S = initialize(initial_model, seed)            # loaded or seeded model; velocity=0
    S.epoch = 0; S.update = 0; S.w = [1/H, ..., 1/H]
    S.phase = "needs_weights"
    return CONTINUE_GBLEND(S, N, mode, Tfit, Tmeasure, Vweight, measure_views,
                          schedule, optimizer, task, delta, seed)

CONTINUE_GBLEND(S, N, mode, Tfit, Tmeasure, Vweight, measure_views,
               schedule, optimizer, task, delta, seed):
    CHECK_STATE(S, N)
    require S.phase == "needs_weights"              # this entry never initializes model or momentum
    while S.epoch < N:
        start = S.epoch
        if mode == offline: duration = N - start
        else if mode == online:
            duration = min(10 if start == 0 else 5, N - start)
        else: fail("unknown schedule mode")
        boundary = independent_copy(S)
        result = PROBE_DELTAS(boundary, start, duration, seed + start,
                              Tfit, Tmeasure, Vweight, measure_views,
                              schedule, optimizer, task)
        if result is FAILURE:
            return {ok: false, checkpoint: boundary, reason: "probe failed"}
        S.w, diagnostic = SAFE_WEIGHTS(result.G, result.D, S.w, delta)
        S.phase = "main_segment"; S.segment_end = start + duration
        main_start = independent_copy(S)
        save_complete_checkpoint(main_start, N, mode, Tfit, Tmeasure, Vweight,
                                 measure_views, schedule, optimizer, task, delta, seed, diagnostic)
        next_state = FIT_SEGMENT(S, Tfit, S.w, start, duration, schedule, optimizer, task)
        if next_state is FAILURE:
            return {ok: false, checkpoint: main_start, reason: "main segment failed"}
        S = next_state; S.phase = "needs_weights"
        save_complete_checkpoint(S, N, mode, Tfit, Tmeasure, Vweight,
                                 measure_views, schedule, optimizer, task, delta, seed, diagnostic)
    return {ok: true, model: S.M, state: S}

RESUME_GBLEND(checkpoint_path, expected_configuration):
    saved = deserialize_complete_checkpoint(checkpoint_path)
    require saved.configuration == expected_configuration
    # The configuration contains exact data/view manifests, model schema/forward binding,
    # loss reduction, N, mode, schedule, optimizer groups, delta, and random-seed policy.
    S = saved.state
    N, mode, Tfit, Tmeasure, Vweight, measure_views, schedule, optimizer, task, delta, seed =
        saved.restored_arguments                  # restore/resolve the same immutable inputs
    require current_input_manifests == saved.configuration.input_manifests
    require shapes_and_names(S.M) == saved.configuration.model_schema
    CHECK_STATE(S, N)                              # validate parameters and derived state before use
    if S.epoch == N:
        return {ok: true, model: S.M, state: S}
    if S.phase == "main_segment":
        main_start = independent_copy(S)           # retain same recovery point on another failure
        next_state = FIT_SEGMENT(S, Tfit, S.w, S.epoch, S.segment_end - S.epoch,
                                 schedule, optimizer, task)
        if next_state is FAILURE:
            return {ok: false, checkpoint: main_start, reason: "resumed segment failed"}
        S = next_state; S.phase = "needs_weights"
        save_complete_checkpoint(S, N, mode, Tfit, Tmeasure, Vweight,
                                 measure_views, schedule, optimizer, task, delta, seed, "resumed")
    return CONTINUE_GBLEND(S, N, mode, Tfit, Tmeasure, Vweight, measure_views,
                          schedule, optimizer, task, delta, seed)

PREDICT(M, objects, task, thresholds):
    outputs = empty map
    for object in objects:
        require all k modalities available and aligned and object.id not in outputs
        views = deterministic_aligned_test_views(object)  # 10 center-crop clips for main ablation
        require length(views) > 0
        total = zeros(C)
        for X in views:
            z = FORWARD(M, X, {J}, eval)[J][1]
            require z finite
            if task == single_label: total = total + softmax(z)
            else: total = total + sigmoid(z)
        p = total / length(views)
        if task == single_label:
            label = smallest_class_index_among_maxima(p)
            outputs[object.id] = {probabilities: p, label: label}
        else:
            require thresholds has C entries, chosen without test labels
            labels = {c : p[c] >= thresholds[c]}
            outputs[object.id] = {scores: p, labels: labels}
    return outputs

FRESH_TRAIN_AND_PREDICT(initial_model, data, config):
    result = TRAIN_GBLEND(initial_model, config.N, config.mode, data.Tfit, data.Tmeasure,
                         data.Vweight, data.measure_views, config.schedule,
                         config.optimizer, data.task, config.delta, config.seed)
    if not result.ok: return result
    return {ok: true, predictions: PREDICT(result.model, data.test_objects,
                                          data.task, config.thresholds)}
```

`save_complete_checkpoint` is ordinary serialization of the complete state plus all listed arguments and their immutable configuration/manifest identifiers; it stores the model's forward binding and expected parameter schema as well. `deserialize_complete_checkpoint` restores that record and resolves the same input manifests. `current_input_manifests` denotes the freshly verified identifiers of those resolved inputs; `shapes_and_names` is the standard model-schema inspection, not a learning operation. A mismatch is rejected before any fitting. Main checkpoints and temporary probe checkpoints have distinct names. An ordinary fresh caller checks the tagged training result: on success it passes `result.model` to `PREDICT`; on failure it returns `result.checkpoint` and the diagnostic without making predictions.

This design saves at segment boundaries only. A failure inside a segment resumes from its saved start and repeats that segment's main updates, without rerunning its successful probes. A checkpoint at epoch 10 with phase `main_segment` and endpoint 12 runs the two saved epochs, switches to `needs_weights`, then returns the completed model. A second failure still returns the original epoch-10 state, including its generators. A checkpoint at epoch 10 with `needs_weights` enters estimation instead. A completed checkpoint returns without training. Saving only model weights loses both the counterfactual starting point and the main optimizer trajectory; partial, mismatched or nonfinite state is not a valid resume input. `expected_configuration` also includes whether loss or classification error was bound for measurement, so recovery cannot silently change that choice.

The first 10-epoch segment followed by 5-epoch segments is the published online setting, not a universal optimum. Offline uses one estimate from initialization over the full chosen horizon, then trains the original model for that horizon. The sources do not specify whether the estimation holdout was later added back to every final training run. This reconstruction leaves it out; adding it back is a different fitting population and must be recorded.

For two test views with class probabilities $(0.9,0.1)$ and $(0.2,0.8)$, the final prediction is $(0.55,0.45)$ and class 1, attached to the original object identifier. The loss weights never enter this average. For multi-label scores $(0.8,0.3)$ and $(0.6,0.5)$, the averaged scores are $(0.7,0.4)$; thresholds $(0.5,0.4)$ return both labels because equality is included. Ranking metrics consume the scores directly and do not require thresholds. A batched implementation that interleaves clips from different videos must accumulate by object identifier and actual clip count. The larger Kinetics comparison uses 30 views, so it must not be compared with ten-view inference as though prediction cost were identical. [S1, §§3.1, 4]

### What the official implementation confirms, and what it does not

The official repository is [facebookresearch/VMZ at revision `35cdbd7a569fa0f0c4b139934cd871c4314d2119`](https://github.com/facebookresearch/VMZ/tree/35cdbd7a569fa0f0c4b139934cd871c4314d2119). Its Caffe2 tutorial lists fixed weights, including audio/visual/joint weights of 0.014/0.630/0.356 for Kinetics R3D-50. `audio_visual_model.create_av_resnet` returns audio, visual and joint logits; `model_builder.build_model` routes them to `loss_creator.add_weighted_loss`, which scales and sums the three losses. `Train` supplies those coefficients from arguments; `AddMomentumParameterUpdate` uses Nesterov momentum 0.9. These functions support the architecture, head order and weighted-loss path. [S6]

The inspected tutorial and training controller do not implement the counterfactual probe estimator or online outer loop. The estimator pseudocode above is a paper reconstruction with explicitly marked policies. There is also a concrete release defect: `add_weighted_loss` calls `add_loss(..., prefix="av_")`, but the callee declares `loss_prefix`, not `prefix`. That call is inconsistent before any optimization. The report does not silently treat the archived release as a verified executable baseline. No patch or execution of that implementation was performed.

### Optional supporting procedure: multi-label dataset subsampling

Appendix E proposes a greedy stochastic construction for mini-AudioSet. It counts label occurrences, removes rare labels, and prioritizes examples carrying an underrepresented retained label. This is supporting data construction, not required by Gradient-Blending. The source does not give the minimum-count and target-count values needed to reproduce the exact subset, a seed, or integer endpoint conventions. The following literal reconstruction chooses inclusive integer endpoints and deterministic ties; it does not promise exact balance or uniform subset sampling.

```text
SUBSAMPLE_MULTILABEL(D, minimum_count, target_count, rng):
    # D has unique object IDs and a SET of positive label IDs per object.
    require minimum_count >= 1 and target_count >= 1
    original_count[c] = number of objects d in D with c in d.labels
    retained = sorted({c : original_count[c] >= minimum_count})
    selected_count[c] = 0 for each c in retained
    chosen_ids = []; chosen_targets = empty map
    for d in seeded_shuffle(D, rng):
        labels = d.labels intersect retained
        if labels is empty: continue
        c = argmin over labels of (selected_count[c], c)  # count, then label ID
        room = target_count - selected_count[c]
        remaining_bound = original_count[c] - selected_count[c]
        if room <= 0: continue
        r = uniform_integer_inclusive(0, remaining_bound, rng)
        if r < room:
            chosen_ids.append(d.id)                      # retain each object at most once
            chosen_targets[d.id] = [1 if c in labels else 0 for c in retained]
            for label in labels:
                selected_count[label] = selected_count[label] + 1
    Dsmall = [(id, inputs_from_original_D[id], chosen_targets[id]) for id in chosen_ids]
    return Dsmall, retained, selected_count

BUILD_SUBSET_AND_TRAIN(D, split_seed, sampler_config, training_config):
    Dsmall, label_order, counts = SUBSAMPLE_MULTILABEL(D, sampler_config.minimum,
                                                     sampler_config.target, sampler_config.rng)
    require Dsmall nonempty and label_order nonempty
    Tfit, Vweight = group_disjoint_split(Dsmall, split_seed)  # standard split by independent source
    Tmeasure = fixed_nonempty_subset(Tfit)
    require no overlapping group IDs between Tfit and Vweight
    model = initialize_architecture_with_C_classes(length(label_order))
    result = TRAIN_GBLEND(model, training_config.N, training_config.mode,
                         Tfit, Tmeasure, Vweight, training_config.measure_views,
                         training_config.schedule, training_config.optimizer,
                         multi_label, training_config.delta, training_config.seed)
    if not result.ok: return result               # preserve checkpoint; do not claim a trained model
    return {ok: true, model: result.model, label_order: label_order, counts: counts}
```

`group_disjoint_split` and `fixed_nonempty_subset` are ordinary caller-specified data partition operations; they preserve identifiers and fail if a nonempty fitting and weight-estimation split cannot be made. `initialize_architecture_with_C_classes` instantiates the previously defined network with exactly that output width; `TRAIN_GBLEND` performs its seeded parameter initialization. The constructor is not an undisclosed learning algorithm. The caller's measurement-view map must cover every resulting object.

For a candidate with labels `{a,b}`, current counts `(1,0)` and target 1, the sampler chooses `b`; if the draw accepts the example, both counts increase to `(2,1)`. Capping the count of `a` at 1 or dropping its positive label would change the data. Because one object increments several labels, the algorithm can overshoot a target. The denominator is original total minus selected count, not the number of unvisited candidates. The inclusive interpretation can also underfill: for one remaining example, zero selected, and target 1, the draw from `{0,1}` accepts only half the time. These are reasons to preserve the literal algorithm's limitations rather than advertise it as exact balancing. [S1, Appendix E, Algorithm 4]

## Use and adapt the method

### Map the required information before selecting it

| Situation | Information and representation mapping | Supervision and output | Decision |
|---|---|---|---|
| Audio-video event classification | Aligned clip and sound become two encoder feature vectors | Every head predicts the same event label; joint head serves deployment | Published fit; compare gains to added probe work |
| Image plus tabular metadata classification | One encoder for pixels, another for metadata from the same object | Same target and deployment availability; concatenate vectors | Plausible architecture transfer, not evidence of transferred weights or gains |
| Multiple image views or model branches | Branches produce aligned features for the same object | Shared target; separate losses and a joint classifier | Mechanically valid, but correlated errors challenge the diagonal estimate |
| Frozen pretrained encoders | Fixed feature vectors; only heads and fusion train | Same target; probes evaluate head learning | Valid restricted variant; cannot repair encoder representations, and probe horizon should reflect faster head learning |
| Inputs where only their relation reveals the answer | Individual modalities lack sufficient target information, for example a balanced exclusive-or relation | Auxiliary targets encourage prediction from insufficient information | Poor base mapping; prioritize interaction learning and test whether auxiliary losses merely consume capacity |
| One modality absent during deployment | The joint head cannot evaluate its expected feature tuple | No label is available at inference to choose a route | Base method invalid; explicit missing-input training or a separately validated unimodal route is required |

The “task-agnostic” claim does not mean that arbitrary losses are comparable or that every modality can predict the target alone. If modalities have different target spaces, this becomes a new multi-task problem. Specify their shared parameter blocks, loss units and target utility before treating the formula as transferable. A method that changes how information is learned cannot create unavailable inference inputs.

### Add auxiliary heads to an existing fused classifier

When the existing host already has the same encoders and fused head, copy those parameters and normalization buffers exactly. Add independently initialized auxiliary affine heads at the retained encoder outputs. Their creation does not change the joint forward pass, so evaluation logits are identical before the first update. Their positive-weight losses immediately send new gradients into their encoders. The joint parameters receive only the joint loss; reducing the joint weight reduces its immediate gradient. If continuing the same main optimizer, preserve its state for retained parameters and initialize new head state to zero. If restarting the optimizer, restart all relevant state and mark that as a separate intervention. This distinction matters even when both initial models predict identically.

The following preserve-state constructor requires a complete fitted joint-model state with the same classical-momentum optimizer, compatible parameter names, and a completed epoch boundary. It preserves the absolute epoch, update count and random-generator states; `N` is a later absolute end epoch, not an additional duration. Its schedule must be defined through that endpoint. New head initialization uses its own seeded generator so it does not consume the retained data generator.

```text
ADD_AUXILIARY_HEADS_AND_CONTINUE(old_state, N, data, config):
    require N > old_state.epoch and old_state is at a completed epoch boundary
    S = independent_copy(old_state)
    for i in 1 .. k:
        S.M.U[i].W = xavier_random(d_i, C, config.head_seed + i)
        S.M.U[i].b = zeros(C)
        S.velocity[name_of(S.M.U[i].W)] = zeros(d_i, C)
        S.velocity[name_of(S.M.U[i].b)] = zeros(C)
    # Retained parameters, normalization buffers, velocities, counters and generators stay copied.
    S.w = [1/H, ..., 1/H]; S.phase = "needs_weights"
    require config.optimizer.rate_multiplier covers retained AND new parameter names
    result = CONTINUE_GBLEND(S, N, config.mode, data.Tfit, data.Tmeasure, data.Vweight,
                            data.measure_views, config.schedule, config.optimizer,
                            data.task, config.delta, config.seed)
    if not result.ok: return result
    return {ok: true, predictions: PREDICT(result.model, data.test_objects,
                                          data.task, config.thresholds)}
```

`name_of` supplies the declared parameter identifier used by the model and optimizer maps. This constructor adds absent auxiliary heads; replacing already trained heads is a different intervention. For a retained scalar parameter 1, velocity 4, blended gradient 1, momentum 0.5 and learning rate 0.1, continuation gives velocity 3 and parameter 0.7. Sending only the model to the fresh initializer instead gives parameter 0.9. Equal initial predictions do not establish equal next updates.

### Convert a visual-only affine classifier while preserving its current prediction

A stronger change is to introduce another modality. The following explicit adaptation uses a single affine fusion head instead of the paper's two hidden layers; this architectural difference is intentional. It applies when the original visual classifier is affine in a fixed-size visual feature, the label order and visual preprocessing are unchanged, and no normalization mixes the two modality feature vectors after concatenation. It does not provide an exact conversion of an arbitrary nonlinear classifier into the paper's fusion network.

```text
CONVERT_VISUAL_MODEL(old, new_audio_encoder, seed):
    # old predicts h_v @ W_old + b_old with h_v of width d_v.
    M.E[v] = exact_copy(old.encoder)                  # include running normalization buffers
    M.E[a] = seeded_initialize(new_audio_encoder, seed)
    M.U[v].W, M.U[v].b = copy(old.W), copy(old.b)
    M.U[a].W = xavier_random(d_a, C, seed + 1)
    M.U[a].b = zeros(C)
    M.J.W = concatenate(copy(old.W), zeros(d_a, C), axis=input_features)
    M.J.b = copy(old.b)
    M.frozen_encoders = copy(old.frozen_encoders)   # empty if the old encoder is trainable
    velocity = zeros_like(all_parameters(M))         # fresh optimizer; no old velocity preserved
    return M, velocity

FORWARD_LINEAR_VARIANT(M, X, active, mode):
    needed = {v,a} if J in active else active
    for i in needed:
        if i in M.frozen_encoders: h[i] = detach(M.E[i](X[i], eval))
        else: h[i] = M.E[i](X[i], mode)
    for i in active excluding J: z[i] = h[i] @ M.U[i].W + M.U[i].b
    if J in active:
        z[J] = concatenate(h[v], h[a], axis=features) @ M.J.W + M.J.b
    return z

ADAPT_AND_PREDICT(old, audio_encoder, data, config):
    M, velocity = CONVERT_VISUAL_MODEL(old, audio_encoder, config.seed)
    # Bind FORWARD globally to FORWARD_LINEAR_VARIANT for this entire run.
    # This covers UPDATE, EVAL_MEAN, EVAL_CLASS_ERROR, PREDICT and all their callers.
    # Pass M as a loaded model: initialize preserves its parameters/buffers and uses velocity=0.
    result = TRAIN_GBLEND(M, config.N, config.mode, data.Tfit, data.Tmeasure,
                         data.Vweight, data.measure_views, config.schedule,
                         config.optimizer, data.task, config.delta, config.seed)
    if not result.ok: return result               # prediction never consumes a failure record
    return {ok: true, predictions: PREDICT(result.model, data.test_objects,
                                          data.task, config.thresholds)}
```

Immediately after conversion, the new audio weight block is zero, so joint logits equal the old visual logits for every aligned input in evaluation mode. Copying normalization buffers is part of that equality. The visual auxiliary classifier is also initially identical. On the first update, the joint loss can update the zero audio block because its gradient depends on the nonzero audio features. That loss cannot yet update the audio encoder through that zero block. A positive audio auxiliary weight supplies an encoder gradient immediately through its independently initialized head; this is how the new branch can learn on the first update. If its estimated weight is zero, the audio encoder must wait for a nonzero joint block or another signal. Random encoder and auxiliary-head weights break branch symmetry; initializing the entire new encoder and head to zero can leave it unable to learn.

The equality is only an immediate forward property. Train-mode normalization, the auxiliary losses, weight decay on retained weights and the reduced joint weight can alter predictions on the first step. Removing auxiliary heads after training preserves joint inference when their execution does not affect shared buffers. Removing the audio encoder does not preserve it once its joint columns become nonzero. Converting to a nonlinear or attention fusion layer needs a separate preservation construction; it is not supplied by zero-padding this affine map.

### Training settings follow the intervention

The paper's 10-then-5 online segment schedule and example weights are reproduction settings, not defaults across datasets. The generic release trainer has defaults for other video tasks; its base learning rate, decay and epoch count do not establish the exact paper experiment. Record a complete host recipe before attempting replication. A practical adaptation starts from the host's stable learning-rate schedule, common loss reduction, augmentation and batch size, then changes only the supervision coefficients. If auxiliary gradients make encoder update norms much larger, compare a lower global peak rate against unchanged-rate training; if joint gradients become too small, inspect joint-head fitting before extending duration. Do not automatically multiply the global rate by the inverse joint weight because that also amplifies auxiliary paths.

For pretrained conversion, a bounded proposal is to compare retained-encoder rates of 0.1 and 1 times the host's known stable fine-tuning rate, with new heads at that host rate; use a short warmup of 5% of the selected duration when new heads cause a large initial loss or update jump. These are candidate starts, not published settings. Keep the same parameter-group recipe in corresponding probes. A zero head rate prevents the new audio columns from opening; excessively small retained rates can make a probe appear to generalize slowly for schedule reasons. Re-estimate weights whenever the optimizer, learning-rate schedule, feature initialization, loss reduction or training population changes enough to alter the probe trajectory.

Judge conversion in three stages: exact pre-update output equality under the stated conditions; quality after the unchanged host recipe; and quality after a fixed, disclosed tuning budget. If retuning fails, that alone does not identify whether the information, architecture, estimator or budget caused failure. Useful comparisons include equal auxiliary weights, joint-only fine-tuning, a frozen-encoder fusion head, and independent modality prediction averaging with the same data and accounting for all training work.

## Specific limits and candidate improvements

### Cost is dominated by repeated training, not by three scalar weights

Let $C_i$ be a complete forward/backward/update cost for unimodal path $i$ and $C_J$ the joint path cost for one training batch. A probe window of $U$ batches costs approximately $U(\sum_iC_i+C_J)$ plus four measurement passes per head: before/after on training-measurement and held-out sets. Main training adds its own all-active-head cost. Two full-size unimodal backbones plus a joint copy often put probe work near two joint-training equivalents, making a full-data offline run roughly three joint equivalents before measurement, under the assumption that fusion and extra heads are cheap. This is an accounting estimate, not a measured speedup or a universal multiplier.

Sequential probes require the retained main checkpoint and one private model/optimizer copy, plus activations; parallel probes multiply live storage. Main training computes each shared encoder once, so three heads do not imply three full forward passes. Auxiliary parameters and optimizer slots are small only when heads are small. At inference they can be removed; the extra modality's encoder and input pipeline remain. Online training distributes probe cost across segments and adds more endpoint measurements and checkpoint handling. A small probe subset reduces optimizer steps only if epochs are defined on that subset; keeping the original number of updates cancels much of that saving.

### Improvement A: use repeated probes to account for correlated excess fitting

The diagonal rule treats the squared excess fitting of each candidate separately. The fused head shares parameters and information with all auxiliary heads, so small cross terms should be checked rather than presumed. Appendix C already gives a correlated direction; this is not a new theoretical idea. For positive-definite $Q$, the unconstrained stationary direction is $Q^{-1}g$, but negative coefficients and a zero normalizing sum can make direct use inappropriate for ordinary nonnegative losses.

The following proposed small-head implementation estimates an uncentered second-moment matrix from repeated paired probes, then searches a finite grid of nonnegative sum-one weights. It uses the same `PROBE_DELTAS` and `FIT_SEGMENT` operations as the base method. Every repetition restarts all candidates from the same boundary, uses the same data split and measurement views, and changes only its training random seed. Treating finite-window measurements as local moments remains an approximation.

```text
CORRELATED_WEIGHTS(boundary, start, duration, previous, R, K, ridge, gain_floor, args):
    require integers R >= 2 and K >= 1; require finite ridge > 0 and finite gain_floor > 0
    Gbar = zeros(H); Q = zeros(H,H)
    for r in 1 .. R:
        result = PROBE_DELTAS(boundary, start, duration, args.seed + r,
                              args.Tfit, args.Tmeasure, args.Vweight, args.measure_views,
                              args.schedule, args.optimizer, args.task)
        if result is FAILURE: return previous, "probe failed"
        Gbar = Gbar + result.G / R
        Q = Q + outer(result.D, result.D) / R      # do not subtract the mean of D
    Q = Q + ridge * identity(H)
    if Gbar or Q contains nonfinite values: return previous, "invalid moments"
    candidates = [previous, [1/H, ..., 1/H]]
    # Enumerate integer tuples lexicographically; last coordinate consumes the remainder.
    ENUMERATE(prefix, slots_left, remaining):
        if slots_left == 1:
            candidates.append((prefix + [remaining]) / K)
            return
        for n in 0 .. remaining:
            ENUMERATE(prefix + [n], slots_left - 1, remaining - n)
    ENUMERATE([], H, K)
    best = NONE; best_score = +infinity
    for w in candidates in the order constructed:
        gain = dot(Gbar, w)
        if gain is nonfinite or gain <= gain_floor: continue
        numerator = dot(w, Q @ w); denominator = gain * gain
        if either is nonfinite or denominator <= 0: continue
        score = numerator / denominator
        if score is nonfinite: continue
        if score < best_score:                    # exact ties keep first candidate
            best = w; best_score = score
    if best is NONE: return previous, "no positive-gain candidate"
    return best, "finite-grid estimate"

TRAIN_CORRELATED_AND_PREDICT(initial_model, N, R, K, ridge, gain_floor, args):
    S = initialize(initial_model, args.seed)
    S.epoch = 0; S.update = 0; S.w = [1/H, ..., 1/H]; S.phase = "needs_weights"
    CHECK_STATE(S, N)
    while S.epoch < N:
        duration = min(10 if S.epoch == 0 else 5, N - S.epoch)
        boundary = independent_copy(S)
        w, diagnostic = CORRELATED_WEIGHTS(boundary, S.epoch, duration, S.w,
                                           R, K, ridge, gain_floor, args)
        S.w = w
        S = FIT_SEGMENT(S, args.Tfit, w, S.epoch, duration,
                        args.schedule, args.optimizer, args.task)
        if S is FAILURE:
            return {ok: false, checkpoint: boundary, reason: "correlated segment failed"}
    return {ok: true, predictions: PREDICT(S.M, args.test_objects, args.task, args.thresholds)}
```

For two candidates with equal positive gain and identical excess-fitting observations $(D_1,D_2)=(1,1)$ in every repetition, $Q$ without the ridge has every entry equal to one. All blends have the same ratio. A diagonal approximation instead reports a spurious factor-of-two improvement for equal weights. Conversely, perfectly opposite signed observations can cancel in the numerator of the correlated proxy. That cancellation may be fragile under distribution shift; it is not a reason to suppress the signs before forming the matrix.

For three heads, a grid with $K=20$ has 231 tuples, so arithmetic is negligible relative to the $R$ probe runs. A conditional start is $R=3$, $K=20$, with ridge values selected relative to the measured diagonal scale on tuning data; increase repetitions only if instability changes the selected training decision. Compare against the diagonal rule using the same repeated probes and the same total compute, not a noisier one-probe baseline. Reject the addition if selected weights or held-out improvement are unstable, or if equal extra compute spent on the base model improves more. No empirical gain for this proposal is claimed.

### Improvement B: spend less on probes without silently changing their meaning

The paper already tests smaller probe training subsets. A bounded adaptation chooses a representative fixed subset, measures its weights against a larger subset once, and uses the smaller one only if it leads to comparable main-model behavior. Preserve the number of epochs, view definitions and class coverage; record that the actual optimizer-update count changes. This is a cost proposal built on the published observation, not a guarantee from Figure 7.

```text
COMPARE_PROBE_SUBSETS(boundary, start, duration, small_fit, large_fit, args):
    require small_fit subset_of large_fit
    records = []; comparison_updates = 0
    # Tmeasure is fixed inside small_fit; Vweight is disjoint from large_fit.
    for fit in [small_fit, large_fit]:
        result = PROBE_DELTAS(boundary, start, duration, args.seed,
                              fit, args.Tmeasure, args.Vweight, args.measure_views,
                              args.schedule, args.optimizer, args.task)
        if result is FAILURE: return {ok: false, reason: "subset probe failed"}
        w, diagnostic = SAFE_WEIGHTS(result.G, result.D, boundary.w, args.delta)
        candidate = independent_copy(boundary)
        before_main = candidate.update
        candidate = FIT_SEGMENT(candidate, args.main_fit, w, start, duration,
                                args.schedule, args.optimizer, args.task)
        if candidate is FAILURE: return {ok: false, reason: "subset main segment failed"}
        score = EVAL_MEAN(candidate.M, args.Vchoose, J, args.task, args.measure_views)
        if score is nonfinite: return {ok: false, reason: "invalid selection score"}
        candidate_updates = result.updates + (candidate.update - before_main)
        comparison_updates = comparison_updates + candidate_updates
        records.append({fit: fit, weights: w, diagnostic: diagnostic, score: score,
                        training_updates: candidate_updates,
                        trained_state: candidate})
    return {ok: true, records: records, updates: comparison_updates}

SELECT_SUBSET_AND_FINISH(comparison, tolerated_loss_increase, N, args):
    # This caller uses fixed weights after selection: an offline adaptation from this boundary.
    if not comparison.ok: return comparison
    require finite tolerated_loss_increase >= 0
    small = comparison.records[1]; large = comparison.records[2]
    if small.score <= large.score + tolerated_loss_increase:
        chosen = small
    else:
        chosen = large
    S = chosen.trained_state                      # carries model, buffers, optimizer and generators
    S.w = chosen.weights
    require integer N >= S.epoch
    before_continuation = S.update
    if S.epoch < N:
        S = FIT_SEGMENT(S, args.main_fit, S.w, S.epoch, N - S.epoch,
                        args.schedule, args.optimizer, args.task)
    if S is FAILURE: return {ok: false, reason: "selected continuation failed"}
    total_updates = comparison.updates + (S.update - before_continuation)
    return {ok: true, predictions: PREDICT(S.M, args.test_objects, args.task, args.thresholds),
            chosen_fit: chosen.fit, all_comparison_and_continuation_updates: total_updates}
```

`records` uses one-based indexing. `Vchoose` is disjoint from all fitting sets and `Vweight`; neither it nor the final test set supplies fitting gradients. Both candidates start from identical main state and train on the same `main_fit`, which is disjoint from both held-out sets; this prevents cheaper probes from being confused with a different final training budget. The caller chooses the small subset when its tuning loss is within a nonnegative predeclared tolerance of the larger subset, then continues that trained state with its fixed weights. This is a disclosed offline adaptation; it does not silently switch to online estimation. The producer returns probe update deltas, the comparison adds each candidate's main updates, and the final caller adds only new continuation updates. For three heads, batch size two, one probe epoch, subset sizes two/four, and a four-object main set, the comparison spends $(3+2)+(6+2)=13$ updates. Two further main epochs add four, for a total of 17 regardless of which candidate wins. Counts cover successful complete runs, not failed attempts, wall-clock time or equal-cost operations; abandoned attempts require an external run ledger. If that selection is not affordable, the direction remains a proposal rather than evidence that the smaller subset is adequate.

### Other operational boundaries

| Limit | Why it matters | Consequential response |
|---|---|---|
| Repeated use of a small validation set | Weights can fit noise or a nonrepresentative population | Split by the unit of independence; reserve final evaluation separately; inspect weight variation before increasing adaptation frequency |
| Near-zero excess fitting or negative gain | Ratios explode or produce signed weights | Use the disclosed finite policy; retain diagnostics; compare with equal weights rather than interpret all estimates as meaningful |
| Frozen or unlearnable modality | A tiny gap is possible without useful learning | Require positive held-out gain; distinguish representation limitations from a stalled optimizer |
| Different loss units or reductions | Scaling a head's loss changes both probes and effective gradient contributions | Keep task units/reductions explicit; rerun estimates after changes |
| Class-specific modality relevance | One global weight can favor common classes and miss minority benefit | Report per-class and subgroup changes alongside the target metric; a class-dependent controller requires separate support and is not derived here |
| Normalization or shared modules across modalities | Isolated probes may not reproduce joint-state behavior | Copy all buffers, specify which paths execute, and treat shared-stem architectures as an additional modeling choice |
| Missing inference inputs or correspondence errors | Joint features no longer represent the training tuple | Fix alignment or train an explicit missing-input model; weight tuning cannot repair absent information |

Combining Gradient-Blending with a second gradient controller is not automatically additive. If OGM-GE scales encoder gradients after the weighted sum, it changes the update that the probes were meant to characterize. If teacher feature losses are added, the set of supervision directions and their units changes. Study either combination with a new estimator definition and matched component controls; do not reuse weights as if the objective were unchanged. The nearest methods already provide cheaper balancing or stronger unimodal representation supervision, so a new controller should be justified by the specific remaining limitation rather than by novelty language.

## Remaining gaps and sources

The exact probe optimizer-state policy, zero/negative-gain handling, denominator stabilization, full experiment learning-rate configuration, and final use of the held-out training fraction are not fully recoverable from the inspected paper/release. The mini-AudioSet construction also lacks sufficient metadata for exact subset recovery. These gaps are bounded by explicit portable choices above. They prevent a claim of exact reproduction, but do not prevent implementation of the disclosed reconstructed method.

Source checks were completed on 2026-11-15. The supplied paper is arXiv:1905.12681v5, dated 2020-04-03; the Computer Vision and Pattern Recognition (CVPR) conference version and separate supplement renumber the appendix material. The report's page and appendix references use the supplied version unless a source says otherwise. All external comparisons are source-specific; no current leaderboard claim is made.

- **S1.** Wang, Tran and Feiszli, *What Makes Training Multi-modal Classification Networks Hard?* Supplied 16-page PDF, SHA-256 `b3a399d9009dc0be521b1fc4b3813ad308d0a1436d798961e19722d53701ebc3`. [Versioned paper](https://arxiv.org/pdf/1905.12681v5). Main §§2-4; Algorithms 1-4; Appendices A-G.
- **S2.** [CVPR 2020 supplement](https://openaccess.thecvf.com/content_CVPR_2020/supplemental/Wang_What_Makes_Training_CVPR_2020_supplemental.pdf), six pages. Inspected §§1-7 and figures; content corresponds to supplied appendices with different numbering.
- **S3.** Chen et al., *GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks*, International Conference on Machine Learning (ICML), 2018. [Paper](https://proceedings.mlr.press/v80/chen18a/chen18a.pdf), §§3.1-3.2 and Algorithm 1. Used for the distinct training-rate/gradient-norm alternative.
- **S4.** Peng et al., *Balanced Multimodal Learning via On-the-fly Gradient Modulation*, CVPR 2022. [Full text, arXiv v1](https://arxiv.org/html/2203.15332v1), §§3.1-3.3, Eqs. 8-17 and Algorithm 1. Used for score-driven encoder-gradient modulation and added-noise comparison, not as evidence that it reproduces Gradient-Blending.
- **S5.** Du et al., *On Uni-Modal Feature Learning in Supervised Multi-Modal Learning*, ICML 2023. [Paper](https://proceedings.mlr.press/v202/du23e/du23e.pdf), §§3.1-3.3, Table 1 and Algorithm 1. Used for the remaining representation-learning limitation and teacher/ensemble alternatives.
- **S6.** [Official VMZ release](https://github.com/facebookresearch/VMZ/tree/35cdbd7a569fa0f0c4b139934cd871c4314d2119), inspected revision `35cdbd7a569fa0f0c4b139934cd871c4314d2119`: [tutorial](https://github.com/facebookresearch/VMZ/blob/35cdbd7a569fa0f0c4b139934cd871c4314d2119/c2/tutorials/gradient_blending.md), [model construction](https://github.com/facebookresearch/VMZ/blob/35cdbd7a569fa0f0c4b139934cd871c4314d2119/c2/lib/models/audio_visual_model.py), [model/loss routing](https://github.com/facebookresearch/VMZ/blob/35cdbd7a569fa0f0c4b139934cd871c4314d2119/c2/lib/models/model_builder.py), [weighted loss](https://github.com/facebookresearch/VMZ/blob/35cdbd7a569fa0f0c4b139934cd871c4314d2119/c2/lib/models/loss/loss_creator.py), and [training controller](https://github.com/facebookresearch/VMZ/blob/35cdbd7a569fa0f0c4b139934cd871c4314d2119/c2/tools/train_net.py). These are inspected source files, not executed validation.

## Review status

Document acceptance, executable implementation success, and measured task benefit are separate statuses. Document review does not imply a model run or adoption into a skill.
