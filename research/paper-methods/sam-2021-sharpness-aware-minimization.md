# Sharpness-aware minimization for training and fine-tuning

Pierre Foret, Ariel Kleiner, Hossein Mobahi and Behnam Neyshabur, ICLR 2021. Supplied version: arXiv:2010.01412v3, April 29, 2021. [Paper](https://arxiv.org/pdf/2010.01412v3)

## Conclusion and scope

Sharpness-aware minimization (SAM) changes the gradient used for training. On one batch, measure the gradient at the current model, move a *temporary copy* a short distance uphill in parameter space, and measure the gradient there. Pass the second gradient to the optimizer at the **original** model. A poor nearby solution can therefore change the next training step even when the loss at the original point is small. Prediction still takes one ordinary forward pass. The method can wrap an existing supervised training or fine-tuning recipe when a second gradient evaluation per update is affordable.

The neighborhood has a geometry and a population of examples. A Euclidean ball in raw parameters changes meaning after rescaling equivalent network layers. Giving each data shard a separate uphill direction changes the objective even if total batch size, optimizer and number of updates stay fixed. The paper's image results support trying the procedure under matched training budgets and tuning. They do not establish sharpness in arbitrary coordinates as a general predictor of deployment error. [Paper §§2–5](https://arxiv.org/pdf/2010.01412v3) · [Dinh et al.](https://proceedings.mlr.press/v70/dinh17b.html)

## Construction and evidence

For mean sample loss $L_B(w)=|B|^{-1}\sum_{i\in B}\ell_i(w)$, the paper's Eq. 1 proposes

$$
\min_w\left[\max_{\|\epsilon\|_p\le\rho} L_S(w+\epsilon)+\lambda\|w\|_2^2\right].
$$

The high-loss neighbor and the base model share the same parameterization and data. This is a training objective over perturbations of model weights. Earlier flat-minimum work and local-entropy methods already favored wide regions. Stochastic weight averaging estimates a central model from a training trajectory without computing a new worst-direction gradient. Sun et al.'s concurrent work studies the worst loss change under parameter corruption. SAM makes a specific practical choice: solve a *linearized* local maximization on the current minibatch, then use a first-order outer update. [Paper §§2, 5](https://arxiv.org/pdf/2010.01412v3) · [Sun et al.](https://arxiv.org/abs/2006.05620) · [Study of stochastic weight averaging](swa-2018-averaging-weights.md)

Let $g=\nabla L_B(w)$ and $1/p+1/q=1$. The largest linearized increase is $\rho\|g\|_q$. In the Euclidean case, $\hat\epsilon=\rho g/\|g\|_2$ for $g\ne0$. Differentiating the composite $L_B(w+\hat\epsilon(w))$ would include a Jacobian term $(D_w\hat\epsilon)^\top\nabla L_B(w+\hat\epsilon)$. Eq. 3 omits it. The true maximizer, if found and under appropriate envelope-theorem conditions, has a different justification for evaluating a gradient at the maximizing point. A single step along $g$ only solves the linear problem. In particular, at a strict quadratic minimum where $g=0$, the linear model is constant while the exact worst loss in a nonzero-radius ball increases with the largest curvature. [Paper Eqs. 1–3 and Appendix C.4](https://arxiv.org/pdf/2010.01412v3)

Theorem 2 uses an independently and identically distributed training sample, a Euclidean neighborhood and a condition that Gaussian weight noise does not reduce population loss in expectation at the selected point. The proof invokes a bounded-risk PAC-Bayesian inequality, and its complexity term depends on dimension, sample size, confidence, norm and radius. The paper replaces that function by a tunable quadratic penalty. Unbounded cross-entropy, shard-level maxima, the one-step approximation and the chosen decay coefficient are additional modeling or implementation decisions. The proof does not guarantee the practical update improves test loss. Under a compensating rescaling of two adjacent homogeneous layers, predictions can stay fixed while the effect of a raw-coordinate perturbation changes. Adaptive SAM was developed to address this geometry. [Paper §2 and Appendix A](https://arxiv.org/pdf/2010.01412v3) · [Dinh et al.](https://proceedings.mlr.press/v70/dinh17b.html) · [Kwon et al.](https://proceedings.mlr.press/v139/kwon21b.html)

**Reading the figures.** Figure 1 combines relative error reductions across different settings with two low-dimensional loss surfaces. Its ResNet56 slice uses the referenced architecture without residual connections, and a plotted pair of directions cannot certify flatness throughout the ball. Figure 2 shows the displaced gradient's descent vector translated back to the original weights. Figure 3 shows a narrower Hessian spectrum for the reported WideResNet-40-10 without batch normalization, with final largest eigenvalues about 24 versus 1. The other panels vary both sub-batch size and radius or examine the association with generalization gaps on two competition tasks. Figures 4–5 show first- and second-order directions agreeing early and diverging later in a CIFAR-10 example. Figure 6 labels the vertical axis error rate despite its accuracy caption, and uses different ranges of radius for different norms. Figure 7 and Table 11 show extra projected ascent steps increasing the detected rise more decisively than they improve test results. Appendix C.6 describes the plotted rise in Figure 7 and the adjacent Table 11 analysis as current-batch training error. That classification-error difference has different units from the rise in differentiable mean loss measured in block 4. These are observations on selected trajectories and coordinates. [Paper Figs. 1–7 and Appendix C](https://arxiv.org/pdf/2010.01412v3)

| Setting | Reported comparison | What changes the interpretation |
|---|---|---|
| CIFAR from scratch | Table 1, basic augmentation, WideResNet-28-10, 200 SAM epochs. CIFAR-10 error is 2.7% versus 3.5% and CIFAR-100 error 16.5% versus 18.8%. With 1,800 epochs and AutoAugment, CIFAR-10 is 1.6% versus 2.2%. | Authors report means and 95% confidence intervals over five runs, tune $\rho$ on a 10% training split, and give the ordinary optimizer the better of the standard and doubled epoch budgets. Matching gradient counts still leaves different numbers of optimizer updates and examples seen. |
| ImageNet from scratch | Table 2, ResNet-152 at **400 epochs**: 18.4% SAM versus 20.9% ordinary top-1 error. The latter's **200-epoch** value is 20.3%. At 100 epochs the pair is 19.2/20.4%. | The oft-quoted 20.3 to 18.4 compares different durations. Under the same epoch budget SAM uses two gradient passes. The result depends on horizon and regularization. |
| Fine-tuning | Table 3, ImageNet-pretrained EfficientNet-B7 top-1 error: aircraft 6.80/8.15%, flowers 0.63/1.16% (SAM/ordinary). The larger L2 uses extra pretraining data, including JFT. | The matched comparison uses the same checkpoint and task. Comparing B7 to L2 confounds pretraining, model and compute. Table 10 shows a fixed $\rho=0.05$ gives 7.06% on aircraft and 0.81% on flowers. |
| Random label flips | Table 4, CIFAR-10, ResNet-32, 200 epochs, clean test set. At 80% noisy labels, accuracy is 26.2% ordinary, 70.2% Mixup, 77.9% SAM and 79.9% bootstrapped SAM. At 20%, SAM reaches 95.1%. | Radius selection used clean validation labels. The bootstrap is a second full training run. Systematic label errors or a shifted test domain are different settings. |
| Stronger inner search | Table 11, 20 runs, one versus five inner steps. CIFAR-10 test error is 2.77/2.77%, CIFAR-100 16.72/16.60%. Standard deviations are reported. | Improved accuracy of the inner maximization does not imply a proportional test gain. Extra steps spend compute and change the gradient used throughout training. |

The outcomes are not uniformly favorable even within the reported image benchmarks. On SVHN with Shake-Shake and AutoAugment, Table 5 gives 1.07% SAM error against 1.03% ordinary error. Those SVHN runs used the 531,131 extra examples in addition to the standard training set. [Paper Appendix B.1 and Table 5](https://arxiv.org/pdf/2010.01412v3)

For new data, preserve a baseline with the same optimizer, augmentation and preprocessing. Compare both equal optimizer updates and roughly equal forward/backward work. Keep validation choices and seed counts comparable, then measure wall time and peak memory. Differences in total optimization, sampling noise and interactions with normalization can produce the same ranking as a curvature explanation. [Paper §§3–4, Appendices B–C and Tables 1–11](https://arxiv.org/pdf/2010.01412v3)

## Implement the method

### 1. Solve the linearized ascent problem

Inputs are the flattened gradient $g$ over the trainable parameters, radius $\rho\ge0$, exponent $1\le p\le\infty$, and a fixed set $M$ of parameter coordinates allowed to move during the **inner** maximization. Flatten tensors in an agreed order shared by workers and undo that layout on return. Full SAM uses every trainable coordinate. The selective variant in block 5 changes $M$ only. Use sufficiently wide finite accumulators and a scaled norm to avoid overflow. An empty mask or zero gradient produces the portable zero direction; retained base parameters remain trainable. Ties at $p=1$ are resolved by coordinate order.

~~~text
ASCENT(g,rho,p,M):
    require finite g and finite rho >= 0, and p in [1,infinity]
    epsilon = zeros_like(g)
    if rho == 0 or M is empty: return epsilon
    peak = max(abs(g[j]) for j in M)
    if peak == 0: return epsilon
    if p == 1:
        j = smallest index in M attaining peak in abs(g)
        epsilon[j] = rho * sign(g[j])
    else if p == infinity:
        epsilon[M] = rho * sign(g[M])                    # preserve signs before scaling
    else:
        nonzero = indices in M where g[j] != 0
        h = 1 / (p-1)                                   # q-1 computed directly
        for j in nonzero:
            t = abs(g[j])
            if t > peak/2: a[j] = log1p((t-peak)/peak)
            else: a[j] = log(t) - log(peak)
        log_sum = logsumexp((1+h)*a[j] for j in nonzero)
        for j in nonzero:
            log_direction = h*a[j] - log_sum/p
            if log_direction >= log(smallest positive normal accumulator value):
                magnitude = rho * exp(log_direction)
            else:
                magnitude = exp(log(rho) + log_direction)
            epsilon[j] = sign(g[j]) * magnitude
    require finite epsilon
    return epsilon
~~~

At $g=(3,4)$, $\rho=0.5$, Euclidean SAM gives $(0.3,0.4)$. Normalizing each tensor separately would instead produce two displacements of length 0.5 if these coordinates were in separate scalar tensors. At $p=1$ the result is $(0,0.5)$; at infinity it is $(0.5,0.5)$. A more demanding finite-precision case is $g=(10^{200},-10^{-200})$. At $p=\infty$ the second entry is $-\rho$. At $p=1001$ it is approximately $-0.3981\rho$ since $q-1=0.001$. Dividing the smaller gradient by the larger in float64 first would underflow to zero and lose this displacement. Taking differences of logs before the small power retains it. For nearby large magnitudes the implementation instead uses a relative difference with log1p to avoid subtracting almost equal logarithms when $p$ is close to one. It includes the radius before exponentiation if the unit coordinate would underflow. At $p=2$ and $\rho=10^{200}$ the same gradient then gives a second perturbation near $-10^{-200}$, which is representable. With second-coordinate loss $(y-10^{-200})^2/2$ around $y=0$, the next outer gradient in that coordinate changes by the lost displacement. At $g=0$ the paper's first-order argmax is nonunique. Google's Euclidean helper divides by the norm without a zero guard. The explicit zero policy fixes this numerical edge and carries no implication about second-order curvature. [Paper Eq. 2 and Appendix C.5](https://arxiv.org/pdf/2010.01412v3) · [Release norm and dual vector](https://github.com/google-research/sam/blob/dae9904c4cf3a57a304f7b04cecffe371679c702/sam_jax/training_utils/flax_training.py#L424-L463)

### 2. Compute two gradients and commit one optimizer update

Inputs are the replicated base parameter vector $w$, optimizer momentum $v$ (initially zero), one running-state snapshot $S_r$ per worker, an already augmented nonempty shard $B_r$ with $n_r$ examples per participating worker $r$, one replayable random key per worker, and a partition into ascent groups. PASS evaluates the network in training mode at supplied parameters, starting from the supplied running state; returns a scalar, its parameter gradient, new running state and logits, without mutating its inputs. Its scalar is mean per-example loss plus $\kappa\|D w\|^2/2$ in **release** mode, or mean per-example loss alone in **paper** mode. $D$ is a binary mask on decay-eligible coordinates; $D w$ denotes coordinate masking. In paper mode add $\kappa D w$ at the base after the second pass, with $\kappa=2\lambda$. No optimizer weight decay is added separately. Shake-Shake/ShakeDrop use the true derivative of that pass's random forward mixture for the first ascent calculation and the model's usual stochastic backward rule otherwise. For standard networks these rules coincide. WEIGHTED_MEAN weights a local mean by $n_r/\sum n_r$ in the indicated group. FAIL cancels the entire attempt on every participant, leaving all base weights, buffers, momentum, step, keys and any optional model average uncommitted. Test finite values collectively after every indicated stage. The example optimizer supports ordinary gradient descent, momentum and Nesterov momentum.

~~~text
STEP(w,v,{S_r,B_r,key_r},step,groups,rho,p,M,D,kappa,decay_mode,clip,beta,nesterov):
    require all workers agree on step, grouping, masks and settings
    if rho is nonfinite or negative, or a selected norm is invalid: FAIL("invalid settings")
    if any participating shard is empty: FAIL("empty shard")
    if rho > 0:
        on each r: first[r] = PASS(w,S_r,B_r,key_r,ascent_rule,decay_mode)
        if any first loss, gradient or new running state nonfinite: FAIL
        for each disjoint ascent group G:
            gG = WEIGHTED_MEAN(first[r].gradient for r in G)
            if gG nonfinite: FAIL
            eG = ASCENT(gG,rho,p,M)
            uG = w + eG                                  # temporary; detach eG
            if eG or uG nonfinite: FAIL
        on each r:
            nextS[r] = first[r].new_state
            outer[r] = PASS(u[group_of(r)],S_r,B_r,key_r,ordinary_rule,decay_mode)
    else:
        on each r:
            outer[r] = PASS(w,S_r,B_r,key_r,ordinary_rule,decay_mode)
            nextS[r] = outer[r].new_state
    if any used loss, logits, outer gradient or retained nextS nonfinite: FAIL
    d = WEIGHTED_MEAN(outer[r].gradient over all r)
    if decay_mode == paper: d = d + kappa*D*w
    if d nonfinite: FAIL
    if clip > 0 and stable_L2_norm(d) > clip: d = clip*unit_L2_direction(d)
    v_new = beta*v + d
    update = d + beta*v_new if nesterov else v_new
    w_new = w - learning_rate(step)*update                # base w, never temporary u
    if any new tensor, optimizer state or applied update nonfinite: FAIL
    commit w_new,v_new,{nextS},step+1 together
    return SUCCESS(committed state, per-shard outer logits)
~~~

In the pseudocode $u[G]$ denotes the temporary $u_G$ for each group. A singleton group gives each worker its own perturbation. A single group covering all workers uses the same perturbation after averaging **raw first gradients**. Intermediate groups use the group's mean. The final reduction always covers all workers. For disjoint groups of size $m$, averaging group maxima gives a proxy for the worst rise separately on each group. A weighted sum of exact group maxima is at least the maximum of the combined mean, since the shared perturbation is feasible for each group. The normalized first-order updates do not have to coincide. The count-weighted extension handles unequal positive shard sizes; the release uses plain parallel means on equal-size training shards. Computing several gradient-accumulation microbatches with an independent perturbation for each implements the smaller-group variant. Batch-normalized feature statistics also depend on how examples were grouped. [Paper §4.1](https://arxiv.org/pdf/2010.01412v3) · [Release training step](https://github.com/google-research/sam/blob/dae9904c4cf3a57a304f7b04cecffe371679c702/sam_jax/training_utils/flax_training.py#L496-L568)

**A two-shard trace.** Let $w=0$, with two equally weighted shard losses $L_1(w)=(w+1)^2/2$ and $L_2(w)=(w-0.5)^2$. Set $\rho=0.2$, $\eta=0.5$, $\beta=\kappa=0$ and disable clipping. The first gradients are $1,-1$. If the group covers both, the first gradient averages to zero, the portable displacement is zero, and $w$ remains zero. In separate groups the temporary points are $+0.2,-0.2$ and the second gradients are $1.2,-1.4$. The mean is $-0.1$ and the base advances to $0.05$. At a single point with $L(w)=w^2/2$, $w=1$, $\rho=0.2$, $\eta=0.1$, the new base is $1-0.1(1.2)=0.88$; stepping from the perturbation instead would give 1.08.

**What the author code actually keeps.** Each pass reads the same incoming state and reuses the same per-worker stochastic key and augmented batch. The release returns the running state from the first, unperturbed pass and logits from the second pass. For a running mean starting at 10, retention factor 0.9, and batch means 1 then 3, the stored state is 9.1. Using the second state would give 9.3; feeding the first state into the second and saving it would give 8.49. The logged training loss uses cross-entropy of outer logits. Evaluation averages workers' running states and calls the model with immutable state and training disabled. These details matter for both dropout and batch normalization. In an in-place implementation restore weights from a saved base on every exit, including exceptions; an immutable temporary copy has no restoration dependency. [Forward, state selection and metrics](https://github.com/google-research/sam/blob/dae9904c4cf3a57a304f7b04cecffe371679c702/sam_jax/training_utils/flax_training.py#L496-L583) · [Evaluation](https://github.com/google-research/sam/blob/dae9904c4cf3a57a304f7b04cecffe371679c702/sam_jax/training_utils/flax_training.py#L599-L640)

Google regularizes the objective *inside both passes*, including biases and normalization parameters by default; an option excludes leaves with at most one dimension. For flat data loss at $w=1$ with $\kappa=2,\rho=0.1$, paper-mode ascent chooses zero then applies a base decay gradient of 2. Release mode perturbs to 1.1 because of decay alone and supplies 2.2 before clipping. The default optimizer is Nesterov momentum 0.9, its default global gradient clip is 5 after cross-worker averaging, and the SAM radius defaults to **zero**. Group synchronization also defaults off. The code supports RMSProp and optional exponential moving averages; neither is needed to define SAM. The portable failure guard above is additional behavior. A faithful checkpoint contains the unperturbed optimizer target, its counters and momentum, running statistics, and any configured moving average. Exact replay also needs the input ordering, augmentations and random streams. The release folds the optimizer step into its model key, while its seed flag does not control dataset shuffling. [Release options and optimizer](https://github.com/google-research/sam/blob/dae9904c4cf3a57a304f7b04cecffe371679c702/sam_jax/training_utils/flax_training.py#L43-L92) · [Decay, clipping and update](https://github.com/google-research/sam/blob/dae9904c4cf3a57a304f7b04cecffe371679c702/sam_jax/training_utils/flax_training.py#L496-L568)

### 3. Train, export, fine-tune and optionally bootstrap labels

Inputs are a labelled training stream with stable example IDs, a model initializer, schedule, fixed horizon, and held-out data. A checkpoint includes backbone parameters, head parameters and running state. Specify an ordered class vocabulary, trainable coordinates, and whether the saved head's label meanings agree. EVAL uses synchronized or averaged running statistics appropriate to the model, with inference-mode preprocessing and no dropout. When the downstream task changes, copy compatible backbone parameters and buffers and initialize a new classifier. Use frozen batch-normalization running statistics in both passes for the published EfficientNet fine-tuning recipe. Each evaluation split contains one label per unique example ID. A pseudo-label below is an explicit hard-argmax convention for the paper's description of labels predicted by a first model; its exact historical encoding was not established from the image training caller.

~~~text
FIT(initialization, train, settings):
    initialize a new model or load the specified checkpoint
    if fine-tuning and output vocabulary/order changes: initialize matching new head
    initialize the base optimizer for this run; restore its state only for a true resume
    for each training step up to the prespecified horizon:
        draw one partitioned, augmented batch, derive keys from run, step and worker
        outcome = STEP(current base state, batch, keys, settings)
        if outcome failed: return FAILED(reason), no candidate for evaluation
        current base state = outcome.committed_state
    return SUCCESS(base parameters, inference-ready running state, class vocabulary)

PREDICT(successful_model, examples):
    for each ID in examples, in deterministic inference mode:
        logits = model(example)
        reject nonfinite output before selecting a class
        predicted[ID] = smallest class index attaining maximum logit
    return predictions keyed by original example ID

TRAIN_AND_EVALUATE(train, evaluation, initialization, settings, bootstrap):
    first = FIT(initialization,train,settings)
    if first failed: return failed
    model = first
    if bootstrap:
        labels = PREDICT(first, all original training examples)
        if prediction failed or ID coverage mismatches: return failed
        copied_train = training inputs relabelled by lookup of their own ID
        model = FIT(new random initialization,copied_train,settings)
        if model failed: return failed
    predictions = PREDICT(model,evaluation)
    if prediction failed, evaluation is empty, or prediction/label ID sets differ:
        return UNAVAILABLE
    score = number of wrong predictions / number of distinct evaluated example IDs
    if score nonfinite: return UNAVAILABLE
    return SUCCESS(model,score)
~~~

For training IDs 91 and 14, predicted classes obtained in order 14 then 91 must be joined by ID before the second training run; shuffling storage may otherwise swap their targets. The original ensemble-free SAM predictor uses only the selected unperturbed weights and running state. Bootstrapping adds a complete fit on replacement labels, and a separate validation split with clean labels was used for the noisy-CIFAR radius sweep. It is inappropriate to claim label-free model selection from that result. [Paper §3.3 and Appendix C.1](https://arxiv.org/pdf/2010.01412v3)

For a new classification task, a pretrained 1,000-way ImageNet head can be reused only if its output semantics agree. An unrelated 1,000-class vocabulary still needs conversion or replacement. The release uses class count as its shortcut. For EfficientNet-B7 the paper initializes a new head for other tasks, fine-tunes with $\eta_{\max}=0.016$, batch 1,024, cosine decay for 5,000 steps, momentum 0.9, decay $10^{-5}$ and frozen batch-normalization statistics. For EfficientNet-L2 it halves batch and rate and adjusts step count. For ImageNet itself the original head is retained, and the paper specifies ten epochs with rate 0.1 and $\rho=0.05$; the released README contains a separate example with $\rho=0.1$. These settings transfer with the checkpoint, task and scale that produced them. [Paper §3.2 and Appendix C.2](https://arxiv.org/pdf/2010.01412v3) · [Checkpoint loader](https://github.com/google-research/sam/blob/dae9904c4cf3a57a304f7b04cecffe371679c702/sam_jax/imagenet_models/load_model.py#L136-L160) · [Release examples](https://github.com/google-research/sam/tree/dae9904c4cf3a57a304f7b04cecffe371679c702)

### 4. Measure neighborhood sensitivity on a fixed model

Inputs are a successful frozen checkpoint, disjoint fixed groups of evaluation examples, nonnegative radius $\rho$, integer $K\ge1$ and ascent step length $\alpha>0$. This is a portable Euclidean projected-ascent diagnostic for the idea in §4.1 and Appendix C.6. Use the same empirical **mean differentiable loss** at every point for ascent and discrepancy; optional classification error is a separate recorded observable. Disable stochastic layers or replay their randomness identically, freeze running state, and keep all trial evaluations off the training state. The $n$-weighted output is a lower estimate of the exact grouped maximum-minus-base loss, not a generalization bound. ASCENT returns the block 1 Euclidean direction over all trainable coordinates.

~~~text
MEASURE_RISE(model,groups,rho,K,alpha):
    if groups empty or any group empty, or checkpoint parameters or buffers nonfinite:
        return unavailable without modifying the checkpoint
    weighted_sum = 0; count = 0
    for group G:
        L0 = mean evaluation loss on G at model.w
        if L0 nonfinite: return unavailable
        e = zeros_like(model.w); best = L0
        for k = 1..K:
            g = gradient of mean loss on G at model.w+e
            if g nonfinite: return unavailable
            e = e + ASCENT(g,alpha,2,all trainable coordinates)
            if e nonfinite: return unavailable
            if stable_L2_norm(e) > rho: e = rho * unit_L2_direction(e)
            if projected e or trial weights model.w+e nonfinite: return unavailable
            trial = mean evaluation loss on G at model.w+e
            if trial nonfinite: return unavailable
            best = max(best,trial)
        weighted_sum += size(G)*(best-L0)
        count += size(G)
    return weighted_sum/count if aggregate is finite, otherwise unavailable
~~~

For $L(w)=w^2/2$, $w=1$, $\rho=0.2$, $K=1$, $\alpha=0.5$, projection caps the temporary point at 1.2 and returns $0.72-0.50=0.22$. Starting at $w=0$ with the zero-gradient policy returns zero even though the exact rise is 0.02. This is an achievable test value on the specified data. Radius, coordinate scaling, grouping, data, search initialization and step count must match when comparing checkpoints. An uncalibrated rise from a different architecture has no fixed numerical meaning. [Paper §4.1, Appendix C.6 and Table 11](https://arxiv.org/pdf/2010.01412v3)

## Use, cost and a candidate modification

The natural first trial keeps the task's current loss, model and positive baseline, then adds a radius. The authors tried $\{0.01,0.02,0.05,0.1,0.2,0.5\}$ for CIFAR using held-out training data. For WideResNet-28-10 at 200 epochs their chosen rates were 0.1, decay 0.0005, and radii 0.05/0.1 for CIFAR-10/100. Their global batch 256 was split over eight accelerators in the CIFAR experiments, so a local perturbation saw 32 examples. The ImageNet recipe used global batch 4,096, initial rate 1.0, cosine decay, momentum 0.9, label smoothing 0.1, decay $10^{-4}$, and a radius 0.05 selected on the 100-epoch ResNet-50. These are specific schedules. On a newly scaled model, fix a well-tuned ordinary optimizer and its warmup in the first comparison, include $\rho=0$, and inspect validation error against radius for the declared group size. If both training loss and validation error worsen throughout the radius sweep, compare a smaller radius with a separately retuned peak learning rate before investing in more steps. Changing shard size also requests a fresh radius comparison. [Paper §3.1 and Appendix C.1, Tables 6–7](https://arxiv.org/pdf/2010.01412v3)

The positive-radius path uses two forward/backward evaluations per attempted update, one base-optimizer update and ordinary single-model inference. Temporary parameters, gradients and saved state need $O(P)$ additional working storage for $P$ trainable values in a straightforward implementation, plus activation memory for a pass. One can release the first tape before creating the second. Outer gradients must be aggregated across workers. A shared or grouped first direction adds another gradient reduction; local ascent omits it. Count complete training, validation, retries and any bootstrap second fit when comparing wall time. If the application permits only a frozen feature extractor, no labels or differentiable objective are available, and no adaptable parameters exist, there is no SAM update to make. Radius zero should reproduce the chosen single-pass optimizer and state policy. [Paper §3.1 and Algorithm 1](https://arxiv.org/pdf/2010.01412v3)

### 5. Restrict the *perturbation*, while training the full network

Inputs are a model with trainable normalization scales and offsets, a declaration of those coordinates $M_{\rm norm}$, and disjoint training, validation and test records. Running means and variances are buffers and do not belong in this mask. Müller et al. proposed normalization-only perturbations (SAM-ON). The procedure below gives a matched implementation and model-selection experiment. It leaves the outer trainable set intact. A missing or empty normalization mask makes that candidate unavailable. Use the same class protocol, augmentation, initialization distribution, horizon, outer optimizer settings, split and inner grouping in all candidates; supply comparable prespecified radius grids that permit a different optimum per mask. Tie rules are fixed ahead of time.

~~~text
COMPARE_MASKS(train,valid,test,settings,grid_all,grid_norm,paired_seeds):
    require nonempty train, valid, test, seeds and grids
    define arms = {baseline: radius zero, all: grid_all, norm_only: grid_norm}
    for each arm:
        set M = all trainables, except norm_only uses only normalization affine trainables
        if M is empty: mark arm unavailable and continue
        for each radius in this arm, in its predefined order:
            for each paired seed:
                record[seed] = TRAIN_AND_EVALUATE(train,valid,same-seed initialization,
                                       settings with this M and radius,bootstrap=false)
            if any seed missing, status != SUCCESS, or validation score nonfinite:
                mark this radius unavailable and continue
            store per-seed validation scores and models, plus mean validation score
            if the mean is nonfinite: mark this radius unavailable
        choose eligible radius with lowest mean validation error, ties by grid order
        if none eligible: mark arm unavailable
    for each selected arm and its selected per-seed models:
        for each required seed, run PREDICT and check success and exact coverage of test IDs
        if any record missing, nonfinite or incomplete: mark arm's test result unavailable
        else store per-seed error fractions against labels looked up by the same IDs
        if any test score nonfinite: mark arm's test result unavailable
    independently time each selected arm on disposable copies of the same start state:
        use identical hardware, batches, update count, precision and warmup
        measure synchronized complete STEP time and peak device memory after warmup
        if any warmup or measured update fails: discard that timing pair as unavailable
    return selected radii, per-seed validation/test errors, complete-step times,
           peak memory, and paired differences with matching valid seed/measurement coverage
~~~

With trainable $(a,b)=(1,0)$, loss $(a+b)^2/2$, and $M=\{b\}$, a Euclidean radius 0.1 gives $\epsilon=(0,0.1)$. The outer gradient is $(1.1,1.1)$, so both $a$ and $b$ move under ordinary gradient descent. Treating the inner mask as an optimizer freeze would suppress the update to $a$ and test a different intervention. No new model parameters or checkpoint conversion are needed. A selective ascent can reduce some first-gradient or communication work only if the implementation actually avoids it. Backpropagating to an early normalization layer still traverses the downstream network, and the second pass still trains everything.

Müller et al.'s Table 1 gives a concrete reason to test the mask and augmentations separately. For a ResNet-56 on CIFAR-100 with basic augmentations, all-weight versus normalization-only SAM gives mean test accuracy 75.07 versus 75.58% over three seeds. With AutoAugment added the ordering reverses, 76.33 versus 76.02%. Radii were selected for each variant. The comparison supports selective perturbation as a plausible option, without isolating a universal cause of SAM's gains. Report the paired validation ranking, held-out errors and measured complete-step cost separately. A useful engineering criterion is to retain the smaller mask when it meets a prespecified accuracy margin at a worthwhile actual cost reduction, or produces better held-out accuracy under the same resource budget. Those outcomes remain unmeasured for the proposed application. [Müller et al., Table 1 and Appendix A](https://papers.nips.cc/paper_files/paper/2023/file/da909fc3893d272f26fd9db82e09d954-Paper-Conference.pdf)

The evidence here covers the supplied paper and its appendices, the pinned Google image release and published comparisons. Tables and curves are author measurements. The gradient examples are analytical; no training, spectral estimation or wall-time reproduction was run. Dataset order on a specific cluster, every historical noisy-label encoding detail, and benefits on a new architecture remain unresolved. Sources
