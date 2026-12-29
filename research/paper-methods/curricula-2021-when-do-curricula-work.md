# When do curricula work?

In a supervised image classifier with enough time to train on clean labels, Wu, Dyer and Neyshabur found little reason to pay for an easy-to-hard ordering. With only 352 or 1,760 student updates on CIFAR-100, or with substantial label noise, the ordering earned a different verdict. The important qualification is **what the budget pays for**. A precomputed ranking may already exist. Commissioning forty teacher fits to accelerate one short student run changes the investment. The other qualification is **which examples actually reach the optimizer**. A schedule that rarely admits difficult images can act as a data filter, even if the order of presentation has little value. [Supplied paper, Sections 4–6](https://arxiv.org/pdf/2012.03107v3) · [Author release](https://github.com/google-research/understanding-curricula/tree/9e6774b48587b4a24affc61edec3d524ac378aa7)

## What the study changes

A teacher is a reference classifier used to measure example difficulty. The student is a fresh classifier trained on the resulting batches. It retains the ordinary image representation, classifier, loss and prediction rule. The study asks two questions. Under ordinary training, do models acquire the same examples early? When we deliberately change which examples the optimizer can see, does the resulting classifier predict new labels more accurately?

Hacohen and Weinshall had already combined a difficulty score with a schedule that grows a pool of eligible examples. Wu and colleagues retain that mechanism and compare directions, six schedule families, search-matched full-data runs and different resource and label conditions. Their contribution is evidence about when these choices matter. Static ranking requires neither a new network layer nor a learned controller. Online selection by the student's current losses would change which examples can enter next and incurs a different measurement cost. [Predecessor, Sections 2–3](https://proceedings.mlr.press/v97/hacohen19a/hacohen19a.pdf) · [Supplied paper, Sections 1–3 and Appendix A](https://arxiv.org/pdf/2012.03107v3)

### What counts as easy?

A reference model can score an image by its loss on its own training set at a named checkpoint. A different measure is the first checkpoint from which the image stays correctly classified until the end of observation. For a reference horizon $E$, an image still wrong at $E$ gets sentinel $E+1$. An image correct from initialization gets zero when initialization is included. Section 2 defines this onset. Appendix Algorithm 3 adds the mean cross-entropy over checkpoints 1 through $E$ to the onset. A large mean loss can move an example across epoch groups. Figure 3 uses loss snapshots at epoch 10 and describes averaging learned epochs across five seeds. A single late loss snapshot can lose discrimination as the training set is memorized. [Supplied paper, Sections 2–3.1, Algorithms 2–3 and Figures 2–3, 11–13](https://arxiv.org/pdf/2012.03107v3)

The consistency score asks a different question. How often does a classifier trained on *other* examples correctly name this one? At fixed training-set size $n$, the target is the expected indicator of a correct prediction over eligible training subsets and training randomness. Jiang and colleagues' published scalar also averages across sampled sizes. Their public CIFAR scores use the original 50,000-image order. Wu's loss proxy instead averages held-out cross-entropy, typically training on three folds and scoring the fourth. Agreement is high for easy examples, while loss is low. Two classifiers can both predict the right label and assign different losses to it. With equal folds, held-out accuracy here estimates agreement at one training size. With unequal folds it averages over the actual complement sizes. For five records split into groups of three and two, these sizes are two and three. Neither calculation reconstructs the original size-averaged archive exactly. [Original definition, Equations 1–3](https://proceedings.mlr.press/v139/jiang21k/jiang21k.pdf) · [Public scores and ID mapping](https://pluskid.github.io/structural-regularity/) · [Supplied paper, Algorithm 4](https://arxiv.org/pdf/2012.03107v3)

The release defaults to Jiang's downloadable scores. Its order-file instructions say that the paper used loss-proxy rankings. The main text uses “c-score” for the sweep and explicitly recomputes it when labels change. The clean-data score archives are available. The release supplies code to generate the proxy ranking, without the original generated clean and noisy ranking files or a manifest tying every plotted run to a score file. That distinction matters when reusing a subset or changing labels. [Release order files](https://github.com/google-research/understanding-curricula/blob/9e6774b48587b4a24affc61edec3d524ac378aa7/orders/README.md) · [Scoring script](https://github.com/google-research/understanding-curricula/blob/9e6774b48587b4a24affc61edec3d524ac378aa7/loss-based-cscore.py#L76-L156)

## Reading the experiments

| Comparison | Observation | Decision it supports |
|---|---|---|
| Implicit order, CIFAR-10 | In Figure 2, rows are images and columns are 142 combinations of architecture and optimization. Rank correlations form blocks by model family. Figure 3 shows agreement among ordinary reference scores, with weaker agreement under a hard-first presentation. | A rank can transfer across related classifiers. Agreement with another ranking does not measure a gain in test accuracy. |
| Standard CIFAR-10 and CIFAR-100 | ResNet-50, 45,000 fitting images, 5,000 for validation, batch size 128, nominally 35,200 student updates. Across 180 schedules and three directions, each with three seeds, the best paced results did not significantly improve on the authors' search-adjusted full-data comparisons. | Use the full-data baseline if this is the operating regime. A best-of-sweep result against one ordinary run is weak evidence for ordering. |
| Short CIFAR | At 17,600 updates, little advantage remained. At 1,760 and 352, easy-first performed better on CIFAR-100. At 352, random pacing also helped. The learning rate decayed over each shortened horizon. At 352 steps, Figure 6's bars give roughly 7% test accuracy for the best easy-first schedule, 5.6% for random-paced and 3.5% for the mean of the top three full-data runs. These are visual readings, with substantial variation in the easy-first bar. | A small eligible pool alone can help. Compare easy and random with the same pace. Report the teacher cost outside and inside the target budget. |
| Artificially noisy CIFAR-100 | The authors permuted the available labels for fractions 0.2, 0.4, 0.6 and 0.8, recomputed difficulty and compared at the usual horizon. Easy-first led across these settings. The favored step or slow exponential schedules at 20% and 60% restricted exposure to high-loss images. Figure 8 prints $71.5\pm0.7$ and $54.6\pm0.6$ percent accuracy for the respective selected step curves. | Delayed or reduced exposure to suspect labels is plausible. A high loss does not certify corruption, and this experiment did not identify every bad label. |
| Food-101 and Food-101N | Food-101 showed no significant standard-time advantage at $296\times100$ updates. Easy-first led at $296\times5$ updates. On the larger, naturally noisy Food-101N it led at 121,100 updates. The two latter comparisons used 72 schedules per direction. Food-101N used a single fixed seed and shared the Food-101 evaluation images. | The change of regime transferred to a second image domain. The natural-noise result has limited seed replication and does not calibrate results on other noise processes. |

In Figure 5, points spread along the test-accuracy axis; color groups show directions and shapes identify schedules. The blue group gets 180 chances to produce a winning configuration. The authors compare against the mean of 540 ordinary runs, the best mean among 180 triplets, and the mean of the top three individual ordinary runs. In Section 3.2 the main grid is six families times $a\in\{0.01,0.1,0.2,0.4,0.8,1.6\}$ times $b\in\{0.0025,0.1,0.2,0.4,0.8\}$. Appendix heatmap captions list a different grid at some upper endpoints; a complete run manifest would be needed to resolve the discrepancy. The three ordinary baselines answer different questions about selection. Configuration and stopping time were selected by validation performance and the corresponding test score reported. Figure 6 shortens the student run. In Figure 9, held-out loss moves away from zero when the teacher has fewer training epochs or labels receive more noise. That observation motivated the authors' comparison between the two regimes. A shift in the distribution does not reveal which individual labels are wrong. Figure 10 compares the Food conditions with a separate scale in each panel. The study reports over 25,000 fits across its investigations, without establishing how much total computation a new user will save. [Supplied paper, Figures 2–10, Sections 4–6 and Appendix B](https://arxiv.org/pdf/2012.03107v3)

## From a score to an actual optimizer step

The paper describes uniform minibatches from an expanding prefix. Algorithm 1 wraps a training epoch around each prefix. Appendix B and the released classifier refresh the prefix after a pass through the previous one, according to *elapsed optimizer updates*. The portable version below follows that pass boundary and stops at exactly the declared horizon. The release can complete a pass beyond the horizon. The ordering is a rule for **eligibility**, not a requirement to show sorted images consecutively. [Training loop](https://github.com/google-research/understanding-curricula/blob/9e6774b48587b4a24affc61edec3d524ac378aa7/main_w_test.py#L94-L214) · [Class balance and pacing](https://github.com/google-research/understanding-curricula/blob/9e6774b48587b4a24affc61edec3d524ac378aa7/utils/utils.py#L204-L297)
### 1. Score the original training IDs

**Inputs and primitives.** An ID identifies one immutable record $(x_i,y_i)$ in the fitting split $I$. $y_i$ is the available training label, possibly wrong. `infer` evaluates a frozen classifier on a deterministic image view and returns class logits. The cross-entropy is $\operatorname{CE}(z,y)=\log\sum_k e^{z_k}-z_y$. The function `class(z)` chooses the lowest index with maximal logit. `fit_reference(S,E,seed,recipe)` initializes a new classifier and optimizer and performs $E$ full shuffled passes on $S$, with augmented images, observed labels and minibatch-mean cross-entropy. Its callbacks supply a frozen evaluation view at initialization and at the end of each pass, including normalization buffers. Each score calculation uses one declared recipe, checkpoint horizon and seed policy. No student gradient reaches any score. The epoch or proxy-loss outputs below use increasing values for increasing difficulty. The caller below supplies a reference recipe for the four-fold comparison, using a fresh ResNet-18, batch size 256, stochastic gradient descent with rate 0.1, momentum 0.9 and weight decay $5\times10^{-4}$, 30 passes, one cosine decline over those passes, and deterministic held-out views. This combines the reported model, duration and cosine with sample-code batch and optimizer settings as an explicit tutorial choice. A trajectory investigation can pass a different declared recipe, such as the VGG-11 or ResNet-18 used in Section 3.1.

```text
fit_reference(S, E, seed, recipe):
    model = initialize(recipe.architecture, seed.model); v = zeros_like(parameters)
    emit immutable evaluation snapshot at 0
    for e = 0..E-1:
        eta = recipe.peak_lr*(1+cos(pi*e/E))/2
        ids = random_permutation(S, seed.pass(e))
        for batch in consecutive chunks of up to recipe.B IDs from ids:
            model.train()
            z = model([augment(x[i], seed.aug(e,i)) for i in batch])
            L = mean(CE(z[j], y[batch[j]]) over batch positions j)
            g = gradient(L, model.parameters)
            v = recipe.momentum*v + g + recipe.decay*model.parameters
            model.parameters -= eta*v
        emit immutable evaluation snapshot at e+1
    return emitted stream indexed by completed pass        # consume online if desired

trajectory_scores(I, E, seed, recipe):                  # E >= 1
    ref = fit_reference(I, E, seed, recipe)             # read callback states in time order
    for i in I:
        z0 = infer(ref.at(0), x[i])
        onset[i] = 0 if class(z0) == y[i] else E+1
        total_loss[i] = 0
    for e = 1..E:
        for i in I:
            z = infer(ref.at(e), x[i])
            snapshot_loss[e,i] = CE(z, y[i])
            total_loss[i] += snapshot_loss[e,i]
            if class(z) != y[i]: onset[i] = E+1
            else:                onset[i] = min(onset[i], e)
    for i in I: appendix[i] = onset[i] + total_loss[i]/E
    return snapshot_loss, onset, appendix       # choose a checkpoint or one score column

crossfit_scores(I, K, R, Eref, seed, recipe):           # 2 <= K <= |I|, R >= 1
    for i in I: losses[i], correct[i], count[i] = 0, 0, 0
    for r = 1..R:
        F = split a seeded permutation of I into K nonempty disjoint near-equal folds
            using seed.partition(r); each ID belongs to exactly one fold
        for j = 1..K:
            held = F[j]
            ref = fit_reference(I minus held, Eref, seed.fit(r,j), recipe).at(Eref)
            for i in held:
                z = infer(ref, x[i])
                losses[i] += CE(z, y[i])
                correct[i] += integer(class(z) == y[i])
                count[i] += 1
    require count[i] == R for all i
    return {i: losses[i]/R}, {i: 1 - correct[i]/R}
    # output 1: held-out loss proxy; output 2: held-out error averaged over the actual complement sizes

archived_difficulty(I, archive, source_index):
    require original dataset and label version match the archive
    require distinct original indices for every retained ID; all are in range
    for i in I:
        k = source_index[i]                    # original dataset index, never local row number
        require archive.labels[k] == y[i] and 0 <= archive.scores[k] <= 1
        d[i] = 1 - archive.scores[k]           # high agreement means easy
    return d
```

### 2. Build an order and expose a prefix

**Inputs and conventions.** $d$ contains finite difficulty values for all retained fitting IDs. A fixed ID breaks equal-score ties. `policy` is either `global` (Algorithm 1) or `release` (class-interleaved easy order followed by the selected direction). $T\ge1$ counts optimizer updates, $N=|I|>0$, $a\ge0$, $0\le b\le1$, and $t$ counts completed updates. $m\ge1$ is the minimum prefix count. The sample code uses $m=256$, even with batch size 128. A smaller $m$ changes the experiment and can yield incomplete batches. For the six pacing families $c=10$ is fixed. Values at or beyond full eligibility are clamped before computing exponentials.

```text
make_order(I, y, d, policy, direction, rng):
    if direction == "full": return sorted(I)    # caller will use the whole set
    O = sorted(I, key=(d[i], i))                # ascending difficulty
    if policy == "release":
        pos = {ID: original position in O for each ID in O}
        for each observed class c: Q[c] = [i in O where y[i] == c]
        O = []
        for k = 0..max(length(Q[c]))-1:
            group = [Q[c][k] for c with k < length(Q[c])]
            append to O all IDs in group sorted by pos
    if direction == "hard": O = reverse(O)
    if direction == "random": O = random_permutation(O, rng)    # exactly once
    if direction == "class_random":             # proposed control, takes the easy order O
        for each observed class c:
            slots = [j in 0..length(O)-1 where y[O[j]] == c]
            replacement = random_permutation([O[j] for j in slots], rng.for_class(c))
            for k = 0..length(slots)-1: O[slots[k]] = replacement[k]
    return O                                    # "easy" keeps O

prefix_count(t, T, N, family, a, b, m):
    if a == 0 or b == 1: return N
    u = t/(a*T)
    if u >= 1: return N
    if family == "step":      h = 0
    if family == "root":      h = sqrt(u)
    if family == "linear":    h = u
    if family == "quadratic": h = u*u
    if family == "exp":       h = expm1(10*u)/expm1(10)
    if family == "log":       h = 1 + log(u + exp(-10))/10
    raw = floor(N*(b + (1-b)*h))
    return min(N, max(m, raw))
```

### 3. Train the classifier and predict

**Inputs and primitives.** The training plan is an ordered list of minibatches. Each occurrence carries an ID and a distinct augmentation key (the pass and within-pass position can generate it). The input tensors for a batch of $n$ images have first dimension $n$, the logits have shape $n\times C$ and targets are $n$ integers. All batch-size and horizon arguments are positive. The student starts with a specified full model state, zero momentum buffers and training-mode normalization. The optimizer below uses classical momentum and coupled weight decay, the same parameter treatment in both comparison arms. The portable plan uses exact update caps and sampling without replacement within each pass. `seeds` separates order, pass shuffle, augmentation and model randomness.

```text
plan_batches(I, y, d, policy, dir, family, a, b, m, B, T, seeds):
    O = make_order(I, y, d, policy, dir, seeds.order)
    plan = []; pass_no = 0
    while length(plan) < T:
        t = length(plan)
        n = length(I) if dir == "full" else prefix_count(t,T,length(I),family,a,b,m)
        ids = random_permutation(O[0:n], seeds.pass(pass_no))
        for offset in 0, B, 2*B, ... below n:
            batch = [(ids[j], seeds.aug(pass_no,j)) for j = offset..min(offset+B,n)-1]
            append batch to plan
            if length(plan) == T: break
        pass_no += 1
    return plan

fit_student(plan, initial_model, peak_lr, momentum, decay, model_seed, V, checks, resume=none):
    T = length(plan)
    if resume is none:
        model = independent_copy(initial_model); v = zeros_like(model.parameters)
        set model randomness from model_seed
        start = 0; best = none; best_acc = -infinity; best_step = none
    else:
        require identical plan, fitting/validation data, model and optimization/check settings
        (start, model, v, rng_state, best, best_acc, best_step) = read last committed state
            from resume; restore rng_state before the next model or data operation
    for t = start..T-1:
        model.train()
        batch = plan[t]; xbatch = [augment(x[i], key) for (i,key) in batch]
        labels = [y[i] for (i,key) in batch]   # fetch from the same original records
        Z = model(xbatch)                       # running normalization statistics advance
        L = sum(CE(Z[j], labels[j]) for j in 0..length(batch)-1) / length(batch)
        g = gradient(L, model.parameters)
        eta = peak_lr*(1 + cos(pi*t/T))/2       # reaches zero after T completed updates
        v = momentum*v + g + decay*model.parameters
        model.parameters -= eta*v
        if t+1 in checks:                       # same update indices for every arm; T included
            model.eval()
            acc = mean(class(model(eval_view(xv))) == yv for (xv,yv) in V)
            if acc > best_acc:
                best_acc = acc; best = independent_copy(model); best_step = t+1
        if saving a resumable checkpoint at this completed boundary:
            atomically save (t+1, model including buffers, v, current random states,
                             best as an independent snapshot, best_acc, best_step)
            with the immutable plan and configuration identity
    return best, independent_copy(model)        # validation winner (earliest tie), fixed endpoint

predict(model_snapshot, images):
    model_snapshot.eval()
    return [class(model_snapshot(eval_view(x))) for x in images]
```

### 4. Test timing with exactly matched exposure

**Inputs and comparison.** The proposal reorders whole batches only among slots of equal length. $V$ is held out before scoring and $H$ is the untouched labeled test set. A budget comparison fixes the criterion (here, test accuracy at step $T$), model initialization, order recipe, peak rate, update count, and number of validation looks. Use new independent paired seeds for uncertainty. The following example chooses the first returned cross-fit score, an easy order and a step schedule. The paper comparisons can also pass `full`, `random` or `hard` to the same planner. A second proposed control keeps the class sequence of the easy order while scrambling IDs inside each class. In this block all comparisons use a common split and fixed configuration. Report the held-out effects of preregistered arms together, without selecting among them on the test set.

```text
timing_comparison(I, V, H, constants, seed):
    d, held_error = crossfit_scores(I,K,R,Eref,seed.reference,recipe)
    P = plan_batches(I,y,d,"release","easy","step",a,b,m,B,T,seed.plan)
    Q = copy of P
    for n in unique batch lengths in P:
        slots = [j for j = 0..T-1 if length(P[j]) == n]
        src = random_permutation(slots, seed.timing(n))
        for k = 0..length(slots)-1: Q[slots[k]] = P[src[k]]
    C = plan_batches(I,y,d,"release","class_random","step",a,b,m,B,T,seed.plan)
    initial = initialize_classifier(seed.init)   # same parameters and buffers
    for name,A in [("easy",P),("time_shuffle",Q),("class_random",C)]:
        best, endpoint = fit_student(A,initial,peak_lr,momentum,decay,seed.model,V,checks)
        preds = predict(endpoint, [x for (x,y) in H])
        acc[name] = mean(preds[j] == H[j].y for j in H.indices)
    return acc["easy"]-acc["time_shuffle"], acc["easy"]-acc["class_random"]
    # constants supply recipe,K,R,Eref,a,b,m,B,T,peak_lr,momentum,decay,checks
```

## Worked decisions and boundaries

**Loss and forgetting.** Suppose an image is wrong at initialization, correct at epoch 1, wrong at 2, correct at 3 and remains correct at 4. The loop sets its onset to 1, resets it to 5, then sets it to 3. With losses $0.4,2.4,0.3,0.1$, Algorithm 3 returns $3+3.2/4=3.8$. An example wrong at the last checkpoint has onset 5 even if it was correct earlier. If a held-out binary example has true-label probabilities $0.9$ and $0.6$ from two excluded fits, both are correct. Fixed-size held-out error is zero, but the average loss is $[-\log(0.9)-\log(0.6)]/2\approx0.308$. Predicting the training image with a teacher that fitted it answers the snapshot-loss question instead.

**Class balance and a real minibatch.** Suppose the global easy order is $[A_0,B_0,C_0,D_1,E_1,F_1]$, with subscripts denoting observed class. The release-style easy order is $[A,D,B,E,C,F]$ because the first round takes one example from each class. With $N=6,T=4,a=0.5,b=1/3,m=1,B=2$ and step pacing, the first two passes each draw the two IDs $A,D$ once. At update count 2 all six become eligible. A possible plan is $[D,A]$, $[A,D]$, $[F,B]$, $[E,A]$. The last pass stops early, so $C$ never contributes a gradient. A globally sorted two-image prefix would have contained $A,B$, both class 0. With a binary intercept at zero, a two-image balanced batch gives a mean derivative of zero, while the two class-0 images give $+0.5$ for the class-1 logit. Momentum zero at entry and a positive learning rate therefore give different first updates. The trained classifier can predict any unseen image without its label, teacher or rank.

**Pacing.** $b$ controls starting eligibility. $aT$ is the nominal time of full eligibility; $a>1$ can keep part of the data out for the entire run. For $a>0$ and $0\le u=t/(aT)<1$, root admits data faster than linear, quadratic slower. Exponential is very late and log very early. The printed step rule adds $N\lfloor u\rfloor$ to $Nb$; taking a dataset slice caps the result at $N$. The log formula can reach the cap fractionally before $u=1$; the integer-count clamp covers it. For $N=1{,}000,b=0.1$, the release's minimum 256 already admits 25.6% at the start. With $b=0$, a positive minimum prevents an empty pass. $a=0$ is an explicit full-data special case in the paper and portable version; the release helper divides by $aT$ in several branches. A full prefix recovers the ordinary sampling distribution under the same batch convention, although a different initial permutation may yield a different seeded trajectory.

**Timing versus exposure.** Flatten the worked plan and $A$ has three appearances, $D$ two and $B,E,F$ one each. Batch permutation can place $[F,B]$ first, exposing them at peak learning rate while preserving every ID's count, augmentation, batch companions and denominator. The shuffled endpoint measures sensitivity to batch chronology and its interaction with the learning rate, momentum and running statistics. It cannot isolate an intrinsic benefit of “easy” subject matter. A full-data comparison alone also changes multiplicities. A random fixed ranking with the same pace holds the prefix *sizes* fixed but changes which IDs are repeated. If checking validation-selected snapshots, the two winners can have different exposure counts before their selected stops. Compare at the common endpoint for this question. A permutation with one batch per size group, or one that repeats the original order, has no timing contrast. Inspect displacement and repeat across independent permutations and student seeds.

For a two-update endpoint trace, let a binary classifier use logits $[0,w]$, start at $w=0$, and use zero momentum and weight decay. Let the two singleton batches have observed labels 1 and 0. A step schedule with $N=T=2$, $a=b=0.5$, $m=B=1$ can admit the first example alone, then draw the second from the full pool. With peak rate $0.2$, the two rates are $0.2$ and $0.1$. The derivative is $\sigma(w)-y$, where $\sigma$ is the logistic function. With order $(1,0)$, $w$ becomes $0.1$, then $0.1-0.1\sigma(0.1)\approx0.0475$ and the endpoint predicts class 1. Reversing the two batches changes the path to $-0.1$ and then roughly $-0.0475$, predicting class 0. Both students saw each label and image exactly once. Fixed augmentation keys keep views paired in a real classifier; stochastic model layers still operate at their new positions in the trajectory.

## How to use the result

- **Ordinary clean classification.** Start with full-data shuffled training. For a suspected short-horizon effect, retain the host classifier, initialization and augmentation. Predeclare the update limit and target metric. Compare full data, random-paced, easy-paced and hard-paced on the same split with common hyperparameters and checkpoint looks. Test a fixed top-subset baseline if the best schedule excludes most difficult examples. Apply the exposure-matched comparison if easy-first beats random but unequal repeat counts could explain the advantage.
- **Limited student time.** Start with a cheap or already licensed-for-use training-only score and one step schedule where $b$ is large enough for useful class coverage and $aT$ leaves time after expansion. An independent random order is the first control. Track unique examples, per-class counts, repetitions and completed updates. To price the difficulty scores, compare the easy order with the class-matched random arm. For the six-image example, a within-class shuffle can produce $[C,F,A,D,B,E]$. Every prefix has the same class sequence as the easy order, whereas a single global shuffle can start with two class-0 examples. The class-matched contrast measures which IDs are favored inside the same observed-class slots, including the resulting differences in exposure. If easy-first only beats global random, class coverage is a competing explanation. If the class-matched control ties easy-first, test a score-free class-interleaved sampler before paying for new teachers. If easy-first wins at fixed student steps, charge score generation, validation and search before judging wall time or total accelerator-hours. Compare against a full-data student allowed the same end-to-end compute. Reusing one score across many students can amortize its cost.
- **Possibly wrong labels.** Freeze a labeled validation and test set before ranking. Split duplicate or dependent image groups together in both outer and teacher splits. Generate corruption once on the fitting IDs, save the observed labels, and pass those same labels to the scorer, class queues and student. Hide original labels and corruption flags from those operators. Clean labels can support held-out evaluation or a separately identified oracle analysis. For a new deployment, check rare-class recall as well as aggregate accuracy. Stronger filtering can remove correctly labeled, uncommon examples. Keep the fixed-subset control at the same updates; if it matches the curriculum, the scheduling complexity has little support.
- **Domain changes.** A fixed, labeled collection with stable IDs can supply the same loss and sampling interfaces for another classifier. Recompute or audit the ordering for the target label definition, model and deployment groups. An unlabeled stream whose future items are inaccessible cannot supply the complete supervised ranking or folds before training. The paper's evidence does not resolve online selection, a changing target definition or language-model mixtures.

The CIFAR recipe uses stochastic gradient descent with momentum 0.9, an initial learning rate of 0.1, cosine decay to zero across the chosen horizon, weight decay $5\times10^{-5}$ and mixed precision. Food uses batch size 256, weight decay $10^{-5}$ and eight V100 accelerators. These are comparison anchors. There is no architectural conversion, added parameter, teacher weight transfer or inference overhead from the sampler. Keep the same parameter groups and warmup policy across arms (the paper gives no separate warmup). Evaluate with the original recipe first, then give each method equal validation trials for any peak-rate, decay, pace or horizon retuning. Changing $T$ changes $aT$ and the rate at a given absolute update. At the same fraction of the horizon the cosine multiplier is identical. A failure after retuning cannot establish which of these interactions caused it. [Supplied paper, Appendix B](https://arxiv.org/pdf/2012.03107v3)

A full score pass or checkpoint sweep costs reference forwards on all scored images in addition to reference updates. $K$ folds and $R$ repeats cost $KR$ fits and $R$ held-out forwards per ID. At four folds, ten repeats and 30 reference epochs this is 40 fits on roughly three quarters of the pool. The reference weights can be discarded after recording scores. A running sum and correctness state need $O(N)$ storage for a single trajectory, while retaining all $E$ snapshots of losses needs $O(EN)$. Sorting takes $O(N\log N)$. Normal training can stream the current pass; retaining a plan for the diagnostic uses up to $O(TB)$ occurrence records, or deterministic replay from stored seeds and order. On interruption, resume from an atomic checkpoint containing the model and normalization buffers, optimizer velocity, completed update count (the plan cursor), all random states, and the previous validation winner with its score, step and independent model snapshot. An equivalent recovery can reconstruct that winner from durable validation measurements and the matching archived weights and buffers. If the first check scored 80% and later checks scored at most 70%, recovery must still return the original 80% snapshot. Strict improvement preserves the earliest winner on ties; the fixed endpoint remains a separate return value. Reconstruct the same plan from immutable IDs, labels and scores; a changed label version or missing ID invalidates reuse. A nonfinite loss or gradient invalidates the proposed update; restore the pre-forward buffers and random states before replay so the failed batch does not count twice.

The released default weight decay is $5\times10^{-4}$. Its prefix trainer evaluates after dynamic passes, so different schedules can receive different numbers of validation looks. The sample proxy scorer constructs a scheduler without stepping it and aliases its evaluation dataset to its training dataset; the published 30-epoch cosine, unaugmented scoring description and that script therefore give different teacher recipes. The sample trajectory logger records each augmented fitting image in the forward pass before its minibatch update. Different images in one epoch can therefore see different teacher states, unlike the common frozen checkpoint in the reconstruction. The classifier's validation subset also shares training transforms (random crops and flips), even when its labels are clean. The separate test loader uses evaluation transforms. The release reseeds the NumPy generator inside each class before shuffling the random order: varying only the student seed does not independently resample that ranking for a fixed input order. The portable comparison uses separate rank seeds and deterministic validation images. The anti-curriculum branch compares against `anti_curr`, while the README uses `anti-curr`. The release chooses validation positions within a ranked list after importing scores; a teacher or archive built using the wider 50,000-image pool can include peers later assigned to validation. The portable procedure fixes the outer split first. If validation isolation matters, certify the teacher's fitting population or recompute scores on the retained pool. The original run logs, realized per-step batches, exact Food ranks and aggregate tuning or scoring times were unavailable in the inspected release. Review covers the document, pseudocode and source reconciliation. No models were trained for this report. [Release training code](https://github.com/google-research/understanding-curricula/blob/9e6774b48587b4a24affc61edec3d524ac378aa7/main_w_test.py) · [Proxy scorer](https://github.com/google-research/understanding-curricula/blob/9e6774b48587b4a24affc61edec3d524ac378aa7/loss-based-cscore.py)
