# SGDR: Stochastic Gradient Descent with Warm Restarts

When training may stop at an unknown time, a learning-rate cycle can deliver a model early and keep it available while training continues. Loshchilov and Hutter lowered the rate along a cosine curve, saved the model at the end of the cycle, then raised the rate to start the next cycle from the same weights. At a known deadline, a single cosine decline deserves a direct comparison. In their 200-epoch experiment on CIFAR-10, it gave a 28-layer wide residual network 3.86% test error. Doubling the cycle length from a ten-epoch start gave 4.03% and offered earlier checkpoints. For a deployment that can afford three predictions per input, averaging three cycle-end models from one run reduced the reported error to 3.51%. [Conference paper, §§3–4 and Tables 1–2](https://arxiv.org/pdf/1608.03983v5#page=4)

## What a restart changes

Stochastic gradient descent (SGD) computes a gradient on a minibatch. In the paper's experiments, a velocity carries some of the previous weight movement into the next update. With trainable weights $w$, minibatch objective $L$, learning rate $\eta$ and momentum $\mu$, the rule is $v' = \mu v-\eta\nabla_w L$ followed by $w'=w+v'$. The schedule controls the size of the new gradient contribution. A jump in the rate can temporarily worsen predictions, even as it allows training to explore other weights. The observations establish differences in predictive performance. They do not identify distinct local minima. The wide residual network (WRN), data, loss and momentum update were inherited. The reference WRN training recipe used Nesterov momentum. Both the reproduced step-decay baselines and the SGDR training loop used **classical momentum**. The author release calls Lasagne's `momentum`. [Paper, Eqs. 1, 3–4, §§4.1 and 5](https://arxiv.org/pdf/1608.03983v5#page=4) · [Released training function](https://github.com/loshchil/SGDR/blob/5269a615448b93d6ab5926b4402eaaf1dafca230/SGDR_WRNs.py#L243-L273)

Earlier step schedules held the rate constant and dropped it at preset epochs. Smith's cyclical learning rates already varied a rate between bounds, including a triangular policy with an upslope and a downslope. Other restart methods reset a search direction or momentum after loss or gradient tests. SGDR combines a downward half-cosine, a sudden increase, optional growth of the interval, and a rule for which model to return between cycles. Its extra inputs are elapsed training and a period. Neither validation feedback nor a second gradient is required for a restart. Huang and colleagues subsequently used cycle-end models for a prediction ensemble. The conference version of SGDR adopts and tests that idea on WRNs. [SGDR, §§2–3 and 4.3](https://arxiv.org/pdf/1608.03983v5#page=3) · [Smith, §3.1](https://arxiv.org/pdf/1506.01186v3#page=2) · [Huang et al., §3](https://arxiv.org/pdf/1704.00109#page=4)

For cycle $i$, let $T_i$ be its duration in epochs and $T_{\mathrm{cur}}$ the epochs elapsed since it began, updated by a fraction of an epoch with each minibatch. Equation 5 defines

$$
\eta=\eta_{\min}^{i}+\tfrac12(\eta_{\max}^{i}-\eta_{\min}^{i})
\left[1+\cos\left(\pi T_{\mathrm{cur}}/T_i\right)\right].
$$

The continuous curve reaches its floor at $T_{\mathrm{cur}}=T_i$. At normalized times $0$, $1/2$ and $1$ it gives the peak, midpoint and floor. The paper keeps the peak and floor equal across cycles. The next period is $T_{i+1}=mT_i$. With $T_0=10$ and $m=2$, boundaries fall after epochs 10, 30, 70, 150 and 310. With $m=1$ and $T_0=50$, they fall after 50, 100, 150 and 200. A single period of 200 produces no new high-rate update within a 200-epoch budget. Discrete implementations must say which minibatch consumes each rate. Figure 1 uses a logarithmic vertical axis, which hides the floor at zero and makes the shape hard to read by eye. [Paper, Figure 1 and §3](https://arxiv.org/pdf/1608.03983v5#page=2)

## Train, preserve the incumbent and continue

**Interface.** The portable reconstruction uses a pre-update clock. Each logical epoch contains $U\geq1$ successful updates. $T_0$ and $m$ are positive integers. Set $K=T_0U$ for the first cycle and $j=0$ for its number of completed updates. One global finite peak $a>0$, floor $0\leq b\leq a$, momentum $0\leq\mu<1$ and penalty coefficient $\lambda\geq0$ are fixed. An independent run gets a new initialization, zero velocities, its own shuffled stream and an empty chronological list of snapshots. A snapshot contains immutable weights, inference buffers (including normalization statistics), the input transform and class order. A training forward returns raw class scores and the new training buffers. It stages buffer and random-state changes until the optimizer succeeds. Let $R$ contain the weights tagged for squared-weight regularization, as in Lasagne. The example uses dense trainable parameters. The stream supplies transformed images in a shared input order, with one integer class index per row. No target enters the scheduler.

```text
commit_batch(state, images, target, rate, mu, lambda, R):
    require images has B > 0 rows and target has B corresponding indices in [0,C)
    scores, next_buffers = model.forward_train(images, state.weights, state.buffers)
    require scores.shape == [B,C]
    logp = log_softmax(scores, axis=classes)
    loss = -sum(logp[row, target[row]] for row in 0..B-1) / B
    loss += lambda * sum(sum(w*w) for w in R of state.weights)
    grad = differentiate(loss, all trainable state.weights)
    next_v = mu * state.velocity - rate * grad
    next_weights = state.weights + next_v
    require finite(rate, loss, grad, next_v, next_weights, next_buffers)
    return state with weights=next_weights, velocity=next_v, buffers=next_buffers

train_one(state, stream, stop_after):
    # fresh state: done=0, j=0, K=T0*U, v=0, snapshots=[]
    # resume: load the last complete state and its stream position
    require stop_after >= state.done
    while state.done < stop_after:
        images, target, next_stream = stage_next_batch(stream)
        rate = b + (a-b) * (1 + cos(pi * state.j / state.K)) / 2
        trial = commit_batch(state, images, target, rate, mu, lambda, R)
        trial.done = state.done + 1
        trial.j = state.j + 1
        if trial.j == state.K:
            append immutable_inference_copy(trial) to trial.snapshots at trial.done
            trial.j = 0
            trial.K = state.K * m
        commit trial, next_stream and staged random state together
        state, stream = trial, next_stream
    if state.snapshots is empty:
        recommendation = immutable_inference_copy(state)
    else:
        recommendation = most recent entry in state.snapshots
    return state and stream for continuation, recommendation for prediction
```

A failed finite-value check stops the call and discards its isolated trial, including changed buffers, random draws, snapshot additions and the proposed next stream position. A retry starts from the last successful commit after the cause of failure is addressed. For an exact continuation, save live weights, velocity, normalization state, cycle length, within-cycle index, total updates, snapshots or their durable references, data cursor, shuffled order and random states. Restore the same model, optimizer convention, rate plan, preprocessing, label order and stream definition before the next forward. A warm restart inside one run preserves live weights, velocity and buffers. An ordinary resume preserves **also** the current place in the cycle. A returned incumbent may be many steps older than the live state. Loading it alone starts another trajectory. The pinned release loads network values for evaluation and has no exact-training-resume path. [Paper, §3](https://arxiv.org/pdf/1608.03983v5#page=4) · [Release, training and load paths](https://github.com/loshchil/SGDR/blob/5269a615448b93d6ab5926b4402eaaf1dafca230/SGDR_WRNs.py#L275-L369) · [Historical Lasagne momentum update](https://github.com/Lasagne/Lasagne/blob/550feea81f4386d7908a1fd42f520bba75e6f99d/lasagne/updates.py#L176-L260)

For a hand check, take two updates in the first cycle, $a=1$, $b=0$, $m=2$, $\mu=1/2$, one scalar weight initially zero and gradients $+1$ on these three batches. Rates $1$ and $1/2$ produce $(v,w)=(-1,-1)$ then $(-1,-2)$. Save $w=-2$ and start a four-update cycle. Its first rate is $1$, so $v=-1.5$ and $w=-3.5$. A velocity reset would give $w=-3$ instead. At this interruption the user receives the saved $-2$ and a new training call resumes at $j=1$ with $-3.5$. With toy logits $(w,0)$ on input one, the returned model gives class-0 probability about 0.119, versus 0.029 for the live weights. With a one-update cycle the only applied rate is the peak. The floor describes the mathematical endpoint and the snapshot follows the completed update. Dividing by $K-1$ would be undefined in that case. These are analytical examples.

## Read the historical training loop literally

**Interface.** This second clock reconstructs the SGDR scenarios with a zero floor, immediate scheduling and no step drops in the pinned CIFAR release. One augmented epoch contains $A$ entries, batch size $B$, and $U=\lfloor A/B\rfloor\geq1$ complete minibatches. The iterator drops the tail. The phase increment instead uses the real quotient $D=A/B$. The run starts with period $T_0$ in epochs and a cached rate set to the peak $a$. The historic loop works in radians and stores its rate in a shared floating-point scalar. `commit_batch` above specifies the consumed weights, gradients and velocity. The paper's score aggregation and portable resume policy are separate from this script.

```text
release_run(state, epochs, A, B, T0, m, a):
    period, next_end, phase, cached_rate = T0, T0, 0, a
    for e in 1..epochs:                          # completed-epoch labels
        for (x,y) in floor(A/B) shuffled full augmented batches:
            state = commit_batch(state, x, y, cached_rate, mu, lambda, R)
            phase += pi / (period * (A / real(B)))
            if phase >= pi: phase -= pi
            cached_rate = a * (1 + sin(pi/2 + phase)) / 2
        if e == next_end:
            phase = 0
            period *= m
            next_end += period                    # cached_rate is retained
        evaluate current weights and inference buffers on the test set
        if (e-1) modulo 10 == 0:
            save network values with zero-based filename index e-1
    return current model for final evaluation
```

The shared rate for the next batch is written **after** the preceding training call. Resetting the phase alone leaves that cached value in place for the first batch of a new cycle. For $A=5$, $B=2$, $T_0=1$, $m=2$, $a=1$, the release consumes rates $1$ and about $0.654508$ on the first two updates. After the second update its phase is $0.8\pi$, so it caches about $0.095492$. The reset leaves that rate for the third update. The fourth uses about $0.904508$, computed with the doubled period. The portable trainer on the same two-batch epoch instead consumes $1,0.5,1,0.853553\ldots$ on those updates. If the division is exact and the phase reaches $\pi$ in exact arithmetic, the script wraps it before caching, which can make the next rate the peak. Floating-point addition near the boundary and the data-length convention both matter. [Release, iterator and update order](https://github.com/loshchil/SGDR/blob/5269a615448b93d6ab5926b4402eaaf1dafca230/SGDR_WRNs.py#L282-L349)

The main CIFAR loader appends mirrored copies of 50,000 training images with their original labels. One epoch has 100,000 entries, 781 complete updates at batch size 128, and 99,968 consumed presentations. Its phase denominator is 781.25. The release subtracts a training-set pixel mean, samples crops with constant padding, computes a softmax head, and adds $\lambda\sum_{w\in R}\lVert w\rVert_2^2$ to mean cross-entropy. The original WRN description in §4.1 mentions reflection padding and whitening. The release sets $\lambda=0.0005$, $\mu=0.9$, and uses the ordinary velocity rule. A framework that keeps an unscaled gradient buffer and multiplies the entire history by today's rate follows a different path when the rate changes. The release's periodic save occurs after completed epochs 1, 11, 21 and so on. An ensemble of the paper's snapshots at 30, 70 and 150 needs explicit cycle-end saves. Epoch-test evaluation of the **live** model in the script also differs from the incumbent curves in Figure 2. The release has no ensemble evaluator. [Data loader](https://github.com/loshchil/SGDR/blob/5269a615448b93d6ab5926b4402eaaf1dafca230/SGDR_WRNs.py#L48-L97) · [Crop, head and loss](https://github.com/loshchil/SGDR/blob/5269a615448b93d6ab5926b4402eaaf1dafca230/SGDR_WRNs.py#L172-L259) · [Historical regularizer](https://github.com/Lasagne/Lasagne/blob/550feea81f4386d7908a1fd42f520bba75e6f99d/lasagne/regularization.py)

## Turn cycle-end models into predictions

**Interface.** One single-model prediction uses the returned recommendation from `train_one`. An ensemble request specifies $N\geq1$ independent runs and the same positive number $M$ of completed cycle ends per run. In the paper's 150-epoch construction, take the latest $M$ ends from 150, 70 and 30 for $M\leq3$. Use one common example order, class order and input transform. A snapshot's evaluation forward consumes its own frozen weights and normalization buffers and yields raw scores per row and class. A head already returning probabilities skips softmax. The algorithm below assumes raw scores. Labels are needed only to compute error after prediction.

```text
members_for_prediction(training_results, single, M):
    if single:
        require exactly one result
        return [that result.recommendation]
    require at least one result and M is a positive integer
    members = []
    for result in training_results:
        ends = result.state.snapshots in chronological order
        require count(ends) >= M
        for snapshot in the last M entries of ends:
            members.append(snapshot)
    return members

predict(members, raw_examples):
    require members nonempty, common transform and aligned class order
    x = common_input_transform(raw_examples)       # preserves row order
    total = zeros(number of examples, number of classes)
    for snapshot in members:
        scores = model.forward_eval(x, snapshot.weights, snapshot.buffers)
        require finite(scores) and shape(scores) == shape(total)
        total += softmax(scores, axis=classes)
    probabilities = total / count(members)
    predicted = smallest maximizing class index in each probability row
    return probabilities, predicted

members = members_for_prediction(results_from_train_one, single, M)
p, classes = predict(members, deployment_examples)
if evaluation labels are supplied:
    require one valid class label per predicted row and at least one row
    error_percent = 100 * count(classes[row] != label[row]) / count(label)
    return p, classes, error_percent
return p, classes                                # original example order
```

The ensemble uses **the arithmetic mean of class probabilities**. Figure 3 identifies softmax probabilities, and §4.3 states that the weights are uniform. For one example, suppose three members give class-0 probabilities $0.999,0.2,0.2$ in a two-class problem. Uniform averaging gives $1.399/3\approx0.4663$, so the output class is 1. Averaging logits before softmax gives class 0 because the sum of the three log odds is positive. Three identical snapshots instead reproduce a single member exactly. This calculation bears on the inference rule, not on how much trained snapshots will differ. [Paper, Figure 3, Table 2 and §4.3](https://arxiv.org/pdf/1608.03983v5#page=7) · [Snapshot Ensembles, inference equation](https://arxiv.org/pdf/1704.00109#page=4)

## What the comparisons support

| Question | Published observation | What would change the decision |
| --- | --- | --- |
| When is a strong single model available? | Figure 2 plots the recommended checkpoint against completed epochs, with plateaus while the next cycle trains. On WRN-28-10 the growing cycles reached roughly 4% CIFAR-10 and 20% CIFAR-100 error in about two to four times fewer epochs than the authors' reproduced multistep schedule. The baselines dropped the rate fivefold after 60, 120 and 160 of 200 epochs, starting at 0.1 or 0.05. | This is time in epochs to **particular error levels**. A schedule compressed to the deadline, or a shorter single cosine, can reach a useful low rate early too. Measure recommendations at the stops the job actually faces. |
| Is reheating necessary to finish well? | For WRN-28-10, Table 1 reports medians over five runs. A step schedule starting at 0.05 gave 4.13% / 20.21% test error on CIFAR-10 / CIFAR-100. Single cosine gave 3.86% / 19.98%. The ten-epoch start with doubling gave 4.03% / 19.58%. For WRN-28-20 the last two recipes gave 3.66% / 19.69% and 3.74% / 18.70%, medians of two. At epoch 200 the growing schedule recommends the snapshot from epoch 150. | Dataset and objective change the ordering. Doubling width raised parameter count from 36.5 million to 145.8 million. A wide-model result mixes schedule and capacity when compared with a smaller model. Boldface in Table 1 denotes no statistical test. |
| How many runs and inference passes buy the ensemble result? | Table 2 compares WRN-28-10 at epoch 150. One run and one snapshot gave 4.03% / 19.57% (median of 16). One run and three snapshots gave 3.51% / 17.75%. Three runs and three snapshots each gave 3.25% / 16.64%. Sixteen runs and three each gave the headline 3.14% / 16.21%. Figure 3's three independent final snapshots give 3.51% / 17.58%. | Three snapshots from one run and three from independent runs have the same inference count. They shared training only in the first case. Matching the single-run ensemble on CIFAR-10 costs three full runs in this comparison. The CIFAR-100 results are close but different. |
| What makes the snapshots useful? | Models from epochs 148, 149 and 150 failed to improve on epoch 150 alone, while the cycle-spaced models helped. Figure 7 separates training cross-entropy plus regularization, test cross-entropy and test error. Lower training loss late in the default run need not improve held-out predictions. | Similar scores can conceal correlated errors. Compare matched counts of adjacent, cycle-end and independent snapshots, report individual errors, disagreement and ensemble loss on held-out data. The results do not identify a basin crossing or assign every gain to the jump in learning rate. |

[Figures 2–3, Tables 1–2 and §§4.2–4.3](https://arxiv.org/pdf/1608.03983v5#page=5) · [Appendix Figure 7](https://arxiv.org/pdf/1608.03983v5#page=15)

Section 4.2 says the authors carried the peak of 0.05 into later experiments because it gave better CIFAR test results in the preceding comparison. The incumbent rule itself needs only the completed-cycle clock. The published choice of peak used test results. For a fresh comparison, choose the peak on development data and evaluate the chosen recipe on a separate test set. [Paper, §§3 and 4.2](https://arxiv.org/pdf/1608.03983v5#page=6)

Figure 4 reports test error minus reference error, in percentage points, for movement classification from electroencephalography recordings for 14 subjects, with roughly 1,000 trials each. Budget-scaled step schedules gave similar final performance. The reported snapshot improvement over a reference error of about 9% was roughly one to two percentage points for a single run and two to three when combining both learning-rate settings. Figure 5 covers 1,000 ImageNet classes downsampled to $32\times32$, through 40 epochs and four tested peaks. The ten-epoch growing schedule at peak 0.01 reached 39.24% top-1 and 17.17% top-5 error. Appendix Figure 8 restricts shuffling to ten groups of 100 classes and shows much higher top-5 errors with a dependence on the peak. It gives no full-resolution evidence. Appendix Figure 6 tests the shorter 50,000-example epoch on the narrower WRN-28-1 with five runs and a small rate sweep. It supports competitive anytime error in that setting. [Paper, §§4.4–4.5 and Figures 4–5](https://arxiv.org/pdf/1608.03983v5#page=8) · [Supplement, Figures 6–8](https://arxiv.org/pdf/1608.03983v5#page=14)

## Use the schedule under a different budget

**Unknown stopping time.** Set the first cycle to finish by the first useful delivery time, expressed in optimizer updates. If that deadline is ten epochs under the original clock, the published $T_0=10,m=2$ is a candidate. Long later cycles leave an older incumbent in service for longer. When this matters, try $m=1$ at a period consistent with the maximum acceptable delay. Test with the actual stop distribution, including immediately after reheating. Compare the saved incumbent with the live model at the same cost. A schedule-free optimizer that makes an averaged model available after each update is a relevant alternative with different gradient and evaluation states. A trial-selection algorithm such as Hyperband also needs checkpoint quality to predict full-budget rankings. Comparing scores at arbitrary points in different cycles can instead measure differences in phase. [Schedule-Free study](schedule-free-2024-the-road-less-scheduled.md) · [Hyperband study](hyperband-2018-bandit-based-hyperparameter-optimization.md)

**Known deadline.** For $H$ updates and room for one prediction per input, set the portable cycle length $K=H$ for a single cosine and reuse `train_one` through update $H$. In that comparison the last accepted state is the requested single model. Compare linear decay using $\eta=b+(a-b)(1-j/H)$ for $0\leq j<H$, a baseline with drop milestones scaled to $H$, and the repeated cosine with its published incumbent rule. Hold data order, peak-search budget, optimizer convention, model, augmentation, normalization, penalty and update count fixed across matched seeds. Use the same validation frequency and model-selection rule across runs when comparing validation-selected models. Separately report the paper's no-validation recommendation at a preregistered stop. Li and colleagues' later fixed-budget comparison on CIFAR with a different network favors linear decay over their tested restart settings at a 10% budget. It addresses a known stopping time. [Budgeted Training study](budgeted-training-2020-resource-constrained-training.md) · [Li et al., Appendix F](https://arxiv.org/pdf/1905.04753v4#page=17)

**Port to another trainer.** An existing classifier supplies its input transform, supervision, trainable weights, loss, update rule and prediction head. Swapping the schedule leaves its first forward and initial predictions intact. With the same peak, velocity, loss, initial batch, normalization buffers and stochastic draws, the first accepted update also matches the old recipe if both use the same optimizer recurrence. Subsequent steps generally diverge. Preserve the trainable/frozen groups. With distinct peak rates $a_g$, a portable extension uses a common cosine multiplier $r=(1+\cos(\pi j/K))/2$ and per-group rate $b_g+(a_g-b_g)r$ with $0\leq b_g\leq a_g$. Set $b_g/a_g$ equally across nonzero peaks if the relative group rates must remain constant. For a pretrained model, retain its existing safe group peaks and optimizer state when available. Starting with model-only weights creates a fresh optimizer and should be identified as fine-tuning. No weights or layers need conversion for SGDR itself. The paper does not establish its CIFAR peak of 0.05 for another architecture, batch size or optimizer.

The original schedule starts at the peak. If the host requires an initial warmup, compare with that warmup retained in all arms, spend the same number of successful updates on it, then start $j=0$ at the agreed peak. An extra warmup on every cycle changes reheating. If batch accumulation is used, compute the sample-weighted mean loss across the accumulated examples and apply one velocity update and one clock tick per optimizer update. A match to a concatenated batch also requires compatible normalization statistics and stochastic draws, and the same total weight penalty applied once per update. In a stream without a fixed epoch, choose $K$ directly in successful updates or define the intended number of examples per cycle and its conversion to updates. At inference alone, a frozen classifier has no gradient or optimizer steps to schedule.

**Limit peak size if reheating sacrifices useful progress.** First compare the published fixed peak with a single cosine. If cycle-end validation repeatedly recovers late or worsens while training stays finite, a cheaper next change than altering the network is to reduce the peak after each cycle. Section 5 proposes varying the bounds. The following extension is a controlled test, with a fixed floor and one extra scalar $0<q\leq1$. Start $q=1$ as the reproduction control. Choose a smaller candidate on validation under the same inclusive tuning budget. Reject the change if it worsens incumbent quality at relevant stops or destroys snapshot diversity without an offsetting single-model gain. A lower peak also shrinks the gradient contribution relative to the surviving velocity. [Paper, §5](https://arxiv.org/pdf/1608.03983v5#page=10)

**Interface.** In this extension the live state adds a finite field `peak`, initialized to $a$. Require a finite $0<q\leq1$ at initialization and retain this setting on resume. The fixed floor $b$, integer $m$, class mapping and immutable snapshot policy apply. Save the current peak in the training checkpoint. The two edits below change the rate read by the existing batch call and the stage that prepares the next cycle.

```text
# 1. Substitute this one line for the rate assignment in train_one.
rate = b + (state.peak - b) * (1 + cos(pi * state.j / state.K)) / 2
# Its existing, single commit_batch call consumes rate and copies peak to trial.

# 2. Inside the existing cycle-end branch, after the snapshot and period update:
if q < 1:
    trial.peak = b + q * (state.peak - b)
    require finite(trial.peak) and b <= trial.peak <= state.peak
# The original commit persists trial. Its recommendation feeds predict.
```

For $a=1,b=0.2,q=0.5$, the next peak is $0.6$ and its midpoint rate is $0.4$. With $q=1$ the same forward, velocity, rates, checkpoints and predictions are preserved, given identical arithmetic and batches. An adaptive reset chosen from noisy test error would introduce another selection decision. Keep the validation data for retuning separate from the final test.

**Cost.** One run uses one training forward, backward pass and momentum update per accepted batch. Computing the rate costs constant work. Each independent run repeats that training. The displayed trainer archives every completed cycle, so retained disk space grows with the number of completed cycles. If the only future request is for the latest $M$ ends, discarding older snapshots after each successful save bounds retained storage at $M$ models per run. Saving still incurs a weight and buffer write each cycle. A single-incumbent deployment can retain just the latest completed snapshot plus the active training state. Ensembles of $NM$ members require $NM$ inference forwards per input and a probability sum, even if they run in parallel. Streaming the members can reduce peak memory, with reload costs. The release also evaluates all 10,000 CIFAR test examples every epoch. A practical comparison should charge validation, checkpoint input/output and inference at the expected volume as well as training. The paper's threefold comparison is about shared training work; the 48-member headline has a different deployment cost.

The supplied conference manuscript and its appendix are the evidence for these measurements. The released script covers CIFAR training. The ensemble-generation scripts, per-run outputs, exact installed backend, and EEG and ImageNet training pipelines are outside what this reconstruction verifies. The examples above follow the operations by hand.
