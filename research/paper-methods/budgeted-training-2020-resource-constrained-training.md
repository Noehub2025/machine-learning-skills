# Budgeted Training: Rethinking Deep Neural Network Training Under Resource Constraints

When a training job has a known update limit, make the learning rate reach the end of its decay at that limit. Compare a straight-line decay with the existing schedule compressed into the same budget. This changes the model a short run delivers. On ImageNet at one epoch, top-1 validation accuracy rose from 20.39% with compressed step decay to 30.63% with linear decay. At 100 epochs the two reached 69.34% and 69.33%. The recommendation has its strongest support when choosing an inexpensive baseline for a short, fixed run. The best schedule for an unknown stopping time and the best model to promote from a short trial are separate decisions. [Li, Yumer and Ramanan, International Conference on Learning Representations (ICLR) 2020, §§3–5 and Table 3](https://arxiv.org/pdf/1905.04753v4#page=7)

## The change in the training loop

A **budget** is the resource available to finish one run. A **horizon** is the number of updates the scheduler will distribute over that budget. With fixed batch size, architecture, precision and input size, limiting updates gives a straightforward experiment. Given $T$ updates, write $t$ for the number already completed and $p=t/T$ for progress. Identify the base learning rate $a_g$ for each parameter group $g$. A schedule supplies a common multiplier $r$ and the optimizer uses $a_g r$. All minibatches, labels, losses, layers and prediction rules can stay as in the original task. The rate changes the amount of each optimizer move and thereby changes later parameters, gradients and predictions. The method introduces no learned parameter or additional inference operation. [Paper, §§2–3](https://arxiv.org/pdf/1905.04753v4#page=3)

Consider a familiar training plan with two tenfold drops at epochs 30 and 60 of 90. An early stop at epoch 9 uses the high rate throughout. **Budget-aware conversion** evaluates the original rule at reference progress $pT_0$, where $T_0=90$ is the original horizon. The same drops now occur at epochs 3 and 6 of 9. For an original exponential rule with base $q$, the converted multiplier is $q^{T_0t/T}$; reusing $q^t$ silently changes how much decay the new run receives. The conversion preserves the original shape, including a positive floor or an aggressive early fall. **Linear decay** chooses a different shape, $r=1-p$, whose only schedule input is the horizon. Polynomial decay uses $r=(1-p)^\gamma$. The published comparator sets $\gamma=0.9$ and gives $r\approx0.5359$ halfway through. Setting $\gamma=1$ instead recovers linear decay. A single cosine decline reaches the same endpoint with flatter ends. Restarting the cosine creates additional high-rate intervals. [Paper, §§3.1–3.2 and Figure 2](https://arxiv.org/pdf/1905.04753v4#page=4)

Li and colleagues credit earlier detection practice for rescaling step schedules, simulated annealing for linear cooling and earlier image classification work for using linear decay. Their contribution is to pose the fixed-budget comparison, evaluate it across several tasks, and examine how late-training gradients and model rankings vary with the budget. Expensive architecture design, adaptive coordinate-wise rates and learned decay policies are outside this change. [Paper, §§1–4](https://arxiv.org/pdf/1905.04753v4#page=2)

## Compute the rate actually used

**Interface.** The following definitions and blocks specify one portable trainer. The schedule takes an update index $0\leq t<T$, a positive integer $T$ and a preset. For a converted step rule, positive integer reference milestones $m<T_0$ and $T_0$ must use the same clock, with one positive drop factor per milestone. For the exponential rule $0<q\leq1$ is the multiplier per original unit. A legacy schedule with different epoch and update clocks first expresses the reference milestones and duration in a single unit. The optional fixed warmup length $0\leq W<T$ uses target updates. Its starting multiplier $h$ satisfies $0<h\leq1$. When $W=0$ the start multiplier is unused. All base rates are finite and positive. Frozen parameter groups are excluded. The program evaluates the pre-update index and never requests a rate beyond its domain.

```text
ratio(t, T, plan):
    require integer 0 <= t < T and integer 0 <= plan.W < T
    W = plan.W
    if t < W:
        return plan.h + (1 - plan.h) * t / W
    j = t - W
    S = T - W
    if plan.shape == "linear":
        return 1 - j / S
    if plan.shape == "poly 0.9":
        return (1 - j / S) ** 0.9
    if plan.shape == "cosine":
        return (1 + cos(pi * j / S)) / 2
    if plan.shape == "converted step":
        r = 1
        for (m, factor) in plan.reference_drops:
            if j * plan.T0 >= m * S:
                r = r * factor
        return r
    if plan.shape == "converted exponential":
        return exp(log(plan.q) * plan.T0 * j / S)
    if plan.shape == "constant":
        return 1
    reject unknown shape
```

Multiplication before the milestone comparison avoids rounding a fractional drop to the wrong update. A reference milestone $m$ takes effect at $j=\lceil mS/T_0\rceil$ if this is below $S$. Crossings that land on the same update all apply. A crossing at $S$ affects no scheduled update. Under the per-update linear rule and no warmup, $T=4$ gives ratios $1,0.75,0.5,0.25$. The continuous curve reaches zero at $t=4$ after all four moves. A program using one-based post-update progress in advance would use $0.75,0.5,0.25,0$ and spend its fourth update with no parameter move. With $T=1$ the zero-based trainer uses the base rate once. Calling a per-epoch scheduler once per batch will consume its horizon much too early. [Paper, §3 and Eq. 2](https://arxiv.org/pdf/1905.04753v4#page=5) · [Author release, LinearLR.get_lr and class documentation](https://github.com/mtli/linearlr/blob/1baf88d2d065526d80bf9940321b6c9e1db3e07d/linearlr.py) · [Author example loop](https://github.com/mtli/linearlr/blob/1baf88d2d065526d80bf9940321b6c9e1db3e07d/test.py)

For the paper's exponential example, $T_0=200$ epochs and $q=0.99$. Halfway through a 20-epoch run the converted multiplier is $0.99^{100}\approx0.3660$. Truncating the original after those first ten epochs would use $0.99^{10}\approx0.9044$. The converted mathematical endpoint is $0.99^{200}\approx0.1340$; conversion alone does not force zero. The release implements only the linear multiplier, applies it independently to stored base rates, and returns the same calculation from its closed-form method. It exposes no clamp beyond $T$. Its test program prints rates and advances the clock; it performs no numerical training check. The package labels its code version 0.0.1. The authors' separate later classification trainer shows the optimizer step inside the backward method and the scheduler advance afterward. Its ImageNet sample trains ResNet-50 for 90 epochs, while the reported experiment used ResNet-18 for 100. [Scheduler release](https://github.com/mtli/linearlr/tree/1baf88d2d065526d80bf9940321b6c9e1db3e07d) · [Training loop](https://github.com/mtli/llcv/blob/dba17c04206dd12a56ddaeaee4da43d096fe8225/llcv/tools/train.py#L138-L145) · [Classification optimizer step](https://github.com/mtli/llcv/blob/dba17c04206dd12a56ddaeaee4da43d096fe8225/llcv/tasks/cls.py#L81-L84) · [ImageNet sample](https://github.com/mtli/llcv/blob/dba17c04206dd12a56ddaeaee4da43d096fe8225/samples/imagenet/im_r50.sh)

## Train, select and deploy a classifier

**Interface.** The example has finite dense trainable weights partitioned into disjoint groups, class indices $0,\ldots,C-1$ and a nonempty next minibatch of $n$ examples. The model returns an $n\times C$ logit array. Each forward call uses the same model's parameters and buffers. The gradient of the mean cross-entropy is computed once at the current parameters. Parameters in each group use its base rate, a coupled squared-weight penalty coefficient $\lambda_g$ and ordinary momentum $0\leq\mu<1$ with initial zero velocity, no dampening or Nesterov term. Training uses the group's scalar multiplier for both the gradient and the momentum contribution. Validation and prediction run a frozen copy in evaluation mode, with training-time random augmentation disabled. A training state holds the number of committed updates, parameters, model buffers, per-parameter velocities, schedule specification, input-stream position, random generator states and the best scored inference snapshot. Initial state has $t=0$, initialized model weights and buffers, and no best score. A restored state uses all those values from the same committed boundary. The saved run specification identifies the training stream and validation data, model, optimizer and base rates, seed and preprocessing conventions, schedule, horizon, validation steps and checkpoint selection mode. The caller requests that same immutable specification on an ordinary resume, including when training is complete. The active curve is either the original plan or the extension defined below. Only the explicit extension transition changes the saved specification. Evaluation steps are a fixed nonempty set of completed update counts including $T$. Mode is either best validation accuracy or final checkpoint. Validation uses nonempty labeled data with fixed preprocessing. Copies and atomic saves below are conceptual ownership and recovery rules, not required memory layouts.

```text
accuracy(model_copy, validation):
    correct = 0
    total = 0
    for (X, labels) in validation:
        scores = eval_forward(model_copy, X)
        require finite scores
        for i in rows(scores):
            prediction = smallest_index_of_max(scores[i])
            correct += integer(prediction == labels[i])
            total += 1
    return correct / total

fit(state, requested, validation):
    require state.spec == requested and identity(validation) == requested.validation_id
    T, mode, eval_steps = requested.horizon, requested.mode, requested.eval_steps
    require mode in {"best", "final"} and T in eval_steps and 0 <= state.t <= T
    while state.t < T:
        work = isolated_copy(state)       # includes data cursor, RNG and model buffers
        if requested.curve.kind == "original":
            r = ratio(work.t, T, requested.curve.plan)
        else:
            r = extended_ratio(work.t, requested.curve.extension)
        X, y = next_training_batch(work.stream, work.random_states)
        scores = training_forward(work.model, X, work.random_states)
        loss = mean_over_rows(logsumexp(scores[i]) - scores[i, y[i]])
        gradients = differentiate(loss, work.model.trainable_parameters)
        for group in work.groups:
            rate = group.base_rate * r
            for (w, v, g) in aligned_parameters_velocities_gradients(group, gradients):
                v_new = work.mu * v + g + group.weight_decay * w
                w_new = w - rate * v_new
                install w_new and v_new in work at the same parameter identity
        require finite loss, scores, gradients, rates, new weights, velocities and numeric model buffers
        work.t += 1
        if work.t in eval_steps and (mode == "best" or work.t == T):
            score = accuracy(frozen_eval_copy(work.model), validation)
            require finite score
            if mode == "final" or work.best is absent or score > work.best.score:
                work.best = record(score=score, step=work.t, model=frozen_eval_copy(work.model))
        atomically persist work and then replace state with work
    return state.best

predict(selected, inputs_with_ids):
    output = []
    for batch in inputs_with_ids:
        rows = eval_forward(selected.model, batch.inputs)
        require finite rows
        for i in rows_in_input_order(rows):
            output.append((batch.ids[i], smallest_index_of_max(rows[i])))
    return output
```

The caller restores the committed state, calls `selected = fit(state, requested, validation)` and passes that record to `predict(selected, inputs_with_ids)`. A completed best-mode restore returns its saved winner. Requesting final-only with that checkpoint fails the specification check before the loop. Errors abort before publication and preserve the previous committed state, including its unconsumed batch. Diagnosing a nonfinite update is separate work. A failed attempt consumes real time even when it adds zero completed updates. With gradient accumulation over multiple unequal microbatches, sum their example losses and divide by the actual total example count before making one optimizer move. The clock advances once for that move. In a classifier with batch normalization, separate microbatch forwards can change batch statistics and gradients relative to one large forward. Preserve this choice across comparisons. An exact resume also needs the original normalization buffers, pending accumulation if saved mid-update, input order, augmentation randomness and any mixed-precision scaler state; checkpointing at update boundaries eliminates pending gradients. This pseudocode models ordinary full-precision dense updates. One can implement it with transactional checkpoint boundaries and replay rather than keeping a permanent second training model.

For a scalar check, take a single parameter with $w=1$, old velocity $v=0.2$, observed data gradient $g=0.4$, $\lambda=0.1$, $\mu=0.5$, base rate $0.2$, $T=4$, $t=2$. The next velocity is $0.6$ and the rate is $0.1$, so the next weight is $0.94$. Resuming at $t=3$ then uses $0.05$. Resetting the horizon to one remaining update would incorrectly use $0.2$. For selection, validation scores at steps 2 and 4 of $0.75,0.50$ yield the saved step-2 model under best-checkpoint selection and step 4 under final-only selection. On equal scores the earlier candidate remains. An inference row with logits $(1.4,1.4,0.2)$ predicts class 0 under the stated tie rule and retains its input identifier. Comparing only the scalar scores would leave no model to deploy.

The schedule equations are from the paper. The buffer convention, failure handling, tie rules and general group interface here are explicit portable choices. Appendix B writes the momentum average with a factor of $1-\mu$ on the new gradient when deriving an *equivalent* adaptive learning rate. Moving between that average and the unnormalized momentum sum above requires matching the rate scale and the initialization. Keep the native optimizer and its base rates fixed for a schedule-only comparison. [Paper, §4.1, §5 and Appendix B](https://arxiv.org/pdf/1905.04753v4#page=15) · [Reimplementation, choice of optimizer and scheduler](https://github.com/mtli/llcv/blob/dba17c04206dd12a56ddaeaee4da43d096fe8225/llcv/tasks/base_task.py)

## What the measured comparisons support

The main classification experiment held out 5,000 images from the 50,000-image CIFAR-10 training split, used a residual network with 18 layers (ResNet-18), and measured the best validation epoch. Full training lasted 200 epochs with minibatches of 128, momentum 0.9, base rate 0.1 and weight decay $0.0005$. Table 1 isolates conversion within a schedule. At 10% budget, exponential decay with $q=0.99$ went from 83.52% to 89.96% accuracy, and a single step drop went from 84.22% to 90.66%. Table 2 then compares several *converted* or inherently budget-aware shapes. At 1% budget the mean accuracies for two-drop step, cosine, polynomial and linear were 54.87%, 63.43%, 65.95% and 66.17%; at 10% polynomial reached 92.47% and linear 92.17%. The table averages three independent runs. Figure 2 plots the multipliers against normalized progress and shows how each separate linear run ends at its own horizon. Figure 1's dotted envelope links results from different ImageNet runs; its validation axis is relative to the full-budget accuracy. The figure cannot be traversed as a single interruptible training trajectory. [Paper, Figures 1–2 and Tables 1–2](https://arxiv.org/pdf/1905.04753v4#page=4)

The larger vision comparisons changed the rate schedule while preserving each task's host model. Table 3 reports means and standard deviations from three independent runs. The 1% columns below compare the already converted step baseline to linear decay. Scores are shown on a 0–100 scale. For detection, average precision (AP) aggregates performance across intersection-over-union thresholds. Semantic segmentation uses class-mean intersection over union (mIoU). [Paper, §4.2, Table 3 and Appendix K](https://arxiv.org/pdf/1905.04753v4#page=7)

| Task, model and full budget | Validation rule and output | 1% step → linear | 100% step → linear |
| --- | --- | ---: | ---: |
| ImageNet, ResNet-18, 100 epochs | Best epoch, top-1 image class | 20.39 → 30.63 | 69.34 → 69.33 |
| COCO, Mask R-CNN with ResNet-50, 90,000 updates | Final checkpoint, box AP | 4.86 → 5.13 | 37.67 → 37.95 |
| Same COCO run | Final checkpoint, instance-mask AP | 4.87 → 5.07 | 33.95 → 33.96 |
| Cityscapes, PSPNet with ResNet-50, 400 epochs | Best epoch, semantic map mIoU | 49.41 → 54.24 | 76.51 → 76.33 |
| Kinetics-400, ResNet-based I3D, 300,000 updates | Final checkpoint, top-1 action class | 29.41 → 32.86 | 71.34 → 72.23 |

The ImageNet difference at 1% is 10.24 percentage points (about 50.22% relative from the rounded table entries; the accompanying prose says 51.5%). Large-budget differences can be smaller than run-to-run variation. Cityscapes normally used polynomial decay: at 1% it reached 54.76% mean IoU versus 54.24% for linear. Averaging over three seeds and reusing host settings permit a practical baseline comparison. The experiment did not budget equal searches for every possible shape and peak rate or test every task with every optimizer. A 1% budget is one ImageNet epoch but 900 COCO updates; the absolute budgets and checkpoint rules matter. [Paper, Tables 3 and E](https://arxiv.org/pdf/1905.04753v4#page=16)

### Why late gradients matter, and what they show

Section 5 periodically measures the norm of the mean training-set gradient. At a fixed weight state $w$ for $N$ examples, denote the cross-entropy by $\ell_i$ and calculate
$$
G(w)=\left\|\frac{1}{N}\sum_{i=1}^{N}\nabla_w\ell_i(w)\right\|_2 .
$$
This averages signed vectors before taking a norm. Gradients $+2$ and $-2$ cancel to zero, even though the two per-example norms are both 2. A minibatch norm, the norm of the momentum buffer and the change in weights measure different quantities. Appendix I specifies that the plotted gradient excludes the weight penalty, that the diagnostic training used a penalty coefficient of 0.0004, and that the authors also plotted the weight norm. With batch-dependent layers or random views, a replication must specify how the data are batched and which statistics and augmentations define $\ell_i$. The paper does not fully specify the diagnostic protocol. [Paper, Figure 3, §5 and Appendix I](https://arxiv.org/pdf/1905.04753v4#page=8)

In Figure 3, the colored gradient-norm trajectories generally fall with the black rate trajectories. Its short and long linear runs use different epoch scales; the overlay places them on a common percentage scale. The gradient norm fluctuates under a constant learning rate and falls after a step decrease. An exponential schedule truncated at epoch 50 still has a norm around 1.5. Figure 5 shows gradient spikes around cosine restarts. Figure 4 and Appendix Figure A show that an adaptive optimizer may reduce training loss quickly early on and finish with poorer validation accuracy in these comparisons. Appendix B maps per-coordinate AMSGrad step factors onto the momentum convention and summarizes them by a median; one scalar cannot reproduce the coordinate-wise updates. Appendix Figure D adds the corresponding weight norms. These are empirical observations about a particular family of runs. Multiplying a gradient by a small rate makes a small step at a fixed point; it cannot make the *unscaled* gradient there vanish. A small cross-entropy gradient can occur at a saddle or through cancellation and does not certify a local minimum, stationarity of the penalty-inclusive loss, test accuracy or global optimality. Appendix H reviews asymptotic conditions; it does not prove a fixed-budget optimum for neural networks. [Paper, Figures 3–5, Appendices B, E, H and I](https://arxiv.org/pdf/1905.04753v4#page=9)

**Interface.** For this proposed diagnostic, take an independent frozen copy of a committed model, deterministic evaluation-mode forwards with normalization buffers fixed, a fixed partition and one fixed view of each of the nonempty diagnostic population's labeled examples. The classifier and its cross-entropy have the same meanings as in the training block. Parameters have stable identifiers and shapes. Exclude the optimizer's penalty. The same evaluation policy applies to all schedules. Keep the original training state, random streams and optimizer buffers untouched. This specifies one repeatable diagnostic, since the paper leaves some measurement choices open.

```text
measure_gradient(schedule_id, step, frozen_model, diagnostic_batches):
    summed = one zero tensor per trainable parameter identity and shape
    count = 0
    for X, y in diagnostic_batches:
        require length(y) > 0 and length(X) == length(y)
        logits = eval_forward_with_gradients_enabled(frozen_model, X)
        batch_sum = sum_over_rows(logsumexp(logits[i]) - logits[i, y[i]])
        batch_grad = differentiate(batch_sum, frozen_model.trainable_parameters)
        require finite logits, batch_sum and all batch_grad
        for parameter_id in summed:
            summed[parameter_id] += batch_grad[parameter_id]
        count += length(y)
    require count > 0
    squared = sum_over_all_parameter_elements((summed[id][element] / count) ** 2)
    require finite squared
    return record(schedule=schedule_id, step=step, norm=sqrt(squared))

# At each chosen successful commit in fit, while its actual model is current:
measured_model = frozen_eval_copy(state.model)
observation = measure_gradient(arm_id, state.t, measured_model, fixed_batches)
score = accuracy(measured_model, validation)
append (observation.schedule, observation.step, designated_group.base_rate * r,
        observation.norm, score) to diagnostics
```

Tag a post-update checkpoint with the scalar learning rate used for that completed move in the designated parameter group; record the group and convention consistently. For per-example scalar gradients $+2,+2,-4$ in batches of sizes two and one, the sum is zero and the returned norm is zero. Giving the batch means equal weight would produce a signed mean of $-1$ and a norm of 1. The validation score still comes from the checkpoint's predictions. If diagnosing this behavior affects a choice, compare a compressed step, linear and cosine run with the same initialization, example order, update count, base rate and validation times. At matched checkpoints measure the signed, example-weighted mean gradient of the same frozen-state loss over the same fixed diagnostic population. Use identical batch partitions and frozen normalization buffers, and record whether augmentation is fixed. Include the cost of a dataset-wide forward and backward per checkpoint. Evaluate held-out quality separately. If norm and rate track each other but validation favors a different run, the gradient observation has not decided which checkpoint or schedule to deploy.

## Which short-run model ranking can guide a longer run?

Appendix A perturbed ResNet-18 by changing skip connections, removing layers and varying filter counts. It generated 100 models, discarded 21 that could not be trained, and ranked the 79 remaining models. For each architecture and schedule it used the median of three runs' best-epoch validation accuracies. The reference is the ranking under 200 epochs of linear training. At ten epochs, Kendall's rank correlation $\tau$ was 0.7398 with linear, 0.7023 with cosine and 0.6651 with two-drop step. At twenty epochs, cosine achieved 0.7563 against linear's 0.7351. At a single epoch constant reached 0.3451 and linear 0.3409. Mean validation accuracy asks a different question: at twenty epochs linear averaged 81.92% and cosine 80.29% (Table B). Table C instead averages each model's short score divided by its own full score. A favorable average or a high whole-list correlation can coexist with choosing the wrong single winner. The full-budget reference schedule, the unsuccessful candidates and the spread of the remaining accuracies restrict transfer to another search. [Paper, Appendix A and Tables A–C](https://arxiv.org/pdf/1905.04753v4#page=14)

**Interface.** Each short or full score is the best-epoch validation accuracy from an independent fit with that architecture, seed and horizon. A complete result has exactly three finite scores. For a live decision, declare a positive $k$ no larger than the number of short-complete candidates. No full-run outcomes are visible when selecting. Each selected identifier specifies the architecture for three fresh full-horizon trials. Record the identities and resource costs of failed, missing or incomplete trials. A fresh fit takes the architecture, seed and full run specification, initializes that architecture and optimizer, uses the same validation split, and returns its selected checkpoint via the classifier training block. The separate historical rank audit restricts both rankings to the declared set with complete triplets at both horizons. Compute top-$k$ overlap only if that set has size at least $k$. The portable statistic uses Kendall's tie-adjusted $\tau_b$; the paper names Kendall's $\tau$ without specifying its tie convention. Identifier order breaks ties only when selecting a list.

```text
shortlist(scores, k):
    eligible = ids with exactly three finite scores in scores
    require 1 <= k <= size(eligible)
    for id in eligible: summary[id] = middle_of_sorted_three(scores[id])
    return first k eligible ids sorted by descending summary[id], then ascending id

# Online choice and its follow-up. Each attempt records status and cost.
selected_ids = shortlist(short_runs, k)
for id in selected_ids:
    for seed in agreed_three_seeds:
        state, spec = initialize_fresh_training_state(architecture[id], seed, full_spec)
        selected_or_failure = attempt fit(state, spec, validation)
        record id, seed, status, measured_cost and selected_or_failure
    if all three selected checkpoints exist for id:
        report id and middle_of_sorted_three(their validation scores)
    else:
        report id as an incomplete promoted candidate
report number of promoted candidates with three scores / k

audit_completed_ranks(short_runs, full_runs, k):
    ids = sorted_intersection_of_complete_finite_triplet_keys(short_runs, full_runs)
    require k is a positive integer
    for id in ids:
        short[id] = middle_of_sorted_three(short_runs[id])
        full[id] = middle_of_sorted_three(full_runs[id])
    C = D = only_short_tie = only_full_tie = 0
    for each unordered pair (a, b) of distinct ids:
        x = sign(short[a] - short[b])
        y = sign(full[a] - full[b])
        if x * y > 0: C += 1
        if x * y < 0: D += 1
        if x == 0 and y != 0: only_short_tie += 1
        if x != 0 and y == 0: only_full_tie += 1
    denom = sqrt((C+D+only_short_tie) * (C+D+only_full_tie))
    tau = (C-D) / denom if denom > 0 else undefined
    if length(ids) < k:
        return ids, tau, unavailable, unavailable, unavailable
    short_top = shortlist(short_runs restricted to ids, k)
    full_top = shortlist(full_runs restricted to ids, k)
    return ids, tau, short_top, full_top, size(intersection(short_top, full_top)) / k
```

For short medians $(A=0.80,B=0.90,C=0.70)$ and full medians $(A=0.91,B=0.89,C=0.72)$, two pairs agree and one reverses, so $\tau=1/3$, short training promotes B, the full reference picks A, and top-one overlap is zero. In a separate case, A scores 0.90, B scores 0.80, and A fails full training. The actual shortlist still selected A and its completion fraction is zero at $k=1$. An offline complete-case calculation using both horizons on this example contains only B, with undefined correlation and a trivially perfect within-set top-one overlap. The deployment decision cannot use that overlap as its success rate. When only two complete models remain but three were requested, their pair can still determine the rank correlation; top-three lists and overlap are unavailable.

Restart the promoted architecture from fresh initialization if that is how the target quality was defined. Continuing the short model is a different, cheaper promotion policy whose initial updates followed a compressed decay. A matched pilot can measure both policies on the same held-out candidates. Charge the three short repeats, all full-reference evaluations in the pilot, and subsequent promoted runs. The historical appendix shows a possible ranking signal; it supplies no error bound for the best model in a new search space.

## Transfer and changes worth testing

| Decision | Starting point and changed operations | Control or stop condition |
| --- | --- | --- |
| Fixed short classifier run | Preserve input, supervision, weights' initialization, layer widths, loss, optimizer, peak rates and augmentation. Replace the update multiplier by linear decay and keep a converted legacy schedule as the main control. | Compare final quality at equal updates and examples, plus best validation quality on the same grid. Repeat across seeds. Test cosine or polynomial decay if a small difference changes the decision. |
| Fixed wall-clock or money | Measure end-to-end time for complete training updates on the actual hardware and data pipeline. Subtract startup, expected validation, checkpoint and final export time from the allocation, then divide by the measured seconds per update to choose an integer $T$. Include time spent obtaining that estimate. For a financial cap, subtract fixed charges, then divide the remaining funds by measured monetary cost per complete update, including every device and its billing unit. | Record real time, examples, devices and completed updates per arm. Count validation or model selection when it is inside the cap. Conservative time reserves or a deadline check may cut a run short: report the achieved progress. Variable-length sequences, varying image sizes and skipped updates make a single update count unreliable as a time proxy. |
| Short detection run with an existing warmup | Appendix K keeps the first 500 COCO updates for warmup, then applies decay over the remaining budget. At 900 updates only 400 remain for decay. Preserve the host warmup curve for reproduction. The illustrative linear warmup in the rate block is one explicit proposed host choice. | Compare the same $W$ in both arms. If $T\leq W$, the fixed-warmup-plus-decay plan has no decay phase: choose a shorter predeclared warmup or another plan, and identify that as a changed recipe. |
| An interruption or a longer allocation | Resume the original $T$ and $t$ after an interruption. If a *new* future allocation is known while the old run is still active, a proposed continuous extension anchors a fresh linear tail at the next old rate before changing the horizon. It reuses all weights, optimizer velocities, buffers and base-group ratios. | Compare with finishing the old budget and with a fresh run planned for the longer budget, using equal accounting where possible. If the old schedule has already reached zero, anchoring a tail there makes every future update zero; extra learning needs an explicitly chosen positive rate or a fresh run. |
| Unknown time to interruption | The required $T$ is missing. A schedule-free optimizer is a candidate when the deployment needs a useful model at several possible stops; it has its own gradient-point, iterate-averaging and evaluation rules. A warm-restart baseline supplies repeated checkpoint opportunities. | Evaluate quality at the actual distribution of stopping times, as well as at cycle endpoints. Measure optimizer state, validation cost and any normalization recalibration. Neither the linear envelope nor Appendix F measures this anytime objective. [Schedule-Free study](schedule-free-2024-the-road-less-scheduled.md) · [Warm-restart paper](https://arxiv.org/abs/1608.03983) |

**Interface.** A proposed extension is made at a committed boundary $0\leq t_s<T_{old}$ with a new final count $T_{new}>T_{old}$. Use the original complete plan for the prefix. Freeze the multiplier assigned to the next update under that plan. The update loop uses its original group base rates and optimizer state. The transition retains the split, validation policy and all past eligible checks; it changes only future validation times and the remaining rate curve. The caller provides a nonempty set of new check times strictly after the split, including the new endpoint. The immutable new specification is saved together with the unchanged weights, velocity, stream position, random states and best eligible snapshot. This variant permits one extension. A repeated extension would require anchoring to the currently active curve.

```text
extend(original_plan, old_T, completed, new_T):
    require 0 <= completed < old_T < new_T
    anchor = ratio(completed, old_T, original_plan)
    return (original_plan, old_T, completed, new_T, anchor)

extended_ratio(t, extension):
    (plan, old_T, split, new_T, anchor) = extension
    require 0 <= t < new_T
    if t < split: return ratio(t, old_T, plan)
    return anchor * (new_T - t) / (new_T - split)

extend_run(state, new_T, new_future_steps):
    old = state.spec
    s = state.t
    require old.curve.kind == "original" and 0 <= s < old.horizon < new_T
    require new_T in new_future_steps and every new step lies in (s, new_T]
    ext = extend(old.curve.plan, old.horizon, s, new_T)
    new = copy(old)
    new.horizon = new_T
    new.curve = record(kind="extension", extension=ext)
    new.eval_steps = {u in old.eval_steps where u <= s} union new_future_steps
    work = isolated_copy(state)
    work.spec = new
    atomically persist work
    return work, new

continued_state, new_spec = extend_run(committed_state, new_T, future_checks)
selected = fit(continued_state, new_spec, validation)
predictions = predict(selected, inputs_with_ids)
```

With no warmup, an old horizon of 4, two completed updates and a new horizon of 6, the already used multipliers remain $1,0.75$. The proposed four remaining multipliers are $0.5,0.375,0.25,0.125$. Recomputing the entire schedule with $T=6$ at the boundary would jump to $2/3$ for the next update. A scalar base rate of $0.2$ gives a first extended step at $0.1$, exactly the old plan's next rate. If a best-mode run had a winning step 2 before this extension, it remains eligible and wins if all new scores are lower. A restore after the extension checks the new specification and evaluates the anchored curve. This preserves continuity for the first extended update; it cannot reproduce a model trained from the beginning with a horizon of 6. There is no change to the forward graph, learned parameter shapes or trainable set. All groups still receive the original task gradients and every nonzero resulting momentum direction can change its parameter on the first extended move.

For a time-budget example, suppose a 600-second allocation includes 30 seconds of setup and timing, 60 seconds for validation and export, and 2 seconds per complete training update. It can accommodate at most 255 further updates under those assumptions. An alternative costing 3 seconds per update gets 170. Compare both under this time cap if the question is which model the allocation buys. Equal-update comparisons answer how a recipe uses optimizer moves. Count device-seconds as well if the arms use different device counts. For instance, two continuously billed devices at USD 2 per device-hour cost USD 4 per wall-clock hour. At 3 seconds per complete update their device charge is USD 1/300 per update; USD 1 left after fixed fees pays for 300 updates under continuous billing. Include rounding to whole billing units or other charges when the provider applies them. Appendix J illustrates why records must show actual units: it calls its resource “examples seen” yet describes 5 epochs at batch 1,024 as 20% of 200 epochs at batch 128. With a fixed dataset and ordinary full passes, 5 epochs are 2.5% of the baseline example presentations; a fixed-example 20% budget would be 40 epochs. A comparison needs actual counts or the underlying loader convention to resolve that discrepancy. [Paper, Appendix J](https://arxiv.org/pdf/1905.04753v4#page=19)

Use Table 4 to decide how often validation is worth its cost. Across three runs and budgets of at least 10%, the best CIFAR checkpoint occurred at $98.6\%\pm1.6\%$ progress with linear, $99.1\%\pm1.3\%$ with polynomial and $90.5\%\pm9.0\%$ with two-step decay. A shorter validation window may save compute, but changes checkpoint eligibility. Use the same predeclared times when comparing schedules. The peak rate still needs a task-appropriate value: Appendix J's full-budget linear scores were 91.67%, 95.63% and 89.67% at base rates 0.001, 0.1 and 1. Start from the stable host peak at the existing batch size and warmup. If quality matters enough to spend on tuning, give each schedule equal validation-guided trials, include smaller and larger stable rates, and keep the test set for the final decision. Separate an unchanged-recipe swap from retuning. Changing optimizer, data subset, gradient accumulation or peak rate at the same time prevents attribution to schedule shape. [Paper, Tables 4 and I](https://arxiv.org/pdf/1905.04753v4#page=9)

Appendix C compared repeated exposure to a fixed random subset against using the full pool for fewer updates. The full-pool arm also used a converted two-drop schedule, and the subset arm kept the off-the-shelf schedule. Its 10% validation scores of 90.42% and 78.48% therefore support the combined recipes. To choose a data policy, cross both exposure rules with both schedule rules and record unique examples, total presentations and updates. Appendix F likewise separates a cosine shape from learning-rate restarts. At a 10% CIFAR budget the median accuracies were 92.18% for linear, 87.94% for one evenly spaced restart and 87.38% for two. These comparisons concern particular cycle lengths and fixed endpoints. A costly restart or a new model family should earn its place through the metric that will govern deployment. [Paper, Appendices C, E and F](https://arxiv.org/pdf/1905.04753v4#page=16)

## Sources and review

The supplied 20-page ICLR paper carries the arXiv v4 stamp dated June 30, 2020 and includes Appendices A–K. The public scheduler implements the central linear rule. The accompanying classification code is a later reimplementation. The exact runs for all tables, gradient measurement details and the reported failed architectures cannot be reconstructed from those files alone. The derivations and scalar traces here were checked on paper. No training run, throughput measurement, benchmark reproduction or comparative test of the authoring skill was performed. Source and figure inspection
