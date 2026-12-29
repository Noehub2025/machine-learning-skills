# The Road Less Scheduled

An interruptible training job can take gradients at one set of weights and deliver predictions from another. Defazio and colleagues put the gradient point between a rapidly moving base and its slowly moving average. The average becomes available after every update, so a run can end at an unplanned step. The engineering decision is whether the trainer can maintain both weight states, switch them correctly and validate the averaged model throughout the run. [NeurIPS paper, §§2 and 4](https://proceedings.neurips.cc/paper_files/paper/2024/hash/136b9a13861308c8948cd308ccd02658-Abstract-Conference.html)

## What changes

In stochastic gradient descent (SGD), the gradient moves the same parameters that produced it. Polyak–Ruppert averaging collects those base parameters for evaluation. Primal averaging moves the base using gradients measured at the average. Schedule-Free SGD interpolates the two gradient locations. With mixing coefficient $b$, the model differentiates at $y=(1-b)z+bx$, takes the step from $z$, then moves $x$ toward the **updated** $z$. The coefficient $b$ controls where gradients are measured. The averaging coefficient controls how much of each new base enters the model for prediction. AdamW adds a running average of squared gradients for coordinate-wise scaling and separate weight decay. The default schedule-free form replaces the ordinary first-moment buffer with this interpolation.

Equations 3–5 use a uniform average that includes the initial point. Section 4.3 and Algorithm 1 use squared effective learning rates as weights, beginning with the first **updated** point. Theorem 1 assumes independent, identically distributed samples, uniformly Lipschitz sample losses, a convex expected objective and a constant step chosen using distance, gradient bound **and horizon**. At distance $D$ from a minimizer and Lipschitz bound $G$, the choice $\gamma=D/(G\sqrt{T})$ gives the uniform average in §2 an expected objective gap at most $DG/\sqrt{T}$. Theorem 2 more generally relates the weighted average's objective gap to the online optimizer's weighted linearized losses, allowing interpolated gradient locations. It does not provide this convex bound for adaptive neural-network training. Selecting an effective constant step for a neural network with an unknown budget remains an empirical decision. [Paper, §§2–2.1, 4.3 and Appendix A](https://papers.nips.cc/paper_files/paper/2024/file/136b9a13861308c8948cd308ccd02658-Paper-Conference.pdf)

## Build one update

Inputs for the explicit-state trainer are dense differentiable weights shared by all examples, a batch of inputs and labels, and a task loss. The same trainer can instead store the gradient point in a compact model buffer, as defined below. The example caller uses mean classification loss. Each parameter group has its own positive peak rate, nonnegative decay, fixed warmup length $W$ in successful steps, and mixing coefficient $b\in[0,1]$. The Adam branches also take a second-moment coefficient $q\in[0,1)$ and $\epsilon>0$. Initialize $x$ and $z$ with independent copies of the same weights. Set $v$, the successful-step count $t$ and the accumulated weight $S$ to zero per group. Variables named next are staged for all groups before committing. Each trainable parameter receives a gradient on every accepted update in this example. For compact storage, initialize the weight buffer $p=z$ and set optimizer mode to training before the first forward. The block uses a transactional update as an engineering choice. All groups must pass the checks together. The release updates groups in place. Equivalence concerns dense, finite, successful updates at supported settings.

```text
for each training batch (a, label):
    for each group:
        if storage == explicit: y = (1-b)*z + b*x
        else: assert mode == training; y = p
    logits = model(a, parameters=all y, mode=training)
    loss = mean_i(-log_softmax(logits[i])[label[i]])
    g = gradient(loss, all y)                # x and z are optimizer state
    if loss or any unscaled gradient is nonfinite: reject attempt before staging
    for each group, using its part of g:
        k = t + 1
        h = peak * (1 if W == 0 else min(1, k/W))
        if variant == SGD:
            step = h
            d = g + decay*y
        else:
            v_next = q*v + (1-q)*g*g
            correction = 1-q^k
            if variant == AdamW_paper:
                step = h*sqrt(correction)
                d = g/(sqrt(v_next)+epsilon) + decay*y
            else:                             # release AdamW, inner momentum disabled
                step = h
                d = g/(sqrt(v_next/correction)+epsilon) + decay*y
        w = step*step                         # monotone warmup, fixed peak thereafter
        S_next = S+w
        if not finite(S_next) or S_next <= 0: reject whole attempt before division
        c = w/S_next
        z_next = z-step*d
        if storage == explicit:
            x_next = x + c*(z_next-x)
        else:
            p_next = (1-c)*p + c*z + step*(b*(1-c)-1)*d   # old p and z
            # next forward reads this p_next after commit
    if all gradients and candidate tensors/scalars finite and all S_next > 0:
        commit all next values, including t = k for each group
    else:
        discard all optimizer candidates; handle failed numerical step in trainer
    # continue to the next batch using the committed state
if storage == explicit: return all x, including the initial x if no step succeeded
switch(evaluation) on the compact optimizer as defined below
return all p
```

Stochastic weight averaging also exports a single averaged network. Its original recipe samples a late trajectory under a constant or cyclical rate. Those averaged parameters do not feed back into the gradient point. Here changing the average changes the next training forward through the interpolation. This distinction matters when resuming from a deployment checkpoint. [Izmailov et al., §3](https://proceedings.mlr.press/r16/izmailov18a.html)

The explicit $x,z$ representation works at $b=0$ and $b=1$. The pinned SGD constructor requires $0<b<1$, even though some endpoints are valid in the mathematics. Decay uses the pre-update $y$ outside the Adam denominator. The paper folds second-moment bias correction into the effective step, changing both decay and averaging weights. Since v1.3 the ordinary released AdamW applies correction inside the denominator, and warmup alone scales decay. The pinned code tracks a maximum step for weighting and permits a time exponent. With monotone warmup, constant peak and default exponents (0 and 2), the successful-update arithmetic reduces to the block above under the stated dense conditions. A changing external rate, optional inner momentum, missing gradients in conditional layers, and sparse parameter updates require their own state conventions. Algorithm 1 prints a return of $x_T$ although its last loop iteration writes $x_{T+1}$. This caller returns the last committed average, consistent with the optimizer's evaluation operation. [Paper-compatible AdamW](https://github.com/facebookresearch/schedule_free/blob/70785b53e778d0e872c0bbb75ff4ee54ee10c291/schedulefree/adamw_schedulefree_paper.py) · [Released AdamW](https://github.com/facebookresearch/schedule_free/blob/70785b53e778d0e872c0bbb75ff4ee54ee10c291/schedulefree/adamw_schedulefree.py) · [Released SGD](https://github.com/facebookresearch/schedule_free/blob/70785b53e778d0e872c0bbb75ff4ee54ee10c291/schedulefree/sgd_schedulefree.py)

For a scalar check, set $b=0.5$, initial $x=z=0$, constant SGD step 1, decay 0 and loss $(y-a)^2/2$. Successive labels $a=2,4,0$ give $(z,x)=(2,2),(4,3),(0.5,13/6)$. On step three the gradient is 3.5. Using 3 from the average would give base 1, and using 4 would give base 0. A linear prediction on input 1 returns $13/6$ after the third update. For AdamW try $x=z=2$, $g=0$, $q=0.75$, decay 0.1, peak 1 and no warmup. Both variants keep $v=0$ and $c=1$, but the first paper-compatible step produces $x=1.9$ and the released step produces $x=1.8$.

## Validate and restart the right model

Inputs for a compact implementation are a model weight buffer $p$, a separate base $z$ and a mode flag per group, with $0<b\leq1$. Initialize $p=z$ in evaluation mode. In training $p$ represents $y$. In evaluation $p$ represents $x$. State includes normalization buffers, model configuration, the optimizer version, group settings and counters. The optional calibration below is a proposed isolation of the authors' training-data refresh. It preserves the original running buffers and random/data state for continuation. Forward evaluation uses fixed statistical buffers and disables dropout. A calibration pass enables just the batch-normalization updates on an isolated model, using a declared set of representative training batches.

```text
switch(target):
    for each group where mode differs from target:
        if target == evaluation: p = z + (p-z)/b
        else:                    p = b*p + (1-b)*z
        mode = target
    refresh any cached forward weights from p

# Boundary after a successful training step, before taking another batch.
switch(evaluation)
restart = copy(model state at p, including original training normalization buffers,
               optimizer state including z, v if present, counters and evaluation flag,
               data cursor, random generators and mixed-precision scaler if present)
save restart atomically
inference = independent model copy at p in evaluation mode
if inference uses running batch-normalization statistics:
    enable running-statistic updates only in its batch-normalization layers
    for a in representative training calibration batches: forward(inference, a) without gradients
    disable running-statistic updates
predictions = forward(inference, held_out_inputs) without gradients
save inference weights and its calibrated buffers for deployment
# Continue, including after an interruption.
restore restart into matching model, optimizer and trainer
switch(training)
set model to training; process the next batch using the compact branch of the trainer above
return predictions
```

For example, $z=4$, $x=3$, $b=0.5$ gives training $p=3.5$. An evaluation switch yields 3, repeated evaluation leaves 3, and resume restores 3.5. With $b=0$, the buffer equals the base regardless of $x$, so the inverse is not unique. Store explicit $x,z$ when studying that endpoint. At small positive $b$, subtraction and division can magnify rounding, especially with low-precision weights. Prefer full-precision master state for that comparison. The compact branch follows by substituting the new explicit $x$ and $z$ into $p_{\rm next}=bx_{\rm next}+(1-b)z_{\rm next}$. For the third SGD step in the scalar example, the old buffer is 3.5, the base is 4 and the direction is 3.5. With $c=1/3$ the compact update gives $p_{\rm next}=4/3$ and $z_{\rm next}=0.5$. Switching to evaluation recovers $13/6$. This keeps two persistent weight-sized tensors for SGD or three including the Adam second moment. The explicit version can materialize an additional gradient point. The pseudocode's staged candidates and isolated validation model increase peak memory, so count their cost separately.

The authors' example uses up to 50 training batches in model training mode at optimizer evaluation weights. Ordinary exponential running statistics retain part of their old values. The number of batches and normalization convention therefore affect calibration. The proposed copy keeps validation from altering the next training forward. If a rejected forward mutated batch statistics or consumed random samples, exact retry additionally requires restoring the pre-forward buffers, random state and cursor. Sharded optimizers and low-precision parameter caches need synchronized copies of the switched weights before any forward. [Official checkpoint and normalization guidance](https://github.com/facebookresearch/schedule_free/blob/70785b53e778d0e872c0bbb75ff4ee54ee10c291/README.md)

## Evidence and engineering choices

Figure 1 compares one schedule-free trajectory against cosine runs ending at different horizons. ResNet-50 accuracy rises faster at intermediate epochs, and the 124-million-parameter language model reaches lower loss at several stopping steps. In Figure 3, ImageNet's 100-epoch endpoint is 76.90% top-1 for both schedule-free and cosine, while the language-model test losses are 2.831 and 2.853. Standard errors are 0.03 and 0.06 percentage points for ImageNet, 0.008 and 0.004 loss units for the language model. The authors tuned each method's rate and decay and also swept schedule-free mixing. Appendix G lists different rates and decay for these runs. These comparisons support the combined recipe under those budgets. They cannot assign the difference to interpolation alone. Figure 4 uses normalized time and ten seeds on seven plotted AlgoPerf tasks. ResNet-50 was excluded because both compared optimizers missed the target. The authors report marginally weaker DeepSpeech performance and suggest that missing normalization refresh affected the speech models. Recalibrating the same checkpoint at the same weights would directly test that explanation. [Figures 1–6 and Appendix G](https://papers.nips.cc/paper_files/paper/2024/file/136b9a13861308c8948cd308ccd02658-Paper-Conference.pdf)

- **Interruptible image training.** Keep architecture, labels, augmentations and training batch size fixed. Start from a reproducible SGD baseline. For an ImageNet ResNet-50 replication the paper used a peak of 1.5, mixing 0.9, decay 0.00005 and 5% warmup in the 100-epoch setting. Translate warmup into an absolute step count when the final duration is unknown. Compare several planned stopping points, with calibration forwards charged to the time budget. A discrepancy between predictions at $x$ before and after calibration points to buffers rather than the gradient update.
- **Language training.** Use the existing token loss and mask; swap the optimizer and preserve the original token stream. Layer normalization needs no running-statistic calibration. The paper's NanoGPT experiments used a larger peak (0.005 vs 0.0005) and mixing 0.98. At 0.9 the authors observed rising loss. In a new model sweep peak and decay jointly under equal tokens, then test higher mixing if early loss rises. Document clipping: the authors specifically disabled it here. Increasing mixing changes gradient locations and can slow response when the base is far from its average.
- **Warm start from existing weights.** Set $x=z$ to the pretrained model, clear optimizer history and begin a new local warmup. Predictions are initially preserved with the same buffers. The first regularized step can change every active parameter. A frozen group should be excluded from updates; when unfreezing it, initialize a fresh group at its present weights and declare its local warmup. This is a new optimization run. A weights-only inference export lacks the base and averaging history required for exact continuation.
- **Compare under the actual stopping rule.** A fixed known deployment date makes a separately tuned finite-horizon decay a valid comparator. Give each route the same tuning allowance, identify fixed checkpoints before reading validation, record final and intermediate quality plus wall time, and inspect squared-gradient scales, $x-z$ distance and calibrated versus uncalibrated predictions. Compare classical averaging and the interpolated variant at matched tuning budgets if the purpose is causal attribution. Keep ordinary supervised inference on the exported $x$; it costs one forward per batch.

This study reconstructs the optimizer and its users. It does not reproduce the competition training infrastructure, extend the convex theorem to neural networks or measure speed on a new host. Source and figure inspection
