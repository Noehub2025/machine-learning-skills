# Set or revise training settings

**Contents**

[3.1 Choose a starting recipe and define the budget](#31-choose-a-starting-recipe-and-define-the-budget) · [3.2 Decide which parameters to train and how to group them](#32-decide-which-parameters-to-train-and-how-to-group-them) · [3.3 Choose batch size, gradient accumulation, and data parallelism](#33-choose-batch-size-gradient-accumulation-and-data-parallelism) · [3.4 Choose the optimizer and learning rate together](#34-choose-the-optimizer-and-learning-rate-together) · [3.5 Configure weight decay and any gradient clipping](#35-configure-weight-decay-and-any-gradient-clipping) · [3.6 Choose a learning-rate schedule](#36-choose-a-learning-rate-schedule) · [3.7 Choose stopping and checkpoint selection rules](#37-choose-stopping-and-checkpoint-selection-rules) · [4.1 Choose an adjustment that addresses the observation](#41-choose-an-adjustment-that-addresses-the-observation) · [4.2 Check batch size, learning rate, and budget together](#42-check-batch-size-learning-rate-and-budget-together) · [4.3 Replan the remaining schedule when extending a run](#43-replan-the-remaining-schedule-when-extending-a-run) · [4.4 Reestablish a suitable learning rate when changing optimizers](#44-reestablish-a-suitable-learning-rate-when-changing-optimizers) · [4.5 Limit the scope of an adjustment](#45-limit-the-scope-of-an-adjustment)

## Starting point

Start from the applicable recipe for the chosen family and parameterization. Specify trainable groups, optimizer, learning rate, effective batch, decay, schedule and budget in units of actual optimizer updates. For an existing run, identify the change the evidence supports and which other settings it couples to. A rate measured at fixed momentum gives limited evidence for the best rate after momentum is retuned.

## 3. Establish an initial training configuration

The settings affect one another. Work through them in the following order and revisit earlier choices when a later decision changes their assumptions.

### 3.1 Choose a starting recipe and define the budget

#### Reuse a suitable combination of settings

| Available evidence | Starting point | Reason |
|---|---|---|
| A stable recipe exists for the same task and a comparable model and data scale. | Inherit its optimizer, learning rate, batch size, schedule, and budget together. | Narrow the search. |
| The model is pretrained. | Use the fine-tuning configuration for that model and adaptation method. | Preserve useful representations while controlling the extent of adaptation. |
| No reliable recipe exists. | Try a few interpretable configurations and establish stable learning. | Obtain a baseline for comparison promptly. |
| The compute budget is much smaller than in the reference recipe. | Reconsider batch size, schedule, and training duration together. | Simply truncating the run may omit the stages appropriate to a short budget. |

The same learning rate can behave differently after changes to initialization, loss normalization, effective batch size, or training duration.

#### Express the training budget in meaningful units

| Data and training conditions | Units to record | Reason |
|---|---|---|
| Finite training set of fixed size | Epochs, parameter updates, and cumulative examples | Distinguish passes through the data from optimization progress. |
| Variable-length text, speech, or similar inputs | Valid tokens, frames, or other relevant units, plus updates | The same number of examples can supply very different amounts of work and supervision. |
| Graphs, point clouds, or samples of widely varying size | Examples and nodes, edges, or points, plus updates | Sample count alone poorly describes the workload. |
| A strict runtime or compute budget | Elapsed time or device-hours, together with updates and data processed | Report how much training actually fits in the budget. |

Distinguish two budgets.

- **Exploration budget.** How much computation is available to try configurations?
- **Per-run budget.** How long may a single candidate train?

Short runs can eliminate clear failures and infeasible settings. Give the remaining competitive candidates enough training to support the intended decision.

### 3.2 Decide which parameters to train and how to group them

#### Group parameters by their source and role in adaptation

| Parameter or module | Purpose | Candidate setting |
|---|---|---|
| Fixed external embeddings supplied as input | Learn to use the existing representations. | Train the downstream modules. The fixed vectors have no learning rate. |
| Trainable embedding table initialized from an external source | Preserve useful semantics while adapting to the task. | Freeze the table or use a smaller learning rate. |
| Pretrained backbone with high transfer value | Adapt existing capabilities to the task. | Use a smaller learning rate than for newly initialized modules. |
| Randomly initialized projection, fusion module, or output head | Learn a new task-specific mapping. | Use the base rate for new parameters. |
| Randomly initialized embeddings | Learn representations from the current supervision. | Train at the rate for new parameters. |
| Substantial difference between pretraining and target domains | Give the existing representations enough freedom to change. | Compare unfreezing more layers or raising the learning rate. |
| Specialized adaptation modules such as adapters or low-rank adaptation (LoRA) | Adapt with a limited set of trainable parameters. | Consult the configuration for the adaptation method. |
| Representations must remain compatible with an external system. | Preserve the meaning of an existing representation or interface. | Freeze it initially and learn the change in a new adapter. |

Two or three groups with clear roles usually suffice initially. A model trained entirely from scratch can start with one rate when its modules have the same training requirements.

#### Describe each group's rate as a multiple of a base rate

A convenient parameterization is

$$
\eta_g(t) = r_g\,\eta_{\mathrm{base}}(t)
$$

where the symbols have the following meanings.

- $g$ identifies the parameter group.
- $t$ measures training progress.
- $\eta_{\mathrm{base}}(t)$ is the base learning-rate schedule.
- $r_g$ is the multiplier for group $g$.
- $\eta_g(t)$ is the rate applied to that group.

If a reliable pretrained backbone and a random new head train together, use a suitable fine-tuning recipe when available. Otherwise, with a reasonable backbone rate, try a head rate about ten times as large. The table expresses this trial with the head rate as the base. The timm optimizer interfaces support parameter groups. [timm optimizers][timm-optimizers]

| Parameter group | Candidate multiplier | Rate with a base peak of $3\times10^{-4}$ | Purpose |
|---|--:|--:|---|
| New projection, fusion module, or head | $1$ | $3\times10^{-4}$ | Learn the task mapping. |
| Pretrained backbone | $0.1$ | $3\times10^{-5}$ | Adapt gently. |
| Trainable embeddings to preserve more closely | $0.01$ | $3\times10^{-6}$ | Limit early changes. |
| Frozen module | Excluded from updates | — | Preserve parameter values. |

These are trial multipliers. If the new input mapping barely changes or the backbone loses a useful capability, [reassess which groups need stronger updates](../transfer/adaptation-scope.md#54-set-relative-update-strengths-for-inherited-and-new-parameters). If rates vary by depth, [check the full range](#apply-layer-wise-learning-rate-decay).

#### Choose between freezing, a lower rate, and gradual unfreezing

| Condition | Candidate | Purpose |
|---|---|---|
| The representation already fits and only the task mapping is missing. | Freeze the existing module and train the new one. | Avoid unnecessary adaptation and expense. |
| The representation needs limited adjustment and training is stable. | Train jointly from the outset using group-specific rates. | Let the modules adapt together. |
| A newly initialized module first needs a usable mapping. | Train it before unfreezing the existing modules. | Limit the early influence of an untrained module on the existing representation. |
| It is unclear which layers need to change. | Start with fewer trainable modules and expand if adaptation proves insufficient. | Keep the initial search manageable. |

When unfreezing a group, specify its rate, where it joins the schedule, and how much training remains.

#### Apply layer-wise learning rate decay

Consider different rates by depth when earlier pretrained layers need more protection than later ones. [Howard and Ruder, 2018][howard-and-ruder-2018]

For geometric decay, start with the rate of the last backbone layer and compute

$$
\eta_\ell(t) = \eta_{\mathrm{top}}(t)\,\rho^{L-\ell}, \qquad 0 < \rho \le 1
$$

where:

- The backbone has $L$ layers in order from input to output.
- $\ell=1,\ldots,L$ is the layer index.
- $\eta_{\mathrm{top}}(t)$ is the rate of the last backbone layer.
- $\rho$ determines how quickly rates decrease toward the input.

State which parameters follow the schedule. If embeddings count as layer zero, their multiplier relative to the top backbone rate is $\rho^L$. If embeddings have their own group rate, use that rate directly. A new head outside the backbone keeps its [group rate](#describe-each-groups-rate-as-a-multiple-of-a-base-rate). Do not apply depth decay a second time to a rate that already includes it.

Check the full range of rates in a deep network. With $L=24$, the first layer receives $0.9^{23}\approx0.089$ times the top rate for $\rho=0.9$, but only $0.8^{23}\approx0.0059$ times that rate for $\rho=0.8$.

If the new inputs require early layers to change substantially, move $\rho$ toward 1 or use separate groups. When transferring a recipe, check its indexing, model size and effective batch size together. The masked autoencoder (MAE) examples vary the decay factor with model size and scale the base learning rate with the effective batch size. [He et al., 2022][he-et-al-2022] · [MAE fine-tuning instructions][mae-fine-tuning-instructions] · [MAE parameter groups][mae-groups]

### 3.3 Choose batch size, gradient accumulation, and data parallelism

#### Distinguish the data in one forward pass from the data in one update

Let:

- $b$ be the microbatch size in one forward pass on one data-parallel replica.
- $A$ be the number of microbatches accumulated before a parameter update.
- $R$ be the number of data-parallel replicas.

With equal microbatch sizes and equally weighted samples,

$$
B_{\mathrm{update}} = bAR
$$

$B_{\mathrm{update}}$ is the total number of examples contributing to one update.

Count only **data-parallel replicas** in $R$. Devices used for tensor or pipeline parallelism do not multiply the number of examples.

#### Choose a batch size in practice

| Condition | Starting point | Tradeoff |
|---|---|---|
| Fixed-size examples and sufficient device memory | Measure feasible microbatches such as 32, 64, 128, and 256. | Find a useful throughput–memory tradeoff. |
| The desired update batch exceeds available memory. | Accumulate gradients from smaller microbatches. | Limit memory per forward and backward pass. |
| Input lengths or sample sizes vary widely. | Batch by tokens, nodes, pixels, or another measure of work. Bucket by size if useful. | Reduce padding and variation in peak memory. |
| Model operations depend on the actual forward batch. | Track both microbatch size and effective update batch size. | Preserve the conditions required for batch normalization or in-batch negatives. |
| Increasing the batch brings little additional throughput. | Keep the smaller feasible batch. | Avoid consuming more data or making fewer updates without a worthwhile speed gain. |
| Transferring an established training recipe | Start near its effective batch size. | Change fewer training conditions at once. |

Gradient accumulation reproduces only some aspects of a larger batch.

- Batch normalization usually computes its statistics from the examples involved in the actual forward pass.
- Accumulation does not combine in-batch negatives from separate contrastive forward passes.
- Random operations and the grouping of samples can also change the training trajectory.

If a smaller microbatch must reproduce the original update, [check both the forward computation and loss weights](training-loop.md#check-what-splitting-the-batch-changes).

#### Decide whether a larger update batch is worthwhile

If the choice is between the current batch and one larger size, compare them directly. Start from the same checkpoint, give each batch a suitable learning rate, and compare loss after processing the same number of examples or valid tokens. If the larger batch looks promising, measure how long each configuration takes to reach the same validation target. When the configurations use different numbers of devices, also compare total device-hours. [Merrill et al., section 3.1](https://arxiv.org/html/2505.23971v3#S3.SS1)

When many batch sizes are feasible and each trial is expensive, measure the **gradient noise scale** during training to choose which sizes to test first. For example, suppose two replicas each process $b$ independent, equally weighted examples. Before updating the model, record two values. Let $L$ be the average of the squared norms of the two local mean gradients. Let $Q$ be the squared norm of their combined mean gradient. Then proceed with the usual update on all $2b$ examples. On one device, two microbatches can provide the same measurements if splitting the forward pass preserves the loss and its weighting. [McCandlish et al., appendix A.1](https://arxiv.org/pdf/1812.06162#page=17)

For this two-group measurement, the estimated noise is $2b(L-Q)$ and the estimated signal is $2Q-L$. Average each quantity separately across nearby updates, then divide the averaged noise by the averaged signal. If the signal estimate is near zero or negative, or if collecting more updates still changes which batch sizes you would test, keep sampling or compare the candidates directly. A stable estimate gives you a starting point for trials. Keep the current batch as a baseline and confirm the choice against the validation target. [McCandlish et al., appendix A.1](https://arxiv.org/pdf/1812.06162#page=17) · [Merrill et al., section 3.3](https://arxiv.org/html/2505.23971v3#S3.SS3)

#### Recalculate the budget after changing the batch

For a training set of $N$ examples and $E$ complete epochs, ignoring incomplete final batches,

$$
U \approx \frac{EN}{B_{\mathrm{update}}}
$$

where $U$ is the number of parameter updates.

Increasing the effective batch size at fixed epochs reduces the number of updates. Recheck:

- The total update budget.
- Warmup length.
- When to reduce the learning rate.
- Validation frequency.
- Early stopping patience.

Some large-batch stochastic gradient descent (SGD) recipes scale the learning rate linearly and add warmup. The evidence is specific to the recipe and its training conditions. [Goyal et al. 2017][goyal-et-al-2017]

### 3.4 Choose the optimizer and learning rate together

#### Set a starting point and identify exceptions

**For a new dense network, start with Adam with decoupled weight decay (AdamW).** First tune the learning rate, parameter groups, batch size, training budget, and decay. Reconsider the optimizer when the task, measured resource use, or a relevant comparison gives a reason.

| Condition or goal | Starting point | Purpose and grounds for adjustment |
|---|---|---|
| New dense network needing a usable baseline | AdamW | Use adaptive updates with an explicit decay setting. Focus early tuning on learning rate, batch size, and budget. |
| A pretrained model needs controlled adaptation of old and new modules. | Consider AdamW with the model's fine-tuning recipe and group rates. | Let existing parameters change gently while new parameters learn. Use an established specialized alternative when its conditions apply. |
| No weight decay is needed and Adam is already configured. | Continue with Adam or set AdamW decay to zero. | With other algorithm options and hyperparameters matched, the core updates agree at zero decay. |
| An embedding table produces genuinely sparse gradients. | Select an optimizer supporting the gradient format. | Sparse and dense parameters may need different compatible update rules. |
| AdamW's optimizer state is the main device-memory bottleneck. | Compare state sharding, lower-precision state, or a suitable optimizer with smaller state. | Target measured memory use and check both prediction quality and actual speed. |
| Evidence favors SGD with momentum for quality, resources, or reproduction. | Use SGD with momentum. | Base the choice on the workload or an explicit reproduction requirement. |

Check sparse-gradient support separately. PyTorch's embedding documentation lists the supported optimizers. [PyTorch Embedding][pytorch-embedding]

#### When to try Muon for Transformer pretraining

When training a Transformer language model from scratch, compare a tuned AdamW baseline with Muon on the hidden attention and feedforward weight matrices. Muon approximately orthogonalizes the momentum update for each matrix. Keep the input embeddings, final output layer, biases, and normalization parameters on AdamW. If the embedding and output layer share a weight, assign it to AdamW once. The original recipe also processes query, key, and value updates separately when their weights are stored in one tensor. [Jordan, empirical considerations](https://kellerjordan.github.io/posts/muon/#empirical-considerations)

Choose learning rates for the implementation you use. Jordan’s example uses `0.02` for the Muon group and `0.0003` for the AdamW group. Moonshot’s version rescales each matrix update to match the typical size of an AdamW update, so the tuned AdamW learning rate is a reasonable starting point for that version. Give both configurations comparable tuning effort. Compare validation quality after the same number of training tokens and measure elapsed time to the same validation target on your hardware. For fine-tuning, start with the pretrained model’s established recipe. [Jordan’s implementation](https://github.com/KellerJordan/Muon#usage) · [Moonshot, section 2.2](https://arxiv.org/html/2502.16982#S2.SS2) · [Fine-tuning experiments](https://proceedings.mlr.press/v306/qu26e.html)

#### Choose trial learning rates when a suitable recipe is unavailable

For small or medium-sized models trained from scratch without a reliable recipe, the following are initial AdamW trial rates:

$$
10^{-4}, \quad 3\times10^{-4}, \quad 10^{-3}
$$

Start with the middle value and use its behavior to decide which direction to try.

| Initial behavior | Next trial | What it tests |
|---|---|---|
| Stable but very slow loss reduction within budget | Compare a higher rate. | Are updates too conservative? |
| Loss oscillates and struggles to recover after large updates. | Compare a lower rate and, if necessary, longer warmup. | Are updates too aggressive? |
| Training loss falls and validation improves. | Keep the configuration and check whether the budget is sufficient. | Further rates need a reason to be tested. |
| Training loss falls but validation deteriorates quickly. | Inspect extent of adaptation, regularization, and stopping. | Optimization speed may not explain the problem. |
| Unfreezing a pretrained group immediately harms performance. | Lower that group's rate first. | Preserve the new modules' ability to learn. |

For pretrained models, start with the recipe for the actual weights and adaptation method.

#### Set momentum and numerical parameters from a defensible baseline

| Setting | Common starting value | When to adjust it |
|---|---|---|
| AdamW $\beta_1$ | $0.9$ | The recipe specifies a change, or the interaction between changing gradients and momentum causes a demonstrable problem. |
| AdamW $\beta_2$ | $0.999$ | The squared-gradient statistic needs to adapt at a different rate. |
| AdamW $\epsilon$ | $10^{-8}$ | Numerical precision or gradient scale causes a specific problem. |
| SGD momentum | $0.9$ or the reference recipe's value | Evidence points to a convergence or stability issue. |

$\beta_1$ controls the first-moment estimate, $\beta_2$ the estimate of squared gradients, and $\epsilon$ stabilizes the denominator. The AdamW values above also appear in the PyTorch defaults. [PyTorch AdamW][pytorch-adamw]

Usually resolve learning rate, batch size, and budget before expanding the search to these settings.

### 3.5 Configure weight decay and any gradient clipping

#### Choose how much to shrink parameters over the run

| Condition | Starting point | Purpose |
|---|---|---|
| An established recipe applies. | Reuse both its coefficient and its selection of parameters to decay. | Preserve the tested regularization arrangement. |
| AdamW without an established recipe | Try $10^{-2}$ on weights for which decay is appropriate. Compare $10^{-3}$ or zero if needed. | Establish an interpretable regularization candidate. |
| The model clearly struggles to fit the training set. | Check for excessive decay. | Allow the fit the task requires. |
| Training continues to improve while validation deteriorates. | Compare a moderate increase in decay alongside the stopping policy. | Limit overfitting. |
| Pretrained parameters should retain their representations. | Inherit or choose a decay rule suitable for their role. | Balance preservation and adaptation. |

Decide whether to decay biases, normalization scales and offsets, and embedding tables according to their role and the recipe. An established recipe may exclude certain groups. Embeddings with different roles need not all receive the same treatment.

PyTorch `AdamW` defaults to `weight_decay=0.01` for its parameter groups. Biases and normalization parameters that receive updates are also decayed unless assigned to a group with a different setting.

The AdamW update can be written as

$$
\theta_{g,t+1} = \bigl(1 - \eta_g(t)\lambda_g\bigr)\theta_{g,t} - \eta_g(t)\,u_{g,t}
$$

where:

- $\theta_{g,t}$ contains the parameters of group $g$ before the update.
- $\eta_g(t)$ is its learning rate.
- $\lambda_g$ is its weight-decay coefficient.
- $u_{g,t}$ is the adaptive gradient term from Adam.

**Learning rate, weight decay, and the number of updates jointly determine cumulative shrinkage.** Equal decay coefficients can have different effects for different group rates or training lengths. [PyTorch AdamW][pytorch-adamw]

In this PyTorch convention, the decay term uses the full learning rate. Algorithm 2 of the AdamW paper instead multiplies its decay coefficient by the schedule multiplier separately from the base step size. Check the convention before transferring a numerical coefficient between implementations. [Loshchilov and Hutter, Algorithm 2][loshchilov-and-hutter-algorithm-2]

#### Clip gradients when stability warrants it

| Training condition | Candidate action | Purpose |
|---|---|---|
| The reference recipe clips gradients. | Start with its setting. | Preserve its tested stability properties. |
| Occasional large gradients disrupt otherwise stable training. | Consider global gradient-norm clipping. | Limit the effect of exceptional gradients. |
| Training is already stable. | Start without clipping. | Keep the configuration simple. |
| Almost every update is clipped heavily. | Check the loss scale, learning rate, and threshold. | Avoid continually suppressing useful updates. |
| Gradients are already nonfinite. | Find the first numerical failure. | Clipping generally cannot repair a nonfinite gradient. |

A global norm threshold of `1.0` is a trial value in some configurations. Its meaning depends on loss normalization, model size, and the gradient distribution.

Clipping is most useful for occasional large gradients. If training needs strong clipping at almost every step, revisit settings such as the learning rate. [Google Research tuning playbook][google-research-tuning-playbook]

### 3.6 Choose a learning-rate schedule

#### Use the available training horizon and feedback

| Training conditions | Candidate schedule | Purpose and tradeoff |
|---|---|---|
| A fixed total budget | Cosine or linear decay | Allow larger early updates and smaller late refinements within the budget. |
| The run may be extended or models are needed at several budgets. | Warmup–stable–decay (WSD) | Extend the constant-rate phase as needed and decay toward the end. The best rate may still depend on training length. |
| A reliable staged recipe exists. | Step or milestone schedule | Preserve a useful sequence of stages. |
| Validation is reliable but the required duration is unknown. | Reduce the rate on a validation plateau. | Respond to observed stagnation. |
| Training is short and stable at a small rate. | Constant rate or simple schedule | Leave enough of the budget for effective updates. |
| An established one-cycle or comparable recipe applies. | Retain the schedule with its accompanying settings. | Reuse the complete tested procedure. |

MiniCPM used warmup, a constant-rate phase, and a final decay to support continued training. [MiniCPM][minicpm] The stable phase can proceed without committing in advance to a fixed end step as cosine and linear decay usually require. [Power Scheduler][power-scheduler] Experiments nevertheless found that the preferred learning rate could change with training duration. [Power Scheduler][power-scheduler]

`ReduceLROnPlateau` reduces the rate when its monitored quantity stops improving. Specify whether the improvement threshold is absolute or relative, and set a floor per parameter group if appropriate. [PyTorch ReduceLROnPlateau][pytorch-reducelronplateau]

#### Decide whether to warm up the learning rate

Warmup reduces the risk of unstable updates at the beginning of training.

Consider it when:

- The initial target learning rate is large.
- The batch size has increased substantially.
- A deep network is unstable early in training.
- New and pretrained modules begin adapting jointly.
- The reference recipe uses warmup.

Without a recipe, 1–5% of the planned updates is a candidate range. Stable training at a small rate may need no warmup. On a short run, check how much of the useful training window warmup would consume.

The appropriate duration depends strongly on the workload. [Google Research tuning playbook][google-research-tuning-playbook]

#### Advance the schedule in the intended unit of progress

Specify which event advances the schedule:

- A parameter update.
- A completed epoch.
- A given number of processed tokens or other data units.
- A validation event.

For an update-based schedule, advance once per parameter update, including when several microbatches contribute to that update. A plateau scheduler runs after the relevant validation result is available.

#### Preserve group rate ratios when the design calls for them

A common multiplicative schedule preserves group ratios. For example, configure PyTorch `LambdaLR` to multiply each group's initial rate by the same function of progress.

If all groups approach the same nonzero absolute floor, their ratios will change. PyTorch `CosineAnnealingLR` takes an absolute `eta_min`. Set the floor according to whether the groups should still use different rates late in training. [PyTorch CosineAnnealingLR][pytorch-cosineannealinglr]

Specify at least each group's peak rate and whether its ratio to the other groups should remain fixed.

Give groups separate schedules when they have distinct adaptation phases that justify them.

### 3.7 Choose stopping and checkpoint selection rules

#### Make four related decisions separately

| Decision | Purpose |
|---|---|
| Maximum budget | Limit total investment in this run. |
| Learning-rate reduction | Change the update scale and continue seeking improvement. |
| Early stopping | End a run after a sustained lack of meaningful progress. |
| Best checkpoint | Determine which model state to use. |

Early stopping can avoid low-return training late in a run or limit continued training after validation deteriorates. Its usefulness depends on the validation feedback and training stage.

| Condition | Candidate policy | Reason |
|---|---|---|
| Duration is uncertain and validation is timely and stable. | Use early stopping with an overall maximum budget. | Let useful progress determine the actual duration. |
| Fine-tuning tends to overfit early. | Save the best checkpoint and choose a suitable patience window. | Preserve a good adaptation state. |
| Validation is noisy or infrequent. | Allow more observations, or begin with a fixed budget. | Avoid calling a plateau prematurely. |
| A planned rate drop or unfreezing stage has yet to occur. | Require a minimum training stage before stopping. | Allow the planned change to take effect. |
| The comparison requires a fixed update or data budget. | Match the stopping policy to the comparison. | Keep actual training investment interpretable. |

#### Choose a quantity to monitor

Prefer a validation metric aligned with the model selection criterion.

If the task metric changes in coarse steps, a smoother validation loss can help judge progress once its relationship to task performance is known. Use training loss to diagnose optimization. Reserve the test set for its intended evaluation.

For multitask training, use the agreed primary task or combined selection criterion.

#### Define meaningful improvement

A setting such as `min_delta` determines how much improvement over the best monitored value resets patience.

- Start with zero when the metric is stable and even small improvements matter.
- For a noisy metric, consider a meaningful improvement threshold and a longer observation window.
- Express the threshold in the appropriate units for the metric.

Increasing the threshold changes what counts as progress. Extending patience gives the run more opportunities to demonstrate it.

#### Set the patience window

First decide how many more updates are worth providing after the last meaningful improvement.

Let:

- Validation occur every $V$ updates.
- The desired waiting period be approximately $U_{\mathrm{wait}}$ updates.
- $P$ be the number of consecutive validation checks without improvement that the run will allow.

A starting value is

$$
P \approx \left\lceil \frac{U_{\mathrm{wait}}}{V} \right\rceil
$$

For a wait of about 3,000 updates:

- Validation every 500 updates gives about six checks.
- Validation every 1,000 updates gives about three checks.

Verify exactly when the implementation increments the counter and triggers stopping.

#### Coordinate stopping with rate reductions and unfreezing

When a plateau should first trigger a rate reduction:

1. Lower the rate.
2. Allow the planned additional training window.
3. Stop if there is still no meaningful improvement.

Setting the stopping patience above the scheduler patience may be insufficient. Account for thresholds, counter resets, and cooldown.

Allow newly unfrozen modules to adapt. A defined phase transition may restart the observation window while the overall budget still bounds the run.

#### Choose the model to use after stopping

Early stopping generally runs beyond the best validation result to see whether improvement resumes. If the selection rule calls for the best state seen during training, save it when it occurs and reload it at the end, or configure the framework to restore it.

Saving the best state and resetting patience can use different thresholds. A small improvement can merit saving weights without restarting the waiting period. Keras makes restoring the best weights a separate option, disabled by default. [Keras EarlyStopping][keras-earlystopping]

## 4. Adjust an existing training configuration

Identify which outcome the change should improve:

- Whether training works at all.
- Time to a target level of performance.
- Predictive quality attainable within budget.
- Validation performance and resistance to overfitting.
- Device memory and runtime cost.

### 4.1 Choose an adjustment that addresses the observation

| Observation | First adjustment to consider | Purpose |
|---|---|---|
| Loss fails to fall from the outset. | Return to [Section 2](check-training.md#2-check-whether-training-is-working). | Verify the training path. |
| Training and validation continue improving at the end of the budget. | Extend the run or revise the latter part of the schedule. | Give the configuration enough time to learn. |
| Training loss falls slowly and the rate is already small. | Try a larger rate or later decay. | Test whether updates became small too soon. |
| Training loss oscillates at a high level. | Inspect update size and compare a lower rate. | Improve stability. |
| Training improves while validation deteriorates. | Use the best checkpoint and revisit stopping and regularization. | Limit overfitting. |
| Validation drops rapidly after unfreezing. | Lower the pretrained group's rate or train the new modules first. | Reduce overly aggressive adaptation. |
| New modules have largely stabilized, and the frozen representation limits the task. | Unfreeze the relevant modules or increase their group rate. | Permit more adaptation. |
| Training stops immediately after a rate reduction or after unfreezing. | Adjust minimum stage length and the observation window. | Give the change time to take effect. |
| Throughput is low despite unused device compute capacity. | Check data waits, padding, microbatch size, and execution overhead. | Spend more of the budget on useful training. |
| Device memory is exhausted. | Revisit microbatch size, precision, accumulation, or a suitable memory optimization. | Fit the workload and verify that the training objective is preserved. |

### 4.2 Check batch size, learning rate, and budget together

| Change | Consequence | Decision to revisit |
|---|---|---|
| Increase effective batch at fixed epochs. | Fewer updates. | Learning rate, update budget, and timing of schedule changes. |
| Increase effective batch at fixed updates. | More data processed. | Whether the run still fits its data and compute budgets. |
| Decrease microbatch size and increase accumulation at fixed effective batch. | Batch-dependent forward behavior and efficiency can change. | Batch normalization, in-batch interactions, and throughput. |
| Add data-parallel replicas. | Effective batch can grow. | Whether to preserve the old effective batch or change the recipe. |
| Change the valid token count or loss denominator. | Gradient scale and statistics may change. | Learning rate, clipping, and objective weights. |

### 4.3 Replan the remaining schedule when extending a run

Consider extending a run that is still improving at the budget limit. If the rate has already decayed to a very small value, adding epochs alone may yield little additional learning.

Choose according to the evidence.

| Current state | Possible continuation |
|---|---|
| The small rate still yields progress. | Keep it for a defined additional budget. |
| The rate is very small and progress has slowed substantially. | Start a new phase from a saved state and specify its rate and schedule. |
| The question concerns complete configurations at a longer budget. | Run the full revised schedules from comparable starting states. |
| Early stopping ended the run. | Identify a new reason to continue before changing the stopping policy. |

Changing a scheduler's duration in place can introduce a discontinuity in the current rate. Record an extension as a configuration change. When extensions are foreseeable, consider the WSD schedule in [Section 3.6](#36-choose-a-learning-rate-schedule) from the outset.

### 4.4 Reestablish a suitable learning rate when changing optimizers

Equal numerical learning rates can produce different updates with different optimizers.

When changing the optimizer, specify:

- Its learning-rate range.
- Its parameter groups.
- The meaning of weight decay and which parameters receive it.
- The schedule and budget.
- The starting model state.
- Whether to initialize new optimizer state.

When the question is which complete configuration works better, compare the two after giving each an appropriate opportunity for tuning.

### 4.5 Limit the scope of an adjustment

Initially compare a few candidates that answer one question. For example:

- If the rate may be too small, compare the current rate with about three times that value.
- If pretrained modules may be adapting too little, compare freezing them with training them at a small rate.
- If decay may start too early, compare the current schedule with a later decay.
- If regularization may be too strong, compare the current decay coefficient with a smaller one.

Adjust interacting settings together when there is a reason, as with batch size, learning rate, and update budget. A full factorial search over every setting is unnecessary.

[timm-optimizers]: https://huggingface.co/docs/timm/reference/optimizers
[howard-and-ruder-2018]: https://arxiv.org/abs/1801.06146
[he-et-al-2022]: https://arxiv.org/abs/2111.06377
[mae-fine-tuning-instructions]: https://github.com/facebookresearch/mae/blob/main/FINETUNE.md
[mae-groups]: https://github.com/facebookresearch/mae/blob/main/util/lr_decay.py
[goyal-et-al-2017]: https://arxiv.org/abs/1706.02677
[pytorch-embedding]: https://docs.pytorch.org/docs/2.15/generated/torch.nn.Embedding.html
[pytorch-adamw]: https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html
[loshchilov-and-hutter-algorithm-2]: https://arxiv.org/abs/1711.05101
[google-research-tuning-playbook]: https://github.com/google-research/tuning_playbook
[minicpm]: https://arxiv.org/abs/2404.06395
[power-scheduler]: https://arxiv.org/abs/2408.13359
[pytorch-reducelronplateau]: https://docs.pytorch.org/docs/2.15/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html
[pytorch-cosineannealinglr]: https://docs.pytorch.org/docs/2.15/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html
[keras-earlystopping]: https://keras.io/api/callbacks/early_stopping/
