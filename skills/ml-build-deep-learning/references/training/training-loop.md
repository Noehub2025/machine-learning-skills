# Specify a training update

**Contents**

[5.1 Implement the model and its parameter groups](#51-implement-the-model-and-its-parameter-groups) · [5.2 Implement gradient accumulation and loss normalization](#52-implement-gradient-accumulation-and-loss-normalization) · [5.3 Choose numerical precision and order the update correctly](#53-choose-numerical-precision-and-order-the-update-correctly) · [5.4 Run validation and make stopping decisions](#54-run-validation-and-make-stopping-decisions) · [5.5 Save the selected model and resumable training state separately](#55-save-the-selected-model-and-resumable-training-state-separately) · [5.6 Use a short run on real data to check the implementation](#56-use-a-short-run-on-real-data-to-check-the-implementation) · [5.7 Record what will support the next decision](#57-record-what-will-support-the-next-decision)

## Starting point

Write the complete update from one or more microbatches. For accumulation, [check the forward computation and loss weights](#check-what-splitting-the-batch-changes). Handle empty supervision explicitly, synchronize distributed contributions, and keep clipping and scaling aligned with the optimizer step. Check gradients and parameter movement before recommending a longer run. End with the chosen weights, evaluation mode and any preprocessing needed for prediction.

## 5. Implement and start training

When the architecture and training configuration are already agreed, start here to turn them into a working procedure.

### 5.1 Implement the model and its parameter groups

Check that the implementation reflects these decisions:

- Loading pretrained weights and initializing new modules.
- Which parameters are frozen and the operating mode of each module.
- Parameter group membership, rate, and decay.
- Optimizer, scheduler, and unit of training progress.
- Batching, accumulation, and distributed execution.
- Validation, stopping, and checkpoint rules.

Give a shared parameter one update rule. PyTorch rejects a parameter assigned to multiple groups in an optimizer. If only part of a fused projection should adapt, [check the effective update on each projection](../transfer/adaptation-methods.md#check-the-scope-of-a-fused-projection).

A single optimizer can apply different learning rates to different groups. PyTorch supports this directly. [PyTorch optim][pytorch-optim]

After unfreezing, verify that the parameters actually receive updates. Add them to the optimizer if necessary, for example with `add_param_group`. Distributed wrappers can impose further requirements. PyTorch DistributedDataParallel (DDP) sets up gradient synchronization for the trainable parameters when the wrapper is constructed. Changing which parameters train may require rebuilding the wrapper. Use the supported procedure for the stage transition.

Freezing must also respect the module behavior chosen in [Chapter 6](../blocks/normalization.md#starting-point). Set batch-normalization statistics updates and dropout behavior explicitly where required.

With a shuffled PyTorch `DistributedSampler`, call `set_epoch` before iteration in each epoch so that the order changes between epochs. [DistributedSampler][distributedsampler]

### 5.2 Implement gradient accumulation and loss normalization

#### Check what splitting the batch changes

For the same examples and initial model state, check what changes when you split the batch. Two effects can occur together.

- **What each example sees.** If the loss compares examples, check the [candidates and their gradient paths](../learning/contrastive-learning.md#choose-updates-that-fit-how-candidate-features-are-computed). Adding gradients cannot restore comparisons omitted from the forward passes. If normalization uses batch statistics, check [which values supply them](../blocks/normalization.md#22-specify-the-statistics-axes-and-affine-parameter-axes). To reproduce the original update, preserve these dependencies. If they change intentionally, evaluate the changed training procedure.
- **How much each example contributes.** Check that the reductions preserve the intended weights. If denominators or task weights vary, [calculate the loss over the complete update](#weight-the-loss-over-one-update).

To check equivalence, control randomness and compare the accumulated gradient with the single-batch gradient before clipping or stepping. Also compare any running statistics or queues that later steps use. If the intended computation and loss weights agree and useful updates reach a weak branch, [test its readout on frozen features](../diagnosis/diagnose-learned-features.md#52-train-an-independent-readout-on-frozen-representations) before widening it.

#### Weight the loss over one update

Record the numerator, denominator, task weight and parameter update for each affected branch. If the intended unit is unclear, resolve [the unit of supervision](../learning/training-objectives-and-stages.md#53-aggregate-losses-according-to-the-unit-of-supervision) first.

Suppose each parameter update should minimize the mean over all valid units of supervision. For microbatch $a$, let:

- $S_a$ be the numerator of its loss.
- $n_a$ be its effective denominator.
- $L_a=S_a/n_a$ be its mean loss when $n_a>0$.

The objective for the update is

$$
L_{\mathrm{update}} = \frac{\sum_a S_a}{\sum_a n_a} = \sum_{a:\,n_a>0} \frac{n_a}{\sum_j n_j} L_a
$$

This mean requires a positive total denominator. For an empty microbatch, use its zero numerator contribution without forming a local mean. If the entire window has no valid supervision for this loss, follow the [learning procedure for an empty denominator](../learning/training-objectives-and-stages.md#53-aggregate-losses-according-to-the-unit-of-supervision).

Dividing every microbatch mean by the number of accumulation steps $A$ gives this objective when the denominators are equal.

Pay particular attention to weighting with:

- Variable-length sequences.
- Different numbers of valid tokens.
- Missing labels.
- Unequal counts of valid pixels or nodes.
- An incomplete final batch.

Retain the agreed task weights. If the objective weights examples equally, averaging over tokens instead changes the objective.

**Distributed example.** Suppose DDP averages gradients over $R$ processes. Let $S_{ra}$ be the sum of losses for microbatch $a$ on process $r$. The global denominator is

$$
N_{\mathrm{valid}} = \sum_{r,a} n_{ra}
$$

Assume fixed masks or weights determine this denominator and all processes use the same accumulation window. On each process, backpropagate the local quantity

$$
\frac{R\,S_{ra}}{N_{\mathrm{valid}}}
$$

for each microbatch. Averaging these gradients across processes gives the gradient of the global mean objective. [PyTorch DistributedDataParallel][pytorch-distributeddataparallel]

Obtain $N_{\mathrm{valid}}$ across the entire accumulation window before backpropagation, for example by fetching the batches and summing their counts across processes with an all-reduce. With `no_sync()`, place the intermediate forward and backward passes inside the context and synchronize the final backward pass of the window. [DDP synchronization][pytorch-distributeddataparallel]

### 5.3 Choose numerical precision and order the update correctly

| Condition | Candidate | Purpose |
|---|---|---|
| A numerical reference is needed or lower precision may be responsible for a failure. | 32-bit floating point (FP32) | Isolate the effect of precision. |
| The hardware and required operations support it well. | Mixed precision with bfloat16 (BF16), usually without gradient scaling | Reduce the cost of selected computations and activations. |
| Using 16-bit floating point (FP16) mixed precision | Use appropriate gradient scaling. | Handle the limited range of representable gradients. |
| A few operations or loss terms are numerically sensitive. | Retain higher precision for those operations. | Preserve stability while gaining efficiency elsewhere. |

Automatic mixed precision (AMP) selects precision by operation. [PyTorch torch.amp][pytorch-torch-amp]

For one update with gradient accumulation:

1. Start a new accumulation window and clear old gradients.
2. Compute each microbatch loss with the agreed weights and backpropagate.
3. Complete any required gradient synchronization at the end of the window.
4. If using gradient scaling, unscale the gradients.
5. If clipping is enabled, clip the complete accumulated gradient.
6. Run the optimizer update, accounting for numerical conditions that can cause a skipped step.
7. Update the gradient-scaler state.
8. Advance the schedule and progress counters in their intended units.

Keep the loss scale constant within one accumulation window. Unscale and clip only after accumulation is complete. [PyTorch AMP][pytorch-amp]

When the schedule counts **successful parameter updates**, a skipped update does not advance it. The data consumed still counts toward data progress. Record the two separately.

### 5.4 Run validation and make stopping decisions

For ordinary prediction-based validation:

- Set modules to the required evaluation mode.
- Disable gradient recording where gradients are unnecessary.
- Aggregate each metric according to its definition.
- Use the agreed validation result to update the scheduler, best-state record, and stopping decision.
- Restore the modes required for training afterward.

`model.eval()` changes the behavior of modules with separate training and evaluation modes. Gradient recording is controlled by automatic differentiation settings. [PyTorch autograd][pytorch-autograd]

For a mean loss, accumulate the correct numerator and denominator. The F1 score and area under the receiver operating characteristic curve (AUC) generally cannot be obtained by averaging scores from separate batches. In distributed validation, avoid counting repeated samples more than once.

If the recipe uses an exponential moving average (EMA) of weights or another form of weight averaging, specify which weights are evaluated and which are selected for use.

### 5.5 Save the selected model and resumable training state separately

| Artifact | Contents | Use |
|---|---|---|
| Selected model | Parameters, required buffers, model and preprocessing configuration, and associated validation result | Prediction and subsequent use. |
| Resumable state | Model, optimizer, parameter groups, scheduler, AMP state, progress, stage, best result, and early stopping state | Continue the training run. |
| Additional state for stochastic processes | Random number generator states, sampler state, and data progress | Continue the data order and stochastic process to the extent supported. |
| Run record | Configuration, code and data versions, and reason for stopping | Interpret and reproduce the result. |

Loading model weights and initializing a new optimizer starts a new training process from those weights. Continuing the original run requires its corresponding training state.

Copy or serialize the selected state when it is selected. In PyTorch, `best_state = model.state_dict()` retains references whose contents can change during later updates. [PyTorch saving and loading models][pytorch-saving-and-loading-models]

Prefer saving resumable state at an update boundary. Exact continuation from inside an accumulation window also requires pending gradients and the position within the window.

A seed alone cannot guarantee bitwise agreement across hardware, software versions, or nondeterministic operations. Record the environment and the level of reproducibility required.

### 5.6 Use a short run on real data to check the implementation

| Trial | Evidence | What it establishes |
|---|---|---|
| Forward pass and loss on a real batch | Inputs, predictions, targets, and masks connect as expected. | The interfaces and objective work together. |
| A few real updates | The intended parameter groups change and losses and gradients remain numerically valid. | The update path runs. |
| Short run including validation | Correct metric aggregation, mode changes, and saving the best state. | The training and selection paths work. |
| Save and resume once | Groups, schedule progress, and stopping state continue correctly. | There is a working recovery path for a long run. |
| Run a representative workload | Throughput, peak device memory, data waits, and time per update. | Whether the configuration fits the budget. |

Synthetic inputs can exercise the interfaces. Evidence from the real data path is needed before committing to a full run.

Use the short run to expose clear implementation and resource problems, then proceed to the planned training once there is sufficient evidence.

### 5.7 Record what will support the next decision

| Record | Purpose |
|---|---|
| Total training loss and key components | Identify which objectives improve or dominate. |
| Validation metrics and associated checkpoints | Select the model and explain the stopping decision. |
| Actual learning rates for each group | Check scheduling and unfreezing. |
| Microbatch size, accumulation, data-parallel scale, and count of valid supervised units | Explain which data contributed to each update. |
| Successful updates and skipped numerical steps | Distinguish data progress from optimization progress. |
| Actual throughput, training time, validation time, and peak device memory | Measure the run's cost. |
| Current stage, best result, and reason for stopping | Explain why training continued or stopped. |

Log gradient statistics when clipping or a stability investigation needs them. High-frequency monitoring of every module is rarely warranted throughout training.

## 6. Close the training run

Identify which situation ended the run.

| Outcome | Next decision |
|---|---|
| Budget exhausted while validation is improving | Decide whether to extend the budget or revise the schedule. |
| Early stopping triggered | Use the selected checkpoint and review actual training investment and the stopping evidence. |
| Training or numerical failure | Return to [Section 2](check-training.md#2-check-whether-training-is-working) with the preceding state and relevant logs. |
| Training works, but frozen modules constrain adaptation | Revisit parameter groups and unfreezing. |
| Training works, but input information or representation capacity is inadequate | Revisit the relevant input, relationship, or architecture chapter. |
| Several configurations completed successfully and one must be chosen | Compare prediction quality and measured resource use under the agreed validation protocol. Use [Chapter VIII](../diagnosis/diagnose-updates.md#starting-point) when the comparison raises an unresolved question about learning behavior. |

At the end of each run, record:

| Item | Details |
|---|---|
| Model and initialization | Configuration, source of pretrained parameters, new modules, and frozen scope. |
| Update rule | Optimizer, parameter groups, and each group's learning rate and decay. |
| Data and batches | Sampling, microbatches, accumulation, data-parallel scale, and how valid supervision is counted. |
| Schedule and budget | Warmup, main schedule, maximum budget, actual updates and data processed. |
| Model selection | Validation criterion, selected checkpoint, early stopping settings, and stopping reason. |
| Run conditions | Precision, devices, elapsed time, throughput, and peak device memory. |
| Resumable state | Checkpoint, training stage, and information needed to resume. |
| Open questions | The learning question to investigate in [Chapter 8](../diagnosis/diagnose-updates.md#starting-point) or the earlier design decision to revisit. |

The record should make clear **which parameters received which updates, what resources the run consumed, why this state was selected, and which issue warrants the next adjustment**.

[pytorch-optim]: https://docs.pytorch.org/docs/2.15/optim.html
[distributedsampler]: https://docs.pytorch.org/docs/stable/data.html#torch.utils.data.distributed.DistributedSampler
[pytorch-distributeddataparallel]: https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html
[pytorch-torch-amp]: https://docs.pytorch.org/docs/2.15/amp.html
[pytorch-amp]: https://docs.pytorch.org/docs/2.15/notes/amp_examples.html
[pytorch-autograd]: https://docs.pytorch.org/docs/2.15/notes/autograd.html
[pytorch-saving-and-loading-models]: https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html
