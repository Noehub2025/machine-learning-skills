# Check whether training works

## Starting point

If training fails at startup, inspect one real batch from inputs through targets, valid loss terms, backward pass and parameter update. Compare training and evaluation modes. Locate the first discrepancy before changing an optimizer setting. A finite loss alone cannot show that the intended branch receives an update.

## Scope and notation

This chapter turns the agreed model, training objective, and engineering limits into a training procedure that the team can run, adjust, and resume.

Choose the following settings together.

- Which parameters to train and which to freeze.
- The optimizer and learning rate for each parameter group.
- How much data to use in one forward pass and in one parameter update.
- How the learning rate changes as training progresses.
- Weight decay and any gradient clipping.
- The maximum training budget, the early stopping rule, and the checkpoint to use afterward.
- How to implement, check, and run this configuration.

Use the model interfaces and architecture designed in [output specification](../model-design/output-specification.md#starting-point)–[network blocks](../blocks/network-blocks.md#starting-point).

The numerical settings below are conditional starting points. If an established recipe fits the task, start with the combination that was tested and adjust the settings affected by differences in the project.

## 1. Choose where to start

| Current situation | Start in | Required result |
|---|---|---|
| Training loss is flat from the outset, becomes nonfinite, or jumps unexpectedly. | [Section 2](#2-check-whether-training-is-working), Diagnose training | Locate the issue in the data, objective, parameter updates, numerical stability, optimization, or model constraints. |
| The model and objective are defined and need a first training run. | [Section 3](training-configuration.md#3-establish-an-initial-training-configuration), Establish an initial configuration | A compatible optimizer, parameter groups, batch size, learning-rate schedule, and stopping rule. |
| An existing configuration trains successfully, but quality, speed, or cost needs improvement. | [Section 4](training-configuration.md#4-adjust-an-existing-training-configuration), Adjust an existing configuration | A change tied to the observed limitation and an appropriate training budget. |
| The design and training settings are agreed and need implementation. | [Section 5](training-loop.md#5-implement-and-start-training), Implement and start training | A complete training path, results on real data, a resumable state, and a run record. |

Use the following information from the existing design.

| Existing decision | Use in training |
|---|---|
| Meanings and shapes of inputs, targets, masks, and outputs | Compute the objective correctly and identify the units that provide valid supervision. |
| Training objective and the weight of each term | Specify the quantity the optimizer minimizes. |
| Training from scratch, loading pretrained parameters, or updating selected modules | Define trainable parameters and their groups. |
| Validation data, primary metric, and model selection criterion | Drive scheduling, early stopping, and checkpoint selection. |
| Hardware, precision, memory, and time limits | Choose feasible batches, a training budget, and an implementation. |

Resolve missing information that changes training behavior first. Averaging a loss per sample or per valid token changes how gradient accumulation must work. Configuring the optimizer does not require revisiting an agreed network width.

## 2. Check whether training is working

When the training loss fails to fall, first verify the data, objective, and parameter updates. A learning-rate comparison is informative once these paths work.

### 2.1 Order the checks by what each can rule out

| Order | Question | Check | How to use the result |
|---|---|---|---|
| 1 | Does the curve measure the same objective throughout? | Inspect raw and component losses, counts of valid supervision, and aggregation denominators. Check for a second division by batch size or accumulation steps during logging. | Correct changes in measurement and aggregation errors first. |
| 2 | Do inputs, targets, and losses correspond? | Inspect a few real examples with their predictions. Check target alignment, class axis, masks, missing labels, and value ranges. | Repair data or objective errors before tuning. |
| 3 | Do the expected parameters change? | Compare representative parameters before and after several updates. Inspect freezing, optimizer groups, gradient paths, and optimizer calls. | Confirm that computing a loss actually leads to an update. |
| 4 | Where do nonfinite values first appear? | Trace inputs, intermediate values, loss, and gradients. If necessary, reproduce the affected operation in 32-bit floating point (FP32). | Resolve numerical failure before assessing convergence. |
| 5 | Can the model learn a controlled small problem? | Fix a small training subset, reduce stochastic augmentation and strong regularization as appropriate, and observe the task loss. | If it falls, investigate the full training conditions. Otherwise, check the updates, target, and model constraints. |
| 6 | Are the updates large enough and stable? | Once updates are confirmed, compare a few learning rates. Check for excessive clipping, very low group rates, or premature decay. | Adjust the settings responsible for unusually large or small updates. |
| 7 | Does the design limit the fit? | Examine frozen modules, available inputs, bottlenecks, and evidence about capacity. | Revisit the design decision implicated by the evidence. |

For the third check, trace the paths that should receive supervision on this computation.

- An unintended `detach()` or `no_grad()` can break the gradient path.
- Converting predictions to discrete decisions before evaluating a nondifferentiable objective can block the required gradient.
- A parameter can support differentiation and still be absent from the optimizer.
- Clearing gradients after each microbatch defeats the intended accumulation.
- With 16-bit floating point (FP16) gradient scaling, repeated skipped updates can leave the reported iteration count far ahead of the actual update count.

Check the parameters expected to learn **on this batch**. Conditional routing, frozen modules, and some gate initializations can legitimately leave particular parameters without a gradient.

### 2.2 Test whether the model can fit a small subset

Fix one or a few batches with valid supervision and train repeatedly on them. Look for a clear drop in task loss. On an ordinary supervised problem, tens to hundreds of updates often expose a broken training path. The number required depends on the model and task.

To make the result interpretable, temporarily:

- Fix the examples and their order.
- Reduce stochastic augmentation.
- Weaken strong regularization.
- Preserve the batch structure the objective requires.
- Monitor loss components whose changes can be interpreted.

This test establishes whether the model can learn the controlled problem. If it succeeds but full training fails, inspect sampling, objective scale, augmentation, regularization, and the update budget before attributing the problem to the architecture.

### 2.3 Distinguish training failure from poor generalization

| Observation | First investigation |
|---|---|
| Training loss is nearly constant from the beginning. | Data, target, computation graph, and actual updates. |
| Training loss oscillates sharply or becomes nonfinite. | Numerical stability and update size. |
| Training loss falls and validation performance improves. | Whether the training budget is sufficient. |
| Training loss falls and validation performance deteriorates. | Regularization, extent of adaptation, stopping, and model selection. |
| Training and validation performance plateau early. | Learning-rate schedule, budget, frozen parameters, or representation capacity. |

Interpret the trend over a stretch of training alongside the learning rates and data conditions during that stretch.
