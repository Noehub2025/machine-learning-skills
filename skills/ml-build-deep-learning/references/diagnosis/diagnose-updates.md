# Trace supervision and parameter updates

**Contents**

[1. Start from a specific capability gap](#1-start-from-a-specific-capability-gap) · [2. Confirm that supervision requires the capability](#2-confirm-that-supervision-requires-the-capability) · [3. Trace where gradients change or stop](#3-trace-where-gradients-change-or-stop) · [4. Trace actual parameter updates](#4-trace-actual-parameter-updates) · [8. Return a diagnosis someone can act on](#8-return-a-diagnosis-someone-can-act-on)

## Starting point

Start with the specific capability that fails. Trace a valid target to its loss contribution and then to the responsible parameter group. Several failing branches can share the same bad denominator or frozen path. Distinguish a disconnected gradient, a zero derivative and a gradient that produces negligible movement. If valid labels vary by branch or microbatch, [check their weight in the complete update](../training/training-loop.md#weight-the-loss-over-one-update). If supervision and updates are adequate, [test the readout](diagnose-learned-features.md#52-train-an-independent-readout-on-frozen-representations).

## Scope and notation

Start with a specific capability the model lacks. Trace how supervision produces gradients through the network, how those gradients become parameter updates, and whether the updates produce the representations and cooperation between modules that the task needs. Answer four questions.

1. Does the required capability receive an effective learning signal?
2. Does that signal reach the parameters that should learn, and do they actually update?
3. If parameters update, why are the required representation, readout, or joint behavior still missing?
4. After a structural change, is the model difficult to train, or is the computation unable to express the required behavior?

Identify the specific computation involved, the cause the evidence supports or the explanations still open, and a structural or training change that can be carried out.

## 1. Start from a specific capability gap

### 1.1 Describe the problem precisely enough to locate it

Under which input conditions should which output use what information, and what behavior does the model fail to show? For example:

- Classification loss keeps falling, but the model cannot distinguish classes that differ in a local detail.
- Changing an input condition barely changes the result.
- Each task learns on its own, but one stalls throughout joint training.
- A new branch updates without improving the capability it was meant to supply.
- A deeper model struggles even on training examples the old model could fit.

Give the basis for the expectation. A task requirement, a successful model, a simple solution that can be constructed, or diagnostic examples with a known relationship can establish it.

### 1.2 Choose an entry point from the symptom

| Observation | First question | Entry point |
| --- | --- | --- |
| The relevant loss barely falls from the start. | Is supervision correct? Do gradients and updates occur? | Sections [2](diagnose-updates.md#2-confirm-that-supervision-requires-the-capability), [3](diagnose-updates.md#3-trace-where-gradients-change-or-stop), and [4](diagnose-updates.md#4-trace-actual-parameter-updates). |
| Total loss falls while one capability never appears. | Does the objective require it, and does its representation form? | Sections [2](diagnose-updates.md#2-confirm-that-supervision-requires-the-capability) and [5](diagnose-learned-features.md#5-diagnose-representations-when-parameters-update-but-the-capability-remains-missing). |
| Some parameters have no gradients, or a new module appears inactive. | Where does the signal stop? Is freezing or delayed startup intentional? | [Section 3](#3-trace-where-gradients-change-or-stop). |
| Gradients exist, but changes are tiny, training oscillates, or values become nonfinite. | Examine actual updates, numerical computation, and signals within the block. | [Section 4](#4-trace-actual-parameter-updates). |
| A representation or branch changes while the output ignores it. | Can its information be read? Does fusion, pooling, or another path obscure it? | [Section 5](diagnose-learned-features.md#5-diagnose-representations-when-parameters-update-but-the-capability-remains-missing). |
| Training works separately but fails jointly. | How do training opportunities, shared computation, and differences in learning speed interact? | [Section 6](diagnose-learned-features.md#6-diagnose-why-modules-fail-to-learn-together). |
| A structural modification makes training harder. | Can it preserve existing behavior? What does the new computation change along the learning paths? | [Section 7](diagnose-learned-features.md#7-distinguish-training-difficulty-from-an-architectural-limit). |
| A capability appears during training and disappears in prediction. | Do the inputs, runtime state, and execution match? | Sections [2](diagnose-updates.md#2-confirm-that-supervision-requires-the-capability) and [5](diagnose-learned-features.md#5-diagnose-representations-when-parameters-update-but-the-capability-remains-missing). |

Enter where the evidence points. For a known parameter-group problem, start with actual updates. If the input encoding demonstrably erases a required distinction, return directly to input design.

## 2. Confirm that supervision requires the capability

Before interpreting gradient magnitudes, ask whether the model must acquire the capability to reduce its current objective.

### 2.1 Follow the supervision path for this capability

| Question | Why it matters | Check and response |
| --- | --- | --- |
| Does the model receive the necessary information, and does encoding retain it? | Later training cannot recover a distinction absent from the input. | Check whether failing cases remain distinguishable after encoding. Return to [input organization](../model-design/input-organization.md#starting-point) and [information and relationships](../model-design/information-and-relationships.md#starting-point) for information lost by fixed processing. |
| Do targets correspond to the correct outputs? | Offset labels, unintended broadcasting, or mixed-up axes train a different prediction. | Inspect output positions, targets, validity masks, and individual loss terms on a few examples. |
| Do relevant examples or positions enter the loss? | Masked or rare cases receive fewer learning opportunities. | Count effective supervision and its frequency. Correct the mask or align sampling with the task. |
| Does the loss interpret the head output correctly? | Confusing logits, probabilities, normalized values, or distribution parameters changes the optimization problem. | Match output parameterization to the loss interface. Check repeated conversions, scales, and constraints. |
| Does the relevant loss influence the total objective? | Averaging, task weights, or unequal valid-unit counts can make a capability almost irrelevant. | Examine its loss and gradient contributions separately. Check the implemented objective against the agreed priorities. |
| Can other cues lower the loss? | Training may reward solutions that bypass the intended relationship. | Check cases that genuinely require it. Revisit training-example construction or supervision where necessary. |
| Does training cover the execution required at prediction? | A mapping learned under one execution procedure may fail under another. | Compare condition inputs, state propagation, and module modes. |

For example, supplying correct intermediate conditions on every training step demands a different capability from using the model's own intermediate predictions. Locate the difference, then return to its learning or computation design. A falling total loss establishes improvement in the combined objective. Easy examples, another task, or a simpler path may account for most of the gain. Track the supervision for the failing capability separately.

### 2.2 Use a small fit test to answer a specific question

If the basic learning path is in doubt, repeatedly train on a small fixed collection with valid inputs, clear labels, and the relevant distinctions. A few dozen examples or a few batches can be a starting point. Include enough examples to express the relationship under investigation.

| Test | Question | Interpretation |
| --- | --- | --- |
| Repeatedly train on a small set of real examples. | Can this computation and update procedure fit these targets? | Success shows the path can work under these conditions. Failure calls for checking supervision, gradients, and updates. |
| Construct simple examples that require a particular relationship. | Can the model learn the interaction, order, or conditional dependence? | Success supports learnability in this setting. Failure leaves optimization and structural explanations open. |
| Temporarily weaken strong augmentation or random regularization. | Is noise obscuring a basic fitting problem? | Improvement implicates the training conditions. It does not establish that these mechanisms should be removed from full training. |
| Freeze upstream features and train only the output module. | Can downstream computation use the features? | Success narrows attention to the original readout or joint training. See [Section 5.2](diagnose-learned-features.md#52-train-an-independent-readout-on-frozen-representations). |

Choose a reasonable fit for the test conditions. Noisy targets, contradictory labels, penalty terms, and some probabilistic objectives make near-zero total loss inappropriate. Use the test to narrow the causes.

## 3. Trace where gradients change or stop

### 3.1 Follow the computation that serves the failing capability

Write the module under inspection as

$$
h_k=f_k(h_{k-1};\,\theta_k),
$$

where $h_{k-1}$ is its input representation, $h_k$ its output, $f_k$ its computation, $\theta_k$ the parameters that should learn, and $L$ the loss relevant to the failure. Separate three questions.

1. Does the output receive a meaningful signal $\partial L/\partial h_k$?
2. What happens to the signal at the input and parameters, $\partial L/\partial h_{k-1}$ and $\partial L/\partial\theta_k$?
3. Does the parameter gradient subsequently produce a real update?

Start at a few boundaries, such as the head input, a suspect fusion, or the boundaries of a new branch. Inspect internal operations once the affected segment is narrower.

| Observation | Where to look | Response |
| --- | --- | --- |
| No gradient from the relevant loss reaches a module output. | Loss connections, branch selection, readout location, or an operation stopping gradients. | Repair the supervision path, or confirm that the branch should be inactive on these cases. |
| Output receives a gradient but the input or parameters consistently receive no signal. | Gates, discrete choices, saturation, freezing, or graph breaks. | Locate the operation and compare its behavior with the intended learning rule. |
| Gradients attenuate or grow sharply across one segment. | Initialization, normalization, residual paths, and activations. | Revise the affected [block and its initialization](../blocks/network-blocks.md#starting-point) and check the effect on actual updates. |
| Parameter gradients look normal but parameters stay fixed. | Optimizer parameter membership, effective learning rate, and execution of updates. | Go to [Section 4](#4-trace-actual-parameter-updates). |
| Parameters and intermediate outputs change without the capability appearing. | Representations, readout, supervision strength, or joint training. | Go to Sections [5](diagnose-learned-features.md#5-diagnose-representations-when-parameters-update-but-the-capability-remains-missing) and [6](diagnose-learned-features.md#6-diagnose-why-modules-fail-to-learn-together). |

Interpret “meaningful” against the task. A solved example can give a tiny gradient. An unselected conditional branch may legitimately receive none.

### 3.2 Distinguish an unrecorded gradient, a zero gradient, and a disconnected path

PyTorch generally does not store non-leaf intermediate gradients in `.grad` automatically. Query them with `torch.autograd.grad`, `retain_grad()`, or a hook before interpreting their absence. [PyTorch autograd mechanics][r1]

| Parameter observation | Interpretation |
| --- | --- |
| The parameter was deliberately frozen. | Absence of a gradient may be intended. |
| The conditional branch was inactive on this call. | Check whether it receives the intended training opportunities. |
| A parameter expected to learn has no gradient at the appropriate observation point. | Check graph breaks, supervision connections, and actual participation in the computation. |
| A gradient tensor exists and is zero. | Inspect local derivatives, gates, inputs, cancellation across examples, and initialization. |
| `None` or zero is observed after clearing gradients. | This observation cannot establish what the previous backward pass produced. |

PyTorch optimizers distinguish a zero gradient from no gradient. A zero gradient enters the update procedure. A missing gradient normally skips the parameter. Momentum or weight decay can still change a parameter when its gradient is zero, so parameter movement alone does not establish effective task supervision ([Section 4.2](#42-select-the-next-check-from-the-observed-update)). [PyTorch Optimizer.zero_grad][r2]

### 3.3 Preserve gradients that must pass through a frozen module

Consider a trainable input adapter, a frozen pretrained backbone, and a trainable head, in that order. The adapter needs the derivative of the backbone output with respect to its input even though the backbone weights are fixed. Wrapping the backbone forward pass in `no_grad()` can cut this path. The head can learn and the total loss can fall while the adapter never receives a task gradient.

Freeze the intended parameters and keep the backward path needed by the adapter. Treat `eval()` and disabling gradient computation separately. If all trainable modules follow the frozen backbone, omitting its backward graph can be appropriate. Ask which trainable computation needs supervision through the module. [PyTorch autograd mechanics][r1]

Similarly, detaching recurrent state with `detach` or truncating backpropagation limits learning signals across the boundary. Forward computation can still use earlier information. Check whether truncation prevents the relevant state from forming.

### 3.4 Zero initialization can give parameters different starting times

For the residual branch

$$
y=x+\alpha F_\theta(x),
$$

$x$ is the existing representation, $F_\theta$ the new branch with parameters $\theta$, $\alpha$ its trainable coefficient, and $y$ the sum. At $\alpha=0$, the branch parameters receive zero gradient through this path, but $\alpha$ can receive one. Training may move the coefficient first and bring the branch parameters into use later. Check whether that sequence actually occurs. If both branch output and coefficient are zero and no other learning path exists, both startup signals may disappear. Revise the gate or initialization. See [Chapter 6](../blocks/network-blocks.md#starting-point), Section 9.4 for the local derivatives.

Original low-rank adaptation (LoRA) uses the increment $BA$, with random $A$ and zero $B$. The initial increment is zero. Initially $B$ can receive a gradient while $A$ has zero gradient through the increment until $B$ leaves zero. A nonzero first-step gradient for every parameter is therefore an inappropriate general requirement. [LoRA][r3]

## 4. Trace actual parameter updates

### 4.1 Measure parameter movement when an update seems too small or too large

Take copies of a suspect parameter block before and after a real update and compute

$$
\Delta\theta_t=\theta_{t+1}-\theta_t.
$$

If helpful, measure the relative change

$$
r_t=\frac{\lVert\Delta\theta_t\rVert_2}{\lVert\theta_t\rVert_2+\varepsilon},
$$

where $\varepsilon$ is a small positive number to avoid division by zero. Compare the *same* block across training phases or configurations. Zero initialization, parameterization, and scale preclude a universal healthy range. Relate movement to function. On the same inputs with controlled runtime state, does the update change the relevant branch, readout, or prediction?

### 4.2 Select the next check from the observed update

| Observation | Leading explanation to check | Response |
| --- | --- | --- |
| A new module has gradients yet never updates. | The optimizer lacks its parameters or still holds objects from a replaced module. | Check actual parameter identities and fix parameter groups. |
| Unfreezing leaves parameters unchanged. | Trainability changed without adding the parameters to the update procedure. | Match unfreezing to optimizer group membership. |
| A new module shows only tiny changes for a long period. | It inherited the pretrained module's low learning rate or gets too few updates. | Assign a suitable group and training phase. |
| Parameters update initially and almost stop soon afterwards. | Wrong scheduler units, early decay, or too short a budget for effective learning. | Compare the schedule with actual optimizer updates. |
| Gradients exist but many iterations skip updates. | Half-precision (FP16) loss scaling detects nonfinite gradients, or an update condition is wrong. | Count successful updates and locate the numerical or execution problem. |
| Parameters revert after an update. | State restoration, copying, or other logic overwrites them. | Follow a full iteration to locate the overwrite. |
| Parameters change substantially while relevant outputs barely move. | Gates, saturation, pooling, or compensation among parameters hides the change. | Inspect actual functional response along the path. |
| Failure occurs only after splitting an update across microbatches or devices. | Examples can see different peers or statistics. Loss weights, synchronization or update counts can also change. | [Compare the forward computation and the reduction](../training/training-loop.md#check-what-splitting-the-batch-changes). Check when gradients synchronize and how many optimizer steps succeed. |
| Failure starts after a restart. | The restored model, optimizer or data sequence can differ. | [Verify continuation](../operations/resume-training.md#310-verify-continuation-and-rehearse-recovery-before-a-long-run). |

Optimizer history and weight decay can move parameters. Inspect the relevant loss gradient and functional response alongside the movement.

### 4.3 Interpret gradients, numerics, and update sizes together

| Observation | Distinguish | Check | Response |
| --- | --- | --- | --- |
| Gradients stay weak upstream of one segment. | Weak supervision versus attenuation inside the segment. | Compare gradients across it, gates, activation ranges, and relevant examples. | Change the specific block, initialization, or supervision point. |
| Activations remain saturated or inactive. | Do local derivatives prevent parameters from changing behavior? | Check relevant inputs and post-initialization activations. | Revisit activation, bias, scale, or normalization in [Chapter 6](../blocks/normalization.md#starting-point). |
| Gradients suddenly grow and loss worsens after the update. | A local numerical defect versus an excessive step. | Locate the first abnormal operation and corresponding parameter change. | Repair the computation or adjust the group's update scale. |
| Most updates undergo strong clipping. | Does clipping constrain learning of critical parameters? | Compare pre-clipping norms and actual resulting updates. | Locate the gradient source before changing the threshold or block. |
| Loss or gradients become NaN (not a number) or infinite. | Which operation first produces a nonfinite value? | Work inward from the earliest abnormal forward or backward boundary. | Repair domain errors, division by zero, overflow, or unstable expressions. |
| Failure occurs only at low precision. | Is numerical range or precision limiting? | Increase precision locally in a short reproduction. | Keep selected operations at higher precision or use a stable form. |
| Individual loss terms have gradients but their sum gives a weak signal. | Cancellation across examples or objectives. | Separate their contributions on the same parameter block. | Inspect objective construction or proceed to joint-training diagnosis. |

Frequent clipping can be intentional. A small gradient norm alone does not call for a larger learning rate. Check the effect on the required update. With gradient scaling, unscale before comparing or clipping. Use a consistent scale throughout a gradient accumulation window, handle the update after the full window, and check for steps skipped because of nonfinite gradients.

### 4.4 Verify local derivatives for a suspect custom computation

A custom operator, handwritten backward pass, or loss using input derivatives can run backward while returning incorrect derivatives.

- Isolate the computation on controlled inputs.
- Control randomness, choose suitable precision, and compare automatic differentiation with finite differences.
- Avoid nondifferentiable points when checking smooth derivatives. Distinguish a definition issue from an implementation error.
- If the loss depends on an input derivative, keep the graph needed to differentiate that derivative with respect to the parameters.

PyTorch's `gradcheck` and `gradgradcheck` check first- and second-order derivative consistency, respectively. Apply them to suspect local computations. [PyTorch gradcheck mechanics][r4]

## 8. Return a diagnosis someone can act on

### 8.1 Specify the result

| Item | What to report | Purpose |
| --- | --- | --- |
| Capability gap | Input condition, output, and missing behavior. | Defines what needs repair. |
| Computation involved | Specific encoding, pooling, fusion, state, branch, parameter group, or supervision path. | Locates the change. |
| Key evidence | Observations from gradients, updates, representations, or local interventions. | Supports the interpretation. |
| Strength of conclusion | Confirmed cause, supported explanation, or unresolved possibilities. | Distinguishes leads from established causes. |
| Concrete response | What to change and which learning mechanism it should restore. | Gives an implementable action. |
| Remaining question | Which two explanations the next targeted check will distinguish. | Gives further investigation a purpose. |

### 8.2 Return the change to the chapter responsible for it

| Supported finding | Where to make the change |
| --- | --- |
| The features contain the required distinction, but pooling or selection hides it from the head. | [Change what the readout selects or combines](../model-design/output-readout-and-head.md#5-choose-the-readout). |
| The raw outputs or their transformation cannot express the required prediction. | [Revise the output fields or their constraints](../model-design/output-specification.md#2-derive-the-required-values-and-their-constraints). |
| The readout supplies the required features and the output fields are suitable, but the head's mapping cannot express the required relationship. | [Revise the head mapping](../model-design/output-readout-and-head.md#6-choose-the-head-mapping-hidden-width-and-parameter-sharing). |
| Inputs that must remain distinct become indistinguishable. | If sampling or grouping removed detail, [revise the units or resolution](../model-design/input-organization.md#35-choose-an-adjustment-that-addresses-the-requirement). If the observations remain but their values, identities or positions are encoded alike, [revise the encoding](../model-design/input-encoding.md#starting-point). |
| Required information cannot reach the output, or forbidden information reaches it. | [Trace the missing connection](../model-design/information-and-relationships.md#41-trace-backward-from-the-readout) or [locate where the information boundary is crossed](../model-design/information-and-relationships.md#61-state-what-the-output-is-allowed-to-use). |
| Fusion, interaction, sharing or a state update prevents the required computation. | [Revise the affected computation](../backbone/backbone-connections.md#73-choose-which-computational-rule-to-change). |
| Evidence implicates a stage's size. | [Adjust that stage's depth, width or dedicated capacity](../backbone/network-size.md#starting-point). |
| A block operation obstructs learning. | If the statistics are at fault, [revise the normalization](../blocks/normalization.md#2-normalization). For a gate, residual path, activation or initialization, use the corresponding section of [block design](../blocks/network-blocks.md). |
| The training signal or update is at fault. | If the objective gives the wrong examples or branches weight, [correct the unit and weight of supervision](../learning/training-objectives-and-stages.md#53-aggregate-losses-according-to-the-unit-of-supervision). If group settings or training order are at fault, [adjust the training configuration](../training/training-configuration.md#3-establish-an-initial-training-configuration). If the intended update is clear but the code computes a different one, [repair the training loop](../training/training-loop.md#5-implement-and-start-training). |

When the cause is still open, give the check that would distinguish the remaining explanations. For example, if the output is valid but the readout's access to a feature is uncertain, [test an independent readout on frozen features](diagnose-learned-features.md#52-train-an-independent-readout-on-frozen-representations) before choosing a repair.

[r1]: https://docs.pytorch.org/docs/2.15/notes/autograd.html
[r2]: https://docs.pytorch.org/docs/2.15/generated/torch.optim.Optimizer.zero_grad.html
[r3]: https://arxiv.org/abs/2106.09685
[r4]: https://docs.pytorch.org/docs/2.15/notes/gradcheck.html
