# Diagnose representations and joint learning

**Contents**

[5. Diagnose representations when parameters update but the capability remains missing](#5-diagnose-representations-when-parameters-update-but-the-capability-remains-missing) · [6. Diagnose why modules fail to learn together](#6-diagnose-why-modules-fail-to-learn-together) · [7. Distinguish training difficulty from an architectural limit](#7-distinguish-training-difficulty-from-an-architectural-limit)

## Starting point

Once supervision and updates are established, compare representations on inputs that require different outputs. Fit a readout on frozen features if it would distinguish missing features from an inadequate head. For a jointly trained branch, compare its supervision, gradients and useful contribution alone and in combination. A poor result after adding depth can reflect optimization or changed training conditions. Test those before asserting an expressive limit.

## 5. Diagnose representations when parameters update but the capability remains missing

Once gradient and update mechanics look sound, locate where the task's distinctions form and where they become inaccessible.

### 5.1 Follow the distinctions the task requires

| Observation | Question | Check | Where to make changes |
| --- | --- | --- | --- |
| Inputs requiring different answers get similar predictions. | Where does the distinction disappear? | Compare relevant pairs after encoding, after pooling, and at the head input. | Input processing, backbone transformation, or readout. |
| Local information seems present but the output ignores it. | Can the readout access it? | Compare features before and after the readout with an [independent readout test](#52-train-an-independent-readout-on-frozen-representations). | If pooling or selection hides the information, [revise the readout](../model-design/output-readout-and-head.md#5-choose-the-readout). |
| Changing the condition leaves predictions unchanged. | Where does the condition lose influence? | Observe condition encoding, fusion output, and prediction in sequence. | Fusion location, interaction, gate, or associated supervision. |
| Deeper features grow more alike while capability declines. | Which transformation makes the distinction harder to use? | Check the same capability on either side of suspect transformations. | Change the implicated computation. Let evidence determine whether to alter depth or width. |
| A second modality or new branch contributes little. | Is it redundant or unused? | Select cases requiring it and inspect representations, fusion, and learning signals. | Fusion or joint-training design. |
| Fixed features can support the task, but end-to-end training fails. | How quickly do the features change, and can upstream and downstream modules adapt together? | Train the head on fixed features, then gradually allow upstream updates. | Training order, group learning rates, or scope of sharing. |

Use input combinations permitted by the task. Arbitrary zeroing, permutation, or splicing can change the input's meaning and obscure interpretation.

### 5.2 Train an independent readout on frozen representations

At a boundary with representation $Z$, fix the computation producing $Z$ and train an independent readout on the task of interest. Such a test is called a *probe*. A linear classifier is one simple probe. [Alain and Bengio][r5]

1. **Choose a boundary.** Start at the head input or before and after a suspect pooling, projection, or fusion.
2. **Fix the feature computation.** Control runtime state as well as parameters.
3. **Match the readout to the question.** Use a linear readout to test linear accessibility. To test whether the original head is hard to train, start with a comparable head.
4. **Use held-out data.** Fitting training examples alone mainly establishes capacity to fit those examples.

| Result | Supported interpretation | Still open |
| --- | --- | --- |
| Simple readout succeeds. | The representation contains information accessible to that readout. | Whether the original model uses it. |
| An independent head of the original form succeeds, while end-to-end training fails. | Head training or joint changes upstream and downstream warrant investigation. | Whether there is just one cause. |
| A more complex readout succeeds. | Its computation can use information in the representation. | Whether the original simpler head can do so. |
| Linear readout fails. | This test did not achieve linear readout of the target. | Whether information is absent or another readout is necessary. |
| A high-capacity probe succeeds only on the training set. | These examples can be fitted. | Whether the encoder learned the required regularity. |

A probe can learn and memorize. Interpret its success in light of its capacity. Control tasks have been used to investigate this issue. [Hewitt and Liang][r6]

### 5.3 Distinguish collapse, useful invariance, and incidental statistics

Low feature variance, low effective rank, or very similar representations across examples can motivate investigation. Do they make inputs indistinguishable when the task needs different answers? Check that statistics cover different valid examples or positions, excluding padding and contents that should match. Check batch diversity, whether the similarity reflects a task-required invariance, whether an earlier input operation already removed the distinction, and whether the objective admits a degenerate solution.

For example, a constant representation can satisfy a requirement that two views of the same image agree. Inspect the objective and collapse-prevention mechanism. Widening alone cannot remove that solution. In supervised tasks, a few relevant directions may be enough. Link the observation to a missing capability before changing the representation. [VICReg][r7]

### 5.4 Distinguish access to information from actual use

A path to distant inputs, a condition, or another modality makes dependence possible. To explain a missing capability, check whether a gate suppresses the path, state updates retain the information, training examples require the path, an easier path explains most of the supervision, and the readout can reach the resulting features.

Attention maps, input gradients, and representation similarity help locate candidates. Return to two questions. When the relevant information changes, does behavior change as the task requires? How does training affect that response?

## 6. Diagnose why modules fail to learn together

Joint training includes tasks sharing a backbone, multimodal fusion, multiple branches, and joint adaptation of pretrained and new modules. First determine what supervision and update opportunities each part actually receives. Then ask whether the learning processes interfere through shared computation.

### 6.1 Check the objective the optimizer actually sees

A task's effective influence depends on its explicit loss weight, how frequently it appears, valid labels, positions or samples, sums and means in the reduction, the organization of gradient accumulation, and which parameters the loss updates.

For example, weighting a mean computed separately per task usually differs from averaging all valid labels together. Recover the agreed objective. Equal numerical losses, equal gradient norms, and equal branch usage need their own justification.

### 6.2 Start from the particular joint failure

| Observation | Possible explanations | Targeted check | Possible response |
| --- | --- | --- | --- |
| One task improves while another stalls. | Less supervision, low effective weight, unfavorable shared updates, or a harder task. | Check effective training opportunities, then gradients and changes on the same shared block. | Correct objective construction. Adjust sharing or training when supported. |
| Tasks learn separately but fail together. | Shared capacity, tradeoffs, update interference, or shared state. | Compare fixed shared features, separate learning, and joint learning. Locally separate suspect shared layers. | Change sharing boundaries, task branches, or joint training. |
| A new modality or branch stays weak. | Redundancy, unused fusion, or early dominance of another branch. | On cases that require it, inspect its representation, routing, gradients, and fusion. | Revise fusion, supervision, or branch adaptation order. |
| A new branch harms existing capabilities. | Initial contribution, scale, or normalization perturbs an old path. | Enable it gradually while preserving the old path. | Adjust gates, residual contribution, initialization, or local normalization. |
| Pretrained features lose their original usefulness early in joint training. | The head is unadapted, upstream updates are too fast, or objectives trade off. | Fit the head on a fixed encoder, then progressively enable upstream updates. | Adjust group learning rates, training order, or scope of unfreezing. |
| Tasks alternate and outputs depend on task order. | Running statistics or state affect other tasks. | Hold weights fixed and check state and module modes. | Change the state boundary or normalization. |
| An expert or conditional branch rarely trains. | Unreachable routing, permanently closed gate, capacity limit, or data distribution. | Measure arrival frequency and gradients and updates when activated. | Repair unintended routing and adjust coverage to the task. |

Multimodal studies have observed one modality dominating while another remains under-optimized. Diagnose that possibility against the capability the branch should provide in this task. [Peng et al.][r8]

Under particular transfer conditions, full fine-tuning can distort useful pretrained features and harm out-of-distribution (OOD) performance. Linear probing followed by full fine-tuning (LP-FT) mitigated this in the settings studied. Training order is therefore an intervention to consider under those conditions. [Kumar et al.][r9]

### 6.3 Interpret gradient conflict alongside the actual update

For $K$ tasks with losses $L_i$, weights $\lambda_i$, and shared parameters $\theta_s$, let

$$
L=\sum_{i=1}^{K}\lambda_iL_i.
$$

Task $i$ contributes the weighted gradient

$$
g_i=\nabla_{\theta_s}(\lambda_iL_i).
$$

Compare contributions at the same model state on the same shared parameters using consistent scaling. The cosine similarity between nonzero $g_i$ vectors is one common measure.

Does the actual shared update repeatedly impede a required capability? For a small change $\Delta\theta_s$, its local first-order contribution to task $i$'s loss is approximately

$$
\left.\Delta L_i\right|_{\text{shared parameters}}
\approx(\nabla_{\theta_s}L_i)^\top\Delta\theta_s.
$$

This omits concurrent changes to task-specific parameters, higher-order terms, and runtime-state changes. Adaptive moment estimation (Adam) also uses optimizer history to determine the actual update. Examine a suspect shared segment on a few relevant batches first. Consider a specialized method such as projecting conflicting gradients (PCGrad) when there is persistent evidence of interference and simpler adjustments to the objective or sharing prove insufficient. [Yu et al., *Gradient Surgery for Multi-Task Learning*][r10]

### 6.4 Interpret freezing, separate training, and ablation within their scope

To test whether training compensates for a change, start two runs from the same checkpoint and apply the change to one. Before the next update, measure both runs on the same evaluation inputs using the same loss or task metric. Measure both again after equal further training under otherwise matched conditions. An immediate drop followed by recovery toward the unchanged run supports compensation. A small gap at both times gives little evidence that performance needed to recover. The final gap alone cannot distinguish these explanations.

| Intervention | What it tests | Interpretation limit |
| --- | --- | --- |
| Fix the encoder and train the head. | Can the head use these features? | Success on fixed features need not carry over to end-to-end training. |
| Train tasks separately. | Is each learnable with its own resources? | Joint failure alone does not establish gradient conflict. |
| Pause one loss. | Does its supervision affect learning of the other objectives? | The overall objective and update contributions change too. |
| Remove a modality or branch. | Does the current prediction depend on the path? | Redundancy can hide a change. Modified inputs can shift the distribution. |
| Separate some shared layers. | Does existing sharing obstruct learning? | Parameter count, optimization, and inductive assumptions also change. |
| Alternate module updates. | Does one adapt more readily when the other stays fixed? | Count actual updates per group. |
| Add auxiliary supervision. | Does a more direct signal help an intermediate capability? | The objective changed. Success does not establish a unique cause of the original failure. |

Freezing weights alone may leave features variable. Batch normalization (BatchNorm) running statistics, stochastic layers, caches, and recurrent state can still affect them. Control these when a test needs fixed features. By default BatchNorm updates running statistics during training and uses them in evaluation. See [Chapter 6](../blocks/normalization.md#starting-point), Section 2.5.

## 7. Distinguish training difficulty from an architectural limit

Use this analysis after a change in interactions, connections, depth, width, block type, or sharing causes a learning failure. Can the new structure express the required mapping? Can the supervision and training procedure find suitable parameters? Is there enough data and budget for that to happen?

### 7.1 Check whether the new model can preserve an existing capability

When the old model already succeeds, try constructing parameters for the new structure that initially retain its function. Embed the old weights, give a new residual branch zero initial contribution, construct an identity transform where possible, or use a function-preserving widening transformation. Net2Net gives concrete examples. Constructing the old function demonstrates that the new architecture can at least express the behavior the old model exhibited. [Net2Net][r11]

Before the first update, run both models on the same inputs in evaluation mode and compare their outputs for each input within numerical tolerance. Resolve any unexpected difference before interpreting what training changes.

| Observation | Supported interpretation | Next step |
| --- | --- | --- |
| The first forward result already differs despite intended preservation. | The parameter mapping, interface, state, or new operation violates an assumption. | Locate the forward discrepancy first. |
| A few updates destroy the preserved capability. | Inspect updates and the contribution of the new computation. | Check parameter groups, branch contributions, normalization, and initialization. |
| Function-preserving initialization learns while random initialization fails. | Initialization or the training path is implicated. | Revise startup and training in [network blocks](../blocks/network-blocks.md#starting-point) and [training configuration](../training/training-configuration.md#starting-point). |
| The old function cannot be constructed, although the new module appears stronger. | The new model may exclude functions available to the old one. | Inspect removed paths, added constraints, and pooling. |
| The new model recovers old capabilities with suitable training settings. | The original failure depended on conditions that changed. | Determine whether the new mechanism acquires its intended capability. |

For example,

$$
h_{\text{new}}=h+\alpha F(h)
$$

preserves $h$ when $\alpha=0$ and the other computation is identical. Adding normalization after the sum or changing the tensor interface can invalidate function preservation for the complete model.

### 7.2 Revisit training conditions affected by the change

Architecture can change signal path length, relative contributions of branches, parameter scales, normalization behavior, adaptation speeds of new and existing modules, and the budget required for meaningful updates. Start a diagnostic comparison with the old hyperparameters if appropriate. Failure there alone cannot establish that the mechanism is ineffective. Locate the difference. Did the new computation never start, or did it perturb an old path once active? Did gradients weaken locally, or did new parameters update too slowly? Did the representation fail to form, or could the head not read it? Adjust the relevant settings in [network size](../backbone/network-size.md#starting-point), [network blocks](../blocks/network-blocks.md#starting-point), and [training configuration](../training/training-configuration.md#starting-point).

### 7.3 Identify evidence strong enough to establish an expressive limit

To establish a structural limit, show that every parameter choice treats cases alike when their targets differ, or that no choice of parameters can express the required relationship. The following examples allow a direct argument from the computation.

#### Example 1. The architecture removes order

Apply a shared map to two items, sum the results, and predict:

$$
z=\phi_\theta(x_1)+\phi_\theta(x_2),\qquad \hat y=h_\psi(z).
$$

Here $x_1,x_2$ are the inputs, $\phi_\theta$ the shared element encoder, $z$ the pooled representation, $h_\psi$ the prediction computation, and $\theta,\psi$ their parameters. Without position, identity, or another distinguishing path, swapping inputs leaves $z$ unchanged for every parameter setting. A task asking whether the first number exceeds the second requires different answers on $(1,0)$ and $(0,1)$. This structure necessarily predicts the same result. Shared element encoding and symmetric pooling together erase the order that the task needs.

Retain identity or order, or compute the required directional relationship before pooling. Return to [input organization](../model-design/input-organization.md#starting-point), [information and relationships](../model-design/information-and-relationships.md#starting-point), and [backbone selection](../backbone/backbone-selection.md#starting-point). An ordinary fully connected input with fixed coordinates may already encode identity without an extra position embedding.

#### Example 2. The path is additive and the target is multiplicative

Suppose the whole path is

$$
\hat y=ax+bc+d,
$$

where $x$ is the input, $c$ the condition, and $a,b,d$ trainable scalars. The target is

$$
y=cx.
$$

Take $x,c\in\{0,1\}$.

| $x$ | $c$ | Target $cx$ |
| --- | --- | --- |
| 0 | 0 | 0 |
| 1 | 0 | 0 |
| 0 | 1 | 0 |
| 1 | 1 | 1 |

The first three rows force $d=0$, $a=0$, and $b=0$, making the last row impossible. The path lacks the required interaction. A nonlinear joint map, multiplicative modulation, or suitable conditional branch can supply it. Return to the output head, backbone, or block where the computation belongs. The proof requires the entire relevant path to have this affine form. An upstream interaction between $x$ and $c$ changes the argument.

### 7.4 Match the strength of the conclusion to the evidence

| Evidence | Defensible conclusion |
| --- | --- |
| Fixed processing or symmetry necessarily removes a required distinction. | A specific information or expressive limit is established. |
| An explicit graph break, incorrect parameter group, or ineffective update was identified. | This implementation defect obstructs the corresponding learning path. |
| A mechanism-specific change restores the capability. | Evidence supports this mechanism as a cause under the conditions examined. |
| An independent readout succeeds and the original model fails. | The representation is usable. Locate the failure in the original readout or joint training. |
| Widening helps without more direct mechanism evidence. | Widening this location helped. Capacity and optimization effects remain unresolved. |
| Several configurations fail. | They did not learn under the attempted conditions. The cause remains open. |

For further diagnosis, ask a question that distinguishes explanations, such as whether both heads can learn at once from fixed shared features.

[r5]: https://arxiv.org/abs/1610.01644
[r6]: https://aclanthology.org/D19-1275/
[r7]: https://arxiv.org/abs/2105.04906
[r8]: https://arxiv.org/abs/2203.15332
[r9]: https://arxiv.org/abs/2202.10054
[r10]: https://arxiv.org/abs/2001.06782
[r11]: https://arxiv.org/abs/1511.05641
