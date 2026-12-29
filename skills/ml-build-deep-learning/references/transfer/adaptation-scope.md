# Choose what to fine-tune

**Contents**

[5. Freeze parameters, update selected parts, or fine-tune the whole model](#5-freeze-parameters-update-selected-parts-or-fine-tune-the-whole-model) · [9. Fit training stages and resources to the adaptation plan](#9-fit-training-stages-and-resources-to-the-adaptation-plan) · [10. Deliver and run the final predictor](#10-deliver-and-run-the-final-predictor) · [11. Use the evidence to revise the design](#11-use-the-evidence-to-revise-the-design)

## Starting point

Start from evidence about domain match, label coverage and resources. A frozen representation with a trained readout tests whether the needed feature is accessible. If the representation needs to change, consider selected layers, a small trainable addition or full fine-tuning. When old requests must receive their original outputs, [preserve the predictor that serves them](#101-distinguish-fixed-models-version-switching-and-model-combinations). When the requirement allows some loss of performance on the old task, measure that loss alongside the gain on the new task.

## 5. Freeze parameters, update selected parts, or fine-tune the whole model

### 5.1 Fix backbone behavior when only the head is trained

In PyTorch, when only a new head after the backbone needs training and no trainable module precedes the backbone, one arrangement is:

```python
backbone.requires_grad_(False)
backbone.eval()
head.train()

with torch.no_grad():
    features = backbone(inputs)

predictions = head(features)
```

This fixes the backbone parameters, selects inference behavior (dropout is off and batch normalization uses its stored running statistics when tracked), and avoids recording its backward computation. If a trainable input projection precedes the backbone or adapters sit inside it, do not put the whole backbone under `no_grad`. Freezing weights can preserve derivatives with respect to their inputs. Disabling gradient recording removes that backward path.

### 5.2 Decide module state separately from parameter updates

When target batches are small or unrepresentative of deployment, consider keeping the source batch normalization (BN) statistics. Train the selected parameters by gradient descent, use the existing running statistics, and decide separately whether to train BN scale and bias.

If the target distribution differs consistently and representative data are available, consider updating or re-estimating the statistics. In BN modules with running statistics enabled, training or evaluation mode determines whether the statistics update. The affine parameters' `requires_grad` setting controls whether they receive gradients. [PyTorch BatchNorm2d][pytorch-batchnorm2d]

Calling `model.train()` recursively changes submodule modes. Reapply any chosen fixed backbone or BN behavior after that call. For example:

```python
model.train()
for m in model.modules():
    if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
        # Use the stored statistics. requires_grad controls the affine parameters.
        m.eval()
```

Layer normalization (LayerNorm) has no equivalent running means and variances, so it needs different treatment.

### 5.3 Select parameter types or individual embedding rows

| Requirement | Starting point |
| --- | --- |
| Small changes to feature scale or offset may suffice. | Update selected normalization scale and bias parameters, or biases alone. |
| Only a few tokens are new. | Train the specified embedding rows. |
| A new head or connector starts from random initialization. | Train these entire new modules. |
| Inputs and outputs share parameters. | Determine the update scope at the shared parameter. |
| Changes to the original matrix must be tightly limited. | Use an explicit adaptation module or selective parameter updates. |

Low-cost candidates include BitFit for bias-only tuning, attention LayerNorm tuning for selected LayerNorm parameters, and parameter-efficient fine-tuning (PEFT)'s Trainable Tokens for embedding rows. [Ben Zaken et al., 2022][ben-zaken-et-al-2022] · [Zhao et al., 2024][zhao-et-al-2024] · [PEFT Trainable Tokens][peft-trainable-tokens]

### 5.4 Set relative update strengths for inherited and new parameters

With a reliable backbone and a randomly initialized head, train the head first or let the head adapt faster during joint training. Decide which inherited features need protection. Consider input adapters, new tokens and connectors separately. They can need substantial changes even when most inherited weights should change little.

| Observation | Adjustment |
| --- | --- |
| The head is learning, but rapid backbone changes harm the task or an ability to preserve. | Reduce the backbone update strength or freeze it initially. |
| A new front end barely changes despite a working gradient path. | Check initialization and input scale, then consider increasing its relative update strength. |
| Different stages need different amounts of adaptation. | Introduce layer- or module-specific groups. |
| Input differences require substantial changes to early computation. | Weaken excessively conservative learning rate decay for early layers. |

Once the groups are known, [set their relative rates](../training/training-configuration.md#describe-each-groups-rate-as-a-multiple-of-a-base-rate). If earlier layers need more protection than later ones, [calculate the rate at each depth](../training/training-configuration.md#apply-layer-wise-learning-rate-decay).

## 9. Fit training stages and resources to the adaptation plan

### 9.1 Give each stage a defined learning purpose

| Stage arrangement | When it fits | What passes on |
| --- | --- | --- |
| Train only the new head. | A task mapping must be established first, or fixed features already suffice. | A head with a usable task mapping. |
| Gradually unfreeze the backbone. | More adaptation is needed and the change between stages should be controlled. | The new trainable set and a plan for optimizer state. |
| Adapt jointly from the start. | Several components need to change together. | The complete task model. |
| Continue pretraining, then adapt to the task. | Relevant additional data are available and their expected benefit can be explained. | Weights with the additional ability. |
| Train with targets from a teacher or with labels from the old task. | An existing ability should transfer to the adapted model, or old-task performance must stay within an agreed tolerance. | An adapted model evaluated on the ability it must retain. |

Explain what each stage accomplishes and why the next one needs a different update scope. A fixed number of epochs alone supplies no such rationale. [Chapter 7](../training/training-configuration.md#starting-point) sets step counts, early stopping, and checkpoint policy.

### 9.2 Address the resource that actually limits execution

| Main limit | Options to consider |
| --- | --- |
| Base weights | Quantization, sharding, or a smaller source model. |
| Gradients and optimizer states | Fewer trainable parameters, sharding, or offloading. |
| Stored activations | Recomputation, smaller microbatches, or a suitable bypass. |
| Repeated computation of fixed features | Caching. |
| Final execution cost | Merge weights, shorten prompts, use smaller branches, or change the deployment model. |

Activation recomputation trades compute for memory. Sharding primarily distributes parameters and associated state. Gradient accumulation must preserve the learning objective's aggregation rule. [PyTorch activation checkpointing][pytorch-activation-checkpointing]

Reusing a single cached feature per input across epochs assumes fixed backbone parameters, inference behavior, and unchanged processing before the backbone. With fresh random augmentation each epoch, a one-time feature cache would remove its effect.

## 10. Deliver and run the final predictor

### 10.1 Distinguish fixed models, version switching, and model combinations

| Final requirement | What to deliver |
| --- | --- |
| One fixed task | The complete model or compatible merged weights. |
| Several tasks share a base model | Base weights plus the task-specific components for each task. |
| Each request selects a task version | Explicit selection rules and adapter compatibility requirements. |
| Combine independently adapted models | Treat the combined model as a new candidate. |
| Adapt during prediction | The complete update procedure and state-handling rules. |

If the old interface must reproduce its original outputs, keep those requests on the original prediction path, including input processing, weights, inference settings, stored statistics, head and decoding. New and old predictors can share components that stay fixed for both. If the same input needs different answers under the two versions, use a separate endpoint or a version selector to tell the requests apart.

Libraries support switching adapters and merging models. Switching selects a version. Folding one adapter into its base can change the execution form of one predictor. Combining independently learned results, such as by adding updates from several tasks, produces new predictive behavior. [PEFT adapter hot swapping][peft-adapter-hot-swapping] · [Ilharco et al., 2023][ilharco-et-al-2023]

For low-rank adaptation (LoRA), combine the induced low-rank updates $BA$, accounting for their scales. Averaging the two factors separately and then multiplying them generally does not yield the mean update.

Merging into a quantized base usually involves dequantization. Quantizing the merged result again introduces additional rounding. This can change outputs relative to the quantized base plus an unmerged adapter.

### 10.2 Save everything needed for prediction

Include:

- Base weights and their version.
- Any modified base state required by the method.
- Adaptation parameters, task heads, connectors, and new embeddings.
- Tokenizer, processor, templates, and position handling.
- Parameter sharing and running statistics.
- Class meanings, units, matching rules, and decoding conventions.
- Task selection or combination rules.

For PiSSA, include the corresponding residual base or correctly convert the update as in [Section 6.6](adaptation-methods.md#66-choose-a-variant-to-address-a-specific-problem).

### 10.3 Check trainable parameters, one update, and restoration

1. **Trainable parameters.** Verify that the actual trainable set contains the intended adapters, new head, new tokens, and connectors, and that the intended frozen set stays fixed. List all parameters with `requires_grad=True` by name and count them. For a PEFT model, `print_trainable_parameters()` reports counts. Confirm that the optimizer contains the intended parameters.
2. **One learning step.** Check that the loss reaches the intended parameters and produces the expected updates. For a fused weight, [verify which projections actually change](adaptation-methods.md#check-the-scope-of-a-fused-projection). Interpret initial zero gradients according to the initialization mechanism in [Section 6.4](adaptation-methods.md#64-interpret-first-step-gradients-in-light-of-initialization).
3. **Restoration.** Rebuild the predictor from what you saved and the specified base weights. Under the same prediction settings, verify that it reproduces the expected outputs. For merging or quantization, interpret differences at the applicable numerical precision.

These checks catch training the wrong parameters, a broken gradient path, and an incomplete saved predictor, respectively.

### 10.4 Specify the entire procedure for adaptation during prediction

When new inputs update parameters or statistics during use, define:

- Which prediction-time data are available for adaptation.
- Whether updates happen before or after the current prediction.
- Across which examples or tasks state persists.
- When to reset state.
- Whether evaluation follows the same rules as use.

Tent illustrates this procedure. It normalizes with the current test batch's BN statistics and minimizes prediction entropy while updating only the BN affine parameters in the described configuration. Its behavior therefore depends on test batch size and composition. Consider this alongside the handling of BN in [Section 5.2](#52-decide-module-state-separately-from-parameter-updates). [Wang et al., 2021][wang-et-al-2021]

## 11. Use the evidence to revise the design

| What the evidence supports | What to change next |
| --- | --- |
| Input processing or the meaning of parameters differs. | Correct the input transformation, vocabulary, channel mapping, or source configuration. |
| The readout omits required information. | Change the readout layer, spatial granularity, or input organization. |
| The new head, tokens, or connector fails to learn. | Correct the trainable set and gradient paths. |
| Adaptation misses essential computation. | Change where adaptation acts. |
| Coverage is appropriate but adaptation lacks capacity. | Change rank, bottleneck width, or side network capacity. |
| Training fit is good but adaptation is too strong. | Adjust update strength, coverage, regularization, or the training requirement. |
| The drop in old-task performance exceeds the agreed tolerance. | Include old-task examples or teacher targets in training, or narrow the update scope. Compare old- and new-task performance again. |
| Requests to the old interface must reproduce their original outputs, but the outputs changed. | Check [which version serves those requests and which components it uses](#101-distinguish-fixed-models-version-switching-and-model-combinations). |
| Base weights use too much memory. | Quantize, shard, or select a more appropriate source model. |
| Activations use too much memory. | Recompute, change microbatch size, or consider a bypass. |
| The cause is still unclear. | Use [Chapter 8](../diagnosis/diagnose-updates.md#starting-point) to diagnose it. |

Deliver a plan that identifies the source weights, input and head changes, trainable set, adaptation architecture and initialization, method dependencies, stages, execution requirements, and how the final predictor will be restored.

[peft-trainable-tokens]: https://huggingface.co/docs/peft/package_reference/trainable_tokens
[pytorch-batchnorm2d]: https://docs.pytorch.org/docs/2.15/generated/torch.nn.BatchNorm2d.html
[ben-zaken-et-al-2022]: https://arxiv.org/abs/2106.10199
[zhao-et-al-2024]: https://arxiv.org/abs/2312.11420
[pytorch-activation-checkpointing]: https://docs.pytorch.org/docs/2.15/checkpoint.html
[peft-adapter-hot-swapping]: https://huggingface.co/docs/peft/en/package_reference/hotswap
[ilharco-et-al-2023]: https://arxiv.org/abs/2212.04089
[wang-et-al-2021]: https://arxiv.org/abs/2006.10726
