---
name: ml-build-deep-learning
description: Recommend how to design, implement, train, adapt, run or diagnose a neural network. Use for architecture and training choices, learning failures, checkpoint recovery, and training or inference performance. Also answers focused engineering questions about these choices.
---

# Design and diagnose deep learning models

Recommend a design or implementation plan. The caller changes the project and runs experiments. Answer a focused knowledge question directly. Route literature surveys to the available `ml-research` skill.

## Work from the current decision

Use the supplied requirements, plan, evidence and paths. If a decision depends on an earlier choice, [resume from the relevant record](references/project-decisions.md#find-the-current-plan). Use the project index, usually `nh-ml/index.yaml`, only for missing locations. For a new design establish [conditions](references/model-design/design-conditions.md) and follow the decisions below in order.

One network failure limits that candidate. Check alternatives under the same requirements. Diagnose only if the choice depends on the cause. Ask directly about a missing fact. Distinguish the network output from the promised result. For disputed or changed obligations, use the host’s `ml-frame-problem` entry for that decision only. Reuse instructions already in context. If unavailable, ask the owner. Resume with the confirmed terms.

Go directly to the indicated subsection. If the location is unclear, search headings first. Search the text only for details the headings do not locate. Include definitions, conditions, exceptions and calculations. Read **Starting point** when the choice is open. Reuse sufficient findings. Ask only for a deciding fact that only the user has.

For comparisons, [choose a configuration or trial, rank candidates or forecast a result](references/evidence/compare-options.md) using the matching section. Before relying on a measured gain, [check what the score supports](references/evidence/compare-options.md#use-a-measured-gain). If advice depends on a cause, check **Distinguish explanations**. For training compensation [compare the switch with later training](references/diagnosis/diagnose-learned-features.md#64-interpret-freezing-separate-training-and-ablation-within-their-scope). For changed values or execution order use **Check a changed operation**.

## From a prediction to a trainable network

- [Output requirements](references/model-design/output-specification.md) or [readout and branches](references/model-design/output-readout-and-head.md).
- [Grouping, context and resolution](references/model-design/input-organization.md) or [encoding](references/model-design/input-encoding.md). For width, check [fixed interfaces](references/model-design/input-interface.md#71-the-receiver-fixes-the-width), §7.2 for local width or [shared width](references/model-design/input-interface.md#73-the-input-encoder-and-later-layers-share-an-adjustable-width).
- Trace [lost distinctions (§3), missing interactions (§§4–5) or leakage (§6)](references/model-design/information-and-relationships.md). Check [statistics over time](references/model-design/information-and-relationships.md#63-statistics-create-information-paths).
- [Choose a backbone](references/backbone/backbone-selection.md) or [repair connections](references/backbone/backbone-connections.md). [Set depth and width](references/backbone/network-size.md) or [compare sizes](references/backbone/compare-network-sizes.md). Select [normalization](references/blocks/normalization.md) or [block design and initialization](references/blocks/network-blocks.md).
- [Configure training](references/training/training-configuration.md) (§3.2 for group rates and [layer-wise learning rate decay](references/training/training-configuration.md#apply-layer-wise-learning-rate-decay)), [check a broken run](references/training/check-training.md) or [implement updates](references/training/training-loop.md). For gradient accumulation, [check what splitting the batch changes](references/training/training-loop.md#check-what-splitting-the-batch-changes).
- For concurrent failures check common inputs, supervision and updates first. Trace [signals and gradients](references/diagnosis/diagnose-updates.md). If updates reach the intended parameters check [readout, joint learning and capacity](references/diagnosis/diagnose-learned-features.md).

**Known family.** For initial sizes without a closer baseline, use **Starting dimensions** in the relevant family.

- [Fixed fields](references/backbone/dense-mixing.md), [spatial neighborhoods](references/backbone/spatial-convolution.md), [temporal filters](references/backbone/temporal-convolution.md).
- [Recurrent updates](references/backbone/recurrent-updates.md), [state space](references/backbone/state-space.md), [attention](references/backbone/attention.md).
- [Sets](references/backbone/sets.md), [graph messages](references/backbone/message-passing.md), [function mappings](references/backbone/neural-operators.md).

## Enter directly for a specific procedure

[Choose a learning procedure](references/learning/choose-learning-procedure.md) if undecided. Otherwise follow the available signal.

- [Direct labels](references/learning/direct-supervision.md), [pair relations](references/learning/contrastive-learning.md), [hidden content](references/learning/reconstruction.md) or [paired views without negatives](references/learning/paired-representations.md).
- [Teacher](references/learning/distillation.md), [unlabeled cases](references/learning/semi-supervision.md) or [weak supervision](references/learning/weak-supervision.md).
- [Autoregression](references/learning/autoregression.md), [measurement process](references/learning/observation-model.md), [latent variables](references/learning/latent-variables.md), [diffusion and flow](references/learning/diffusion-and-flow.md), [adversarial learning](references/learning/adversarial-learning.md) or [invertible density](references/learning/invertible-density.md).
- [Preferences](references/learning/preference-learning.md), [rewards](references/learning/reward-learning.md), [support sets](references/learning/meta-learning.md) or [inner solves](references/learning/inner-solve.md).
- [Loss matching, weighting, reduction and stages](references/learning/training-objectives-and-stages.md).

When copying or expanding a trained model, [check initial predictions](references/diagnosis/diagnose-learned-features.md#71-check-whether-the-new-model-can-preserve-an-existing-capability). For transfer check [interfaces](references/transfer/pretrained-interfaces.md#starting-point), [what to train and deliver](references/transfer/adaptation-scope.md) or [how to adapt](references/transfer/adaptation-methods.md). For a fused projection, [check which weights can change](references/transfer/adaptation-methods.md#check-the-scope-of-a-fused-projection).

[Save and rehearse](references/operations/save-training-state.md) before interruptions. [Resume](references/operations/resume-training.md#starting-point) or check [changed device counts](references/operations/resume-training.md#38-handle-changes-in-device-count-and-parallel-layout). For performance [locate the bottleneck](references/operations/locate-performance-limits.md), [choose a change](references/operations/execution-optimizations.md) and [verify correctness and cost](references/operations/verify-performance.md).

## Resolve gaps and return the advice

Reuse findings that still settle the question. If external evidence could change the choice, supply a missing comparison or distinguish causes, [check the literature](references/evidence/literature.md#starting-point). For diagnosis stop at a discriminating check. If only a project measurement is missing, tell the caller what to measure.

Distinguish expected performance, what to try first and the assumption to test. Explain what would change the recommendation. In discussion or read-only mode, return the next step without writing. Otherwise, [save a new or revised decision](references/project-decisions.md#save-the-plan-for-the-next-decision) when later work depends on it and return its location. If blocked, return supported work, the missing fact or measurement and where to resume.
