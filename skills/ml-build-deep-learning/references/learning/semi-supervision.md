# Extend supervision for the same task to unlabeled examples

## Starting point

For unlabeled examples from the target task, choose the source of pseudo-targets, confidence rule and perturbations. Check coverage and errors among accepted pseudo-targets. State which labeled signal anchors training.

## 3.6 Extend supervision for the same task to unlabeled examples

Consider semi-supervised learning when reliable labels and related unlabeled data are available for the same classification, segmentation, or other task. One procedure is:

1. Start from a model with some task competence and predict on unlabeled examples.
2. Accept predictions under specified conditions as temporary targets.
3. Continue training with ground truth and the temporary targets.
4. Keep or regenerate those targets according to the method.

These temporary targets are **pseudo-labels**. FixMatch produces a high-confidence pseudo-label from a weakly augmented image and uses it to supervise a strongly augmented view. This encourages agreement across the two views when both preserve the evidence for the label. [Sohn et al., 2020][sohn-et-al-2020]

If predictions must obey a rule for every allowed transformation, check the input encoding, network and readout together. For example, when [reordering a set](../model-design/information-and-relationships.md#53-determine-the-outputs-required-behavior-under-permutation), a prediction for the whole set must stay the same if order has no meaning. Predictions for individual members must follow those members. Agreement on augmented training examples alone cannot guarantee either property.

| Evidence or condition | Adjustment | Purpose |
| --- | --- | --- |
| Training repeatedly reinforces wrong pseudo-labels. | Change their source, acceptance criteria, or refresh rule. | Limit the persistence of incorrect supervision. |
| Accepted labels cover mainly easy cases or a few classes. | Reconsider acceptance and how supervision is distributed. | Restore required coverage. |
| A transformation changes the answer or its position. | Change the transformation or transform the target correspondence with it. | Keep the supervision valid. |
| Unlabeled data include out-of-scope objects. | Specify how these examples participate. | Avoid forcing every example into a known class. |
| The acceptance rate changes. | Define normalization and weighting as in [Section 5.3](training-objectives-and-stages.md#53-aggregate-losses-according-to-the-unit-of-supervision). | Decide whether the term's contribution should vary with acceptance. |

Ground acceptance rules in evidence about target quality and data coverage.

**Parameter updates.** The task predictor learns through the loss. Regenerating pseudo-labels changes the targets training uses. Averaging another network's parameters changes the model that produces targets, as in Mean Teacher. Specify both choices with the full method. [Tarvainen and Valpola, 2017][tarvainen-and-valpola-2017]

**Final use.** Retain the task predictor the procedure specifies. It might be the network trained with gradients or the one with averaged parameters.

[sohn-et-al-2020]: https://arxiv.org/abs/2001.07685
[tarvainen-and-valpola-2017]: https://arxiv.org/abs/1703.01780
