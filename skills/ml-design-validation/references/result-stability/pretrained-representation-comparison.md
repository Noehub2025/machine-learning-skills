# Compare Pretrained Representations for Their Intended Use

Use this guidance when a representation comparison requires relating pretraining evidence or a different evaluation procedure to the intended task. First identify the requested result: explain what existing evidence supports, compare saved representations or predictions, or train and evaluate candidates. Establish what remains unchanged, what would be fitted, and how the final answer is produced.

## Match the evidence to the intended use

| Intended use | Evidence needed |
| --- | --- |
| Use unchanged representations through similarity or distance | Compare the actual answers produced with the intended scoring and selection rule. Reuse saved vectors when their provenance, representation layer, preprocessing, and normalization match that procedure. For retrieval, produce each query's ranking over the permitted candidate pool; use [ranked-list guidance](../metrics-and-subgroups/ranked-lists.md) when its score, cutoff, or treatment of relevance is unresolved. A classifier is not required. |
| Keep the encoder frozen and fit a linear classifier | Evaluate that fitted classifier on permitted held-out task labels. This is a linear probe. |
| Update encoder weights for the task | Evaluate the intended fine-tuning procedure. Frozen-feature results can motivate a trial but cannot settle this choice because fitting changes the representation. |

If task labels or another suitable task evaluator are unavailable, identify the missing evidence and limit conclusions to what the available diagnostics measure. This limitation can affect any intended use; pretraining loss alone does not establish a downstream winner.

For a question about whether existing evidence is sufficient, explain this match or mismatch and the observation that would resolve it. That answer need not reconstruct pretraining settings, run an experiment, or export a model. When comparison is requested, reuse adequate saved outputs before scheduling new prediction or fitting. Keep evaluation records and final-answer rules common across candidates. The matching rule does not imply that different evaluation procedures always rank models differently.

## Interpret pretraining logs when they affect the judgment

When interpreting or comparing logged losses, inspect the objective and settings that define them: temperature, normalization, positive and negative examples, augmentation, batch size, reduction, and the layer scored. In normalized contrastive cross entropy, temperature divides similarities before conversion to probabilities; changing it can change loss while similarities stay fixed. Changing negative examples also changes the probability denominator. Losses under different settings therefore do not supply a common representation ranking. [Contrastive objective, Section 2.1][simclr]

Even a shared loss measures the pretraining task. Check whether its positive pairs match the desired relationship and whether downstream prediction discards a projection head used by the loss. SimCLR distinguishes encoder and projected features and evaluates both frozen-feature and fine-tuning procedures. [Sections 4.2 and 6][simclr]

Use logs to diagnose the recorded training. Reevaluate a common objective only if separating scale effects from learned differences changes the next action; it still does not establish downstream usefulness.

## Run only the missing comparison work

If new fitting is needed and permitted, start trials from the original checkpoints and match the intended trainable components, input scale, and head design. Give candidates comparable tuning opportunities; one shared setting may favor one initialization. Use existing [checkpoint selection](../validation-plan/training-budget-early-stopping-and-checkpoint-selection.md) when validation chooses states and [training randomness](training-randomness.md) when affordable repetitions could affect the choice. These procedures are unnecessary for unchanged vectors or an explanation-only answer.

For encoders fitted on project data, verify earlier data use through [reused-model checks](../leakage-prevention/reused-models-and-predictions.md), including when using saved vectors. Unlabeled pretraining does not automatically permit evaluation inputs or their copies.

Return the requested conclusion and its limits. For an executed comparison, report actual task scores, supporting counts, procedure, and measured cost. Save the predictions, rankings, or fitted model needed to reproduce or deliver that result; an unchanged-encoder comparison does not require a new classifier. An explanation-only answer should identify supported conclusions and missing evidence without claiming an experiment. Keep independent final assessment separate, and do not generalize one comparison into a universal best temperature, representation, or training recipe. Save project records outside this guidance.

[simclr]: https://proceedings.mlr.press/v119/chen20j/chen20j.pdf
