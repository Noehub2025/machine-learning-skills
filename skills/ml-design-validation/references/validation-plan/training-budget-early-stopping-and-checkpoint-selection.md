# Training Budget, Early Stopping, and Checkpoint Selection

Use this guidance to specify the training limit and choose the model state to evaluate for an iteratively trained model. Preserve the validation method and data assignments established in the validation plan.

## Establish the budget and selection rules

A **training budget** sets the planned number of steps, epochs, or available training time. **Early stopping** monitors a loss or metric during training and applies a predefined stopping rule, commonly stopping after the monitored value has not improved sufficiently for a specified number of evaluations. [Early stopping][early-stopping]

A **checkpoint** is the model state saved at a particular training step; checkpoint selection chooses which saved state to use. For a model built in successive rounds, selecting how many completed rounds to use serves the same purpose without requiring a separate saved file for every round.

Set the budget before fitting and record its unit. Also specify whether validation controls early stopping and which task metric selects the model state. A fixed budget can still include checkpoint selection. The training step at which computation ends and the step that produced the selected model can differ. [Training budget and checkpoint selection][playbook]

## Select a checkpoint or training round using validation

When validation selects the checkpoint or training round, preserve the state with the best selection metric during training, or retain candidate states for later selection. For deep learning, start with evaluation after each epoch. For boosting, use the validation results recorded after each round. For a run without early stopping, complete the planned budget and then use its best retained state. [Checkpoint retention][checkpoints]

If early stopping is enabled, apply its configured rule to the monitored loss or metric. Select the checkpoint or round from those reached during the run. If early stopping monitors a different loss or metric from checkpoint selection, retain candidate states or calculate the selection metric during training and save its best state. [Early stopping and restoration][early-stopping]

Restore the selected weights or use the selected number of rounds before scoring. The XGBoost scikit-learn interface automatically predicts at the best iteration recorded by early stopping. If another metric selects a different round, explicitly use that round for prediction. Other interfaces can require an explicit restoration or iteration limit even when both choices agree. [Selected iteration][xgb-guide]

## Use the allocated validation data

For a fixed holdout, use the selection portion of validation for early-stopping decisions and model-state selection. Score the selected state on the comparison portion. Use [holdout allocation](holdout.md#if-validation-controls-early-stopping-or-checkpoint-selection) or [large-data allocation](large-data-sampling.md#keep-representative-evaluation-samples-fixed) for these portions. For a method that selects one training round from the average across validation folds, use [fold-average round selection](cross-validation.md#select-one-training-round-from-fold-average-metrics) instead of splitting each fold again.

Keep test data outside these choices. When training data increase, keep evaluation records fixed, review the training budget, and select the model state again under the established rules. The best epoch or round from the smaller training sample need not remain best.

[playbook]: https://github.com/google-research/tuning_playbook#saving-checkpoints-and-retrospectively-selecting-the-best-checkpoint
[checkpoints]: https://keras.io/api/callbacks/model_checkpoint/
[early-stopping]: https://keras.io/api/callbacks/early_stopping/
[xgb-guide]: https://xgboost.readthedocs.io/en/stable/python/sklearn_estimator.html
