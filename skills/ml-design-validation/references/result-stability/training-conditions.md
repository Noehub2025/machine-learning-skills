# Identify Which Training Changes the Comparison Supports

Use this investigation when several experimental conditions changed and separating their contributions could change the explanation or next development action. A useful combined change does not require a separate attribution experiment unless that distinction matters.

## Check the training conditions

Use this section when explaining a result or choosing what to keep, remove, or develop requires separating the contribution of a particular change to data, model structure, or training settings.

Compare experiment records for training samples and labels, features and preprocessing, model structure, training settings, parameter searches, and actual computation. Include initialization, optimizer settings, training limits, early stopping, and checkpoint selection when used. Identify the change being assessed and the other differences between the experiments. Recover missing settings from configuration files and logs when they affect this interpretation. [Google, experimental design][experimental-design]

Look for an existing comparison that varies the change being assessed while retaining the other relevant conditions. Without one, a gain after changing both the model and its training data supports that combined procedure; it does not establish how much either change contributed.

If a new comparison can settle the decision at an acceptable cost, vary the change being assessed while holding unrelated conditions fixed. Allow each method the parameter tuning it needs. For example, a shared learning rate can suit one architecture or optimizer and leave another poorly trained. Record the retuned parameters and search effort, so the conclusion concerns the change with that tuning procedure. [Google, experimental design][experimental-design]

Return the supported contribution and unresolved alternatives to the analysis that requested them, such as [result explanation](explain-result-changes.md#judge-the-explanation-against-the-observed-result) or [local/external investigation](local-external-disagreement.md#check-whether-the-differences-explain-the-evaluation-results). When the findings determine whether to retain a candidate, include the comparison's cost in the [development decision](assess-improvements.md#combine-the-evidence-into-a-development-decision).

[experimental-design]: https://developers.google.com/machine-learning/guides/deep-learning-tuning-playbook/scientific#identify-scientific-nuisance-and-fixed-hyperparameters
