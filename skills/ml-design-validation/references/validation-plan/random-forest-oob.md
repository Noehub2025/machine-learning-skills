# Out-of-Bag Evaluation for Random Forests

For hyperparameter settings of the same random-forest algorithm, with bootstrap sampling of unrelated records from the same population, use out-of-bag (OOB) evaluation. Each tree trains on records selected with replacement. For one record, the OOB prediction uses only trees that excluded it. This avoids a separate validation holdout. Keep the test set outside the forest's training data. [OOB mechanism][oob-example]

Calculate the project metric from OOB probabilities for classification or OOB predictions for regression. Do not assume that the library's default score is the project metric. [Classifier interface][rf-classifier], [regressor interface][rf-regressor].

If no tree excluded a record, it has no OOB prediction. Add trees until all records have OOB predictions.

A tree can exclude a record but still use features selected with its label. This exposes the evaluation answer during training. Use a holdout or cross-validation and fit preprocessing only on each split's training portion. [Preprocessing leakage][preprocessing]

OOB exclusion also leaves other records of the same object available to the tree. It cannot test new objects when their other records remain in training. Use validation that excludes their whole groups, with time order if required. For known objects, permitted history is not itself a leak, but OOB exclusion does not enforce its availability at fitting time.

To compare model families or training sample sizes, use the same holdout or cross-validation splits and evaluation metrics. Keep validation records fixed. When comparing training sample sizes, change only the training portion of each split.

## Read out-of-bag results

Keep the training data, evaluated records, and scoring rules fixed across parameter settings. Report evaluated record and event counts, the project score, and required subgroup results. [Parameter comparison][forest-tuning]

Use [prediction comparison](../result-stability/prediction-comparison.md) when these reports leave the affected errors or support for a parameter change unclear. For a candidate choice, take the findings to the [development decision](../result-stability/assess-improvements.md#combine-the-evidence-into-a-development-decision). An explanation-only investigation returns its findings without requiring an adoption decision.

[oob-example]: https://scikit-learn.org/stable/auto_examples/ensemble/plot_ensemble_oob.html
[rf-classifier]: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
[rf-regressor]: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html
[preprocessing]: https://scikit-learn.org/stable/common_pitfalls.html
[forest-tuning]: https://scikit-learn.org/stable/auto_examples/ensemble/plot_ensemble_oob.html
