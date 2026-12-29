# Cross-Validation for Non-Neural Models

Use ordinary k-fold cross-validation for a small development set when repeated fitting is affordable. Development data exclude test records. If evaluation must reproduce training at a past time and predicting later outcomes, use [time windows](../groups-time-and-unseen-entities/time-windows.md) instead of the folds below.

## Construct and compare folds

For independent records, randomly divide development data into five parts of similar size. For binary or single-label multiclass classification, distribute each class randomly across the five parts to keep class proportions similar. This is stratified random splitting. For grouped records, keep whole groups together and try to keep similar class proportions where applicable. Five grouped folds need at least five groups. [Cross-validation guide][cv]

If groups or rare-class counts cannot support five useful validation parts, first try fewer folds. Check that each split retains the training and evaluation cases needed. If fewer folds still cannot do this, use a holdout where feasible. Otherwise report the missing cases. A feasible split with very few groups still gives little evidence about differences across groups.

Train one model per fold: with five folds, each model uses four parts for training and the fifth for validation. Fit preprocessing separately in each training fold. Record every fold score and the mean for the selected metric. Keep assignments identical across candidates.

Compared with five folds, ten folds train on 90% of development data instead of 80%, but require twice as many fits and halve each validation part. Use ten folds when the extra training data justify the cost and the smaller validation parts still meet the important-class counts.

These development results select models. Keep the test set outside candidate screening and all tuning decisions.

## Select one training round from fold-average metrics

Use this procedure when cross-validation reports a mean validation metric at each training round across all folds, as native XGBoost cross-validation does. Keep each validation fold intact. Use the planned round limit as the training budget. If early stopping is enabled, apply its stopping rule to the fold-average metric. [Native XGBoost cross-validation][xgb-cv]

For each candidate, choose the round with the best fold-average metric among the completed rounds. This selects how many rounds the model should use, whether cross-validation reached the budget or triggered early stopping. Run all folds for this comparison: one fold alone cannot supply the mean used for selection.

Because the same validation scores select the round, the selected score can overstate performance. Use it for development choices and keep the separate test set for final evaluation. The selection and comparison split described for a fixed holdout does not apply to this procedure.

[cv]: https://scikit-learn.org/stable/modules/cross_validation.html
[xgb-cv]: https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.cv
