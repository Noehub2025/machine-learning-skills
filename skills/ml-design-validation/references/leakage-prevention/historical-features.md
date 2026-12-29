# Compute Features From the History Available at Prediction

Use this guidance for historical aggregates, missingness or observation summaries, changing tables, and preprocessing across time. Use the prediction times and permitted histories already established for evaluation.

## Reconstruct the available values

When constructing features for a historical prediction, inspect the contributing records and exclude values added or corrected after that prediction. Using those values would give the model information unavailable at prediction time, even if the original record was created earlier.

Check missing-value indicators, record counts, and observation duration as well as recorded values. If a later outcome stops or changes data collection, these features can reveal that outcome. Reconstruct them using only records and collection status available at prediction time. Missingness already observable then is not leakage merely because it predicts the target. [Information-use restrictions][leakage]

For a changing attribute, select the version available at that prediction. If previous versions cannot be recovered, remove the affected feature from the historical evaluation or state that its historical validity is unverified. Do not silently use the current value.

A backward as-of join selects the latest matching record at or before a specified timestamp. Event time records when something happened; availability time records when its value became usable. When joining by event time, first exclude versions unavailable at prediction. [Point-in-time joins][joins]

Filter before calculating aggregates, filling gaps, or smoothing measurements. Interpolation or smoothing can use later observations even when the result is assigned an earlier timestamp. Use only observations available at prediction time; interpolation between two already available observations does not violate this rule. [Ogut, Meyers, and Boyd, Section 1.3][data-filling]

Known future inputs, such as an announced schedule, remain usable when they were already available at the prediction time.

## Account for label delay

Label delay is the interval between a prediction and availability of its outcome. If the system uses outcomes from earlier predictions to update features, reproduce the same process during evaluation. Update those features only after the corresponding outcomes become available. If outcomes arrive only after a batch of predictions, complete all predictions in that batch before using its outcomes. [Delayed outcome updates][riiid]

If no eligible history is available for a feature, supply a missing value or a prior based only on permitted data.

Counts such as the number of records received can update when those records arrive; they do not need to wait for the outcomes.

If later features use earlier predictions because true outcomes have not arrived, reproduce that calculation during validation. Replacing those predictions with true outcomes would use information unavailable at that time.

[joins]: https://docs.feast.dev/getting-started/concepts/point-in-time-joins
[leakage]: https://www.cs.umb.edu/~ding/history/470_670_fall_2011/papers/cs670_Tran_PreferredPaper_LeakingInDataMining.pdf
[riiid]: https://github.com/jamarju/riiid-acp-pub/blob/main/05_inference.ipynb
[data-filling]: https://web.stanford.edu/~boyd/papers/pdf/multiperiodic_forecasting.pdf
