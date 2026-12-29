# Decide How Time Affects Evaluation

Use this guidance when time may connect records, change prediction conditions, or restrict available information. Determine which role matters before choosing a chronological split.

## Decide whether time changes the split

Inspect how records were collected and what actual predictions require. Check sample relationships, changes across periods, and any requirement to recreate training at a past time:

| Finding | Consequence for evaluation |
| --- | --- |
| Records close in time are similar, or samples contain shared observations because their time windows overlap. | If random splitting would make evaluation easier than actual prediction, split by event or time block. Keep events intact when evaluating new events. Exclude samples whose overlapping windows expose information unavailable in actual prediction. |
| Populations, collection conditions, or input-label relationships change across periods. | If the model must predict after such a change, train on records from before the change and evaluate on records from afterward. Do not mix those periods randomly across sets. |
| The task uses historical data to simulate training on a chosen date and predicting records from the following period. | Include only training records and labels available at that fitting time. A record created earlier is not eligible for labeled training if its label arrived later. [Delayed evaluation][delayed-evaluation] |

If dates only record collection and none of these findings requires a different split, retain the chosen random or grouped split. Event separation alone does not require training on earlier events. [Roberts et al., 2017][structured-validation]

For evaluation on later periods, first define when training and prediction occur. Then use that schedule to select windows, check data availability, and reproduce any updates.

## Define the schedule and evaluation windows

Specify when the model is trained or retrained. Also specify how often it makes predictions and how far ahead it must predict.

Match evaluation periods to this schedule. For example, if the model is retrained every Monday, evaluate each version on predictions made before the next Monday. Use calendar dates to define these periods; different weeks may contain different numbers of records.

If retraining occurs after a fixed number of new records or newly available labels, use that same rule during evaluation. [Delayed evaluation][delayed-evaluation]

Start with the latest complete development period that follows this schedule and represents the intended conditions. For a model without updates, use a duration matching its intended use. Reserve the final test period separately.

Add historical periods if one misses relevant seasons or conditions. Keep windows identical across candidates. Adjacent or overlapping windows can have correlated errors; their count is not a count of independent replications. If no observed period represents a required condition, report the missing evidence. [Roberts et al., 2017][structured-validation]

## Reproduce training and prediction times

At each scheduled training time, fit on all eligible earlier data or a specified recent interval. Use that model until the next scheduled training time; an evaluation-window boundary alone does not require retraining. [Hyndman and Athanasopoulos, Section 5.10][rolling-evaluation]

Supply inputs at each actual prediction time. Daily predictions during a month can use information that arrives during that month, even without retraining. Predictions issued for the whole month on its first day cannot. The evaluated dates can be identical while the available information differs.

Use a common clock or verified arrival order. Time since each object's first event cannot establish which other objects' records existed at fitting time. If the required order cannot be recovered, report that limitation.

Set the fitting-to-prediction delay from the operational schedule. Do not add a gap solely because permitted historical inputs recur. Extra separation changes how far into the future the model is evaluated.

## Determine when labels become available

Determine label availability from the target observation period and reporting delay. Use actual availability for each record when delays vary. Training labels must be known when fitting begins. Labels used for early stopping or checkpoint selection must be known when that decision is made. Complete those decisions before producing the predictions being evaluated, including when checkpoint selection follows a fixed-budget run.

For example, if a target covers the following seven days and confirmation takes two more days, its complete label becomes available nine days after the record. Apply the same completion requirement to positive and negative cases when the task needs the full observation period.

Score saved evaluation predictions once their outcomes are complete. [Delayed evaluation][delayed-evaluation]

## Handle feedback during evaluation

Earlier evaluation labels can enter a later scheduled fit once available. If several predictions must be made before any answers return, make all of them before revealing their labels. Save each prediction before the corresponding update and use that saved prediction for scoring. [Delayed evaluation][delayed-evaluation]

Fix the update procedure before final testing. Test scores must not determine a different schedule or model-selection rule.

[rolling-evaluation]: https://otexts.com/fpp3/tscv.html
[delayed-evaluation]: https://riverml.xyz/latest/api/evaluate/progressive-val-score/
[structured-validation]: https://doi.org/10.1111/ecog.02881
