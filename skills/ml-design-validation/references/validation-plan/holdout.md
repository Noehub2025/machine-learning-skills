# Fixed Holdout Validation

Use a fixed holdout when one training/validation split provides enough evaluation support at the available training cost. Development data exclude test records.

## Divide development data

For a percentage-based holdout, start with 20% of development data for validation. Apply the [prediction conditions](../../SKILL.md#establish-what-must-be-predicted). Keep class proportions for unrelated single-label records. When chronological evaluation is required, use the selected periods instead of the percentage. Validation follows training and precedes test.

Suppose there are 10,000 unrelated labeled items. A test set of 1,000 leaves 9,000 development items. An 80/20 development split gives 7,200 training items and 1,800 validation items.

With 100 positives in development data, increasing validation from 20% to 30% gives 30 validation positives and leaves 70 for training.

Group fractions count groups, not records. For new-customer prediction, suppose 100 customers each have ten order records. Select ten customers for test, then 18 of the remaining 90 for validation. The other 72 customers supply training data. This gives 100 test records, 180 validation records, and 720 training records.

Selecting 10% of groups does not necessarily select 10% of records: some groups contain more records than others. If an important class has too few records, adjust whole-group assignments before training where possible. Do not split groups to force an exact percentage or class count. Count groups as well as records: 1,000 records from ten customers provide evidence about only ten customers, not 1,000 independent customers. Save the assignments for all candidates. [Grouped split guidance][group-cv]

Choose validation data for the intended use and training procedure. If the model will learn from target-source data, reserve validation within that source. A separate-source holdout evaluates transfer without training on that source; it is not required merely because deployment moves to a new source.

## If validation controls early stopping or checkpoint selection

Use separate validation portions for selection and comparison. The selection portion supplies early-stopping decisions and chooses the training round or checkpoint. The comparison portion scores the selected model for candidate comparison. This applies both to early stopping and to selection after a completed training budget: choosing the best validation score can favor a model state that happens to perform well on those records.

If validation is used for neither early stopping nor checkpoint selection, keep the whole validation allocation for candidate comparison.

For a percentage-based holdout, divide validation equally between selection and comparison data, keeping training records unchanged. For example, reserve 1,000 of 10,000 labeled records for test. Split the remaining 9,000 into 7,200 training and 1,800 validation records. Divide validation into 900 selection and 900 comparison records.

For a large-data holdout with fixed evaluation counts, keep all comparison records and reserve selection records separately.

With fewer comparison records, individual prediction errors change the score more. Count important rare-class examples in both portions. Adjust their allocation to meet the 30-example starting target where possible; otherwise record the shortage.

Keep required group boundaries when reserving selection and comparison data. For a chronological holdout, place selection before comparison and test. Training labels must be available at the simulated fitting time. Labels used for early stopping or checkpoint selection must be available when those decisions are made, before the selected model produces the evaluated predictions. Earlier record dates alone do not establish this. Fit preprocessing only on training data.

When validation has these two portions, sample only comparison data for cheaper candidate comparisons. Keep selection records fixed as training data increase.

[group-cv]: https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data
