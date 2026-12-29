# Allocate Test Data and Check Evaluation Coverage

Use this guidance when establishing or revising reserved test and validation data. Establish the prediction target and required group or time boundaries before assigning records.

## Keep test data separate

Keep an existing test set if it covers the intended predictions. Otherwise, start with 10% of labeled data. If the task specifies a period or source for evaluation, reserve those records even if their share differs from 10%. For very large datasets, usually one million examples or more, use the counts in [evaluation sample sizes](large-data-sampling.md).

For unrelated items, select test records at random. For single-label classification (binary or multiclass, with one class per example), keep similar class proportions. A 10% test split uses approximately 10% of each class. [Random and stratified splits][split]

For unrelated multilabel examples without time constraints, use iterative multilabel stratification. This method assigns examples with rare labels first and tries to keep similar proportions for each label across sets. Apply this to validation too. Do not split one example, separate records from the same required group, or mix earlier and later periods merely to match label proportions. [Multilabel stratification][multilabel]

For rare classes, stratification preserves proportions but can leave too few evaluation examples. [Rare-class evaluation][playbook]

Start with 30 examples of each important rare class in validation and test. Increase the whole evaluation set to obtain enough rare examples while keeping the original class proportions. With 30 positives, one additional correct prediction changes recall by about 3.3 percentage points. Use more examples when smaller differences matter. If available labels cannot support these counts and training, record the limitation. Do not duplicate evaluation records to meet the target.

For unseen groups from the same population, start by reserving 10% of groups at random. Exclude all their records and derived copies from development. If evaluation also requires a particular period, score only their records in that period. [Grouped holdouts][group-split]

For chronological evaluation, reserve the test period using the prediction and update schedule established in the time guidance. A record percentage does not determine its duration. Keep target-source test records outside development too.

Save assignments and any random seed. Keep them fixed during development. Choosing the highest-scoring split can favor easier cases and overstate performance.

## Check the resulting evaluation

Apply the selected boundaries first to test, then to validation in the remaining development data. Keep fitting and prediction within the information available at those stages. Feedback during final testing may enter only through an update procedure fixed beforehand. [Data leakage][leakage]

Check both the required separation and coverage of intended populations, sources, and periods. A split can expose helpful shared information or impose unfamiliar conditions that use does not require. Revise whole-group assignments or windows using task requirements and coverage, not candidate scores. If the data cannot support the intended evaluation, obtain relevant data or state what remains untested. [Roberts et al., 2017][structured-validation]

Save assignments, exclusions, permitted history, and any fitting times or update rules in the project's existing format. Keep the evaluation conditions common across candidate models.

[split]: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html
[group-split]: https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html
[playbook]: https://github.com/google-research/tuning_playbook
[multilabel]: https://github.com/trent-b/iterative-stratification
[structured-validation]: https://doi.org/10.1111/ecog.02881
[leakage]: https://scikit-learn.org/stable/common_pitfalls.html#data-leakage
