# Prevent Label Leakage in Feature Construction

Use this guidance for target encoding and other features calculated from observed outcomes. Target encoding replaces a category with a statistic of its labels, such as its mean outcome.

## Exclude evaluation labels from feature calculations

Check which records' labels each feature calculation uses. For statistics fitted before evaluation, do not use evaluation labels to calculate features for either the training set or the evaluation set. Check smoothing and fallback values too. Smoothing combines a category statistic with an overall statistic; fallback values replace unavailable category statistics. Both must use only permitted labels.

For each holdout fit or cross-validation fold, calculate category statistics from the permitted training labels. Use these statistics to encode evaluation records. Recompute the statistics when the training records change. [Target Encoder][encoder], [Nested encoding in an insurance prediction solution][insurance]

Do not encode all development records before cross-validation. Even if each record's own label is excluded from its encoding, evaluation labels can enter the encodings of training records.

Apply the established group and time restrictions to these calculations. If a record's group must be excluded when calculating its features, exclude labels from every record in that group. If evaluation permits feedback, use an earlier evaluation answer to update features for later predictions only after the answer arrives. Apply these restrictions to fallback values too.

## Check whether a training record's features reveal its label

Excluding evaluation labels does not prevent a training record's label from affecting its own features. For example, calculating category means from training labels and applying them to the same records lets each record contribute its own answer. If a category has one training record, its unsmoothed mean equals that record's label. This can encourage the model to rely on information unavailable for new predictions. Smoothing reduces that contribution but does not exclude it. [Prokhorenkova et al., 2018][catboost]

One way to exclude each record's own label is cross-fitting: divide the current training portion into internal folds and encode each fold using labels from the others. Keep evaluation labels outside the entire procedure. Internal folds must also respect any required group or time exclusions. Check whether the encoder already excludes each record's label before adding another encoding stage. [Target Encoder][encoder]

This training problem does not by itself establish evaluation leakage. If evaluation labels were not used in fitting or feature construction, evaluation can still reveal the resulting poor generalization.

[encoder]: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.TargetEncoder.html
[catboost]: https://proceedings.neurips.cc/paper_files/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf
[insurance]: https://www.kaggle.com/competitions/playground-series-s4e12/writeups/chris-deotte-1st-place-single-model-feature-engine
