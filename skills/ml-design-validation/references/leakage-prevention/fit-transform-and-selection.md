# Prevent Leakage in Preprocessing and Feature Selection

Use this guidance for preprocessing, feature selection, and training-data resampling. Apply it to each holdout fit or cross-validation fold.

## Separate fitted quantities from fixed operations

Some preprocessing first collects information from many records, then uses the result to transform individual records. Inspect which records supply that information:

- **Missing-value imputation:** This fills missing values using statistics of observed values or a model trained to predict them. If evaluation records contribute, their observed values help determine what fills gaps in training records. Calculate the statistics or train the imputation model using training records only. [Missing values][imputation]
- **Feature scaling:** Scaling can use a feature's mean, standard deviation, or range across records. Including evaluation records lets their values affect the scale of training inputs. Calculate these statistics from training records and reuse them for evaluation. Normalization based only on values within the current record does not require these shared statistics.
- **Count or frequency encoding:** This replaces a category with its count or proportion across records. Including evaluation records tells training how common categories are in the evaluation data. Build the encoding table from training records; use that same table to transform evaluation records.
- **Vocabulary construction:** Build a task-specific vocabulary from training text and keep it fixed for evaluation. Including evaluation text lets its tokens and frequencies influence model inputs. Alternatively, reuse an existing vocabulary or one built from independent external text if its source meets the evaluation requirements. Any extension using task data must use training text only. [Text feature extraction][vocabulary]
- **Dimensionality reduction:** Fitting a dimensionality-reduction transformation uses multiple records to learn a lower-dimensional feature representation. Including evaluation records in this step lets their information influence the features used to train the prediction model. Fit the transformation on training records, then apply it unchanged to evaluation records. [Dimensionality reduction][reduction]

When evaluation records contribute to these fitted results, their information reaches training even without labels. This is leakage if fitting must finish before prediction records arrive, and can overstate performance. [Preprocessing boundaries][preprocessing]

Some methods deliberately learn from unlabeled prediction data. If this is the intended procedure, define that access before evaluation and reproduce it in validation. Specify whether prediction records arrive individually or as a complete batch. Keep evaluation labels excluded. Combining training and evaluation features for fitting is valid only when the evaluation permits that access. [Semi-supervised and transductive settings][semi-supervised]

A predefined replacement constant, unit conversion, or image resize requires no fitting. It can run before splitting if its inputs are available for each prediction. Preserve the required assignment of originals and derived samples.

Check how preprocessing chooses what to retain or change in evaluation records. If that choice uses answers or annotations unavailable in actual use, the transformed input can reveal the answer even without a label column. Use only information available for the actual prediction. [Information-use restrictions][leakage]

For the training-only fitting described above, a pipeline can repeat preprocessing for each split. It combines preprocessing steps with a prediction model. Fit the pipeline on that split's training records. During evaluation, verify that applying its transformations does not update their fitted statistics. Check whether features prepared before the pipeline used prohibited evaluation information. [Pipelines][pipeline]

## Select features without the evaluation answers

Supervised feature selection uses labels to choose features, for example through target correlations or a model's feature importance scores. Fit the selector on each split's training portion. Selecting features using all labels exposes evaluation labels, even if the prediction model uses only training rows. [Feature-selection boundaries][preprocessing]

Validation scores can guide the choice between feature-construction candidates. Keep test labels out of both selector fitting and candidate selection.

## Resample only the training portion

When balancing classes or generating synthetic training examples, use only the current training portion as the source. Generating examples before splitting can use evaluation records as neighbors or parents. Apply the same restriction when an augmentation combines several examples. Keep evaluation records and their intended class proportions unchanged. [Resampling boundaries][resampling]

## Decide whether fitted preprocessing can be reused

Before reusing a fitted transformation, compare its saved fitting-record identifiers with the current split. Check that its fitting data, settings, and permitted information still match the intended fitting procedure. A different fold or training sample can change these conditions and require refitting.

Cached results of fixed per-record operations can remain usable after a split change because those operations do not fit across records. Reuse each result only if its source input and transformation are unchanged.

[preprocessing]: https://scikit-learn.org/stable/common_pitfalls.html#data-leakage
[pipeline]: https://scikit-learn.org/stable/modules/compose.html#pipeline-chaining-estimators
[semi-supervised]: https://scikit-learn.org/stable/modules/semi_supervised.html
[resampling]: https://imbalanced-learn.org/stable/common_pitfalls.html
[imputation]: https://scikit-learn.org/stable/modules/impute.html
[vocabulary]: https://scikit-learn.org/stable/modules/feature_extraction.html
[reduction]: https://scikit-learn.org/stable/modules/decomposition.html#pca
[leakage]: https://www.cs.umb.edu/~ding/history/470_670_fall_2011/papers/cs670_Tran_PreferredPaper_LeakingInDataMining.pdf
