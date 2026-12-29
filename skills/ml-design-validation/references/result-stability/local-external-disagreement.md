# Investigate Disagreement Between Local and External Evaluation

Here, **local validation** means the holdout or cross-validation arranged within development data. **External evaluation** uses a separately supplied or collected dataset, such as a competition evaluation set or an independently collected benchmark. These names describe where the evaluation data come from. Their validation or test role depends on their use: scores that guide development are validation feedback; final testing assesses the selected procedure after those choices are complete.

Use this reference when the evaluations favor different models, local improvements do not appear externally, or the score gap changes expected performance. Establish which evaluation represents intended use. Report evaluations of a different population or prediction task separately, and keep model selection tied to the intended task.

## Establish comparable results

Use the same metric and scoring rules for both evaluations. If the external rules have not been checked, confirm the [calculation, aggregation, weights](../../SKILL.md#define-the-answers-and-scores), and included records against the evaluator or its documentation. For incomplete labels, follow its treatment of unknown answers. Resolve scoring mismatches and recompute affected scores before interpreting disagreement. [Scoring exclusions][incomplete-labels]

Reuse completed experiments with both local and external results, including unsuccessful changes. Record each configuration's change from its reference, both scores, and the training and prediction procedure used for each evaluation. Keep each evaluation's records, scoring, and local fold assignments fixed across comparisons. Keep training, refitting, and prediction choices outside the intended experiment change fixed too.

When several experiments are available, plot local against external scores and label each point by model or change. Use these records to answer the two questions below.

## Identify what disagrees

### Absolute scores across datasets

For each configuration, record how much its local and external scores differ and which is higher. If this gap affects the estimate of performance in actual use, investigate why the procedure makes different errors through the [transfer checks](#check-why-the-local-result-may-not-transfer) below. Base the performance estimate on the evaluation that represents actual use. [Validation and external score differences][lyft-comparison]

### Candidate gains and model rankings

Compare each candidate with its reference within local validation, then within external evaluation. Record whether each change improved, worsened, or left performance unchanged. Check agreement for the models still under consideration separately from earlier experiments: agreement across large improvements does not resolve the order of close finalists. [Cross-experiment validation checks][lyft-validation]

If both evaluations favor the same changes and current models, continue using local validation for those selection decisions. Their absolute scores can differ while this ordering remains useful. When external feedback is available for development, check it after consequential model or prediction changes.

When disagreement concerns one type of change, investigate the information or prediction step it affects. When several different changes improve only local results, look for a shared dependence, such as the same features or their association with the target. Use the following checks to develop that explanation.

## Check why the local result may not transfer

Start from the known local gain or error pattern. If its source is also unclear and that uncertainty prevents choosing a useful check, read [result explanation](explain-result-changes.md). Otherwise, use its known or proposed basis to select the relevant dataset and procedure comparisons below.

### Check the information and relationships needed for the local result

Use collection records and accessible data for these checks. External inputs without labels permit input comparisons, but not external error analysis. If the reported score uses an undisclosed subset of an external file, request its sampling description when needed to interpret the disagreement; whole-file statistics do not establish that subset's composition.

**Availability and quality of the relevant information.** Compare how the two datasets collected the measurements, content, or history implicated in the local result. Measure the relevant missing-value rates, category frequencies, numeric ranges and quantiles, observation lengths, or input quality. Compare the source and period proportions relevant to the suspected difference. Check training overlap, repeated or derived records, and available history against what actual prediction permits. If local evaluation includes objects known from training but external evaluation concerns unseen objects, information specific to those known objects may support only the local result. [Data inspection in competition practice][tabular-validation], [Comparing dataset statistics][data-validation]

**Whether the representation still captures that information.** Inspect original and processed inputs to determine whether differences in format, resolution, content, or recording change what the same preprocessing and feature extractor preserve. [Representation learning][representation-learning]

**Whether the feature–target relationship still holds.** An association that supports local predictions can weaken or reverse externally even when the features remain available. Where labels are available, compare class or event proportions and outcomes for similar relevant feature values or patterns. Check outcome definitions, rating instructions, and follow-up durations too: they can change the expected answer. If target definitions differ, select models for the definition required in use and report the other target separately. [Shortcut learning][shortcuts], [Data-source and rating differences][essay-validation]

If both input datasets are accessible and these comparisons do not locate a difference suggested by collection records or model results, use [adversarial validation](#locate-input-differences-with-adversarial-validation). Check whether the identified differences explain performance through the subgroup comparisons below.

### Differences in training and prediction procedures

When external evaluation uses models refitted on all development data, each model has more training examples than it had in each local cross-validation fold. The candidate and reference may benefit differently from this increase, changing their performance difference. Check the recorded training sizes when investigating the disagreement. If distinguishing this effect from other changes is needed to explain the disagreement or choose the next action, use [training-condition comparison](training-conditions.md#check-the-training-conditions).

If the evaluation pipelines differ, compare processed inputs and final predictions for shared accessible examples using the same fitted model. This isolates processing differences from dataset differences. Correct unintended preprocessing or output-conversion changes and recompute affected predictions. [Prediction consistency][prediction-consistency]

## Check whether the differences explain the evaluation results

### Compare the affected subgroups

Use the identified input characteristics to define the affected subgroups consistently across both datasets. Compare candidate and reference on the same local validation records within those subgroups, then compare subgroup proportions across datasets. For an absolute-score investigation of one model, examine its subgroup performance. Use [subgroup checks](../metrics-and-subgroups/subgroup-checks.md) if those reports are missing.

Changed subgroup proportions alter how much the overall result reflects each strength or weakness. A candidate that improves when a field is present but worsens when it is missing can lose its overall advantage where missing values are more common. Check whether local subgroup results and the measured proportions support the direction of the external result. Preserve the metric's aggregation; subgroup scores do not always combine by simple averaging.

With external labels, also compare performance within corresponding external subgroups. If the candidate loses its advantage within a subgroup, inspect its inputs and predictions using the proposed mechanism. That subgroup's proportion in the whole dataset does not explain a reversal within it. Changes in proportions and within-group performance can occur together. Revise explanations that the results contradict. With external totals alone, treat local subgroup findings as a possible explanation and use the [decision below](#decide-what-to-change-or-test-next) to determine whether further evidence is needed. [Subgroup comparisons][data-analysis]

### Check whether limited external samples could explain the disagreement

When external evaluation contains few independent objects or few relevant events, a small number of errors can account for a local/external score gap or reverse close model rankings. Check the reported counts when this could explain the disagreement. [Small public evaluation sets][small-public] If reports leave the supporting cases unclear and labels and predictions are available, use [prediction comparison](prediction-comparison.md) within that evaluation. With hidden external labels, request missing counts or sampling information; the total alone does not identify the affected errors.

## Decide what to change or test next

If local validation omits or misrepresents required sources, periods, or object relationships, revise the affected part through [evaluation coverage](../validation-plan/test-allocation-and-coverage.md#check-the-resulting-evaluation), [group separation](../groups-time-and-unseen-entities/multiple-groups.md), or [time windows](../groups-time-and-unseen-entities/time-windows.md). Obtain required cases missing from local data. Closer agreement with external scores alone does not justify changing validation. When the evaluation represents actual use and exposes a model weakness, retain it and use [improvement-target selection](choose-improvement-target.md) to choose the problem to address.

After revising validation, compare the reference and the candidate configurations involved in the disagreement under the revised procedure. Identify which gains and regressions from the original local validation persist, disappear, or reverse. Keep the revised procedure fixed for subsequent experiments.

Report the explanation supported by the investigation, which evaluation represents intended use, and any missing data, evaluator detail, or comparison. Use [candidate assessment](assess-improvements.md#assess-a-candidate-change) when these findings must determine whether to retain a candidate or invest further in resolving its advantage.

For a new model or prediction experiment aimed at resolving the remaining disagreement, record local and external results for the same change and return to [candidate gains and model rankings](#candidate-gains-and-model-rankings). Use external feedback only when it is available for development. Changes prompted by final test results return to development; follow the [data-use requirements for final assessment](../../SKILL.md#keep-final-assessment-independent) for the revised procedure.

## Locate input differences with adversarial validation

**Adversarial validation** trains a classifier to distinguish local from external records, using dataset origin as its binary label. It can detect combinations of features that individual distribution comparisons miss. This classifier diagnoses input differences; it does not predict the original task's outcome. Exclude task labels and fields created solely to identify the two files, such as export filenames or a dataset-origin column. [Industrial adversarial validation][adversarial-validation]

For tabular data, start with the fields supplied to the task model. For text, images, or sequences, use the relevant measurements below. Add features according to the data format and collection findings. These measurements can expose differences hidden by imputation, resizing, or other processing. They are inputs to the diagnostic classifier and do not automatically become inputs to the task model. Compute each feature with the same definition for both datasets.

| Available data or suspected difference | Diagnostic features and their purpose |
| --- | --- |
| Missing fields or different missing-value codes | Calculate a missing-value indicator for each affected field before imputation. When records can lack several fields, also count missing fields over the same field list. Preserve distinct codes when they mean different things, such as not measured and not applicable. These features expose differences in what was collected. [Missing-value indicators][missing-indicators] |
| Different categories, value ranges, or input formats | Where the task model uses a fixed training vocabulary, flag categories absent from it. Where input requirements define valid ranges or formats, flag values outside those ranges or failures to parse the required format. Apply the same rules to both datasets. These flags locate differences in input coverage or processing. [Data domains and validation rules][data-schema] |
| Text inputs | Use character or token count, language, and relevant punctuation or special-character proportions. Use the same tokenizer when counting tokens. These features expose differences in length, language mix, and formatting. [Text properties][text-properties] |
| Image inputs | Use original width, height or aspect ratio, brightness, and contrast. Measure original dimensions before resizing. These features help locate acquisition and processing differences. [Image properties][image-properties] |
| Histories or sequences containing different amounts of information | Use the number of elements or available measurements and, for timestamped histories, the elapsed duration. Calculate them over the history available at prediction time. These features expose different observation lengths or truncation rules. [Sequence diagnostics][sequence-diagnostics] |
| Recorded collection metadata | Use consistently recorded source, collection period, device, or processing version to investigate how inputs were obtained. If a field already identifies the dataset directly, handle it as described below before investigating other differences. [Collection metadata][image-properties] |

For tabular inputs or these numerical and categorical measurements, start with a random forest using default parameters and a fixed random seed, without routine hyperparameter search. It can detect nonlinear differences and combinations of features. Reserve records from both datasets for diagnostic evaluation, keeping related records together. Fit any new learned preprocessing only on the classifier's fitting records. [Random forest][random-forest]

Evaluate on the reserved records with the area under the receiver operating characteristic curve (AUROC): 0.5 is chance ordering and 1 is perfect separation. As a practical starting point, use AUROC above 0.6 to prioritize feature investigation below. At 0.6 or below, follow existing evidence of collection, processing, or task-performance differences to inspect the corresponding fields and records; this score does not establish that the datasets are alike.

For feature investigation, use **permutation importance** on the diagnostic evaluation records: shuffle one feature's values and measure the decrease in AUROC without refitting. Prefer this to the forest's built-in impurity importance, which can favor features with many distinct values. Start with the features causing the largest decreases. Compare their actual distributions and inspect records the classifier confidently assigns to each origin. Examine strongly related features together because one can substitute for another and reduce its measured importance. [Permutation importance][permutation-importance]

If a genuine source or date field directly reveals dataset origin, record that known difference. To investigate additional differences, exclude that field and equivalent origin-revealing fields from the diagnostic classifier and repeat the comparison. Keep the known source or date difference in the investigation of task performance.

If simple properties do not capture a suspected difference in image or text content, use embeddings from the same fixed encoder and preprocessing for both datasets. Embeddings are numerical representations of those inputs. Inspect the original records that the classifier separates; individual embedding dimensions do not directly identify a collection or content problem. [Representations for distribution checks][drift-representations]

Use the identified features and records in the [subgroup comparisons](#compare-the-affected-subgroups) to check whether they explain the task-model results. Deleting distinguishing features or selecting validation records merely to make dataset origin harder to predict can remove useful information or required populations. [Adversarial-validation outcomes][adversarial-validation]

[lyft-comparison]: https://gdude.de/blog/2021-02-05/Kaggle-Lyft-solution
[essay-validation]: https://www.kaggle.com/competitions/learning-agency-lab-automated-essay-scoring-2/writeups/flg-1st-place-solution-trust-cv-and-lb-a-bit
[incomplete-labels]: https://www.kaggle.com/competitions/make-data-count-finding-data-references/writeups/1st-place-solution
[tabular-validation]: https://developer.nvidia.com/blog/the-kaggle-grandmasters-playbook-7-battle-tested-modeling-techniques-for-tabular-data/
[data-validation]: https://www.tensorflow.org/tfx/data_validation/get_started#checking_data_skew_and_drift
[adversarial-validation]: https://arxiv.org/html/2004.03045
[random-forest]: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
[missing-indicators]: https://scikit-learn.org/stable/modules/generated/sklearn.impute.MissingIndicator.html
[data-schema]: https://www.tensorflow.org/tfx/data_validation/get_started#inferring_a_schema_over_the_data
[text-properties]: https://docs.deepchecks.com/stable/nlp/usage_guides/nlp_properties.html
[image-properties]: https://docs.deepchecks.com/stable/vision/usage_guides/vision_properties.html
[sequence-diagnostics]: https://sigir-ecom.github.io/ecom21DCPapers/paper3.pdf
[permutation-importance]: https://scikit-learn.org/stable/modules/permutation_importance.html
[drift-representations]: https://docs.seldon.ai/alibi-detect/cd#input-preprocessing
[lyft-validation]: https://www.kaggle.com/competitions/lyft-motion-prediction-autonomous-vehicles/writeups/nipd-1st-place-solution-l5kit-speedup
[small-public]: https://arxiv.org/html/2010.05351#S2
[prediction-consistency]: https://developers.google.com/machine-learning/guides/rules-of-ml#rule_37_measure_trainingserving_skew
[data-analysis]: https://developers.google.com/machine-learning/guides/good-data-analysis
[representation-learning]: https://arxiv.org/abs/1206.5538
[shortcuts]: https://arxiv.org/abs/2004.07780
