# Investigate and Repair Information Leakage

Use this guidance when a result suggests prohibited information was used, or the source and prior use of an existing feature table, model, or score are unclear. Check actual computations against the assigned data uses; preserve valid results while correcting operations that violate those uses.

## Investigate unexpectedly good results

Treat the following observations as reasons to investigate. First verify the metric calculation, the records scored, and the alignment between predictions and labels.

| Warning sign | First check |
| --- | --- |
| Performance greatly exceeds a trusted baseline on the same evaluation records, or approaches perfection despite known ambiguity in the inputs. | Inspect input definitions and feature-generation code for the current record's label, statistics calculated from evaluation labels, or information produced after prediction. Compare the original-sample identifiers across training and evaluation. Trace cropped, augmented, or otherwise derived samples to their originals to identify copies placed in both sets. [Information available at prediction][prediction-information] |
| A record number, filename, processing status, or missing-value count predicts the target surprisingly well. | Read the field-generation code or collection records. Determine whether the value or missingness was observable at prediction time, or resulted from the later outcome. [Leakage detection][leakage] |
| A feature table, join, or reused model produces an unexpectedly large gain while the evaluation records and metric remain unchanged. | Compare the changed data-processing code with the previous version, including source tables and join filters. For a reused model, inspect its training-data documentation. Determine whether the change introduced evaluation labels, records excluded from fitting, or information available only after prediction. |

Use these signs to decide where to begin the information checks below. Confirm a problem by identifying information that the operation used but the evaluation plan excludes. Apply the same checks when scores appear ordinary.

## Follow information from its source to the prediction

Inspect project computations, including saved feature tables, fitted transformations, models fitted on project data, and generated labels. Identify their source records, any labels used, and when the information became available. Trace the computations that produced saved results too.

Read the applicable computation guidance in [information-use checks](../../SKILL.md#check-information-used-by-computations). Return the permitted and actual information uses to the investigation that requested them.

## Repair the computation and its dependent results

After confirming which operation used prohibited information, correct its inputs or fitting scope. Recompute affected features and retrain models whose fitting depended on the invalid results. Do not reuse affected feature selections, checkpoints, or saved predictions.

Repeat the affected development comparison with the corrected procedure and the established evaluation assignments. Keep the earlier scores marked as invalid for that comparison.

Record the repaired operation, its permitted inputs, and the regenerated results in the project's existing format.

Return the corrected comparisons and any remaining limitation to the original task. An investigation can finish with an explanation; it does not require a model-adoption decision.

[leakage]: https://www.cs.umb.edu/~ding/history/470_670_fall_2011/papers/cs670_Tran_PreferredPaper_LeakingInDataMining.pdf
[prediction-information]: https://developers.google.com/machine-learning/crash-course/production-ml-systems/monitoring#check-for-training-serving-skew
