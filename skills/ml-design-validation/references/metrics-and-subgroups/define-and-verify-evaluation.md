# Define and Verify the Evaluation

Use this guidance when defining scored answers, resolving incomplete reference information, establishing or changing an evaluator, or resolving an incomplete score calculation. Return the answer definition, observable outcomes, and verified scoring procedure to metric selection or the result comparison.

## Define the final result and its errors

Identify what constitutes one answer for the task. Trace the actual model inputs, the representation it predicts, and the conversion into that answer. Distinguish attributes the model must infer from identifiers, offsets, units, and other metadata supplied for reconstruction outside the model. Verify that these operations can identify the intended result without consulting evaluation labels.

When predicting within a cropped or chunked input, establish whether positions refer to that part or the original item. A model that receives only the part cannot determine an arbitrary original-item offset; it can predict local positions that reconstruction converts using the stored offset. Likewise, a returned value or name alone may not identify which repeated occurrence it refers to. Resolve missing correspondence through available metadata or an explicit output representation before scoring. If it requires changing learned targets or trainable components, plan new fitting; changing conversion alone is sufficient only when existing outputs contain the needed information.

Apply the processing used in practice: decode scores, extract items from labels, combine predictions for an object's parts, or convert units as required. Score the resulting answer; averaging component scores does not evaluate it. [Evaluation pitfalls](https://www.nature.com/articles/s41592-023-02150-0)

Specify the attributes and relationships that must be correct together, such as type, position, extent, or order. Score parts separately when independently useful or to locate errors. For complete-answer success, measure the fraction satisfying every required condition, including limits on extra items.

Align fixed targets by input identifier and target name. If item counts or ordering leave correspondence unclear, read [item matching](item-matching.md); image detection uses [object matching](spatial-scores.md#match-detected-objects).

Retain failures to return a required answer. Apply the failure penalty, or report failure frequency alongside a score limited to valid outputs. A failed output is not a correct empty answer.

## Establish what can be evaluated

For reference-based evaluation, identify the comparison data: observed outcomes, measured values, labels, or accepted answers. Check that they describe the required object, outcome, units, and observation period.

Check how records were collected before interpreting an omission. A missing record supports absence only when collection is complete for that target and period. Otherwise, distinguish information not collected from outcomes not yet known. For incomplete item labels, preserve the matching and exclusion rules. [Partial-label evaluation](https://storage.googleapis.com/openimages/web/evaluation.html)

Determine whether disagreement establishes an error. For measured values or labels, specify the error definition and tolerance. Reference answers may omit valid alternatives: define accepted equivalences or use multiple references. If correctness remains unknown, obtain judgments or report reference agreement without treating every nonmatch as wrong.

Before extending a score based on known outcomes to the intended population, check how excluded cases differ. Report evaluated cases and components, and requirements lacking evidence. For partly observed event outcomes, use [event-time guidance](time-to-event.md).

## Verify and preserve the evaluator

Use identical answer definitions and reference data across candidates. Tune conversion settings on designated tuning data. Freeze the evaluator before independent evaluation; never use evaluation answers to repair predictions.

Check class order and positive class. Test correct, incorrect, and empty cases, including score direction and normalization. Save the evaluator with weights, subgroup definitions, conversion, and matching rules. Recompute candidates after rule changes.

## Calculate and report the requested results

Run the established evaluator on the available predictions. Report the completed values with the counts, denominators, or weights needed to interpret them. Preserve the output used for the report, and check that fractions, percentages, rounding, and metric names agree with it. A successful tool exit does not establish that all requested scores were calculated.

If the evaluator is unavailable, use a verified equivalent implementation or calculate a small fixture directly from the established rules. When missing rules or artifacts prevent a score, report the supported results and identify the specific missing input. Do not present an unfinished calculation as a completed result. Resolving missing correspondence must not use reference answers to repair predictions.
