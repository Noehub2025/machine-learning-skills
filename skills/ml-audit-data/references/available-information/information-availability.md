# Distinguish Training Materials From Prediction Inputs

Establish what information the task provides for training and for an actual prediction, and which differences constrain a proposed use. Reuse established data meanings, supervision findings, source mappings, missingness summaries, and access conditions. If those findings answer the current question, return them directly; otherwise investigate only the missing or changed part.

## Establish what an actual prediction receives

Use the task specification, input description, or existing interface definition to identify the content, history, and associated records supplied for a prediction. State whether the finding comes from an agreed delivery requirement or records of actual predictions.

When a proposed input requires retrieval, a service, or an earlier computation, identify the producing operation and its required inputs. Establish whether those inputs are supplied under the task's use conditions, together with access, delay, or cost limits that affect availability. An intermediate value known in training may need to be estimated by an earlier component during prediction. Keep the recorded training value, a saved estimate, and a proposed future estimate distinct. Return an unimplemented or unspecified dependency to the method owner; audit does not train that component or establish its prediction accuracy.

When later predictions use earlier observations or feedback, establish which past records are available for the current prediction. Identify when this history begins and what starts a new history, such as a new session. If the data-delivery description leaves the included records unclear, inspect available saved prediction inputs or history records. [Recorded prediction inputs][serving]

Use the [timing and version checks](#resolve-timing-and-version-questions-when-needed) when arrival or revision leaves unclear which information a defined input supplies.

## Identify material available only during training

Compare the training materials with the prediction inputs established above. Identify additional measurements, explanations, associated content, or existing model outputs that training can obtain but prediction will not receive. These can support learning without becoming prediction inputs. [Learning using privileged information][privileged]

For these additional materials, establish which training cases can use them and under what access conditions. Carry forward a source's confirmed conditions; check only those that differ for training or remain unresolved. Use [data interpretation](measurement-representations.md) for a missing definition or [correspondence](correspondence.md) for a missing sample mapping.

When training material depends on an existing generator, selection rule, or feedback process, use its description and available records to identify the required inputs and what it supplies. Distinguish recorded outputs from material a proposed procedure would generate or request. The audit need not run generation or collect feedback to establish these dependencies. A changed procedure reopens only the affected availability question. [Data obtained during learning][adaptive-data]

## Resolve timing and version questions when needed

Use this section for a defined input when delayed delivery, later corrections, or accumulating observations leave unclear what can be obtained at the required prediction or training update time. Reuse existing timestamp meanings, correspondence, and availability findings. If they already answer the question, return that finding without further historical investigation.

For the affected source, compare the required time with documented delivery or release times and retained versions. Distinguish the time an observation describes from when its value became obtainable. For an accumulated value, establish the last observation included. For a corrected value, identify the earlier version if retained; otherwise report which historical input cannot be established. A forecast or schedule can describe a future period while already being available: use its issue time to identify the applicable version. [Historical retrieval and corrected values][history], [Known future inputs][future-inputs]

For retrospectively computed material, use its existing definition and producing records to distinguish the computation date from the information it used. Establish whether later observations, revised values, or later-fitted transformations contributed. These dependencies let validation judge historical use without requiring the audit to reconstruct the input.

Return the established availability or version, its evidence, and any missing record that prevents the requested judgment to the [current information question](../../SKILL.md#return-and-save-the-data-conclusion). For unfinished outcomes used as labels or feedback, use the [supervision completion guidance](../../SKILL.md#establish-the-available-supervision).

## Return the constraints on the proposed use

Return the findings that answer the [original information question](../../SKILL.md#return-and-save-the-data-conclusion), their evidence, and any unresolved dependency affecting the proposed use. Model design chooses learning roles and input methods; validation determines permitted information use. Send a confirmed delivery discrepancy and its evidence to the processing owner for diagnosis or repair. Finish when the requested data question is answered or a specific missing fact prevents that answer.

[privileged]: https://www.jmlr.org/papers/v16/vapnik15b.html
[adaptive-data]: https://proceedings.mlr.press/v15/ross11a.html
[history]: https://docs.feast.dev/getting-started/concepts/point-in-time-joins
[future-inputs]: https://arxiv.org/abs/1912.09363
[serving]: https://developers.google.com/machine-learning/guides/rules-of-ml#training-serving_skew
