# Establish What the Recorded Feedback Describes

Use the section needed to interpret recorded supervision or relate it to the final or proposed learning target. Start from the task definition and data descriptions. Reuse established findings; investigate missing or changed information that affects the modeling question.

For generated or selected material, identify the producing procedure, version or configuration, and execution stage. Limit the findings to records produced under the conditions inspected.

## Identify how labels and feedback were defined

Read the instructions or recording rule that define the label. Establish what was measured or judged, which object, event, or part it describes, and what its values mean. Include units, category boundaries, and observation periods needed for interpretation. [Label definitions and proxies][labels]

Establish how the recorded result was determined: the measurement, assessment, or observed behavior used, and any rule combining several observations. Reuse documented limits that affect interpretation, such as measurement resolution, detection limits, or the criteria used to accept an answer. A completed measurement or assessment can still give an inaccurate or incomplete description of the required result. Where the project uses terms such as **gold standard** or **silver standard**, record the procedures those names denote and their documented limits. The names alone do not establish error rates or training weights. [Measurement bias][measurement-bias], [Reference procedures][reference-procedures]

When labels have been recoded, aggregated, or joined to other records and their meaning or correspondence is unclear, trace the source values through the processing rule. Check which source categories map to each code, which records contribute to an aggregate and what it represents, or which identifiers connect a label to its object or part. Compare the stored result with what the rule specifies. If they differ, report the affected records and processing step. If the rule is unavailable, state what cannot be verified. This checks how supplied labels were processed; it does not judge whether the original labels are correct.

For human judgments, record the question, instructions, and information available to raters. Identify the part they were asked to judge separately from surrounding content provided as context. The label applies to the judged part; the context explains what information the rater could use. Record both so model design can assess whether training needs that context. [HMS dataset instructions][hms]

For numerical labels, distinguish measurements, ratings, aggregated judgments, and model estimates. An **ordinal rating** specifies order but does not establish equal distances between grades. For a proportion of rater votes, retain the counts and aggregation rule. A model confidence score is that model's estimate, not an observed outcome. If a measurement was thresholded or capped, record the bound it establishes instead of treating the stored value as an exact measurement. These distinctions affect how labels can be used in a training objective.

A reference answer can supply one acceptable output without listing all valid outputs. For preference data, preserve the compared outputs, their common input or context, and the judgment criterion. The label records which output was preferred in that comparison; it does not provide an absolute quality score for either output. [Ouyang et al., 2022][preferences]

When a proposed learning method needs feedback from an existing assessment procedure, establish which inputs it accepts and what its output measures. When learning requires feedback about parts of that result, use [the target comparison](#relate-labels-and-feedback-to-the-learning-target) to determine what the assessment establishes about them. Distinguish retained outputs from those requiring new calls, and report documented access or cost limits that affect the proposed use. [Assessment through a computable objective][objective-feedback]

If two interpretations remain possible, inspect records that could distinguish them, together with the original values and processing rules. An unclear category boundary calls for records at that boundary. If the records do not resolve the definition, request the missing rule rather than inspect more unrelated examples.

## Relate labels and feedback to the learning target

For a new task without a proposed method, explain what the recorded supervision establishes about the required prediction. This does not select a direct prediction method. When a method proposes another learning target, identify what that target describes and which operation uses it. Reuse the label's established meaning; read [definitions](#identify-how-labels-and-feedback-were-defined) first if its meaning is unresolved.

Determine whether the recorded label gives the required outcome for the object or part being learned about and the required observation period. Where it does not, state what information it supplies and what is missing. A **proxy label** records a related property used to approximate the target. Preserve a justified proxy use and its documented limits; predicting the proxy does not by itself establish performance on the target. [Direct and proxy labels][labels]

When a label or assessment result describes a group or whole item but training uses its parts, determine which part-level conclusions follow from its definition and known constraints. Presence somewhere in an item does not identify which parts are positive. A property confirmed for every member can apply to each member; a group total without further constraints does not identify individual contributions. Report which part-level results are established and which remain unknown. [Recording and crop supervision][birdclef]

When a proposed target is not directly recorded, inspect the construction rule supplied by the method. Establish which source values and relationships it needs, whether those are available, and which records meet its requirements. Distinguish targets already constructed from targets the specified procedure could construct. Check a relevant data detail when it prevents that judgment; generating the training targets is the construction owner's work.

A complete result can support a defined representation or sequence of decisions without recording it explicitly. The construction determines what supervision follows from that result; it need not recover a uniquely observed internal process. If the construction remains unspecified or needs unavailable information, return that dependency to method design. The lack of direct intermediate labels alone does not rule out the proposal or justify starting a relabeling exercise. [Structured results and intermediate decisions][structured-supervision]

Before pooling labels from different sources or procedures, distinguish differences in target definition from differences in how that target was measured or judged. Different codes for the same category can be mapped to a common code; different criteria or observation periods require separate interpretation. Measurements of the same quantity can remain useful with different precision or documented bias. Report the shared target and the limits attached to each procedure, using existing calibration or assessment findings. A difference in procedure alone neither establishes bias nor makes the labels unusable. [Operational annotation rules][rsna], [Measurement bias][measurement-bias]

Return the recorded meaning, its relationship to the stated target, and unresolved data requirements to [the supervision conclusion](../../SKILL.md#return-and-save-the-data-conclusion). Use the supervision routes in the skill entry when it remains unclear which cases supply that feedback.

[labels]: https://developers.google.com/machine-learning/crash-course/overfitting/labels
[hms]: https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification/data
[birdclef]: https://www.kaggle.com/competitions/birdclef-2024/writeups/nvbird-3rd-solution
[preferences]: https://cdn.openai.com/papers/Training_language_models_to_follow_instructions_with_human_feedback.pdf
[rsna]: https://www.kaggle.com/c/rsna-pneumonia-detection-challenge/discussion/64723
[structured-supervision]: https://aclanthology.org/Q13-1033/
[objective-feedback]: https://arxiv.org/abs/1611.09940
[measurement-bias]: https://www.itl.nist.gov/div898/handbook/mpc/section4/mpc45.htm
[reference-procedures]: https://www.fda.gov/regulatory-information/search-fda-guidance-documents/statistical-guidance-reporting-results-studies-evaluating-diagnostic-tests-guidance-industry-and-fda
