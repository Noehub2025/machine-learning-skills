# Examine the Amount and Distribution of Learning Data

Determine what the available data supplies for learning the required task. Use quantities and comparisons to explain the recorded variation, the conditions in which required results occur, and what the total size does not reveal. Recorded results are the outcomes, judgments, or reference answers associated with the supplied inputs. The conclusion should clarify the learning material available, not only list its statistics.

Start from the task requirement or the caller's question. Establish what a comparison would clarify about the available data, using the known meanings of inputs, results, and their correspondence. A new inquiry can begin with an inexpensive overview of quantities, known results, and recorded conditions; use any resulting concentration or difference to select a focused comparison. A known modeling method is not a prerequisite. Specify the dataset or subset under review, and reuse adequate findings. [Task-directed analysis][analysis]

## Establish what each count represents

Use the established data definitions to state what each count measures. When complete inputs contain several parts or recorded results, report input counts and part or result counts separately. When observations are paired or compared, report the number of recorded pairs or comparisons and the number of distinct inputs involved. Read these quantities together to establish whether the supplied volume comes from many inputs, detailed results within a few inputs, or many recorded relationships among them. These provide different material for the task even when a record total is similar. [Recorded preferences][preferences], [Queries and relevance judgments][retrieval]

For histories or sequences, distinguish the number of sequences from the number of recorded steps or transitions between steps. Count recorded transitions even when the history ends before the process is complete. Report complete-history counts separately if the proposed use requires the full process. [Learning from recorded trajectory segments][interaction-data]

When counting recorded results, distinguish a confirmed empty or no-match result from a result that was not assessed. Include the former when it is a valid task response, and report unassessed inputs or parts separately. Use [known-result guidance](../supervision/completeness-and-reliability.md#determine-which-results-are-known) only if the recording rules leave this distinction unclear.

When file or record sizes vary, report both their number and the amount of content they contain. For text, report document count, total token count, and document lengths, using a stated tokenizer. For recordings, use recording count, total duration, and individual durations. These quantities distinguish many records from a large amount of content concentrated in a few records. Select the size measure that describes the supplied content. [Corpus composition and document lengths][corpus]

For sampled, generated, or filtered data, identify the saved output being counted and the procedure that produced it. State whether reported counts describe the source data or that output. If the analysis uses only a sample of the supplied data, state how it was selected and whether its proportions can describe the full dataset. An occurrence confirms that a condition is present; finding none in a limited sample leaves its dataset-wide presence unresolved.

## Distinguish more observations from more situations

When several records belong to one input, object, or context, determine whether their number reflects repeated observation or the task-relevant variation being investigated. Group records by the existing identifier relevant to the question. Count records per identifier and distinct identifiers. Start with the median and largest record count per identifier, and divide the largest count by the total record count. These quantities locate concentration; the recorded differences determine what those records add.

Compare the task-relevant states, views, times, or other recorded properties within the identifiers. Records concentrated in the same state mainly document repeated observations of that state; records spanning different states supply the corresponding within-object variation. For the variation under review, count the objects whose records include the states, views, or other observations needed for that comparison. Keep this count separate from the total number of objects. Explain whether the task-relevant variation is recorded within the same objects, across different objects, or both. For a task within one graph or continuing system, use its relevant entities, links, or recorded states; count different graphs or systems when the task also needs differences between them. [Instances and images][structured-data], [Graph prediction units][graphs]

When several supplied records come from the same original item, report the counts of originals and supplied versions separately. Reuse existing links to the originals and descriptions of the transformations. State which properties change across versions and which remain tied to the same original. This identifies what the additional versions contain without repeating duplicate detection or processing. [Original images and derived views][unlabeled-images]

## Examine the input and result differences relevant to the task

Use the distinctions the task requires the model to make and the input variation it must handle to select a comparison. Explain what that comparison will establish about the learning material. Use existing domain and method findings where they explain why a difference matters. Obtain the required properties from established labels, metadata, supplied structure, or inexpensive calculations on the content. If a distinction would need new labels or a fitted model, identify the comparison that remains unavailable.

For input variation, select the categories, measured values, or structural properties that describe the task-relevant difference. When prediction uses several parts together, include their order, connections, geometric arrangement, or hierarchy as needed. Calculate a relationship's properties from the participants recorded together, retaining their roles and context. For distance between linked parts, select the actual pairs from the supplied links and calculate one distance per link. This describes which connections the data supplies, beyond the number of parts. Reuse established mappings and coordinate meanings. [Graph sizes and connections][graph-structure], [Recorded relation properties][relation-statistics]

Examine recorded results according to what the model must produce. For several items or a structured answer, summarize item counts, attributes, or relationships within each complete result. Category totals describe individual items; counts per input and properties such as overlap or nesting describe the complete answers available for learning. Use the result definition to select the applicable properties. [Parts and complete results][structured-data]

When the question concerns results under different input conditions, group the inputs by that condition and compare their associated results using the established correspondence. For result categories, compare counts alongside within-group proportions: a result can have a lower proportion in a larger group while having more recorded occurrences. Use counts to compare the available occurrences and proportions to describe their balance within groups. For each result under review, also count the distinct inputs or objects that supply it within the same group. This distinguishes many occurrences within a few inputs from occurrences across many. For a numerical result property, compare its distribution within the selected groups.

Use the group findings to qualify the overall result coverage. If one condition supplies most occurrences, use the other groups' result counts and input or object coverage to establish what was recorded under those conditions. When each required condition contains the results under review, state that coverage. If results were not assessed under a condition, its coverage remains unknown.

When the task identifies a particular combination to examine, specify the input attributes, result parts, or recorded relationships that define it. Count occurrences that satisfy that definition, alongside occurrences of the individual attributes or parts. Explain whether the data records them separately, in the required combination, or both. Examine only combinations relevant to the current question. [Components and combinations][compositional-data]

Use [counts and proportions](#calculate-counts-and-proportions-for-the-selected-comparison) for the selected categories or conditions. Read [numerical distributions](numerical-distributions.md) when the question concerns how target values, input sizes, result counts, or measured relationships are distributed and existing summaries do not answer it. Supply the selected property, what each value describes, and any grouping or correspondence established above. A comparison can need both methods.

## Calculate counts and proportions for the selected comparison

Reuse adequate counts or calculate them for the categories and groups already selected. Use the established counting unit: inputs, parts, results, or recorded comparisons. Report counts alongside proportions, and show unknown category or group membership separately. [Distribution summaries][facets]

Choose the calculation that answers the question:

- **Share of results or parts in a category:** divide the category count by all results or parts whose category is known for the target under review.
- **Share of inputs containing a result:** count each input containing that result once, then divide by all inputs assessed for that result.
- **Mean number of results per input:** divide the result count by the number of inputs assessed for that result.

Leave a proportion or mean undefined when its denominator is zero. [Ratios and denominators][analysis]

For a calculation within a selected group, use only that group's records in the numerator and denominator. To calculate the group's share of the dataset, divide its count by the dataset total in the same counting unit. Keep counting units and result definitions consistent across groups. Check whether groups overlap before adding their counts.

## Answer the data question

Answer the original question with the conclusions reached in the relevant comparisons. Include any established restriction in the conclusion it limits, with the supporting evidence. Return that answer to [the combined modeling judgment](../../SKILL.md#return-and-save-the-data-conclusion), or to the inquiry that requested it.

If a missing comparison would change the answer, complete that comparison or state which unavailable information prevents it. Otherwise, finish. Read [gaps between available data and intended use](learning-support.md) when these findings leave a coverage, distribution, or relationship difference to interpret against the task requirements. Reuse the statistics to identify the concrete modeling or evaluation challenge.

[preferences]: https://github.com/anthropics/hh-rlhf#human-preference-data-about-helpfulness-and-harmlessness
[retrieval]: https://github.com/microsoft/msmarco/blob/master/Datasets.md
[interaction-data]: https://bair.berkeley.edu/blog/2020/06/25/D4RL/
[corpus]: https://arxiv.org/html/2101.00027
[structured-data]: https://arxiv.org/html/1405.0312v3#S5
[graphs]: https://ogb.stanford.edu/docs/dataset_overview/
[graph-structure]: https://ogb.stanford.edu/docs/graphprop/
[relation-statistics]: https://universaldependencies.org/treebanks/en_ewt/en_ewt-dep-obj.html
[compositional-data]: https://arxiv.org/abs/1912.09713
[unlabeled-images]: https://arxiv.org/html/2304.07193v2#S3
[analysis]: https://developers.google.com/machine-learning/guides/good-data-analysis
[facets]: https://research.google/blog/facets-an-open-source-visualization-tool-for-machine-learning-training-data/
