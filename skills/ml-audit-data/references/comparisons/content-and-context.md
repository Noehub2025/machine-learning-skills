# Compare Content With the Context Needed to Interpret It

Use this reference when a stated data question concerns a difference inside complete content, across a history, or among connected parts. The observation meanings and correspondences should already be established. The result describes the observed contrast and its modeling implication; it need not recover every pattern that a learned model could use.

## Select content for the unresolved contrast

State the distinction to examine and what the compared records would show. Select records from the relevant outcomes or conditions. If the question concerns input variation with an unchanged required result, use that known result to select the comparison. Without such results, restrict the finding to the recorded input property. Reuse adequate examples or computed summaries.

Keep the content needed to interpret each selected part: its complete input, associated reference result when available, and relevant linked observations. A local span, region, or component can have a different meaning when its surrounding content or role changes. Identify the differences in those records that answer the question, rather than describing each file generally. [Connecting summaries to records][analysis]

For a small manual comparison, five randomly selected complete cases per compared condition are an author-recommended starting point. Inspect up to five known exceptions when existing records identify cases that contradict the proposed explanation. Reduce the number when content is expensive and the contrast is already clear; add cases only when another form could change the interpretation. Record this selection. It illustrates the contrast; dataset-wide frequency requires a reproducible measurement over the relevant records.

## Preserve the relationship being compared

For histories, compare each object's observations at the relevant recorded times. Use elapsed time when spacing is irregular, and distinguish persistence within an object from differences between objects. For an evenly spaced numerical sequence, autocorrelation at specified lags can summarize persistence; state the elapsed time represented by each lag. For irregular observations, use an established rule for pairing observations at the requested elapsed times, or describe the recorded changes and gaps without calculating an index-lag autocorrelation. A shared trend or cycle can contribute to persistence; use existing temporal summaries to interpret it. Choosing the history window or forecasting method is outside this comparison. [Lagged association][autocorrelation]

For connected parts or objects, compare the properties under their supplied roles and links. Count the recorded configurations implicated by the question, rather than every possible combination. Where category-pair counts answer the question, distinguish relation direction and type, and retain the number of supporting objects as well as links. Connections between different categories can be informative; a same-category percentage would omit that information. [Information carried by graph connections][graph]

For geometric, ordered, or nested content, locate the parts whose arrangement is proposed to matter and compare them with their recorded results. Hold the participant roles and representation meanings consistent. Report whether a difference concerns the parts, their arrangement, or both. A whole-input score or a count of parts can hide these distinctions.

For two input sources proposed for joint use, compare their corresponding content on the same cases when such correspondence exists and is needed. Identify the specific information one records and the other omits, and any contradictions. Where the proposed learning use does not need paired inputs, do not impose pairing to perform this comparison; return the available separate evidence and that scope. An audit does not establish the performance gain of combining sources.

## Use an existing representation only when it helps locate cases

Existing embeddings or descriptive measurements can locate similar records or select cases from a known variation. Record the representation's source and the similarity used, then inspect the original content needed by the question. A two-dimensional projection can help navigation but is not sufficient evidence of task categories or distances in the original representation. [Projection limits][projection]

Return the specific contrast, supporting records, and scope to the [data conclusion](../../SKILL.md#return-and-save-the-data-conclusion). If no relevant distinction is visible, state what this inspection could not determine. Do not infer that a learned representation has no useful information. New encoders, feature construction, context selection, and model interventions belong to modeling.

[analysis]: https://developers.google.com/machine-learning/guides/good-data-analysis
[autocorrelation]: https://www.itl.nist.gov/div898/handbook/eda/section3/autocopl.htm
[graph]: https://proceedings.neurips.cc/paper_files/paper/2023/file/01b681025fdbda8e935a66cc5bb6e9de-Paper-Conference.pdf
[projection]: https://distill.pub/2016/misread-tsne/
