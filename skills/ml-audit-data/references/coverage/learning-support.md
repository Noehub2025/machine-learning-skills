# Identify Gaps Between Available Data and Intended Use

Identify differences between the available learning data and the situations in which the task requires predictions. A **gap** can concern missing or limited coverage, different frequencies, changed input information, or relationships and interactions that may differ in use. Use confirmed differences and well-grounded concerns to identify challenges for modeling and evaluation.

## Identify differences that could affect the required prediction

Start with the agreed prediction target and intended use. Reuse existing task, domain, and method findings to identify what will differ from the supplied data and why it could matter to prediction. Use existing labels, metadata, or content descriptions to locate the relevant records and summaries. When prediction data is available, compare the corresponding objects, conditions, inputs, and results. Otherwise, use the documented use conditions and known collection arrangements; the absence of a second dataset need not prevent identifying a challenge. [Task needs and data requirements][data-needs], [Shifts in real applications][conditions]

Select the reasoning below that applies to the task. The differences can occur together. Reuse established meanings, supervision limits, input availability, and collection findings. Resolve an unclear observation through [domain interpretation](../available-information/domain-understanding.md). If identifying a consequential difference requires unfamiliar task or method knowledge, use the existing [research and modeling request](../../SKILL.md#obtain-a-missing-result-from-another-capability). Ask how the specified change could affect prediction, rather than commission a general survey of possible shifts.

### Coverage and relative frequency

Use existing composition findings to identify required objects, results, ranges, or conditions that are absent, scarce, or concentrated in few objects. If the records cannot identify a required situation, its coverage remains unknown. If it was not found in an inspected subset, report that finding for the subset; a documented exclusion can establish that the situation was not collected at all.

Compare the recorded proportions with how often the task will encounter the required situations. All required situations can be present while their proportions differ substantially from intended use. Use the source descriptions and known sampling rules to interpret that difference. A result can be common in the dataset because extra records with that result were deliberately selected. Its frequency can also differ from intended use because the source covers different people, objects, or operating conditions. When a modeling or evaluation decision needs actual-use frequencies, retain applicable observations or estimates separately from the dataset proportions. If those frequencies are unavailable, identify that uncertainty for the decision. Keep the selected records as learning material. [Source composition and selection][source-study]

### Input information and observation conditions

Use the established input findings to identify which prediction input changes and what changes about it. Relevant differences may concern acquisition conditions, resolution, noise, missing observations, processing conventions, or available context. Explain what the model must handle: recognizing relevant content despite a change in appearance, making predictions without a previously available observation, or using context to interpret a measurement. State the affected content, observation, or context explicitly. Carry the applicable challenge forward, even when its performance effect is unmeasured. [Acquisition conditions in deployed systems][field-use]

If an existing comparison can clarify that challenge, reuse it. Repeated observations of the same object or shared reference measurements may show which relevant content changes across settings. Use their established meanings and correspondence.

### Relationships that may change with the setting

Consider whether the conditions linking inputs to recorded results will remain the same. Use existing findings about sources, periods, operating states, selection rules, and result-recording procedures. These can affect both which inputs occur and which results are recorded with them. A relationship useful in the supplied data may therefore change when those conditions change. Identify the particular condition and the relationship that may be affected. [Prediction cues and transfer][shortcuts]

When source, acquisition setting, and result occur together in the records, identify which combinations intended use may separate. The modeling challenge is to make the required distinctions under those conditions. If several factors change together, retain them as a combined concern rather than require their individual effects to be isolated. Known changes in operating rules or case characteristics can also suggest a changed input–result relationship even when the observed input ranges overlap. Use established supervision findings for differences in how results were recorded. [Coupled source and acquisition differences][source-study]

### Structures, context, and interaction histories

Compare the required arrangements with what was recorded, using existing task knowledge. The individual elements can all be familiar while their order, connections, combinations, scale, or surrounding context differs. State which relevant structures or relationships the data supplies and what the task adds. Preserve the contribution of recorded parts when a complete arrangement is absent. [Components and new combinations][compositions]

For a task involving feedback or sequential decisions, use known rules to identify how the recorded encounters arose and what will change in use. An earlier recommendation or action can determine which response is observed and which situation occurs next. If the intended procedure changes those actions or uses its own earlier predictions, the recorded histories may not describe the situations it will encounter. Return that difference as a modeling and evaluation challenge; the audit does not need to simulate the new procedure. [Recorded encounter selection][encounters], [Histories affected by earlier predictions][histories]

## Turn the gaps into modeling and evaluation challenges

Connect the required use, the known data difference or reasoned concern, and its possible effect on prediction. State the condition the model must handle and what remains for development or evaluation to establish. A different result mixture raises a question about learning and evaluating under that mixture; a changed measurement raises a question about using the available signal under the new acquisition condition. When several differences affect the same use condition, combine them in that challenge and retain the facts that could lead to different responses.

Prioritize gaps that affect required uses, important error consequences, or the suitability of a proposed input or learning method. Keep confirmed data facts separate from hypotheses about their consequences. A credible potential shift can justify attention in model design and evaluation without causal attribution or a demonstrated performance loss. Modeling chooses the response; validation determines how to assess the affected conditions.

Return the consequential gaps and their specific development or evaluation questions to [the combined modeling conclusion](../../SKILL.md#return-and-save-the-data-conclusion). End the inquiry when the challenges are clear, or when the available findings identify no material difference requiring further attention. Neither complete coverage nor proof of generalization is a prerequisite for continuing development.

[data-needs]: https://pair.withgoogle.com/guidebook-v2/chapter/data-collection/
[conditions]: https://proceedings.mlr.press/v139/koh21a.html
[source-study]: https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002683
[field-use]: https://blog.google/innovation-and-ai/technology/health/healthcare-ai-systems-put-people-center/
[shortcuts]: https://arxiv.org/abs/2004.07780
[compositions]: https://research.google/blog/measuring-compositional-generalization/
[encounters]: https://github.com/riiid/ednet#kt2
[histories]: https://proceedings.mlr.press/v15/ross11a.html
