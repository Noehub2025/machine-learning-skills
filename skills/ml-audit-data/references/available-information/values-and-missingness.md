# Determine What Missing and Unusual Values Mean

Establish how missing observations affect the information available for the task: which useful inputs are absent, which cases the observed values represent, and what incomplete inputs prediction must accommodate. Use task and collection knowledge to form explanations, then select observations and statistics that can support or revise them. Reuse adequate findings.

## Establish the initial missingness picture

Use established data meanings and recording codes to identify missing observations. Read [data interpretation](measurement-representations.md) when an unresolved code or omission prevents interpreting the relevant summary.

For tabular data, summarize each feature's missing count, observed count, and missing proportion across the samples under review. For inputs the task may rely on, use the observed count to establish how many samples supply actual values. Read coverage against the known collection rules to identify inputs available less often than expected. Prioritize further analysis by the information affected and its role in the task, rather than by missing proportion alone. [Feature summaries][statistics]

Summarize the distribution of missing counts or proportions across samples, using the features included in the overview as the denominator for each sample's rate. State the samples and features covered. Determine whether most samples have incomplete inputs, missingness is concentrated in a smaller set, or the distribution has distinct groups with different missing counts. Relate these findings to the feature summaries: establish which inputs are absent in the affected samples through the grouped comparisons below. [Sample summaries][sample-summaries]

For other data, use the established observation structure to summarize absent inputs and incomplete content. Supplied masks, recording intervals, or part identifiers can locate that content. Select the detailed summaries below from what the task needs to observe; a percentage over all stored elements can hide the absence of an entire source or a relevant part.

## Investigate the missingness that matters to the task

Use the prediction basis, collection rules, and initial patterns to select the question that needs explanation. Collection after a particular decision can restrict which cases provide measured values. A shared acquisition can make several inputs unavailable together. Gaps in a sequence can hide a change needed for prediction. Follow the applicable questions below; they can concern the same observations. Reuse an adequate explanation directly.

### Does collection select particular cases or values?

For a task-relevant feature, establish what determines whether it is collected or reported. Reuse known collection rules; if the reason is unclear, use the initial summaries to investigate a task-related explanation, such as differences between sources, a collection change, or measurement triggered by an earlier assessment. Check whether the factors in that explanation are recorded for samples both with and without the feature. Report any missing factor that prevents comparing those samples under the proposed explanation.

Compare coverage across the relevant groups. For each feature, report the group's sample count, observed count, and missing proportion, using that group's sample count as the denominator. For continuous factors, use documented decision thresholds or meaningful ranges; combine factors when the explanation depends on them together. If the question concerns samples missing many inputs, compare their missing-count distributions and the availability of relevant features within those groups. Identify which groups supply most of the observed values and which supply few or none. For a group with no measurements, report the missing input. If a proposed use needs to infer that feature's values or distribution, or apply findings from other groups, identify the supporting evidence or assumptions still needed. Modeling decides whether that use is justified. [Conditional missingness summaries][conditional-summaries]

Next, use the collection and reporting criteria to judge whether particular values are more often omitted. A reporting limit can exclude extreme values; refusal to report a value or collection stopping as a state changes can also affect what is observed. Identify which values or states the process can omit and whether the recorded factors account for that omission. If some values remain more likely to be missing even within the same recorded conditions, the observed values can misrepresent the missing portion. This supports a **missing not at random (MNAR)** explanation. Retain the affected range or state and the evidence for it; use [measurement-limit guidance](#interpret-unusual-readings-and-measurement-limits) where a known bound supplies partial information. [Value-dependent missingness][missing-mechanisms]

If the collection account instead supports treating omissions as random within the recorded conditions, summarize this as a **missing at random (MAR)** assumption. The observed data can still contain a larger share of frequently measured groups than the full dataset does. Any later use of those values to estimate a missing feature or its distribution must account for the relevant recorded factors. [Using observed data][missing-mechanisms] Use **missing completely at random (MCAR)** only to describe omissions already explained by a known collection arrangement independent of case attributes and values. [Known collection arrangements][mechanism-reasoning]

If a recorded absence distinguishes a task-relevant state, explain that relationship using the established meaning of the empty input, including any relevant distinction between an inapplicable measurement and one that was not taken. Return this possible predictive information with the recording rule on which it depends; its usefulness remains a modeling question. [Meaning of absent values][missing-mechanisms], [Prediction with missing inputs][missing-prediction]

### Does missingness remove a required source or part of the evidence?

When several measurements share an acquisition step, or initial summaries suggest that they are missing together, check their presence on the same cases. Within that set of measurements, count cases with none, some, or all recorded. For cases with partial availability, summarize the observed count of each measurement in that set. Report whether cases lack the whole set or particular measurements, and whether the acquisition rule explains that pattern. Start with the set implicated by the collection rule or observed pattern. [Shared missing observations][missing-blocks]

If a proposed learning or prediction operation needs specific observations together, count the cases that provide those observations and satisfy their established correspondence. Use that operation's input requirement: some methods need paired observations, while others can learn from different subsets. Report the supporting cases and the remaining inputs when the requirement is not met. This establishes whether that operation has usable material without requiring every sample to contain every available feature. [Learning with incomplete input sources][modalities]

For partially observed content, start from the part or relationship used in the predictive explanation. Locate missing content with the supplied masks, timestamps, or part identifiers. If change over a period matters, summarize gap duration and position within that period. If a region or connection matters, count cases where the necessary content or endpoints are absent. Use the documented collection extent or schedule to decide which observations were expected. Report whether the data directly shows the required relationship, shows only part of it, or omits it on the affected cases. [Observation timing and masks][sequences]

## Interpret unusual readings and measurement limits

Reuse established data meanings and validity findings. Report confirmed invalid readings and their affected cases separately from valid but uncommon observations. Resolve a consequential gap in a value or recording rule's meaning through [data interpretation](measurement-representations.md). [Interpreting unusual observations][analysis]

For a documented measurement or reporting limit, state what the record establishes about the value. A result reported as below a limit supplies an upper bound; one reported as above a limit supplies a lower bound. Preserve the applicable limit and its direction with the affected records. The record establishes which side of the limit contains the value, but not how far beyond it the value lies. [Measurement limits][limits]

When rounding or another documented recording rule reduces precision, state which differences are no longer recorded. If measurements are rounded to the nearest whole unit, 1.1 and 1.2 are both recorded as 1; their difference is no longer available. Report the rounding interval or precision specified by the source. [Recorded precision][cf]

Count the observations affected by each established limit or precision rule. Connect the result to the task's information requirements: identify relevant value ranges or differences that these records cannot directly show. Whether other observations can support those distinctions remains a modeling question. Return these information limits to the [original information question](../../SKILL.md#return-and-save-the-data-conclusion).

## Return the implications for modeling

Use the existing summaries for the input sources or requirements examined above to establish whether learning data contains cases with the same inputs missing as in prediction. Report any measured change in how often those inputs are missing. If collection rules differ, state whether absence still reflects the same condition or decision. Account for the documented roles of training-only material and deliberate masks when interpreting these differences. [Production input differences][validation], [Changing observation policies][missing-shift], [Deliberately hidden training inputs][training-masks]

Reuse the established training and prediction input conditions. Read [training materials and prediction inputs](information-availability.md) only when their scope or provision remains unresolved; use the [timing and version checks](information-availability.md#resolve-timing-and-version-questions-when-needed) for a defined input whose arrival or revision changes what can be obtained. Without prediction records, use documented provision to identify expected missing inputs and leave their frequencies unmeasured.

Return the findings to the [original information question](../../SKILL.md#return-and-save-the-data-conclusion). For unexplained omissions, retain the observed coverage with the cause marked unknown; do not extend the audit solely to assign a mechanism name.

[modalities]: https://arxiv.org/pdf/1607.05194
[sequences]: https://www.nature.com/articles/s41598-018-24271-9
[statistics]: https://www.tensorflow.org/tfx/tutorials/data_validation/tfdv_basic
[sample-summaries]: https://naniar.njtierney.com/reference/miss_case_summary.html
[conditional-summaries]: https://naniar.njtierney.com/articles/naniar-visualisation.html
[missing-blocks]: https://www.kaggle.com/c/ieee-fraud-detection/discussion/105130
[validation]: https://mlsys.org/Conferences/2019/doc/2019/167.pdf
[mechanism-reasoning]: https://stefvanbuuren.name/fimd/sec-MCAR.html
[missing-mechanisms]: https://stefvanbuuren.name/fimd/sec-idconcepts.html
[missing-prediction]: https://link.springer.com/article/10.1007/s00362-024-01550-4
[missing-shift]: https://proceedings.mlr.press/v206/zhou23b.html
[training-masks]: https://openaccess.thecvf.com/content/CVPR2022/html/He_Masked_Autoencoders_Are_Scalable_Vision_Learners_CVPR_2022_paper.html
[analysis]: https://developers.google.com/machine-learning/guides/good-data-analysis
[limits]: https://www.epa.gov/n-steps-online/data-considerations
[cf]: https://cfconventions.org/Data/cf-conventions/cf-conventions-1.12/cf-conventions.html
