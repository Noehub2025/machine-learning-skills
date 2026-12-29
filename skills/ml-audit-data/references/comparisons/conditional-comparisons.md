# Compare an Observed Relationship Within Relevant Conditions

Use this reference when the current question asks whether an observed contrast also occurs within a particular source, state, or object. Begin with that contrast and the condition whose effect matters to its use. Identifying a potential distribution gap does not require this investigation; [gap analysis](../coverage/learning-support.md) can return the challenge directly.

## Establish what separating the condition would clarify

Use task knowledge, collection rules, or the existing comparison to explain why the condition could matter. A source may contain different case mixtures; a recorded state may change how a measurement relates to the result. State what these alternatives would change about the proposed information use. Do not group by every available attribute.

Compare the same measured quantities or outcome proportions within the selected groups, using common units and ranges. Reuse [value comparisons](value-relationships.md) or [numerical distributions](../coverage/numerical-distributions.md) for a missing calculation. Show counts and the values actually represented in each group. If one group has only low values and another only high values, their records cannot separate the value difference from the group difference over a common range. Return that specific lack of comparison. [Conditional comparison][conditioning]

## Interpret the result for the requesting question

| Observed result | What it adds to the data finding |
| --- | --- |
| The relevant contrast occurs within the selected groups | Group proportions alone do not account for it. Report the within-group magnitude, overlap, and support that matter to the proposed use. |
| The contrast changes direction or form across groups with overlapping observations | The condition affects the interpretation of the recorded values. Identify where it changes and whether that condition is available during the proposed use. |
| The pooled contrast is absent within adequately represented groups | The pooled result describes differences between those groups. State their composition and the scope supported by the within-group comparison. |

Several findings can coexist. A weaker correlation within a group is not enough to infer a changed relationship if that group covers a narrower value range. Compare the actual values and supporting counts. Sparse records or non-overlapping ranges can leave the distinction unresolved; they do not justify a causal claim. [Pooled and subgroup analysis][analysis]

For repeated observations, use the level of the question. A changing-state question compares observations within the same object. A persistent-property question compares the relevant object-level observations. Report how many objects support the finding so an object with many records does not appear to supply broad support across objects.

## Finish at the data conclusion

Bring forward established collection, supervision, and availability facts. Resolve a missing interpretation through those references only if it changes the current comparison. Do not reopen labeling quality or trace processing faults to finish this method.

Return what the condition changes about the original finding, with the relevant support and unresolved comparison, to the [requesting question](../../SKILL.md#return-and-save-the-data-conclusion). Whether a model should include the condition, tolerate its changes, or be evaluated separately remains a modeling or validation decision. When only a new model experiment could settle the remaining choice, name that choice and finish the data audit.

[conditioning]: https://www.itl.nist.gov/div898/handbook/eda/section3/condplot.htm
[analysis]: https://developers.google.com/machine-learning/guides/good-data-analysis
