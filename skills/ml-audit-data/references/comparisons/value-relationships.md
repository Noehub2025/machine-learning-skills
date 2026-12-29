# Compare Recorded Values for a Modeling Question

Use this reference when a specific modeling question needs a comparison between recorded attributes or results. Start with the observations, their meanings, and the proposed use. Finish with what the comparison supports and where it leaves that use uncertain. An association is not a measured improvement from using a feature.

## Define the contrast that answers the question

Identify the quantity or result being compared and the attribute that defines the comparison. Explain why their association matters to the current use. For example, a question about substituting one observation for another needs their agreement and the circumstances in which they differ; a class count alone cannot answer it. Reuse established availability and correspondence rather than repeating their audit.

Count complete observations at the level the question concerns. When several records describe one object, distinguish a comparison of its changing state from a comparison between objects. Retain the object counts alongside record counts when repetition affects the support for the conclusion. Select fields from task knowledge, a stated proposal, or an existing finding; do not enumerate every feature pair. [Task-directed comparisons][analysis]

## Calculate the selected comparison

| Needed relationship | Operation and interpretation |
| --- | --- |
| A recorded category or outcome differs across groups | Calculate the category count and proportion within each selected group, with the count of assessed cases as the denominator. Keep unknown results separate. Compare the same category across groups; unequal group totals alone do not explain unequal within-group proportions. |
| A measured value differs across categories or states | Compare its numerical summaries over the same units and ranges in each group. Use [numerical distributions](../coverage/numerical-distributions.md) for the needed calculation. A change in the middle, tails, or spread answers different proposed uses; identify which is relevant. |
| Two measured values vary together | Retain paired values from the same eligible observations. Summarize the second value across task-relevant ranges of the first, preserving pair and distinct-object counts. Examine changes in level and spread instead of relying on a single coefficient. |

For a numerical input compared with a categorical result, count outcomes within input ranges. Use existing meaningful ranges. If none are established, five quantile groups are an author-recommended starting resolution for an inexpensive comparison. Report the actual boundaries and counts; merge tied boundaries rather than splitting equal values into arbitrary groups. Add detail only where a populated range combines distinctions relevant to the question. These ranges describe the data and do not prescribe model features or decision thresholds. [Conditioning a comparison][conditioning]

Use [counts and proportions](../coverage/data-quantity-and-distribution.md#calculate-counts-and-proportions-for-the-selected-comparison) when the denominator or grouping calculation is unresolved. Keep unmeasured values outside the measured-value comparison and report their count. A separate present-versus-absent comparison concerns the recording state; it does not reveal the missing values.

When a compact coefficient helps the stated question, Pearson correlation summarizes linear association and Spearman rank correlation summarizes monotonic association. Report the number of usable pairs. A constant input makes these coefficients undefined. A small coefficient cannot settle a question about a nonmonotonic or conditional pattern; use the range comparisons above for that question. Significance testing is not required for this descriptive audit. [Pearson correlation][pearson], [Spearman correlation][spearman]

## Explain what the finding permits

Connect the observed difference to the original use. State the relevant overlap, disagreement, or unsupported range. If an apparent difference is concentrated in a few objects or a sparse range, identify that support without declaring the information useless. For a proposed substitution, report where the observations disagree and whether both are available; deciding that either can replace the other requires the modeling task.

Use [conditional comparisons](conditional-comparisons.md) only when a known source, state, or object could change the interpretation and that distinction matters to the requesting question. Otherwise return the supported contrast and its scope to the [data conclusion](../../SKILL.md#return-and-save-the-data-conclusion). A model can use information that this limited comparison does not expose.

[analysis]: https://developers.google.com/machine-learning/guides/good-data-analysis
[conditioning]: https://www.itl.nist.gov/div898/handbook/eda/section3/condplot.htm
[pearson]: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.pearsonr.html
[spearman]: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html
