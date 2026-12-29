# Choose the Next Improvement Target

Use this guidance for one model's weaknesses or for problems that remain after a candidate comparison. Start with failures the task explicitly requires addressing. Among other weaknesses, prioritize frequent or consequential errors for which existing findings support a feasible improvement. When several targets offer comparable benefits, start with the one that costs less to investigate and test. Use affected-case counts and error consequences to judge those benefits, rather than selecting a subgroup solely because it has the lowest score. [Development from observed weaknesses][development-targets]

Use the error pattern to determine the scope of the investigation and the improvement to measure:

| Observed problem | Investigation focus | How to evaluate the change |
| --- | --- | --- |
| Weak performance across several main classes, sources, or input conditions | Look for a limitation shared by these cases: unavailable information, information lost in processing, or a difficulty learning or using it. Check whether the same explanation fits the different error patterns before proposing a shared remedy. | Check the overall gain and whether the main classes and conditions improve together. |
| Problems concentrated in an identifiable class, source, or input condition, with better performance elsewhere | Compare the affected cases with cases the model handles well. Identify relevant differences in available information, processing, or training coverage that could explain the weakness. | Check whether the affected condition improves and whether other conditions regress. |

The distribution of errors identifies where improvement is needed; it does not establish which intervention will help. Use the affected-case and independent-object counts to judge how well the observed pattern supports the proposed work. When the weakness is represented by too few independent cases to justify a costly change, first obtain relevant evaluation cases if the possible benefit warrants that effort.

If existing findings explain the weakness, select a change that addresses that mechanism. Otherwise, use [result explanation](explain-result-changes.md) to distinguish plausible causes before choosing a costly intervention. State the selected problem, the evidence for the proposed change, the errors it should reduce, and the important behavior to preserve. Detailed feature construction, model redesign, and experiment execution follow from this decision.

[development-targets]: https://arxiv.org/html/2002.05515#S3
