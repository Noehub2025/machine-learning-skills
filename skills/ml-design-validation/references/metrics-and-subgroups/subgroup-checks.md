# Check Performance That the Overall Score Can Hide

A subgroup is a defined subset of evaluation cases.

## Start with required cases, then investigate plausible weaknesses

Keep separate results for required sources, periods, and known or unseen objects, using their established definitions.

From data inspection, add important classes, missing or low-quality inputs, and target ranges where errors may differ. Check combinations, such as missing inputs from one source, only when there is reason to expect different behavior.

Define subgroups reproducibly. Groups found by inspecting errors suggest hypotheses that need independent confirmation. Do not change boundaries to favor a candidate.

## Report the errors and the cases behind them

Report each subgroup's metric and evaluated count. For classification, include class counts, missed positives, and false positives when relevant. For repeated records, also count distinct objects: many records from one object do not represent many objects. [Rare-class reporting][playbook]

Mark a metric unavailable when required cases are absent. Recall needs positives; positive-negative ranking needs both classes. Report the counts instead of assigning a perfect score or silently dropping the subgroup.

Compare candidates on the same cases with the intended decision rule, including any established group-specific rule. Do not retune thresholds on evaluation subgroups to improve reported scores.

For a shared binary threshold, compare false-positive and false-negative rates too. Good within-group ordering can coexist with systematically higher scores in one group. The shared threshold can then produce different errors. [Borkan et al., 2019][bias-metrics]

## Use subgroup results to qualify the decision

An overall gain does not compensate for a failed subgroup requirement. Report the tradeoff. If no minimum was specified, show changed error counts and obtain the task priority before accepting a loss.

When few cases determine a score, obtain more relevant cases if the decision needs stronger evidence; preserve the subgroup definition. Without labels for a required condition, its performance remains unmeasured.

[playbook]: https://github.com/google-research/tuning_playbook#evaluating-model-performance
[bias-metrics]: https://arxiv.org/abs/1903.04561
