# Decide Whether More Evaluation Cases Are Worth Collecting

Use this guidance when limited precision or insufficient independent cases still prevent a required assessment. A valid test that finds no significant difference already completes that test; collect more evidence only if the remaining uncertainty matters to a further decision.

## Decide whether to collect more evaluation cases

For a model comparison, use the interval's endpoints to identify which gains and losses remain compatible with the result. Further evaluation can be useful when the interval includes both a gain worth the candidate's cost and outcomes that would favor the reference. If even the largest gain compatible with the interval would not justify that cost, finish the comparison. Use [candidate assessment](assess-improvements.md#assess-a-candidate-change) for the practical tradeoff.

For acceptance, compare the observed performance with the required limit as well as its confidence bound. When the observed score meets the limit but the bound does not, more relevant independent cases can improve precision and may resolve acceptance. When the observed performance itself misses the limit, additional data do not provide a model improvement. Examine the performance shortfall through [improvement-target selection](choose-improvement-target.md); collect more evaluation cases only when uncertainty about that shortfall affects the next action.

When the selected calculation is unsupported because independent cases or relevant outcomes are insufficient, identify what must be added before planning another assessment. Preserve genuine extreme cases and the intended population. If collection is not worthwhile or feasible, report the available result and the statistical conclusion that could not be established.

Before collecting additional cases, specify their population, number or collection endpoint, and how the next assessment will use them. For a new confirmation study, fix its sample size and procedure, evaluate once on the new independent cases, and report the earlier findings as exploratory evidence. If successive assessments can establish the same claim, use a procedure that accounts for those interim analyses, including when old and new data are combined. Repeatedly adding cases and checking an ordinary fixed-sample test until it passes changes its error rate. [Inference with continued data collection][sequential-inference]

[sequential-inference]: https://arxiv.org/abs/1512.04922
