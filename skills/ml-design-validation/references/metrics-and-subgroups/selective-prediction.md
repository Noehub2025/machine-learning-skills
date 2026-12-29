# Evaluate Predictions With Abstention

Use this guidance when the system may decline to answer or send uncertain cases for another decision. This is **selective prediction**. An answer such as "no target is present" is still a prediction; it is not abstention. A failure to produce an output is not an authorized abstention unless the specified system handles it that way.

## Measure answered cases and their errors together

Evaluate every candidate on the same input pool, including declined cases. **Coverage** is the fraction answered by the model. **Selective risk** is the mean loss on those answered cases. For classification error, it is the fraction of answered cases that are incorrect.

For \(n\) equally weighted labeled inputs, let \(a_i=1\) if the model answers input \(i\), and zero if it abstains. Let \(\ell_i\) be the task loss of the returned answer, defined only for answered cases. Then

\[
\text{coverage}=\frac{\sum_{i=1}^{n}a_i}{n},\qquad
\text{selective risk}=\frac{\sum_{i:a_i=1}\ell_i}{\sum_{i=1}^{n}a_i}.
\]

Lower risk is better at the same coverage. With no answers, coverage is zero and risk is undefined, not zero. Do not compare candidates by answered-case accuracy alone: a model can improve that accuracy by declining more difficult inputs. [Geifman and El-Yaniv, 2017][selective]

These formulas average per-case losses. For a metric such as F1 that uses counts across cases, recompute the metric on answered cases and report coverage alongside it; do not average per-case F1 values unless that is the chosen aggregation rule. With incomplete labels, distinguish coverage on all inputs from coverage and error on the labeled subset.

With population weights, calculate answered weight divided by total weight for coverage, and weighted mean loss over answered cases for risk. Use the same original case weights for every candidate; do not reset source proportions after each model declines different cases.

## Compare under the intended limits

If another process can handle at most a fraction \(b\) of inputs, require coverage of at least \(1-b\). Compare model errors among candidates meeting that requirement. If instead the model's answered-case error must stay below a specified limit, compare how many cases each candidate answers while meeting that limit. Set the limit from the permitted workload or error, not from whichever value favors a candidate.

When no single operating point is fixed, report a risk-coverage curve. Sort inputs by the system's answer-confidence score, include tied scores together, and calculate coverage and risk as progressively more inputs are answered. Compare risk at common attainable coverage levels, retaining the same task loss. Confidence must come from the system's predictions or uncertainty estimate, not from knowledge of which evaluation answers are correct.

Choose a fixed abstention rule on tuning data and freeze it before independent evaluation. Report the coverage and error that actually occur there; a tuning-data limit may not hold on new data. A curve summarizes possible operating points, not the performance of one fixed rule. If the task permits ranking and routing an entire batch to fill a fixed review quota, evaluate that specified batch rule instead.

Report coverage and errors for required subgroups: a low overall error can coexist with declining most cases in one group. If the claimed result concerns the combined model and follow-up process, evaluate its final decisions and costs too. Do not assume that every deferred case is resolved correctly.

[selective]: https://arxiv.org/abs/1705.08500
