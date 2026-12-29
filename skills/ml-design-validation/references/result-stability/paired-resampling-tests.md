# Test Scores Calculated From Pooled or Complete Results

Use this calculation for the required statistical assessment. Establish the data uses, independent cases, comparison direction, and confidence or significance level through [statistical assessment](statistical-assessment.md#define-the-required-statistical-assessment) before interpreting its output.

## Test a metric calculated from complete results

Use this route when the reported score is calculated from pooled counts or combined outputs rather than an average of independent case scores. Examples include pooled F1 and corpus-level sequence metrics. For a significance test, use the evaluator's documented paired test for that exact metric. For an interval on the score difference, use [paired bootstrap](bootstrap-intervals.md#estimate-a-score-or-model-difference-with-bootstrap). Both approaches recalculate the original metric and preserve the input-to-prediction correspondence. [Applied resampling comparisons][structured-bootstrap]

A **paired permutation test**, often implemented as approximate randomization, keeps each input and reference fixed and repeatedly swaps the two models' complete outputs for selected inputs. Each swap produces two mixed sets of outputs; the evaluator recomputes their metric difference. This tests a null hypothesis under which exchanging the model identities within each pair leaves the distribution unchanged. It is not a general replacement for a mean-difference test merely because errors are skewed. For related inputs, exchange whole independent groups together. [SciPy's paired permutation procedure](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html)

Prefer the selected evaluator's implementation when it supports these conditions. For example, SacreBLEU provides paired approximate randomization for its corpus metrics with 10,000 trials by default. This is an implementation-specific starting count. It returns a p-value, not a confidence interval. Keep that count unless the required procedure specifies another value; when simulation uncertainty could change the significance conclusion, increase the trials and report the count used. An evaluator without a suitable paired test can still support a bootstrap interval if its complete scoring calculation can be repeated on resampled inputs. [SacreBLEU significance tests][evaluator-tests]

[structured-bootstrap]: https://aclanthology.org/D12-1091/
[evaluator-tests]: https://github.com/mjpost/sacrebleu#paired-significance-tests-for-multi-system-evaluation
