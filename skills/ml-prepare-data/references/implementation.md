# Specify a calculation or diagnose a discrepancy

## Specify the computation

Use the project's tools and established interfaces. Give enough detail for the caller to reproduce the result. A fixed operation needs only the applicable details below.

1. Identify the required result keys, source records, units, permitted versions and cutoff. Specify joins, ties, order, repeated contributions and empty inputs. After expansion, check [membership as well as row counts](examples/coverage.md#72-check-scope-counts-and-member-identity-separately).
2. State the calculation in execution order. Define the scale, denominator, adjustable parameters, starting values and reasons to change them. Distinguish zero, missing, inapplicable and unsupported results when they have different meanings. After filtering or matching, check which records and weights still contribute to each denominator. Distinguish an empty comparison from a valid zero. Specify the fallback and how the caller can detect its use.
3. Apply the project's data restrictions to each fit and update. Include preprocessing, selection, reference sets, priors and fallback values. Distinguish records used to fit a comparison rule from records available for comparison at prediction. If eligibility still depends on an open evaluation choice, [resolve that choice](cooperation.md#eligibility-and-evaluation). Check whether a training example's outcome could return through a fitted step. Specify separate training and prediction procedures where necessary.
4. Specify what the receiving model reads. Include field order, types, axes, masks and alignment when relevant. For a fitted transform, identify which state to retain and how to verify compatibility after reload. Distinguish a validation fit from an authorized final fit.
5. Give checks with expected results. Include a known value, a consequential boundary and a change that must leave the result unchanged. Verify that an excluded record cannot influence a protected result through another step. For an approximation, tie the permissible difference to its effect on the decision.

For implementation, describe reusable operations, inputs, fitted state, outputs and checks in execution order. Use the agreed model interface. For a frozen encoder, [specify extraction](content/extraction.md#4-use-frozen-pretrained-encoders-to-generate-inputs-for-conventional-models). If the encoder or training design still determines what can be extracted, [resolve that decision](cooperation.md#independent-learned-features). Report pending work. Correct calculation alone does not establish predictive benefit.

## Trace a discrepancy

Establish [what the comparison must reproduce](computation/inputs.md#11-decide-which-result-to-reproduce). Separate what the model actually received, what the historical rules required and what a new design would produce. If historical evidence is missing, state which claim cannot be checked.

Match a failing example and an unaffected one by key. Compare both paths under the same relevant inputs, versions, fitted state and execution conditions. Find the [first difference that violates the definition](computation/comparison.md). Check eligibility separately from agreement. Two paths can agree on the same ineligible input.

Explain the correction and how to check both examples again at the final model input. Trace [which results need recomputation](computation/reuse.md#5-trace-changes-to-affected-outputs-and-choose-how-to-recompute-them). Retain valid outputs. Flag affected models and evidence for reassessment. If inputs meet their specification but predictions are weak, return to the feature hypothesis or the responsible model decision.
