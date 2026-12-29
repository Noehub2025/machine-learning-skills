# Assess Improvements and Choose the Next Development Step

Use this guidance after both candidate and reference results exist, to decide whether to retain the change or invest further. Planning how possible outcomes will guide action belongs to [experiment objectives](initial-gain-targets.md). Apply the established [comparison and data-use requirements](../../SKILL.md#establish-what-the-results-represent). Return a recommendation with its benefit, regressions, cost, and any unresolved evidence that could change it.

## Assess a candidate change
### Make an initial judgment of benefit and cost

For a candidate comparison, place the overall difference beside results for required classes or conditions and the added training time, prediction time, memory, or maintenance. Use these findings to propose an adoption criterion; do not wait for the user to supply one. Start from the cost and consequences of the change:

- At similar cost, start with an improvement in the task metric and no unacceptable regression in important classes or conditions. A small supported gain can justify keeping the candidate; a fixed minimum percentage would need an additional reason.
- With higher cost or complexity, identify the errors or limitations the improvement would address and the extra resources it requires. Propose the benefit needed to justify that expense using task priorities, operating limits, and available cost estimates. Quantify a minimum when those facts support a numerical tradeoff. Otherwise state the conditions under which the added cost would or would not be worthwhile, then ask about an unresolved priority only if it changes the recommendation.
- For a cheaper model, start with preserving the required task performance while reducing cost. If some performance is lost, identify the affected errors and the saving before proposing whether that loss is acceptable.

Use any recorded [gain target](initial-gain-targets.md) to assess progress, then judge adoption from benefit and cost. Preserve established task limits rather than revising them to accept the observed result. An experiment that rules out a direction can inform subsequent work without producing a model worth retaining. [Google, adoption decisions][adopt-change]

Report the reference and candidate metric values. For a relative improvement, state which value is the basis of the calculation. Keep numerical errors in their physical units.

If the task specifies limits on prediction time, memory use, or particular errors, check whether the candidate meets them before accepting an overall score improvement.

If even a confirmed improvement of the observed size would not justify the added cost under these criteria, keep the reference configuration. Otherwise continue with the available results to judge how well the gain is supported. The benefit needed to justify adoption and the evidence supporting the measured gain answer different questions.

If small-sample screening will determine the full-data model, compare finalists with [more training data](../validation-plan/large-data-sampling.md#tune-on-a-sample-then-compare-models-with-more-training-data). When the experiment compares training-data samples, expansions, or replacements, keep evaluation records fixed. Check whether an evaluated object has records in one model's training data but none in the other's. If so, use [known and unseen objects](../groups-time-and-unseen-entities/seen-unseen-entities.md) to separate results for those objects before interpreting the gain.

### Decide whether the result needs further explanation

When an experiment has an improvement hypothesis, identify which predictions it was expected to improve and why the implemented change should help them. Compare that expectation with existing scores and error reports. A gain in the expected cases or errors supports using that explanation to guide this iteration. If the hypothesis concerns the whole task, use the overall result together with required subgroup results. [Google, experimental goals][experiment-goals]

A useful improvement can be retained on measured benefit, regressions, and cost even without a recorded hypothesis or a separate attribution experiment. Use [result explanation](explain-result-changes.md) when the expected errors did not improve, gains occurred elsewhere, or the next investment depends on an explanation that existing results do not support. A gain that conflicts with the information available to the model or the recorded computations needs [leakage inspection](../leakage-prevention/investigate-and-repair-leakage.md#investigate-unexpectedly-good-results).

When reports leave the affected predictions, their consequences, or the balance of improvements and regressions across independent objects unclear, use [prediction comparison](prediction-comparison.md). Select training, fold, or local/external investigation through the [observed-result conditions](../../SKILL.md#interpret-results-for-the-current-question) when that evidence is needed. Combine the available findings in the decision below; investigate further only if the unresolved question could change it.

### Combine the evidence into a development decision

For a candidate comparison, bring the measured benefit, affected cases, regressions, cost, and any observed variation from repeated training or random prediction into one recommendation. When repetitions were performed, use their mean gain and findings about reversals or gains concentrated in a few runs. Use the experiment's purpose and explanations already supported by its results to guide follow-up work. The following outcomes need different actions:

| Evidence considered together | Next action |
| --- | --- |
| The gain is supported across relevant independent cases, or within an adequately represented important subgroup; important regressions are acceptable and the benefit warrants the cost. | Retain the candidate as the next development baseline. If further improvement is needed, use the remaining weaknesses to choose the next target. A large gain need not occur in every subgroup. |
| The overall gain is supported and worth its cost, but several changed components have unresolved individual contributions. | Retain the useful combination. Isolate a component only if its contribution determines whether to keep its expense, remove it, or invest further in it. |
| The gain is small, costs about the same or less, is supported by the relevant cases, and has no important regression under required conditions. | Retain the candidate for the next iteration. |
| Most of the gain comes from a few objects, or the condition that matters for use is poorly represented. | Identify the affected cases. At similar cost and without important regressions, the candidate can remain the next development baseline while this benefit is unresolved. Before committing substantial extra compute or new dependencies, obtain relevant evidence if the possible benefit warrants that effort; otherwise retain the reference. A plausible mechanism alone does not resolve the gap. |
| Some error types or conditions improve while others worsen. | Compare the gain and regression using the established metrics, limits, and priorities. If these do not settle the choice, clarify which loss is acceptable. Use [acceptable tradeoffs](../metrics-and-subgroups/design-scoring-rules.md#establish-acceptable-tradeoffs) when the evaluation requirements need refinement. |
| The measured benefit does not warrant the added cost, even if its proposed explanation is correct. | Retain the reference. Further mechanism analysis or a narrower interval is not needed for this adoption decision. |

Keep the decision to retain a candidate separate from the decision to improve a remaining weakness. If both models perform poorly under an important condition but the candidate improves it, that condition can still need further work after adopting the candidate. If different conditions favor different models, use the tradeoff row above; do not require one model to win in every condition.

[adopt-change]: https://developers.google.com/machine-learning/guides/deep-learning-tuning-playbook/scientific#determine-whether-to-adopt-the-candidate-change
[experiment-goals]: https://developers.google.com/machine-learning/guides/deep-learning-tuning-playbook/scientific#pick-a-goal-for-the-next-round-of-experiments
