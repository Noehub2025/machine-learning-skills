# Judge alternatives using the available evidence

## Use a measured gain

Reuse an applicable project validation conclusion. Otherwise check which data determined the stopping time or checkpoint and which data the project reserved for comparison. A score used to select weights cannot establish an independent gain for those weights, even if the gap exceeds run-to-run variation. [Cawley and Talbot, 2010](https://jmlr.org/papers/v11/cawley10a.html)

For a fixed holdout, compare the selected checkpoints on the separate comparison subset. If validation did not control training or checkpoint selection, use the full validation set allowed by the project. For other designs, follow the project's evaluation procedure.

If the comparison rule or interpretation remains open, give the available `ml-design-validation` skill the procedures for fitting, selection and scoring, and the specific question. If only the comparison result is missing, propose the measurement. Until then, explain what supports a trial and leave the measured advantage open.

## Choose a configuration or a trial

To **recommend a first choice**, compare the candidate with its strongest feasible alternative on the project's metric and budget. A meaningful [measured gain](#use-a-measured-gain) beyond run-to-run variation can settle the choice even if the complete configurations differ in several ways. A recurring failure can favor a candidate that addresses its cause if the alternative remains exposed. One successful run establishes a usable baseline. A shared benefit can justify keeping both candidates. To prefer one on performance, identify the observation or project condition that favors it over the other.

You might expect the baseline to win yet test the challenger first because its result would settle whether to switch. Give the reason for that trial order. When performance is tied within tolerance, cost can decide which to use.

## Rank candidates

To rank several candidates, say which candidates each comparison covered and which part of the order it settles. Knowing two candidates beat a reference can leave their relative order open. Identifying the winner can leave lower places undecided. A full measured ranking requires comparable results for every candidate on the requested metric and budget. Hold specified settings fixed or, for tuned configurations, give each candidate a comparable opportunity to tune. Apply the stated tolerance for ties.

## Distinguish explanations

Interpret an observation first from measurements of the quantity in question under the same conditions. For a whole-model effect, use a whole-model measurement to judge its size or direction. Measurements from individual layers can help explain it. If the recommendation depends on why an effect occurs, check whether another observation from the same experiment distinguishes that explanation from a plausible alternative. If both fit, say how the choice depends on the untested assumption. Describe a comparison that could distinguish the explanations, specifying what to change, what to hold fixed and which outcome would favor each. If the explanation is that training compensates for a change, [compare the effect at the switch and after further training](../diagnosis/diagnose-learned-features.md#64-interpret-freezing-separate-training-and-ablation-within-their-scope).

## Predict an unmeasured outcome

When asked to predict an unmeasured outcome, give your best engineering judgment for each unresolved comparison the question requires. Use the closest observation available and explain why its direction should carry over. When effects compete, say which you expect to dominate, why that assumption fits the project, and what observation would reverse your forecast. Check it against any project evidence pointing the other way. Carry forward a measured tie while its conditions apply, unless comparable data or an estimate grounded in the project supports a gap beyond tolerance. If the question still requires a single winner, name your pick and the untested assumption behind it.

## Check a changed operation

If the proposed run changes the values an operation uses or the order of operations, trace what reaches the next step. For example, rescaling individual coordinates after projecting a gradient can move the final update outside the chosen subspace. A run that constrained the final update gives a reason to test the new rule.
