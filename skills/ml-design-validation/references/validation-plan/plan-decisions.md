# Complete a validation plan

Use the section for the open decision. Apply the chosen allocation and scoring rules from the [entry](../../SKILL.md).

## Identify work to repeat

Identify the earliest step a change affects. For scoring, reuse final predictions. For decoding, check that retained raw outputs suffice. Otherwise repeat prediction. Refit if data for fitting, objectives or trainable parts change. Check unclear changes against configurations. Repeat affected steps only and preserve data boundaries. For limited resources, unknown costs or cheaper early tuning check [sampling](large-data-sampling.md). Reuse adequate assignments and scoring.

## Plan a first comparison

First establish a baseline under the intended conditions. To plan subsequent action, see [possible results](../result-stability/initial-gain-targets.md#plan-the-response-to-possible-results). Add [error targets](../result-stability/initial-gain-targets.md#set-a-target-when-baseline-error-is-available) only with measured baseline error. Assess adoption after both results exist. Investigate causes when the next action depends on them.

## Record a plan or finding

Update existing records with applicable assignments, exclusions, permitted history, scoring rules, subgroups, counts, seeds, training limits and selection rules. Include measured costs, actual stopping and selected states when available. State unresolved conditions. Report saved guidance separately from its effectiveness on future tasks.
