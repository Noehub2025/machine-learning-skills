# Plan an Improvement Objective and Its Decision Criteria

Use this guidance to plan an improvement experiment and how its results will guide the next step. Before a measured baseline exists, plan the comparison and outcome decisions below, then establish that baseline.

## Plan the response to possible results

Plan how the result will guide the next step. At similar cost, a supported task-metric gain without an unacceptable regression can justify retaining the change, even below an initial target when one was set. For a more expensive change, identify the useful improvement needed to justify the added training, prediction, memory, or maintenance cost. For a cheaper model, identify which performance must be preserved and whether a loss could be acceptable. Quantify these tradeoffs when task priorities and cost estimates support it; otherwise state the unresolved choice. Meeting the gain target alone does not settle adoption.

An exploratory experiment can justify its cost by resolving a consequential question. State which observation would support or challenge the proposed explanation and how that result would change the next experiment. Separate this purpose from obtaining a better model. [Google, experimental goals][experiment-goals]

## Set a target when baseline error is available

Keep a task's specified target. Otherwise propose one from the current method's maturity:

- Start with **1% relative error reduction** when the baseline uses a competitive mature method, has been trained and tuned adequately, and further work seeks improvements beyond that method under comparable data and resource conditions.
- Start with **3% relative error reduction** when development still uses a basic baseline and relevant inputs, established methods, or ordinary tuning remain unexplored. Prioritize those opportunities before expensive changes aimed at small gains.

Judge maturity from the implemented method, its training records, and relevant comparisons. A well-studied dataset can still have a weak project baseline; a new project can start from a strong, well-tuned method. Model simplicity or project age alone does not establish the remaining opportunity. The early-versus-mature distinction follows [Google's development stages][development-stages]; the 1% and 3% values are this skill's engineering starting points.

Use the selected task error, with zero meaning no measured error. For a positive baseline error \(E_b\) and target reduction \(r\), target \(E_c\leq E_b(1-r)\), where \(E_c\) is candidate error and \(r\) is 0.01 or 0.03. For a baseline error of 10, the targets are 9.9 and 9.7. For accuracy, use the fraction of incorrect decisions: 80% accuracy gives targets of 80.2% and 80.6%. Keep the error metric fixed; relative reductions in mean squared error and root mean squared error are different targets. With zero baseline error, pursue a documented remaining requirement or resource improvement instead of a relative reduction. Do not convert F1, area under a curve, or ranking scores into error by subtracting them from one. For those metrics, use same-task, same-protocol evidence to propose a target in the metric's units.

Adjust the target when the available evidence changes the expected opportunity or investment. Raise it when ordinary methods demonstrably offer larger gains. Lower it when comparable mature-method results show smaller useful advances and the proposed work has low added cost or addresses an important failure.

Return the comparison conditions and intended responses to results in the experiment plan. Include the target, error definition, and maturity evidence when a measured error baseline is available. Detailed candidate assessment uses the measured results after the experiment; cause investigation is needed only when an unresolved explanation affects the next action.

[development-stages]: https://developers.google.com/machine-learning/guides/rules-of-ml
[experiment-goals]: https://developers.google.com/machine-learning/guides/deep-learning-tuning-playbook/scientific#pick-a-goal-for-the-next-round-of-experiments
