# Assess Training Randomness When Repeated Fits Are Inexpensive

Use repeated fits only when their complete training and evaluation cost is low and variation could change the configuration retained. Establish those conditions from the experiment budget and current comparison before scheduling repetitions.

## Assess variation across training runs

Repeat complete training and evaluation only when they are inexpensive and training variation could change which configuration to retain. Estimate the total time and compute from completed runs, including every fold when using cross-validation. If repetitions are expensive, use the available scores, errors, training records, and costs for the development decision. [Google, adoption decisions][adopt-change]

Start with at least five complete runs per randomized configuration. Choose their count and seed list before starting. Each run fits a fresh model and evaluates it under the existing procedure. Keep data assignments, preprocessing settings, hyperparameters, and scoring fixed. Preserve the budget and any early-stopping or checkpoint-selection rule; reapply those rules in each run, even if the stopped or selected step differs. Change the training seed to vary initialization, training-sample draws or order, or augmentation, as applicable. Fix prediction settings and any prediction-seed list so that prediction sampling does not also change between runs.

Use the same training-seed list for two randomized configurations. Previously completed runs can supply their matching seeds' results when the data, configuration, training rules, and evaluation procedure match. Reuse one reference result across all repetitions only when its training and evaluation are deterministic.

For a holdout with early stopping or checkpoint selection, score each run's selected model on the same comparison portion; otherwise use the full validation allocation. With cross-validation, repeat the complete fixed-fold procedure and use its established aggregate score. If fold-average metrics select a common round, report the aggregate at that round as development feedback. Resolve unknown roles through the [selected evaluation method](../../SKILL.md#use-the-assigned-evaluation-data).

Report every completed run's score, each configuration's mean, sample standard deviation, and lowest and highest scores, plus the candidate's gain for each matched seed. Report failures separately, identifying summaries calculated only from successful runs. [Reimers and Gurevych, 2017][training-seeds]

Compare the repeated-run mean gain with the original single-run gain. If the advantage disappears or reverses, use that result to reassess the proposed improvement rather than retaining the original claim. If the mean gain remains, examine the matched-seed gains to identify how often the candidate loses and the size of those losses. Distinguish an advantage present across runs from a mean gain supplied mainly by a few unusually good runs. The latter leaves more uncertainty about the benefit of training the configuration again.

Use these findings and the repeated-run mean gain in the [development decision](assess-improvements.md#combine-the-evidence-into-a-development-decision). Before committing substantial extra resources to a gain dominated by a few runs, add runs only if they could settle the choice and the total cost remains low. If more runs are not worthwhile, judge the available mean gain, regressions, and added cost together; variation alone does not rule out a useful change at similar cost.

Five runs give an initial estimate of training variation. Before adding runs, choose their count and seeds, and include all results rather than retaining only favorable runs. Selecting the best of many initializations evaluates a search procedure; include all its runs in the search cost and keep independent test scores outside seed selection. [Dodge et al., 2019][search-reporting]

[adopt-change]: https://developers.google.com/machine-learning/guides/deep-learning-tuning-playbook/scientific#determine-whether-to-adopt-the-candidate-change
[training-seeds]: https://aclanthology.org/D17-1035/
[search-reporting]: https://aclanthology.org/D19-1224/
