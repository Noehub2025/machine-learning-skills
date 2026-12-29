# Design a configuration search

Use this guide to select configurations for development trials. Each trial evaluates one configuration. If the question is how to find an answer during prediction, use the prediction method.

## Which settings must change together?

Start with the decision that the trials must resolve. Get the parameter definitions, initial values, ranges and known interactions from the applicable method. Use the validation plan for data allocation, the metric and the conditions for comparison.

For example, [a change in network depth can change the best learning rate](https://developers.google.com/machine-learning/guides/deep-learning-tuning-playbook/scientific#design-the-next-round-of-experiments). For two candidate depths, the question determines which pairs to include.

- To select a configuration, tune the learning rate for each depth. A gain after both changes does not identify the contribution of depth alone.
- To measure the effect of depth at one learning rate, keep that rate and the other settings constant. The result applies only to those settings.
- To investigate an interaction, include [both depths at each of two applicable rates](https://www.itl.nist.gov/div898/handbook/pri/section3/pri333.htm). Keep all other settings constant. Compare the score difference between depths at one rate with the difference at the other rate. If the preferred depth changes, keep both parameters in the search.

If one component changes the input to the next, compare pairs of settings on the full system. The best settings for the individual components can give a poor result together.

## Which configurations are possible?

Select the method or structure first. [Include only the parameters that it uses](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/002_configurations.html). For example, specify a dropout rate only for networks with dropout. Give each optimizer its own range of learning rates. If one value sets a limit on the next, generate the next value inside that limit.

## How many trials can the budget cover?

Use previous results that meet the comparison conditions. For each remaining trial, use a measured cost or an estimate. Keep sufficient time for the comparison that the validation plan specifies at the intended scale.

For example, two learning rates at two depths give four trials. If the two depths take one and three hours per trial, the total on one device is eight hours. With only four hours, compare the depths at one common rate. This comparison cannot show whether the preferred depth changes with the rate.

If a new alternative can change the decision, include its initial configuration. To compare tuned methods, give each method a comparable opportunity to tune the parameters that interact. For example, include the applicable range of learning rates for each depth. If validation favors one method for more work, concentrate trials near its best values. If uncertainty about two existing configurations prevents selection, use the comparison that validation recommends.

If shorter trials decrease cost, use method and validation evidence to assess [early elimination (Li and colleagues, Hyperband, 2018)](https://jmlr.org/papers/v18/16-558.html). For example, apply the proposed cutoff to records from previous full trials. If the cutoff removes a candidate with the best final score, delay elimination. If no cutoff has sufficient evidence, propose fewer trials with full training.

## How will the search select configurations?

If the budget covers all combinations that answer the question, specify them directly. Otherwise, select a method that can use the available time.

- For parallel trials with little prior evidence, use [random search (Bergstra and Bengio, 2012)](https://jmlr.org/papers/v13/bergstra12a.html). Each trial can start independently. Draw one configuration per trial with the parameter dependencies above. For positive values where ratios matter, use equal probabilities for equal intervals on a logarithmic scale.
- If trial results can guide later trials, compare the cost of a new proposal with the trial cost. If trials dominate the cost, propose [Bayesian optimization (Snoek and colleagues, 2012)](https://proceedings.neurips.cc/paper/2012/hash/05311655a15b75fab86956663e1819cd-Abstract.html). This method fits a model to trial scores. One selection rule uses predicted scores and their uncertainty to maximize expected improvement over the best result.

## What changes after the trials?

Use the validation findings on reliability, which configurations to keep and whether more trials are necessary. If more trials are necessary, compare the proposed combinations with the completed trials for each method. If a missing combination prevents an interaction comparison, include that combination next. If a failure shows that two settings are incompatible, remove that pair. An unexplained failure needs diagnosis.

If the best trial is at a [search boundary](https://developers.google.com/machine-learning/guides/deep-learning-tuning-playbook/scientific#identify-bad-search-space-boundaries), identify what sets the limit. Keep physical and task limits. If only one trial covers that region, include a nearby value inside the range to examine the trend. If scores get better toward an arbitrary limit, extend the range in that direction. For example, if successive learning rates doubled up to that limit, propose one more doubling. Keep the previous boundary value for comparison.

Give the proposed configurations or sampling rule, trial counts, costs and conditions for a change or stop. Leave trial execution to the caller.
