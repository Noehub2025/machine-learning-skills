# Exclude infeasible options

Chapter I · **§1** · [§2–3](support.md) · [§4–5](families.md) · [§6–8](comparison.md)

Establish who needs each prediction, which information can reach it and which failures rule a model out. Keep a requirement separate from a property of the current solution.

**Given the features available at prediction time, the supervision available for training and the operating limits, which model and implementation should the project use? What evidence would justify replacing a working model?**

First identify the distinctions that the features already encode and the relationships the predictor must still estimate. Phrase features preserve local word order that word counts discard. Even when the text and linear classifier are the same, the two representations admit different decision rules.

Use this chapter once the task, available information and evaluation procedure are reasonably well defined. If the evidence for an existing choice still holds, go directly to the relevant method chapter. Reopen selection when a new requirement, observation or implementation limit could change the decision.

> **Terms.** The *feature representation* consists of the numbers, categories, sparse vectors or fixed embeddings the predictor receives. A *model family* shares a functional form or learning mechanism. A *configuration* specifies hyperparameters and operating settings. A *candidate* includes feature processing, the model implementation and configuration, fitting and update procedures, output transformations and any fallback. Compare candidates as complete procedures.

**When to broaden the search.** For fixed inputs or a frozen encoder, compare the downstream predictors here. Use `ml-design-approach` to compare complete systems when a proposal changes information sources, supervision or candidate generation, or replaces a conventional predictor with a jointly trained neural model. Use `ml-build-deep-learning` for encoder adaptation or joint neural training.

Consider learning the representation as part of the design when the task calls for joint encoding of raw images, text or multiple modalities, or when a fixed representation loses critical information. For tabular data with ample independent observations and a plausible low-dimensional structure shared by several fields, compare a deep tabular model under the same resource budget to assess the value of learning the representation jointly.

With small tabular samples, consider a tabular foundation model if the task, data dimensions, environment and terms of use match the specific release. Include context processing, device memory and per-batch inference costs. The findings of [Hollmann et al. (2025)](https://doi.org/10.1038/s41586-024-08328-6) on TabPFN apply within the release and tasks studied. Sample size alone cannot establish an advantage.

**Five decisions in model selection**

| Step | Question | Record | Section |
|---|---|---|---|
| 1. Apply hard constraints | What information is available at prediction time? What must the system deliver? Which limits are binding? | Feasible, excluded and unverified candidates with reasons | §1 |
| 2. Check features and support | What remains to learn? How many independent sources support each region? | Main assumptions, weakly supported regions and groups to assess separately | §§2–3 |
| 3. Choose a leading candidate and comparator | Which observation favors one feasible candidate over its strongest alternative? | Expected advantage, its most uncertain premise and the first comparison | §§4–5 and [§7.1](comparison.md#71-identify-the-strongest-feasible-alternative) |
| 4. Verify operation and updates | What limits speed? Can the system meet its budget under load, during updates and on fallback paths? | Quality and cost measurements, hardware, workload and outstanding checks | §6 |
| 5. Decide whether to switch | Is the aim improvement, equivalence or lower cost? Does the evidence meet the prespecified criterion? | Retain, revise, replace or defer, with conditions for reconsideration | §§7–8 |

## 1. Establish which candidates are feasible

### 1.1 Define the prediction that matters

A training row can differ from both a prediction request and the unit of evaluation. One request may contain many candidates to rank. One entity may contribute observations at several times. Establish the following conditions before comparing models.

| Condition | Establish | Implication |
|---|---|---|
| Subject and timing | Who or what receives a prediction, when and with what input cutoff? | Limits eligible features, reference values and past outcomes. |
| Required output | Continuous value, conditional quantile, class, probability, order or related outputs | Determines which objectives, model outputs and transformations can meet the requirement. |
| Target population | Familiar or new entities, future periods or new combinations of values | Determines which historical patterns can transfer and which cases need separate evaluation. |
| Evaluation rule | Primary metric, aggregation unit, observation or group weights, critical subgroups and tolerable deterioration | Specifies which results can change the decision. |
| Operating conditions | Hardware, batch size, concurrency, latency quantiles, throughput, peak memory and update deadlines | Determines whether the whole procedure can run sustainably. |
| Existing design | Version, last fit, dependencies, actual quality and cost | Defines the reference for replacement. |

The required output can change the candidate set. When expectations exist and prediction functions are unrestricted, expected squared error is minimized by the conditional mean and expected absolute error by a conditional median. A real-valued output can serve either purpose only if it estimates the right quantity. For probabilities assess probability accuracy directly. Ranking quality alone cannot establish it. See [Gneiting on point forecasts and scoring functions](https://doi.org/10.1198/jasa.2011.r10138) and [Caruana and Niculescu-Mizil on metrics and calibration](https://doi.org/10.1145/1143844.1143865).

When candidates compete within a query, measure how many relevant items reach the candidate set before choosing a [ranking implementation](https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html) that groups items by query. Reranking can only reorder available items. Estimate the best attainable score on the supplied candidates ([Chapter IX §1.3](../ranking/objective.md#13-separate-missing-candidates-from-recoverable-ranking-loss)). If even perfect ordering cannot meet the requirement, revisit candidate generation with `ml-design-approach`. Otherwise compare the likely gains and costs of improving coverage and improving order. Keep affected requests in coverage counts and in end-to-end evaluation under the agreed rule. Distinguish queries without a relevant item from failures to retrieve one.

### 1.2 Separate infeasibility from uncertainty

| Status | Evidence | Action |
|---|---|---|
| Exclude this design | It requires unavailable information, lacks a mandatory output property or violates a measured hard limit at the specified load. | Identify the failed requirement. Evaluate a revised input, compression scheme or fallback as part of a new complete design. |
| Feasibility uncertain | Input semantics at an interface, peak memory or response time remain unclear. | Check the most likely reason for exclusion first. Stop when the decision is clear. |
| Ready to compare quality | The candidate meets all binding constraints. Remaining cost differences affect preference only. | Measure these costs with quality. Early exploratory quality results cannot resolve feasibility concerns. |

An absent sparse entry can represent zero or an unobserved value. [XGBoost](https://xgboost.readthedocs.io/en/stable/faq.html) treats absent entries as missing in tree boosters and as zeros in the linear booster. If the task distinguishes these states, verify that feature construction, conversion and prediction preserve the distinction. Support for a sparse matrix format alone is insufficient.

For monotonicity, identify the coordinate that the [implementation constrains](https://xgboost.readthedocs.io/en/stable/tutorials/monotonic.html). Changing the original variable may also alter ratios, bins or other derived columns. A constraint on one column need not extend to the delivered prediction as a function of the original variable. Verify the complete mapping for a hard requirement. For a preference, compare the degree of violation and predictive quality under an agreed rule.

### 1.3 Establish comparison priorities

Among feasible candidates, follow the project's priorities. In the absence of other directions, prioritize the predictive quality of the final output in the target population and check for unacceptable losses in important subgroups.

| Project condition | Compare |
|---|---|
| Fixed training and operating budgets | Quality each procedure can deliver after appropriate configuration within budget |
| Required minimum quality | Compute, storage, update and serving costs of reaching and sustaining that quality |
| Practical equivalence established on the primary metric | Subgroup results, resources, update complexity, migration and recovery costs |
| Only one design meets the constraints | Identify what excludes the closest alternative. Confirm that the sole feasible design meets the quality floor. |

If every design violates a hard constraint, identify which information source, output requirement, operating condition or implementation must change. Ranking infeasible designs by accuracy cannot resolve that decision.
