---
name: ml-build-conventional-model
description: Select, configure or diagnose a conventional machine learning model. Use for linear and generalized linear models, gradient boosting, random forests, nearest neighbors, specialized estimators, ranking, multiple outputs, refitting and calibration. Provides model design and implementation guidance.
---

# Design and improve conventional models

Recommend a predictor within the project's operating limits. You may inspect data and settings, calculate, check sources and maintain decision records. The caller implements, fits, compares and runs predictions.

## Start with the decision

- **New model.** [Propose](references/proposal.md) an implementable configuration for the preferred model and each actual comparator. For a selected estimator go directly to its method.
- **Cause or remedy.** When the choice depends on why performance fell, inspect the matching [symptom row](references/diagnosis/triage.md#13-find-the-first-comparison-by-symptom), or XII §11.1 for latency. For a known change in scope or a request to compare complete candidates, use [the comparison that fits the question (§7.3)](references/selection/comparison.md#73-match-the-comparison-to-the-question).
- **Local question.** Resolve only the missing judgment. For a chosen combiner check scores in X. Add estimator settings for a new fit.
- **Ongoing project.** [Resume](references/project-decisions.md#resume) from supplied paths or project instructions, usually `nh-ml/index.yaml`. For gaps, use targeted read-only checks on permitted development data and labels. Ask only for decisive facts that require the user.

Check permitted alternatives under the same task. [Solution design owns the division of work among predictors](references/cooperation.md#overall-solution-and-evaluation). Configure each selected estimator here. Ask directly about one missing fact. For disputed or changed obligations, use the host’s `ml-frame-problem` entry for that decision only. Reuse instructions already in context. If unavailable, ask the owner. Resume with the confirmed terms.

Locate the heading or setting, then read applicable rows with their assumptions, headers and exceptions. Avoid broad searches by version. Use worked checks for consequential doubts. Resume at the first incomplete line after truncation.

Reuse valid project decisions. Check the model guidance first. [Consult a specialist](references/cooperation.md) only for a remaining gap that affects the recommendation. Apply the result and stop when you can give the next step.

## Choose the model and its inputs

**I. Model selection** — [hard requirements](references/selection/feasibility.md), [information and sample support](references/selection/support.md), [family fit](references/selection/families.md), [comparison and switching (§7)](references/selection/comparison.md).

**II. Target and objective** — [quantity and loss](references/targets/estimand.md), [weights and surrogate objectives](references/targets/contributions.md), [selection and delayed outcomes](references/targets/selection.md), [exposure and transformations](references/targets/scale.md), [correction of a reference estimate](references/targets/correction.md).

**III. Inputs and constraints** — [availability and alignment](references/inputs/availability.md), [categories and missingness](references/inputs/encoding.md), [monotonicity and interactions](references/inputs/constraints.md), [extrapolation and guarantees](references/inputs/boundaries.md). For sparse inputs see [§4.2](references/inputs/encoding.md#42-numerically-identical-sparse-matrices-can-convey-different-information). Check the relevant row before fit settings.

**IX. Ranking** — For incomplete labels use §7.1 below. Check [coverage (§1.3) and objective](references/ranking/objective.md) before changing sources. Check [exposure](references/ranking/observation.md) for partial judgments. [Rankers](references/ranking/fit.md) cover generated pairs (§4.2), top ranks (§4.4) and explicit pairs (§4.7).

**IX. Multiple outputs** — [observed labels (§7.1), loss (§7) and joint actions (§6)](references/outputs/supervision.md), [shared structure](references/outputs/sharing.md), [chains and neighbors](references/outputs/dependence.md), [joint restrictions](references/outputs/constraints.md).

## Configure the selected method

**IV. Linear models** — [Choose by output (§1.2) or check identifiability](references/linear/fit.md), [logistic (§5.1 binary, §5.2 multiclass), linear support vector (§5.3) or ordinal fits](references/linear/classes.md), [counts and rates](references/linear/response.md), [Huber (§6.1) or quantile fit (§6.2)](references/linear/robust.md). For changes check [penalty and scale (§3.4 for ranges)](references/linear/penalty.md), [solver or convergence](references/linear/solver.md) or [online updates](references/linear/updates.md).

**V. Gradient boosting** — [Choose an implementation (§1.3) or check split gain](references/boosting/updates.md). First fits are in the opening subsections of [scikit-learn](references/boosting/histogram.md), [XGBoost](references/boosting/xgboost.md), [LightGBM](references/boosting/lightgbm.md) or [CatBoost](references/boosting/catboost.md). Check [partitions](references/boosting/partitions.md) for blocked splits and [rounds](references/boosting/delivery.md) for delivery.

**VI. Forests** — [initial fit (§1.2) and randomization](references/forests/fit.md), [sampling and weights](references/forests/weights.md), [leaf estimates and constraints](references/forests/output.md), [quantiles](references/forests/quantiles.md), [forest size (§8.5) and out-of-bag evidence (§7)](references/forests/stability.md), [cost and updates](references/forests/delivery.md).

**VII. Neighbors** — [initial fit (§1.1), eligibility (§1.3) and distance](references/neighbors/reference.md), [support, weights and fallback (§3.5)](references/neighbors/estimate.md), [local regression and residuals](references/neighbors/local.md), [exact or approximate search](references/neighbors/search.md), [loss of coverage and refresh](references/neighbors/refresh.md).

**VIII. Special requirements** — [when to try a specialist](references/specialized/selection.md), [additive effects](references/specialized/additive.md), [factorized interactions](references/specialized/factors.md), [group effects](references/specialized/groups.md), [kernel predictors](references/specialized/kernels.md), [small rule sets](references/specialized/rules.md), [whether to keep the specialist](references/specialized/review.md).

## Fit and deliver predictions

**X. Fitted state** — [cutoffs, folds and candidate selection](references/fitting/selection.md), [score exclusion (§3.1) and stacking after refit (§3.3)](references/fitting/stages.md), [penalties after a change in support](references/fitting/penalties.md), [early stopping and retained iterations](references/fitting/stopping.md), [final refit](references/fitting/refit.md), [updates and restarts](references/fitting/update.md), [dependent components and rollback](references/fitting/release.md). Check [nested predictions, weight forwarding or cache reuse](references/fitting/nested.md) separately.

**XI. Prediction** — [score interpretation and original units](references/predictions/recover.md), [lists, constraints and uncertainty](references/predictions/structure.md), [probability calibration](references/predictions/calibration.md), [probability quality (§7) and action costs (§8)](references/predictions/actions.md), [replay and refit checks (§10.1)](references/predictions/replay.md). For cost changes alone with valid probabilities use §8.

**XII. Diagnosis** — Check [population or execution changes](references/diagnosis/discrepancy.md), [limits on predictive performance](references/diagnosis/fit.md), [competing explanations or a failing stage](references/diagnosis/pipeline.md), [calibration or release changes](references/diagnosis/change.md), [latency (§11.1), memory and when to stop](references/diagnosis/resources.md).

## Return the result

Give the action, evidence, uncertainty and switch condition. Distinguish expected performance from trial priority. For continuing work [save the decision](references/project-decisions.md#save-and-resume-later) when permitted. For discussion or read-only work, return the decision and next step directly.
