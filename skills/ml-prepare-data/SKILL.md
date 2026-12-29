---
name: ml-prepare-data
description: Design features for a prediction task, specify how to construct, fit and reuse model inputs, or diagnose incorrect feature values. Use for feature discovery, example and label alignment, transformations, history, aggregation, learned features and feature selection. Gives implementation and verification guidance.
---

# Design and check model inputs

Use the task, permitted information, project evidence and prediction method to decide what the model should receive. Give the caller a design, implementation instructions or a diagnosis. The caller writes code, runs analyses, fits transformations, trains models and produces data. Treat the operations in the references as guidance for that work. Maintain reusable project decisions when permitted.

## Start with the request

- For a **complete design** or a substantial revision, [develop and prioritize feature families](references/feature-plan.md). Consider different sources of predictive information before you choose which constructions to specify in detail.
- For a **specific choice**, go directly to the relevant passage below. For a settled design or a failure, [specify the computation or trace the discrepancy](references/implementation.md). Reopen only decisions affected by the finding.
- For ongoing work, [resume the affected decision](references/project-decisions.md#resume). Start with supplied facts and paths. Otherwise follow the project instructions, usually to `nh-ml/index.yaml`. Ask only for a decisive fact that only the user can supply.
- If knowledge of the process could change the inputs, [investigate domain relationships](references/evidence.md#discover-predictive-information). For a transferable method, [consult the optional paper library](references/evidence.md#look-for-a-reusable-mechanism) if useful.

If the trigger or cutoff is unclear, ask which decision needs the result and when. Keep separate uses distinct. Once settled, verify timely access. Establish the expected requests from trigger evidence independent of successful processing. Can it reveal requests missing from both the computed inputs and the results? If unsure, leave coverage open. A source gap first calls for a construction check. For disputed or changed obligations, use the host’s `ml-frame-problem` entry for that decision only. Reuse instructions already in context. If unavailable, ask the owner. Resume with the confirmed terms.

Use the project evidence first. Choose one unresolved decision. For a reference with several sections, locate the relevant heading and the next heading before requesting the text. Read only the applicable passage with its opening conditions, definitions, calculations and exceptions. If output is truncated, resume at the first incomplete line.

Apply the answer across families that share its conditions. For sparse storage or missing markers start with [the receiving interface](references/computation/inputs.md#23-preserve-relevant-missingness-states-during-storage-and-transmission). [Consult a specialist](references/cooperation.md#consult-a-specialist) only for a missing decision. Stop when you can give the next step and its conditions.

## Find the decision

**Predictive information**

- [Available observations and domain mechanisms](references/design/evidence.md) (§1.3 coverage, §2 prior knowledge), [exploration with development data](references/design/exploration.md), [which relationships to compute explicitly](references/design/representation.md) or [what to try first](references/design/priorities.md).

**Examples and observations**

- [Prediction requests §1.1 and output keys §2.1](references/examples/requests.md), [duplicates, revisions or uncertain links](references/examples/identity.md), [expand into instances or windows](references/examples/instances.md), [label scope and timing](references/examples/labels.md) or [check membership and counts after joins](references/examples/coverage.md).
- [Shared quality problems](references/observations/quality.md), [blank, absent or inapplicable values](references/observations/missingness.md), [measurement limits and corrections](references/observations/measurements.md), [what partial data establish](references/observations/bounds.md), [imputation](references/observations/imputation.md) or [fallback and delivery coverage](references/observations/fallback.md).

**Values and relationships**

- [Matrix size or locating an unexplained loss (§3.1)](references/transforms/matrix.md), [units, scales and nonlinear transforms](references/transforms/scales.md), [bins and cycles](references/transforms/bins.md), [category codes](references/transforms/categories.md) or [sharing across rare and new categories](references/transforms/sharing.md).
- [Pair inputs](references/interactions/pairs.md), [screen and assess interactions](references/interactions/search.md), [check rare combinations and domain formulas](references/interactions/support.md), [choose calculation order and denominators](references/interactions/order.md) or [choose references, deviations and residuals](references/interactions/reference.md).
- [Reconstruct history at a cutoff (§2.1 for the decision, §2.3 for availability)](references/history/cutoffs.md), [define windows and retain order](references/history/windows.md), [weight, smooth or resample over time](references/history/time-scales.md), [handle gaps and unconfirmed outcomes](references/history/gaps.md) or [check historical reuse](references/history/reuse.md).
- [Choose members, neighbors or paths](references/relationships/members.md), [weight contributions and aggregate](references/relationships/aggregation.md) or [handle incomplete groups](references/relationships/incomplete.md). For changing groups, establish eligible versions before weighting.
- For text, images or signals, [choose units and resolution](references/content/units.md), [extract explicit or frozen features](references/content/extraction.md) (§3 or §4), [match or pool](references/content/alignment.md) (§5.4 for unmatched units and denominators, §6 for pooling) or [deliver features](references/content/delivery.md) (§7.1 for alignment, §7.3 for combining inputs).

**Fitting and feature selection**

- Resolve [open evaluation restrictions](references/cooperation.md#eligibility-and-evaluation) if they change which data can enter a fit. For [eligibility](references/fitting/scope.md), use §1.1 for timing, §2.1 to trace a fit or §2.4 for external data.
- For [label-derived values](references/fitting/exclusions.md), use §3.1 for training and evaluation holdouts, §4.2 for priors and denominators or §4.4 for sparse support. For [upstream scores](references/fitting/scores.md), follow exclusions through each fitted stage. For [saved state](references/fitting/state.md), use §6.1 for training values and prediction mappings or §6.3 for updates and reuse after a refit.
- [Define the comparison and limit the search](references/selection/search.md), [assess reliance, substitutes and complementary features](references/selection/value.md), [compress and check stability](references/selection/compression.md) or [estimate net savings and decide whether to switch](references/selection/cost.md).

**Reproduction and change**

- [Trace actual inputs, alignment and order (§§2.1–2.2)](references/computation/inputs.md), [locate training and prediction differences](references/computation/comparison.md), [cache or recompute affected results](references/computation/reuse.md) or [handle corrections, backfills, recovery and compatibility](references/computation/updates.md).

## Return the decision

Give the construction, reasons, conditions and next check that answer the request. State which results would change the choice. Distinguish a proposed check from a check someone ran. For work that others must continue, [save or revise the decision](references/project-decisions.md#save-a-feature-decision). For discussion or read-only work, answer directly and identify any open decision.
