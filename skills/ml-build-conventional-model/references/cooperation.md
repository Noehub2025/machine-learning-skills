# Resolve an open question and return to the model

Identify the fact or choice still missing after checking the project and the applicable model guidance. If it could change the answer, locate the named skill through the host. Load its supplied `SKILL.md` once and follow its instructions for that question. Supply the open decision, constraints, evidence and paths. Reuse instructions already read. Apply the result to each affected choice, then resume the model decision.

## Inputs and related models

- Use `ml-audit-data` for unresolved facts about meaning, timing, coverage or reliability. A missing fact that only the user can confirm calls for a focused question.
- Use `ml-prepare-data` when a required feature needs a new construction or fitting rule. Return the estimator's input requirements to the feature designer. If existing features still satisfy them, reuse the feature plan. Check which upstream predictions are eligible [here](fitting/stages.md#31-identify-the-outcomes-to-exclude). Revisit feature design if a changed source, cutoff or transformation alters what a value represents.
- Use `ml-build-deep-learning` for an open neural design question that changes the predictor's inputs or viability. For fixed embeddings, compare predictors on those inputs. Reopen the encoder choice only if the task allows it and the evidence warrants a change.

## Overall solution and evaluation

First check what the predictor can achieve with the available information. For ranking, distinguish [missing candidates from ordering errors](ranking/objective.md#13-separate-missing-candidates-from-recoverable-ranking-loss). Use `ml-design-approach` to reconsider a source, supervision, division of work or combination of predictions across models, folds or seeds. Ask about the affected choice. A change within a fixed candidate pool or a forest's own aggregation can stay here. For a selected combiner, resolve only open questions about its inputs, estimator, fit or delivery.

Give model-specific starting values and adjustment signals here. Use `ml-design-approach` for a systematic search across conditional choices or a shared search budget. Provide the settings that interact and which combinations are feasible.

Apply the project's split and evaluation rules to fitting, stopping, refitting and delivery. Use `ml-design-validation` only for a missing rule or interpretation, such as which labels can select a threshold or assess a recalibrated score. Supply each stage's data use. Resume with the eligible records, required isolation and scope of the conclusion. A missing measurement under an agreed protocol calls for a check by the caller.

## Missing external evidence

Separate a property of the algorithm from a library's behavior in a specific version. Check the project's version and relevant documentation or source when that distinction would affect the answer. Cite the applicable source for a consequential claim. Do not transfer a setting between implementations on the strength of its name alone.

For an external question that remains material, reuse project research under its recorded conditions. Use `ml-research` for the missing evidence, including an unfamiliar method the user requested or a requirement that the covered methods cannot meet. Ask for the mechanism, assumptions, support for the starting configuration and limits relevant to the choice. Return to the model comparison. Keep unsupported settings conditional. Link any new research record and report an incomplete save.

If a specialist is unavailable, continue with sufficient project evidence and permitted sources. Identify any remaining limitation. Only the caller's measurements can establish performance on this project.
