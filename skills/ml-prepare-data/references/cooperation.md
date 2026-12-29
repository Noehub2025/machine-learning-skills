# Resolve a missing decision

## Consult a specialist

Use the project's decision if its conditions still hold. Otherwise identify what remains open after applying the feature guidance. Locate the relevant skill through the host. Read its supplied `SKILL.md` once and follow its instructions. Supply the question, relevant evidence and paths, constraints and result needed. Read further only for requirements or choices that could change the answer. Apply the result to all affected families before deciding whether another consultation is necessary.

If that skill is unavailable, use sufficient project evidence, local guidance or permitted research. Keep unresolved choices conditional. Carry on with independent work. Never assume a planned capability is installed. Ask the user about intended results, permitted use or a tradeoff only when the answer is unavailable elsewhere and matters now.

## Sources and models

- When eligibility depends on the meaning, version, correspondence, coverage or timing of observations, check the project's definitions and audit. Use `ml-audit-data` if the remaining question can be investigated from available evidence. Specify the case and proposed use. If the necessary records are absent, identify what to obtain and how it changes eligibility. For a predictive relationship, [investigate the domain](evidence.md#discover-predictive-information).
- For categories, missingness and sparse values, establish which distinctions must survive [storage and conversion](computation/inputs.md#23-preserve-relevant-missingness-states-during-storage-and-transmission). If the proposed conversion already merges two required states, reject it. When a verified alternative preserves them within budget, use it. Check the [learner's requirements](content/delivery.md#73-combine-features-according-to-the-learner) when combining inputs.
- Use `ml-build-conventional-model` if a specific estimator, version, input adapter or fitting rule could change the choice and the project has not established its behavior. Supply the fields, meanings, conversions and open setting. Apply the answer to training and prediction. Preserve fixed inputs and report any incompatibility.
- Use `ml-design-approach` when an unresolved choice of sources, target, predictor or combination changes the solution. Name the information at risk or the feasibility constraint. Ask which routes remain suitable. Retain shared inputs and specify the differences for each viable model. Reuse an existing search plan when joint settings compete for a budget.

## Independent learned features

For a reusable representation, preparation leads. Specify what it must retain, the intended comparison, eligible examples, fitting boundaries, output and checks. For a frozen encoder, use its documented settings and the [extraction procedure](content/extraction.md#4-use-frozen-pretrained-encoders-to-generate-inputs-for-conventional-models) first. Use `ml-build-deep-learning` if a remaining choice of encoder, training signal, preprocessing, extraction point, pooling, normalization or trainable parameters changes the representation. Apply the answer to extraction, alignment and reuse. Include fitting and refresh rules for a trained extractor.

When the final task updates the encoder jointly with the predictor, model development leads. Supply the source structure, availability, example alignment and transformations outside the learned computation. Reconsider cached values if parameters, views or required gradients change. Distinguish [upstream scores as inputs](fitting/scores.md) from an ensemble of independent predictions. The caller implements and runs authorized work in both cases.

## Eligibility and evaluation

Reuse approved partitions, exclusions, feedback and refresh rules. If the evaluation unit or permitted information remains open and affects construction, use `ml-design-validation` before specifying the affected fit. Supply the prediction population, shared entities, time boundaries and available labels. Apply the resulting rules to [each fitted stage](fitting/scope.md#21-trace-every-data-dependent-operation-back-from-the-final-inputs), including defaults and selection. While waiting, specify independent steps and how the partition would enter the fit.

For an open comparison, ask which evidence would distinguish the alternatives. Reuse the agreed metric and protocol. For adoption or interpretation after results exist, supply the change, alternatives, selection history, affected cases, results and costs. A successful input check or better reconstruction alone cannot establish predictive benefit. Keep evaluation fits separate from final fits.
