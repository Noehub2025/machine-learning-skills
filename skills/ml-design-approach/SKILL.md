---
name: ml-design-approach
description: Design or revise how a machine learning system obtains a required result. Use for complete proposals or choices about data, supervision, models and inference. Also use for component interfaces and configuration search.
---

# Design a machine learning solution

Recommend a solution using project evidence, research and read-only calculations. The caller collects data, calls services, implements and runs experiments.

## Start with the open decision

Reuse supplied facts, instructions and paths. For ongoing work [resume affected decisions](references/project-decisions.md#resume). Locate missing records through project instructions, usually `nh-ml/index.yaml`. Ask only for decisive facts that require the user.

Keep the agreed use, authority and inputs while comparing permitted routes. An internal learning target can change independently. Ask directly if one answer would settle the requirement. For disputed or changed obligations, use the host’s `ml-frame-problem` entry for that decision only. Reuse instructions already in context. If unavailable, ask the owner. Resume with the confirmed terms.

For an **overall design or redesign**, [compare complete solutions](references/complete-design.md). For a **local question**, go to the relevant decision below. Reopen the design only if delivery is at risk.

For local questions, check project findings first. If they suffice, apply them directly. For missing external evidence or alternatives to an overall design, [search paper-methods](references/evidence.md#look-for-alternatives). Always do this before recommending an overall design. If reformulation leaves external questions open, follow [external research](references/evidence.md#external-knowledge).

Go directly to the numbered subsection when available. Otherwise, search the headings in the relevant file. Read one passage at a time. Include the premises, exceptions and calculations that affect the decision. If the output is cut short, resume at the first incomplete line. For further detail, follow links that can resolve a question that affects the recommendation.

## Choose guidance by decision

**Target and solution**

- [Learning target](references/formulation/targets.md) or [teaching signal](references/formulation/teaching.md).
- [Find candidates](references/formulation/candidates.md), [select or repair answers](references/formulation/solve.md), [check coverage and combine sources](references/formulation/coverage.md). For a known loss of candidates, go to §13.4 of the coverage guide.
- [Joint processing](references/formulation/joint.md), [structural representation](references/formulation/structures.md), [dependence, symmetry and constraints](references/formulation/properties.md).

**Data and learning**

- [Missing observations](references/data/observations.md), [data sources and synthesis](references/data/sources.md), [acquisition plans](references/data/acquisition.md).
- [Obtain supervision](references/data/supervision.md), [partial labels, delays and logged actions](references/data/partial.md), [proxies and disagreement](references/data/conflict.md).
- [Allocate labels](references/data/allocation.md) (§6.2 diversity, §6.3 joint information, §6.5 batch size), [schedule sampling or replay](references/data/sampling.md), [revise investment](references/data/investment.md).
- [Pretext tasks](references/data/pretext.md), [transfer and auxiliary feedback](references/data/transfer.md), [primary task benefit](references/data/benefit.md).

**Model and components**

- [Model family](references/models/families.md) (§3 tabular), [representation](references/models/representation.md), [operating limits](references/models/selection.md).
- [Reuse or calibrate](references/models/reuse.md), [correct predictions (§7) or integrate a solver](references/models/hybrids.md), [adapt, merge or replace](references/models/adapt.md).
- [Interfaces](references/system/interfaces.md) (§3.5 failure), [retrieval, ranking and execution](references/system/pipelines.md), [verification and coordination](references/system/coordination.md), [information loss and timing](references/system/dependencies.md).
- [Joint training](references/system/learning.md), [final feedback](references/system/feedback.md), [objectives and updates](references/system/updates.md), [downstream inputs (§13.2) and ineffective feedback](references/system/credit.md).
- [Configuration search and trial budget](references/configuration-search.md).

**Inference**

- [Retrieve evidence](references/inference/retrieval.md), [choose history, examples or measurements](references/inference/context.md), [compress and deliver context](references/inference/delivery.md).
- [Offline work](references/inference/reuse.md), [refinement](references/inference/refine.md), [allocation and stopping](references/inference/stopping.md), [total cost](references/inference/cost.md).
- [Route](references/deployment/routing.md), [escalate or combine](references/deployment/combine.md), [defer or fall back](references/deployment/deferral.md). For probability pooling use §§9.1–9.2, plus §9.3 for logarithmic pooling. For the choice to stack use §9.7. For any fitted weight check [training and evaluation roles](references/system/learning.md#35-fix-the-base-models-and-learn-to-combine-their-predictions) if open. For a selected conventional combiner ask the [specialist](references/evidence.md#specialist-questions) only about open score checks or settings. Reuse verified fit and delivery rules.
- [Share or specialize](references/deployment/sharing.md), [cold start](references/deployment/cold-start.md), [adapt or reset](references/deployment/adaptation.md), [reconsider sharing](references/deployment/revision.md).
- [History and state](references/interaction/history.md), [next observation](references/interaction/information.md), [actions with future consequences](references/interaction/policies.md), [execution and recovery](references/interaction/execution.md).

## Return to the user's decision

Before opening a [specialist](references/evidence.md#specialist-questions), identify the missing judgment. For example, check a conventional estimator's configuration if it could change which solution is feasible. Apply existing project rules directly. A missing measurement alone needs a check by the caller. Explain your recommendation, its strongest alternative when relevant, and what would change your advice. Distinguish expected performance from the reason to test a design first.

For later work, [update the project record](references/project-decisions.md#save-or-revise) and return its location. For discussion or read-only work, give the answer and next step directly. If blocked, retain the supported conclusions and identify the missing fact or measurement and where to resume.
