# When to share or specialize

Chapter XV · §§1–6 · [§§7–9](cold-start.md) · [§§10–13](adaptation.md) · [§§14–16](revision.md)

**Which capabilities can serve different entities, sources, or tasks, and which differences should a system preserve? When new information arrives, how should inputs, parameters, statistics, or task state change the prediction? When does the change take effect, whom does it affect, and when should the system retain or reset it?**

Two decisions organize this chapter. The first concerns how to organize capabilities, from one shared model through explicit conditioning and partial sharing to separate models. The second concerns how new information affects predictions. A system can use an existing capability directly, read history and support examples, update permitted components, or continue adapting as feedback arrives. These choices can be combined. A shared backbone can maintain entity-specific state, and a model with fixed parameters can change its prediction when given new support data.

The available information and the time at which it arrives govern both choices. At the first prediction deadline the system might have only the current input, or it might already have entity attributes, unlabeled observations, or a few labeled examples. Outcomes and other feedback may arrive only after that first answer. Identify what each stage can use and whether the resulting state belongs to a request, entity, source, task, or whole model.

Start with a competitive existing capability. Sharing can enlarge the evidence available and save repeated learning and maintenance. Specialization can accommodate requirements that one shared component cannot satisfy together. Adaptation can use new evidence to improve current or future results. Compare first-use performance, incremental gains after adaptation, retention of other capabilities, and full cost.

| Related work | What it establishes | Decision in this chapter |
|---|---|---|
| Task requirements and [Chapter I](../formulation/targets.md), [II](../formulation/candidates.md), and [III](../formulation/joint.md) | Targets, entities, candidate space, relationships, and constraints | Which targets can share a capability, and which identities, structures, or requirements need distinctions? |
| [Chapter IV](../data/observations.md), [V](../data/supervision.md), and [VI](../data/allocation.md) | Observations, supervision, feedback timing, and data allocation | Which records support sharing or adaptation, and when is the evidence sufficient? |
| [Chapter VII](../data/pretext.md) | Auxiliary tasks, pretraining, teachers, and privileged training information | Which capabilities transfer, and should the system learn in advance how to use new information? |
| [Chapter VIII](../models/families.md) and [IX](../models/reuse.md) | Candidate models and reusable capabilities | Which parts are shared, specialized, or adjustable under new conditions? |
| [Chapter X](../system/interfaces.md) and [XI](../system/learning.md) | Component interfaces, learning objectives, and fixed parts | What input, state, feedback, and update interfaces are needed? |
| [Chapter XII](../inference/retrieval.md) | History, examples, records, and tool observations available at prediction | How should prediction use this information for the current entity or task? |
| [Chapter XIII](../inference/reuse.md) | Precomputation, per-case effort, and stopping | Are preparation, updating, loading state, and reuse worth their costs? |
| [Chapter XIV](routing.md) | Case assignment, cascades, combination, and deferral | How should specialists be built and maintained, and which permitted route handles failed adaptation? |
| [Chapter XVI](../interaction/history.md) | Further queries, measurements, and actions that influence outcomes | What missing support or feedback could an authorized acquisition procedure obtain? |

The decision may concern one entity-specific correction or a complete design for cross-source sharing, cold start, and continued updating. Specialist work specifies architectures, parameter settings, optimization, training code, and validation protocols.

## 1. Define the units, targets, and timing of sharing and adaptation

**Who uses the shared capability, where do the differences lie, what is available at first and subsequent predictions, and which changes may carry forward?**

### 1.1 Distinguish entities, sources, and tasks

An *entity* has attributes, history, or state that need to remain associated over time. A *source* describes the conditions under which observations were collected, processed, or used. A *task* specifies the inputs and the result to produce. Any subset of the three can change.

Record identifiers and scope. Is the entity identifiable across requests? Does the source denote a device, institution, channel, or time condition? Does the task have its own target, label space, or loss? A source can contain many entities and one entity can appear across sources. Tasks can share inputs while predicting different outcomes. Use existing data audits to connect group names to actual input or outcome differences before choosing an input condition, local state, or specialist.

### 1.2 Align the targets and meanings of the results

Check target entity, prediction time, units, labels, conditions, and error costs. Identical field names or class codes may have different meanings. Preserve those meanings with explicit conversion or task identifiers. For the same target, compare shared, conditional, and locally corrected predictions. Different targets can share representations while retaining their own outputs and losses. Distinct constraints or information permissions need suitable task interfaces.

When classes, answer spaces, or structures change, verify that the interface can express them. Support examples supplying a new label help only if the model can use the mapping. Distinguish semantic labels, local class indices, and a fixed output head. Chapters [II](../formulation/candidates.md) and [III](../formulation/joint.md) address answer spaces and structure.

### 1.3 Identify the actual capability to share

Candidates include input representations, pretrained backbones, feature transformations, parameters, prediction heads, task priors, initializations, adaptation rules, statistics, or memory structures. Name the shared artifact. A common representation reuses input interpretation. A common output mapping also assumes adequate commonality in how the target depends on that representation. A shared initialization can precede independent updates. A shared adaptation rule lets tasks use support through a common procedure.

Rules, formulas, and solvers may also transfer. Use [Chapter IX](../models/reuse.md) to establish the conditions under which they remain reliable. Specify which inputs, parameters, state, and delivery requirements remain specific to each entity or task.

### 1.4 Inventory evidence by the first prediction deadline

Start with when the system must deliver. Distinguish record creation, outcome occurrence, and actual access. At each stage the system may use only information already available and permitted.

| Conditions before first delivery | Route available now | What else to specify |
|---|---|---|
| Current input and existing model only | Predict directly with permitted instructions or conditions. Compare single-example adaptation if a suitable self-supervised objective exists. | First-use quality, adaptation time, absent history, and fallback |
| Entity attributes or source/task description | Condition the prediction or select shared and specialized parts | Missing identity, unknown values, and new combinations |
| Unlabeled target records | Use input statistics, a support distribution, or appropriate adaptation | Whether the full batch is accessible and whether the adaptation objective tracks task quality |
| Labeled target support | In-context learning, construction of prototypes or readouts, or permitted parameter updates | Relation of support to query records and time required |
| History and persistent state | Read valid state or update it from new evidence | Ownership, version, validity window, and reuse |
| True labels arrive only after the first answer | Use a first-answer route that stands on its own | Later outcome linkage, updates, and subsequent predictions |
| Necessary information requires interaction | Use a qualifying current capability or authorized alternative | [Chapter XVI](../interaction/history.md) decides whether and how to acquire it |

First and later predictions can use different mechanisms. Use a shared prior or readable attributes until labeled support actually arrives. Design both stages to cover an entity's transition from no history to accumulated feedback.

### 1.5 Check whether identities are visible in practice

A known identifier can condition, index, or own state. Record whether an interface supplies it, a join recovers it, or a model infers it from current input. Inference adds uncertainty and cost. A lookup for known entities needs a shared start or observable attributes for newcomers. An entity changing sources may invalidate part of its old state. Check whether a model can compose familiar conditions in a new combination.

If the true source becomes known only later, predict from then-visible features and use the later identity for analysis, supervision, or updates. Routing to a specialist on that basis needs an obtainable prior judgment.

### 1.6 Specify state ownership and lifetime separately

State may belong to the whole model, task family, source, entity, session, or request, and may live for one computation or persist indefinitely. One entity's state can expire with a session while a task adaptation spans many entities. Inventory parameters, statistics, prototypes, support examples, posteriors, retrieval memory, and optimizer state. Their provenance and expiry can differ.

State what will initialize the next update, including the update process itself where retained. Discard temporary changes or persist them within a defined scope. [Section 13](adaptation.md#13-define-the-scope-reuse-and-reset-of-adaptation-state) defines storage, merging, replacement, and reset. First establish which future predictions this information may affect.

### 1.7 Distinguish established conditions, sharing hypotheses, and adoption evidence

Identity, task definitions, information timing, feedback mechanisms, permitted changes, and computational interfaces determine what can run. Whether a representation transfers, local differences persist, support improves prediction, or an update damages other capabilities needs outcome evidence. State why a candidate is plausible and what would justify adoption, narrower scope, or replacement. Identify whether the missing evidence concerns current entities, comparable cross-source records, new-task support, or long-term post-adaptation performance.

## 2. Choose a route from common capabilities, differences, and new information

**Should the model remain unified, use conditions, retain specialist components, or separate the models? When does new evidence enter through an input, a temporary update, or persistent state?**

### 2.1 Establish a competitive reference for the intended delivery

Include real inputs, existing representations and models, required postprocessing, information, and available computation from Chapters [VIII](../models/families.md)–[IX](../models/reuse.md) and [XII](../inference/retrieval.md)–[XIII](../inference/reuse.md). Examine existing and new entities and tasks separately. Good overall performance with poor first responses suggests a cold-start issue. No improvement as records accumulate suggests a problem using history. Gains in one group at another's expense call for examining sharing and update scope.

Locate what must change, such as input interpretation, entity conditions, target mapping, calibration, current knowledge, or a mechanism evolving over time. Compare extra context, local state, parameter adaptation, or an alternative capability against that specific gap.

### 2.2 Choose a sharing structure

| Established condition | Candidate structure | Benefit | Conditions and added costs |
|---|---|---|---|
| Compatible targets and common data support all parts | One shared capability | Pool information and avoid duplicate models and updates | Adequate capacity, data coverage, and quality in required groups |
| Differences relate to observable entity, source, or task descriptions | Explicitly condition the shared model | Learn commonalities and conditional differences | Conditions available at prediction, behavior for unknowns and new combinations |
| Input interpretation transfers but output mapping or local mechanism differs | Shared backbone with dedicated heads, modules, or corrections | Reuse the main capability and localize differences | Identifiable role, data, and compatible versions |
| Sparse local records with reliable information from related entities | Shared prior and local deviations, hierarchical modeling, or partial pooling | Borrow strength, adjust locally as evidence grows | Justified grouping and sufficient evidence for local flexibility |
| Different goals, information, or mechanisms repeatedly limit sharing | Separate models at the relevant boundary | Meet distinct requirements and reduce interference | Sufficient evidence per part and additional development, deployment, and upkeep |
| Records must remain distributed and a useful capability can be shared | Distributed or federated learning within agreed arrangements | Collaboratively build a capability while records stay local | Communication, participant availability, and an independently chosen personalization scope |

Structures can coexist. For example, supply entity attributes to a shared backbone, use source-specific intermediate statistics, and return task-specific head outputs. Choose by the differences to preserve and gains from reuse. [Chapter VIII](../models/families.md) develops the architecture.

### 2.3 Choose adaptation from available information and permitted changes

| Information and operating conditions | Mechanism to compare | Benefit | Cost or requirement |
|---|---|---|---|
| Existing model can use the current input | Predict with fixed configuration | Fast first answer, little state or maintenance | Establish scope over new entities, sources, and tasks |
| History, support, or demonstrations can be read | Conditioning, in-context learning, neighbors, or prototypes | Current predictions change with new evidence, with task isolation | Consumer understands support and input/reading costs are affordable |
| Target data support a limited update and preparation time exists | Update readout, calibration, statistics, prompts, or adapters | Localize the change | Data quality, update interface, and local overfitting |
| Target differences involve existing representations and evidence and resources suffice | Broader adaptation | Reorganize a limiting capability | Update costs, retention, and version switching |
| Current unlabeled observations have structure and a suitable objective | Runtime statistics, self-supervision, or another justified update | Use already arrived inputs | Actual batch, order, objective relationship, and deadline |
| Outcomes or feedback arrive over time | Post-prediction, periodic, or continual updates | Use new operating evidence | Label delays, selection, forgetting, and state scope |
| Related historical tasks and recurring few-example adaptation | Learn the support-use or update procedure in advance | Amortize recurring adaptation | Representative task variation and sufficient gains to repay development |

“Few-shot” describes data availability, meta-learning describes how adaptation capability was built, and test-time adaptation describes timing. Specify each separately and combine them into an executable procedure.

### 2.4 Connect the sharing structure and adaptation procedure over time

A unified model can read entity history, a partially shared model can freeze all parameters, and separate models can start from a common initialization. Map the first prediction's dependencies in order. Obtain conditions, read existing state, perform permitted preparation or updates, then predict. Separately identify what later feedback may change and the first affected prediction. Work that cannot finish by the first deadline belongs to a later stage or authorized alternative.

Updating from examples before a prediction can affect that prediction. Updating from the current input after release primarily affects subsequent requests. A transductive procedure that needs a whole target batch requires that batch to exist before it runs.

### 2.5 Set the scope of change by the relationship to improve

Compare reading new facts or history directly when they complete the input. Changed label proportions or scales may call for output or statistical correction. Changes to representation or wider capabilities can justify broader parameter updates. Match local flexibility to the available data. Identify the variation that each extra degree of freedom should represent and the evidence for it. With ample stable target data, compare fully supervised adaptation and separate modeling.

Poor performance can arise from training allocation or task weights. Examine coverage, learning objectives, visible information, and model capacity before changing the sharing structure.

### 2.6 Define behavior for unknown identity, insufficient data, and failed adaptation

Use shared capability and readable attributes for an entity with no history, an established support-free route when examples are missing, and an authorized common state or explicit uncertainty for unreliable identity. Retain a valid prior configuration if an update misses its deadline, feedback lacks quality, or the change fails to improve results. Define a start for unreadable, expired, or incompatible specialist state ([Section 13](adaptation.md#13-define-the-scope-reuse-and-reset-of-adaptation-state)).

Use authorized referral or fallback from [Chapter XIV](routing.md) if the result cannot qualify. Tell [Chapter XVI](../interaction/history.md) what further information could change the adaptation choice if an observation must be acquired.

### 2.7 Use the sections needed for the decision

Section 3 establishes common evidence and differences. Sections 4–6 compare unified, conditioned, partially shared, and separate models. Sections 7–9 cover first predictions, support as input, and learning adaptation in advance. Sections 10–12 cover target-data updates, prediction-time adaptation, and later feedback. [Section 13](adaptation.md#13-define-the-scope-reuse-and-reset-of-adaptation-state) specifies ownership, lifetime, reuse, and reset. Sections 14–16 compare gains and costs, diagnose failures, and specify the deliverable. A local choice should still identify shared and specialized parts, information timing, when a change takes effect, and whether state persists.

## 3. Identify relationships worth reusing from observed differences

**What common evidence supports sharing, which differences should be retained, and what evidence is missing for the intended target setting?**

### 3.1 Relate recorded groups to real changes

Check whether entity, source, or task identifiers correspond to differences in inputs, measurement, missing fields, label semantics, frequencies, target relationship, decision costs, or accessible information. Conditions can vary within a source and overlap between sources. Measure the contribution of a source identifier that merely records ownership. Supply the actual condition when the identifier reflects a known measurement or task rule.

Relate changes over time, location, and collection conditions to deployment. WILDS brings several real distribution shifts into one evaluation framework and distinguishes within-source results from performance under the target conditions ([Koh et al., 2021](https://proceedings.mlr.press/v139/koh21a.html)).

### 3.2 Check comparability of inputs, labels, and information conditions

Align units, encoding, entity joins, label horizons, sampling rules, and cutoffs. Data preparation or task conditions may resolve interface differences. Different label meanings need separate definitions or justified mappings. Then examine the remaining differences.

Consider independent entities and tasks, label coverage, repeated measurements, and raw record counts separately. Numerous correlated observations of one entity may contain little variation for its local parameters. A large set of sparsely observed entities may offer substantial common evidence. Distinguish sparse feedback, hard-to-observe labels, and unequal training opportunities from insufficient model capability before changing coverage, task weights, conditioning, or specialization. Chapters [V](../data/supervision.md)–[VI](../data/allocation.md) address supervision and allocation.

### 3.3 Form a target-relevant hypothesis about transfer

Specify what transfers and how it helps the target, such as an input encoder, representation, distribution around which local parameters vary, or common adaptation rule. Evidence can come from readouts on existing representations, conditional comparisons of joint and local models, gains from adding a source, or transfer between entities or tasks. Input correlations suggest relationships. Outcomes and task costs determine their value.

For binary classification in the domain-adaptation analysis of [Ben-David et al. (2010)](https://link.springer.com/article/10.1007/s10994-009-5152-4), omitting finite-sample terms, the population bound has the form

$$
\varepsilon_T(h)\leq\varepsilon_S(h)+\tfrac12 d_{\mathcal H\Delta\mathcal H}(\mathcal D_S,\mathcal D_T)+\lambda^*,\qquad
\lambda^*=\min_{h'\in\mathcal H}[\varepsilon_S(h')+\varepsilon_T(h')].
$$

The terms are source error, the discrepancy between input distributions as measured by disagreements in the hypothesis class, and the smallest joint source and target error attainable by one hypothesis. Unlabeled inputs can help estimate the discrepancy. Assessing the joint error requires evidence on target outcomes or assumptions about their relationship to the source. A large joint-error term leaves little assurance from reducing input discrepancy. Check both input similarity and the ability of one predictor to serve both targets.

### 3.4 Seek evidence that distinguishes types of change

| Observed or mechanistically supported change | Response to compare | Conditions to verify |
|---|---|---|
| Encoding, units, sampling, or measurement interface changes | Align inputs, retain measurement conditions, add source-specific processing | Conversion preserves relevant information and identifies residual variation |
| Input frequencies change and the conditional target relationship is stable | Retain common predictor, extend coverage, or reweight for target inputs | Source support for target inputs and identifiable stability and weights |
| Class proportions change while inputs conditional on class remain stable | Correct for label shift, update target prior or postprocessing | Aligned classes, stable conditionals, support, and estimable proportions |
| Target relationship changes for the same visible input across conditions | Add conditions, local head, correction, or specialist | Distinguishing condition available at prediction and sufficient feedback |
| Goals, label space, or constraints change | Reuse transferable parts, replace output interface, or redefine task | New supervision, label mapping, and expressible answer space |
| Source mix and temporal states keep changing | Retain state, adapt in actual order, or update periodically | Feedback, duration of change, and continued usefulness of older state |
| Input differences detected but target outcomes unknown | Retain supported scope and test adaptation under explicit assumptions | Evidence about target relationship or new feedback to judge quality |

Under covariate shift, the input distribution changes and the conditional outcome distribution remains stable. Under label shift, class proportions change and class-conditional inputs remain stable. Establish the relevant assumption, support, and estimability. Unlabeled target observations describe inputs. Changes in outcome relationships require additional assumptions, knowledge, or feedback. [Section 10](adaptation.md#10-update-parameters-or-statistical-state-from-authorized-target-data) addresses correction and target updates.

### 3.5 Preserve or suppress differences according to prediction needs

A varying, target-irrelevant factor may warrant reduced dependence on source. A source condition that explains labels, noise, or task requirements may belong in an explicit input, dedicated statistic, or local module. With labeled source and unlabeled target data, compare domain-adversarial or statistical alignment. Domain-adversarial training preserves source-task prediction while reducing domain discriminability in the representation ([Ganin et al., 2016](https://jmlr.org/papers/v17/15-239.html)). [Chapter VII, Section 13.3](../data/benefit.md#133-decide-which-domain-conditions-to-retain-and-which-to-suppress) covers the domain predictor and reversed objective. Verify target-data availability and compatibility of output relationships.

Reduced domain discriminability and accurate target predictions need separate evidence. [Zhao et al. (2019)](https://proceedings.mlr.press/v97/zhao19a.html) analyze limits of invariant representations when conditional relationships or label distributions differ. Identify what to align, what to retain, and whether the prediction stage can still use the relevant signal. Assign shared and specialized representations to specific consumers when both are needed. [Chapter VIII](../models/families.md) and [Chapter XI](../system/learning.md) handle architecture and alignment objectives.

### 3.6 Locate negative transfer by task and interaction

If sharing harms a required task or entity group, define a comparator with comparable data, existing capabilities, and computation. New tasks may also change training opportunities, capacity, or loss weights. Separate those changes. Investigate incompatible targets, insufficient representations, source dominance, sparse local observations, different objective scales, or shared updates overwriting useful behavior. These explanations call for different changes to conditions, resource allocation, objective coordination, or sharing depth. [Chapter VII, Section 14.5](../data/benefit.md#145-match-the-remedy-to-the-source-of-conflict) covers gradient conflict. [Chapter XI](../system/learning.md) handles objective coordination.

Where group quality matters, group distributionally robust optimization minimizes the worst expected loss among predefined groups, $\min_\theta\max_{g\in\mathcal G}\mathbb E_{(x,y)\sim P_g}[\ell(\theta;x,y)]$. [Sagawa et al. (2020)](https://arxiv.org/abs/1911.08731) emphasize the role of regularization in worst-group generalization. This changes the shared model's training tradeoff and can be compared with specialist models. Define groups, coverage, and acceptable exchanges of performance. Show aggregate gains and local harm and honor independently required group constraints.

### 3.7 Separate generalization, transfer, and adaptation by target-data availability

With no target records, compare direct use of established capabilities under new conditions. Broader coverage, pretraining, or conditioning may help generalization. Selecting a model on target labels requires those labels at development time. If unlabeled target inputs, labeled support, or continuing feedback become available, specify whether each serves preparation, the current request, or later updating. Learning across existing tasks and transferring to a new one can coexist.

DomainBed compares domain-generalization methods under unified conditions, emphasizing information used for model selection and a competitive empirical risk minimization reference ([Gulrajani & Lopez-Paz, 2021](https://arxiv.org/abs/2007.01434)). Compare extra mechanisms on what information they can actually use. Deliver the sharing hypothesis, necessary distinctions, available target evidence, and gaps before choosing structure in Sections 4–6 or adaptation in Sections 7–12.

## 4. Use one capability and supply necessary conditions explicitly

**Which entities, sources, or tasks can use one capability, and what conditions must it see to express the required differences?**

One model can apply the same prediction rule to common inputs or condition that rule on entity attributes, source conditions, or task descriptions. Both designs share knowledge and parameters. Specify the common responsibility and how the model recognizes current requirements.

### 4.1 Establish a unified deployment for the common responsibility

Where outputs have the same meaning, input interfaces are compatible, and common training data support the relevant groups, compare a single deployment. It could be one tabular model, a common readout of a frozen representation, or a pretrained neural model covering the modalities and tasks. Use [Chapter VIII](../models/families.md)'s model choice and determine its scope and conditioning information here.

Pooling pertinent evidence can reduce repeated model training, deployment, versioning, and maintenance. Sparse groups can use representations or predictive relationships learned elsewhere. Multitask learning uses related tasks' signals to build representations ([Caruana, 1997](https://doi.org/10.1023/A:1007379606734)). Check that those representations serve each required output. A common model also divides capacity and service resources among duties formerly assigned to separate models. Replacing several full models with one of the same size differs from reallocating their total capacity to a larger shared model. Compare each complete budget and all required quality levels.

### 4.2 Give the shared model observable conditions that explain the differences

Supply the current input together with relevant conditions. These may identify attributes, measurement configuration, task, output requirements, allowed actions, confirmed preferences, or environment state. Explain whether each condition changes interpretation of the input or how it should be used in the result.

| Condition | Shared arrangement | Evidence needed before prediction |
|---|---|---|
| Entity attributes and current state | One rule uses them to distinguish entities | Timely attributes with comparable meanings |
| Source, measurement, or recording method | Supply source or interpretable measurement configuration | Identifiable source and configuration matched to the record |
| Current task and output definition | Predict or generate according to a task specification | Defined task, labels, and output interface |
| Objective, preference, or allowed choices | Produce a result under the stated requirement | Authorized input and supported range of conditions |

Explicit conditions preserve meaningful differences while sharing data. They introduce dependencies on accurate fields and coverage of combinations. Define behavior for missing or incorrect conditions and unsupported combinations. Include acquisition cost, errors, and delay from an extra recognizer, record lookup, large language model (LLM), or agent. [Chapter XII](../inference/retrieval.md) acquires information. Specify which component uses it here.

### 4.3 Distinguish identity from attributes that describe a newcomer

Entity, source, and task identifiers can retrieve history, embeddings, or dedicated parameters when the same identity recurs and can be recognized in time. Check identity stability under record merges, anonymization, device replacement, and identifier reuse.

A new identity has no embedding learned from its own feedback. Specify the common representation, group information, attributes, or authorized support available at first use. A default lookup slot merely accepts the input unless its training and meaning are established. For frequent newcomers, assess attributes that transfer across identities and can compose in new combinations. Their quality, coverage, and generalization matter. Attributes can support the first answer while an identifier links later local state. Track their lifetimes, missingness, and updates separately.

### 4.4 Specify what each task asks and how to interpret its answer

Use a stable identifier for fixed tasks or a learned interface based on natural language instructions, structured requirements, or special input tokens. For expanding tasks, test whether descriptions and composable requirements convey relevant distinctions. FLAN uses instruction tuning across tasks to study transfer to unseen task types ([Wei et al., 2022](https://research.google/pubs/finetuned-language-models-are-zero-shot-learners/)).

The condition must establish labels, units, candidate space, structure, and constraints. Task-specific namespaces can disambiguate identical label codes. A shared interface must identify and enforce each task's legal outputs. Distinct structures may warrant a shared encoder and separate readouts.

A description that expresses a task and a model capable of solving it are distinct requirements. Document supported tasks and combinations, default handling for unseen tasks, and information that enables later adaptation. An LLM or agent can organize descriptions, map labels, or check interface consistency. Retain the source and actual definition used.

### 4.5 Preserve the responsibility associated with each learning signal

For pooled records retain input conditions, label semantics, availability time, and the task each signal supervises. One input can have labels for several tasks or only one. Keep absent feedback unobserved and identify which tasks may use the record.

Wider coverage of a common predictive relationship and complementary supervision for a shared representation offer different benefits. More frequent recording may simply duplicate evidence. [Chapter VI](../data/allocation.md) allocates learning opportunities and [Chapter XI](../system/learning.md) relates task losses to shared parameters. Evaluate every required duty. Large sources can dominate totals while rare tasks fail. Check definitions, coverage, training allocation, and capacity before adding conditions, specialists, or separate models.

### 4.6 Define executable behavior for missing conditions and unfamiliar combinations

Distinguish known, missing, inferred, and unsupported combinations. Resolve missing information through an established common path or acquisition procedure. Keep an inferred condition's status and scope. Where a condition defines labels or action meanings, obtain enough information to interpret the task before solving it.

Separate prior exposure to each source or task from evidence that a new source–task combination works. A combination can require a new representation, output rule, or target mapping. Distinguish supported combinations from proposed ones and specify data or an established alternative for the latter. Use support, history, or descriptions available before the first prediction under [Section 8](cold-start.md#8-use-history-support-records-and-task-demonstrations-as-inputs). If feedback arrives afterward, use the actual shared capability for the first answer and evaluate subsequent adaptation separately.

### 4.7 Define persistent shared state and request-specific inputs

Model parameters, vocabulary, common representations, and learned interpretation of conditions can span entities and tasks. Current instructions, entity observations, and input history may affect one computation only. An entity embedding, preference statistic, or history summary may persist across requests. A common consumer need not imply a common owner or lifetime.

Inventory existing state, its training sources, and which requests read it. With state fixed, prediction changes arise from inputs and conditions. For updates, specify whether effects reach the current entity, group, or all requests. Changes to task definitions, encodings, or a base model can invalidate entity representations and summaries. Record compatibility beyond the global model version. [Section 13](adaptation.md#13-define-the-scope-reuse-and-reset-of-adaptation-state) addresses reuse and reset.

### 4.8 Keep one capability when its interface can express the differences

One deployment is attractive when it serves all required groups, receives conditions before first prediction, and handles newcomers and missing inputs. For conditioning, verify that the distinctions it adds repay the cost of obtaining and maintaining them.

Supply missing observable conditions first. Add specialist readouts when known conditions imply different outputs a shared head cannot express. Consider partial sharing or groups when representations conflict. Keep a shared backbone with dedicated parameters or state when most knowledge transfers and differences are local. Deliver scope, condition interface, newcomer behavior, output meaning, and state ownership. Relate evidence from data audits, task definitions, and actual comparisons to the boundary that might need revision.

## 5. Share common capabilities and specialize where necessary

**Which knowledge, representations, or computations remain common, and which differences should have dedicated readouts, parameters, modules, or statistics?**

Partial sharing is relevant when common information helps but a uniform treatment loses necessary variation. Locate the difference in input interpretation, representation, predictive relationship, output meaning, probability, or scale. The boundary should explain what the specialized component contributes.

### 5.1 Assign a responsibility to each specialized component

Consider sharing preprocessing, initialization, representation, internal computation, readout, or statistical priors. A specialist can be as small as one correction. Chapters [VIII](../models/families.md) and [X](../system/interfaces.md) design the components. Identify whom they serve and why they need separate treatment.

| Identified difference | Partial-sharing candidate | Interface to define |
|---|---|---|
| Common representation but different outputs or predictive relationships | Shared encoder with task or source readouts | Input representation and interpretation of each output |
| Differences in level, scale, or identified bias | Common prediction with local offset, scaling, or calibration | Quantity corrected and when evidence becomes available |
| Both common and dedicated representations needed | Separate components or branches | Which consumers read shared and private signals |
| Reusable base needs limited changes | Fixed or controlled backbone with adaptation modules | Task, input conditions, and base version |
| Conditions require different internal computations | Modulation, gated shared modules, or partial expert selection | Condition source, eligible modules, and computation actually run |

Combine mechanisms when each has an identifiable role. Resolve inconsistent data definitions or missing inputs before attributing their effects to a need for specialists.

### 5.2 Use separate readouts when a common representation supports several outputs

A shared backbone can extract information while dedicated heads predict different labels, quantities, granularities, or structures. Train heads jointly or fit them separately on a frozen representation. Use a reliable task identifier or the stated requirement to choose the head. Charge for additional identification and misclassification. Requests requiring several outputs can reuse shared computation and run several heads. A new task needs an existing common route that can express its answer or a procedure to build a readout.

The backbone must retain the information each head needs. More readout capacity cannot reconstruct details already discarded. Compare taking features from an earlier point, retaining finer representations, or branching sooner. Choose the split from task information requirements and results.

### 5.3 Use local corrections and partial pooling for concentrated differences

Fit an offset, scale, calibration parameter, or local mapping when a common predictor explains most variation and residual differences recur by entity, source, or task. Use feedback matching the quantity corrected. Probability calibration, numerical bias, and action thresholds serve different purposes.

With uneven and sparse local evidence, hierarchical models or partial pooling give each group parameters linked to common parameters or a common distribution. Regularized multitask learning can decompose task parameters into a common vector and local deviations. Multilevel models estimate groups between full pooling and separate fits ([Evgeniou & Pontil, 2004](https://doi.org/10.1145/1014052.1014067); [Gelman, 2006](https://www.tandfonline.com/doi/abs/10.1198/004017005000000661)).

In a normal hierarchical model with independent observations of variance $\sigma^2$, group means drawn from $\mathcal N(\mu,\tau^2)$, and known hyperparameters, the posterior mean for group $j$ is

$$
\hat\theta_j=\lambda_j\bar y_j+(1-\lambda_j)\mu,\qquad
\lambda_j=\frac{n_j\tau^2}{n_j\tau^2+\sigma^2},
$$

where $n_j$ is the group count and $\bar y_j$ its observed mean. With $\sigma^2=100$ and $\tau^2=25$, local weight is 20% at one observation, 50% at four, and about 91% at forty. More local observations increase reliance on the local mean. Smaller between-group variation increases shrinkage toward the population mean.

Choose borrowing by local uncertainty, heterogeneity, and the assumed group relationship. Support additional levels with data, defensible membership, and maintainable interfaces. A new group's first prediction can use its parent structure, shared distribution, or attributes. Its own correction requires local evidence. Report performance before and after that evidence separately.

### 5.4 Name the consumers of common and private representations

One option maintains shared and task- or source-specific components. Another, often called *soft parameter sharing*, retains separate task parameters and connects them through parameter relationships or intermediate features. Cross-stitch Networks learn linear combinations of features between branches operating on common inputs ([Misra et al., 2016](https://arxiv.org/abs/1604.03539)).

State what each component retains and who uses it. In Domain Separation Networks the task predictor uses the shared component, while private components participate in reconstruction ([Bousmalis et al., 2016](https://proceedings.neurips.cc/paper/2016/hash/45fbc6d3e05ebd93369ce542e8f2322d-Abstract.html)). If source-specific information should affect a prediction, connect it explicitly to that prediction. Additional branches and connections need data and compatible inputs, representations, or alignment. Across modalities, entities, or times the correspondence must be established. Task-name similarity alone supplies no such mapping.

Compare whether private components preserve missing information and whether common ones still help. Where the roles are hard to identify or evidence is thin, compare a shared backbone with a few dedicated readouts before extending it.

### 5.5 Use adaptation modules with a stable reusable base

Adapters add small trainable modules to a network. Low-rank adaptation (LoRA) freezes base weights and represents selected weight changes through low-rank updates. Both can support a shared base and task-specific parameters ([Houlsby et al., 2019](https://proceedings.mlr.press/v97/houlsby19a.html); [Hu et al., 2022](https://www.microsoft.com/en-us/research/publication/lora-low-rank-adaptation-of-large-language-models/)). [Section 10](adaptation.md#10-update-parameters-or-statistical-state-from-authorized-target-data) covers updating. [Chapter IX, Section 12.3](../models/adapt.md#123-compare-adapters-low-rank-updates-and-learned-prompts) gives the LoRA form and parameter-count example.

Use a head for a new output mapping where adequate. Compare internal adaptation when representations must change and limited updates have a basis. Fewer task parameters can reduce storage, while extra operators, merging, loading, switching, and batching depend on deployment. MAD-X trains language and task adapters separately to support modular combinations ([Pfeiffer et al., 2020](https://aclanthology.org/2020.emnlp-main.617/)). Record each module's base, input interface, and composition rule and test unfamiliar combinations.

At first use, check which modules exist and whether their associated identities are identifiable. If no target module exists, use the shared capability, an established combination, or a specified adaptation process. A registry should give scope, version dependencies, and fallback when a base upgrade changes compatibility.

### 5.6 Condition internal computation when differences vary continuously or combine across tasks

When a fixed branch per task is too coarse, let available conditions influence internal computation. Feature-wise linear modulation (FiLM) derives feature scales and shifts from a condition. Multi-gate mixture-of-experts (MMoE) shares expert modules while task-specific gates weight them differently ([Perez et al., 2018](https://aaai.org/papers/11671-film-visual-reasoning-with-a-general-conditioning-layer/); [Ma et al., 2018](https://research.google/pubs/modeling-task-relationships-in-multi-task-learning-with-multi-gate-mixture-of-experts/)). Such mechanisms can represent varying task relationships or input-specific combinations that fixed groups miss.

Obtain conditions before the affected computation and give unknown tasks or new combinations a common entry. Specify gate inputs, activated modules, how outputs combine, and whether all modules must run. Flexibility adds selection errors, cost, and a less transparent sharing boundary. [Chapter XI](../system/learning.md) addresses learning and conflicts and [Chapter XIII](../inference/reuse.md) per-request costs. Internal modules divide computation inside one capability. [Chapter XIV](routing.md) handles routing among independently callable responders able to deliver complete outputs.

### 5.7 Map the scopes of shared components, specialists, and updates

Identify who uses each common component, which identities own specialists, and which records can update each part. A frozen backbone with independent specialist training, a common initialization followed by separate training, joint training with different update frequencies, and one shared deployed parameter set produce different transfer and maintenance behavior.

Record ownership, sources, and compatible versions for entity corrections, source statistics, task adapters, and global parameters. Local feedback routed through a shared component affects other entities. Assess all affected duties. A local-only update still must preserve interface compatibility. Define request-time identity lookup, a common path for missing identity, a prior or attributes for new identity, and a reset or fallback for expired local state. [Section 13](adaptation.md#13-define-the-scope-reuse-and-reset-of-adaptation-state) sets the conditions for reusing that state.

### 5.8 Determine sharing depth by the difference resolved and full maintenance cost

Require evidence that the specialist resolves the identified limitation and the common part still contributes at acceptable cost. Examine first predictions, sparse groups, groups with ample feedback, and spillover after updates. Gains on well-observed known tasks do not establish cold-start quality.

Include development, storage, loading, batching, version compatibility, and revalidation for all components. Parameter savings and per-request speed are distinct. A small module on a frozen base can ease storage and add service switching. Use the least specialized responsibility that explains the gap, whether a readout, local correction, or a larger branch where representation lacks information. Consider grouping or separate models when substantial coordination still leaves lasting interference.

## 6. Model distinct mechanisms or requirements separately and retain useful shared assets

**Which responsibilities need separate predictors, updates, or deployments? What can remain shared within groups, and what can distributed data holders build together?**

Separate an entire task or only conflicting components. Differences in source names, label counts, or raw distributions are observations to investigate. Choose a boundary from their actual effect on required outputs and available information.

### 6.1 State the responsibility that must be independent

Consider separate models when conditions change the target mapping beyond a common interface's capacity, legal outputs or meanings differ, input mechanisms or times differ, one part needs independent updating or freezing, or deployment has distinct resource, access, or delivery requirements. Name the quantity or procedure to separate.

Compare conditioning or a local module first where applicable. Distinct readouts can share an encoder. Several distinct stages may justify independent solution procedures. Independent releases and rollback can use a common initialization or asset with separately managed versions. Structure and release boundaries need not coincide. Compare tailored quality and clearer update scope with less pooled evidence, fragmented data, and duplicated development and maintenance.

### 6.2 Group tasks by the value of actually learning them together

Define required joint interfaces, mandatory separation, and the remaining candidates for grouping tasks, sources, entity types, or input conditions. Use a few justified alternatives. In multitask visual prediction, [Standley et al. (2020)](https://proceedings.mlr.press/v119/standley20a.html) found that favorable groups depend on capacity, data, and task combination. Similarity can suggest a group. Joint performance under the intended conditions decides.

Compare group-specific smaller models, a full model for each group, and one large model on total development and deployment budgets. Gains after splitting may reflect additional capacity or training opportunities. Define the complete alternatives for validation to distinguish these explanations. For changing task sets, define how newcomers join existing groups, form new ones, or temporarily use a common model. Revisit grouping as evidence and resources change.

### 6.3 Reuse common assets after separating models

Independent predictors can share input specifications, preprocessing, retrieval records, a frozen encoder, pretrained initialization, teacher supervision, or reliable computation. Distinguish development-only reuse, per-prediction sharing, and updates that propagate to several models. Chapters [IX](../models/reuse.md) and [X](../system/interfaces.md) cover reuse and interfaces.

A common initialization can diverge during training. A shared frozen encoder keeps all consumers on one representation, which must retain each model's required information. A shared database or index supplies one data version. Separate encoders add storage, execution, and upkeep. Map dependencies from common encodings, representations, and label mappings to the models requiring rechecks. To consolidate independently built capabilities, consider parameter or task-vector merging, subject to compatible structure, parameter correspondence, and initialization. [Chapter IX, Section 13](../models/adapt.md#13-combine-merge-or-transfer-existing-capabilities-for-deployment) compares merging and distillation. Specify capabilities the resulting model must retain.

### 6.4 Establish how the first prediction finds the right model

If independent models correspond to tasks, sources, or groups, the request needs that identity or an adequate condition before the call. Use a fixed mapping for reliable identifiers. Charge identification cost and misclassification consequences for inferred membership. [Chapter XIV](routing.md) specifies the router.

For ambiguity, infer the group, retain several possibilities, or use a common capability. If group assignment changes the meaning of outputs, obtain enough evidence to interpret the request first. With common semantics, compare soft combination, post-answer selection, or a generalist within budget. A new entity in a known group can use the group model. An entirely new group needs a shared capability, attributes, transferable neighboring task, or authorized support. Building its model later is a separate achievement from answering its first request. Reassess history and local parameters when identities, source definitions, or group assignments change.

### 6.5 Compare local independence with borrowing common evidence for sparse groups

Check which parts have stable outcomes, sparse records, or no target outcomes yet. Retain a common representation, apply partial pooling, limit specialization, or temporarily use the supported shared model and re-evaluate as evidence grows.

Check feedback mechanisms and label meanings across groups, including action-dependent outcome observation under [Chapter V](../data/supervision.md). An independent model may reproduce a different recording process without recovering the desired target mapping. A sparse group can still require independent responsibility. Specify available reusable capabilities, supported scope, and authorized handling when evidence is inadequate. Establishing responsibility can precede development of a qualified local model.

For many long-tail entities, compare marginal local data, parameters, and upkeep per new entity, and the first-use route before feedback arrives. Attributes, group models, or a shared backbone with local state may meet the same requirement more economically.

### 6.6 Define what distributed participants should build together

Identify what devices, institutions, or environments may exchange, such as raw records, representations, statistics, model updates, or agreed derived artifacts. Then choose a common model, representation, prior, or relationship among local models.

Consider federated learning when the participants would benefit from learning together and pooling their raw records is restricted or impractical. They can retain records locally and exchange model updates. In a typical sample-weighted Federated Averaging (FedAvg) round, participating clients $k$ start from shared parameters, take local training steps to obtain $w_k$, and aggregate $w\leftarrow\sum_k(n_k/n)w_k$, where $n$ is the total sample count used for the stated participating-client weighting. Specify the aggregation rule when participation is partial. More local steps can reduce communication rounds for a given amount of local work, while heterogeneous data can increase client drift. Compare local steps and communication frequency together ([McMahan et al., 2017](https://proceedings.mlr.press/v54/mcmahan17a.html)).

Distributed records and personalized models are independent choices. Distributed training can produce one model, and centralized records can train specialists. Check data and label compatibility, participation windows, local computation, update versions, authorized communications, and coordination cost. Sustained absence of some participants changes the coverage underlying the shared model.

### 6.7 Give personalized federated learning a defined global and local boundary

A shared representation with local readouts or a common predictor with local corrections can exploit shared structure and heterogeneous target mappings. FedRep learns a shared representation and client-specific heads under its theoretical and experimental conditions ([Collins et al., 2021](https://proceedings.mlr.press/v139/collins21a.html)). Check the fit to local evidence and data.

New clients begin with shared capability, permitted attributes, and an initializer. Local head quality depends on support available before joining and feedback later. If first delivery precedes local fitting, provide a common readout, usable initialization, or other qualified entry. Specify which feedback stays local or contributes to collaborative training, compatibility after shared-version updates, the version used offline, and how a client rejoins. Compare common-only, limited personalization, and fuller independent models on local gains, data, compute, storage, and maintenance over time.

### 6.8 Choose final groups on shared gains, independent duties, and costs

Map each entity, source, or task to a capability, retained shared assets, identity needed for first use, starting route for newcomers, and feedback allowed to change shared or independent state. Cover structure, inputs, and operational ownership.

Separate models need meaningful gains in expression, quality, or maintenance that pay for lost sharing and extra costs. Grouped sharing must meet requirements under current capacity, data, and budget. Federated collaboration must also repay communication and coordination. Revise locally as appropriate. Add a specialist for a persistently weak group, extract an asset repeatedly rebuilt by independent models, restore partial sharing for sparse groups, or regroup tasks as relationships change.
