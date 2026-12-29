# Adaptation, state and reset

Chapter XV · [§§1–6](sharing.md) · [§§7–9](cold-start.md) · §§10–13 · [§§14–16](revision.md)

For a large language model (LLM), distinguish new information in a prompt from a change to its parameters.

## 10. Update parameters or statistical state from authorized target data

**Which changes can the available target evidence support, when can they be prepared, and for which predictions should they persist?**

### 10.1 Establish what the target data can support

Inventory target inputs, confirmed labels, paired observations, support examples, task descriptions, source attributes, and reusable source data, models, or representations. Give the covered entities, time span, and outcome definition. Feedback on the target entity itself and records from a related group may support different update scopes.

Labeled data can support changes to the relevant predictive relationship. Unlabeled inputs can support input statistics, representations, or a specified self-supervised task. Known class proportions, measurement calibration, or external statistics may support narrower corrections. Under [Chapter V](../data/supervision.md), describe grounds for supervision supplied by teachers, language models, agents, rules, or tools. Align preparation with the first deadline. Target records available together can support advance fitting. Records arriving during service require Sections 11–12. For a new entity with attributes only, start with shared prediction and build local state when evidence arrives.

### 10.2 Match update scope to the prediction stage that needs change

Identify the quantity that must change for this target and the records available to estimate it before the affected predictions.

| Target-specific change | Update to consider | Evidence needed |
|---|---|---|
| The interpretation of a probability, the class proportions, or the cost of an action has changed | Recalibrate scores, correct the class prior, or revise the decision rule, respectively | Representative labeled outcomes for calibration, evidence for the shift assumptions for prior correction, or the revised costs for a decision rule (§10.6) |
| A change in measurement scale or input statistics affects what an input value means | Update scaling or normalization statistics | Check which sources, time window, and batch composition the target observations represent |
| A few quantities describe the local change | Update a prototype, posterior, entity offset, or task statistic | Attribute support to the correct entity or task and record the uncertainty and lifetime of the estimate |
| The mapping from existing features to outputs, or the representation itself, needs to change | Fit a target-specific readout or adapt the representation as warranted (§10.3) | Establish which target labels or other verified signals support fitting the change, which existing predictions it could affect, and which base version it requires |

Changes may be combined. For example, a readout fitted after updating input normalization depends on those normalization statistics. Keep the fitted quantities and their versions together for the predictions that use them.

### 10.3 Broaden local updates only to address a remaining information gap

Evaluate the update using only as many target records for fitting as will be available before prediction. If a local readout still makes systematic errors, check whether the existing features distinguish the affected cases and whether the input contains the evidence needed to distinguish them. If the features suffice, compare readouts under [Chapter VIII, §6](../models/representation.md#6-choose-among-established-fields-frozen-features-and-joint-representation-learning). If the original inputs retain a distinction the representation loses, use [Chapter IX, §12.1](../models/adapt.md#121-match-the-scope-of-adaptation-to-the-change-required) to choose which part of the model to adapt. If the inputs themselves lack the evidence, consider obtaining it or narrowing the prediction the system offers.

For an update that will serve more than one task or entity, measure the gain on held-out cases from the target task or entity, and check the effects on other tasks or entities that would use the updated version. Include the cost of fitting, storing, and serving local versions. A local gain can justify retaining a task-specific update even when applying it to the shared base would harm other tasks. Use [§13](#13-define-the-scope-reuse-and-reset-of-adaptation-state) to assign the update to its intended users and specify when to reuse or reset it.

### 10.4 Use unlabeled target data to develop relevant representations

With abundant target-domain text and few task labels, compare direct supervised adaptation with continued pretraining. Domain-adaptive pretraining (DAPT) uses domain text. Task-adaptive pretraining (TAPT) uses unlabeled text more closely matching task inputs. [Gururangan et al. (2020)](https://aclanthology.org/2020.acl-main.740/) study these separately and in combination.

Identify the gained terminology, expression, content structure, input conditions, or other usable regularities. Check deployment correspondence, duplicates, quality, scope, and effects on existing capabilities. For other modalities, [Chapter VII](../data/pretext.md) designs suitable self-supervised objectives. A language model or agent can organize material from the web or internal records and propose supervision. An agent with access to sources and verification tools can locate additional records and obtain checkable feedback. Separate acquiring material, confirming provenance, and defining the training objective. Apply [Chapter V](../data/supervision.md)'s teacher standards to generated labels.

For changing knowledge, also compare reading authorized information at prediction under [Chapter XII](../inference/retrieval.md). Pretraining can capture stable patterns while retrieval supplies current facts, original sources, or latest entity state.

### 10.5 Choose supervised, unsupervised, or source-free adaptation from available assets

With target labels, start with direct supervised adaptation. Compare what source data, related tasks, and unlabeled target inputs add. A shared initialization, restricted updates, or representative source records may help with sparse labels. [Chapter XI](../system/learning.md) defines mixed objectives.

With unlabeled target inputs, state the relationship to exploit. Covariate shift with stable conditional targets may justify reweighting. Common conditional or class structure can motivate alignment, consistency, or pseudo-labels. Check support, label spaces, starting model quality, identifiability, and whether alignment preserves useful differences. Identify independent evidence capable of correcting pseudo-label errors.

If source records are unavailable but the source model remains accessible, consider source-free domain adaptation. Source Hypothesis Transfer (SHOT) uses the source model and unlabeled target data, fixes its classifier, and adjusts its feature extractor ([Liang et al., 2020](https://proceedings.mlr.press/v119/liang20a.html)). Verify read and update access, target batch availability, and source–target class relationships. New classes, absent source support, or indistinguishable conditional changes may require labels, semantic class descriptions, or mechanistic evidence before changing the answer space or fitting procedure.

### 10.6 Distinguish calibration, prior shift, and conditional change

Use representative target outcomes to recalibrate scores to event frequencies. [Chapter IX, Section 6.4](../models/reuse.md#64-preserve-discrimination-while-correcting-probability-or-distribution-estimates) covers temperature scaling and expected calibration error. Changed error costs or allowed actions may warrant a new decision rule using the same probabilities. These address distinct aspects of prediction quality and use.

Label-shift correction assumes changing class proportions with stable class-conditional input distributions. Black Box Shift Estimation (BBSE) requires source support for target classes, consistent model application, source and target estimates, and an identifiable, invertible confusion matrix ([Lipton et al., 2018](https://proceedings.mlr.press/v80/lipton18a.html)). Estimate the **joint** confusion matrix $C_{ij}=P_S(\hat y=i,Y=j)$ on held-out source records and the prediction marginal $\mu_i=P_T(\hat y=i)$ on target inputs. Solve $Cw=\mu$ for $w_j=P_T(Y=j)/P_S(Y=j)$. This step can use an uncalibrated classifier with suitable confusion matrix. Given a valid source posterior or an adequate estimate of it, apply $p_T(y\mid x)\propto w_y p_S(y\mid x)$ and normalize. If the positive prior drops from 50% to 20%, then $w_1=0.4$ and $w_0=1.6$. A source positive probability of 0.6 becomes $0.6(0.4)/[0.6(0.4)+0.4(1.6)]\approx0.27$.

Input distribution change alone leaves several explanations. Use labels, source mechanisms, stable measurement relationships, or controlled observations to distinguish them. For unidentifiable conditional changes, specify missing outcome or identification evidence for Chapters [IV](../data/observations.md)–[VI](../data/allocation.md). Compare fixed statistics, a local correction, and broader adaptation when locating the source of improvement.

### 10.7 Set sharing and lifetime for small target samples

A few observations from one entity, a few task examples, and many correlated source records have different effective information. Check independent variation, output coverage, and compatible label definitions. Repeated records and new conditions add different evidence.

Keep a strong shared start and fit a few offsets, prototypes, output parameters, or adapters when evidence is limited. Expand local capability as stable differences and feedback justify it. Compare fitted parameters with reading the same records as inputs. Repeated service allows later requests to reuse preparation. A one-off task pays initialization and adaptation in its first-answer budget. Record available support and keep query answers unknown until their actual availability. For later target updates specify continuation, incremental revision, or rebuilding, with ownership, validity, and compatibility under Section 13.

### 10.8 Adopt an update on its target gain and identify the next gap

Compare a deployable fixed capability, input-based use of the same records, and justified parameter or statistical updates. A narrow problem needs only the relevant choices. Check first usable answer, adapted target quality, retention across required sources and tasks, and full preparation, updating, storage, and inference costs. Data audit establishes coverage, modeling implements updates, and validation compares candidates.

Retain a successful local update within its supported scope. Widen affected parameters for a demonstrated representation limit, seek evidence for inadequate target signals, and read current information for missing facts. Deliver the target data, time of availability, actual change, affected users and predictions, and evidence for the chosen scope.

## 11. Adapt to current observations at prediction time

**Does the current request or available batch supply an adaptation signal in time? Should prediction precede the update, and which result can the update actually affect?**

### 11.1 Define test-time adaptation and training by execution order

Test-time adaptation (TTA) and test-time training (TTT) use information available in testing or deployment to change model behavior, often through parameter or statistical updates. The information can be unlabeled input or labeled support already supplied with the task. Define information and execution order explicitly.

| Available conditions | Executable sequence | What the first answer can use |
|---|---|---|
| Current input with a computable adaptation objective | Update permitted parts from that input, then predict it | Input and derived signal. Its target remains subject to actual availability. |
| Related batch visible before a common deadline | Estimate statistics or adapt on the batch, then answer it | Authorized within-batch information and additional computation |
| Stream with delivery from existing state and updates afterward | Predict first, then update future state from current evidence | Pre-update state. Gains can begin on later eligible requests. |
| New task with labeled support | Temporarily fit on support before answering queries | Supplied support answers. Query answers must be produced independently. |
| True labels arrive in the future | Predict now and update upon label arrival | Existing capability at first prediction. Section 12 covers later feedback. |

Use entire batches only where their joint availability is real. A stream can still update on the current input before answering if the signal and deadline justify it.

### 11.2 Identify a valid update signal from the current observation

Specify the computable objective and its relation to delivery quality. Self-supervision, cross-view consistency, confidence, support labels, and executable checks convey different evidence. Match the scope of updates to errors that signal can identify.

[Sun et al. (2020)](https://proceedings.mlr.press/v119/sun20b.html) jointly train a primary and a self-supervised task and then update shared representations using self-supervision on current test input. The auxiliary task's relation to the target is part of the development design. For pseudo-labels or consistency, establish where the initial model remains reliable and what evidence can correct it. Augmented views and internal teachers may repeat an existing error. Evaluate target outcomes alongside proxy loss, confidence, or consistency. Chapters [V](../data/supervision.md) and [VII](../data/pretext.md) construct supervision and auxiliary objectives.

### 11.3 Match the update to available model interfaces

Tent uses unlabeled batch predictions, estimates normalization statistics, and minimizes mean prediction entropy by updating normalization layers' affine scale and shift parameters ([Wang et al., 2021](https://openreview.net/forum?id=uXl3bZLkr3c)). Per-input entropy is $H(\hat y)=-\sum_c p(c\mid x)\log p(c\mid x)$. The adjustable parameters typically comprise a small fraction of the model. Check writable state, access to gradients, training-mode computation and memory, probability outputs, and batch availability. A remote prediction-only service may instead support prompts, inputs, retrieval, or external state. If another editable component adapts, state its job.

Low entropy indicates concentration on known classes. Its value depends on label meanings, candidate coverage, initial reliability, and target distribution. A generation task may require diversity, completeness, or joint constraints. Use an objective that supports them. Broader updates expand the function range but increase compute, sensitivity to noisy inputs, and potential loss of old abilities. Identify the limitation of narrower updates first.

### 11.4 Use a statistical unit consistent with single cases, batches, or arrival order

For batch statistics, specify entities, sources, time span, and class composition. Mixed sources, bursts of one class, and small batches change estimates. Sharing a batch computation and sharing persistent state are distinct choices.

For one input, use internal structure or transformations known to preserve its target. MEMO minimizes the entropy of the **mean predictive distribution across augmented views of one test input**, adapting the model using those views ([Zhang et al., 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/fc28053a08f59fccb48b11f2e31e81c7-Abstract-Conference.html)). Verify the invariance, relevance to real uncertainty, and compute cost. Augmented views of one observation cannot replace independent entities for estimating population proportions. [Sun et al. (2020)](https://proceedings.mlr.press/v119/sun20b.html) use group normalization for single-image TTT, illustrating that normalization must fit the update unit.

Preserve real clustering, source switches, and order in streams. For jointly delivered batches, use the information available under the batch agreement. Evaluate each procedure in its own setting.

### 11.5 Distinguish LLM updates on labeled support from self-supervision on inputs

[Akyürek et al. (2025)](https://proceedings.mlr.press/v267/akyurek25a.html) study few-shot TTT using supplied demonstrations and their answers to make temporary parameter updates before a new query. It can be worthwhile when examples convey the task and the update fits the deadline and number of queries.

[Hu et al. (2025)](https://proceedings.mlr.press/v267/hu25z.html) study a different language-model procedure, TLM, using token prediction on observed text, input perplexity, sample selection, and low-rank adaptation (LoRA). In Algorithm 1, prediction for the current batch precedes the parameter update on its inputs. Assign this update's gain to later requests. Labeled support expresses local task correspondences, while input language modeling uses textual regularities. Compare actual target quality separately from support loss or perplexity.

A language model or agent can organize demonstrations and extract verified feedback. An agent equipped with the necessary tools can run permitted checks. Use returned evidence only once available. [Chapter XVI](../interaction/history.md) handles decisions about which additional observation to seek. Neither an undisclosed query answer nor a future user or tool response is available for the current update.

### 11.6 Choose episodic reset or continual reuse by the duration of change

Episodic adaptation starts from one accepted base for each request and discards temporary changes afterward. This isolates unrelated entities but repeats computation. Continuous adaptation can reuse learning across a recurring source or sustained shift and can also transmit mistakes. [Sun et al. (2020)](https://proceedings.mlr.press/v119/sun20b.html) distinguish standard per-example and online TTT. Identify what adjacent observations share before adopting the online version.

Continual Test-Time Adaptation (CoTTA) uses a weight-averaged teacher, augmentation-based predictions, and stochastic restoration toward source parameters to mitigate error accumulation and forgetting ([Wang et al., 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Wang_Continual_Test-Time_Domain_Adaptation_CVPR_2022_paper.html)). Retain teacher, student, and source assets and specify which state actually produced each output.

Efficient Anti-forgetting Test-time Adaptation (EATA) selects samples and constrains changes to important parameters. Its importance estimate uses a small set of unlabeled in-distribution observations pseudo-labeled by the original model before adaptation ([Niu et al., 2022](https://proceedings.mlr.press/v162/niu22a.html)). Include those assets when comparing feasibility. Section 13 defines recovery on source changes, task completion, or invalid state.

### 11.7 Allocate computation by the value of the update signal

Use signal reliability, novelty relative to recent records, current state, and time remaining to skip an update, refresh statistics, take limited parameter steps, or defer updating to a later batch. [Chapter XIII](../inference/reuse.md) specifies budgets and stopping. EATA discards unreliable or redundant samples to avoid unproductive backward passes. TLM prioritizes text with informative input perplexity for language modeling ([Niu et al., 2022](https://proceedings.mlr.press/v162/niu22a.html); [Hu et al., 2025](https://proceedings.mlr.press/v267/hu25z.html)). Define rankings for each objective.

Charge for signal acquisition, forward passes on views or support, gradients and state storage, parameter changes, and any repeat prediction. Inference-only resource figures omit much of this work. Predicting first can reduce current latency while later updates still occupy shared resources. Updating first puts its entire cost on the current deadline. Compare actual throughput, state availability, and quality.

### 11.8 Require reproducible deployment conditions

Preserve the update unit, actual order, batch composition, visible labels, permitted state, and first answer. TTA comparisons show sensitivity to base-model quality, online batch dependencies, and hyperparameter selection ([Zhao et al., 2023](https://proceedings.mlr.press/v202/zhao23d.html)). Compare fixed capability, input-only adaptation, and justified deployment updates on first quality, later gains, degradation during continuing updates, recovery, and total cost.

If reported gains need an unavailable batch, undisclosed labels, or additional original-distribution observations, compare a version that works with actual assets. Keep the fixed model when additional work offers little gain. Document the actual observation used, whether update precedes or follows prediction, affected outputs, and when changes expire. Pass the candidate designs and their timing conditions to validation design to establish the comparison protocol.

## 12. Continue adapting after feedback arrives

**How can subsequent outcomes, corrections, and observations change future predictions? Which capabilities should persist, which relationships should update, and at what pace?**

### 12.1 Identify what feedback can change and for whom

Link each label, user correction, expert judgment, executable check, preference, action reward, or later state to the entity, task, prediction time, and outcome. Determine whether it informs one entity, related sources, or all tasks. Temporary preferences, lasting source changes, and general rules belong at different scopes.

[Chapter V](../data/supervision.md) distinguishes acceptance, clicks, continued use, corrections, and silence. Construct supervision according to what actually occurred. A language model or agent can link records, extract corrections, and organize support. A tool-enabled agent can also run checks. Feedback can improve only results still open to change. Repeated entities can accumulate local evidence, while distinct entities may contribute to a stable shared relationship. Both can apply with separately defined scopes. New data offer an opportunity for improvement. Update frequency should follow informative evidence and expected gain.

### 12.2 Choose periodic rebuilding, batch refresh, or incremental updates

| Information and conditions | Schedule | Benefit and cost |
|---|---|---|
| Slow feedback and a capable current model between updates | Periodically aggregate, refit, or build a new version | Consistent data and quality checks, slower response to change |
| Steady records that form time or capacity batches | Refresh statistics, heads, adapters, or model by window or batch | Control frequency and use recent data. Define window and older-data retention. |
| Timely feedback with valid per-step evidence | Online updates to permitted parameters or state | Rapid use of outcomes, with per-step expense, noise, and state dependence |
| Returning entities with local differences | Update entity history, prototype, offset, or module | Retain common capability. Needs local evidence, identity, and state management. |
| New tasks continue while older tasks remain required | Continual learning with retention | Reuse knowledge and resources while addressing forgetting, capacity, and task boundaries |

Periodic retraining is also a form of continuing adaptation. Boosted trees, readouts of frozen features, and large neural models can use different schedules. Check which implementations support incremental updates. Choose frequency from feedback rate, pace of change, effective evidence per update, cost of changing the model, and acceptable lag. Accumulate redundant observations or apply high-value local feedback promptly.

### 12.3 Separate prediction time, outcome occurrence, and feedback arrival

Labels can arrive many requests later, changing what online learning can use ([Joulani et al., 2013](https://proceedings.mlr.press/v28/joulani13.html)). Preserve actual inputs, predictions, state versions, and relevant actions. Link later feedback to the original event. Assess the prediction issued at the time. Learning after label arrival serves future predictions. Records whose outcomes have matured can have a different time distribution from records still pending.

Use [Chapter V](../data/supervision.md) to distinguish unreceived outcomes, open observation windows, permanently unobservable labels, and confirmed negatives. User corrections, expert review, and displayed choices may cover selected cases. Keep exposure, selection, or action records. If actions affect outcomes, supervision on an unexecuted action requires coverage and identification. [Chapter XVI](../interaction/history.md) handles further action and feedback acquisition. Here specify how available feedback updates capability.

### 12.4 Distinguish changed relationships from wider coverage of existing ones

New records may expand coverage or reveal changed measurement, entity mix, class proportions, or target mappings. Choose continued use of all history, recency weighting, a shorter window, or a distinct state according to the explanation. Changed input statistics prompt investigation. Observed error is more directly relevant but may reflect delayed or selective feedback. Check interfaces, label definitions, and record completeness before adapting a model to a data-processing fault.

Adaptive Windowing (ADWIN) adjusts the retained window based on change in a monitored quantity ([Bifet & Gavaldà, 2007](https://doi.org/10.1137/1.9781611972771.42)). Specify what is monitored, why it matters to task quality, and what valid information a shorter window would discard. Retain representative records or capability for conditions expected to recur. Retire superseded rules. Future duties determine the value of older evidence.

### 12.5 Choose how to retain old capabilities while learning new ones

| Retention mechanism | Conditions | Costs and limits |
|---|---|---|
| Replay historical observations | Representative records can be kept and older conditions remain valid | Storage, reading, retraining, coverage, and stale labels |
| Preserve old behavior | Old outputs on relevant inputs are obtainable and useful | Distillation or consistency supports retention, including errors that may require correction |
| Constrain important parameters | Dependencies of older tasks are estimable and tradeoffs allowed | Store importance state. Excessive constraints can hinder adaptation. |
| Isolate parameters or capacity | Tasks or entities identifiable and specialist parts feasible | Extra modules, masks, or capacity and a new-task entry procedure |
| Rebuild periodically from required history | Reusable records and affordable retraining/versioning | Concentrated work, update lag, and repeated computation |

Dark Experience Replay stores historical inputs and model outputs for replay and distillation. Elastic weight consolidation (EWC) penalizes changes to parameters important for prior tasks. PackNet prunes and freezes weights needed for previous tasks and allocates remaining capacity to new tasks ([Buzzega et al., 2020](https://proceedings.neurips.cc/paper_files/paper/2020/hash/b704ea2c39778f07c617f6b7ce480e9e-Abstract.html); [Kirkpatrick et al., 2017](https://doi.org/10.1073/pnas.1611835114); [Mallya & Lazebnik, 2018](https://openaccess.thecvf.com/content_cvpr_2018/html/Mallya_PackNet_Adding_Multiple_CVPR_2018_paper.html)). [Chapter XI, Section 9.6](../system/updates.md#96-supply-evidence-for-behaviors-that-must-survive-adaptation) gives the EWC objective.

Verify permission and continued relevance for replay, credible estimates for importance regularization, and capacity and task identification for isolation. Shared normalization and output interfaces can also alter old functions. Check actual dependencies. Evaluate old-task retention and new learning separately. Retire obsolete objectives and labels and allow correction of old errors.

### 12.6 Handle unknown boundaries, new classes, and returning tasks

A stream may supply reliable source or task identity, or only gradual input changes. Choose modules or local state from identity available at deployment. For unknown boundaries, use observable conditions, history, or shared capabilities. New classes and targets change output meaning. Define how entries join the answer space, their descriptions or support, and ongoing mappings for old classes before updating representation or readout. Chapters [II](../formulation/candidates.md) and [VIII](../models/families.md) handle output space and model interface.

For a recurring task, compare restoring an accepted state, adapting anew from a shared start, and retaining the latest state. Check mechanism changes, ongoing validity of prior data, and identification. Restoration can accompany retrieval of relevant history. Distinct local state can clarify feedback ownership for interleaved sources or unclear task boundaries. Revisit grouping in the earlier sections and state reuse in Section 13.

### 12.7 Distinguish updates to memory, statistics, and learned capability

Update input history, verified facts, preferences, and support when provenance and freshness matter. Compare prototypes, posteriors, counts, or model parameters when many observations should express a stable predictive relationship. A language model or agent can summarize experience, extract proposed rules, or construct checkable training material. Mark external observations, explicit corrections, executed checks, and model inferences, with applicable entities and times.

In compressed memory retain scope, conditions, time span, and links distinguishing generated explanations from actual outcomes. Apply [Chapter V](../data/supervision.md)'s evidence requirements before persistent learning. Keep tentative inferences marked until independent outcomes permit correction of summaries, support, or training records.

Input memory and parameter updates can run on different schedules. A fresh entity fact can appear immediately as input while stable repeated feedback drives periodic adaptation. Specify costs, lifetimes, and which prediction sees each change consistently with [Chapter XII](../inference/retrieval.md).

### 12.8 Assess continuing adaptation over the full timeline

Measure first predictions, performance before feedback, gains after a stated amount of effective feedback, performance when old conditions recur, and effects on other entities in actual temporal order. Include feedback processing, retention, updates, recovery, and version maintenance. Gains may concentrate among entities with extensive history. Check newcomers, sparse-feedback cases, and source transitions against requirements.

Use local state if history supplies the gain, periodic shared updates for changing common relationships, more accumulation and verification for noisy individual updates, or narrower changes, isolation, or replay when older capabilities deteriorate. Deliver feedback availability, event linkage, future predictions affected, schedule, and retained responsibilities. Section 13 governs acceptance, pausing updates, and restoration.

## 13. Define the scope, reuse, and reset of adaptation state

**What does adaptation leave behind, who owns each result, which subsequent predictions can use it, and how does the system return to a valid starting point?**

### 13.1 Inventory parameters, statistics, support, and other state separately

| State or artifact | How it affects later predictions | Conditions to retain |
|---|---|---|
| Shared parameters or initialization | Deployed parameters affect all consumers. An initialization affects later construction or adaptation. | Training data, version, tasks, activation procedure, and dependents |
| Local head, correction, prompt, or adapter | Changes mapping for a specified entity, source, or task | Owner, compatible base, target definition, and update evidence |
| Normalization, class priors, or other statistics | Changes interpretation or transformation of inputs or outputs | Estimation source, window, count, units, and last update |
| Class prototype, task representation, or posterior | Summarizes support for conditional prediction | Underlying observations, label map, representation version, and uncertainty meaning |
| Support examples, entity history, or retrieval memory | Supplies conditioning or learning evidence | Entity, occurrence and availability times, provenance, expiry, and purpose |
| Optimizer, averaged teacher, or update controls | Changes the next update's start and trajectory | Matching parameter version, records processed, and reset scope |
| Derived representations or execution cache | Avoids repeated computation and reuses earlier artifacts | Generation conditions, consumer version, and invalidating dependencies |

An exact cache under specified equivalence conditions primarily changes operating cost. Adapted parameters, support state, and approximate reuse can also change predictions. [Chapter XIII](../inference/reuse.md) handles the computational reuse policy.

### 13.2 Assign each state an owner and a set of predictions it may affect

Identify request, session, entity, source, task, or shared-model scope, lookup keys, and permitted writers. Match entity memory, task modules, and a global backbone separately. Task-local labels, corrections, and temporary support generally apply only to their named scope. For cross-entity reuse, identify the common relationship and why it holds for the new entity. Equal vector dimensions establish storage compatibility alone.

When entities merge, split, have uncertain identity, or move sources, determine which source records correspond and which derived state remains meaningful. Rebuild ambiguous parts from an appropriate common start and retain valid facts and confirmed outcomes within their supported scope.

### 13.3 Give new state a viable starting point

Use a shared model, parent prior, compatible module from a related task, readable properties, or already supplied support according to its actual information and permissions. For returning entities compare continuation with fresh adaptation. Continuation saves work with relevant compatible history. Restarting isolates temporary conditions but costs reconstruction.

Cover empty support, pending labels, unreadable history, and absent local modules. State what the common default can deliver and which authorized route handles insufficient information under [Section 7](cold-start.md#7-make-first-predictions-and-handle-cold-start-with-existing-capabilities) and [Chapter XIV](routing.md).

### 13.4 Define pre-update, post-update, and persistent use

For the updates considered in [Section 11](#11-adapt-to-current-observations-at-prediction-time) and [Section 12](#12-continue-adapting-after-feedback-arrives), link each prediction to the state version it actually uses. When fitting precedes prediction the answer uses updated state. When it follows delivery the issued result retains the old version and the new state enters later calls. A request-local change may be discarded, an entity or task update may serve later requests, and a global release can affect all users of that version. Widen persistence only where the target and input conditions support it.

For shared batch state, record when all requests became visible and whether they use the same version. Streams may use only arrived observations. Route alternate sources, concurrent entities, and recurring tasks to their intended states. For concurrent updates on the same owner, define effective order, which changes can merge, and which accepted state the active request reads. Implementation handles concurrency control.

### 13.5 Retain provenance, processing status, and actual use of new evidence

Link persistent learning records to original request, entity or task, time available, feedback meaning, version used, and processing state. Attach delayed outcomes to the original inputs, predictions, and actions. The same feedback can arrive through history, batch import, and online return. Specify once-only processing, permitted training repetitions, and how much independent evidence repetition represents.

Distinguish raw facts from compressed summaries, teacher outputs, model inferences, and pseudo-labels under [Chapter V](../data/supervision.md). A language model or agent can extract state and corrections. Link claims verified through execution to the actual check results. Persistent memory should mark external confirmation, current inference, and predictions it may influence. [Chapter XII](../inference/retrieval.md) handles storage and reading. This chapter and [Chapter V](../data/supervision.md) determine validity for adaptation.

### 13.6 Retain, invalidate, or reset state according to what changed

Task completion, entity or source switches, changed targets, expiry, ineffective updates, or base upgrades can trigger reset. Identify affected artifacts. Per-request adaptation usually returns to a common start. Continual adaptation can preserve selected history. When restoring parameters, check normalization statistics, optimizer state, averaged teachers, prototypes, task representations, and update controls. Together these govern the next output and update.

After a base upgrade, verify compatibility of dependent prototypes, heads, adapters, and caches. Re-encode valid raw support or refit from it. Where only incompatible derived vectors remain, use a defined rebuild or default. Frequent resets discard useful learning while excessive persistence carries stale relationships. Set lifetimes by meaning, change rate, gain, and rebuild cost.

### 13.7 Re-establish the evidence before sharing a local improvement

A gain on one entity suggests a hypothesis about others. To generalize it, establish the common relationship. Pool authorized records, learn shared structure across local updates, revise a parent prior, or distill from several local models. Pooling needs aligned entities, targets, and times. Merging needs compatible structure, initialization, and method. Combining statistics needs population definitions and weights. Distillation needs useful teacher evidence over the target scope. Chapters [IX](../models/reuse.md) and [XI](../system/learning.md) cover construction.

Account for local sample sizes, participation frequency, and task differences in shared updates. Define what can change in global and local components under distributed training. Evidence for expanding sharing should cover both the original local use and the added population.

### 13.8 Provide an effective return for invalid state or inadequate gains

Keep proposed updates separate from the currently accepted state. Use a still-valid previous capability or a permitted [Chapter XIV](routing.md) branch if a new state is unfinished, unloadable, late, or unsupported. Project engineering handles release, switching, and recovery.

Constraint checks, support-set fit, subsequent outcomes, and representative comparisons provide different evidence. Define permission to attempt an update separately from conditions for accepting it. An improved runtime proxy supports only its validated interpretation and scope. Deliver the state inventory, owners, initialization, effective time, persistence, dependencies, reset, and failure paths.
