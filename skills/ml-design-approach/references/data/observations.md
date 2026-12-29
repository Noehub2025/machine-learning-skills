# What to collect and when

Chapter IV · §§1–6 · [§§7–11](sources.md) · [§§12–15](acquisition.md)

**Which objects, states, processes, and consequences must the system observe to learn the distinctions the task requires and deliver a useful result under actual operating conditions? Where can those observations be obtained, and how?**

An additional observation is valuable for the evidence it supplies. More real examples can improve estimation within conditions already represented. Collecting from a target environment can cover conditions missing from the current data. A history, variable, or measurement can distinguish states that otherwise look alike. An experiment can produce observations under a known assignment mechanism. Simulation and generation can use existing mechanisms, knowledge, and computation to construct learning material. These approaches can compete or serve complementary purposes.

Start with existing data and look for information and capabilities within reach. Public datasets, web pages, documents, knowledge bases, and query interfaces may contain useful observations. A model can help interpret existing fields or propose additional attributes. An agent can retrieve evidence, run a tool, and record its response. For each prospective source, identify the distinction it could reveal, the conditions it could cover, the existing record it could clarify, or the acquisition cost it could reduce. Use searches and small acquisition trials proportionate to the expected benefit.

Reuse the task definition, data audit, error analysis, and source descriptions. Investigate uncertainties that could change what the project acquires. The decision specifies what to obtain, how, when it will be available, which use it supports, and why the benefit warrants the cost.

| Chapter | Decision | Information to carry forward |
|---|---|---|
| **IV. Observation Design and Data** | Which observations should be added or improved, and from which sources? | Objects, content, coverage, availability, source conditions, and acquisition procedure |
| **[V. Supervision Design and Feedback Modeling](supervision.md)** | How can outcomes, judgments, preferences, rules, teachers, and action feedback supply supervision? | Records actually obtained, their correspondence, outcome windows, and the process that produced them |
| **[VI. Data Selection and Learning Resource Allocation](allocation.md)** | Given feasible sources, which cases should receive acquisition, annotation, or training effort? | Available sources and acquisition actions, costs, coverage gaps, and value to the task |
| **[VII. Pretext Tasks, Auxiliary Objectives, and Knowledge Transfer](pretext.md)** | Which additional learning task or source of guidance could develop a capability the primary task needs? | Extra records, pairing conditions, and information available only during training |

The decision may be local, such as whether to recover a particular history or favor more samples over better measurements. Data processing, model implementation, and the design of validation procedures can then use the relevant specialist guidance.

## 1. Define what will be observed, for what purpose, and when

### 1.1 Distinguish the underlying object, the record, and the observation

A record can describe an object, an event, a state at a given time, a local region, a measurement, or a process. One object may generate many records. The same observation can also be copied into several systems.

Count records, distinct observation occasions, and the distinct objects and conditions they cover separately. These quantities have different implications for storage and processing, measurement precision, estimation, and coverage. Use the units and dependencies relevant to the task, including the processing units already established in [Chapter III](../formulation/joint.md).

For each acquisition proposal, identify the source of its new content.

- Record additional real objects, events, states, or outcomes.
- Add a variable, view, time point, or more reliable measurement for an existing object.
- Recover unused records or context from historical archives, online material, or other external systems.
- Use a model's semantic or domain knowledge to propose descriptions, attributes, relationships, or estimates.
- Construct observations using a known transformation, rule, simulator, or generative model.

Identify what each source adds through observation of the world, existing knowledge, a specified mechanism, or variation that the model can learn from. Preserve the correspondence between original material, information extracted from it, and inferences supplied by a model. Later decisions may require different evidence for each.

### 1.2 Assess each proposed use of a source separately

| Use | Conditions to establish | Decision affected |
|---|---|---|
| **Input at deployment** | Available for the object before prediction, with acceptable latency, completeness, and terms of use | What the model can distinguish and what it must obtain at runtime |
| **Outcome or feedback for the primary task** | Linked to the object, action, and target horizon, with a known recording process and time to maturity | Which results can support supervision |
| **Additional information at training time** | Can be paired with deployment inputs or used in a shared learning task | Feasibility of teacher guidance, auxiliary tasks, or learning with privileged information |
| **Reference, calibration, or verification** | The measurement's meaning, precision, and scope support a judgment about another source | Whether source error, measurement bias, simulation discrepancy, or delivered quality can be assessed |
| **Evidence about the observation process** | Shows why an object entered the data, when it was observed, and what actions and processing it underwent | Which analyses of selection, missingness, delay, or action feedback the records support |

One source may serve several purposes. High-quality information unavailable at prediction time can still support training or independent checks. Runtime use requires an acquisition mechanism that meets the prediction deadline. Treat outcomes observed only afterward as outcome records.

### 1.3 Specify availability by time and version

Distinguish the time of the event, measurement, entry into the recording system, external release, revision, and the prediction deadline. For historical cases, establish what the system could actually have seen by the deadline. For a new source, establish whether it can continue to deliver on those terms. An archive of final revised values may serve as an outcome reference. Reconstructing historical predictions requires the versions then available.

Delayed information can justify waiting to issue a result, issuing and subsequently revising it, or using the information only for later training. The choice depends on permitted delay and revisions and on how much the information improves the delivered result.

### 1.4 Define the population and uses the comparison must serve

Identify the objects, periods, environments, actions, and uses for which the system must deliver. Generalizing to new objects can require different observations from improving results for a fixed group over time. Record the established permissions, deployment interface, cost limits, and deadline. If a proposal requires changing one of these conditions, state the change and continue to compare alternatives feasible under current conditions.

## 2. Identify acquisition alternatives from the evidence the task lacks

Work back from the capability the project aims to improve. Form a hypothesis about the current limitation, investigate accessible sources, and trace how each candidate would enter the solution. Compare its full benefit and cost. A newly discovered source may also change the initial explanation of the limitation.

### 2.1 Identify the capability to improve and the information it requires

Estimates may be unstable in particular conditions, performance may decline on new objects or environments, or the current inputs may merge states the task needs to distinguish. Important events may go unrecorded, measurements or record linkage may be unreliable, or feedback may exist only for actions the previous policy took. The model may also be making poor use of information already present.

Early in design, the task mechanism can guide a small search before any performance result is available. Which states affect outcomes? Which part of the history explains the current object? Which environmental changes matter, and which external definitions clarify recorded fields? Identify the outcome to improve and its consequence for the task. Classification accuracy, ranking quality, decision loss, structural completeness, and constraint satisfaction can each be limited by different aspects of the data. An attribute associated with the outcome may explain distinctions of little consequence to the final decision.

### 2.2 Explore accessible sources and ways to acquire them

Frame the search in terms of the object and attribute, the state and time, the process and outcome, or the definition or mechanism that could make existing records useful. Search internal records, public data and documents, knowledge bases, available interfaces, models, and execution environments.

Exploration can reveal new content, a way to extract previously unused material, or an acquisition method that reduces cost or delay. A large language model (LLM) can suggest variables, terminology, and sources, read documents, or extract values. An agent can search, issue queries, invoke tools, and save actual responses ([§7](sources.md#7-discover-acquire-and-link-external-information)).

Start with a plausible use and an affordable search. Obtain something inspectable, such as a source sample, field definition, query result, model-generated description, or tool response. Where the evidence is sufficient, propose the source directly. Otherwise, use trial acquisitions to establish coverage, correspondence, and usability. A local decision may require checking only one source. Several capability gaps may warrant exploring complementary sources. Finding that existing information suffices, or that it can now be acquired more cheaply, can itself settle the decision.

### 2.3 Retain competing explanations for the same observation

| Possible limitation | Acquisition alternatives | Finding that could change the choice |
|---|---|---|
| Current inputs are informative, but relevant conditions have too few examples | Add real observations from the same source, cover more objects or environments, or acquire reusable external examples | Additional effective observations still help, and the source covers the required conditions |
| Target conditions are missing or rare in the old source | Collect target records directly, add sites, periods, or operating conditions, or simulate controlled variation | Errors concentrate in the missing conditions and the new source supplies the relevant combinations |
| Current inputs cannot distinguish task-relevant states | Add history, variables, modalities, views, or measurements, or restore detail lost in early aggregation | An observation available before prediction adds task information beyond the current inputs |
| Precision, synchronization, linkage, or outcome follow-up is inadequate | Improve measurement or linkage, obtain paired reference observations, or collect process and follow-up records | Reference evidence distinguishes source error from changes in the object and shows what usable information the repair adds |
| Old actions, selection, or recording rules determine which feedback exists | Record selection mechanisms, obtain observations that support comparison, or use permitted experiments or interactions | Establish which objects and actions have support and which comparisons require a different observation mechanism |
| Relevant variation is rare, expensive, or difficult to reproduce | Combine simulation, procedural generation, constrained augmentation, or a generative model with real reference observations | Construction preserves the relevant variation and consequences, and discrepancies with reality can be checked |
| Existing information is underused | Reuse current observations and compare better linkage, representation, organization, or modeling, possibly with a small reference sample | Changing how the same information is used achieves the intended gain |

Different outcomes at the same observed input may reflect unobserved state, a coarse representation, measurement error, erroneous labels, or genuine randomness. Compare raw records, reference measurements, and results conditional on the relevant conditions. A learning curve that levels off also requires interpretation in light of model capacity, compute, source quality, and target coverage. These observations motivate competing explanations. They do not, by themselves, identify the cause.

A newly accessible history may reveal an object's state. Documentation may recover a field's meaning. A model or tool may make previously expensive material economical to read. Compare such opportunities against the same intended task benefit.

### 2.4 Specify the mechanism and path to delivery for each alternative

1. **Evidence gained.** Does the source improve estimation, target coverage, discrimination, measurement reliability, or the basis for comparing actions?
2. **What to acquire.** Identify objects, variables, times, processes, outcomes, and source metadata.
3. **How to acquire it.** Consider record reuse, search or queries, model-assisted extraction, linkage, ongoing collection, extra measurement, tool execution, experiments, simulation, or construction.
4. **Where it enters the solution.** Specify deployment input, training observation, outcome evidence, calibration reference, or a combination.
5. **How it affects delivery.** Identify the prediction, ranking, plan, or decision that gains useful evidence.
6. **Conditions of use.** Establish correspondence, timing, coverage, source reliability, processing capability, and resource needs.

When several steps require learning, identify which step uses each observation and which intermediate information must survive. A source may serve the whole system or help estimate one intermediate unknown.

### 2.5 Compare meaningful alternatives and combinations

- **Sample count or information per case.** Compare more observations of the current kind with fewer complementary observations. Identify their effects on estimation and discrimination.
- **Precision or coverage.** Compare reliable measurements on fewer objects with coarser measurements across more objects or conditions.
- **A new source or better use of current records.** Compare an external source with recovering more from existing history, raw signals, or relationships.
- **Human, programmed, or model-assisted acquisition.** For the same information need, compare coverage, usable yield, setup and recurring costs, and ease of updating.
- **Real or constructed observations.** Identify what new experience and what variation informed by a mechanism or a generative prior each supplies. Specify the reference needed for calibration.
- **Routine or selective acquisition.** Compare measuring every deployment case, measuring only when needed, and acquiring information solely for training or reference.

Combining a broad source with a high-quality calibration source can be worthwhile when the two can be linked. Specify what each contributes, how their records correspond, and the extra work at the interface. [Chapter VI](allocation.md) determines quotas and acquisition order.

### 2.6 Establish conditions of use through exploration and trial acquisition

During exploration, look for potentially useful information and a practical means of access. Search a small amount of material, read documentation, issue a trial query, call a model, or execute a tool. Preserve source locations, availability times, and original responses. The trial may uncover both new information and a cheaper means of obtaining it.

During a pilot, put the observation to its intended use. Check correspondence to the object, the distinction it reveals, target conditions left uncovered, and the work required to extract, interpret, and link it. A pilot may test a hypothesis or reveal additional candidate variables. Refer a comparison of task benefits to validation design at the level needed for the decision.

Before adoption or expansion, establish meaning, correspondence, timing, coverage, acquisition mechanism, actual benefit, and total cost. For deployment inputs, verify continuing availability before the deadline. Assess training, outcome, and reference uses on their own requirements. Resolve decisive unknowns with the smallest informative acquisition, such as inspecting source records, collecting paired measurements, checking a version, obtaining target observations, or running a permitted pilot. Legitimate outcomes include using one source, combining sources, collecting a reference first, retaining the present data, or identifying a prerequisite for proceeding. Stop once the local decision is supported.

### 2.7 Locate the acquisition method that addresses the limitation

| Work under consideration | Section | Finding to bring back to the decision |
|---|---|---|
| More real observations of the current kind | [§4](#4-obtain-additional-real-observations-from-an-existing-source) | Which objects and variations are added, and whether effective sample size and compute are compatible |
| Missing target conditions | [§5](#5-cover-target-conditions-and-environments) | Which settings and combinations gain coverage, and which source–target differences remain |
| Historical, process, or follow-up observations | [§6](#6-recover-histories-process-records-and-subsequent-outcomes) | Whether timing, version, identity, and outcome windows support the intended use |
| External discovery, online retrieval, and model- or agent-assisted acquisition and linkage | [§7](sources.md#7-discover-acquire-and-link-external-information) | What was obtained, whether it is comparable and linkable, what target reference is needed, and incremental benefit and full cost |
| More variables, another modality, or better measurement | [§8](sources.md#8-add-or-improve-measurements-to-obtain-complementary-information) | Incremental task information, measurement error, and deployment acquisition cost |
| New observations through a deliberate change in conditions | [§9](sources.md#9-obtain-observations-through-permitted-experiments-and-interaction) | The comparison the experiment or interaction supports and the mechanism that needs recording |
| Mechanistic or simulated observations | [§10](sources.md#10-obtain-observations-from-simulators-and-mechanistic-models) | Limits imposed by scenario coverage, real-world calibration, and model discrepancy |
| Transformed, procedural, or model-generated observations | [§11](sources.md#11-construct-observations-through-augmentation-programs-and-generative-models) | Separate evidence for the variation introduced, its realism, and correctness for the task |

[Section 3](#3-specify-the-observation-records-the-acquisition-procedure-must-produce) defines the record common to these routes. Sections 12–15 cover source combinations, cost, evidence for the choice, and handoff.

## 3. Specify the observation records the acquisition procedure must produce

Identify the raw content and process records needed to link observations, construct supervision, and reproduce the information available at deployment.

### 3.1 Preserve the meaning of objects, states, and measurements

Specify identifiers, observation units, variable definitions, units or coordinates, measurement method, range, and resolution. Check whether identically named variables mean the same thing across sources. For derived values, retain the calculation window, input versions, and conditions of validity.

Choose whether to retain raw values, processed values, or both according to the need for reaggregation, calibration, verification, or revised representations. Keeping all raw records has a cost. Discarding timing, local variation, or source identity too early can make the initial processing irreversible. Base the retention decision on which distinctions must remain recoverable.

### 3.2 Preserve correspondence across objects, times, and modalities

Joint use requires a basis for correspondence, such as persistent identity, synchronized times, aligned coordinates, a shared event or experimental condition, or a verifiable matching rule. Record one-to-one, one-to-many, many-to-many, and uncertain links. Retain unmatched cases, conflicts, and evidence for match confidence. Successful matches can form a selected subset. Identify who was left out and under what conditions.

Unpaired data may suffice for learning common background knowledge. Paired observations provide more direct evidence for fine-grained correspondence or differences between measurement methods. Chapters V and VII develop the corresponding learning targets.

### 3.3 Record how events became observable

The observation process limits what can be inferred from the records. As relevant, retain:

- Source eligibility, coverage, and sampling rules.
- Which objects could be recorded and when selection or filtering occurred.
- Whether measurement was attempted. Distinguish missing values, failed attempts, out-of-range values, and results still pending.
- The outcome window, last follow-up, and prospect of a later update.
- System, device, policy, and human workflow versions.
- Provenance connecting original records, transformations, synthetic observations, and filters.

Under missing completely at random, missingness is independent of both observed and unobserved values. Under missing at random, the probability of a missingness pattern can depend on observed values but has no further dependence on unobserved values given those observations. Under missing not at random, that conditional dependence remains ([Rubin, 1976](https://doi.org/10.1093/biomet/63.3.581)). Recording observed predictors of missingness can make adjustment possible when the assumed mechanism and necessary support are credible. If unobserved values still affect recording, additional reference measurements or explicit assumptions about the mechanism are needed ([§8.7](sources.md#87-design-for-missing-late-and-failed-measurements)). Preserve evidence about how records arise. [Chapter V](supervision.md) and the relevant statistical methods determine how it can be used.

### 3.4 Link records before and after an action

For historical policies or human or system decisions, record the predecision state, actions available, action executed, selection rule and version, known random assignment probabilities, deviations from assignment, subsequent state, and outcome times.

Identify whether a probability describes assignment, recommendation, or execution, and what it conditions on. Retain the original assignment and its probability alongside deviations and the action actually taken. Keep model scores, ranking scores, and retrospectively estimated probabilities identifiable as such. In a multistep process, link histories across steps and record shared environments and the scope of interference between objects. These records determine what further logging or interaction is needed. Chapters I and V address what policy, value, model, or outcome can be learned from them.

### 3.5 Define what remains available when acquisition fails

A new source may cover only part of the population. A measurement may fail or an external response may arrive too late. Determine whether the failure is visible, whether it depends on the object, and what is still available at the deadline. Compare reliance on stable sources, prediction with partial information, conditional remeasurement, and changes to delivery that the task permits. Training observations should reflect the input combinations the deployed system will encounter. The handling of those inputs belongs to data and model design.

## 4. Obtain additional real observations from an existing source

Retaining the current observation definition and acquisition mechanism can be a strong choice. Specify which actual variation a larger collection would add.

### 4.1 When to prioritize expansion from the same source

Expansion is attractive when the source covers the essential task conditions, deployment inputs are informative, and additional effective observations still improve performance. It can reuse collection interfaces, field definitions, and processing without changing deployment inputs substantially. Supporting evidence includes improvement with more observations of similar quality and coverage, substantial variability across training subsets, new batches that contain poorly supported conditions, and enough model and compute capacity to use them.

[Hestness et al. (2017)](https://arxiv.org/abs/1712.00409) found approximately power-law declines in generalization error over empirical scaling regimes on several tasks. Model improvements often shifted the curve more than they changed its slope. Where local measurements support such a regime, fit a curve over several data sizes and estimate the gain at the next size. A log–log line is appropriate only over a range in which a power law is plausible. Report the source, models, training resources, quality range, and uncertainty of extrapolation.

### 4.2 Choose between more objects, events, time periods, and repeated measurements

| Expansion | What it adds | What to check |
|---|---|---|
| **New objects** | Between-object variation, first appearances, and patterns shared across objects | Whether distinct identities are genuine and incoming objects resemble the target population |
| **New events or states of the same object** | Within-object variation, conditional responses, and patterns during continued use | Whether events span the required changes and how dependent they are |
| **A longer period** | Slow variation, cycles, phases, and rare events | Waiting time, historical relevance, and changes in the mechanism |
| **Repeated measurements under the same conditions** | Variability, repeatability, and evidence about precision | Stability of the measured state, correlated errors, and common bias |
| **Denser local records** | Short-lived changes, boundaries, local structure, and process detail | Incremental information, dependence, bandwidth, and processing scale |

Generalization to new objects requires between-object support. Detecting an object's change requires observations with suitable timing and conditions. Both kinds of expansion may be worthwhile. Specify the role of each.

### 4.3 Distinguish new observations, copies, and repeated use

Repeated exports of an event, syndicated pages, versions of a document, and overlapping segments of a trajectory need shared provenance. They can change exposure during learning without adding a corresponding real event. Repeated real measurements of one object can establish noise, stability, or dynamics. Deduplication should retain meaningful repeats.

Near-duplicates and long duplicated sequences in language-model corpora can affect memorization, training efficiency, and train–evaluation overlap ([Lee et al., 2022](https://aclanthology.org/2022.acl-long.577/)). Compare unique content and shared origin when assessing sources. Data preparation determines the deduplication procedure.

Additional training passes over existing data are a compute and allocation choice. In their data-constrained language-model experiments at fixed compute, [Muennighoff et al. (2023)](https://papers.neurips.cc/paper_files/paper/2023/hash/9d89448b63ce1e2e8dc7af72c984c196-Abstract-Conference.html) found little difference in loss between up to roughly four epochs over repeated data and the same number of unique training tokens. At higher repetition, the marginal gain from added compute eventually approached zero in their setting. Compare the benefit and cost of collecting new observations with those of reusing existing observations, and count them separately.

### 4.4 Compare acquisition scale with the resources available to use the data

New data require preparation, storage, reading, training, and updates. Under fixed resources, a larger pool may mean fewer uses per record or that only part of it enters the training cycle. Specify both the amount acquired and the amount the system can use.

[Hoffmann et al. (2022)](https://arxiv.org/abs/2203.15556) jointly studied model size, training tokens, and compute for language modeling. Along their estimated compute-optimal scaling path, parameter count and token count grew in roughly equal proportions as the compute budget increased. Their 70-billion-parameter Chinchilla model used about 1.4 trillion training tokens, approximately 20 tokens per parameter. The acquisition decision is whether the project can exploit the proposed data volume. Model configuration and training allocation require their own decisions.

Compare continuing collection, staged acquisition, reuse of compatible sources, and increasing the usable yield of existing records. Count additional observations usable for the intended purpose and include the cost of using them.

### 4.5 Decide whether to expand further or change the source

Continue when new objects and variation still serve the target, usable yield remains stable, important conditions benefit, and learning resources and source updates can keep pace. If new batches mostly duplicate conditions already covered, seek missing conditions. If omitted variables explain the errors, compare acquiring new information. If unreliable measurements or links dominate, improve quality. If the model underuses existing evidence, first compare better ways to represent or model it. Record the source, scale, and model conditions under which marginal task benefit justifies full cost, so a change in deployment or source can trigger reassessment.

## 5. Cover target conditions and environments

Identify which real conditions must become observable, how to acquire their variation, and which differences from deployment would remain.

### 5.1 Identify the dimensions of variation that matter

Coverage can concern object attributes, states, times, sites, devices, environments, input formats, operating procedures, outcomes, and their combinations. Prioritize dimensions that change visible information, the task relationship, available actions, or final loss. Reuse task definitions and error analysis. Before results are available, use the deployment process, domain mechanisms, and source inclusion rules to propose conditions, then collect evidence that tests their importance. WILDS documents the performance effects of naturally occurring shifts across environments and time ([Koh et al., 2021](https://proceedings.mlr.press/v139/koh21a.html)). The current task determines which shifts warrant collection.

### 5.2 Examine combinations as well as marginal coverage

A source may include each object type, device, and environment while missing important combinations. When their interaction matters, map observed, rare, missing, and poorly understood combinations. For many dimensions, start with combinations likely to change the task relationship or loss. [Chapter VI](allocation.md) allocates individual acquisition opportunities.

For continuous states, describe the range, density, and boundary conditions supported by observations. For a multistep process, check whether records cover entry, progression, failure, and recovery. A source restricted to completed cases may require a different logging mechanism.

### 5.3 Compare broader inclusion, additional channels, and collection at the target

| Approach | When to consider it | Benefit and cost |
|---|---|---|
| **Broaden eligibility in the current source** | Existing infrastructure can reach the objects, but filtering, retention, or access rules exclude them | Reuses the interface. Check definitions, quality, and recording cost after expansion. |
| **Add complementary sites or channels** | The required variation already exists in another real setting | Faster coverage of environments and populations. Reconcile differences in meaning, measurement, and maintenance. |
| **Collect in the intended deployment environment** | Differences from previous use are consequential or poorly characterized | Direct evidence about target inputs and processes. Requires access, time, and outcome follow-up. |
| **Establish a dedicated, traceable source** | Important conditions are too rare for routine logs to cover reliably | Sustained evidence for those conditions. Requires separate organization and maintenance and a reference for target frequencies. |

When candidates are already in a usable pool, prioritizing which to collect, label, or learn from belongs to [Chapter VI](allocation.md). When required objects cannot enter the source at all, change the channel or its inclusion criteria.

### 5.4 Distinguish target frequency, training coverage, and stress conditions

Oversampling rare or high-loss conditions can help a model learn critical distinctions or provide cases for stress testing. Retain the acquisition rules, source population, and any available inclusion probabilities or population frequencies. Estimating population incidence, risk, or calibration also requires evidence linking the acquired cases to the target population. Frequencies in synthetic or targeted collections describe their sampling design. Source statistics, routine samples of known coverage, or reliable external population information can supply the reference. Specify how to obtain it before choosing weights or an evaluation design.

### 5.5 Distinguish changes in inputs from changes in the task relationship

Unlabeled target data can reveal input support, missingness, and changes in devices or procedures. Establishing that outcomes have the same meaning, or that conditional outcomes and action consequences still apply, requires outcome data, shared measurements, or mechanistic evidence.

Under covariate shift with a stable conditional outcome distribution and target support in the source, a source example can receive the importance weight $w(x)=p_{\mathrm{target}}(x)/p_{\mathrm{source}}(x)$ ([Sugiyama et al., 2007](https://www.jmlr.org/papers/v8/sugiyama07a.html)). Sparse source support can produce large weights and high variance as a few examples dominate. Consider collecting in those regions. Where source support is absent, reweighting cannot supply observations.

The domain-adaptation analysis of [Ben-David et al. (2010)](https://link.springer.com/article/10.1007/s10994-009-5152-4) distinguishes source error, a discrepancy between input distributions relative to a hypothesis class, and the minimum combined error attainable by a single hypothesis across the two domains. Collecting more samples from the same source can improve estimation but cannot by itself remove incompatibility between tasks. Examine both incremental coverage and task compatibility when adding sources.

### 5.6 Decide whether to continue filling a coverage gap

Determine whether new sources provide real variation in the missing conditions, improve results there, and introduce measurement or workflow differences the project can interpret and maintain. Gains tied mainly to source-specific artifacts call for a target-environment comparison or observations produced by another mechanism. Persistent gaps in important combinations call for revised inclusion criteria. Conflicting outcome definitions require reconciliation or distinct uses. A valid local decision may specify the target range currently supported and the observations needed to extend it. Changes in the task's scope require confirmation at the requirements level.

## 6. Recover histories, process records, and subsequent outcomes

Historical or naturally arriving observations can strengthen inputs or outcome evidence. Determine which can be recovered, linked, and kept current.

### 6.1 Compare recovering history with measuring again

If earlier states, paths, or conditions were recorded, linkage can add information without waiting for remeasurement. Check the variables, time resolution, link to the object, and availability of equivalent history before prediction. Archives, recovered logs, lifecycle records, retained raw signals, and cross-system event linkage are possible sources. Data preparation and [Chapter III](../formulation/joint.md) address how to turn the acquired history into features, state, or sequences. Costs include changing identities, evolving fields, gaps, timestamp interpretation, and version recovery. Distinguish first use with no history from later predictions about the same object.

### 6.2 Retain event time and actual availability time

Historical input must reflect what was available then. Later entries, manual corrections, final accounting, and external backfills need entry and revision times. Snapshots, change logs, or records with validity intervals and release times can reproduce what was visible at a specified deadline. Record the version used by each training extract when recent data can still change. For sources exposing only a final state, compare use as outcome evidence, a different replayable source, or retention of versions from the present onward.

### 6.3 Record intermediate states and incomplete processes

Start and end states alone can hide transitions. Success-only records exclude failures, withdrawals, refusals, and actions never executed. Useful fields can include stage, event order, duration, actual action, anomaly, reason for termination, and visible feedback. Decide what to retain from the state identification, mechanism assessment, or learning target the record must support. Compare full traces, key states, a high-fidelity reference subset, and an event stream sufficient to reconstruct the relevant process. Account for log volume, event linkage, and version maintenance. [Chapter VI](allocation.md) determines the sampling fraction.

### 6.4 Arrange follow-up, waiting, and backfill for an established outcome

An outcome may occur later or may already have occurred without being reported. Retain the time origin, event and reporting times, duration observed, reason follow-up ended, and whether further reports can arrive. Compare fixed waiting periods, continued follow-up, periodic backfill, faster outcome sources, and linkage across complementary sources. Delayed feedback can make recent examples appear negative before their outcome is known ([Chapelle, 2014](https://doi.org/10.1145/2623330.2623634)). [Chapter V](supervision.md) determines how to use these immature or partial outcomes.

Waiting improves completeness but delays the use of recent observations. Backfill can admit recent inputs early and attach outcomes later, at the cost of tracking identities, versions, and updates. A faster source needs compatible semantics and coverage. Multiple sources add linkage and conflict resolution. Weigh these against reporting delays and changes in the recent environment. **Extending follow-up for an existing outcome and changing the time horizon that defines the outcome are separate decisions.** The latter changes the learning target and requires confirmation of the task definition.

### 6.5 Identify how historical selection and action shaped the records

Records may exist only for objects inspected, accepted, shown, or subjected to an action. Identify the eligible population and link selection, action, observation opportunity, and recorded outcome. With selective labels, historical decisions determine whose outcomes become visible ([Lakkaraju et al., 2017](https://doi.org/10.1145/3097983.3098066)). Compare independent follow-up, another channel, logging selection conditions, or permitted changes in acquisition. More follow-up can reveal the outcome of the action actually taken. Comparing other actions requires support under those actions and defensible comparability assumptions, or a credible mechanism ([§9](sources.md#9-obtain-observations-through-permitted-experiments-and-interaction)).

### 6.6 Preserve changes in the mechanism across historical periods

Longer histories can cover rare events and also span changes in devices, rules, behavior, action policies, and measurement definitions. Record change times and versions. Determine whether they affect the inputs, the relationship to outcomes, or both. Compare full reuse, compatible periods only, conditioning on period, recent reference observations, or an explicit auxiliary use of older data. Weigh freshness against rare-condition coverage. Where meaning, correspondence, or timing cannot be recovered, limit use to what is interpretable for the intended purpose. Noisy records with clear semantics may remain useful if their provenance and errors are retained. Compare the value of beginning prospective, traceable observation now.
