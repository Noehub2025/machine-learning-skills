# Which cases to acquire or label

Chapter VI · §§1–7 · [§§8–13](sampling.md) · [§§14–16](investment.md)

**Given the required result, available sources, supervision, and budget, which objects, states, and operations should receive opportunities for collection, annotation, or learning? How much should each receive, in what order, and what feedback would justify continuing, changing, or stopping the investment?**

The same budget can buy observations of more objects, better coverage of a critical condition, more reliable judgments on existing records, more training on selected examples, or corrections in states the system actually visits. Each changes something different. Its value depends on the current solution, the evidence already available, and the deployment requirements.

[Chapter IV](observations.md) identifies usable sources and ways to acquire observations. [Chapter V](supervision.md) explains how those observations can support learning. This chapter allocates specific opportunities. Accessible online materials, existing data, experts, large language models (LLMs) and agents, tools, simulations, and real interactions are all candidates. Consider what useful information each would add and how that information could improve the final result.

| Related work | Decision | What it contributes here |
|---|---|---|
| **[Chapter I](../formulation/targets.md), [Chapter II](../formulation/candidates.md), and [Chapter III](../formulation/joint.md)** | Learning target, solution space, and object structure | Capability to improve, candidate scope, dependencies, and required result |
| **[Chapter IV](observations.md). Observations and sources** | What to acquire, where, and under what conditions | Available pools, sources, measurements, queries, experiments, or generation procedures |
| **[Chapter V](supervision.md). Supervision** | How observations supply labels, comparisons, constraints, or feedback | Meaning of each product, conditions for quality, remaining unknowns, and valid uses |
| **Chapter VI. Allocation** | Which objects and operations to choose, how much to spend, when to act, and how often to repeat | Selection, quotas, order, updates, and stopping decisions |
| **[Chapter VII. Auxiliary tasks](pretext.md)** | Which additional tasks could build a capability the primary task needs | Once the objective and mechanism are clear, compare allocations of data and training to those tasks |

The modeling method determines the sampler, training-batch implementation, optimization settings, and architecture. Validation addresses the credibility of comparisons, statistical inference, and whether a change merits adoption. Existing findings can suffice to settle a particular quota, annotation decision, or ordering question.

## 1. Define the opportunities, objective, and budget

**What can be allocated now, which result should improve, and what resources and elapsed time does each option require?**

### 1.1 Define an opportunity as an action someone can take

One opportunity might be to observe an object or time interval, add a measurement, label an entire output or one component, compare candidates, review a judgment, visit a state, execute one branch, or train again on an existing record.

The unit of allocation can therefore be a record, a group of related objects, a request and its candidates, part of a trajectory, a combination of conditions, or an experiment. Use the objects and dependencies established in [Chapter III](../formulation/joint.md) to choose the unit.

For each opportunity specify **the object or condition, the operation, who or what supplies the result, the resources required, when the result will arrive, and how it will be used**. Several operations may be possible on the same object. The same operation may have different costs and value on different objects.

### 1.2 Distinguish acquisition, annotation, retention, use, and order

| Choice | What changes | What to establish |
|---|---|---|
| **Acquire more or different observations** | Range of objects, scenarios, states, actions, or measurements available | New information and the validity of its source and correspondence to the target |
| **Add judgments to existing observations** | Labels, preferences, local checks, or stronger confirmation | Type of supervision and uncertainty it can resolve |
| **Retain or filter training records** | Evidence available for learning under the current budget | What is excluded and whether the remainder supports the target and required coverage |
| **Change frequencies or quotas** | Training opportunities per object, source, or task | Target importance, actual sampling, and amount of existing evidence |
| **Change order or stages** | When the model encounters material, moves to harder cases, or revisits old tasks | Prerequisites, current proficiency, cumulative exposure, and conditions for switching |
| **Change where interaction and feedback occur** | States visited and points at which the system requests correction or explores | Feasible actions, actual consequences, and conditions for querying or taking control |

Compare these choices separately or in combination. Reusing a record adds exposure. Acquiring distinct objects adds observed variation. Reviewing a label can improve its quality. Tracking these effects separately helps determine where the next unit of budget should go.

### 1.3 Judge value against the target population and task requirements

An allocation should serve an explicit objective, such as average loss in the target population, performance under particular conditions, the cost of critical errors, minimum quality, or several established requirements. Task requirements and existing evidence define the relevant groups, periods, and scenarios.

An object's frequency in the target population, its weight in the task, and its frequency in training can vary independently. State what should improve before deciding how to acquire and use data. Frequent cases affect many routine outcomes. Rare conditions with severe losses can warrant a dedicated budget.

Where requirements compete, show the performance and budget implications of each allocation. Refer proposed changes in delivery priorities back to problem formulation. If the priorities are clear, use them directly.

### 1.4 Determine whether reallocation can close the gap

Check whether relevant conditions occur too seldom, existing records lack sufficient supervision, useful evidence receives too little training, tasks interfere with one another, or training rarely covers states the system itself produces.

Also check whether inputs contain the required distinctions, supervision corresponds to the target, and the model or solver can use it. When the main limitation is missing information, label meaning, or solver capacity, allocate resources to targeted investigation and address the underlying change through the relevant chapter or method.

High error can result from too few opportunities, random outcomes, incorrect labels, a changing target, or limited capability. Keep competing explanations open and choose an investment that changes a condition implicated by one of them.

### 1.5 Account for all resources and elapsed time

Include acquisition and access fees, human time, teacher calls, candidate generation, tools, scoring and filtering, model updates, storage, and verification. Count annotations, objects, tokens, trajectories, and computation separately. Convert differences in length or complexity into actual resource requirements.

Account for turnaround time and throughput. Expert queues, delayed outcomes, equipment schedules, resets, and model updates determine whether evidence arrives in time for the current round of learning. At the same cost, faster results may permit more rounds of adjustment. Slower, direct evidence may resolve a decisive question.

The budget might specify a fixed total, stage limits, daily capacity, or several constraints with a deadline. Identify binding constraints and possible substitutions when comparing one large batch, several adaptive rounds, or a plan that delivers some work early.

### 1.6 Identify what is known at selection time

A selection rule can use only information available when the decision is made. True labels for unlabeled objects, future failures, and outcomes that have yet to mature usually require estimates from available features, current predictions, similar past conditions, or a small reference sample.

At a cold start, use stratification, credible prior knowledge, existing representations, or a small reference batch. A working model and past feedback also allow selection using errors, disagreement, and changes during learning. Record the rule, model version, and which results had arrived so later changes in allocation can be understood.

Include expensive full-pool inference and repeated trial fits in the cost of scoring. Compare the resulting improvement or savings with the computation, delay, and maintenance the rule requires.

## 2. Develop alternatives from the capability gap

**Which investments merit comparison or combination, why might they be valuable, and what finding would change where the next unit of budget goes?**

### 2.1 Start from the distinction the system needs to learn

| Desired improvement | Allocations to compare | What to establish first |
|---|---|---|
| **Overall performance still improves with useful data** | Uniform expansion, stratification by target composition, or more distinct objects | Source coverage, redundancy, training resources, and return on new data |
| **Critical conditions remain poorly supported** | Maintain basic coverage and increase acquisition, annotation, or training for these conditions | Whether conditions are identifiable and accessible, and what more exposure can correct |
| **Many objects can be labeled, but only some are affordable** | Representativeness, diversity, uncertainty, expected learning value, or combinations | Which scores distinguish useful opportunities at this stage |
| **Existing judgments limit learning** | Relabel, verify, adjudicate, add information, or change annotator | Causes of error and genuine disagreement, and whether another judgment adds evidence |
| **Data are plentiful and training compute is scarce** | Select a subset, change the source mixture, or change frequency and retention | Current target, marginal benefit of records, and selection cost |
| **Stages or tasks depend on or interfere with each other** | Interleaving, staged curricula, proficiency-based scheduling, or replay | What order changes and whether cumulative exposure and compute suffice |
| **Failures occur in states seldom seen in training** | Feedback on current states, recovery from failure, and current outputs | Accessible states, who can judge or intervene, and how quickly feedback is needed |

Poor performance on one subset might justify acquiring new objects, correcting labels, training on existing records more often, or supplying a missing input. Identify the expected mechanism before choosing a selection rule.

### 2.2 Keep a simple allocation as a point of comparison

Uniform selection, target-proportionate stratification, simple quotas for critical conditions, and fixed mixtures are usually inexpensive to implement, explain, and maintain. Each can be the working solution or a reference for a more elaborate rule.

Model-based selection merits consideration when opportunities differ substantially in value, informative scores are available, and computing them is affordable. Count extra inference, updates, delays, and maintenance. Adopt a simple allocation directly when the evidence establishes that it meets the requirements.

Some stages need broad coverage and others need concentrated work on a gap. The two approaches can share a budget. Explain the purpose of each share and set its size from current coverage, evidence of benefit, and available resources.

### 2.3 Interpret a score in terms of expected task improvement

Given current evidence and the intended use of the result, how much might an investment improve the final task? One way to express the comparison is

$$
V(a\mid H)=\mathbb{E}\!\left[R_T(f_{\mathrm{current}})-R_T(f_{\mathrm{after}(a)})\mid H\right].
$$

Here $a$ is an operation or set of operations, $H$ is the information available at selection time, and $R_T$ is loss on the stated target. The solution after $a$ includes what the operation actually returns and the learning and inference feasible afterward. Specify the resource budget and deadline.

This quantity describes improvement after learning. If collection itself affects current outcomes, include benefits, costs, and constraints during interaction as well. For a sequential policy, $R_T$ retains the task's initial conditions, time horizon, and subsequent trajectory.

The expression defines the decision. In practice, gaps in coverage, predictive disagreement, estimated error reduction, information gain, gradients, or gains in small learning trials may guide selection. Explain why the proxy should predict improvement here and when a direct measure is needed.

More precise parameter estimates, more reliable labels, tests of particular hypotheses, and better performance after training have distinct uses. Select the reference and score for the intended use.

### 2.4 Compare marginal returns, complementarities, and opportunity costs

An operation's return depends on what has already been acquired or scheduled. Similar selections can be redundant. Complementary conditions, paired records, or shared constraints can make several acquisitions valuable only together.

Compare expected gains and resource use, then account for complementarity within a batch, coverage requirements, shared setup costs, and deadlines. Ranking by benefit per unit cost provides a simple candidate. Dependencies and fixed costs call for comparing complete combinations.

Suppose the budget is 10. Operation A costs 10 and yields an expected gain of 9 (ratio 0.9). B costs 1 and yields 1 (ratio 1.0). Choosing B first leaves only 9, too little for A, so the total gain is 1. Choosing A yields 9. For coverage objectives with diminishing marginal returns, a common heuristic compares a greedy allocation based on marginal gain per unit cost with the best affordable single item and keeps the better candidate.

The next unit of budget could also improve the quality of existing information, preserve exploratory coverage, complete a model update, or obtain decisive reference evidence. Compare these alternatives under the same objective and resource constraints.

### 2.5 Specify each candidate allocation

1. **Intended effect.** Identify the objects, errors, capabilities, or final loss the allocation should improve.
2. **Available opportunities.** Identify eligible objects, states, and operations and how they enter the pool.
3. **Selection rule.** Specify the information, scores, strata, and coverage criteria available at decision time.
4. **Allocation.** Specify what to select, who will do the work, the quantities, and how selections are grouped and ordered.
5. **Resources and timing.** Count acquisition, selection, updates, and verification. Give turnaround times.
6. **Updates.** Identify feedback that would trigger a new score, expansion, reduction, or stop.
7. **Evidence for adoption.** Name competing alternatives, how to confirm gains, and consequential uncertainties.

A local decision can change just one element. For example, hold the sources, labels, and model fixed to compare which objects to annotate, or hold the dataset fixed to compare source quotas.

### 2.6 Obtain evidence that distinguishes the alternatives

Existing evidence of gaps, capacity, and priorities may settle the allocation. When the ranking remains uncertain, obtain enough actual responses, annotation costs, errors by condition, or intermediate learning results to distinguish the options.

Give a pilot a specific question. Do highly ranked objects correct target errors? Does another judgment resolve an important uncertainty? Does a small model's selection transfer to the final model? Are the gains from adjusting after smaller batches large enough to cover the cost of updates?

### 2.7 Find the section that answers the current question

| Allocation question | Section | Decision to take away |
|---|---|---|
| How should initial and ongoing coverage be established? | [3](#3-establish-coverage-through-uniform-or-stratified-selection) | Unit, uniform or stratified rule, baseline and exploratory opportunities |
| Which critical conditions merit more investment? | [4](#4-allocate-resources-to-critical-scenarios-rare-cases-and-high-losses) | Definition, priority, quota, and tradeoffs with other capabilities |
| How can the learning value of an object be estimated? | [5](#5-select-objects-by-their-expected-learning-value) | Purpose of the score, assumptions, cost, and evidence of quality |
| Which selections complement one another in a batch? | [6](#6-select-batches-whose-members-complement-one-another) | Diversity, joint value, dependencies, and batch design |
| When should an object be labeled, relabeled, or checked, and by whom? | [7](#7-allocate-new-labels-repeat-judgments-and-verification-across-available-contributors) | Object and operation, annotator, quality, and cost |
| Which existing records fit a limited training budget? | [8](sampling.md#8-decide-which-existing-records-to-retain-and-train-on) | Subset, retention or replacement, and conditions under which selection is valid |
| How many training opportunities should each source or task receive? | [9](sampling.md#9-allocate-training-frequency-and-quotas-across-sources-and-tasks) | Target weights, sampling, frequency, source quotas, and updates |
| How should training progress through stages and levels of difficulty? | [10](sampling.md#10-schedule-learning-and-progression-in-difficulty) | Purpose of the curriculum, progress, and transition criteria |
| How should recent and older data remain in use? | [11](sampling.md#11-allocate-training-across-recent-data-old-tasks-and-replay) | Retention, replay, old-to-new ratio, and treatment of stale evidence |
| How can the current system be corrected in the states it reaches? | [12](sampling.md#12-obtain-feedback-in-states-the-system-actually-visits) | States, queries, interventions, current outputs, and feedback allocation |
| How should permitted exploration and scenarios be allocated? | [13](sampling.md#13-allocate-permitted-exploration-scenarios-and-interactions) | Visits, branches, task and scenario selection, and execution constraints |
| How should rounds, waiting, and stopping be scheduled? | [14](investment.md#14-schedule-rounds-waiting-budgets-and-stopping) | Update frequency, multiple resource budgets, and conditions for further investment |

Sections 15 and 16 cover adoption and the instructions needed to carry out the allocation. For a local decision, go directly to the relevant section.

## 3. Establish coverage through uniform or stratified selection

**What would provide adequate, interpretable coverage of the accessible population? When should uniform investment continue, and when would stratification or active selection help?**

### 3.1 Define the unit that receives equal opportunity

Uniform allocation may apply to records, distinct objects, events, time intervals, groups, tasks, or sources. Each gives a different distribution of opportunities. If frequently observed objects produce more rows, uniform sampling of rows and uniform sampling of objects serve different purposes.

Use the source inclusion criteria from [Chapter IV](observations.md) to specify which objects can enter the pool. Uniform selection establishes coverage within that pool. Reaching currently inaccessible parts of the target population requires changing the acquisition channel or conditions.

Retain links between near duplicates, records from the same source, and observations along the same trajectory. To cover distinct variation, select by object or source group. Repeated measurements have a separate purpose when estimating random variation within a process or improving measurement precision.

### 3.2 Choose uniform or target-proportionate acquisition

Uniform expansion suits cases where there is little reliable evidence of differences in value, acquisition costs are similar, or further observations still improve overall performance. Selection is inexpensive, intelligible, and easy to maintain.

When the target composition is known, allocate by object type, scenario, or time period and sample randomly within each part. This ties acquisition to anticipated use and leaves a known selection mechanism.

Compare targeted quotas or cost-sensitive selection when particular conditions incur high losses, have poor coverage, or differ substantially in acquisition cost. As returns on the existing allocation decline, reconsider the pool, the operation, and the way the data are used.

### 3.3 Stratify to preserve important conditions and variation

Strata may reflect known classes, object types, environments, times, sources, input lengths, behavioral states, or task conditions. Their defining attributes should be observable when selecting and relevant to the variation that matters.

Allocate in proportion to target frequency, or reserve a minimum for critical strata and direct the balance toward higher expected returns. When many attributes intersect, prioritize combinations that change the target relationship or loss.

When true stratum membership requires a label, use known attributes, search criteria, predictions, or a cheaper screen to find candidates. Revise quotas after results arrive. Track screening yield and omissions so an estimated quota can be distinguished from the number of confirmed cases.

### 3.4 Choose the initial set for the available information

Without a reliable task model, a stratified random sample establishes coverage, representative points in a meaningful representation reduce redundancy, and a small reference batch can clarify source and labeling standards.

Representations or predictions from pretrained models, past tasks, or reusable features may guide initial selection. Establish their relevance to the current task before using coverage, disagreement, or difficulty scores.

The initial set should supply enough evidence for subsequent decisions. Its size depends on target complexity, within-stratum variation, quality references, and resources. If existing data already suffice, proceed to targeted allocation.

### 3.5 Preserve coverage to discover blind spots and support reuse

Selecting exclusively where the current model assigns a high score shapes the feedback it will later receive. A random or stratified share can reveal neglected conditions and source changes while complementing targeted work.

Specify whether this share supports training coverage, characterization of the source, or comparison. Its purpose and the validation design determine whether it enters training.

When several models or future tasks will share the data, compare model-specific selection with broader representative, stratified, or multipurpose sets. Changes in the eventual model and total human effort can both affect the value of active annotation ([Baldridge and Osborne, 2004](https://aclanthology.org/W04-3202/)).

### 3.6 Distinguish sampling for estimation from sampling for learning

To estimate a population proportion, mean, or risk precisely, statistical sampling may use target frequency, within-stratum variation, and acquisition cost. Selecting for training also requires considering learnability, complementarity, transfer, and the current stage of learning.

One acquisition can serve both uses, but each has its own measure of value. After active selection, population estimation can use importance adjustments when selection probabilities and coverage support them. For a fixed population of $N$ objects, let $\pi_i$ be the inclusion probability of object $i$, $S$ the selected set, and $\ell_i$ its loss for a fixed predictor. The population mean loss can be estimated by

$$
\hat R=\frac{1}{N}\sum_{i\in S}\frac{\ell_i}{\pi_i}
$$

Every target object needs $\pi_i>0$. Use actual inclusion probabilities under the implemented design. A retrospective score does not supply them. Very small probabilities produce large weights and can increase variance, motivating a floor on selection probabilities. In a sequential setting, Importance Weighted Active Learning (IWAL) weights queried examples by the inverse of the probability of querying them at that step. It illustrates how active querying can support statistically consistent learning under the method's assumptions ([Beygelzimer et al., 2009](https://icml.cc/Conferences/2009/papers/392.pdf)).

Specify the estimand and selection mechanism. Modeling and validation determine how to use the weights. Add opportunities where critical conditions lack support. If simple stratification meets the requirements, the local design is complete.

## 4. Allocate resources to critical scenarios, rare cases, and high losses

**Which conditions merit priority, why, and how would increased attention affect the overall objective and other required capabilities?**

### 4.1 Distinguish rarity, importance, difficulty, and room for improvement

Frequency describes how often a condition occurs. Importance follows from requirements and consequences. Difficulty describes current model or system performance. Room for improvement concerns the expected return on more opportunities of a particular kind. These quantities may identify different objects.

For rare conditions, check the required coverage and existing evidence. For high-loss conditions, identify the errors causing the loss. For objects with high error rates, ask whether new data, different supervision, or additional learning would change the outcome.

Priority can reflect impact, current capability, expected gain, and cost together. Retain the basis of each component so scores and quotas can be reconsidered when requirements, data, or models change.

### 4.2 Define a priority condition that can be found and checked

Priority conditions may come from required scenarios, target classes, observed errors, input ranges, environmental changes, or states the system visits. Express a condition as a rule that can be queried, annotated, or confirmed once a result arrives.

Combinations can matter even when each class performs well overall. A dedicated quota for an intersection depends on its consequences for the task, existing coverage, and feasibility of acquisition.

When a model or clustering method identifies a subset, establish what substantive distinction it contains before assigning a collection or training budget. A structured error analysis suggests candidates. Task requirements and evidence determine their importance.

### 4.3 Choose the type of investment before setting its quota

| Current limitation | Investments to compare | Benefit and cost |
|---|---|---|
| **Too few distinct objects in critical conditions** | Acquire more objects, environments, or states | Adds real variation, subject to access, occurrence, and acquisition cost |
| **Objects exist but supervision is incomplete or unreliable** | Add labels, local checks, review, or direct outcomes | Makes existing records usable if the new evidence resolves the relevant uncertainty |
| **Useful data exist but receive little training** | Sample more frequently or increase the task quota | Reuses evidence, consumes compute, and can displace training for other capabilities |
| **The task cost of an error is poorly represented** | Use or revise established costs and target weights, then allocate training | Directs learning toward the relevant consequences. [Chapter I](../formulation/targets.md) defines the objective and the modeling method implements the weights |
| **Inputs cannot distinguish important outcomes** | Obtain targeted measurements or reference information | May make the distinction learnable. [Chapter IV](observations.md) determines availability and use in deployment |
| **The current system produces the critical condition** | Collect feedback on the corresponding states, failures, and recoveries | Addresses a gap in visited states and requires feasible interaction, reliable feedback, and timely execution |

Additional observations, repeated exposure, revised task weights, and corrected supervision act through different mechanisms. They can be combined while keeping track of what each contributes.

### 4.4 Find rare cases before their labels are known

A rare class or outcome may be identifiable only after labeling or execution. Source attributes, historical associations, rules, model predictions, external retrieval, and generation conditions can enrich the candidate pool. Confirm membership using the evidence specified in [Chapter V](supervision.md).

Record how many objects were searched, passed screening, were requested, and returned usable results. Broad coverage or an independent channel can reveal conditions the screen misses. For generated or simulated cases, retain evidence connecting the condition to the real target.

Revise quotas using observed hits, usable returns, and task gains. If real rare cases are exceptionally expensive, compare fuller use of existing records, transfer from related conditions, and a feasible solution with explicitly limited scope.

### 4.5 Diagnose the correction a high-loss object needs

High training loss, repeated mistakes, low confidence, or large value-estimation errors can identify difficult objects. Distinguish valid rare patterns from label errors, missing inputs, random outcomes, obsolete records, and model limitations.

Add annotation or training when more valid feedback can correct the error. Repair faulty labels or correspondence, compare ways to supply missing observations, or revisit the model or solver when it cannot express the distinction.

Select difficult objects from records of established quality while preserving coverage of other conditions and difficulty levels. Track whether the cases become learnable, whether improvement affects the required result, and how reallocating opportunities affects other cases.

### 4.6 Balance priority requirements and overall gains

If the task specifies minimum capabilities or constraints on critical errors, provide feasible acquisition and training for those requirements. Allocate the balance by expected marginal return or compare several quota distributions across requirements.

Where tradeoffs are allowed, track overall performance, priority conditions, and other required capabilities. If concentrating on one condition improves it at a significant cost elsewhere, compare additional sources, revised quotas, staging, or replay. Use validation evidence to decide whether to adopt a change.

Research on worst-group performance defines objectives for predefined groups and distinguishes training loss within a group from generalization to that group ([Sagawa et al., 2020](https://arxiv.org/abs/1911.08731v2)). Here the decision is which conditions to prioritize and how many opportunities to allocate. The modeling method specifies the robust objective and training procedure.

Once a condition meets its requirement, retain the opportunities needed for maintenance and monitoring and redirect new resources to other gaps. Reassess priorities when the target population, consequences of errors, or model changes.

### 4.7 Revise priorities in light of learning

Track the amount of usable evidence returned, its quality, changes in local and final performance, and the return on each additional unit of budget.

If several rounds of reliable additional evidence yield little improvement, examine inputs, supervision, the model's use of evidence, and the target definition. If the condition itself keeps changing, consider faster updates or more recent coverage. Identify a mechanism that can be changed before continuing investment.

Set the quota directly when requirements, coverage, and learning results support it. Otherwise, identify the next operation, the result to observe, and how it would affect the allocation.

## 5. Select objects by their expected learning value

**Among objects for which feedback is available, what signal identifies valuable opportunities, and what evidence links it to the current task?**

### 5.1 Match active selection to the opportunities available

**Pool-based selection** chooses from a known set. It suits settings where inputs can be inspected before requesting labels or feedback. The selector can compare objects directly, at the cost of storing and scoring candidates.

**Stream-based selection** decides whether to request feedback as each object arrives. It suits records that cannot be retained for long or opportunities that expire. Account for the remaining budget, arrival rate, and objects that may arrive later. Selection can also operate over a buffered window.

**Actively proposing a query or condition** can mean choosing a measurement location, experimental condition, generated input, or next visit. Chapters IV and V establish feasibility, correspondence to reality, and the validity of supervision. Scoring estimates what the query would reveal about the task.

These forms can be combined. Broaden acquisition if the pool omits relevant conditions. When candidates are plentiful but their relative value is unclear, compare the scores below with a basic allocation.

### 5.2 Choose a score for the uncertainty to be reduced

| Scoring signal | When to consider it | Benefit and main cost |
|---|---|---|
| **Predictive uncertainty** | Current probabilities or candidate scores identify unresolved outputs | Relatively inexpensive. Distinguish uncertainty about the model, random outcomes, missing inputs, and output scale |
| **Model or hypothesis disagreement** | Several distinct, plausible, task-relevant explanations remain | Finds objects that distinguish explanations. Requires multiple models or posterior computations and can miss shared blind spots |
| **Information gain about parameters** | Uncertain parameters affect the mechanism or predictions of interest | Expresses an experimental information objective. Depends on the model, posterior, and relevance of its parameters |
| **Information gain about target predictions** | Target inputs and the effect of candidate feedback on their predictions can be described | Connects information value to the population served. Requires credible target coverage and predictive relationships |
| **Expected reduction in task loss** | Candidate feedback, changes after learning, and final loss can be approximated | Directly addresses the deliverable. Outcome prediction and repeated fitting can be expensive |
| **Gradients, influence, or model change** | The candidate's effect on current learning can be estimated | Indicates a possible learning response. Depends on the current model, approximation, and direction of the target improvement |
| **Expected error or task loss** | Existing records support estimates of difficulty for unseen cases | Concentrates the search for failures. Further feedback must be able to correct them |
| **Representativeness, density, or coverage** | Representations or strata capture task-relevant variation and the pool contains redundancy | Preserves variation with fewer duplicates. Distance and density require a task-specific interpretation |

Selection can also take account of task importance, reliability, and cost. Preserve the meaning of each signal in a combined rule and compare it with simpler alternatives.

### 5.3 Determine what feedback could resolve in an uncertain prediction

Three common classification scores are least confidence $1-\max_y p(y\mid x)$, the margin between the leading two classes $p_{(1)}-p_{(2)}$ (a smaller margin indicates greater uncertainty), and predictive entropy $-\sum_y p(y\mid x)\log p(y\mid x)$. Ranked by uncertainty, they give the same order for binary outcomes. They can differ for multiple classes. Many low-probability classes can affect entropy, while the margin uses only the top two. For numerical or structured outputs, consider predictive variation, local uncertainty, or disagreement among possible results. Specify the output and conditions to which the score applies.

Ask whether feedback would confirm a label, distinguish model explanations, improve precision in estimating a distribution of random outcomes, or supply a missing input. [Gal et al. (2017)](https://proceedings.mlr.press/v70/gal17a.html) used uncertainty in Bayesian deep models to guide active learning.

If high-scoring objects recur and feedback produces little improvement, investigate target ambiguity, measurement error, missing inputs, and model miscalibration. Compare a different operation, additional information, more representative coverage, or another score. For variable-length sequences and large output spaces, examine effects of length, candidate count, and aggregation. Compare costs and scores per meaningful task unit.

### 5.4 Use disagreement to distinguish plausible explanations

Committees, alternative models, approximate posterior samples, or competing mechanistic hypotheses can produce several predictions for one input. Queries that discriminate among them are valuable when the explanations remain plausible and relevant to the task.

In a probabilistic model, Bayesian Active Learning by Disagreement (BALD) measures mutual information between a label and the model parameters. [Houlsby et al. (2011)](https://arxiv.org/abs/1112.5745) express it as

$$
I[y;\theta\mid x,D]=H\!\left[\mathbb{E}_{\theta\mid D}\,p(y\mid x,\theta)\right]-\mathbb{E}_{\theta\mid D}\,H\!\left[p(y\mid x,\theta)\right].
$$

The first term is the entropy of the averaged prediction. The second is the expected uncertainty remaining within each explanation. It describes randomness conditional on the inputs and model assumptions. The difference is large when explanations give substantially different predictions at $x$. If all posterior samples give a binary probability of 0.5, predictive entropy is maximal but mutual information is zero. Labeling that input cannot distinguish the explanations. If half predict 0.9 and half predict 0.1, the mean is still 0.5 but mutual information is approximately 0.37 nats, using natural logarithms. This illustrates the distinction in [Section 5.2](#52-choose-a-score-for-the-uncertainty-to-be-reduced) between uncertainty about a model and randomness in outcomes.

Check what produces the disagreement, what supports each explanation, and whether the feedback could distinguish them. Models trained on shared material or the same distribution, or using the same faulty representation, can share blind spots. Preserve independent sources or broad coverage that can reveal them.

Larger committees and repeated calls cost more. Compare smaller committees, cached predictions, detailed scoring after an initial screen, or scoring only designated conditions. Use [Chapter V](supervision.md) to assess source independence and what the feedback can establish.

### 5.5 Specify which predictions or mechanisms information gain serves

Information gain about parameters measures how much feedback reduces uncertainty about them. Information gain about predictions measures how much it clarifies outcomes at designated target inputs. Parameters can describe many kinds of variation, so select the information objective according to the deliverable.

[Bickford Smith et al. (2023)](https://proceedings.mlr.press/v206/bickfordsmith23a.html) studied prediction-oriented Bayesian active learning, which relates query value to the target predictive distribution. Update the reference population when the target objects or conditions of use change.

Experimental queries can be valued using an explicit model of the mechanism, its prior, and the observation process. When similar adaptive experiments recur, compare learning a design policy in advance with optimizing each experiment as it proceeds. Deep Adaptive Design studies the former option ([Foster et al., 2021](https://proceedings.mlr.press/v139/foster21a.html)). The modeling method specifies the policy. The allocation decision identifies queries, the information sought, and the resources available.

### 5.6 Approximate the task gain after learning

Estimate the learning effect for each plausible response to a candidate, average under the current distribution of responses, and compare expected reductions in target loss. The objective might concern predictive quality, candidate ranking, decision loss, or a specified capability.

This approach requires plausible feedback, a credible target reference, and an estimate of how learning will respond. [Cohn et al. (1996)](https://www.cs.cmu.edu/afs/cs/project/jair/pub/volume4/cohn96a-html/statmodels.html) studied active selection that reduces expected predictive variance over target inputs using statistical models and an approximation that treats bias as negligible. In an application, examine model bias, the approximation of outcomes, and the support for the stated target scope.

When repeated fits or complete outcome estimates are expensive, screen candidates cheaply and compare a few directly. If elaborate estimates give unstable rankings or save little, simpler coverage, disagreement, or intermediate learning results may suffice.

### 5.7 Use proxies for learning response and expected difficulty

Gradients, local influence, update size, and predicted loss estimate how an object might affect current learning. For a specified capability, consider the direction of the update relative to the target as well as its magnitude.

Batch Active learning by Diverse Gradient Embeddings (BADGE) uses gradient representations that reflect prediction uncertainty to select dissimilar candidates, combining a learning signal with diversity ([Ash et al., 2020](https://arxiv.org/abs/1906.03671)). Learning Loss instead predicts task loss for unlabeled objects and allocates labeling accordingly ([Yoo and Kweon, 2019](https://openaccess.thecvf.com/content_CVPR_2019/html/Yoo_Learning_Loss_for_Active_Learning_CVPR_2019_paper.html)).

These scores can depend on model state, warm-up, pseudo-labels, or approximate responses. Concentrate feedback when high scores identify reliable hard cases. Add quality, target, or coverage criteria when noise, scale, or irrelevant variation drives the ranking. The modeling method specifies the auxiliary predictor and its computation.

### 5.8 Supplement model signals with representations, density, and coverage

Pretrained or task-specific representations, known relationships, and strata can reveal similarity, coverage, and duplication. Representative selection captures typical variation. Diverse selection seeks differences beyond the current selection. Combine them according to the purpose.

A dense region can represent many target objects or repeated collection of the same material. A sparse region may contain an important minority, errors, outliers, or out-of-scope objects. Interpret distances and densities with source evidence, target frequency, and task impact.

If a representation obscures task distinctions, compare other representations or strata, or use a small task-specific reference. Coverage can provide a starting point when the model has little signal. Increase task-directed active selection once its judgments become informative.

### 5.9 Check the ranking, its transfer, and its cost

Inspect what high-scoring operations return. Do they reveal new task distinctions, valid judgments, or changes the learner can use? Under the same full budget, compare score-based selection against random selection, stratification, and simple quotas.

When scores come from a smaller model, an earlier version, or another source, check whether they transfer to the intended use. A small set of candidates that distinguish competing rankings can reveal instability. Update the ranking after relevant changes in model, data, or target.

State where the score is informative, how low-scoring regions retain necessary coverage, and what would trigger a different score or operation. Report savings in labels, savings in actual work, and final performance separately.

## 6. Select batches whose members complement one another

**When several opportunities are assigned together, how can their complementarity, shared costs, and dependencies reduce spending on redundant information?**

### 6.1 Define what the batch should accomplish

A batch can cover a set of conditions, distinguish competing explanations, calibrate source quality, or maximize expected task gain within parallel capacity. Specify its purpose before comparing item rankings, stratified quotas, or selection of a whole set.

Several high-scoring objects can yield the same correction. Conversely, modest individual choices may supply a pair, narrow an interval, or impose a joint constraint only when used together. Use the relationships established in Chapters III and V to define the selection unit and assess its value.

Identify which parts of a batch provide basic coverage, targeted additions, quality references, and exploration. A simple combination suffices when it already serves these purposes.

### 6.2 Balance representativeness, diversity, and task priorities

| Batch rule | Conditions favoring it | Benefit and cost |
|---|---|---|
| **Select by stratified quota** | Critical conditions are identifiable and coverage requirements are clear | Easy to apply and interpret. Redundancy and differences in value can persist within a stratum |
| **Select representative points or a covering set** | A meaningful representation describes input variation | Preserves major variation with fewer objects. Depends on distances, outlier handling, and the coverage objective |
| **Diversify within high-value regions** | Individual scores help but some candidates carry similar information | Combines priority and complementarity. Identify the task distinctions diversity should preserve |
| **Add each item by its incremental value** | Effects of selected items on remaining opportunities can be approximated | Accounts for the current combination. Requires repeated computation and depends on the approximation |
| **Estimate the batch's joint information or task gain** | Probabilistic relationships or joint effects on learning can be modeled | Accounts for dependencies within the batch. Modeling and combinatorial computation can be expensive |

For one representative per cluster, count distinct feature vectors and check that each cluster has an eligible member. Different records can have identical vectors. If the rule cannot fill the batch, expand the pool or use the original selection rule.

Core-set active learning selects a batch for coverage in a representation space ([Sener and Savarese, 2018](https://arxiv.org/abs/1708.00489)). In the $k$-center formulation, choose $k$ centers, accounting for any already labeled centers, to minimize the greatest distance from a candidate to its nearest selected point in $S$. A common greedy procedure adds the point farthest from the current selection. This makes outliers influential. Address anomalies and out-of-scope objects, check whether the representation preserves task distinctions, and reserve opportunities for minority conditions with separate requirements.

### 6.3 State the probability model and dependencies behind joint information

Selecting the top $k$ individual mutual-information scores from [Section 5.4](#54-use-disagreement-to-distinguish-plausible-explanations) substitutes their sum for the batch's joint mutual information. Similar objects can count the same information more than once. BatchBALD approximates mutual information between the batch of labels and the model parameters to reduce this redundancy. Its computation and approximation properties depend on the probability model and assumptions such as conditional independence ([Kirsch et al., 2019](https://proceedings.neurips.cc/paper/2019/hash/95323660ed2124450caaac2c46b5ed90-Abstract.html)).

Other tasks can approximate complementarity through target-prediction information, gradient directions, coverage of groups, or observed learning responses. Choose according to the available signals and whether the dependence affects the deliverable.

Preserve shared object, event, source, or trajectory identities. After optimizing a set, inspect its actual variation, target coverage, and acquisition costs to decide whether the extra complexity is worthwhile.

### 6.4 Compare whole and partial queries by actual work

Possible units include entire objects, segments, regions, relations, candidate pairs, or trajectory steps. Local queries suit cases in which much is already known and a few distinctions remain. A whole-object query preserves more joint structure and can spread setup and reading costs across several judgments.

Work on active learning for sequence labeling compares selection signals and annotation effort, illustrating the importance of length and actual cost ([Settles and Craven, 2008](https://aclanthology.org/D08-1112/)). Given the established meaning of supervision, compare full labels, critical positions, staged completion, or grouping requests by object.

Include each contributor's capacity, common setup costs, required context, and dependencies that prevent splitting a request. If equal request counts entail unequal work, compare the usable supervision completed and the cost incurred.

### 6.5 Choose batch size and concurrency to match update capacity

Small batches absorb new feedback quickly but require more frequent scoring, dispatch, and model updates. Large batches support parallel work and spread fixed costs across requests, while committing more decisions on the same earlier information.

Count outstanding asynchronous requests as committed resources. If a new request may duplicate an outstanding one, reserve a slot, choose a complementary item, or wait for a decisive result before dispatching the next batch.

Turnaround, capacity, task change, and update cost determine batch size. Refresh rapidly changing scores more often in the affected regions. Larger batches may suit slowly changing scores when throughput limits progress. [Section 14](investment.md#14-schedule-rounds-waiting-budgets-and-stopping) covers the complete schedule and stopping rules.

### 6.6 Adjust the rule using observed complementarity and returns

Check which conditions each additional batch covers, how many distinct corrections it yields, which requests duplicate information or cannot be answered, and what accounts for the cost.

If individual scores are useful but batches underperform, compare diversity, conditional marginal gains, and quotas. If large distances in the representation correspond to small task differences, change the representation or strata. If fixed quotas continue to spend on adequately covered regions, revise their purpose and size.

When joint selection is expensive, screen cheaply and optimize within a smaller pool. Base adoption on final task gain under the complete budget.

## 7. Allocate new labels, repeat judgments, and verification across available contributors

**Which object should receive the next judgment or measurement, what should be done, and who should do it to add the most usable evidence?**

### 7.1 Compare the object, operation, and provider together

For the same object one might request a new label, a second judgment, expert adjudication, an additional input, or a tool check, or wait for a more complete outcome. Interpret an object's ranking in the context of the proposed operation.

Use [Chapter V](supervision.md)'s definition of each product. Compare the uncertainty it can resolve, the reliability or detail it adds, and how the model could use it. If an object matters but the current annotator cannot judge it, change the operation, supply more information, or use a suitable source.

Full costs include preparation, reading, interaction, waiting, review, and revision. Allocate the next round using the number of responses, proportion that yield determinate judgments, quality, and learning gains.

### 7.2 Weigh new objects against better evidence on existing ones

| Current gap | Operations to compare | Basis for selection |
|---|---|---|
| **Important variation has yet to be observed** | Acquire new objects, states, or conditions and request relevant supervision | Additional target coverage and source cost |
| **Existing labels contain correctable errors** | Review, relabel, or request expert adjudication | Extent of error, reliability of the new judgment, and affected records |
| **Existing opinions leave the target uncertain** | Obtain independent judgments, a check using a different mechanism, or a fuller outcome | Whether new evidence distinguishes competing explanations and how many judgments are needed |
| **The distribution of judgments or random variation matters** | Collect more judgments or repeated observations on relevant objects | Population, conditions, and statistical precision defined in [Chapter V](supervision.md) |
| **Missing inputs make judgment difficult** | Obtain additional material, measurements, history, or process information | Whether it makes the outcome identifiable and learnable under deployment conditions |
| **The outcome has yet to mature** | Extend follow-up, wait for the outcome, or use a supported timely proxy | Deadline, completeness, and remaining opportunities to use the result |

[Sheng et al. (2008)](https://archive.nyu.edu/handle/2451/27818) compared acquiring a first label on a new object with obtaining another label on an existing object under noisy annotation. Consider binary labels from independent annotators, each correct with probability $p=0.7$. Majority-vote accuracy increases from 0.70 with one vote to 0.784 with three and 0.837 with five. Spending the same four additional judgments on new objects yields four extra records with label accuracy 0.7 each. The choice depends on whether too few objects or label noise limits the model more. For $p<0.5$, more independent votes make the majority less accurate. Shared materials or teachers can correlate errors and reduce the gain below the independent calculation. Define the relabeling scope using correctability, source dependence, object value, and full costs.

### 7.3 Choose the granularity of supervision and whether to fill gaps in stages

Full answers, local labels, pairwise preferences, grades, intervals, error locations, and process checks differ in acquisition cost and information. Choose the most valuable granularity for the use established in [Chapter V](supervision.md).

A cheap screen or coarse judgment can precede detailed work on objects that affect the final decision. Direct full annotation can save repeated reading and scheduling. Compare the yield of follow-up work, context costs, and the importance of the unresolved parts.

For partial annotation, record which positions were eligible and selected, why, and how the remainder will be used. Recurrent unresolved structural errors within one object may warrant more complete joint annotation or another operation.

### 7.4 Match providers to expertise and turnaround

Possible providers include general annotators, domain experts, existing models, LLMs of different capabilities, tool checks, solvers, and the actual environment. Compare the operations each can perform, reliability by condition, when it abstains, cost, and response time.

[Yan et al. (2011)](https://icml.cc/2011/papers/596_icmlpaper.pdf) studied joint selection of objects and annotators with input-dependent expertise. Practical options include assigning cases by condition, seeking multiple judgments, expert review, and escalating difficult cases.

Assess expertise and reliability against an appropriate reference. If past assignments consisted mainly of easy cases, use a targeted pilot to assess harder ones. Where contributors share sources or teachers, examine common errors before estimating the information provided by another judgment.

### 7.5 Allocate LLM and agent budgets across generation, judgment, and verification

A model budget can fund more inputs, a stronger teacher, additional candidates, fuller source material, more computation per solution, tool execution, or independent verification. Identify whether coverage, answer quality, comparison quality, or observed outcomes limit progress.

For bulk labeling of real inputs, assign teachers by task condition and concentrate reliable checks and expert references where they matter. When an agent gathers evidence, acts, or verifies over several steps, count the entire sequence, recovery from failures, and waiting time.

[Zhang et al. (2023)](https://aclanthology.org/2023.findings-emnlp.872/) used large language models as active annotators (LLMaAA) in an iterative procedure that combines active selection, model-generated annotation, and training of a task-specific model. A small set of human labels supplied demonstrations and a quality reference. This concentrates teacher calls on selected objects. Record how reference data participate in selection or reweighting, and retain independent evidence for deciding whether to adopt the result.

Repeated responses can supply alternatives or reveal disagreement. Use [Chapter V, §7.5](supervision.md#75-combine-model-judgments-with-external-verification) to check whether agreement reflects independent evidence or a shared source of error. Decide whether to spend the next call on the same object, a different object, another source of feedback, or a more direct check. [Section 12](sampling.md#12-obtain-feedback-in-states-the-system-actually-visits) discusses opportunities at different levels of the current model's output.

### 7.6 Compare direct assignment and escalation

**Direct assignment** suits well-defined requirements and providers with established areas of competence. **Low-cost screening followed by escalation** suits inexpensive operations that resolve many cases and leave a smaller group requiring stronger evidence. **Parallel judgments** are useful when distinct information or expertise is genuinely complementary and all results can arrive in time.

Escalation can depend on task impact, source conflict, whether a judgment is possible, check results, and recent quality references. Review some directly accepted and screened-out cases to detect missed referrals and confident errors.

Compare the full cost from request to usable evidence. Extensive repairs to inexpensive results may favor direct assignment to a more reliable provider. If an expensive provider mainly repeats known information, reduce its share and fund a more informative operation.

### 7.7 Allocate across fidelity levels, information sources, and execution environments

Where several measurement or simulation fidelities, external sources, or environments are available, broad low-cost sources can support discovery and screening. More direct or precise sources can supply confirmation and calibration at critical points.

Use the cross-source correspondence and error interpretation from [Chapter V](supervision.md). Concentrating high-quality opportunities where sources disagree, impact is high, references are missing, or an important choice is imminent can be more valuable than uniform precision.

Online searches and retrieval requests can also be allocated by source, object, time, and attribute to confirm. If capacity or reach limits progress, return to [Chapter IV](observations.md) to improve acquisition. Here the decision concerns the number, order, and complementarity of specific requests.

### 7.8 Build an annotated set for the intended range of uses

Labels for multiple models, versions of a task, or in-context learning must account for immediate gain and intended reuse. Compare a model-specific collection, a broader representative set, and portions reserved for distinct purposes.

[Su et al. (2023)](https://arxiv.org/abs/2209.01975) selected examples for annotation in advance and later retrieved demonstrations for individual requests. Allocate labels here according to the intended uses of the collection. Once labeled examples are available, use [Chapter XV, §8.3](../deployment/cold-start.md#83-select-support-for-its-task-use) if the open question is what evidence a new task needs, and [Chapter XII, §8.4](../inference/context.md#84-select-examples-by-task-relationship-and-benefit-to-the-consumer) to select examples for a particular request.

State the intended reuse, the model and version on which selection depends, and which parts might merit new labels or expansion after conditions change. Without a reuse requirement, the current use suffices to determine the allocation.
