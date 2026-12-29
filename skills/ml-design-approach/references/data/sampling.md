# Retention, sampling, replay and exploration

Chapter VI · [§§1–7](allocation.md) · §§8–13 · [§§14–16](investment.md)

## 8. Decide which existing records to retain and train on

**When existing data exceed training or retention capacity, which subset should be selected, what information must it preserve, and do the savings justify the cost of selection?**

### 8.1 Identify the resource the subset should save

A subset may save annotation, reading, transfer, storage, training, or repeated experimentation. Identify the limiting resource before comparing full use, simple random or stratified subsets, and targeted selection.

Selection can itself require full-dataset inference, warm-up training, gradient storage, or multiple fits. These costs may be substantial for one use. If a set will serve repeated training runs, compare construction cost over the expected number of uses.

Raw data retention and the current training list are separate decisions. Where access and capacity allow, retain source records that can be checked, refreshed, or restored if the target changes.

### 8.2 Compare methods by what the subset should preserve

| Selection method | Intended property | Conditions and costs |
|---|---|---|
| **Random or stratified subset** | Basic composition and critical conditions | Simple, with clear costs. Rare variation and correlated duplicates need attention |
| **Quality and semantic filtering** | Reliable evidence with the intended meaning | Depends on [Chapter V](supervision.md)'s quality judgments. Preserve valid hard cases and required rare conditions |
| **Representative or geometric coverage** | Variation in inputs, objects, and task conditions | Requires a suitable representation and task-relevant coverage objective |
| **Gradient or target-response matching** | Effect of the full data or target reference on learning | Requires model signals, adequate approximations, and suitable weights. Adds computation and updates |
| **Difficulty, forgetting, or influence scores** | Records likely to change current learning | Scores depend on model and stage. Investigate noise, outliers, and out-of-scope cases separately |
| **Capability-directed selection** | Evidence useful to a specific deliverable | Requires a target reference, evidence of transfer across models, and full cost comparison |
| **Data valuation and contribution attribution** | Contribution to a specified learning procedure and utility | Depends on other records and use conditions. Fixed-budget selection also requires complementarity |

Each method can incorporate critical quotas and be compared with simple baselines. Identify the effects preserved, where coverage becomes thin, and how to detect records that should be restored.

### 8.3 Approximate the learning effect of a larger set with a coreset

A coreset can use a small number of weighted records to approximate how the full dataset or a target reference affects learning. [Mirzasoleiman et al. (2020)](https://proceedings.mlr.press/v119/mirzasoleiman20a.html) constructed coresets that approximate a full gradient. The gradient-matching method GRAD-MATCH can instead match gradients on training or validation data ([Killamsetty et al., 2021](https://proceedings.mlr.press/v139/killamsetty21a.html)).

Specify the objective, model, and training state to approximate, and the conditions that need explicit coverage. Interpret theoretical results within their assumptions about the model, smoothness, and approximation quality. The modeling method implements the gradients and weights.

Selection can occur once or be refreshed as the model changes. If an initially effective subset loses value later, check how long the scores remain valid, what the subset covers, and whether it approximates the right objective. Compare refreshing it, expanding it, or returning to broader data.

### 8.4 Use attribution to propose records, then assess their joint value

Data Shapley averages a record's marginal contribution over combinations of other data for a specified algorithm and utility ([Ghorbani and Zou, 2019](https://proceedings.mlr.press/v97/ghorbani19c.html)). It may help explain source contributions, identify records for review, or propose a subset.

Fixed-budget selection requires judging records together. Substitutable records may each receive credit, and complementary records can depend on which others are retained. [Wang et al. (2024)](https://proceedings.mlr.press/v235/wang24cg.html) examined conditions under which Data Shapley is informative for selection.

Define the attribution question first. For final selection, also compare coverage, complementarity, cost, and the actual combination's return. Expensive attribution may be justified by explanation or reuse. Cheaper proxies may suffice for rapid screening.

### 8.5 Select instruction or task data for a target capability

With a broad collection, a small reference set demonstrating the desired capability can identify records likely to support it. Low-rank Gradient Similarity Search (LESS) selects instruction data for target capabilities using low-dimensional gradient features. Its construction accounts for training state, the optimizer, and variable sequence length ([Xia et al., 2024](https://proceedings.mlr.press/v235/xia24c.html)).

Check which actual requirements the reference covers, how the scoring and final models correspond, and whether the selection preserves other required capabilities. Include warm-up, feature computation, indexing, and refresh costs.

Recheck ranking quality if the capability, model scale, or learning procedure changes. A targeted portion can be combined with broad coverage. Judge value by performance on the deliverable, since superficial topical similarity is an insufficient measure.

### 8.6 Compare retaining original records with constructing compressed training data

A different use of the budget is to construct a small set of new training records that conveys information from a larger dataset under specified learning conditions. Matching training trajectories in dataset distillation provides one example ([Cazenavette et al., 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Cazenavette_Dataset_Distillation_by_Matching_Training_Trajectories_CVPR_2022_paper.html)).

Constructing records adds a development procedure and changes the training content and its provenance. Chapters IV and V cover construction and the resulting supervision. The modeling method supplies the distillation procedure. Compare construction costs, expected reuse, transfer across models, and final resource savings.

Use a compressed set within the model and training conditions that support it. When broad reuse, direct inspection of original evidence, or frequent target changes matter, include these requirements when comparing distillation with ordinary subsets, frequency adjustments, and full-data training.

### 8.7 Adjust retention for quality, difficulty, and the useful life of a score

Early errors and gradients can indicate how records affect learning. [Paul et al. (2021)](https://proceedings.neurips.cc/paper_files/paper/2021/hash/ac56f8fe9eea3e4a365f29f0f1957c55-Abstract.html) studied early importance scores and their relationship to factors including label noise. Determine whether high scores in the current task identify learnable distinctions or evidence that needs correction.

Fixed subsets are easy to reuse and audit. Dynamic subsets can track model and target changes. Choose according to score lifetime, refresh cost, and the risk of losing coverage. Retain original scores, versions, and actual use to explain subsequent differences.

If a subset improves the current reference but weakens required conditions, compare restoring records, constraining quotas, or revising the selection objective. If selection and maintenance nearly consume the resources saved, a simpler subset or broader use may be preferable.

## 9. Allocate training frequency and quotas across sources and tasks

**Once usable evidence enters training, how often should each record, source, or task participate, and how should its contribution to the final objective be preserved or changed?**

### 9.1 Distinguish target weights from sampling probabilities

Target weights determine the intended contribution of each loss. Sampling probabilities determine which records are used on each draw. To change sampling for computational efficiency while preserving a fixed empirical objective, account for the probability of each draw.

For a finite dataset with objective $\sum_i p_i\ell_i$, draw $i$ with probability $q_i$ and weight its loss by $p_i/q_i$. Then

$$
\mathbb{E}_{i\sim q}\!\left[\frac{p_i}{q_i}\,\ell_i\right]=\sum_i p_i\ell_i ,
$$

provided $q_i>0$ wherever $p_i>0$ and $q_i$ describes the actual draw. Dividing the batch's weighted sum of losses by its sum of weights gives a self-normalized estimate that is generally biased, especially in small batches. For independent draws at fixed parameters, the probabilities that minimize the total variance of the weighted stochastic gradient are proportional to $p_i\lVert\nabla\ell_i\rVert$. In practice, gradient norms usually require approximation and scores cost compute. Specify the probabilities and weights needed for the objective. The modeling method implements training.

[Katharopoulos and Fleuret (2018)](https://proceedings.mlr.press/v80/katharopoulos18a.html) considered both gradient variance and scoring costs when using importance sampling to accelerate learning of a fixed objective. If the intention is to change the final tradeoff across conditions, specify the changed objective and compare its consequences.

### 9.2 Set quotas in meaningful units

Quotas by object, record, token, sequence, trajectory, episode, or compute time imply different amounts of learning. Account for variable sequence and trajectory lengths and differences in computation per unit.

Track coverage of distinct objects, cumulative exposure, and actual resource consumption. A source may supply many records that largely duplicate familiar cases, or many tokens covering very few situations.

Source capacity and refresh rate also constrain quotas. Track repetition when a small source receives a large share. For a growing source, specify when old and new portions become eligible. Revise estimates using actual use when requested and completed amounts differ.

### 9.3 Choose fixed mixtures or adaptive quotas

A fixed mixture can reflect target composition, available volume, quality, critical minimum requirements, or past trials. It suits relatively stable sources and targets when maintenance costs matter.

A common fixed rule uses temperature sampling, $q_k\propto n_k^{\alpha}$, where $n_k$ is the amount of data from source $k$. Setting $\alpha=1$ gives sampling proportional to size. As $\alpha\to0$, nonempty sources receive equal shares. The multilingual model XLM-R used $\alpha=0.3$ in pretraining ([Conneau et al., 2020](https://aclanthology.org/2020.acl-main.747/)). For sources containing 90% and 10% of the data, this exponent yields shares of about 66% and 34%. At fixed total draws and with uniform sampling within sources, each record in the smaller source is used about 3.4 times as often as under size-proportional sampling. Check repetition against the discussion of repeated passes in [Chapter IV](observations.md) when increasing a small source's share.

Adaptive quotas may respond to relative difficulty, learning progress, target gains, benefits to other tasks, or forgetting. They require reliable feedback by condition and incur scoring and refresh costs. Fluctuating allocations can add costs of their own.

A stable base allocation can accompany a flexible share for specific gaps. [Chapter VII](pretext.md) determines whether an auxiliary task should be introduced. Once tasks and uses are established, compare their data volumes, training frequencies, and quotas by stage.

### 9.4 Compare the evidence used to learn a data mixture

| Method | How it sets source quotas | What to check |
|---|---|---|
| **Domain Reweighting with Minimax Optimization (DoReMi)** | A small proxy learns domain weights from excess loss relative to a reference model. Average weights determine the data mixture for a larger model | Suitability of reference, domains, and units. Does the gap identify improvable loss, and do proxy cost and transfer justify the method? |
| **Domain Reweighting with Generalization Estimation (DoGE)** | A proxy estimates how each source contributes to a generalization objective and learns domain weights for a larger model | Target reference, source relationships, gradient approximation, and transfer across models and budgets |
| **RegMix** | Train small models with different mixtures, fit a regression relating mixture proportions to performance, and search for a suitable mixture | Coverage of plausible proportions, source capacity, transfer of the mixture ranking, and total trial cost |

[Xie et al. (2023)](https://proceedings.neurips.cc/paper_files/paper/2023/hash/dcba6be91359358c2355cd920da3fcbd-Abstract-Conference.html) use excess loss against a reference, [Fan et al. (2024)](https://proceedings.mlr.press/v235/fan24e.html) estimate contributions to generalization, and [Liu et al. (2025)](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5f67d864aae6115374fed7beddd119e0-Abstract-Conference.html) run empirical trials of mixtures. Each illustrates a basis for estimating quotas. The modeling method supplies the particular optimization or regression procedure.

Transferring quotas learned on a proxy and continually reallocating data during final training are distinct choices. The former needs evidence of transfer. The latter needs timely feedback and a budget for updates. If the target, scale, or relationships among sources change, revisit the evidence that affects selection.

### 9.5 Combine hard-example sampling with effective coverage

When already-mastered records consume much of the budget, increase exposure to reliable hard examples. Online hard example mining for region-based object detection illustrates selecting training material by current loss ([Shrivastava et al., 2016](https://openaccess.thecvf.com/content_cvpr_2016/html/Shrivastava_Training_Region-Based_Object_CVPR_2016_paper.html)).

Use [Section 4.5](allocation.md#45-diagnose-the-correction-a-high-loss-object-needs) to diagnose difficulty and preserve necessary positive and negative relationships, ordinary conditions, and rare cases. Where negatives are needed, use the definition established in [Chapter V](supervision.md) and retain the unknown or unexposed status of candidates that lack evidence.

Refresh priorities and quotas as the learner masters difficult examples, scores become stale, or other capabilities decline. If additional exposure keeps going to the same few records, compare acquiring distinct objects, checking the evidence, or changing the inputs.

### 9.6 Compare repeated training with acquiring new data

Reuse gives the model more opportunities to learn existing content. Distinct objects can add support and variation. Relabeling can improve evidence quality, and justified augmentation supplies corresponding variations. Identify what each option adds.

[Muennighoff et al. (2023)](https://proceedings.neurips.cc/paper_files/paper/2023/hash/9d89448b63ce1e2e8dc7af72c984c196-Abstract-Conference.html) studied how returns vary with data repetition and compute in data-constrained language models. [Chapter IV](observations.md) discusses their results within the settings studied. Choose the extent of repetition according to the current model, data quality, coverage, and budget.

Additional training merits comparison when existing records still exhibit consistently reducible errors. If missing conditions drive the errors, acquiring distinct objects addresses the gap more directly. Return to [Chapter V](supervision.md) for limitations in supervision and [Chapter IV](observations.md) for missing inputs. Compare the combined cost of acquisition, selection, and training.

### 9.7 Record the sampling mechanism and adjust quotas using task results

Record planned quotas, actual samples, completed use, and the versions of the model and feedback used for allocation. Interpret probabilities according to the actual mechanism, including stratification, repeated draws, sampling without replacement, and adaptive rounds.

[Farquhar et al. (2021)](https://oatml.cs.ox.ac.uk/publications/202101_Farquhar2021On.html) showed why bias in statistical estimation and the performance of the trained model need separate analysis in active learning. Assess probability correction with respect to the objective, model, finite data, and evidence for adoption.

Expand or stabilize a quota when it delivers expected overall or local gains. If capacity, repetition, task interference, or maintenance costs limit returns, compare changing proportions, revising order, adding a source, or simplifying the rule.

## 10. Schedule learning and progression in difficulty

**How should the same material be staged, ordered, or interleaved, and what change in capability justifies moving to the next stage?**

### 10.1 Identify the limitation that order should address

Order can help establish foundations quickly, respect prerequisites, reduce early instability, focus on a bottleneck, or deliver a valuable capability before a deadline.

Specify whether the change concerns presentation order, repetitions per record, the set eligible at each stage, or quotas across tasks and sources. Reordering a fixed set and gradually admitting previously excluded records give different learning opportunities.

Stages can follow a preset schedule or respond to current capability and feedback. Retain random interleaving as a feasible alternative when the objective, data, and compute support it.

### 10.2 Compare conditions favoring different schedules

| Schedule | When to consider it | Benefit and cost |
|---|---|---|
| **Random or fixed-proportion interleaving** | No clear prerequisites and several conditions need continual coverage | Simple and stable. May take longer to focus enough work on one bottleneck |
| **Stages built around known prerequisites** | A later task demonstrably depends on an identifiable foundational capability | Organizes training around dependencies. Check that the stage definitions cover other necessary capabilities |
| **Start with easier cases and expand the set** | Easier valid records help establish early capability | Controls early difficulty and noise. Specify when hard examples and rare cases enter |
| **Prioritize reliable hard cases** | Foundations are in place and a few unmastered distinctions limit progress | Targets the bottleneck. Account for evidence quality, other conditions, and forgetting |
| **Allocate by current learning progress** | Repeated observations show which material still yields gains | Responds to changes in capability. Depends on progress estimates, stage feedback, and update costs |
| **Train in blocks with interleaved revisits** | Some material benefits from concentrated practice while old skills need maintenance | Combines stage efficiency with continuing coverage. Requires revisit choices and quotas |

Empirical curriculum comparisons involve ordering, how quickly examples enter training, and finite budgets ([Wu et al., 2021](https://research.google/pubs/when-do-curricula-work/)). Identify the mechanism of interest before comparing schedules under the actual learning conditions.

### 10.3 Establish how difficulty and progress can be measured

Difficulty may reflect the task mechanism, structural complexity, input length, required steps, human judgments, current loss, or success rate. These measure different properties. Explain their connection to current capability and the required result.

Longer inputs may cost more computation or merely contain repetition. Higher loss may indicate an unlearned regularity or incorrect supervision. Use [Section 4.5](allocation.md#45-diagnose-the-correction-a-high-loss-object-needs) to distinguish these cases before ordering by either signal.

Estimate learning progress from comparable performance over time within a condition, errors resolved, or changes in a target capability. Use adequate reference data and comparable versions. When model, task difficulty, or data composition changes simultaneously, record the differences and use validation to determine which conclusions follow.

### 10.4 Choose a predefined curriculum or self-paced learning

A predefined curriculum uses prerequisites or difficulty assessments external to the model. It suits tasks with understood mechanisms that change slowly. Self-paced learning adjusts eligibility or weights according to how the current model handles each record.

[Kumar et al. (2010)](https://proceedings.neurips.cc/paper_files/paper/2010/hash/e57c6b956a6521b28495f2886ca0977a-Abstract.html) studied progressive admission of examples based on the current learning state in latent-variable models. Compare predefined and adaptive progression here. The modeling method supplies the objective, thresholds, and training procedure.

An executable curriculum identifies entry conditions, progression criteria, opportunities for material still excluded, revisits to earlier content, and reasons to change pace. Near a deadline, compare expanding coverage early with spending longer on the current stage.

### 10.5 Address transfer, interference, and stage changes across tasks

Established tasks or sources can be mixed simultaneously, alternated, or concentrated in stages. Look for evidence of shared capabilities, prerequisites, resource limits, and interference.

Examine how learning one body of material changes other required capabilities. Compare joint learning, reduced quotas for conflicting tasks, different stages, or more replay. The modeling method coordinates architecture and objectives. The allocation specifies opportunities for each task.

Use [Chapter VII](pretext.md) to establish how a new auxiliary objective would serve the primary task. Once objectives are clear, current performance, learning progress, and forgetting can guide quotas and stage transitions.

### 10.6 Evaluate schedules by cumulative exposure and deadline

For each curriculum, report the data eventually used, repetitions per item, compute consumed, and the point in time being compared. Time to an early target and capability delivered at the final deadline answer different questions.

If an ordering helps mainly under short budgets, judge it against the project's actual deadline. If stages add expense for little gain, compare random interleaving or simpler quotas. Accelerate admission or add revisits when critical conditions keep missing out.

End a curriculum or a stage on the basis of demonstrated capability and remaining goals. If further progress requires different sources or supervision, identify the gap for the relevant chapter.

## 11. Allocate training across recent data, old tasks, and replay

**As data arrive or the model changes, which historical records remain worth retaining and using? How should opportunities be divided between adaptation and capabilities that must persist?**

### 11.1 Identify historical capabilities that remain part of the target

Older data can preserve required skills, rare critical conditions, or variation seldom present in today's stream. Recent data may better reflect current objects, inputs, or relationships. Establish the time period and conditions the target must cover.

Aging can mean changing input frequencies or target relationships, revised labels, or a source update. Determine which evidence remains valid, which needs reconstruction under a new definition, and which serves only to explain historical behavior.

Compare a recent window, a mixture of all history, condition-specific retention, and replay from a limited buffer. The required capabilities determine the value of historical records.

### 11.2 Separate what to retain from how much and what to replay

Historical replay involves at least four choices. Decide what enters the buffer, the ratio of old to new training, which retained records get priority, and when to replace, refresh, or reacquire their evidence.

A broad buffer can cover many conditions even if current replay focuses on forgetting or critical cases. Another option is a small fixed reference plus a changing buffer of recent data. Compare storage, computation, and ability to recover a capability for each.

Dark Experience Replay uses historical records and past model outputs to help retain capabilities in continual learning ([Buzzega et al., 2020](https://proceedings.neurips.cc/paper_files/paper/2020/hash/b704ea2c39778f07c617f6b7ce480e9e-Abstract.html)). [Chapter V](supervision.md) and the modeling method establish what supervision past outputs supply and how distillation uses them. Here the decisions concern storage and reuse.

### 11.3 Choose retention according to the coverage objective

| Retention rule | Suitable objective | Main tradeoff |
|---|---|---|
| **Rolling recent window** | Rapidly changing relationships or a premium on recent relevance | Timely. Older conditions need a separate means of retention or recovery |
| **Uniform random retention from the stream** | Cover the stream actually seen within fixed capacity | Clear selection mechanism. Source bias and critical minorities need separate attention |
| **Stratification by class, scenario, or task** | Historical capabilities or minimum coverage are specified | Preserves required conditions. Quotas and updates across strata require maintenance |
| **Representation-based or representative retention** | Input variation matters more than record count | Reduces duplicates. Depends on the representation and its useful life |
| **Retention by forgetting, influence, or difficulty** | Current learning signals identify valuable historical examples | Focuses on relevant records. Check score age, noise, and narrowing coverage |

Reservoir sampling retains a random sample of fixed size when stream length is unknown ([Vitter, 1985](https://doi.org/10.1145/3147.3165)). Keep the first $k$ records. On arrival of record $t>k$, admit it with probability $k/t$ and, if admitted, replace a uniformly random retained record. After $t\geq k$ arrivals, each record seen has probability $k/t$ of remaining. This covers the stream that actually arrived. Recency, target weights, or group minimums require corresponding retention rules.

### 11.4 Choose replay priorities for existing experience

Set replay frequencies for old transitions, trajectories, or labeled records by current error, forgetting, changes in estimated value, or relevance to the target. Keep the stored set distinct from the distribution sampled from it.

Prioritized Experience Replay uses a learning signal to replay important transitions more frequently and addresses the resulting change in sampling distribution ([Schaul et al., 2016](https://arxiv.org/abs/1511.05952v4)). The probability is $P(i)=p_i^{\alpha}/\sum_k p_k^{\alpha}$. With proportional prioritization, $p_i$ is typically the absolute temporal-difference error plus a small positive constant. Setting $\alpha=0$ gives uniform replay. The importance weight is $w_i=(N\cdot P(i))^{-\beta}$ for a replay memory of $N$ transitions. The paper scales these weights by the maximum weight over the replay memory and gradually increases $\beta$ to 1. The modeling method determines the particular priorities, correction, and update.

Persistent large errors may reflect noise, random consequences, outdated targets, or an unlearned distinction. Update priorities using quality, repetition, and coverage where relevant, and reserve some opportunities for valid experience left unvisited for a long time.

### 11.5 Distinguish reuse, reevaluation, and fresh acquisition

Training again on the same record adds exposure. Relabeling or reevaluating it changes supervision. Restoring an old scenario and running a new policy produces a new trajectory. Generating new outputs for the same input changes the candidates and possible feedback.

These four options can compete or be combined. If a record omits critical states, repeated training uses only what it contains. When fuller outcomes or current behavior are needed, compare relabeling, branching, or new acquisition.

If an updated evaluator rescores old experience, preserve the links among the actual event, original judgment, and new estimate. If targets or label definitions change, use [Chapter V](supervision.md) to establish the new construction before deciding how many records to update.

### 11.6 Compare limited replay, broader mixtures, and periodic retraining

With limited storage and update budgets, replay allows continued use of historical evidence. When broader data and enough compute are available, also compare all-history or stratified mixtures, periodic retraining, and other feasible update methods.

Compare speed of acquiring new capabilities, preservation of required skills, cumulative cost, buffer maintenance, and requirements for recovery. Track recent gains and historical capabilities separately using credible references from validation.

If the model improves on buffered records but fails on fresh objects from the same target, examine coverage and excessive repetition. When relationships between old and new tasks change, revise the retention goal or supervision. If the main gap concerns states visited by the current policy, use the next section to obtain feedback there.

## 12. Obtain feedback in states the system actually visits

**When a model's outputs and actions shape subsequent inputs, which states and current outputs should receive execution, query, correction, and learning opportunities?**

### 12.1 Establish whether the system's own behavior causes the gap

An earlier action, generated result, or error can change subsequent states, candidates, tool responses, and visible context. Original expert demonstrations and static records may contain few such conditions.

Distinguish changes in the external population, visibility of inputs, and label definitions from states induced by the system's behavior. Where current visited states need coverage, compare running the current policy, selecting from existing trajectories generated by it, expert correction, and credible simulation.

Feedback can concern an action, a recovery step, candidate quality, subsequent value, or a complete outcome. Use the evidence definitions from [Chapter V](supervision.md) and decide how much to obtain at each point.

### 12.2 Combine visits under the current policy with reference feedback

Dataset Aggregation (DAgger) runs the learner's policy or a mixture of learner and expert policies, requests expert actions at visited states, and accumulates these records for later training. Supervision thereby covers states induced by the evolving learner ([Ross et al., 2011](https://proceedings.mlr.press/v15/ross11a.html)).

The policy must be executable and a source must be able to judge the states reached. For states outside ordinary demonstrations, determine what the expert sees, which actions are available, and how reliable the judgment is. [Chapter V](supervision.md) defines what information the learner can use.

Allocate queries by state novelty, current disagreement, consequences of failure, or gaps in coverage, or start from a broader reference. If the goal includes improving on an existing reference, compare more thorough search, candidate evaluation, outcomes of branches, or direct task feedback.

### 12.3 Choose retrospective annotation, live queries, or takeover

| Feedback arrangement | When to consider it | Benefit and cost |
|---|---|---|
| **Review trajectories from the current policy offline** | The recorded context suffices and correction need not be immediate | Supports batch annotation. Consequences of suggestions that were never executed require other evidence |
| **Let the system request immediate judgment** | The request signal is informative and the judge can respond in time | Concentrates feedback. Account for delays, missed cases, and changes that make the request signal unreliable |
| **Let the expert initiate takeover** | An expert can observe continuously and control the process as needed | Uses contextual judgment. Continuous monitoring and control changes consume resources |
| **Collect a recovery sequence** | A single reference action cannot express the path back to a feasible state | Provides successive corrections. Count takeover time and establish handback conditions |
| **Run the current process to its full outcome** | The objective depends on what happens later and local judgments are insufficient | Directly supports cumulative outcomes. Requires a longer execution and waiting budget |
| **Try branches from a recoverable condition** | Initial conditions can be aligned and the environment can be reset or copied | Enables local comparisons. Include reset and execution costs and establish comparable conditions |

Human-Gated DAgger (HG-DAgger) lets a human expert decide when to take control and supply actions ([Kelly et al., 2019](https://ieeexplore.ieee.org/abstract/document/8793698)). Here the choice is the mode and allocation of feedback. The system design implements live routing, control, and execution interfaces.

### 12.4 Count requests, monitoring effort, and time in control

The same number of labels may come from many short requests, a long takeover, or offline batch annotation. Each requires different attention, waiting, and execution resources. Count preparation, continuous monitoring, control changes, response time, and handback.

ThriftyDAgger uses novelty and estimated failure risk to schedule intervention while accounting for switches and intervention burden ([Hoque et al., 2022](https://proceedings.mlr.press/v164/hoque22a.html)). When using such signals, determine which important states they detect and preserve coverage or outcome references that can expose omissions.

If experts repeatedly cannot judge in time, compare better trajectory records, batch review, different request granularity, or another reliable source. Repeated recovery at the same bottleneck may justify a fuller segment, work on prerequisites, or additional inputs.

### 12.5 Allocate feedback at several levels for generative models and agents

When the current version can generate many outputs, distinguish at least five decisions.

1. **Which inputs should be run?** Select requests, prompts, or scenarios by target coverage, known gaps, and current failures.
2. **How many outputs per input?** Compare new inputs, additional candidates, alternative branches, and more computation per solution.
3. **Which candidates merit evaluation or training?** Select a subset by differences in quality, task impact, complementarity, and duplication of meaning.
4. **Where should feedback be obtained?** Compare the final outcome, critical steps, error locations, and actual tool execution.
5. **Who or what should judge?** Allocate checks, model judgments, and expert time using [Chapter V](supervision.md)'s quality criteria and the costs in [Section 7](allocation.md#7-allocate-new-labels-repeat-judgments-and-verification-across-available-contributors).

Self-Play Preference Optimization (SPPO) generates responses from the current policy, obtains preferences, and iterates. [Wu et al. (2025)](https://proceedings.iclr.cc/paper_files/paper/2025/hash/e48fa1c4f08fd1ae35d5df8352c3106d-Abstract-Conference.html) used a pretrained preference model. Active Multi-Preference Optimization (AMPO) selects a training subset from current-policy responses using reward differences and semantic groups ([Gupta et al., 2025](https://proceedings.mlr.press/v267/gupta25c.html)).

For either arrangement, identify who produces the candidates and who evaluates them. Count the cost of generating and screening the whole pool alongside savings from fewer downstream comparisons. Request coverage, candidates per request, and number of follow-up checks can be varied independently.

### 12.6 Choose comparisons and process locations that can change learning

Pairwise queries can target candidates whose order is unresolved, whose quality difference matters, and which an evaluator can distinguish. If information is missing, the standard is ambiguous, or ties are legitimate, use [Chapter V](supervision.md) to improve the evidence or preserve the appropriate status.

Allocate queries to trajectory segments and steps by local errors, downstream impact, or overall coverage. Reserve enough execution to observe final outcomes when they determine value. Finer feedback can help when a local property can be judged reliably and locates an error.

Unsupervised pretraining and preference-based learning via relabeling experience (PEBBLE) actively queries preferences between behavioral clips and reevaluates past experience when its reward model is updated. Preference queries, environment interaction, and reuse of old data can therefore be budgeted separately ([Lee et al., 2021](https://proceedings.mlr.press/v139/lee21i.html)). Reevaluations remain model estimates. Actual execution records retain their status as original observations.

### 12.7 Revise feedback using state coverage and actual improvement

After each round, examine which states received feedback, which errors it resolved, and how it affected the current policy and required historical capabilities. A policy update can change both priorities and the frequency of previously rare states.

If high-scoring requests mostly concern mastered regions, revise the signal or pool. If high-confidence regions keep failing, add independent signals and coverage. If reliable corrections produce little improvement, examine learner inputs, representational capacity, and subsequent inference.

Maintain correspondence among original suggestions, actual actions, the controller, requests, responses, and policy and teacher versions. Expand the new allocation locally and use validation results to determine whether to extend it.

## 13. Allocate permitted exploration, scenarios, and interactions

**When the project permits active changes to future observations, which actions, states, tasks, scenarios, and opponents should receive execution time to produce useful feedback?**

### 13.1 Distinguish three types of opportunity

**Selecting from past events** adds judgments or training to recorded trajectories and outputs. **Changing future visits** means selecting a policy, action, initial state, scenario, or opponent. **Obtaining further comparisons from corresponding conditions** means arranging resets, branches, repeated runs, or new candidates.

Each has distinct costs, feasibility requirements, and evidential scope. Use the permitted actions in the task definition, acquisition capabilities from [Chapter IV](observations.md), and feedback interpretation from [Chapter V](supervision.md) to compare feasible investments.

If an important state requires a sequence of actions to reach, include the full path, recovery, and termination in the opportunity. When existing records suffice for a judgment, they can be used or further annotated first.

### 13.2 Distinguish exploration objectives during learning

Some collection primarily supports selecting or learning a better solution for subsequent use. Other settings also require good outcomes while learning. The former emphasizes the final decision and sampling costs. The latter includes the realized benefits and costs of each attempt.

A contextual bandit, defined in [Chapter I, Section 9.3](../formulation/teaching.md#93-distinguish-the-feedback-structure-from-the-time-horizon), selects an action using current information, typically observes feedback only for that action, and optimizes rewards associated with individual choices. This formulation fits when subsequent task conditions can be treated as exogenous. If actions change future states, opportunities, and long-term results, design exploration for sequential decisions. If feedback simply arrives late, choose the formulation by the action's actual effects and account separately for the delay.

Preparation, continuing service, and available interaction windows can have different budgets. Task constraints determine feasible attempts. The learning objective determines what to explore within that set.

### 13.3 Choose broad exploration, promising alternatives, or coherent action sequences

| Exploration rule | When to consider it | Benefit and cost |
|---|---|---|
| **Random or stratified exploration** | Value signals are weak or basic coverage must be maintained | Transparent rule. Some opportunities go to conditions with low expected return |
| **Reliable baseline plus exploration** | An existing solution has evidenced performance and improvement is still sought | Preserves baseline capability while adding comparisons. Exploration must fit the objective and budget |
| **Allocation by uncertainty, upper confidence bounds, or posterior signals** | Candidate consequences remain unresolved and relevant models and feedback are available | Concentrates on potential gains. Depends on uncertainty estimates, support, and noise assumptions |
| **Queries directed at a specific unknown** | A few unresolved mechanisms or outcomes determine the next choice | Obtains decisive evidence, possibly at the cost of immediate return or extra experiments |
| **Explore with whole policies or sustained action sequences** | Valuable states can be reached only through coherent behavior | Expands reachable trajectories. Execution, recovery, and cumulative costs increase |

Bootstrapped deep Q-networks use randomized value functions to produce temporally coherent exploration. An entire sequence of behavior can therefore be the appropriate unit of exploration ([Osband et al., 2016](https://proceedings.neurips.cc/paper/2016/hash/8d8818c8e140c64c743113f563cf750f-Abstract.html)). Identify the objective and unit here. The modeling method designs policy learning.

### 13.4 Account for feasibility, resources, and baseline requirements

Use hard constraints, capacity, deadlines, and permissions to identify feasible candidates. For statistical constraints on outcomes or risk, state whether each applies to one event, a cumulative quantity, an expectation, or a specified confidence level.

[Kazerouni et al. (2017)](https://proceedings.neurips.cc/paper/2017/hash/bdc4626aa1d1df8e14d80d345b2a442d-Abstract.html) studied a constraint on cumulative expected reward relative to a baseline in contextual linear bandits. Their high-probability guarantee depends on assumptions about linear rewards, noise, and confidence bounds. Match the quantity covered by a guarantee to the project's requirement. Hard constraints on individual actions need a mechanism that enforces feasibility.

When constraints prevent exploration of some regions, document the scope supported by current feedback. Compare more reliable mechanisms, credible simulation, or permitted local trials. Refer proposed expansions of action or information permissions back to problem formulation.

### 13.5 Allocate across scenarios, goals, and initial states

Controllable environments, simulators, and procedural generators can supply different scenarios, goals, initial states, and difficulty levels. Uniform or stratified sampling within the target provides a coverage baseline. Current failures, the frontier of present capability, and observed learning progress can support a more targeted allocation.

| Basis for scenario selection | Intended benefit | What to check |
|---|---|---|
| **Frequency in use and coverage of critical conditions** | Stable support for deployment conditions | Scenario definitions, correspondence to reality, and essential combinations of conditions |
| **Unmastered goals with effective feedback** | Training on goals within reach of current capability | Estimated success rates, goal feasibility, and prerequisites |
| **Performance gap between the main and comparison policies** | Scenarios that reveal room for improvement | Comparison policy's capability, return definition, estimation error, and target relevance |
| **Estimated learning potential and time since the last visit** | Revisits that address important difficulties and stale judgments | Policy version, useful life of priorities, and coverage of older capabilities |

GoalGAN uses a generative adversarial network to propose goals near the learner's capability frontier ([Florensa et al., 2018](https://proceedings.mlr.press/v80/florensa18a.html)). Protagonist Antagonist Induced Regret Environment Design (PAIRED) uses a gap between policy returns ([Dennis et al., 2020](https://proceedings.neurips.cc/paper/2020/hash/985e9a46e10005356bbaf194249f6856-Abstract.html)). Prioritized Level Replay selects scenarios for revisits ([Jiang et al., 2021](https://proceedings.mlr.press/v139/jiang21b.html)). The relevant modeling methods specify thresholds, generators, and learning procedures.

Replaying a level restores the scenario and collects a new trajectory. Training again on stored transitions is the reuse discussed in [Section 11](#11-allocate-training-across-recent-data-old-tasks-and-replay). The two can be combined. Track their costs and new information separately.

### 13.6 Diversify opportunities across self-play, partners, and opponents

Partners and opponents affect difficulty and available feedback. Allocate interactions to current policies, historical policies, target opponents, and policies chosen to expose gaps. Retain their versions and conditions.

AlphaStar's league training used diverse strategies and counterstrategies, illustrating how the choice of interaction partners can cover different capabilities ([Vinyals et al., 2019](https://www.nature.com/articles/s41586-019-1724-z)). Compare partner or opponent diversity, relevance to current weaknesses, and maintenance costs.

When gains against a recent opponent coincide with losses in older capabilities, increase historical and fixed references. With nontransitive strategies, compare the full pattern of performance across target opponents. The intended deployment setting determines the scope of self-play.

### 13.7 Expand problem coverage through generation and adversarial discovery

A generator, search procedure, or other model can propose inputs on which the current system may fail and adapt subsequent queries using the results. Define valid inputs, the failure criterion, the capability gap, and how a discovered failure could be corrected.

Divide resources among discovering distinct problems, investigating important ones, and obtaining supervision. When similar failures recur, group them by mechanism, meaning, or task condition before deciding between further investigation and exploration elsewhere.

[Hong et al. (2024)](https://proceedings.iclr.cc/paper_files/paper/2024/hash/56ed2bd15b66f709cd81cb1aaa0496b9-Abstract-Conference.html) combined failure discovery with novelty seeking in curiosity-driven red-teaming, primarily studying harmful or toxic language outputs. This illustrates allocating resources to both the strength of failures and coverage. Each application needs its own failure criterion and definition of meaningful diversity.

After discovery, obtain answers, revisions, constraints, or feedback using [Chapter V](supervision.md). Record the frequency of generated tests separately from frequency in the target population before setting training quotas.

### 13.8 Use new feedback to explain the next allocation

Retain actual visits, the selection rule, execution policy, environment and opponent versions, outcomes, and when each became available. [Chapter V](supervision.md) uses this information to interpret action consequences. Validation uses it to determine the scope of comparisons.

When priorities fluctuate, examine estimation noise, delayed feedback, forgetting, and actual changes. Expand investment if useful visits continue to grow. If many trajectories are similar or yield errors the available feedback cannot correct, change the unit, conditions, or feedback operation.

A source or stage can stop, continue at its present level, or expand independently. [Section 14](investment.md#14-schedule-rounds-waiting-budgets-and-stopping) translates these choices into rounds, waiting decisions, and a full budget.
