# Outcomes, judgments, rules and teachers

Chapter V · §§1–7 · [§§8–12](partial.md) · [§§13–16](conflict.md)

**Given a learning target, which judgments, comparisons, and constraints do the available observations support? How should the system use those observations as supervision, evaluations, or task feedback to learn the distinctions its users need?**

An observation may establish a complete outcome, give a range, rule out some answers, support a comparison between two candidates, or record what happened after an action. Actual outcomes, human judgments, rules, teachers, and execution feedback can each supply evidence, sometimes for the same learning target. Specify what each source establishes, what remains unknown, and how the solution will use the information.

Use the outcomes, materials, human expertise, existing models, large language models (LLMs), agents, rules, and tools available to the project. Reuse the sources and means of acquisition established in [Chapter IV](observations.md). The next decisions concern how to recover the target from raw records, which parts and conditions to preserve, how to combine evidence, and which additions could correct persistent errors.

[Chapter I](../formulation/targets.md) defines what to learn and how the solution uses it. [Chapter II](../formulation/candidates.md) determines how to generate candidates. [Chapter III](../formulation/joint.md) defines objects, relationships, and structure. [Chapter IV](observations.md) determines what to observe. Given those decisions, this chapter can guide the design of supervision for an entire task or resolve a single choice.

| Related work | Decision | Connection to this chapter |
|---|---|---|
| [Chapter I](../formulation/targets.md). Learning target | Whether to learn an answer, action, intermediate quantity, or evaluation, and what information the output preserves | Determine which outcomes and errors the evidence must distinguish. If it supports a different quantity, propose a specific target revision. |
| [Chapter IV](observations.md). Observations and sources | What to obtain, from where, and when it becomes available | Reuse established facts and acquisition methods. Identify the specific observation needed when decisive evidence is missing. |
| Chapter V. Supervision and feedback | How observations yield targets, comparisons, constraints, supervision, or rewards | Specify training records and construction methods whose meaning and conditions of use can be checked. |
| [Chapter VI. Allocation of learning resources](allocation.md) | Which objects to acquire, annotate, or learn from first, and how much to spend | Supply alternatives for constructing supervision, estimates of quality and cost, and gaps in coverage. |
| [Chapter VII. Auxiliary and pretext tasks](pretext.md) | How extra tasks, unlabeled material, and information available during training can develop a capability for the primary task | Supply available material and its conditions of use. [Chapter VII](pretext.md) chooses additional objectives and how to use them. |

Data preparation, modeling, and training methods take up label processing, model architecture, loss implementation, optimization, and training configuration. Validation design establishes credible data splits, comparisons, and grounds for adoption. The decisions here should be specific enough for those activities to use directly.

## 1. Define what the evidence must establish

**What distinction must the model learn? Which part does an observation establish, and under what conditions does that conclusion hold?**

### 1.1 Distinguish the learning target, raw observations, and supervision

The **learning target**, defined in [Chapter I](../formulation/targets.md), might be an answer, value, structure, action, conditional distribution, candidate ordering, or long-term value. A **raw observation** is what the project actually obtains, such as a record, measurement, text, judgment, program response, action, or outcome. **Supervision** uses observations to provide a target value or set, comparison, constraint, or feedback that can guide learning.

One record can serve several purposes. A complete outcome can supervise prediction or, under suitable conditions, determine the loss for several candidates. A comparison between outputs can guide ranking or preference learning. Partial structural annotations can supervise known parts alone or help infer the remainder under a global constraint. Choose the use according to the capability the system needs.

For each approach, state what would reward, penalize, or correct a model output. Check whether this addresses errors that matter in the delivered result and which errors require other evidence.

### 1.2 Specify the unit, conditions, time, and target scope

Identify the object, request, candidate, action, component, group, or process to which the evidence refers. Specify the conditions and time window covered by the judgment.

Distinguish what the model could see when it answered, when the outcome occurred, and when someone recorded or confirmed it. Supervision can mature after prediction. Model inputs must respect the conditions of deployment.

For actions, retain the information available beforehand, the action actually taken, and its consequences. For human judgments, retain the materials shown, the criteria applied, and any relevant conditions of use. For group or process feedback, retain membership, boundaries, order, and termination rules. Reuse correspondences established in Chapters III and IV.

### 1.3 Choose a form of supervision that preserves its meaning

| What the evidence establishes | Form of supervision | What to document |
|---|---|---|
| One confirmed outcome | Class, value, structure, event, or action record | Basis for confirmation, outcome definition, units, and applicable time |
| Several outputs satisfy the requirements | Acceptable set, equivalence relation, or acceptance criterion | Which differences are allowed and whether the system must still choose among acceptable outputs |
| A range containing the true answer | Candidate labels, interval, upper or lower bound, or partial structure | What has been ruled out, why the truth should remain in the set, and what is unknown |
| Outcome probabilities or a distribution of judgments | Probability vector, empirical frequencies, distribution, or estimate with uncertainty | The event, conditions, population, or judges to which the probabilities refer |
| Relative quality of outputs | Pairwise preference, ordering, tie, or partial order | Comparison criterion, shared context, and candidate population |
| A property of a group | Count, proportion, sum, existence condition, or consistency constraint | Membership, denominator, aggregation rule, and level of feedback |
| Feedback following an actual action | Action-conditional outcome, reward, transition, or trajectory | Action selection, feedback visibility, continuation policy, and horizon |

Several distinct outputs may all meet the acceptance criteria. A set of labels that still contains the one true label expresses uncertainty about which label is correct. A guaranteed measurement range, a statistical confidence interval, and a teacher's predicted probabilities also have distinct meanings.

### 1.4 Preserve confirmed, unknown, negative, and unavailable states

A proposed output can be confirmed, explicitly rejected, unassessed, disputed, or awaiting an outcome. A failed access or execution attempt can also leave the project without a judgment. Preserve these distinctions.

Known parts can directly supervise learning. Unknown parts can remain sets or latent variables, or become targets for further observation. Explicit negatives can exclude candidates or support comparisons. Record where acquisition failed and why. An absent record supports a negative event label only when the observation mechanism makes that interpretation valid.

These distinctions allow incomplete records to contribute and show where additional evidence could resolve a consequential uncertainty. Data preparation chooses encodings once the meaning and permissible use of each state are clear.

### 1.5 Describe both the quality of the evidence and the population it covers

Two questions affect learning. How accurate is a label on an individual record? Which objects does the labeled collection represent? Labeling only easy cases, observing outcomes only for selected actions, or saving only completed processes changes coverage.

Record source quality, how records were selected for observation or annotation, and the population the system must serve. Repeated judgments can reveal disagreement. Additional records of the same kind can improve estimation. Observations from different conditions or more direct evidence can distinguish targets that were previously indistinguishable.

Ask whether two explanations fit the observations equally well yet imply different decisions in use. If so, identify the assumption, reference, or new observation that could distinguish them. If the evidence cannot distinguish the explanations, restrict the scope or form of the output to what the available evidence supports.

## 2. Compare ways to teach the distinction the system needs

**Which forms of supervision could compete or work together to meet the same need? What finding would change the choice?**

### 2.1 Identify the error that learning should correct

Use the delivery requirements, observed errors, current observations, and possible new sources to specify a distinction. The model might need to recognize a correct outcome, separate acceptable outputs from failures, compare candidate quality, estimate event probabilities, locate a local error, or judge the consequences of another action.

Locate the gap. The target might be unclear, records might establish only part of it, feedback might be too coarse, or judgments might be noisy. Outcomes may be immature, labels may cover only selected objects, or the desired action comparison may exceed what the feedback supports.

Several gaps may coexist. For each explanation, retain alternatives such as obtaining more direct evidence, using partial information, changing the unit of supervision, combining sources, or expressing the uncertainty that remains in the target.

### 2.2 Generate alternatives from the required capability

Compare each alternative against information available at deployment, conditions at the source, and total cost.

| Capability to improve | Alternatives worth comparing | Conditions that affect the choice |
|---|---|---|
| Produce correct results or preserve outcome uncertainty | Actual outcomes, verified answers, partial or probabilistic supervision. Predict outcomes or compare task losses directly. | Do outcomes correspond to the target? How do errors and selection for observation affect their meaning? |
| Choose among acceptable outputs | Acceptance criteria with preferences, rankings, component scores, or task costs | What establishes acceptability and relative quality? Do comparisons cover the candidates of interest? |
| Correct specific local or intermediate errors | Local annotations, error locations, structural constraints, process judgments, or execution feedback | What can a local judgment establish, how does it improve the final output, and what does it cost? |
| Use incomplete records | Supervise known parts, retain candidate sets or intervals, impose aggregate constraints, or model observation | Are the bounds reliable? Can the evidence distinguish the required fine-grained targets? |
| Reduce the cost or delay of adequate supervision | Rules, teachers, LLMs or agents, proxy outcomes, or several weak sources, paired with direct references | Can coverage and errors be explained? Does the approach lower total cost and improve the final task? |
| Compare the consequences of actions | Recomputable task losses, action-conditional outcomes, feedback adjusted for selection, transitions, or cumulative rewards | Which actions can the actual outcome evaluate? Do the data cover the target states and actions? |
| Learn from unfinished processes | Observed events and follow-up status, delay or survival models, and later updates | Can the outcome window, reporting delay, end of observation, and competing events be distinguished? |

The same data can support several approaches. Teacher actions can support imitation, or the teacher can evaluate multiple candidates. A final outcome can supervise an answer or supplement trustworthy step checks. Choose according to the capability that needs improvement and the evidence available.

### 2.3 Specify each alternative end to end

1. **Purpose.** Identify the learning target, error, or final loss to improve.
2. **Observations.** List the records, judgments, outcomes, actions, materials, and tool results used.
3. **Construction.** Explain how observations become targets, sets, comparisons, constraints, or rewards.
4. **Known and unknown parts.** State what is confirmed and what remains unknown, disputed, or missing.
5. **Assumptions.** Cover correspondence, timing, selection for observation, source error, action coverage, and assumptions about the generating mechanism.
6. **Use in the solution.** Identify the component that consumes the evidence and how an improvement could reach the delivered result.
7. **Quality and cost.** Explain how to detect consequential errors, which references that requires, and what acquisition, processing, verification, and updates cost.

When several components learn, describe the supervision for each and how local signals relate to final feedback. A record can serve multiple components if its meaning and dependencies in each use can be traced.

### 2.4 Compare strength of evidence, granularity, and total cost

- **A small amount of direct evidence or abundant indirect evidence.** Compare task-relevant errors, coverage, ease of correction, and whether additional references make indirect observations more usable.
- **Full annotations or partial constraints.** Full annotations distinguish more cases. Partial constraints can be cheaper. Determine whether the residual uncertainty affects the required decision.
- **A single answer, multiple answers, a distribution, or a comparison.** Preserve the information needed downstream given the task's acceptable solutions, randomness, and evaluation conditions.
- **Outcome or local process feedback.** Compare direct relevance to final quality, ability to locate errors, acquisition cost, and the conditions under which local judgments hold.
- **Wait for mature outcomes or use incomplete outcomes sooner.** Consider completeness, environmental change, the evidence for a delay model, and maintenance.
- **A single source or complementary sources.** Identify which errors each source corrects, whether they share upstream information, and the cost of combining them.

These choices can be combined. Broad weak supervision can use a small direct reference set. Final outcomes can accompany local checks, and teacher candidates can undergo actual execution. Assign each part a specific purpose.

### 2.5 Pilot the construction that can distinguish the alternatives

Adopt a construction directly when sufficient evidence already exists. When an important uncertainty remains, produce a small set of inspectable records. Examine whether the target is clear, what the observations establish, which conditions repeatedly remain unresolved, and where most of the total cost arises.

A pilot can compare levels of annotation, judgment criteria, teacher outputs against human or execution references, mature and immature records, or two explanations for missingness. Choose work that can change the decision.

Data audit establishes what sources mean. Research checks external mechanisms and methods. Validation design supplies credible comparisons. Use the findings to adopt, combine, or revise a construction, add a particular kind of evidence, or narrow its use. [Chapter VI](allocation.md) addresses which objects receive what share of the budget.

### 2.6 Read the method that resolves the current choice

| Current comparison | Section | Conclusion to bring back |
|---|---|---|
| Actual outcomes, acceptance criteria, and computable task feedback | [3](#3-use-actual-outcomes-and-computable-task-feedback) | Outcome definition, comparable outputs, and statistical meaning of the target |
| Human criteria, scores, and disagreement | [4](#4-use-human-judgments-and-handle-disagreement) | Form of judgment, references, rater conditions, and treatment of disagreement |
| Relative preferences and candidate order | [5](#5-learn-from-preferences-rankings-and-comparisons) | Scope and meaning of comparisons and how learning uses them |
| Rules, checks, execution, and mechanisms | [6](#6-derive-verifiable-evidence-from-rules-execution-and-known-mechanisms) | Properties confirmed, unresolved cases, and scope of rewards |
| Teacher, LLM, and agent outputs | [7](#7-use-outputs-from-teachers-language-models-and-agents) | Meaning and verification of outputs, information differences, and what the student can learn |
| Partial labels, unlabeled records, and exclusions | [8](partial.md#8-use-partial-annotations-candidate-sets-and-unlabeled-records) | Representation of knowns and unknowns, labeling mechanism, and what is identifiable |
| Intervals, coarse labels, bags, and aggregates | [9](partial.md#9-learn-from-intervals-hierarchies-bag-labels-and-aggregates) | Unit of feedback, aggregation mechanism, and support for individual targets |
| Delays, censoring, truncation, and updates | [10](partial.md#10-handle-delayed-censored-truncated-and-revised-outcomes) | Maturity, timing conditions, and use of unfinished records |
| Actual actions and selective feedback | [11](partial.md#11-compare-actions-using-logged-behavior-and-selective-feedback) | Identification, action coverage, and adjustments for comparisons |
| Multistep processes and long-term consequences | [12](partial.md#12-learn-from-multistep-processes-and-long-term-returns) | States, transitions, process judgments, cumulative target, and credit assignment |
| Proxy outcomes and the true target | [13](conflict.md#13-establish-the-relationship-between-proxy-feedback-and-the-true-target) | Connection to the target, scope of use, and direct outcomes to retain |
| Multiple sources, weak supervision, noise, and conflict | [14](conflict.md#14-combine-sources-and-handle-errors-and-conflict) | Combination or correction, shared errors, and reference needs |

Sections 15 and 16 turn the findings into a decision and an implementable specification. Read the sections that address the current question.

## 3. Use actual outcomes and computable task feedback

**How can observed outcomes and directly computable evaluations supervise learning while preserving the outcome definition, its statistical meaning, and the scope of valid comparisons?**

### 3.1 Recover the outcome specified by the target

Identify the event, state, value, or structure to predict or evaluate. Establish which fields or processes confirm it. Specify the object, starting point, end condition, observation window, units, and any relevant version.

An object may have repeated outcomes, revisions, cancellations, or records from different sources. Choose a version rule consistent with the target and retain subsequent corrections. For event indicators, establish what confirms a positive and what opportunity for observation, complete window, and recording coverage justify a negative.

Actions, resource limits, and observation policies may affect the outcome. Record those conditions before deciding whether to learn an observed outcome, an underlying state, or an action-conditional consequence. When recovering a quantity that the records do not directly contain, specify the mechanism and additional evidence involved.

### 3.2 Define classes, values, counts, and rates

For classes, specify mutual exclusivity, multiple labels, hierarchy, and unknown states. For continuous outcomes, preserve units, measurement precision, bounds, and transformations. For counts, retain observation time, opportunities, or exposure. For rates, retain the numerator and denominator and explain how the denominator arose.

Depending on what the system delivers, learn the raw outcome or construct categories, threshold events, normalized quantities, or targets at several horizons. State which distinctions a coarser target discards and whether the next decision still has enough information. Check that measurement precision and sample coverage support any finer distinction.

Record target values, the target population, and task costs separately. Changing class proportions, label thresholds, or the contribution of different error types changes what the model learns. Subsequent methods design resampling and training weights once their intended target is clear.

### 3.3 Use individual outcomes to learn probabilities and distributions

Individual realizations can supervise probabilistic predictions. A record specifies the event or value that occurred. Observations across relevant conditions together inform the estimate of a conditional distribution.

Distinguish an individual outcome, an empirical frequency from finite observations, a teacher's probability estimate, and a distribution of human judgments. Their dependence on sample size, conditioning information, and sources of error differs. Retain counts and denominators for empirical frequencies and the event and available information for probability estimates.

A proper scoring rule evaluates a probabilistic forecast against the outcome. In expectation the true distribution achieves the optimal score. A strictly proper rule gives it the unique optimum under its stated conditions ([Gneiting and Raftery, 2007](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf)). Two strictly proper choices for classification are the logarithmic score and the Brier score. In loss form, the former is the negative log probability assigned to the observed class, the cross-entropy with its one-hot label. For a binary event, the latter is the squared difference between its predicted probability and its 0/1 outcome. Classification accuracy uses only the most probable class and cannot distinguish forecasts with the same winning class. When reliable probabilities matter, retain each outcome so that the forecast itself can be scored. Modeling methods handle the score implementation and training.

Preserve variation in random outcomes. Repeated observations can help distinguish source error from actual variation. If the system needs a mean, quantile, tail risk, or full distribution, retain observations that support the desired statistic and its eventual use.

### 3.4 Preserve acceptance criteria when several answers are valid

For tasks with several valid outputs, use multiple references, equivalence classes, acceptable sets, or a check of whether a candidate meets the requirements. Identify whether equivalence concerns content, structure, execution, constraint satisfaction, or discretion the task explicitly allows.

A single reference is easy to produce and use, but distinguishes the recorded expression from other acceptable ones. Compare collecting more references, supervising semantic or execution equivalence, supervising only established parts, or applying an acceptance criterion to model candidates. If the final task must choose among acceptable candidates, obtain preferences, costs, or component judgments for that choice.

Cover the output forms defined for the task, including empty results, partial completion, multiple objects, and complete structures. The acceptance standard determines whether a local part or the entire deliverable qualifies.

### 3.5 Identify which outputs or actions one outcome can evaluate

An observed outcome that serves as a common reference can determine the task loss for multiple predictions or candidates. This brings final quality into training and may spare the work of labeling the optimal answer separately.

For action decisions, establish that the quantity used to recompute losses stays the same across the actions, or that the observations and a reliable mechanism determine each action's consequences and loss. If the comparison requires estimated outcomes, specify the conditional distribution or expected risk being estimated. Check completeness of the outcome, coverage of consequential costs, and feasibility of the actions. Then compare learning from task losses directly, predicting outcomes and solving, or learning candidate costs.

When only the outcome of the action taken is observed, use [Section 11](partial.md#11-compare-actions-using-logged-behavior-and-selective-feedback) for comparisons. When an action changes later states and opportunities, use [Section 12](partial.md#12-learn-from-multistep-processes-and-long-term-returns) to define the horizon and subsequent behavior. These conditions determine the improvements a single outcome can support.

### 3.6 Construct a primary-task prediction target from raw records

The main target may itself be the continuation of a sequence, a masked portion of a record, an observed distribution, or a defined reconstruction. In these cases, sequences, structures, or paired records can provide inputs and targets directly.

Check what the input could reveal, target positions, correspondence, and the recording process. Determine whether the resulting quantity is required for the final task. Reversing artificial corruption requires specifying how and why the corruption was introduced. Predicting a continuation requires preserving temporal order and the cutoff between available information and future content.

If reconstruction or prediction develops a representation for another primary task, [Chapter VII](pretext.md) designs the auxiliary learning. If [Chapter I](../formulation/targets.md) defines it as the primary task, specify here how to obtain the target and which distributional or recording errors affect it.

### 3.7 Choose according to outcome completeness and benefit to the task

When the outcome has a stable meaning, aligns with the object and time, and covers the relevant conditions, direct supervision offers a clear basis for interpretation and comparison. The remaining work often involves collecting late records, harmonizing definitions, transforming outcomes, and maintaining updates.

If errors arise from multiple valid solutions or differences in expression, compare acceptable sets and semantic or execution checks. If outcomes are coarse, consider numerical, local, or multiple-horizon targets. If observation is incomplete, consider partial labels, intervals, or delays. If action selection causes the gap, address the feedback mechanism. Each change should target a specific loss of information.

## 4. Use human judgments and handle disagreement

**What should people establish, which form of judgment preserves it, and how should the model account for judgment conditions, disagreement, and rater error?**

### 4.1 Turn task requirements into criteria that raters can apply

Human judgment can address meaning, complex quality, local errors, interpretation of materials, and distinctions that experts or intended users can assess. Define the unit of judgment, information to inspect, quality dimensions, label boundaries, allowed alternatives, and when a rater can decline to judge.

Specify whether a judgment concerns a fact, category membership, compliance, local error, grade of quality, or preference in a particular setting. Factual labels need supporting material. Subjective quality requires a specified population and context. For multiple dimensions, decide whether to judge them separately or combine them under a stated objective.

Start with a few complete judgment records, including disagreements. Revise unclear definitions or supply missing information before settling on an annotation task. [Chapter VI](allocation.md) addresses rater assignment, repeated reviews, and the number of objects.

### 4.2 Choose annotations for their downstream use

| Form of judgment | When to consider it | Benefit and principal cost |
|---|---|---|
| Explicit label or structure | Raters can confirm an outcome under shared criteria and learning needs a direct target | Straightforward to use. Boundaries, coverage, and errors still need attention. |
| Ordinal grade or component score | Quality varies by degree or along several dimensions | Retains finer information. Requires stable reference examples, defined dimensions, and comparability across objects. |
| Candidate set, interval, or partial annotation | Raters can narrow the range or confirm parts more readily than the whole | Retains known information without forcing an expensive completion. Unresolved parts remain. |
| Comparison, tie, or incomparability | Relative judgments are more stable than absolute scores and the task must choose | Supports ordering. Requires shared context and adequate comparison coverage. |
| Error location, correction advice, or revised output | The system must locate or repair a specific problem | Targets the correction. Verify the scope and quality of the revision. |
| Evidence location and judgment conditions | A label needs documentary support or later review | Supports interpretation, reuse, and correction at additional reading and preparation cost. |

Define the scale of numerical judgments. Ordinal grades support ordering. Mean differences, utility differences, and cross-task comparisons require suitable scales and anchors. A rationale can explain a judgment. Verify its correctness and purpose separately before treating it as a reasoning or process target.

### 4.3 Use the cause of disagreement to choose a treatment

Disagreement can arise from different evidence, different interpretations of criteria, occasional errors, differences in expertise, multiple valid answers, or legitimate differences in user priorities. Inspect the materials, judgment conditions, and review findings before choosing how to use the labels.

For a verifiable fact, obtain more information, clarify the definition, or adjudicate. For genuine multiplicity, retain several acceptable outcomes. For stable differences across people or contexts, retain a distribution or conditional target. [Plank (2022)](https://aclanthology.org/2022.emnlp-main.731/) discusses why the task definition must address human label variation.

When users need one shared standard, apply it in adjudication. When the target must accommodate distinct preferences, preserve the relevant conditions. Align the interpretation with the learning target and task requirements defined in [Chapter I](../formulation/targets.md).

### 4.4 Choose adjudication, consensus, latent truth, or a distribution of judgments

**Adjudication or expert review** suits facts that can be checked further and consequential errors that require explicit correction. It produces clearer targets at the cost of expert time and maintenance of the supporting evidence.

**Majority or weighted consensus** suits compatible criteria, reasonably reliable raters, and errors that are at least partly independent. Retain individual judgments and check whether consensus systematically favors certain objects or common answers.

**Joint estimation of truth and rater errors** is an option when raters cover enough of the same objects, the error structure is defensible, and many inconsistent labels are worth recovering. The Dawid–Skene model estimates a confusion matrix for each rater, with entries giving the probability of reporting class $k$ given true class $j$. The expectation–maximization algorithm alternates between inferring latent labels and updating the matrices ([Dawid and Skene, 1979](https://doi.org/10.2307/2346806)). [Raykar et al. (2010)](https://www.jmlr.org/papers/v11/raykar10a.html) jointly learn a predictor, latent labels, and rater reliability. References or explicit assumptions must establish which inferred labels correspond to the true classes, whether rater coverage suffices, and whether the estimates are identifiable.

**Judgment distributions or conditional judgments** suit tasks in which disagreement is part of the target. They preserve variation and uncertainty. Identify whose judgments count, how the sample represents them, and whether any required conditioning information is available at deployment.

These methods can work together. Adjudicate ambiguities in a standard before pooling compatible judgments, or retain multiple valid answers while obtaining direct references for specific factual errors.

### 4.5 Use quality references that cover the distinctions to be learned

References for human labels include verifiable outcomes, more complete materials, executable checks, expert review, and repeated independent judgments. State which classes, boundaries, difficulty levels, and sources they cover, and which disagreements remain unresolved.

Agreement helps detect problems with the criteria or their application. Agreement with a trusted reference checks correctness within that reference's scope. Preserve both measurements. For a target distribution of judgments, references must cover the relevant raters and conditions.

Link original judgments, adjudications, revisions, and versions. If a standard changes, compare reinterpreting existing judgments, relabeling affected cases, retaining context-specific standards, or pooling only compatible cases. Annotation implementation and quality comparisons belong to the corresponding specialist methods.

### 4.6 Address the source of difficulty in human supervision

Disagreement concentrated at one boundary calls for clarifying the target and criteria. Missing materials call for additional information. Gaps in specialized knowledge or process understanding may call for experts, tools, or more direct outcomes. Multiple valid answers call for a form of supervision that preserves them.

When complete judgments are costly but local judgments are reliable, use local annotations, candidate sets, or comparisons, and assign other sources the remaining work. Record what each human, model, or rule can confirm before considering combination in [Section 14](conflict.md#14-combine-sources-and-handle-errors-and-conflict).

## 5. Learn from preferences, rankings, and comparisons

**Which relative judgments support the choice the system needs to make? Under what conditions do they hold, and should they be used to learn a reusable evaluator?**

### 5.1 Define the quality that a comparison should capture

Compare preferences, rankings, grades, and component evaluations when full reference answers are difficult to obtain, multiple outputs qualify, or relative quality is easier to assess. Specify whether the criterion is correctness, completeness, one dimension of quality, task utility, or a particular user's choice.

Retain the shared request, supporting information, feasible actions or candidate pool, and comparison criteria. An evaluator can serve different contexts only to the extent that quality has a common meaning across them.

When outputs must meet a minimum standard and the system must select among those that qualify, record acceptability and preference separately. Two unacceptable outputs may still differ in quality. Their ordering indicates a direction for improvement. Other evidence must establish absolute acceptability.

### 5.2 Choose pairwise judgments, lists, grades, or partial orders

Pairwise judgments express local differences, complete rankings supply several ordering relations at once, and component scores preserve multiple dimensions. Compare costs, judgment stability, and the number of candidates.

Allow ties, different strengths, and incomparability. A tie may indicate equivalent quality or a difference below the rater's resolution. Record abstention separately when evidence is insufficient. Where tradeoffs depend on circumstances, retain a vector of scores or conditional preferences for downstream decisions.

When a ranked list yields multiple pairs, preserve their shared origin and context. The pairs derive from one judgment and are statistically dependent during training and validation. Connections in the comparison graph also determine which candidates have evidence for their relative ordering.

### 5.3 Record how candidates were generated and judged

Candidates may come from an old system, a teacher, different models, the current student, search branches, or human revisions. Their origins determine which quality differences a rater sees. Comparisons should cover the alternatives among which the deployed system must choose.

Retain the original outputs, display order, generation conditions, and materials available to the evaluator. If length, position, formatting, or origin affects judgments, compare presentation changes, reference anchors, component ratings, and independent verification. Validation design specifies the contrasts. [Zheng et al. (2023)](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html) examine position effects, verbosity, and self-enhancement in model judges.

Keeping only the winner yields a demonstration. Keeping the loser and judgment conditions preserves the relative distinction. The value of doing so depends on the student's errors and the subsequent learning method.

### 5.4 Choose direct preference learning or a separate evaluator

If the main goal is to improve output selection, pairwise or listwise preferences can guide the model directly. If several generators, searches, or decision procedures need evaluations, learn a reusable ranker, reward model, or quality model and use it to improve other components.

The Bradley–Terry model relates paired choices to latent quality parameters ([Bradley and Terry, 1952](https://academic.oup.com/biomet/article-abstract/39/3-4/324/326091)). With a score $s$ for each output, it assumes

$$
P(i \succ j)=\frac{e^{s_i}}{e^{s_i}+e^{s_j}}=\sigma(s_i-s_j),
$$

where $\sigma$ is the logistic function. Only score differences enter the probability, so adding the same constant to all scores leaves every comparison unchanged. Pairs alone cannot fix the absolute score level. As [Section 5.5](#55-distinguish-order-preference-probability-absolute-scale-and-correctness) explains, combining scores across requests or applying a common threshold requires additional anchors. Check whether a shared scalar quality, this probability model, and comparability across raters make sense for the task. Conditional or multidimensional models can represent more complex tradeoffs.

For language models, direct preference optimization is one way to optimize from pairs. Learning a reward from human preferences and then improving a policy is another approach ([Rafailov et al., 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html), and [Christiano et al., 2017](https://arxiv.org/abs/1706.03741)). Specify which comparisons and meanings to preserve here. The modeling stage determines how to optimize the chosen objective.

Using comparisons directly can reduce the cost of developing and maintaining a separate evaluator, although its scope depends on the training candidates. A separate evaluator supports reuse and search, but requires checks of generalization, calibration, and behavior as outputs are optimized against it. Both approaches can use direct outcomes, rules, or process feedback.

### 5.5 Distinguish order, preference probability, absolute scale, and correctness

A score from comparisons primarily supports ordering under the comparison conditions. Interpreting utility differences, aggregating across requests, or applying a threshold also requires a justified scale, anchors, and calibration.

A preference probability can describe how often raters from a given population choose an output under specified conditions. Define factual correctness separately. Obtain outcomes or verified labels for correctness judgments. Retain population, task, and evaluation conditions for preferences.

If preferences cycle, appear intransitive, or change with context, investigate mixed criteria, finite judgment error, and genuine tradeoffs. Compare a scalar model, a conditional model, multidimensional judgments, or a partial order according to how the result will be used.

### 5.6 Define the purpose of negative and revision pairs

Contrasts can use confirmed errors, rule violations, failed executions, inferior candidates, or an output and its revision. Specify what each negative rules out and which dimension improves.

Closely matched candidates can reveal useful distinctions. Surface differences alone may teach mostly stylistic preference. After artificial substitutions or perturbations, verify the new label or quality relation. Preserve acceptance criteria when multiple answers are valid.

[Chapter VI](allocation.md) addresses which negatives to sample, in what proportion, and when to update them. Record negative sources, comparison sets, and sampling information so that the target can be recovered later.

## 6. Derive verifiable evidence from rules, execution, and known mechanisms

**Which properties do rules, computations, and execution establish? How should the system translate those findings into labels, constraints, or rewards within their scope of validity?**

### 6.1 Select checks by the property they establish

Sources include format and type checks, numerical relations, semantic rules, reference outputs, unit tests, proof checkers, database queries, optimization solvers, and feedback from the actual environment. Identify the property, input conditions, coverage, and version of each check.

| What the check establishes | Possible supervision | Scope to retain |
|---|---|---|
| The complete target or a verified equivalent | Outcome label, answer supervision, or task loss | Target expression, execution conditions, and correspondence with the outcome |
| A local property or constraint | Local label, feasible set, structural constraint, or component reward | Property, object, and step checked, and parts left unchecked |
| A tendency suggested by a rule | Weak label, probabilistic judgment, exclusion, or abstention | Applicability, exceptions, coverage, and evidence about errors |
| A numerical relation under a mechanism | Equation, bound, conservation law, aggregate relation, or observation model | Domain, parameters, approximation, and measurement error |
| The outcome of execution | Action feedback, transition, task completion, and cost | Executed action, environment, state, time, and stopping condition |

A check can filter candidates and also supervise learning. Reuse a verifier selected in [Chapter II](../formulation/candidates.md) and specify how its returns enter training records.

### 6.2 Distinguish pass, fail, and inconclusive

For a pass, record which property the check confirmed. For a failure, retain the violated rule, location, and return. An output that violates required syntax or format can receive a corresponding failure label. Unsupported content, insufficient evidence, or a broken tool warrants an inconclusive result alongside any established parts.

Interpret a timeout according to the delivery requirement. If a deadline forms part of acceptance, the timeout establishes a missed deadline. If only the acquisition or verification budget ran out, the target outcome remains unresolved. Assess other quality dimensions with their own evidence.

Several checks can yield a vector of properties, partial labels, or joint acceptance conditions. Use established parts wherever the task permits and leave others unknown. A complete correctness label requires sufficient coverage to justify it.

Failed runs and partial checks can then inform the appropriate repair, whether it concerns content, expression, tool interfaces, execution conditions, or limits of the check itself.

### 6.3 Choose exact supervision, a weak judgment, or a constraint

A rule that completely expresses the target under known conditions can generate labels or compute losses. A necessary condition can restrict the feasible set. Heuristics, approximations, and incomplete knowledge can provide weak judgments for combination with other sources.

Rules can constrain several outputs, distributions of latent variables, or population statistics. Posterior regularization expresses indirect knowledge through constraints on latent-variable distributions ([Ganchev et al., 2010](https://www.jmlr.org/papers/v11/ganchev10a.html)). Known equations, bounds, or conservation laws can also constrain a model when their domain and approximation errors are explicit.

Distinguish per-instance requirements, statistical relations that hold across a population, and approximate mechanisms with tolerances. The solver still enforces hard constraints defined in [Chapter III](../formulation/joint.md). Here, determine what corrective information the same properties supply during learning.

### 6.4 Combine problem formulation, solving, and result verification

An LLM, program, or person may translate an input into a query, formula, constraint system, or executable task for a solver or tool. Verify the correspondence between the original problem and its executable representation, and separately establish the meaning of the executor's response.

A solver may return a candidate, feasible solution, optimality certificate, bound, or timeout. Retain that status. An approximate solution can serve as a reference with a stated quality condition. Known bounds define a range. A proof establishes the property it covers. Let the actual return determine the form of supervision.

Model-generated tests, rules, and verification programs can extend what the system can check. Preserve their connection to the specification, original material, or independent reference. Tasks, answers, and checks from the same generator share a dependency, as discussed in [Section 14](conflict.md#14-combine-sources-and-handle-errors-and-conflict).

### 6.5 Give computable rewards a clear interpretation

When task quality can be computed, retain success, completion, cost, constraint violations, and the individual quality dimensions as applicable. Derive rewards under the stated task objective. Each numerical value should correspond to an outcome or check condition.

Binary acceptance gives direct evidence but little distinction among acceptable outputs. Component or continuous feedback gives finer corrections and requires a meaningful scale, weighting, and aggregation. The model or solver can also use dimensions separately. Express hard requirements, primary objectives, and secondary preferences according to the task.

Verifiable rewards have been used to train reasoning in language models. [DeepSeek-AI (2025)](https://arxiv.org/abs/2501.12948v1) reports rule-based rewards alongside other feedback and distillation arrangements in its work on DeepSeek-R1. Determine what the verifier establishes and how its feedback corresponds to the target. Modeling methods address reinforcement learning algorithms and training.

### 6.6 Improve rules in response to check errors and their consequences

When consequential errors repeatedly pass, add a discriminating check, source, or observed outcome. When valid outputs fail because of their expression, compare normalization, equivalence tests, and revised acceptance criteria. If many returns are inconclusive, improve execution conditions or retain partial supervision.

Stable, frequently reused rules can lower recurring acquisition costs. Rapid changes in the target, environment, or inputs increase maintenance and coverage costs. Base adoption on the usable return rate, where erroneous acceptance and rejection occur, what the checks cover, and the benefit to the deployed model.

## 7. Use outputs from teachers, language models, and agents

**What does each teacher output establish about the target, how was it obtained, and which parts can serve as reliable supervision?**

### 7.1 Assign the teacher a specific job

A teacher can propose a candidate, recover an outcome from a source, execute a solution, judge quality, or identify an error. Record which of these jobs produced each part of a reference and what evidence supports it, especially when one teacher performs several jobs. For choosing the student's target, see [Chapter I, §7.1](../formulation/teaching.md#71-select-a-use-for-the-information-the-teacher-provides). For generating both inputs and labels, see [Chapter I, §8](../formulation/teaching.md#8-produce-labeled-training-data-with-llms-and-agents).

### 7.2 Choose teacher outputs for the distinction the student must learn

| Teacher output | What the record establishes | What to check before using it as supervision |
|---|---|---|
| Answer, label, or action | The source returned this result under the recorded conditions. | Verify correctness or acceptability for the current objective and allow other valid results. |
| Probabilities, scores, or distributions | The teacher assigned values to specified outcomes or candidates. | Check events, scale, conditioning information, and evidence for calibration before interpreting the values as target probabilities. |
| Candidate set or partial result | The source marked certain outputs as acceptable or left the truth within a stated range. | Establish which interpretation applies and what supports coverage or exclusion. |
| Ranking, preference, or component judgment | An evaluator distinguished candidates or properties under a criterion. | Preserve the alternatives, information available to the evaluator, and evidence linking that judgment to actual outcomes. |
| Error location, advice, or revision | The source identified a possible error or proposed a change. | Verify the error and any claimed improvement, and retain unresolved parts. |
| State, action, tool result, or derivation | The record describes intermediate operations or outcomes. | Distinguish executed steps from written or inferred steps. Record what confirms each step and the final outcome. |

A teacher distribution can convey distinctions absent from its top label ([Hinton et al., 2015](https://arxiv.org/abs/1503.02531)). Once the meaning and reliability of those distinctions are established, use [Chapter VII, §9.3](transfer.md#93-choose-hard-outputs-soft-references-and-coverage-of-plausible-solutions) if the remaining decision is how to transfer them to a student.

### 7.3 Obtain language-model annotations for real inputs

When real inputs already cover the intended cases but labels are costly or require semantic interpretation or document reading, an LLM can annotate against explicit criteria with suitable verification. [Ding et al. (2023)](https://aclanthology.org/2023.acl-long.626/) directly investigate language models as data annotators.

Specify the student's actual input, label definition, material available to the teacher, return format, known and unresolved parts, and checks on critical quality. The teacher can locate supporting passages before deriving a target or return candidates, attributes, component judgments, or an inability to judge.

Distinguish an outcome explicitly recorded in a source from the teacher's interpretation and its own additional estimate. For an actual event, first recover the record and its correspondence. For subjective judgments, preserve the standards and conditions in Sections 4 and 5.

Benefits may include less human effort, broader coverage, faster local supervision, or data for a specialist model. Costs include model calls, material acquisition, checks, rework, and version maintenance. Compare usable supervision after verification and gains for the student before scaling production.

### 7.4 Produce supervision with rules, tools, and agents

When the annotation logic is stable and executable, a model can propose queries, extraction programs, labeling functions, or checks. Verify them before running them in bulk. Open-ended judgments can remain with a model or person. [Smith et al. (2022)](https://arxiv.org/abs/2205.02318) used prompted language models as weak labeling sources alongside other forms of weak supervision.

For multistep acquisition or execution, an agent can read material, construct a task, propose candidates, use tools, receive feedback, and revise. Retain the original input, what the agent could see, proposed and executed actions, tool returns, checks, revision history, and final status.

SWE-smith combines task construction, execution environments, agent trajectories, and test feedback to produce training data ([Yang et al., 2025](https://papers.nips.cc/paper_files/paper/2025/hash/8b86cf5ace600c48fd188efbb8dedec8-Abstract-Datasets_and_Benchmarks_Track.html)). Distinguish outcomes established by execution, actions that actually occurred along a trajectory, and properties established by additional process judgments.

Reuse the arrangements in Chapters I and IV. Depending on the learning target, retain complete trajectories, actions, outcomes, local checks, failures and recoveries, or a combination.

### 7.5 Combine model judgments with external verification

Models can evaluate, compare, and revise outputs against stated criteria. Constitutional AI uses principles to guide model revision and feedback. UltraFeedback organizes model judgments along multiple dimensions ([Bai et al., 2022](https://arxiv.org/abs/2212.08073), and [Cui et al., 2024](https://proceedings.mlr.press/v235/cui24f.html)).

Specify what the evaluator sees and whether it judges facts, acceptability, style, completeness, or preference. Format checks, correspondence with sources, program execution, actual outcomes, human review, and model judgment can each confirm different properties.

For model-generated inputs, answers, rationales, and tests, retain their generation dependencies and establish a suitable reference for critical targets. Agreement across calls or models can flag conflicts and identify cases to check. Assess reliability against shared upstream information and independent references.

Model judgments can express uncertainty, ties, local opinions, and abstention. Preserve the meaning they actually support when converting them to hard labels, soft labels, or preferences, then consider combination under [Section 14](conflict.md#14-combine-sources-and-handle-errors-and-conflict).

### 7.6 Use more extensive solving and feedback to produce better references

Existing teacher behavior can transfer a capability. Additional sources, search, computation, execution checks, complementary judgments, or real outcomes may correct recurring teacher errors. The anticipated improvement should follow from the additional evidence these activities produce.

Compare keeping better candidates, learning an evaluator, learning recovery from revisions, or improving a policy with reliable task feedback. Known final answers can also guide generation of compatible intermediate reasoning. The Self-Taught Reasoner iteratively uses outcomes and generated reasoning to create training material ([Zelikman et al., 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/639a9a172c044fbb64175b5fad42e9a5-Abstract-Conference.html)). Verify outcomes and steps to the extent each is to serve as supervision.

For references from additional search or solving, record the budget, constraints, conditions for subsequent execution, and evidence of quality. [Chapter I](../formulation/targets.md) defines which part the student should learn. Evaluate how much of a better reference can transfer under the student's actual inputs and deployment budget.

### 7.7 Track how pseudo-labels change during self-training

An existing model can predict the main target for unlabeled records. Selected predictions can serve as pseudo-labels alone or alongside confirmed labels. FixMatch combines pseudo-labeling and consistency training ([Sohn et al., 2020](https://papers.nips.cc/paper_files/paper/2020/hash/06964dce9addb1c5cb5d6e3d9838f733-Abstract.html)). Specify the pseudo-label source, interpretation, and conditions here. Training and auxiliary objectives belong to their respective methods.

First check whether unlabeled objects belong to the current label space. Unknown classes or objects from another task may require an unknown state, additional judgment, or revised label definitions. When consistency across input transformations supplies evidence, establish whether the target stays invariant or whether labels, structures, and correspondences must transform as well.

Compare hard labels, probabilities, candidate sets, known local parts, and abstention. Confidence, disagreement across models, prediction stability, external checks, and true references supply different evidence about which parts to use directly, leave uncertain, or investigate.

For each update, retain the generating model, raw prediction, confirmed labels, and revision history. Check whether new pseudo-labels extend usable coverage, repeatedly reproduce an error, or systematically exclude important conditions. [Chapter VI](allocation.md) selects objects and scale. [Chapter VII](pretext.md) covers other auxiliary uses of unlabeled material.

### 7.8 Align teacher and student information conditions

A teacher may use more complete materials, later outcomes, extra measurements, or greater computation to establish supervision. Assemble the student's input from what deployment allows and retain the two information sets separately.

A well-informed training label can help a student predict the outcome conditional on its own observations. If the teacher’s actions or judgments depend on hidden conditions that vary across cases, compare adding information the student may legitimately obtain, learning how to acquire it, predicting the corresponding probability or statistic, or transferring only shared regularities.

For a process reference, distinguish what a retrospective reviewer could see from what justified an action at the time. Complete trajectories can provide outcomes or value labels. For step imitation, recover only the history available before that action. [Chapter VII](pretext.md) covers specialized uses of additional training-time information.

### 7.9 Set the scope by usable supervision and student outcomes

Compare what fraction of the required content the teacher confirms, which conditions it covers, and what the student gains under real use. Examine label quality, coverage, and the student's ability to use the signal separately to locate the next improvement.

Revise the return format if fields or conditions are regularly missing. Add evidence or tools, or change teachers, for concentrated factual or computational errors. Keep local supervision when local judgments hold but complete outputs are unreliable. Change verification or add a judgment source if filtering systematically excludes valid inputs. If the student gains little from a sound reference, inspect its information and form of supervision.

An established teacher-production plan from [Chapter I](../formulation/targets.md) can be used directly. A local decision about one output's meaning, verification, or scope can also end here.
