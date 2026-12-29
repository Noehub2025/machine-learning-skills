# What to learn and what to return

Chapter I · §§1–6 · [§§7–11](teaching.md)

**Given the required result and the information, data, capabilities, and resources available, what should the model learn, how much information should its output retain, and how can the system acquire and improve that capability?**

This choice determines the supervision a model needs, the distinctions it must learn, the work that remains at deployment, and the uses its output can support. The design may cover a whole task or a single component. Reuse established task definitions, data audits, and validation findings. Investigate unknowns that could change the choice of approach.

The first three chapters address decisions within the same design.

| Chapter | Decision | What the design specifies |
|---|---|---|
| I. Learning Target | Which unknown quantities or judgments should a model learn? What should its output mean and retain? | The learning target, the form of its output, the evidence for learning, and the source of further improvement. |
| [II. Solution Space and Inference Design](candidates.md) | How will the system obtain answers it can deliver or compare? | The answer space, candidate sources, and methods for construction, search, selection, verification, and correction. |
| [III. Structural Modeling and Joint Inference](joint.md) | Which objects supply information together, require joint predictions, or enter the same decision? | The unit of processing, relationships among objects, properties the system must preserve, and how it preserves them. |

This chapter discusses the solution procedure in enough detail to compare learning targets. [Chapter II](candidates.md) develops candidate acquisition and runtime search. [Chapter III](joint.md) examines processing units, relationships, and required properties. Each chapter can be read independently. An established candidate mechanism or organization of objects can serve directly as a condition for the choice here.

## 1. Separate four decisions that can change independently

| Decision | Alternatives to specify | What turns on the choice |
|---|---|---|
| What to learn | A final answer, an action, intermediate information, or an assessment of a candidate. | Which unknown part of the task the model takes on. |
| How much information to output | One result, a statistic, a probability, a range, several candidates, or a joint distribution. | Which later judgments the output can support. |
| How to use it at runtime | Deliver, execute, rank, combine, optimize, search, or perform further learned inference. | Final quality, computation per case, and how constraints are enforced. |
| How to acquire and improve the capability | Observed outcomes, existing capabilities, teachers, preferences, rules, task feedback, or interaction. | Which errors learning can correct and where an improvement could come from. |

Sections 2–5 distinguish four approaches by the role of the learned output. A model may learn the final answer or outcome, learn an action or policy, learn an intermediate result for a subsequent solver, or learn a candidate's rank, utility, correctness, or value. A system can learn to generate candidates, evaluate them, and estimate intermediate states together. It may retain only some training components at deployment.

Section 6 examines how much information each approach should retain. Sections 2.6, 3.7, and 4.3 discuss runtime use where it affects the target. Sections 7–10 cover teachers, data production with large language models (LLMs) and agents, evidence for comparing actions, and feedback from final outcomes. [Section 11](teaching.md#11-record-the-learning-target-decision) records the learning-target decision. [Chapter III, §15](properties.md#15-compare-complete-designs-across-the-three-chapters) compares alternatives when a change to the learning target also affects inference or the required structure.

A specific design should explain what the model learns, how its outputs yield the final result, which resources support learning, and what change is expected to improve quality.

### What counts as a teacher?

A **teacher** supplies a reference from which another model, the **student**, learns. A teacher can be an existing model or ensemble, an expert policy, a solver, a search procedure, or another version of the model during training. It can supply an answer, probabilities, actions, a candidate ranking, continuation values, intermediate representations, or a solution trajectory. Identify exactly what the student receives and where that information is reliable. [Section 7](teaching.md#7-use-teachers-to-acquire-and-improve-capabilities) develops the choice and use of teachers. [Section 8](teaching.md#8-produce-labeled-training-data-with-llms-and-agents) covers data production with an LLM or an agent as a teacher.

### Choosing among the four approaches

Begin with the intended use, information available at deployment, required quality, and budget. Identify the work necessary to deliver the result, then decide which of the unknowns merit learning. An existing division of work can be reused or revised as dependencies, available capabilities, and evidence warrant. Compare concrete assignments and their main limitations, even when a single system serves several roles.

#### Identify the work and propose ways to divide it

For a complex prediction, generation, or decision task, work backward from the deliverable.

- Which objects, attributes, relationships, and requirements apply to the result as a whole?
- What unknown judgments, known computations, and checks does delivery require?
- Which judgments depend on shared information? Which can be made separately?
- What existing capabilities, computations, and evidence can be reused? What is missing?

This analysis identifies dependencies without committing each piece of work to its own model or label set. One model may learn a complex output jointly. Alternatively, a later model or computation may consume an explicit intermediate result. Give an intermediate target its own interface when doing so offers a concrete advantage in supervision, reuse, computation, independent use, or correction.

Construct a small number of alternatives around the division most worth testing. Compare learning the main judgments jointly with estimating an intermediate quantity and then solving. Or compare choosing an answer immediately with retaining competing explanations for evaluation. Examine a component more closely if its task remains ill-defined. If a division drops an important dependency or adds too much work, revise the interface, allow joint judgments, or reunite the components.

The division of work, learning targets, and downstream mechanisms can change together. Intermediate supervision, candidate sources, and downstream consumers may themselves need to be built. Explain how to obtain them, estimate the full cost, and weigh the value and feasibility of doing so before retaining the proposed division.

#### Specify the role of each output

Approach 1 covers identifying facts, providing forecasts, and generating acceptable deliverables. Approach 2 covers deciding what action to take when the criterion is its consequences for the task. A single action can be a policy decision. Text output and stepwise generation are compatible with either role.

A forecast delivered to a user plays the first role. The same forecast plays the third role when another mechanism uses it to decide. Approach 3 retains objects, parameters, states, scenarios, or executable representations for downstream use. Approach 4 learns the order, utility, correctness, or value needed to compare candidates. An assessment can itself be intermediate. Treating it separately makes the candidate population, evidence for comparison, and selection procedure explicit.

A design can contain several roles or keep several judgments inside one model. Evaluate the division against the complete deliverable.

#### Check whether the proposed division is feasible

Reuse an existing capability directly if it meets the delivery and cost requirements and there is no additional objective. When new learning is needed, examine the following conditions.

| Condition | Question | Response to a gap |
|---|---|---|
| Deployment information | Can the system make the required distinction with available information, permitted queries, measurements, interactions, or a well-founded inference? | Acquire information or revise the precision, certainty, or range of application. |
| Evidence for learning | Which labels, teachers, rules, preferences, outcomes, or interactions can correct important errors? Is collection and updating affordable? | Establish how to obtain the evidence and where it is valid. Mark the proposal as conditional on it. |
| Interfaces and dependencies | Will the next stage actually receive enough information? Does the interface preserve the dependencies the decision requires, and can the next stage detect and correct earlier errors? | Revise the target or interface, retain relevant inputs, soft predictions, or candidates, allow revision, or combine related judgments. |
| Complete delivery | Who does the remaining work after prediction? Is there a credible way to meet the quality, constraint, and budget requirements? | Supply the missing mechanism, revise the division, or defer it. |

An affordable, credible path to supervision can suffice even when labels do not yet exist. Sections 7–9 consider existing capabilities, supervision that can be produced, and task feedback. Specify their coverage and reliability. A feasible division is worth comparing. Its priority depends on what it can improve relative to alternatives.

#### Set priorities around the disputed division of work

The potential benefits below are hypotheses to support with evidence. Each proposal may reuse or build the necessary capabilities, supervision, and runtime mechanisms.

| Proposed role | Reason to consider it | What to establish |
|---|---|---|
| 1. Learn the final answer or outcome | Learn the main unknown judgments together, use complete outcome feedback or an existing capability, and reduce unnecessary intermediate estimation. | Can the model learn the distinctions and dependencies delivery requires? Which calculations should be retained? Do later uses need more information? |
| 2. Learn an action or policy | Learn an execution decision to improve outcomes or reduce repeated solving per case. | Are demonstrations or evidence for improvement compatible with the objective and deployment information? Do changing conditions call for per-case computation? How does the output translate into execution? |
| 3. Learn an intermediate result | Preserve information for later use, exploit local supervision, reuse capabilities and computation, support changing purposes, or enable independent inspection. | Is there a defined use and a way to learn the target? Can the consumer use actual predictions as well as ideal inputs? What do omissions, propagated errors, and maintenance cost? |
| 4. Learn an assessment or value | Retain candidates or search, and learn how to filter, choose, or direct exploration. | How will generation and evaluation work together? Can the evidence distinguish consequential differences in quality? Is generation, evaluation, and selection affordable as a whole? |

Hold the delivery requirements and deployment information fixed to compare viable proposals. Focus on the choices in dispute. Which judgments belong together? Which information deserves an explicit interface? Which reliable computations should remain? Does the task need candidate comparison or per-case search? Changing conditions may be supplied as inputs to a direct model or accommodated by solving again from intermediate information. The range of change, evidence for learning, and full cost determine the choice.

Seek evidence that could change this division. Test whether reliable intermediate information improves the final result, then whether deployment inputs can support learning it. With a fixed set of complete candidates, distinguish poor candidates from failure to select a good one. For an evaluator that guides a search, also test whether it helps explore better continuations. Diagnose the target, information passed, and subsequent procedure before attributing a failure of one implementation to its entire approach.

Select a primary design and its strongest competitor. Describe the learning role of each component and the unresolved question that justifies each further alternative. Sections 2.7, 3.2, 3.7, 4.6, and 5.5 develop specific comparisons. A small check can settle a disputed choice before a fuller implementation is warranted.

#### Establish the additional value of combining approaches

For each learned component, specify its necessary work, who uses its output and why, its evidence for learning, and the expected improvement in delivery or total cost. Components that work only in combination should be compared as a complete design against the main alternative. Technical compatibility establishes feasibility. Adoption also requires an identifiable benefit.

Decide separately whether an evaluator, environment model, or search procedure used in training should run at deployment. Its continued use needs an incremental benefit (Section 3.7). Record the primary proposal, main alternative, learning responsibilities, reasons for deferring other divisions, and evidence that would justify revising or combining them ([Section 11](teaching.md#11-record-the-learning-target-decision)).

## 2. Approach 1. Learn the final answer or outcome directly

Which judgments required for delivery can the model make directly? How will deployment information, existing capabilities, and evidence for learning support the required quality?

A **direct** target corresponds in meaning to the final deliverable. The model may predict, select, or generate it using multiple internal modules, latent variables, iterative generation, or deterministic checks. Compare the approach in Section 4 when an intermediate object has an independent use and merits explicit learning for a later model or computation.

### 2.1 Derive the distinctions the model must learn from the delivery criteria

Determine what the result must accomplish.

- **Identify a fact or state.** Define the target to correspond to what must be identified.
- **Provide a forecast.** Align the target with the loss incurred when the forecast is used.
- **Produce an acceptable output.** Define acceptance conditions for the result.

Interpret existing labels accordingly. A field may record a fact, historical choice, human preference, earlier system output, or accepted solution. Each supplies different supervision. Specify the object, time horizon, and conditions to which the output refers. Identify which differences in content, order, count, precision, completeness, and expression matter. Distinguish properties that can be checked item by item from those that require the whole result. Check that the output space permits the necessary values, lengths, counts, and structures.

| Why reference answers differ | Design options | Basis for the choice and cost |
|---|---|---|
| Equivalent content has different representations | Normalize representations while preserving meaning, or account for a defined equivalence during learning and evaluation. | This reduces the burden of learning incidental variation. Normalization must preserve differences that matter in use. |
| Several substantively different outputs are acceptable | Learn to produce one valid result reliably, use multiple references, assess acceptability, or check validity. Retain multiple results when coverage or selection matters. | A single deliverable can concentrate learning on one valid choice. Diversity and coverage add supervision, generation, and selection costs. |
| Preferences, conditions, or costs change which answer is preferable | Include conditions known before answering in the input and target definition. Specify the tradeoff when a condition is unavailable. | One capability can serve several purposes if the evidence covers the relevant variation. |
| The realized outcome remains uncertain given the available information | Select a statistic, probability, interval, or distribution for the loss in use (Section 6). | Preserve the information the decision needs. Richer outputs require more evidence to learn and assess. |
| Labels contain errors, conflicting standards, or incomplete records | Distinguish established, unknown, and disputed content. Revise the interpretation or obtain additional evidence. | Retain valid supervision while accounting for source quality and conflicts. Unknown entries cannot supply definite labels. |

State which distinctions the model must learn, which it may ignore, and which the references can supervise. [Chapter III](joint.md) explains how to implement necessary distinctions and equivalences in representations, matching, and joint solution procedures.

### 2.2 Distinguish missing deployment information from missing model capability

**Required information exists but the input loses it.** Inspect selection, aggregation, truncation, and encoding. Recover decisive information before judging model capacity.

**Required information can be obtained before answering.** Consider additional conditions, history, reference material, or measurements. Compare the errors they could resolve with query costs, latency, measurement expense, and maintenance. A model can still deliver the answer directly after gaining access to another source.

**The required distinction is difficult to observe in time and lacks a reliable basis for inference.** Reassess attainable precision, certainty, and applicable scope. If the requirement calls for additional information, identify the specific gap for task definition or information acquisition.

Later outcomes can supervise training. The deployed system must act on information available when the answer is due. Specify both sets of conditions ([Section 7.6](teaching.md#76-use-additional-information-available-during-training)).

### 2.3 Account for existing capability before deciding what to learn

Data needs depend on the capability gap. A pretrained model, an existing task model, a reusable representation, or a teacher may already supply part of what the project needs.

| Current capability | Approach to consider | Benefit and cost |
|---|---|---|
| Meets requirements on actual inputs | Reuse it directly. | Saves training and maintenance effort, subject to its invocation cost and range of applicability. |
| Mainly lacks task instructions, output conventions, or available context | Supply conditions, instructions, or a few examples. | Makes existing capability accessible at the cost of longer inputs or more expensive calls. |
| Has relevant capability with consistent differences in the target setting | Adapt it or learn the remaining discrepancy. | Concentrates supervision on the gap while adding adaptation, update, and coverage requirements. |
| Has a substantial input, output, or capability mismatch | Change the source of capability or learn a new mapping. | May provide a better fit at greater data, computation, and maintenance cost. |

Identify what is already available, what additional context can elicit, and which distinctions justify new learning.

### 2.4 Choose the form of direct prediction from the output requirements

- **Finite categories or attributes.** Consider single-label, multilabel, or hierarchical predictions, depending on exclusivity, permitted combinations, and whether relationships among classes affect delivery.
- **Numbers or vectors.** Learn the point, statistic, or distribution the application needs. Define its meaning before choosing a regression formulation (Section 6.1).
- **Spans, locations, or objects in the input.** Use extraction, localization, or selection when input objects can express the answer.
- **A structure with internal dependencies.** Structured prediction, set prediction, and conditional generation can preserve dependencies and constraints with suitable mechanisms.
- **Open-ended or variable-length outputs.** Conditional generation can construct an answer sequentially or iteratively build and revise it. Consider output structure, existing capabilities, parallel computation, and full delivery cost.

These families can share components or work in combination. Decide from the expressive requirements, relationships across the output, and available supervision. Detailed network and training choices belong with the modeling method. [Chapter II](candidates.md) develops answer acquisition by classification, extraction, and open generation. [Chapter III](joint.md) examines relationships to preserve in categories, sets, and complete structures.

### 2.5 Choose supervision that can correct consequential errors

Human answers, partial labels, teachers, preferences, and executable feedback can all support direct prediction. Ask which errors each source can distinguish and how correcting them would improve delivery.

| Available evidence | Use | Benefits, costs, and conditions |
|---|---|---|
| Reliable input–outcome pairs | Supervise predictions with final outcomes. | The learning signal is direct if the recorded outcome means what the task requires. |
| Partial attributes, coarse labels, or known constraints | Use the known parts, preserve unknowns, and obtain supervision for necessary details. | Reduces annotation, but finer distinctions require corresponding feedback. |
| Rules, external records, or incomplete labeling sources | Construct weak supervision that accounts for coverage, conflict, and dependence. | Converts existing knowledge into supervision. Correlated errors need attention. |
| A teacher or initial task capability and relevant unlabeled inputs | Use teacher labels, self-training, semi-supervised learning, or distillation. | Expands supervision and input coverage at the cost of teacher inference and error correction. |
| Reliable preferences over outputs | Improve the output policy directly or train an evaluator. | Captures judgments without a unique reference answer. Factual accuracy and necessary constraints need appropriate evidence of their own. |
| Trusted checks or computable task feedback | Improve outputs with outcome feedback, combined with demonstrations or process supervision where needed. | Reduces complete trajectory annotation. Value depends on feedback resolution, frequency, and computation. |

Weak supervision methods such as Snorkel can model noise and dependencies among labeling sources ([Ratner et al., 2017](https://arxiv.org/abs/1711.10160)). Preserve information about source dependence and assess final quality against suitable independent evidence.

Combine sources to cover errors the current feedback misses. Add targeted checks when partial labels omit decisive details. Seek independent feedback where a teacher shows persistent bias. If task feedback almost always reports failure, use demonstrations, teacher support, finer feedback, or tasks on which the learner can first obtain informative outcomes. Complement checks of format, type, or local properties with evidence for meaning and overall correctness.

DeepSeek-R1 illustrates how reinforcement learning with verifiable outcome rewards can improve reasoning on top of pretrained capabilities ([DeepSeek-AI, 2025](https://arxiv.org/abs/2501.12948)). Assess the initial capability, what the reward actually covers, and the amount of feedback computation the project can afford.

Include labels that can reasonably be produced when assessing supervision. An LLM can annotate real inputs or generate new input–output pairs from a task specification. An agent can consult sources and tools, check a label, and revise it. Compare target coverage, the basis for annotation, and full production cost before making this part of the direct approach ([Section 8](teaching.md#8-produce-labeled-training-data-with-llms-and-agents)).

### 2.6 Assign responsibility for structure, constraints, and known computation

A system that predicts the complete result can still use explicit structure and reliable computations. State which requirements the model learns and which a separate mechanism handles. [Chapter III](joint.md) develops relationships and constraints. [Chapter II](candidates.md) covers runtime construction, filtering, and correction.

| Existing capability | How to use it | Engineering tradeoff |
|---|---|---|
| Enforces a definite condition affordably | Retain direct output and use the mechanism to enforce the condition. | Reduces the burden on the model and adds processing cost. |
| Detects unacceptable results | Filter, retry, or supply learning feedback. Specify correction and failure handling. | Can improve delivery reliability. Control rejection rates, retry counts, and time limits. |
| Performs a subcalculation reliably and economically | Consider learning only the remaining unknowns or an executable representation (Section 4.2). | Reuses reliable computation and adds an interface and invocation cost. |
| Solves accurately at excessive per-case cost | Use it to generate training references and learn an approximation. | Moves work into training at the expense of approximation error, supervision generation, and readaptation. |

Use this division to compare direct learning, learning the remaining unknown quantities, and approximating an expensive solver. When a system corrects, filters, or retries, evaluate the result it actually delivers and count all processing.

### 2.7 Decide when to give direct learning priority

Direct learning can use final-outcome supervision, retain information in raw inputs, reuse a complete task capability, approximate costly per-case solving, or dispense with intermediate estimates that delivery does not require. It can also create a more complex input–output mapping, make failures harder to locate, require more supervision, and bind the model more closely to a particular use.

Include generation, decoding, queries, checks, corrections, retries, supervision acquisition, and updating in the cost comparison. If costs, preferences, or constraints change frequently, compare conditioning the direct model on these changes with retaining intermediate information and solving again. The choice depends on the range of change, evidence for learning, and runtime cost.

Establish a baseline with an existing capability or minimal adaptation, using actual deployment inputs and the full delivery procedure. A direct approach is sufficient if it meets the requirements and a separate intermediate target or selection stage has no established additional value. For a shortfall, diagnose the cause. Compare an intermediate target when reliable computation could take over substantial work (Section 4), candidate evaluation when good candidates are available but poorly selected (Section 5), and information acquisition when deployment inputs omit a necessary distinction (Section 2.2).

## 3. Approach 2. Learn an action or policy directly

Which decisions should the policy learn, which should remain with a value estimate, search, or planning procedure, and how can the system improve on current behavior? A **policy** specifies how to act given the information then available, which may include an observation, relevant history, goals, budgets, and constraints.

### 3.1 Define the complete decision the policy will make

A policy can learn one action, a joint decision over several objects, an action sequence, or closed-loop behavior that responds as new information arrives. Define its scope, inputs, and output meaning. [Chapter III](joint.md) covers units of processing, dependencies between actions, and which decisions can be revisited after new information arrives.

Possible objectives include better final results, lower runtime cost at the same quality, maintaining quality under a tighter deadline, adapting to new inputs, goals, or constraints, and transferring an existing capability to a model that is easier to deploy. Several objectives can coexist. Record gains separately and identify the comparator, such as the current policy, an existing solver, a system with additional search, or a system operating with different information.

### 3.2 Compare direct action, value-based selection, planning, and combinations

| Decision procedure | When to consider it | Potential benefit | Principal cost |
|---|---|---|---|
| A direct policy produces an action | Similar decisions recur, deployment computation is limited, and the main regularities can be learned. | Moves computation into training and focuses learning on distinctions that affect action. | The policy must absorb more of the decision process. Changes in goals or constraints may require adaptation. |
| Learn to evaluate actions, then select | Candidates are available and the main difficulty is comparing their consequences. | Separates construction from assessment and allows different selection procedures to reuse one evaluator. | Requires reliable evaluations as well as candidate generation and selection. |
| Plan with known rules or an environment model | Case-specific conditions warrant individual treatment and further search can improve outcomes. | Uses current constraints and projected consequences when deciding. | Retains runtime computation. Planning with a learned model introduces model error. |
| Combine a policy, an evaluator, and search | Candidate quality, evaluation, or allocation of computation limits the individual components. | The policy proposes directions, the evaluator compares them, and search can improve the result. | Components depend on one another and increase training and runtime cost. |

Locate the current limitation. Improve the policy or generator if it rarely proposes good actions. Improve evaluation and selection if good actions occur but are overlooked. Retain per-case computation if current information supports a consistent return from further search. Transfer reusable parts of repeated, similar solutions into the policy.

### 3.3 Choose a learning method by its source of improvement

#### Reuse existing behavior

Behavioral cloning, supervised policy learning, and policy distillation learn how an existing policy acts. They can transfer capabilities, reduce runtime cost, or initialize another policy. Check that demonstrations match the current goals and constraints, the demonstrator's information is compatible with deployment, and demonstrations cover states the new policy can encounter (Section 3.5). Evaluate actual task performance as well as agreement on actions. Direct reuse is a complete alternative when the existing policy meets requirements affordably.

#### Learn actions directly from task loss

If an observed outcome lets the designer compute losses for different actions, train the policy to choose actions with low task loss. This does not require a unique optimal-action label for each example. The training signal reflects the costs of interest, provided the same outcome legitimately supports the action comparisons ([Section 9.1](teaching.md#91-determine-which-action-losses-can-be-recomputed-after-observing-the-outcome)).

#### Improve a policy with action values or continuation costs

An action label identifies a reference choice. Action values or cumulative continuation costs also quantify differences between choices. Use them to emphasize costly mistakes, compare actions the teacher did not take, improve a policy that will act directly at deployment, or support search and planning. Values are usually more expensive to obtain than a single action. Specify the continuation policy and time horizon that give them meaning (Section 5.3).

#### Improve a policy with preferences

Reliable comparisons can train a separate reward model or evaluator for policy improvement, candidate filtering, or search. They can also improve the output policy directly. A separate evaluator is valuable when the system will reuse its judgments. Direct preference optimization (DPO) illustrates the second option under a specific model of preferences ([Rafailov et al., 2023](https://proceedings.nips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html)).

#### Generate behavior conditioned on a goal or desired return

Records of trajectories under different goals and returns can support a conditional behavior model. Decision Transformer conditions a sequence model on a target return and the history of states and actions ([L. Chen et al., 2021](https://proceedings.nips.cc/paper_files/paper/2021/hash/7f489f642a0ddb10272b5c31057f0663-Abstract.html)). Check whether the desired conditions have support in the data, whether they correspond to meaningful differences in behavior, and whether the resulting trajectories achieve the required outcomes. Empirical evidence must connect the requested return to what the policy can attain.

#### Use search, solving, or interaction to generate better training targets

The current policy can propose candidates or search directions. Spend more computation to improve those proposals and feed the improved results into subsequent learning. The return on this approach depends on whether the improvement procedure continues to produce better references at a cost justified by final quality.

A teacher agent can spend more computation offline on search, tool use, candidate comparison, and revision. It can supply actions, execution feedback, or improved results. Decide which products support imitation, value learning, or policy improvement and which components should remain at deployment (Section 3.7). Select trajectories for the behavior the student needs, including ordinary execution, error recognition, and recovery. [Section 8.5](teaching.md#85-organize-multistep-data-production-with-an-agent) discusses trajectory production.

### 3.4 Choose a deterministic action, a distribution, or a sequence

A deterministic policy suits an application that needs one stable action. A conditional distribution can represent several valid behaviors, produce candidates for assessment, or explore during permitted learning. [Chapter II](candidates.md) discusses sampling, filtering, and generation budgets.

The policy probability $\pi(a\mid x)$ describes how the policy selects an action. The probability of success describes how likely an event is after executing the action. These quantities answer different questions.

Conditional generation offers additional expressive power for complex or multimodal actions. Diffusion Policy generates actions by conditional diffusion and executes them over a receding horizon ([Chi et al., 2023](https://arxiv.org/abs/2303.04137)). Compare the behavior it can express with the cost of iterative generation. [Chapter III](joint.md) covers sequence scope, coordination, and when to decide again. [Chapter II](candidates.md) covers generation and solving.

### 3.5 Cover the states the learned policy actually visits

A policy's actions change the states it will encounter. Its state distribution can therefore differ from the expert's. Once it deviates from demonstrations, errors can accumulate. When failures concentrate after deviations, consider the following sources of training data.

- Obtain expert guidance at states the learned policy visits, as in Dataset Aggregation (DAgger) ([Ross et al., 2011](https://proceedings.mlr.press/v15/ross11a.html)).
- Collect recovery behavior and examples of what to do after mistakes.
- Reach missing states through permitted interaction or trustworthy simulation.
- Train on inputs from actual operation, including successful trajectories as one part of that population.

If the gap concerns the consequences of alternative actions, obtain evidence specific to those comparisons ([Section 9](teaching.md#9-establish-evidence-for-the-proposed-improvement-in-actions)). More examples of successful behavior address coverage of that behavior.

### 3.6 Account for constraints and changing conditions in the policy

Specify how a proposed action becomes the action executed when definite constraints apply. [Chapter II](candidates.md) covers feasible action construction, filtering, solver assistance, and correction. [Chapter III](joint.md) covers joint constraints across objects or steps.

If correction frequently rewrites the policy's main decision, consider learning an initial solution, candidates, priorities, costs, or values and letting a subsequent computation choose the feasible action. Goals, budgets, and preferences that change can become policy inputs if the evidence covers the expected variation. Compare per-case solving when explicit changes to constraints account for most differences.

### 3.7 Choose training and deployment components separately

A value model, environment model, or search can guide training while the deployed policy acts directly. Retaining a component at runtime may enable further search on the current instance, solving again under new constraints, checking important actions, or updating a plan as information arrives. Estimate separately what it contributes to the learned policy and what additional value it delivers when run online.

Give a direct policy priority when learning the decision could improve outcomes or reduce full cost and the available evidence supports the objective. An accurate but expensive per-case solver is a natural reference. If performance depends mainly on computation under current constraints, or corrections often replace the policy's choices, compare intermediate information followed by solving or candidate evaluation followed by selection. Demonstrations alone may support transferring behavior or reducing deployment cost. A claim of better behavior requires evidence about the improvement in question ([Section 9](teaching.md#9-establish-evidence-for-the-proposed-improvement-in-actions)).

## 4. Approach 3. Learn intermediate results for a subsequent solver

Which intermediate quantities merit explicit targets, what should each stage deliver, and how will a later stage use the information? The consumer may be a model, rule, formula, interpreter, optimizer, or search procedure. Learned and deterministic components can operate sequentially, in parallel, or in alternation.

### 4.1 Work backward from downstream use

An intermediate target should offer a concrete advantage. It may make supervision easier to obtain, reuse existing capabilities, assign known computation to a reliable mechanism, retain information for multiple uses, enable independent inspection, correction, or replacement, provide a clear place to enforce hard constraints, or improve learning or runtime computation.

For each quantity, identify what it describes, who uses it, which judgment it supports, which distinctions it must retain, and what evidence can teach it. Merge the stage, narrow its target, or remove its separate output if it lacks a defined use. An ordinary hidden representation merits its own design decision here only if its meaning, interface, or use can change independently.

An LLM or agent can supply missing intermediate labels for structure, relationships, programs, constraints, or other selected quantities. Check them against source material, execution results, and final task feedback ([Section 8](teaching.md#8-produce-labeled-training-data-with-llms-and-agents)). For each intermediate target, distinguish meanings supported by evidence from representations useful only inside the task, and compare the value of producing labels with learning the final result directly.

### 4.2 Compare possible intermediate targets

#### Structures, relations, attributes, and partial solutions

A downstream decision may first need object parts, boundaries, attributes, relationships, or local structure. Making these targets explicit can separate distinct unknown relationships, use accessible local supervision, or reuse existing components. Options include staged or joint structured prediction, concept prediction, and iterative correction. The interface may omit information that later judgments need, and individually correct pieces may form an unacceptable whole. Specify which parts can be treated independently and which relationships require joint judgment.

#### Unknown parameters, outcomes, and statistics

When the downstream computation is known, learn its missing inputs, such as numerical parameters, event probabilities, statistics, or joint scenarios. Work backward from its operation to decide whether it needs a mean, a particular quantile, the probability of a joint event, or a full distribution (Section 6.2). Stable intermediate meanings let the system reuse computation and change objectives or constraints. Intermediate errors propagate through that computation, and errors of similar size may have very different consequences.

#### Corrections to an existing model or result

If a formula, rule, or model explains most variation and the residual discrepancy has a learnable pattern, consider an additive or other residual, parameter calibration, an edit to the existing output, a local repair, or a correction to the original decision. Check where the baseline applies, whether its remaining errors are stable, and whether correction preserves required constraints. Enlarge the learned component or replace the baseline if it fails systematically in the target setting. Universal differential equations illustrate how known mechanisms and learned terms can share a scientific model ([Rackauckas et al., 2020](https://arxiv.org/abs/2001.04385)).

#### State transitions, rewards, and models for planning

To compare future effects of actions, use known transition rules or learn unknown changes in states, observations, and rewards. An intermediate model might predict observable outcomes, infer latent states and transitions, generate future scenarios, or retain only the internal states, rewards, and values needed for planning. If plans only need to be compared, learning can concentrate on information that supports that comparison. MuZero illustrates a learned model that predicts planning-relevant rewards, policies, and values ([Schrittwieser et al., 2020](https://arxiv.org/abs/1911.08265)).

Check whether the evidence covers the states and actions in proposed plans, how errors change over repeated model use, and whether further lookahead actually improves decisions. Retain reliable known mechanisms and focus learning on unknown parts.

#### Programs, queries, formulas, and constraint descriptions

An executable problem representation is useful when the hard part is interpreting the input and formulating the task, and an interpreter or solver can perform the subsequent work. Specify how input meaning maps to a program or constraints, which operations the executor supports, what checks establish syntax, type, executability, and result quality, how to detect and repair formulation errors, and whether execution and retries fit the deadline.

Program-aided language models (PAL) illustrate generating an intermediate program and assigning computation to an interpreter ([Luyu Gao et al., 2023](https://proceedings.mlr.press/v202/gao23f.html)). The benefit comes from matching input interpretation and prescribed calculation to suitable mechanisms.

Final outcomes can also supervise an executable representation. Neural Symbolic Machines illustrate learning semantic parsing programs from weak supervision on results ([Liang et al., 2017](https://aclanthology.org/P17-1003/)). Several programs may produce identical results on the available records. Additional inputs, structural knowledge, or intermediate feedback can help distinguish the intended meaning.

### 4.3 Arrange multiple learning stages around their dependencies

| Arrangement | When it is valuable | Cost or limitation |
|---|---|---|
| Sequential stages | A later stage explicitly depends on earlier information. | Early errors and information loss affect later work. |
| Parallel stages followed by integration | Different information can be obtained independently but the final judgment is joint. | The integration must handle consistency and dependencies. |
| Multiple candidates or soft predictions | Early commitment is unreliable and a later stage can distinguish alternatives. | More information must be transferred, stored, and evaluated. |
| Iterative correction | Later judgments can improve earlier results. | Adds computation and requires stopping conditions and stability. |
| Interleaved learning and deterministic computation | Inference, rules, and solving suit different parts of the task. | Introduces interfaces and cross-component maintenance. |

In entity analysis, [Ma et al. (2017)](https://proceedings.mlr.press/v77/ma17a.html) compared pipeline, joint, and cyclic search for multitask structured prediction. Joint search was more accurate than the pipeline and the most expensive. Cyclic search was faster than joint search and remained competitive in accuracy. Choose according to the application's dependencies and the value of correcting earlier decisions.

### 4.4 Preserve sufficient information and opportunities for correction

Compression at an intermediate interface limits the distinctions downstream components can make. Depending on the use, pass a single result, multiple candidates and their evaluations, probabilities or quantiles, necessary joint relationships, relevant parts of the original input, or information about sources, conditions, and scope. When the interface carries a single hard decision, recovery of discarded details usually depends on another source. Specify whether the next stage can revisit the input, query further information, or compute a result again.

Check whether inputs requiring different final decisions collapse to indistinguishable representations, whether an excluded candidate can be recovered, and whether a richer interface improves final quality enough to cover its cost. Check whether training exposed the downstream model to realistic upstream errors. Evaluate it on actual upstream predictions, including cases that depart from ideal training inputs. When early exclusion dominates, retain more candidates, pass soft predictions, or allow revision. Narrow a costly interface when additional information brings no delivery benefit.

### 4.5 Distinguish task utility from independently meaningful quantities

A quantity that must support independent interpretation or reuse needs semantic supervision, measurements, conditions under which it can be identified, or appropriate constraints. Assess its quality separately. An internal representation used only by the current solver can learn through the final task. Specify its function, the information its consumer needs, and its scope.

Independent labels, teachers, rules, final results, and combinations of feedback can all support intermediate learning. A claim that a prediction represents an independently meaningful fact requires evidence for that meaning. If a new independent use arises, check whether the representation retains the relevant information and obtain any additional supervision. [Section 10.3](teaching.md#103-update-the-interpretation-of-outputs-when-the-training-criterion-changes) examines how changing the training criterion changes an output's interpretation.

### 4.6 Locate the limitation before changing the target, interface, feedback, or solver

| Observation | Change to compare first | Evidence to obtain |
|---|---|---|
| The representation omits distinctions that change the result. | Expand the target, interface, or information source. | Downstream information needs, stage outputs, and final errors. |
| The intermediate object is suitable, but consequential errors receive too little weight. | Add task feedback or revise local objectives. | The relationship between intermediate errors and final cost. |
| Reliable intermediate outputs still yield poor outcomes. | Change downstream assumptions, operations, constraints, or solving. | Outcomes under reliable intermediate inputs. |
| The consumer works with ideal inputs and degrades on predictions. | Adapt it to actual intermediate inputs or revise the interface. | Differences between training and operational inputs. |
| Much of the learned intermediate content contributes little to delivery. | Narrow the target to necessary statistics, an internal task state, or a value. | Each part's actual contribution to delivery. |
| Per-case solving is accurate but too slow. | Train an approximation from solver outputs and retain necessary checks or local solving. | Quality, latency, and update costs. |

Substitute reliable intermediate values for predictions to estimate room for improvement. If quality stays poor, inspect the current target and downstream mechanism first. A different intermediate choice may still work. If quality improves substantially, establish whether deployment inputs can support learning sufficiently accurate values and what supervision and runtime resources this requires. The substitution demonstrates the value of access to those values. Their learnability is a separate question. Where most intermediate content contributes little, narrow it or compare direct results, actions, or candidate evaluations.

## 5. Approach 4. Learn candidate order, utility, correctness, or value

What differences between candidates does the selection procedure need to know, and how can a learned assessment help it find a better result? Consider this approach when retrieval, rules, generators, existing policies, or solvers supply candidates, but selection, search, or combination still has room to improve.

### 5.1 Define the score by how it will be used

| Target | Judgment it supports | What to specify |
|---|---|---|
| Relative order or pairwise preference | Which candidate to prefer for one request. | The comparison criterion, candidate population, and whether ties are possible. |
| Expected utility or cost | Differences in benefit, combined returns, or resource tradeoffs. | Numerical scale, components, conditions, and time horizon. |
| Probability of correctness or success | Selection based on risk, error costs, or review expense. | The event, execution conditions, and reliability of the probabilities (Section 6.3). |
| Feasibility or constraint satisfaction | Which candidates are acceptable. | Which properties can be checked exactly and which require statistical prediction. |
| Step quality or progress | Locating errors, guiding search, or filtering early. | The unit of a step, its context, and its relationship to final quality. |
| Long-term value | The effects of a current action on cumulative outcomes. | Continuation policy, horizon, rewards, and termination conditions. |

Order may suffice for choosing within one set. Adding benefits, offsetting them against costs, or allocating resources across requests calls for a common scale suited to that operation. When several criteria lack a meaningful common scale, retain separate assessments and use explicit priorities, constraints, or conditional preferences to make tradeoffs.

### 5.2 Choose itemwise scoring, pairwise comparison, listwise ranking, or structural evaluation

**Itemwise scores** can be cached and reused across variable-size candidate sets. If scores need a common scale, the evidence for learning must identify it. **Pairwise comparisons** suit direct relative judgments. Decide which pairs to compare, how to handle ties and context changes, and how much comparison will cost. **Listwise ranking or assessment** suits quality criteria that depend on the whole list, its top positions, or the presentation of a combination. It requires a list-level target or supervision. **Structural evaluation** suits important internal dependencies, complementarity, competition, or order effects.

If benefits add and combination constraints are known, a selector can enforce constraints using individual scores. Add a learned joint assessment when interactions that must be learned affect the choice.

An LLM or agent can generate candidates with informative differences and use explicit criteria, source material, and checkers to produce preferences, component scores, correctness labels, or process labels ([Section 8.6](teaching.md#86-produce-assessments-preferences-and-finer-grained-supervision)). Cover outputs the actual generator and search procedure produce. Match the label to the order, scale, probability, or process judgment the consumer needs. [Chapter III](joint.md) addresses which objects and relationships require joint treatment and how to preserve their properties.

### 5.3 Give long-term value a precise operational meaning

The state value $V^\pi(s)$ is the expected cumulative outcome from state $s$ under continuation policy $\pi$. The action value $Q^\pi(s,a)$ is the expected cumulative outcome after taking action $a$ in $s$ and then following $\pi$. Specify the information in the state, rewards or costs, horizon, discount, terminal conditions, behavior after the current action, and the environment and constraints to which the value applies.

An action value supports action comparisons directly. Using a state value for the same comparison also requires the immediate outcome and the effect of the action on the next state. The relationship is

$$
Q^\pi(s,a)=\mathbb E\!\left[\,r(s,a)+\gamma\,V^\pi(s')\mid s,a\,\right],
$$

where $r(s,a)$ is the immediate reward, $s'$ is the next state, and $\gamma$ is the discount factor. To compare actions given only state values, obtain the immediate reward and the distribution of the next state, for example from the transition model discussed in Section 4.2.

Values under a teacher's continuation policy, the current policy, and an optimal continuation answer different questions. When the continuation policy changes, re-estimate value, include relevant conditions in the inputs, or preserve components from which the system can recompute value.

### 5.4 Distinguish outcome evaluation from process evaluation

Outcome evaluation judges the complete deliverable. Process evaluation may judge whether a step is valid, whether the current trajectory makes useful progress, or how likely it is to succeed from here. Define each target separately. Local validity, progress, and eventual completion require different feedback and ways of aggregating judgments.

Consider process evaluation when final feedback is sparse, errors are hard to locate, trustworthy local judgments are available, or search needs direction earlier. Count the costs of labeling processes, dividing them into steps, running additional inference, and maintaining consistent judgments. [Lightman et al. (2024)](https://proceedings.iclr.cc/paper_files/paper/2024/hash/aca97732e30bcf1303bc22ac3924fd16-Abstract-Conference.html) compared process and outcome supervision on a particular reasoning task. Evaluate whether the added feedback improves complete results at an acceptable cost in the application at hand.

### 5.5 Establish which candidates the assessment covers

Identify the generator, the decision procedure the assessment will serve, and the outputs covered by its supervision. Whether good answers can enter the set determines one limit on what selection can improve. The gap between the chosen answer and the best available answers helps diagnose the evaluation target and its supervision.

The generator, selector, and search procedure can change which candidates the evaluator sees. Cover actual runtime candidates, especially high-scoring outputs that survive selection. [Section 8.6](teaching.md#86-produce-assessments-preferences-and-finer-grained-supervision) discusses producing this supervision with LLMs and agents. [Chapter II](candidates.md) addresses candidate quality, selection quality, and tradeoffs among wider search, better evaluation, and more checking.

For selection from fixed sets of complete candidates, independently assess the actual candidates on representative cases. Compare the selected result with better available results. When the whole set is poor, improve its sources. When good candidates are often missed, investigate the evaluation target, supervision, and cost of using it. The gap indicates potential within those sets. Whether a learned evaluator can close it requires evidence. If evaluations guide search, also test whether they lead to better subsequent branches. A fixed initial set can miss that benefit. If an existing mechanism already compares candidates reliably and economically, identify the specific additional benefit of learning an evaluator.

## 6. Decide how much information the output should retain

The same target can be represented by a point, probability, quantile, range, or distribution. Work backward from the operations the output must support, then consider how to learn that information reliably.

### 6.1 Define what a point estimate represents

A single answer about a determinate fact differs from a statistic of a random outcome. For a random outcome, minimizing expected squared error gives a conditional mean, absolute error gives a conditional median, and an appropriate asymmetric piecewise-linear loss gives a quantile. For other losses, derive the relevant statistic or the decision itself. Matching the forecast functional to the loss is fundamental to point forecasting ([Gneiting, 2011](https://arxiv.org/abs/0912.0902)).

A point is compact, easy to pass between components, and simple to use. If the application changes, check what information the new judgment requires. Also distinguish what the current decision needs from the best way to learn it with limited data and existing capabilities. The model may learn a statistic directly or extract it from a distribution. A richer target can sometimes improve estimation of the statistic by using better supervision, structure, or pretrained capabilities.

### 6.2 Determine from the downstream operation whether one statistic suffices

Let $C$ be an unknown vector of cost coefficients. Suppose the feasible set $\mathcal A(x)$ is fixed given $x$, the objective is linear expected cost, and no subsequent recourse decision depends on the realized outcome. Then

$$
\arg\min_{a\in\mathcal A(x)} \mathbb E[C^\top a\mid x] = \arg\min_{a\in\mathcal A(x)} \mathbb E[C\mid x]^\top a.
$$

The conditional mean suffices for this decision, even for a complex feasible set. Derive the information requirement again if the objective includes nonlinear loss, uncertain constraints, tail risk, or later adaptation. A few additional statistics, a particular joint probability, or a more complete distribution may be necessary.

### 6.3 Use probabilities for specific risk tradeoffs

Define the event, time horizon, conditioning information, and execution or observation conditions. Probabilities can support adjusted thresholds, comparisons of error costs, expected benefits, and risk management.

Assess **calibration**, the agreement between predicted probabilities and observed frequencies, and **discrimination**, the ability to distinguish inputs with different risks. Check reliability in the probability range where decisions are actually made. If ranking works but threshold decisions fail, examine the probability scale and conditions of use. For a binary score, temperature scaling with a positive temperature preserves rank, and isotonic regression can introduce ties. In multiclass prediction, a common positive temperature preserves the class ordering within each example. It can change how confidence ranks across examples. Evaluate calibration where the scores are used ([Guo et al., 2017](https://arxiv.org/abs/1706.04599)). If aggregate probabilities match frequencies but inputs with different risks receive similar scores, improve the information or model. Recalibrating scores cannot recover distinctions they never made.

Define separately the probability of generating an output, the probability of selecting an action, and the probability that an output is correct.

### 6.4 Use quantiles to target the relevant risk levels

Learn a particular quantile directly when the objective calls for it. For a fixed risk level, a single quantile may suffice. For a small set of levels, estimate several quantiles and preserve their order. When requests specify different levels, condition a function on the quantile level or extract quantiles from a reusable distribution.

This choice concentrates estimation on relevant parts of the distribution. More extreme levels and wider ranges require corresponding evidence. Extend the target when use expands beyond the original range. Investigate shared constraints, supervision, and calibration when quantiles cross or empirical coverage drifts.

### 6.5 Choose a distributional representation for the operations it must support

Several costs, events, or later uses may share one conditional distribution. Representations include a parametric distribution or mixture, a cumulative distribution or quantile function, and a model that generates samples with a defined probabilistic interpretation.

Check whether consumers need probabilities or densities, expected losses, quantiles or tail quantities, scenarios, or comparisons among decisions. An explicit probability model simplifies some probability calculations. Samples can simplify computation over complex scenarios, at the cost of drawing them and incurring sampling error.

For probability calculations, preserve the sampling distribution and the meaning of sample weights. For diverse samples drawn to explore candidates, assess coverage and the benefit of candidate selection. Additional draws can improve numerical approximation under the model. Reliability on real tails and rare events still requires relevant data or knowledge of the underlying mechanism.

### 6.6 Define what an interval or set should cover

| Output | Object covered | Main use |
|---|---|---|
| Prediction interval or prediction set | A future or as-yet unobserved outcome. | Gives a usable range of outcomes. |
| Confidence interval for a parameter or statistic | An unknown population parameter or quantity. | Expresses uncertainty in estimation. |
| Uncertainty set in robust optimization | Parameter values considered by the solver. | Supports decisions designed for variation within the set. |
| Set of distributions | Possible data-generating distributions. | Supports solving under uncertainty about the distribution. |

Define the coverage level, unit, and conditions, and weigh the size of the range against its usefulness. For multiple variables or complete paths, distinguish coverage for each component from simultaneous coverage of the whole.

For split conformal prediction with a separately fitted score and the finite-sample conformal quantile, exchangeability of the calibration examples and the new example gives $\Pr\{Y_{\mathrm{new}}\in C_\alpha(X_{\mathrm{new}})\}\geq 1-\alpha$. Here $C_\alpha$ is the prediction set and $1-\alpha$ the nominal coverage level. The probability averages over the calibration examples and the new example. Independent, identically distributed examples satisfy the exchangeability assumption. Particular input types or conditions may have lower coverage. Meaningful, unrestricted conditional coverage is generally unattainable without distributional assumptions ([Barber et al., 2021](https://www.stat.berkeley.edu/~ryantibs/papers/limits.pdf)). For a requirement that applies to a particular group or local condition, choose a corresponding method, such as a weaker groupwise guarantee, and obtain evidence for that requirement.

If an interval achieves coverage but is too wide to use, improve the conditioning information or predictive structure. If downstream calculations need probabilities within the interval or precise expectations, retain that additional information.

### 6.7 Preserve dependencies required by joint operations

Accurate predictions for each object can still leave a joint judgment inaccurate. Examine dependence when operations involve joint events, path shapes, uncertain constraints, adaptive recourse, or nonlinear combinations. Compare representations of increasing scope, including a particular joint-event probability, covariance or another dependence summary, structured conditional relationships, and complete joint samples or a joint distribution.

Construction or explicit constraints can enforce known logical, conservation, and consistency relationships. High-dimensional joint targets need more data and computation. When the required output involves several quantities, use [Chapter III, §10.1](properties.md#101-work-back-from-the-calculation-to-the-dependence-it-requires) to determine which dependences the downstream calculation needs. Expand the representation if a narrower summary cannot support that calculation.

### 6.8 Choose a model uncertainty estimate by the action it will trigger

Distinguish variation in the outcome under given conditions from uncertainty in an estimate due to finite data, model choice, or conditions absent from the data. Uncertainty estimates may trigger further data collection, review, referral, additional computation, or robust optimization. Identify the action before choosing the estimate.

Possible evidence includes parameter or predictive ranges under stated statistical assumptions, differences among models, and changes after resampling data. Specify what each source of variation represents and its scope. If the goal is to identify likely errors, compare learning the risk of error directly. Judge utility by whether errors concentrate in flagged cases, review is effective, and new information improves results. Count extra models, resampling, and inference in the cost.
