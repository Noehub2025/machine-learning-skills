# Objectives, actions and state

Chapter XVI · §§1–4 · [§§5–7](information.md) · [§§8–10](policies.md) · [§§11–16](execution.md)

**Given the goal, information already available, permitted operations, and remaining resources, should the system finish now, obtain another observation, or act? When a result arrives, how should it revise its judgment, choose the next step, and decide what it can deliver?**

An interaction consists of operations whose selection can respond to actual progress. An operation may acquire information, change an external state, or do both. At each step, the system uses the inputs, history, feedback, and constraints it can observe at that time. Stopping is one of its choices. A reliable procedure, an existing solver, a planner, a learned policy, or a model with access to tools can make these decisions.

Start with what still prevents delivery. Finish directly if existing information and capabilities suffice. Obtain a single observation if it could change an important judgment. Select subsequent observations adaptively if different returns would create different needs. If an action changes which states, observations, or outcomes will be accessible later, include those consequences in the decision.

This chapter covers information acquisition for the current task, adaptive experimentation and optimization, actions with future consequences, and feedback from tools used by large language models (LLMs) and agents. Across these settings, ask what the system knows now, what the next operation could change, what conclusions its return would support, and whether continuing is worthwhile.

| Related work | Conditions already established | Decision here |
|---|---|---|
| Task requirements and [Chapter I](../formulation/targets.md), [Chapter II](../formulation/candidates.md), and [Chapter III](../formulation/joint.md) | Deliverable, objective, object relationships, candidate scope, and constraints | Which operations serve the goal and how the whole process meets its requirements |
| [Chapter IV](../data/observations.md), [Chapter V](../data/supervision.md), and [Chapter VI](../data/allocation.md) | Available observations, meaning of supervision, action feedback, and allocation of opportunities | Which information to acquire next and what feedback would justify a different choice |
| [Chapter VII](../data/pretext.md) | Auxiliary tasks, teachers, and capabilities that can be developed in advance | Whether to learn observation selection, state inference, or action selection in advance |
| [Chapter VIII](../models/families.md) and [Chapter IX](../models/reuse.md) | Available models, rules, solvers, and candidate model families | What can select an operation, predict its consequences, execute it, and confirm its effect |
| [Chapter X](../system/interfaces.md) | Division of work, execution dependencies, and component interfaces | How an observation changes the next task, plan, or recovery procedure |
| [Chapter XI](../system/learning.md) | Learning targets, feedback paths, and components held fixed | Which interaction outcomes can build selection or execution capabilities |
| [Chapter XII](../inference/retrieval.md) | Information available at inference, its sources, and its consumers | Whether to acquire information now, which item to obtain, and what is still needed afterward |
| [Chapter XIII](../inference/reuse.md) | Advance and per-case computation, budgets, and usable outputs | How to spend computation on choosing a step and account for the whole interaction |
| [Chapter XIV](../deployment/routing.md) | Responders, cascades, combinations, and permitted alternatives | When to delegate a responsibility and how to transfer the current task |
| [Chapter XV](../deployment/sharing.md) | Shared capabilities, forms of adaptation, and state lifetimes | Whether an observation updates the current judgment or changes a capability for future use, and whom the change serves |

The decision may concern one extra measurement or an entire control process. Model architectures, policy training, numerical solvers, service implementation, and experimental protocols belong to the corresponding technical work. Use established evidence directly when it settles a local choice.

## 1. Define the objective, available operations, and initial conditions

**What must the interaction accomplish, what can the system do, what does it know before the first choice, and which outcomes, costs, and constraints apply throughout?**

### 1.1 Define delivery in terms of a result or state

Identify the required output. An answer needs supporting evidence. A prediction must address the specified target. A recommendation needs a defined set of alternatives. A search for a new design needs a deliverable candidate and criteria for accepting it. An experimental conclusion needs observations and conditions that identify the quantity of interest. A task that requests an external change needs confirmation of the required effect.

Retain joint requirements, including operations on several objects, constraints on their combined result, and conditions that must remain true. After each local success, determine what the system still owes for the task as a whole.

Distinguish requirements from improvements the project allows it to trade. Treat spending limits, deadlines, permitted behavior, and output restrictions as constraints. Combine quality, delay, and cost into one objective only when the project has defined their relative values.

### 1.2 Set the unit and horizon of interaction

The unit might be a request, a sequence of operations on one object, an ongoing experiment, or several tasks sharing resources. Specify the start, which results belong to the interaction, the delivery deadline, and how many choices can be made before it.

Choose the horizon according to relevant consequences. A lookup for one answer may concern only that delivery. An operation that changes later states, available actions, the subject's behavior, or remaining resources requires a longer view. Establish how far the project assumes responsibility for persistent effects.

Feedback delay determines what the system can know at a given time. The need for a long-horizon policy depends on whether an action changes later decisions or outcomes. [Section 8](policies.md#8-select-actions-that-change-future-states-and-outcomes) applies this distinction to single-step selection and sequential control.

### 1.3 List permitted operations by their effects

| Operation | Specify | Consequence for later choices |
|---|---|---|
| Read existing material or query an external source | Subject, scope, meaning and availability of the return | Adds facts, comparative evidence, or a current state reading |
| Request clarification, judgment, or measurement | Recipient, measurement conditions, quality, and delay | Resolves uncertainty about requirements, a quantity, or an object |
| Test a design or candidate action | Trial scope, observable results, and resulting changes | Provides evidence, consumes a trial, and may affect the object |
| Execute a task action | Parameters, preconditions, possible consequences, and confirmation | Changes future states, outcomes, actions, or resources |
| Wait for ongoing work or an external change | What is pending, when it may arrive, and conditions during the wait | Makes delayed information available at an opportunity cost while the environment may change |
| Stop, hand off, or use a permitted alternative | Valid output, receiving capability, and outstanding duties | Ends the current sequence with the result actually achieved |

Account for all roles an operation plays. A measurement may require contact or consume or alter the subject. Execution may advance the task and reveal information about the environment. Internal search, simulation, and reasoning help compare operations using existing information, as discussed in [Chapter XIII](../inference/reuse.md). Actual queries, measurements, and executions provide observations through their respective interfaces.

### 1.4 Take the first decision time as the information boundary

List the task description, inputs, object identity, accessible history, models, environmental observations, ongoing work, and remaining resources. Record when each item arose, when the system can access it, and where it applies.

A record that exists elsewhere may require a lookup. Expected labels, user responses, and tool results become available only when received. Make the first choice from what is visible now, then plan conditional responses to possible returns.

Initial conditions may support a generic first step or an immediate specialized action. When the request is ambiguous, establish what existing context resolves, whether clarification is worthwhile, and what the system can already deliver. Coordinate these choices with the cold-start conditions in [Chapter XV](../deployment/sharing.md).

### 1.5 Separate observability, prediction, and control

Observations come from accessible interfaces and permitted measurements. Predictions use models, rules, or mechanisms to infer quantities from available evidence. Controllable quantities depend on permitted actions. A quantity can belong to several categories. Preserve the evidence and role associated with each.

For a predicted action consequence, check the mechanism, record coverage, and conditions supporting it. For a generated action description, check that execution is possible with the actual interface, object, parameters, and preconditions. Identify the observation that would confirm its effect.

Deployment can change the distribution from which later observations arise. [Perdomo et al. (2020)](https://proceedings.mlr.press/v119/perdomo20a.html) study this dependence in performative prediction. Record previous decisions and the scope of their influence. [Chapter V](../data/supervision.md) and Sections 8–10 address what their consequences can identify.

### 1.6 Apply permissions, resource limits, and receiving conditions to the candidate set

Specify which reads, queries, measurements, trials, and external actions the system can choose under existing project authority. Refer a particular proposal that needs broader permission, a revised deadline, or a new delivery obligation to the task owner. Other feasible options can proceed.

Make current availability observable to the policy. Equipment, the ability of a recipient to respond, parameter support, and capacity occupied by ongoing work can all change which actions are feasible. For irreversible or persistent effects, identify required evidence and acceptable outcomes. For reversible actions, establish the actual recovery capability and cost. The solver and execution system enforce the constraints. Here, specify when each candidate becomes available, unavailable, or worth postponing.

### 1.7 Match the design to the decision at hand

A local question may require only a comparison between finishing and taking one observation, or a choice about the next action in a reliable procedure. Reuse established goals, inputs, and capabilities. For an entire interaction, cover initial choice, possible returns, continuation, and terminal states. Specify consequential branches before adding flexibility.

Record the task unit, success condition, initial information, permitted operations, horizon, resources, and missing conditions. These establish which approaches can run and give them a common starting point.

## 2. Choose an approach from the remaining gap and the consequences of acting

**Does the task call for direct delivery, one more observation, adaptive acquisition, planning for real effects, or a policy that repeatedly selects actions?**

### 2.1 Retain a competitive approach using current information

Examine an established procedure and its results, or construct a comparable reference. Identify what it lacks, such as a fact, requirement, state reading, justification, feasible action, or confirmation of an effect. Commission the relevant measurement when new empirical evidence is necessary.

If information is sufficient but computation is unfinished, allocate the necessary computation. If a capable component exists but the selector overlooks it, improve the interface. Consider acquiring observations when external information can distinguish consequential outcomes. A direct approach provides a complete comparator for the additional acquisition, waiting, processing, execution, and maintenance costs of interaction. It may remain preferable when it meets the requirements.

### 2.2 Form candidates around the next unresolved limitation

| Limitation | Candidate | Conditions that affect the choice |
|---|---|---|
| Existing information and capabilities suffice | Finish with the valid result | Requirements are met and the gain from continuing is small |
| One accessible observation could distinguish outcomes | Obtain it and finish conditional on its return | A return could change delivery at an affordable cost and delay |
| Later needs depend on earlier returns | Query, measure, or clarify adaptively | Returns imply different next steps and their differences are observable |
| Current circumstances depend on a sequence of records | Maintain history, task state, or a belief about hidden state | The representation retains information that affects the choice |
| The aim is to identify parameters or mechanisms | Adaptive experimental design | Trial scope, observation model, and identification target are clear |
| Expensive trials are needed to find a better design | Sequential black-box optimization or related trial selection | Objective, noise, feasibility, and final recommendation can be specified |
| Current actions affect future states or outcomes | Closed-loop planning or an existing or learned controller | Relevant horizon, observability, and grounds for comparing alternatives are clear |
| Tool steps vary with the task and feedback | Conditional workflow or model-controlled agent | Callable operations, actual feedback, state, and completion evidence are defined |

These approaches can be combined. A controller can measure before acting, an agent can run a fixed subprocedure before branching, and an experiment can invoke an optimizer between trials. Preserve each component's objective, evidence, and state. [Chapter X](../system/interfaces.md) addresses the division of work.

### 2.3 Compare fixed sequences, explicit branches, and stepwise policies

Use a fixed sequence when dependencies are known, steps are usually necessary, and returns rarely change what follows. It simplifies resource planning, completeness checks, and reuse, but can impose redundant work or leave unfamiliar cases unresolved.

Explicit branches work when a small set of known returns determines subsequent paths. Maintain their coverage and trigger semantics. If return types and combinations proliferate, consider letting a model or planner make specific local choices.

A stepwise policy chooses an action, including stopping, from current information and state. It may use rules, a solver, probabilistic decisions, a learned model, or an LLM. Its wider range of reachable states introduces selection error and maintenance work. Identify the limitation of a fixed procedure that those choices would resolve.

### 2.4 Distinguish the grounds for a choice from how the policy is obtained

A choice can use a known mechanism, computable cost, predicted outcome, estimated action value, feasibility check, historical comparison, or verified expert judgment. The policy may reuse a procedure, learn from demonstrations or logs, train in simulation, or collect permitted feedback. Specify both decisions.

A solver that predicts consequences may be used directly for planning or to train a cheaper approximation. When reusing expert actions, identify the capabilities to preserve and limitations to address. [Chapter I](../formulation/targets.md) and Sections 8–10 define the quantity to learn.

Improvement over an existing policy needs an additional basis, such as new outcome feedback, fuller consequence calculations, broader search, valid demonstrations in other conditions, or permitted learning through interaction. Limit the claimed improvement to what the available evidence supports.

### 2.5 Decide which operations must wait for a return

Keep steps sequential when a previous result determines a later object's identity, parameters, or necessity. If parameters can be guessed ahead of time, compare latency saved with the cost and consequences of a wrong guess. Independent queries can run in parallel when each has a clear use and waiting is expensive. Evaluate complementary information, shared costs, competition for resources, and effects on the same object jointly. Retain the source relationships and validity times of parallel results.

Pending work changes the value of waiting, consulting an alternative, or advancing an independent task. [Chapter XIII](../inference/reuse.md) covers scheduling and computation. Specify here which returns could change choices and which operations can already be determined.

### 2.6 Distinguish runtime inference from changes in capability

An observation can update current history or state and change the next action with fixed model parameters. It can also supply a support example, statistical update, or parameter adaptation for later tasks. Specify who benefits and when each change takes effect.

For learning during operation, state when outcome feedback arrives, what may change, and which subsequent choice first uses the update. [Chapter XV](../deployment/sharing.md) covers sharing and persistent adaptation. Retain distinct records of information available to the current decision, retrospective evaluation, and evidence for later training so that immediate and longer-term benefits can be assessed.

### 2.7 Follow the unresolved question

Sections 3–4 define operations, history, and state. Sections 5–6 address one additional observation and adaptive acquisition. [Section 7](information.md#7-choose-the-next-trial-through-adaptive-design-or-optimization) covers identification and optimization through trials. For actions with future effects, [Section 8](policies.md#8-select-actions-that-change-future-states-and-outcomes) defines the horizon, [Section 9](policies.md#9-plan-subsequent-actions-with-known-or-learned-mechanisms) compares planning methods, and [Section 10](policies.md#10-build-policies-from-demonstrations-logs-and-interaction) examines how to build policies. Sections 11–13 address agents, tool execution, and recovery from feedback.

[Section 14](execution.md#14-end-the-interaction-according-to-completion-remaining-value-and-constraints) defines stopping, [Section 15](execution.md#15-select-an-approach-using-whole-interaction-quality-cost-and-evidence) compares whole interactions, and [Section 16](execution.md#16-deliver-the-policy-state-contract-and-conditions-for-changing-course) specifies the policy and interfaces needed for delivery. A local decision can use the portions it requires.

## 3. Specify comparable outcomes and conditions for candidate operations

**What can be chosen now, what observations, delays, and state changes could follow, and how do they compare with finishing?**

### 3.1 Define the object, parameters, and preconditions of each operation

Identify the actor, target, operation, arguments, preconditions, and expected return. Specify the subject and scope of a query, what and how to measure, or which interface can make a requested external change.

An action space can consist of discrete options, retrievable tools, continuous parameters, or rule-generated operations. Use [Chapter II](../formulation/candidates.md)'s candidate-generation mechanism and check whether valuable operations can enter the set. Check their parameter values, object bindings, and validity after generation.

Choose a single step or a subprocedure with clear input and terminal conditions. Coarser actions reduce outer decisions. Finer actions expose feedback sooner. Compare the value of responding to intermediate observations with the cost of exposing that control.

### 3.2 Distinguish what was returned from what happened

| Outcome | Available evidence | Next decision |
|---|---|---|
| Requested observation received | Content, measurement, or judgment for the specified object and scope | Update the evidence and reassess remaining operations |
| Partial or noisy observation | Information with limited coverage or precision | Determine whether it suffices or which part still needs work |
| Acquisition known to be unavailable | Source, target, or interface cannot currently provide it | Change source or operation, or use a permitted ending |
| Call accepted, effect pending | Work has entered execution | Keep it pending and wait, check, or pursue independent work |
| External effect occurred | Actual change in the corresponding object | Update feasible actions, resources, and completion status |
| Return delayed or execution status unknown | Confirmation is missing | Compare checking with the consequences of executing again |

One return can report information and an environmental effect. Preserve its scope and distinguish action time, the time the outcome arose, and the time it became observable. [Section 12](execution.md#12-execute-the-selected-action-and-confirm-its-effect) develops the execution implications.

### 3.3 Value an operation against the whole task

An observation is valuable insofar as it improves a later judgment or action. A task action can also directly affect the outcome and future states. Account for both when comparing observation, immediate action, and waiting.

Costs include calls, measurement, waiting, resource occupancy, trial consumption, subsequent processing, and recovery. The environment may change during a wait, making a delayed action less valuable. Expenditure to date determines remaining resources. Use incremental consequences from the current state to select the next operation.

Use an established utility or cost scale when available. Otherwise retain quality, time, cost, and outcome constraints separately. Expected performance, minimum performance under critical conditions, and hard restrictions on every action impose different requirements.

### 3.4 Establish the basis for predictions and action values

Known mechanisms, process models, historical feedback, credible simulation, executable checks, or learned values may support predictions. State the objects, action parameters, states, and consequences each source covers and where evidence is missing.

Make the choice from the expectations and ranges available before outcomes are known. Historical outcomes can train and assess the selector. At runtime, it can use only current inputs, state, and estimates, then update when the actual return arrives. When values are difficult to estimate, compare a mechanism-based rule, a small candidate set, or a local approximation. A more complex scorer must discriminate meaningfully at acceptable cost and error.

Logs recording only executed actions need suitable coverage and identification assumptions to compare alternatives. Delimit estimates for untried parameter ranges or sources. Seek permitted experiments or observations when needed. [Chapter V](../data/supervision.md) covers construction of supervision.

### 3.5 Retain dependencies, complements, and substitutes

The value of another observation depends on prior information. Similar sources can repeat evidence, while measurements that are weak in isolation may jointly identify a quantity. An action that establishes a prerequisite can have little immediate return but substantial value along the full path.

Compare conditional values in the current state. Treat necessary complements as a candidate bundle. Acquire sequentially when one return can eliminate the second operation, and consider parallel acquisition when shared delay dominates. Looking ahead also costs computation. Concentrate on identified dependencies and consequential branches, using limited lookahead, planning, or a learned policy where appropriate. Explain which opportunity a myopic choice would miss. [Chapter XIII](../inference/reuse.md) addresses the planning budget.

### 3.6 Refresh the feasible set before each choice

An object may already have been processed, capacity may be occupied, a prerequisite may have expired, or the user may have changed a requirement. Recompute feasibility from the current state. Retain dependencies on versions or readings and specify what can be rechecked if the environment changes between reading and execution. Solve joint constraints across operations where necessary.

If a valuable action is unavailable, compare obtaining its prerequisite, using an alternative, waiting, and stopping. Assess their remaining value under actual recovery capabilities and authority.

### 3.7 Give the selector the information it can use

Supply the goal, valid state, candidate operations, observable prerequisites, anticipated returns, costs, deadlines, and constraints as needed. State which inputs are explicit and which the model or solver computes internally.

The output should determine an action or terminal state. For a multistep plan, specify where execution pauses for a new observation and decision. Record predicted and actual results separately to distinguish errors in selection, consequence prediction, and execution. Deliver the operation catalog and comparative evidence. If an essential consequence remains unsupported, identify the specific observation, record, or mechanism that requires investigation.

## 4. Maintain the history, state, and uncertainty needed for the next choice

**Which past information can change the next step, how should the system represent current and unknown conditions, and how should it update them when a result arrives?**

### 4.1 Identify state that can change a decision

| State | What to preserve | Decision it supports |
|---|---|---|
| Requirements and progress | Current goal, completed parts, constraints, and remaining duties | What to do next and whether the task is complete |
| Object and environment | Observed conditions, times, sources, and possible changes | Which operations and preconditions are currently valid |
| Unresolved explanations | Candidate states, hypotheses, probabilities, or other uncertainty | Which evidence could distinguish them and how to compare consequences |
| Operations already initiated | Parameters, target, stage, known effects, and pending returns | Wait, verify, continue independent work, or recover |
| Evidence already used | Observations, tool returns, model inferences, simulations, and their relationships | Avoid duplication, detect conflicts, and recognize new evidence |
| Remaining resources and opportunities | Time, money, capacity, trials, and future action windows | Feasible continuation, order, and stopping |

Assign a record to state when it can change the action, interpretation, or stopping decision. The selector need not reread the entire raw history, but it must retain the dependencies on which the current plan relies.

### 4.2 Check whether the current observation describes the decision situation

Identical inputs can call for different actions because previous actions, progress, pending outcomes, or object histories differ. Include relevant history in state or obtain an observation that distinguishes the cases.

If observed state suffices to describe future evolution under each action, use a corresponding state-based decision model. Under partial observability, maintain an estimate of possible states. A partially observable Markov decision process (POMDP) describes actions, observations, and state transitions, including actions that both change the environment and reveal information ([Kaelbling et al., 1998](https://doi.org/10.1016/S0004-3702(98)00023-X)).

Choose this formalism when the states, observations, consequences, and objective can be specified. Explicit history with conditional rules or an approximate state model may suffice. Test whether the representation preserves distinctions that require different actions.

### 4.3 Represent hidden conditions through beliefs or competing explanations

When several underlying situations fit the observations, maintain candidate explanations with weights, or a conditional distribution under a supported probability model. The POMDP belief state gives the probability of each latent state conditional on the action and observation history. Under the model it summarizes the relevant history for decisions. After action $a$ and observation $o$, update the belief as

$$
b'(s')\propto O(o\mid s',a)\sum_s T(s'\mid s,a)\,b(s).
$$

Here $T$ describes state transitions and $O$ describes observations. The interpretation of the probabilities depends on both models ([Kaelbling et al., 1998](https://doi.org/10.1016/S0004-3702(98)00023-X)).

Specify what each probability or weight concerns. An object's state, parameter value, completed effect, and the quality of the model's own prediction require different observations and updates. Use Bayesian updating, filtering, or an approximation when data and models support probabilities. Otherwise preserve explicit alternatives, bounds, and conditions to confirm. Consider the consequences under each explanation that still matters.

A point estimate simplifies computation. If plausible states imply different actions or errors have asymmetric costs, compare the value of retaining a distribution, maintaining several hypotheses, or obtaining another observation. Choose the detail warranted by the decision and the evidence.

### 4.4 Choose among explicit records, filtering, and learned representations

| Representation | Applicable conditions | Benefits and costs |
|---|---|---|
| Structured facts and process records | Objects, steps, and conditions can be specified | Dependencies and progress are inspectable. Fields and conflict and update rules need design |
| Limited window or selected history | Recent records contain the main decision information | Simple to construct and reuse. Preserve important older facts separately |
| Filtering or belief updates | Observation and transition models have support and latent state affects actions | Combines sequential observations and uncertainty. Accuracy depends on models and approximation |
| Predictive state | Relevant histories differ in predictions of future observations | Connects state to testable predictions. Needs action and observation coverage and learning evidence |
| Internal state from a sequence model or conditional encoder | Complex history has learnable structure and a consumer can use it | Can encode intricate dependencies. Compression may lose distinctions and incurs computation and maintenance |
| Summary with retrievable detail | Raw material is long but decision-relevant evidence can be extracted | Reduces rereading. Preserve sources, times, and unknowns |

Predictive state representations express state through predictions of future observations conditional on actions ([Littman et al., 2001](https://proceedings.neurips.cc/paper_files/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html)). This connects the representation to observable predictions. Chapters VII and VIII cover learning it and choosing a model. Combine representations when their roles differ, such as a completion ledger with a sequence model, an object belief with access to raw measurements, or a summary with references to detailed records.

### 4.5 Choose an operation that addresses the source of uncertainty

An unknown may reflect an unread fact, measurement noise, a changing object, limited model experience, competing mechanisms, or an unclear goal. Identify the judgment affected and which operation would distinguish the alternatives. Repeats can reduce some random errors. Another source can fill a coverage gap. The task owner can clarify intent. Actual action outcomes can correct a consequence model. The gain depends on error sources, dependence between observations, and the consumer's ability to use the return.

Track shared raw records, model assumptions, and measurement processes. Paraphrases, related queries, and repeated generations may process the same evidence differently. Judge new evidence by its origin. [Chapter XIV](../deployment/routing.md) covers combining results.

Consider the impact of remaining uncertainty on delivery. If all plausible values support the same acceptable action and probability precision, evidentiary requirements, and other conditions are met, consider finishing. Even a narrow uncertainty deserves attention if it changes a permitted action, a costly outcome, or a required conclusion.

### 4.6 Update on arrival and allow for environmental change

Associate each update with its originating operation, object, observation time, receipt time, and actual state. Record predictions after dispatch and supported effects after confirmation. Partial results and explicit failures can both confirm some effects. Keep the unresolved parts pending.

Concurrent requests may return out of launch order. A late observation can describe an earlier state. Establish what it still supports before using it directly, revising the estimate, or rechecking. Account for changes caused by users and other systems. Keep predicted future states, planned steps, and observed results distinguishable in any history or summary, including those maintained by an LLM.

### 4.7 Set lifetimes for current state and reusable capabilities

Current beliefs, pending work, consumed budget, and completion status usually belong to one interaction. Object facts, confirmed preferences, or support examples may serve that object later. Updating parameters or a shared model can affect many tasks. Specify ownership and duration for each.

At task completion or a change of object, goal, or source, assess which history remains valid. Reconstruct temporary assumptions and expired prerequisites. Check consumer and model-version compatibility for compressed or derived representations. [Chapter XV](../deployment/sharing.md) covers persistent adaptation and lifecycles. Specify here the information used for the next decision and how an observation changes it.

### 4.8 Test state sufficiency with histories that require different choices

Check whether the state distinguishes attempted from untried actions, confirmed failure from unknown effect, genuinely missing from pending information, and identical observations under different requirements. A collision matters when it causes needless repetition, waiting, or premature stopping.

Remove irrelevant information and compress replaceable history to control reading, processing, and maintenance costs. Retain a way to inspect critical raw records. After reducing state, verify that decisions and recovery still have adequate evidence. Specify fields or representations, update inputs, uncertainty, provenance, timestamps, ownership, and reset conditions for the selector, planner, executor, and stopping rule.
