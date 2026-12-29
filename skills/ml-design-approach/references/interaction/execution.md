# Tools, recovery and completion

Chapter XVI · [§§1–4](history.md) · [§§5–7](information.md) · [§§8–10](policies.md) · §§11–16

## 11. Let an agent select tools and actions from observations

**Which steps can follow an established procedure, which depend on observations, and which decisions should a language model make using real tools, state, and evidence of progress?**

An agent here is a controller that selects subsequent operations from the task and observations. It can use fixed parameters, rules, existing models, retrieved memory, or a learned policy. Identify the decision to delegate and the feedback that can change what happens next.

### 11.1 Locate choices that must wait for an observation

Using the components and interfaces from [Chapter X](../system/interfaces.md), mark known dependencies, arguments that must be bound from returns, and results that change the path. An unknown argument in a stable sequence can remain a placeholder. A return that changes future work, candidates, or prerequisites calls for another choice.

| Decision situation | Suitable control | Benefit and cost |
|---|---|---|
| Operations and order stable, arguments supplied by actual returns | Fixed procedure or reusable subprocedure | Predictable control costs and easy reuse within defined coverage |
| Branch conditions explicitly computable | Rules, a state machine, or a conditional workflow | Inspectable choices, with conditions and uncovered cases to maintain |
| Next step depends on open-ended content, task language, or interpretation across tools | Model selects an operation from current state | Flexible interpretation at additional decision, context, and recovery cost |
| Action consequences follow an explicit model | Planner, solver, or model predictive control (MPC) with a language interface | Reuses computable relationships but requires accurate models, state, and instance construction |

Add dynamic control only where useful. Stable retrieval, calculation, or checks can remain reusable subprocedures while a model decides whether, where, and when to invoke them. Identify recurring unresolved choices and check whether flexibility reduces omissions, wasted calls, or failures from which the fixed procedure cannot recover.

### 11.2 Provide the state needed to choose an action

Give the controller the goal, confirmed observations, open conditions, available operations, and remaining constraints. The history in [Section 4](history.md#4-maintain-the-history-state-and-uncertainty-needed-for-the-next-choice) should distinguish what is known, what has been done, and what the next operation is meant to change.

ReAct interleaves reasoning and external action so that tool or environment results guide later choices. Internal language steps update working context, while external actions produce environmental observations ([Yao et al., 2023](https://arxiv.org/abs/2210.03629)). A controller can provide a short record of open questions, candidate operations, and the basis for a choice. Retain enough state to explain later decisions without requiring disclosure of internal deliberation. Mark hypotheses as such, and update completion from actual feedback.

Declare what each output does, such as obtain information, alter an object, test a condition, or end a subprocedure. If it merely restates the task, examine action scope, visible state, and missing evidence. Compare a few materially different candidates. For reversible low-cost actions, compare acting with checking first. For lasting effects, examine prerequisites that could change the decision. Sections 3 and 14 govern operation comparison and stopping.

### 11.3 Plan to the depth supported by known dependencies

When the request and tool definitions determine most dependencies, propose steps in advance and bind their arguments as results arrive. ReWOO separates planning, tool-based evidence acquisition, and final synthesis to reduce repeated processing of observations ([Xu et al., 2023](https://arxiv.org/abs/2305.18323)).

When returns can change candidates, feasibility, or the next information need, preserve branches or plan only near-term steps. Refresh after real feedback. Place checks on unverified assumptions where they can change later actions.

Hierarchical plans organize long tasks into subgoals with input conditions, callable capabilities, required observations, and completion criteria. Each can run a fixed procedure or local policy. Its caller can continue, switch, or replan upon return. This reduces simultaneous decisions and reuses established procedures. Reassess affected portions after an object changes, a tool becomes unavailable, an assumption fails, or the user revises the goal. Keep valid completed work. [Chapter X](../system/interfaces.md) covers dependencies and scheduling, and [Section 9](policies.md#9-plan-subsequent-actions-with-known-or-learned-mechanisms) covers consequence models.

### 11.4 Use task relevance and current executability together

A large language model (LLM) may propose actions or score a catalog. Check object, inputs, preconditions, permissions, and resources before comparing which feasible action best addresses the gap. SayCan combines language-model estimates of task relevance with pretrained skill affordances to select robot skills ([Ichter et al., 2023](https://proceedings.mlr.press/v205/ichter23a.html)). Other tools may establish executability through interface checks, current state, known operating ranges, or a dedicated estimate.

For large catalogs, retrieve candidates by task, object, and capability description, then bind parameters and select. [Chapter II](../formulation/candidates.md) covers candidate generation. [Chapter XII](../inference/retrieval.md) covers access to tool descriptions and relevant information. Improve retrieval coverage if the right tool often fails to reach the candidate set. Among feasible actions compare expected progress, information, execution and checking costs, and consequences for subsequent choices. Tool names locate capabilities. Their actual effects and returns determine which to use.

### 11.5 Match action granularity to the need for intermediate observations

An action may be a query, measurement, encapsulated procedure, or multistep skill. Coarse actions reduce control overhead and reuse established routines. Finer steps expose intermediate changes while they can still redirect work.

A subprocedure that handles errors and checks completion can return its result, actual state, and unfinished scope as one action. Preserve observation and choice points if internal steps encounter new objects, consume irreversible resources, or change downstream conditions. Document how far a coarse tool proceeds and which returns still need action. Fine-grained tools need stable identifiers, informative feedback, and composable operations so the controller can avoid repeatedly reconstructing state from long descriptions. [Chapter X](../system/interfaces.md) covers interface design. Assess it by task progress and cost.

Granularity also determines learnable decisions. Demonstrations with high-level goals can teach task organization even when they omit execution conditions. Directly learning fine actions needs corresponding observations, actions, and consequences. Use Chapters V and XI to interpret the supervision.

### 11.6 Connect a language interface to a solver when mechanisms are explicit

If preconditions, transitions, resources, and goals can be formalized, the LLM can interpret requests, construct instances, or propose candidates for a specialized solver. LLM+P translates natural-language planning problems into the Planning Domain Definition Language (PDDL), invokes a classical planner, and presents the plan in language ([Liu et al., 2023](https://arxiv.org/abs/2304.11477)).

Verify the formal model covers the real operations, the initial state and goal have evidence, and the instance includes necessary constraints. Execute through actual interfaces and check whether feedback still matches plan assumptions. If observations reveal new conditions, update the instance and solve the affected remainder. For unmodeled changes, use observations, a bounded policy, or additional evidence. Chapters IX and X address the division of work and [Section 9](policies.md#9-plan-subsequent-actions-with-known-or-learned-mechanisms) the planning mechanism.

A solver can handle computable dependencies and constraints, but maintaining the model, translating instances, reconciling state, and repeated solving have costs. Locate the errors reduced and check whether translation and solving fit the deadline.

### 11.7 Build the controller from available capabilities and feedback

Begin with a tool-capable model, task, tool definitions, and demonstrations as appropriate. For recurring choices with reliable records, learn action selection, parameter binding, invocation timing, or recovery. Choose training scope from the established control gap.

Toolformer studies learning which application programming interface (API) to call, when to call it, what arguments to supply, and how to incorporate the result into subsequent prediction ([Schick et al., 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d842425e4bf79ba039352da0f658a906-Abstract-Conference.html)). Distinguish the training evidence and final goal. Next-token prediction, demonstrated actions, successful execution, and full task return provide different signals.

Reliable teachers and solvers can supply candidate trajectories. Execution and validation feedback can filter them and locate errors. For logs containing only executed actions, apply the coverage and identification conditions in [Chapter V](../data/supervision.md) and [Section 10](policies.md#10-build-policies-from-demonstrations-logs-and-interaction) before valuing alternatives. Use new interactions when permitted and warranted by the budget.

A fixed-parameter policy can revise its current plan from feedback. Persistent memory or parameter changes affect cross-task capabilities under [Chapter XV](../deployment/sharing.md). Specify which feedback changes the current interaction and which serves later requests.

### 11.8 Determine where dynamic selection produces an actual gain

Compare fixed procedures, explicit branches, model control, and solver combinations relevant to the gap. Give each the actual tools, visible information, and delivery constraints. Identify additional judgments that improve completion and those that merely add calls and waiting.

Check whether observations change the next action, actions address unresolved conditions, critical steps can execute and be confirmed, failures admit recovery, and gains cover interpretation, selection, tool, checking, and recovery costs. Stable choices can become fixed procedures or have their preparation cached. Repeated failures in descriptions, bindings, or return interpretation suggest an interface revision. Use Sections 8–10 for longer-horizon decisions and [Chapter XIV](../deployment/routing.md) for specialist or human handoff.

Specify the actions the model can choose, its inputs, planning and refresh conditions, reusable subprocedures, and concrete grounds for retaining dynamic control. Detailed component and prompt design belongs to the relevant technical work, and project engineering implements execution.

## 12. Execute the selected action and confirm its effect

**Can the operation run under current conditions, what will be observable afterward, and which returns justify continuing, changing course, or delivering?**

Query fields, the delay before a write takes effect, measurement latency, and the ability to confirm the target object all affect what the policy can choose. Extend existing component interfaces with the operational conditions that change decisions.

### 12.1 Specify inputs, preconditions, effects, and observable feedback

For each candidate describe the object, required arguments, permitted scope, initial state, possible effects, available observations, duration, and cost. The controller should be able to determine executability and recognize the evidence needed for continuation.

| Operation | Effect | Feedback needed for the next decision |
|---|---|---|
| Query, retrieve, or read a record | Obtain information subject to pagination, timeliness, or coverage | Content, source, object, query scope, and unread portions |
| Measure or diagnose | Observe under specified conditions, possibly consuming time or changing the object | Conditions, reading, quality, validity time, and side effects |
| Compute, trial, or simulate | Calculate a result under given inputs and mechanisms | Actual inputs, model conditions, solver status, error, or feasibility |
| Modify, submit, or act | Change records, resources, or reachable future states | Acceptance and execution status, actual object, completed and pending effects |
| Ask another party to inform or act | Obtain clarification or change the shared environment through another actor | Actual reply, completion status, and observable environmental changes |

Describe both information and state changes when one tool provides both. This allows information gain, progress, and side effects to enter the same comparison.

### 12.2 Bind parameters to actual objects and obtained values

Arguments may come from the request, existing records, prior returns, or permitted calculations. Preserve provenance for identifiers, versions, values, units, times, and scope. Keep unavailable values as unresolved dependencies and choose an operation that can obtain them.

Map names in language to actual tool identifiers and current state. Objects with the same name, multiple versions of a record, and conflicting source records can point to different targets. Type and format checks detect malformed values. Object correspondence requires evidence. For estimated arguments, specify the basis and acceptable range. Prefer actual records for known identifiers and apply estimation and constraints to unknown quantities. Resolve generated tool, resource, and endpoint names against available capabilities. Return nonexistent proposals to candidate selection. Concentrate costly checks on fields that change the outcome.

### 12.3 Choose a tool interface that supports the required granularity

A dedicated API, database operation, command, visual interface, or encapsulated skill can perform the same duty. Compare available actions, visible state, diagnostic feedback, and the number of calls and observations needed.

Structured interfaces clarify arguments and returns. Visual interfaces may be the only route to a capability. Executable environments can perform well-defined calculations. Coarse skills reuse established procedures. Reach, object scope, and inspectability determine fit. The detail exposed by an interface limits how precisely the controller can act.

SWE-agent examines how search, viewing, editing, and feedback interfaces affect agent behavior and software-engineering task completion ([Yang et al., 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/5a7c947568c1b1328ccc5230172e1e7c-Abstract-Conference.html)). Repeated object-location errors, truncated returns, or state misinterpretations may warrant better fields and feedback. Reuse a reliable existing interface when sufficient. For a new wrapper, identify decisions and errors it removes and observations it must preserve.

### 12.4 Distinguish acceptance, completion, and the interpretation of a return

An acknowledgement may mean valid arguments, a queued job, one executed step, partial completion, or unknown final status. Expose those distinctions so the controller can wait, poll, supply missing prerequisites, or inspect effects.

Determine what a successful return establishes. Search reports hits within its scope. Database output applies to a query and snapshot. A program result depends on inputs and environment. Simulation depends on a model. Preserve errors, truncation, nulls, and coverage limitations. ToolSandbox evaluates stateful tools, implicit dependencies, and intermediate and final milestones. A completed operation can change another's prerequisites, requiring a new decision from actual state ([Lu et al., 2025](https://aclanthology.org/2025.findings-naacl.65/)).

Record returned facts, diagnostics, and model interpretations by their roles. External content supplies task material or claims to check. Established requirements determine the controller's goal and permitted actions.

### 12.5 Confirm effects where the check can change the decision

Use evidence tied to the intended object when an effect determines the next step. It might be an execution receipt, state read, measured change, produced file or record, constraint check, or task outcome. Reuse a reliable return when it contains enough evidence. Add confirmation when a consequential condition remains open.

Check three distinct questions where applicable. Was the request accepted? Did the intended object change? Does the entire task now meet its delivery requirements? A completed substep supports progress. After the final substep, assess the whole target. τ-bench compares database state after the conversation with a goal state, grounding completion in the resulting environment ([Yao et al., 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/1b126cc38b8638e07bef37e7b2bb72bf-Paper-Conference.pdf)). Validation design defines checks for project-specific outcomes and process requirements.

Syntax checks, specified tests, record consistency, and user confirmation each cover a different requirement. Identify uncovered conditions. Allocate checks where they can affect continuation or stopping, accounting for their cost under [Chapter XIII](../inference/reuse.md). A check used for current control must be available in time. Retrospective outcomes can evaluate the interaction or train future capabilities. Include the records and extra operations required for a real-time check as dependencies.

### 12.6 Preserve correspondence across asynchronous and concurrent actions

For long-running actions, store a request identifier, acceptance status, expected or actual feedback times, and permissible independent work. Wait for dependencies and proceed on unrelated work whose inputs are ready.

For concurrent actions on shared objects, check read and write dependencies as well as data flow. Resource availability, versions, and preconditions can change between reading and executing. Give the controller a way to detect this and choose whether to reread, rebind, or abandon the candidate.

Match each return to its originating action and prior state. Recheck the current object and goal before applying a late result. If the request or environment changed, retain the historical observation and apply only what remains valid. Concurrency can save time on independent work but adds coordination, possible duplication, and integration costs. Chapters X and XIII address scheduling and budgets. Specify here where concurrency changes feasibility, interpretation, or the next choice.

### 12.7 Include changes made by other actors

Users, experts, and external systems can provide information or change the environment. Specify what the other party should answer or accomplish and what can be confirmed afterward. Distinguish intent, a report of action, and an observable effect.

τ²-bench studies communication and coordination when the agent and user can both use tools to alter a shared environment ([Barres et al., 2025](https://arxiv.org/abs/2506.07982)). Account for differences in their observations and the effects of waiting, communication, and external changes on available operations.

Give another party a complete sequence when they can handle it independently, or wait for intermediate feedback when it changes later steps. Compare local judgment, communication cost, and deadline. Delegate a reliable subprocedure as a whole and retain decision points requiring joint interpretation. For shared objects, track current responsibility and known state to avoid duplicate effects. [Chapter XIV](../deployment/routing.md) addresses who receives the task. Existing requirements govern authority and responsibility.

### 12.8 Choose interfaces by executability, observability, and full cost

A preferred operation needs obtainable inputs, a clear target, acceptable cost, and feedback sufficient for later choices. A capable tool with little state visibility leaves uncertain effects. A finer interface with timely feedback may require more rounds. Compare whole paths under consequences and deadlines.

Count discovery, understanding tool definitions, object binding, invocation, waiting, interpretation, and confirmation. Choose an interface that supplies the required result. For recurring operations, [Chapter XIII](../inference/reuse.md) covers precomputing stable inputs or reusing an implementation. An action that must change external state still requires execution and confirmation. Frequent prerequisite failures suggest missing state or weak candidate filtering. Reliable execution with ambiguous follow-up suggests a return or observability defect. Persistent deviations from expected effects call for rechecking the operation definition, environment model, and execution capability.

Deliver prerequisites, parameter provenance, execution and effect states, feedback timing, shared-object dependencies, and completion evidence for each action. Later choices can then start from what actually happened.

## 13. Revise plans and recover progress from feedback

**What does a new observation, failure, or correction establish? Should the system check again, retry, repair one step, replan, or end the path, and from which actual state can it resume?**

Link feedback to the operation, its inputs, and the expected effect. Identify the remaining limitation and choose an operation that addresses it. Compare recovery cost with the remaining task value.

### 13.1 Match feedback to a part of the process that can change

| Feedback | What to establish | Candidate response |
|---|---|---|
| Argument, format, or reference rejected | Which field conflicts with the interface or actual object | Correct binding, conversion, or input and resubmit |
| Known transient fault with no effect | Recovery condition, remaining time, and retry cost | Wait, retry within a limit, or use another capability |
| Timeout with unknown effect | Whether the request was accepted and how far it progressed | Query status or inspect effects before choosing whether to repeat |
| Partial completion | Which effects occurred and which are still required | Preserve valid effects, finish the remainder, adjust, or recover |
| Empty or incomplete query | True absence, query limits, poor coverage, or wrong condition | Revise query, change source, add a condition, or accept the information limits |
| Effect differs from expectation | Which state estimate, mechanism, execution capability, or condition changed | Observe affected state again and revise the plan or model |
| Check locates an error or constraint violation | Responsible candidate, dependency, or operation | Correct it and reassess affected requirements |
| New requirement or observation changes the available choices | Current requirements and still-valid portions of previous work | Revise the objective and action set, then reschedule affected work |
| Repeated steps yield little progress | Whether any step added evidence, changed useful state, or removed a limitation | Change approach, obtain missing evidence, or consider stopping or handing off |

One return may belong to several rows. Preserve confirmed effects before addressing unresolved ones to avoid repeating an entire sequence. Tool errors, model self-assessments, and real task feedback each support conclusions within their scope.

### 13.2 Update assumptions, dependencies, and candidates that the observation affects

Link important plan assumptions to their evidence. When feedback overturns one, identify pending actions and intermediate outputs that depend on it. Rebuild the affected parts and retain valid work using the history in [Section 4](history.md#4-maintain-the-history-state-and-uncertainty-needed-for-the-next-choice). For conflicting feedback, check object, time, source, measurement condition, and execution version. Both observations may be valid under different conditions. Seek discriminating evidence if the conflict remains about the same current state. Count repeated descriptions according to their source.

Recover from actual state. Earlier actions can change resources, objects, and reachable options even if a later step fails. Establish their effects before reusing a plan. Dependency tracking and rechecking have costs. Use a concise state table for simple plans or a dependency graph as in [Chapter X](../system/interfaces.md) when effects propagate further.

### 13.3 Decide whether to retry from the operation's execution semantics

Retry when the cause may clear, the action remains necessary, and repeated execution is acceptable or controllable. Recheck inputs, target, and preconditions before comparing waiting, repeating, or switching capabilities.

A repeated read may return the same data at extra cost or new data from a changed state. Record its observation time. Repeating a write can introduce another effect. Use request identifiers, documented idempotence (repeating the same request has the same intended effect), or a status query as appropriate.

A timeout can mean only that confirmation failed to arrive. Inspect request state or the actual effect. Continue after confirmed completion, repeat when confirmed unexecuted and still appropriate, and handle partial effects separately. Status inspection may be the most valuable observation. Identical retries seldom resolve an invalid argument or persistent constraint. Return those to binding, capability selection, or requirement resolution. [Chapter XIII](../inference/reuse.md) and Section 14 constrain time and attempts. Give each retry a reason to expect a different or useful outcome.

### 13.4 Continue, compensate, or recover a valid starting state after partial effects

List changed objects and outstanding requirements. Compare completing the remaining work, following another path to the goal, and applying a permitted compensation with known effects. Use current goals, established effects, and reachable states.

Restoring old parameter values, withdrawing an unexecuted plan, and reversing an external effect have distinct consequences. A completed external change needs a defined inverse or compensating operation with its own prerequisites, cost, and possible residual effects. Describe the recovery state actually achievable.

Retain valid outputs, confirmed observations, and required execution records. Before restarting a subprocedure, specify what it will reuse, which conditions must be reacquired, and which old results lose validity. If recovery exceeds authority or its consequences lack supporting evidence, identify the specific gap and use the agreed handoff. Resume when revised task conditions make work feasible.

### 13.5 Select a correction that addresses the reported error

Executable checks, environmental feedback, user corrections, expert advice, and model critiques support different revisions. Identify a factual mistake, format defect, constraint conflict, unmet goal, or possible improvement. Select the corresponding observation or action.

Self-Refine uses the same model to produce an initial output, critique it, and revise it ([Madaan et al., 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91edff07232fb1b55a505a9e9f6c0ff3-Abstract-Conference.html)). Model feedback can suggest causes and repairs. Accept changes using a check or actual outcome tied to the objective. Connect specific external failures to the affected input, candidate, or operation. Use partial checks within their coverage and verify requirements that remain, including previously satisfied conditions a local fix could affect.

If feedback only says to improve, obtain a diagnostic that can distinguish alternatives. If feedback identifies the next correction consistently, target the repair and avoid regenerating the entire process. Chapters V and XI address feedback and learning objectives, and [Chapter XIII](../inference/reuse.md) addresses computation for the revision.

### 13.6 Preserve evidence behind reusable reflections and memories

For recurring failures, record the conditions under which an action failed, the prerequisite to check, and a correction that received actual support. Identify task, object, version, and feedback source so later users can assess applicability.

Reflexion converts task feedback into verbal reflections stored in memory for future attempts, with model weights held fixed. Its value depends on informative feedback, accurate interpretation, and relevance to a later task ([Shinn et al., 2023](https://proceedings.neurips.cc/paper/2023/hash/1b44b878bb782e6954cd888628510e90-Abstract-Conference.html)). Record a model's conjecture about a failure as a hypothesis. A condition confirmed by external observation or an explicit check provides stronger grounds. Revise or retire experience when new evidence arrives. Keep request-specific assumptions local.

Record which conditions changed and which explanations remain. Success after several simultaneous changes supports the combination under those conditions. Attribution to one change needs evidence that distinguishes it. Match the generality of the lesson to the feedback. Current plan updates, cross-request memory, and parameter learning differ in cost and scope. [Chapter XII](../inference/retrieval.md) covers memory access and compression, and [Chapter XV](../deployment/sharing.md) covers continuing adaptation. Identify which evidence can guide this next choice and which can support reuse later.

### 13.7 Choose local repair or replanning from the remaining limitation

If the goal and mechanism remain sound and the error is confined to one argument, record, or step, consider local repair that preserves completed work at low cost. Replan affected work when a key assumption fails, the route repeatedly falls short, or capabilities and resources change.

Start with current environmental state, existing effects, valid outputs, and remaining constraints. A revised plan might reorder acquisitions, switch tools, narrow the duty of one stage, or use a more suitable solver. Identify the limitation the change addresses. Additional steps, actors, and reasoning incur coordination costs. If one observation is missing, compare obtaining it directly. Restore an accurate state estimate if current state is wrong. Reconsider the modeling or solving approach if a component cannot express the task. Chapters X and XIV cover component boundaries and assignment.

Both repair and replanning require remaining time and resources. Continue when progress is feasible. Specify prerequisites when further gains depend on additional permission or information. If current outputs suffice or no feasible progress remains, pass the actual state to Section 14.

### 13.8 Assess recovery by subsequent progress and reliable completion

Progress can consist of new task-relevant evidence, a resolved prerequisite, confirmation of an effect, a valid candidate, or a reduction in decision-relevant uncertainty. Choose signals suited to the task. Calls and text length do not measure completed work. Repeated states, failures, and ineffective operations can indicate a need to change direction. Reobserving an object can still be useful when it tests whether the environment changed. Identify the unresolved limitation each continuation could address.

Compare actual order, tool failures, partial returns, recovery costs, and repeated runs on the same task. τ-bench's $\mathrm{pass}^k$ measures the probability that all $k$ independent runs succeed on a given task, averaged across tasks. With $c$ successes in $n$ trials, the per-task estimator is $\binom{c}{k}/\binom{n}{k}$ for $n\ge k$, with a zero numerator when $c<k$. At a fixed per-task success probability of 0.9, all eight succeed with probability $0.9^8\approx0.43$. At 0.6, that probability is about 0.017. Define the required reliability and use validation design to set the protocol ([Yao et al., 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/1b126cc38b8638e07bef37e7b2bb72bf-Paper-Conference.pdf)).

Deliver a mapping from failures to next operations, checks for unknown effects, triggers for repair and replanning, the scope of retained experience, and the state passed to stopping. Judge the controller by whether feedback restores meaningful progress and enables delivery at acceptable quality and cost.

## 14. End the interaction according to completion, remaining value, and constraints

**Should the system continue, end, pause, or hand off? What result does the reason for stopping support, and which useful outputs should it preserve?**

### 14.1 Associate each reason for stopping with a result

| Reason | Actual status | Return or preserve |
|---|---|---|
| Task requirements satisfied | Required result or effect confirmed | Completed result, evidence, and scope |
| Current result meets delivery quality and further gain is small | Agreed quality attained, little expected benefit remains | Valid result and stopping condition |
| Time, spending, or action limit reached | Resources exhausted or reserved for closure | Completed portions, pending work, and permitted continuation |
| Information or receiving capability temporarily missing | Wait or transfer required | Gap, pending operations, state, and resumption condition |
| No feasible path forward | Current scope cannot support further progress | Confirmed limitation, useful outputs, and permitted alternatives |
| Goal or scope explicitly changed | Previous process ends or needs redefinition | Effects already produced, reusable information, and new starting point |

Record why work ended and how much succeeded separately. Ending a subprocedure, completing an action, and ending the whole task have different effects. Identify the level and who retains the remaining responsibility.

### 14.2 Connect completion conditions to evidence the system can obtain

Define confirmation for each required outcome. Answers can rely on verified material, rules, or task evaluation. External work needs actual state or a return with equivalent meaning. Multistep tasks require joint results, outstanding dependencies, and conditions that must still hold.

Defining completion in advance helps select observations that can establish it. A normal response, a complete process description, and a feasible plan each support a different conclusion. Base final completion on the promised result. Separate an action already executed, an outcome still developing, and a confirmed final objective. Handle delays through the permitted delivery process. Keep anticipated effects labeled as predictions until observed.

### 14.3 Compare the incremental value of continuing from here

Begin with the current valid result and state. Consider what another observation or action might improve, how likely it is to change a consequential decision, and its cost, delay, and subsequent obligations. Previous expenditures are already reflected in remaining resources.

Consider a short path when one step has little immediate gain but supplies evidence or enables a useful continuation. Myopia can end a valuable path, while speculative distant benefits can consume resources needed for delivery. Use a supported rule, learned continuation value, bounded lookahead, or conservative ranges. Specify signals, applicable states, and the valid route when estimates are weak. [Chapter XIII](../inference/reuse.md) covers computation for this comparison.

### 14.4 Specify the event controlled by a statistical stopping rule

A rule may target precision of an estimate, separation between candidates, error probability, or confidence that a requirement is met. Specify the estimand, data-generating process, dependence, and acceptable error. A rule that repeatedly examines results needs statistical support for that monitoring scheme. Confidence sequences can provide simultaneous coverage over time under their respective assumptions ([Howard et al., 2021](https://doi.org/10.1214/20-AOS1991)).

For illustration, suppose independent normal observations under a null mean have known variance. At each of 5, 10, or 20 equally spaced cumulative sample sizes, apply the ordinary two-sided 5% z-test and stop at the first rejection. Integrating the joint null distribution of these correlated looks gives probabilities of any false rejection of about 14%, 19%, and 25%, respectively. These percentages depend on the look schedule and observation model. Check sampling, adaptivity, noise, dependence, and the target before choosing a sequential procedure.

Model confidence, posterior probability, and a frequentist coverage guarantee have different interpretations. Connect the chosen quantity to the event being controlled and examine calibration, assumptions, and data coverage.

### 14.5 Reserve resources for confirmation and closure

Budget for final checks, preparation of results, pending work, and any permitted handoff. Before choosing an extra action, retain the resources needed for those duties. The budget in [Chapter XIII, §9.1](../inference/stopping.md#91-specify-the-delivery-minimum-initial-allocation-and-limits-on-additional-work) explicitly reserves an allowance for closure.

Near a deadline, compare using an accepted result, completing a necessary check, stopping new work, waiting for an imminent return, or deferring or handing off where permitted. Consider progress, arrival time, and actual receiving capacity. Once an external action is initiated, ending selection does not settle its effect. Confirm cancellation where possible, retain unknown effects and responsibility for checking them, and report changes already made. Use Sections 12–13 for execution and recovery.

### 14.6 Decide whether lack of progress calls for a change, a wait, or an ending

Repeated content, repeated states, persistent tool failures, or unmet preconditions signal a need to diagnose the cause. Information may already suffice, a source may lack coverage, arguments may be wrong, the environment may be temporarily unavailable, or the route may be incapable of solving the task.

Change source or query, repair a prerequisite, or replan when there is a specific reason it could work. Wait when a return is realistically expected. End with the achieved result when alternatives lack feasibility or incremental value. Limits on repetitions or time without progress constrain investment. State their values from project deadlines, costs, and operating evidence, what they return when reached, and actual completion status.

### 14.7 Include stopping in the policy

The policy can select stopping alongside other actions, or separate completion checks and budget rules can govern continuation. A learned policy can use an estimate of the value of continuing from each state. Explicit checks express mandatory requirements. The two can be combined.

Training histories must distinguish process termination from task success. Resource exhaustion, human interruption, unavailable tools, and successful completion supply different labels. Retrospective outcomes can train an inference-time judgment restricted to information available at the moment of choice.

Early stopping can leave obligations unmet. Late stopping adds costs and may create new errors or external changes. Compare both under the task's costs and constraints. Chapters V and XI cover training targets and feedback, and the modeling work designs training.

### 14.8 Return the valid result and actual process state

Deliver the result, completed scope, required evidence, external effects, pending operations, and remaining obligations. Use the agreed handling for complete, partial, paused, transferred, and currently infeasible outcomes.

Keep an accepted result separately from the latest attempt. If the latest operation fails, the earlier result may still be deliverable. Recheck it if the environment changed. [Chapter XIII](../inference/reuse.md) covers computed products. Preserve their relationship to actual interaction state. To resume or transfer, provide the goal, history, pending effects, versions, and remaining constraints. [Chapter XV](../deployment/sharing.md) determines which state can persist after stopping.

## 15. Select an approach using whole-interaction quality, cost, and evidence

**Does added interaction, dynamic selection, or sequential action improve delivery enough to justify its cost, under which conditions, and what should change if it falls short?**

### 15.1 Choose a competitive comparator for the actual gap

Consider direct completion, one extra observation, a fixed procedure, conditional branches, or an existing policy that can run under the relevant conditions. A local choice needs only candidates capable of distinguishing its contribution.

Identify which added capability plausibly explains a gain. Multiround queries may improve coverage or simply reach a better source. An agent may have a stronger base model or select tools more effectively. Longer planning may spend more computation or better distinguish action consequences. Compare complete approaches first if their information, tools, preparation, or budgets differ, and preserve these differences. To isolate the selector's effect, compare it under matched available conditions.

### 15.2 Evaluate final delivery and intermediate progress separately

Final outcomes reflect answer quality, achieved goals, feasibility, error consequences, and deadlines. Intermediate measures such as useful acquisition rate, argument correctness, state update quality, recovery, and stopping accuracy help locate limitations.

Substep success supports diagnosis. Evaluate joint constraints, consistency across objects, or long-term effects at the unit that owns them. For immature outcomes, record the stage actually observed. Check reliability across repeated runs and critical conditions. Stochastic tools, environments, and policies, source changes, task length, and rare returns can affect completion. Choose the conditions according to the intended adoption scope.

### 15.3 Assess evidence under real information boundaries and action consequences

To reconstruct a choice, restore the task, visible history, tools, allowed actions, and known results at that moment. Use later information for retrospective assessment and make it available to subsequent choices only when it actually arrived.

A logged trajectory records the actions of the policy that produced it. If each case involves a single decision and the comparison concerns the outcome of that decision alone, [Chapter XI, §7.6](../system/feedback.md#76-cover-states-the-learning-policy-will-actually-visit) gives the single-decision inverse-propensity estimator. If an earlier action changes which states or observations come next, the new policy may reach a later decision with a different probability. In stepwise importance sampling, the weight for a reward therefore is the product of the target-to-behavior action probability ratios from the first step through the step that produced the reward. Check coverage of the histories and actions the new policy would use.

Sequential doubly robust evaluation combines a model estimate of return with corrections for the discrepancies observed along each trajectory. Each correction accounts for the sequence of actions leading to it. Under the paper's assumptions, including adequate support, correct target-to-behavior probability ratios and an action-value estimate fitted independently of the evaluation trajectory, the estimator is unbiased. An accurate action-value estimate can reduce variance due to action sampling. Random transitions and rewards can still contribute variance. Where the logs lack coverage, comparison requires a model with independent support, new permitted interaction, or a narrower policy comparison. [Jiang and Li (2016, §§3–4)](https://proceedings.mlr.press/v48/jiang16.html).

Simulation can compare alternative consequences under controlled conditions. Match observation noise, tool semantics, failures, environmental changes, and delays to the intended task. If model predictions fill in missing outcomes, retain model error and the identification assumptions. Make a narrower decision when existing evidence supports that scope.

### 15.4 Count investment from preparation through closure

| Cost | Include | Conditions affecting the comparison |
|---|---|---|
| Development and preparation | Connecting sources, tool definitions, policy data, mechanism models, indexes, and initial state | Reuse frequency, existing capabilities, and updates |
| Next-step selection | Organizing state, retrieving candidates, inference, planning, and value estimation | Per-round complexity, interaction length, and work possible in advance |
| Information acquisition | Queries, measurements, trials, waiting, external responses, and processing | Information value, coverage, noise, arrival time, and shared sources |
| Execution | Fees, occupied resources, consumed trials, and external consequences included in the objective | Duration, recoverability, and options remaining afterward |
| State and context | History access, compression, encoding, storage, versioning, and maintenance across rounds | Task length, information turnover, and compatibility |
| Confirmation and recovery | Effect checks, diagnosis, retries, repairs, and replanning | Meaning of returns, failure branches, partial success, and unknown effects |
| Closure and handoff | Final checks, delivery preparation, pending work, and permitted transfer | Completion criteria, receiving capacity, and time remaining |

Mean cost and the slowest path answer different questions. Parallelism can reduce waiting while increasing calls, peak capacity, and wasted branches. Advance planning can save repeated computation or incur rework when returns change dependencies. Across concurrent requests, interaction length and external waits affect shared capacity. Assess individual benefit and overall allocation under the project objective. Engineering implements the service.

### 15.5 Change the component that accounts for the observed limitation

| Finding | Examine | Candidate revision |
|---|---|---|
| More information without better answers | Relevance, consumer use, and duplication | Change source or query, revise the consumer, or remove ineffective acquisition |
| Reasonable individual steps with frequent task failure | Long-term dependencies, missing state, consequences, and intermediate constraints | Retain history, add lookahead, or revise action size or plan |
| Normal tool return without the required effect | Relationship among acceptance, execution, effect, and completion | Confirm effects or revise arguments or return interpretation |
| Retries produce duplicate changes | Distinction between known failure and unknown effect | Check status first and use identifiable operations and recovery paths |
| Plans succeed in the model but deviate in reality | Mechanism coverage, observation noise, execution delays, and changing state | Shorten execution, obtain real feedback, revise the model, or restrict its range |
| Acquisition favors particular objects or outcomes | Selection, missing feedback, task weights, and coverage | Rebuild learning evidence, change acquisition objective, or obtain permitted observations |
| Requests answerable directly still trigger repeated queries | Direct completion path, stopping, and redundant prerequisites | Provide a direct response and stopping path or use a fixed or conditional procedure |
| The process ends before necessary conditions hold | Visibility of requirements and alignment of stopping with the whole goal | Add state and confirmation, revise continuation value or completion checks |
| Early success followed by degradation over time or across tasks | State ownership, stale memory, shared updates, and environmental change | Reset the affected state or revise adaptation scope and update frequency |

Locate the material limitation in data, selection, state, consequence prediction, execution, or stopping. A local input or interface change can resolve a local defect. Reconsider the whole approach when long-term consequences or evidence conditions change.

### 15.6 State where adoption is supported and what would change it

Specify the preferred approach, tasks, visible information, operating conditions, tools, budget, state, stopping rule, and evidence of benefit. Where a specialist procedure covers only some tasks, retain a valid route for the remainder.

Connect alternatives to concrete triggers such as source failure, longer delays, faster environmental changes, altered trial costs, inadequate state estimates, or a new capability that saves interactions. Conclude when the existing route meets requirements and added complexity has insufficient value. For an unresolved gap, name the fact or capability to establish and how each possible finding would change the choice.

## 16. Deliver the policy, state contract, and conditions for changing course

**What do modeling, input preparation, tool implementation, and validation need to know about the starting point, next choice, real feedback, and terminal state?**

### 16.1 State the decision and its grounds

Identify direct completion, one additional observation, conditional querying, experimentation or optimization, sequential action, or the selected combination. Relate it to the gap, evidence, and resources.

A local decision can cover one query, measurement, or stopping rule. A full design spans initial choice to termination and identifies reusable models, tools, solvers, and state. Distinguish supported choices from promising candidates. A candidate needs operating conditions and a plausible improvement mechanism. Adoption requires evidence about delivery quality and full cost within the claimed scope.

### 16.2 Specify the operations and selection interface

| Item | Specify |
|---|---|
| Task and horizon | Required result or external state, unit, deadline, and longer-term responsibility |
| Initial input | Visible instructions, observations, identities, history, capabilities, and resources |
| Permitted operations | Queries, measurements, trials, task actions, waiting, stopping, and handoff |
| Candidate generation | Fixed options, retrieval, parameter construction, or generation, with validity conditions |
| Selection basis | Visible signals, consequence estimates, values, constraints, and established mechanisms |
| Policy source | Rules, existing capabilities, planning, demonstrations, logs, simulation, or permitted new feedback |
| Execution scope | One step, short segment, or subprocedure, and when to observe again |
| Decision output | Next operation and arguments, waiting status, valid result, or reason for ending |

Chapters VIII–XI connect model candidates, reused capabilities, component interfaces, and learning. The appropriate technical and project teams implement the design. Reuse established interfaces with their versions and valid ranges.

### 16.3 Relate state, feedback, and consequences

Describe progress, known facts, unresolved explanations, initiated operations, remaining resources, and necessary history. Give each item its object, time, source, update condition, and use in selection and stopping.

Associate feedback with the original operation, parameters, execution outcome, actual effect, and time of access. Preserve the distinct meanings of query returns, measurements, user replies, model inferences, and simulations. Specify changes when feedback is incomplete, late, or conflicting.

Provide current-state updates and persistent capability updates separately. This chapter determines how an observation affects the current choice. [Chapter XV](../deployment/sharing.md) and the relevant learning work define how support data, statistics, and parameters affect future tasks.

### 16.4 Define continuation, recovery, and terminal conditions

For continuation, identify the missing result, actions that could improve it, and available resources. For recovery, classify the failure or unknown effect, what must be checked before repeating, and which outputs remain valid.

Define the result permitted at each ending, including goal achievement, sufficient quality, low remaining value, a resource or time limit, a temporary wait, no feasible path, or a changed task. Preserve the distinction between the end of a run and success. For handoff, confirm the recipient's actual capability, deadline, and delivery requirements under [Chapter XIV](../deployment/routing.md). Identify any specific new permission or scope decision needed, and retain already feasible routes.

### 16.5 Document comparators, adoption scope, and conditional alternatives

Choose runnable, competitive comparisons that answer the question, such as direct completion versus one observation, a fixed procedure versus a conditional policy, or an existing controller versus planning. Evidence should cover the full objective, requirements, critical conditions, and total costs. If records are sparse, the environment changes rapidly, or feedback is limited, bound adoption to supported objects and states. Identify the evidence needed for expansion.

Connect alternatives to their triggers. Specify how to finish if a source or tool fails, what to obtain if current information is insufficient, how to simplify if computational or action costs change, and when to shorten execution or increase feedback if actual consequences diverge from the model.

### 16.6 Hand off specific questions to the responsible technical work

An open question should affect the choice. Can the system observe the state in time? Does the return confirm the actual effect? Do logs cover alternative actions? Can a measurement distinguish consequential explanations? Over which actions is the consequence model reliable? Will the budget cover necessary confirmation?

For each question, give the evidence already available, the work responsible for obtaining what is missing, and the change under each finding. Reuse confirmed capabilities and interfaces. A complete design establishes **why the next step is justified, what it will reveal or change, how actual feedback revises the decision, how the value of continuing compares with its cost, what has been completed at termination, which effects still await confirmation, and who owns the remaining work.**

## References

### 1. State representations, effects of feedback, and sequential inference

- Howard, S. R., Ramdas, A., McAuliffe, J., & Sekhon, J. (2021). [Time-uniform, nonparametric, nonasymptotic confidence sequences](https://doi.org/10.1214/20-AOS1991). The Annals of Statistics 49(2):1055–1080.
- Jiang, N., & Li, L. (2016). [Doubly Robust Off-policy Value Evaluation for Reinforcement Learning](https://proceedings.mlr.press/v48/jiang16.html). ICML 2016, PMLR 48:652–661.
- Kaelbling, L. P., Littman, M. L., & Cassandra, A. R. (1998). [Planning and acting in partially observable stochastic domains](https://doi.org/10.1016/S0004-3702(98)00023-X). Artificial Intelligence 101(1–2):99–134.
- Littman, M. L., Sutton, R. S., & Singh, S. (2001). [Predictive Representations of State](https://proceedings.neurips.cc/paper_files/paper/2001/hash/1e4d36177d71bbb3558e43af9577d70e-Abstract.html). Advances in Neural Information Processing Systems 14 (NIPS 2001).
- Perdomo, J., Zrnic, T., Mendler-Dünner, C., & Hardt, M. (2020). [Performative Prediction](https://proceedings.mlr.press/v119/perdomo20a.html). ICML 2020, PMLR 119:7599–7609.

### 2. Observation acquisition, clarification, and adaptive selection

- Covert, I. C., Qiu, W., Lu, M., Kim, N. Y., White, N. J., & Lee, S.-I. (2023). [Learning to Maximize Mutual Information for Dynamic Feature Selection](https://proceedings.mlr.press/v202/covert23a.html). ICML 2023, PMLR 202:6424–6447.
- Frazier, P. I., Powell, W. B., & Dayanik, S. (2008). [A Knowledge-Gradient Policy for Sequential Information Collection](https://doi.org/10.1137/070693424). SIAM Journal on Control and Optimization 47(5):2410–2439.
- Golovin, D., & Krause, A. (2011). [Adaptive Submodularity: Theory and Applications in Active Learning and Stochastic Optimization](https://doi.org/10.1613/jair.3278). Journal of Artificial Intelligence Research 42:427–486.
- Ma, C., Tschiatschek, S., Palla, K., Hernández-Lobato, J. M., Nowozin, S., & Zhang, C. (2019). [EDDI: Efficient Dynamic Discovery of High-Value Information with Partial VAE](https://proceedings.mlr.press/v97/ma19c.html). ICML 2019, PMLR 97:4234–4243.
- Rao, S., & Daumé III, H. (2018). [Learning to Ask Good Questions: Ranking Clarification Questions using Neural Expected Value of Perfect Information](https://aclanthology.org/P18-1255/). ACL 2018, Long Papers:2737–2746.
- Testoni, A., & Fernández, R. (2024). [Asking the Right Question at the Right Time: Human and Model Uncertainty Guidance to Ask Clarification Questions](https://aclanthology.org/2024.eacl-long.16/). EACL 2024, Long Papers:258–275.

### 3. Adaptive experimental design and expensive optimization

- Chen, Y., Song, X., Lee, C., Wang, Z., Zhang, R., Dohan, D., Kawakami, K., Kochanski, G., Doucet, A., Ranzato, M., Perel, S., & de Freitas, N. (2022). [Towards Learning Universal Hyperparameter Optimizers with Transformers](https://papers.neurips.cc/paper_files/paper/2022/hash/cf6501108fced72ee5c47e2151c4e153-Abstract-Conference.html). Advances in Neural Information Processing Systems 35.
- Daulton, S., Balandat, M., & Bakshy, E. (2021). [Parallel Bayesian Optimization of Multiple Noisy Objectives with Expected Hypervolume Improvement](https://papers.nips.cc/paper/2021/hash/11704817e347269b7254e744b5e22dac-Abstract.html). Advances in Neural Information Processing Systems 34.
- Foster, A., Ivanova, D. R., Malik, I., & Rainforth, T. (2021). [Deep Adaptive Design: Amortizing Sequential Bayesian Experimental Design](https://proceedings.mlr.press/v139/foster21a.html). ICML 2021, PMLR 139:3384–3395.
- Gardner, J. R., Kusner, M. J., Xu, Z., Weinberger, K. Q., & Cunningham, J. P. (2014). [Bayesian Optimization with Inequality Constraints](https://proceedings.mlr.press/v32/gardner14.html). ICML 2014, PMLR 32(2):937–945.
- Hennig, P., & Schuler, C. J. (2012). [Entropy Search for Information-Efficient Global Optimization](https://www.jmlr.org/papers/v13/hennig12a.html). Journal of Machine Learning Research 13(57):1809–1837.
- Ivanova, D. R., Foster, A., Kleinegesse, S., Gutmann, M. U., & Rainforth, T. (2021). [Implicit Deep Adaptive Design: Policy-Based Experimental Design without Likelihoods](https://proceedings.neurips.cc/paper_files/paper/2021/hash/d811406316b669ad3d370d78b51b1d2e-Abstract.html). Advances in Neural Information Processing Systems 34.
- Kandasamy, K., Dasarathy, G., Schneider, J., & Póczos, B. (2017). [Multi-fidelity Bayesian Optimisation with Continuous Approximations](https://proceedings.mlr.press/v70/kandasamy17a.html). ICML 2017, PMLR 70:1799–1808.
- Snoek, J., Larochelle, H., & Adams, R. P. (2012). [Practical Bayesian Optimization of Machine Learning Algorithms](https://papers.neurips.cc/paper_files/paper/2012/hash/05311655a15b75fab86956663e1819cd-Abstract.html). Advances in Neural Information Processing Systems 25.
- Sui, Y., Gotovos, A., Burdick, J. W., & Krause, A. (2015). [Safe Exploration for Optimization with Gaussian Processes](https://proceedings.mlr.press/v37/sui15.html). ICML 2015, PMLR 37:997–1005.

### 4. Sequential action, model-based planning, and policy learning

- Achiam, J., Held, D., Tamar, A., & Abbeel, P. (2017). [Constrained Policy Optimization](https://proceedings.mlr.press/v70/achiam17a.html). ICML 2017, PMLR 70:22–31.
- Chen, L., Lu, K., Rajeswaran, A., Lee, K., Grover, A., Laskin, M., Abbeel, P., Srinivas, A., & Mordatch, I. (2021). [Decision Transformer: Reinforcement Learning via Sequence Modeling](https://proceedings.neurips.cc/paper_files/paper/2021/hash/7f489f642a0ddb10272b5c31057f0663-Abstract.html). Advances in Neural Information Processing Systems 34.
- Chi, C., Feng, S., Du, Y., Xu, Z., Cousineau, E., Burchfiel, B., & Song, S. (2023). [Diffusion Policy: Visuomotor Policy Learning via Action Diffusion](https://www.roboticsproceedings.org/rss19/p026.html). Robotics: Science and Systems XIX.
- Chua, K., Calandra, R., McAllister, R., & Levine, S. (2018). [Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models](https://proceedings.neurips.cc/paper_files/paper/2018/hash/3de568f8597b94bda53149c7d7f5958c-Abstract.html). Advances in Neural Information Processing Systems 31.
- Hafner, D., Pasukonis, J., Ba, J., & Lillicrap, T. (2025). [Mastering diverse control tasks through world models](https://www.nature.com/articles/s41586-025-08744-2). Nature 640:647–653.
- Hansen, N., Su, H., & Wang, X. (2024). [TD-MPC2: Scalable, Robust World Models for Continuous Control](https://proceedings.iclr.cc/paper_files/paper/2024/hash/cf73d57b6dcda32b293df7c2d5341f49-Abstract-Conference.html). ICLR 2024.
- Janner, M., Fu, J., Zhang, M., & Levine, S. (2019). [When to Trust Your Model: Model-Based Policy Optimization](https://proceedings.neurips.cc/paper/2019/hash/5faf461eff3099671ad63c6f3f094f7f-Abstract.html). Advances in Neural Information Processing Systems 32.
- Kumar, A., Zhou, A., Tucker, G., & Levine, S. (2020). [Conservative Q-Learning for Offline Reinforcement Learning](https://proceedings.neurips.cc/paper/2020/hash/0d2b2061826a5df3221116a5085a6052-Abstract.html). Advances in Neural Information Processing Systems 33.
- Li, L., Chu, W., Langford, J., & Schapire, R. E. (2010). [A Contextual-Bandit Approach to Personalized News Article Recommendation](https://www.schapire.net/papers/www10.pdf). WWW 2010.
- Mayne, D. Q., Rawlings, J. B., Rao, C. V., & Scokaert, P. O. M. (2000). [Constrained model predictive control: Stability and optimality](https://doi.org/10.1016/S0005-1098(99)00214-9). Automatica 36(6):789–814.
- Ross, S., Gordon, G., & Bagnell, D. (2011). [A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning](https://proceedings.mlr.press/v15/ross11a.html). AISTATS 2011, PMLR 15:627–635.
- Schrittwieser, J., Antonoglou, I., Hubert, T., Simonyan, K., Sifre, L., Schmitt, S., Guez, A., Lockhart, E., Hassabis, D., Graepel, T., Lillicrap, T., & Silver, D. (2020). [Mastering Atari, Go, chess and shogi by planning with a learned model](https://www.nature.com/articles/s41586-020-03051-4). Nature 588:604–609.
- Swaminathan, A., & Joachims, T. (2015). [Counterfactual Risk Minimization: Learning from Logged Bandit Feedback](https://proceedings.mlr.press/v37/swaminathan15.html). ICML 2015, PMLR 37:814–823.
- Wabersich, K. P., & Zeilinger, M. N. (2021). [A predictive safety filter for learning-based control of constrained nonlinear dynamical systems](https://doi.org/10.1016/j.automatica.2021.109597). Automatica 129:109597.

### 5. Agent planning and tool selection

- Ichter, B., Brohan, A., Chebotar, Y., Finn, C., Hausman, K., Herzog, A., Ho, D., Ibarz, J., Irpan, A., Jang, E., Julian, R., Kalashnikov, D., Levine, S., Lu, Y., Parada, C., Rao, K., Sermanet, P., Toshev, A. T., Vanhoucke, V., Xia, F., Xiao, T., Xu, P., Yan, M., Brown, N., Ahn, M., Cortes, O., Sievers, N., Tan, C., Xu, S., Reyes, D., Rettinghouse, J., Quiambao, J., Pastor, P., Luu, L., Lee, K.-H., Kuang, Y., Jesmonth, S., Joshi, N. J., Jeffrey, K., Jauregui Ruano, R., Hsu, J., Gopalakrishnan, K., David, B., Zeng, A., & Fu, C. K. (2023). [Do As I Can, Not As I Say: Grounding Language in Robotic Affordances](https://proceedings.mlr.press/v205/ichter23a.html). Proceedings of the 6th Conference on Robot Learning, PMLR 205:287–318.
- Liu, B., Jiang, Y., Zhang, X., Liu, Q., Zhang, S., Biswas, J., & Stone, P. (2023). [LLM+P: Empowering Large Language Models with Optimal Planning Proficiency](https://arxiv.org/abs/2304.11477). arXiv:2304.11477.
- Schick, T., Dwivedi-Yu, J., Dessì, R., Raileanu, R., Lomeli, M., Hambro, E., Zettlemoyer, L., Cancedda, N., & Scialom, T. (2023). [Toolformer: Language Models Can Teach Themselves to Use Tools](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d842425e4bf79ba039352da0f658a906-Abstract-Conference.html). Advances in Neural Information Processing Systems 36.
- Xu, B., Peng, Z., Lei, B., Mukherjee, S., Liu, Y., & Xu, D. (2023). [ReWOO: Decoupling Reasoning from Observations for Efficient Augmented Language Models](https://arxiv.org/abs/2305.18323). arXiv:2305.18323.
- Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023). [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629). ICLR 2023.

### 6. Execution, correction from feedback, and interaction evaluation

- Barres, V., Dong, H., Ray, S., Si, X., & Narasimhan, K. (2025). [τ²-Bench: Evaluating Conversational Agents in a Dual-Control Environment](https://arxiv.org/abs/2506.07982). arXiv:2506.07982.
- Lu, J., Holleis, T., Zhang, Y., Aumayer, B., Nan, F., Bai, H., Ma, S., Ma, S., Li, M., Yin, G., Wang, Z., & Pang, R. (2025). [ToolSandbox: A Stateful, Conversational, Interactive Evaluation Benchmark for LLM Tool Use Capabilities](https://aclanthology.org/2025.findings-naacl.65/). Findings of the Association for Computational Linguistics: NAACL 2025:1160–1183.
- Madaan, A., Tandon, N., Gupta, P., Hallinan, S., Gao, L., Wiegreffe, S., Alon, U., Dziri, N., Prabhumoye, S., Yang, Y., Gupta, S., Majumder, B. P., Hermann, K., Welleck, S., Yazdanbakhsh, A., & Clark, P. (2023). [Self-Refine: Iterative Refinement with Self-Feedback](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91edff07232fb1b55a505a9e9f6c0ff3-Abstract-Conference.html). Advances in Neural Information Processing Systems 36.
- Shinn, N., Cassano, F., Gopinath, A., Narasimhan, K., & Yao, S. (2023). [Reflexion: Language Agents with Verbal Reinforcement Learning](https://proceedings.neurips.cc/paper/2023/hash/1b44b878bb782e6954cd888628510e90-Abstract-Conference.html). Advances in Neural Information Processing Systems 36.
- Yang, J., Jimenez, C. E., Wettig, A., Lieret, K., Yao, S., Narasimhan, K., & Press, O. (2024). [SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering](https://proceedings.neurips.cc/paper_files/paper/2024/hash/5a7c947568c1b1328ccc5230172e1e7c-Abstract-Conference.html). Advances in Neural Information Processing Systems 37.
- Yao, S., Shinn, N., Razavi, P., & Narasimhan, K. (2025). [τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains](https://proceedings.iclr.cc/paper_files/paper/2025/file/1b126cc38b8638e07bef37e7b2bb72bf-Paper-Conference.pdf). ICLR 2025.
