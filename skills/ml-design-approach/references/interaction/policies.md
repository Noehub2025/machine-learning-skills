# Planning and policies

Chapter XVI · [§§1–4](history.md) · [§§5–7](information.md) · §§8–10 · [§§11–16](execution.md)

## 8. Select actions that change future states and outcomes

**Beyond the information it supplies, what will an action change? Can its value be assessed in one decision, or do later actions, observations, and outcomes matter?**

### 8.1 Define the decision by what the action changes

Identify its target, such as an external record, resource allocation, configuration, physical state, content shown to a user, or access to later information. Specify who confirms the outcome, when it becomes visible, and how long the effect lasts. The tool identifies an interface. The effect determines the decision problem.

Account for irreversible resource use, changes in feasible actions, and changes in what can be observed. A measurement that consumes time may eliminate later alternatives. Compare measuring and acting within the same deadline. The full choice includes proposal, feasibility checking, execution, feedback, and state update. When another party determines whether to act on a recommendation, record the recommendation and actual action separately and interpret the outcome accordingly. [Chapter X](../system/interfaces.md) and [Section 12](execution.md#12-execute-the-selected-action-and-confirm-its-effect) specify the interface.

### 8.2 Let dependence among consequences determine the horizon

| Consequence | Decision formulation | What to retain |
|---|---|---|
| The result can be evaluated independently, with negligible influence on later conditions | Compare expected outcome and cost in the current context | Context, options, outcome definition, and selection basis |
| The action occupies resources or changes the feasible set | Evaluate a sequence within the budget and remaining horizon | Resource changes, prerequisites, later opportunities, and termination |
| The action changes future states and rewards | Use planning, value estimates, or a sequential policy | Transitions, rewards or completion evidence, and continuation policy |
| The action changes future information | Account for direct return and value to later decisions | Observation model, uncertainty, and future consumers |
| Feedback arrives late | Choose the horizon by the action's real influence and handle feedback delay separately | Times of action, result formation, and access |

A single business decision can require prediction far into the future. A recurring service may still admit independent one-step decisions. Delay mainly affects the available feedback. Causal dependence among actions determines whether planning must model state evolution.

Define the endpoint for finite-horizon tasks, such as completion, deadline, resource exhaustion, or a terminal state. For ongoing processes, specify how returns and costs accumulate. Discounting and temporal weights should express the project's actual tradeoffs.

### 8.3 Consider contextual bandits when per-round outcomes express the objective

In a contextual bandit, the system observes a context and available actions, chooses one, and receives feedback for the chosen action. Context changes expected returns, and outcomes for unchosen actions are generally unavailable. The system uses accumulated feedback to improve subsequent choices. In the disjoint linear upper confidence bound (LinUCB) algorithm, action $a$ in context $x$ has score $\hat\theta_a^\top x+\alpha\sqrt{x^\top A_a^{-1}x}$. The first term estimates expected reward. The second reflects uncertainty and shrinks as relevant observations accumulate. The coefficient $\alpha$ controls exploration ([Li et al., 2010](https://www.schapire.net/papers/www10.pdf)).

Specify how round-level outcomes contribute to the overall goal, and which effects on future contexts, resources, and candidates are negligible. Include shared budgets and material state changes explicitly, or delimit the one-step approximation. If the objective is a single best recommendation after the trials, use [Section 7](information.md#7-choose-the-next-trial-through-adaptive-design-or-optimization)'s terminal recommendation criterion.

When known outcomes and formulas yield every action's loss, compare them directly or use supervised learning. Feedback only for selected actions calls for learning from logs or online interaction. A reliable action model can select directly. [Chapter VIII](../models/families.md) covers predictor choice. Online learning can allocate opportunities between immediate performance and exploration. With logs only, inspect context, available actions, selection mechanism, actual choice, and feedback. Counterfactual risk minimization uses propensities and considers estimation variance during policy learning. Coverage and reliable estimation determine the comparisons available ([Swaminathan & Joachims, 2015](https://proceedings.mlr.press/v37/swaminathan15.html)). See [Chapter XI, §7.6](../system/feedback.md#76-cover-states-the-learning-policy-will-actually-visit) for inverse propensity weighting and [Chapter XIV, §6.5](../deployment/routing.md#65-determine-what-historical-allocation-logs-actually-observed) for a worked example using effective sample size to assess weight concentration.

### 8.4 Value actions over the remaining process when long-term effects matter

Consider the initial choice together with what the system will do afterward. Estimate cumulative value under a specified continuation policy or use a mechanism model to plan future actions. Define the objective, state, action, feedback, and termination before interpreting long-term return.

Document the horizon and assumed continuation behavior of each value estimate. Near-term reward, probability of task completion, and cumulative return are different quantities. Changing the subsequent policy or allowable actions can invalidate an estimate. Preserve these conditions in the scoring interface.

Intermediate progress can guide learning or computation while final feedback is delayed. Connect subgoals, completion records, resource costs, and terminal outcomes to the final objective. Chapters V and XI cover construction and use of learning signals. [Section 4](history.md#4-maintain-the-history-state-and-uncertainty-needed-for-the-next-choice) supplies history and uncertainty when state is only partly observable. If identical readings conceal different pending actions, budgets, or environments, include these distinctions. Sections 5–7 address additional observations when needed.

### 8.5 Assign action selection to rules, solvers, policies, or planners

| Capability | Responsibility | Conditions and costs |
|---|---|---|
| Rules or a deterministic procedure | Select actions, known branches, and stopping under explicit conditions | Clear scope and maintainable branches. Provide a path for uncovered cases |
| Known mechanism and optimizer | Compute a next action or sequence from state, goal, and constraints | Valid model and constraints, timely observation updates, and affordable per-step solution |
| Existing controller or policy | Map state or history directly to action | Appropriate operating range and objective. Account for input shifts and uncovered states |
| Learned policy or value | Use demonstrations or rewards for fast selection or long-horizon evaluation | Suitable evidence and coverage. Assess construction cost and performance beyond training conditions |
| Model and policy together | Propose actions with a policy, compare consequences with a model, or retain a reliable component for part of the task | Compatible interfaces and sufficient gain to cover solving and maintenance |

Reuse capabilities that meet current requirements. Known rules or optimization can handle long-horizon decisions, as can learned policies. Available consequence models, feedback, deadlines, and existing assets determine the choice. Define decision authority in a combination. A policy may propose, a checker exclude infeasible actions, and a solver rank the remainder. A fixed controller can retain reliable duties while learning addresses a residual gap. Chapters IX and X cover validity and interfaces.

### 8.6 Account for both immediate benefit and information value

An action may advance the task and reveal environmental relationships. Exploration is valuable when someone can use the information in the remaining opportunities at acceptable cost. Its value falls near termination, if the decision is already clear, or if new knowledge cannot be used in time.

Exploration for future models and cases belongs to Chapters IV and VI. Charge exploration during this task against its own resources, time, and consequences. An action may serve both purposes when benefits and authorization are specified for each.

Randomizing among feasible candidates, choosing by uncertainty, and planning for later observations all support exploration. Identify the uncertainty an operation can reduce and the decision this would change. Lack of model knowledge, environmental randomness, and measurement noise respond differently to exploration. When information and physical or operational consequences interact, plan for both. Optimizing for the most likely current state offers a cheaper comparator. Planning for future information requires a supported observation model and more computation. Use Sections 5–7 to value additional information and Section 9 to model how an action changes the environment.

### 8.7 Enforce each constraint at the level it governs

Separate action legality, resource limits across the trajectory, outcome risk, and conditions that must always hold. Check preconditions and permissions during generation or before execution. Update cross-step budgets in state. Evaluate risk using an appropriate consequence model and definition.

Expected cumulative cost, probability of exceeding a threshold, and feasibility at every step impose different requirements. Constrained Policy Optimization targets a bound on expected discounted cumulative cost in a constrained Markov decision process, for example $\mathbb E_\pi[\sum_t\gamma^t c(s_t,a_t)]\le d$. The authors establish near-satisfaction of the constraint at each iteration under their assumptions. Individual trajectories may exceed $d$. A requirement at every step needs corresponding restrictions in generation, planning, or execution ([Achiam et al., 2017](https://proceedings.mlr.press/v70/achiam17a.html)).

A reliable constraint mechanism may check and correct proposed actions. Log the executed action and reason for correction. Interpret resulting supervision in terms of what actually happened. Frequent corrections suggest that the policy depends on infeasible proposals or the interface misrepresents constraints. If a required action lacks prerequisites, include permitted waiting, additional observation, recovery, handoff, and termination as real options with defined state changes, delays, and completion evidence.

### 8.8 Assess the entire course of action

Examine what the policy could observe, what it chose, whether execution produced the intended effect, whether feedback arrived in time for the next step, and whether the final objective and constraints were met. Single-action prediction and whole-task completion help diagnose different failures. Adoption depends on the promised deliverable.

Compare competitive rules, solvers, and existing policies with alternatives that address an identified limitation. For a local change, compare its interface. For sequential completion, retain real timing and state propagation. Keep a simple procedure when immediate choices suffice. Add long-term evaluation when future effects dominate losses, history or observation when state is ambiguous, and a revised candidate interface when preconditions repeatedly fail. Obtain permitted data or mechanisms for unsupported consequences. Specify action scope, horizon, feedback, constraints, and conditions for continuing.

## 9. Plan subsequent actions with known or learned mechanisms

**Can the available mechanism compare actions before execution? What must it predict, how far should planning extend, and when should actual observations revise the plan?**

### 9.1 Identify the consequences needed to compare actions

Plan when several actions are feasible now and their later effects merit comparison. Identify needed predictions, which might include next state, available observations, immediate benefit, resource use, duration, later feasibility, and completion. A next-input predictor alone cannot rank actions without a goal and constraints.

Use explicit rules, equations, process models, simulators, learned dynamics, or a combination. Specify each component's inputs, outputs, validity, and unknowns. Reuse reliable calculations and learn unknown or erroneous relationships. Start from current observed state or, under partial observability, the history, state estimate, or hypotheses in [Section 4](history.md#4-maintain-the-history-state-and-uncertainty-needed-for-the-next-choice). If feedback is delayed, include pending actions and known state changes since the last return.

### 9.2 Choose a mechanism interface sufficient for the decision

| Mechanism | How it compares actions | Conditions and limitations |
|---|---|---|
| Deterministic rules or symbolic transitions | Expand reachable states using preconditions and effects and check goals | Rules must match actual execution and the instance must satisfy their assumptions |
| Known numerical dynamics or process model | Predict state, cost, and constraints for optimization or control | Parameters and state available, with acceptable error bounds |
| Executable simulator | Test candidate trajectories and outcomes under controlled conditions | Actions, observations, and feedback correspond to reality at affordable cost |
| Learned explicit state or observation model | Predict post-action states and observations from records | Support in relevant state–action regions and a defined treatment of model error |
| Task-oriented latent model | Predict rewards, values, or consequences in an internal representation | Retain decision-relevant distinctions and expose the needed objective and constraint information |

Expected predictions can suffice for a mean objective. Tail losses, success probabilities, and constraint violations may require distributions or bounds. Align model outputs with the quantities in [Chapter I](../formulation/targets.md). State how observations establish symbolic facts, how numerical models obtain parameters and state, or how a latent model encodes real inputs. These dependencies define the conditions under which planning can run.

### 9.3 Connect plans to feedback through receding-horizon control

Model predictive control (MPC) solves a finite-horizon problem from current state, executes the first action, and solves again from the next observed state. This allows feedback to revise the plan and gives explicit state and input constraints a computational role ([Mayne et al., 2000](https://doi.org/10.1016/S0005-1098(99)00214-9)). A typical deterministic problem is

$$
\min_{u_{0:H-1}}\sum_{k=0}^{H-1}\ell(x_k,u_k)+V_f(x_H),
\qquad x_{k+1}=f(x_k,u_k),\quad x_k\in\mathcal X,\quad u_k\in\mathcal U,
$$

with current state $x_0$, horizon $H$, stage cost $\ell$, and terminal cost $V_f$. Execute $u_0$ before updating the state.

Choose planning horizon, execution length, and observation frequency separately. A long plan can execute one step or a short action block. Stable conditions may permit longer blocks. Longer execution delays reaction to changes. Frequent replanning adds measurement, communication, and solving costs.

Return a feasible action before its deadline. The remainder of the last plan may initialize the next solve after a validity check. If computation is unfinished, use a specified feasible action, still-valid controller, or permitted alternative. [Chapter XIII](../inference/reuse.md) addresses this allocation. For consequences beyond the horizon, supply a terminal value, continuation policy, or supported boundary condition. Check whether a short plan repeatedly postpones costs beyond its horizon.

### 9.4 Learn a task model when explicit simulation is costly

A decision that depends on only part of a complex observation may use a learned internal model. MuZero's recurrent model supports prediction of reward, policy, and value for tree search ([Schrittwieser et al., 2020](https://www.nature.com/articles/s41586-020-03051-4)). TD-MPC2 combines an implicit world model with local trajectory optimization for continuous control ([Hansen et al., 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/cf73d57b6dcda32b293df7c2d5341f49-Abstract-Conference.html)). Both reduce dependence on complete observation reconstruction, provided internal state and evaluation retain what the task requires.

Check reward, action effects, constraints, duration, and available observations separately. A latent model can rank rewards while an independent state or deterministic check enforces an external constraint. A large language model (LLM) can propose possible states, plans, and action interpretations. Validate consequential proposals against a mechanism, tool feedback, or an executable check. Direct use as an environment model requires evidence for the relevant state–action relationships and a supported planning range. [Section 11](execution.md#11-let-an-agent-select-tools-and-actions-from-observations) covers language-based action selection.

### 9.5 Compare trajectories according to the source of uncertainty

For stochastic outcomes, compare sampled trajectories, expectations, or a specified risk measure. For uncertainty in the model itself, consider competing mechanisms, parameter distributions, or verified error bounds. These affect execution and the informational value of another observation differently.

Probabilistic Ensembles with Trajectory Sampling (PETS) propagate uncertainty using probabilistic dynamics models and trajectory sampling ([Chua et al., 2018](https://proceedings.neurips.cc/paper_files/paper/2018/hash/3de568f8597b94bda53149c7d7f5958c-Abstract.html)). Account for model construction, ensemble predictions, and samples. Check whether estimated uncertainty reflects actual differences in consequences within the intended range.

Mean return, poorer cases, quantiles, and violation probabilities express different objectives. Retain the supported precision and range of the distribution. When adding samples, models, or simulations, assess which action decision improves relative to its computational cost. A fixed sequence and a plan that branches on future observations differ in expressiveness and cost. Only branch on feedback the system can receive in time. Use [Chapter XIII](../inference/reuse.md) to compare the full computational costs of the candidate plans.

### 9.6 Match planning depth and action granularity to model validity

Longer rollouts expose delayed consequences but propagate errors into unfamiliar states. Check local predictions and action rankings, then extend the horizon to see whether extra work improves executed choices. If the planner repeatedly seeks weakly supported regions, improve evidence there or restrict use.

A short-horizon state model, longer-horizon value estimate, and reliable continuation policy can complement each other if their objectives, states, and horizons agree. Low-level actions provide fine control. Higher-level skills or subprocedures reduce branching and reuse capabilities. Specify initiation, intermediate visibility, interruption authority, duration, and return state for each. Preserve resource and ordering dependencies between skills.

If state or model validity expires during solving, compare shorter planning, event-triggered observations, reusable approximate policies, and faster solvers according to the actual cost of stale decisions.

### 9.7 Check that the proposed action leaves a feasible continuation

An action may be acceptable to submit yet leave no feasible way to finish. A continuation sequence, terminal region, or backup controller can establish how an action leaves the resource, state, and completion conditions attainable.

Under explicit state and input constraints, a predictive filter can check and correct proposed actions. [Wabersich and Zeilinger (2021)](https://doi.org/10.1016/j.automatica.2021.109597) use data-driven dynamics, uncertainty that depends on both state and control input, and an MPC formulation. Verify requirements for state estimation, model-error bounds, constraints, recoverability, and solver feasibility. Delimit guarantees accordingly. Reuse checks an established solver or execution platform can enforce.

After a correction, infeasible solve, or deviation during execution, pass the actual action and state to the next decision. Identify a feasible starting state and recovery goal. Retain valid plan segments and solve again for the rest. [Section 13](execution.md#13-revise-plans-and-recover-progress-from-feedback) covers recovery and confirmation.

### 9.8 Judge planning by action quality and total cost

Check whether the model ranks relevant consequences, detects critical constraint violations, reaches the goal in receding-horizon execution, and changes the next choice when expected feedback arrives. Average one-step prediction error can diagnose failures but may miss errors at consequential actions, boundaries, and long horizons.

Count state acquisition, candidate generation, rollouts, constrained solving, observation updates, and replanning. Compare a fast existing policy, a myopic choice, or selected horizon and model variants as relevant. Preserve model and horizon when comparing future consequences creates the gain. Simplify search while retaining feedback if timely correction explains the gain. Improve coverage or restrict use in unsupported regions. If solving outlasts state validity, adjust granularity and execution length.

Deliver the model inputs and consequence interface, planning objective, constraints, horizon, execution segment, observation points, validity range, and feasible continuation after failure.

## 10. Build policies from demonstrations, logs, and interaction

**Which decision capability needs to be learned, what improvement does the evidence support, and how can demonstrations, logged consequences, simulation, or new interaction produce a policy that works with real feedback?**

### 10.1 Identify the capability to learn

| Gap | Quantity to learn | Use at runtime |
|---|---|---|
| Select an action quickly in a known situation | Action, action distribution, or conditional policy | Propose an action and perform necessary feasibility checks |
| Compare long-term effects | Action value, state value, or a quantity related to completion | Score candidates or evaluate the distant future for a planner |
| Predict unexecuted consequences | Transitions, observations, rewards, durations, or constraints | Inform planning, simulation, or candidate checks |
| Apply existing capabilities to new requirements | Specialized readout, local correction, adaptation module, or task condition | Represent differences in goals using a reliable shared capability |
| Reuse higher-level behavior | Conditional skill, action sequence, or terminable subpolicy | Join a longer process through explicit initiation and completion conditions |

Choose the quantity from delivery and runtime requirements, then assess what the data can teach. One trajectory can supervise imitation, outcome prediction, or dynamics, with different information, error, and deployment costs. [Chapter I](../formulation/targets.md) defines learning targets, and Chapters VIII–IX address model choice and reuse. Keep reliable rules, controllers, and solvers fixed when learning only needs to propose candidates, correct a local bias, or estimate an expensive value. A deployed policy with fixed parameters can change its actions as history and feedback change.

### 10.2 Start from reliable demonstrations and cover states the learner reaches

Experts, existing policies, solvers, or successful tool procedures can demonstrate actions. Check compatibility of goals, actions, visible information, and execution limits before imitating full actions, local choices, preferences, or corrections. If the teacher used privileged information, provide a deployment-time substitute or learn only what current observations support.

Behavioral cloning can supply an initial policy, but its own actions may take it into states absent from demonstrations. Dataset Aggregation (DAgger) gathers expert labels at states reached during learner rollouts. Ross et al. distinguish two bounds. With per-step imitation loss $\varepsilon$ under expert-visited states and bounded task costs, the excess expected task cost of behavioral cloning can scale as $T^2\varepsilon$ over horizon $T$. If a policy instead achieves loss $\varepsilon$ under its own state distribution, the corresponding excess cost is at most $uT\varepsilon$, where $u$ bounds the increase in expert cost-to-go from a single deviation. DAgger provides guarantees for obtaining a policy with low on-policy loss under its stated learning and sampling assumptions. At $\varepsilon=1\%$ and $T=100$, the leading expressions $T^2\varepsilon$ and $T\varepsilon$ equal 100 and 1. A linear excess-cost interpretation requires bounded $u$ independent of $T$. These numbers illustrate scaling, not measured errors or a guaranteed performance ratio. [Ross et al. (2011), Theorems 2.1–3.4](https://proceedings.mlr.press/v15/ross11a/ross11a.pdf).

Diagnose mismatched goals, missing states, infeasible actions, or insufficient visible information. Obtain expert judgments in uncovered states, compare actions by real or credible simulated outcomes, or retain existing recovery rules. [Chapter VI](../data/allocation.md) covers allocating demonstrations. Improvement beyond imitation needs additional grounds, such as better information, planning, executable outcome evaluation, complementary demonstrations, or permitted interaction. Compare that mechanism and its data and computation costs with simply reusing the demonstrated behavior.

### 10.3 Determine which consequences existing logs can support

Associate the visible situation or history at decision time with available actions, actual action, subsequent observations, reward, and termination. Record modifications by other components, interruptions, and delayed outcomes. Attribute environmental effects to executed actions.

Comparisons with unchosen actions need coverage, a known or defensible selection mechanism, and identification assumptions. If the logs omit variables affecting both action and outcome, or the proposed policy frequently visits unsupported states, identify the gap. Restrict use, act conservatively, collect data, or introduce a credible mechanism. [Chapter V](../data/supervision.md) covers supervision.

Offline reinforcement learning builds policies from existing trajectories, but a new policy changes the distribution of states and actions. Conservative Q-Learning (CQL) addresses overestimation of unsupported choices through conservative value estimates. Its guarantees and practical performance depend on their assumptions. Check the target behavior's required coverage and state inputs ([Kumar et al., 2020](https://proceedings.neurips.cc/paper/2020/hash/0d2b2061826a5df3221116a5085a6052-Abstract.html)).

Use the contextual bandit or related logged-feedback formulation in Section 8 for one-step consequences. For cross-step effects retain sequences, actual state evolution, and continuation-policy dependence. Offline learning can produce a deployment candidate. Validation determines which changes and outcomes the evidence supports.

### 10.4 Choose direct policies, value-based selection, or conditional trajectory generation

A direct policy maps state, history, and goal to an action for low-cost responses. A value model ranks comparable candidates while summarizing future returns. They can be combined or supply representations and evaluations to the planner in Section 9.

Decision Transformer generates actions using sequence modeling conditioned on desired return-to-go, past states, and actions ([Chen et al., 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/7f489f642a0ddb10272b5c31057f0663-Abstract.html)). Check training coverage of target returns, history lengths, and action forms, and define how to provide and update conditioning at runtime. A requested return must be achievable under the task and supported by data.

Diffusion Policy uses conditional diffusion to model action distributions and receding-horizon execution to incorporate current observations when selecting the next action segment. It can represent multiple valid action modes at the cost of generation steps and an action-sequence interface ([Chi et al., 2023](https://www.roboticsproceedings.org/rss19/p026.html)). For any model, specify how many actions to submit, where to observe again, and how outcomes reach the policy. Longer blocks save calls, while shorter execution segments respond sooner to feedback.

### 10.5 Use models to support learning while retaining real experience

A learned environment model can supply candidate futures during policy training. Model-Based Policy Optimization (MBPO) generates short model rollouts from real recorded states, balancing the usefulness of synthetic experience against model bias. Model use during training leaves runtime planning as a separate choice ([Janner et al., 2019](https://proceedings.neurips.cc/paper/2019/hash/5faf461eff3099671ad63c6f3f094f7f-Abstract.html)).

DreamerV3 trains an actor and critic on latent trajectories imagined by a world model learned from real experience. Check that the model represents relevant history, action effects, rewards, and termination for the task ([Hafner et al., 2025](https://www.nature.com/articles/s41586-025-08744-2)).

Record model-generated trajectories as consequences inferred from existing data and mechanisms. Record new external observations separately. Improving an unknown real relationship needs informative real feedback. Simulations may reduce cost or broaden coverage of supported variation. Diagnose simulation error and missing real evidence separately. Training-data generation, deployment planning, and action checking may require different interfaces and levels of accuracy. Preserve each supported use and obtain evidence for the others. [Chapter XI](../system/learning.md) covers joint learning of models and policies.

### 10.6 Specify when the benefits of new interaction will accrue

New interactions can supply missing states, actions, and outcomes for a policy or model. Decide whether they serve current completion, future tasks, or both. Include exploration costs, outcome delay, permitted changes, and remaining opportunities.

Start from a reliable policy or demonstration and explore within permitted bounds, or compare candidates in a credible simulator before testing the remaining uncertainty in the real setting. Record selection conditions when behavior changes so later observations remain interpretable.

State updates can change actions under a fixed policy. Parameter updates need a learning signal, computation, and acceptance conditions. [Chapter XV](../deployment/sharing.md) discusses scope, versioning, and reuse. Preserve pending and unobserved outcomes when feedback is delayed or selective. Intermediate success, tool responses, and terminal completion support different targets. Specify whether learning affects a later step of this interaction or a future deployment.

### 10.7 Cover the closed loop in learning and comparison

The policy must work in the states and observations its actions create. Retain visible inputs, candidates, prerequisites, feedback timing, reset conditions, and the actual next state. Matching expert actions on recorded states measures imitation, while full trajectories test behavior under the learner's choices.

Simulators extend comparison when actions, observations, randomness, delays, and termination correspond to deployment. Record privileges such as arbitrary resets, full state, or costless trial and error that are available during construction. Use these differences to define transfer checks. Logged comparisons depend on coverage and identification. Real interaction obtains outcomes for new actions at their real execution cost. Specify policies to distinguish, available evidence, and feedback mechanisms.

If overall results improve but critical states repeatedly fail, inspect recovery examples, constraints, and history. If good predictions yield bad actions, check the objective and how the planner uses predictions. If immediate returns improve while completion worsens, revisit the horizon and goal.

### 10.8 Select a learning approach by improvement and full investment

Count demonstrations, trajectory preparation, real interactions, simulation, model development, policy training, execution, planning, feedback processing, and version maintenance. A direct policy shifts costs toward development. Model-based planning may pay more at each decision. Compare at actual reuse frequency and deadlines.

Use a competitive existing policy or solver as a reference. Reuse demonstrations when they establish usable behavior and supplement missing states. Consider offline improvement when logs support comparisons, planning or model-assisted learning when consequences are predictable, and new exploration when it can fill a consequential evidence gap. State the objective, horizon, learned quantity, data and feedback, executable range, capabilities to preserve, and full cost. Identify what evidence would need to expand for new tasks, actions, or environments. Detailed training and updates belong to the modeling work.
