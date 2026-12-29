# Teachers, generated data and evidence for the target

Chapter I · [§§1–6](targets.md) · §§7–11

Use this part to assess a teacher or to obtain labels from large language models (LLMs).

## 7. Use teachers to acquire and improve capabilities

Treat a teacher as a design resource when the proposal can specify what information it supplies, why that information matters, and how the student will use it.

### 7.1 Select a use for the information the teacher provides

Choose the teacher output by the judgment the student must make. A final answer or hard pseudo-label is inexpensive to store and records the result the teacher chose. If the student must distinguish plausible alternatives, aligned probabilities can convey their relative support. A ranking supplies an order. A decision that depends on the size of a benefit also needs a meaningful scale. For imitation, the teacher's chosen actions must cover the states the student will visit. For choosing among actions by their expected consequences, values or continuation costs provide a richer target, cost more to obtain, and depend on what policy follows each action.

A teacher can also supply an intermediate target. Select the representation or structure the student needs and specify how it corresponds to the student's output. With a search trace, decide whether to learn an initial solution, candidate proposal, priority, heuristic, or complete solution before retaining trajectory data. Distillation can transfer predictions from an ensemble to a deployable student ([Hinton et al., 2015](https://arxiv.org/abs/1503.02531)). FitNets also provides intermediate guidance ([Romero et al., 2015](https://arxiv.org/abs/1412.6550)). Once the target is defined, [Chapter V, §7.2](../data/supervision.md#72-choose-teacher-outputs-for-the-distinction-the-student-must-learn) establishes what the teacher output can substantiate as a label. For a student that must reproduce a capability independently, [Chapter VII, §9.2](../data/transfer.md#92-choose-what-to-transfer-from-the-capability-gap) compares what to transfer.

### 7.2 Distinguish related uses of teacher outputs

- **Distillation** transfers predictions, representations, or behavior from an existing model or procedure to another model.
- **Pseudo-labeling** uses a model's predictions as labels for unlabeled inputs.
- **Self-training** uses an existing model to generate new supervision and updates the model from it, possibly over several rounds.
- **Behavioral imitation** learns how a reference policy selects actions.
- **Weak supervision** uses noisy, incomplete, or indirect sources of supervision.

One design may employ several of these methods. A teacher can also come from earlier student versions or averaged parameters. Mean Teacher uses a moving average of model weights to produce a training reference ([Tarvainen & Valpola, 2017](https://arxiv.org/abs/1703.01780)). Treat it as guidance derived from training and retain an independent basis for judging quality.

### 7.3 Select a teacher for the task

Examine five conditions.

1. **Objective alignment.** What quality does the teacher optimize or reflect?
2. **Inputs and information.** What information does it use, and which parts will be available to the deployed student?
3. **Coverage and reliability.** For which objects, conditions, and difficulty levels can its outputs be trusted?
4. **Available signals.** Can it provide answers, distributions, values, process feedback, or internal representations?
5. **Acquisition and update costs.** What resources do generation, filtering, checking, and regeneration require?

Several teachers may be complementary. Account for their specialties and correlated errors. Agreement among sources that copy one another reflects shared origin. Independent results, additional measurements, and executable checks offer different evidence. Filtering can raise label quality while reducing training coverage. Decide how to address difficult cases that the filter removes.

### 7.4 Distinguish capability transfer from improvement in quality

Under the same information, environment, and execution procedure, exact imitation of a fixed policy yields the same expected task result. With finite data, a student's architecture, regularization, data coverage, and other supervision can change how it generalizes. For a proposed quality gain, identify the source.

- Additional observed outcomes or more targeted data.
- Complementary capabilities of several teachers.
- A model or learning procedure better suited to the task.
- Filtering and correction of teacher errors.
- Richer information about action values.
- Improved targets from search or solving.
- Actual task feedback or interaction.
- A stronger reference that continues to improve.

Noisy Student combined teacher pseudo-labels, additional unlabeled inputs, noise during student training, and iterative updating. It demonstrated student performance above the initial teacher under that arrangement ([Xie et al., 2020](https://arxiv.org/abs/1911.04252)). Attribute the result to the studied combination when considering transfer.

### 7.5 Identify the scope for improving on a reliable solver

**The solver is globally optimal for the same information, objective, constraints, and problem model.** Learning may improve time, memory, deployment cost, or another newly specified objective.

**The solver gives an effective approximation under a finite budget.** Learning may improve initial solutions, candidates, search order, or value estimates and yield a better solution within the deadline.

**The solver optimizes the formulated mathematical problem, but the formulation differs from the real task.** Improve input estimates, problem formulation, environment model, or objective to align results with actual use.

Report the original solver, standalone student, and combined system separately. Specify offline investment and the online budget.

### 7.6 Use additional information available during training

Complete states, future outcomes, additional measurements, and expensive computation can supply richer or more accurate training supervision. Generalized distillation connects teacher learning and privileged information available during training ([Lopez-Paz et al., 2016](https://arxiv.org/abs/1511.03643)). Translate that information into a judgment supported by the deployment inputs.

Suppose the deployed system must select

$$
a^\star(x)=\arg\min_a \mathbb E[L(a,Y)\mid X=x].
$$

Once $Y$ is known, the best action in hindsight is

$$
a_{\mathrm{after}}(Y)=\arg\min_a L(a,Y).
$$

With unconstrained outputs and the requisite finite moments, fitting these hindsight-optimal actions by squared error targets their conditional mean $\mathbb E[a_{\mathrm{after}}(Y)\mid X=x]$. In general this differs from $a^\star(x)$. Check the connection using the actual task loss.

Consider ordering quantity $a$ against demand $Y$. Each excess unit costs $c_o$ and each unit short costs $c_u$. The best quantity in hindsight is $a_{\mathrm{after}}(Y)=Y$. Squared-error fitting targets $\mathbb E[Y\mid x]$. The optimal order at decision time is a conditional demand quantile at level $c_u/(c_u+c_o)$. The mean is optimal only if it is such a quantile. A high shortage cost relative to excess-stock cost pushes the target toward an upper quantile. Where that quantile exceeds the mean, ordering the mean systematically orders too little. For discrete actions, an average of hindsight-optimal actions may not even be executable.

Privileged information can instead supply candidate losses, continuation costs, or action comparisons for learning under the information available at decision time. If using hindsight action labels directly, explain how their aggregation and training loss correspond to the deployment objective.

## 8. Produce labeled training data with LLMs and agents

Which supervision is worth producing with an LLM or agent? How should production work, and how can the student acquire a capability from the information and computation available to its teacher? Choose the source of training inputs, the basis for labels, and the form of the learning signal separately.

| Choice | Main options | What it determines |
|---|---|---|
| Source of inputs | Real unlabeled inputs, existing material, rewritten or extended seed tasks, new inputs generated to specification, or states reached through interaction. | Which objects, conditions, and difficulties the student can encounter. |
| Basis for labels | Teacher judgments, traceable sources, known outcomes, rules and solvers, tool execution, environmental feedback, or human verification. | Which claims about label correctness the evidence supports. |
| Learning signal | Final answers, attributes, structures, intermediate results, actions, trajectories, scores, preferences, process judgments, or corrections. | The specific capability the student learns. |

These decisions can be combined. A teacher can annotate a real input with evidence from reference material. Actual execution can supply the outcome for a generated task. An agent trajectory can provide action examples, process judgments, or an extracted final answer. If suitable inputs already exist and only their labels are missing, use [Chapter V, §7.3](../data/supervision.md#73-obtain-language-model-annotations-for-real-inputs). If the missing resource is the inputs or scenarios themselves, use [Chapter IV, §11.5](../data/sources.md#115-use-language-models-and-agents-to-construct-inputs-and-scenarios-from-sources) to design their construction.

### 8.1 Define the student's need before choosing what the teacher produces

Start with a specific capability gap. The student may need final labels for a type of input, coverage of particular classes, conditions, or difficult patterns, missing intermediate information, judgments that discriminate among candidates, tool use, planning or recovery behavior, an answer or decision better than the current reference, or a solution expressed in a form it can learn more easily. The teacher can produce several artifacts for one input. Their intended uses determine which belong in training.

| Student target | Supervision to construct | Conditions to retain |
|---|---|---|
| Final answer or outcome | Target output, several acceptable references, or labels for some attributes. | Input conditions, acceptance criteria, established and unknown parts. |
| Intermediate structure or quantity | Attributes, relations, structures, parameters, programs, or constraints. | Definition, evidence, and correspondence to preceding and subsequent stages. |
| Action or tool-use policy | Actions given the state, tool selections, arguments, and corrective behavior. | Information visible at the time, permitted actions, tool returns, and subsequent outcomes. |
| Candidate evaluation | Correctness labels, component scores, preferences, costs, or benefits. | Candidate source, criteria, scale, and evaluation conditions. |
| Process evaluation | Step validity, error location, or likelihood of eventual completion. | Step context, verified properties, and final outcome. |
| Correction | Original error, observable feedback, and revised output or behavior. | How the error was detected, the grounds for correction, and quality after revision. |

Compare supervision forms on the same inputs. Concise answers, worked solutions, explanations supported by evidence, and trajectories with checks and corrections place different demands on the student. Choose from their effects on final performance, additional length, and learning cost.

### 8.2 Label real inputs when they already provide adequate coverage

If real inputs represent the target objects, conditions, and distribution and the main gap is labels, a large language model can supply annotations. Possible products include classes, attributes, entities, relationships, structured fields, relevance judgments, and quality assessments of existing outputs. [Ding et al. (2023)](https://aclanthology.org/2023.acl-long.626/) studied LLM annotation for training specialized models.

1. **Define the annotation criteria.** Specify the target, label boundaries, compatible labels, and how to record unknown or indeterminate cases.
2. **Give the teacher the evidence it needs.** Supply instructions, a few verified examples, background material, or access to permitted sources.
3. **Specify the return.** Request a label alone or a label with evidence and a distinction between confirmed and unverified parts.
4. **Diagnose annotation errors.** Instructions and structural checks can correct output conventions. References or tools can address factual and computational errors. Change teachers when the limitation is capability.
5. **Concentrate expensive work.** Use a lighter procedure on routine cases and more thorough checks for ambiguous, conflicting, or high-value cases.

This preserves the real input distribution and reduces per-example human annotation, while incurring teacher inference, source acquisition, checking, and rework. Assess coverage as well as label quality. If only easy inputs receive good labels, try targeted sources, prompts, teachers, or human review on difficult inputs before deciding the proportions to use.

A teacher can also act as a weak supervision source. Different prompts can produce label suggestions or abstentions that a system combines. [Smith et al. (2022)](https://arxiv.org/abs/2205.02318) used prompted language models as labeling functions, combined their weak supervision, and trained a final classifier.

### 8.3 Generate tasks, inputs, and labels when input coverage is insufficient

When the inputs themselves are missing, one option is to generate new cases from a task specification, seed examples, source material, or target conditions and then obtain labels. Options include new combinations of conditions, changes in expression or information organization, cases at a chosen difficulty or requiring a particular skill, similar inputs with different correct answers, boundary cases, ambiguity or insufficient information, and new tasks aimed at a capability gap revealed by student errors. Specify the variation to introduce and why it belongs in the target task.

Assess inputs and answers separately. For each input, check task relevance, presence of necessary conditions, whether its difficulty comes from the intended capability, whether it extends coverage, and whether generation artifacts or clues offer a shortcut. For each answer, check support from the input and stated conditions, satisfaction of task requirements, which parts have evidence, and which still require solving or verification.

Determine how each rewrite or transformation affects the label. A change confined to irrelevant wording can retain the original label. A change in task conditions requires a new label. If the label change follows a known relationship, use that relationship to generate paired examples. Targeted generation can expand coverage, provided the design controls the input distribution, duplication, difficulty, and label reliability.

### 8.4 Strengthen label evidence with sources, known results, and tools

External resources can extend what a teacher can label. Choose them according to the evidential gap.

#### Derive labels from source material

A teacher can read, retrieve, and link source material, identify the passage supporting a label, and turn it into structured supervision. This suits facts that already exist but are difficult to find, associate, or express. Retain source, applicable time, object correspondence, and evidence location where needed. The teacher organizes and interprets material. Evidence must establish that the material concerns the intended event and object.

For observed-outcome labels, let the teacher locate, link, and structure observations. Obtain missing real outcomes from later observation or experiment. Simulation under explicit assumptions can supply an alternative source of modeled outcomes.

#### Use a known result to supply a missing process

Given a correct final answer, a teacher can produce derivations, operations, or intermediate representations and filter for those that reach the known result. After an unsuccessful first attempt, it can use the answer or additional evidence to produce a trajectory the student can learn from.

Design outcome and process supervision separately. Checking a final answer supports filtering for outcome agreement. Add step checks or sampled process review if the student must learn trustworthy intermediate steps. Choose process length, granularity, and expression by student benefit and cost.

#### Obtain labels through computation, execution, or solving

A teacher can formulate a problem, supply parameters, or construct candidates while a tool computes the label. This can yield program inputs and actual outputs, constraint problems and solutions, candidates and check results, tool calls with returned values and their subsequent use, or answers revised after execution feedback. The division combines the LLM's formulation ability with existing computation. Check whether the problem was expressed correctly and which task requirements the tool result establishes.

### 8.5 Organize multistep data production with an agent

An agent can use an intermediate result to decide what information to seek, which tool to call, what candidate to propose, and how to check and revise it. Greater offline investment in reference data may let the student operate with a lower runtime budget. Distinguish orchestration of data production from actual interaction that supplies training trajectories.

#### Use an agent to coordinate data production

Possible stages include selecting and organizing source material, identifying tasks and conditions to cover, constructing inputs, solving or labeling them, checking and revising, and preparing the student examples. Repeated calls to one model, multiple models, or combinations of models and tools can do this work. Each added stage should have an observable contribution, such as additional evidence, fewer errors of a particular type, greater coverage, or a more effective form of supervision. Record model judgments, retrieved evidence, and execution results separately so that each stage's contribution can be assessed.

#### Obtain trajectories from actual interaction

When the student must learn tool use, state assessment, planning, or recovery, a teacher acting in the specified environment can supply training trajectories. Record the actual observations and history visible at each step, actions or tools selected, call arguments and actual returns, intermediate results and checks, failures and feedback, corrections, terminal state, final result, and cost.

Retain trajectory information according to the target.

- **Action selection.** Retain the information available at the decision and the action taken.
- **Tool use.** Retain tool selection, arguments, returns, and how the results were used.
- **Recovery.** Retain error states, observable feedback, and effective corrections.
- **Final outcomes.** Extract the outcome supported by evidence from the complete trajectory.
- **Evaluation.** Retain candidates, consequences of execution, and quality judgments.

Environment support for resets, replay, and branching determines what data can be collected. Comparing several attempts can yield action comparisons and supervision for improvement. With feedback only for executed actions, limit the conclusions to what those records support (Section 9.2). Keep records of actual operations and feedback distinct from model-generated simulated trajectories, which supply scenarios under the assumed mechanism (Section 9.5).

### 8.6 Produce assessments, preferences, and finer-grained supervision

If final quality has several dimensions or lacks a unique correct answer, a teacher can compare outputs against explicit criteria, give component judgments, mark ties and indeterminate comparisons, locate faulty steps, suggest changes and produce revisions, or label candidates using evidence from sources or tools. UltraFeedback illustrates large-scale, model-generated feedback on several dimensions ([Cui et al., 2024](https://arxiv.org/abs/2310.01377)).

Match the signal to its use ([Section 5.1](targets.md#51-define-the-score-by-how-it-will-be-used)). Preferences or order may suffice within a request. Estimating differences in benefit needs a defined scale. Correctness labels need evidence for the relevant claim. Intermediate structure or step supervision can target a particular component. For correction, retain the original output, feedback, and revised result.

Specify the source of candidates. Teachers can assess their own outputs, candidates from several models, or outputs of the current student. As student errors change, candidates from multiple models and the current student can keep supervision relevant to the outputs requiring judgment ([Section 5.5](targets.md#55-establish-which-candidates-the-assessment-covers)). [Chapter II](candidates.md) discusses the scope of runtime search and evaluation.

### 8.7 Turn repeated annotation work into programs or rules

For a large collection with stable, executable labeling logic, an LLM can produce extraction and parsing programs, queries, labeling functions, constraint checks, verification programs, or complementary rules. Check them before applying them in bulk.

Compare rule stability, coverage of target inputs, the spread of damage from a program error, checking and maintenance costs, and the value of per-example teacher calls on remaining ambiguities. Assign explicitly expressible parts to programs and open judgments or difficult ambiguities to a model or human. Both can contribute to a staged annotation procedure.

### 8.8 Build verification and filtering into production

For each label type, specify who proposes it, what checks it, which properties the evidence establishes, and what remains unknown.

| Evidence or check | What it can establish | Information to retain |
|---|---|---|
| Format, type, and range checks | Compatibility with the specified interface. | Rules passed and rule versions. |
| Primary sources and independent records | Facts and correspondence to the relevant object. | Source, time, location of evidence, and basis for the association. |
| Executors, solvers, and deterministic checks | Results of specified computations or properties actually tested. | Inputs, execution conditions, results, and scope. |
| Feedback from the real environment | What followed the action taken. | State, actual action, and feedback conditions. |
| Human judgments | Task criteria, meaning, and complex quality. | Criteria, disagreements, and evidence still needed. |
| Model review, repeated generation, and cross-model comparison | Some conflicts or differences among candidates and priorities for further checking. | Model sources, criteria, and degree of agreement. |

Related models can identify omissions, improve consistency, or identify cases worth checking. Their errors can share a source. Agreement alone cannot serve as independent confirmation of the label (Section 7.3). External records, execution results, and task-relevant human judgments can supply additional evidence for the properties they cover. When one model generates a question, answer, and test, check each against the task specification separately.

Filtering also changes data composition. Alongside retained label quality, examine types excluded in large numbers, difficult or rare conditions that continue to be missing, accepted cases that repeat established patterns, and pending cases with high coverage value. A stronger teacher, tool, or human reviewer may resolve worthwhile difficult cases before deciding whether to use them.

### 8.9 Record complete examples and distinguish teacher and student information

| Example component | What to retain when relevant |
|---|---|
| Student input | Content, history, conditions, and permitted tools actually accessible at deployment. |
| Supervision target | The answer, structure, action, score, or other quantity to learn. |
| Extra teacher information | Sources, known outcomes, complete state, or additional computation used to establish the label. |
| Evidence and verification | Sources, checking procedure, confirmed properties, and unknown parts. |
| Process and feedback | Actions, tool returns, corrections, and final outcomes relevant to process learning. |
| Production record | Teacher, instructions, generation method, filtering reasons, and links between revisions. |

A teacher may use more information and computation to produce supervision. Build student inputs for the judgment it must make at deployment. If labels depend on case-specific information unavailable to the student, compare adding information the student may access, teaching it how to acquire and use that information, learning a probability, statistic, or other target supported by its current information, and transferring only the reusable capability (Section 7.6).

For rapidly changing facts, consider learning retrieval, tool use, and evidence integration. For stable mappings and repeated tasks, compare internalizing the capability in a specialized model.

### 8.10 Determine what to produce and how much from the student's delivery gains

Assess three questions. First, can the teacher reliably produce the supervision needed? Examine target meaning, consequential errors, coverage, and the fraction usable after verification. Second, does it help the student? Identify actual errors corrected by additional data, whether intermediate quality and constraints are preserved, and the relative value of different supervision forms. Third, is the whole procedure worthwhile? Count input preparation, generation, tool calls, verification, rework, student training, and future updates.

Run the proposed workflow on a small representative batch. Use its errors, verified yield, student benefit, and cost to decide whether to keep or change the production method. Once a method is viable, use [Chapter VI, §7.5](../data/allocation.md#75-allocate-llm-and-agent-budgets-across-generation-judgment-and-verification) to decide whether the next calls should broaden coverage, improve a reference, or verify existing material.

| Observation | First change to consider |
|---|---|
| The target is generally correct, but fields, format, or conditions are often omitted. | Revise instructions, output conventions, and structural checks. |
| Sufficient information is available, but important knowledge or calculation errors persist. | Add sources or tools, or change the teacher. |
| Clear errors pass and many acceptable examples are excluded. | Revise verification criteria, checkers, or acceptance rules. |
| Labels are good, but particular deployment conditions remain underrepresented. | Revise input sampling, generation conditions, or filtering. |
| Teacher answers are correct, but the student struggles to learn them from its inputs. | Examine information availability, change the supervision form, or add necessary inputs. |
| Concise answers help little, but process supervision improves task performance. | Retain the useful process and assess its length and computational cost. |
| The student approaches the teacher while final quality stagnates. | Introduce a better solver, actual task feedback, or complementary evidence. |
| New examples mainly repeat covered cases. | Redirect generation toward new conditions and error types. |
| Frequent updates make offline production expensive. | Compare retaining online retrieval, tools, or teacher calls. |

This approach merits early comparison when the target is reasonably clear, relevant inputs or sources are available, the teacher can annotate effectively, important properties can be verified, and subsequent use can amortize the cost of data production and learning.

## 9. Establish evidence for the proposed improvement in actions

A direct policy, value model, or environment model needs evidence whenever it compares what would happen under a different action. The nature of the observations determines which comparisons can be supported.

### 9.1 Determine which action losses can be recomputed after observing the outcome

The same observed outcome can be used to calculate losses for alternative actions if it would be unchanged under those actions. If the action affects the outcome, the alternative losses require a justified account of what would have happened under each action. Check whether the actual action affected the outcome, whether records are censored, selected, or incomplete, whether the loss captures important consequences, whether the alternatives are feasible, and where the assumed mechanism applies.

For inventory, observed sales are capped by stock on hand. Selling out establishes only that demand was at least as large as the stock. Treating sales as full demand when recomputing losses for other order quantities will understate demand when sales were censored. Account for censoring before making the comparison. Where the conditions hold, observed outcomes and the loss function can directly supervise decisions or candidate assessments.

### 9.2 Establish a comparison when logs contain feedback only for the chosen action

A log containing a context, the action taken, and its outcome supplies examples of historical behavior. Imitation can use the recorded action as its target. Choosing a better action also requires evidence about what would happen under an alternative. [Chapter V, §11.3](../data/partial.md#113-establish-identification-and-support-for-alternative-actions) establishes which comparisons the selection and observation processes support. [Athey and Wager (2021)](https://arxiv.org/abs/1702.02896) study policy learning from observational data under an explicit identification strategy.

When estimating a new policy's value directly from logged actions, check **overlap** (also called **positivity**). At each relevant context, the historical policy must have had a chance of taking the actions the new policy would take. If an important alternative is unsupported, restrict the improvement target to supported choices, obtain new evidence, or state which additional assumptions permit extrapolation and test sensitivity to them.

### 9.3 Distinguish the feedback structure from the time horizon

| Structure | Main issue | Methods to compare |
|---|---|---|
| Once an outcome is known, several actions can be evaluated. | Candidate losses and the decision supported by deployment information. | Direct task loss, cost-sensitive learning, or predicting outcomes before solving. |
| An action is chosen from current information, feedback is observed only for that action, and the objective concerns this choice. | Partial feedback, historical selection, and exploration. | Contextual bandits, offline policy learning, or outcome models with suitable evaluation. |
| The current action changes future states, opportunities, or information and thus cumulative outcomes. | Long-term consequences, state coverage, and continuation behavior. | Long-term value estimation, sequential policies, planning, or policy improvement within a model. |

In a **contextual bandit**, the system chooses an action given its context, receives feedback for that action, and uses the feedback to improve its choices ([Li et al., 2010](https://arxiv.org/abs/1003.0146)). Feedback can be delayed. The central issues are the return attributable to the current choice and observing feedback only for the selected action.

Online and offline learning are a separate distinction. The former obtains new interaction feedback, while the latter learns from existing records. For tasks with multiple output steps, determine whether those steps change future information and action consequences before choosing the learning procedure.

### 9.4 Choose a method for estimating consequences from the evidence available

If downstream decisions need reusable estimates of action consequences, learn an action-conditional outcome or value over the supported range. If the deliverable is a policy, feasible comparisons may instead support learning which action to take directly. Propensity-weighted risk can target policy choice while accounting for variance ([Swaminathan & Joachims, 2015](https://proceedings.mlr.press/v37/swaminathan15.html)). An outcome model can also contribute to a doubly robust estimate of policy value ([Dudík et al., 2011](https://icml.cc/2011/papers/554_icmlpaper.pdf)). For the choice of estimator, use [Chapter V, §11.4](../data/partial.md#114-compare-ways-to-use-feedback-under-these-conditions) to weigh identification assumptions, action coverage, bias, variance, and cost.

When extrapolation would favor actions with little evidence, consider a restricted policy or a conservative value-learning objective. Conservative Q-learning addresses value overestimation under distribution shift in offline reinforcement learning ([Kumar et al., 2020](https://arxiv.org/abs/2006.04779)). Specify which improvements the narrower target still permits.

### 9.5 Identify what new evidence simulation and interaction supply

A credible simulator can use known mechanisms and learned components. Specify the states, actions, and horizons over which it is reliable. A simulator fitted to the same historical data mainly permits additional computation with patterns already present. External mechanisms, additional measurements, or new experiments can supply evidence beyond those records.

For new interactions, account for feedback cost and delay and the actions permitted by the task. Direct interaction is most valuable when it resolves an uncertainty that can change the choice of approach or policy.

## 10. Use final outcomes to guide learning while preserving necessary intermediate meanings

Record three quantities separately. The **learning target** defines the task or statistical meaning of an output. The **training criterion** determines what feedback drives updates. The **final task objective** determines how the deliverable will be judged. These choices can be designed together.

### 10.1 Compare four arrangements for feedback

| Arrangement | When to consider it | Benefit and cost |
|---|---|---|
| Learn components separately | Local targets are clear, supervision is reliable, and components have independent uses. | Facilitates inspection and reuse. Verify that local quality supports the whole. |
| Fix reliable components and learn the remainder | Existing components work over the target range. | Concentrates resources on gaps. Overall performance still depends on where the fixed parts work. |
| Train on final task cost | Local errors have very different consequences, or local metrics disagree with delivery quality. | Directs learning toward delivery and can increase the cost of feedback and the difficulty of optimization. |
| Combine local and final feedback | Both current delivery and independent use of intermediate quantities matter. | Can preserve meaning and improve decisions. Specify tradeoffs and joint requirements. |

A predictor and solver can remain separate components while the final decision cost guides the predictor. Task-based end-to-end learning ([Donti et al., 2017](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3fc2c60b5782f641f76bcefc39fb2392-Abstract.html)) and Smart “Predict, then Optimize” ([Elmachtoub & Grigas, 2022](https://arxiv.org/abs/1710.08005)) illustrate such designs.

### 10.2 Connect feedback in a way the downstream computation permits

When the downstream procedure is differentiable, its derivatives can carry feedback from the final objective to upstream parameters. OptNet illustrates using an optimization problem as a differentiable component of a model ([Amos & Kolter, 2017](https://proceedings.mlr.press/v70/amos17a.html)). For discrete, expensive, or complex procedures, compare a surrogate loss tied to the final decision, improved targets produced by solving or search, policy learning from outcome feedback, or a combination of local supervision and final feedback. Specify which feedback is available, which errors it addresses, and what it costs to acquire.

If local supervision suffices for each component, the modeling method can configure training. If final outcomes should change an upstream component, use [Chapter XI, §2.2](../system/learning.md#22-identify-feedback-paths-the-interfaces-can-support) to trace the available feedback path. If the upstream output feeds a solver and the cost of its decisions will guide learning, continue to [Chapter XI, §5](../system/feedback.md#5-train-upstream-quantities-against-the-cost-of-the-decisions-they-induce).

### 10.3 Update the interpretation of outputs when the training criterion changes

An interface can keep its shape while its output changes meaning. Squared error and quantile loss target different statistics. Optimizing an intermediate output solely for the final cost of a particular solver may turn it into a parameter specific to that solver.

Retain appropriate quality criteria for outputs that must estimate facts, admit a probabilistic interpretation, or serve multiple purposes. State the intended use of parameters specific to the current decision. When an output must serve an independent use as well as the final decision, use [Chapter XI, §10](../system/updates.md#10-preserve-intermediate-meaning-and-independent-quality) to choose how to preserve its meaning during training. After changing the training criterion, reassess final quality, required intermediate properties, constraints, and cost.

Change the target or interface when it omits required information. Change the downstream mechanism when it uses sufficient information incorrectly. Final feedback primarily changes which errors learning emphasizes for the deliverable.

## 11. Record the learning-target decision

The decision can cover an entire solution or a change to one component, intermediate target, or form of information. Reuse established delivery requirements, candidate mechanisms, object relationships, and validation findings. Describe the part that must change.

### 11.1 State the current choice and its main alternative

For the same deliverable, specify what to learn first and the most credible alternative. Compare the meaning of the outputs, information retained, use in the system, supervision sources, and mechanism for improvement. Tie the expected benefit to a concrete change, such as avoiding unnecessary estimates, using an existing capability or reliable computation, retaining necessary statistics or dependencies, obtaining more effective supervision, or giving greater weight to distinctions with high final cost. Identify the conditions for the gain and the costs of producing supervision, learning, updating, and runtime use.

Choose the target under established candidate sources and object relationships. If an approach requires changing either, state the specific decision for [Chapter II](candidates.md) or III. Identify concrete grounds for deferring alternatives and observations that would change the choice. A record can take this form.

> We are improving [component]. Its main limitation is [limitation]. We give [approach] priority because [mechanism] can address the limitation. The evidence is [evidence]. The leading alternative is [alternative]. The division of work turns on [unresolved difference]. We defer the other approaches because [reason]. If we observe [finding], we will switch to [alternative] or add [component].

A reason for deferral should concern a specific information condition, source of supervision, downstream mechanism, bottleneck, or full cost. Feasibility alone gives little reason to add a route to the current experiment.

### 11.2 Record six aspects of the decision

| Design record | What to specify |
|---|---|
| Delivery requirements and operating conditions | Reuse established objects, task costs, hard constraints, deadlines, and scope. Identify the information available when the model answers. |
| What each component learns | Assign final answers, actions, intermediate information, and assessments. Specify meaning, scale, horizon, and required independent uses for each output. |
| How much information to retain and how to use it | Explain why a point, probability, quantile, distribution, interval, candidate set, or joint representation suffices. Identify the model, computation, or executor that consumes it and the information and correction opportunities at multistep interfaces. |
| Sources of evidence for learning | Identify what observed outcomes, teachers, LLM or agent data production, rules, preferences, or interaction supervise. Describe student and teacher information. State which comparisons are supported when action consequences matter. |
| How performance can improve | Identify the contribution of information, supervision, existing capability, computation, or final feedback. Connect local quality to delivery and count production, training, runtime, and update costs. |
| Current choice and evidence | Compare benefits, costs, and conditions with the principal alternative. Identify established evidence, unresolved conditions, and observations that would change the choice. |

### 11.3 State the decision and any remaining conditions

Make the strength of the conclusion match the available evidence.

- **Adopt under the stated conditions.** Existing evidence supports the learning target and its proposed use.
- **Prioritize a performance and cost comparison.** The design is feasible. Identify the expected mechanism for improvement and the decisive difference to verify.
- **Retain the approach pending a specific condition.** Identify missing information, supervision, evidence about actions, or runtime capability, and how it affects the choice.
- **Change the target or solution procedure.** Existing evidence identifies information omitted by the output, work it handles poorly, or a mismatch with the deliverable.

End the comparison if the current design meets quality and cost requirements under the target conditions and alternatives offer no concrete, testable additional benefit. When evidence is insufficient, obtain the information most likely to change the decision. Develop fuller comparison implementations only if focused checks leave the main tradeoff unresolved. Reopen the relevant choice when an objective or operating condition changes or an identified trigger occurs.

A local design can end once its target, output form, and conditions of use are clear. Turn to [Chapter II](candidates.md) for changes to candidate sources and [Chapter III](joint.md) for processing units, relationships, and required properties. Direct remaining questions about data, external methods, or measured benefit to the relevant specialist work. [Chapter III, §15](properties.md#15-compare-complete-designs-across-the-three-chapters) uses this record when the choice hinges on how the learning target, inference procedure, and structural assumptions fit together.

The record should make clear what unknown work learning takes on, what information its outputs must retain, which evidence supports those targets, and why the proposed division is worth adopting.

## References

- Amos, B., & Kolter, J. Z. (2017). [OptNet: Differentiable Optimization as a Layer in Neural Networks](https://proceedings.mlr.press/v70/amos17a.html). ICML.
- Athey, S., & Wager, S. (2021). [Policy Learning with Observational Data](https://arxiv.org/abs/1702.02896). *Econometrica*.
- Barber, R. F., Candès, E. J., Ramdas, A., & Tibshirani, R. J. (2021). [The Limits of Distribution-Free Conditional Predictive Inference](https://www.stat.berkeley.edu/~ryantibs/papers/limits.pdf). *Information and Inference*, 10, 455–482.
- Chen, L. et al. (2021). [Decision Transformer: Reinforcement Learning via Sequence Modeling](https://proceedings.nips.cc/paper_files/paper/2021/hash/7f489f642a0ddb10272b5c31057f0663-Abstract.html). NeurIPS.
- Chi, C. et al. (2023). [Diffusion Policy: Visuomotor Policy Learning via Action Diffusion](https://arxiv.org/abs/2303.04137).
- Cui, G. et al. (2024). [UltraFeedback: Boosting Language Models with Scaled AI Feedback](https://arxiv.org/abs/2310.01377).
- DeepSeek-AI (2025). [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948).
- Ding, B. et al. (2023). [Is GPT-3 a Good Data Annotator?](https://aclanthology.org/2023.acl-long.626/) ACL.
- Donti, P., Amos, B., & Kolter, J. Z. (2017). [Task-based End-to-end Model Learning in Stochastic Optimization](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3fc2c60b5782f641f76bcefc39fb2392-Abstract.html). NeurIPS.
- Dudík, M., Langford, J., & Li, L. (2011). [Doubly Robust Policy Evaluation and Learning](https://icml.cc/2011/papers/554_icmlpaper.pdf). ICML.
- Elmachtoub, A. N., & Grigas, P. (2022). [Smart "Predict, then Optimize"](https://arxiv.org/abs/1710.08005). *Management Science*.
- Gao, Luyu, et al. (2023). [PAL: Program-aided Language Models](https://proceedings.mlr.press/v202/gao23f.html). ICML.
- Gneiting, T. (2011). [Making and Evaluating Point Forecasts](https://arxiv.org/abs/0912.0902). *Journal of the American Statistical Association*.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599). ICML.
- Hinton, G., Vinyals, O., & Dean, J. (2015). [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531).
- Kumar, A., Zhou, A., Tucker, G., & Levine, S. (2020). [Conservative Q-Learning for Offline Reinforcement Learning](https://arxiv.org/abs/2006.04779). NeurIPS.
- Li, L., Chu, W., Langford, J., & Schapire, R. E. (2010). [A Contextual-Bandit Approach to Personalized News Article Recommendation](https://arxiv.org/abs/1003.0146). WWW.
- Liang, C. et al. (2017). [Neural Symbolic Machines: Learning Semantic Parsers on Freebase with Weak Supervision](https://aclanthology.org/P17-1003/). ACL.
- Lightman, H. et al. (2024). [Let's Verify Step by Step](https://proceedings.iclr.cc/paper_files/paper/2024/hash/aca97732e30bcf1303bc22ac3924fd16-Abstract-Conference.html). ICLR.
- Lopez-Paz, D., Bottou, L., Schölkopf, B., & Vapnik, V. (2016). [Unifying Distillation and Privileged Information](https://arxiv.org/abs/1511.03643). ICLR.
- Ma, C., Doppa, J. R., Tadepalli, P., Shahbazi, H., & Fern, X. (2017). [Multi-Task Structured Prediction for Entity Analysis: Search-Based Learning Algorithms](https://proceedings.mlr.press/v77/ma17a.html). ACML.
- Rackauckas, C. et al. (2020). [Universal Differential Equations for Scientific Machine Learning](https://arxiv.org/abs/2001.04385).
- Rafailov, R. et al. (2023). [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://proceedings.nips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html). NeurIPS.
- Ratner, A. et al. (2017). [Snorkel: Rapid Training Data Creation with Weak Supervision](https://arxiv.org/abs/1711.10160). VLDB.
- Romero, A. et al. (2015). [FitNets: Hints for Thin Deep Nets](https://arxiv.org/abs/1412.6550). ICLR.
- Ross, S., Gordon, G., & Bagnell, D. (2011). [A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning](https://proceedings.mlr.press/v15/ross11a.html) (dataset aggregation, DAgger). AISTATS.
- Schrittwieser, J. et al. (2020). [Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model](https://arxiv.org/abs/1911.08265) (MuZero). *Nature*.
- Smith, R. et al. (2022). [Language Models in the Loop: Incorporating Prompting into Weak Supervision](https://arxiv.org/abs/2205.02318).
- Swaminathan, A., & Joachims, T. (2015). [Counterfactual Risk Minimization: Learning from Logged Bandit Feedback](https://proceedings.mlr.press/v37/swaminathan15.html). ICML.
- Tarvainen, A., & Valpola, H. (2017). [Mean Teachers Are Better Role Models: Weight-Averaged Consistency Targets Improve Semi-Supervised Deep Learning Results](https://arxiv.org/abs/1703.01780). NeurIPS.
- Xie, Q. et al. (2020). [Self-training with Noisy Student Improves ImageNet Classification](https://arxiv.org/abs/1911.04252). CVPR.
