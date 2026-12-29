# When extra work can improve an answer

Chapter XIII · [§§1–5](reuse.md) · §§6–8 · [§§9–11](stopping.md) · [§§12–16](cost.md)

## 6. Choose direct computation or progressive refinement

**What can the model complete directly from the current input? Where would finer processing, deeper internal computation, or continuation from an intermediate state help, and which controls does the model expose?**

### 6.1 Identify what additional internal computation should accomplish

Current observations may be sufficient, yet the model may need finer local processing, longer dependencies, more complex relations, or a more stable internal state. Connect the error to a processing limitation and determine what the model permits changing.

Controls may include input resolution, number of objects processed, range of computation over available content, module depth, internal iterations, or length of an intermediate derivation. For each, confirm the accepted input, state required for continuation, available controls, and evidence on quality under the intended conditions.

Distinguish further processing of known information from obtaining a missing observation. Refer gaps in current facts to [Chapter XII](retrieval.md). For underused information, compare reorganizing the input, improving the learned capability, and increasing computation on the case.

### 6.2 Use a fixed path when existing capability suffices

A fixed path suits stable input forms, task scope, and output requirements when an existing model meets delivery conditions. Run the prediction, deterministic transformation, or existing solution rule and retain necessary output checks.

The path is direct, relatively predictable in cost, and amenable to stable batching. Additional complexity needs an unmet quality requirement and a mechanism to address it. Repeating deterministic work on identical inputs adds cost. To generate alternatives, identify the meaningful variation and the rule for choosing a result.

Fixed computation can still have variable cost. Sequence length, graph nodes and edges, and generated output length change work per case. One service call may contain many network evaluations. Identify the actual work and its largest contribution to the deadline.

Reserve enough compute for the required complete structure. A few generated tokens, partial fields, or an intermediate tensor establish only that a stage ran. The task defines the first deliverable unit.

### 6.3 Process available inputs at increasing levels of detail

When full-resolution processing is expensive and coarse processing resolves some cases or regions, form a cheap representation and invest in unresolved parts. Options include increasing resolution or the size of an already known neighborhood, aggregating before expanding a local region, refining a coarse solution, and processing relevant regions in greater detail.

Determine what distinctions survive coarse processing, what signal identifies areas needing refinement, and how the system retrieves original content and relations. Provide a route back to details merged by the coarse representation. Recheck global consistency after local changes when the task requires it.

The saving comes from avoiding the most expensive processing everywhere. Count stage transitions, retained state, and refinement decisions. If the coarse stage approaches full cost or frequently triggers complete recomputation, compare direct full processing again.

[Chapter XII](retrieval.md) defines the information already available. The choice here concerns its processing granularity. [Chapter XVI](../interaction/history.md) decides whether to obtain another record or measurement in response to the current result.

### 6.4 Check that intermediate predictions support early exit or dynamic depth

Early exit, variable depth, or conditional module execution may help when a model exposes usable intermediate predictions and cases or positions differ in the depth they need. Specify how the intermediate state becomes a task output, what triggers exit, and how skipped computation affects subsequent processing.

A classification exit differs from token-level exits during sequence generation. Later tokens may depend on deeper states of preceding tokens, requiring a mechanism for propagating missing states. Confident Adaptive Language Modeling (CALM) combines intermediate predictions, local confidence signals, and state propagation. [Section 10.6](stopping.md#106-identify-the-event-controlled-by-agreement-or-statistical-risk) explains how CALM calibrates exits against a sequence-level quality requirement. [Schuster et al. (2022)](https://papers.nips.cc/paper_files/paper/2022/hash/6fac9e316a4ae75ea244ddcef1982c71-Abstract-Conference.html)

Compare complete outputs, positions of mistaken exits, decision overhead, and measured latency. [Section 10](stopping.md#10-adjust-investment-from-progress-and-the-value-of-additional-computation) examines statistical requirements for confidence-based actions. First establish that the model provides the needed intermediate products and can complete the output after an exit.

Conditional execution inside a model belongs here. Choosing a separate model to take over an entire case belongs to [Chapter XIV](../deployment/routing.md).

### 6.5 Use internal recurrence only where the model supports it

Some models repeatedly update a hidden state with the input held fixed and read out an answer after further refinement. Recurrent-depth, iterative-refinement, and implicit models expose different forms of variable computation.

A shared recurrent block can increase test-time processing in continuous hidden space without generating additional visible text. The structure, training, and stability of the model must support recurrence. Determine whether extra iterations improve the target task and whether the interface controls and records recurrence depth. [Geiping et al. (2025)](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Abstract-Conference.html)

Implicit models can define representations as solutions to equations or fixed points. A deep equilibrium model (DEQ) finds an equilibrium representation by root finding, so numerical solution determines model computation. Connect this to section 8 by retaining function-evaluation counts, residuals, and numerical state. [Bai et al. (2019)](https://papers.nips.cc/paper/2019/hash/01386bd6d8e091c2ab4c7c7de644d37b-Abstract.html)

Use fixed-depth unrolled networks over their supported range. Extra iterations, skipped steps, and early readouts require evidence that the model supports the operation and its quality. Compare budgets directly if supported. If training is required to create the interface, specify it for model development and [Chapter XI](../system/learning.md).

### 6.6 Separate explicit derivation from the requested deliverable

A generative solver can write intermediate reasoning, structured state, local computations, or subproblem results before composing the answer. Sequential work is appropriate where later steps need earlier results and the model can use the intermediate product.

Define the state from which work can continue. It might be an output prefix, structured workspace, result of an executed program, or service-maintained inference state. The available restart position, replay cost, and checks already completed determine the cost of continuation.

Record the output length limit, actual generated length, and internal computation separately. A larger allowance creates room for useful work. Its value depends on what additional tokens accomplish. Repeated judgments, paraphrases, or drift can justify a more explicit intermediate interface, candidate comparison, or correction with specific feedback.

Readability of a derivation, final answer quality, and output format serve different purposes. Keep intermediates as working state if the task needs only a final result. If the process is part of delivery, specify the required content. Record which step checked each claimed property.

### 6.7 Report progress, the state needed to continue, and the role of each output

A variable-compute path needs an interface that supports later allocation. Retain the information the actual model can supply.

| Additional computation | Preserve before continuing | Report after continuing |
|---|---|---|
| Increase granularity or coverage of an available input | Mapping to original content, completed regions, coarse result | Newly processed range, result changes, and remaining regions |
| Run deeper layers or more internal iterations | Valid state, completed depth, input conditions | New output, state change, and available stability signal |
| Extend a derivation or structured intermediate | Prefix from which generation can resume, workspace, prior checks | Completed steps, current answer, and unresolved dependencies |
| Continue solving an implicit representation | Solver state, initial point, and equation version | Function evaluations, residual, and numerical status |

Small output changes, high confidence, and low residual describe different phenomena. Use task-appropriate evidence to judge quality. If a service supports only a complete call and final response, charge the whole call. Include interruption, continuation, or streaming only when supported by observable and controllable interfaces.

### 6.8 Retain or change the path according to complete results

Use the fixed path if it meets requirements. Consider progressive processing when a coarse stage suffices for most cases and refinement signals identify the remainder. Compare early exits when depth needs vary and intermediate predictions are reliable. Compare recurrence depths only for models supporting stable recurrence.

Ask whether gains reflect use of finer detail, processing a dependency, or numerical improvement. Longer output alone does not establish any of these. Retain additional computation when the required quality improves enough to justify its cost. If gains are small, control is expensive, or errors originate elsewhere, revisit input, modeling, search, or validation as appropriate.

Deliver the preferred path, variable dimensions and supported ranges, state needed to continue, role of intermediate products, and expected source of improvement. Sections 9–11 determine case budgets, evidence for continuation, and stopping.

## 7. Expand per-case solution through candidates, search, and comparison

**When should the system construct several possible results? What search can overcome a single path's limitations, and how do candidate coverage, evaluation evidence, and cost affect the choice?**

### 7.1 Distinguish missing candidates from selection errors

A single solve may depend heavily on initial choices, construction order, or local judgments. Additional candidates are useful when better results are reachable and the system can compare them or at least check which meet requirements.

Check first whether the desired result appears anywhere in the set, then whether the selector chooses it. If coverage grows while delivered quality stalls, inspect scoring or verification. If new candidates repeat old ones or consistently miss a class of answers, inspect generation, reachability, and search state.

Manage complete candidates, partial construction states, and executable results separately. Search may improve a partial state before completing it. Delivery requires the output form permitted by the task. [Chapter II](../formulation/candidates.md) defines the reachable answer space. [Chapter X](../system/interfaces.md) assigns generation, scoring, and execution. Decide here how to explore further on this instance.

### 7.2 Choose independent candidates or sequential revision from the available feedback

If starting points or construction directions can succeed independently, generate alternatives from the same input, then select or aggregate. Use random sampling, permissible order changes, different initial states, or restarts within the defined space. Look for useful differences and count generation, comparison, and deduplication.

Revise sequentially when a result reveals a particular error, unmet condition, or promising partial structure. This uses previous feedback but lengthens the critical path. Without feedback distinguishing improvement from degradation, repeated changes can consume resources without improving delivery.

Self-consistency samples several reasoning paths from one model and aggregates comparable final answers. It requires reliable answer extraction and equivalence judgments. Different wording can express one result, and agreement can reflect a shared systematic error. Evaluate actual selection and the cost of generation and comparison. For independent candidate coverage, see [Chapter II, section 6.3](../formulation/candidates.md#63-decide-whether-candidate-generation-should-produce-one-result-or-many). [Chapter VI, section 7.2](../data/allocation.md#72-weigh-new-objects-against-better-evidence-on-existing-ones) illustrates voting gains under independence and their reduction under correlated errors. [Wang et al. (2023)](https://arxiv.org/abs/2203.11171)

This section specifies how to construct and use multiple paths. [Chapter XIV](../deployment/routing.md) covers aggregation across independent responding models.

### 7.3 Define search state, legal operations, and the reachable solution space

When search maintains partial solutions, backtracks, or recombines them, define the state, available expansions or edits, transitions, completion condition, and rules for legal operations.

State must preserve dependencies relevant to future work. Similar-looking fragments with different constraints, remaining resources, or histories may admit different continuations. Merge only states equivalent for the necessary future computations. After an early edit, recompute or recheck affected later products.

Distinguish legality from promise. An established constraint violation can eliminate a branch. A predicted low chance of success supports a coverage–cost tradeoff. If a score causes permanent pruning, account for potentially lost valid solutions.

Overly coarse states can repeat large amounts of work at each expansion. Overly fine states can make node management and scoring dominant. Choose a construction unit that enables meaningful variation, local evaluation, and continuation.

### 7.4 Match retention, expansion, and backtracking to the structure

| Structure or limitation | Computation to compare | Benefit and cost |
|---|---|---|
| One promising path suffices and early choices can be repaired | Greedy construction or local improvement | Low state and comparison cost, with potential limits on reachability |
| Prefix choices affect the future and partial scores are comparable | Beam search or a bounded prefix set | Retains alternatives, at the cost of more state and scoring. Scores must support retention |
| Systematic expansion or recovery from failed branches is needed | Breadth-first, depth-first, or mixed traversal | Organizes coverage and backtracking, subject to memory, depth, and expansion order |
| Paths share subproblems and state captures future dependencies | Dynamic programming or memoization | Reuses subproblem solutions, subject to decomposition and state size |
| Local promise or valid objective bounds are available | Priority expansion, or branch and bound with valid bounds | Concentrates work. Distinguish heuristic order from justified pruning |
| Partial-state value requires simulation of what follows | Monte Carlo tree search or another simulation search | Uses expansions, visits, and downstream estimates, requiring usable transitions and value estimates |
| Complete candidates admit local changes and alternative basins | Neighborhood search, local optimization, or random restarts | Reuses existing structure, requiring feasible moves and a means of escaping local limitations |

Tree of Thoughts separates step granularity, candidate generation, state evaluation, and search algorithm. Its breadth- and depth-first approaches organize retained branches and backtracking. Use the same separation to choose mechanisms that operate on the task's actual state. [Yao et al. (2023)](https://proceedings.nips.cc/paper_files/paper/2023/hash/271db9922b8d1f4dd7aaef84ed5ac703-Abstract-Conference.html)

Beam width changes how many alternatives survive. Search depth changes the horizon. Restarts change starting-point coverage. Identify the omission each increment targets. Establish the relation of generation probability or partial scores to final quality on the task and model.

### 7.5 Establish the state and mechanism for planning over future consequences

Internal planning can compare choices when the current state, permitted actions, and executable transition rules or model are available. A policy proposes directions, a value model estimates future return for incomplete paths, and search incorporates the local conditions of this instance.

AlphaZero uses action probabilities and value estimates to guide Monte Carlo tree search. Decide here how to call these capabilities within a solve and what extra simulations achieve. Their training belongs to the learning chapters. [Silver et al. (2018)](https://doi.org/10.1126/science.aar6404)

Known transition rules support computing future states within their domain. For a learned environment model, state the covered states, actions, and horizons, and how planning handles prediction bias. If deeper search amplifies unreliable forecasts, shorten the horizon, use a better-supported state evaluation, or improve the model.

Simulation yields predicted states and feedback. Actual observations supply new information about the world. Continuing from the given inputs and simulator belongs here. Choosing a real query, trial, or subsequent action from observed feedback belongs to [Chapter XVI](../interaction/history.md).

### 7.6 Give evaluator predictions and direct checks distinct roles

Complete results may be compared by task objective, outcome evaluator, or explicit human-defined criterion. Partial states may use process scores, heuristics, or downstream estimates. Executable programs, enumerated constraints, formal specifications, and appropriate verifiers can check particular properties directly.

Lightman and colleagues compare outcome- and process-supervised evaluators using best-of-$N$ selection, which chooses the highest-scored candidate among $N$ outputs of a fixed generator. Use process scores when intermediate errors or prospects for continuation help this search, and count the cost of evaluation at each step. [Lightman et al. (2024)](https://proceedings.iclr.cc/paper_files/paper/2024/hash/aca97732e30bcf1303bc22ac3924fd16-Abstract-Conference.html)

Expose distinct outcomes for predicted high quality, satisfaction of listed constraints, passing specified tests, and proof under a stated specification. Make inputs, rules, and assumptions traceable. When the truth of a future prediction is unavailable, validated predictive quality and accepted risk govern its use. Format, range, and consistency checks support only their stated properties.

Run cheap necessary checks early to eliminate candidates that cannot qualify. Concentrate expensive evaluation on candidates that can still change the selection. [Section 9](stopping.md#9-allocate-computation-across-cases-and-stages) allocates the corresponding resources.

### 7.7 Track evaluation cost and selection error as the candidate set grows

More candidates can make execution, step scoring, pairwise comparisons, state retention, and final acceptance more expensive than generation. Measure how they scale with candidate count and length. Consider screening before detailed scoring or a direct check of the required property when comparison counts rise rapidly.

Stronger selection changes the distribution of chosen results. High-scoring candidates can concentrate evaluator blind spots. Gao and colleagues studied overoptimization under best-of-$N$ and other policies using a proxy reward and a fixed larger reference reward model. [Chapter X, section 10.4](../system/coordination.md#104-choose-between-selecting-several-candidates-and-revising-an-existing-one) gives a Kullback–Leibler (KL) divergence measure of best-of-$n$ selection pressure under its assumptions. Check divergence between the proxy and a more credible assessment. Choose the candidate scale from task-specific quality and cost curves. [Gao et al. (2023)](https://proceedings.mlr.press/v202/gao23h.html)

Track three changes together. Determine whether the set contains more valid results, whether the delivered choice improves, and how much evaluation and acceptance cost. If coverage rises while selected quality falls, improve evidence, retain independent checks, or reduce repeated selection against the same score.

After changes in candidate length, form, or source, establish whether the evaluator still supports comparisons. Repeated self-scoring and an independent execution check provide different evidence.

### 7.8 Retain search state for further exploration and candidates fit for delivery

Record the best candidate found under the chosen criterion, checks passed, outstanding conditions, and states that can be expanded or repaired. If valid objective bounds are available, record the problem and domain they cover. Keep model scores distinct from inspection records so that the next investment can target expansion, scoring, or verification.

A promising partial state can continue search. A complete candidate meeting delivery conditions can be retained as the deliverable. A format check or local test should carry its actual coverage. Predictive quality uses task validation and accepted risk.

Continue search when it regularly finds better results the selector can recognize. Change generation or expansion if duplicates dominate. Adjust evaluation when cost or selection error dominates. If the decisive distinction requires missing information, return to the acquisition decision.

Deliver the state, executable operations, retention and expansion rules, evidence for comparison and verification, products needed to resume work, and the current deliverable. Sections 9–11 set budget shares, progress judgments, and stopping conditions.

## 8. Improve results through iteration, optimization, verification, and repair

**Given a candidate or solver state, what error remains, which requirements or checks are outstanding, and what further computation can produce a better deliverable?**

### 8.1 Identify the error or state that additional work can change

| Outstanding work | Additional operation | Meaningful progress or product |
|---|---|---|
| Equation, implicit representation, or numerical integral lacks accuracy | Continue solving, refine discretization, or check at higher precision | Residual, error estimate, numerical state, and applicable conditions |
| No required feasible solution, or objective can improve | Restore feasibility, optimize locally, search, or tighten a valid bound | Feasible solution, objective, violation magnitude, and bound |
| A statistic of a specified probability model is estimated imprecisely | Add suitable samples or integration work | Estimate of the named statistic, effective sample size, and computational error evidence |
| Candidate lacks required checks or has a diagnosable error | Execute, verify, diagnose, and repair | Check coverage, violations, counterexample, corrected result, and recheck status |

Define the property to improve before iterating. Numerical error, candidate objective, and final task quality are related only as the problem and model establish. Determine whether progress on the intermediate measure changes delivered quality enough to matter.

When inputs, objective, constraints, or model version change, relate the old state to the new problem. Specify whether the system is improving the accuracy of the same solve or beginning a different one.

### 8.2 Choose numerical continuation from the equation and its properties

When an output solves a linear or nonlinear equation, a fixed point, optimality conditions, or another numerical relation, use a suitable iterative method. Supply the parameters, boundaries or constraints, legal initial state, and required error scale.

A learned capability can provide an initialization, preconditioner, update direction, or approximate solution. A numerical solver can obtain the remaining accuracy. Check that the combination saves current work and preserves the problem definition. A fixed unrolled network and a numerical solver each have their own supported continuation semantics.

Deep equilibrium models (DEQs) use root finding to solve for a fixed point. The original study considers sensitivity to tolerance and iteration limits. A usable interface includes current state, number of function evaluations, residual scale, and available numerical diagnostics. [Bai et al. (2019)](https://papers.nips.cc/paper/2019/hash/01386bd6d8e091c2ab4c7c7de644d37b-Abstract.html)

Interpret a residual in its units and scale and in light of conditioning. Small successive changes can indicate accuracy or stagnation. A small residual supports a solution-error claim only with appropriate stability evidence. Recompute the residual, check at higher precision, or use another problem-specific diagnostic. Hand detailed numerical configuration to the solver specialist.

### 8.3 Improve feasibility, the objective, and the optimality bound separately

A constrained optimizer may be recovering feasibility, improving an existing feasible objective, or tightening a bound on how much improvement remains possible. Identify which product the task needs.

A feasible solution can be both the current deliverable and a starting point. Learned suggestions can guide search, initialize a solve, or supply local structure. Turning a suggestion into a hard fixing restricts the problem, so state the reduced domain of any conclusion. Sections 4–5 identify sources of initializations and reusable states.

Established solvers report distinct attributes. Gurobi exposes the current solution's objective (`ObjVal`), a bound on the optimal objective (`ObjBound`), stored solution count (`SolCount`), and relative mixed-integer optimality gap (`MIPGap`). A gap can motivate further optimization when the objective, constraints, and numerical conditions defining the bound still apply. [Gurobi Optimization (2026c)](https://docs.gurobi.com/projects/optimizer/en/current/reference/attributes/model.html)

Before seeking a smaller gap, assess the effect on the result the user needs. Uncertain parameters, imperfect objectives, or scenario uncertainty can dominate downstream cost. Relate solve precision to those other errors. Deliver the feasible result, objective, available bound, and its problem scope. [Section 11](stopping.md#11-set-stopping-conditions-and-return-the-current-valid-result) sets thresholds and determines when feasibility alone qualifies.

### 8.4 Allocate numerical computation to probability estimation and generation

Numerical integration, Monte Carlo methods, Markov chain Monte Carlo (MCMC), and approximate inference can estimate expectations, probabilities, quantiles, or other statistics of a specified model. Name the output statistic and permitted estimation error before allocating more computation.

For dependent draws, distinguish convergence diagnostics, effective sample size (ESS), and Monte Carlo standard error. For a sample mean of the quantity of interest, the latter is approximately $\hat\sigma/\sqrt{\mathrm{ESS}}$. Halving it at comparable variance takes about four times the effective sample size. Strong positive autocorrelation can make ESS much smaller than the draw count. Inspect precision for the target statistic and relevant diagnostics. More draws can reduce simulation error even when the underlying distribution remains wide. [Stan Development Team (2026)](https://mc-stan.org/docs/reference-manual/analysis.html)

Generative sampling may numerically solve learned dynamics. DPM-Solver exploits the diffusion ordinary differential equation (ODE) to reduce network function evaluations per sample using higher-order methods. Compare solver, discretization, evaluation budget, and final task acceptance together. [Lu et al. (2022)](https://proceedings.neurips.cc/paper_files/paper/2022/hash/260a14acce2a89dad36adc8eefe7c59e-Abstract-Conference.html)

Numerical steps, evaluations per step, and independent samples have separate costs. Continue an unfinished integral from valid state. After reaching the endpoint, specify how a larger evaluation budget changes the discretization, reuses intermediate states, or requires resampling. Check how numerical error relates to final sample quality for this model and task.

Refining one trajectory targets numerical accuracy. Drawing another starting state addresses candidate coverage and selection as in section 7. Specify the required work and reusable state for each.

### 8.5 Put check coverage, outcomes, and cost in the interface

After generation, computation can establish which requirements a candidate meets. Options include structure and type checks, units and ranges, constraint evaluation, execution tests, dependency consistency, and formal verification when a specification and verifier are available.

For each check, specify input, property, assumptions or specification, and return value. Distinguish passage of named conditions, a specific violation, and unfinished checks, each with supporting evidence. Preserve the test scope or the specification, assumptions, and proof status as applicable.

The true outcome of a prediction is often unavailable per case. Inspect available constraints, structure, and consistency at runtime. Support predictive quality and acceptable risk with task validation. A learned evaluator estimates quality. Execution establishes what happened under the tested conditions. Formal verification establishes a claim within its specification.

Order checks by cost, elimination power, and dependencies. Run cheap necessary tests early and reserve expensive complete checks for candidates still eligible for delivery. Protect enough time and resources to finish any check on which delivery depends.

### 8.6 Use diagnostic feedback for a targeted repair

A violated constraint, error location, counterexample, or failure trace can direct a correction. Use deterministic rules, projection or feasibility restoration, local reoptimization, program correction, or a model capable of using the available feedback.

Local repair requires that the error can be removed while retaining the rest of the structure. Recheck affected dependencies. A structural error or false early premise may require backtracking or reconstruction. Retain the original task objective. Changes to permitted behavior or hard conditions require revisiting the task definition.

A large language model (LLM) can use executor or verifier feedback or a trained multiround correction capability. Huang and colleagues found that unassisted revision in their no-external-feedback reasoning experiments could fail or reduce quality. SCoRe trains self-correction through multiround reinforcement learning. Establish what the deployed model can repair with its actual feedback. [Huang et al. (2024)](https://proceedings.iclr.cc/paper_files/paper/2024/hash/8b4add8b0aa8749d80a34ca5d941c355-Abstract-Conference.html) [Kumar et al. (2025)](https://proceedings.iclr.cc/paper_files/paper/2025/hash/871ac99fdc5282d0301934d23945ebaa-Abstract-Conference.html)

Check that the revised result improves the required property and introduces no new violation. An increase in self-score can motivate further comparison. Acceptance still needs the applicable checks and quality evidence.

### 8.7 Preserve working state and the current valid result separately

A solver, searcher, or repair procedure may explore temporarily invalid or worse states. Keep such states for continuation and preserve the last result satisfying delivery conditions separately. This allows algorithms to pass through a worse state en route to improvement.

Record the input and problem version, checks passed, objective or quality evidence, and unmet conditions. Reuse state and checks only while dependencies hold. Recompute affected parts after changes.

Confirm the actual recovery interface. Some services resume from checkpoints and others require restart. Numerical state, generated prefixes, and random sampling require different records. To return a previous result after interruption, save it at an accessible stage boundary and define returns for exceptions and exhaustion in section 11.

Validity always follows the task's requirement, whether that is satisfaction of named constraints, completion of specified execution checks, or conditions supported by predictive validation. Keep the evidence and scope with the result.

### 8.8 Continue, change the operation, or revisit an earlier decision

Iterate or change solver when numerical accuracy limits the output. Optimize if a feasible solution still admits consequential objective improvement. Complete checks when evidence for acceptance is missing. Repair a diagnosed error when the available mechanism can correct it.

Locate persistent stagnation. Scaling and stability issues require numerical treatment. Recurrent structural violations call for a better construction or constraint interface. Inadequate discrimination needs stronger comparison evidence. A missing condition may require acquisition.

Change allocation once precision suffices, objective gains scarcely affect final cost, or extra computation mainly amplifies model error. Base the decision on what can still improve and at what cost. Deliver the remaining gap, available operations, required state, progress evidence, retainable valid result, and triggers for changing course. Sections 9–11 settle allocation, continuation value, and stopping.
