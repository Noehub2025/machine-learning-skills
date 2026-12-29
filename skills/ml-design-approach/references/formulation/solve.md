# Search, selection, verification and repair

Chapter II · [§§1–6](candidates.md) · §§7–10 · [§§11–14](coverage.md)

## 7. Search the solution space and optimize per instance

What kind of additional work should the system try? It can evaluate more complete candidates, extend partial solutions, improve an existing answer, or optimize continuous variables. Determine whether the likely gains justify using the remaining time.

### 7.1 Identify the search state, search rules, evaluation, and stopping conditions

A search state might be a partial solution, a complete answer whose value could still improve, a vector of continuous variables, or a simulated state reached after an action. Decide which prior decisions, unresolved questions, and historical information each state must preserve. Choose rules, models, or tools for expanding it. Does the evaluation reflect the state as it stands, the quality attainable from that state, feasibility, or the estimated remaining cost? Define how the search determines when to stop, reopen a branch, backtrack, or begin again.

When several solutions appear to reach the same state, identify which operations and intermediate observations are reusable. A cache or state merge is valid only for objects that share the information needed to make the next decision. If the state changes with the prior trajectory, the available time or resources, or an earlier fixed assignment, account for these conditions in the larger state or cache key.

### 7.2 Compare search over completed answers, search over partial solutions, and neighborhood searches

| Method | Conditions | Search procedure | Benefits and limitations |
|---|---|---|---|
| Independent candidates and postselection | Candidate acquisition is inexpensive and the final evaluation is reasonably accurate | Form complete candidates in parallel, then compare or filter | Straightforward. Can repeat work and rarely generate from a useful but narrow region. |
| Greedy or beam search | The task admits a natural order and the system can distinguish promising partial solutions | Expand the most promising states, retaining one or several branches | Controls runtime and memory. Early scoring errors restrict the options accessible later. |
| Best-first search, A*, or related algorithms | The search can compare the priority of states across depths | Maintain a frontier of states that may be expanded. A* combines the cost to reach a state with an estimate of its remaining cost. | Can exploit task-specific information. The cost includes comparing frontier states, handling duplicate states, and evaluating the heuristic. |
| Monte Carlo tree search (MCTS) | Branches can be assessed through evaluation or simulation, and exploration of new branches is useful | Repeatedly select a branch, expand it, evaluate it or simulate further steps, and update visit counts and estimated values | Directs further search according to observed results. The inferences depend on simulation quality, evaluation, and the states the search reaches. |
| Local, neighborhood, or large-neighborhood search | Initial results are available, some actions can be performed separately, and the system can reliably compare solutions | Update selected variables or parts of a structure, possibly solving part of the problem anew | Reuses information from candidate solutions. The initial state and allowed neighborhoods constrain the optimizer, which may require perturbations or a fresh starting point. |
| Branch-and-bound and other exact searches | The search must exploit global constraints and preserve access to bounds or an optimality proof | The solver handles bounds, feasibility, and the proof. An existing or learned policy can order branches. | Preserves the solver's assumptions. Allow for the cost of each model call as well as the solver's existing work. |

Measure the behavior of each combination. Beam search depends on its candidate generator and the rule for evaluating each continuation. MCTS can use intermediate simulations, learned values, or feedback from actual experiments. A local optimizer might use a solver for every step. When a design requires optimality, use the algorithm's usual assumptions and check access to enough states to get the claimed result. For example, the standard optimality argument for A* uses an admissible heuristic that never overestimates remaining cost. Graph search that never reopens expanded states typically relies on a consistent heuristic. For a learned search, a more appropriate objective may be the best result attainable within the allotted budget. Policy-guided heuristic search provides an example that distinguishes a solution's cost from the work needed to locate it ([Orseau & Lelis, 2021](https://cdn.aaai.org/ojs/17469/17469-13-20963-1-2-20210518.pdf)).

### 7.3 Estimate the value of continuing a partial search

An intermediate score may describe the current state of a partial solution, the cumulative generation probability, a local admissibility condition, or the quality of the answer a continuation would yield. Identify which quantity the score measures ([Chapter I, §5](targets.md#5-approach-4-learn-candidate-order-utility-correctness-or-value)) before using it to extend or prune a branch.

A score may have a different interpretation depending on the state, search depth, remaining work, time limit, or path length. Before allowing one branch to displace another, determine whether the two are comparable. If necessary, keep separate pools by depth, introduce a cost-to-go estimate, or use look-ahead or checks that approximate the final evaluation more closely. If an early decision often leaves the search without a favorable result, ask for more alternatives, defer irreversible decisions, or allow a short look-ahead or restart. If a completed result admits a reliable check and costs little to produce, a search that compares completed candidates can be simpler. If the score improves but the final task outcome stagnates, check whether the score rewards an easy local step, a short path, or a convenient expression of the task. Reusing the method with a different score, changing the search, and testing a more suitable learning target are distinct experiments.

### 7.4 Optimize continuous variables per instance

The goal of this procedure is to optimize a configuration, control vector, geometric parameter, or latent variable for a particular instance. Model fitting produces the parameters used across instances. Choices for the instance-level optimization include the following mechanisms.

- **Gradient methods** use the derivatives of the objective and its dependencies to improve the current variables. Consider multiple starting points, appropriate constraint parameterizations, or projection to the feasible region.
- **The cross-entropy method (CEM) and other population methods** evaluate a group of candidates and use its strongest candidates to update the sampling distribution. They suit cases where numerical or analytical gradients are difficult to obtain but many candidates can be evaluated in parallel.
- **Evolutionary and other derivative-free methods** combine previously known cases, use mutations, or search directly. These methods can accommodate nonsmooth objectives or combinations of discrete and continuous variables. Check the number and cost of objective evaluations.
- **Bayesian optimization and other surrogate-based methods** use data from prior evaluations to select the next values to try, particularly when each observation is costly. The gain depends on dimensionality, structure, the reliability of the surrogate, and the evaluation budget. [Snoek et al. (2012)](https://arxiv.org/abs/1206.2944) give examples of cost-aware and parallel procedures.
- **An optimizer that uses the structure of the problem** can exploit available convexity, known bounds, or a suitable solver. Use this capability when it meets the task's requirements.

Probabilistic Ensembles with Trajectory Sampling (PETS) combines probabilistic dynamics, trajectory sampling, and CEM to select action sequences ([Chua et al., 2018](https://proceedings.neurips.cc/paper_files/paper/2018/hash/3de568f8597b94bda53149c7d7f5958c-Abstract.html)). Check outputs in their final form. Discretization, rounding, projection, or decoding after the solver has finished can change feasibility and quality. Record the change, its cost, and the check performed afterward. If the optimizer uses a model's estimate of an objective or future outcome, test the estimate in the regions where the optimizer actually searches.

### 7.5 Distinguish a predicted outcome from an observed change of state

A system can compare candidate actions by applying known rules, examining possible outcomes in a simulator, or running a model that predicts those outcomes. Real actions change the state or reveal information available for subsequent decisions. The new information can change which actions are appropriate next.

MuZero uses a learned model of an internal state, rewards, policy, and value to guide tree search ([Schrittwieser et al., 2020](https://arxiv.org/abs/1911.08265)). Identify when the system proposes an action, predicts its consequences, changes the state through execution, and decides whether to revise the plan in response to the observed outcome.

Use existing rules or a suitable simulation to compare additional branches. If the simulator or model is reliable over only a short horizon, use shorter runs and revisit decisions as work proceeds. Where a change in the choice of action depends on uncertainty about the outcome, compare several possible outcomes and their relevance to the task. If the modeled benefit improves while the actual benefit stagnates, inspect model behavior for the states and actions selected during the search. If the task allows real measurements, account for execution costs, delay, and whether the state can be duplicated, restored, or reset. [Chapter I, §9](teaching.md#9-establish-evidence-for-the-proposed-improvement-in-actions) discusses when available evidence supports comparing alternative actions. The task determines which actions can be taken. Trying different actions from the same underlying state requires further instrumentation to recreate or restore it.

### 7.6 Combine generation, search, and explicit solvers

A model can propose an initial state, an operation, or a direction. Rules can expose constraints, a search can compare branches, and a solver can compute whatever remains after a candidate is proposed. Model-based generators determine how readily the search reaches a promising region. Evaluators identify which directions warrant further computation. Solvers enforce the conditions they can express. Search can improve the result by using the state of the current instance. DiMSam combined a diffusion-based sampler with task and motion planning ([Fang et al., 2024](https://arxiv.org/abs/2306.13196)).

Assess which combinations actually earn their place. Does a model's initial proposal improve the final solution after the solver finishes? Does search guidance reduce the work needed to find an acceptable answer? How many invalid candidates does enforcing a constraint avoid? Account for the computation and maintenance required to obtain an additional improvement. If a component contributes little to the final result, compare a simpler procedure.

### 7.7 Identify when the runtime cost of a search is justified

Start with the same information for each input and determine whether additional computation produces better completed results. Track which instances benefit. Independently vary the width of the search, depth, number of starting points, accuracy of candidate evaluation, and the number of edit opportunities to locate the source of the gain.

If search reliably produces good results but takes too long online, use the evidence from the search to teach a model to predict the likely initial state, search priority, useful candidates, or a policy that selects actions directly ([Chapter I](targets.md)). Then identify how much work per instance remains valuable. If additional work primarily produces repeated observations, invalid candidates, or proxy-score errors, first address the active limitation in candidate retrieval, search expansion, scoring, or verification.


## 8. Select among available candidates or construct a new result

Once the candidates are available, the questions are which comparison or combination will improve the final answer and how much time to reserve for that work.

### 8.1 Identify what the selection criterion measures

Relevance, generation probability, the probability of a correct answer, task utility, constraint satisfaction, and long-term value support different decisions. Use the interpretation of the score established in [Chapter I](targets.md) to determine how to use it in the available candidate set. An adaptive system can select by utility from the candidates that satisfy the constraints. It can also use a fast estimate to decide which candidate to verify first. Where several dimensions of quality matter, expose each one and choose a known priority order, constraint, or weighting scheme.

Confirm that a score is comparable across the generating, retrieval, or optimization methods that report it. If a score provides only a within-source ranking, consider a common test or rank fusion. Scores used to estimate absolute utility gains or to allocate work between requests need corresponding measurements on a common scale.

### 8.2 Choose among pointwise ranking, pairwise comparisons, and listwise decisions

| Procedure | When to use it | Benefits and limitations |
|---|---|---|
| Rank candidates by scores obtained separately | Independent evaluation is appropriate and the score corresponds to the required order or scale | Supports parallelism, caching, and comparison across sources. Verify reliability for the high-scoring candidates the system will use. |
| Compare pairs of candidates | Relative judgments are easier to obtain than absolute scores | Can focus on the differences that matter. Decide how to choose which pairs to compare, how to handle ties and inconsistent orderings, and how many comparisons to make. |
| Evaluate a list or group | Results depend on the candidates' relationship to one another or on the quality of the entire group | Shared context allows the evaluator to examine relative differences. The result can depend on list size, the order of the candidates, or changes in the group. |
| Rerank in stages | The number of candidates is large and it is costly to score each one in detail | Allows the system to reserve greater effort for promising candidates. Estimate the quality of candidates lost at each stage. |

A cross-encoder or a large language model (LLM) can compare a candidate to the query using information from both. Check the effects of input truncation, the order in which candidates are presented, and the format of the request. Does the evaluation remain reliable when the collection includes new sources? Consider the cost of each run and the quality of the result. If two candidates contend for the leading position, additional local comparisons or verification may be efficient. If the system discards promising candidates on the first pass, inspect how much the first stage retains.

### 8.3 Use answer equivalence to choose between voting, self-consistency, and risk minimization

If several candidate answers or sequences imply the same result, compare voting, weighted voting, and checking which options satisfy the acceptance criterion before counting votes. In self-consistency, the model produces several reasoning paths and selects an answer by its frequency among their final results ([Wang et al., 2023b](https://arxiv.org/abs/2203.11171)).

Identify the decisions that distinguish valid from invalid interpretations of an outcome and the differences the system should preserve among feasible alternatives. Ask whether the candidate's frequency of appearance predicts its correctness. If a task has several valid alternatives, votes may split among them while an incorrect answer accumulates votes from every observation of the same error. Consider which model or branch a measurement came from, how many times each source appears, and the effect of weighting. Decide how to treat ties, dispersed support, or an answer reported only by a few candidates.

Increasing the number of samples can make an estimate of the frequency of a particular answer more precise. It can also increase the chance of finding a useful answer among the candidates. Distinguish these benefits. Independent samples drawn from the same model all reflect the model's systematic assumptions. A search that shares a prefix, edits the previous candidate, or conditions each result on prior candidates must also account for the dependence introduced by that mechanism.

If the task defines a loss or utility for the relationship between candidate and reference outcomes, minimum Bayes risk (MBR) selection estimates the expected loss for each candidate and selects one that minimizes this quantity. [Suzgun et al. (2023)](https://aclanthology.org/2023.findings-acl.262/) used this procedure to rank generated answers. The authors referred to the method as *crowd sampling* in their preprint. Under a loss that is zero when the candidate matches the reference and one otherwise, the expected loss under the empirical distribution is lowest for the most frequent answer. This recovers majority voting. To use more general losses, choose an appropriate reference distribution and specify a useful way to compare the candidates. Account for the cost of the comparisons between candidates and reference samples.

Separate candidates eligible for selection from reference samples used to estimate the objective. The selection set can be restricted to distinct candidates or be chosen to cover different methods. The reference samples, taken with the appropriate weights, must continue to represent the distribution of interest. If the same samples supply both sets, decide how to account for the effects of duplicated candidates, different source counts, and filtering on the risk estimate.

### 8.4 Match process-level signals to their role in the search

A process-level estimate can assess local correctness, progress, or the value of continuing to search from a state ([Chapter I, §5.4](targets.md#54-distinguish-outcome-evaluation-from-process-evaluation)). Choose the appropriate use for each signal: early rejection, retention of a branch, deciding which branch to explore, or assessing a complete answer. [Lightman et al. (2024)](https://proceedings.iclr.cc/paper_files/paper/2024/hash/aca97732e30bcf1303bc22ac3924fd16-Abstract-Conference.html) compared process and outcome supervision and used process-level scores to select completed answers. Consider how an answer's length, the way it is divided into steps, the aggregation rule, and the conditions for completion affect the inference drawn from the score.

| Meaning of a score | How to compare candidates or use the signal | What to check |
|---|---|---|
| Additive cost or payoff for each step | Add the estimates across a sequence. Apply a discount if the task defines one. | Check the units, time horizon, effects of path length, and whether any cost or benefit is counted twice. |
| Average local quality | Compare the average or weighted average over the steps. | Check whether the number and duration of the steps are comparable and whether an average can conceal a critical failure. |
| Every step must meet a fixed condition | Check each step, or prioritize the weakest step for comparison and review | What signal the weakest score represents, and the cost of incorrectly rejecting a useful candidate |
| The system needs the probability that a set of conditions hold together | Combine conditional probabilities through a joint model or use a direct joint estimate | The requested history and event for each term. Multiplying marginal probabilities requires the appropriate independence conditions. |
| The value or probability of success when continuing from a state | Compare promising branches and assess whether and when to stop. | Before propagating the score to earlier states, identify the continuation policy and remaining budget it assumes and the states to which it applies. |

An established scoring rule can be used for ranking when prior observations support its ordering of the actual candidates. An assignment of numerical utility, risk, or success probability needs its own supporting assumptions. Check whether the rule can compare candidates that require different numbers of steps or were evaluated using different step sizes. Use process-level signals to locate problematic stages, then assess the completed result against the task's acceptance criteria.

### 8.5 Test the method on the candidates it will select

A generator or search procedure can direct the system toward parts of the search space where the evaluator gives a high score. Check the evaluator on the candidates that actually reach selection. [Chapter I, §5.5](targets.md#55-establish-which-candidates-the-assessment-covers) addresses whether the evaluator's training data cover the selected candidates. [Leo Gao et al. (2023)](https://proceedings.mlr.press/v202/gao23h.html) showed how a proxy score and a more reliable measure of task performance can diverge as optimization concentrates on the proxy.

Record the generator, retrieval sources, search budget, selection rule, and evaluator version used to produce each result. If any change, inspect the most promising candidates and the errors observed among them. A new source may reach previous limits of the verifier's ability to measure outcomes, or it may need to be evaluated using a different procedure. [Chapter I](targets.md) addresses how to obtain additional evidence or update the evaluator's supervision. Use the resulting information to adjust the existing candidate selection and search.

### 8.6 Treat combination as a new construction step

Candidates can contain complementary facts, partial solutions, assignments to variables, or reusable structures. A rule, solver, or generator can combine them into a new answer. Determine whether the system can identify the parts worth retaining, preserve the relationships among them, and check the resulting answer. Consider the cost of locating matching parts, resolving conflicts, searching over combinations, and verification. An evaluator can only select from the results it is given. Editing and combination produce additional candidates. Compare their effect on final accuracy and record the cost of obtaining them. [Chapter III](joint.md) addresses the structural constraints involved.

## 9. Verify candidates and decide whether to accept an answer, continue, or return another result

Which properties of a candidate need verification? What evidence can establish each property, when can the system obtain it, and how should the outcome affect its next decision?

### 9.1 Identify what each check can establish

| Check | Claim it can support | Conditions and costs |
|---|---|---|
| Format, field, syntax, or type checks | The result conforms to a specified interface or formal language. | Identify the specification and version, what the check covers, and how it treats valid alternatives. |
| Comparison with source material or independent records | The evidence supports a claim, an identity, or a numerical value. | Check the source, date, and correspondence between the record and the claim. Include the cost of obtaining the record. |
| Constraint checks and explicit calculations | The result satisfies the local or global conditions expressed in the check. | Examine the actual inputs, how the model expresses the conditions, whether they are complete, and the numerical tolerances. |
| Execution and tests | The candidate produced a specified result on the inputs and in the environment tested, or passed a given test. | Consider test coverage, dependencies, stability, and the cost of execution and recovery. |
| Formal proof or a checkable certificate | A formal claim holds under stated assumptions, or a certificate confirms a property reported by a solver. | Check how the formal statement corresponds to the task, which parts of verification must be trusted, and the cost of producing and checking the proof or certificate. |
| A learned evaluator, model review, or human judgment | An evaluator assesses correctness, quality, or preference using its capabilities and the stated criteria. | Consider the basis for the judgment, the candidates it will face, false acceptances and rejections, and the cost and time needed for a decision. |
| Feedback from the environment | The stated outcome occurred when the system took the action. | Record which actions can be taken, feedback delay, completeness of observation, and changes in state. |

HyperTree Proof Search combines model-proposed proof steps, search, and checks in a formal environment ([Lample et al., 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/a8901c5e85fb8e1823bbf0f755053672-Abstract-Conference.html)). A design that needs this kind of guarantee must specify the formal claim, its assumptions, and the checking procedure.

State what each check establishes. Once a result passes a format check, its meaning may still need verification. Interpret a passing test in light of the cases it covers. These distinctions help identify the best use of the next computation.

### 9.2 Decide when to check a candidate

Run a check early when it is inexpensive and reliably rules out invalid candidates. When a check is expensive, rank the candidates first and check the most promising ones in order. Check during construction when feedback on a partial result can guide the remaining steps.

Can the system obtain enough evidence at the proposed stage? Compare the cost of each check with the downstream work it can save and the loss from rejecting an acceptable candidate. Determine which candidates remain available if a check fails and which findings can be reused across candidates.

A repeated check can use a cached result when the relevant input, candidate version, rules, source material, and environment still support it. Recheck affected properties when a dependency changes.

### 9.3 Evaluate the checker on the candidates it encounters

A checker may accept a defective candidate or reject one the task permits. Measure its pass rate, false acceptance rate, false rejection rate, and proportion of unresolved cases. Assess the quality of delivered results independently.

As the number of candidates grows, more borderline cases reach the checker. Independently review high-scoring candidates selected by the system and candidates that passed verification. This can distinguish defects in the candidates from gaps in the rules or their coverage. Review rejected and unresolved candidates as well to identify acceptable answers the system lost.

In *Large Language Monkeys*, increased coverage from repeated sampling could translate into better delivered answers on tasks with automatic verification. On tasks without an automatic verifier, selection methods such as majority voting and reward-model scoring tended to plateau after hundreds of samples even as coverage continued to improve ([Brown et al., 2024](https://arxiv.org/abs/2407.21787)).

For incomplete records, stochastic outcomes, or unstable execution, consider targeted additional inputs, repeated execution, complementary records, or human judgment. Judge the value of additional evidence by the acceptance or repair decisions it can change.

### 9.4 Distinguish candidate failure, unresolved checks, and the absence of a result

Preserve enough information to distinguish these outcomes.

- A candidate passed the required checks.
- A candidate violated a specified condition, and the system retained evidence of the failure.
- The available information or checking budget left some properties unresolved.
- A tool, checker, or dependency failed before it could establish the required result.
- All current candidates have failed, or the search has yet to find a candidate.
- No feasible result exists within the formal problem, and the solver has proved this.

A failure with a known location can prompt a repair. An unresolved property can prompt a more thorough check. A tool failure can prompt a retry, recovery, or an alternative check. If candidates run out, the system can expand its sources, restart, or follow another path the task permits. After a proof of infeasibility, check the task data and formalization before reporting the conclusion as the task requires.

### 9.5 Use verification results to guide the next step

Where possible, feedback should identify the failed property, its location, the parts that remain usable, and what still needs confirmation. If the checker returns only a failure signal, compare the value of locating the error with that of changing candidate sources or generating a new answer. If the candidate pool already covers acceptable answers but the system frequently accepts defective ones, prioritize stronger verification.

A model that reviews its own answer or another model's output can supply checkable evidence against explicit criteria. Confirm key claims through source material, computation, execution, or independent judgment. Disagreement between assessments can help identify where further verification is worthwhile.

If a person or another system must take over, confirm that the task permits the handoff. Specify the time available and pass on the candidates, supporting evidence, and unresolved questions.

## 10. Use feedback to repair, rebuild, or obtain a new candidate

Which parts of an existing result are worth keeping? What change does the feedback support, and when does repair offer more than generating a new candidate or searching again?

### 10.1 Match the repair to the error and the available feedback

| Existing result and feedback | Approaches to compare | Benefits and costs |
|---|---|---|
| The content is correct and the required change of representation, units, or format is known. | Normalize, map, or apply a deterministic conversion. | The change is localized and usually inexpensive. Check that it preserves meaning and precision. |
| The location of the error and the required change are reasonably clear. | Edit a component, replace a span, or correct a variable. | Reuse unaffected parts and recheck relationships the edit may have changed. |
| The candidate is close to feasible, and both the constraints and the cost of a change can be computed. | Project onto the feasible set, repair constraint violations, or solve the affected part again. | A reliable procedure can enforce the conditions. It adds computation and may worsen the original objective. |
| Execution or testing locates a failure. | Revise the candidate using the observed result, then rerun the relevant checks. | The repair addresses an observed error. Its value depends on feedback coverage, the cost of repeat execution, and serial delay. |
| The error is hard to locate and the current candidate restricts further progress. | Generate again from another starting point, source, or set of conditions. | The system can reach different answers, at the cost of repeating some work and verifying the new result. |
| Several partial solutions contain complementary parts. | Keep the useful parts and combine them or rebuild the answer. | A new complete solution may become available. Check that its parts remain consistent. |

The distance, cost, or priority used for projection and local repair should reflect the delivery requirements. A repair that reduces a constraint violation can lower quality on another dimension. Assess the revised candidate against the full task objective.

### 10.2 Identify the feedback available at inference time

Feedback may come from a rule violation, an execution result, a discrepancy in source material, an interaction the user permits, or an independent evaluation. The same model or another model can also propose a revision.

Self-Refine uses model feedback to revise an output over several rounds ([Madaan et al., 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91edff07232fb1b55a505a9e9f6c0ff3-Abstract-Conference.html)). Self-Debugging studies the use of program execution, tests, and explanations to revise generated programs ([X. Chen et al., 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/2460396f2d0d421885997dd1612ac56b-Abstract-Conference.html)). For the task at hand, identify which feedback is available, which errors it can detect, and what it costs to obtain.

Some feedback establishes the location of a failure. Other feedback suggests a direction to try. Record actual execution results separately from a model's account of what may have happened so that each revision has an identifiable basis.

### 10.3 Keep the better version and measure both repairs and regressions

Keep the original candidate, the checks performed, each revision, and the cumulative cost. First check whether the revision meets every mandatory requirement. If it does, weigh the errors it corrects against any it introduces under the task’s criteria. Replace the incumbent only if the revision is better overall. If different components propose, check, and accept revisions, [Chapter X, §10.4](../system/coordination.md#104-choose-between-selecting-several-candidates-and-revising-an-existing-one) specifies what the component accepting the replacement must receive.

Measure each of the following outcomes.

- An initially unacceptable answer becomes acceptable.
- An initially acceptable answer becomes unacceptable.
- Both answers are acceptable, but their task quality or cost differs.
- Further rounds change the net benefit and cumulative latency.

For the same requests and the same binary acceptance criterion, the net change in the acceptance rate equals the share of all requests repaired minus the share of all requests made worse, counting only changes in acceptance status. This breakdown can inform when to trigger a repair and when to stop.

[Huang et al. (2024)](https://proceedings.iclr.cc/paper_files/paper/2024/hash/8b4add8b0aa8749d80a34ca5d941c355-Abstract-Conference.html) identified limits to self-correction based on internal judgments, including cases in which revisions reduced performance for the reasoning tasks and models studied. The feedback available and the evaluation protocol matter to that conclusion. Compare the proposed repair procedure with resampling, selecting among candidates, and improving the first answer, each under the same total budget. Use stopping criteria that the deployed system can actually evaluate.

### 10.4 Preserve the state an agent needs for its next attempt

An agent can use source material, tool results, execution feedback, and existing candidates to choose its next step. Its value depends on obtaining useful new information, constructing candidates that address the task, checking them reliably, and coordinating those operations.

For each attempt, keep the current task, the observed state, the candidate or action, the actual response, confirmed properties, open questions, and remaining budget. If an action changes the environment, determine whether to continue from the new state or use a permitted reset or replay. These choices affect which observations can support comparisons between candidates.

Reflexion records task feedback as text that an agent can use on later attempts without updating its model parameters on each attempt ([Shinn et al., 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1b44b878bb782e6954cd888628510e90-Abstract-Conference.html)). Check whether the record still applies in the current state and whether a later attempt avoids earlier failures. [Chapter I, §§7–8](teaching.md#7-use-teachers-to-acquire-and-improve-capabilities) discusses how these trajectories can support teacher labeling, student learning, and later updates to model parameters.

### 10.5 Decide whether to continue, restart, or stop

Continue a repair when the feedback locates a problem, the relevant part can be changed, and a reliable check can assess the change. If revisions repeatedly reach the same state, feedback gives no new way to distinguish alternatives, or the answer oscillates between versions, compare changing the starting point or source with stopping.

Stop when the result meets the requirements, a necessary proof is complete, the expected benefit of further work is too small, or the budget runs out. Retain the best result that meets the requirements and state the conditions under which it applies. Use the task's permitted procedure if it calls for a no-result response or a handoff.
