# Compute allocation and stopping

Chapter XIII · [§§1–5](reuse.md) · [§§6–8](refine.md) · §§9–11 · [§§12–16](cost.md)

## 9. Allocate computation across cases and stages

**How much computation should a case receive initially, what share goes to each stage, and when may the system redirect the remainder to a more valuable operation?**

Start with actual controls, such as candidate count, search depth, iterations, numerical precision, verification calls, generation length, or another exposed setting. State the product and resource use of each change. Allocate budgets to executable operations.

### 9.1 Specify the delivery minimum, initial allocation, and limits on additional work

| Budget component | What to determine | Purpose |
|---|---|---|
| Cost to the first deliverable | Necessary stages for a complete product satisfying current checks | Protect the work needed for initial delivery |
| Initial allocation | Work at entry and first inspection point | Determine what state exists before adaptive allocation |
| Increments and total cap | Permitted operations and maximum cumulative time, calls, expense, and resources | Bound exposure per increment and per request |
| Finishing reserve | Resources for final checking, selection, output construction, serialization, and delivery | Prevent earlier stages from consuming the delivery budget |

The first-delivery requirement can have a guaranteed upper bound or an estimate from operating data. State which. If it approaches the total cap, revisit the solver, reduce input size while preserving necessary task information, or choose an already permitted delivery form. If requirements must change, identify the difference for the task owner. A budget controller can redistribute only the available computational opportunities.

Per-case quality floors, deadlines, and authorized spending limits constrain each allocation. Average budget or quality targets can permit transfers among cases. Keep both levels visible to determine which case may receive more and whose allocation it will use.

### 9.2 Start with a fixed budget when benefits are stable or progress signals are weak

A fixed budget can prescribe operations or resources, such as a fixed number of candidates with scores, a fixed iteration tier, or a solver work limit. It suits comparable requests with similar needs, an indivisible service call, uninterpretable intermediate states, demands for predictable control, or control overhead approaching potential savings. It offers a clear rule, comparable runs, and few additional components.

Heterogeneous cases create waste and premature termination. Measure the fractions already qualified early, still improving near the cap, and unfinished at exhaustion, with their reasons. Coexisting early successes and late gains support adaptation when the system can distinguish them before or during execution.

Also bound delivery time. Candidate length, input size, and load change elapsed time for a fixed amount of work, as section 12 explains. A fixed computational tier can operate under additional hard time and spending limits.

### 9.3 Select a case-specific tier at entry when evidence is already available

At entry, object count, constraint size, error tolerance, output allowance, historical performance on comparable cases, or a cheap budget predictor may reveal scale or the potential benefit of more work.

Define a few meaningful tiers, then learn or specify the rule for selecting them. This can be easier to interpret than predicting arbitrary step counts. For each tier, give a complete runnable configuration and the permitted next move if insufficient. Tiers can change total compute or its division among search, scoring, and repair.

Learned allocation needs observations of results under different budgets. Predicting expected or marginal reward is one method. Count the cost of obtaining feedback and learning budget–outcome relationships. If only one budget has been logged, obtain evidence distinguishing the proposed tiers. [Damani et al. (2025)](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ff414825df833edb8b1839e3d5d495e9-Abstract-Conference.html)

Predict the improvement from a particular tier relative to the current one. Difficulty can be an input, but the decision depends on the model's capability. Repeated concentration of resources on cases with negligible gain calls for a different gain estimate or type of continuation.

### 9.4 Add resources in stages when intermediate results change the next decision

Run a meaningful block, inspect its products, and choose continuation, a different operation, or termination. This suits interfaces supporting continuation, candidate retention, or state recovery, and stages that expose a specific remaining gap.

For each increment, define the minimum block, input state, resulting signal, latest start time, and deliverable if it fails. Very small blocks inflate control and scheduling overhead. Large ones delay stopping after sufficient results and leave fewer opportunities to finish on time.

Generative solvers may have distinct reasoning and answer phases. The s1 budget-forcing method illustrates controlling reasoning length through phase-ending and continuation signals. Verify that the actual model and service support the transitions, and reserve a budget for forming the answer. A total token limit caps generation but can truncate the needed output without an explicit finishing procedure. [Muennighoff et al. (2025)](https://aclanthology.org/2025.emnlp-main.1025/)

Staging can stop completed work and redirect capacity toward improvement. Count state management, benefit estimation, and scheduling. If the signal rarely changes a decision or the benefit is smaller than control cost, use a few fixed stages.

### 9.5 Allocate shares to candidate construction, deeper solution, scoring, and verification

| Limitation established by validation or current work | Share to increase | What to preserve |
|---|---|---|
| Low coverage and few valid candidates | Additional candidates, different starts, or new branches | Resources to complete and compare candidates |
| Promising directions remain unfinished or imprecise | Branch depth, iteration, refinement, or repair | Current complete candidate and its valid state |
| Several useful candidates exist but selection often fails | Better scoring, comparisons, or targeted checks | Final-outcome evidence that can reveal improved selection |
| Feasibility or format frequently prevents delivery | Feasibility restoration, execution checks, or structural repair | Resources for checks after repair |

Shares can be fixed or reallocated at stage boundaries. Limit the downstream work one stage creates. Increasing candidate count also increases completion, scoring, and verification costs. More precise scoring helps only if the set contains a worthwhile answer.

In mathematical reasoning experiments, the relative benefits of sequential revision, parallel sampling, and search varied by problem and budget. At one quarter of the generation budget, adaptive revision outperformed the reported best-of-$N$ reference, while adaptive search came close to it. A separate comparison matched estimated total pretraining and inference computation. Under some inference workloads, additional inference for the smaller model outperformed a model with 14 times as many parameters on problems the smaller model could sometimes solve. With more inference tokens relative to pretraining tokens, investing in the larger model became more favorable for harder problems. Choose the mixture for the particular model and task and retain evidence for changing it. [Snell et al. (2025)](https://proceedings.iclr.cc/paper_files/paper/2025/hash/1b623663fd9b874366f3ce019fdfdd44-Abstract-Conference.html)

### 9.6 Choose sequential or parallel work according to dependencies

Sequential continuation uses just-obtained candidates, constraint checks, or search state. It can avoid launching unnecessary work, but the request waits for the dependency chain.

Parallel work suits independent, promising starts and enough simultaneous resources. It can shorten time to several candidates while consuming cumulative work and peak capacity early. Decide whether to wait for all branches, select after a specified number of complete results, or end remaining branches once delivery qualifies.

A mixed strategy can explore in parallel and refine selected candidates, or secure one deliverable before launching limited alternatives. Choose from complementary coverage, dependence on comparisons, peak capacity, and the ability to cancel outstanding work. Reduce width when branches duplicate one another and selection is stable. Shift work toward independent exploration when one path stalls and different starts still help.

Asynchronous collection changes the candidate set. Accepting the earliest completions favors fast paths. If runtime correlates with answer type or quality, assess the effect on selection. Statistical stopping rules for agreement or another statistic must reflect actual collection, cancellation, and filtering.

### 9.7 Constrain individual requests and the batch under a shared budget

For a known batch of independent requests, vary allocations within the total while preserving per-request minimum processing, deadline, and cap. If cases share constraints or require joint delivery, define the joint unit in [Chapter III](../formulation/joint.md) before allocating internal resources.

For ongoing arrivals, use remaining budget and current pressure. Continuing one request consumes time and capacity others could use. Specify the optional search, candidates, refinement rounds, or other adjustable work reduced at high load. Protect necessary processing and finishing reserves.

A constrained allocation for a known batch differs from a learned mapping that meets an expected budget over a specified request distribution. The latter can be cheaper to deploy, but distribution shifts change actual totals. Retain per-case hard limits and cumulative controls, and review the policy after changes in request mix, peaks, or overruns. [Damani et al. (2025)](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ff414825df833edb8b1839e3d5d495e9-Abstract-Conference.html)

### 9.8 Include control cost and deployability in the adoption decision

Compare reuse of existing state, cheap rules, and learned benefit predictors. Determine which main distinctions a rule already captures, which allocations a predictor changes, and whether savings or quality gains pay for prediction, state maintenance, and updates.

Check that inputs exist at decision time. True answers, completed searches, or extensive offline sampling may support research. A deployed controller needs current observations or completed work. Snell and colleagues estimated difficulty by averaging a verifier's scores on 2,048 sampled answers per problem. Their compute comparison excluded the cost of estimating difficulty. Establish an affordable operational substitute before adopting the reported allocation. [Snell et al. (2025)](https://proceedings.iclr.cc/paper_files/paper/2025/hash/1b623663fd9b874366f3ce019fdfdd44-Abstract-Conference.html)

Specify the initial tier, which component can authorize each increment, its size, reallocation triggers, and cumulative cap. Keep a fixed allocation when prediction lacks support, the interface cannot execute the rule, or overhead is excessive. Expand a dynamic policy after demonstrating reproducible net benefit.

## 10. Adjust investment from progress and the value of additional computation

**Given the current result and remaining resources, which additional operation is most likely to improve delivery, and when can the system stop investing?**

Elapsed time, apparent difficulty, and the expected gain from the next operation describe different things. Identify the gap and candidate operations first. Then choose available signals and a rule for allocating work.

### 10.1 Describe progress relative to the result deliverable now

Record which complete product exists, what it lacks, and what the last computation changed. A solver can report a feasible solution, objective, valid bound, violations, and unexplored states. A candidate procedure can report finished candidates and branches, their differences, scores, and checks. Iterative estimation can report precision-related error measures and changes. Treat a generated fragment as a stage product only if its consumer can use it.

Keep internal state for continuation, recovery, and diagnosis separate from delivery state, which establishes what can be returned under the agreement. Substantial search may remain after an acceptable result exists. Changing internal indicators may also coexist with no deliverable.

Prefer state already exposed by components. Before adding a sophisticated progress predictor, specify the decision it would change and the resulting saving or quality improvement.

### 10.2 Match each additional operation to a limitation it can address

| Visible state | Possible next block | Basis for choosing it |
|---|---|---|
| Direction is promising, some steps unfinished | Extend the branch or continue the solver | Completion probability, remaining work, and deadline support continuation |
| Similar candidates lack a discriminating comparison | Targeted comparison, execution check, or more precise score | The new check distinguishes candidates where existing checks repeat information |
| A branch stalls but alternative starts have succeeded | Restart branches, change starts, or widen search | Added coverage is worth more than continuing the old branch |
| Candidate is close to feasibility or required accuracy | Repair locally, increase precision, or tighten tolerance | Error or violation is identifiable and can be rechecked |
| Result already satisfies delivery requirements | Assess whether further quality is valuable | Task value and resource expense support the increment |

These operations use current inputs, candidates, and computational state. If improvement needs a new external fact, measurement, or real action outcome, name the missing information and refer it to Chapters XII and XVI. More processing of the same material is appropriate when use of that material is the limitation.

### 10.3 Estimate conditional benefit for the delivered result

Let $h$ denote the observable state when a deliverable exists, and let $a$ denote a possible additional operation. The quantity of interest is

$$
\Delta(a\mid h)
=\mathbb{E}\!\left[
\text{task loss if delivered now}
-\text{task loss after }a\text{, selection, and verification}
\mid h
\right].
$$

A new candidate, higher internal score, or longer reasoning trace contributes through a difference in what the system eventually selects, checks, and delivers.

If no deliverable exists, use the task-defined loss of an incomplete outcome or fallback as the baseline. If that loss is undefined, protect the work needed for a first valid result before comparing further improvement. The expectation includes failed execution, rejected candidates, and continued use of the incumbent.

Feasibility, deadlines, and expense caps determine permissible operations. Among those, compare expected benefit, added expense, latency, and displacement of other requests. Compute net benefit when the task supplies a common utility or cost conversion. Otherwise retain the separate constraints.

Selecting computations can be treated as a decision about improving the final choice. Practical approximations include empirical curves at several tiers, conditional benefit estimates, and simple rules. State the outcomes used to estimate benefit, applicable inputs, and prediction cost. A globally optimal controller is unnecessary for a useful allocation. [Hay et al. (2012)](https://proceedings.mlr.press/r10/hay12a.html)

### 10.4 Estimate difficulty, failure cause, and continuation benefit separately

Low success can reflect poor search coverage, unfinished promising paths, inability to select a good answer already found, or lack of model capability. These point respectively to broader search, longer solution, better selection, or a different route.

Use input features to select an initial tier, then update it from coverage, check results, changes in search bounds, and failure types. Bind a prediction to a particular operation and work unit, such as generating and scoring another group of candidates. A difficulty label alone leaves the choice unresolved.

Errors in marginal-return estimates can misallocate substantial budgets to low-success cases that barely improve. Limit exposure with a few tiers, per-case caps, and staged reassessment. When a class continues to yield little, check capability coverage, the chosen increment, and benefit estimation separately. Identify an operation that could still help before assigning it more resources. [Damani et al. (2025)](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ff414825df833edb8b1839e3d5d495e9-Abstract-Conference.html)

### 10.5 Define what confidence, entropy, and process scores predict

Cheap proxies can screen opportunities to continue. Concentration of a token distribution describes a local generation choice. Process rewards might predict local correctness or expected subsequent task reward. A final evaluator faces the complete candidate and requirements. Determine each signal's training or construction target.

Deep Think with Confidence (DeepConf) uses windowed statistics of local token confidence to identify less promising reasoning traces and stop branches during generation. This requires access to the probabilities, alternative branches, and a transferable relation between confidence and trace quality. Count completed traces needed to set a starting threshold, signal computation, and actual cancellation. [Fu et al. (2026)](https://proceedings.iclr.cc/paper_files/paper/2026/hash/98257285340854262185500e59bc0f28-Abstract-Conference.html)

A signal that ranks alternative branches can allocate branch work. Ending the entire task also requires a complete product and delivery evidence. Set pruning and final stopping conditions accordingly.

Check the proxy relationship for the intended model, prompt, task, and budget range. After changes, score distributions and the relation of low-confidence regions to correctness can shift. Recalibrate thresholds or restore a simpler policy when the relationship changes.

### 10.6 Identify the event controlled by agreement or statistical risk

Stable answers can reduce the value of further comparison. Adaptive-Consistency compares the two most frequent sampled answers. Its beta approximation estimates the posterior probability that the current leader has the higher sampling probability and stops when that probability reaches the chosen threshold. This requires a reliable equivalence relation for answers, separating differences in expression from consequential differences in results. [Aggarwal et al. (2023)](https://aclanthology.org/2023.emnlp-main.761/)

Independent draws from one model and input can repeat the same systematic mistake. Branches grown from the same sampled reasoning prefix also share early random decisions. Describe sample dependence and answer quality separately. A clear leader can occur even when no answer receives half the votes. The stopping statistic concerns relative sampling probabilities. A future finite sample can select another answer, and delivery still requires evidence that the selected answer is adequate. Changing prompts, branching rules, or sampling procedures can invalidate the statistical model.

Calibrated stopping thresholds are possible when reduced computation can be related to a defined population quality constraint. Confident Adaptive Language Modeling (CALM) sets a tolerance $\delta$ for the expected sequence-level textual distance from the full model or the increase in task risk. With independent and identically distributed requests, the specified bounded loss, valid tests of the candidate thresholds, and control of the family-wise error rate at $\epsilon$, the calibration procedure selects a threshold satisfying the population criterion with probability at least $1-\epsilon$ over calibration samples. Specify the quality measure, covered requests, tolerance, and acceptable calibration failure probability. [Schuster et al. (2022)](https://papers.nips.cc/paper_files/paper/2022/hash/6fac9e316a4ae75ea244ddcef1982c71-Abstract-Conference.html)

Average population risk, subgroup risk, and executable correctness for an individual result serve different requirements. Choose the evidence that matches delivery and reassess after distribution, model, or policy changes.

### 10.7 Assess progress over meaningful blocks and preserve better completed results

A new deliverable may require completing a candidate, finishing an optimization round, checking a joint constraint, or reaching sufficient search depth. Before treating one unproductive step as stagnation, identify the next observable product.

A myopic policy based on immediate gains from each computation can stop too soon when several computations must combine to change selection. Use a minimum block, short continuation plan, or known stage boundary where warranted. Larger increments still need to fit the total budget and deadline. [Hay et al. (2012)](https://proceedings.mlr.press/r10/hay12a.html)

Preserve completed candidates and checks while extending computation. With an exact objective and confirmed feasibility, replacing a candidate only after a genuine objective improvement preserves quality on that measure. With learned scoring, retain the candidates and supporting scores. Describe an improvement as a preference under the current rule.

Deeper search can expose rare high-scoring candidates. If proxy scores rise while task performance stagnates or declines, adjust scoring, search range, or budget from measured quality–budget behavior, then reassess the next operation. [Chapter XI](../system/learning.md) covers the associated learning objectives.

### 10.8 Continue, reallocate, or stop according to marginal benefit

At each boundary ask whether delivery requirements hold, whether any available operation can address the remaining gap, and how its benefit compares with cost.

**Continue the current operation** when recent or comparable states show continuing improvement, the next block fits the budget, and its products can still be selected and checked.

**Switch operations or redistribute the budget** when the current marginal gain declines and another operation addresses the gap. Retain existing products and count startup, state conversion, and revalidation.

**End the solve** when a deliverable exists and further improvement has little value, no allowed operation has evidence of benefit, or only the finishing reserve remains. Record the specific reason so subsequent analysis can distinguish insufficient budget, missing capability, and poor allocation.

Adopt adaptation from the delivered quality and resources saved after decisions actually change. Better progress prediction that leaves every action unchanged rarely pays for greater operational complexity. Validation compares complete policies. Supply the candidates, applicable conditions, and grounds for revision.

## 11. Set stopping conditions and return the current valid result

**Which events end computation, which result will be returned, and what evidence identifies the requirements it has met?**

Meeting a quality target may permit early completion. Resource limits require timely finishing. Cancellation and exceptions also need defined outcomes. For each event, determine what the solver can actually provide when it occurs.

### 11.1 Match each stopping event to the result claim it supports

| Stopping event | What it establishes | What delivery still needs |
|---|---|---|
| Fixed steps completed | Prescribed procedure finished | Product meets format, constraints, and task quality |
| Required check passed or quality target reached | Stated check or measure met its target | Coverage, evidence, and conditions |
| Required error bound or optimality gap reached | Specified precision under the relevant problem and assumptions | Valid bound, numerical tolerances, and result version |
| Insufficient expected additional benefit | Weak case for further work under current evidence | Retained result and unresolved gap |
| Time, expense, or resource cap exhausted | Authorized computation ended | Whether a deliverable exists and permitted next handling |
| External cancellation, numerical issue, or tool exception | The specified event interrupted the procedure | Completed products, unfinished work, and recoverable state |

Several events can apply. Preserve the first terminating reason as well as quality achieved. Distinguish fixed completion, reaching a target, and exhaustion to diagnose normal completion, insufficient computation, and inadequate capability.

### 11.2 Match interruptible or contract solvers to the deadline

Use an interruptible **anytime algorithm** when cancellation may arrive at any time, deadlines vary, or delivery can precede further improvement. Its useful interruptibility begins after it has produced the first qualifying result. Identify when that occurs, safe interruption points thereafter, and time needed to retrieve the result.

A **contract algorithm** receives its budget before starting and plans its search, iteration, or stage shares around it. This suits relatively stable deadlines when advance allocation has value. Check the solver interface for what an early interruption can return. [Zilberstein (1995)](https://ijcai.org/proceedings/1995/0203.pdf)

Check interruptibility end to end. Saved component state is insufficient if subsequent selection, checks, or output construction remain unfinished. For prompt delivery, consider completing an inexpensive path through every required stage before improving its result.

This separates time to a deliverable from subsequent solution time but consumes resources for the first result, storage, and rechecking. Preserve a complete joint solution when required. For permitted partial delivery, specify consistency relations among parts.

### 11.3 Define independent retention and replacement of finished products

The **incumbent** in optimization is generally the best feasible solution available. For prediction or generation, state the rule that identifies the currently retained candidate. Working state can change continuously while replacement of a deliverable has specific conditions.

Replace only after producing a complete output, finishing required checks, and selecting the new result under the established rule. Keep new branches, pending corrections, and candidates under verification separate. Confirm whether an exception still allows retrieval of the current solution. If it does not, save products at supported checkpoints or completed stage boundaries.

With a checkable exact objective, preserve successively better feasible solutions. For predictions whose correctness is known later, preserve a result that passed runtime checks and is supported by a validated model or selection rule. Keep the statistical evidence applicable to that result.

Bind the retained product to its input, model, constraint, and source versions. After a change, check applicability before delivery or improvement. If final selection among finished candidates remains necessary, reserve resources for it and retain an immediately returnable incumbent.

### 11.4 Choose feasibility, error, and optimality stopping conditions to match the task

Stop on finding a qualifying solution if the task requires only feasibility or an acceptable objective. A required approximation error or distance from optimality needs an appropriate bound, estimate, or statistical justification.

For minimization, let $U$ be a feasible objective value, $L$ a valid global lower bound, and $f^*$ the optimal objective. If

$$
L\leq f^*\leq U,
$$

then $U-L$ bounds the current objective's excess above the optimum. State the denominator for a relative gap. Near zero or across a sign change, an absolute gap may be easier to relate to the requirement. Gurobi distinguishes incumbent objective, bound, and relative mixed-integer programming (MIP) gap, with special cases for missing solutions, unavailable bounds, or a zero incumbent objective. [Chapter X, section 9.6](../system/coordination.md#96-return-the-incumbent-feasibility-and-evidence-for-quality-at-the-correct-scope) gives a relative-gap example. [Gurobi Optimization (2026c)](https://docs.gurobi.com/projects/optimizer/en/current/reference/attributes/model.html)

Global bounds support a global gap. Local optimality conditions support local conclusions under their assumptions. A residual measures satisfaction of an equation or constraint. Converting it to solution error needs stability or other error-estimation conditions. Distinguish sampling error from uncertainty in the target distribution.

Obtaining a good feasible solution and proving near-optimality may have very different costs. Make certification optional if the task needs only feasibility. Budget it as necessary when a bound or certificate must accompany delivery. Record operational requirements and numerical tolerances with the claim.

### 11.5 Combine termination status, solution availability, and quality attributes

A solver status describes a run. The application must also inspect whether a solution exists, its quality, and available bounds. Gurobi's status codes, model attributes, and quality attributes illustrate this division. [Gurobi Optimization (2026a)](https://docs.gurobi.com/projects/optimizer/en/current/reference/numericcodes/statuscodes.html) [Gurobi Optimization (2026c)](https://docs.gurobi.com/projects/optimizer/en/current/reference/attributes/model.html) [Gurobi Optimization (2026d)](https://docs.gurobi.com/projects/optimizer/en/current/reference/attributes/quality.html)

| Solver status | What to read or establish | Delivery decision |
|---|---|---|
| Optimal or specified target reached | Current solution, tolerances, objective, and constraints | Return the result with its achieved status |
| Time, node, or work limit | Number of stored solutions, current quality, and bound | Return a qualifying solution if available, retaining the limit as termination reason |
| User or upstream cancellation | Completed products and checks before cancellation | Return a result or status only, as agreed |
| Suboptimal or numerical issue | Violations, residuals, bound reliability, and actual exception | Deliver, repair, or take an allowed alternative based on confirmed quality |
| Proven infeasible | Full problem and conditions to which proof applies | Return infeasibility and the required supporting evidence |
| No qualifying solution found in this run | Search covered and stopping reason | Report the state and take the permitted path |

Depending on the class and run status, the interface may expose `SolCount`, `ObjVal`, `ObjBound`, `MIPGap`, or maximum constraint violation. Confirm availability in the version being used.

Execution completed, specified tests passed, and a formal constraint holds are distinct claims. Ultimate correctness depends on the test coverage, specification, or later observed outcomes. Provide the scope of the evidence so the consumer knows what it can do next.

### 11.6 End optional computation before the delivery deadline

Time until delivery must cover continued solving, cancellation and cleanup, final checks, answer construction, and transfer. The allowance for more work is

$$
\text{time available for additional work}
=\text{time remaining until delivery}
-\text{reserve for required finishing and delivery}.
$$

Derive the reserve from operating behavior. Specify whether it is a guaranteed upper bound or an estimate under a stated load. Include completion and cancellation overhead for the proposed operation. If it cannot finish in time, choose a smaller block, return the incumbent, or use another permitted arrangement.

Gurobi documents that work can continue after `TimeLimit` or `WorkLimit` to finish termination and update attributes. For remote or asynchronous calls, establish when cancellation actually takes effect. Set internal limits before the application deadline. [Gurobi Optimization (2026b)](https://docs.gurobi.com/projects/optimizer/en/current/reference/parameters.html)

A hard deadline requires a permitted product or status by its cutoff. A soft deadline allows some delay whose cost belongs in the continuation decision. Time to a first fragment, first complete result, and final completion are distinct. Budget to the event the consumer requires.

### 11.7 Define different returns for exhaustion, cancellation, and exceptions

**At exhaustion**, stop launching optional work, retrieve the retained product, and finish necessary checks and delivery. If no qualifying result exists, use the agreed status or alternative. A partial result, delayed processing, or alternative handling must have a defined task meaning.

**At cancellation**, stop new work in accordance with the interface and determine which launched operations continue and which state should be preserved. Associate late completions with the original request identifier and version to avoid mixing them with a resubmission. The delivery agreement determines whether a completed result should still be returned.

**On numerical or tool failure**, preserve finished results and checks and identify the failed stage. If repair fits the remaining budget, define the object and the scope of rechecking. If recovery costs too much, take the established termination path.

Save recoverable state separately from the deliverable. Before resuming, check compatibility of inputs, constraints, model, and solver configuration. Charge validation and state conversion to the new budget. Engineering implements persistence and service control.

### 11.8 Deliver the result, status, and evidence together

A concise outward response can be backed by a record with the following information.

- **Returned product.** The complete selected result or a permitted partial result, infeasibility conclusion, or incomplete status.
- **Applicability.** Input, objects, model, constraints, source versions, and necessary validity conditions.
- **Achieved properties.** Per-case checks, feasibility, error or optimality bounds, or applicable predictive-quality evidence.
- **Termination reason.** Target met, fixed procedure finished, weak continuation value, budget exhausted, cancellation, or exception.
- **Actual computation and remaining gap.** Main resources consumed, unfinished work, and state required to continue.

Use the same result semantics after normal completion and exhaustion. For transfer to a responder or fallback, or waiting for extra information, supply the triggering status and retained product to Chapters XIV or XVI as appropriate. The engineer should be able to identify the event, retrieve the result, finish the required checks within the remaining resources, and return a specific status when requirements remain unmet.
