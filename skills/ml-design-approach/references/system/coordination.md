# Repair, verification, parallel work and tools

Chapter X · [§§1–4](interfaces.md) · [§§5–8](pipelines.md) · §§9–12 · [§§13–16](dependencies.md)

## 9. Construct a solution, repair feasibility, and improve the objective

**What initial result should the system produce, what computation can complete or repair it, what should survive each iteration, and when is it ready to deliver?**

### 9.1 Specify how complete the initial construction is

When a rule, model, search, or solver can propose candidates and an objective or constraints can be evaluated, consider construction followed by postprocessing. The constructor might return a full solution, a partial variable assignment, a structural skeleton, an action sequence, or several candidates. Identify properties guaranteed by construction and those still requiring evidence.

For a partial solution, identify assigned and unassigned variables and whether later operations may revise early choices. A complete candidate still needs object correspondence and status for checking, comparison, and modification. Earlier chapters establish inputs and supervision for a learned constructor. Here the choice is what it actually returns.

Construction supplies an object quickly and focuses expensive work on the remainder. Its benefit depends on that remaining work. Compare candidates after completion or repair, accounting for construction time, initial objective, repairability, and freedom retained.

### 9.2 Distinguish warm starts, suggestions, and fixed commitments

| Use of the initial output | How the consumer treats it | Retained choices and cost |
|---|---|---|
| Complete or partial warm start | Try to obtain an initial feasible solution, then solve the original problem | May deliver a usable solution earlier. Validation and completion take time. |
| Value hint, ranking, or priority | Guide search while retaining other legal choices | Changes allocation of search, at the cost of prediction and feature calculation |
| Fix variables or structure | Complete or optimize the remaining variables subject to those commitments | Shrinks the subproblem and may exclude feasible or better solutions |
| Restrict a neighborhood or permitted edits | Search only the portion allowed to change now | Concentrates improvement. Other rounds or paths must address changes outside it. |
| Exclude candidates or branches | Continue in the remaining space | Saves work. Exclusion needs justification and a stated recovery path. |

In Gurobi, a mixed-integer programming (MIP) start supplies values from which the solver attempts to obtain an initial feasible solution. A variable hint guides search. To fix a variable, set its bounds accordingly. The same predicted value has different consequences through these interfaces ([Gurobi Optimization, 2026b](https://support.gurobi.com/hc/en-us/articles/20410834783377-What-are-the-differences-between-MIP-Starts-and-Variable-Hints)).

Learning can also guide internal solver choices. Learned branching or candidate priorities delegate a local decision while the solver maintains legal branches, valid bounds, and stopping status ([Gasse et al., 2019](https://papers.nips.cc/paper/2019/hash/d14c2267d848abeb81fd590f371d39bd-Abstract.html), and [Nair et al., 2020](https://arxiv.org/abs/2012.13349)). Preserving the full search space and valid bounding and pruning rules preserves the original algorithm's route to a proof. Report the actual status reached within the available budget.

### 9.3 Design completion, repair under original constraints, and relaxation separately

Completion fills unspecified parts of a result. In Neural Diving, a solver completes several proposed partial integer assignments as separate subproblems ([Nair et al., 2020](https://arxiv.org/abs/2012.13349)). Return the complete solution, a conclusion that this assignment cannot be completed, or an unfinished status. If one assignment fails, try another, release some commitments, or solve the complete problem.

Repair changes candidate values to satisfy the original requirements. Define what may change, what must remain, which constraints were violated, and the repair objective. A repair may minimize change, prioritize necessary constraints, or optimize the task objective among feasible results. Set the priority of these requirements in the delivery conditions.

Relaxation changes the admissible set. If the task allows a concession on a soft constraint, record the affected condition, its magnitude, and its cost before solving the revised problem. Gurobi's feasibility relaxation constructs a modified model using chosen bounds, constraints, and penalties. Infeasibility analysis can also identify an irreducible inconsistent subsystem for diagnosis ([Gurobi Optimization, 2026d](https://docs.gurobi.com/projects/optimizer/en/current/features/infeasibility.html)).

Report the completed scope and changes. A consumer needs to know whether the result is feasible for the original problem, completes a restricted assignment, or solves a revised problem with an authorized concession.

### 9.4 Choose projection, constraint completion, or structured correction

If the feasible set, distance, and constraints can be evaluated, one option is to project the candidate onto the set. The distance should reflect variable scales, modification costs, or the preference for preserving the original candidate. Minimizing distance and optimizing the primary task objective answer different questions. Choose according to the deliverable.

Usable equality structure can allow prediction of some variables and calculation of the rest. Deep Constraint Completion and Correction (DC3) combines partial prediction, equality completion, and correction of inequality violations ([Donti et al., 2021](https://arxiv.org/abs/2104.12225)). Check that completion is possible, which equalities survive the corrections, and the residual violations that remain.

After a finite number of corrections, apply the agreed tolerances and full checks. Return residual violations, numerical difficulties, or incomplete status so the consumer can continue solving or use a retained alternative. A soft penalty, a local descent step, and a feasibility check do different jobs.

Explicit structure can help turn a learned output into a feasible result. Count the added computation, difficulty of projection or repair, and change to the objective. If repair costs nearly as much as full solving, compare constrained construction, fewer early commitments, or solving the original problem directly.

### 9.5 Use neighborhoods and feedback to improve a feasible solution

Given a feasible solution and time to improve it, select a subset of variables, structure, or actions to modify and search that neighborhood. A learned model can choose the neighborhood and a rule or solver can process it. Alternatively, a model can propose an edit and deterministic computation can evaluate it.

Learned large neighborhood search separates choosing which variables to release, using the instance and current solution, from solving the resulting subproblem with an established solver ([Sonnerat et al., 2021](https://arxiv.org/abs/2107.10201)). Larger neighborhoods admit more changes and may cost more per iteration. Adjust size and selection using instance scale, time available, and observed improvements.

Retain the accepted solution and its objective value. Check each new candidate against the full constraints and the same objective before replacing it. If search can pass through temporarily worse states, keep the search state separate from the best deliverable solution. An incumbent that remains inside the neighborhood is available as an option for that round.

Feedback can identify violations, low-benefit regions, conflicting variables, or commitments difficult to complete. Connect that information to edits permitted in the next round. Specify iteration limits, the overall deadline, and stopping conditions for the complete method.

### 9.6 Return the incumbent, feasibility, and evidence for quality at the correct scope

After construction or repair, return the current usable solution, checks, objective value, scope of changes, and reason for stopping. At a time, node, or other limit, specify whether an incumbent exists. If a restricted subproblem is proved infeasible, identify its fixed conditions. Solver status and available outputs jointly determine what follows ([Gurobi Optimization, 2026a](https://docs.gurobi.com/projects/optimizer/en/current/reference/numericcodes/statuscodes.html)).

In minimization, a verified feasible value gives an upper bound. A valid relaxation or the full solver may supply a lower bound. Gurobi reports objective value, objective bound, solution count, and optimality gap separately. Its relative MIP gap is $|\text{ObjBound}-\text{ObjVal}|/|\text{ObjVal}|$. With incumbent 105 and global lower bound 100, the absolute suboptimality is at most 5. The reported gap is $5/105$, about 4.8% of the incumbent. Relative to the unknown optimum, the excess is at most $5/100=5\%$ in this positive-valued example. Gurobi's gap attribute returns its infinity sentinel when there is no incumbent, no objective bound, or a zero incumbent objective. Interpret these cases through status and available bounds ([Gurobi Optimization, 2026c](https://docs.gurobi.com/projects/optimizer/en/current/reference/attributes/model.html)).

An optimum in a neighborhood, an optimum conditional on a partial assignment, and a global optimum have different scopes. A restricted subproblem's lower bound applies within its restrictions. Past best results can show progress, but a global conclusion needs evidence valid for the whole problem. Associate each bound, objective, and status with the same problem version.

If the system later clips, rounds, reformats, or combines results, recheck the necessary properties on the delivered object. A downstream operation requiring feasibility should receive a checked solution. Other candidates should carry their incomplete status.

### 9.7 Adopt or end the approach according to complete improvement

Construction followed by repair merits adoption if, under the same requirements, it produces a usable result sooner, reduces total computation, or improves quality at acceptable cost. Faster construction, smaller prediction errors, and fewer search nodes help diagnose changes. Judge their value in the complete method.

If repair repeatedly changes most of the output, reconsider how much the constructor should fix or enforce constraints directly. If feasibility comes quickly but the objective stalls, inspect neighborhood size, candidate diversity, and remaining search. If many restricted subproblems prove infeasible, reopen revisable early commitments.

Stop when a feasible solution meets the quality and deadline requirements. If the current path has none, follow the specified recovery route to another candidate, a full solve, or authorized failure handling. Report the roles and costs of construction, repair, improvement, and acceptance together.

## 10. Verify generated candidates, select among them, and revise with feedback

**Which checks allow a candidate to proceed? How should the system use their results to select or revise an answer, retain a previous result, return to an earlier stage, or stop?**

### 10.1 Determine what the check can establish

A separate check is worth considering when rules, execution, sources, or an evaluator can assess some conditions on a generated result. List mandatory properties, quality dimensions that admit comparison, and inputs the check can access. Explicit rules, executable feedback, recoverable sources, and an existing evaluation capability establish that a check is possible. Its contribution on the current task requires evidence.

| Purpose of checking | What to return | How a consumer can use it |
|---|---|---|
| Decide a necessary condition | Properties that pass, fail, or remain unresolved, with the basis for each | Accept, reject, or retain for fuller checking |
| Compare quality | Objective-specific score or relative preference and scope of comparison | Rank, select, or guide further exploration |
| Guide revision | Binary result, score change, failing input or location, or constraint violation | Propose edits, compare replacements, or narrow the repair |
| Provide supporting material | Object checked, input version, execution trace, source, or proof | Recheck the conclusion and identify the scope it supports |

A component may do several jobs. Return each result separately. Eligibility checks enforce necessary conditions. Quality scores compare eligible candidates. Where several quality dimensions matter, follow the tradeoffs already established for the task.

Checking can reduce invalid results, improve selection, or guide revision. Count checker calls, evaluation errors, and valuable candidates eliminated early. Assess the final result after checking and the total cost.

### 10.2 Match the checking mechanism and the conclusion to the property

| Property | Available mechanism | Evidence and scope to return |
|---|---|---|
| Format and syntax | Parser, schema, or grammar | Parsed structure, error location, and language version |
| Types, references, and interfaces | Type, field, argument, and precondition checks | Affected object, missing condition, and supported interface |
| Executability | Interpreter, database, simulation, or module execution | Actual inputs, outputs, exceptions, and environment |
| Specified behaviors and boundary conditions | Tests, property-based tests, and known invariants | Inputs covered, failing case, and expected versus observed behavior |
| Feasibility and task constraints | Explicit evaluation or solver check | Violations, residuals, tolerances, and status |
| Formal proposition | Proof checking or sound symbolic derivation | Proposition, assumptions, derivation or certificate, and check result |
| Open-ended meaning and overall quality | Source comparison, human judgment, learned evaluation, or pairwise comparison | Material used, judgment, and unresolved aspects |

Finite tests establish evidence for the tested behavior. A formal derivation establishes a proposition under stated assumptions and rules. A learned evaluator judges from its inputs and its learned capabilities. Combine mechanisms where different acceptance conditions require different evidence.

Give a proof checker the independently specified target and permitted assumptions alongside the proposed proof. Check that the proved statement matches the goal, that its axioms and lemmas are acceptable, and that auxiliary constructions are legitimate. An independent semantic check connects the formal proposition to the original task. The Lean reference distinguishes understanding the theorem, auditing proof dependencies, and matching the declaration to a specified target. If a proof needs an extra assumption, identify it and the missing justification, then follow the task's permitted confirmation or revision route ([Lean Developers, 2026](https://lean-lang.org/doc/reference/latest/ValidatingProofs/)).

Cheap, decisive checks can run first, followed by execution, expensive tests, or detailed evaluation. Such a cascade changes what reaches later stages. Reject proven violations of necessary conditions directly. For approximate or statistical judgments, measure the loss of good candidates and consider ranking, retention, or fuller review.

Place a check after the artifact on which its property is required. If formatting, compression, concatenation, or revision follows, determine which properties survive and which need another check on the delivered result.

### 10.3 Give the verifier information that could reveal an error

Specify whether the verifier reads the original request, candidate, independent specification, source material, execution output, tests, structured state, or specialist evidence. The errors it can detect depend on both its inputs and its capability. Give it a direct path or reference to original conditions lost from the candidate.

A large language model (LLM) can generate tests, comments, and quality judgments, or call tools to obtain new evidence. A generator and verifier may share an interpretation and knowledge source. Inspect shared omissions and cases where both agree incorrectly. Different prompts, models, or more votes merit comparison insofar as they add coverage or change the pattern of errors.

CodeT generates programs and tests, executes them, and uses agreement to select candidates ([Chen et al., 2023](https://arxiv.org/abs/2207.10397)). Independent specifications or established tests of essential behavior can supply evidence beyond assumptions shared by the generated programs and tests.

Learning to Verify Language-to-Code Generation with Execution (LEVER) combines generator scores with a verifier that reads the request, program, and execution result. It aggregates support for candidates producing the same result ([Ni et al., 2023](https://proceedings.mlr.press/v202/ni23b.html)). Define equivalent results at the required resolution and record the inputs and environment. Expand checks if behavior under other conditions matters.

A process evaluator can prioritize or critique intermediate states. An outcome evaluator compares complete artifacts. Research on process supervision illustrates this distinction. Specify the states the evaluator reads, the judgment it returns, and the selection it informs ([Lightman et al., 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/aca97732e30bcf1303bc22ac3924fd16-Abstract-Conference.html)).

### 10.4 Choose between selecting several candidates and revising an existing one

Generate several candidates for common checking and selection when generation is affordable and the checker can distinguish quality. Different constructions, information, or search paths may add coverage. If additional candidates mainly repeat previous results, measure what increasing their number actually gains.

Revision is attractive when a candidate contains useful work and the editable objects and operations can be expressed. A reviser accepts the candidate, task conditions, and feedback and returns a local edit, full rewrite, or new structure. Its reach depends on the starting construction and the feedback available.

One can also keep several initial candidates, revise promising ones separately, and compare the results under common conditions. Check necessary properties first, then compare quality under the task objective. Establish the meaning and scale of scores from different evaluation settings before using them together.

If the generator regularly misses acceptable results that the selector could recognize, change generation or construction. If acceptable results frequently lose, inspect the evaluator's inputs, objective, and selection rule. Repeated local edits constrained by the same global structure suggest reconstructing the candidate or revisiting interpretation.

Designate the component that can replace the currently accepted candidate. Give it both candidate versions, the relevant check results, and the comparison under the task objective so it can apply the acceptance rule in [Chapter II, §10.3](../formulation/solve.md#103-keep-the-better-version-and-measure-both-repairs-and-regressions). Link each check to the version it examined.

If a verifier guides search and also decides acceptance, specify the evidence for each responsibility. Assess how its score behaves on the candidates that repeated selection actually produces. In a synthetic experiment, [Gao et al. (2023c)](https://proceedings.mlr.press/v202/gao23h.html) used reinforcement learning and best-of-$n$ selection to maximize a learned proxy reward, then measured the winners with a fixed reference reward model. The study quantified best-of-$n$ selection strength using the analytical expression for Kullback–Leibler divergence $\log n-(n-1)/n$ from the original sampling distribution, about 1.8 nats for $n=16$ and 4.5 nats for $n=256$. The expression is exact for independent draws when the score has a continuous distribution with no ties. For discrete outputs it gives an upper bound on the actual divergence ([Beirami et al., 2025](https://proceedings.mlr.press/v267/beirami25a.html)). Gao and colleagues observed settings in which the proxy score rose while the reference score first increased and then fell. If scores rise while delivered quality stalls, add independent specifications, execution checks, or source evidence at acceptance, change the feedback, or reduce the search driven by that score.

### 10.5 Match feedback detail to the scope of permitted changes

Pass or fail can support filtering, search, and comparisons between edits. Comparable scores under common conditions can help select a change, with the interpretation of a difference limited by the scale and evaluation variability. A failing input, counterexample, or error location narrows the search. A violation list can go directly to a repair method. More detail helps when it points to the actual cause.

Given only a total score, propose several changes and reevaluate them. Given a failing location, modify it while preserving shared constraints. If many failures stem from one upstream assumption, revisit that assumption or return to the earlier stage.

Identify the edited object and original version, permitted operations, properties to preserve, and affected scope. A local patch can reuse unchanged work if it maps to the correct location. A rewrite can change the overall organization and typically needs a broader check. Recompute dependent results when programs, structures, evidence, or parameters change.

Retain the basis for the feedback. A failed test returns the input and discrepancy, a violated constraint its condition and residual, and a semantic judgment its source or criterion. This helps the reviser distinguish an expression error, missing information, computational failure, and conflicting task requirements.

### 10.6 Distinguish critique, external feedback, and learned correction

**Model-generated critique** uses existing knowledge to suggest checks and changes. Self-Refine organizes generation, feedback, and rewriting as iterations of the same model ([Madaan et al., 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91edff07232fb1b55a505a9e9f6c0ff3-Abstract-Conference.html)). It reuses an existing model interface and pays for repeated generation and evaluation. Inspect useful corrections and unproductive repetition on the task and model in question.

**External feedback** brings execution, retrieval, or a computable check into revision. CRITIC obtains evidence through tool interaction before revising the result ([Gou et al., 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/fef126561bbf9d4467dbb8d27334b8fe-Abstract-Conference.html)). This can address questions a reader of the candidate alone could not settle. Count tool cost, state maintenance, and limits on what the feedback covers.

**Learned correction** enables a model to use the current candidate and state to improve subsequent attempts. Self-Correction via Reinforcement Learning (SCoRe) trains this capability explicitly ([Kumar et al., 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/871ac99fdc5282d0301934d23945ebaa-Abstract-Conference.html)). When reusing such a model, determine the inputs it needs, changes it can make, and performance on the current task. If task feedback will train the reviser, [Chapter XI, §7.6](feedback.md#76-cover-states-the-learning-policy-will-actually-visit) addresses whose errors it should learn to correct and how to assess the first and revised answers.

The mechanisms can coexist. Interpret earlier evidence on intrinsic self-correction in light of the models, tasks, and feedback conditions studied ([Huang et al., 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/8b4add8b0aa8749d80a34ca5d941c355-Abstract-Conference.html)). Retain the original and the iterates so the comparison of repairs, regressions, and costs in [Chapter II, §10.3](../formulation/solve.md#103-keep-the-better-version-and-measure-both-repairs-and-regressions) can be applied to each feedback source.

### 10.7 Alternate learned proposals with reliable computation

A generator can propose auxiliary objects, search steps, local changes, or new programs. A computational component executes rules, advances a derivation, or checks conditions. If one proposal is insufficient, use the resulting computational state to propose another.

AlphaGeometry uses a neural model to propose auxiliary constructions and a symbolic engine to continue deduction ([Trinh et al., 2024](https://www.nature.com/articles/s41586-023-06747-5)). Decide whether a proposal is an optional branch, a search priority, or a binding restriction. The first two guide exploration. A binding restriction can change the reachable solution space. Any final derivation applies to the formalized problem, assumptions, and rules.

Tree of Thoughts organizes branching, evaluation, and backtracking around intermediate states ([Yao et al., 2023b](https://proceedings.neurips.cc/paper_files/paper/2023/hash/271db9922b8d1f4dd7aaef84ed5ac703-Abstract-Conference.html)). Natural-language judgments can supply heuristics, while execution and constraint checks establish computable conditions. Maintain correspondence among text, actual objects, and candidate versions.

AlphaEvolve connects program generation, executable evaluation, and a candidate database. It retains evaluation results for later changes and applies expensive checks selectively in stages ([Novikov et al., 2025](https://arxiv.org/abs/2506.13131)). In a comparable design, retain versions, parent candidates, evaluation conditions, multiple quality dimensions, and validity status. Match evaluation coverage to the deliverable and watch for adaptation to a fixed set of checks.

The common rationale is that proposals open useful search possibilities and computation supplies feedback that can change the next step. Preserve the necessary state and feedback paths. Subsequent work determines the search algorithm, learning relationships, and computation allocated per instance.

### 10.8 Define conditions for stopping, restarting, or returning upstream

Use the stopping and return policy from [Chapter II, §12.4](../formulation/coverage.md#124-specify-what-the-system-returns-for-each-stopping-condition) to define what the receiving component can do next. Pass the reason for stopping, the candidate authorized for delivery if one exists, completed and outstanding checks, and the scope explored. If the search exhausted its allotted region, record that boundary.

Repeated candidates or errors, a persistent lack of new information, or edits that repeatedly damage other necessary properties can justify a different path. Obtain information, broaden generation, change construction or expression, or end the attempt according to the cause. Return feedback specific enough to change the responsible upstream decision.

A search that found no eligible candidate can report the region it examined and the budget it used. A solver that proved infeasibility should return the problem version, assumptions, and certificate supporting that conclusion. If the workflow may resume, retain the versioned state specified in [§14.3](dependencies.md#143-keep-a-deliverable-result-during-iteration-and-early-stopping).

## 11. Solve subproblems in parallel, in a hierarchy, or with coordination

**Which operations can proceed independently? Which local results require a common decision, and how can decomposed or hierarchical solutions satisfy the global requirements?**

### 11.1 Use real dependencies to identify parallel work

Branches can run in parallel when their inputs are ready, they can produce results independently, and they do not make conflicting changes to shared state. Record input versions, responsibilities, resource needs, and dependencies before choosing where to start, wait, and merge.

Statistically dependent results can still be computed separately. Their representation, merge, or coordinator must preserve the dependence that matters. A branch that reads another branch's newly produced value must wait for it.

Several branches may offer competing candidates for the same problem. They must return results comparable under a common objective and requirements. If each supplies a different part of one result, define how the pieces form the whole. These arrangements need different merge rules.

Parallelism can shorten waits, use different information, or reuse specialized methods. It also increases concurrent resource demand, collection of outputs, and merging. Assess elapsed time under the actual dependencies, shared resources, and coordination.

### 11.2 Determine how far local results can be combined directly

When objective, constraints, and inputs decompose compatibly across blocks, solve each block and combine under a known rule. Identify variables owned by each block, relations crossing its boundary, and checks on the combined result.

Shared resources or identities, mutual exclusions, boundary conditions, or consistency requirements couple local choices. Return local candidates and requirements for a common selector or coordinator. Preserve relationships established in [Chapter III](../formulation/joint.md) through explicit interfaces.

| Local output | Shared information to preserve | Job of the merge or coordinator |
|---|---|---|
| Local prediction or candidate | Identity, scope, score meaning, and dependencies | Align objects and form a global prediction or common selection |
| Resource or capacity request | Units, time, adjustable range, and priorities | Allocate shared resources and return revised local conditions |
| Boundary values of adjoining parts | Variable definitions, direction, coordinates, and boundary constraints | Reconcile corresponding boundaries |
| Local solution and cost | Fixed conditions, objective definition, solver status, and valid scope | Compare overall cost and decide whether to retain, recompute, or expand |

Independently implemented subproblems can simplify development. Global relations determine when a local output can become binding. Keeping local candidates revisable until the common decision leaves room for coordination.

### 11.3 Give coupled subproblems an executable coordination rule

A central selector or optimizer can use local candidates, costs, and resource requests to choose a global combination. Alternatively, a coordinator can issue shared conditions, obtain new local solves, and update the conditions using conflicts or residuals.

Define what the coordinator reads, may change, and returns. Messages might carry shared variables, allocations, boundary values, prices or multipliers, conflict sets, and local costs. A local component must accept changed conditions and return a corresponding result. An interface exposing a single immutable output may need extension.

The alternating direction method of multipliers (ADMM) combines local solving with agreement on shared values. For the global consensus problem with $N$ local objectives $f_i$, constraints $x_i=z$, no additional objective on $z$, and common penalty $\rho>0$, let $u_i$ be the scaled dual variable for block $i$. First solve $x_i\leftarrow\arg\min_{x_i}\{f_i(x_i)+\tfrac{\rho}{2}\lVert x_i-z+u_i\rVert_2^2\}$ locally. The coordinator then computes $z\leftarrow\tfrac1N\sum_i(x_i+u_i)$, after which each block updates $u_i\leftarrow u_i+x_i-z$. A worker can send $x_i+u_i$ and receive the new $z$, retaining $u_i$ locally. To declare convergence, require sufficiently small primal and dual residuals. The blockwise magnitudes are $\lVert x_i^k-z^k\rVert_2$ and $\rho\lVert z^k-z^{k-1}\rVert_2$. The full stacked norms are $(\sum_i\lVert x_i^k-z^k\rVert_2^2)^{1/2}$ and $\sqrt{N}\rho\lVert z^k-z^{k-1}\rVert_2$. Use tolerances consistent with that scaling. Convergence and global conclusions depend on the problem and algorithmic assumptions, including convexity, subproblem accuracy, and the stopping status ([Boyd et al., 2011](https://stanford.edu/~boyd/papers/admm_distr_stats.html), Sections 3.2–3.3 and 7.1).

Dual decomposition can reuse established discrete inference engines by adjusting their local scores and solving again to encourage agreement on shared choices. Stop when the choices agree or when the computation budget is exhausted. A fractional optimum of the linear programming relaxation can prevent discrete agreement. The procedure can still supply bounds associated with the relaxation ([Rush et al., 2010](https://aclanthology.org/D10-1001/)). [Chapter III, Section 12.4](../formulation/properties.md#124-state-what-coordination-establishes-at-termination) explains what termination establishes. Pass local solutions, overlap variables, coordination quantities, and status. State whether agreement holds and whether there is a relaxation bound or evidence of optimality for the original problem.

Decomposition can reduce individual problem size, reuse specialist capabilities, and permit parallel computation. Count coordination rounds, communication, repeated solving, and global checks. If local results look good but remain inconsistent, inspect the information exchanged, coupling modeled, and coordination rule before expanding the joint solve.

### 11.4 Distinguish upper-level commitments from lower-level freedom

Natural spatial, temporal, or structural scales can support a hierarchy. The upper level sets subgoals, scope, order, or resources. The lower level receives necessary detail, boundary conditions, and room to refine. The upper level can use global requirements and a more compact representation.

An upper-level output may be a hard condition, a candidate, a priority, or an initial suggestion. Hard conditions restrict what the lower level can reach. Softer guidance retains choices for the lower level and global mechanism to resolve. Set commitment strength according to upper-level evidence, lower-level capability, and total cost.

Return local results with quality, resource needs, infeasibility reasons, or unfinished parts. If the upper level can revise conditions, identify reallocatable quantities, replaceable candidates, and completed work affected by a change. Send local discoveries to a component still able to act on them.

When a symbolic plan needs continuous parameters or a concrete feasible construction, a generator can supply candidates through declared inputs and outputs. PDDLStream connects symbolic planning with black-box sampling ([Garrett et al., 2020](https://cdn.aaai.org/ojs/6739/6739-40-9968-1-10-20200522.pdf)). Label a proposed value, a checked feasible construction, and a result with additional evidence according to what the generator established. If no construction is found, report the attempted range so the upper level can sample more, revise conditions, or take another branch.

Hierarchies can control local problem size and match a method to each scale. Compression can discard consequential details and one upper-level change can force several local reruns. If plans routinely resist refinement, revisit the information retained and what the upper level fixes.

### 11.5 Respect information available at each decision time

Sequential decisions can also be decomposed over time. Identify what must be chosen now, what can be revised later, and what observations will arrive before each revision. Align scenarios, plans, and conditional branches for the future with actual execution times.

Scenarios sharing the same observed history must share decisions made before they become distinguishable. Only later decisions can depend on newly observed differences. Shared decision variables or nonanticipativity constraints enforce this information condition so the scenario plans define an executable policy.

A rolling solve can plan over a long horizon and commit only the portion due now. On receiving an observation, update state, preserve executed decisions, and recompute what can still change. Each round should return its input snapshot, commitments, and remaining freedom.

This structure uses later information but requires ongoing updates and recovery. Compare a complete advance plan, a contingent plan, and repeated solving by the feedback available, adjustment cost, solve time, and consistency across rounds.

### 11.6 Define waiting, failures, and version checks at the merge

Ensure branch outputs belong to the same request or compatible versions and agree on objects, time, and shared conditions. If a result used an older allocation or state, attach that condition so the coordinator can decide whether the output can be reused.

Waiting depends on the deliverable. If all required parts must arrive, the merge should identify omissions. If branches offer interchangeable complete candidates, select from accepted results within the deadline. A permitted partial result must identify both completed scope and unmet requirements.

Parallel execution, local retries, and coordination rounds draw on a common budget. Reuse local results while their relevant inputs and conditions remain valid. Mark affected results stale after shared state changes so a merge cannot silently combine conflicting rounds.

Report global status at termination, such as agreement with a usable result, remaining conflicts, a proved infeasible subproblem, or budget exhaustion. Record local success separately from global completion and assess adoption on the actual combination.

### 11.7 Let coupling and complete benefit determine how much to split

Retain decomposition when limited exchange yields a satisfactory global result. If parts repeatedly exchange large amounts of detail, coordination exceeds the main computation, or several subproblems must repeatedly decide the same variables, compare merging the affected parts to reduce conversion and repeated solving.

For sound local solutions and a poor combination, inspect identity, shared constraints, boundaries, and merge rules. If each local result lacks essential information, revisit inputs and responsibilities. If the coarse stage eliminates valuable options, retain several upper-level candidates or let local work trigger reconsideration.

Each branch needs evidence of an effect on the whole, whether competing candidates produce an acceptable solution sooner, hierarchy reduces problem size, or coordination improves consistency. Assess overall quality, deadline, peak resources, and maintenance dependencies.

Stop adding structure once the design meets the deliverable and further complexity lacks a clear gain. Each retained subproblem needs a distinct job, each communication a consumer, and each repeated solve a decision that remains open.

## 12. Organize dynamic tool calls and computation graphs with language models and agents

**When should a model interpret requests, schedule tools, and choose subsequent work from feedback? How can those decisions form an executable graph with shared state and recovery?**

### 12.1 Choose fixed or dynamic organization according to when dependencies become known

When operations, interfaces, and order are known, use a fixed process and assign interpretation, generation, or judgment to an LLM where appropriate. A fixed process can include predefined branches that use actual returns to request information, revise, or take another specified step.

Use dynamic control where the next information need, operation, or argument becomes clear only after an intermediate result. Here an *agent* is an executor that chooses subsequent calls using current task state and observations. Define its choices, the information supporting them, and the states at which the task can end.

ReAct links reasoning, actions, and observations so external results can change subsequent steps ([Yao et al., 2023a](https://arxiv.org/abs/2210.03629)). Expose observations, unfinished goals, and tool returns as interfaces. The final result must meet the existing delivery conditions.

Dynamic organization adapts a path to new information but adds decisions, context, state, and recovery work. Locate choices that genuinely require a new observation. Known portions can remain stable subprocesses within the wider graph.

### 12.2 Specify distinct outputs for planning, execution, and observation

A planner may produce an action list, a partially ordered task graph, or a conditional workflow. The executor resolves inputs according to dependencies, calls the actual capabilities, and saves outputs. Observation converts actual returns into state the next step can use. Separate components or one controller can undertake these responsibilities.

| What a plan specifies | How execution and further solving use it |
|---|---|
| Subgoal and completion conditions | Explain why the node exists and which artifact completes it |
| Operation, tool, and arguments | Identify the capability and check types, objects, and scope |
| Input sources and unbound values | Refer to existing inputs and bind missing values to upstream returns |
| Data dependencies and conditional branches | Establish readiness and how observations can change the path |
| Expected output and checks | Define the return structure, necessary evidence, and exceptional states |
| Shared state and version | Track which objects a node reads and updates, keeping results aligned |

Leave unavailable facts as references to upstream results and bind them when those results arrive. Planning assumptions may guide work and can be revised after observation. Mark a node complete only when its actual output and necessary checks exist. Distinguish planned, active, and completed work.

When a plan changes, retain completed work that is still valid and replace affected pending nodes. If an assumption, input, or environment changes, follow dependencies to identify outputs requiring recomputation.

### 12.3 Plan first or expand the plan as observations arrive

Where the request and known interfaces determine most dependencies, prepare a reasonably complete plan. Check whether it covers the goal, arguments can be bound, and independent nodes can run in parallel. Match detail to the task. An established subprocess can appear as one larger node.

Where critical dependencies emerge only in execution, plan the known portion and extend it after reading results. Keep new uncertainty local where possible. Update the subgraph whose goal has changed and reuse unaffected work.

Combine the approaches when appropriate. An overall plan can state stage goals and required conditions while observations determine tools within each stage. A fixed graph can include feedback loops for revision and repeated solving. Define loop inputs, possible changes, and exit conditions.

Decomposed Prompting delegates subtasks to replaceable handlers that may use prompts, models, or symbolic functions and can recursively decompose a part that needs it ([Khot et al., 2023](https://arxiv.org/abs/2210.02406)). Check that subtask interfaces compose. Actual dependencies determine depth and component count.

A stable sequence repeatedly discovered by dynamic planning may become a reusable workflow. If a fixed sequence requires frequent unplanned additions, identify which dependencies warrant observation-driven control.

### 12.4 Schedule parallel work and joins from real dependencies

A node is ready for parallel execution when inputs are present, it needs no pending peer output, and shared reads and writes can be coordinated. Dependencies include order imposed by common objects, resources, or environment changes. Reading one stable snapshot differs from modifying one shared state.

LLMCompiler separates call planning, dependency scheduling, and execution. Its authors reported latency speedups of up to about 3.7 times relative to ReAct on their evaluated workloads ([Kim et al., 2024](https://proceedings.mlr.press/v235/kim24y.html)). Use the structure for a known graph or a dynamically generated subgraph. Bind upstream values when they arrive and release nodes whose prerequisites are satisfied.

A join must know which returns are required, which are optional, and whether partial results can be used. It receives values and status, aligns objects, checks versions, resolves conflicts, and combines results. Compare results under the same problem and conditions. If a branch fails, use the specified interface to recover it, retain partial results, or end the path.

Parallelism shortens waits for independent work. Total cost includes planning, calls, state transfer, and joining. Dependencies on the critical path still impose waits. Very small tasks add fixed overhead and duplicate context. Compare end-to-end latency and total resources. Runtime design determines detailed scheduling and allocation.

If independent work dominates, reconsider dependencies and parallel execution. If required sequential observations dominate, compare fewer interactions, reuse of intermediate results, or a change in responsibilities.

### 12.5 Make state across rounds inspectable

Retain the task and object versions, established conditions, actual evidence and sources, valid candidates, completed operations, failures, and outstanding work. Each component can read the state it needs while retaining access to source details that affect its decisions.

Distinguish observations, adopted assumptions, model judgments, and unresolved items. Execution returns update facts about the environment and planning returns update intended work. Reconcile a textual claim that an action occurred with its actual execution record.

A compressed context can keep a task summary and references to long records, programs, tables, or other outputs. Preserve identifiers, values, units, constraints, evidence locations, and unfinished work accurately. Permit retrieval of the original when a later decision needs detail omitted from the summary.

For shared state, specify who writes which parts, how to resolve conflicts, and which previous results remain valid. When a new observation overturns an assumption, inspect its dependents. Updating a text summary while reusing stale calculations creates inconsistent evidence.

Persistent state supports reuse, diagnosis, and recovery but costs storage, version tracking, and context management. Retain what can change subsequent decisions and control its size according to actual reads.

### 12.6 Use multiple agents only for identifiable responsibilities

Define the subtask first. Then choose among repeated calls to one model, specialist models, deterministic functions, or agents with separate contexts. Record components, distinct models, and agents separately. Role names can clarify work. A benefit requires differences in information, tools, capability, parallel work, or context requirements.

Subtasks with independent inputs and outputs can suit specialized executors. Separate contexts can reduce interference and transfer when branches need extensive, distinct sources. Existing tools and models can undertake specialist operations. Tightly coupled steps that use one changing state may suit one controller with tools.

Each subtask should return its result, sources, assumptions, computation or check status, and outstanding work. The aggregator combines them according to defined relationships. Locate the objects and evidence behind a conflict before rereading or recomputing. An independent verifier needs the original requirements or additional evidence to detect conditions lost upstream.

Choose communication according to dependencies. When results mainly need a common merge, give one coordinator responsibility for global state. When branches share boundary variables or feedback, define what each message carries, who uses it, and which later work it changes.

Multiple agents add communication, repeated computation, context transfer, and conflict resolution. In controlled comparisons of tools, prompting, and computation, [Kim et al. (2026)](https://arxiv.org/abs/2512.08296) reported changes relative to a single-agent baseline ranging from an 80.8% improvement for centralized coordination on decomposable financial reasoning to a 70.0% decline for independent agents on sequential planning. These are relative changes for those task–architecture pairs. Compare complete quality and cost at comparable resource levels on the intended task.

### 12.7 Recover along dependencies and stop according to actual state

A transient tool failure, invalid arguments, insufficient information, a poor candidate, and an unsuitable overall plan require different actions. Retry a transient call, return argument errors to binding or planning, obtain permitted information, revise the locally erroneous component, or replan the affected part if the current split cannot meet the goal.

When a call returns ambiguously, establish whether it completed before repeating it. An action that changed the environment must update state, and replanning must start from the observed result. Use existing tools and action permissions. Identify a necessary new condition for the specialist responsible for it.

During recovery, retain valid completed outputs. After changes to inputs, external records, or the environment, check caches, candidates, and plans against their versions. Reuse results when their inputs, dependencies, and relevant environment still match.

Stop when the goal and required checks are complete, meaningful progress is no longer possible under current conditions, states or failures repeat, or the delivery deadline arrives. Return usable results, incomplete scope, actual failure cause, and evidence. Send a finding about the expression, information source, or architecture to the component able to change it.

Progress can consist of newly established facts, completed operations, better candidates, or fewer unresolved conditions. Repeated text updates with none of these changes warrant examining the feedback source, control rule, and stopping condition.

### 12.8 Retain or simplify the structure according to complete quality and coordination cost

Compare fixed processes, dynamic control, and multiple executors under comparable objectives, information, and total resources. Inspect final quality, completion rate, critical path, call costs, repeated work, and information lost between stages. A local capability must add enough to the complete result to matter.

Merge components that repeatedly read the same content and return similar results. For omissions at aggregation, improve structured returns or remove a level. Fix a call sequence that has stabilized. Retain dynamic decisions where instances genuinely differ in their dependencies.

Modularity and multiple executors have a stronger basis when independent subtasks differ substantially in scale, tools, or information, and merging preserves essential content. When a small amount of extra checking explains the gain, a checking component can supply it directly.

Deliver the computation graph, call and state interfaces, feedback and recovery paths, and conditions for adoption. Runtime design determines per-instance effort, which complete path to call, and resource scheduling. Specialist work supplies prompts, tool integration, and models.
