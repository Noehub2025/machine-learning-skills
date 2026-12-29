# How to divide work and define interfaces

Chapter X · §§1–4 · [§§5–8](pipelines.md) · [§§9–12](coordination.md) · [§§13–16](dependencies.md)

**Given the required result, available information, existing capabilities, and resources, which parts of the problem should a model learn and which should an algorithm compute? How do these parts depend on one another, what should each return, and how can the system preserve information, enforce constraints, and still produce a usable result when an intermediate step falls short?**

One model can deliver the complete result. Alternatively, retrievers, predictors, generators, interpreters, optimizers, and verifiers can each do part of the work. A split earns its place when it reuses reliable computation, retains more candidates, brings in different information, enforces a hard constraint, or reserves expensive work for cases that warrant it. Every additional stage introduces a conversion, a possible path for errors to propagate, and dependencies that cost time to run and maintain.

Start with the inputs available for an actual request, the interfaces that already exist, the operation that will consume each output, the feedback available, and the deadline. Use these facts to propose complete alternatives. Establish from relevant records and comparisons whether an intermediate representation retains enough information, decomposition improves the result, or revision pays off.

| Related design decision | What it establishes | What this chapter decides |
|---|---|---|
| [Chapter I. Learning targets](../formulation/targets.md) | The final result and the quantities to learn | Which stages produce those quantities and how the system uses them |
| [Chapter II. Solution space and inference](../formulation/candidates.md) | The answer space, candidate sources, and opportunities to expand the search | How to pass on, filter, rank, supplement, and select candidates |
| [Chapter III. Objects, relations, and properties](../formulation/joint.md) | Relationships, constraints, and transformation properties that must hold jointly | Which component or interface enforces them |
| [Chapter IV](../data/observations.md), [V](../data/supervision.md), [VI](../data/allocation.md), and [VII](../data/pretext.md). Information and learning signals | Available observations, supervision, feedback, and auxiliary capabilities | Which intermediate quantities are obtainable and which stages still lack essential evidence |
| [Chapter VIII](../models/families.md) and [IX](../models/reuse.md). Models and reuse | Capabilities to retain, what to learn, and what a model can output | How to connect those capabilities into a complete solution |
| [Learning from the final task cost](learning.md) | How the final cost can shape what each component learns | Specify the runtime structure, interfaces, and feedback points that learning can use |
| Subsequent design of information access, computation, and execution | Which information, computation, routes, and actions an instance may use | Specify required calls, state, dependencies, and recovery paths |
| Specialist modeling and validation | Implementation, training, diagnosis, and credible comparisons | Identify what to implement and what evidence would justify adopting the complete approach |

The scope may be one interface or an entire graph of operations. Specialist work develops the network, feature transformations, solver configuration, prompt implementation, training algorithm, and comparison procedure.

## 1. Work backward from the deliverable to the necessary operations and dependencies

**Which operations contribute something essential to the complete result? Which conditions are established, and which proposed choices still need a comparison?**

### 1.1 Specify the final result and its acceptance conditions

Start with the agreed result, whether a class, object, value, distribution, ranking, structure, program, plan, or action. Identify its user, the calculation or decision that consumes it, the properties that must hold on every request, and the status the system must return at the deadline.

The deliverable determines the work. A valid structure requires a way to select it and establish its validity. An executable plan must refer to objects, conditions, and actions in the execution environment. A text supported by evidence requires access to the material behind its conclusions. Label item scores, candidate drafts, and completed results according to their roles.

Acceptance may depend on quality, feasibility, completeness, the interpretation of a probability, and resource limits. Specify the authorized handling of failures, partial results, and handoffs, including what happens when time runs out.

### 1.2 Establish what inputs and capabilities are available at runtime

Inventory the raw request, accessible records, candidate collection, object histories, models, rules, formulas, solvers, and tools. Record when each becomes available, its input and output formats, update schedule, and operating conditions. For information available only during training, reuse the arrangements for transferring capability developed in [Chapter VII](../data/pretext.md).

Check both availability and fitness for the assigned operation. A component may support the data type but return results at the wrong resolution. A solver may support the constraint but have no way to accept the predictor's uncertainty. A tool can return the outcome of execution while supplying no evidence about the quality the task requires. These facts determine which connections will work.

### 1.3 Identify interpretation, estimation, selection, computation, and checking

Describe the work before assigning components. It may include interpreting the request, obtaining information, estimating unknowns, building and comparing candidates, performing a deterministic calculation, coordinating shared constraints, and checking or revising the result.

One model may do several of these jobs. A single job may require several learned or computational steps. When a sequence of transformations extracts intermediate quantities from raw input, identify each quantity's source and use. This reveals where a multistage learning method could contribute.

Place a boundary where the information, reusable capability, output, constraint, cost of computation, or update requirement changes. Names for these jobs help explain the differences. The overall design determines how many components they need.

### 1.4 Identify data dependencies and shared conditions

Which result must be ready before another operation can start? Which operations can independently read the same input? Which decisions require local results to be brought together? Include candidate identities, resource commitments, variables shared at boundaries, timing requirements, and shared state.

Use a sequence where one operation needs another's output. Work can proceed in parallel once its inputs are ready if the branches do not interfere through shared state. Where local choices compete for resources or must agree, provide a common selection or coordination mechanism. [Chapter III](../formulation/joint.md) identifies relationships intrinsic to the task. Here the question is how to preserve them across a component boundary.

Dependencies can vary by instance. Use a fixed process for known dependencies and a conditional branch or feedback step when the next dependency becomes apparent only after seeing an intermediate result.

### 1.5 State what a split adds and what it costs

Identify the intended gain for each proposal. It might reduce what must be learned from data, use information that can be updated separately, broaden candidate coverage, improve detailed comparisons, perform a calculation that is hard to learn, or enforce a required property.

List the new interfaces, calls, state, and failure points. Easier subproblems improve the whole only if their interfaces preserve what matters and their errors remain manageable. Good component performance can justify trying a combination. Its measured quality and cost justify adopting it.

Advance a small number of approaches for which the mechanism is clear, necessary conditions are attainable, and costs are proportionate. An existing component can absorb a step with no distinct contribution.

### 1.6 Separate established facts, design hypotheses, and evidence for adoption

Project records and interface checks can usually establish input availability, supported tool operations, required outputs, and the budget. Whether retrieval keeps the candidates that matter, a summary suffices, or several modules contribute complementary information requires evidence from the task.

Use the established conditions to construct viable alternatives and the open questions to choose targeted comparisons. Existing measurements may already support adoption. Otherwise give the preferred option, the unresolved question, and the finding that would change the choice.

This allows implementation and validation to proceed with a specific question while some evidence is still missing.

## 2. Choose a solution structure that fits the established conditions

**Can one component deliver the result directly? What would justify a separate stage for candidates, estimation, execution, checking, or coordination? Which tasks can run in sequence, in parallel, or with feedback?**

### 2.1 Build complete alternatives from conditions that can be checked

| Established condition | Approach to consider first | What the components must return | What still needs evidence |
|---|---|---|---|
| One model or algorithm accepts the complete input and supports the required output | Produce the result directly | Result and required status, probabilities, or properties | Whether quality, cost, and required properties meet the task |
| The answer must come from a large enumerable or searchable collection | Generate, filter where needed, rank, and select | Identified candidates with their content, scores, or features for subsequent use | Coverage lost and benefit of finer comparison |
| The answer requires external material or several pieces of evidence | Retrieve evidence, integrate its content, and form the result | Source, location, content, and relevance to the question | Coverage, compression loss, and support for the final answer |
| A formula, mechanism, or optimization problem is known, but some inputs need estimation | Estimate unknowns and compute or solve | Parameters, distributions, scenarios, or a state model appropriate to the operation | How errors change the decision and which solver statuses are acceptable |
| An interpreter, database, or solver language supports the necessary operation | Express the problem, check the expression, execute it, and interpret the result | Program, query, or constraints with references bound to the intended objects | Fidelity to the request and adequacy of the execution result |
| A method can produce an initial solution and the constraints or objective can be evaluated | Construct, repair, improve, and retain a usable solution | Complete or partial solution, violations, objective value, and solver status | Scope of repair, improvement, and total cost |
| Candidates can be generated and a meaningful check or evaluation exists | Generate, verify, select, and revise if warranted | Candidates, check reports, selection criteria, and feedback for revision | Check coverage, false acceptance and rejection, and gains from search or revision |
| Several subproblems have independent interfaces but their results must agree | Solve subproblems and coordinate them explicitly | Local solutions, shared variables, resource demands, or messages about agreement | Conditions for decomposition, coordination cost, and global feasibility |

The approaches can be combined. Retrieval can feed an optimizer, a generated program can call a predictor, and a repair process can call a solver again. For each connection, explain which output becomes which input and what additional problem the combination solves.

### 2.2 Match each difficulty to a capability that can address it

Data can help a model interpret inputs and estimate unknowns. Algorithms can execute rules, perform deterministic calculations, and enforce explicit constraints. With many candidates, a cheap component can provide coverage and an expensive one can examine a subset. Sources in different locations may require separate access followed by joint interpretation.

Check the output the next operation actually needs, the cost of each call, the possible errors, and the maintenance burden. Where [Chapter IX](../models/reuse.md) identifies capabilities worth reusing, choose connections that make them useful to the complete task.

If several steps use the same information, yield no independently useful result, and repeatedly compress important distinctions, compare a model that undertakes the steps together.

### 2.3 Choose among sequences, parallel branches, hierarchies, and feedback

| Organization | When it fits | Interface to define | Main tradeoff |
|---|---|---|---|
| Sequential stages | A later step needs an earlier output | Intermediate deliverable, incomplete and failed states, restart point | Clear dependencies. Critical-path times add up and early losses may propagate. |
| Parallel branches with a merge | Branch inputs are ready and work can proceed independently | Object and version alignment, expected results, merge rule | Shorter waits and access to different information, at a cost in resources and merging |
| Hierarchical solution | The task has meaningful levels of detail and local work can obey upper-level conditions | Subgoals, resource limits, local results, feedback about feasibility | Smaller local problems, provided the higher level leaves enough freedom |
| Feedback and repeated solving | A check, execution result, or observation can change the next step | Current state, scope of feedback, permitted changes, stopping conditions | Permits recovery or improvement, with more iterations and state to manage |
| Instance-specific computation graph | Required tools or dependencies vary by request or intermediate results | Calls, arguments, dependencies, return types, and updated state | Adapts to the problem and depends on reliable planning, execution, and dependency tracking |

Use the simplest organization that expresses the necessary dependencies. A more elaborate graph needs a task-specific advantage over a fixed process that already works.

### 2.4 Keep boundaries and degrees of freedom that subsequent work needs

Work backward from the operation that follows. An interface may carry a single value, several candidates, a distribution, local features, a structure, a program, or solver state. Preserve alternatives and scores for comparison, probability information for risk calculations, and sources and locations for evidence that may need reinspection.

Components can also exchange continuous representations. Neural Module Networks assemble modules into an input-dependent computation and connect them through learned representations while retaining identifiable operations. Specify which meanings the task defines and which properties require diagnostic evidence ([Andreas et al., 2016](https://openaccess.thecvf.com/content_cvpr_2016/html/Andreas_Neural_Module_Networks_CVPR_2016_paper.html)).

An early irreversible commitment to one result removes options from later stages. Choose when a decision must become binding, and provide a way to retain alternatives while they still have value.

### 2.5 Decide runtime structure and learning relationships separately

A predictor and optimizer can be trained separately, the final cost can shape the predictor, or one component can remain fixed. A generator and verifier may already exist or may need to learn the necessary capabilities on this task.

Specify what the running system generates, reads, and returns, which components can change, and which conditions remain fixed. [Chapter XI](learning.md) determines which parameters receive feedback and how to balance the meaning of intermediate outputs with the final outcome.

Record separately whether the system directly returns a complete result at inference and whether it optimizes its components jointly during training. Specialist modeling work determines the gradient calculation, learning through discrete search, or reinforcement learning procedure.

### 2.6 Use the open question to select the relevant method

[Section 3](#3-define-interfaces-that-consumers-can-use-and-check) covers component interfaces and [Section 4](#4-use-one-component-to-solve-the-complete-problem) covers direct solutions. Sections 5 and 6 address answer candidates and evidence. Sections 7 and 8 cover estimation followed by computation and formal expression followed by execution. Sections 9 and 10 cover construction, repair, generation, and checking. Sections 11 and 12 examine coordination and dynamic tool use. Sections 13 and 14 address information loss, error propagation, and operational dependencies. Sections 15 and 16 connect evidence for changing course to the final design.

A local design can go straight to the relevant section. Specify the chosen structure, the output of each stage, and the finding that would change the connection.

## 3. Define interfaces that consumers can use and check

**What has the next component received, what can it do with the result, what is still missing, and which statuses call for different handling?**

### 3.1 Define a component by its responsibility and deliverable

For each component, identify its inputs, transformation, outputs, and consumers. A retriever supplies candidate identities and content. A ranker supplies grounds for comparing members of a particular set. A predictor estimates a quantity with an agreed meaning. An executor returns the result of a run. A solver returns a solution and its status. A verifier identifies the property checked and its conclusion.

The same numeric value can play different roles. A search heuristic, a probability in a risk calculation, a cost in an optimization problem, and a constraint residual used for acceptance each require a specific interpretation. Document the operation the value supports.

For a deterministic quantity, specify how it was calculated. For an estimate, identify the target and the scope of the evidence supporting it. Consumers can then decide what reliance and checks are appropriate.

### 3.2 Preserve identity, units, coordinates, resolution, and time

Each result must refer back to the intended object. Maintain consistent correspondences across candidates, regions, time steps, and variables. When objects merge, split, or change in number, describe the relation between their new identities and the originals.

Numerical interfaces need units, coordinates, normalization, the time window described, and the time at which the value becomes available. A resource quantity in a constraint, a forecast horizon, and a physical object in an executor must refer to compatible entities and conditions.

Specify aggregation rules. Whole-item summaries, regional features, group statistics, and joint scenarios retain different information. If later work may need finer detail, provide references to the records, a direct path for detailed information, or a way to retrieve it again.

### 3.3 Retain the uncertainty the next operation requires

A point estimate can suffice for an operation that needs only that statistic. Comparing plausible outcomes or calculating risk may require a distribution, candidate weights, an interval, or complete scenarios. Preserve correspondence across objects and times within each joint scenario.

Identify unnormalized scores, probabilities conditional on a candidate set, calibrated probabilities, sampling weights, and optimization bounds. Before merging sources, determine whether their numbers can be compared or added. Normalization and calibration serve different purposes. Choose the one the consumer requires.

Distinguish uncertainty in an estimate, approximation error in a calculation, and incomplete computation when a budget expires. The consumer can decide whether to continue searching, obtain information, retain alternatives, or return an authorized result.

### 3.4 Keep candidates, structures, and source evidence traceable

Include candidate identity, version, required content, and origin. Structured results need the relations among their parts. Evidence for a conclusion needs the original passage or record location, the time, and enough context to interpret it.

A summary, extraction, or model interpretation can be useful if the consumer can distinguish observation from inference and an inference from an unverified hypothesis. Where the source remains accessible, give the component responsible for detailed checks a way back to it.

One interface can carry both a compact representation and a reference to the content. Compare a design in which routine work uses the compact form and a later operation can request additional detail.

### 3.5 Return status alongside the usable output

| Status | Information to return with it | Permitted downstream response |
|---|---|---|
| Result produced | Result, meaning, and necessary quality or check information | Continue or deliver as specified |
| Partial result or current usable solution | Completed scope, outstanding parts, known limits | Use within that scope, complete it, or improve it |
| No candidate or feasible solution found | Region searched, restrictions, reason for stopping | Expand the search, change the construction, or continue solving |
| Specified problem proved infeasible | Problem version, proof or solver basis, applicable tolerance | Check inputs and constraints and apply the authorized response |
| Timeout, resource limit, or tool error | Retained outputs, execution point, and which outputs are still valid | Keep usable results, retry the affected work, or end this path |
| Check failed or evidence insufficient | Object checked, failed property, counterexample or missing information | Revise locally, obtain information, regenerate, or decline to use the result |

Represent an empty collection, a numeric zero, a missing value, and a failure distinctly. An unsuccessful search establishes only what the search covered. An infeasibility conclusion requires evidence about the specified problem.

### 3.6 State the scope of properties and guarantees

Specify the inputs, numerical tolerances, rules or mathematical problem, and completion status to which a guarantee applies. Syntactic validity, constraint feasibility, optimality, and correctness for the real task require different evidence.

Check whether clipping, aggregation, formatting, or repair preserves a property. If the delivered object needs another check, run it after the last transformation. Keep a proof or numerical basis with the version to which it applies.

For a learned component, empirical support may cover a limited range of inputs. Return an appropriate status outside that range so the consumer can reconsider how to interpret the result.

### 3.7 Specify versions, state ownership, and update dependencies

Record which encoders, collections, indexes, data schemas, rules, optimization models, and verifiers work together. If an upstream representation, score, or constraint changes, determine which consumers remain compatible and which caches or derived outputs need rebuilding.

For a persistent component, identify who owns its state, when to clear it, and which input changes require recomputation. Specify the version from which a retry or revision starts.

Data dependencies, entangled components, and undeclared consumers make later changes costly. Preserve the version relationships and update scope that matter to the current design ([Sculley et al., 2015](https://proceedings.neurips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html)).

## 4. Use one component to solve the complete problem

**When is a direct result already competitive, and which specific difficulties warrant a separate component?**

### 4.1 Start with an existing interface that can deliver the whole result

An existing model or algorithm is a viable direct solution if it can read the permitted inputs, return the required result, and run within budget. The result could be a fixed class, a continuous quantity, a structure, or generated content.

Interface support and resource fit justify considering the method. Use task evidence to judge quality, performance on new objects, and required properties. Adopt it directly if the evidence already satisfies the delivery conditions.

A direct method reduces the need for intermediate labels, interface conversions, and maintenance across components. It may offer less access to external computation or explicit checks, and some local errors may be harder to address by replacing one part. Compare these effects under the same delivery requirements as a decomposed method.

### 4.2 Direct solutions can use structured outputs and internal computation

One predictor can contain a shared encoder, several internal levels, constrained outputs, or iterative computation. One algorithm can use dynamic programming, search, or numerical computation. The boundaries of interest here are responsibilities with outputs that other consumers need and that someone must maintain independently.

For direct generation of a structure, consider a decoder that already supports the space of valid structures. For direct action prediction, choose an output that represents the range of permitted actions.

If another system needs an internal variable, or someone must inspect or replace it independently, decide whether to expose it as a stable interface. Account for the work of defining and maintaining its meaning.

### 4.3 Compare direct learning with direct computation

If known rules or a formula determine the deliverable, compute it. If the instance determines the constraints, an established solver can run on those constraints. Introduce an estimator for quantities that must be inferred from complex inputs.

Learning an approximation can move recurring computation into training and return a candidate directly at runtime. Exact or iterative computation per instance can respond to current conditions. Reuse the model and capability choices from [Chapter VIII](../models/families.md) and [Chapter IX](../models/reuse.md). Compare the quality, properties, and cost of both deliverables.

When a model approximates an existing solver, state which checks its outputs need. A separately maintained checking stage belongs in the description of the complete design.

### 4.4 Add a component to address a specific difficulty

Separate information access if answers depend on changing records, or candidate generation if detailed comparisons cannot cover the whole collection. Assign numerical or combinatorial work to an established executor or optimizer when it supports the calculation. A computable acceptance condition can justify a separate check.

For each split, identify the difficulty, the input the new component needs, what its output enables, and the extra cost. An isolated error or a poorly configured model first calls for diagnosis within the existing method.

Keep the direct method as a meaningful comparator. It remains a sound choice if the split yields too little to justify information loss, delay, and maintenance.

### 4.5 Allow a conditional combination of direct and decomposed methods

If direct prediction suffices for some requests and others need more work, retain both capabilities and define the status information that runtime selection will require. A direct result can also initialize search, enter a candidate set, or provide an independent point of comparison.

Specify what condition would justify extra work, what information can identify it, and how that work could change the result. Runtime design determines which instances take each path and how to allocate computation within the available permissions and budget.

Each retained path must be capable of delivering the result and evidence claimed for it.
