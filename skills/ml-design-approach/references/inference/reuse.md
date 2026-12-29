# Precomputation, reuse and approximation

Chapter XIII · §§1–5 · [§§6–8](refine.md) · [§§9–11](stopping.md) · [§§12–16](cost.md)

**Given the required quality, available information, and delivery deadline, which work is worth doing in advance and reusing across cases? What computation does the current case still need, how should the system allocate additional resources, and when can it stop and deliver a valid result?**

A learned model may solve a task directly. The system can also search, iterate, optimize, compare candidates, or check and repair a result for each case. Indexes, features, caches, precomputed results, and learned approximations can move part of this work ahead of a request or make it available to later requests. These choices affect time to the first result, attainable quality, operating cost, and maintenance.

Three decisions define a working procedure. **What can the system prepare and reuse? What must it compute for this case? How will it allocate resources and end computation?** Identify the per-case operation that preparation eliminates, the limitation each additional operation could address, and the valid result retained at termination.

Computation here includes model execution, retrieval and matching, numerical solution, candidate construction, comparison, verification, and correction. [Chapter XII](retrieval.md) determines what information a new observation supplies. [Chapter XVI](../interaction/history.md) selects the next query, measurement, or action in light of the current result. Include the waiting time, calls, and subsequent processing at those interfaces in the budget.

| Related work | Conditions it establishes | Decision in this chapter |
|---|---|---|
| Task requirements and [Chapter I](../formulation/targets.md) | Deliverable, consequences of error, deadline, quality, and feasibility | Which operations are necessary, what quality can improve, and when to deliver |
| [Chapter II](../formulation/candidates.md) and [Chapter III](../formulation/joint.md) | Answer space, relationships among objects, required properties | What search and approximation must preserve, and which intermediate results are deliverable |
| [Chapter IV](../data/observations.md), [Chapter V](../data/supervision.md), [Chapter VI](../data/allocation.md), and [Chapter VII](../data/pretext.md) | Available records, supervision, teachers, rewards, and auxiliary tasks | What expensive computation could be learned in advance, and what approximation the evidence supports |
| [Chapter VIII](../models/families.md) and [Chapter IX](../models/reuse.md) | Existing models, rules, solvers, and actual interfaces | Which budgets these capabilities support, and whether they allow preparation, continuation, or state reuse |
| [Chapter X](../system/interfaces.md) | Component responsibilities, dependencies, checks, repair paths | Which stages to run early, how much to spend at each, and which products can be reused |
| [Chapter XI](../system/learning.md) | Adjustable components, task feedback, and properties to retain | Which budgets, approximations, and stopping conditions training must cover |
| [Chapter XII](retrieval.md) | Current inputs, their sources, organization, and freshness | Computation after acquisition, validity of prepared products, and changes that require recomputation |
| [Chapter XIV](../deployment/routing.md) and [Chapter XV](../deployment/sharing.md) | Responders, aggregation, alternatives, sharing, and adaptation | Supply actual costs, opportunities for additional work, and recomputation after updates |
| [Chapter XVI](../interaction/history.md) | Permitted subsequent queries, measurements, and actions | Supply remaining resources, the current valid result, and the computational interface for continuation |

The decision can concern a single cache or a complete procedure with offline preparation, per-case budgets, and stopping rules. Specialists handle training, kernel implementation, service configuration, and evaluation protocols. This chapter specifies the choices they must implement and check.

## 1. Establish the scope, quality requirements, and resource constraints

**What must the system deliver, which properties must it satisfy, what constrains computation, and which capabilities and signs of progress are available during execution?**

### 1.1 Identify the unit to which the budget applies

Carry forward the unit in the task definition. It may be one object, a jointly solved set of objects, a sequence, a session, or a complete job. Shared inventory, joint constraints, comparisons across objects, or a required batch output can make a group the unit of both computation and delivery.

A request can include several model calls and rounds of computation. Record stage-level work and complete request cost, identifying the unit subject to limits on time, calls, or resources. If results can serve several requests, specify where sharing is valid.

Some tasks allow a partial result followed by completion. Others require a complete result at the first delivery. Give the requirements for both the first and final products and establish whether a downstream consumer can use streamed intermediate content.

### 1.2 Specify validity, potential improvement, and deadlines separately

State what makes a result deliverable. This may require complete coverage of the objects and outputs, a parseable format, satisfaction of hard constraints, completion of required checks, or an established level of quality. Then identify the quality differences among valid results that justify further work.

Separate properties checkable for each case, such as format, constraints, and execution status, from predictive quality supported by task-level validation. When the outcome is still unknown, runtime decisions use established conditions and risk evidence. Evaluate actual error once outcomes arrive. A **valid result** throughout this chapter means a result meeting the stated delivery requirements.

An exact optimum, an approximation with a known error bound, a feasible solution, and a prediction that has passed specified checks support different claims. Match the solver and acceptance test to the claim required. Some tasks produce a usable result early and permit improvement. Others require a prescribed sequence before any result is usable.

Time to initial response, time to the first valid result, time to completion, and the hard cutoff may all matter. Establish how the first valid product can be obtained on time and which permitted status or alternative applies if none is available.

### 1.3 Identify what can be known before the case arrives

List dependencies on fixed rules, model parameters, stable object records, the request, live state, current candidates, and earlier iterations. Work can move earlier only once its dependencies are determined.

Stable inputs can support an index, representation, reusable computation structure, materialized result, or learned approximation. Bind current inputs at request time. When cases share structure but differ in values, reuse the structure or compatible state and recompute the parts that depend on the new values.

Preparation may take place offline, at release, on a refresh schedule, or after the first request for an item. Computing on first use suits items that are hard to enumerate and likely to recur. Choose timing from expected reuse, changes to dependencies, and the cost to the first request.

### 1.4 Express the budget in units that reflect actual resources

| Budget | What it limits | Conditions to establish |
|---|---|---|
| Wall-clock time or deadline | How long the user or next stage waits | Queueing, acquisition, computation, verification, output, and points at which execution can stop |
| Calls, candidates, nodes, or iterations | Number of units of algorithmic work | Variation in cost per unit and inclusion of comparison and acceptance |
| Input, output, or internal reasoning tokens | Sequence content permitted by the model interface | Stage-specific cost, completion, and what the actual interface counts |
| Computational work | Floating-point operations (FLOPs), device time, or solver work units | How hardware, implementation, precision, and parallelism translate work into cost |
| Peak memory and storage | Models, states, candidates, and caches held simultaneously | Lifetimes, sharing, transfers, and recomputation |
| Call charges or total cost | Resource expenditure or external service charges | Billing, cache hits, retries, and shared overhead |
| Shared throughput and capacity | Concurrent or sustained request volume | Request mix, contention, queueing, and tail latency |

The same number of steps can involve different lengths, candidate sets, and solver difficulty. Define a unit of work and measure its relationship to latency, expenditure, and resource use. Preserve each binding constraint when several must hold together.

Combine quality and expense into a common cost only when the task permits that tradeoff. Keep fixed charges, hard deadlines, and per-case feasibility explicit so that the design can identify admissible procedures and the limiting resource.

### 1.5 Check which computation can be controlled and observed

Inspect the model, solver, and tool interfaces. Which inputs, depths, precisions, iteration counts, candidate counts, search ranges, and time limits can the system actually set? Use the available ranges when comparing routes. Specify any new interface a proposed route requires.

Determine what execution returns, including candidates, feasible solutions, objective values, errors or residuals, bounds, verification outcomes, progress signals, consumed resources, and termination status. Additional work and stopping decisions must use observable information.

For interruption, resumption, or staged execution, identify safe stopping boundaries, preservable state, and version dependencies on resumption. A service that returns only at the end of a call requires a different budget from a solver that can expose a current feasible solution or intermediate state.

### 1.6 Identify which operation could change the current limitation

Check whether the inputs distinguish the target cases, whether the existing capability can express the required result, and whether execution completed its assigned work. Specify what more computation would improve.

Limited coverage can justify more construction or search. Poor choice among existing candidates can justify better scoring or checking. Insufficient numerical accuracy or convergence can justify iteration. A checkable violation can justify diagnosis and repair. Information already obtained may need better organization, reading, or transformation.

If a missing observation supplies the decisive distinction, establish what further computation on the same information could accomplish. Refer the information gap to Chapters XII and XVI to identify permitted observations. Limitations of the model or solver structure return to Chapters VIII and X, respectively.

### 1.7 Distinguish operational facts, preferred routes, and evidence for adoption

Case dependencies, scope of reuse, version changes, available controls, interruption boundaries, output states, and resource limits determine which candidates can run. They do not quantify their benefits.

Evidence from the complete task must establish how much more computation helps, which requests benefit, how much caching or learned approximation saves, and whether stopping signals are reliable. Explain the mechanism and existing support for the preferred route. Base adoption on the complete procedure proposed for deployment.

## 2. Choose a computational route from the remaining limitation and available interfaces

**What can move ahead of the request, what should run directly or improve over time for this instance, and how will capabilities, resources, and valid results fit together?**

### 2.1 Separate reusable work from case-dependent work

Trace each stage of the existing procedure, marking input dependencies and the conditions under which they change. Work independent of a request, or dependent only on stable objects and versions, is a candidate for preparation. Complete the rest with current information.

One stage can contain both kinds of work. A stored representation still requires a current similarity calculation. A reusable computation structure still needs current values. A learned starting point still needs current constraint checks. Identify the operation actually eliminated and the work retained.

Deterministic computation and learning can both produce reusable assets. Specify whether an asset provides an exact result, an acceptable approximation, search guidance, an initial solver state, or the final answer. That role determines how to inspect or continue it.

### 2.2 Use confirmed conditions to identify candidate routes

| Confirmed condition | Candidate route | Work required for this case | Main benefit and cost |
|---|---|---|---|
| Cases share stable inputs or computation structure | Precompute features, representations, indexes, common structures, or intermediates | Bind the case and run the remaining operations | Less repetition, with construction, storage, versioning, and refresh costs |
| Previous results have identifiable reuse conditions | Match dependencies and reuse a result or state | Check applicability and continue if needed | Cheaper repeat solutions, subject to valid hits and recovery after invalidation |
| Related problems recur and suitable training evidence exists | Learn a mapping, solver initialization, or update | Run the approximation, check, and correct as needed | Learn recurring regularities in advance, with training cost and distribution limits |
| Inputs and existing capabilities suffice for delivery | Solve directly at an established budget | Execute the forward pass or rules and required acceptance | Predictable resource use, within the coverage of the capability and budget |
| Coverage or comparison limits quality | Add candidates, branches, comparison, or verification | Construct and evaluate candidates under current conditions | Exploits instance-specific structure, subject to construction, scoring, and checking ability |
| Precision, convergence, or a repairable violation limits quality | Iterate, optimize, increase precision, or repair | Preserve state and produce a new valid result | May improve the result if progress can be observed and termination handled |
| Cases differ recognizably in difficulty and benefit from more work | Allocate by case or progress | Estimate continuation value and run the chosen operation | Concentrates resources where useful, at the cost and risk of control decisions |
| A valid result is available early and admits improvement | Preserve it while working within the budget | Decide whether a new result merits replacement | Handles interruption and shifting deadlines if validity and improvement can be checked |

Combine routes when appropriate, for example preparation, a fixed first pass, and adaptive continuation. A local decision may change only one stage. Specify incremental benefit, operational dependencies, and the result available at budget exhaustion.

### 2.3 Choose the operation, its scale, and its execution separately

The operation may be forward prediction, nearest-neighbor lookup, tree search, numerical solution, or rule checking. Its scale may be depth, candidate count, iterations, or precision. Its execution may be sequential, parallel, batched, or based on shared state.

These choices have different effects. More candidates may improve coverage. Higher precision may change a feasibility judgment. Parallel execution may shorten waiting and raise peak demand. Verify the assumptions of an acceleration intended to preserve the meaning of a result.

For each change, state which inputs, objectives, and acceptance conditions hold fixed and which approximations may change. This distinguishes benefits from more useful work, a different approximation, and faster execution of the same work.

### 2.4 Connect the first valid result, subsequent work, and final acceptance

Choose the path to the first deliverable, the operations that could improve it, and the criterion for replacing it. Start from a direct solution, valid cache entry, or feasible initial point when possible. Other tasks require construction and checks before improvement can begin.

Specify the state and inputs for each further operation. Generating an independent candidate, extending a path, refining local precision, and checking a constraint require different states and have different recovery conditions. Identify what each operation returns and how it rejoins the solver.

Reserve time and resources for acceptance, output construction, and transfer. At the stopping boundary return the retained deliverable and report outstanding quality or solver status. If none exists, follow the return procedure in section 11.

### 2.5 Base additional computation on signals available in deployment

Possible signals include request size and structure, candidate disagreement, objective improvement, residuals, feasibility checks, solver bounds, and validated model signals. Check that each is available before the decision and determine the strength of the conclusion it supports.

A certificate can establish its stated condition for delivery or stopping. A signal empirically associated with correctness or improvement needs evidence of applicability and the consequences of errors. Include the cost of learning, observing, and running the controller.

Some requests can receive budgets at entry. Others reveal their difficulty only after work begins. State which observations the first stage should produce and how those observations change subsequent allocation. Sections 9–11 develop the corresponding rules.

### 2.6 Specify outcomes for normal completion and budget boundaries

For each route, specify returns for completion, meeting a quality condition, exhausting time or resources, external cancellation, and execution failure. Distinguish a valid solution, an unchecked candidate, a partial output, and the absence of a valid result.

If partial or staged delivery is allowed, specify its coverage. When a complete result is required, protect the path that can deliver one. Use an alternative model, transfer, or other handling only along a route allowed by [Chapter XIV](../deployment/routing.md).

Concurrent use may change the resources available to a shared system. Budgets can respond to confirmed changes while preserving task quality and hard constraints. Give engineering the adjustable investments and the required result properties.

### 2.7 Follow the three decisions through the chapter

Sections 3–5 cover preparation, reuse, and learned approximation. Sections 6–8 cover direct computation, search, iteration, optimization, and checks for a case. Sections 9–11 allocate budgets, assess progress, and define termination and delivery. Sections 12–13 examine actual operating conditions and full costs. The last three sections cover evidence for revision, connections to adjacent design decisions, and the final handoff.

For a local question, start with the relevant section. The resulting decision should identify work completed early, work still needed per case, the basis and limits for further investment, and the exact valid result available at stopping.

## 3. Build reusable products in advance

**Which known inputs are worth processing early, what reusable product should that work yield, what must the request supply, and how will the product track changes to its dependencies?**

### 3.1 Find a unit of computation that persists across cases

Trace the procedure from [Chapter X](../system/interfaces.md). Separate inputs known before the request from those available only for the current case. Precompute independently evaluable functions of the former. Leave explicit inputs for the current query, live state, instance constraints, and new observations.

Identify whether repetition concerns the whole task or one operation. Repeatedly processing an object may justify an object representation. Queries over the same collection may justify an index. Recurring filters may justify storing a derived result. Shared rules or constraints can support advance parsing and compilation. A reusable unit that follows the actual invariant is more likely to survive changes elsewhere.

Define the product as an interface. Specify the known inputs it consumed, its output object, representation, or structure, the consumer, and the current parameters still required. When a computation must observe both the request and a document, prepare the common part and retain their interaction at request time.

Use actual repetition and per-case expense to identify candidates. A stable collection favors precomputation when enough requests would otherwise repeat expensive work to cover the costs of building, refreshing, and retrieving the reusable result. [Section 13.2](cost.md#132-use-valid-reuse-to-estimate-break-even-volume) gives the break-even comparison. Computing on demand limits wasted work for single-use objects or products whose useful life is shorter than preparation.

### 3.2 Split features and representations into stable and current parts

Precompute object attributes, historical statistics, text encodings, or multimodal representations for prediction, retrieval, or interpretation. Determine the unit represented and whether it depends on a whole object, segment, time window, or relationship. Preserve the distinctions the task needs.

Encode stable content once. Add frequently changing fields, the query, and new observations on demand. Historical features need a cutoff and window. New records, sliding windows, late arrivals, and revisions can require different updates. Retain incremental state when the old state and change suffice for an exact update. Otherwise recompute the affected scope.

An encoding depends on the encoder, preprocessing, segmentation, pooling, normalization, and dimensions. Record these versions for the consumer. If model adaptation changes the representation space, establish whether old representations remain usable and which objects need re-encoding.

Check whether the original consumer jointly encoded the inputs. Separate encodings can reduce work while losing fine-grained interactions between a query and an object. Retain online joint processing where consequential. Compare the interactions preserved and the work saved.

### 3.3 Prepare distinct products for repeated lookup and repeated computation

An index organizes records so that a query can narrow its search. A materialized result stores a completed computation for direct reading under the same definition.

| Repeated work | Product to prepare | Work still required | Tradeoff |
|---|---|---|---|
| Locate objects in a stable or maintainable collection | Retrieval representations, inverted or vector indexes, graphs, lookup structures | Express the query, filter, compare precisely, read required records | Construction and storage buy speed. Approximation may reduce coverage |
| Read the same aggregation, join, or derived result | Materialized results, feature tables, statistical summaries | Read an applicable version and add missing conditions | Less online work, greater dependency and refresh costs |
| Evaluate a known computation over the same parameter range | Lookup table, discrete grid, precomputed solutions | Locate, interpolate, correct locally, or verify | Cheap queries, subject to coverage density, dimension, and approximation error |
| Use several views of the same object | Shared base representation and views derived on demand | Consumer-specific transformations and combinations | Avoid repeated base processing while paying for storage and reading |

Faiss describes the speed, memory, and accuracy tradeoffs of indexes, compressed representations, and search procedures. Compare build cost, updates, query cost, and candidate coverage on the workload. A 768-dimensional vector of 32-bit floats occupies 3,072 bytes. Product quantization into 64 eight-bit subcodes uses 64 bytes for the code, one forty-eighth of the raw vector size, before index overhead. Distances computed from the compressed representation are approximate, so check recall. [Douze et al. (2026)](https://ieeexplore.ieee.org/document/11202651/)

Freshness matters for materialized results. PostgreSQL materialized views persist a query result and update it on refresh. Specify which computation time the request accepts and when it needs recomputation or a supplement for intervening changes. [PostgreSQL Global Development Group (2026)](https://www.postgresql.org/docs/18/rules-materializedviews.html)

### 3.4 Prepare shared rules and computation structures

Rules, grammars, database schemas, relationship topologies, or constraint templates may recur with different values and objects. Compile rules, parse schemas, build common graphs, analyze sparse structure, or generate parameterized templates in advance.

Distinguish changes in structure from changes in values. Identical object counts can conceal different connections. Identical constraint forms may use different coefficients. An unchanged output format can accompany different tokenization. Derive validity conditions from the actual inputs to construction.

Structured generation can prepare common format and constraint machinery. SGLang precomputes part of the work for constrained decoding. Adoption depends on repetition of the rule, current output constraints, and the interfaces exposed by existing components. [Zheng et al. (2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/724be4472168f31ba1c9ac630f15dec8-Abstract-Conference.html)

A common structure can be reused alone or alongside a factorization or state already computed for particular values. Section 4 covers the latter. Identify the common work and the structural changes that require rebuilding it.

### 3.5 Choose construction time from coverage, popularity, and first-response requirements

| Request pattern | Construction to consider | Benefit and obligation |
|---|---|---|
| Known collection, most objects recur during their valid lives | Build the collection in advance | Ready at first use, with full upfront construction and storage |
| Large potential collection, few objects actually used | Compute and save on first use | Less unused work, with the full cost on a first visit |
| Identifiable popular subset and a long tail | Prepare common items, build others on demand | Balances first response and wasted work, with continuing evidence of popularity |
| Frequent changes support local updates | Update on change or in batches | Smaller refreshes require reliable change records and local update interfaces |
| Long preparation and acceptable levels of detail | Make the necessary level available first, then add detail | Earlier service requires an explicit quality and coverage claim for each level |

Combine methods as needed. Establish how requests are answered before construction finishes and how often the result will be used afterward. Idle capacity may reduce interference with foreground requests, but builds and refreshes consume resources. Rarely used products still require storage and maintenance.

If even the first request has a strict deadline, provide an available path or move the necessary build earlier. Identify when deferred products become available to later requests. Count them only after completion.

### 3.6 Refresh according to dependencies and use compatible versions together

Record each product's data version, computation definition, model or solver version, time interval, and downstream interface. Trace a change to the affected object, history interval, index shard, representation collection, or dependent result. Dependencies determine refresh granularity.

New objects may need only incremental encoding. An encoder update may change the entire representation space. A new aggregation definition may require recomputing historical values. Update locally where possible and recompute jointly where necessary.

A query representation and collection encodings, an aggregate and its denominator, or an index entry and source record must form an interpretable set. Use consistent snapshots during updates or establish compatibility for any mixed versions. Refresh on a change event, schedule, request, or combination. Base intervals on tolerated staleness and trigger earlier refresh after consequential changes.

### 3.7 Preserve a request-time path for missing products and update transitions

New objects may lack products. Invalidation, eviction, and updates also cause temporary gaps. Identify a usable response for each case. Compute in full on demand, use a still-permitted version, read a coarser product, or take another authorized path.

Check the observation time, coverage, and approximation of old or coarse products against delivery requirements. Reserve time and resources for recomputation. If no available path meets requirements, return the agreed incomplete status or another permitted outcome. Establish whether a new object can be served before the next batch update.

First construction, upgrades, and mass invalidation may cause many simultaneous recomputations. Check that the original path remains viable under that load and which products must be ready before switchover. Consumers need to distinguish completed, unfinished, and failed shared preparation.

Specify recovery and resource requirements here. Engineering implements concurrent deduplication, scheduling, transactions, and storage. [Section 12](cost.md#12-translate-the-design-into-actual-operating-conditions) compares the effects on latency and load.

### 3.8 Adopt preparation where it eliminates consequential request-time work

After preparation a request may still read, transfer, decompress, reorganize, encode additional inputs, or correct a result. Restore those operations to the end-to-end comparison. Establish whether the saved work was a bottleneck or a minor stage.

If reading and conversion approach recomputation cost, store a smaller unit or compute on demand. If a fast index misses necessary objects, improve coverage or change approximation. If refresh dominates, inspect reuse per valid version and update scope. If prepared representations lose important current interactions, retain joint processing online.

Deliver the list of prepared products, inputs and outputs, build timing, dependencies, refresh policy, and a request-time path when unavailable. Repetition, full request cost, and result quality determine the scope of adoption. [Section 13](cost.md#13-compare-preparation-and-per-case-solution-on-full-cost-and-delivered-quality) compares lifecycle costs.

## 4. Reuse previous results, common prefixes, and solver state

**Which parts of past computation remain useful, how can a request establish compatibility, and when should it use exact reuse, approximate reuse, or recomputation?**

### 4.1 Assign each reused product a role

A complete answer can eliminate further solution work. An intermediate state eliminates a completed prefix of work and lets the current case continue. A similar case can supply a candidate or initialization for current checks and improvement. Identify the operation the product is intended to save.

| Existing product | Current role | Required check |
|---|---|---|
| Complete answer or solution | Direct delivery or fixed postprocessing | Dependencies and delivery requirements still justify use |
| Shared encoding, parse, prefix, or execution state | Continue from a known position | Compatible context, versions, format, and consumer |
| Numerical factorization, search structure, or maintained shared state | Reuse part of the solution work | Which parameters can change and which changes require an update |
| Answer, solution, or trajectory from a similar case | Candidate, initialization, or basis for local correction | Applicability and cost of verification and continuation |

Intermediate work may remain usable after a complete result expires. Distinguish result quality, ability to continue from state, and finding an entry in a cache.

### 4.2 Define exact result caching by computational dependencies

An exact match covers the inputs and state able to change the result. These may include request content, objects, time range, source and model versions, solver parameters, relevant history, and permitted scope of use. Removing irrelevant dependencies increases reuse. Omitting a consequential one merges different problems.

Normalize equivalent inputs only where task semantics and component behavior justify it. Irrelevant formatting may be removed. Order, units, precision, missing values, and user state belong in the key when they matter.

For stochastic output, determine whether replay is permitted. A complete acceptable answer may be stored for reuse. A request for independent samples, exploration, or diversity can reuse deterministic work and sample again. Identical text may carry different sampling requirements.

Store completion status, required versions, and quality information with the entry. Give distinct uses to deliverable results, partial work, timeouts, and failures so that a consumer knows what a hit permits.

### 4.3 Reuse solver state and numerical factorizations through supported interfaces

For repeated parametric problems, distinguish common structure, numerical factorization, and iterative state. An unchanged sparsity pattern can preserve symbolic work. Compatible coefficients and solver settings can preserve a numerical factorization. An old solution or primal and dual variables can initialize a new solve. Each has different validity conditions.

The Operator Splitting Quadratic Program solver (OSQP) supports factorization caching and warm starts for repeated convex quadratic programs with a positive-semidefinite quadratic term. Identify which matrices and algorithm parameters stay fixed and which objective terms or bounds the interface can update. This determines the linear algebra work saved. [Stellato et al. (2020)](https://web.stanford.edu/~boyd/papers/osqp.html)

Pass the current objective, parameters, and constraints when an old state initializes a solve. Direct delivery of an old solution requires renewed evidence of current feasibility and quality. Keep the parameters and versions to which past optimality or error claims apply.

Search trees, expanded nodes, and local calculations may also be reusable. Check state definitions, feasible domains, and evaluation criteria. Reusing a processing order needs different evidence from retaining old pruning conclusions. Confirm supported update and resume interfaces.

### 4.4 Reuse common prefixes and model execution state

For identical prefixes, a causal language model can reuse attention keys and values (KV state). This saves prefill for the shared input. Unshared input and newly generated output still need processing. SGLang's RadixAttention organizes common prefixes in a tree for sharing across requests. [Zheng et al. (2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/724be4472168f31ba1c9ac630f15dec8-Abstract-Conference.html)

Exact reuse requires compatible prefixes and model conditions. vLLM identifies a block using the preceding block's hash, current tokens, and additional dependencies such as adapters and multimodal inputs. Check templates, tokenization, model version, positions, and state format for the system in use. [vLLM Developers (2026)](https://docs.vllm.ai/en/latest/design/prefix_caching/)

Identical text after different preceding content can have different contextual state. Stable material may form a shared prefix if reordering preserves the semantics and reading behavior established in [Chapter XII](retrieval.md). Approximate reuse of arbitrary segments requires evidence on error and current task quality.

For a conventional uncompressed KV cache, bytes per token are approximately $2\times\text{layers}\times\text{KV heads}\times\text{head dimension}\times\text{bytes per element}$. With 32 layers, eight KV heads, head dimension 128, and 16-bit values, this is 128 KiB per token, 512 MiB for 4,096 tokens, and 16 GiB for 32 such resident sequences before sharing or overhead. PagedAttention manages KV memory in pages and supports sharing within and across requests. Assess shared fraction, residency, remaining generation length, and concurrency. Compare work per request and service throughput separately. [Kwon et al. (2023)](https://doi.org/10.1145/3600006.3613165)

### 4.5 Check approximate reuse for similar requests against the current case

When exact repeats are rare, retrieve answers or solutions to similar cases. GPTCache demonstrates semantic caching using representations and similarity search. [Bang (2023)](https://aclanthology.org/2023.nlposs-1.24/)

Identify distinctions that determine whether an answer transfers. Explicit fields can restrict entity, time, numerical bounds, units, negation, constraints, and observation scope. Use semantic similarity to retrieve candidates, then check that the current requirements preserve or satisfy those distinctions.

Use a result directly when current conditions establish applicability. Send it to an explicit correction step when part must change. Otherwise use it as a candidate or initialization for a new solve. For each role, count the work saved and the cost of adaptation, checks, and potential recomputation.

The consequences of false hits and available checks determine coverage. Cheap checking, executable verification, and localized differences favor approximate reuse. Where semantics are difficult to confirm, narrow the match, reuse an intermediate product, or solve the current case in full.

### 4.6 Allocate storage by the value of a valid hit

Balance reuse probability, work saved per use, useful life, size, and reading cost. A frequent but cheap computation may merit little storage. An expensive, durable intermediate result may be more valuable than a large complete output.

Prefixes, representations, solver states, and full results can have different retention and eviction policies. Sharing among branches of one case, neighboring requests, or distant batches imposes different storage and invalidation costs. After evicting one layer, it may still be possible to resume from an earlier retained state.

Cache entries compete with active tasks for memory. SGLang uses a common memory pool for cached state and active requests. Choose what deserves scarce working memory from actual valid hits and workload. [Zheng et al. (2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/724be4472168f31ba1c9ac630f15dec8-Abstract-Conference.html)

Reassess the policy when popular items change, long contexts become more common, or validity intervals shrink. Compare saved work, recomputation after eviction, and occupied capacity.

### 4.7 Integrate validity checks and recovery into the request path

A hit involves locating a product, checking dependencies, confirming its role, and continuing execution. Exact reuse usually depends on complete input and version matches. Approximate reuse also needs semantic, constraint, or quality checks. Budget for these operations.

Expire entries by events, versions, or permissible age. Changes to sources, models, user state, constraints, or task definitions invalidate products according to their dependencies. Unrefreshed entries take the established recomputation or continuation path. Carry forward access scope and time requirements from [Chapter XII](retrieval.md).

Updates can occur between lookup and use. Specify the consistent state read and whether the task permits it through delivery. Store new results against the dependencies actually used to compute them.

Both invalidation and a miss need a runnable path. For repeat failures, partial products, or stale states, specify continuation, recomputation, or an alternative valid route. Engineering implements the cache. The design supplies matching, validity, and recovery rules.

### 4.8 Decide how much to reuse from current quality and full cost

Hit rate counts requests that found an entry. Adoption depends on how many hits were usable, which operations disappeared, and the costs of false hits, checking, reading, invalidation, and recomputation.

| Observation | Check first | Possible change |
|---|---|---|
| Many hits, but old versions or conditions affect results | Dependency completeness and semantic checks | Add matching conditions, narrow coverage, or reuse only intermediate state |
| Similar results help but direct return violates current constraints | The role the old product can validly play | Correct, verify, or continue the solve |
| State reuse saves work but memory limits service | Competition between residency and concurrency | Store fewer layers or stages, change eviction, or shorten residency |
| Most requests still require recomputation | Repetition, validity interval, and match granularity | Store a more widely shared part or invest less in caching |
| Checking and adapting a hit cost nearly as much as solving | Check coverage and work that can actually be saved | Use exact matches, earlier intermediate products, or direct solution |

Deliver the objects stored, match criteria, scope, state interface, checks, invalidation recovery, and adoption and exit conditions. [Section 13](cost.md#13-compare-preparation-and-per-case-solution-on-full-cost-and-delivered-quality) compares first requests, version transitions, mass invalidation, and normal hits.

## 5. Learn approximations that reduce per-case solution work

**Can training turn recurring expensive work into a cheaper capability, and should deployment use its output directly or continue computing on the current instance?**

### 5.1 Identify a repeated family of problems

When instances share learnable regularities and inference, optimization, search, or generation from scratch is expensive, training can reduce subsequent work. In **amortized inference or optimization**, a model takes the conditions of the current case and returns an approximate quantity, a starting point, or a capability used by a continuing solver.

Specify what the family shares, such as problem form, data regularities, constraint structure, solution distribution, or local decisions. Identify varying parameters, observations, objects, and boundary conditions. Deployment inputs must express the distinctions, and training evidence must cover the intended service range.

Learning evidence can include previous solutions, outputs of an expensive teacher, an executable solver, task losses, residuals, or interaction feedback. Chapters V, VII, and XI establish their meaning and use. Determine here whether generating and learning from them is worth the upfront cost.

Repeated stable tasks, tight online deadlines, and sufficient offline resources favor this route. For rapidly changing tasks, poor training coverage, or cheap existing solves, first consider reuse of existing solvers and intermediate results. Identify the work worth learning from what remains.

### 5.2 Choose the learned interface from the operation it should replace

| Repeated work | Learned product | Remaining work and conditions |
|---|---|---|
| Infer similar unknowns or solve similar problems | Solution, distribution parameters, required statistics, or other approximation | Inputs identify the instance. Output meaning and quality fit the consumer |
| Run an expensive model, teacher, or multistep procedure | Cheaper model or shorter procedure | Required current information remains available and deployment achieves task quality |
| Iterate from a poor initial state | Starting point, primal and dual state, or another initialization | The solver accepts and continues the state under current constraints |
| Spend heavily on fixed updates, search, or local decisions | Update rule, preconditioner, search priority, or local proposal | Current state and objective are accessible, with required checks and guarantees |
| Solve a family of related numerical problems | Surrogate or function-to-function operator | Identify current parameters, boundaries, and supported range. Correct where needed |
| Generate in more steps than the online budget permits | Few-step generator | Method supports the intended step count, quality, and coverage |

**Full amortization** produces the desired approximation with a learned mapping. **Semi-amortization** refines its output using the current objective. Decide whether to emit a final quantity, initialization, or state from which a solver can continue. [Amos (2023)](https://arxiv.org/abs/2202.00665)

Choose the expensive operation that generalizes across cases. Learning only an initialization preserves a mature solver. Direct approximation can save more online work. Local decisions suit a reliable solver with a concentrated efficiency bottleneck.

### 5.3 Distill an expensive capability into a cheaper deployment path

An existing model, ensemble, solver, search procedure, large language model (LLM), or agent may produce useful training evidence. Generate and filter it in advance. A teacher can supply answers, scores, distributions, candidates, or process information. Choose evidence to fit the objective and deployment interface.

Knowledge distillation can transfer capabilities of an expensive model or ensemble to a deployed student. Pay for teacher generation and student learning upfront to reduce recurring expensive calls. [Hinton et al. (2015)](https://arxiv.org/abs/1503.02531)

A teacher can execute multistep reasoning, search, decomposition, or tool-assisted procedures. Confirm the products before using them to train a shorter route. Distillation of selected System 2 methods illustrates learning to generate an answer without reproducing the same intermediate reasoning. Check transfer for the specific capability being compressed. [Yu et al. (2024)](https://arxiv.org/abs/2407.06023)

Identify resources available only to the teacher and those still needed by the student. Examples of reasoning can teach a procedure. Current facts, constraints, and observations still need to reach deployment inputs.

Compare quality and cost across a direct student answer, a checked student draft, and the retained expensive procedure. Include teacher calls, filtering, training, and later updates within the period of effective use. [Chapter V](../data/supervision.md) covers evidence for correcting low-quality teacher products.

### 5.4 Learn an initialization, update, or local search decision

If the solver is reliable but starts poorly, iterates slowly, or explores in an inefficient order, learn the part responsible. Check whether it accepts an initial solution, auxiliary state, preconditioner, update, branching decision, or candidate proposal. Specify which operations remain with the original algorithm.

A learned warm start maps instance parameters to initial state before running the current solver. Sambharya and colleagues study warm starts for fixed-point iterations and analyze properties under specific operator assumptions. Specify the initialized variables and how the solver proceeds and checks the result. [Sambharya et al. (2024)](https://jmlr.org/papers/v25/23-1174.html)

A learned update directly changes how computation proceeds. A learned optimizer trained over a family of tasks illustrates this option. Compare full cost per step, total steps, and whether deployment objectives and iteration counts fall within the evidence. [Andrychowicz et al. (2016)](https://proceedings.neurips.cc/paper/2016/hash/fb87582825f9d28a8d42c5e5e5e8b23d-Abstract.html)

Check which original properties survive. Initialization and legal processing order can vary within a solver's permitted interface. A learned preconditioner or update map may require new structural and convergence conditions. Carry forward guarantees only under their applicable conditions. Otherwise define the supported regime, checks, recoverable states, and return to the established solver.

In discrete optimization, Gasse and colleagues learn branching-variable selection from the variable–constraint bipartite graph of a mixed-integer program. This can change search efficiency while retaining the solver. Reordering legal exploration and removing candidates or regions have different implications for completeness. Specify which the model does. [Gasse et al. (2019)](https://papers.neurips.cc/paper_files/paper/2019/hash/d14c2267d848abeb81fd590f371d39bd-Abstract.html)

If a suggestion fails or progress stalls, return to the established initialization, update, or search rule after checking state validity. Compare model scoring and extra checks with the iterations or search nodes saved.

### 5.5 Design explicitly for few-step solution or generation

Repeated iterations can motivate a learned fixed- or bounded-step procedure based on the original algorithm. The Learned Iterative Shrinkage-Thresholding Algorithm (LISTA) uses a sparse-coding iteration structure to learn a fast approximation across examples. [Gregor and LeCun (2010)](https://icml.cc/2010/papers/449.pdf)

Choose quality and permitted steps together. For fixed depth, shared updates, or continuing iteration, establish what compute the model supports and whether more steps improve the objective. Modeling specialists specify structure and training. The design states the deployment budget range and output.

Consistency models support one- or multistep generation, with distillation from a diffusion model or direct training. These options change the tradeoff among training expense, sample quality, and deployment steps. [Song et al. (2023)](https://proceedings.mlr.press/v202/song23a.html)

Few-step generation needs checks of quality, coverage, and diversity. Few-step numerical solution needs error, feasibility, and downstream checks. Where the task requires a particular distribution or precision, use evidence that addresses that requirement.

Deploy first within the supported range. Adaptive continuation requires an interface and evidence on quality after extra steps. The ability to change a loop count in code alone supplies neither.

### 5.6 Approximate repeated numerical computation with a surrogate or neural operator

For a family of numerical problems governed by common mechanisms, learn a mapping from instance parameters to the required output. If inputs and outputs are functions or fields, an operator can approximate the full solution mapping across instances.

The Fourier neural operator learns solution operators for families of parametric partial differential equations. Specify parameters, boundaries, geometry, discretization, and required accuracy for the current problem. Establish the service range the method and training evidence support. [Li et al. (2021)](https://openreview.net/forum?id=c8P9NQVtmnO)

The surrogate can return a final quantity, coarse solution, local response, or state for the original solver. Learn the part with the greatest defensible saving. If the task needs only a few statistics, retain the target from [Chapter I](../formulation/targets.md) and avoid the cost of approximating unused state.

When inputs fall outside covered parameter ranges, or the constraints or mechanisms change, use the numerical solver and retain its results to inform later updates. Residuals, conservation laws, and boundary checks offer local evidence. Structural assumptions and numerical theory determine which error claims follow.

Include encoding, model execution, field or mesh conversion, and corrections. If boundary treatment and refinement dominate despite a fast model, narrow the approximation or use the surrogate as a more valuable initialization.

### 5.7 Decide whether to use, verify, or correct an approximation

Use an approximation directly when its quality satisfies the permitted delivery conditions. Hard constraints or tighter accuracy may require inspection, projection, repair, and continued solution. If substantial search is necessary, use the output as a candidate or initialization.

For every combination, specify what the model supplies, which properties the current checks cover, and what corrections can change. Format checks, constraint tests, objective recomputation, residuals, and full execution have different scope. Optimality, bounded error, and distributional quality need mechanisms that justify those claims.

Compare saved work with checks and correction. Some inputs may pass immediately while others require long refinement. Identify a runtime signal for the distinction and a deliverable at the budget boundary. The following sections develop allocation and stopping.

Correction uses the current objective, constraints, and state interface. Judge an old teacher solution, an earlier parameter range, or a coarse approximation under current conditions. Return to the existing solver if its starting point is better. Expand use as an initialization if the approximation consistently shortens subsequent work.

### 5.8 Define adoption from complete benefit and distribution changes

Upfront cost includes training-example generation, teacher or solver calls, filtering, learning, and initial deployment. Refresh, version changes, and maintenance enter when incurred within the use period. Per-case expense includes reading inputs, running the model, verification, correction, and recovery.

Compare at equal delivery requirements. Fewer expensive learned steps can take longer overall. Lower mean error may conceal cases that cannot be corrected before their deadlines. A cheaper direct output must satisfy the permitted approximation. [Section 13](cost.md#13-compare-preparation-and-per-case-solution-on-full-cost-and-delivered-quality) develops the lifecycle comparison.

When inputs, parameters, objectives, or the teacher change, locate shifts in approximation quality and correction cost. Keep the supported domain, send new cases to the solver, add training evidence, update locally, or reconsider the task family and model. [Chapter XV](../deployment/sharing.md) and the relevant specialists design the update.

Deliver the recurring task family, learned product, source of training evidence, deployment inputs and compute range, and the rules for direct use or correction. Adoption and revision depend on current quality, full cost, and supported coverage.
