# Retrieval, ranking, prediction and execution

Chapter X · [§§1–4](interfaces.md) · §§5–8 · [§§9–12](coordination.md) · [§§13–16](dependencies.md)

## 5. Generate, filter, rank, and select candidates

**How can an affordable first stage retain the answers that merit close examination, and how should the system convert detailed comparisons into a result that meets the requirements as a whole?**

### 5.1 Let collection size and downstream cost determine whether to use stages

Establish whether the answer space can be enumerated or searched, how many objects it contains, how often it changes, what each request can retrieve, and what a detailed scorer must read. Score all objects when this is affordable. A cheaper generation stage becomes attractive as the collection or the cost per detailed comparison grows.

The first stage brings plausible objects into reach. The next uses fuller attributes, local content, or relations between objects. Dense Passage Retrieval (DPR) retrieves passages through indexable dense representations. ColBERTv2 retains multiple local vectors for late interaction. They illustrate different allocations of work between precomputation and query-dependent comparison ([Karpukhin et al., 2020](https://aclanthology.org/2020.emnlp-main.550/), and [Santhanam et al., 2022](https://aclanthology.org/2022.naacl-main.272/)). Use the model and representation decisions from Chapters [VIII](../models/families.md) and [IX](../models/reuse.md) to define each stage's scope and output.

Count candidate lookup, content access, repeated encoding, and transfer alongside the expensive work saved. After reducing the set, check that it still supports the final choice. These gains and losses determine how many stages to keep.

### 5.2 Merge different candidate sources at a consistent level of identity

A lexical index, a dense index, structured fields, and a specialized generator can each propose items for a common comparison. Establish which request conditions each accepts, the types of objects it returns, its timing, and its maintenance needs. Identify the coverage each parallel source is expected to add.

Each source returns object identifiers, required content, within-source ranks and scores, and the data or index version. Resolve identities and duplicates before forming the downstream set. Preserve the fact that several sources found an object. Keep distinctions among versions, passages, and entities at the resolution the deliverable requires.

Reciprocal rank fusion combines list positions across sources ([Cormack et al., 2009](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf)). [Chapter II, Section 4.5](../formulation/candidates.md#45-check-complementarity-before-combining-retrieved-lists) gives the formula and parameter guidance. Rank fusion uses each source's ordering directly. If score magnitudes matter, establish their scales and comparison ranges, then apply an appropriate transformation or learned fusion. The resulting ranking score retains its interpretation as a ranking score.

Additional sources can find missed objects and can be updated separately. They also require calls, identity mapping, duplicate handling, and fusion maintenance. Use the number of additional useful candidates and the full cost to choose sources and the content each should supply.

### 5.3 Give rule-based filters and learned screening different criteria

A deterministic rule can enforce established eligibility, availability, and hard conditions. Return the retained objects, reasons for exclusions, and rule version. A consumer can then distinguish a confirmed exclusion from a model's judgment that an item is unlikely to merit further work. Use learned estimates where relevance, feasibility, or quality is uncertain.

A learned filter returns a score or decision and its comparison scope. With a threshold or top-ranked cutoff, state whether an excluded object can be retrieved again and which requests may warrant expansion. A group of alternatives, a reserve pool, or a route back to the original query can keep interpretations available for later comparison.

Filtering avoids unnecessary work, but an erroneous exclusion can persist through all subsequent stages. Apply established rules directly. For uncertain criteria, balance the cost of mistaken exclusions against the number of candidates that can be retained and the opportunities for recovery.

Filtering also changes which examples reach the next stage. After changing a rule, threshold, or source, check the meaning and distribution of the objects reaching the consumer. [Chapter XI](learning.md) and specialist modeling work address how training examples can reflect that distribution.

### 5.4 Assign additional computation a distinct comparison to make

Specify what a reranker can see or express beyond the first stage. Examples include fuller attributes, local content, fine-grained matches between the request and a candidate, and relations across the set. Extra work is worth considering when it could change the selection.

One reranker may suffice. A ranking cascade applies progressively more complex decisions to a shrinking candidate set ([Wang et al., 2011](https://cs.uwaterloo.ca/~jimmylin/workspace/Ivory/docs/publications/Wang_etal_SIGIR2011.pdf)). For each level, specify its incoming set, what it reads, what score it returns, and how it retains candidates. Identify who can stop or expand the search.

A scorer may use fixed fields, separate encodings, local interactions, or joint reading. Reuse a model that can already perform the comparison. Add an information source or interaction when diagnosis identifies what is missing. The supervision findings determine which comparisons the labels or feedback support.

Concentrating costly comparisons on a smaller set saves work but adds serial delay, repeated reads, distribution changes between stages, and early pruning. Compare complete designs under the same requirements. Merge stages when removing one preserves quality and lowers total cost.

### 5.5 Return the meaning of a score and the operation it supports

Specify which objects the score compares, whether larger or smaller is preferable, and whether comparisons extend beyond the current request and set. For pairwise judgments, state how to obtain an overall order. For a setwise judgment, keep each output aligned to its candidate.

Selecting the first few candidates requires a reliable ordering. Merging across sources requires source and fusion information. Probability-based decisions also require the relevant probability interpretation and evidence of its quality. Retrieval relevance, quality as a final answer, and evidence for a claim have different objects of evaluation.

Later operations may need identifiers, fields, local representations, constraints, provenance, and versions alongside the scores. If a result is to be revised or executed, provide a reference back to the original object.

A common interface allows scoring, selection, and later computation to evolve separately, provided candidate identities and score meanings remain aligned. Recheck comparison rules after changing a model, representation, or candidate population.

If a score depends on its comparison group or shared input, pass the group and set version. A selector deriving an order from pairs must handle missing comparisons, ties, and inconsistent local orders, then report the basis of its final ordering. When recombining candidates, specify which scores remain usable and which comparisons must be repeated.

### 5.6 Select a result that meets requirements beyond individual rank

For a single object, apply the acceptance conditions to the ranked list. For a collection, specify size, duplication, coverage, joint constraints, and relations among items. Individual relevance informs comparison. Set selection produces the collection or order the task needs.

| Requirement for the whole output | What the selector needs | Possible operation | Main tradeoff |
|---|---|---|---|
| Keep several high-value objects | Comparable scores, identities, and acceptance conditions | Rank and select by count or threshold | Simple structure, with scope determined by delivery size and error costs |
| Reduce duplication and cover different content | Relevance and item or content similarities | Deduplicate, select for coverage, or rerank for diversity | Broader coverage, while preserving distinct sources and meaningful differences |
| Respect mutual exclusion, capacity, or other joint restrictions | Candidate relations, resource requirements, and hard conditions | Constrained selection or joint solving | Enforces collective conditions and requires solving and status reporting |
| Return several acceptable interpretations | Differences, scores, and the conditions supporting each | Keep several solutions, groups, or an unresolved set | Preserves later choices at added comparison and use cost |

Maximal marginal relevance combines query relevance with novelty relative to items already selected ([Carbonell and Goldstein, 1998](https://www.cs.cmu.edu/afs/cs/Web/People/jgc/publication/MMR_DiversityBased_Reranking_SIGIR_1998.pdf)). Choose the balance according to the deliverable. Duplicate text, duplicate records for one object, and independent corroboration from different sources each warrant different treatment.

Give the selector all relationships and restrictions needed for joint feasibility. Several individually high-scoring objects still require a common decision before they form a deliverable combination.

### 5.7 Provide a way to expand or reselect candidates when needed

If selection is confined to a fixed set, its contents limit the attainable result. When no acceptable answer survived, change the sources, query, screening, or expansion step. When an acceptable answer survived but lost, examine the information and comparisons available to the selector. For this fixed-set task, final accuracy equals the fraction of requests with an acceptable candidate times the fraction correctly selected **among those requests**. For example, recall of 0.90 and conditional selection accuracy of 0.80 yield 0.72 overall. Raising selection accuracy alone to 0.90 gives 0.81. Raising recall alone to 0.97 gives about 0.78. These illustrative comparisons hold the other factor fixed. The cost of obtaining each improvement also matters.

Define coverage from the deliverable. For one acceptable answer, check whether any qualifies. For a complete combination, check that all necessary parts and relationships survive together. If several solutions are valid, use that definition of acceptability when evaluating coverage. Validation design determines the comparison procedure.

An insufficient-candidate status should identify the region searched or constructed, the filters applied, and remaining opportunities to expand. Recovery can add a query, read fuller content, loosen a learned filter, or revisit an earlier set. Continue enforcing established hard conditions.

Return stable identifiers, necessary content, the basis of selection, and status needed by later stages. Stop when coverage, scoring, and selection together meet the requirement. Each extra source or scoring stage needs an identifiable contribution to information, quality, or cost.

## 6. Retrieve evidence, preserve its content, and produce the result

**What makes retrieved material usable as evidence? Where should the system read, fuse, or compress it, and how will a reader trace the final result to its support?**

### 6.1 Identify the role of retrieved material

When an answer requires external records, several passages, or information available only at request time, define the work that follows retrieval. The system may need to extract, combine, compute, generate, or check a proposed result. The retriever supplies material and the next component uses it to perform that work.

Pass the original records or recoverable references, content locations, sources, versions, and relevant times. Joining records also requires object correspondences, relationships, conditions, and conflicts. Distinguish an answer candidate's identity from the records supporting it, and retain their links.

Confirm which material is accessible at answer time, what the system can read, and which content types its tools and models handle. Task evidence must establish actual coverage, source quality, and the consumer's ability to use retrieved content.

Retrieval provides access to changing information and information outside model parameters. It adds search, organization, and reading costs. Inspect both what the system found and what it made of that material to locate the stage that needs improvement.

### 6.2 Convert the request into an executable query while retaining its conditions

A distinct query builder can extract entities and conditions, construct field queries, rewrite text, or issue multiple searches. Keep the original request, the correspondence between its conditions and the query, and the origin of each query so that a reviewer can check intent.

Rewrite-Retrieve-Read puts a rewriter before retrieval and reading to adapt the input to existing components ([Ma et al., 2023](https://aclanthology.org/2023.emnlp-main.322/)). Hypothetical Document Embeddings (HyDE) generates a hypothetical document and encodes it to retrieve real records ([Gao et al., 2023a](https://aclanthology.org/2023.acl-long.99/)). Label the generated text as a search hypothesis and the retrieved records as source material.

Queries known from the initial request can run in parallel and merge afterward. A query that needs an entity, identifier, or relation found by another search must wait. For each rewrite or expansion, specify the information it seeks and the original restrictions it must preserve.

A query builder may improve retrieval, at the cost of another interpretation or generation step and possibly several searches. Keep the original query when it retrieves what the task needs. Add a transformation when evidence shows a mismatch or a changed information need.

### 6.3 Choose direct reading, separate encoding, or intermediate summaries

The consumer can receive original content, learned representations, or compressed results. The choice affects both the information available and the computation required.

| What the consumer receives | How it is organized | Benefit | Cost and choice criterion |
|---|---|---|---|
| Original passages and metadata | Arrange the passages in context for joint reading | Retains detail and source locations and fits existing models | Budget for length, duplication, ordering, and truncation |
| Learned passage representations | Encode passages separately and fuse downstream | Distributes local computation and retains rich features | Encoder and consumer depend on each other. Multiple representations still cost memory and fusion work. |
| Selected sentences, fields, or spans | Extract needed content and pass it on | Smaller input with direct links to records | Selection may omit qualifying conditions. Keep a route to the originals. |
| Summaries or local conclusions | Summarize for the downstream task and combine the results | Reorganizes content and reduces reading | Requires generation and fidelity checks. Record sources and coverage. |

Retrieval-augmented generation (RAG) combines retrieved memory with a generator. In the original study, RAG-Sequence marginalizes over retrieved documents for the complete output sequence, while RAG-Token does so separately for each output token ([Lewis et al., 2020](https://proceedings.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html)). Fusion-in-Decoder (FiD) encodes the question with each passage separately. The decoder attends to the combined passage representations ([Izacard and Grave, 2021](https://aclanthology.org/2021.eacl-main.74/)).

Choose the resolution the consumer needs and an interface it supports. Add feedback if generation requires a new query. If an intermediate result must be useful independently, define its meaning and how to recover the underlying source. [Chapter XI](learning.md) addresses joint learning of the representations.

### 6.4 Treat compression and context organization as information choices

When the source supplies more material than the next component can use within its budget, specify what a compressor must pass across that boundary. The consumer's next operation determines the required output. A calculation may need typed values with their units and object identifiers. A summary may suffice for deciding what to read next if it identifies the records it covers and provides a way back to the originals. When a condition, table heading, or reference applies to several passages, preserve that link across the interface.

Specify what the consumer receives if the compressor deliberately omits all retrieved material, a search finds no match, or a required source fails. These outcomes can require different next steps even when the text field is empty. Use [Chapter XII, §12](../inference/delivery.md#12-choose-what-to-compress-and-how-to-recover-omitted-detail) to choose and evaluate the compression method, including its cost and the reader's access to omitted detail. If the material survives compression but the reader misses it after packing or truncation, use [Chapter XII, §11.3](../inference/delivery.md#113-preserve-task-relationships-when-arranging-content) to reconsider its placement.

### 6.5 Design coverage and merging for synthesis across a collection

If the deliverable must cover a collection that exceeds one input, partition it by a meaningful existing group, time, entity, or other supported structure. Process parts locally and combine their results. Define what each group covers and can handle independently. Assign cross-group relationships to a common operation.

Each local result should include its source range, relevant statistics or supporting passages, conflicts, and unresolved conditions. Merging must handle repetition, omission, object alignment, and shared relationships. Exact totals and joint constraints need the relevant values and boundary variables. Prose summaries can carry the information they express reliably.

GraphRAG constructs an entity graph and community summaries from documents, derives partial responses from those summaries, and aggregates them for collection-wide questions ([Edge et al., 2024](https://arxiv.org/abs/2404.16130)). The proposed benefit comes from organized coverage and reuse. Account for graph and summary construction, relation-extraction errors, repeated compression, and updates.

Local factual questions and broad synthesis can use different reading paths. Keep direct retrieval where it suffices. Where the deliverable requires evidence of coverage, design the grouping and merge and preserve each level's correspondence to the sources.

### 6.6 Preserve support for claims through generation and integration

Specify which material a component used, what it did to that material, and how important content in its output maps back to sources. An extracted field, a value calculated by rule, an inference across records, and generated prose can each retain the basis appropriate to its origin.

For a supported answer, link claims to identifiable records or passages with the conditions and dates needed for interpretation. Pass conflicting sources and the scope of disagreement to the selector or verifier. If support is incomplete, identify the gap, then obtain permitted additional information or qualify the result.

Citing a source, supporting one assertion, and supporting the entire answer are distinct claims an interface can record. If several sources rely on the same original material, preserve this dependence. Link computed values to the inputs and calculation so a check can locate a source error or a computational error.

Retrieval rank determines reading priority. A separate reading or verification step assesses the evidence actually used and the final support. Check the output that will be delivered. If formatting, merging, or rewriting changes a material claim, check that claim again.

Traceability enables inspection and targeted correction, at the cost of maintaining locations, claim correspondences, and versions. [Section 10](coordination.md#10-verify-generated-candidates-select-among-them-and-revise-with-feedback) describes verification and revision. Their inputs must survive this stage.

### 6.7 Allow another retrieval when intermediate results change the question

When the next query depends on what has just been read, or information needs vary substantially by request, connect retrieval, reading, and partial solving through feedback. Interleaving Retrieval with Chain-of-Thought Reasoning (IRCoT) alternates retrieval and intermediate reasoning ([Trivedi et al., 2023](https://aclanthology.org/2023.acl-long.557/)). Self-RAG learns retrieval and reflection tokens that condition retrieval and evaluation on the current state ([Asai et al., 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/25f7be9694d7b32d5cc670927b8091e1-Abstract-Conference.html)).

Retain the original request and restrictions, evidence obtained, partial results, open conditions, and dependencies of the next step. Mark observations, supported conclusions, and model hypotheses distinctly so the next component knows what it can use and what still requires retrieval or checking.

Feedback can target the next read more precisely, but adds serial delay, state maintenance, and opportunities for a mistaken intermediate answer to propagate. Use fixed or parallel retrieval where the dependencies are already known. Introduce feedback where new content changes the next operation.

Each round should identify new evidence, the condition it resolves, and whether further work is needed. Treat a learned reflection score according to its assigned evaluation role and assess how well it controls the task. [Section 12](coordination.md#12-organize-dynamic-tool-calls-and-computation-graphs-with-language-models-and-agents) covers dynamic tool graphs and termination.

### 6.8 Judge the complete evidence chain by quality and cost

Check whether the records were found, essential content survived, the consumer used it correctly, and the answer has the support the task requires. A retrieval miss points to the source or query. Content lost after retrieval points to selection or compression. Evidence delivered but used poorly points to fusion, calculation, or generation.

Distinguish no hits, insufficient material, conflicting sources, component failure, and budget exhaustion. Return the surviving useful material in each case. Identify whether recovery needs a new query, a source record, another local read, or a result check. Passing upstream status forward concentrates recovery on the outstanding work.

Adoption depends on complete quality, retrieval and reading costs, repeated encoding, summary construction, and future updates. Stop gathering evidence when what is available supports the deliverable. Retain an extra step if it supplies needed information or improves the overall cost.

## 7. Estimate unknowns before computing, planning, or optimizing

**Which unknown quantities should a model learn? Which operations should a formula, simulator, planner, or optimizer perform, and what predictions can those operations use directly?**

### 7.1 Start with the calculation that can already be expressed and the inputs it lacks

When the known parts of a formula, objective, constraint, or state transition are clear but some instance-specific inputs are missing, consider estimation followed by computation. List the quantities the calculation uses, the context observable at deployment, and the time available. Decide which inputs to read, derive by rule, or predict.

A predictor might provide a cost, demand, parameter, state, conditional distribution, or correction to an existing quantity. The next stage might evaluate a formula, simulate, run dynamic programming, solve constraints, or optimize numerically. Several estimators may first identify intermediate objects from which another model derives numerical parameters. For each quantity, specify its source and consumer.

This approach reuses known computations and constraints and concentrates learning on the unknowns. It can recompute a result when parameters or constraints change. Errors in estimates, interface maintenance, and per-instance solving all carry costs. Assess the prediction and the computation together.

### 7.2 Choose a point, distribution, or scenario according to the next operation

| Downstream operation | Prediction to provide | What the interface must preserve |
|---|---|---|
| Use one specified value or statistic | Point estimate with the required meaning, known term, and correction | Statistical interpretation, units, conditioning information, and scope |
| Calculate the expected cost of a nonlinear outcome | Conditional distribution, weighted samples, or sufficient conditional statistics | Meaning of the distribution, weights, support, and conditioning inputs |
| Calculate simultaneous risks or evaluate a complete path | Joint scenarios, trajectories, or dependence structure | Alignment of objects, variables, and time steps within each scenario |
| Enforce a probability requirement or use an uncertainty set | Required probabilities, intervals, or sets | What is covered, the probability or set interpretation, and supporting evidence |
| Compare consequences that change with the action | Action-conditioned state changes, rewards, costs, or an internal planning model | Where the action enters, time horizon, and supported queries |

Conditional stochastic optimization can weight scenarios derived from relevant past records and solve for the corresponding decision. A probabilistic model can also supply inputs to a stochastic program ([Bertsimas and Kallus, 2020](https://arxiv.org/abs/1402.5481), and [Donti et al., 2017](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3fc2c60b5782f641f76bcefc39fb2392-Abstract.html)). Predict only the detail the subsequent operation can use.

A point can suffice under specific conditions. Suppose the feasible set is fixed given the known context $x$, uncertainty enters only through the linear cost coefficients $c$, and the objective is risk-neutral conditional expected cost. For a decision $z$ fixed given $x$,

$$
\mathbb{E}[c^\top z\mid x]
=
\mathbb{E}[c\mid x]^\top z.
$$

The conditional mean cost vector is sufficient for that optimization. In the inventory example in [Chapter I, Section 7.6](../formulation/teaching.md#76-use-additional-information-available-during-training), however, the optimal order quantity is a conditional demand quantile. Ordering the mean may consistently order too much or too little if it differs from that quantile. Nonlinear losses, uncertain constraints, tail risk, or recourse may require other information. Generate the values of a joint scenario together or under a supported dependence model. Separately estimated marginal quantities support only calculations for which those marginals suffice.

### 7.3 Preserve objects and information across multistep estimation

Estimating an input may require state recognition, object matching, local parameter estimation, and scenario generation. Specify which outputs organize observations, which result from deterministic calculation, which are estimates, and how the next stage reads them. Assign each learner a distinct unknown quantity.

Match numerical parameters to the right object, unit, time, and position in a constraint. Where structural recognition determines which variables or relationships exist, retain unresolved parts and the scope for later revision. Alternatives with weights can support comparison. Source references or a direct path to observations can support reinspection.

Inspect what remains possible after every compression or hard choice. Collapsing a distribution to one point, relations to independent parameters, or several structures to one rules out different subsequent operations. Balance compactness and solving cost against the task's information needs and evidence from comparison.

### 7.4 Turn predictions into a fully specified solver instance

An optimizer needs variables and domains, the objective, constraints, instance parameters, and relevant decisions already made. Distinguish task-imposed constraints, observed or predicted coefficients, and quantities the solver may change. Predicted costs and constraint parameters require consistent direction, scale, and support.

A differentiable optimization layer can place a particular optimization problem within a learned model. OptNet uses a quadratic programming layer to express constraints and variable dependencies ([Amos and Kolter, 2017](https://proceedings.mlr.press/v70/amos17a.html)). Define the solver's inputs and returns here. [Chapter XI](learning.md) determines whether final cost should update upstream parameters.

If an uncertain quantity enters a constraint, state whether the constraint applies to a point estimate, selected scenarios, an uncertainty set, or a specified probability. Treating a prediction as a deterministic coefficient is a design choice. Robust, chance-constrained, or multiscenario alternatives require inputs that represent the corresponding uncertainty.

An optimizer systematically handles the objectives and constraints it can express. Instance size, difficulty, and numerical conditioning determine cost. Richer uncertainty may add variables and scenarios. Describe the prediction interface and the size of the actual optimization problem together.

### 7.5 Connect a model of action consequences to planning and the current action

When the task compares action sequences and records, mechanisms, or simulation support their consequences, separate state estimation, consequence prediction, planning, and action choice. For logged actions, use [Chapter V](../data/supervision.md) to establish selection mechanisms, action coverage, and evidence for identifying consequences. Define the supported states, actions, and horizons in the query interface. A planner can repeatedly query the model for next outcomes or trajectories, then select under the objective and constraints. Each call needs consistent state, action, time, and termination semantics.

A planner may use physical state or an internal representation that retains what planning needs. Probabilistic Ensembles with Trajectory Sampling (PETS) propagates uncertainty using probabilistic dynamics and sampled trajectories. MuZero supplies search with learned rewards, policies, and values ([Chua et al., 2018](https://proceedings.neurips.cc/paper_files/paper/2018/hash/3de568f8597b94bda53149c7d7f5958c-Abstract.html), and [Schrittwieser et al., 2020](https://arxiv.org/abs/1911.08265)). If later work must inspect physical resources, state constraints, or consequences, expose these quantities or supply the calculations that recover them.

During a rollout, the model's prediction becomes an input to its next query. Specify the states, actions, and horizons it must cover and how error or uncertainty affects planning. If long rollouts enter poorly supported regions, compare shorter horizons, terminal values, replanning after observation, or a different model interface.

Return a complete candidate plan, current action, predicted cost, and checks within the model as required. Actual execution follows the task's authorization. For receding-horizon planning, identify what executes now, who receives the next observation, and where estimation and solving resume. Keep the full plan, present commitment, and revisable remainder distinct.

### 7.6 Return the solution, solver status, and basis of the modeled problem

A computation must return the result and the instance it describes. An optimizer should also return objective value, feasibility checks, stopping reason, and scope. Where optimality matters, include an available valid bound, gap, or certificate. At a budget limit, report whether a usable solution exists separately from the reason the run stopped.

Solver conclusions apply to the supplied mathematical problem and its tolerances. Gurobi distinguishes optimality, infeasibility, time limits, and numerical difficulty. The incumbent (the best feasible solution found so far), objective bound, and solution count carry different information. Use these returns to choose delivery, continued solving, upstream revision, or the specified exit ([Gurobi Optimization, 2026a](https://docs.gurobi.com/projects/optimizer/en/current/reference/numericcodes/statuscodes.html), and [Gurobi Optimization, 2026c](https://docs.gurobi.com/projects/optimizer/en/current/reference/attributes/model.html)).

Where parameters, constraints, or action consequences come from a model, retain their origin and empirical support. Even when computation reaches the required precision, estimation and formulation may still dominate real-world error. Report completion against the applicable model, version, and conditions.

### 7.7 Use the location of the error to change the prediction or the computation

Predictive accuracy and decision quality can point in different directions. Smart “Predict, then Optimize” (SPO) examines the decision error induced by predicted costs. Downstream objectives and constraints determine which prediction differences change a decision ([Elmachtoub and Grigas, 2022](https://arxiv.org/abs/1710.08005)). Preserve the interfaces for this diagnosis. [Chapter XI](learning.md) considers the training objective.

If solving quickly reaches the required accuracy but the primary task performs poorly, examine the estimated quantity, compression, model assumptions, and evidence behind the inputs. A point prediction inadequate for risk calculation calls for a different prediction interface. Adequate scenarios with persistently unfinished solves suggest reformulating the instance, approximating the solve, or assigning a narrower computation.

Retain the predictor and solver if together they meet the requirements. For direct decision prediction, a more compact prediction, or an additional learner, identify the error each alternative could reduce, the data it needs, and the total cost. Obtain evidence from the relevant specialist comparisons.

## 8. Express the task as a program, query, or constraint system and execute it

**When should a model express the request in a form an interpreter, database, module, or solver can execute? Which meanings and status information must cross that boundary?**

### 8.1 Start with the executor's capabilities and expressive range

Consider expression, checking, execution, and interpretation when reliable computation already exists and the difficult part is mapping the request's objects, relations, and requirements to operations. Check supported operations, accessible inputs, and returned results before deciding what the model should generate.

| Existing capability | Possible intermediate expression | What to check | Main benefit and cost |
|---|---|---|---|
| Interpreter and computation libraries | Program, function, expression, or restricted language | Operations, dependencies, input types, and execution conditions | Reuses numerical and combinatorial computation. Requires handling program errors and status. |
| Database or retrieval system | Query, filters, joins, and aggregations | Schema, field meanings, object relations, and visibility | Reuses records and query capabilities. Correct results depend on bindings and aggregation. |
| Optimizer, rule engine, or proof system | Variables, objective, constraints, rules, or proposition | Expressive power, assumptions, numerical conditions, and status | Reuses solving and checking. Requires faithful formalization. |
| Tools or learned modules with defined interfaces | Parameterized calls and their dependencies | Arguments, object identifiers, output resolution, and scope of applicability | Combines specialist capabilities. Requires consistent meanings and error information across modules. |

Constructing an expression may require identifying objects, completing variables, choosing operations, and deriving dependencies. Existing modules can undertake these steps, or one model can do them together. Split where the intermediate result has independent use and useful checks exist.

Program-aided Language Models (PAL) use a language model to express the problem as a program and an interpreter to do the computation ([Gao et al., 2023b](https://proceedings.mlr.press/v202/gao23f.html)). Identify the particular difficulty the executor can resolve.

### 8.2 Choose an intermediate language expressive enough for the task

The language must cover the necessary operations and allow consumers to check objects, arguments, and results. Consider established general-purpose or domain-specific languages, query languages, structured constraints, and restricted tool calls. A suitable existing language brings parsing, typing, execution, and diagnosis.

A restricted operation set reduces generation choices and clarifies valid arguments and preconditions. A general-purpose language supports richer control flow and composition. Balance coverage against checking cost. Expand the language when necessary solutions regularly fall outside it. Restrict an interface or package common operations in stable modules when irrelevant freedoms cause errors.

Expressions can call learned components. ViperGPT and Visual Programming (VisProg) compose vision and language modules in generated programs, combining deterministic computation and inference ([Surís et al., 2023](https://openaccess.thecvf.com/content/ICCV2023/html/Suris_ViperGPT_Visual_Inference_via_Python_Execution_for_Reasoning_ICCV_2023_paper.html), and [Gupta and Kembhavi, 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Gupta_Visual_Programming_Compositional_Visual_Reasoning_Without_Training_CVPR_2023_paper.pdf)). Preserve the resolution and uncertainty of the regions, objects, scores, and relations they return. Later operations must respect those meanings.

Choose an abstraction that leaves the model the task's unknown work. If a reliable function already performs a complex operation, a call may suffice. Expose its internal structure if a consumer needs to change it. Tie each additional degree of freedom to a task requirement.

### 8.3 Deliver semantic bindings with the problem expression

The consumer should be able to determine what the expression executes and how each operation relates to the original task. Extend the interface in [Section 3](interfaces.md#3-define-interfaces-that-consumers-can-use-and-check) according to the expression's type.

| Binding | Meaning to provide | First response when missing |
|---|---|---|
| Objects, fields, and tool arguments | Source entities, records, attributes, and stable identifiers | Reinspect the input or schema |
| Operations and quantitative conditions | Units, dimensions, coordinates, comparison direction, precision, and tolerances | Align meanings before computing |
| Record scope and resolution | Time bounds, visibility, joins, aggregation level, and deduplication | Identify the records actually entering the calculation |
| Variables, constraints, and assumptions | Domains, known and estimated quantities, restrictions, and assumptions | Obtain support or retain alternative expressions |
| Output and task result | Return fields, ordering, statuses, and how they form the deliverable | Define a determinate mapping to the required result |

Meanings can appear in the expression or through stable schemas, types, or context references. Each consumer must be able to resolve the same symbol to the same object.

If an input leaves a condition open, the model can return an unresolved binding, several comparable expressions, or a specific missing fact. Keep alternatives where later evidence can distinguish them. For missing information, use an authorized acquisition route. Preserve assumptions with the expression version so new evidence requires recomputing only affected work.

### 8.4 Check the expression before execution

Use a parser for syntax, then check types, argument counts, references, field existence, and interface preconditions where the required facts are available. Return the parsed expression or identify the failing location, missing field, or unmet condition so revision can target the error.

Some checks can operate during generation. Parsing Incrementally for Constrained Auto-Regressive Decoding (PICARD) uses incremental parsing to reject inadmissible continuations under its supported formal restrictions ([Scholak et al., 2021](https://aclanthology.org/2021.emnlp-main.779/)). Related designs can constrain schemas, types, or available operations when the model and execution framework support them.

Early constraints reduce invalid candidates and wasted executions. They also limit generation to what the checker and language support. Update them when the language, schema, or tool changes. Check data-dependent properties where actual runtime data are available.

Use the parser for grammar, field checks for references to real content, and comparison with the original task for the intended objects, objective, and conditions. Each check requires appropriate evidence.

### 8.5 Return the actual execution result and computational status

The executor accepts bound inputs, an expression, and environment conditions. It returns actual values, status, and relevant intermediate evidence. A program can return structured values or errors, a database records and a schema, and a solver a solution, objective, feasibility status, bound, or certificate. The interpreter of the result must use the actual return.

Distinguish a successful empty result, numeric zero, a missing field, an execution exception, and resource exhaustion. Return usable partial outputs with their completed scope. If a tool performs one local calculation, another component must still carry out the aggregation and checks required for delivery.

The same expression may behave differently on different data snapshots, library versions, or environment states. Retain the records, arguments, dependencies, and external conditions needed to explain or inspect this run.

Where an expression calls a predictor, uses approximation, or runs a heuristic search, preserve corresponding error or completion information. Numerical results require precision, tolerances, and the meaning of exceptional values so the consumer can accept them on the actual computational terms.

### 8.6 Direct each error to the operation that can correct it

Send syntax and type errors back to expression construction. For an incorrect object, field, time range, or aggregation, revisit interpretation and binding. Obtain missing facts, recover failed tools, and reconsider the solver or retain an incumbent when a sound formulation is difficult to solve. Match the change to the failed responsibility.

After successful execution, check correspondence to inputs, numerical relations, boundary cases, and required properties. Executable tests, independent specifications, source material, and learned evaluations supply different evidence, as [Section 10](coordination.md#10-verify-generated-candidates-select-among-them-and-revise-with-feedback) explains. Interpret actual return values with their units, sources, and statuses.

If several expressions run, compare them on common inputs and environments and select using task checks. Identical outputs can identify duplicates for the tested inputs and conditions. Establish equivalence on additional inputs separately when it matters.

After editing an expression, determine which executions, checks, and downstream results became stale. A local parameter edit can require only local recomputation. A changed data source, objective, or central control flow can affect much more of the graph.

### 8.7 Choose the approach by expressive benefit and maintenance cost

The approach is attractive when the executor addresses important computation, meaningful checks are possible, and maintenance is affordable. It reuses established mechanisms, reduces computation the model must approximate, and provides inspectable execution evidence. Costs include expression errors, tool dependencies, repeated calls, and version maintenance.

For persistent field or entity errors, improve schema information, binding, or checks against the source. A few fixed expression patterns may justify templates or a parameterized interface. If necessary operations regularly exceed the language, compare extending it, adding a specialized module, or moving that part of the task elsewhere.

Keep direct output when it suffices for most requests and execution adds little. Pursue expression followed by execution where computation or consistency repeatedly limits direct output and the combination addresses that difficulty. Base adoption on complete results, execution cost, and error patterns. Specialist work determines implementation.
