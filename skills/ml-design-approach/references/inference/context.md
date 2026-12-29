# History, demonstrations, tools and measurements

Chapter XII · [§§1–6](retrieval.md) · §§7–9 · [§§10–16](delivery.md)

## 7. Read entity history, session state, and existing memory

**Which past information matters for this request, and how should the system recover state, changes, and original evidence?**

### 7.1 Identify what is missing from the present request

History may supply past behavior, an established state, an agreed condition, or progress on a task. Specify whether it contributes a stable attribute, recent change, event order, or an earlier instruction. Determine the relevant entity key, account or organizational scope, cross-system mapping, and entities in a multientity request. Renaming, identity merges, device replacement, and shared accounts affect attribution. Preserve possible matches and their grounds if identity is uncertain, or choose an input requiring less reliance on identity. An entity's own experience and a prior derived from a group have different interpretations. For transfer from similar entities, explain why their similarity matters to this judgment.

### 7.2 Choose state, aggregates, or sequences by their use

| Information needed | Historical input | Benefit | Conditions or cost |
|---|---|---|---|
| Several confirmed current attributes | Versioned state or profile | Compact and easy to interpret | Update evidence, validity time, unknowns |
| Intensity over a period or stable tendencies | Rolling or multiscale statistics | Short input accessible to established models | Covered period, missingness, loss of event order |
| Recent changes, order, and intervals | Ordered events, sequence, or conversation segment | Retains dynamics and local context | Irregular sampling, variable length, temporal alignment |
| A few salient events in a long history | Query-specific retrieval of events and surrounding records | Broad search within a limited reading budget | Relevant evidence and its conditions must remain recoverable |
| Long-run background and recent state | Historical statistic or summary plus recent events | Represents stability and change together | Control overlap and keep versions aligned |

Choose an interface the consumer can use. Stable summaries may suffice for some tasks. Action order, delays, or changing conditions can require the original sequence. Reuse [Chapter III](../formulation/joint.md)'s sequence, set, and relational decisions. Feast's online store serves the latest feature values for entity keys. Full history needs a historical source or an explicitly constructed history input. A Feature Service can bind a group of features to a model version ([Feast Developers, 2026c](https://docs.feast.dev/getting-started/components/online-store), [Feast Developers, 2026b](https://docs.feast.dev/getting-started/concepts/feature-retrieval)).

### 7.3 Query history under the intended time convention

Reconstructing what was known at a past decision requires the versions available then. Interpreting past events with today's knowledge can use subsequent corrections. Specify how late events, backfills, withdrawals, and revisions enter each view. Distinguish event time, source write time, and online availability time. For aggregates, supply the window endpoint, coverage, and last update.

The cited Feast documentation describes a default point-in-time join using event time and a time-to-live window. By default, creation time can break ties between records with the same event time. An optional creation-time condition can further restrict visibility, subject to backend support and whether the field represents actual availability. Verify the project version, field meanings, and supported behavior before relying on it ([Feast Developers, 2026a](https://raw.githubusercontent.com/feast-dev/feast/master/docs/getting-started/concepts/point-in-time-joins.md)).

### 7.4 Combine recent originals with explicit working state

Retain recent original messages for references, negations, corrections, and unfinished requests. In long tasks, an explicit working state can retain the goal, confirmed requirements, results, open questions, and supporting evidence. Distinguish user statements, tool observations, and model inferences. A correction may invalidate derived results. Link state back to the original message when interpretation depends on wording or scope.

A fixed message window controls reading cost but can omit a still-binding condition. Compare recent messages plus an older summary and retrievable originals. MemGPT separates the main context from external storage, uses function calls to bring material back, and maintains a summary of evicted messages ([Packer et al., 2023](https://arxiv.org/abs/2310.08560)).

### 7.5 Separate original records, derived memory, and material actually read

Memory can retain messages, events, extracted facts, rolling summaries, and higher-level interpretations. Originals permit reinspection. Derived views aid search and compression. Entities, facts, terms, and times can enrich retrieval keys while the reader still receives passages containing negation, exceptions, and conditions. Cross-session or temporal judgments may need several related records at once.

LongMemEval distinguishes indexing, retrieval, and reading. It compares fact-expanded keys, record granularities, and time-aware queries. Replacing the reader's original material entirely with facts or summaries often lost needed detail in the tested settings, with effects depending on task and reader ([Wu et al., 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d813d324dbf0598bbdc9c8e79740ed01-Abstract-Conference.html)). Compare using derived keys to retrieve originals with reading the derived views directly. When inferring preferences or general lessons, preserve the underlying records and scope of inference. Generative Agents stores natural-language experiences, derives reflections, and organizes retrieval by relevance, recency, and importance ([Park et al., 2023](https://doi.org/10.1145/3586183.3606763)). Determine which levels contribute on the current task.

### 7.6 Add structure for relationships and successive updates

Add attributes, relation tables, a graph, or linked notes when flat retrieval misses changes to one entity or relationships across entities and events. Mem0 extracts candidate facts, compares them with memory to add, update, delete, or retain entries, and describes a graph-based variant ([Chhikara et al., 2025](https://arxiv.org/abs/2504.19413)). A-Mem produces contextual notes with keywords and tags, links them, and reorganizes existing memory ([Xu et al., 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/19909c36f51abc4856b4560aff3d36d6-Abstract-Conference.html)). Include extraction, linking, updating, and reinspection in the cost.

Distinguish a real change of attribute, a correction to a previous statement, and a revision to the model's interpretation. Current-state views can present the latest valid facts. Historical queries may require earlier versions. Propagate withdrawals to dependent facts, summaries, and indexes. Preserve the evidence for uncertain entity links. Extra maintenance is justified by improved retrieval and use of the relevant relationship.

### 7.7 Choose external content or internal representations by the consumer interface

External text and records can use an existing service, retain provenance, and move to a new consumer. They incur retrieval and input-construction costs and remain subject to the consumer's reading capacity. Internal memory can cache hidden or key–value representations for retrieval through a specialized interface. LongMem freezes a backbone as memory encoder and trains a side network to retrieve and integrate the cached information ([Wang et al., 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/ebd82705f44793b6f9ade5a669d0f0bf-Abstract-Conference.html)). Encoder, representation version, and reader must be compatible, with sufficient control over model internals. Compare external content first when the model is a general service, originals must be inspectable, or the consumer changes often. Consider internal memory when a long-history reading bottleneck is established and the architecture is under project control.

### 7.8 Locate the failure before investing in more history

For critical events outside a fixed window, extend coverage or add task-specific retrieval. For retrieved but misinterpreted conditions, change organization, restore originals, or revise the reader. Correct identity or temporal scope before adding more material. Specify inputs for short and long histories, first encounters, and partial source access. Include covered period, last observation time, and missingness. A permitted direct or population-level route can serve cases with insufficient history. Compare storage, updates, search, and reading against the distinction recovered. Writing memory, reading it at request time, and changing learned capability are separate operations. [Chapter XV](../deployment/sharing.md) handles adaptation.

## 8. Supply task examples, reference instances, rules, and capability descriptions

**Which task mappings, comparable instances, rules, or operating instructions would help the current model predict, compute, or call a capability?**

### 8.1 Distinguish facts about this case from instructions for performing the task

The entity may be well described while labels, output conventions, rules, or tool usage remain ambiguous. Identify whether semantics, formatting, rule selection, or the tool interface is limiting. Supply an exact definition or schema where available. Use reliable examples for mappings that are difficult to state succinctly, or combine definitions and demonstrations. If the model already handles the task reliably, reserve input space for other evidence. A change to the deliverable belongs in task definition. Learning a new capability belongs in learning or adaptation design.

### 8.2 Retrieve applicable rules, schemas, and configuration

Field and label definitions, output schemas, unit conventions, constraints, criteria, operational configurations, and procedures can vary by organization, task, entity scope, time, or product version. Retrieve applicable definitions, exceptions, dependencies, and validity conditions together. Structured enumerations, ranges, formulas, and constraints suit exact processing. Original text can establish intent and scope. Assign executable rules to the checker or solver and explanatory material to the language model as needed.

Supply a small, stable relevant catalog in full. For larger catalogs, filter by task and version, then retrieve entries and their dependencies. Preserve provenance for conflicting versions or uncertain effective dates and use the project's authorized resolution process. A model can locate or explain a rule. Its authority follows the task definition and designated source.

### 8.3 Demonstrate a complete mapping under its applicable conditions

A demonstration can show an input and correct output, structured annotation, verifiable calculation, or confirmed operation. Specify whether it conveys label meaning, a mapping, format, or local procedure. Retain all fields and context needed for that role. Sources include human-verified samples, inspectable past tasks, reliable programs or solvers, and appropriately checked model- or agent-generated cases. [Chapter V](../data/supervision.md) establishes what supports correctness. Synthetic examples can extend task variation, formats, and boundary conditions when verified and applicable.

Examples and labels must be authorized, available before the cutoff, and drawn from the appropriate task, label space, and rule version. For a process example, specify the information used by each step and whether the deployed model can interpret it. Distinguish subjective preferences, prior predictions, and independently checked outcomes. Keep the current case's unknown answer out of the reference material.

### 8.4 Select examples by task relationship and benefit to the consumer

| Condition | Selection method | Rationale and prerequisite |
|---|---|---|
| Stable mapping expressible in a few examples | Fixed representative set | Low upkeep when examples cover current rules and common variation |
| Explicit task, label version, or entity branches | Metadata filtering before selection | Avoids incompatible mappings if identifiers and versions are trustworthy |
| Similar inputs typically require similar treatment | Lexical, structural, or semantic retrieval | Provides relevant local examples when similarity reflects the operation needed |
| Nearest examples often fail to help | Select or rerank by benefit to the actual consumer | Requires evidence of usefulness and a selection mechanism |
| Several conditions, classes, or steps matter | Complementary set covering the necessary distinctions | Balances coverage, redundancy, and input length |

KATE retrieves semantically similar examples for each input ([Liu et al., 2022](https://aclanthology.org/2022.deelio-1.10/)). Efficient Prompt Retrieval (EPR) uses labeled examples and language-model output probabilities during training to learn which demonstrations help the model. Retrieval at deployment uses the available input ([Rubin et al., 2022](https://aclanthology.org/2022.naacl-main.191/)). Consider learned usefulness when similarity repeatedly fails and training evidence exists. Inspect what the set contributes together: near duplicates can repeat a pattern, while each complementary example still needs a task-relevant connection. Label successful and failed outcomes explicitly. A failure may illustrate a condition to avoid. A procedure offered for reuse needs verified completion and results. Identify historical rules that differ from the current ones.

### 8.5 Organize examples and instructions for their intended role

Separate example inputs, example outputs, applicable rules, and the current unsolved case. Align schemas, label coding, and units, and include mappings for original expressions. Cover necessary patterns first. Additional examples consume reading capacity otherwise available for facts, rules, and tools. Their value depends on what else they distinguish and what the consumer can read.

LaMP retrieves entries from user profiles and compares lexical, semantic, and time-related retrieval for personalized inputs ([Salemi et al., 2024](https://aclanthology.org/2024.acl-long.399/)). State whether an entry conveys preference, past behavior, or a completed task with a checked answer. Preserve step order for dependent operations and consistent boundaries for independent examples. When compressing, retain the conditions determining the mapping and the example output (§§10–12).

### 8.6 Use completed instances and outcomes as predictive inputs

Local regularities, rare cases, or differences between similar entities may justify retrieving comparable completed examples. Define similarity, label meaning, and the eligible reference set. Return inputs, outcomes, distances, and conditions, or derived local distributions and statistics. Neighbors may feed a dedicated predictor directly. A nearest-neighbor language model retrieves contexts and their known next tokens, forms a local token distribution, and incorporates it in prediction ([Khandelwal et al., 2020](https://iclr.cc/virtual_2020/poster_HklBjCEKvH.html)). TabR supplies neighbor features and labels from accessible training records to a retrieval-augmented predictor ([Gorishniy et al., 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/4ef594af0d9a519db8fb292452c461fa-Abstract-Conference.html)).

Reference outcomes must have been observed and accessible at the decision time. Align identity, duplicate handling, time windows, and label definitions. Construct the training, validation, and deployment reference sets using the records visible in each setting. Exclude a case's own target and account for near duplicates. Provide a compatible model interface and equivalent field construction during training and deployment. Evaluate similarity by the incremental predictive information it supplies. Compare storage, retrieval, label updates, stale records, and false matches against task gain. For a model that consumes the references, use [Chapter VIII](../models/families.md). For reuse of a particular capability use [Chapter IX](../models/reuse.md), for component integration [Chapter X](../system/interfaces.md), and for persistent adaptation [Chapter XV](../deployment/sharing.md).

### 8.7 Supply a current catalog of available capabilities and interfaces

For numerous or changing tools, functions, solvers, or services, bind the catalog to the capabilities actually enabled and their versions. Supply purpose, inputs, outputs, prerequisites, and statuses. A small stable catalog can be passed whole. For a larger one, retrieve task-relevant descriptions and distinctions among neighboring capabilities. Use published schemas for exact argument types and ranges, with prose for interpretation and conditions. Specify whether a return contains live state, a cached record, a partial search, or an estimate, and whether the call can change external state. Keep preconditions and accepted inputs tied to the same version.

Gorilla supplies retrieved application programming interface (API) documentation to a model trained to generate calls and examines test-time access to documentation and API version changes ([Patil et al., 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/e4c61f578ff07830f5c37378dd3ecb0d-Abstract-Conference.html)). Establish that the current model understands the documentation and that the capability is enabled. A description states what a call could do. Its actual result and execution status establish what happened. [Chapter XVI](../interaction/history.md) addresses selecting a subsequent tool after observing the result.

### 8.8 Revise descriptions, examples, or selection according to the error

For label, format, or version errors, supply exact definitions and correct their scope. For similar examples with different mappings, filter by task, structure, and version. For incomplete examples, add missing variation. If sufficient guidance still produces weak results, inspect model capability and inference. Update the catalog or selected documents for changed interfaces. Return a specific gap and use a permitted alternative for unavailable or late capabilities. Replace poorly supported references or establish correctness under [Chapter V](../data/supervision.md). Record which gap each rule, example, or capability description addresses and what it costs to select and maintain. Additional examples used only in the current input and changes to long-term capability have different operating consequences ([Chapter XV](../deployment/sharing.md)).

## 9. Obtain additional measurements and tool observations

Identify the current observation missing from the input, the permitted means of obtaining it, and the information the next component needs to interpret the actual return.

### 9.1 Identify what the current input cannot distinguish

Consider another measurement when the current state has yet to enter the record, an existing source updates too slowly, or the observations are too coarse to distinguish cases requiring different treatment. Name the missing quantity before comparing devices, files, system interfaces, or external services. The source must cover the object and time in question, return before the deadline, and supply sufficient precision or structure for the intended use. Reuse a suitable observation that is already accessible. Compare a new acquisition route when coverage, freshness, or measurement method would change the decision.

Apply the established access permissions and interaction conditions. Account for the time required for a user to supply material, a device to take a measurement, or an external party to respond. If acquisition itself changes the object, carry that consequence forward into the action design.

### 9.2 Select the interface by what its return establishes

| What the interface returns | Contribution to the current task | Conditions to pass on |
| --- | --- | --- |
| An existing system, file, device, or environment record | Evidence about a recorded state | Object, meaning of the record, version, actual coverage, and observation time |
| A sensor reading, test, or field measurement | A new observation of the object | Method, units, sampling range, time, and validity |
| A query, program, or deterministic calculation result | A quantity derived from known inputs | Inputs, calculation convention, units, and completion status |
| An external model's recognition result, prediction, or score | An estimate or transformation | Estimand, source model, input conditions, and available uncertainty |
| A simulator or environment model's output | An estimated consequence under specified conditions | Simulation conditions, assumptions, scope, and correspondence to the current object |

A single tool chain can return several of these. Preserve the dependencies between image acquisition, field extraction, statistical calculation, and prediction so the consumer can combine or check each result appropriately. ReAct obtains observations from a knowledge base or environment that can inform subsequent reasoning. Toolformer incorporates returns from search, question answering, a calculator, and translation into model computation. What any particular return establishes depends on the attached source and the operation it performed. [Yao et al. (2023)](https://arxiv.org/abs/2210.03629), [Schick et al. (2023)](https://proceedings.neurips.cc/paper_files/paper/2023/hash/d842425e4bf79ba039352da0f658a906-Abstract-Conference.html).

### 9.3 Match the measurement to the required resolution and coverage

Specify the resolution, time interval, and entities the decision requires. A single reading, repeated sampling, a spatial region, several views, and different modalities support different distinctions. The consumer must be able to read the representation the chosen method supplies. Pass on the quantity definition, unit, object, observation time or interval, return time, measurement method, and validity. When precision affects the decision, include uncertainty and explain its interpretation. Preserve the distinction between a normal value, a missing reading, saturation, an out-of-range value, and a fault.

National Institute of Standards and Technology Technical Note 1297 explains how to report a measurement and the basis for its uncertainty. Expanded uncertainty is $U=k\,u_c$, where $u_c$ is the combined standard uncertainty and $k$ the reported coverage factor. For a distribution well approximated by a normal distribution and a reliable estimate of $u_c$, $k=2$ gives approximately 95% coverage. State the conditions behind a coverage claim and explain any difference in the meaning of error across methods. [Taylor and Kuyatt (1994)](https://www.nist.gov/pml/nist-technical-note-1297/nist-guidelines-evaluating-and-expressing-uncertainty-nist-measurement).

Finer or more frequent measurements increase acquisition, transmission, and reading costs. Preserve common provenance when repeated measurements share a device, processing chain, or source record, since their errors can be correlated. Supply the distribution, interval, or quality indicator required by the consumer. Use §11 and the relevant modeling guidance to design a sequence or multimodal interface.

### 9.4 Use language models and agents where interpreting an interface adds value

A language model or agent can translate a natural-language need into a query or tool parameters, interpret an interface description, locate content, connect records, or organize a return. These capabilities are useful for heterogeneous interfaces, changing descriptions, or evidence scattered across records. For stable fields and interfaces, first consider a direct query and an existing parser. Variable records may warrant language or visual interpretation, optical character recognition, automatic speech recognition, or entity matching. Preserve the source location and extracted value for any consequential field.

Supply the task, permitted interfaces, parameter constraints, and required return. Record the parameters actually executed and the output actually obtained. Link any extracted field or conclusion to its source, and distinguish observations from interpretations with their supporting records and scope. Where only a document or user interface is accessible, account for truncation, layout changes, and parsing error. If the return determines what to query next, pass the observation and remaining gap to [Chapter XVI](../interaction/history.md).

### 9.5 Deliver the actual return, coverage, and execution status

Distinguish sending a request, completing execution, and obtaining the required observation. Record actual parameters, success or failure, content returned, and coverage. Pagination, query limits, truncated files, reduced resolution, or a partial service response can change what the consumer actually sees.

Distinguish an empty match from a record that has yet to be produced, restricted access, an unavailable source, a timeout, or a parse failure. Return the reason and any usable partial result so the next component can choose another query, a different source, or an appropriate delivery route. Link observations to their derived interpretations. Source identifiers, observation times, and transformations show when multiple returns depend on the same record and which inputs a source update invalidates. For tasks requiring an exact execution state, verify it from the return or a status query. Report any outstanding uncertainty explicitly.

### 9.6 Align observations of a changing object

Map observations from different sources to the same object, units, coordinates, and scope. Explain the different roles of a historical interval and a current measurement. A computation requiring a common state needs either an acceptable time tolerance or a consistent snapshot.

If the object can change during acquisition, retain the time and validity range of each observation. Updates between reads may require version identifiers, a fresh read of critical state, or a consumer that accepts asynchronous inputs. Choose according to the consistency requirement and acquisition cost. Use provenance to detect a single fact repeated in a system record, export, and summary. For conflicting observations, check object identity, units, time, and coverage before applying source-quality and update rules. Record the measurement configuration used in practice. Changes in acquisition method, sampling frequency, or visible state warrant data and validation checks before retaining the interface.

### 9.7 Retain the acquisition route when its usable contribution justifies its full cost

An additional observation warrants preference when it resolves a missing distinction and the consumer can use its precision, coverage, and format. Include fees, waiting time, failure probability, transfer and reading costs, and transformation error. For partial availability, state which requests are covered and what happens on the others.

If stale observations dominate the errors, compare a fresher source. For insufficient precision or coverage, compare another method or granularity. If the necessary observations already arrive but go unused, change their organization or the consumer. When a return would miss the deadline, use information available in time or another permitted response. Specify the source, acquisition interface, measurement conditions, actual return, missingness states, and connection to the current solution. [Chapter XVI](../interaction/history.md) uses these to decide whether to query again, take another measurement, or act on the environment. [Chapter XIII](reuse.md) determines the computational investment and stopping condition.
