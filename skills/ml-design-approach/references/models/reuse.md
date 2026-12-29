# Existing models, rules and calibration

Chapter IX · §§1–6 · [§§7–11](hybrids.md) · [§§12–16](adapt.md)

**Given the task, the available data, and the requirements for deployment, which existing capabilities are worth keeping? How much of each should the system retain, what remains to be learned, and what evidence would justify correcting, adapting, replacing, or continuing to use it?**

A rule, formula, predictor, pretrained model, program, solver, or operating policy can already do part of the work. Reuse can reduce the number of relationships a project must rediscover, make better use of limited data, and free resources for the parts that remain difficult. The design depends on where the existing capability works, whether the remaining problem is learnable, and how reuse changes the quality and cost of the complete solution.

The alternatives include invoking a component directly, extracting fixed representations, calibrating parameters, correcting outputs, learning residuals, combining mechanisms with data, improving a solver, adapting a model, and learning afresh. These choices can work together or resolve a single local question. Specify **what to keep, what can change, and what still needs to be learned**, then connect that decision to what the user will receive.

| Related design work | Decision it addresses | How it contributes here |
|---|---|---|
| [Chapter I](../formulation/targets.md), [Chapter II](../formulation/candidates.md), and [Chapter III](../formulation/joint.md) on the task, answers, and structure | What to learn, which answers are possible, which objects and relationships matter, and which properties must hold | Determine whether an existing component accepts the right inputs and produces outputs with the required meaning |
| [Chapter IV](../data/observations.md), [Chapter V](../data/supervision.md), and [Chapter VI](../data/allocation.md) on observations, supervision, and learning opportunities | Available inputs, evidence for learning, meaning of feedback, and allocation of resources | Establish what reuse and further learning require, drawing on existing findings |
| [Chapter VII on additional objectives and transfer](../data/pretext.md) | Pretext tasks, auxiliary objectives, teacher guidance, and how they affect the primary task | An existing capability may serve as a teacher, initialization, or reference. This chapter specifies what to retain and in what capacity |
| [Chapter X on decomposition and interfaces](../system/interfaces.md) | How components connect, what each returns, and where constraints are enforced | Identify what each reused component can do reliably and what its interface must provide |
| [Chapter XI on task-oriented learning and credit assignment](../system/learning.md) | Which components receive feedback from the final task and how to preserve the meaning of intermediate quantities | Identify what remains fixed and what can learn. [Chapter XI](../system/learning.md) determines how feedback reaches it |
| Later chapters on operation | Queries, computation per instance, routing, combining outputs, and adaptation to new tasks | Specify the dependencies that reuse introduces at deployment and what can change |

## 1. Establish what existing capabilities can do and what remains unresolved

**Which accessible resources are genuine candidates, what part of the task can each perform, and how much does the evidence justify keeping?**

### 1.1 Describe the capability in terms of the required result

Start with the prediction subject, output meaning, time of use, final cost, required properties, and resource limits. Describe a responsibility that can be checked. A component might extract a representation from visible inputs, estimate an unknown parameter, calculate a determined quantity, construct a feasible solution, compare action outcomes, or complete an operation by a deadline.

Different arrangements can deliver the same result. A model might predict the answer outright, a formula might calculate it once someone supplies an unknown parameter, or a solver might accept candidates or scores and continue searching. Establish the responsibility before choosing a source or method.

Accuracy may be only one requirement. The output may need particular units, a valid range, structural consistency, an error estimate, or a solver status. Assess the component against the entire responsibility.

### 1.2 Look for accessible sources of capability

Consider project rules, formulas, scripts, features, models, indexes, solvers, expert procedures, and historical policies. Open models, public algorithm implementations, callable services, domain tools, large language models (LLMs), and agents with access to tools may also supply representations, reasoning, search, execution, or reference results.

Search for the specific capability the task lacks. It might require language understanding, input representation, parameter estimation, a constraint solver, a numerical routine, or a local decision within an existing process. Model size, reported benchmarks, and the source's reputation can narrow a search. Suitability depends on the actual inputs, outputs, task range, and budget.

The form of access determines the choices. Calling a service, obtaining its predictive distribution, extracting an intermediate representation, acquiring its weights, and retraining it confer different degrees of freedom. Record the accessible interface, terms of use, and version so that comparisons cover feasible designs.

### 1.3 Separate capabilities that can be retained independently

A system may contain input processing, a representation, a prediction head, rules, search, verification, and postprocessing. Examine each reusable part as well as the final output. A representation or calculation may transfer even when the whole task differs. A good final prediction may depend on a component that is too costly to run.

| Reusable component | What it preserves | What the project must still resolve |
|---|---|---|
| Rules, formulas, and known structure | Established relationships, operations, and necessary properties | Unknown parameters, missing terms, conditions of validity, and how to obtain inputs |
| Model outputs or services | Predictions, distributions, scores, generation, or judgments | Task conditions, interpretation of outputs, and remaining errors |
| Representations, modules, or initial parameters | Learned features and the organization of computation | New readouts or local adaptation, required information, and capacity |
| Algorithms and solvers | Executable procedures for search, optimization, inference, or numerical computation | Instance parameters, starting states, computational choices, and limited budgets |
| Policies, controllers, and workflows | Established actions and procedures for handling states | Selection, compensation, recovery, and long-term performance under new conditions |
| Offline products and teacher references | Results obtained with more computation or more information | How the deployed model acquires the capability and whether it still needs the source |

Reuse can range from one known relationship to an entire service. Once its role is clear, [Chapter X](../system/interfaces.md) specifies its connections to other components.

### 1.4 State the conditions under which the source is reliable

Specify the objects, inputs, environments, scales, time horizons, and precision covered by the evidence. State what the output means. Include a formula's domain of validity, the conditions represented in a model's data, a solver's objective and feasible set, or the service version the project can obtain.

Mathematical results, implementation behavior, and project performance support different claims. An algorithm may converge or attain an optimum for a stated problem. A run also depends on the encoding, numerical precision, stopping rule, and budget. Good model performance on related data still calls for evidence about the target setting.

Use existing audits and comparisons when they settle the question. Seek further data checks, research, or specialist diagnosis when the answer could change what the design retains.

### 1.5 Locate the shortfall

A poor output can have several causes. A necessary observation may be missing or an input may mean something different at the original interface. A parameter may be unknown. A useful representation may have the wrong readout, or the representation itself may discard a critical distinction. A relationship may have changed, a calculation may miss its deadline, or the task may now require a different result.

Each cause calls for a different change. Additional observations can make a quantity identifiable. Calibration can adjust a parameter or the interpretation of an output. Adaptation changes an existing mapping, while replacement changes the mechanism on which the system relies. Additional search or a better allocation of computation can improve an answer under a finite budget. Locate the shortfall precisely enough to choose between candidates.

When several gaps coexist, state the evidence for each and explain what the proposed change is expected to contribute. To attribute an observed gain to a particular change, compare configurations that isolate its contribution.

### 1.6 Specify the intended benefit of reuse

Reuse may reduce labeling, development time, or computation. It may preserve structure needed for extrapolation, meet constraints more consistently, or improve final quality at a fixed budget. A retained component can also concentrate new learning and subsequent maintenance on a local change.

Count the cost of obtaining and adapting the source, maintaining its input interface, running it, checking and correcting results, retaining versions, and adapting again after an update. Compare label efficiency when labels are scarce, end-to-end time when latency is binding, and attainable quality and investment when quality takes priority.

Keep learning afresh available as a competitor. The value of retaining a source depends on its actual contribution and the full set of conditions its use entails.

## 2. Choose what to retain and how much can change

**Which parts should stay fixed, which need to change, and which complete alternatives would make a fair comparison?**

### 2.1 Determine what the available inputs can reveal

If two underlying states produce the same visible inputs but require different outputs, obtain an observation that distinguishes them or represent the remaining uncertainty. A more expressive corrector can use existing inputs more effectively. An additional observation changes what the system can know.

A service, model, or formula may require inputs the project lacks. Specify whether the project can acquire them at deployment, use them as training guidance, estimate the required result from visible inputs, or use another source. [Chapter VII](../data/pretext.md) covers information available only during training.

Matched records, comparisons across observation conditions, and specialist diagnosis can reveal a lack of information. If a model fails to make a distinction, determine whether the observations actually omit it or the representation or learning procedure has yet to capture it.

### 2.2 Match alternatives to the source of the shortfall

| Finding | Candidates to consider first | Reason |
|---|---|---|
| A known calculation covers the task and its inputs are available | Execute it directly. Learn any genuinely unknown inputs | Keep the determined relationship and spend the learning budget on the unknowns |
| The capability exists, but the instructions, context, or input mapping are inadequate | Revise the inputs, prompt, retrieval, or deterministic interface | The change concerns how the system invokes the capability |
| The relationship is appropriate and only a few parameters are unknown | Estimate parameters, calibrate hierarchically, or restrict adaptation | A limited adjustment can suffice |
| Predictions distinguish useful cases, but probabilities or scales have the wrong interpretation | Calibrate outputs, transform the readout, or apply a limited correction | Preserve discrimination while improving the quantity used downstream |
| The representation is useful, but the current readout cannot perform the task | Freeze the representation and learn a readout or local connection | Exploit information already present |
| Deployment inputs predict a stable pattern of error | Learn a conditional correction, residual, or residual distribution | Exploit both the reference prediction and the remaining pattern |
| Only some mechanisms, modules, or operating conditions are reliable | Fix the reliable parts and adapt, replace, or relearn the rest | Preserve established structure and free the parts that need more capacity |
| A limited computational budget constrains solution quality | Learn starting states, priorities, algorithm selection, preconditioning, or an approximate subproblem solver | Use the budget more effectively while retaining valuable parts of the solver |
| The representation, structure, or runtime dependencies continue to prevent delivery | Adapt more extensively, change sources, distill to a new model, or train from scratch | Release a binding limit on capability or resources |

These findings establish candidates and priorities. When several causes are plausible, combine compatible changes or run a small comparison that distinguishes them. Use the alternatives relevant to the evidence.

### 2.3 Specify the fixed parts and the degrees of freedom together

For each design, describe what stays fixed, what can learn, the inputs and outputs, and what evidence defines the target. A frozen model with a new readout, a formula with an unknown parameter, a solver with a learned heuristic, and a baseline with a residual corrector give learning different responsibilities.

Match flexibility to the shortfall. Restricting change can focus scarce supervision when the original relationship is stable. A changed target relationship, an early operation that discards essential information, or a missing mechanism may justify updating the affected part. Greater flexibility usually requires more data, computation, or provision for preserving earlier capabilities.

Be explicit about what it means to retain a component. The system might invoke it at runtime, initialize parameters from it, reuse its structure, learn from its outputs, or keep only its constraints and interface. Each has different performance, maintenance, and cost implications.

### 2.4 Identify where an improvement could come from

A candidate may gain from new information, supervision on the primary task, a better loss, lower estimation error with finite data, lower model bias, more search, better computational choices, complementary capabilities, or more effective use of the same information. Identify which source of improvement each design actually has.

If a solver already returns the exact optimum for the same objective and feasible set, a candidate can reduce computation or resource use, improve problem formulation, or handle larger problems. A change of objective, information, or constraints defines a different comparison. With finite-budget search, an approximate solver, or an imperfect predictor, relearning or combining methods may also improve the solution itself.

Evaluate a student trained from a teacher on its own final performance. Additional ground-truth supervision, inductive bias, training, and further search can all affect that result. [Chapter VII](../data/pretext.md) specifies the guidance. Here the choice is whether to keep invoking the source, operate independently after transfer, or combine the two.

### 2.5 Choose a model family for the remaining problem

The type of the retained component need not dictate the new learner. A linear model or a tree can read neural representations. Regression, kernels, Gaussian processes, or neural networks can correct a formula. Tabular or graph models can estimate solver priorities, depending on the structure of the inputs.

Choose for the remaining task. Consider input size and modality, sample size, relationships and symmetries, continuous or discrete outputs, distributional requirements, extrapolation, latency, and opportunities to share existing representations. Use [Chapter VIII, §2](families.md#2-prioritize-candidates-by-input-structure-and-delivery-conditions) to compare families for the remaining prediction, or [Chapter VIII, §6.2](representation.md#62-choose-features-at-the-granularity-required-by-the-result) if the choice concerns which features a readout needs from the retained encoder. The relevant modeling method determines its configuration.

If the representation has reduced the difficulty to a low-dimensional readout, a lightweight model deserves comparison. A correction that depends on complex raw inputs, spatial relations, or a long sequence of decisions may need a more expressive representation and suitable structure. [Section 12](adapt.md#12-adapt-existing-parameters-replace-selected-capabilities-or-learn-afresh) discusses how far to adapt or relearn.

### 2.6 Describe each candidate as a complete design

For each candidate, connect the retained capability, the remaining learning task, available supervision, runtime dependencies, expected source of gain, and a comparison that could settle adoption. Both the original component and the new one contribute to the final result.

Identify findings that would change the choice. A fixed representation might conflate critical objects, residuals might lose their pattern under new conditions, calibration might lack flexibility, or the solver might spend most of its time outside the improved step. A service update might change the meaning of its output. Each finding should point back to a specific decision.

For a local change, cite the existing task and cost requirements and describe what changes. For a complete system, bring the individual decisions together into one design.

### 2.7 Find the section that addresses the current question

| Question | Section | Decision to bring back |
|---|---|---|
| Can a known operation perform the work directly? | 3 | Executable scope, unknown inputs, and conditional guarantees |
| Can an existing model perform the task directly? | 4 | Invocation, context, outputs, and actual cost |
| How can an existing representation serve a new task? | 5 | Extraction interface, readout, information, and computation |
| What parameter or interpretation of an output needs adjustment? | 6 | Calibration target, flexibility, and preserved properties |
| How should the system learn remaining bias or random variation? | 7 | Correction space, learnable part, and dependence on the baseline and distribution |
| How can known and missing mechanisms work together? | 8 | Fixed relationships, unknown terms, and conditions for identification |
| How should the system use sources of different accuracy and cost? | 9 | Target correspondence, relationships across fidelities, and remaining discrepancies |
| Where could learning improve computation? | 10 | Learned decisions, continued solving, and retained guarantees |
| How can an existing policy or controller improve? | 11 | Effect of corrections, evidence from the closed loop, and constraints |
| Should the project adapt, replace, or relearn? | 12 | Freedom to change parameters and structure, data requirements, and resources |
| How can several capabilities reach deployment? | 13 | Conditions for combination, merging, compression, or transfer |

Sections 14–16 cover full costs, adoption, and what to deliver. Start with the section that can resolve the current decision.

## 3. Use rules, formulas, algorithms, and executable tools directly

**Which operations have a reliable computational basis, which can an existing mechanism perform directly, and which inputs or relationships remain unknown?**

### 3.1 Distinguish task definitions from empirical relationships

Some rules define the task, including accounting identities, allowed sets, resource constraints, and agreed business definitions. Others approximate a real process. Implement the former as specified. State the range of validity and error of the latter.

A rule may include an unknown parameter or an objective the user has yet to define. Data can support parameter estimation when the observations constrain its value. The task requirements determine the objective, constraints, and permitted actions. Resolve these separately to establish what can be learned and what must retain its meaning.

Use an exact relationship directly when its inputs can be supplied, learning the unknown inputs where necessary. An empirical law that is sufficiently accurate under target conditions can also be a complete solution. Consider calibration, correction, or replacement when its remaining error matters.

### 3.2 Check inputs, units, and the range of validity

The required inputs must be available by the time of use, with the correct objects, timing, units, coordinates, and definitions. If a formula describes a latent true quantity but project records are biased or truncated, explain how records correspond to that quantity.

Check discretization, boundary conditions, precision, scale, parameter ranges, and numerical state. Even a mathematically valid formula runs in finite precision and within a budget. Moving a model to another resolution may also require a different mapping between its inputs and the modeled quantity.

### 3.3 Learn to express the problem and use existing tools to execute it

When the difficulty lies in recognizing objects, extracting parameters, interpreting an instruction, or constructing a program, a model can learn this mapping. A database, interpreter, formula engine, or solver can then execute the defined operations.

Program-aided Language Models (PAL) execute model-generated programs with an interpreter ([Gao et al., 2023](https://proceedings.mlr.press/v202/gao23f.html)). Check separately that a program runs, expresses the intended problem, and returns an answer with the required meaning. The learned output might be a query, formula, constraint, or structured parameter, as defined in [Chapter I](../formulation/targets.md).

This approach uses the executor's numerical operations and structural capabilities. It adds the cost of expressing the problem, calling the tool, recovering from failures, and maintaining versions. A deployable design specifies required inputs, available tool operations, and time limits.

### 3.4 Retain useful solver status and verification results

A computational component can return feasibility, residuals, convergence status, bounds, error estimates, or execution failures alongside an answer. These outputs often determine whether a downstream component can rely on the result.

Each check covers a particular property. Syntax and type checks establish aspects of expression validity. Constraint checks cover the conditions tested. An optimality certificate concerns the encoded objective and feasible set. Relate those properties to the actual task to identify what remains a prediction or depends on external facts.

Specify which capability and outputs to retain. [Chapter X](../system/interfaces.md) determines how to pass status downstream and when to trigger correction or further processing.

### 3.5 Compare the full costs of direct calculation and learned approximation

When a calculation meets the deadline and quality requirement, direct execution can recompute results from current inputs, apply known rules and constraints, and reduce the need for new supervision.

Repeated calls, high resolution, complex search, or strict latency may make direct execution the bottleneck. Compare caching, simplified models, better initial states, learned computational choices, surrogates, or approximation followed by correction. Specify how much original computation each preserves and how quality and cost change.

A learned approximation requires data, training, and updates. Deployment may still require checks and iterations. Evaluate the total time saved under the available resources and whether the released budget can support more valuable computation.

### 3.6 Choose the next step from the point of failure

For an input or formulation error, fix how the system obtains information or expresses the problem. Calibrate a small number of mismatched parameters. Restrict a relationship that works only in part of the domain and learn the remainder. Improve or approximate the solver when its budget binds. When the target mechanism has changed, compare broader adaptation and replacement.

An existing computation can be the final solution, a reference, a component, or a teacher. Record its current responsibility and what change would reopen that choice.

## 4. Use an existing model directly with the information available for the task

**Can an existing model do the work with fixed parameters, what task information does it need, and which local adjustments remain necessary?**

### 4.1 Check the capability, interface, and conditions of use

Direct use is a candidate when the model can express the required output, accepts compatible inputs, has supporting evidence for its quality, and has acceptable runtime dependencies. Its role may call for a prediction, probability, embedding, similarity score, structured answer, or generated content.

Inspect the actual interface. Does it expose only an answer, or also scores or distributions? Check supported modalities, lengths, languages, label meanings, and output structures. If a fixed output space excludes valid answers, revisit candidate sources in [Chapter II](../formulation/candidates.md). If the output carries enough information but has the wrong interpretation, consider calibration or a new readout.

Record the adjustments available with open weights and with a service. An access-only interface may allow changes to context, input organization, tools, or external corrections. Weight access and suitable training resources allow parameter adaptation as well. Terms of use, versions, and the duration of access determine which designs are deployable.

### 4.2 Supply instructions and examples

A fixed model can answer a new input given a task description, output conventions, and permitted examples. In-context learning uses these as conditions for the current computation, so the model can use labeled target examples with unchanged parameters. The few-shot experiments with Generative Pretrained Transformer 3 (GPT-3) used text interaction without gradient updates ([Brown et al., 2020](https://proceedings.neurips.cc/paper/2020/hash/1457c0d6bfcb4967418bfb8ac142f64a-Abstract.html)).

Identify the relationship the examples convey, whether they cover essential distinctions, whether the model can extract the relationship, and whether the examples are available before it answers. Feedback can improve prompts and example selection and ordering. Document the work involved, the evidence used for selection, and the actual inputs at deployment.

This design can use an existing capability quickly and switch tasks through the input. Its costs include context length, repeated processing, prompt sensitivity, and example maintenance. For a stable task used frequently over a long period, compare fixed context, a smaller external model, and parameter adaptation over the full period of use.

### 4.3 Supply accessible records, retrieval results, and tools

A model that understands the question may lack current facts, records about the object, or precise information. It may obtain permitted database records, web sources, historical observations, or tool results before answering. [Chapter IV](../data/observations.md) identifies sources, [Chapter V](../data/supervision.md) establishes what records mean, and [Chapter X, §6.1](../system/pipelines.md#61-identify-the-role-of-retrieved-material) specifies which retrieved material a component needs to answer the current request.

Retrieved records can supply facts for reasoning. A tool can instead perform a defined calculation, with the model expressing the problem and interpreting the result. Identify the step that resolves the gap and count the costs of retrieval, context preparation, execution, and checking.

An existing agent may be a complete component with tools, state, and an operating procedure. Evaluate it with its actual tool access, visible history, and stopping conditions. A single response from its underlying language model measures a different capability.

### 4.4 Consider multimodal, tabular, and time-series models

Models for different input structures can provide different capabilities. Contrastive Language–Image Pretraining (CLIP) uses image and text representations to match images to concepts expressed in text, supporting zero-shot classification with fixed weights ([Radford et al., 2021](https://proceedings.mlr.press/v139/radford21a.html)). Assess whether the representation and descriptions express the visual distinctions the task requires. [Chapter II](../formulation/candidates.md) covers candidate construction.

Tabular foundation models can use labeled records from the target dataset as context for pretrained prediction. The version of the Tabular Prior-Data Fitted Network (TabPFN) reported by [Hollmann et al. (2025)](https://www.nature.com/articles/s41586-024-08328-6) addressed classification and regression on datasets with up to about 10,000 samples and 500 features. The 2025 study of tabular in-context learning (TabICL) addressed classification, and TabICLv2 extended the approach to classification and regression ([Qu et al., 2025](https://proceedings.mlr.press/v267/qu25d.html); [Qu et al., 2026](https://proceedings.mlr.press/v306/qu26a.html)). Check task type, rows, columns, classes, encoding, and hardware cost for the specific version. Verify whether column names, text, or other semantic information actually enter the model. If they matter, compare representations or connections that carry them.

A time-series foundation model can also forecast previously unseen series. [Das et al. (2024)](https://proceedings.mlr.press/v235/das24c.html) tested zero-shot forecasting with TimesFM across datasets. Check the history length, frequency, forecast horizon, covariates, handling of missing records, and available predictive distribution against project requirements.

The target data structure, the prior learned during pretraining, and actual computing conditions determine adoption. The same model may also support representation extraction or parameter adaptation.

### 4.5 Locate adaptation even when parameters are fixed

Context, retrieved records, prompts, output mappings, and external state can change how a fixed model handles a task. Locate the change so the project knows which data it needs, whether learning is involved, and how to reproduce the result.

A discrete prompt can be written, searched, or proposed by a model. A soft prompt comprises trainable vectors and requires the corresponding training access. [Lester et al. (2021)](https://aclanthology.org/2021.emnlp-main.243/) used supervision to learn continuous prompts for a frozen model. Compare the interfaces, degrees of freedom, and cost of each.

If a prompt, query, or arrangement of tools resolves the gap, the local design is complete. When the conditioning interface cannot express what the target requires, compare a new readout, parameter adaptation, or another source.

### 4.6 Evaluate the complete invocation

Direct use can eliminate project-specific training of the main model. It still incurs the forward pass, context processing, retrieval, decoding, and checks. Count the processing of target records for tabular in-context learning, history encoding for long-series models, and tool calls and state management in a multi-turn agent.

For a service, record scope of access, latency, price, and version. For independent deployment, compare an open model, the relevant local component, and transfer to an independent student. If a source provides only final outputs, design subsequent calibration and corrections around the information they contain.

Direct use can settle the decision when it meets the requirements. Address a persistent local error with a targeted correction. Broaden the change when the inputs, representation, or task coverage impose the limit.

## 5. Freeze an existing representation and learn a readout or connection

**Does the representation retain the information the primary task needs, can a new readout recover it, and where should the model remain fixed or become trainable?**

### 5.1 Choose a representation interface for the final use

A model may expose a global embedding, local features, token or time-step representations, features from multiple layers, relationships, or intermediate states. Identify the distinctions and relationships the primary task needs before choosing the extraction point, granularity, and aggregation.

One global representation may suffice for a global match. Localization, local relations, and fine structure require the relevant positions and correspondences. Pooling, truncation, or compression can discard information the full network could use. Moving the interface may recover it.

Transfer depends on specialization to the source task and on layers that have adapted to work together ([Yosinski et al., 2014](https://proceedings.neurips.cc/paper_files/paper/2014/hash/532a2f85b6977104bc93f8580abbb330-Abstract.html)). Test the extraction layer and reconnection point on the target task. Depth alone gives insufficient evidence.

### 5.2 Choose a readout for the fixed representation

Possible readouts include linear and generalized linear models, trees, kernels, small neural networks, or procedures that operate on a retained sequence, set, or relationship structure. Choose according to the representation, amount of supervision, target relationship, and deployment budget.

A simple readout tests how readily the required information can be extracted and can serve as the final solution. If it performs poorly, distinguish insufficient readout capacity, information loss, and inadequate supervision. A stronger readout can express relationships among retained features. If the representation maps distinct objects to the same features, change the extraction interface or adapt the representation.

Representations can be combined with raw structured features, historical statistics, and known quantities. State what each adds and align objects, times, and versions. Multiple encodings of the same source may carry the same evidence.

### 5.3 Compare fixed features with joint adaptation

Freezing the representation limits what the new task must learn. It can help with scarce labels and makes precomputed features available to different model families. The target task then has no direct influence on what the fixed representation preserves or compresses.

Joint adaptation lets the primary task shape the representation. It requires target evidence, computation, and provision for any capabilities that must survive. Under particular visual distribution shifts, linear probing and full fine-tuning produced different in-distribution and out-of-distribution results. [Kumar et al. (2022)](https://arxiv.org/abs/2202.10054) also tested learning a linear readout before fine-tuning. These are distinct candidates when target adaptation and retention of the original features both matter.

When labels are scarce and the representation is already strong, consider freezing it or making a local change. When a specific gap is evident and supervision is adequate, include broader adaptation in the comparison. [Section 12](adapt.md#12-adapt-existing-parameters-replace-selected-capabilities-or-learn-afresh) addresses how much to update.

### 5.4 Retain intermediate modules and relearn their connections

Reuse may cover an encoder, vocabulary or embeddings, a local processing module, a modality-specific branch, or an established transformation. A new connection must respect the source modules' input and output statistics, scales, normalization, positional meanings, and conventions between layers.

When representations from several sources contain complementary information, retain the useful parts and learn a connection or shared readout. [Chapter VII](../data/pretext.md) covers alignment and transfer objectives when paired data or related-task evidence is available. Specify here which original capabilities stay fixed and which interfaces can change.

If the complete system works better than an extracted module, check for lost context, coadaptation, or execution dependencies. Keep more of the original computation, relearn the connection, or try another extraction point.

### 5.5 Account for extraction, caching, and updates

Fixed features can be computed in advance and reused while preprocessing, model version, and required context remain compatible. If features depend on the current candidate, other records, or user history, the cache must distinguish those conditions.

High-dimensional local representations consume storage and bandwidth. A large extractor can dominate latency. Compare smaller interfaces, coarser resolution where appropriate, batched extraction, compression, or transfer to a smaller model. Check what task information each loses.

Freezing parameters changes what must be updated and saved. If requests still invoke the encoder, include its forward computation and working memory. If a new trainable module sits inside a frozen network, estimate backward computation and stored activations along the actual gradient path.

### 5.6 Use diagnosis to choose how much to retain

| Finding | Change to compare first | Question to preserve in the decision |
|---|---|---|
| A simple readout meets the quality requirement | Freeze the representation and retain the lightweight readout | Are the encoder's cost and version dependence acceptable? |
| A stronger readout improves quality with the same representation conditions | Keep the representation and expand the readout | Did a richer relationship or additional information produce the gain? |
| Aggregation loses essential local distinctions | Change the extraction granularity, layer, or aggregation | Can the interface carry the relevant information from the raw input? |
| The target change affects a particular part of the model | Update or replace that module | Do the location of the change and available supervision support this choice? |
| Adaptation improves the target but degrades a required original capability | Restrict updates, isolate task-specific changes, or retain several versions | What balance of original and target performance meets the requirements? |
| The features work but the full model is too expensive | Try a smaller source, compression, or an independent student | What quality and total cost can the deployed system achieve on its own? |

Use the relevant modeling diagnosis and comparison to decide whether to freeze, adapt, replace, or transfer.

## 6. Calibrate existing parameters and the interpretation of outputs

**If the main structure can be retained, will estimating a few parameters, changing an output scale, or calibrating probabilities close the gap?**

### 6.1 Identify the object of calibration

Calibration has several meanings. Parameter calibration uses observations to estimate unknown parameters of a formula or simulator. Predictive calibration adjusts the interpretation of predicted probabilities or distributions. Measurement calibration relates records to the quantities measured. Identify the object and goal before choosing a method.

| Adjustment | What stays in place | What must be learned or specified |
|---|---|---|
| Mechanism parameters | The parameterized relationship and its computation | Global, group-specific, conditional, or time-varying parameters |
| Location and scale of predictions | Input representation and main pattern of variation | Offset, scale, or limited change of shape |
| Class probabilities or a regression distribution | Original scores or distributional information | A probability mapping, cumulative probabilities, or an interval interpretation |
| Conversion of predictions into actions | Meaning of the original predictions | A threshold or decision rule appropriate to the agreed costs |

The last row concerns use of the prediction. If only the costs or decision requirements change, retain the prediction and recompute the action. [Chapter I](../formulation/targets.md) defines what quantities to learn.

### 6.2 Estimate unknown parameters when the structure fits

If the relationship is appropriate and only a few parameters are unknown, estimating them preserves the computation, reduces the dimension of the learning problem, and keeps units and roles explicit. Parameters can be measured directly or inferred from outputs.

The observations must distinguish the parameters of interest. If several values produce similar results under observed conditions, report an identifiable combination, fix a reliably known value, obtain more informative observations, or reduce the trainable scope. Partially pool parameters when objects share a stable pattern. Make parameters functions of context when the evidence supports that dependence.

Timing also matters. For an instance-specific parameter estimated from past observations, specify the history available before the first answer and when subsequent feedback can update it.

### 6.3 Distinguish predictive accuracy from parameter interpretation

A fitted parameter can absorb an omitted mechanism, measurement discrepancy, or numerical bias. [Kennedy and O'Hagan (2001)](https://doi.org/10.1111/1467-9868.00294) modeled both parameter uncertainty and model discrepancy in prediction. [Brynjarsdóttir and O'Hagan (2014)](https://doi.org/10.1088/0266-5611/30/11/114007) examined the confounding between the two.

If a parameter serves prediction alone, evaluate it on target inputs over the intended range. If its value must be interpreted, delivered to the user, or used after conditions change, obtain evidence for that meaning. Credible parameter ranges, independent measurements, different operating conditions, and justified restrictions on the discrepancy can help distinguish the contributions.

If both parameters and a flexible corrector can change, state which should account for particular variations and which freedoms are restricted. [Section 8](hybrids.md#8-retain-reliable-mechanisms-and-learn-the-missing-parts) develops this division of responsibilities.

### 6.4 Preserve discrimination while correcting probability or distribution estimates

When class scores are useful but confidence differs from observed accuracy, fit a calibration mapping after the fixed model. Temperature scaling converts logits $z$ into probabilities $\mathrm{softmax}(z/T)$ with a single positive temperature $T$ fitted by minimizing negative log-likelihood on held-out data. A value $T>1$ flattens the distribution. Scaling preserves the maximizing class for each example, so the predicted class can stay the same while its reported probability changes ([Guo et al., 2017](https://proceedings.mlr.press/v70/guo17a.html)). A common measure, expected calibration error (ECE), groups predictions by confidence in their top class into $M$ bins ($M=15$ in the study). For $n$ predictions and bins $B_m$, it computes $\mathrm{ECE}=\sum_m\frac{|B_m|}{n}\big|\mathrm{acc}(B_m)-\mathrm{conf}(B_m)\big|$, where the terms inside the absolute difference are bin accuracy and mean confidence. This top-label measure depends on the binning. Examine class-specific probabilities or important subgroups separately when the task uses them.

For class-specific or conditional corrections, compare binning, monotone mappings, vector scaling, and matrix transformations. More flexibility requires calibration data. Check the effects on ranking, predicted classes, tails, and important subgroups. An interface that returns only a hard class label limits which probability distinctions can be recovered.

In probabilistic regression, one can recalibrate the cumulative probabilities of a predictive distribution. [Kuleshov et al. (2018)](https://proceedings.mlr.press/v80/kuleshov18a.html) studied this postprocessing approach. With sufficient independent calibration data from the same distribution, the coverage statement concerns quantiles across the population. Check interval widths, variation across conditions, and the value of the resulting decisions for the intended use.

### 6.5 Match the size of the adjustment to the evidence

A stable offset or scale error can take few parameters to estimate and maintain. Evidence of variation by object, time, condition, or output range may justify group-specific or conditional adjustments and partial pooling. Retain shared information and uncertainty where data are sparse.

Calibration depends on preprocessing, the model version, and the target distribution. Reassess the mapping when the source, label definition, or operating conditions change. Evidence about overall frequencies supports a population-level claim. More specific interpretations require evidence at that level.

If complex postprocessing takes over most of the prediction, compare its full quality and cost with a new readout, parameter adaptation, or retraining. Describe which part of the original capability still contributes.

### 6.6 Decide whether calibration suffices

If calibration improves probability interpretation and downstream decisions, retain the main model and close the local design. If a scale correction helps but the model still conflates objects, inspect the representation and inputs. Consider conditional correction or adaptation when relationships vary with conditions. Revisit identifiability when parameter interpretations depend strongly on the fitting procedure. Consider a new structure if the current one excludes necessary outputs.

Document the adjusted quantity, preserved properties, applicable range, degrees of freedom, and why the adjustment addresses the gap.
