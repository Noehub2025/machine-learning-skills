# When to adapt, merge or replace a model

Chapter IX · [§§1–6](reuse.md) · [§§7–11](hybrids.md) · §§12–16

## 12. Adapt existing parameters, replace selected capabilities, or learn afresh

**When a model must change, which parameters or structures should be trainable, and how should the design balance acquiring new capabilities, retaining old ones, and spending resources?**

### 12.1 Match the scope of adaptation to the change required

Locate the difference in input processing, local features, shared representations, output behavior, or the entire task relationship. A well-understood existing capability makes it easier to focus adaptation. A new relationship that depends on coordinated computation across layers may require broader changes.

| Scope of adaptation | When to consider it | Main benefit | Cost and limit |
|---|---|---|---|
| Learn only a readout or connection | The representation already distinguishes the target cases but the output or interface needs to change | Focuses updates and allows representation sharing | Limited to retained information, with extraction costs still payable |
| Update selected layers or modules | The difference is concentrated at a particular stage and other capabilities remain useful | Adapts the affected part and keeps the remaining parameters | The cut may disrupt coadaptation. Its location needs evidence |
| Add adapters, low-rank updates, or learned prompts | Internal behavior must change while a shared base and small task-specific versions are desirable | Fewer trainable parameters and smaller task-specific artifacts | Placement and capacity must suffice. The base still runs |
| Fine-tune all parameters | Representations and behavior across layers must change and data and resources permit it | Broad flexibility from an existing initialization | Training state, data needs, forgetting, and maintenance can be costly |
| Replace or reinitialize selected components | A component's meaning, structure, or interface is unsuitable | Removes a specific limitation | The replacement needs supervision and an effective connection |
| Learn the capability from scratch | The source is inappropriate or a custom design is more competitive within budget | Inputs, structure, and operation can fit the target | Requires sufficient data, compute, and development opportunity |

Compare the candidates the task supports. A clear need for widespread change can justify considering broad adaptation immediately. A new readout can settle a local question when the representation already suffices. If the same base will serve several tasks or entities, determine whose predictions each update may affect and when to reset it in [Chapter XV, §13](../deployment/adaptation.md#13-define-the-scope-reuse-and-reset-of-adaptation-state).

### 12.2 Choose which parameters to update

Changes in input statistics, local features, and high-level semantics may call for updates at different locations. Keeping early layers and updating late ones is one candidate. Modifying input connections, selected early layers, or an intermediate module are others. [Lee et al. (2023)](https://arxiv.org/abs/2210.11466v3) examined how the type of distribution shift relates to the most effective location for selective fine-tuning.

Use observable differences, evidence that representations preserve key distinctions, module responsibilities, and the ability of supervision to identify the needed change. A layer number has meaning only in the actual architecture. Compare coadaptation of representation and readout with freezing the representation as in [Section 5](reuse.md#5-freeze-an-existing-representation-and-learn-a-readout-or-connection).

Updating fewer parameters can preserve more of the source capability but can also freeze the part causing the error. When local adaptation falls short, distinguish unsuitable placement, insufficient capacity, gaps in data coverage, and a poor training configuration. Each suggests a different remedy.

### 12.3 Compare adapters, low-rank updates, and learned prompts

Adapters insert trainable modules into an existing computation ([Houlsby et al., 2019](https://proceedings.mlr.press/v97/houlsby19a.html)). Low-rank adaptation (LoRA) learns a low-rank update to selected weights ([Hu et al., 2022](https://www.microsoft.com/en-us/research/publication/lora-low-rank-adaptation-of-large-language-models/)). Soft prompts add trainable vectors to the model's conditioning input ([Lester et al., 2021](https://aclanthology.org/2021.emnlp-main.243/)). Each limits flexibility differently and permits the base and task-specific parameters to be reused separately. For a LoRA layer, $W=W_0+\frac{\alpha}{r}BA$, with $B\in\mathbb R^{d\times r}$ and $A\in\mathbb R^{r\times k}$. Only $A$ and $B$ are trained for this weight update. At $d=k=4096$ and $r=8$, the update has $r(d+k)=65{,}536$ trainable parameters, about 0.39% of the original matrix's 16.78 million.

Ask whether the new behavior needs an added transformation, a change to internal weights, or a change that the conditioning interface can express. Compare placement, capacity, task count, the value of sharing a base, and permitted access. Editing a natural-language prompt changes how a fixed model is called. Optimizing a soft prompt learns task-specific parameters.

Savings commonly concern trainable parameters, gradients, optimizer state, storage of task-specific versions, and serving several tasks from a shared base. The base still needs a forward pass. Trainable internal modules may require backpropagation and saved activations along their paths. Estimate training memory, computation, and final inference cost separately.

Deployment also matters. A compatible low-rank update can be merged into base weights. Separate adapters can support a shared base and task switching. Extra modules, prompts, or state may add steps or context. Judge the net benefit for the actual deployed form.

### 12.4 Use quantization and low-memory adaptation when resources bind

If the base model is suitable but adaptation exceeds available memory, compare low-bit weight storage with parameter-efficient adaptation. Quantized low-rank adaptation (QLoRA) backpropagates through frozen 4-bit weights into trainable low-rank adapters. [Dettmers et al. (2023)](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1feb87871436031bdc0f2beaa62a049b-Abstract.html) reported adapting a 65-billion-parameter model on one graphics processing unit (GPU) with 48 gigabytes (GB) of memory. They reported performance comparable to 16-bit full fine-tuning in their smaller-model comparisons. For models with 7–65 billion parameters, the direct comparator was 16-bit LoRA. Across those sizes and two instruction-tuning datasets, the methods had similar mean five-shot accuracy on the Massive Multitask Language Understanding benchmark.

Distinguish storage precision, compute precision, trainable parameters, activations, and optimizer state. Saving memory in one place can expose another bottleneck. Longer context, larger batches, and tool state can change the total requirement.

Check whether the target model can be trained on the available device, whether its quality suffices, and how the resulting artifact will run. Low-memory adaptation can coexist with deployment compression, discussed in Section 13. The relevant modeling method determines operators and resource configuration.

### 12.5 Evaluate new learning and retention of required capabilities

The project may need the original model's behavior on other tasks, objects, or conditions. Identify the retention requirements that actually belong to the deliverable, then measure their change alongside target improvement. Restrict updates, preserve a separate base, retain several specialists, or add a retention objective where evidence warrants it.

Task, data, placement, rank, and optimization affect the comparison between low-rank and full fine-tuning. [Biderman et al. (2024)](https://arxiv.org/abs/2405.09673v2) observed a learning–forgetting tradeoff in their settings. [Schulman and Thinking Machines Lab (2025)](https://thinkingmachines.ai/blog/lora/) examined how data volume, adaptation location, and training configuration affected the comparison in their experiments.

Match configurations to the change each method must learn. If a restricted method cannot acquire the new capability, increase capacity or change placement. If full fine-tuning degrades required old capabilities, revise the retention design or keep separate components. [Chapter VII](../data/pretext.md) addresses the role of a retention objective. Validation assesses the measured tradeoff.

### 12.6 Decide whether continued pretraining is worthwhile

When a representation lacks domain-specific language, content, or input regularities and unlabeled records contain what is missing, continue pretraining from existing parameters before learning target behavior. [Gururangan et al. (2020)](https://aclanthology.org/2020.acl-main.740/) examined pretraining on domain and task-related unlabeled data.

The additional objective must develop a capability the primary task can use through its interface. Stable knowledge and recurring patterns may justify learning them in parameters. Compare runtime retrieval for frequently changing facts, request-specific records, or information that requires precise attribution. If only target behavior needs to change and the representation is adequate, direct supervised adaptation is a candidate.

Continued pretraining builds on an existing starting point and can develop relevant representations. Count data preparation, additional computation, capability retention, and subsequent target supervision. [Chapter VII](../data/pretext.md) covers the additional objective. Here the decisions concern the starting model, how much to retain, and whether the extra stage is worth its cost.

### 12.7 Choose between partial replacement and learning from scratch

Replace a component when it excludes necessary inputs, repeatedly discards key distinctions, imposes unsuitable structure, or introduces dependencies deployment cannot meet. If these limitations affect the whole system, compare learning from scratch. Useful input processing, rules, and solvers can still be retained independently.

Give a from-scratch candidate enough data and compute for its convergence requirements. In particular detection and segmentation settings, [He et al. (2019)](https://openaccess.thecvf.com/content_ICCV_2019/html/He_Rethinking_ImageNet_Pre-Training_ICCV_2019_paper.html) distinguished the early convergence benefit of pretraining from final target accuracy. Record the learning opportunities in the comparison. An investment decision also weighs time to the required performance. A quality-first comparison specifies the affordable budget.

Choose the family for the actual remaining problem. Reading fixed features, estimating a few mechanism parameters, correcting structured residuals, processing raw multimodal inputs, and choosing actions over a long horizon may call for different methods. Linear models, trees, kernels, Gaussian processes, and neural models can each take an appropriate role, depending on data, relationships, outputs, and resources.

Give conventional methods competitive configurations. [Grinsztajn et al. (2022)](https://papers.nips.cc/paper_files/paper/2022/hash/0378c7692da36807bdec87ab043cdadc-Abstract.html) studied tree and neural models on their tabular benchmarks. The pretrained tabular models in [Section 4](reuse.md#4-use-an-existing-model-directly-with-the-information-available-for-the-task) broaden the available candidates. Historical comparisons identify relevant conditions. Use actual versions, inputs, and budgets for the project decision.

### 12.8 Specify the artifact the project will retain

State whether the result is a frozen representation, an updated module, an adapter, a fully fine-tuned version, or a replacement component. Explain whether the source still contributes through initialization, structure, reference outputs, or calls at deployment.

If quality is similar, compare training and runtime costs, data needs, ease of sharing, and updates. For a material quality difference, examine whether source capability, adaptation flexibility, and learning opportunity support the interpretation. Investigate unresolved questions that can affect delivery.

First-time adaptation to a new task after deployment and continued updating require a later adaptation protocol. Specify what that protocol may change, what evidence it needs, and which capabilities updates must preserve.

## 13. Combine, merge, or transfer existing capabilities for deployment

**When several sources or one expensive source already have the required capability, in what form should it reach the final system?**

### 13.1 Choose where capabilities come together

| Method | What reaches deployment | When to consider it | Cost and conditions |
|---|---|---|---|
| Combine multiple outputs | Judgments from several sources | Information or errors are complementary and multiple runs are affordable | Output meanings align and total runtime cost is acceptable |
| Select a source by condition | Several specialists and a selector | The better source for an instance can be identified beforehand | Selection inputs are available and routing and handoff pay off |
| Share or connect existing modules | Representations, local processing, or callable skills | Compatible interfaces let the modules perform the task together | Interfaces preserve the needed information and joint operation works |
| Merge in parameter space | A single new parameter set | Architectures, parameter coordinates, and base versions are compatible | The merge preserves necessary capabilities and justifies search and evaluation cost |
| Train an independent student | Transferred task capability | Teacher references are available and student inputs and capacity support the behavior | Requires transfer data and training. Evaluate the deployed student independently |
| Compress the deployed model | Capability in a different numerical precision or structure | Quality is suitable and resources are limiting | The device supports the operations and postcompression quality meets requirements |

Combinations are possible. Define the capabilities and runtime conditions to preserve before choosing whether to combine outputs, parameters, modules, or training evidence.

### 13.2 Retain independent sources when they complement one another

Several models, solvers, or policies may each work well under particular conditions. Determine whether their information, representation, coverage, accuracy, or budget is complementary. Sources with the same blind spot may add mostly cost.

Choose which sources are worth retaining from their coverage, quality, and incremental cost. SATzilla selected existing satisfiability solvers from instance features ([Xu et al., 2008](https://doi.org/10.1613/jair.2490)). If the sources generate candidates for a common search, use [Chapter II, §11.2](../formulation/coverage.md#112-distinguish-complementary-coverage-from-the-ability-to-route-requests) to compare their coverage and [§8](../formulation/solve.md#8-select-among-available-candidates-or-construct-a-new-result) to choose from the pooled candidates. If several sources can each take responsibility for the same request, use [Chapter XIV, §5](../deployment/routing.md#5-route-using-information-available-before-an-answer) to choose one before execution or [Chapter XIV, §7](../deployment/combine.md#7-use-existing-results-to-decide-whether-to-call-another-responder) to decide on a second call after seeing the first result. When several models predict the same target, [Chapter XIV, §9](../deployment/combine.md#9-combine-aligned-numerical-probabilistic-ranked-or-structured-predictions) covers combining their outputs. [Chapter XI, §3.5](../system/learning.md#35-fix-the-base-models-and-learn-to-combine-their-predictions) specifies the training data for a fitted combination.

Independent sources preserve specialist capabilities and can be updated separately. They also entail versions, interfaces, and runtime costs. Assess the combination's actual quality and dependencies among its sources. A student can also absorb complementary capabilities from teachers, under the transfer conditions in [Chapter VII](../data/pretext.md).

### 13.3 Compare weight averaging and task updates for compatible sources

Versions fine-tuned from a common base may be candidates for parameter-space combination. Model soups average weights from fine-tuning runs and examine the benefit of a single model when the solutions occupy compatible low-error regions ([Wortsman et al., 2022](https://proceedings.mlr.press/v162/wortsman22a.html)). Reusing existing checkpoints can avoid recreating them. Count merging, coefficient selection, and validation. If models are trained specifically for merging, count their full construction.

Task arithmetic defines a task vector $\tau_t=\theta_t-\theta_0$ from adapted and base weights. A combination takes the form $\theta=\theta_0+\lambda\sum_t\tau_t$, with $\lambda$ selected on held-out data. Subtracting a task vector can also suppress a learned capability ([Ilharco et al., 2023](https://arxiv.org/abs/2212.04089)). Confirm the base version, correspondence of parameters, and need for the source tasks in the combined model.

Matching tensor dimensions permit an arithmetic operation. Functional alignment also depends on the parameter coordinates. Independently trained networks may permute hidden units. Git Re-Basin studied aligning units by permutation before merging and examined the conditions under which this works ([Ainsworth et al., 2023](https://arxiv.org/abs/2209.04836v6)). Establish alignment for the sources at hand.

### 13.4 Resolve conflicts during merging and check retained capabilities

Task updates can differ in direction and magnitude at the same parameter. TIES-Merging trims small changes, elects a sign, and merges aligned updates ([Yadav et al., 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1644c9af28ab7916874f6fd6228a9bcf-Abstract-Conference.html)). First retain the largest-magnitude entries in each task update (20% in the paper's default configuration). For each coordinate, elect the sign of the sum of retained updates, so greater total magnitude determines the direction. Then average the nonzero updates agreeing with that sign. Drop And REscale (DARE) randomly zeroes update entries with probability $p$ and multiplies survivors by $1/(1-p)$, preserving each update in expectation before merging ([Yu et al., 2024](https://proceedings.mlr.press/v235/yu24p.html)). Match the operations and assumptions to the actual source models.

A merged model can deliver several capabilities from a single deployed instance. Source preparation, coefficient and scope selection, and damage to individual capabilities can offset the gain. Assess new tasks, necessary prior knowledge, and output consistency.

MergeBench compared multitask performance, forgetting, and time spent on merging and hyperparameter selection ([He et al., 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/91f7f71cb04699f387dc863da42a1fe3-Abstract-Datasets_and_Benchmarks_Track.html)). Measure online inference cost separately for the deployed artifact. A successful merge supports the tested sources, versions, and required capabilities.

If particular updates repeatedly conflict, narrow the merge, keep separate modules, choose more compatible sources, or train a student from multiple teachers. Independent sources remain candidates when multiple components are acceptable. If delivery requires one model, compare merging, compression, and transfer.

### 13.5 Transfer an expensive capability into a deployable form

When a model or procedure meets quality requirements but fails device, latency, cost, or access requirements, compare a smaller existing model, quantization, pruning, and an independently deployed student. How a project acquires a capability and how it serves that capability can differ.

GPTQ performs post-training weight quantization, changing the representation of existing weights for execution ([Frantar et al., 2023](https://arxiv.org/abs/2210.17323v2)). QLoRA addresses storage of base weights and training of low-rank updates during memory-constrained adaptation ([Dettmers et al., 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1feb87871436031bdc0f2beaa62a049b-Abstract.html)). Actual time savings depend on hardware, operators, batch size, context, and memory access.

A student may need only the capability used for the final task, reducing runtime dependence on a heavy source, toolchain, or offline solver. [Chapter VII](../data/pretext.md) covers training data, differences in observable information, student capacity, and new supervision. Record which components are still called and what independent operation requires.

Measure the deployed artifact. File size, trainable parameter count, and request latency measure different benefits. Adopt compression or transfer when target quality and required capabilities remain adequate.

### 13.6 Specify version and interface compatibility

Modules, task updates, adapters, and calibrators depend on particular base versions. Input encoding, normalization, class mappings, vocabularies, and tool interfaces can change the meaning of a combination. Preserve dependency information so the project knows what it can replace independently.

Specify retained sources, the combination point, evidence for compatibility, runtime dependencies, the cost of producing the new artifact, and the tasks covered by adoption. [Chapter X](../system/interfaces.md) specifies the execution structure. For sources kept separate at deployment, [§13.2](#132-retain-independent-sources-when-they-complement-one-another) distinguishes routing, candidate selection, and prediction fusion.

## 14. Calculate the full benefit and specify version and runtime dependencies

**Is reuse worthwhile over the expected life of the system, and which dependencies must accompany the result?**

### 14.1 Compare costs at the required level of service

Compare alternatives for the same objective, required quality, precision, and range of use. For designs that meet the requirement, compare data, development time, computation, and maintenance. When resources are fixed, compare quality achievable within those limits.

Include acquisition, input preparation, training references, adaptation, execution, checks, repair, and updates. Historical investment explains how a source acquired its capability. The project's additional investment determines whether reuse is economical now. Record both to distinguish the cost of reproducing the solution from the cost of adopting it.

If a design improves one step, determine that step's share of the total cost. A faster routine, fewer trainable parameters, or better one-step accuracy matters to deployment through its effect on the complete system.

### 14.2 Separate development, per-instance, and update costs

| Where the cost occurs | What to include | How it affects the choice |
|---|---|---|
| Acquisition and integration | Source selection, interface adaptation, necessary inputs, tools, and model artifacts | Actual accessibility determines the cost of putting an existing capability to work |
| Creating training evidence | High-budget solves, teacher calls, labeling, simulation, pairing, and processing | A small new learner may depend on expensive references |
| Learning and selection | Adaptation, relearning, candidate comparisons, parameter merging, and necessary calibration | A small trainable parameter count can still entail substantial computation through the whole model |
| Each request | Input processing, retrieval, representation extraction, prediction, solving, checking, and repair | Savings must cover the cost of calling the new component |
| Storage and sharing | Base weights, task updates, feature caches, indexes, state, and multiple versions | Sharing, update frequency, and the actual device affect the benefit |
| Updating after a source changes | Cache rebuilds, new residuals, repeated adaptation, and verification | A change to a base source propagates further through tightly coupled dependencies |

Long-term repeated use can justify moving stable work offline. With few tasks, rapidly changing conditions, or frequent source updates, direct invocation and per-instance computation may be cheaper. Later work on computation allocation determines the specific arrangement.

### 14.3 Estimate amortization at the expected request volume

Learning a surrogate, precomputing representations, or searching for a better program usually entails an upfront cost. Estimate request volume, savings per request, quality changes, maintenance frequency, and the useful life of the artifact. Precomputation becomes attractive when its expected use repays training or search costs.

When request costs vary, consider total cost under the target distribution and the slow tail relevant to deadlines. Rates of checking, retries, repair, and escalation can change both mean cost and the ability to serve the slowest requests.

Timing a forward pass can miss context construction, data movement, solver initialization, and subsequent repair. Locate the bottleneck along the path that ends when the user receives the result.

### 14.4 Establish which dependencies can remain available

For external services, solvers, information sources, or agents, record accessible interfaces, inputs, tools, execution environment, and versions. Access to outputs alone supports different adaptation and replacement options from possession of the weights.

Use a source under conditions that can be maintained throughout deployment. If a dependency is unavailable in the target environment, compare offline transfer, a lighter substitute, or narrower reuse. Task requirements and existing authorization determine whether an alternative that needs additional information or permission to act is feasible.

Operational provisions must correspond to actual capabilities. Reserve resources and time if a solver must complete a calculation. Use established availability conditions if a person must take over. Specify what any fallback component can actually do.

### 14.5 Maintain the correspondence between sources and derived artifacts

Preserve the links among the base model or rule version, preprocessing, output semantics, adapters, readouts, calibration mappings, residual models, and caches. Mechanical and numerical systems also need parameter, grid, boundary, solver, and error settings. Policy systems need state and action interfaces.

Recheck affected dependencies after a base update. Input encoding can change fixed features. Model outputs can invalidate calibration and residuals. A base policy can change the states the combined policy visits. A formula or solver setting can alter training references and relationships across fidelities.

Effective interfaces and stable responsibilities make independent replacement possible. Version tightly coupled parts together and state compatibility conditions for parts that can change independently. [Chapter X](../system/interfaces.md) develops these interfaces.

### 14.6 Retain the level that earns its cost

Keep the full component when quality and cost justify it. If a capability is useful but invocation too expensive, retain a representation, compress the component, or transfer the capability. If only local structure is reliable and other parts limit delivery, fix the supported part alone.

Replace a capability when adaptation and maintenance exceed the likely benefit or when the structure cannot express what is needed. Stop at the scope of reuse that produces a viable result.

## 15. Adopt, revise, or end a reuse design on the evidence

**Which findings support the current design, which would change the scope of reuse, and where should the next piece of evidence come from?**

### 15.1 Answer four questions about adoption

**Does the source fit?** Establish what it can do for the target inputs, outputs, operating range, and budget. **Can the remainder be learned?** Determine whether deployment inputs and training evidence support the required change. **Does the combination work?** Check whether the original and new parts retain required properties in operation. **Is the full result worthwhile?** Assess quality, cost, deadlines, and maintenance against the task requirements.

Use existing findings where they answer these questions. If the source is reliable but the correction cannot learn a stable pattern, focus on information, supervision, and scope of learning. If a local change works but the whole system gains little, inspect interfaces, dynamics, and the actual bottleneck.

Research supplies candidates and known conditions. Project evidence determines where to adopt them. Strong performance on a different task makes a method worth considering for comparison.

### 15.2 Choose meaningful competitors for this decision

Common alternatives include direct use, the smallest change that addresses the gap, the proposed reuse design, and learning from the target data. Choose the few alternatives that distinguish the competing explanations.

Account for the source's pretraining and the investment available to the current project. A study about learning itself should isolate the question of interest. A project adoption decision should compare capabilities the project can actually obtain. Specify quality requirements, information access, numerical precision, tuning opportunity, and deployed costs.

An acceleration claim also needs a competitive conventional solver. [McGreivy and Hakim (2024)](https://www.nature.com/articles/s42256-024-00897-5) showed how weak baselines and reporting biases affected claims in studies of fluid-related partial differential equations. Select a mature comparator appropriate to the actual problem. Validation design specifies a credible comparison.

### 15.3 Connect specific findings to changes in the design

| Finding | Design change to consider | Evidence to obtain or reuse |
|---|---|---|
| The existing model works with correct, available context | Retain the model and adjust the information or invocation | Input availability at prediction time, service capability, and complete runs |
| Current observations lack a necessary distinction | Add observations, change the quantity delivered, or preserve uncertainty | Audited record correspondence and visible information |
| The readout is inadequate but useful information remains in the fixed representation | Change the readout or extraction point and keep the main model frozen | Diagnosis of the representation and readout |
| Several readouts consistently miss critical local or structural information | Change granularity, adapt the relevant module, or switch sources | Correspondence between input and representation, including structure |
| Class decisions are useful but probabilities are miscalibrated | Calibrate probabilities and choose the task's decision rule | Separate assessments of probability quality and final cost |
| The fixed mechanism fits, with a few uncertain parameters | Estimate parameters or use restricted calibration | Identifiability, measurements, and range of validity |
| Parameters and discrepancy terms compensate for each other, destabilizing physical interpretation | Restrict the decomposition, add observations, or narrow the interpretation claimed | Identification evidence, mechanism knowledge, and independent information |
| Residuals show a stable conditional pattern with deployment inputs | Keep the reference and learn in a suitable correction space | Residuals and combined performance under actual prediction conditions |
| Mean residual error is small but variance, tails, or correlations matter | Learn a distribution, risk quantity, or joint structure | Statistics and results required by the intended use |
| Correction performs well only on the baseline's fitting data | Reconstruct residual training data and identify what generalizes | Baseline fitting, residual construction, and the validation split |
| The corrector repeatedly fails after external baseline updates | Pin versions, adapt jointly, or change the dependency | Meaning and error patterns of old and new sources |
| A better one-step fit produces worse rollouts | Change the learning location, numerical coupling, or training horizon | Full trajectories, stability, and task-relevant quantities |
| Cross-fidelity relationships hold only in part of the domain | Restrict reuse, add target data, or change the mapping | Paired coverage, bias, and uncertainty |
| A starting point is closer to the reference but the solver is slower | Change the warm-start objective, loading procedure, or retain a simple start | Total time and solver state at equal quality |
| Fewer iterations are offset by preconditioner setup and application | Change the local operation, share its construction, or change its computational form | Full cost on actual hardware |
| Learned ranking works but most cost occurs elsewhere | Redirect learning or optimization to the actual bottleneck | Breakdown of solver cost and quality |
| The approximation suffices over the target range and further solving contributes little | Compare direct delivery or less subsequent computation | Error, feasibility, task cost, and deadlines |
| The approximation has defects that are detectable and cheap to repair | Keep checking and repair, then recalculate net benefit | Repair success range, time, and changes to results |
| A limited action correction leaves harmful behavior dominated by the base policy | Expand action freedom, retain only skills, or relearn | States visited by the combination, reachable actions, and feedback coverage |
| Parameter-efficient adaptation repeatedly fails to acquire a necessary capability | Change placement, add capacity, or compare full fine-tuning | Comparable configurations, data, and retention of original capabilities |
| Full adaptation improves the target but damages necessary old capabilities | Restrict updates, keep branches, or add a retention mechanism | Requirements for both kinds of capability |
| Source outputs complement one another but merging damages individual capabilities | Retain independent sources, narrow the merge, or transfer to a student | Output complementarity, parameter correspondence, and quality on each task |
| Compression reduces storage but leaves actual latency unchanged | Change operators, compression method, or deployed artifact | Device measurements and the observed bottleneck |
| A custom new model fits delivery better within budget | Replace the affected capability and keep other reliable parts | Learning opportunity, quality, and long-term costs |

Use these findings to locate the next decision. Data audit establishes data facts. Literature research checks external methods and their assumptions. The relevant modeling methods diagnose numerical and model implementations. Validation designs credible comparisons and assesses adoption. Bring those conclusions back to the scope of reuse and the remaining learning task.

### 15.4 Report guarantees, empirical scope, and run status separately

For a mathematical guarantee, specify the problem, algorithm, parameter range, and assumptions. For empirical capability, state the data and target conditions. For an individual run, report precision, bounds, feasibility, or properties covered by its checks. These forms of evidence can support adoption together, each within its scope.

A correct solution of the formal problem must still correspond to the user's requirements. A high prediction score must cover the target inputs and range. If they differ, revise the formulation, conditions, or point at which the source is reused.

If evidence covers part of the range, limit adoption accordingly and identify an available capability for the remaining cases. Design additional validation around unresolved questions that affect this decision.

### 15.5 Close the design when the evidence suffices

A direct invocation that meets requirements, a new readout that completes the task, or a well-supported local learner coupled to an existing solver can settle the design.

If only configuration or implementation remains unresolved, continue with the relevant modeling method. If a finding changes the scope of the capability itself, return to this chapter or the relevant earlier task decision. Identify the choice that needs to change.

## 16. Deliver the scope of reuse, remaining learning task, and interfaces for further work

**What must the design specify so that others can implement and compare it, continue the work, and preserve the conditions on which the choice depends?**

### 16.1 Specify the complete design at the level the decision needs

| Item | What to specify |
|---|---|
| Decision and goal | The capability gap, required result, and constraints it serves |
| Retained source | The version and accessible form of the rule, formula, model, module, solver, or policy |
| Role and scope | Runtime call, frozen representation, initial parameters, structure, training reference, check, or local computation |
| Conditions of reliability | Inputs, objects, environment, scale, time horizon, precision, and supporting evidence |
| Remaining learning task | New readout, unknown parameter, correction, distribution, missing mechanism, computational choice, or new capability |
| Permitted changes | Fixed parts, trainable parameters, update locations, correction space, and properties to preserve |
| Inputs and training evidence | Information visible at deployment, training references, feedback meaning, and the role of extra information |
| Deployed system | How the retained sources and new components operate together and what status the result reaches |
| Benefits and costs | Source of expected improvement and requirements for development, per-instance execution, and updates |
| Adoption and revision | Reason for the recommendation, leading alternatives, and findings that would change it |
| Versions and dependencies | Correspondence among base sources, preprocessing, caches, adaptation, calibration, and corrections |
| Next specialist contribution | Cite settled findings directly and assign open questions to the specialist work that can answer them |

For a local change, describe the affected items and refer to existing requirements elsewhere. A complete design connects them so that each retained capability and new learning task has a defined role.

### 16.2 Preserve the reasoning needed for later revision

Record why the project chose the design and the conditions that matter if data, sources, or operating requirements change. A reader should be able to locate the capability trusted, the gap opened to learning, the expected source of improvement, and the evidence supporting the full deliverable.

The decision is complete when an existing capability has a defined job, new learning addresses an identifiable remaining problem, and evidence justifies the complete design under current data and constraints. Future findings can then change the part to which they apply.

## References

- Ainsworth, S. K., Hayase, J., & Srinivasa, S. (2023). [Git Re-Basin: Merging Models modulo Permutation Symmetries](https://arxiv.org/abs/2209.04836v6). ICLR 2023. Final author version, v6.
- Anthony, T., Tian, Z., & Barber, D. (2017). [Thinking Fast and Slow with Deep Learning and Tree Search](https://proceedings.neurips.cc/paper_files/paper/2017/hash/d8e1344e27a5b08cdfd5d027d9b8d6de-Abstract.html). NeurIPS 30.
- Biderman, D., Portes, J., Gonzalez Ortiz, J. J., Paul, M., Greengard, P., Jennings, C., King, D., Havens, S., Chiley, V., Frankle, J., Blakeney, C., & Cunningham, J. P. (2024). [LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673v2). Transactions on Machine Learning Research, 2024.
- Brenowitz, N. D., & Bretherton, C. S. (2018). [Prognostic Validation of a Neural Network Unified Physics Parameterization](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2018GL078510). Geophysical Research Letters, 45, 6289–6298.
- Brown, T. B., Mann, B., Ryder, N., Subbiah, M., Kaplan, J. D., et al. (2020). [Language Models are Few-Shot Learners](https://proceedings.neurips.cc/paper/2020/hash/1457c0d6bfcb4967418bfb8ac142f64a-Abstract.html). NeurIPS 2020.
- Brunton, S. L., Proctor, J. L., & Kutz, J. N. (2016). [Discovering governing equations from data by sparse identification of nonlinear dynamical systems](https://doi.org/10.1073/pnas.1517384113). PNAS 113(15):3932–3937.
- Brynjarsdóttir, J., & O'Hagan, A. (2014). [Learning about physical parameters: the importance of model discrepancy](https://doi.org/10.1088/0266-5611/30/11/114007). Inverse Problems, 30, 114007.
- Chen, R. T. Q., Rubanova, Y., Bettencourt, J., & Duvenaud, D. (2018a). [Neural Ordinary Differential Equations](https://papers.neurips.cc/paper_files/paper/2018/hash/69386f6bb1dfed68692a24c8686939b9-Abstract.html). NeurIPS 2018, Advances in Neural Information Processing Systems 31.
- Chen, X., Liu, J., Wang, Z., & Yin, W. (2018b). [Theoretical Linear Convergence of Unfolded ISTA and Its Practical Weights and Thresholds](https://proceedings.neurips.cc/paper/2018/hash/cf8c9be2a4508a24ae92c9d3d379131d-Abstract.html). NeurIPS 31.
- Das, A., Kong, W., Sen, R., & Zhou, Y. (2024). [A decoder-only foundation model for time-series forecasting](https://proceedings.mlr.press/v235/das24c.html). ICML 2024, PMLR 235:10148–10167.
- Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023). [QLoRA: Efficient Finetuning of Quantized LLMs](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1feb87871436031bdc0f2beaa62a049b-Abstract.html). NeurIPS 2023.
- Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2023). [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323v2). ICLR 2023. Final author version, v2.
- Gao, L., Madaan, A., Zhou, S., Alon, U., Liu, P., Yang, Y., Callan, J., & Neubig, G. (2023). [PAL: Program-aided Language Models](https://proceedings.mlr.press/v202/gao23f.html). ICML 2023, PMLR 202:10764–10799.
- Gasse, M., Chételat, D., Ferroni, N., Charlin, L., & Lodi, A. (2019). [Exact Combinatorial Optimization with Graph Convolutional Neural Networks](https://proceedings.neurips.cc/paper/2019/hash/d14c2267d848abeb81fd590f371d39bd-Abstract.html). NeurIPS 32.
- Gregor, K., & LeCun, Y. (2010). [Learning Fast Approximations of Sparse Coding](https://icml.cc/2010/papers/449.pdf). ICML 2010:399–406.
- Greydanus, S., Dzamba, M., & Yosinski, J. (2019). [Hamiltonian Neural Networks](https://papers.nips.cc/paper_files/paper/2019/hash/26cd8ecadce0d4efd6cc8a8725cbd1f8-Abstract.html). NeurIPS 2019, Advances in Neural Information Processing Systems 32.
- Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). [Why do tree-based models still outperform deep learning on typical tabular data?](https://papers.nips.cc/paper_files/paper/2022/hash/0378c7692da36807bdec87ab043cdadc-Abstract.html). NeurIPS 2022, Datasets and Benchmarks Track.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html). ICML 2017, PMLR 70:1321–1330.
- Gururangan, S., Marasović, A., Swayamdipta, S., Lo, K., Beltagy, I., Downey, D., & Smith, N. A. (2020). [Don’t Stop Pretraining: Adapt Language Models to Domains and Tasks](https://aclanthology.org/2020.acl-main.740/). ACL 2020:8342–8360.
- He, K., Girshick, R., & Dollár, P. (2019). [Rethinking ImageNet Pre-Training](https://openaccess.thecvf.com/content_ICCV_2019/html/He_Rethinking_ImageNet_Pre-Training_ICCV_2019_paper.html). ICCV 2019:4918–4927.
- He, Y., Zeng, S., Hu, Y., Yang, R., Zhang, T., & Zhao, H. (2025). [MergeBench: A Benchmark for Merging Domain-Specialized LLMs](https://proceedings.neurips.cc/paper_files/paper/2025/hash/91f7f71cb04699f387dc863da42a1fe3-Abstract-Datasets_and_Benchmarks_Track.html). NeurIPS 2025, Datasets and Benchmarks Track.
- Hollmann, N., Müller, S., Purucker, L., Krishnakumar, A., Körfer, M., Hoo, S. B., Schirrmeister, R. T., & Hutter, F. (2025). [Accurate predictions on small data with a tabular foundation model](https://www.nature.com/articles/s41586-024-08328-6). Nature 637:319–326, 2025.
- Houlsby, N., Giurgiu, A., Jastrzebski, S., Morrone, B., De Laroussilhe, Q., Gesmundo, A., Attariyan, M., & Gelly, S. (2019). [Parameter-Efficient Transfer Learning for NLP](https://proceedings.mlr.press/v97/houlsby19a.html). ICML 2019, PMLR 97:2790–2799.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). [LoRA: Low-Rank Adaptation of Large Language Models](https://www.microsoft.com/en-us/research/publication/lora-low-rank-adaptation-of-large-language-models/). ICLR 2022. The authors first released the preprint in 2021.
- Ilharco, G., Ribeiro, M. T., Wortsman, M., Gururangan, S., Schmidt, L., Hajishirzi, H., & Farhadi, A. (2023). [Editing Models with Task Arithmetic](https://arxiv.org/abs/2212.04089). ICLR 2023.
- Johannink, T., Bahl, S., Nair, A., Luo, J., Kumar, A., Loskyll, M., Ojea, J. A., Solowjow, E., & Levine, S. (2019). [Residual Reinforcement Learning for Robot Control](https://arxiv.org/abs/1812.03201). ICRA 2019:6023–6029.
- Kennedy, M. C., & O'Hagan, A. (2000). [Predicting the output from a complex computer code when fast approximations are available](https://academic.oup.com/biomet/article-abstract/87/1/1/221217). Biometrika, 87(1), 1–13.
- Kennedy, M. C., & O'Hagan, A. (2001). [Bayesian calibration of computer models](https://doi.org/10.1111/1467-9868.00294). Journal of the Royal Statistical Society: Series B, 63(3), 425–464 (with discussion).
- Kochkov, D., Smith, J. A., Alieva, A., Wang, Q., Brenner, M. P., & Hoyer, S. (2021). [Machine learning–accelerated computational fluid dynamics](https://pmc.ncbi.nlm.nih.gov/articles/PMC8166023/). Proceedings of the National Academy of Sciences, 118(21), e2101784118.
- Kochkov, D., Yuval, J., Langmore, I., Norgaard, P., Smith, J., Mooers, G., Klöwer, M., Lottes, J., Rasp, S., Düben, P., Hatfield, S., Battaglia, P., Sanchez-Gonzalez, A., Willson, M., Brenner, M. P., & Hoyer, S. (2024). [Neural general circulation models for weather and climate](https://www.nature.com/articles/s41586-024-07744-y). Nature, 632, 1060–1066.
- Kool, W., van Hoof, H., & Welling, M. (2019). [Attention, Learn to Solve Routing Problems!](https://arxiv.org/abs/1803.08475). ICLR 2019. Conference manuscript, arXiv:1803.08475v3.
- Kuleshov, V., Fenner, N., & Ermon, S. (2018). [Accurate Uncertainties for Deep Learning Using Calibrated Regression](https://proceedings.mlr.press/v80/kuleshov18a.html). ICML 2018, PMLR 80:2796–2804.
- Kumar, A., Raghunathan, A., Jones, R., Ma, T., & Liang, P. (2022). [Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution](https://arxiv.org/abs/2202.10054). ICLR 2022.
- Lee, Y., Chen, A. S., Tajwar, F., Kumar, A., Yao, H., Liang, P., & Finn, C. (2023). [Surgical Fine-Tuning Improves Adaptation to Distribution Shifts](https://arxiv.org/abs/2210.11466v3). ICLR 2023. Final author version, v3.
- Lester, B., Al-Rfou, R., & Constant, N. (2021). [The Power of Scale for Parameter-Efficient Prompt Tuning](https://aclanthology.org/2021.emnlp-main.243/). EMNLP 2021:3045–3059.
- Li, Y., Chen, P. Y., Du, T., & Matusik, W. (2023). [Learning Preconditioners for Conjugate Gradient PDE Solvers](https://proceedings.mlr.press/v202/li23e.html). ICML 2023, PMLR 202:19425–19439.
- Li, Z., Kovachki, N., Azizzadenesheli, K., Liu, B., Bhattacharya, K., Stuart, A., & Anandkumar, A. (2021). [Fourier Neural Operator for Parametric Partial Differential Equations](https://arxiv.org/abs/2010.08895). ICLR 2021. Public conference manuscript.
- Lu, L., Jin, P., Pang, G., Zhang, Z., & Karniadakis, G. E. (2021). [Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators](https://www.nature.com/articles/s42256-021-00302-5). Nature Machine Intelligence, 3, 218–229.
- Mardani, M., Brenowitz, N., Cohen, Y., Pathak, J., Chen, C.-Y., Liu, C.-C., Vahdat, A., Nabian, M. A., Ge, T., Subramaniam, A., Kashinath, K., Kautz, J., & Pritchard, M. (2025). [Residual corrective diffusion modeling for km-scale atmospheric downscaling](https://www.nature.com/articles/s43247-025-02042-5). Communications Earth & Environment, 6, 124.
- McGreivy, N., & Hakim, A. (2024). [Weak baselines and reporting biases lead to overoptimism in machine learning for fluid-related partial differential equations](https://www.nature.com/articles/s42256-024-00897-5). Nature Machine Intelligence, 6, 1256–1269.
- Paulus, M. B., Zarpellon, G., Krause, A., Charlin, L., & Maddison, C. J. (2022). [Learning to Cut by Looking Ahead: Cutting Plane Selection via Imitation Learning](https://proceedings.mlr.press/v162/paulus22a.html). ICML 2022, PMLR 162:17584–17600.
- Peherstorfer, B., Willcox, K., & Gunzburger, M. (2016). [Optimal Model Management for Multifidelity Monte Carlo Estimation](https://epubs.siam.org/doi/10.1137/15M1046472). SIAM Journal on Scientific Computing, 38(5), A3163–A3194.
- Perdikaris, P., Raissi, M., Damianou, A., Lawrence, N. D., & Karniadakis, G. E. (2017). [Nonlinear information fusion algorithms for data-efficient multi-fidelity modelling](https://pmc.ncbi.nlm.nih.gov/articles/PMC5332612/). Proceedings of the Royal Society A, 473(2198), 20160751.
- Psichogios, D. C., & Ungar, L. H. (1992). [A hybrid neural network-first principles approach to process modeling](https://aiche.onlinelibrary.wiley.com/doi/10.1002/aic.690381003). AIChE Journal, 38(10), 1499–1511.
- Qu, J., Holzmüller, D., Varoquaux, G., & Le Morvan, M. (2025). [TabICL: A Tabular Foundation Model for In-Context Learning on Large Data](https://proceedings.mlr.press/v267/qu25d.html). ICML 2025, PMLR 267:50817–50847.
- Qu, J., Holzmüller, D., Varoquaux, G., & Le Morvan, M. (2026). [TabICLv2: A Better, Faster, Scalable, and Open Tabular Foundation Model](https://proceedings.mlr.press/v306/qu26a.html). ICML 2026, PMLR 306:102477–102555.
- Rackauckas, C., Ma, Y., Martensen, J., Warner, C., Zubov, K., Supekar, R., Skinner, D., Ramadhan, A., & Edelman, A. (2020). [Universal Differential Equations for Scientific Machine Learning](https://arxiv.org/abs/2001.04385v4). arXiv:2001.04385. First posted in 2020. Cited version v4, November 2, 2021.
- Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., & Sutskever, I. (2021). [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html). ICML 2021, PMLR 139:8748–8763.
- Romera-Paredes, B., Barekatain, M., Novikov, A., et al. (2024). [Mathematical discoveries from program search with large language models](https://www.nature.com/articles/s41586-023-06924-6). Nature 625:468–475 (2024). Published online December 14, 2023.
- Rudikov, A., Fanaskov, V., Muravleva, E., Laevsky, Y. M., & Oseledets, I. (2024). [Neural operators meet conjugate gradients: The FCG-NO method for efficient PDE solving](https://proceedings.mlr.press/v235/rudikov24a.html). ICML 2024, PMLR 235:42766–42782.
- Ryu, E. K., Liu, J., Wang, S., Chen, X., Wang, Z., & Yin, W. (2019). [Plug-and-Play Methods Provably Converge with Properly Trained Denoisers](https://proceedings.mlr.press/v97/ryu19a.html). ICML 2019, PMLR 97:5546–5557.
- Sambharya, R., & Stellato, B. (2024). [Learning Algorithm Hyperparameters for Fast Parametric Convex Optimization](https://arxiv.org/abs/2411.15717). arXiv:2411.15717, 2024.
- Sambharya, R., Hall, G., Amos, B., & Stellato, B. (2024). [Learning to Warm-Start Fixed-Point Optimization Algorithms](https://www.jmlr.org/papers/v25/23-1174.html). JMLR 25(166):1–46.
- Schulman, J., & Thinking Machines Lab. (2025). [LoRA Without Regret](https://thinkingmachines.ai/blog/lora/). Thinking Machines Lab: Connectionism, September 29, 2025. Original experimental report. doi:10.64434/tml.20250929.
- Sonnerat, N., Wang, P., Ktena, I., Bartunov, S., & Nair, V. (2021). [Learning a Large Neighborhood Search Algorithm for Mixed Integer Programs](https://arxiv.org/abs/2107.10201). arXiv:2107.10201. Cited version v3, May 20, 2022.
- Trinh, T. H., Wu, Y., Le, Q. V., He, H., & Luong, T. (2024). [Solving olympiad geometry without human demonstrations](https://www.nature.com/articles/s41586-023-06747-5). Nature 625:476–482 (2024). Includes the author correction of February 23, 2024.
- Wabersich, K. P., & Zeilinger, M. N. (2021). [A predictive safety filter for learning-based control of constrained nonlinear dynamical systems](https://doi.org/10.1016/j.automatica.2021.109597). Automatica 129:109597. Final author manuscript, arXiv:1812.05506v4.
- Wolpert, D. H. (1992). [Stacked generalization](https://doi.org/10.1016/S0893-6080(05)80023-1). Neural Networks 5(2):241–259.
- Wortsman, M., Ilharco, G., Gadre, S. Y., Roelofs, R., Gontijo-Lopes, R., Morcos, A. S., Namkoong, H., Farhadi, A., Carmon, Y., Kornblith, S., & Schmidt, L. (2022). [Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time](https://proceedings.mlr.press/v162/wortsman22a.html). ICML 2022, PMLR 162:23965–23998.
- Xu, L., Hutter, F., Hoos, H. H., & Leyton-Brown, K. (2008). [SATzilla: Portfolio-based Algorithm Selection for SAT](https://doi.org/10.1613/jair.2490). Journal of Artificial Intelligence Research 32:565–606.
- Yadav, P., Tam, D., Choshen, L., Raffel, C., & Bansal, M. (2023). [TIES-Merging: Resolving Interference When Merging Models](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1644c9af28ab7916874f6fd6228a9bcf-Abstract-Conference.html). NeurIPS 2023.
- Yang, Z., Li, Z., Lyu, K., Li, Y., Du, T., & Liu, L. (2025). [Learning Sparse Approximate Inverse Preconditioners for Conjugate Gradient Solvers on GPUs](https://arxiv.org/abs/2510.27517). NeurIPS 2025.
- Ye, H., Wang, J., Cao, Z., Berto, F., Hua, C., Kim, H., Park, J., & Song, G. (2024). [ReEvo: Large Language Models as Hyper-Heuristics with Reflective Evolution](https://proceedings.neurips.cc/paper_files/paper/2024/hash/4ced59d480e07d290b6f29fc8798f195-Abstract.html). NeurIPS 37 (2024).
- Yin, Y., Le Guen, V., Dona, J., de Bézenac, E., Ayed, I., Thome, N., & Gallinari, P. (2021). [Augmenting Physical Models with Deep Networks for Complex Dynamics Forecasting](https://arxiv.org/abs/2010.04456). ICLR 2021. Extended version in Journal of Statistical Mechanics: Theory and Experiment (2021), 124012.
- Yosinski, J., Clune, J., Bengio, Y., & Lipson, H. (2014). [How transferable are features in deep neural networks?](https://proceedings.neurips.cc/paper_files/paper/2014/hash/532a2f85b6977104bc93f8580abbb330-Abstract.html). NIPS 2014.
- Yu, L., Yu, B., Yu, H., Huang, F., & Li, Y. (2024). [Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch](https://proceedings.mlr.press/v235/yu24p.html). ICML 2024, PMLR 235:57755–57775.
