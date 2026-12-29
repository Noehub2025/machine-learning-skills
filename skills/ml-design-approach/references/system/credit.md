# Where feedback fails and what to change

Chapter XI · [§§1–4](learning.md) · [§§5–8](feedback.md) · [§§9–12](updates.md) · §§13–16

## 13. Match learning feedback to real interfaces, paths, and times

**Which outputs and conditions enter each loss? What data must be refreshed after an update, and which component changes can the feedback support?**

### 13.1 Link outcomes to their paths and producing versions

Link final feedback to the request, inputs, candidates, models or settings, tool state, and postprocessing that produced the output. If selection, repair, or execution changed it, retain those relationships so it is clear which result received the judgment.

| Training material | Correspondence to preserve | Use in learning |
|---|---|---|
| **Intermediate labels and final outcomes** | Same entity, time, granularity, and label interpretation | Establishes which common variables the signals can constrain |
| **Upstream predictions and downstream feedback** | Upstream version, input source, prediction, and how the consumer read it | Identifies errors and representations to which the consumer must adapt |
| **Candidates and comparisons** | Generation conditions, comparison set, and score or preference source | Defines the scope of ranking, filtering, or preference learning |
| **Trajectories and terminal returns** | States, visible information, actions or calls, observations, behavior policy, and actual sampling, truncation, and filtering | Links results to executed paths and their behavior distribution |
| **Solver outputs and task costs** | Instance parameters, constraints, stopping status, and evidence of realized cost | Separates input errors, incomplete solving, and actual decision loss |
| **Teacher, verifier, or surrogate feedback** | Information visible at evaluation, source, version, and coverage | Preserves what the signal can establish and where it can be reused |

Select records according to the feedback mechanism. Probability ratios, policy gradients, or particular off-policy methods may require action probabilities, log probabilities, or evidence that reconstructs the behavior distribution. Preserve enough to explain an update and determine what remains valid when a dependency changes.

### 13.2 Give downstream training inputs representative of actual use

Independent downstream learning may consume reference intermediate values. Sequential learning may use predictions of a trained producer, and joint learning sees changing producer outputs. Record the choice and its relationship to deployment.

When constructing offline downstream data, check whether the producer fitted the same records and gave unrealistically good outputs. Use records excluded from its fit, predictions under appropriate splits, or independent data representative of actual conditions. Cross-fitting is one option. [Chapter IX, Section 7.6](../models/hybrids.md#76-construct-residuals-under-the-conditions-of-future-prediction) explains the construction for residual data. Validation and data preparation establish entity, time, and dependence restrictions.

Also check what the split removes. A legitimate source of evidence at prediction can be absent from every training case. Check whether the downstream learner sees that source succeed and fail. If necessary, supply independent examples under the permitted conditions. If none are available, keep a comparison that does not depend on learning when to trust that source.

Stacking requires second-level inputs representative of the base models' behavior on records excluded from the corresponding fits. Out-of-fold predictions use the held-out portion of each fold. An independent held-out set receives predictions from models built on other data. A frozen external model with known provenance can supply predictions on independent records. Include preprocessing, feature learning, model selection, and splits when checking whether the claimed out-of-sample condition covers development ([Wolpert, 1992](https://doi.org/10.1016/S0893-6080%2805%2980023-1)).

Once the predictions exist, labels used to train the combiner, select base models, or tune weights serve learning or selection. Adoption of the ensemble requires independent evidence appropriate to that history. Validation determines the specific holdout, cross-fitting, and comparison arrangements.

These constructions expose the consumer to representative errors and information. The final upstream producer may be trained on more data or come from a different version. Verify that output scale, quality, and distribution still match downstream training. In a jointly differentiable system, use the actual learning graph to trace such dependencies.

Refitting final base models, averaging fold-specific models, or replacing one predictor can alter the combiner's inputs. Specify deployed versions, how each prediction is formed, and whether to regenerate combiner data or readapt its parameters. Count extra inference, storage, and maintenance if several fold models remain in service.

True intermediate values remain useful supervision and diagnostic references. They can distinguish upstream error, downstream capability, and interface loss. Adoption also needs complete results on real predicted inputs.

### 13.3 Distinguish reference histories from states entered by the system

For sequences, tool chains, and interactive policies, earlier choices affect later inputs. Feedback on a reference history covers the associated path. The system's own outputs can lead to other states. Specify what supervision or return is available on each state distribution.

If current execution is permitted and experts or another reliable mechanism can assess visited states, obtain feedback there for the relevant learner. Dataset Aggregation (DAgger) obtains expert labels on states encountered during policy rollouts and aggregates the resulting data across iterations ([Ross et al., 2011](https://proceedings.mlr.press/v15/ross11a.html)). Chapters V and VI establish authorized interactions and acquisition opportunities.

To improve an intermediate component, record the upstream errors and recovery states it actually receives. Successful paths alone provide a different scope of evidence from states reached under the current system.

True histories or extra measurements at training time can strengthen supervision. In deployment the current model must produce the required inputs and states from available information. Define both interfaces to establish how the learned capability transfers.

### 13.4 Identify which paths can receive feedback

Retained candidates, executed actions, and completed tool calls often have richer feedback. Truncated candidates, unchosen actions, timeouts, and paths without an outcome can lack comparable evidence. Record visibility and reasons for missingness so that objectives match what can actually be evaluated.

Retaining only successful solves, passing outputs, or chosen trajectories changes the training population. Such data can support imitation of successes. Determine how the system handles conditions they omit. Candidate expansion, permitted exploration, further annotation, or actual computation can supply targeted evidence.

For policy learning from historical logs, use [Chapter V](../data/supervision.md)'s action-selection mechanism, support, and outcome-identification conditions. Changes in credit assignment, loss weights, or model strength do not extend those conditions. Identify the additional observations or mechanisms required for broader comparison.

### 13.5 Refresh caches, teachers, and surrogates when their dependencies change

Candidate pools, hard negatives, index representations, pseudolabels, local losses, reward models, and trajectories depend on the components that produced them. Distinguish changes that invalidate content, changes that alter the weight it deserves, and content still suitable for reuse.

After a producer update, old candidates may omit current competitors. After a consumer update, old scores for upstream outputs may miss their new utility. Scores from different evaluator versions may need separate interpretations. Schedule stage snapshots, data refreshes, and rescoring according to these dependencies.

Caches reduce calls and solve costs. Refreshes bring feedback closer to the region the system actually visits. Choose from the rate of change, feedback cost, and observed mismatch.

### 13.6 Align information used for learning with deployment visibility

Real consequences, hindsight optima, teacher-only observations, and complete offline solves may construct targets or supervise a component. Identify their training role and the distinct inputs available to the deployed model.

When a value serves both as a label and a downstream input, check whether deployment has inadvertently been given what it must predict. Candidate selection, prompt optimization, surrogate fitting, and model selection also consume labels or other feedback. Give validation the actual data-use relationships so adoption evidence matches them.

Interpret delayed feedback against the request, visible inputs, and versions present when the action occurred. Newly available facts may improve future behavior. Historical prediction conditions must reflect what was known then.

### 13.7 Preserve complete outcomes and local supervision as distinct evidence

Success supplies task evidence for a trajectory and its result. Independent truth of an intermediate estimate, rule compliance at a step, or value of an action in different conditions requires evidence appropriate to the claim.

For finer attribution, change one component under comparable conditions, substitute an intermediate result, compare choices at the same state, or obtain local feedback. Recomputable paths and actions that change an external state require different ways to obtain credible comparisons.

These findings indicate where terminal returns should act, where process supervision is worth obtaining, and when to retain a fixed capability. The corresponding professional methods establish causal interpretation, comparison procedures, and statistical support.

## 14. Account for feedback cost, approximation error, and stability

**Does the additional value of final feedback justify the cost of obtaining and transmitting it? Which approximations can still guide learning, and how can update conditions remain interpretable?**

### 14.1 Count the complete cost of an informative update

Include constructing intermediate outputs, forward solving, backward or perturbed solves, candidate sampling, tool execution, human or model assessment, and storage and refreshes of trajectories, representations, and indices. A small set of trainable parameters can still require a long forward or backward path.

Separate per-call cost, total feedback count, training latency, storage, and peak resources. Differentiation can require saved intermediate state, black-box methods may need more full executions, and joint training can require several components to be available simultaneously. Estimate with actual interfaces and obtain representative measurements near a budget limit.

To lower cost, compare reusing solutions, caching feasible candidates, establishing independent components first, connecting only consequential components, or using a cheaper surrogate for some updates. For each simplification identify the savings and the change in learning conditions.

### 14.2 Invest where feedback can distinguish the changes of interest

Granularity, noise, delay, and coverage determine the distinctions a signal supports. Binary checks can give a clear acceptance decision. Comparable scores can order candidates. An error location or constraint residual can narrow a revision. Obtain finer feedback where it could resolve a current discrepancy.

If many changes to one component receive similar returns, check whether candidates differ consequentially, evaluation is too coarse, a later operation removes their differences, or the component is not limiting. Then decide whether to increase evaluation precision, change the objective interface, or keep the component fixed.

For costly feedback, direct supervision can sustain basic capability while task feedback targets parts requiring final sensitivity. [Chapter VI](../data/allocation.md) allocates samples and calls. Identify the intended change for each signal here.

### 14.3 Keep approximate feedback within the region actually visited

Continuous relaxations, finite unrolling, local decision losses, learned evaluators, and candidate caches each cover a particular object or range. Record the inputs, parameter regions, candidates, and states the current update visits and assess whether the approximation still applies.

When surrogate loss falls while real solver or execution quality stalls, inspect coverage, objective interpretation, preprocessing and postprocessing, and evaluator changes. Obtain true evaluations, extend the approximation, reduce its influence, or use a route closer to the actual procedure.

Repeated optimization against one approximate evaluator can affect its reliability on winning outputs. In a synthetic reward-model setting, [Gao et al. (2023)](https://proceedings.mlr.press/v202/gao23h.html) studied overoptimization under reinforcement learning and best-of-$n$ selection. Consider optimization intensity together with evaluator error. Preserve more independent task evidence and the ability to check deployed outputs.

### 14.4 Define learning behavior for incomplete, infeasible, and exceptional outcomes

A solver can return an incumbent feasible solution, time out, prove infeasibility, or encounter numerical difficulties. A tool can return partial output, failure, or missing information. A verifier can assess only some requirements. Retain the cause and usable content of each status.

Task meaning determines how a return enters the loss. Execution failure may have a defined cost, an incomplete solve can yield a scorable incumbent, and missing information can indicate that evidence must be obtained. Distinguish an uncomputable objective from an observed poor outcome.

If only completed instances receive feedback, state the resulting coverage. For frequent incomplete execution, compare changes to solver budget, objective, feedback, or runtime structure and locate the part capable of improving the outcome.

### 14.5 Distinguish optimization difficulty, objective conflict, and interface mismatch

Noise, long dependencies, approximate solve accuracy, or simultaneous updates can destabilize learning. Final and intermediate requirements may entail a genuine tradeoff. Wrong labels, scales, or entity matches indicate evidence or interface errors. Use the records to distinguish causes that would change design.

A better feedback estimate, staging, or local update can address optimization difficulty. A real tradeoff requires priorities and tolerable degradation. An interface problem requires corrected meanings, versions, or inputs.

When feedback cannot distinguish alternatives, retain supported capabilities and identify the final evidence still needed. More variables or training rounds should address a concrete remaining limitation.

### 14.6 Judge net benefit under deployed conditions and maintenance arrangements

A stronger teacher, more accurate solver, wider candidate set, or extra data can supply training supervision. The deployed model, selection rules, search budget, checks, and recovery determine the delivered result. Assess how the learning target relates to that route.

Task-oriented learning can improve the fit between components and increase dependence on a consumer version, weights, candidates, or evaluator. For reusable intermediate quantities, provide these maintenance conditions alongside independent quality.

Comparisons of independent ensembles and stacking should include fitting and refreshing base models, constructing second-level data, training the combiner, every prediction dependency, feature and model loading, compatible versions, monitoring, and failure handling. Parallel calls can reduce waiting time while consuming comparable total compute and capacity. AutoGluon's deployment guidance discusses inference-time limits, smaller ensembles, refitting bagged fold models, and distillation as accuracy–cost choices ([AutoGluon Developers, 2026](https://auto.gluon.ai/stable/tutorials/tabular/tabular-indepth.html)).

In competitions prioritizing maximum quality, rules and budget may justify earlier ensemble trials. For long-term deployment, assess actual service conditions. Batch jobs with ample compute, costly critical errors, or base predictions already produced for other uses can also favor a combination. Tie each condition to a concrete gain or lower incremental cost.

If a strong ensemble mainly supplies training evidence, use it as a teacher for one deployable model. Distillation can transfer part of an ensemble's capability to a cheaper student ([Hinton et al., 2015](https://arxiv.org/abs/1503.02531)). [Chapter VII, Section 9.3](../data/transfer.md#93-choose-hard-outputs-soft-references-and-coverage-of-plausible-solutions) covers temperature and losses. Separate the teacher ensemble's gain, the portion retained by the student, and additional training cost. Chapters VII and IX describe teacher, student, and reuse roles. Specify how teacher outputs enter learning here.

Adopt a route when measured final gains justify the new feedback and maintenance costs. If tighter coupling adds little, keep independent training, a narrower update, or a completed earlier stage that supports delivery.

## 15. Revise objectives, feedback paths, or update scope in response to findings

**Which change to learning follows from the complete and intermediate results? Does the evidence justify refining the current method, reconnecting feedback, or revisiting the solution procedure?**

### 15.1 Identify the discrepancy each candidate is intended to improve

When comparing independent and joint learning, identify whether the proposed difference is task sensitivity, downstream adaptation, shared representation, or access to more feedback. When opening a frozen part, identify the errors its new degrees of freedom should change. For competing mechanisms, identify the quantities they approximate and their costs.

Candidates can share a deployed structure or require limited structural change to support feedback. Record structural and learning differences separately to interpret gains. An adequately developed independent-learning system can provide a meaningful reference.

Compare final task quality, mandatory intermediate quality, complete cost, and necessary runtime properties for adoption.

### 15.2 Use limited substitutions to locate where feedback can help

With the solution structure fixed, vary whether loss reaches the producer, whether a component can update, whether an intermediate objective remains strong, or which source supplies feedback. Specify the variable changed and conditions held fixed in each comparison.

True intermediate quantities, high-quality reference solutions, or a stronger teacher can diagnose downstream potential. Deployed components with actual visibility provide adoption evidence. Together the results can locate a limitation in the producer, consumer, interface, or feedback.

Inspect the actual path after learning. New candidates, different actions, extra tool calls, or changed repair work can turn a local improvement into a new system cost. Include these changes in the interpretation.

### 15.3 Map findings to learning decisions that can change

| Finding | Inspect first | Possible change |
|---|---|---|
| **Intermediate error falls, but final cost stays high** | Downstream sensitivity, task target, required statistics, and constraints | Add task feedback, revise the intermediate objective, or redefine the interface |
| **The consumer performs well on true values but poorly on predictions** | Downstream training inputs, error range, and versions | Train on the real interface or preserve more intermediate information |
| **Final loss cannot reach the producer that needs to change** | Derivatives, hard selections, external calls, and gradient stops | Preserve input gradients or use a surrogate, sampling, or black-box feedback |
| **A fixed component deteriorates on new producer outputs** | Input distribution, referents, runtime state, and supported range | Restrict producer changes, add local adaptation, or open the relevant component |
| **Final performance improves but intermediate meaning or calibration deteriorates** | Independent consumers, supervision, bypasses, and co-adapted encodings | Retain intermediate objectives or constraints, or separate factual and task-specific outputs |
| **A role changes even after its loss is disabled** | Shared parameters, adapters, and runtime state | Isolate the protected part or give it an explicit retention requirement |
| **The internal predicted objective improves but realized cost does not** | Reliance on the predictor's own estimates, scales, and reference meaning | Use real consequences or supported task evaluation and preserve semantic requirements |
| **Training succeeds on the soft interface but deployed hard choices perform poorly** | Relaxation, rounding, support, and postprocessing | Revise the approximation or include actual discrete results in learning |
| **Within-pool ranking improves but actual solutions remain poor** | Cache coverage, feasibility, and current competitors | Refresh candidates, obtain real solves, or revise the surrogate |
| **Approximate scores rise while task quality stalls** | Evaluator coverage, actual selected outputs, and optimization intensity | Refresh evidence, reduce proxy influence, or revise how adoption is judged |
| **Terminal returns give little distinction among components** | Path differences, local observations, and comparison conditions | Add process feedback, improve credit assignment, or narrow the update |
| **One quality consistently deteriorates during shared updates** | Actual preferences, scales, label quality, and sharing | Specify constraints or priorities, then compare weighting, gradient treatment, or less sharing |
| **The new task improves while an old capability deteriorates** | Retention data, teacher coverage, and allowed change | Use replay, behavioral references, parameter limits, or an independent adapter |
| **Alternating updates repeatedly invalidate the other component's inputs** | Old data, caches, evaluators, and shared parameters | Refresh interface data, change timing, or expand joint adaptation |
| **Failed or incomplete paths rarely enter learning** | Missing-feedback mechanism and state handling | Define relevant costs and obtain the permitted missing feedback |
| **More feedback and broader updates add too little** | Complete cost, remaining error, and reliability requirements | Keep narrower updates, an earlier stage, or independent learning |

These are testable explanations. If several causes could produce one finding, obtain the distinction that would change the design before expanding the model or feedback system.

### 15.4 Distinguish learning changes from changes to neighboring design decisions

This chapter determines which signals affect which parts, the task loss or approximation, and the intermediate objectives to retain.

Return unreliable supervision to [Chapter V](../data/supervision.md) and uncovered feedback opportunities on visited states to [Chapter VI](../data/allocation.md). A model that cannot represent a required quantity reopens the model selection and representation decision in [Chapter VIII](../models/families.md). Restrictions from the candidate space, information interface, or allocation of solution responsibilities belong in [Chapter X](interfaces.md) and the relevant earlier chapters.

A local gap may need only a local objective, update scope, or feedback connection. Reuse other established components and interfaces.

### 15.5 Give a preferred approach, an alternative, and conditions for concluding the decision

Explain which approach current targets, evidence, interfaces, and budgets support. For an alternative identify the limitation it would address, additional feedback or adjustable scope required, and finding that would make it preferable.

Keep competing candidates distinguishable through concrete outcomes. If final quality, intermediate requirements, and complete costs are sufficiently established, adopt the choice. Otherwise specify the comparison that resolves the remaining uncertainty and which technical decision its result would change.

## 16. Deliver the learning design and interfaces needed for implementation

**What does an implementer need to compare the learning approaches, understand why each part updates and which feedback reaches it, and preserve the required qualities and interfaces?**

### 16.1 Mark objectives and updates on the execution diagram

Use [Chapter X](interfaces.md)'s components and dependencies. Mark the source of each loss or return, the adjustable variables, the interfaces feedback crosses, and the parts kept fixed. Distinguish discrete surrogates, learned proxies, score-based selection, and stopped gradients.

Several signals can reach one component and a final cost can influence several components. Show parameter sharing and version dependencies so the true update scope and other protected uses are apparent.

For staged or alternating schedules, show what updates, which outputs each stage reads, when data are refreshed, and what remains after the stage. A local design needs only the relevant objectives, boundaries, and changes.

### 16.2 Describe each learning connection in enough detail to use it

| Design detail | Information to supply |
|---|---|
| **Objective and scope** | Final cost or intermediate quality and its unit of evaluation, whether an object, combination, trajectory, or statistical population |
| **Feedback evidence** | Sources and availability times of actual outcomes, rules, execution, preferences, teachers, and proxies |
| **Adjustable variables** | Parameters, adapters, prompts, examples, thresholds, or other settings and their sharing relationships |
| **Retained components** | Frozen weights, runtime state, reliable capabilities, interface meanings, and version conditions |
| **Feedback mechanism** | Direct derivatives, solution sensitivities, surrogates, sampled returns, candidate supervision, or black-box search |
| **Object approximated** | What relaxation, finite unrolling, local surrogate, or cache represents, and what actually runs in deployment |
| **Intermediate requirements** | Independent labels, probabilistic meaning, replaceability, consumers, and allowed changes |
| **Tradeoffs** | Meaning of weights, priorities, constraints, and allowed degradation, plus the runtime mechanisms guaranteeing per-instance properties |
| **Data and paths** | True or predicted inputs, candidate support, trajectory states, visibility at relevant times, and reasons for missing feedback |
| **Update arrangement** | Independent, staged, joint, or alternating learning, stage versions, and dependencies requiring refreshes |
| **Cost and failure** | Solving, sampling, evaluation, storage, and maintenance costs, and treatment of incomplete or exceptional results |
| **Adoption evidence** | Established facts, reasons for giving a candidate priority, measured findings, triggers for revision, and remaining gaps |

Use the details the choice requires. A component trained independently may need a short account. A route crossing several black boxes and discrete procedures requires fuller descriptions of state and feedback.

### 16.3 Preserve the version relationships between intermediate capabilities and the complete system

Link adopted model versions, prompts, objectives, evaluators, candidate sources, and solve conditions. After task-oriented learning, specify whether the intermediate quantity still supports independent use, whether its existing consumers can still read it, and what evidence a replacement consumer would need.

Earlier stages or narrower updates that worked can remain conditional alternatives. When information, computation, or execution structure changes, revisit affected objectives and interfaces and continue to reuse established capabilities that still apply.

### 16.4 State what the learning design has established

For an adoptable design, provide evidence on final quality, intermediate requirements, and costs. For a preferred trial, provide a runnable feedback mechanism and the question it must resolve. For a decision limited by missing facts, identify what must be obtained and which learning connection it would change.

The completed design should answer **why each part learns, what evidence it uses, and how final cost influences it. Which parameters, capabilities, and intermediate meanings are preserved? Which approximations and data support the feedback, and what finding would favor a different learning arrangement?**

## References

- Agrawal, A., Amos, B., Barratt, S., Boyd, S., Diamond, S., & Kolter, J. Z. (2019). [Differentiable Convex Optimization Layers](https://proceedings.neurips.cc/paper_files/paper/2019/hash/9ce3c52fc54362e22053399d3181c638-Abstract.html). NeurIPS 32, pp. 9558–9570.
- Agrawal, L. A., Tan, S., Soylu, D., Ziems, N., Khare, R., Opsahl-Ong, K., Singhvi, A., Shandilya, H., Ryan, M. J., Jiang, M., Potts, C., Sen, K., Dimakis, A., Stoica, I., Klein, D., Zaharia, M., & Khattab, O. (2026). [GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0e9e708b6f48e14fd0ac29e167413f76-Abstract-Conference.html). ICLR 2026.
- Amos, B., & Kolter, J. Z. (2017). [OptNet: Differentiable Optimization as a Layer in Neural Networks](https://proceedings.mlr.press/v70/amos17a.html). ICML 2017, PMLR 70:136–145.
- AutoGluon Developers (2026). [AutoGluon Tabular — In Depth](https://auto.gluon.ai/stable/tutorials/tabular/tabular-indepth.html). AutoGluon 1.6.1 official documentation, accessed 2026-12-01.
- Berthet, Q., Blondel, M., Teboul, O., Cuturi, M., Vert, J.-P., & Bach, F. (2020). [Learning with Differentiable Perturbed Optimizers](https://proceedings.neurips.cc/paper_files/paper/2020/file/6bb56208f672af0dd65451f869fedfd9-Paper.pdf). NeurIPS 33, 2020. The official abstract page has the spelling “Pertubed”.
- Blondel, M., Martins, A. F. T., & Niculae, V. (2020). [Learning with Fenchel-Young Losses](https://www.jmlr.org/papers/v21/19-021.html). JMLR 21(35):1–69, 2020.
- Blondel, M., Berthet, Q., Cuturi, M., Frostig, R., Hoyer, S., Llinares-Lopez, F., Pedregosa, F., & Vert, J.-P. (2022). [Efficient and Modular Implicit Differentiation](https://proceedings.neurips.cc/paper_files/paper/2022/hash/228b9279ecf9bbafe582406850c57115-Abstract.html). NeurIPS 35, 2022. DOI 10.52202/068431-0378.
- Chen, Z., Badrinarayanan, V., Lee, C.-Y., & Rabinovich, A. (2018). [GradNorm: Gradient Normalization for Adaptive Loss Balancing in Deep Multitask Networks](https://proceedings.mlr.press/v80/chen18a.html). ICML 2018, PMLR 80:794–803.
- Cotter, A., Jiang, H., & Sridharan, K. (2019). [Two-Player Games for Efficient Non-Convex Constrained Optimization](https://proceedings.mlr.press/v98/cotter19a.html). ALT 2019, PMLR 98:300–332.
- DeepSeek-AI, Guo, D., Yang, D., et al. (2025). [DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning](https://www.nature.com/articles/s41586-025-09422-z). Nature 645:633–638 (2025). Author manuscript arXiv:2501.12948.
- Domke, J. (2012). [Generic Methods for Optimization-Based Modeling](https://proceedings.mlr.press/v22/domke12.html). AISTATS 2012, PMLR 22:318–326.
- Donti, P., Amos, B., & Kolter, J. Z. (2017). [Task-based End-to-end Model Learning in Stochastic Optimization](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3fc2c60b5782f641f76bcefc39fb2392-Abstract.html). NeurIPS 30, 2017.
- Elmachtoub, A. N., & Grigas, P. (2022). [Smart “Predict, then Optimize”](https://arxiv.org/abs/1710.08005). Management Science 68(1):9–26, 2022. Author manuscript v5, 2020-11-19. DOI 10.1287/mnsc.2020.3922.
- Franceschi, L., Frasconi, P., Salzo, S., Grazzi, R., & Pontil, M. (2018). [Bilevel Programming for Hyperparameter Optimization and Meta-Learning](https://proceedings.mlr.press/v80/franceschi18a.html). ICML 2018, PMLR 80:1568–1577.
- Gao, L., Schulman, J., & Hilton, J. (2023). [Scaling Laws for Reward Model Overoptimization](https://proceedings.mlr.press/v202/gao23h.html). ICML 2023, PMLR 202:10835–10866.
- Gneiting, T., & Raftery, A. E. (2007). [Strictly Proper Scoring Rules, Prediction, and Estimation](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf). Journal of the American Statistical Association 102(477):359–378, 2007. Author archive.
- Gulcehre, C., Le Paine, T., Srinivasan, S., Konyushkova, K., Weerts, L., Sharma, A., Siddhant, A., Ahern, A., Wang, M., Gu, C., Macherey, W., Doucet, A., Firat, O., & de Freitas, N. (2023). [Reinforced Self-Training (ReST) for Language Modeling](https://arxiv.org/abs/2308.08998). Author preprint arXiv:2308.08998.
- Hinton, G., Vinyals, O., & Dean, J. (2015). [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531). Author manuscript arXiv:1503.02531v1, 2015-03-09. The paper page lists the NIPS 2014 Deep Learning Workshop.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). ICLR 2022. Author manuscript arXiv:2106.09685v2, 2021-10-16.
- Izacard, G., Lewis, P., Lomeli, M., Hosseini, L., Petroni, F., Schick, T., Dwivedi-Yu, J., Joulin, A., Riedel, S., & Grave, E. (2023). [Atlas: Few-shot Learning with Retrieval Augmented Language Models](https://www.jmlr.org/papers/v24/23-0037.html). JMLR 24(251):1–43.
- Jang, E., Gu, S., & Poole, B. (2017). [Categorical Reparameterization with Gumbel-Softmax](https://arxiv.org/abs/1611.01144). ICLR 2017. Author manuscript v5, 2017-08-05.
- Kendall, A., Gal, Y., & Cipolla, R. (2018). [Multi-Task Learning Using Uncertainty to Weigh Losses for Scene Geometry and Semantics](https://arxiv.org/abs/1705.07115). CVPR 2018:7482–7491. Author manuscript arXiv:1705.07115v3, 2018-04-24.
- Khattab, O., Singhvi, A., Maheshwari, P., Zhang, Z., Santhanam, K., A, S. V., Haq, S., Sharma, A., Joshi, T., Moazam, H., Miller, H., Zaharia, M., & Potts, C. (2024). [DSPy: Compiling Declarative Language Model Calls into State-of-the-Art Pipelines](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f1cf02ce09757f57c3b93c0db83181e0-Abstract-Conference.html). ICLR 2024. The proceedings use the title above. The author manuscript is titled DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines.
- Kirkpatrick, J., Pascanu, R., Rabinowitz, N., et al. (2017). [Overcoming catastrophic forgetting in neural networks](https://pmc.ncbi.nlm.nih.gov/articles/PMC5380101/). PNAS 114(13):3521–3526, 2017. DOI 10.1073/pnas.1611835114.
- Koh, P. W., Nguyen, T., Tang, Y. S., Mussmann, S., Pierson, E., Kim, B., & Liang, P. (2020). [Concept Bottleneck Models](https://proceedings.mlr.press/v119/koh20a.html). ICML 2020, PMLR 119:5338–5348.
- Kool, W., van Hoof, H., & Welling, M. (2019). [Buy 4 REINFORCE Samples, Get a Baseline for Free!](https://openreview.net/pdf?id=r1lgTGL5DE). ICLR Workshop on Deep Reinforcement Learning Meets Structured Prediction.
- Kumar, A., Raghunathan, A., Jones, R., Ma, T., & Liang, P. (2022). [Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution](https://arxiv.org/abs/2202.10054). ICLR 2022. Author manuscript arXiv:2202.10054v1, 2022-02-21.
- Kumar, A., Zhuang, V., Agarwal, R., Su, Y., Co-Reyes, J. D., Singh, A., Baumli, K., Iqbal, S., Bishop, C., Roelofs, R., Zhang, L., McKinney, K., Shrivastava, D., Paduraru, C., Tucker, G., Precup, D., Behbahani, F., & Faust, A. (2025). [Training Language Models to Self-Correct via Reinforcement Learning](https://proceedings.iclr.cc/paper_files/paper/2025/hash/871ac99fdc5282d0301934d23945ebaa-Abstract-Conference.html). ICLR 2025.
- Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W.-t., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://proceedings.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html). NeurIPS 33 (2020).
- Li, Z., & Hoiem, D. (2016). [Learning without Forgetting](https://arxiv.org/abs/1606.09282). ECCV 2016.
- Lightman, H., Kosaraju, V., Burda, Y., Edwards, H., Baker, B., Lee, T., Leike, J., Schulman, J., Sutskever, I., & Cobbe, K. (2024). [Let's Verify Step by Step](https://proceedings.iclr.cc/paper_files/paper/2024/hash/aca97732e30bcf1303bc22ac3924fd16-Abstract-Conference.html). ICLR 2024.
- Liu, H., & Grigas, P. (2021). [Risk Bounds and Calibration for a Smart Predict-then-Optimize Method](https://papers.nips.cc/paper_files/paper/2021/hash/b943325cc7b7422d2871b345bf9b067f-Abstract.html). NeurIPS 34, 2021.
- Luo, X., Zhang, Y., He, Z., Wang, Z., Zhao, S., Li, D., Qiu, L. K., & Yang, Y. (2025). [Agent Lightning: Train ANY AI Agents with Reinforcement Learning](https://arxiv.org/abs/2508.03680). Author preprint arXiv:2508.03680.
- Mahinpei, A., Clark, J., Lage, I., Doshi-Velez, F., & Pan, W. (2021). [Promises and Pitfalls of Black-Box Concept Learning Models](https://arxiv.org/abs/2106.13314). Author manuscript arXiv:2106.13314v1, 2021-06-24.
- Mandi, J., Bucarey, V., Mulamba Ke Tchomba, M., & Guns, T. (2022). [Decision-Focused Learning: Through the Lens of Learning to Rank](https://proceedings.mlr.press/v162/mandi22a.html). ICML 2022, PMLR 162:14935–14947.
- Mulamba, M., Mandi, J., Diligenti, M., Lombardi, M., Bucarey, V., & Guns, T. (2021). [Contrastive Losses and Solution Caching for Predict-and-Optimize](https://ijcai.org/proceedings/2021/390). IJCAI 2021:2833–2840. DOI 10.24963/ijcai.2021/390.
- Ng, A. Y., Harada, D., & Russell, S. (1999). [Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf). ICML 1999:278–287.
- Opsahl-Ong, K., Ryan, M. J., Purtell, J., Broman, D., Potts, C., Zaharia, M., & Khattab, O. (2024). [Optimizing Instructions and Demonstrations for Multi-Stage Language Model Programs](https://aclanthology.org/2024.emnlp-main.525/). EMNLP 2024:9340–9366.
- Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C., Mishkin, P., Zhang, C., Agarwal, S., Slama, K., Ray, A., Schulman, J., Hilton, J., Kelton, F., Miller, L., Simens, M., Askell, A., Welinder, P., Christiano, P. F., Leike, J., & Lowe, R. (2022). [Training language models to follow instructions with human feedback](https://proceedings.neurips.cc/paper_files/paper/2022/hash/b1efde53be364a73914f58805a001731-Abstract.html). NeurIPS 35:27730–27744.
- PyTorch Developers (2026). [Autograd mechanics](https://docs.pytorch.org/docs/2.15/notes/autograd.html). PyTorch 2.15 official documentation, accessed 2026-12-01.
- Rafailov, R., Sharma, A., Mitchell, E., Manning, C. D., Ermon, S., & Finn, C. (2023). [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html). NeurIPS 36:53728–53741.
- Ross, S., Gordon, G., & Bagnell, D. (2011). [A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning](https://proceedings.mlr.press/v15/ross11a.html). AISTATS 2011, PMLR 15:627–635.
- Salimans, T., Ho, J., Chen, X., Sidor, S., & Sutskever, I. (2017). [Evolution Strategies as a Scalable Alternative to Reinforcement Learning](https://arxiv.org/abs/1703.03864). Author manuscript arXiv:1703.03864v2, 2017-09-07.
- Sener, O., & Koltun, V. (2018). [Multi-Task Learning as Multi-Objective Optimization](https://proceedings.neurips.cc/paper/2018/hash/432aca3a1e345e339f35a30c8f65edce-Abstract.html). NeurIPS 31, 2018.
- Shah, S., Wang, K., Wilder, B., Perrault, A., & Tambe, M. (2022). [Decision-Focused Learning without Differentiable Optimization: Learning Locally Optimized Decision Losses](https://proceedings.neurips.cc/paper_files/paper/2022/file/0904c7edde20d7134a77fc7f9cd86ea2-Paper-Conference.pdf). NeurIPS 35, 2022. The title follows the published paper. The abstract page says “without Decision-Making”.
- Shi, W., Min, S., Yasunaga, M., Seo, M., James, R., Lewis, M., Zettlemoyer, L., & Yih, W.-t. (2024). [REPLUG: Retrieval-Augmented Black-Box Language Models](https://aclanthology.org/2024.naacl-long.463/). NAACL 2024:8371–8384.
- Sutton, R. S., McAllester, D. A., Singh, S. P., & Mansour, Y. (1999). [Policy Gradient Methods for Reinforcement Learning with Function Approximation](https://papers.nips.cc/paper_files/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html). NeurIPS 12, 1999 conference. Proceedings published 2000.
- Swaminathan, A., & Joachims, T. (2015). [Counterfactual Risk Minimization: Learning from Logged Bandit Feedback](https://proceedings.mlr.press/v37/swaminathan15.html). ICML 2015, PMLR 37:814–823.
- van der Laan, M. J., Polley, E. C., & Hubbard, A. E. (2007). [Super Learner](https://biostats.bepress.com/ucbbiostat/paper222/). UCB Biostatistics Working Paper Series, Working Paper 222, July 2007.
- Vlastelica, M., Paulus, A., Musil, V., Martius, G., & Rolínek, M. (2020). [Differentiation of Blackbox Combinatorial Solvers](https://arxiv.org/abs/1912.02175). ICLR 2020. Author manuscript v2, 2020-02-16.
- Wilder, B., Dilkina, B., & Tambe, M. (2019). [Melding the Data-Decisions Pipeline: Decision-Focused Learning for Combinatorial Optimization](https://cdn.aaai.org/ojs/3982/3982-13-7041-1-10-20190703.pdf). AAAI 2019, 33(1):1658–1665. DOI 10.1609/aaai.v33i01.33011658.
- Wolpert, D. H. (1992). [Stacked generalization](https://doi.org/10.1016/S0893-6080%2805%2980023-1). Neural Networks 5(2):241–259.
- XGBoost Developers (2026). [Advanced Usage of Custom Objectives](https://xgboost.readthedocs.io/en/stable/tutorials/advanced_custom_obj.html). XGBoost 3.4.2 official documentation, accessed 2026-12-01.
- Yosinski, J., Clune, J., Bengio, Y., & Lipson, H. (2014). [How transferable are features in deep neural networks?](https://proceedings.neurips.cc/paper_files/paper/2014/hash/532a2f85b6977104bc93f8580abbb330-Abstract.html). NeurIPS 27, 2014.
- Yu, T., Kumar, S., Gupta, A., Levine, S., Hausman, K., & Finn, C. (2020). [Gradient Surgery for Multi-Task Learning](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html). NeurIPS 33, 2020.
- Yuksekgonul, M., Bianchi, F., Boen, J., Liu, S., Lu, P., Huang, Z., Guestrin, C., & Zou, J. (2025). [Optimizing generative AI by backpropagating language model feedback](https://www.nature.com/articles/s41586-025-08661-4). Nature 639:609–616 (2025). Author manuscript arXiv:2406.07496.
- Zelikman, E., Wu, Y., Mu, J., & Goodman, N. (2022). [STaR: Bootstrapping Reasoning With Reasoning](https://proceedings.neurips.cc/paper_files/paper/2022/hash/639a9a172c044fbb64175b5fad42e9a5-Abstract-Conference.html). NeurIPS 35 (2022).
