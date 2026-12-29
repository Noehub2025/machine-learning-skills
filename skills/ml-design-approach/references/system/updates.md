# Objectives, update scope and training stages

Chapter XI · [§§1–4](learning.md) · [§§5–8](feedback.md) · §§9–12 · [§§13–16](credit.md)

## 9. Fix reliable components and choose where to adapt

**Which capabilities should be retained, which parameters or settings may change, and how can final feedback cross fixed components to reach those that still need to learn?**

### 9.1 Establish the reason for freezing and the range it covers

Consider fixing a rule, solver, or model when evidence supports its role over the relevant inputs, only a calling interface is available, or existing data and resources support local adaptation. Freezing can preserve capability and reduce trainable scope and version changes. What the remaining variables can express then limits final quality.

Describe reliability in concrete terms. Identify the objects, input conditions, established outputs or properties, and new conditions outside the evidence. For a fixed reference component, record its quality and limitations before deciding what an upstream producer or downstream consumer can improve.

Choose scope from the learning objective. An input-understanding gap may require adapting representations. A known calculation can remain fixed. A downstream component that underuses established features can adapt first. Each newly adjustable variable should have a way to affect an unresolved error.

### 9.2 Record trainable parameters, feedback passage, and runtime state separately

| Decision | What to specify | Effect on learning |
|---|---|---|
| **Which parameters update** | Adjustable parameters, configurations, and sharing relationships | Determines which behavior can change |
| **Whether feedback crosses a component** | Input derivatives, output scores, execution feedback, or other available mechanism | Determines how final evidence reaches earlier adjustable variables |
| **Which state remains fixed** | Normalization statistics, caches, index, execution mode, and tool version | Determines whether training and use share an effective interface |

A differentiable component with fixed parameters can propagate final loss through its inputs. Stopping gradient recording or transmission at the boundary changes the feedback path. Whether to do so depends on upstream needs. PyTorch distinguishes parameter-gradient control, modes that disable gradient recording, and module execution mode ([PyTorch Developers, 2026](https://docs.pytorch.org/docs/2.15/notes/autograd.html)).

An input–output-only component can still supply task costs, preferences, or execution checks through the black-box mechanisms above. Missing derivatives affect how evidence travels. The permitted parameters and settings determine which behaviors can change.

### 9.3 Compare fixing the producer, fixing the consumer, and opening a limited interface

Fix a producer when its representation is stable, feedback primarily serves the final readout, or an independent upstream use must be preserved. Its outputs may be reused and present a stable interface. The consumer can exploit only the information they contain. Missing granularity or distinctions warrant inspecting the interface and possible upstream adaptation.

Fix a downstream formula, solver, or reliable consumer when upstream learning can improve its inputs. Final feedback emphasizes downstream-sensitive errors while preserving the computational responsibility. Check what changes the consumer accepts, its input range for feedback, and the supervision needed for quantities with independent meaning.

Opening just the neighboring parts can permit coordination on both sides of an interface with a limited scope of change. Choose them from responsibilities, information, diagnostics, permissions, and cost. Broader updates can also force index rebuilds, new downstream training data, or refreshes of other derived artifacts.

### 9.4 Trace shared parameters to determine which roles really remain fixed

Task heads, retrieval endpoints, or agent roles can share model parameters. Removing one role's loss removes its feedback contribution, but other losses can still change the parameters it uses. Trace all sharing before claiming to preserve a role.

Options include keeping a separate frozen version, partitioning parameters, adding an independent adapter, or retaining a behavioral objective for the protected role. Separate versions favor stable reuse but add storage and serving overhead. Sharing saves resources and requires accounting for several objectives acting on the same capability.

Even unchanged weights can perform differently under a new input distribution. Record ranges, versions, and dependencies alongside measured retention quality. A change to the sharing architecture reopens the sharing design in [Chapter VIII](../models/families.md). Provide the learning evidence that motivates it.

### 9.5 Provide the required flexibility through limited adaptation

For a reused large model needing limited change, train a task head, selected parameters, or an added adapter. Low-rank adaptation (LoRA) freezes original weights and introduces trainable low-rank increments ([Hu et al., 2022](https://arxiv.org/abs/2106.09685)). [Chapter IX, Section 12.3](../models/adapt.md#123-compare-adapters-low-rank-updates-and-learned-prompts) gives the parameter form and scale. Specify the task signal reaching these variables and leave architecture and configuration details to the modeling method.

Identify which input–output relationships the available adjustments can change and which remain constrained by the base model. An adapter modifies the complete mapping, so existing consumers' semantic and quality requirements still apply. Expand the scope or change the interface if the allowed variables cannot express the required change.

Fewer trainable parameters can reduce parameter and optimizer-state costs. Actual expense also depends on backward path length, retained intermediate state, and component calls. Estimate complete learning costs before choosing limited adaptation.

### 9.6 Supply evidence for behaviors that must survive adaptation

When other consumers still need an old capability, consider old-task supervision, representative replay, reference outputs from the original model, or constraints on parameter changes. Use labels if available, query the old model for behavioral references if possible, and use importance-weighted parameter constraints if the necessary statistics are available. Old weights alone do not provide all these signals. Establish what else can be obtained.

Learning without Forgetting uses the old model's outputs on new-task inputs to retain behavior ([Li and Hoiem, 2016](https://arxiv.org/abs/1606.09282)). Elastic weight consolidation (EWC) penalizes parameter displacement according to estimated importance to the old task ([Kirkpatrick et al., 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5380101/)). The former depends on reference input coverage and teacher quality. The latter needs stored or estimable old-task importance statistics and depends on its approximation. Its objective is $\mathcal L_B(\theta)+\sum_i\frac{\lambda}{2}F_i(\theta_i-\theta^*_{A,i})^2$, where $F_i$ is a diagonal entry of the old task's Fisher information, $\theta^*_A$ the old parameters, and $\lambda$ the retention weight. Measure retained quality over the old task's intended use.

Retention objectives can act jointly with new task cost, or the design can restrict what changes. The deliverable determines how much behavior to preserve. Section 11 addresses competing requirements, and Chapters V–VII cover sources and reliability of teacher references.

### 9.7 Expand, narrow, or finish updates according to the remaining gap

Adopt local adaptation if it meets complete quality requirements and facilitates reuse and maintenance. If the consumer already uses the available information and remains representation-limited, open the relevant upstream component. If joint updates damage a protected capability, restore selected freezes, add a retention objective, or isolate the adapter.

Each expansion should have an identifiable gain. Count additional feedback, state, refreshed data, and joint comparisons. If broader updates yield little, inspect objectives, feedback quality, and information interfaces and retain the effective version.

Provide the fixed components, sharing relationships, adjustable variables, feedback passage, state and version conditions, and evidence for each protected quality requirement.

## 10. Preserve intermediate meaning and independent quality

**Which intermediate quantities may adapt freely to the final task? Which have an independent meaning, and how should learning signals, objectives, and acceptance criteria protect their uses?**

### 10.1 Derive retention requirements from actual consumers

Use [Chapter X](interfaces.md)'s interfaces to identify who consumes each output. A score used only for an internal comparison, an estimate that describes a real object, and a result consumed independently by another system have different requirements. Labels, field types, and visualizations suggest a role. Actual use and the quality it needs establish the requirement.

| Actual use | What learning must preserve | Permitted adaptation |
|---|---|---|
| **External use of a real quantity or structure** | Referent, units, conditions, relationships, and corresponding accuracy | Improve its downstream contribution within the agreed semantic and quality requirements |
| **Probabilities for risk, expectation, or calculations across requests** | Event definition, conditioning, and required probabilistic quality | Combine distribution learning with downstream cost while preserving probability interpretation |
| **Scores or internal features for the current consumer alone** | Required ordering, distinctions, or computational interface | Adapt more directly to the final task |
| **Values that humans can correct or other sources replace** | Meaning and range of replacements, and how downstream computation uses them | Preserve quality for the specified intervention and interface |
| **Quantities serving both factual reporting and decisions** | Requirements for both uses and their allowable tradeoffs | Combine objectives, constrain quality, or give the two outputs distinct roles |

The requirements may apply to only some fields. Identify those fields so other internal degrees of freedom can serve the task without unnecessary restrictions.

### 10.2 Identify which intermediate meanings final feedback can establish

Final feedback evaluates a complete output. Known rules and task structure can sometimes restrict intermediate quantities to a narrow range. In other cases, different encodings, scales, or combinations of errors yield the same result. Determine what existing labels and structural assumptions actually identify before allowing final feedback to change the intermediate output.

Joint adaptation can produce an encoding well suited to the current combination. This flexibility may improve final performance while increasing dependence between components. Interpretation, independent use, or substitution of a value requires supervision and acceptance conditions for those uses.

Soft concept bottlenecks can carry information beyond the predefined concepts ([Mahinpei et al., 2021](https://arxiv.org/abs/2106.13314)). Distinguish the concept value, probability, logit, or other representation actually transmitted. Use field names appropriate to the uses the values support. If additional information must pass through the system, give it an explicit interface.

Assess final quality and intermediate use. Describe an internal encoding as an internal capability. Continue evaluating a meaningful estimate against its referent and units after updates.

### 10.3 Choose continued supervision, limited updates, or separate outputs

When intermediate labels exist, intermediate and final supervision can operate jointly. The intermediate loss anchors the output to its designated quantity. Final loss distinguishes changes by their consequences downstream. Using both can involve real tradeoffs, annotation costs, and optimization interference on shared parameters, as discussed in Section 11.

When fields or components must remain stable, restrict the influence of final feedback there and allow other parts to adapt. This can reduce semantic drift while limiting possible task gains. Preserve reliable outputs initially and open a supported subset if diagnostics warrant it.

If one quantity consistently struggles to serve both roles, separate the factually meaningful output from a task-specific representation. They may share some capacity or have independent update scopes. Chapters VIII and X cover the corresponding changes to architecture and interfaces. Specify which objectives affect each output and any shared parameters.

A reliable teacher, offline solver, or original model can supply intermediate references. Chapters V–VII establish the meanings, quality, and input ranges these sources support. Final feedback can identify particularly consequential distinctions. Going beyond the reference's capability requires independent outcomes, execution checks, or other task feedback while preserving the quality needed for intermediate uses.

### 10.4 Preserve the operations that probabilities and distributions are meant to support

For an intermediate probability, define the event, conditioning information, time horizon, and marginal or joint interpretation. Relative ranking scores, normalized weights, and conditional probabilities support different operations. If a consumer calculates risks or expectations, include the required probabilistic quality in learning and acceptance.

A proper scoring rule makes the true distribution optimal in expected score under the rule's conditions. Strict propriety makes it the unique optimum ([Gneiting and Raftery, 2007](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf)). [Chapter V, Section 3.3](../data/supervision.md#33-use-individual-outcomes-to-learn-probabilities-and-distributions) covers logarithmic and Brier scores. Actual predictions still depend on finite data, model capacity, and distribution shift. Assess calibration and relevant conditional quality empirically.

A final task may use only selected probability differences. Even if learning emphasizes these, preserve other promised uses of the probabilities. Adding decision cost can change the optimal prediction of the combined objective. Reevaluate meaning and quality under that objective. Combine distribution supervision and decision cost, or keep a separate probabilistic output and give a task-specific quantity more freedom. Choose according to the two deliverables and the benefit of sharing an interface.

After calibration or other postprocessing, check which values reach thresholds, ranking, fusion, or optimization. Final-task evidence must cover the deployed probability interface and actual order of operations.

### 10.5 Preserve behavior under replacement, correction, and other uses

For a human correction, reliable measurement, or replacement model, define the kind and range of values supplied and how the consumer uses them. Predicted and externally corrected values can have different errors and distributions. Cover the forms of intervention the system promises to accept in downstream learning and acceptance.

Concept bottleneck models are evaluated both on ordinary prediction and after correcting intermediate values. Learning arrangements affect how well the consumer handles replacements ([Koh et al., 2020](https://proceedings.mlr.press/v119/koh20a.html)). Assess ordinary end-to-end performance, intermediate quality, and the result under the specified correction mechanism separately.

Record units, scales, calibration, or ranking meanings that other consumers depend on. Current downstream adaptation to a new code leaves other consumers' ability to use it unresolved. If evidence for substitution is insufficient, preserve the original interface or isolate changes specific to the present task.

These requirements support independent reuse, inspection, and controlled correction at the cost of additional objectives, interface limits, and checks under multiple uses. Restrict retention to what is actually needed when a result is purely internal.

### 10.6 Use final and intermediate quality together to judge a change

Lower final cost with intermediate quality sufficient for independent use supports the current arrangement. If final cost falls while intermediate quality declines, apply the agreed tradeoff. Consider stronger retention, restrictions on affected parameters, or a separate task-specific output.

Strong intermediate metrics and weak final results call for examining downstream distinctions, candidate scope, output granularity, and feedback paths. Intermediate supervision stabilizes meaning. Complete task feedback can reveal deficiencies in use.

Provide each quantity's purpose, meaning, evidence for retention, permitted changes, consumers, and acceptance conditions. Carry independent quality requirements into objective design alongside final cost.

## 11. Decide how final objectives, intermediate objectives, and constraints interact

**Which quality tradeoffs are acceptable, which requirements must hold, and what objectives, constraints, and optimization mechanisms express those relationships?**

### 11.1 Give each signal a purpose

List final task loss, intermediate supervision, behavior retention, auxiliary tasks, and resource costs. Explain why each belongs. Final loss serves delivery, intermediate supervision establishes a capability or meaning, behavior references protect existing uses, auxiliary signals develop a needed skill, and resource terms express agreed tradeoffs.

Signals can affect all shared parameters or separate subsets. Map them to identify which capabilities each update changes. When an intermediate objective has served its initialization role, consider reducing or ending it. Independent quality still required in delivery needs continued evidence.

Use user requirements and established project decisions to define tradeoffs. Exchangeable costs, mandatory thresholds, permissible degradation, and priority orders imply different optimization problems. If the exchange rate remains unspecified, show meaningful candidate differences to obtain the needed task decision.

### 11.2 Choose a combination, constraint, or priority order from the quality requirements

| Established relationship | Possible formulation | Benefit and cost |
|---|---|---|
| **Costs can be traded at an identifiable rate** | Combine them using weights on explicit scales | Expresses overall preferences, provided weights match units and permissible compensation |
| **Improve the primary task while retaining a quality level** | Primary objective with a threshold, constraint, or tolerated degradation | Preserves a use requirement, subject to feasibility, estimation, and compatibility with the delivered model |
| **The task has a clear order of priorities** | Meet the higher priority before improving others within its tolerance | Expresses precedence, requiring a definition of sufficient attainment and subsequent permitted change |
| **Several qualities matter and alternatives remain under consideration** | Compare attained nondominated alternatives or multi-objective approaches | Makes gains and losses visible but adds candidates and still requires an adoption preference |

Use weighted sums for justified exchanges, constraints for required thresholds, and explicit tolerances for ordered priorities. Later optimization must know how much a higher-priority result may change.

Among compared candidates, one dominates another if it is at least as good on every relevant criterion and strictly better on one. Retaining nondominated candidates reveals tradeoffs. Claims about the frontier are limited by the candidates explored and the evidence available.

### 11.3 Explain weights together with aggregation

The same explicit weight acts differently across loss scales, sample counts, sequence lengths, and aggregation rules. Define whether each loss concerns an item, complete output, or statistical population, whether it is summed or averaged, and how missing labels or partial feedback contribute.

A per-position mean emphasizes different errors from a whole-sequence failure cost. Computing intermediate loss only for labeled objects also differs from treating missing annotations as a class. Match aggregation to task requirements and [Chapter V](../data/supervision.md)'s label definitions.

If task cost depends on relative rank, joint constraints, or statistics of a group, determine whether the loss decomposes by item. For an itemwise weighted surrogate, identify distinctions it preserves. Supply whole groups to the learning interface where within-group comparison or joint computation is essential. The modeling method verifies framework support.

Justified normalization can address count and unit differences before applying value tradeoffs. Interpret weights on the resulting scales and retain original quality metrics to explain changes in the combined objective.

Sampling and task frequency also affect effective emphasis. [Chapter VI](../data/allocation.md) allocates opportunities. Specify whether that allocation changes the target distribution or improves estimation of the same objective. The relevant method implements sampling and any corrections.

### 11.4 Distinguish statistical constraints from properties required of every output

Constraints may concern intermediate error, old-task degradation, average cost, outcomes in a subgroup, or a probability or risk. Define population, threshold, available feedback, and estimator for each so that the result has a clear interpretation.

Nonsmooth or discrete statistical requirements can sometimes use surrogate constraints and constrained optimization. In proxy-Lagrangian methods, the parameter update uses an optimizable proxy while the constraint player can use the original constraint ([Cotter et al., 2019](https://proceedings.mlr.press/v98/cotter19a.html)). Check whether the returned parameters, collection of models, or randomized predictor are compatible with the deliverable.

Empirical training constraints, population expectations, tail probabilities, and per-output validity have different acceptance scopes. A learned statistical constraint depends on data and optimization conditions. Use [Chapter X](interfaces.md)'s constrained generation, solver, repair, or verification mechanisms for required per-instance legality and feasibility.

A soft penalty allows violations to be traded against other improvements at the stipulated rate. Verify that the task permits that trade. If several thresholds appear incompatible, inspect data, estimation error, model capacity, and definitions before seeking a change to the specific task tradeoff.

### 11.5 Consider adaptive weights when there is evidence of optimization imbalance

If objectives share parameters but differ substantially in scale or learning progress, compare fixed weights, justified rescaling, and adaptive balancing. First verify objectives, labels, and aggregation, and identify differences that reflect real priorities.

GradNorm adjusts multitask weights using gradient norms and relative training rates ([Chen et al., 2018](https://proceedings.mlr.press/v80/chen18a.html)). It can reduce manual balancing but needs additional gradient information and management of changing weights. Judge it on the task's actual quality requirements.

Uncertainty weighting uses task-specific homoscedastic uncertainty under appropriate likelihood, noise, and scale assumptions ([Kendall et al., 2018](https://arxiv.org/abs/1705.07115)). For the Gaussian regression formulation, the objective is $\sum_i\big[\frac{1}{2\sigma_i^2}\mathcal L_i+\log\sigma_i\big]$, with each $\sigma_i$ learned alongside the model. Larger estimated noise reduces that task's weight, and the log term penalizes arbitrarily increasing its noise scale. Distinguish uncertainty in evidence from the value of delivering the task. A noisy but mandatory requirement still needs a constraint or acceptance criterion.

When weights change substantially, determine which signal they suppressed, why, and whether its capability still matters. Faulty labels, surrogate bias, or missing information call for corrections to evidence or interfaces. Balancing addresses interactions between already defined signals.

### 11.6 Choose a gradient method from observed interference on shared parameters

Objective gradients can interact on shared parameters. Distinguish an actual conflict in task requirements, domination by scale, noisy or incorrect supervision, and interference during optimization. The cause determines whether to change objectives, restrict sharing, or use a gradient method.

Projecting Conflicting Gradients (PCGrad) projects conflicting task gradients to mitigate interference. [Chapter VII, Section 14.5](../data/benefit.md#145-match-the-remedy-to-the-source-of-conflict) gives the projection. [Yu et al. (2020)](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html) analyze the interaction of conflicting directions, gradient magnitude, and curvature. Interpret diagnostics in the light of task priorities, since a temporary decline in one criterion can be consistent with an agreed tradeoff.

Multi-objective gradient methods can seek a common descent direction or reach a corresponding stationary point. [Sener and Koltun (2018)](https://proceedings.neurips.cc/paper/2018/hash/432aca3a1e345e339f35a30c8f65edce-Abstract.html) apply the mechanism to shared representations under stated approximations and conditions. In nonconvex problems, distinguish local stationarity, nondominance among observed candidates, and global optimality. Judge adoption using the required qualities and complete cost.

These methods generally need each objective's gradient on shared parameters, adding gradient evaluations or state. Use the supported black-box paths for components that expose only outcomes. The modeling method supplies implementation and training diagnostics. The design decision here is whether the mechanism addresses the observed gap.

### 11.7 Decide from the original quality measures whether to retain a combined objective

Inspect final-task quality, independent intermediate uses, preserved capabilities, and required constraints together. Lower combined loss shows improvement on the defined combination. Examine each original criterion to see whether the deliverable meets its requirements.

If final-task quality improves while mandatory intermediate quality falls, revise the tradeoff, add a constraint, or narrow the affected updates. If several metrics stall, check whether feedback reaches adjustable variables, the objective scales make sense, and shared capacity suffices. A correctly expressed but unreachable requirement reopens model or interface design.

More complex weighting or gradient treatment needs a corresponding gain. If fixed weights or fewer objectives suffice, retain the simpler arrangement. If candidates have distinct advantages, report their tradeoffs and the remaining condition that would settle the choice.

Specify the meaning, scope, aggregation, and adjustable variables for each objective, the combination or constraint, and acceptance criteria on the original quality measures.

## 12. Choose staged, joint, or alternating updates

**Given the objectives and feedback paths, in what order should components acquire capabilities? Which should adapt together, and when should one part remain stable while another learns?**

### 12.1 Decide on common objectives and update timing separately

Final feedback can reach several components that update simultaneously, in stages, or in turns. A common objective defines the improvement sought in the complete system. A schedule defines what stays fixed for each update. Specify both.

List available components, interfaces still to be established, local supervision, final feedback, and permitted changes. Delayed feedback, calls, parameter access, and refreshed artifacts also affect timing. Components with compatible conditions and timely feedback can adapt together. Missing dependencies or sharply different update costs can favor stages in dependency order.

For each stage identify adjustable parts, signals, fixed versions, and the finding that would justify the next stage.

### 12.2 Establish stages from local capabilities and available interfaces

If intermediate supervision can establish a component while final feedback is sparse, costly, or meaningful only through a downstream consumer, train a usable local version first. Train downstream components on the resulting interface. Once the complete route runs, identify gaps worth addressing with final feedback.

Dense local evidence can help establish capabilities without changing many immature interfaces simultaneously and can provide a starting point for diagnosis. The costs include extra stages, dependence on local solutions, and data refreshes. Use interface readiness and the remaining task gap to extend or shorten the sequence.

If a project already has a usable component, begin at the corresponding stage. Retain local supervision while its independent use remains. For an initialization objective, compare reducing, ending, or continuing it. Specify newly permitted behavior when changing objectives, since completing a stage and ending a responsibility are separate decisions.

### 12.3 Adapt a new consumer to a stable interface before deciding whether to open the producer

If a reused producer supplies stable information to a new consumer, fix the producer while the consumer learns to use it. Once the consumer works, determine whether residual error requires changing the representation or further improving how it is read and used.

This sequence limits disturbance to established capabilities while a new consumer is learning and helps reveal limitations of a fixed interface. If the necessary distinctions cannot be recovered from the representation, open the relevant upstream variables and adapt them with the now-usable downstream component. Retention requirements from Sections 9 and 10 continue to apply.

[Kumar et al. (2022)](https://arxiv.org/abs/2202.10054) studied linear probing followed by fine-tuning. They analyze how direct fine-tuning can distort useful pretrained features under distribution shift. This supports adapting a new consumer to stable representations as a conditional candidate. The quality of existing features, target data, and complete performance determine its suitability.

Stop with a frozen producer if that stage meets requirements. If data suffice, the objective is clear, and the interface limitation is established, directly compare joint updates within the relevant scope. The dependencies and decisions that add value determine the number of stages.

### 12.4 Update components jointly when they need to adapt to one another

Consider joint updates when neighboring components jointly determine the output, final feedback reaches both, and existing supervision or initialization can support stable learning. Each adjustable part trains on outputs and feedback from the current connection.

Co-adaptation lets the producer retain distinctions the consumer needs and the consumer exploit the revised representation. Final loss continually evaluates the combination. Simultaneous change can make independent capabilities and interface semantics harder to preserve, and failures require diagnosis along the complete path.

Transfer studies describe difficulties when splitting co-adapted features, which can motivate changing both sides of an interface ([Yosinski et al., 2014](https://proceedings.neurips.cc/paper_files/paper/2014/hash/532a2f85b6977104bc93f8580abbb330-Abstract.html)). Determine scope from present feedback, capabilities, and maintenance conditions. A short connected group can update jointly while others stay fixed.

Retain independently useful supervision and quality requirements. Identify changing teachers, evaluators, or other feedback sources. If both evaluator and evaluated component change, use independent outcomes, reliable rules, or fixed references to judge the complete result. Relate improvements in a stage's scores to the agreed deliverable.

### 12.5 Use alternating or block updates to hold conditions stable within a stage

Different data needs, unequal feedback costs, dependencies that require rebuilding artifacts, or instability under simultaneous change can favor updates in turns. Fix explicit versions of other components while one block improves, then provide its new version to the next block.

This permits reuse of outputs within a stage, limits concurrent changes, and lets each mechanism use appropriate feedback. A component can adapt to a version that soon becomes obsolete, requiring readaptation. Additional rounds entail maintenance of data and state and more complete evaluations.

Specify each block's objective, the fixed versions, and the new outputs the next block reads. With one common objective, check that block improvements continue to lower complete cost. For different objectives, identify responsibilities and tradeoffs. Nonconvex, approximate, or interacting updates require evidence of actual progress under the relevant conditions. Final quality and resource use determine when to stop.

After updating an evaluator, environment model, or teacher, reassess the domain on which its feedback is trustworthy. After changing retrieval or candidate generation, give the next round the updated interface. [Section 13](credit.md#13-match-learning-feedback-to-real-interfaces-paths-and-times) covers refreshes, timing, and data construction.

Determine whether the outer evaluation uses the current consumer or the consumer *after a prescribed training procedure*. The latter defines a bilevel objective. The value of an outer variable includes the inner learner's response, so specify its data, objective, initialization, budget, and stopping rule. [Franceschi et al. (2018)](https://proceedings.mlr.press/v80/franceschi18a.html) formulate hyperparameter optimization and meta-learning in this way and study approximations from unrolling finite training. Where this dependency is intended, compare unrolling the specified learning steps, implicitly differentiating a training solution under appropriate conditions, or repeated training for black-box evaluation. Account for inner training, feedback computation, and initialization dependence. Bilevel dependence defines the objective and alternating updates define the schedule. Both can occur together.

### 12.6 Treat a stage transition as a justified interface change

A transition can open new parameters or feedback paths, end supervision, or replace a fixed consumer. Record its cause, qualities still required, data to regenerate, and comparisons to repeat.

| Current finding | Possible next step | What to preserve in the decision |
|---|---|---|
| **A local component works, but the consumer has not adapted to real outputs** | Keep the producer stable while building the consumer's capability | Train the consumer on the actual interface of the current version |
| **The consumer uses available information and residual error reflects the producer's representation** | Open the relevant producer with any consumer that must adapt | Intermediate uses, old capabilities, and feedback quality |
| **Changing components repeatedly chase stale outputs** | Fix versions within stages, alternate blocks, or narrow simultaneous updates | Continued improvement of the complete objective and refresh costs |
| **Joint or alternating updates now add little** | Retain the simpler version that meets requirements | Final quality, retention requirements, and full maintenance cost |

Keep usable versions with their corresponding interfaces to measure the gain from each expansion and recover an effective configuration if an established capability deteriorates.

### 12.7 Choose the final schedule from complete benefits and costs

Count data preparation, feedback calls, repeated training, index or cache refreshes, and complete evaluations for every stage. Joint updates may remove manual divisions while increasing cost per update. Alternation may improve local control while requiring more rounds of adaptation. Report final quality and the resources required to obtain it.

Adopt and conclude the decision when an arrangement meets quality and retention requirements under current conditions and greater coupling offers insufficient gain. If alternatives have different advantages, give the preferred schedule, fallback, and triggers such as additional reliable feedback, changed parameter permissions, or maintenance cost becoming limiting.

Provide stages or blocks, their objectives, adjustable scope, fixed dependencies, data and feedback inputs, and the findings that justify transition or stopping.
