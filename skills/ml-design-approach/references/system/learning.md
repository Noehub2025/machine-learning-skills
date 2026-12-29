# Local or joint learning

Chapter XI · §§1–4 · [§§5–8](feedback.md) · [§§9–12](updates.md) · [§§13–16](credit.md)

**Given a solution procedure and the evidence available for learning, which components should learn from their own objectives, and which should also receive feedback on the final task? How can that feedback reach them, which capabilities should remain fixed, and how can the system meet both its intermediate quality requirements and its final delivery requirements?**

The same procedure can use independently trained components or allow the loss on its final output to influence one or more of them. When a predictor feeds a solver, prediction error and decision loss serve different purposes. When a retriever feeds a generator, document relevance and answer quality offer different grounds for learning. Identify which differences matter enough to train on and how the available interfaces can convey them.

Final task cost can reflect output quality, the consequences of errors, decision costs, and agreed tradeoffs involving resources. Learning can adjust model parameters, reusable prompts, examples, fusion weights, or other configuration choices. Specify the objective, feedback path, adjustable variables, and timing of updates separately so that each change has an identifiable effect.

| Related work | What it establishes | Decision in this chapter |
|---|---|---|
| [Chapter I. Learning target](../formulation/targets.md) | The deliverable, quantities to estimate, and their uses | How component objectives relate to final task cost |
| [Chapter II](../formulation/candidates.md) and [Chapter III](../formulation/joint.md) | Candidate scope, relationships among objects, and required properties | Which choices receive feedback and which relationships learning must preserve |
| [Chapter IV](../data/observations.md) and [Chapter V](../data/supervision.md) | Observed outcomes, labels, preferences, teachers, rules, and feedback on actions | Which component each source can supervise and what judgments it supports |
| [Chapter VI](../data/allocation.md) and [Chapter VII](../data/pretext.md) | Sample allocation, coverage of states actually visited, and auxiliary tasks | How primary-task feedback should work alongside existing signals |
| [Chapter VIII](../models/families.md) and [Chapter IX](../models/reuse.md) | Existing capabilities, permitted changes, and model interfaces | Which parameters or configurations to adjust and how to preserve reliable capabilities |
| [Chapter X. Solution decomposition and component interfaces](interfaces.md) | Execution dependencies, component outputs, constraints, and recovery paths | Where final feedback originates, which components it should influence, and how it reaches them |

The decision can concern a single upstream component or several components that learn together. The relevant modeling and validation methods determine the network, optimizer, training loop, hyperparameters, and experimental splits.

## 1. Establish final task cost, available feedback, and the scope of change

**Which final result should learning improve? What feedback is available, which intermediate responsibilities must the system preserve, and what may change?**

### 1.1 Define cost from the agreed deliverable

Identify who uses the final result, how they compare results, what an error costs, and which conditions the system must satisfy. The objective may concern prediction loss, ranking quality, decision cost, successful execution, error over a complete structure, or several agreed quality requirements.

Specify whether the calculation applies to an item, group, complete sequence, trajectory, or collection of outputs. A local score, mean quality, tail risk, and feasibility on each instance describe different properties. Choose the unit that matches what the user receives.

Include resource costs in the learning objective when they enter the user's goal or an agreed tradeoff. Distinguish the training budget, hard deployment deadlines, and costs that the user would exchange for better output. Existing project decisions establish the requirements from which to design learning.

### 1.2 Determine how final feedback becomes available

List the inputs to feedback, when it arrives, and what it evaluates. The options differ if the observed outcome allows costs to be recomputed for several candidates, only the executed action has an observed consequence, tests can be run, or only a preference or teacher judgment is available.

Carry forward the sources of correctness, action-selection mechanism, and coverage established in [Chapter V](../data/supervision.md). If task cost can be computed offline, identify the observed outcomes, rules, or model used. With feedback only on executed actions, state what supports comparisons with alternatives. Link delayed feedback to the candidates, model, and execution state at the time of the action.

Feedback may be an exact value, an approximate assessment, a preference, a pass/fail result, a process annotation, or a written comment. Describe its meaning, noise, and pattern of missingness before using it as a loss, ranking signal, filter, or guide to a specific revision.

### 1.3 Give each intermediate objective an explicit purpose

Intermediate objectives can estimate a quantity with independent meaning, supply readily available training signals, preserve an existing capability, or make a representation useful downstream. The purpose determines whether to retain an objective when adding final feedback.

| Purpose | What to preserve | Question when adding final task cost |
|---|---|---|
| **Estimate a meaningful quantity** | Referent, units, statistical interpretation, and quality of the corresponding labels | How does improving the final result affect independent accuracy and future reuse? |
| **Learn an internal representation or score** | Distinctions, ordering, or computations needed downstream | What can adapt freely and which interface properties must still hold? |
| **Develop an auxiliary capability or obtain denser feedback** | Relevant capability and credible evidence for it | Does it improve the complete result or introduce conflicting objectives? |
| **Preserve existing behavior** | Established uses, input range, and acceptable changes | How can the system gain on the new task and meet retention requirements? |
| **Express a quality threshold or statistical constraint** | Threshold, population or setting, and scope of aggregation | Should it enter the objective, a constraint, or acceptance criteria? What evidence will demonstrate it? |

A final task that observes only a combination of outputs may treat several intermediate representations identically. Retain independent semantic and quality evidence for quantities that people or other systems use. Internal decision representations can adapt to the final use within their specified interfaces.

### 1.4 List the parameters, configurations, and state that may change

Use the component diagram from [Chapter X](interfaces.md) to identify trainable parameters, adapters, task heads, prompts, examples, thresholds, and fusion settings. Identify fixed rules, executors, solvers, and external capabilities. Map shared parameters to all components that use them.

Define precisely what is fixed. Model weights, running statistics, input preprocessing, decoding, index versions, and external services can change under different conditions. Include established retention requirements in the candidate design.

Record the adjustable scope separately from the feedback path. A component with fixed parameters can still supply derivatives of its outputs with respect to its inputs. A component with inaccessible internal derivatives may support outcome comparisons, execution feedback, or candidate scores. Inspect the actual interface before choosing a route.

### 1.5 Connect each signal to choices that can affect the outcome

For each final loss, identify its intermediate inputs, the variables it should influence, and the quantity that conveys that influence. Gradients can adjust a representation, differences between solver outputs can define a surrogate loss, returns can change output probabilities, and task scores can select reusable prompts.

One signal can influence several components. Specify the evidence each receives. A terminal return shared across a trajectory, a local error label, a derivative, and a comparison of choices at one step assign feedback in different ways. **Credit assignment** determines how feedback on an outcome is attributed to the choices that contributed to it. Specify the evidence and approximations that support the attribution.

If a component has no adjustable variable or cannot affect the current output, check its interface and purpose. A need for more candidates, more information, or a different execution dependency reopens the applicable decision in [Chapter X](interfaces.md) or an earlier chapter.

### 1.6 Distinguish task cost, the training surrogate, and acceptance

Task cost describes the quality of interest. A training surrogate supplies a signal that can be computed, estimated, or optimized more readily. Acceptance evaluates whether the complete deliverable meets its intended use. These judgments can share calculations or use different evidence.

For a differentiable approximation, teacher score, reward model, or local comparison over candidates, state which objective it approximates and how the actual output will be checked. For a learned evaluator, identify its supervision, version, and relationship to updates elsewhere.

When inference includes search, repair, selection, or postprocessing, relate the objective to the output the user will receive. If learning covers only part of inference, describe that approximation and how to include the remaining operations in comparisons.

### 1.7 Separate established facts, the preferred approach, and adoption evidence

Facts such as label or return availability, derivative or scoring interfaces, permission to update components, required intermediate meanings, and computational budgets establish which approaches can run.

Task evidence must establish whether local error tracks final loss, approximate feedback helps, opening more parameters pays off, and intermediate quality changes. Adopt a choice when the evidence suffices. Otherwise give the preferred approach and the specific finding that could change it.

## 2. Choose how components learn from the available interfaces and feedback

**Which components should keep their own objectives, which should receive final feedback, and what mechanism, update scope, and schedule can implement the choice?**

### 2.1 Consider four conditions together

Establish the independent uses and quality requirements of intermediate outputs. Determine how to obtain final task cost. Inspect the computations and tool interfaces between the current output and adjustable variables. Account for the calls, saved state, and repeated solves required for learning.

These conditions jointly determine the candidates. Intermediate supervision can establish components independently. Final feedback can align them more closely with delivery. Differentiable interfaces, repeated evaluations, and preferences offer different ways to convey that feedback. Existing capabilities, semantic requirements, and resource limits determine what to open for updates.

One final outcome can establish whether a whole path succeeded. To change a particular component, identify the attribution mechanism and available local evidence.

### 2.2 Identify feedback paths the interfaces can support

| Established condition | Candidate approach | Required interface | Principal tradeoff |
|---|---|---|---|
| **Components have clear objectives and supervision** | Train independently or build downstream components in dependency order | Intermediate labels, actual predictions, versions, and local quality requirements | Components are easier to reuse and diagnose. They may still need feedback on errors that matter downstream. |
| **Several predictors address the same target and final supervision can guide how much each contributes** | Compare a prespecified combination with weights or a stacking model fitted to final supervision | Comparable predictions and base-model versions. Fitting also needs targets and out-of-sample base predictions. | Complementary predictions can help if the gain justifies the full inference and maintenance cost. |
| **The task loss and intervening computations are differentiable with respect to the relevant inputs** | Let final loss affect selected upstream components or several components | Valid derivatives, actual forward outputs, and the adjustable parameters | Direct feedback from the complete output entails a longer computation graph, coupling, and stability requirements. |
| **Optimization or planning determines the downstream output** | Learn through the solution map, a finite solve, or a decision-loss surrogate | Problem definition, solution and status, sensitivities or an interface for repeated solves | The target can reflect decision differences if the solver assumptions and call costs allow it. |
| **Candidates, selections, or intermediate structures are discrete** | Marginalize, use a task surrogate or a continuous approximation, or sample for feedback | Candidate scope, probabilities or scores, evaluable outcomes, and support | Different approximations change the computational cost and what is learned. |
| **Outcomes, preferences, or process feedback are available** | Improve the output distribution or policy, or construct training data from evaluated candidates | Candidates and trajectories, evaluation criteria, comparison conditions, and feedback coverage | Complete-task judgments introduce questions of noise, sparsity, and attribution. |
| **Models or tools are fixed, but reusable configurations can change and be evaluated** | Search or refine prompts, examples, module settings, and combinations | Reusable configurations, trial outputs, scores or written feedback | Black-box capabilities are usable if the evaluation budget and evidence of generalization suffice. |
| **Existing capabilities must be preserved and a local gap merits adaptation** | Fix selected parts, open a subset of parameters, or add a trainable interface | Fixed variables, sharing relationships, feedback path, and retention requirements | Limited change can reduce cost and disturbance, but restrict adaptation. |

A single system can use gradients in its continuous computations, task feedback at a discrete choice, and supervision for independently meaningful intermediate quantities. Specify how those signals work together.

### 2.3 Identify the discrepancy final feedback should correct

Local errors of the same magnitude can have different consequences. Errors near a selection boundary or constraint, a missing candidate, or one mistake on a long path can dominate final cost. Diagnostics that locate these discrepancies give a specific reason to introduce task feedback.

Final labels can also be easier to obtain than intermediate annotations. Decide which intermediate quantities the final objective may determine, which meanings still need supervision, and which remaining uncertainties affect use.

An unavailable input, insufficient answer space, inexpressible structure, or incomplete solve calls for the corresponding information, representation, or execution change. Use the learning routes below for discrepancies that an objective or feedback path can affect.

### 2.4 Choose the scope of updates and the role of feedback separately

Fix a reliable downstream component and adapt its input, or fix the upstream component and train a better consumer of its output. When several components jointly limit quality, consider adapting them together. For each expansion, identify what it could improve and what it must preserve.

Final feedback can be the primary objective, supplement intermediate supervision, filter training trajectories, or select configurations. The choice depends on coverage, error cost, signal quality, and intermediate responsibilities. Express independent component requirements as continued supervision, retention constraints, or acceptance criteria.

A narrower scope makes changes easier to attribute. Broader adaptation allows components to change together and increases their dependence on one another. Compare their complete results and maintenance implications.

### 2.5 Specify objectives, timing, and deployment structure separately

| Training arrangement | What it determines | Decision to retain |
|---|---|---|
| **Independent learning** | Each component updates against its own objective and evidence | Does downstream training use reference values or upstream predictions? What supports the complete result? |
| **Staged learning** | Establish an initial capability before adding downstream or final feedback | Which objectives, interfaces, and trainable parameters change at the transition? |
| **Combined objectives** | Final loss, intermediate supervision, or retention requirements contribute together | Which parameters does each objective affect and which tradeoffs are allowed? |
| **Cross-component learning** | Final feedback influences one or more upstream components | How does the signal cross the interface and how are intermediate responsibilities preserved? |
| **Alternating or block updates** | One part updates while others are temporarily fixed | Which versions does it use and when must outputs and feedback be refreshed? |

A component can receive several objectives and one final loss can affect several components. Components sharing feedback may update simultaneously or alternately. A model delivering one output may have several training stages. Report the objective relationships, adjustable scope, schedule, and deployed interface individually.

### 2.6 Choose approximations that preserve the distinctions the objective requires

For a difficult cost, compare smoothing, candidate-based surrogate losses, learned evaluation, or sampling estimates. Identify which distinctions relevant to the final choice each retains, any bias and coverage limits, and added computation.

Training-only information can define targets, evaluate candidates, or guide a deployed component. Respect the visibility conditions from earlier chapters and supply additional information through the supervision interface. The deployed model must perform its role with inputs available at use.

Once an approximation helps on feedback data, evaluate actual selection, search, execution, and constraint checks. [Chapter X](interfaces.md) supplies the execution mechanism for properties that must hold on every instance.

### 2.7 Follow the question that remains unresolved

Section 3 covers independent and sequential learning. Sections 4–6 cover differentiable computation, solver decisions, and discrete interfaces. Sections 7 and 8 cover outcome and process feedback and reusable configurations around fixed models. Sections 9–12 address freezing, intermediate semantics, multiple objectives, and update timing. Sections 13 and 14 examine real input conditions and feedback costs. The final two sections explain when to revise a choice and what to deliver.

A local decision needs only the relevant sections. Identify which adjustable variables receive each signal, how it reaches them, how intermediate quality is protected, and what finding could change the choice.

## 3. Train components independently or in dependency order

**Which components can learn from their own responsibilities, should downstream training use reference values or actual upstream outputs, and when would final feedback across components justify its cost?**

### 3.1 Start from independent responsibilities, supervision, and maintenance needs

Consider independent training when component inputs and outputs are clear, intermediate supervision is available, or existing capabilities already perform some roles. Give each component an objective for its deliverable and connect them through the interfaces in [Chapter X](interfaces.md). This is especially relevant when other tasks consume intermediate outputs, separate teams maintain components, or final feedback arrives slowly.

Independent training can reuse annotations, established tools, and local diagnostics. It makes problems easier to locate. Local objectives can understate consequential downstream discrepancies, however, and downstream components must accommodate real upstream errors. Examine local and complete quality together to decide whether to retain or extend the feedback path.

If final labels are plentiful but intermediate supervision is missing, inspect existing components, rules, and teachers for local evidence. [Chapter V](../data/supervision.md) covers constructing supervision. If final feedback should teach a latent intermediate quantity, choose a route below and specify which meanings may change.

### 3.2 Match each component's objective to its use

A predictor estimates the required parameters or distribution, a ranker compares available candidates, an evaluator makes a specified quality judgment, and a generator produces an output suitable for further processing. Use the established labels, preferences, returns, or rules appropriate to each role.

A local objective can include application-specific error costs or several quality requirements. Specify what evaluates the component and whether actual outcomes from another component also influence it. Independent uses of a number, probability, or structure still require a local objective that supports its meaning and quality.

Layerwise supervision can train several components. If another learner transforms an intermediate quantity into a solver parameter, specify the two responsibilities along the actual dependency. Every interface must preserve the information needed by the next step. Both local accuracy and interface sufficiency matter to the complete procedure.

### 3.3 Choose the intermediate inputs for downstream training

The same forward structure supports several ways of constructing downstream training inputs.

| Downstream training input | Construction | Benefit and dependency |
|---|---|---|
| **True or high-quality reference intermediate values** | Annotations, reliable computation, or established records | Clear labels support the intended relationship. Assess the change when deployment supplies predictions. |
| **Actual outputs of a fixed upstream component** | Run the component on the relevant inputs and preserve its outputs and status | The consumer can adapt to real errors but depends on the version and range it saw. |
| **Outputs across plausible versions or error conditions** | Use supported predictions, samples, missingness patterns, or perturbations | The data can cover several interface states if the variations correspond to real conditions. |
| **Outputs refreshed as the upstream component changes** | Regenerate downstream examples with the current version | Inputs stay current at the cost of data refreshes and changing training conditions. |

[Koh et al. (2020)](https://proceedings.mlr.press/v119/koh20a.html) distinguish these relationships in concept bottleneck models. An independent downstream learner trains on true concepts, a sequential learner trains on predicted concepts from a fixed upstream model, and joint learning uses concept and final supervision together. The example supplies the learning relationships. The relevant modeling method determines architecture and data construction.

Include human corrections, external replacements, and intermediate inputs from other sources if downstream use promises to support them. Cover those conditions during training. [Chapter VI](../data/allocation.md) and the modeling method determine their shares of training opportunities.

### 3.4 Build in dependency order and adapt to the actual interface

Once an upstream version works, hold it fixed while the downstream component learns to use its outputs. Alongside objects, values, or representations, provide score interpretations, missingness indicators, and relationships that form part of the operating interface.

The upstream component can continue to be maintained using local supervision, while the downstream component learns the final task or its local responsibility. This sequence allows adaptation to a particular producer with clear responsibility for changes. After an upstream replacement, inspect changes in range and errors before reusing or retraining the consumer.

Identify the upstream version and procedure that produced downstream data and whether the data represent operational quality. Reference values support diagnosis. Adoption evidence must include the actual prediction path. [Section 13](credit.md#13-match-learning-feedback-to-real-interfaces-paths-and-times) discusses representative outputs, data reuse, and leakage.

### 3.5 Fix the base models and learn to combine their predictions

**Use a competitive single model as the reference for deployment.** Under tight latency, throughput, memory, or maintenance limits, evaluate what that model can deliver on its own. An earlier comparison with an ensemble can be worthwhile if other predictions are already produced, a small reduction in consequential errors would justify the extra cost, or the operating budget permits several predictors. Differences in the models’ errors can motivate the comparison. Adoption requires a repeatable task benefit that justifies the additional cost under the conditions of use ([§14.6](credit.md#146-judge-net-benefit-under-deployed-conditions-and-maintenance-arrangements)).

The additional commitment here is to maintain multiple complete predictors and their combination. An established method such as gradient-boosted decision trees or random forests uses its own internal ensemble. Treat it as one candidate with all its actual resource requirements under the model choice in [Chapter VIII](../models/families.md).

Predictions of the same target can be combined by a fixed rule or a learned model. In **stacking**, a second learner uses base-model predictions as inputs and final supervision as the target. The classical construction uses predictions for records excluded from the respective base-model fits to build the second-level data ([Wolpert, 1992](https://doi.org/10.1016/S0893-6080%2805%2980023-1)). Thus base models can train independently while the combiner learns against the final objective.

| Learning interface | What to provide | Why it matters |
|---|---|---|
| **Base predictions** | Values, probabilities, scores, or structures for the same object and target, with model versions and necessary state | Establishes comparability and the scales or meanings the combination must preserve |
| **Additional inputs to the combiner** | Raw fields, conditions, or quality indicators and their availability at deployment | Determines whether fusion can depend on input conditions and what else must be maintained |
| **Final supervision** | Final labels, computable task loss, or another established signal | Specifies which quality the combiner learns and whether its interface supports the signal |
| **Fixed and adjustable variables** | Fixed base models and adjustable weights or combiner parameters | Identifies which variables final loss updates in this stage |

**Distinguish a fixed combination from one selected using data.** Nonnegative weights that sum to one can be specified in advance. Evaluate that fixed rule against the single-model reference. If labels or task outcomes are used to choose the weights, specify the objective and treat that choice as model fitting, even under the same weight constraints. Super Learner, for example, selects a combination using cross-validated risk ([van der Laan et al., 2007](https://biostats.bepress.com/ucbbiostat/paper222/)). A more flexible combiner is worth comparing when the relative value of the base predictions varies with information available at deployment.

In fixed-base stacking, the loss updates the combiner. Preserve base versions and their output rules for this stage. If the base models should adapt to the combined result, Sections 4, 9, and 12 cover the feedback interface, adjustable scope, and schedule.

**Train the combiner on inputs representative of generalization.** Options include out-of-fold predictions, predictions on independently held-out data (blending), or outputs of a previously frozen external model on independent records. Match the construction to base-model development, entity relationships, and time. Feedback used to train the combiner or select weights already serves a development purpose. Assess the selected combination on evidence independent of both fitting and selection. Use [Section 13.2](credit.md#132-give-downstream-training-inputs-representative-of-actual-use) if representativeness remains uncertain after checking which inputs and versions will be used.

The benefit comes from using complementary information more effectively. Costs include making the second-level data, running additional predictors, and maintaining all versions together. Retain simple aggregation if its gains suffice. Increase complexity when it produces an additional worthwhile gain. Keep the single model if it already meets requirements and the remaining quality gap does not justify extra cost.

### 3.6 Use final outcomes to identify omissions in local objectives

After independent training, use complete outcomes to select, diagnose, and plan. If improved local errors accompany lower task cost, the local objectives already provide useful direction. If costly mistakes concentrate near a decision boundary, constraint, or particular path state, check whether local targets express those distinctions.

Final feedback may be worth routing upstream when a downstream component selects the wrong available candidate, a small parameter error causes high decision loss, or an intermediate representation discards a distinction the complete procedure needs. Identify the discrepancy before choosing a derivative, decision surrogate, or another feedback mechanism.

Return missing observations, inadequate candidate scope, inexpressible structure, or an incomplete solve to the relevant design decision. Preserve effective independent components and extend feedback only where it can change the identified problem.

### 3.7 Decide from complete quality and the value of independent maintenance

Reasons to retain independent or sequential training include valuable intermediate outputs, adequate final performance, reliable component replacement, or insufficient benefit from tighter coupling. Provide component objectives, supervision, downstream input sources, version dependencies, and evidence on final quality.

To add final feedback, open only the relevant upstream component or adapt neighboring components together, retaining useful local supervision. [Section 9](updates.md#9-fix-reliable-components-and-choose-where-to-adapt) examines the true update scope when parameters are shared. [Section 12](updates.md#12-choose-staged-joint-or-alternating-updates) covers timing.

Consider quality, data acquisition, retraining, interface maintenance, and component reuse together. An established result can settle the decision. If evidence is missing, identify the preferred arrangement and the particular finding that would change it.

## 4. Convey final task feedback through differentiable computation

**Which operations can carry the sensitivity of final loss back to upstream variables? Which parameters stay fixed, and does the derivative describe executed steps or a result defined by solution conditions?**

### 4.1 Trace the path from complete loss to adjustable variables

Consider differentiable feedback when final loss can be computed, relevant components support differentiation with respect to their inputs, and upstream changes are permitted. Trace the dependencies from [Chapter X](interfaces.md). Identify what the loss actually reads, each intervening transformation, and the parameters the feedback should reach.

Continuous representations, numerical computations, differentiable simulations, and some optimization layers can form a path. Inspect hard selections, truncation, external calls, and previously cached results individually. Some interfaces supply input sensitivities and others need another mechanism. For each connection, identify how the downstream computation uses the upstream output and which variable it can return feedback on.

The path can cover part of a component or cross several components. Keep the objectives of independently supervised quantities. If only a task head or adapter may change, direct the feedback to that part.

This approach allows upstream learning to reflect differences in final sensitivity and can reduce the need to construct optimal intermediate labels. Costs include saving or recomputing dependencies, backward computation, and diagnosing and maintaining components that have adapted together.

### 4.2 Identify the representations and computations feedback actually traverses

Gradients reflect what downstream computation reads, whether a representation, probability, numerical parameter, or postprocessed result. If acceptance uses a complete structure or a discrete decision while training applies loss to earlier continuous scores, explain the connection and assess its value on the delivered output.

A shared output can receive feedback from several downstream uses. Record each loss's referent, scale, and quality requirement. [Section 11](updates.md#11-decide-how-final-objectives-intermediate-objectives-and-constraints-interact) explains how to combine them. Specify any restriction that allows one signal to affect only certain parameters and the reason for it.

A random continuous intermediate variable can sometimes be expressed as a transformation of parameters and independent base noise, allowing differentiation along a sampled path. In the Gaussian case, write $z=\mu_\theta+\sigma_\theta\odot\varepsilon$, with $\varepsilon\sim N(0,I)$. Under conditions permitting differentiation under the expectation, $\nabla_\theta\mathbb E[f(z)]=\mathbb E_\varepsilon[\nabla_\theta f(\mu_\theta+\sigma_\theta\odot\varepsilon)]$. Identify the expectation being estimated, the sampling distribution, and the sample consumed downstream. [Section 6](feedback.md#6-convey-feedback-across-discrete-choices-candidate-truncation-and-structured-outputs) discusses categorical samples and hard choices.

Changing upstream parameters also changes the distribution seen downstream. Names, dimensions, and types can remain stable while values or content move outside the range a consumer handles. Consider further adaptation or continued intermediate supervision if that change matters.

### 4.3 Control parameter freezing and input gradients separately

A downstream model can keep its parameters fixed while its input derivatives train the producer. A reliable decoder, evaluator, or computational module can retain its parameters while upstream learning improves what it receives. List both the parameters that update and the operations that must convey feedback.

PyTorch distinguishes accumulating parameter gradients from recording the operations needed for backward computation. In ordinary gradient mode, an operation involving fixed parameters can still convey gradients to an input that requires them. Disabling gradient recording across the entire region creates a different boundary ([PyTorch Developers, 2026](https://docs.pytorch.org/docs/2.15/notes/autograd.html)). Specify the intended connection for the relevant modeling method to implement.

Freezing can preserve established behavior, limit the degrees of freedom, and reduce some training state. Passing feedback through a fixed component can still require storing or recomputing its operations. Training a head after a frozen encoder and training a producer before a frozen decoder consequently have different backward costs.

If a fixed component lacks input derivatives, inspect its scores, repeated-solve interface, or other signals. The component can remain in place while the feedback mechanism changes. Later sections cover black-box and discrete alternatives.

### 4.4 Differentiate through the finite computation that actually runs

When the downstream procedure consists of differentiable iterations and the target is quality after a prescribed number of steps or a fixed budget, include those executed steps in learning. Establish the initialization, update operations, stopping criterion, and input and output state of each step.

Unrolling targets the output after those steps. [Domke (2012)](https://proceedings.mlr.press/v22/domke12.html) defines learning on the result of truncated optimization and differentiates through the iterations. The same relationship can apply to iterative correction or differentiable inference if the operations support the required derivatives.

Unrolling exposes the effect of limited computation, initialization, and early convergence. It introduces a longer path, storage or recomputation, and sensitivity to iteration stability. Document where any truncation cuts the backward path and which stages receive feedback.

Different deployment iteration counts, initializations, or stopping rules can change what the learned derivative describes. Target the deployed budget when the requirement concerns that budget. For a high-accuracy solution, compare a derivative based on its defining conditions.

### 4.5 Derive sensitivity from optimality or fixed-point conditions

When a solution satisfies optimality conditions or a fixed-point equation, it may be possible to calculate its sensitivity to inputs at the solution. Establish the problem formulation, required solution state, accessible conditions, and assumptions for local differentiation.

OptNet connects quadratic-program parameters to solutions through optimality conditions. Differentiable convex optimization layers extend this idea to suitably parameterized convex programs, connecting parameter transformations, solving, and solution recovery ([Amos and Kolter, 2017](https://proceedings.mlr.press/v70/amos17a.html), and [Agrawal et al., 2019](https://proceedings.neurips.cc/paper_files/paper/2019/hash/9ce3c52fc54362e22053399d3181c638-Abstract.html)). Check that the problem and tools support the structure the method requires.

Modular implicit differentiation separates the optimality relation from the forward algorithm. An established solver can compute the solution and a separate calculation can derive feedback from its defining conditions ([Blondel et al., 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/228b9279ecf9bbafe582406850c57115-Abstract.html)). This avoids storing the entire solve and permits independent improvements to the forward method. Computing sensitivities typically requires a numerical solve of its own.

Suppose $F(z^*,\theta)=0$. For a fixed point $z^*=g(z^*,\theta)$, set $F=z-g$. When $F$ is continuously differentiable locally and $\partial F/\partial z$ at the solution is invertible, the implicit function theorem gives

$$
\frac{\partial z^*}{\partial\theta}=-\Big(\frac{\partial F}{\partial z}\Big)^{-1}\frac{\partial F}{\partial\theta}.
$$

Typically there is no need to form the inverse. Given the gradient $v$ of the downstream loss with respect to the solution, solve $\big(\partial F/\partial z\big)^{\top}u=v$, then compute $-u^{\top}\,\partial F/\partial\theta$. The conditioning of the linear system affects the numerical reliability of the feedback.

Check local uniqueness, active constraints or fixed-point conditions, and the stability of the linear solve. A stationary point, local optimum, and global optimum of a nonconvex problem are distinct targets. At multiple solutions, active-set changes, or degeneracy, use generalized derivatives, regularization, a stable selection rule, or another path as supported by the method.

### 4.6 Return solver status with the evidence used for feedback

A feasible point, approximate optimum, fixed-point residual, and stopping status convey different information about the forward solve. Specify the state and accuracy required for feedback and what to do with an infeasible instance, timeout, or numerical failure.

Implicit differentiation at an approximate solution generally estimates sensitivity of the ideal solution map. Unrolling gives the derivative of the finite computation actually differentiated. [Blondel et al. (2022)](https://proceedings.neurips.cc/paper_files/paper/2022/hash/228b9279ecf9bbafe582406850c57115-Abstract.html) distinguish these quantities and relate solution accuracy to Jacobian estimation error under stated conditions. Match the derivative to the computation the design intends to improve.

If a model predicts constraint parameters, its parameterization must meet the solver's domain and structural requirements. Return the actual infeasibility status and locate the cause in inputs, formulation, predictions, or candidates before applying the defined failure loss or recovery. Training only on successful solves changes feedback coverage.

### 4.7 Choose the extent of differentiation from gains, costs, and retention needs

Retain a differentiable path when it improves the complete result within the permitted scope or allows a component to learn a responsibility for which intermediate labels would be difficult to construct. Compare intermediate quality, forward outputs, backward cost, and the deployed computation.

If feedback helps but full adaptation is costly, freeze reliable components or connect only the path affecting consequential errors. If intermediate meaning drifts, retain supervision, narrow the update scope, or redefine the role of the internal representation. [Section 6](feedback.md#6-convey-feedback-across-discrete-choices-candidate-truncation-and-structured-outputs) covers limitations due to hard choices and missing candidates.

Persistent degeneracy, limited solution accuracy, or unstable iterations can justify a different parameterization, a finite-step objective, a task surrogate, or another feedback mechanism. Existing independent learning can remain preferable when it meets requirements and the additional path adds little.

Provide adjustable parameters, actual forward outputs and computations, input-gradient or sensitivity interfaces, and status and handling when feedback fails. The modeling method determines implementation and numerical settings.
