# Residuals, hybrid models, solvers and policies

Chapter IX · [§§1–6](reuse.md) · §§7–11 · [§§12–16](adapt.md)

## 7. Learn residuals, systematic biases, and residual distributions

**What useful reference does the existing result provide, what remains to be learned, in what space should correction occur, and how will the relationship carry over to deployment?**

### 7.1 Define the reference and the object of correction

Residual learning takes an existing result as a reference and learns a useful difference from the target. The reference may be a rule, formula, statistical model, pretrained network, coarse simulation, or budget-limited solver. Specify its inputs, version, timing, output meaning, and runtime cost.

For a numerical target, one basic form is

$$
\widehat y(x)=m(x)+r_\theta(x,m(x)).
$$

Here $m$ is the retained reference and $r_\theta$ the corrector. A correction may also act on a parameter, state, score, or internal mechanism. The combination depends on the target. For classes, programs, or structured solutions, define a valid edit, scoring operation, or local transformation before choosing the learner.

The division of labor here is between an existing capability and a learned correction. Residual connections within a neural network and additive updates in parameter space are separate implementation and adaptation choices.

### 7.2 Determine whether the remaining problem is easier to learn

A reference is promising if it explains much of the stable variation, leaves a bias described by a few variables or a smoother local relationship, permits reliable bounds on corrections, or improves estimation from limited data. Examine error magnitude, complexity, noise, required inputs, and stability across conditions separately.

With access to all inputs and a sufficiently flexible function family, a correction plus a fixed reference can represent the same outputs as direct learning. Its benefit then comes from inductive bias, parameterization, optimization, or data efficiency. If the design restricts the correction magnitude, inputs, or structure, explain why that restriction suits the remaining discrepancy.

Compare the complete residual design with direct prediction, calibration using a few parameters, and local replacement. If the reference consumes substantial computation or the corrector spends much of its capacity canceling it, reconsider what to keep.

### 7.3 Choose a correction space compatible with the output

| Error or output characteristic | Possible correction | Conditions and costs to examine |
|---|---|---|
| Absolute bias follows a stable pattern | Add a correction in the same units | Scale, bounds, joint relationships, and task loss |
| Relative changes are more stable | Apply a ratio or multiplicative correction | Reference values near zero, sign changes, and amplified errors |
| The output must stay positive | Correct on a log scale or another appropriate link scale | Transformed target, inverse transformation, and final statistic |
| Class or compositional probabilities need adjustment | Correct scores, logits, or normalization parameters | Probability support, normalization, class meaning, and preserved rankings |
| Several outputs obey totals, structural constraints, or conservation laws | Correct within a valid parameterization or a space of feasible changes | Which relationships must hold exactly and which a later computation enforces |
| The output is a structured answer or procedure | Edit locally, score candidates, repair, or continue search | Permitted operations, recoverable cases, and later verification cost |

A transformation changes the quantity learned. Squared error on a log scale targets the conditional mean of the log outcome. Interpret its inverse according to the original-scale requirement. For example, if $\log Y\mid x$ is approximately $N(\mu,\sigma^2)$, then $e^\mu$ approximates the conditional median, while $e^{\mu+\sigma^2/2}$ approximates the original-scale mean. At $\sigma=0.5$, the direct inverse is about 12% below the mean. Specify the distributional relationship and loss needed for an original-scale mean, tail, or cost-optimal decision.

Consider maintenance as well as expressiveness. A stable relationship in simple coordinates is easier to interpret. If preserving the required properties takes a complicated transformation, compare it with a reliable solver or structured model.

### 7.4 Distinguish predictable bias from conditional random variation

For a fixed deterministic reference, finite second moments, and squared error, the optimal population mean correction based on the same inputs is

$$
r^*(x)=\mathbb E[Y\mid X=x]-m(x).
$$

This is the target when the function class can represent the optimum. A restricted class can introduce approximation error, and finite data introduce estimation error. A deterministic shift leaves the conditional variation around the mean intact. Use distributions, intervals, or risk measures to describe the variation remaining at a given input.

A corrector can exploit extra history, state, or measurements available at deployment. If the missing information is specific to an instance, compare additional observation, a different quantity to deliver, or an explicit account of uncertainty. [Chapter V](../data/supervision.md) establishes feedback semantics and [Chapter IV](../data/observations.md) addresses additional observations.

A near-zero mean residual can coexist with conditional bias, changing variance, heavy tails, or dependence. Examine the statistics and costs that downstream decisions actually use.

### 7.5 Learn the residual distribution and joint dependence

If downstream users need risks, scenarios, or joint variation, learn a conditional residual distribution, quantiles, scale parameters, a spatial correlation field, or a generative process and combine it with the reference. Preserve plausible variation in multimodal outcomes. Separate predictions of component means can discard information that the final solver needs.

The CorrDiff residual diffusion model separates conditional mean prediction from generation of residual variation with a diffusion model ([Mardani et al., 2025](https://www.nature.com/articles/s43247-025-02042-5)). This permits separate treatment of predictable location and conditional variability. Calibration, coverage, and usefulness of the generated distribution still require evidence.

When the reference is itself a distribution, specify whether corrections affect location, scale, quantiles, density, or samples. Shared data or mechanisms can correlate errors across sources. Account for that dependence when combining uncertainties.

### 7.6 Construct residuals under the conditions of future prediction

Match the baseline that generates residuals to its intended use. Record its version, preprocessing, fitting data, prediction time, and numerical settings. For a stochastic service or search, decide whether the corrector conditions on the realized output, a fixed generation procedure, or an aggregate.

To correct a fixed predictor on new objects, its in-sample errors may present an unrealistically easy learning problem. Use suitable held-out data or out-of-sample predictions. In $K$-fold cross-fitting, fit each baseline on $K-1$ folds, predict on the excluded fold, and form residuals from those predictions. Validation design determines the split appropriate to the task. [Wolpert (1992)](https://doi.org/10.1016/S0893-6080(05)80023-1) used predictions on examples excluded from first-stage fitting to construct a second-stage learning problem in stacked generalization.

When the baseline and the new component form a jointly learned additive model, design the objective and training for the combination. Stagewise residuals can support that training. Evaluate the complete model on new data. The appropriate evidence depends on whether the aim is to learn the errors of a fixed system or to construct a new predictor jointly.

### 7.7 Specify the corrector's runtime inputs

The corrector may read the raw input, reference output, visible state, local error indicators, solver status, or historical feedback. Each must be available at its time of use, with compatible units, structure, and provenance.

Use group-specific corrections or partial pooling when objects, environments, or periods show stable differences. For a new object, the first answer requires a shared correction, available descriptors, or another initial strategy. Later work on adaptation specifies which updates are permitted once labels arrive.

Retaining the baseline can require paying for each execution. Caching, a cheaper approximation, or transfer to an independent model can reduce calls when the deployment path supports them. Price the baseline, corrector, and required postprocessing together.

### 7.8 Handle a changing reference and assess stability

Baseline upgrades, changes in input encoding or forecast horizon, and changes in the grid or solver precision can alter residuals. Pin a reference version, supply relevant conditions to the corrector, regenerate training references, or restrict use to supported conditions.

Environmental change can also invalidate a correction. Determine whether the change affects the reference mechanism, a local bias, or a relationship involving new inputs. A group offset may need only a narrow adjustment. Reopen the affected structure if the change goes deeper.

Record where the correction is reliable, which variations still require distributional treatment, and what finding would justify ending this division of labor. Updates can then concentrate on the part that changed.

### 7.9 Decide whether to retain, relax, or replace the reference

Keep a reference with a limited conditional correction when that combination consistently improves delivery. If errors are small but difficult to predict, compare a better representation, a distributional target, or direct learning. If the correction helps only in sample, inspect how residuals were formed and how runtime differs. If it must continually cancel a fixed term, compare removing or replacing that term.

If better correction accuracy barely changes the final result, identify which error directions matter downstream and examine the task cost. [Chapter XI](../system/learning.md) determines whether final feedback should influence learning. Make each change for a specific gap.

## 8. Retain reliable mechanisms and learn the missing parts

**Which structural or computational relationships should remain fixed, where should learning supply unknown parameters, functions, or effects, and how will the combination support the intended use?**

### 8.1 Specify what is reliable

A definition, connection between variables, conservation law, established mechanism term, state update, or mature numerical routine can be reliable within a stated scope. For each claim, identify the task requirement, conditional theoretical result, or project experience that supports it.

For a mechanism intended to describe the world, check the state, scale, environment, and external forcing. [Chapter III, Section 11.5](../formulation/properties.md#115-enforce-physical-relationships-at-the-level-where-they-hold) describes where output structures can enforce physical relationships. Here the question is whether to retain the mechanism as a working component. Knowing the form of a relationship can leave its parameters, inputs, or missing terms unknown. A known continuous structure also needs an appropriate numerical implementation.

Keeping reliable structure can preserve useful properties and reduce what limited data must identify. When a structural restriction conflicts with the target process, compare adapting or changing that structure with continually compensating for it elsewhere.

### 8.2 Choose where learning enters the mechanism

| Location | Gap it addresses | Main benefit | Conditions and costs |
|---|---|---|---|
| Estimate a quantity before applying a formula | An input, parameter, state, or forcing is unavailable directly | Reuses the known downstream calculation | Identifiability of the intermediate quantity, error propagation, and observable inputs |
| Correct the result after applying a formula | Output bias, scale, or distributional discrepancy is stable | Concentrates changes at one interface | The correction may need to compensate for complex internal error while preserving output constraints |
| Learn a missing function inside the mechanism | An unknown constitutive law, closure, interaction, or local empirical term | Directs learning at a specific missing relationship | Availability of local state and supervision, and performance once coupled |
| Keep the structure and learn coefficients or a potential | The structural relationship is known but the function is unknown | Restricts the model to an appropriate class of functions | Compatible structure and coordinates, with provision for external forcing and dissipation |
| Keep the solver and learn the dynamics | A numerical procedure exists but the rate of change is unknown | Reuses time integration and numerical computation | Function error, stiffness, stability, and the cost of repeated calls |
| Use the relationship as an additional objective | The mechanism gives a useful learning signal or constraint | Adds information beyond sparse observations | [Chapter VII](../data/pretext.md) explains its role in learning. Check actual satisfaction in the solution |

Several locations can be combined. Give every learned part a responsibility precise enough to determine its supervision, inputs, and cost.

### 8.3 Learn functions that supply missing relationships

Early hybrid models used a neural network to estimate process quantities that were difficult to derive from first principles and supplied them to a retained mechanistic calculation. Partially observed systems also required state reconstruction ([Psichogios and Ungar, 1992](https://aiche.onlinelibrary.wiley.com/doi/10.1002/aic.690381003)). This separates the unknown input from a known downstream computation.

Universal differential equations embed a learned function in an existing differential equation or scientific computation to supply a missing term ([Rackauckas et al., 2020](https://arxiv.org/abs/2001.04385v4)). Specify the known terms, unknown terms, required state, and target they jointly explain. The relevant modeling method supplies differentiation and numerical training procedures.

A neural ordinary differential equation can instead learn the continuous-time dynamics and reuse an existing differential equation solver ([Chen et al., 2018a](https://papers.neurips.cc/paper_files/paper/2018/hash/69386f6bb1dfed68692a24c8686939b9-Abstract.html)). It retains the continuous-time formulation and numerical integration. Data and structure must support any scientific interpretation or range claimed for the learned dynamics.

### 8.4 Justify the role of each part of a decomposition

Parameter changes, mechanistic terms, and a learned supplement may explain the same variation. When they can substitute for one another, specify which variation the established mechanism should explain first, which belongs to the supplement, and which quantities need an independent interpretation.

Possible choices include fixing known parameters, restricting the inputs or function class of the supplement, retaining scale or structural preferences, and acquiring observations that distinguish the parts. If prediction is the goal, compare the combinations as predictors. Mechanism discovery and parameter interpretation also require evidence for identification.

APHYNITY fits observed trajectories using $\frac{dX}{dt}=F_p(X)+F_a(X)$ and favors a small norm $\lVert F_a\rVert$ for the learned augmentation. This gives the physical component $F_p$ priority in explaining the dynamics. Existence and uniqueness of the decomposition depend on conditions on the function spaces ([Yin et al., 2021](https://arxiv.org/abs/2010.04456)). Check whether the preference is appropriate, finite observations distinguish the parts, and numerical training attains a useful solution.

### 8.5 Preserve valid structure and account for missing effects

Strong evidence for a structure can justify restricting the learner to functions that satisfy it. Hamiltonian neural networks retain Hamilton's equations and learn a Hamiltonian function ([Greydanus et al., 2019](https://papers.nips.cc/paper_files/paper/2019/hash/26cd8ecadce0d4efd6cc8a8725cbd1f8-Abstract.html)). The coordinates and target process must support that formulation, including any provision needed for forcing or dissipation.

A justified library of functions can also support discovery of unknown terms. Sparse identification of nonlinear dynamics (SINDy) uses sparse regression to identify governing equations. Its results depend on suitable measured variables, data quality, and a basis that can express the target law ([Brunton et al., 2016](https://doi.org/10.1073/pnas.1517384113)). It is a candidate when an explicit function is valuable and there is a basis for the proposed library.

Fixed structure restricts what a model can express. A soft constraint supplies a learning signal. A solver executes an operation or enforces the constraints within its scope. Choose according to the properties required, then use [Chapter III](../formulation/joint.md), [Chapter VII](../data/pretext.md), or [Chapter X](../system/interfaces.md) for the corresponding details.

### 8.6 Evaluate the full dynamics and numerical computation

A learned local quantity may affect the next state repeatedly. One-step error, rollout accuracy, long-term statistics, stability, and final control or decision quality answer different questions. Run the combined system under the intended conditions to examine which states it visits, what history it relies on, and how local errors accumulate.

[Brenowitz and Bretherton (2018)](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2018GL078510) used a multistep training objective for a physical parameterization and examined its effect when run prognostically. The relevant training evidence depends on the dynamics retained at deployment. NeuralGCM combines a solver for large-scale dynamics with learned components. Its ability to generalize to other climates also depends on the learned parts and the target conditions ([Kochkov et al., 2024](https://www.nature.com/articles/s41586-024-07744-y)).

Distinguish a discrepancy in the real mechanism from discretization and numerical solution errors. [Kochkov et al. (2021)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8166023/) retained a fluid solver and learned local approximations affected by low resolution. Record the grid, step size, tolerances, and state representation on which the learned component depends.

### 8.7 Choose between a local repair and broader relearning

Local learning can concentrate investment when the missing effect is known, state and supervision are available, and the remaining mechanism is reliable. If many terms need elaborate compensation, the necessary state is inaccessible, or the fixed relationship repeatedly conflicts with the target, compare a broader trainable structure and direct prediction.

Learning a component from scratch can still preserve units, relationship structure, computational tools, and established properties. Weigh the help each provides against the constraints it imposes on representation and execution.

Specify the retained mechanism, learning location, interpretation of parameters and added terms, deployed evolution of the system, and evidence for adoption. [Chapter X](../system/interfaces.md) develops the connections and [Chapter XI](../system/learning.md) develops joint learning.

## 9. Use models of different fidelities, costs, and origins

**What information can a cheaper, coarser, or incomplete source supply, and should the system use it for learning across fidelities, joint prediction, or statistical estimation?**

### 9.1 Define fidelity relative to the target

High and low fidelity refer to a particular quantity of interest. [Chapter IV, Section 10.6](../data/sources.md#106-combine-fidelity-levels-to-obtain-coverage-and-precision) covers acquisition across fidelity levels. Here the question is how to use those sources for learning or prediction. Grid resolution, simulation precision, search budget, experimental measurement, and computational simplification can define levels. Different sources may also use different targets, units, boundaries, or observation mechanisms.

Identify which differences approximate the same quantity and which change its meaning, measurement, or underlying mechanism. Even a high-fidelity simulation represents a simulated quantity. Predicting a real outcome requires evidence linking it to that quantity.

The value of a cheap source depends on its additional information under target conditions and its acquisition cost. Overall correlation, local variation, important tails, and shared errors can justify different uses.

### 9.2 Use the cheaper source as an input or training reference

Supply a cheap result, local state, or intermediate quantity to a new model, or use it as a reference and learn the discrepancy at the target fidelity. Specify whether the source runs at prediction time or provides offline training material.

If the cheap source gives only a coarse trend, let the model also read the original conditions. If reliability is local, retain the useful part or let the relationship vary by condition. A fixed mixing proportion, simple residual, and flexible mapping require different evidence and amounts of data.

Cheap sources can supply information in greater volume, at the cost of running them and identifying their relationship to the target. If the relationship does not reproduce, include direct learning on target data.

### 9.3 Match the joint model to the relationship across fidelities

A joint probabilistic model, autoregressive relationship, co-kriging method, or learned nonlinear mapping can link outputs at different levels of complexity. [Kennedy and O'Hagan (2000)](https://academic.oup.com/biomet/article-abstract/87/1/1/221217) modeled high-complexity outputs using cheaper evaluations. A basic two-level form is $f_H(x)=\rho f_L(x)+\delta(x)$, where the discrepancy $\delta$ is a Gaussian process independent of $f_L$.

A nonlinear or input-dependent relationship, or a cheap model that works only locally, calls for a more flexible mapping. [Perdikaris et al. (2017)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5332612/) used a relationship of the form $f_H(x)=g\big(x,f_L(x)\big)$. Their setting concerned noiseless computational outputs. Noisy measurements require a corresponding observation and probability model.

The data linking the sources determine how complex a relationship they can support. Reliable structure is valuable when high-fidelity data are scarce. If a strong assumption gives the wrong relationship, restrict the low-fidelity contribution or change the mapping.

### 9.4 Use cheap models to improve statistical estimates

When the deliverable is a population mean, probability, or other statistic, a few runs of an expensive model can be combined with a correlated cheap model to reduce estimation variance. The cheap model may be biased as a point predictor. Its value here lies in how its outputs covary with the expensive model.

Multifidelity Monte Carlo uses control variates and allocates evaluations across models. Its estimator of the high-fidelity expectation retains unbiasedness under its sampling assumptions ([Peherstorfer et al., 2016](https://epubs.siam.org/doi/10.1137/15M1046472)). The target statistic, correlation, unit costs, and sampling construction determine the gain. For two models one can estimate $\mathbb E[f_H]$ by

$$
\hat s=\bar f_H^{(n)}+\alpha\big(\bar f_L^{(m)}-\bar f_L^{(n)}\big),\qquad m>n.
$$

Draw $m$ independent inputs from the target input distribution. Evaluate the cheap model on all $m$ and both models on the first $n$. Let $\rho$ be their output correlation and $\sigma_H,\sigma_L$ their standard deviations. With $\alpha=\rho\sigma_H/\sigma_L$, the variance is $\sigma_H^2[(1-\rho^2)/n+\rho^2/m]$. For $m$ sufficiently large relative to $n$, it approaches $(1-\rho^2)\sigma_H^2/n$. At $\rho=0.95$, $1-\rho^2\approx0.10$, so in that limit about one tenth as many high-fidelity calls can achieve the same variance as high-fidelity sampling alone. At $\rho=0.7$, the reduction in the number of expensive calls is about half. The cheap evaluations still have a cost. The variance formula uses the population-optimal coefficient. When its inputs are unknown, estimate the coefficient on independent pilot draws and hold it fixed for the main estimate. Conditional on that coefficient, the estimate remains unbiased, while the achieved variance depends on the pilot estimate.

This estimates a statistic rather than substituting the cheap prediction for individual instances. Address discrepancies between the real target and the high-fidelity model separately. [Chapter VI](../data/allocation.md) addresses how many observations or evaluations to acquire at each level.

### 9.5 Align inputs, coverage, and uncertainty

Identify inputs observed at several levels, regions covered by only one source, and the mapping between outputs. Differences in sample composition can look like differences in fidelity. Overlap can identify cross-level relationships. Areas without correspondence require structure, prior information, or further data.

Estimation error propagates through a multifidelity model. If a high-level output uses a low-level prediction, decide whether a point estimate suffices or a distribution, error range, or set of scenarios must pass through. Shared data or mechanisms may correlate the errors.

Reassess the relationship in new regions, extreme states, or under new boundary conditions. Limit reuse, collect target-level anchor observations, combine sources locally, or stop using a source that adds little.

### 9.6 Compare net benefits across multifidelity designs

| Data and relationship | Designs to compare | Main tradeoff |
|---|---|---|
| A stable, simple discrepancy | Scale plus a discrepancy model, or parameter correction | Modest data needs, with expressiveness limited by the relationship |
| A complex but identifiable input-dependent relationship | Nonlinear joint model or conditional combination | More variation can be used, at the cost of data linking the sources and additional computation |
| Reliability confined to certain regions | Local use, conditional combination, or selective acquisition | Retains the useful range, provided applicability can be identified |
| A statistical target and a cheap, strongly correlated source | Control variates or multifidelity estimation | Retains expensive evaluations and trades variance against cost |
| The original source cannot run at deployment | Offline guidance, a surrogate, or an independent student | Reduces runtime dependency but requires transfer and standalone prediction |
| A weak relationship or excessive acquisition cost | Target data alone or another source | Reduces learning and maintenance across sources. Recalculate the target sample requirement |

Include acquisition, matching, training, inference, and updates across levels. Estimate cost under the actual conditions for accessing and running each source.

### 9.7 State the scope supported by multifidelity data

For adoption, identify each source's contribution, the data supporting its relationship to the others, the target of the output, and which calls inference retains. Real-world quality requires evidence linking predictions to real outcomes. For an approximation to a specified computational problem, that problem's precision and cost can settle the comparison.

Revisit correspondence and flexibility when a new cheap model arrives, target resolution changes, or a previous relationship breaks down. Keep reliable target computations and other sources, and revise the connection that changed.

## 10. Retain a solver and learn decisions within its computation

**If the problem and its solver remain useful, where can learning improve the answer by a deadline or reduce the resources needed to reach a specified quality?**

### 10.1 Define the solver's continuing responsibility

A solver may execute the final computation, generate training references, repair a starting point, solve a local subproblem, or check a result. Another option retains the algorithmic structure but learns decisions within it. Define its deployed role before choosing the learned output.

| Computational limitation | Contribution from learning or an existing model | Capability retained | Benefit to establish |
|---|---|---|---|
| A cold start needs many early iterations | Initial values, candidate solution, or solver state | Subsequent iteration and stopping checks | Savings exceed the cost of predicting and loading the state |
| Unfavorable directions, scales, or conditioning | Algorithm parameters, preconditioner, or local updates | Original problem and an applicable iterative framework | Numerical conditions hold and the complete solve improves |
| Search offers many choices and local evaluation is expensive | Branch, node, valid cut, proposal, or neighborhood selection | Valid operations, execution, bounds, and checks | Better choices improve final quality or time |
| Per-instance solving is too costly and approximation is acceptable | Finite-step unrolling, an approximate solution, or a solution operator | Optional checks, repair, and further computation | The approximation meets the requirement and follow-up costs are acceptable |
| The observation model is known but an object prior is missing | A pretrained denoiser or local use of a generative prior | Data-consistency updates and iteration | The prior suits the objects and the complete reconstruction is useful |
| A local algorithm is hard to design but executable evaluation is available | Executable program, heuristic, or update rule | Program scaffold, evaluator, and reliable solver core | Discovered changes retain their value on target instances |

These arrangements can be combined. An approximation may supply a final answer, starting point, or preconditioner. Its value depends on where the solver uses it and how the whole run performs.

### 10.2 Learn a starting state and continue with the established algorithm

A warm start may predict variable values, primal and dual states, candidate active constraints, or a feasible starting point. Check which states the solver accepts and what consistency conditions they must meet. Consider this route when repeated problems share learnable structure, cold starts are costly, and the budget permits further solving.

Distance to a reference solution, the residual after several iterations, and time to a target tolerance are different objectives. [Sambharya et al. (2024)](https://www.jmlr.org/papers/v25/23-1174.html) connected learned initializations to subsequent fixed-point iterations and examined behavior at different iteration counts. Specify the retained iteration and freedom in the initialization. [Chapter XI](../system/learning.md) and the modeling method determine the learning objective.

A learned start can amortize early iterations while retaining the ability to improve accuracy. Count the cost of obtaining reference states, predicting and loading an initialization, and constructing a valid start when problem size or constraints change.

Compare the default start, previous result, result on a similar instance, and a simple rule. A good historical state may leave little room for improvement. Predictable changes between instances can make learning worthwhile. Compare total time at equal precision or quality at the same deadline, including the model call, checks, and repair.

### 10.3 Learn parameters that govern the algorithm

Step sizes, penalties, iteration order, and update strength determine how the system solves a problem. Mechanism coefficients and unknown physical quantities determine which problem it solves. Record these separately. Sections 6 and 8 address the latter.

The design can share parameters across instances, vary them by iteration, predict them from the instance, or adjust them from the current solver state. Begin with the variation the evidence supports. A shared configuration needs few degrees of freedom. Observable instance or stage differences may justify conditioning.

[Sambharya and Stellato (2024)](https://arxiv.org/abs/2411.15717) learned a sequence during an initial phase and used fixed parameters in a subsequent phase. Continued convergence depends on the convex problems and algorithm conditions analyzed. Check permitted parameter ranges, stopping rules, and opportunities to precompute. Per-instance parameters may forfeit a factorization or cached computation shared under a fixed choice.

The benefit is improved efficiency with existing operations. Costs include parameter prediction, lost reuse, and additional conditions of applicability. Judge the complete computation. Counting learned parameters alone captures only part of its cost.

### 10.4 Improve iteration with a learned preconditioner

Preconditioning changes how an iterative method solves the original equations. For a symmetric positive definite system, the conjugate gradient error in exact arithmetic satisfies $\lVert e_k\rVert_A\le2\big(\tfrac{\sqrt\kappa-1}{\sqrt\kappa+1}\big)^k\lVert e_0\rVert_A$. For a fixed relative error bound, the worst-case iteration estimate scales approximately as $\sqrt\kappa$. With appropriate symmetric positive definite preconditioning, $\kappa$ is the condition number of the symmetrically preconditioned system. Reducing it from $10^6$ to $10^2$ would reduce the iteration count suggested by this bound to about one hundredth. Actual runs also pay to construct and apply the preconditioner. A learned approximate factorization, approximate inverse, or mapping applied to the residual can be useful even when too inaccurate to solve the problem on its own. [Li et al. (2023)](https://proceedings.mlr.press/v202/li23e.html) studied learned approximate factors. [Rudikov et al. (2024)](https://proceedings.mlr.press/v235/rudikov24a.html) combined a flexible conjugate gradient method with a neural operator (FCG-NO).

Check the system type, requirements of the actual algorithm, setup and application costs, work per iteration, and final error. Standard conjugate gradients with a fixed positive definite preconditioner and flexible variants admitting particular nonlinear preconditioners have different assumptions. Use convergence claims within the conditions of the algorithm analyzed.

Fewer iterations may yield limited hardware speedup. [Yang et al. (2025)](https://arxiv.org/abs/2510.27517) used sparse approximate inverses on graphics processing units (GPUs), applying their preconditioner through two matrix–vector products to address the limited parallelism of triangular solves. Choose a representation that suits the device.

If a strong existing preconditioner is inexpensive, check whether a learned improvement can repay setup and calls. Repeated similar systems, costly conventional preconditioning, or predictable differences strengthen the case for learning. Record the training and deployment resolutions, coefficient ranges, and boundary conditions.

### 10.5 Learn search choices while retaining valid operations and evidence

In branch-and-bound, cutting planes, local search, and symbolic reasoning, learning can choose where to work next, which valid operation to perform, or which subproblem to hand to a solver. This is promising when local choices materially affect total cost, their state is available at runtime, and predictive overhead is smaller than the benefit.

Learned branching can retain the original partition, bounding, and pruning logic. Selecting among cuts already known to be valid retains their basis for validity. Learned neighborhood selection can submit subproblems to an existing solver. Examples include learned branching choices ([Gasse et al., 2019](https://proceedings.neurips.cc/paper/2019/hash/d14c2267d848abeb81fd590f371d39bd-Abstract.html)), NeuralCut ([Paulus et al., 2022](https://proceedings.mlr.press/v162/paulus22a.html)), and learned large neighborhood search ([Sonnerat et al., 2021](https://arxiv.org/abs/2107.10201)).

State which properties survive the actual change. Reordering operations can retain the framework's completeness conditions when required coverage and valid pruning are preserved. Dropping regions, generating new cuts, or stopping early requires separate justification. Optimality of a local subproblem and the global result of a heuristic search are distinct claims.

Expert choices can provide accessible references, while actual search outcomes can supply direct feedback. A local expert score may differ from final time. Outcome-based learning requires evidence about visited states and the consequences of actions. [Chapter V](../data/supervision.md) interprets evidence and [Chapter VI](../data/allocation.md) allocates feedback opportunities. Here the decision is which computational choice to learn.

Symbolic systems can keep formal deduction while learning auxiliary constructions or proposals. AlphaGeometry combined neural proposals for constructions with symbolic deductions in its formal language ([Trinh et al., 2024](https://www.nature.com/articles/s41586-023-06747-5)). Rules, expressible statements, and verifiable conditions bound the reusable capability. [Chapter II](../formulation/candidates.md) covers candidates and [Chapter X](../system/interfaces.md) covers interfaces.

### 10.6 Amortize computation by unrolling an algorithm or learning a direct approximation

Algorithm unrolling turns a finite sequence of iterations into a trainable computation. It retains selected operations and learns weights, thresholds, transformations, or updates. Learned iterative shrinkage-thresholding (LISTA) can provide a fixed-cost approximate sparse code or initialize further iterations ([Gregor and LeCun, 2010](https://icml.cc/2010/papers/449.pdf)). [Chen et al. (2018b)](https://proceedings.neurips.cc/paper/2018/hash/cf8c9be2a4508a24ae92c9d3d379131d-Abstract.html) analyzed convergence for unfolded iterative shrinkage-thresholding algorithms (ISTA) under specified weight structures and other assumptions.

Specify the operations retained, the changes learned, and whether deployment returns a finite-step approximation or a state that permits continued solving. Continued iteration matters when precision varies or extra budget becomes available. A fixed computation can suffice when the deadline and acceptable error are known.

A learner may also approximate the solution map directly. Constructive neural combinatorial optimization can generate solutions trained against task cost ([Kool et al., 2019](https://arxiv.org/abs/1803.08475)). Examples that learn maps between input and output functions include the Fourier neural operator ([Li et al., 2021](https://arxiv.org/abs/2010.08895)) and the Deep Operator Network (DeepONet) of [Lu et al. (2021)](https://www.nature.com/articles/s42256-021-00302-5). These operators can approximate solutions over a family of problems. The original solver may supply training references, checks, or additional computation.

These methods amortize work across instances. Costs include data and learning to cover the problem family and handling constraints, scale, precision, and new conditions. If the user needs only a statistic, score, or decision, approximate that quantity. A full field, path, or structure carries its own accuracy requirements. State the discretizations, boundaries, geometries, and parameter changes covered by the claim.

### 10.7 Use an existing learned prior within a data-consistency calculation

When the observation process is known but recovering an object requires a prior, retain the measurements and forward model and use a pretrained denoiser or generative model for local iterative updates. Plug-and-play methods combine denoising with computation based on observations, allowing a prior to serve several inverse problems ([Ryu et al., 2019](https://proceedings.mlr.press/v97/ryu19a.html)).

Match the observation operator, noise meaning, object class, and model inputs. Specify when and how strongly the prior acts. A suitable prior can reduce relearning when paired primary-task data are scarce. If its preferences differ from real objects, change its scope or strength or relearn the affected part.

Count repeated model calls, observation updates, and saved state. Evaluate reconstruction quality, measurement consistency, and final use. Convergence to a fixed point, consistency with observations, and recovery of the true object answer different questions. The convergence results of [Ryu et al. (2019)](https://proceedings.mlr.press/v97/ryu19a.html) assume particular properties of the denoiser and algorithm.

### 10.8 Use language models or agents to search for reusable programs and heuristics

A language model or agent can propose programs, revise local rules, or construct heuristics. Execution results can guide further search. FunSearch combined a frozen language model with program search and systematic evaluation ([Romera-Paredes et al., 2024](https://www.nature.com/articles/s41586-023-06924-6)). ReEvo used execution performance and reflection to improve heuristics expressed in code ([Ye et al., 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/4ced59d480e07d290b6f29fc8798f195-Abstract.html)).

Specify the trusted program scaffold, permitted modifications, input and output interface, and relationship between an executable evaluation and the final goal. Search could alter a score, neighborhood, update rule, or whole algorithm. Cheap, repeatable evaluation that distinguishes consequential quality differences makes program search a candidate alongside training a predictor.

The resulting component can exploit existing code and programming knowledge and run independently. A model used only during design need not run when the selected program is deployed. Per-instance agent search has different capabilities and costs. Include candidate execution, search budget, failure diagnosis, and performance on new instances.

Execution checks establish facts about program behavior. Comparisons on target instances establish quality. If gains concentrate on the instances repeatedly used in search, a candidate changes the objective, or new dependencies exceed deployment conditions, revise the evaluation, narrow the permitted modifications, or choose another approach.

### 10.9 Choose among four complete deployment designs

| Design | Main benefit | Cost and conditions |
|---|---|---|
| Run the original solver | Preserve established semantics, implementation, and solver status | Per-instance execution meets resource and deadline requirements |
| Return the learned approximation | Amortize repeated work with predictable execution cost | Evidence covers the target range, error, feasibility, and consequences of failure |
| Check or repair an approximation | Use a fast candidate and address identifiable defects | Checks cover the properties needed, and repair costs and changes are acceptable |
| Continue solving from an approximation or with learned choices | Use data to improve efficiency and retain the option to spend more computation | The solver accepts the state and the full run yields a net gain |

Choose according to required quality, available time, solver capability, and approximation error. An already fast solver may suffice. A strict precision requirement may justify using the approximation only for initialization or a local operation. [Chapter X](../system/interfaces.md) specifies the interface. Later work on computation allocation determines what to do in advance and per instance.

## 11. Improve existing policies, controllers, and planners

**What should the existing system continue to do, how can learning change its behavior, and what evidence supports better outcomes from their combined actions?**

### 11.1 Distinguish demonstrations, a deployed base policy, and callable skills

An existing policy can supply demonstrations, initialize parameters, remain active as a base policy, or supply callable skills, search candidates, or action evaluations. Its role determines what learning can change, what remains necessary at runtime, and where improvement can come from.

Identify the shortfall. A sound basic behavior may need local compensation, action selection may lack a comparison of consequences, task conditions may have changed, or the original planner may be too slow. These findings motivate residual control, policy adaptation, learning values or an environment model, further search, or transfer.

Teachers and logs supply training evidence. The task determines what to retain at deployment. A standalone policy may suffice when the aim is to reproduce useful behavior quickly. If selection quality must improve, identify what real feedback, comparisons of alternative actions, or additional computation can contribute.

### 11.2 Keep a base policy and learn corrections in a suitable action space

Retain a base policy when it reliably performs a substantial part of the work, deployment observations support useful corrections, and the permitted corrections cover the gap. Residual reinforcement learning combines an existing controller with a learned action correction, executes $a=\pi_{\mathrm{base}}(s)+\pi_\theta(s)$, and learns from the resulting task feedback ([Johannink et al., 2019](https://arxiv.org/abs/1812.03201)).

Define the object and operation. Continuous commands may be added in suitable coordinates. Poses, paths, discrete actions, and programs may require composition, selection, or editing. The correction's range, frequency, state inputs, and constraints determine how much behavior it can change.

Building on a policy can reduce learning and exploration. It also keeps the policy in the runtime path and couples its actions to the corrector's. If the policy persistently takes the system into adverse states, critical decisions are beyond the correction's reach, or continual correction costs too much, broaden adaptation, retain only local skills, or use the policy as initialization and relearn.

### 11.3 Evaluate learning evidence against the states and outcomes of the combined policy

Actions change future observations. The combined policy needs evidence for the states it actually visits, the corrections it can make, and the time horizon that matters. Immediate action error, short-term reward, and eventual task completion are distinct objectives.

For logs from an older policy, use [Chapter V](../data/supervision.md) to establish which alternative actions have coverage and identifiable consequences. If additional interaction is allowed, [Chapter VI](../data/allocation.md) addresses obtaining feedback in the new system's states. State the scope of simulation and mechanistic evidence separately, including how model error affects planning.

Count base-policy execution, correction prediction, state estimation, planning, and permitted recovery. Under partial observation, use the records available at the actual time of action. If the system must infer state from history, specify which state estimator it retains and what it must still learn.

### 11.4 Allocate work among policy, value, environment model, and search

A design may learn the action directly, learn action or state values, or learn a model of consequences and keep a planner or search procedure. Choose according to whether the difficult part is constructing actions, comparing consequences, or organizing constrained decisions over a long horizon.

When search improves candidates and fits the budget, a learner can propose or evaluate while search refines the answer. Expert Iteration alternates planning and generalization. The model guides search, and the improved search results provide new training references ([Anthony et al., 2017](https://proceedings.neurips.cc/paper_files/paper/2017/hash/d8e1344e27a5b08cdfd5d027d9b8d6de-Abstract.html)). Distinguish the initial teacher, the changing reference during learning, and search retained at deployment.

Imitating a reliable policy can reproduce useful behavior at lower execution cost. If higher quality is also a goal, explain how new task feedback, more effective search, richer information, or a new representation can supply it. Evaluate teacher and student as the systems actually used. [Chapter VII](../data/pretext.md) covers guidance.

For the same formal objective, feasible set, and information, an exact optimum already attains the upper or lower limit for that problem. Learning may reduce computation, extend problem size, or address a newly specified objective or information set. Finite-budget planning, heuristics, and imperfect evaluations also leave room for a better decision within the original problem.

### 11.5 Retain a mechanism that can enforce constraints when required

When constraints apply to actions and future states, an existing control or optimization procedure can check, modify, or execute learned proposals. [Wabersich and Zeilinger (2021)](https://doi.org/10.1016/j.automatica.2021.109597) studied a predictive safety filter combining a dynamics model, uncertainty, and a backup policy for candidate inputs.

Record the model or error bounds, initial feasibility, terminal and backup requirements, and the deadline for each computation. Distinguish deterministic and probabilistic guarantees and apply them under their assumptions. The deployed system must also meet the observation and execution conditions.

This arrangement combines performance learning with computable constraints. It costs time to run filtering and backup behavior, maintain the model, and absorb the task cost of modified actions. If the filter frequently changes proposed actions, reconsider the learning objective, action range, or assumptions of the mechanism.

### 11.6 Choose the unit of behavior to retain

Possible units include a whole policy, local controller, planner, callable skill, or an agent's tool operation or recovery step. Specify each unit's inputs, valid states, consequences, invocation time, and environment requirements. These conditions define the scope of reuse.

Local correction or adaptation can help when target conditions resemble the original setting and a reliable process lacks a particular local effect. If a new task requires a different combination of familiar skills, learn their selection and organization. If the original procedure continually limits reachable behavior, compare broader adaptation and replacement.

Identify the action capabilities retained and the decisions open to learning. Interface and runtime design determine how skills connect, how state passes between them, when planning occurs, and how the budget is allocated. Keep the findings from [Chapter V](../data/supervision.md) about feedback and evidence for alternative actions.
