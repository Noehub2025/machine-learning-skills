# Required properties and constraints

Chapter III · [§§1–3](joint.md) · [§§4–8](structures.md) · §§9–15

## 9. Specify which transformations should preserve or change the result

### 9.1 Define the required correspondence between inputs and outputs

Let $T$ transform the input. If it changes only the representation and leaves the required answer unchanged, require **invariance**:

$$
f(Tx)=f(x).
$$

If the output must change according to a specified transformation $T'$, require **equivariance**:

$$
f(Tx)=T'f(x).
$$

Specify the transformations, the domain, and any conditions that must transform with the input. For a probabilistic prediction, the requirement can concern the transformed distribution. When several solutions are equally valid, specify how the *set* of valid solutions transforms. If several properties apply at once, check their compatibility and whether each holds globally, for a particular class of objects, or only within a stated tolerance.

### 9.2 Establish which transformations the task permits

| Transformation | Required relationship between outputs | Condition to establish |
| --- | --- | --- |
| Reorder unordered members | A group-level result stays fixed. Member-level results follow their members. | Reorder attributes, identities, connections and output assignments together. |
| Relabel graph nodes | A graph-level result stays fixed. Node and edge results follow the relabeling. | Numerical indices serve only as references. Preserve any meaningful identities. |
| Change the coordinate origin or orientation | Invariant scalars stay fixed. Positions, directions and other quantities transform according to their definitions. | Transform external fields, boundaries and reference directions whenever the change of frame requires it. |
| Reflect or flip | Impose the specified symmetry only where it applies. | Determine whether handedness, directional labels or an external reference distinguish the cases. |
| Change geometric scale or measurement units | Preserve the result or transform it according to its physical dimensions. | Distinguish changing the object from expressing the same object in different units. Adjust parameters and thresholds accordingly. |
| Change the storage order of variables or objects | Preserve the correspondence with each variable or object. | Keep type, units and semantic identity attached. Exchanging values between variables is a different intervention. |
| Rewrite or reorder an equivalent output | Accept all representations the task treats as equivalent. | Define equivalence and retain the identities and details that users need. |
| Change the sampling or discretization | Represent the same underlying object to the specified resolution and tolerance. | Account for changes in information, quadrature or sample weights, coverage and numerical error. |

An exact, well-established symmetry is a candidate for direct enforcement. A relationship that holds only in context can instead be made conditional, restricted to its valid domain or encouraged through a soft penalty.

### 9.3 Choose where to implement the property

| Approach | When it is plausible | Benefit and tradeoff |
| --- | --- | --- |
| Canonicalize the input | Equivalent inputs have a stable, reproducible representative. | Reuses an existing predictor and reduces variation. Check uniqueness, continuity, information loss and the inverse transformation needed for output. |
| Construct invariant or relative features | The proposed features distinguish all cases that matter downstream. | Removes nuisance variation. Check whether a discarded direction, scale or identity is needed later. |
| Augment the training data | Transformed inputs and their corresponding labels can be produced correctly. | Expands coverage. Its effect depends on the transformation range, sampling cost and behavior the model actually learns. |
| Enforce invariance or equivariance by construction | The property is reliable and a suitable architecture exists. | Enforces the property under its assumptions. Check expressive capacity, cost, preprocessing and postprocessing. |
| Use a consistency objective or soft regularizer | The relationship is approximate or departures should remain possible. | Uses the relationship, including on unlabeled transformations. Choose the penalty and examine residual violations and task quality. |
| Transform, invert the output transformation and combine | A working predictor is available and repeated inference is affordable. | Reduces sensitivity to representation. Check transformation coverage, inverse mappings, cost and the validity of combined discrete outputs. |
| Reconcile, project or check the final output | An explicit operation can reconcile outputs, or a checker can detect violations. | Reuses components. Measure the size and effect of corrections, feasibility and per-case cost. Specify what happens when a check fails. |

[Chen et al. (2020)](https://proceedings.neurips.cc/paper_files/paper/2020/hash/f4573fc71c731d5c362f0d7860945b88-Abstract.html) analyze the statistical effects of augmentation using group actions. Augmentation can improve coverage while a consistency objective guides learning and a suitable architecture enforces the specified symmetry.

For a finite group $G$, let $\rho_{\mathrm{in}}$ and $\rho_{\mathrm{out}}$ denote its actions on inputs and outputs. If the output is a vector space on which the group acts linearly, averaging correctly aligned predictions over the entire group gives an equivariant map:

$$
\bar f(x)=\frac{1}{|G|}\sum_{g\in G}\rho_{\mathrm{out}}(g)^{-1}
f\!\left(\rho_{\mathrm{in}}(g)x\right).
$$

The trivial output action gives an invariant map. Direct evaluation takes one model call per group element. Sampling a subset reduces cost but can leave discrepancies between transformed predictions. For discrete structures, the combination rule must still produce an admissible output. If a final projection must also be equivariant, the transformation must preserve the correspondence between feasible sets, projection criteria and any tie-breaking decisions.

### 9.4 Check the stability and information loss of canonicalization

Sorting, centering, choosing a reference frame or aligning geometries can make equivalent cases look alike. Examine what happens to nearby inputs, particularly near symmetries, ties and degeneracies. A small perturbation can change the selected representative abruptly. [Dym et al. (2024)](https://proceedings.mlr.press/v235/dym24a.html) characterize limits of continuous canonicalization for particular group actions and develop weighted frames. Depending on the task, compare one frame, several frames, a weighted combination, or a directly equivariant computation. If an output must return to the original position or orientation, preserve the transformation required to recover it. Retain absolute direction, identity or scale wherever the task uses it.

### 9.5 Treat monotonicity, stability and additivity as separate requirements

* **Monotonicity** specifies the direction in which an output can change with one input over a stated domain while other conditions are held fixed.
* **Stability or continuity** specifies how much an output, score or cost may change under an admissible perturbation. A numerical tolerance requires a distance and a bound.
* **Additivity** specifies how a total relates to its components.
* **Conservation laws, boundary conditions and symmetry relations** specify analytic or compatibility conditions for the corresponding objects.

Locate each property on the correct quantity. A rule about a predicted mean, a probability, a discrete decision or a system's response to an action has different implications. In particular, a monotone predictor does not establish a monotone causal effect. If the intended constraint concerns the effect of taking an action, establish which comparison the observations support ([Chapter V, §11.3](../data/partial.md#113-establish-identification-and-support-for-alternative-actions)) before imposing it. Deep lattice networks can enforce monotonicity in specified inputs by constraining their component functions ([You et al., 2017](https://proceedings.neurips.cc/paper/2017/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html)). Check the domain, which variables remain fixed, and compatibility with transformations before and after the network. At a tie or decision threshold, a discrete choice may legitimately change abruptly. Specify separately the required stability of scores, costs or choices. [Section 5.5](structures.md#55-resolve-symmetry-and-identity-according-to-the-required-output) covers ties between symmetric objects.

### 9.6 Trace the property through the complete computation

Inspect positional encodings, masks, truncation, batching or partitioning, sampling, normalization, randomness, numerical precision and final output conversion. Record the formal property, numerical tolerance and measured task error separately. For stochastic execution distinguish pathwise comparisons using appropriately coupled randomness from comparisons of output distributions. State the domain and tolerance of any approximate property.

If a mismatch first appears in preprocessing or output conversion, examine that operation before replacing the model. If the symmetry itself identifies cases that need different answers, narrow its domain or retain the missing condition. If the symmetry fits the task but the model cannot represent the relevant distinctions, compare more expressive representations or architectures that preserve it.

## 10. Preserve the statistical dependence required by downstream calculations

### 10.1 Work back from the calculation to the dependence it requires

Distinguish shared inputs, shared parameters, correlated prediction errors and conditional dependence between the unknown outcomes. When errors coincide, investigate common missing inputs, systematic bias, the data collection process and residual randomness. [Chapter I, §6](targets.md#6-decide-how-much-information-the-output-should-retain) distinguishes point estimates, probabilities, quantiles and distributions. Here the question is which objects, times and conditions those quantities must cover together. An expected sum of itemwise costs can be evaluated from the requisite marginals. Joint events, aggregate tail risk, nonlinear functions of several variables and multiple coherent output modes may require additional dependence information.

Start with a relevant joint event probability, moment, interaction or shared factor if it suffices. A general joint representation is worth considering when the distribution must support several thresholds, constraints or downstream uses. Once the required dependence is known, [Chapter VIII, §11.3](../models/representation.md#113-distinguish-multiple-predictions-from-a-joint-probability-law) addresses whether the proposed model outputs can represent it.

### 10.2 Compare representations of dependence

| Representation | Conditions favoring it | Consequences |
| --- | --- | --- |
| Marginals plus a known calculation | Marginals suffice for the intended calculation. | Economical to estimate and maintain. Document the objective and conditioning information for which they suffice. |
| Correlations, low-rank factors or selected dependence parameters | A compact structure describes the main sources of joint variation. | Reduces high-dimensional estimation demands. Check tail dependence, nonlinearity and multiple modes. |
| Marginal models plus a copula | Marginal predictors and dependence structure can be estimated or reused separately. | Choose the dependence family and handle distributional transforms and discrete margins correctly. |
| Conditional chain or autoregressive factorization | Conditional predictions are available and sequential computation is affordable. | Defines a joint distribution. Earlier prediction errors and serial computation can affect performance. |
| Shared latent variables, joint generation or scenario models | The task uses complete alternative outcomes or high-dimensional joint draws. | Supplies samples for complex calculations. Check validity, mode coverage and sampling cost. |
| Graphical models, probabilistic factors or structured energy functions | Local interactions and global compatibility admit a useful factorization. | Restricts interactions using known structure. Normalization, inference and sampling costs depend on the model. |

[Salinas et al. (2019)](https://papers.neurips.cc/paper_files/paper/2019/hash/0b105cf1504c4e241fcc6d519ea962fb-Abstract.html) use a low-rank Gaussian copula process for high-dimensional forecasting. Its suitability elsewhere depends on whether the compressed representation preserves the dependence the intended calculation uses. A latent-variable model, diffusion model or flow can also generate complete scenarios. [Chapter II](candidates.md) covers generation and search. Here each draw must carry a consistent interpretation across the objects and times it contains.

### 10.3 Distinguish a conditional factorization from temporal or causal order

The chain rule admits different orderings of the same joint distribution. Choose an order based on known structure, difficulty of estimating the conditionals, opportunities for parallel computation, how partial outputs become complete, and runtime cost. Real-time prediction restricts the information available at each decision. A computational ordering used solely to represent joint outcomes still matters in a finite model with a limited search budget.

Earlier components may be observed, proposed or sampled. Fixing their values gives a conditional distribution for the remaining components. To draw a complete joint sample, sample each unknown component along the same conditional path. Keep different paths distinct when retaining alternative draws. If the task only compares complete outputs, a structured score, such as a structured large-margin predictor, can be sufficient ([Tsochantaridis et al., 2005](https://www.jmlr.org/papers/v6/tsochantaridis05a.html)). Probability and risk calculations require outputs with the corresponding statistical interpretation.

### 10.4 Retain correspondence across objects and time in each scenario

A scenario represents one possible joint outcome with its objects, times, conditions and any shared latent variables. Quantities with the same scenario index must come from a specified joint mechanism. Shared latent states, joint residuals, entire trajectories, dependence factors and conditional chains are possible constructions. Drawing each component independently from its marginal imposes independence under the stated conditioning information.

Entire forecast paths support aggregation over time, threshold-crossing events and sequential decisions. DeepAR generates future paths for an individual series autoregressively ([Salinas et al., 2020](https://doi.org/10.1016/j.ijforecast.2019.07.001)). Producing coherent *cross-series* samples requires an explicit dependence mechanism. When the distribution has several modes, pointwise averaging, choosing the best component separately or independently repairing parts can produce an outcome inconsistent with any one mode. Reassess the feasibility and probabilistic meaning of the combined result.

State the sampling distribution and weights when using scenarios to calculate probabilities or expectations. Scenarios generated to cover modes, stress extreme conditions or produce candidate solutions can serve those purposes directly. Selection, deduplication and targeted sampling change observed frequencies. Probability estimates then need a justified sampling and weighting procedure.

### 10.5 Assess support, dependence and probabilities separately

Establish which combinations the model can produce and whether they are feasible. Assess the dependence the task needs, including joint movements, tails, mutual exclusion and compound events. To assess calibration, compare the probabilities assigned to the relevant events with how often those events occur in comparable cases. Feasible samples can concentrate in the wrong region, and accurate marginal probabilities can give poor joint-event estimates if the dependence is wrong.

Projection, reconciliation, filtering or conditioning can change the distribution used downstream. Describe the resulting distribution and its use. [Rangapuram et al. (2021)](https://proceedings.mlr.press/v139/rangapuram21a.html) incorporate sample reconciliation into hierarchical probabilistic forecasting. Check both the aggregation relationships enforced and the probabilistic quality of the resulting forecasts.

### 10.6 Match joint complexity to the intended use

As the number of objects, time span and density of relations grow, consider dependence within groups, sparse edges, low-rank factors, hierarchical scenarios, local conditionals or a few global variables. State which forms of joint variation each approximation omits. A few aggregate statistics may be learned directly or estimated from targeted samples. Several distinct joint calculations may warrant richer scenarios and interfaces. When errors arise mainly from an unobserved common cause, compare adding a measurement or modeling a shared state before investing in a more complex distribution.

## 11. Enforce constraints on the complete result

### 11.1 Identify the quantity subject to the constraint

A rule can describe a latent state, a noisy measurement, a forecast statistic, a complete scenario, a plan or an executed action. Identify that quantity before extending the rule to a prediction. A deterministic linear equality passes to expectations conditioned on the same information. For nonlinear relationships, derive the implications for means, quantiles and samples separately. A law obeyed by the physical system can appear violated in observations because of measurement error, omitted components or boundary conditions.

Specify each constraint, the affected objects, its domain, the evidence for it, the tolerance and the response to a violation. A preference or approximate regularity can carry a penalty. A hard requirement needs a mechanism that produces or accepts only admissible results and a defined response if none can be delivered. Distinguish constraints that must hold for every instance or scenario from those that hold in expectation or with a specified probability. A solver acting on estimated parameters enforces constraints for those estimates. If the requirement concerns the unknown real outcome, use the acceptable risk and error to determine which uncertainty, dependence, scenarios or new observations the design needs ([Chapter I, §6](targets.md#6-decide-how-much-information-the-output-should-retain) and §10 above).

### 11.2 Choose a representation that preserves the shared conditions

| Constraint | What the complete result must retain | Candidate mechanisms |
| --- | --- | --- |
| Mutual exclusion, uniqueness or matching | Identities, assignments and cardinalities | Admissible representations, matching algorithms, restrictions during construction or complete checks |
| Shared capacity, budget or resources | Consumption by all participants, available quantities and prior commitments | Joint optimization, coordinated subproblems, feasible parameterizations or remaining-capacity accounting |
| Logical implications or structural compatibility | Conditions between variables or labels, including exceptions | Logical representations, structured inference, semantic training signals or verification |
| Executable action sequences | Transitions, prerequisites and resources used across steps | Stateful construction, planning, receding-horizon coordination or pre-execution checks |
| Hierarchical totals | Current membership, aggregation weights and values at each level | Generate bottom-level values and aggregate, compute dependent quantities, or reconcile forecasts |
| Monotonicity, order or bounds | Input domain, conditioning variables and output semantics | Constrained functions, sorting or projection, training criteria and checks |
| Conservation laws, equations or boundary conditions | Degrees of freedom, sources and sinks, initial and boundary values, and discretization accuracy | Analytic construction, conservative numerical schemes, residual-based learning, solving or verification |
| Consistency across views or representations | Object correspondence, coordinate transformations and information visible in both views | Shared state, alignment, correspondence constraints or joint reconstruction |

The mechanism responsible for a global requirement must cover all participating objects, including those on opposite sides of a partition.

### 11.3 Decide where to impose the constraint

[Chapter I, §2.6](targets.md#26-assign-responsibility-for-structure-constraints-and-known-computation) distinguishes a penalty that discourages violations from a construction that ensures feasibility and a check that detects failure. Their roles can be combined.

| Location | When it is useful | Conditions and costs |
| --- | --- | --- |
| Admissible representation or parameterization | Free variables can express the required feasible outputs. | Check coverage of feasible results, variable transformations and the complexity of expressing partial structures. |
| Model architecture | A reliable property can be preserved throughout the mapping. | Check the resulting function class, numerical implementation and the full input–output path. |
| Deterministic calculation or completion | Known relations determine some quantities from others. | Establish existence, uniqueness where needed, precision and sensitivity to earlier errors. |
| Training objective or soft penalty | A rule supplies a useful signal or controlled deviations are acceptable. | Examine the weight, sampled domain, optimization and violations that remain after training. |
| Constrained solver or inference layer | Constraints can be specified and a suitable solver is available. | Account for per-case cost, infeasibility, solver status and tolerances. |
| Output reconciliation or repair | Existing predictions are useful and can be adjusted into the feasible region. | Assess the meaning and quality of the adjusted output and the time available for correction. |
| Acceptance check and fallback | An executable test can verify a required property. | Specify coverage, false acceptance or rejection, latency and what the system returns after failure or an inconclusive result. |

Semantic Loss derives a training signal from the probability mass assigned to assignments that satisfy a logical formula ([Xu et al., 2018](https://proceedings.mlr.press/v80/xu18h.html)). OptNet embeds constrained optimization within a model ([Amos and Kolter, 2017](https://proceedings.mlr.press/v70/amos17a.html)). For either approach, state which rule applies to which quantity and which component is responsible for enforcing the final requirement.

### 11.4 Distinguish exact completion, finite correction and a final solve

If equations determine some variables from the others, predict the free variables and solve for the rest. Remaining inequalities or other conditions may require correction, constrained optimization or a final check. DC3 combines partial prediction with equality completion and inequality correction ([Donti et al., 2021](https://arxiv.org/abs/2104.12225)). Equality completion requires a solvable subsystem. A finite number of correction steps calls for a measurement of residual violations and task quality at the actual deadline.

Large corrections can justify training the predictor through the correction, improving initialization, retaining several candidates or using a more reliable solver. [Chapter II](candidates.md) develops the corresponding construction, search, repair and stopping decisions.

### 11.5 Enforce physical relationships at the level where they hold

A physical law may govern a continuous system, a discrete update, a local cell, a boundary flux or an aggregate. Identify the known relationships, unknown parameters, measurement errors and omitted parts of the system. Physics-informed neural networks train on differential-equation residuals, observations and initial or boundary conditions ([Raissi et al., 2019](https://doi.org/10.1016/j.jcp.2018.10.045)). The locations at which residuals are sampled, the scaling of the equations and the domain of the solution affect optimization. [Krishnapriyan et al. (2021)](https://proceedings.neurips.cc/paper/2021/hash/df438e5206f31600e6ae4af72f2725f1-Abstract.html) document failures and remedies in particular settings.

When a relation admits an analytic construction, compare a conservative parameterization, deterministic completion or a fixed constraint layer. [Beucler et al. (2021)](https://gentinelab.eee.columbia.edu/sites/gentinelab.eee.columbia.edu/files/content/PhysRevLett.126.098302.pdf) enforce particular analytic constraints through architecture. Record the specific relation, transformations of the variables and numerical precision. A law that holds in the continuous model can be lost during discretization, interpolation, rounding or boundary handling.

Distinguish equation residuals at sampled points, solution error over the domain, conservation error and multi-step behavior. Requirements for whole-domain accuracy or long-term stability need corresponding numerical or physical evidence. Compare residual-based learning, analytic enforcement and a retained numerical solver on the range and budget relevant to the task.

### 11.6 Resolve conflicting, uncertain or changing constraints

Check that all conditions can hold for the current input. A rule revision, unit mismatch, measurement error, missing object or incorrect link can turn a valid specification into an infeasible instance. Verify definitions and inputs first. Then use task-approved tolerances, explicit slack, a priority among constraints or further observations. The task determines which conditions may be relaxed and the cost of doing so.

A penalty weight, projection distance or reconciliation cost also determines which objects absorb a correction. Inspect who bears the change and how it affects other required uses. When a constraint changes, locate every representation, architecture, solver and acceptance check that encodes it. Frequently changing conditions can often be supplied explicitly as inputs or runtime rules, reducing the need for retraining.

## 12. Decompose computation and execution around the necessary relationships

### 12.1 Identify what must cross a boundary

Before partitioning by object, region, time interval, hierarchy or stage, identify cross-boundary observations, objective terms, shared random factors and constraints. If fixing boundary conditions makes the objective separable and the feasible set a product of local feasible sets, the resulting subproblems can be solved independently. If those conditions remain unknown, a coordinator can select them and call the local solvers. Even disconnected graph components may share a budget, a latent environment or a final performance requirement.

A joint solution can reuse reliable local predictors, rules and solvers. A single model spanning all objects is warranted when it can obtain and use the required information more effectively.

### 12.2 Compare centralized and decomposed solutions

| Arrangement | When to consider it | Benefit and tradeoff |
| --- | --- | --- |
| Centralize the full group | Interactions or shared constraints are dense and the full instance fits the budget. | Direct access to information and the joint objective, at the cost of gathering inputs, waiting, memory and computation. |
| Solve partitions independently and combine | Fixed boundary conditions eliminate cross-partition dependence, or the approximation is acceptable. | Permits parallel execution, reuse and incremental updates. Identify the omitted interactions and their effect. |
| Combine local computation with a global summary | Most work is local and a small amount of global information suffices. | Reduces communication and computation. Check the summary retains critical identities, extremes, counts or conflicts. |
| Solve locally and coordinate iteratively | Subproblems are tractable but shared variables or resources must agree. | Reuses local solvers. Account for communication, repeated solves, stopping criteria and final feasibility. |
| Allocate at a higher level and refine locally | Higher-level decisions assign scope or resources and lower levels determine details. | Controls problem size at each scale. Check whether the allocation is realizable and whether local findings can revise it. |
| Retain boundary variables or alternative partial solutions | A limited interface suffices to connect partial results. | Preserves useful combinations. Boundary width, candidate counts and intermediate storage can grow quickly. |

Start with arrangements that can use reliable existing components. If partitioning fails mainly at a boundary, improve the interface or coordination first. Dense interactions across many boundaries can justify solving a larger group jointly.

### 12.3 Give the next stage the information it needs

An interface can convey identities, local costs, feasible alternatives, resource use, boundary states, shared scenarios and unresolved conflicts. Specify the downstream decision each item supports. Passing only the local optimum works when it cannot preclude a better overall solution or the local problem can be solved again. Shared resources, compatibility constraints or ties may warrant passing alternatives, a cost function, or responses indexed by boundary conditions. The extra computation and storage preserve choices for the coordinator.

For a linear expectation, the relevant conditional means can suffice. Joint tails or correlated changes can require a dependence model or shared scenarios. Samples generated independently in different components must be linked according to the stated dependence assumption. Distinguish variables still open for revision from actions already executed, results already published and resources already committed.

### 12.4 State what coordination establishes at termination

Dual decomposition can combine existing solvers by coordinating copies of shared variables through adjusted local objectives. In the construction studied by [Rush et al. (2010)](https://aclanthology.org/D10-1001/), if the subproblems are solved optimally for the same dual variables and their solutions agree on the required shared variables, they give a feasible optimum of the original problem. Without agreement, a valid dual value bounds the optimal objective. Comparing that bound with the objective of a feasible solution bounds its suboptimality. Approximate local solutions alone need not supply the required dual bound.

Record local solution accuracy, agreement, feasibility of the assembled output, any certificate of global optimality and the time limit. For integer, nonconvex or relaxed problems, identify precisely which problem a bound or certificate concerns. If disagreement remains at the deadline, the system can continue coordination if allowed, invoke a full solver, return a feasible incumbent or report the unresolved status permitted by the task. [Chapter II](candidates.md) covers stopping and fallback.

### 12.5 Distinguish task relationships from computational connections

Sampling, sparse connections, windows, partitions, low-rank summaries and hierarchical compression can reduce computation. For each approximation, state which relationships remain, which are weakened and how many steps are needed to bring information to the final decision. A real relationship between objects, a communication path in a model and a link available to the deployed system can describe three different things. Additional computational edges can carry distant information without being presented as observed relationships. Assess the consequences of removing edges against the task objective. Connectivity alone does not establish that the necessary distinctions can be transmitted.

Measure end-to-end cost at the relevant object and edge counts, densities, sequence lengths, boundary sizes and iteration counts. Include acquisition, synchronization, communication and final checks. Use compression when it preserves the information required for decisions. When errors concentrate on the relationships that were compressed, restore the relevant information or change the partition.

### 12.6 Choose centralized or decentralized execution from information availability

Specify what each decision maker observes, when it becomes available, who can communicate and when each must act. Central coordination is plausible when information arrives in time and shared objectives or constraints need a common decision. When participants must act on local observations, coordination can rely on available public state, prior agreements, local messages or explicit resource allocations. Include message delays, losses and asynchronous execution.

Centralized training with decentralized execution allows richer information during training while restricting deployed policies to locally available inputs ([Lowe et al., 2017](https://arxiv.org/abs/1706.02275)). Establish that local inputs suffice for the intended behavior. Where another participant's current state is essential, specify a real observation, message or permitted coordination procedure. When one participant's action affects another participant's outcome, preserve the relevant joint actions and scope of interference ([Hudgens and Halloran, 2008](https://pmc.ncbi.nlm.nih.gov/articles/PMC2600548/)). This chapter identifies what must be recorded or handled jointly. [Chapter I, §9](teaching.md#9-establish-evidence-for-the-proposed-improvement-in-actions) and the evaluation design establish what comparisons between alternative actions the evidence supports.

## 13. Plan for changes in scale, structure and available information

### 13.1 Identify which aspects of the task could change

| Change | What to examine | Design choices to revisit |
| --- | --- | --- |
| Number of objects, sequence length or hierarchy depth | Output cardinality, required history, information compression and total computation | Variable-size representations, retained state, partitioning or coordination |
| Edge density, node degree or interaction distance | Meaning of aggregation, propagation range, communication bottlenecks and cost | Normalization, relation range, global paths or decomposition |
| New topologies and local structures | Whether training covered the relevant interactions | Broaden structural coverage, revise relation features or supply a known mechanism |
| New objects, types or memberships | Available attributes, type semantics and mapping to the hierarchy and constraints | Shared functions, conditioning on type or updated mappings |
| Time frequency, resolution or sampling density | Physical extent, units, observation precision and cost | Temporal or spatial scales, weights, sampling or multiscale processing |
| Missing objects, edges or modalities | Meaning of the missingness and what can still be inferred | Missingness indicators, conditional processing or additional observations |
| Changing relationships or rules | Current version, effective time and earlier commitments | Time-indexed relations, incremental computation or renewed coordination |

Use changes that the project expects. A fixed structure can be appropriate when the task actually fixes that aspect of the input or output. Record its range of applicability.

### 13.2 Distinguish input compatibility, structural guarantees and predictive quality

Accepting variable-length inputs establishes an interface and a way to compute. Permutation equivariance establishes how outputs transform when the same objects are reordered. Neither establishes accuracy on a larger population or a different topology. In graph learning, a model that fits training graphs can perform poorly on larger graphs when the distribution of local structures changes ([Yehudai et al., 2021](https://proceedings.mlr.press/v139/yehudai21a.html)). Determine whether scale brings more instances of familiar structures or introduces unseen degrees, distant interactions, extreme combinations or new local patterns.

Apply the same distinction to a pretrained model. Moirai supports forecasting across frequencies and varying numbers of variables ([Woo et al., 2024](https://proceedings.mlr.press/v235/woo24a.html)). Before reuse, check variable semantics, elapsed time, information available at prediction, output dependence and actual deployment scale. Pretraining can reduce what the project must learn while still leaving these conditions to verify.

### 13.3 Choose what to share from the information available on first use

Distinguish a known training object with an unknown label, a new object joining a known network, an entirely new group, and an object whose attributes or relations become available progressively. A separate learned representation per identity can serve stable objects with sufficient history. A function of attributes and neighbors can extend to unseen objects when those inputs are available. GraphSAGE learns neighborhood aggregation functions for this purpose ([Hamilton et al., 2017](https://arxiv.org/abs/1706.02216)).

For each new object, establish whether a description, history, neighborhood and meaningful identity are known before the first answer. When a crucial input is missing, compare a predictor that uses the available attributes, components selected by information availability, obtaining more information, or another task-approved response. Record subsequent adaptation separately. Objects of the same type may share a mechanism, but identity-specific regularities need attributes, history or genuine identifiers. If node numbers and row indices are merely addresses, relabeling them must preserve the appropriate output correspondence.

### 13.4 Handle missing observations, evolving relations and incremental updates

Distinguish an observation that has yet to arrive from an inapplicable measurement, a temporarily inaccessible value, a delayed record and an object that has left. Zero, no event, no edge and unknown have different meanings. When observation depends on the underlying state, the available measurement times, coverage and missingness patterns may themselves be informative. Check how collection changes in deployment.

Record the effective time and update rule of dynamic relations. An event may require only a local state update, or it may affect the entire group through information propagation, shared normalization or global constraints. Specify which objects, history and versions a cached state or relation summary depends on. A change affecting a common summary, joint probability or shared budget can invalidate caches elsewhere. If all outputs are due for the same instant, align their time stamps and versions.

When membership or hierarchy changes, revisit counts, totals, capacity, candidate correspondence and assignments. Treat already executed decisions as conditions for the remaining solve.

### 13.5 Establish the supported scale from actual delivery requirements

Record expected and permitted object counts, lengths, relation densities, maximum output counts and deadlines. These affect output slots, candidate retention, caches and joint solver size. Include high-degree nodes, long histories and severely unbalanced groups where they can occur.

With incremental delivery, release a part once its dependencies have been resolved. A genuinely shared constraint may require final coordination before release. Computational minibatches can reuse hardware while preserving the logical group and context needed for a decision. If errors at larger scales concentrate on compressed features, long-distance relations or boundary conflicts, compare additional representation capacity, improved communication paths or a different partition, respectively. If the critical structure is absent from the available evidence, identify which examples, rules or verifiable mechanisms would support it.

## 14. Use the evidence to select a structural design

### 14.1 Locate a problem at the decision that could change it

| Finding | Change worth considering first | Evidence informing the choice |
| --- | --- | --- |
| One object receives conflicting results in separate records | Unify identity and prediction scope. Preserve the necessary history. | Object correspondence, time span and data audit |
| Aggregation removes a decisive distinction | Retain members, relationships or a multiscale interface. | Information before and after aggregation and the final errors |
| Enumeration order changes the answer | Identify meaningful order and correct the affected mapping end to end. | Task definition, equivalent transformations and property checks |
| Adding, removing or regrouping members gives unexpected results | Inspect counts, normalization, context and group boundaries. | Meaning of actual membership changes and intended output use |
| A decision fails without information from other objects | Enlarge available context or supply the relevant relationships. | Availability at use, comparisons of information sets and evidence for the relation |
| Adding relationships reduces quality | Revise relation type, confidence, direction or scope. | Erroneous or missing relationships and the affected objects |
| Relevant distant information has little effect | Change propagation paths, hierarchy, summaries or the jointly processed group. | Required dependence and the actual path to the decision |
| Distinct structures collapse to the same representation | Compare more discriminating representations or structural attributes. | Distinctions the task requires and the model can express |
| Individually adequate outputs violate a shared constraint | Introduce joint solving, reconciliation or a feasible parameterization. | The complete feasibility condition and where violations occur |
| Useful marginal probabilities give distorted scenarios or tail risk | Retain the necessary joint quantities, conditionals or scenarios. | The downstream calculation, jointly observed outcomes and probability quality |
| Reconciliation degrades a required output | Revisit adjustment costs, input quality or how training uses reconciliation. | Distribution of corrections, final costs and independent uses |
| A soft penalty leaves unacceptable violations | Compare construction, constrained solving, exact completion or final checks. | The property, tolerance and actual time limit |
| An imposed property suppresses legitimate changes | Narrow the transformation domain, retain the relevant conditions or revise the property. | Task semantics, boundaries, identities and valid inputs |
| The design fails under a new scale, relation or missingness pattern | Revise sharing or update scope, or improve coverage. | Deployment conditions, structural changes and where errors occur |
| Quality is adequate but the system misses its deadline | Compare local computation, compression, decomposition and coordination. | End-to-end latency, memory, communication and quality costs |

Several explanations can fit the same observation. First use existing evidence to check definitions, correspondence and comparable conditions. Then choose the technical comparison that can best distinguish the remaining explanations.

### 14.2 Explain how the required relationship could improve the delivered result

A larger context may supply complementary information. Parameter sharing may reduce repeated learning. A dependence model may preserve joint scenarios. A constrained solver may rule out inadmissible outputs. A decomposition may reduce the cost of reaching a given quality. Name the proposed mechanism and compare complete designs under common task requirements. Document differences in available information, capacity and resources. If the recommendation depends on the *relationship itself*, select a comparison that distinguishes its contribution from extra fields, a larger model or additional computation.

Assess the mathematical property and the task outcome separately. A property check tests the requested transformation, constraint or consistency relation on the cases examined. Task performance establishes whether the choice is worthwhile in use. Limit any claim of an approximate, local or finite-precision guarantee to the supported domain and tolerance.

### 14.3 Record the structural decision

| Decision | Information to retain |
| --- | --- |
| Units and boundaries | Real entities, available context, predicted outputs, jointly determined actions, time span and delivery point |
| Relationships and sources | Known, observed or inferred relations, with identities, types, directions, effective times and confidence conditions |
| What must be joint | Shared observations, mechanisms or parameters, dependence between uncertain quantities, and outcomes that must be solved together |
| Organization and interfaces | How sequences, sets, hierarchies, graphs or spatial structures fit together and what each interface retains |
| Properties and enforcement | Transformation law, hard conditions, approximate regularities, tolerances and the component responsible |
| Execution and range of use | Centralized or decentralized operation, visible information, communication, updates, supported scales and missingness |
| Choice and evidence | Benefits, costs, strongest alternative, unresolved conditions and findings that would change the decision |

A local decision on a unit, relationship, or required property can close once its conditions of use are clear. When it changes what a component learns or how inference produces the result, compare the affected choices together in §15.

## 15. Compare complete designs across the three chapters

Here a complete design specifies what each component learns, how inference turns its outputs into the deliverable, and which relationships or constraints that procedure must preserve. Compare that combination with the strongest alternative under the same requirements. For a local revision, carry forward settled choices and reopen only those affected by the change.

### 15.1 State the mechanism behind the expected improvement

A proposed design might use information the existing system overlooks, reuse an existing capability, obtain supervision that better distinguishes important errors, assign known calculations to a reliable mechanism, retain a statistic or dependence required for decisions, improve candidate generation or selection, focus learning on distinctions that affect the final cost, or move work offline. Retaining computation at prediction can instead let the system adapt to an individual case. Specify when any additional information is available, the cost of the change and the evidence for each premise.

### 15.2 Recognize equivalent formulations

Compare the information, admissible functions, constraints and full objectives. If these agree and one full objective is a positive constant multiple of the other plus a parameter-independent constant, the optimal solutions coincide. This does not cover rescaling only one term of a regularized objective. Equivalent optima can also have different numerical conditioning, optimization trajectories and costs under finite computation. Allocate comparisons according to whether the open question concerns the mathematical solution or the cost and quality of reaching it.

### 15.3 Identify which decision to reopen

For learning targets and interfaces, use [Chapter I, §4.6](targets.md#46-locate-the-limitation-before-changing-the-target-interface-feedback-or-solver). For the information retained or the basis for a decision, see [§6](targets.md#6-decide-how-much-information-the-output-should-retain) or [§11](teaching.md#11-record-the-learning-target-decision), respectively. For candidate sources, generation, search, selection, verification and repair, use [Chapter II, §13.4](coverage.md#134-match-the-observed-limitation-to-a-design-change). For processing scope, relationships, dependence and coordination, use §14.1 above.

The same symptom can arise at different stages. If individual predictions are reliable but the combined result is poor, the learned output may omit a required dependency ([Chapter I, §6.7](targets.md#67-preserve-dependencies-required-by-joint-operations)), the candidate pool may contain no admissible combination ([Chapter II, §13.2](coverage.md#132-define-candidate-coverage-using-the-tasks-acceptance-criteria)), or the final solve may fail to enforce a shared constraint (§11 above). Use existing evidence to distinguish missing information, missing candidates and inadequate coordination before changing the design.

### 15.4 Compare the complete result and state the strength of the conclusion

Hold the required result and actual resource limits fixed. Cover the costs of acquiring information, producing supervision and labels, fitting and updating the model, generating candidates, searching and solving per instance, and verifying, repairing or retrying. Include any independently required intermediate outputs. When a large language model, agent, tool or reference collection produces training material ([Chapter I, §8](teaching.md#8-produce-labeled-training-data-with-llms-and-agents)), identify what it supplies, which design depends on it, the costs of producing, verifying and updating it, and the evidence for expanding production.

The evidence can support adoption under specified conditions, priority for a quality–cost comparison, retention of an alternative pending a specific prerequisite, or a change to the learning target or inference procedure. Name the finding that warrants the conclusion.

### 15.5 Combine the three design records

1. **Learning.** [Chapter I, §11.2](teaching.md#112-record-six-aspects-of-the-decision) records the delivery requirements, what each component learns, what its output retains and how it is used, the learning signal, the expected mechanism of improvement, and the reason to prefer the design.
2. **Inference.** [Chapter II, §14.1](coverage.md#141-match-the-record-to-the-scope-of-the-decision) records each candidate's role and source, how it is obtained and turned into a deliverable, the resources required, the reason for the choice, and evidence that would reverse it.
3. **Structure.** Section 14.3 records units and boundaries, relationships and sources, the scope of joint processing, interfaces, properties and enforcement, execution conditions, and the evidence for the choice.

Record shared requirements and reasons once. The comparison can settle the target, inference procedure, and structural assumptions while leaving a prerequisite open. If a candidate depends on obtaining new observations, establish feasibility in [Chapter IV, §2](../data/observations.md#2-identify-acquisition-alternatives-from-the-evidence-the-task-lacks). If it depends on a particular existing capability, check what can be retained in [Chapter IX, §2](../models/reuse.md#2-choose-what-to-retain-and-how-much-can-change). If components must exchange an intermediate result, use [Chapter X, §3](../system/interfaces.md#3-define-interfaces-that-consumers-can-use-and-check) to establish that the consumer receives the information it needs. Reopen the comparison if the answer changes which candidate is viable.

## References

- Alon, U., & Yahav, E. (2021). [On the Bottleneck of Graph Neural Networks and its Practical Implications](https://arxiv.org/abs/2006.05205). ICLR.
- Amos, B., & Kolter, J. Z. (2017). [OptNet: Differentiable Optimization as a Layer in Neural Networks](https://proceedings.mlr.press/v70/amos17a.html). ICML.
- Athanasopoulos, G., Hyndman, R. J., Kourentzes, N., & Petropoulos, F. (2017). [Forecasting with Temporal Hierarchies](https://kourentzes.com/forecasting/wp-content/uploads/2017/02/Athanasopoulos_2017_TemporalHierarchies.pdf). *European Journal of Operational Research*, 262(1), 60–74.
- Beucler, T. et al. (2021). [Enforcing Analytic Constraints in Neural Networks Emulating Physical Systems](https://gentinelab.eee.columbia.edu/sites/gentinelab.eee.columbia.edu/files/content/PhysRevLett.126.098302.pdf). *Physical Review Letters*, 126, 098302.
- Carion, N. et al. (2020). [End-to-End Object Detection with Transformers](https://arxiv.org/abs/2005.12872). ECCV.
- Chen, S., Dobriban, E., & Lee, J. (2020). [A Group-Theoretic Framework for Data Augmentation](https://proceedings.neurips.cc/paper_files/paper/2020/hash/f4573fc71c731d5c362f0d7860945b88-Abstract.html). NeurIPS.
- Dembczyński, K., Waegeman, W., Cheng, W., & Hüllermeier, E. (2012). [On Label Dependence and Loss Minimization in Multi-Label Classification](https://epub.ub.uni-muenchen.de/91571/1/s10994-012-5285-8.pdf). *Machine Learning*, 88, 5–45.
- Donti, P. L., Rolnick, D., & Kolter, J. Z. (2021). [DC3: A Learning Method for Optimization with Hard Constraints](https://arxiv.org/abs/2104.12225). ICLR.
- Dym, N., Lawrence, H., & Siegel, J. W. (2024). [Equivariant Frames and the Impossibility of Continuous Canonicalization](https://proceedings.mlr.press/v235/dym24a.html). ICML.
- Embrechts, P., Puccetti, G., & Rüschendorf, L. (2013). [Model uncertainty and VaR aggregation](https://doi.org/10.1016/j.jbankfin.2013.03.014). *Journal of Banking & Finance*, 37(8), 2750–2764.
- Franceschi, L., Niepert, M., Pontil, M., & He, X. (2019). [Learning Discrete Structures for Graph Neural Networks](https://proceedings.mlr.press/v97/franceschi19a.html). ICML.
- Gilmer, J. et al. (2017). [Neural Message Passing for Quantum Chemistry](https://proceedings.mlr.press/v70/gilmer17a.html). ICML.
- Gu, A., & Dao, T. (2024). [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752). COLM. First circulated as a preprint in 2023.
- Hamilton, W. L., Ying, R., & Leskovec, J. (2017). [Inductive Representation Learning on Large Graphs](https://arxiv.org/abs/1706.02216). NeurIPS.
- Hudgens, M. G., & Halloran, M. E. (2008). [Toward Causal Inference With Interference](https://pmc.ncbi.nlm.nih.gov/articles/PMC2600548/). *Journal of the American Statistical Association*, 103(482), 832–842.
- Kidger, P., Morrill, J., Foster, J., & Lyons, T. (2020). [Neural Controlled Differential Equations for Irregular Time Series](https://proceedings.neurips.cc/paper/2020/hash/4a5876b450b45371f6cfe5047ac8cd45-Abstract.html). NeurIPS.
- Kovachki, N. et al. (2023). [Neural Operator: Learning Maps Between Function Spaces With Applications to PDEs](https://www.jmlr.org/papers/v24/21-1524.html). *Journal of Machine Learning Research*, 24(89), 1–97.
- Krishnapriyan, A. S. et al. (2021). [Characterizing Possible Failure Modes in Physics-Informed Neural Networks](https://proceedings.neurips.cc/paper/2021/hash/df438e5206f31600e6ae4af72f2725f1-Abstract.html). NeurIPS.
- Lafferty, J., McCallum, A., & Pereira, F. (2001). [Conditional Random Fields: Probabilistic Models for Segmenting and Labeling Sequence Data](https://web.cs.ucla.edu/~yzsun/classes/2014Spring_CS7280/Papers/Probabilistic_Models/crf_sequence.pdf). ICML.
- Lee, J. et al. (2019). [Set Transformer: A Framework for Attention-Based Permutation-Invariant Neural Networks](https://proceedings.mlr.press/v97/lee19d.html). ICML.
- Lowe, R. et al. (2017). [Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments](https://arxiv.org/abs/1706.02275). NeurIPS.
- Mei, H., & Eisner, J. (2017). [The Neural Hawkes Process: A Neurally Self-Modulating Multivariate Point Process](https://proceedings.neurips.cc/paper_files/paper/2017/hash/6463c88460bd63bbe256e495c63aa40b-Abstract.html). NeurIPS.
- Panagiotelis, A., Gamakumara, P., Athanasopoulos, G., & Hyndman, R. J. (2023). [Probabilistic Forecast Reconciliation: Properties, Evaluation and Score Optimisation](https://robjhyndman.com/publications/coherentprob/). *European Journal of Operational Research*, 306(2), 693–706.
- Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). [Physics-Informed Neural Networks: A Deep Learning Framework for Solving Forward and Inverse Problems Involving Nonlinear Partial Differential Equations](https://doi.org/10.1016/j.jcp.2018.10.045). *Journal of Computational Physics*, 378, 686–707.
- Rampášek, L. et al. (2022). [Recipe for a General, Powerful, Scalable Graph Transformer](https://arxiv.org/abs/2205.12454). NeurIPS.
- Rangapuram, S. S. et al. (2021). [End-to-End Learning of Coherent Probabilistic Forecasts for Hierarchical Time Series](https://proceedings.mlr.press/v139/rangapuram21a.html). ICML.
- Rush, A. M., Sontag, D., Collins, M., & Jaakkola, T. (2010). [On Dual Decomposition and Linear Programming Relaxations for Natural Language Processing](https://aclanthology.org/D10-1001/). EMNLP.
- Salinas, D., Bohlke-Schneider, M., Callot, L., Medico, R., & Gasthaus, J. (2019). [High-Dimensional Multivariate Forecasting with Low-Rank Gaussian Copula Processes](https://papers.neurips.cc/paper_files/paper/2019/hash/0b105cf1504c4e241fcc6d519ea962fb-Abstract.html). NeurIPS.
- Salinas, D., Flunkert, V., Gasthaus, J., & Januschowski, T. (2020). [DeepAR: Probabilistic Forecasting with Autoregressive Recurrent Networks](https://doi.org/10.1016/j.ijforecast.2019.07.001). *International Journal of Forecasting*, 36(3), 1181–1191. [Author preprint](https://arxiv.org/abs/1704.04110).
- Satorras, V. G., Hoogeboom, E., & Welling, M. (2021). [E(n) Equivariant Graph Neural Networks](https://proceedings.mlr.press/v139/satorras21a.html). ICML.
- Standley, T. et al. (2020). [Which Tasks Should Be Learned Together in Multi-Task Learning?](https://proceedings.mlr.press/v119/standley20a.html). ICML.
- Tsochantaridis, I., Joachims, T., Hofmann, T., & Altun, Y. (2005). [Large Margin Methods for Structured and Interdependent Output Variables](https://www.jmlr.org/papers/v6/tsochantaridis05a.html). *Journal of Machine Learning Research*, 6, 1453–1484.
- Vaswani, A. et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). NeurIPS.
- Wagstaff, E. et al. (2019). [On the Limitations of Representing Functions on Sets](https://proceedings.mlr.press/v97/wagstaff19a.html). ICML.
- Wickramasuriya, S. L., Athanasopoulos, G., & Hyndman, R. J. (2019). [Optimal Forecast Reconciliation for Hierarchical and Grouped Time Series Through Trace Minimization](https://fpp.robjhyndman.com/publications/mint/). *Journal of the American Statistical Association*, 114(526), 804–819.
- Woo, G. et al. (2024). [Unified Training of Universal Time Series Forecasting Transformers](https://proceedings.mlr.press/v235/woo24a.html). ICML.
- Xu, J. et al. (2018). [A Semantic Loss Function for Deep Learning with Symbolic Knowledge](https://proceedings.mlr.press/v80/xu18h.html). ICML.
- Xu, K., Hu, W., Leskovec, J., & Jegelka, S. (2019). [How Powerful Are Graph Neural Networks?](https://arxiv.org/abs/1810.00826). ICLR.
- Yehudai, G., Fetaya, E., Meirom, E., Chechik, G., & Maron, H. (2021). [From Local Structures to Size Generalization in Graph Neural Networks](https://proceedings.mlr.press/v139/yehudai21a.html). ICML.
- You, S. et al. (2017). [Deep Lattice Networks and Partial Monotonic Functions](https://proceedings.neurips.cc/paper/2017/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html). NeurIPS.
- Zaheer, M. et al. (2017). [Deep Sets](https://proceedings.neurips.cc/paper/2017/hash/f22e4747da1aa27e363d86d40ff442fe-Abstract.html). NeurIPS.
