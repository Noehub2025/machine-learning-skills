# Which observation or trial to request next

Chapter XVI · [§§1–4](history.md) · §§5–7 · [§§8–10](policies.md) · [§§11–16](execution.md)

## 5. Decide whether one additional observation is worthwhile

**Which missing information affects delivery, which permitted observation can supply it, and how much improvement could it buy at what cost?**

### 5.1 Start with an unresolved delivery decision

Describe the best result obtainable now and the unknown that still affects its use. It might concern an object's attribute, a requirement, differences between candidates, the truth of a condition, the environment's current state, or the reliability of a judgment. Connect it to an output, action, or completion condition.

Information can change an action, improve a probability estimate required for a decision, confirm a prerequisite, or supply evidence the deliverable requires. If it serves neither current delivery nor an authorized later use, or would arrive too late, direct resources elsewhere. When the fact is already available but the model misreads it, improve organization or the consuming component. [Chapter XII](../inference/retrieval.md) identifies sources and interfaces. Decide here whether to acquire another observation.

### 5.2 Define each return and how it will be used

Specify the target, source, parameters, return format, possible noise, deadline, and judgment that will use the result. Query granularity, measurement precision, and scope can change both information and cost even for one source.

| Gap | Candidate observation | Work after receipt |
|---|---|---|
| Missing field or current state | Query a record, read a sensor, or use a permitted status interface | Match object and time, then update the input or state |
| Competing explanations imply different outcomes | Ask a discriminating question or take a measurement | Update explanations, candidates, or choices conditional on the return |
| Requirement or preference unclear | Ask a clarification tied to a decision | Express the reply as a goal, constraint, or preference |
| Conflicting or insufficient evidence | Obtain an independently checkable record or direct evidence | Resolve the conflict or retain conditions on each source |
| Selected result needs confirmation | Validate, query status, or take an additional measurement | Confirm the condition or return to correction |

Rules, retrieval, models, and agents can propose observations. After generation, locate an actual source, executable operation, and consumer for each. A good question with no accessible source identifies a missing capability. Choose from observations the system can obtain.

### 5.3 Compare delivery value before and after acquisition

Let $h$ be current history, $q$ a query or measurement, and $o$ a possible return. Let $V(h)$ be the expected value achievable using current information and available decision capabilities. If the acquisition cost uses the same utility scale, the incremental value is

$$
\Delta(q\mid h)
=\mathbb{E}_{o\mid h,q}\!\left[V(h,q,o)\right]-V(h)-C(q\mid h).
$$

Reconsider the downstream decision separately for each possible observation, then average over returns and compare with finishing now. Include acquisition and opportunity costs in $C$ only when they are absent from the delivery value. If costs, deadlines, and quality have different units, retain the project's objectives and constraints.

Suppose acting gains 100 in a favorable state and loses 200 in an adverse state. Abstaining has value zero, and the prior probability of the adverse state is 0.3. Acting now yields $0.7\times100-0.3\times200=10$, so $V(h)=10$. With perfect information, act only in the favorable state for expected value 70. The improvement of 60 bounds what is worth paying for a test in this setting. For a test with sensitivity and specificity both 0.9, an adverse report has probability 0.34 and raises the posterior probability of the adverse state to about 0.79. Abstain after that report. A favorable report has probability 0.66 and makes acting worth about 86.4 conditionally. Expected value after testing is $0.66\times86.4\approx57$, an improvement of about 47. The test is worthwhile if its full cost is below 47.

The knowledge-gradient policy values a measurement by its expected improvement in terminal utility. Its theoretical results depend on the original probability and measurement assumptions ([Frazier et al., 2008](https://doi.org/10.1137/070693424)). A project can estimate a similar comparison using a probability model, historical outcomes, or approximate values, accounting for estimation error and computational cost. If measurement changes the object, consumes later action opportunities, or lets the environment evolve, include those effects in state and subsequent paths as in Sections 8–10.

### 5.4 Choose a task-relevant information measure and explain its role

Information gain concerns uncertainty about a specified quantity, such as a label, parameter, feasibility condition, or location of the optimum. Maximizing information about all input variation can spend the budget on distinctions unrelated to delivery. EDDI uses a model for partial observations to infer missing inputs and selects an acquisition by expected information gain about target variables. Application requires support for the conditional distribution and a relevant relationship between the target and consumer ([Ma et al., 2019](https://proceedings.mlr.press/v97/ma19c.html)).

Information gain, prediction loss reduction, and decision utility are distinct objectives. Some probabilistic losses have a precise relationship to information. With asymmetric decision costs, assess the effect on actual choices. When using a proxy, identify the duty it serves and check the final outcome. A large uncertainty may be impossible to reduce with available observations. First check whether a particular return could discriminate among the explanations.

### 5.5 Estimate acquisition gains from the available evidence

With sufficiently complete records, mask fields and reveal them sequentially to measure the change for the current consumer. The record must contain the fields and outcomes, masking must represent actual missingness, and the selector can access only the fields visible at each step.

Probability or conditional generative models can simulate possible returns and subsequent decisions when real queries are costly and evidence supports the observation distribution. Use simulations for comparison and real returns for actual history. Delimit unsupported sources, measurement ranges, and conditions, and obtain evidence for them as needed.

With query logs from a previous policy, establish where each query was selected, which outcomes were recorded, and what comparisons those records support. Frequent previous use describes the old procedure. Estimating the gain from an alternative needs coverage or a supported mechanism. [Chapter V](../data/supervision.md) addresses selective feedback.

When available, more complete information provides a diagnostic comparison for assessing the information gap. A particular consumer may still fail to use it effectively. Determine which part of any gain the actual candidate could supply by the deadline and which part the deployed consumer could use.

### 5.6 Design clarification questions around decisions they could change

Determine whether the missing information concerns a goal, a fact, a preference, or permission. Tie the question to an open choice so that the reply can set a field, constraint, or next step. Ask in terms the recipient can understand and answer reliably.

Rules can generate a few options, or a large language model (LLM) can propose questions from the ambiguity. Compare possible answers and their usefulness. [Rao and Daumé III (2018)](https://aclanthology.org/P18-1255/) rank clarification questions by the estimated usefulness of anticipated answers, using data to supply candidate answers and train a neural utility estimator.

Distinguish what the model needs to resolve, what the recipient knows, and what asking contributes to delivery. In collaborative dialogue, [Testoni and Fernández (2024)](https://aclanthology.org/2024.eacl-long.16/) examine differences between human and model clarification needs and investigate asking on the basis of model uncertainty. Relate the trigger to the current solver's needs and judge it by task success. Allow for uncertain, partial, unexpected, or absent replies. Include the effort and time required to answer. An authoritative reply about goals or permissions changes the corresponding task conditions used by the selector.

### 5.7 Include noise, acquisition failures, and delay

Possible returns include a value, interval, vague description, missing result, access failure, or delayed feedback. Weight the usefulness of each plausible outcome. A failed acquisition tells the system what that failure establishes about access or coverage.

Account for calls, measurement, respondent effort, waiting, conversion, and verification. Delay may make an observation stale or leave less time for downstream work. Compare late precise measurements with timely coarse ones against the actual deadline. Distinguish independent repeats, newer readings, and repeated retellings of the same evidence. Preserve dependence and shared sources when combining observations. If a query has consequences beyond cost, record the affected object, state, or future opportunity. Apply existing authority and refer any necessary expansion to the task owner.

### 5.8 Define adoption from realized improvement and feasibility

Start with direct completion and one extra observation. Add variations in source, precision, or question design as the gap warrants. Evaluate actual selections and returns, including failures, delays, processing, and subsequent delivery costs.

If gains vary by condition, restrict acquisition to cases identifiable before querying. A missing field, disagreement, required verification, or predicted gain can trigger a query when it predicts actual benefit. Deliver candidates, selection evidence, possible returns, consumer, cost, deadline, and fallback when the observation is unhelpful or absent. Check completion after one observation. Move to adaptive acquisition when the return determines what is worth acquiring next.

## 6. Select further queries and measurements using feedback

**After an observation arrives, how should the system reassess the remaining gap and choose the next acquisition, and which ordering or combination can complete the task at lower overall cost?**

### 6.1 Base the next choice on actual feedback

At each round, establish what was returned, which unknowns narrowed, which candidates remain relevant, and what resources remain. Include source and observation, outstanding judgments, callable operations, pending requests, and portions of delivery that can no longer change. [Section 4](history.md#4-maintain-the-history-state-and-uncertainty-needed-for-the-next-choice) maintains the history. Determine here which changes affect acquisition order.

A previously attractive observation may lose its value or become necessary after the latest return. Fixed ranking is suitable when dependencies and branch variation are limited. A selector intended to exploit variation needs access to the relevant feedback. Evaluate a method whose later choices ignore earlier returns as a fixed sequence or batch.

### 6.2 Match the controller to the decisions feedback can change

| Method | How it chooses | Conditions and costs |
|---|---|---|
| Fixed sequence | Predetermines sources and order | Stable requirements and dependencies. Easy to implement and compare, with little individual adaptation |
| Conditional procedure | Maps known returns to explicit branches | Few stable conditions. Requirements are inspectable but extensive branching raises maintenance costs |
| Greedy acquisition | Compares one-step gains or gains relative to cost | Values estimable in time and myopia adequate. Check complements and future opportunities |
| Path planning | Compares sequences and branches of possible outcomes | Multiple steps interact and a model and budget are available. Greater computational expense and exposure to model error |
| Learned acquisition policy | Maps history, observed values, and budget directly to an operation | Repeated tasks and training evidence. Fast online decisions depend on training coverage and selector accuracy |

Combine fixed prerequisites with dynamic choices, plan a short branch online, or use a learned policy on common paths. [Chapter XIII](../inference/reuse.md) covers computation. A local defect in a fixed branch may warrant a local revision. A flexible policy should have a specific opportunity to reduce redundant acquisition, distinguish individuals, exploit complements, or finish sooner.

### 6.3 Align the feature selector and predictor with what is visible

Dynamic feature acquisition selects the next field, measurement, or view for one object. Different objects can take different paths. The selector needs to know which features are observed, and the predictor must accept the subsets that actually occur. This differs from selecting one fixed set of fields for every object.

Estimate acquisition values from a conditional distribution or learn a policy that maps partial observations to the next feature. [Covert et al. (2023)](https://proceedings.mlr.press/v202/covert23a.html) amortize greedy dynamic selection. Under their conditions, including the corresponding global optima and cross-entropy loss for discrete targets, selection maximizes conditional mutual information. With squared loss for regression, it selects by expected reduction in conditional variance.

A class label, numerical error, asymmetric decision loss, and confirmation of a constraint can justify different acquisitions. Preserve temporal, spatial, modality, and relational acquisition units before choosing the consumer in [Chapter VIII](../models/families.md). Cover reachable observation states with permissible reveals from complete records or actual acquisition trajectories. Keep unrevealed fields and future outcomes hidden at selection time. If the predictor lacks useful inputs on actual paths, revise the policy, consumer, or construction data. [Chapter VI](../data/allocation.md) covers allocating that data.

### 6.4 Revise queries and sources as the evidence gap changes

After a web, database, knowledge-base, or tool lookup, identify supported facts and unresolved entities, times, conditions, and relationships. The next query might expand candidates, narrow scope, find a primary record, resolve a conflict, or establish a prerequisite.

An agent can decompose the gap, generate queries, change search terms, choose tools, or locate evidence. Give each query a purpose against which its result can be judged. Retain the generated query, retrieved result, and interpretation separately. [Section 11](execution.md#11-let-an-agent-select-tools-and-actions-from-observations) addresses tool choice.

Interpret empty results according to source coverage and the query. An exhaustive interface can establish absence within its defined scope. With partial retrieval, consider reformulation, another source, or stopping. Duplicate pages and secondary reports derived from one record share an evidentiary origin. For conflicts, seek direct records, dates that match the decision, or evidence that distinguishes the explanations. Account for the time needed to obtain and use it. [Chapter XII](../inference/retrieval.md) covers organization, attribution, and compression.

### 6.5 Evaluate acquisitions jointly when they complement one another

A low-value initial observation can locate, enable, or explain a high-value one. Several weak fields can identify a target jointly. Compare sequence, shared costs, and branches after each return. Options include small fixed bundles, limited lookahead, model-based planning, and learning a policy from trajectories. Greedy selection is cheap and responsive. Looking ahead can exploit enabling actions at greater cost in candidates, branches, and value estimates.

For an adaptively monotone, adaptively submodular objective under a cardinality budget, exact adaptive greedy selection attains at least $1-1/e\approx63\%$ of the optimal adaptive policy's expected value under the theorem's assumptions ([Golovin & Krause, 2011](https://doi.org/10.1613/jair.3278)). If two observations are useful only together, the marginal value of the second can increase after the first, violating adaptive submodularity. Establish redundancy and complementarity before relying on a greedy approximation.

A sequence that localizes a target before detailed measurement needs enough budget and time for both. With one opportunity left, consider an observation that can support delivery on its own. [Section 14](execution.md#14-end-the-interaction-according-to-completion-remaining-value-and-constraints) defines remaining-resource and stopping conditions.

### 6.6 Choose sequential, batch, or asynchronous acquisition

Sequential acquisition uses the latest return at each step. Batches exploit parallel capacity, shared setup costs, or a fixed measurement window, but choices in a batch usually share the same prior information. Evaluate the batch for complementarity, overlap, and joint expense.

When durations differ, advance independent acquisition or computation while waiting. Distinguish returned observations from pending work. Account for committed costs and anticipated information when choosing again. Hypothetical returns used to evaluate pending work remain predictions.

A result may reduce the value of other pending queries. Where cancellation or adjustment is possible, compare avoidable remaining cost with existing commitments. Factor in deadlines and validity periods when the decision must wait. Sections 12–13 cover cancellation, confirmation, and recovery. Align results with their observation times before combining them. If the object changes across measurements, plan using its evolving state.

### 6.7 Compare measuring another variable with repeating a measurement

Repeats add value when they reduce a relevant uncertainty. Diagnose random variation, systematic bias, state change, or omissions in the source. Repeated readings of the same fixed error add little. Independent conditions or a better measurement mechanism can address errors that repetition cannot.

Include repeats and new variables in one candidate set. A repeat refines an important quantity. A new variable can supply a missing distinction. Near a decision boundary, with an unconfirmed prerequisite, or when readings conflict, compare their impact on delivery.

Preserve interval observations, censoring, and delayed labels according to [Chapter V](../data/supervision.md). Record inability to obtain a result separately from an observed value. If repeated observation changes the subject or consumes opportunities, represent those consequences in the path and replace assumptions of independent static measurements with an appropriate observation and state model.

### 6.8 Judge scope and revisions on complete acquisition paths

Compare from first input to final delivery against a competitive fixed order, single acquisition, conditional procedure, or dynamic policy. Record final quality, total observation cost, time, failures, and necessary processing. Equal numbers of calls can have very different costs and informational returns.

Determine whether gains came from eliminating duplicate queries, acquiring an important field earlier, changing direction after a return, or making better use of the same input. Repeated retrieval of similar material points to gap representation or source selection. Missed complements suggest joint candidates or lookahead. Useful observations without downstream improvement point to the consumer.

Specify what history each round reads, which operations it can select, how actual returns enter, how batches and pending requests are tracked, and which findings redirect acquisition. Sections 4, 12, and 14 supply state maintenance, execution, and completion respectively.

## 7. Choose the next trial through adaptive design or optimization

**When the system can control measurement conditions or trial inputs, is it trying to identify an unknown, find a better design, or improve outcomes throughout the process? How should previous trials guide the next one and the final deliverable?**

### 7.1 Distinguish identification from optimization

An adaptive experiment selects a design from preceding designs and outcomes. The controlled input might be measurement location, time, precision, a stimulus, or trial parameters. Specify what each trial returns and what the entire experiment must deliver.

| Final purpose | Role of the next trial | Basis for adoption |
|---|---|---|
| Estimate parameters, identify a mechanism, or distinguish hypotheses | Reduce uncertainty about relevant unknowns | Identifiability, estimation quality, and total trial cost |
| Predict outcomes under specified conditions | Improve predictions at those conditions | Quality and scope of the target prediction |
| Find a better executable design or input | Learn where to evaluate and improve the recommendation | Quality, feasibility, and cost of the final recommendation |
| Earn benefits during the experiment itself | Gather information and improve outcomes along the way | Cumulative benefit, state changes, and remaining opportunities |

The first two purposes motivate targeted experimental design. The third can justify Bayesian optimization or another expensive black-box optimization method. The fourth requires the sequential action objectives in Sections 8–10. An operation can serve several purposes, each with its own objective. Project-wide acquisition can use these mechanisms, but Chapters IV and VI own expansion and long-term allocation. The decision here concerns the next trial within the permitted interaction.

### 7.2 Relate experimental observations to the unknown of interest

Bayesian experimental design usually specifies unknown quantities, a prior, and an observation model conditional on the design. Compare the information each design could produce, update after observing the result, and select again. The target may be all parameters, a predictive quantity, a hypothesis, or only the part relevant to a decision.

Describe how design affects the outcome distribution and how noise and measurement relate to unknown parameters. A tractable likelihood and a simulator that only generates observations support different estimators and optimizers. [Section 4](history.md#4-maintain-the-history-state-and-uncertainty-needed-for-the-next-choice) explains how model uncertainty relates to the underlying unknown.

A fixed design selects all measurements in advance, which can suit shared setup, uninterrupted execution, or late feedback. An adaptive design is useful when returns arrive in time to change the value of the next trial. Include waiting and selection computation in the schedule. If all permitted designs yield identical observation distributions under competing mechanisms, identifying them requires different measurements or independent evidence. Deliver an identifiable parameter combination, prediction, or conditional conclusion when the equivalence cannot be resolved.

### 7.3 Tie optimization criteria to the final recommendation

Bayesian optimization fits a probabilistic surrogate to completed evaluations and uses it to select the next design. It suits expensive evaluations, few trials, and a learnable relationship among candidates. Reuse a solver for objective or constraint terms that can already be computed reliably. Reserve expensive observations for the remaining unknowns.

The surrogate must represent inputs, outcomes, noise, and dependence in the relevant space, whether continuous, categorical, structured, or high-dimensional. Assess its ability to inform choices at untested locations against its construction and selection costs. Specific models and solvers belong to the corresponding technical work.

| Acquisition criterion | What it favors | Conditions to examine |
|---|---|---|
| Expected improvement | Locations likely to beat the incumbent by a useful margin | Meaning of the incumbent, noise, and improvement magnitude |
| Confidence bounds or posterior-driven exploration | Promising performance and uncertainty worth resolving | Validity of uncertainty and trials available for exploration |
| Improvement in terminal recommendation value | Observations likely to improve the final choice | Whether a return can change the recommendation and how it will be chosen |
| Information about the optimum | Evaluations that identify the optimizing location, value, or set | Inference cost and correspondence with the deliverable |

[Snoek et al. (2012)](https://papers.neurips.cc/paper_files/paper/2012/hash/05311655a15b75fab86956663e1819cd-Abstract.html) study probabilistic optimization of expensive evaluations with cost considerations. The knowledge gradient measures terminal choice value ([Frazier et al., 2008](https://doi.org/10.1137/070693424)), while Entropy Search targets uncertainty about the optimizer ([Hennig & Schuler, 2012](https://www.jmlr.org/papers/v13/hennig12a.html)). Compare the resulting policies by actual recommendation quality and cost.

For maximization with a Gaussian predictive distribution, mean $\mu$, standard deviation $\sigma>0$, and a fixed incumbent $f^*$ (e.g., best observed value with noiseless evaluations), expected improvement is

$$
\mathrm{EI}(x)=(\mu-f^*)\Phi(z)+\sigma\varphi(z),\qquad z=(\mu-f^*)/\sigma.
$$

Here $\Phi$ and $\varphi$ are the standard normal distribution and density functions. An upper confidence bound uses $\mu+\sqrt{\beta}\sigma$. With $f^*=1.2$, a candidate with mean 1.0 and standard deviation 0.5 has expected improvement about 0.115. A candidate with mean 1.25 and standard deviation 0.05 scores about 0.054. The chance of a substantial improvement can make the lower-mean candidate the better experiment.

### 7.4 Learn a design policy in advance for recurring experiments

Optimizing information value anew at every step can consume scarce time during an experiment. With a simulator or sufficient historical tasks, learn a policy from prior designs and observations to the next design. New observations update its input at deployment while part of the selection computation is paid in advance.

Deep Adaptive Design (DAD) trains on simulated complete trajectories to increase total expected information gain, including future choices. The original gradient-based method assumes continuous designs, sampling access, and tractable likelihoods with the required derivatives. Given the latent parameter and the current design, the observation model does not also depend on earlier history ([Foster et al., 2021](https://proceedings.mlr.press/v139/foster21a.html)). Implicit DAD extends the approach to intractable likelihoods using differentiable simulations and information lower bounds. It can accommodate observation mechanisms dependent on history, provided the required gradients through designs and relevant histories are available. Check which designs and feedback the simulator actually supports ([Ivanova et al., 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/d811406316b669ad3d370d78b51b1d2e-Abstract.html)).

OptFormer uses historical hyperparameter trials to learn policy and function predictions jointly and exploits uncertainty in predicted function values during selection ([Chen et al., 2022](https://papers.neurips.cc/paper_files/paper/2022/hash/cf6501108fced72ee5c47e2151c4e153-Abstract-Conference.html)). Transfer depends on relationships among historical tasks, search spaces, outcome definitions, and the new task.

Weigh online savings against simulation, data preparation, training, and version maintenance. Cover intended task families, trial lengths, design ranges, and observation conditions. If those change, compare rebuilding, local adaptation, and online optimization. Chapters XIII and XV address advance computation and adaptation.

### 7.5 Incorporate noise, repeat trials, and multiple objectives into the recommendation

The highest noisy observation reflects both design quality and chance. Specify whether the objective is a mean, quantile, worst-case performance, or probability of meeting a requirement. Match the observation model and acquisition objective to that quantity.

Compare new locations for coverage with repeats for precision. Repeats may clarify a leading candidate, constraint boundary, or model disagreement. If systematic bias or environmental drift dominates, revise the model or measurement conditions. For multiple objectives, determine whether delivery requires a weighted scalar objective, constraints on some objectives, or a set of tradeoffs. Give a Pareto frontier its objective definitions and reference range. The project still determines the final selection.

Noisy expected hypervolume improvement (NEHVI) integrates over uncertainty in the Pareto frontier. Its batch form, qNEHVI, evaluates parallel candidates ([Daulton et al., 2021](https://papers.nips.cc/paper/2021/hash/11704817e347269b7254e744b5e22dac-Abstract.html)). Relate hypervolume improvement to the subsequent decision, and include modeling error, selection computation, and actual trial cost.

### 7.6 Distinguish feasibility of the recommendation from constraints on every trial

Use known constraints when generating or selecting candidates. If feasibility becomes observable only after evaluation, model the constraint and objective to select trials likely to identify a good feasible result. [Gardner et al. (2014)](https://proceedings.mlr.press/v32/gardner14.html) study this case when both observations are expensive.

A threshold that must hold at every trial needs supporting evidence before each evaluation. SafeOpt starts from a known safe seed and uses confidence bounds and regularity assumptions to explore a reachable region. Its guarantees depend on a nonempty safe seed set, assumptions about the function and noise, and valid confidence bounds ([Sui et al., 2015](https://proceedings.mlr.press/v37/sui15.html)). Identify whether the threshold concerns a mean response, an individual outcome, a probability, or a deterministic physical condition. A bound on a mean cannot by itself establish a bound on every noisy realization.

If a trial lacks the requisite support, choose a confirmed design, obtain discriminating evidence, or use a permitted alternative. Keep permissions, resource limits, and experiment constraints attached to promising candidates. If constraints vary with environmental state, use the state and planning methods in Sections 8–10.

### 7.7 Choose batches, asynchronous scheduling, and fidelity for the actual feedback schedule

Sequential trials can change direction after each return. Batches use parallel resources and shared preparation but require evaluation of joint dependence and duplication. With asynchronous trials, distinguish completed work from pending evaluations. [Snoek et al. (2012)](https://papers.neurips.cc/paper_files/paper/2012/hash/05311655a15b75fab86956663e1819cd-Abstract.html) incorporate variable runtimes and parallel capacity into optimization.

When precision, scale, or simulator fidelity affects evaluation cost, choose design and fidelity together. Multi-fidelity optimization uses cheaper approximations to locate good solutions for the true objective. Bayesian Optimization with Continuous Approximations (BOCA) examines this choice over continuous fidelities ([Kandasamy et al., 2017](https://proceedings.mlr.press/v70/kandasamy17a.html)). [Chapter IV, §10.6](../data/sources.md#106-combine-fidelity-levels-to-obtain-coverage-and-precision) covers combining fidelity and coverage across sources.

Specify how each fidelity relates to the true objective, including bias, uncertainty, and cost. Compare screening with low fidelity followed by higher-fidelity confirmation against alternatives using actual cross-fidelity relationships and remaining resources. Obtain evidence relating fidelities if that relationship is unknown. Record design, fidelity, measurement conditions, and return time. Base the final recommendation on the required target and fidelity, delimiting the contribution of pending or approximate evaluations. [Chapter XIII](../inference/reuse.md) covers overall scheduling and computational budgets.

### 7.8 Weigh the value of adaptive trials against development requirements

Identify the limitation of a fixed design, sequence, or mature optimizer. Expensive trials, timely feedback, exploitable candidate relationships, and reusable task families can justify adaptation. A few reliable fixed observations may already suffice.

For experimental design, assess identification of the unknown and prediction quality. For black-box optimization, assess actual quality and feasibility of the final recommendation. Count trials, time, failures, repeats, selection computation, and confirmation. If every action earns a return or changes future states, retain the complete sequential objective.

Agents can organize trial histories, propose designs, invoke simulators and tools, and summarize feedback. Preserve the origin of proposed conditions, simulations, and real trial observations. Sections 11–13 cover execution and revision. Specify the final objective, controllable design, observation model and prior sources, acquisition criterion, online or pretrained selection, noise, constraints, feedback schedule, and final confirmation.
