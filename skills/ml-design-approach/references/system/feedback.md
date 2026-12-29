# How final costs reach earlier choices

Chapter XI · [§§1–4](learning.md) · §§5–8 · [§§9–12](updates.md) · [§§13–16](credit.md)

## 5. Train upstream quantities against the cost of the decisions they induce

**How can a predictor attend to errors that change decision quality? Which direct feedback, structured surrogate, or reusable comparisons apply, and how can the design preserve solver requirements and independent uses of predictions?**

### 5.1 Establish what can evaluate a decision

If [Chapter X](interfaces.md) establishes a predict-and-solve procedure and training can evaluate the cost of its decisions, train the upstream predictor on that cost. Identify where the unknown enters the problem, which objectives and constraints are fixed, what evaluates the outcome, and what the solver actually returns.

Evidence may come from realized costs, complete outcomes, reliable computation, or a consequence model within its supported range. Use [Chapter V](../data/supervision.md)'s findings on whether observations support comparisons of alternative decisions. If only the executed action produces an observed outcome, use the conditions in Section 7. If complete outcomes permit recomputation, decisions induced by different predictions can be compared directly.

The solver uses predicted values to make a decision. Training evaluates that decision against supported outcomes. Distinguish the predicted internal objective used to solve the problem from realized costs or a validated consequence assessment used to judge it.

This approach concentrates limited learning capacity on errors that affect selection, risk, or constraints. It requires reference outcomes, repeated solves, and construction of task feedback. Preserve intermediate quality requirements when predictions have other uses.

### 5.2 Define the task loss and the reference decision

For a linear-cost problem with fixed feasible set $S$, the predictor produces $\hat c$, the solver returns $z(\hat c)$, and realized costs $c$ allow the decision to be evaluated during training. Learning can target $c^\top z(\hat c)$ or the excess cost relative to a named reference.

With the hindsight optimum under realized costs as reference, decision loss is

$$
\ell_{\mathrm{decision}}(\hat c,c)
=c^\top z(\hat c)-\min_{z\in S}c^\top z.
$$

If the reference term is independent of predictor parameters, subtracting it preserves the expected-cost minimizers. Identify the hindsight information available to the reference. Adoption comparisons should also include complete alternatives restricted to deployment-visible information.

Smart “Predict, then Optimize” (SPO) uses the objective and constraints to express the decision error a prediction induces ([Elmachtoub and Grigas, 2022](https://arxiv.org/abs/1710.08005)). Many predictions can induce the same decision. A small numerical error near a boundary can change it. Suppose two routes have true costs $c=(10,11)$. The prediction $\hat c=(11.2,10.9)$ has a sum of squared errors of only 1.45, yet selects route 2 and incurs decision loss 1. The prediction $\hat c'=(5,20)$ has squared errors summing to 106, yet selects route 1 and incurs decision loss 0.

Redefine cost for unknowns entering nonlinear objectives, stochastic constraints, tail risk, or decisions with recourse. For example, stochastic optimization can convey final loss to parameters of a predicted distribution ([Donti et al., 2017](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3fc2c60b5782f641f76bcefc39fb2392-Abstract.html)).

### 5.3 Select a task surrogate supported by the optimization structure

Direct decision loss may be discontinuous or constant over large input regions. A structured surrogate can supply more informative feedback. Evaluate its effect on actual decisions.

For predicted costs in a linear objective, SPO+ uses an optimization oracle to construct a surrogate convex in the prediction. It needs training costs, a reference solution, and a solver for modified cost vectors ([Elmachtoub and Grigas, 2022](https://arxiv.org/abs/1710.08005)). For minimization,

$$
\ell_{\mathrm{SPO+}}(\hat c,c)=\max_{z\in S}\big\{(c-2\hat c)^{\top}z\big\}+2\hat c^{\top}z^*(c)-c^{\top}z^*(c).
$$

One subgradient is $2\big(z^*(c)-z^*(2\hat c-c)\big)$, where $z^*(\cdot)$ returns an optimum for the given cost vector. Each example therefore requires a solve with cost $2\hat c-c$ per update. The reference $z^*(c)$ can be computed and cached in advance. Check that the chosen solver accepts the modified coefficients, including their signs.

Convexity in predictions and optimization in model parameters are separate properties. [Liu and Grigas (2021)](https://papers.nips.cc/paper_files/paper/2021/hash/b943325cc7b7422d2871b345bf9b067f-Abstract.html) relate SPO+ risk to decision risk under particular feasible-set and distributional conditions. Check those conditions and evaluate quality under the deployment solver.

A structured-output criterion can also use the legal output space and a regularized prediction map. Fenchel–Young losses connect these choices for classification, ranking, and structured prediction ([Blondel et al., 2020](https://www.jmlr.org/papers/v21/19-021.html)). Identify the distinctions the criterion preserves, the inference calls it needs, and its relationship to the final loss.

These routes incorporate downstream structure into training and can allocate capacity more selectively than uniform numerical error. They impose task-specific assumptions, computation, and approximation error. Reconsider the surrogate after changes to the objective, constraints, or solver.

### 5.4 Reuse feasible solutions and comparisons to reduce training solves

If training has several feasible solutions with computable task costs, the model can learn to score or rank better decisions more favorably. [Mandi et al. (2022)](https://proceedings.mlr.press/v162/mandi22a.html) relate decision-focused learning to pointwise, pairwise, and listwise ranking and construct differentiable objectives on candidate subsets.

| Comparison evidence | Input to the learner | What must remain consistent |
|---|---|---|
| **Candidate task costs** | Candidate, realized cost, and model score | Objective direction, scale, and instance identity |
| **Pairwise preferences between candidates** | Compared solutions, ordering, and any relevant margin | Comparison conditions, feasibility, and definition of an acceptable solution |
| **Ordering of a candidate group** | Candidates for the same instance and the basis for their order | Group membership, identity, common conditions, and coverage |

Computed solutions can serve many updates. [Mulamba et al. (2021)](https://ijcai.org/proceedings/2021/390) use suboptimal solutions for contrastive comparisons and replace some optimization calls with a solution cache. The pool gives an inner approximation of the feasible space. Retain instance identity, constraint version, task cost, and generation source.

Reusing expensive solutions shifts work to cheaper comparisons. Feedback then mainly covers competitors that have already appeared. After model, instance, or constraint changes, check feasibility and whether the pool includes candidates that could alter the current decision before commissioning more solves or refreshing comparisons.

If rankings within the pool improve but actual decisions remain weak, inspect missing competitors, trivial comparisons, mismatched targets, and the deployed solver's scope. Compare the costs and gains of widening the cache and restoring feedback from real solves.

### 5.5 Check a learned task loss against the original computation

When the solver and task cost are available but too expensive at each update, collect examples of parameter changes and the decision losses they induce. Fit a cheaper loss approximation to guide the predictor. The original solver can still make deployed decisions.

Locally optimized decision losses (LODL) sample predictions near true labels, calculate actual decision losses, and fit local losses for reuse ([Shah et al., 2022](https://proceedings.neurips.cc/paper_files/paper/2022/file/0904c7edde20d7134a77fc7f9cd86ea2-Paper-Conference.pdf)). Identify the instances and parameter ranges the approximation covers, the cost used to train it, and how sampling covers the predictor's likely outputs.

Construction cost, reuse count, and refresh frequency together determine value. A stable domain and expensive solver favor up-front work. If learning moves the predictor into poorly covered regions, obtain more true evaluations, revise the approximation's domain, or use it less.

[Shah et al. (2022)](https://proceedings.neurips.cc/paper_files/paper/2022/file/0904c7edde20d7134a77fc7f9cd86ea2-Paper-Conference.pdf) discuss both randomly sampled neighborhoods and empirical neighborhoods based on predictor outputs. Check the learned loss along the actual learning path. Do updates lower cost under the real solver, and do the changed decisions remain supported by the original problem?

The surrogate supplies learning feedback. Keep its estimation error separate from approximation in the original solver and uncertainty in actual outcomes, so a failure can be attributed to the right source.

### 5.6 Preserve intermediate meaning and the solver's responsibilities

An internal decision representation can adapt to its final use within the defined interface. A quantity that also represents true cost, probability, a physical measurement, or an input used independently elsewhere must retain relevant supervision, statistical interpretation, and tolerances. [Chapter I](../formulation/targets.md) defines the intended meaning of the output. [Section 1 of this chapter](learning.md#1-establish-final-task-cost-available-feedback-and-the-scope-of-change) identifies which quantities may change under final-task feedback.

Some dimensions may require intermediate supervision even if final task loss is insensitive to them. Combine prediction and decision losses, constrain intermediate quality, or establish the independent capability before limited adaptation. Sections 10 and 11 cover the tradeoffs.

A fixed reliable solver can convey task feedback to its predicted inputs. It remains responsible for solving the problem and enforcing its supplied constraints, while the learner provides useful parameters. When it receives predicted constraint coefficients, preserve [Chapter X](interfaces.md)'s evidence on uncertainty and feasibility in the real world.

When feedback comes from a learned environment or consequence model, record its supported states, actions, and horizon. Its internal cost supports learning within that range. Evaluate actual performance using observed outcomes or other reliable evidence. Extension beyond the supported range requires new evidence.

### 5.7 Connect the task objective to the chosen learner's training interface

Decision-focused learning can use a neural model or an established tabular method with an appropriate objective interface. Check how the learner accepts an objective, which derivatives with respect to predictions or comparison data it can use, and whether it supports the organization of the examples.

A gradient-boosted decision tree method can build subsequent trees from first- and second-order information about the loss with respect to predictions. This requires no differentiable graph of tree structures. XGBoost's custom objectives have requirements concerning smoothness, row-wise additivity, and the form of second derivatives. Nonsmooth, group-level, or coupled multi-output objectives require direct support, a suitable surrogate, or a justified approximation ([XGBoost Developers, 2026](https://xgboost.readthedocs.io/en/stable/tutorials/advanced_custom_obj.html)).

The same loss can demand different information and computation in different learners. Suitability for a neural model's gradient update alone leaves those other requirements unresolved.

When the direct objective is unavailable, consider task-relevant weights, candidate comparisons, or a surrogate. Specify which decision differences these preserve. Judge adoption from downstream results and use local metrics to explain changes.

### 5.8 Compare gains and revise under actual solving conditions

Count training reference solves, forward solves, perturbations or surrogate evaluations, and construction of caches and learned losses. With bounded compute, record available solutions, valid bounds, and termination status. Identify whether the loss uses exact optima, approximate outputs, or retained candidates.

For multiple solutions, specify tie-breaking or the intended solution set. Define feedback and recovery for infeasibility, timeouts, and numerical failures. Stronger training-time solves can provide supervision. Adoption depends on deployment budgets, constraints, versions, and actual recovery. Gains confined to ideal solving conditions require a further deployment comparison.

Lower task cost with acceptable independent intermediate quality supports the present route. If predictions improve but decisions stay the same, inspect task sensitivity. If the surrogate improves while true cost stalls, inspect approximation and candidate coverage. If repeated solves dominate cost, compare caching, local feedback, or staged training.

Retain independent learning or narrower task feedback when the gain falls short of the added complexity. Provide the objective, reference information, solver status, feedback mechanism, adjustable parameters, and intermediate requirements so that the complete alternatives can be implemented and compared.

## 6. Convey feedback across discrete choices, candidate truncation, and structured outputs

**When a hard choice or discrete structure intervenes, how can the upstream component learn? Which candidates does the mechanism cover, which objective does it approximate, and how much computation does it add?**

### 6.1 Locate the discrete interface to be crossed

Categorical choices, maximization, top-$k$ truncation, discrete structures, and combinatorial solvers can leave the final output unchanged after small score changes. Determine whether to improve scores, membership in the selected set, decisions within a structure, or the content consumed downstream.

These choices require different evidence. If selected items have continuous representations, downstream derivatives can update their content. Membership is controlled by a separate discrete decision. Describe how content adapts, how selection improves, and what supports each comparison.

Inspect the available candidate probabilities, conditional output quality, derivatives for continuous inputs, adjustable solver calls, or final scores. The first interfaces may support marginalization, surrogates, or perturbations. Section 7 covers learning primarily from outcome rewards.

### 6.2 Marginalize when several candidates can be evaluated

If a discrete intermediate variable has probabilities and the model can evaluate the target output conditional on each candidate, combine those possibilities in the learning objective. The final answer can favor intermediate choices that support it, reducing the need for a unique correct label at each step.

Specify the support, where probabilities come from, inputs to each conditional calculation, and whether the sum covers the full space or a finite approximation. A manageable set can be enumerated. Larger spaces may need truncation, sampling, or another approximation with a stated scope. Multiple conditional evaluations dominate the cost.

Marginal likelihood increases the total probability assigned to the observed outcome. Expected task cost weights candidate costs by probability and minimizes their expectation. Choose the objective justified by the task. Keep probabilities, costs, and arbitrary relevance scores distinguishable at the interface.

This approach suits tasks with multiple possible intermediate explanations when final outcomes discriminate among them. Independently meaningful quantities still need evidence if final supervision cannot identify them. Missing candidates require a change in support.

### 6.3 Specify what the generator supplies when answers supervise retrieval

Retrieval-augmented generation (RAG) treats documents as latent variables and trains the query encoder and generator using target-answer marginal likelihood. The original method fixes the document encoder and index and approximates the objective over the retrieved top-$k$ documents. RAG-Token marginalizes across this retrieved set at each token ([Lewis et al., 2020](https://proceedings.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html)). It needs target outputs, document-conditional output probabilities, and update interfaces for the selected components.

A fixed generator can judge a document's usefulness. REPLUG with language-model supervised retrieval (LSR) evaluates the specified output's likelihood under each document, constructs a target distribution over documents, and trains the retriever to match it ([Shi et al., 2024](https://aclanthology.org/2024.naacl-long.463/)). This needs conditional probabilities or equivalent scores. A text-only service requires another route through available evaluations of its outputs.

Atlas compares reader attention, document-conditional likelihood, and changes in likelihood when a document is removed. Some constructions stop gradients through the target in the retrieval loss, while the reader can learn from its own answer loss ([Izacard et al., 2023](https://www.jmlr.org/papers/v24/23-0037.html)). Complementary and redundant documents affect interpretation. Each score is a proxy for usefulness under a particular reader and context.

Updating only the query encoder allows the document index to stay fixed. A change to the document encoder requires a policy for re-encoding and refreshing the index. Recheck document-utility supervision after changes to the generator, prompt, or corpus. Actual answer quality and retrieval coverage jointly support retention.

### 6.4 Consider continuous relaxation when the consumer accepts soft inputs

If a hard choice offers little local feedback and the next computation can read probability mixtures, soft assignments, or continuous structures, introduce a continuous substitute. Train the producer on that computation and judge adoption on the deployed hard choices and complete output.

Define the mapping from legal discrete objects into the continuous space, the meaning of intermediate values to the consumer, and how deployment recovers legal objects. In combinatorial optimization, a continuous relaxation can incorporate solver structure into training, followed by rounding or structured recovery if supported by the original problem and chosen method ([Wilder et al., 2019](https://cdn.aaai.org/ojs/3982/3982-13-7041-1-10-20190703.pdf)).

Smoother feedback costs soft computation, additional solves, or recovery error. A mixture can mean something different from any real candidate, and a continuous solution may satisfy discrete requirements only after recovery. Assess the soft objective, recovered task cost, and actual hard constraints.

If the soft objective improves while hard outcomes stall, inspect recovery, selection boundaries, and whether the consumer has adapted to mixed inputs. Change the relaxation, add feedback from hard outputs, or preserve discrete execution in the forward pass.

### 6.5 Define the backward approximation when the forward pass must choose

For a learned categorical distribution, the Gumbel–Softmax relaxation yields reparameterized continuous samples ([Jang et al., 2017](https://arxiv.org/abs/1611.01144)). With independent standard Gumbel noise $g_i$, category probabilities $\pi_i$, and temperature $\tau>0$, the sample is $y_i=\exp((\log\pi_i+g_i)/\tau)\big/\sum_j\exp((\log\pi_j+g_j)/\tau)$. As $\tau\to0$, the sample approaches a one-hot draw, and gradient estimates can become more variable. Larger temperatures smooth the sample and move it further from a discrete draw. Identify the sampling operation approximated, the downstream use of the continuous result, and whether deployment samples or uses a deterministic rule.

If forward execution must be discrete, the downstream loss must supply a gradient with respect to a numerical encoding of the choice, or there must be an explicit differentiable surrogate, to use a straight-through estimator. It uses a discrete forward output and the derivative of a continuous substitute on the backward pass. The consumer sees hard outputs during training, but the substitute generally gives a biased gradient ([Jang et al., 2017](https://arxiv.org/abs/1611.01144)). A text-only application programming interface or terminal environment score calls for the statistical feedback in Section 7.

A closer approximation to a hard choice can also change numerical behavior and variability. Give the allowed approximation, actual forward behavior, and evaluation conditions. Check whether changes near selection boundaries reliably improve the final result.

Consider this route when hard execution matters, a continuous substitute has a defensible relationship to it, and real task quality can be evaluated. Persistently ineffective feedback favors a structured surrogate, repeated-solve perturbations, or returns on generated outputs.

### 6.6 Use structured perturbations when the solver can be called repeatedly

Some black-box differentiation methods apply when a combinatorial solver accepts learned weights, can solve again after a weight change, and the downstream loss provides a local derivative with respect to the solution vector. Check the specific solver interface and returned object.

[Vlastelica et al. (2020)](https://arxiv.org/abs/1912.02175) consider minimization with linear weights over a fixed feasible set for the same instance. The forward solve gives $y=y^*(\hat w)$. For a perturbation scale $\lambda>0$ and downstream gradient $\nabla_y L$, solve $y_\lambda=y^*(\hat w+\lambda\nabla_y L)$ and return $-\tfrac1\lambda(y-y_\lambda)$ as the gradient with respect to $\hat w$ of the local interpolating construction. This requires one additional solve per backward pass. Check the modified weight domain, solution representation, and budget. The interpolation scale trades informative changes against proximity to the original problem. Predicted constraints or feasible sets require separate treatment.

[Berthet et al. (2020)](https://proceedings.neurips.cc/paper_files/paper/2020/file/6bb56208f672af0dd65451f869fedfd9-Paper.pdf) perturb the weights randomly and define the smoothed solution map $y_\varepsilon(\theta)=\mathbb E_Z[y^*(\theta+\varepsilon Z)]$. Averaging $M$ perturbed solutions estimates this map. Its Jacobian uses a different average. For noise density proportional to $\exp(-\nu(Z))$ under the paper's regularity conditions, average $y^*(\theta+\varepsilon Z)\nabla\nu(Z)^\top/\varepsilon$. The original solver can be reused, with multiple calls and sampling variability. The derivative describes the smoothed map. Adoption depends on the actual discrete outputs.

For both approaches, retain constraints, solver accuracy, randomness, and failure status. Check separately how the consumer interprets an average representation and whether each discrete solve was feasible. If all that is available is an immutable output or one historical record, build another route from the available scores or logs.

### 6.7 Treat candidate support as part of the feedback path

Hard top-$k$ selection, beam search, filters, and solution caches restrict the objects a training objective can directly compare. Within-set scores, likelihoods, and rankings mostly learn from that set. Bringing an omitted candidate into the comparison requires additional information or computation.

Shared-parameter updates can affect future membership, so specify how candidates are regenerated. If a fixed set is reused, check that it still contains competitors capable of changing decisions. For persistently missing candidates, widen acquisition, supply informative negatives, or rerun generation. [Chapter VI](../data/allocation.md) addresses allocation of acquisition opportunities.

Keep candidate identities, feasibility, common context, and versions. If multiple objects form one structure, compare local choices under constraints consistent with that structure. A locally valid relaxation may require global recovery and verification.

If support limits the value of feedback, change the set or refresh policy first. If the set is sufficient but selection is weak, compare stronger ranking supervision, task costs, or discrete feedback mechanisms. These findings call for different changes.

### 6.8 Select from real discrete outcomes and feedback coverage

Compare available information, actual forward behavior, backward approximation, and cost. Several candidates with conditional probabilities may support marginalization. A consumer accepting soft inputs and supplying derivatives may support relaxation. Hard forward execution with a downstream gradient or differentiable surrogate may support a straight-through estimator. Structured solver interfaces allow specialized feedback. Outcome scores alone lead to Section 7.

Soft, interpolated, or smoothed training objectives explain the update direction. Judge adoption from deployed hard outputs, structural validity, coverage, and complete cost. Include changes in candidate count, recovery, solver budget, or index version in the comparison.

If feedback improves but actual quality stalls, inspect support, differences between the substitute and actual forward pass, and reliance on soft inputs absent at deployment. If actual quality improves at excessive cost, narrow the feedback path, reuse candidates, or acquire costly signals in stages.

Document the discrete boundary, candidate scope, approximate objective, inputs used in each direction, adjustable variables, and test of actual outcomes. [Chapter X](interfaces.md) continues to define generation and solving at inference.

## 7. Improve outputs and policies using outcome, preference, and process feedback

**When answer checks, execution outcomes, preferences, or judgments of a process express final quality, which feedback should produce training examples and which should change output or action probabilities? How can the component responsible for improvement receive an informative signal?**

### 7.1 Establish the evaluation unit, adjustable behavior, and comparison conditions

Evaluation can concern a final output, candidate set, module output, action sequence, or complete trajectory. A generator, ranker, tool-selection policy, correction policy, or verifier can be the learner. Connect the two and identify what one observation of feedback should change.

Final labels support supervised loss. Comparable outputs can supply pairwise preferences. Executable candidates with measurable consequences can yield task returns. Historical outcomes observed only for actions actually taken require the action support and identification conditions from [Chapter V](../data/supervision.md). Choose according to the objective and available interfaces when an observation supports several uses.

For each training record, retain the input available when the action occurred, the candidate or action, the producing model and configuration, permitted observations, feedback source, and time to which feedback belongs. A generated tool call is an action and its response is an observation. A correct answer obtained after the action can evaluate it, subject to the established deployment information boundary.

Check update permissions. A trainable policy usually needs probabilities for the relevant outputs or an equivalent learning interface. A fixed service returning text can propose candidates or evaluations. Persistent changes must occur in other trainable components or in prompts and configurations, as discussed in Section 8.

### 7.2 Use final checks to select examples and retain capabilities from search or teachers

If a model, teacher, search procedure, or agent produces some high-quality results and final checks can identify them, retain accepted outputs, trajectories, or module input–output pairs for supervision, distillation, or updated demonstrations. The learner receives examples of behavior conditional on inputs. Final feedback determines which examples enter learning.

The Self-Taught Reasoner (STaR) filters generated reasoning traces using final-answer checks. Reinforced Self-Training (ReST) separates data generation from reward-guided policy improvement so that generated data can be reused. Both connect final feedback to training data and can be combined with subsequent policy learning ([Zelikman et al., 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/639a9a172c044fbb64175b5fad42e9a5-Abstract-Conference.html), and [Gulcehre et al., 2023](https://arxiv.org/abs/2308.08998)).

Filtering can feed existing supervised training and transfer some benefit from expensive training-time search into faster predictions. It depends on the supply of successful candidates. A task with no successes supplies nothing to imitate through filtering, and retaining only easy inputs narrows coverage. Obtain better candidates, appropriate exploration, or more informative feedback when these problems arise. [Chapter VI](../data/allocation.md) determines the allocation of opportunities.

The check should cover what the learner will copy. A correct final answer supports learning that answer. Before copying a complete trajectory, identify any intermediate steps that require independent correctness and any internal steps allowed to vary. If a teacher has richer information, keep it on the supervision or filtering side and reconstruct genuinely available inputs for the deployed learner.

For continuing improvement, identify where new gains can originate, such as broader search, better checks, new observations, or combinations of existing skills. The teacher supplies candidates, the task criterion selects examples, and the learner retains reusable patterns. Selecting a better answer for one request improves that solve. Updating the model or examples for subsequent requests makes the change persistent.

### 7.3 Choose direct policy updates or a learned evaluator according to the use of preferences

Pairwise preferences are useful when relative quality is easier to judge consistently than an absolute score. Check that both outputs answer the same input under the same requirements. Specify the quality dimensions compared and the covered candidates. A binary preference may carry too little information to distinguish a minor improvement from a severe loss.

**Direct preference optimization (DPO)** uses a preferred output, a disfavored output, and a reference policy to define a policy update. The original derivation uses a particular preference model and a reference-regularized policy objective, avoiding a separate reward-model fit and subsequent reinforcement learning loop. For one comparison, its loss is

$$
\mathcal L_{\mathrm{DPO}}=-\log\sigma\Big(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}-\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\Big),
$$

where $\sigma$ is the logistic function, $y_w$ is the preferred output, and $y_l$ is the disfavored output. In the underlying regularized reward objective, a smaller $\beta$ assigns less penalty to departure from the reference. Define the preference being improved and its relation to actual task cost ([Rafailov et al., 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html)).

A stable paired dataset, an adjustable policy, and a reason to simplify training favor this approach. Most direct evidence concerns the candidates and distinctions actually compared. Supply additional comparisons to cover broader behavior. Reference regularization moderates changes in behavior. Execution mechanisms still enforce hard constraints on individual outputs.

**Training an evaluator before improving the policy** turns expensive expert or human comparisons into scores for new candidates. InstructGPT uses demonstrations, output comparisons, and learned rewards in successive stages ([Ouyang et al., 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/b1efde53be364a73914f58805a001731-Abstract.html)). This arrangement serves repeated evaluation of new outputs if training can afford generation and scoring. Evaluator coverage, error, and maintenance enter the design.

If preferences concern full trajectories and only one module will update, check whether the comparisons distinguish behavior that module can control. Preserve absolute feedback for explicit costs, violations, or risk levels, using preferences for the dimensions that support comparison. Define preference quality, actual task cost, and retention requirements individually.

### 7.4 Use task returns to connect discrete behavior to final outcomes

When the system can generate new answers or actions and observe their returns, it can change their selection probabilities according to performance. Policy-gradient methods estimate an update from the probabilities of sampled actions and their returns. The discrete answer, executor, and reward calculation need no derivative. A trainable policy, suitable probabilities, and credible outcome feedback are required ([Sutton et al., 1999](https://papers.nips.cc/paper_files/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html)). In the single-decision form, $\nabla_\theta J=\mathbb E[(R-b)\,\nabla_\theta\log\pi_\theta(a\mid s)]$. A baseline independent of the sampled action given the state preserves this expectation and can reduce variance. With several independent responses to the same input, the mean return of the *other* responses gives such a baseline. If the response's own reward enters a simple group mean, the centered estimator is scaled by $(K-1)/K$ for $K$ independent samples, before any further normalization. If the update also divides by a group standard deviation computed from those same rewards, this constant-factor calculation no longer describes the full update. [Kool et al. (2019)](https://openreview.net/pdf?id=r1lgTGL5DE)

This approach suits tasks with easily evaluated final outcomes, difficult step-level action labels, or worthwhile behavior beyond existing demonstrations. Costs include generation and execution, noisy or sparse returns, and unstable statistical estimates. If most candidates receive the same score, establish a basic capability first, use verified examples, narrow the update scope, or add credible process feedback.

Rules and learned evaluators can both supply rewards. DeepSeek-R1-Zero used rule rewards including accuracy and format. The full DeepSeek-R1 combined several training stages and used model-based rewards for broader objectives ([DeepSeek-AI et al., 2025](https://www.nature.com/articles/s41586-025-09422-z)). Identify the evidence and adjustable behavior at each stage when combining mechanisms.

Correct-answer likelihood, preference optimization, and actual returns use different information. Returns can be more direct where many outputs are valid and quality depends on execution. Reliable labels remain valuable when the initial behavior is unstable. Supervision can establish a usable output distribution before final feedback targets remaining delivery errors.

Include agreed costs such as calls, latency, or first-response quality as objectives, limits, or acceptance criteria according to their actual role. Adding rewards changes behavior preferences. For reward shaping, establish how the additional signal relates to the original objective and under what conditions ([Ng et al., 1999](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf)).

Potential-based reward shaping can make terminal feedback denser while preserving optimal policies under its assumptions. [Chapter V, Section 12.7](../data/partial.md#127-improve-credit-assignment-with-process-signals-and-reward-redistribution) introduces the form. Given a state potential $\Phi$ and the task's discount factor $\gamma$, add $\gamma\Phi(s')-\Phi(s)$ for the transition from $s$ to $s'$. In a finite horizon, include time where necessary and ensure terminal potentials yield a policy-independent boundary term. In an infinite horizon, require the discounted terminal term to vanish under the relevant convergence conditions. This approach needs a potential that conveys useful progress. Direct rewards for step correctness, length, or other process scores define additional quality or cost preferences that must be justified in their own right ([Ng et al., 1999](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf)).

### 7.5 Distinguish correctness, progress, and action value when assigning credit over time

A terminal outcome can train a policy, but decisive actions, recovery steps, and irrelevant actions often occur together on a long trajectory. Determine whether the terminal return already distinguishes the behavior to improve before adding local feedback, segment objectives, or value estimates.

| Signal | Judgment it supports | What remains to establish |
|---|---|---|
| **Final result or complete return** | Performance of the output or trajectory on the objective | Which actions update, how terminal credit is assigned, and how incomplete runs are scored |
| **Step correctness or local rule check** | Whether a step meets an independent requirement | Coverage of deployment states and local conditions that must hold |
| **Prediction of success from a process state** | Expected outcome if execution continues | Continuation policy, available actions, and remaining budget |
| **Action comparison or estimated advantage** | Value of the current choice relative to an alternative | Comparison evidence, action support, estimation bias, and changed conditions |
| **Error explanation or proposed revision** | Where alternatives may be worth proposing | How to turn advice into testable changes and what evidence selects them |

Process feedback can train a verifier, selector, or value model. Updating a policy requires a further objective connecting that feedback to its actions. [Lightman et al. (2024)](https://proceedings.iclr.cc/paper_files/paper/2024/hash/aca97732e30bcf1303bc22ac3924fd16-Abstract-Conference.html) primarily trained reward models and evaluated them by selecting the best of $N$ solutions. To train the generator, specify whether selected outputs become distillation examples, scores become policy returns, or another connection changes generation.

Agent Lightning converts complex execution traces into training examples and allows updates to selected calls. The algorithm described by [Luo et al. (2025)](https://arxiv.org/abs/2508.03680) assigns the same terminal reward to individual large language model calls before single-turn learning. This explains how execution and training can connect. Finer attribution requires local comparisons or appropriate estimators.

Holding other conditions fixed while substituting a module output can show whether stronger feedback to that module is worthwhile. Record the other components, candidate set, and budget used in this conditional diagnosis. Expand the comparison and update scope when interactions between components matter.

### 7.6 Cover states the learning policy will actually visit

Changing a policy changes subsequent observations, tool responses, and states. Expert traces can establish capabilities, old traces can be reused under suitable conditions, and current trajectories reveal errors the deployed policy actually encounters. Specify the state distribution attached to each signal and how relevant data will be obtained after it changes.

Self-Correction via Reinforcement Learning (SCoRe) trains on multiround correction trajectories generated by the model itself and jointly considers first answers and subsequent revisions. [Kumar et al. (2025)](https://proceedings.iclr.cc/paper_files/paper/2025/hash/871ac99fdc5282d0301934d23945ebaa-Abstract-Conference.html) examine the mismatch between offline correction data and the errors the current model makes. Identify whose mistakes the policy is learning to correct.

Keep first-answer quality, final quality, and revision cost distinct. Rewarding only improvement over the first answer can create an incentive for poor initial answers. Rewarding only final success leaves the number of attempts unresolved. State which behaviors the design should protect.

Distinguish stored generated candidates from historical action logs. Candidates that can be rerun may acquire new checks for several alternatives. Logs often contain an outcome only for the action taken. Before using those outcomes to improve a policy, establish which alternatives the log supports ([Chapter V, §11.3](../data/partial.md#113-establish-identification-and-support-for-alternative-actions)). If the estimator is still undecided, compare the options in [Chapter V, §11.4](../data/partial.md#114-compare-ways-to-use-feedback-under-these-conditions). In a contextual bandit, if logged propensities $\pi_0(a_i\mid x_i)$ are known and support and identification conditions hold, a target policy's expected return can be estimated by $\hat R(\pi)=\frac1n\sum_i r_i\,\pi(a_i\mid x_i)/\pi_0(a_i\mid x_i)$. For a target policy fixed independently of these logs, the estimator is unbiased under those conditions. Large ratios can produce high variance. Capping each ratio limits individual contributions and can introduce bias. Counterfactual risk minimization combines clipping with a variance-sensitive penalty to select a policy. Evaluate the selected policy separately ([Swaminathan and Joachims, 2015](https://proceedings.mlr.press/v37/swaminathan15.html)). A sequential agent also changes the states encountered after each action.

Rescoring a cached candidate changes its assigned reward while leaving its sampling distribution intact. Fresh on-policy samples, trajectories from older policies, and successful samples filtered for supervision require different objectives. For target-policy returns or gradients estimated from old samples, check the on-policy assumption, applicable off-policy correction, or valid offline objective. Retain behavior probabilities and support, including the actual sampling, truncation, and filtering rules.

When new interaction is permitted, execution design must account for authorization, cost, feedback delays, and resets. Specify which policy the new feedback updates and when it will be refreshed. Where current support is weak, consider narrower updates, additional verifiable candidates, or authorized new feedback.

### 7.7 Keep evaluator coverage aligned with the behavior being optimized

Rules, people, and learned evaluators have different sources of error. Execution checks cover tested conditions, preferences cover the defined qualities, and reward models also depend on their training distribution and capacity. Use the evidence from [Chapter V](../data/supervision.md) to assess whether behavior produced by optimization remains within range.

Searching for high-scoring outputs can amplify small evaluator errors. [Gao et al. (2023)](https://proceedings.mlr.press/v202/gao23h.html) studied reward-model overoptimization and found settings in which proxy scores kept rising while the more reliable reference score fell. Retain independent task evidence and use it to judge whether stronger optimization is worthwhile.

Keep local checks or supervision for independently required intermediate content. Where model scores diverge from real outcomes, add direct reference feedback, narrow the update, or use a more direct task signal. If updating the evaluator, record labels, versions, and effective dates so that policy scores retain an interpretable context.

For new high-scoring but poor behavior, inspect the signal's definition and coverage. For nearly identical returns, inspect candidate supply and feedback density. For gains on training trajectories that fail in deployment, inspect states, inputs, and budgets. Revise the signal, data, or adjustable scope according to the diagnosis.

### 7.8 Choose a combination capable of producing continued improvement

Readily available successes and reliable checks favor learning from filtered examples. Stable preferences and an adjustable policy support direct preference optimization. Repeated execution with task returns can support policy learning. A long process with coarse terminal feedback can justify credible process objectives or local updates. Give each mechanism a distinct purpose in the combination.

## 8. Optimize reusable prompts and configurations around fixed models

**When models or tools remain fixed, which reusable instructions, examples, and settings should task outcomes change? How will the system generate candidates, evaluate combinations, and retain the improvements for future requests?**

### 8.1 Identify variables that can change persistently

List controllable system instructions, module prompts, few-shot examples, query templates, tool descriptions, input organization, fusion parameters, and selection or stopping settings within the agreed range. Identify variables shared across components, those tied to a role, task, or version, and behavior fixed by the requirements.

A model with frozen weights can respond differently to input configuration. Final feedback can evaluate a complete program and select a configuration for later use. Record fixed and adjustable model weights, prompts, and tool conditions separately because all affect behavior.

Distinguish changes to an answer, search trajectory, or temporary plan for one request from updates retained across requests. [Chapter X](interfaces.md) addresses the former. A successful instance can supply later training data after suitable filtering and a reusable update.

Check that an available setting can affect the main gap. Instructions can help a model use information it already has. Missing observations, unreachable candidates, or loss of necessary structure at an interface require the relevant information or solution-design change.

### 8.2 Select module examples and program settings using complete task outcomes

When representative inputs and a computable final metric exist but individual modules lack labels, run the program, record module traces, and use outcomes to select demonstrations or configurations. DSPy organizes language-model programs into modules with explicit interfaces. A task metric helps collect and select demonstrations, thereby influencing the modules on subsequent requests ([Khattab et al., 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f1cf02ce09757f57c3b93c0db83181e0-Abstract-Conference.html)).

Provide module input and output formats, positions for variable instructions or examples, permitted data, the runnable program, and the metric. A successful result can make its trace a candidate source. Modules with independent semantic requirements still need appropriate local checks.

This can save module-level annotation and provide examples of actual interactions. A successful trace can contain redundant or accidentally effective steps. A module called mainly on easy tasks will have limited demonstration coverage. Inspect invocation conditions, successful traces, and unrepresented states before collecting more data.

The same feedback can propose module examples and compare whole configurations. Preserve the correspondence between the selected examples and the measured program change so that the result identifies a reusable configuration.

### 8.3 Choose local or joint search from interactions between variables

An upstream prompt can change the information passed downstream. A downstream instruction can change its interpretation. Known interactions justify joint comparisons. When interfaces are stable and a gap is local, fix the remaining settings and vary a few candidates.

The Multi-prompt Instruction Proposal Optimizer (MIPRO) proposes instructions from the program and data, constructs demonstration candidates, and searches multistage combinations using final task scores. Bayesian search uses previously evaluated combinations to guide the next trial. Evaluate interacting modules together because assembling individually strong instructions need not yield the best program ([Opsahl-Ong et al., 2024](https://aclanthology.org/2024.emnlp-main.525/)).

| Established relationship | Scope of comparison | Tradeoff |
|---|---|---|
| **One module accounts for the gap and other interfaces are stable** | Fix the rest and compare local settings | Cheaper, easier attribution, with gains limited by the available local variables |
| **Upstream expression and downstream interpretation interact** | Compare relevant modules jointly or alternate updates by block | Can improve coordination, with more combinations and subsequent replacement checks |
| **Many candidates and costly complete evaluation** | Allocate trials using prior results, cheap screening, or a predictive surrogate | Saves calls but can screen out genuinely effective combinations |
| **A few numerical settings have only an overall score** | Bounded numerical search or appropriate black-box optimization | Few interface requirements, with a need for repeated evaluations and noise handling |

For numerical variables, parameter-space black-box optimization can estimate directions from whole-program scores after perturbation. Textual prompts require a mechanism that proposes valid text. Choose by variable type, evaluation budget, and stability, leaving search implementation to the relevant method ([Salimans et al., 2017](https://arxiv.org/abs/1703.03864)).

Repeatedly proposing similar changes with flat performance can indicate an overly narrow search scope. Highly variable rankings can reflect execution noise, task composition, or module interactions. Identify the missing evidence that could distinguish candidates before increasing trial counts.

### 8.4 Use written feedback to propose changes and task results to evaluate them

A final score can rank configurations. Execution errors, module traces, and reliable comments can identify omitted conditions, misinterpretations, or problematic interfaces. This richer information can narrow the changes worth proposing.

TextGrad propagates natural-language criticism along computational dependencies to propose edits to adjustable text. It can update reusable prompts or revise a single instance's output. The former is the scope here. The messages are critiques and suggestions. Task evaluation establishes the effects of the proposed edits. Numerical gradients require a differentiable interface ([Yuksekgonul et al., 2025](https://www.nature.com/articles/s41586-025-08661-4)).

GEPA uses execution traces and feedback to reflect on prompts, compare edits, and retain candidates with complementary performance across individual examples. Retaining per-instance strengths keeps the search from following only the highest overall mean. Define subgroup or multi-objective retention separately if required by the task ([Agrawal et al., 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0e9e708b6f48e14fd0ac29e167413f76-Abstract-Conference.html)).

Check that the feedback model sees enough execution evidence and that the variable criticized is adjustable. A prompt edit responding to missing data, tool state, or chance variation may address the wrong cause. Turn the comment into a candidate change and rerun under comparable task conditions.

Written feedback provides more information than one score but adds reflection calls, context reading, and verification. Treat explanations as hypotheses. Final metrics, required intermediate behavior, and executed results determine which changes to keep.

### 8.5 Match examples, prompts, and deployment inputs to their intended roles

Reusable examples can demonstrate format, decision boundaries, tool use, or an intermediate interface. Identify the capability each example should supply and whether deployment has comparable inputs. Longer prompts and more examples consume context and increase cost. Include them in the agreed budgets.

Teachers, known outcomes, and extra offline information may construct good demonstrations during development. In a deployed configuration, demonstration inputs should reflect permitted observations. Place known answers or offline results on the demonstration-output or evaluation side. Provide information about the current request only if available at deployment, using the visibility findings from Chapters IV, V, and VII.

For module examples extracted from full traces, retain the upstream version and interface. If demonstrations assume human-corrected, ideal upstream outputs and deployment supplies errors or missing fields, evaluate the downstream prompt on those actual inputs.

Fixed examples belong to the saved configuration. Retrieving examples after each request arrives introduces an execution component with its own inputs. Optimize a previously defined retriever's reusable settings here. Adding retrieval itself requires revisiting the procedure in [Chapter X](interfaces.md).

Prompts should preserve a module's independent output responsibilities. An internal encoding that may adapt freely can change more, provided the consumer still receives a usable format and necessary information. [Section 10](updates.md#10-preserve-intermediate-meaning-and-independent-quality) covers semantic requirements.

### 8.6 Version interacting modules together and account for the effects of local edits

New instructions can change the distribution another module receives. Save jointly optimized upstream and downstream settings as a matched configuration and specify which pieces can be replaced independently. A prompt string alone omits the interface, models, and tool conditions needed to interpret it.

Associate each reusable configuration with model versions, module instructions, example sources and selection rules, interfaces, tool descriptions, retrieval or index conditions, tasks, and budgets on which it depends. Identify changes in external state that require reevaluation.

A reliable module can keep its prompt, examples, and model version while other modules adapt. Changing one shared system prompt affects several roles even with frozen weights. Common example pools and tool descriptions have similar effects. Define update scope by actual sharing.

If a module improves locally but the whole result declines, examine the interface and its consumers. If the whole improves while an independent responsibility declines, retain supervision or narrow the update. Expand joint adaptation when multiple components limit the result together and document the dependencies it creates.

### 8.7 Set search intensity from evaluation cost and independent evidence

Repeated full-program execution can dominate configuration search. Budget for proposals, model and tool calls, storing traces, final evaluation, and rechecks. Avoiding parameter training may still require many more feedback calls.

Small task batches, reusable cached results, or cheaper evaluations can screen candidates before full comparisons. Identify computations genuinely unaffected by a change and screenings that could alter the ranking. Regenerate downstream outputs when an upstream change alters their inputs.

Randomness in generation, tool use, and evaluation affects a single high score. Retain inspectable traces and use validation to determine an adequate comparison. If a language model scores outputs, record its inputs, quality standard, and version so configuration and scoring changes remain distinguishable.

A repeatedly searched task set serves as learning data. A selected configuration needs independent adoption evidence. If search scores rise while independent performance stalls, inspect coverage, proxy objectives, and the search range before increasing the budget. Reward-model overoptimization also illustrates a risk when selecting prompts or searching candidates against a proxy ([Gao et al., 2023](https://proceedings.mlr.press/v202/gao23h.html)).

Compare quality under fixed execution budgets separately from gains obtained with more context, examples, or calls. This identifies improvements that can be retained under actual deadlines and cost limits.

### 8.8 Deliver a runnable, reusable configuration change

A fixed model, available task feedback, and a few adjustable variables that affect the main gap can make configuration optimization a complete first choice. Stable interfaces and filterable traces support demonstration construction. Clear interactions support joint search. Informative error explanations can improve proposal generation.

If candidate scope, inaccessible information, or fixed model capacity limits progress, locate the gap and revisit the corresponding data, model, or procedure. Retain a simpler, affordable configuration that meets requirements.

Provide fixed and adjustable variables, module sharing, candidate generation, task evaluation, use of written feedback, search and deployment budgets, configuration and data versions, independent adoption evidence, and triggers for adaptation. The improvement must be reusable on future requests and judged by full-task outcomes.
