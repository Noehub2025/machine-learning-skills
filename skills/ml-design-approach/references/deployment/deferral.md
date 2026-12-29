# Acceptance, deferral and fallback

Chapter XIV · [§§1–6](routing.md) · [§§7–10](combine.md) · §§11–16

## 11. Decide which results can be delivered and which need further handling

**Which results meet the task requirements for direct delivery, where should the remaining cases go, and what evidence supports that boundary?**

### 11.1 Express delivery requirements as actionable criteria

Identify scope, hard constraints, tolerances, and deadline. Distinguish properties checkable on the request, statistical properties estimable on representative outcomes, and facts knowable only when actual outcomes arrive. Correct fields and format make the result usable by the receiver. A constraint check establishes the tested property. Historical outcomes support a statistical judgment under corresponding conditions. When individual ground truth is unavailable, specify the statistical basis for acceptance and how the task handles residual uncertainty.

Apply the rule at the correct unit, whether a request, prediction, structural component, or jointly constrained group. Check required relationships on the complete unit. Combining locally accepted results can introduce a new violation.

### 11.2 Describe selective prediction through coverage and conditional risk

In *selective prediction*, a predictor answers some requests while the rest follow another path. With predictor $f$, task loss $\ell$, and indicator $g$ for accepting the prediction,

$$
\operatorname{coverage}=\mathbb E[g(X)],\qquad
R_{\mathrm{sel}}=\frac{\mathbb E[\ell(f(X),Y)g(X)]}{\mathbb E[g(X)]}.
$$

Selective risk is the mean loss among answered cases and requires positive coverage. Maximize coverage within a risk limit or minimize loss at a required coverage. Use the task's asymmetric losses where relevant. The risk–coverage relationship describes what the selector achieves ([Geifman & El-Yaniv, 2017](https://proceedings.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html)).

Track completed referrals, delayed completions, partial results, and final noncompletion separately. Suppose answering everything gives 10% error. Accepting 80% of cases at 4% conditional error produces errors on 3.2% of all requests. The model's error on the remaining 20% is 34%. If a recipient completes those cases with 8% conditional error, total error is $0.8\times4\%+0.2\times8\%=4.8\%$, plus the cost and delay of referring 20%. Reporting only 4% misses both. For a long generated answer or a group of decisions, define loss per complete output, factual unit, or decision consequence. The choice changes which outputs qualify.

### 11.3 Choose post-hoc assessment, learned selection, or joint design

| Observed condition | Route to compare | Benefit and cost |
|---|---|---|
| Competitive predictor with stable links between signals and error | Retain it and add rules, a threshold, or an error predictor | Small modification, provided the check detects relevant errors at affordable cost |
| Existing scores discriminate poorly but suitable feedback exists | Learn a selection function from request, output, and checks | Combine multiple signals. Verify decisions independently on actual deployment inputs. |
| Prediction must improve at a particular coverage and post-hoc selection limits it | Learn prediction and acceptance together | May improve the relevant coverage region. Reassess both outputs and runtime cost. |
| Common requests already qualify and additional checks have no identifiable gain | Deliver directly with required checks | Fewer dependencies. Reconsider as errors or requirements change. |

SelectiveNet jointly learns prediction and selection ([Geifman & El-Yaniv, 2019](https://proceedings.mlr.press/v97/geifman19a.html)). State which coverage range and which errors the design should improve.

### 11.4 Link each signal to the problem it can detect

Use relevant signals already available before buying another check. Combined signals retain their separate meanings.

| Signal | Judgment it supports | Conditions to confirm |
|---|---|---|
| Format, type, range, and constraint checks | Interface compatibility or defined feasibility | Checked properties, inputs, rules and versions, and repair owner |
| Probabilities, margins, intervals, or predicted-error scores | Likelihood of error or large loss in similar cases | Relation to actual loss, calibration needs, and risk at a threshold |
| Domain, missing fields, or distribution-change indicators | Distance from conditions with existing quality evidence | Changes detected and capabilities that can handle them |
| Disagreement among outputs | Sensitivity to models, samples, or input conditions | Task-level equivalence, generation cost, and association with errors |
| Evidence support, verifier, or evaluator score | Support on a named quality dimension | Scope, verifier errors, and other necessary properties |

An executable test establishes behavior it covers. Record format, local feasibility, and complete-answer quality separately. Treat a large language model (LLM) evaluator as a learned component with its own inputs, judgment task, and evidence.

Semantic entropy groups generated answers with equivalent meaning. It can detect a class of unstable errors across samples. A consistently repeated error may have low entropy ([Farquhar et al., 2024](https://www.nature.com/articles/s41586-024-07421-0)). Count sampling and equivalence judgments and check whether the target task contains enough of the errors detected.

### 11.5 Distinguish ranking errors from calibrated probabilities

Prioritizing likely failures needs a score that ranks high-loss cases appropriately. Probability thresholds and tradeoffs with recipient costs also need evidence that a numerical probability has its intended frequency interpretation. A score may rank well and still be miscalibrated. Post-hoc calibration addresses calibration ([Guo et al., 2017](https://proceedings.mlr.press/v70/guo17a.html)). [Chapter IX, §6.4](../models/reuse.md#64-preserve-discrimination-while-correcting-probability-or-distribution-estimates), covers temperature scaling and expected calibration error. [Chapter V, §3.3](../data/supervision.md#33-use-individual-outcomes-to-learn-probabilities-and-distributions), covers log loss and the Brier score.

Specify what is calibrated, whether base-model probabilities, router win probabilities, evaluator acceptance probabilities, or a fused forecast. Recheck after filtering, rewriting, or combining outputs. Cover the score range where decisions will be made. Outcomes only from high-scoring accepted cases leave low-score risks and recipient gains unresolved. Check data coverage and risk on required subgroups and settings. Validation design handles splits, calibration estimation, and threshold comparison.

### 11.6 Match the threshold and guarantee to the actual risk

Specify whether the target is the fraction wrong among answered cases, the cost of a particular error, failure of a prediction set to cover the outcome, or another loss. Match the guarantee and finite-sample uncertainty to that target. For a fixed acceptance rule and independent Bernoulli error observations among accepted cases, 10 errors in 500 yield 2% empirical error and a one-sided 95% Clopper–Pearson upper bound of about 3.4%. Zero in 500 still gives an upper bound near 0.6%. Lower target ceilings need more accepted calibration cases. Threshold selection using the same outcomes needs a procedure that accounts for selection.

Selective classification can control answered-set risk under an appropriate construction and sampling conditions ([Geifman & El-Yaniv, 2017](https://proceedings.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html)). For bounded losses that decrease monotonically with the control parameter and satisfy the method's regularity and exchangeability conditions, the basic conformal risk control guarantee averages over both calibration data and a future case ([Angelopoulos et al., 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html)). A high-probability guarantee over calibration samples on the future risk of the resulting fixed rule is a different target. Use a construction for that guarantee, such as risk-controlling prediction sets ([Bates et al., 2021](https://doi.org/10.1145/3478535)).

Conformal risk control takes

$$
\hat\lambda=\inf\Bigl\{\lambda:\frac{n}{n+1}\hat R_n(\lambda)+\frac{B}{n+1}\leq\alpha\Bigr\},
$$

Here $\hat R_n$ is empirical risk on $n$ calibration cases, $B$ bounds loss from above, and $\alpha$ is the target. The loss curves must be exchangeable across cases and right-continuous and nonincreasing in $\lambda$. If the displayed set is empty, use $\lambda_{\max}$. The guarantee assumes the loss at this endpoint is at most $\alpha$ almost surely. For zero–one loss with $n=1{,}000$ and $\alpha=0.05$, the displayed test requires empirical risk at most $(0.05\times1001-1)/1000=0.04905$, about 4.9%.

State the controlled quantity, sampling assumptions, and allowed output. Selective risk is a conditional ratio requiring a valid method for that ratio. Marginal set coverage applies to set outputs ([Chapter I, §6.6](../formulation/targets.md#66-define-what-an-interval-or-set-should-cover), distinguishes marginal and conditional coverage). A task requiring one decision must still specify how to derive it from a set. The guarantee supports a decision rule. Actual outcomes establish individual correctness.

### 11.7 Assess whether to release the current answer and whom to defer to

High current risk may trigger further work. Compare actual recipients on those cases, their availability, and completion costs. The same cases may challenge model and expert alike. A specialist can also improve substantially on cases the model considers relatively easy.

*Learning to defer* accounts for expert errors and referral costs in the system objective and needs evidence on recipient outcomes ([Mozannar & Sontag, 2020](https://proceedings.mlr.press/v119/mozannar20b.html)). With a common loss scale, defer when $\mathbb E[\ell_{\mathrm{model}}\mid x]>\mathbb E[\ell_{\mathrm{expert}}\mid x]+c(x)$, where $c(x)$ is the referral cost in loss units. Filter first on mandatory conditions and actual availability where required.

With limited capacity, prioritize expected referral gains, consequences, and deadlines. Suppose model and expert error probabilities are 0.40 and 0.35 on A, and 0.25 and 0.02 on B. Referral costs 0.05 in both cases. Net gain is zero for A and 0.18 for B. With one slot available, refer B despite the model's greater uncertainty on A. Section 12 covers acceptance and [Chapter XIII](../inference/reuse.md) the latest affordable escalation.

### 11.8 Maintain acceptance rules as inputs, models, and recipients change

Input sources, model versions, prompts, candidate generation, and evaluation evidence determine what a score means. Recheck calibration and thresholds after changes, including distribution shift. Confidence quality can change under shift, and relevant out-of-domain examples can support a better error predictor ([Ovadia et al., 2019](https://proceedings.neurips.cc/paper_files/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html); [Kamath et al., 2020](https://aclanthology.org/2020.acl-main.503/)).

Record acceptance and referral rates, final completion, and feedback available under each condition. A change in rate prompts investigation. Quality changes require outcome evidence. Retain a version-linked route for delayed feedback. Adopt a boundary when it improves the specified risk and all remaining handling, coverage, and cost requirements are met. If most cases proceed to another responder, distinguish insufficient base capability, poor discrimination, and inappropriate recipient conditions before changing the model, learning design, or allocation.

## 12. Defer to an authorized expert or other recipient

**Which cases should go to another capability, what should it see and do, and how will the handoff produce a usable result by the deadline?**

### 12.1 Design deferral around what the recipient can supply

Identify the missing capability and the cases it affects. It might be specialist knowledge, a different input view, a mature solver, higher conditional predictive quality, or required decision authority. An *expert* here can be a person, specialist model, rule system, or solver responsible for a judgment or computation. Evaluate actual results, scope, acceptance, and completion. People may outperform models on some requests but be slower or make more errors on others. Compare the combined system with viable standalone alternatives ([Wilder et al., 2020](https://ijcai.org/proceedings/2020/212)).

Include the additional records, tools, or access that support the recipient's advantage. Learning-to-defer formulations can allow experts information the model lacks ([Mozannar & Sontag, 2020](https://proceedings.mlr.press/v119/mozannar20b.html)). Verify that the deployed recipient receives it and include its acquisition cost. Re-estimate the benefit if access changes.

### 12.2 Specify whether the recipient answers, checks, repairs, or decides

| Responsibility | Materials to receive | Required return |
|---|---|---|
| Independently complete the same task | Original request, necessary facts, permitted information, and delivery requirements | Independent complete answer and necessary grounds |
| Review a named quality dimension | Result, evidence, and scope of review | Findings, defects, and coverage. A designated component forms the subsequent result. |
| Correct an existing answer | Current result, diagnosed problem, context, and constraints | Revised result and affected scope for final acceptance |
| Continue solving | Compatible problem representation, valid state, constraints, and remaining conditions | Complete solution, valid portion, or explicit solver state |
| Make the final decision | Existing results, disagreements, evidence, and scope of authority | Recognized final decision or a further-processing state |

Define the role or combination of roles for each call. Evidence about independent task completion need not establish the ability to review one property, or vice versa. An agent can offer a second opinion, check evidence, revise, or assist a human. Evaluate a teacher or evaluator on the supervision it supplies. Evaluate a final decision maker on delivered results. Record the receiving role and final responsibility separately.

### 12.3 Select experts by conditional strengths and actual availability

For one stable recipient, begin with scope rules and comparable conditional losses for model and expert. Post-hoc learning to defer retains a competitive base model and learns a separate deferral rule ([Narasimhan et al., 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/bc8f76d9caadd48f77025b1c889d2e2d-Abstract-Conference.html)). For multiple recipients, specify supported inputs, objects, specialist strengths, output duties, and current availability. Use a fixed mapping for established specializations or estimate conditional losses when strengths vary with inputs and suitable feedback exists. Multi-expert deferral chooses whether to refer and to whom, requiring evidence on individual expert performance ([Verma et al., 2023](https://proceedings.mlr.press/v206/verma23a.html)).

If two experts are needed, state whether they give independent opinions, review different properties, or return complete outputs. Use Sections 8–10 for coordination. Compare an under-observed newcomer in a supported limited role before widening its scope.

### 12.4 Include capacity and deadlines in the eligible set

Read or estimate acceptance windows, queue state, service time, concurrency, and required supplementary material. Allow for waiting, actual handling, return, and final acceptance within the request's remaining time.

Allocate scarce capacity using expected quality gain, error consequences, resources occupied, and deadlines. The project may maximize total quality subject to capacity or prioritize specific delivery requirements. Use actual receiver records for capacity and service time. Define an authorized alternative for rejection, overflow, unavailability, or late return. [Montreuil et al. (2026)](https://proceedings.mlr.press/v300/montreuil26b.html) study online deferral with varying experts and selective feedback. Match any use to actual availability and feedback. Section 13 covers waiting and [Chapter XIII](../inference/reuse.md) covers scheduling.

### 12.5 Provide a handoff the recipient can act on

Match task identity, scope, conditions, and remaining responsibility to the recipient's input. Include:

- The goal, specific question, preserved conditions, and scope of the required result.
- Original observations, objects and times, citations, valid versions, and relevant data quality.
- Completed steps, valid existing outputs, failed checks, and unresolved issues.
- Which model drafts, scores, explanations, or expert opinions are shown and in which order.
- Acknowledgment, deadline, return format and location, final acceptance, and delivery destination.

A summary can save reading time if original evidence remains traceable within authorized access. An omitted condition can prevent a capable expert from doing its job. Send a structured problem directly to a compatible solver and organize material for a human around the actual judgment. [Chapter X](../system/interfaces.md) and data preparation implement these interfaces.

### 12.6 Design independent review and model-assisted work separately

For an independent opinion, let the expert first judge the original materials and view the model result later. For efficient correction, present the draft for immediate review. Record time, errors, and disagreements under each configuration.

[Buçinca et al. (2021)](https://www.eecs.harvard.edu/~kgajos/papers/2021/bucinca2021trust.shtml) studied requiring an initial judgment, delaying advice, and showing advice on demand. Their particular tasks showed potential to reduce overreliance alongside costs in cognitive effort and acceptance. Compare the complete human–model interaction for the intended population and interface. Independent expert answers estimate unaided performance. Displaying advice in deployment calls for evidence on aided performance, including model errors the expert corrects and initially correct human judgments advice leads astray. If a narrow executable check suffices, compare its capability and expense before adding a full review.

### 12.7 Retain selection conditions, delays, and grounds for expert feedback

For each request record available recipients, whom the system chose and why, what they saw, and final status. Link true outcomes by observation time and source. Acceptance, receipt of an opinion, and availability of outcome feedback are distinct events.

Expert records often cover only consulted recipients. Consequences may be visible only after particular historical actions. Selective labels can distort estimates for the whole population ([Lakkaraju et al., 2017](https://www.kdd.org/kdd2017/papers/view/the-selective-labels-problem-evaluating-algorithmic-predictions-in-the-pres)). Keep unconsulted experts unobserved and distinguish outcomes still pending, unobservable, or missing for another reason. Collect overlapping comparisons or feedback in important conditions, or use an appropriate partial-feedback method. Chapters V–VI and validation design settle the data strategy. Bind results to role and presentation versions when experts, duties, or interfaces change.

### 12.8 Decide on quality after the handoff

Separate the quality of referral, recipient choice, and transfer. A case retained that needed referral points to the boundary. Referral to an unsuitable expert points to recipient selection. A suitable expert missing evidence or a deadline points to the handoff or service conditions.

Measure quality, expert errors, delay, and noncompletion among the actual referred cases. If stable reusable information, rules, or knowledge account for the gain, the reuse and learning chapters can compare advance reuse, distillation, or learned correction. State which cases the current model keeps, what each recipient does, who confirms completion, and which authorized route takes failed referrals. Adjust the scope as evidence accumulates.

## 13. Choose an authorized alternative when immediate completion is impossible

**When the current path cannot meet the requirements, which permitted action preserves useful work, and what distinguishes completion, waiting, and termination?**

### 13.1 Identify the missing condition before choosing the next path

Locate the specific constraint violation, insufficient quality evidence, missing input, unavailable capability, or exhausted time. Refer a missing specialty to Section 12 and a diagnosed repair to a capable component. Consider authorized delay for an expected necessary record, or partial delivery for a portion with independent use. Chapters XII and XVI decide whether to seek further information or measurements.

Use existing permissions and delivery agreements. If a new output type, extended deadline, or additional access is needed, identify the change for the task owner, what it would resolve, its cost, and its effect on existing requirements.

### 13.2 Define triggers, recipients, deadlines, and outputs

| Permitted action | Trigger | Recipient and time | Return or retained result |
|---|---|---|---|
| Fallback rule, formula, or solver | Learned route failed and another mechanism meets requirements under verified conditions | Compatible component with time to solve and verify | Same required output or an explicitly permitted substitute |
| Referral | Recipient has an identifiable advantage or required responsibility | Available model, expert, or service with acceptance and completion deadlines | Recipient's result, scope, and status sent for final delivery |
| Deferred completion | Waiting for records, resources, or expertise can produce a useful result | Authorized queue or asynchronous process with deadline or expiry | Pending status now and subsequent result through the agreed channel |
| Partial delivery | An independently useful portion exists and omissions or installments are allowed | Current delivery channel and, where needed, a channel for completion | Completed and missing scope, constraints, and follow-up status |
| Retain an existing valid result | Additional work failed to improve an already qualifying output | Component storing and delivering the still-compatible version | Valid complete result and scope |
| End without a result | No permitted route can finish within current conditions or time | Defined terminal response and existing resubmission or recovery route, if needed | Unfinished scope, reason, and final status |

Each transition, including waiting for an expert or supplementing a partial result, needs a recipient, deadline, and owner of the return. If the task requires one complete delivery, compare paths that can produce it.

### 13.3 Preserve the meaning and constraints of fallback results

Reuse established rules, formulas, conventional models, simpler neural models, verified solvers, or compatible valid prior results. Choose by their actual outputs and completion time. The reuse chapter establishes the capability's reliable scope.

Specify input requirements and properties of deterministic fallbacks. A rule can enforce a stated business condition, a solver can check feasibility for its input problem, and conservative bounds may support an authorized conservative decision. State assumptions, especially unknown inputs, changing rules, and predicted parameters that affect conclusions.

Apply acceptance for the actual delivery type. Align semantics, units, targets, and constraints or cite an authorized alternative. A default value, empty list, or simple action can otherwise conceal unfinished work. Retain an earlier qualifying result when a new attempt fails, worsens quality, or violates constraints. Record the attempt separately and apply [Chapter XIII](../inference/reuse.md)'s retention and stopping conditions.

### 13.4 Delay only when waiting can improve deliverability

State what will change, such as a scheduled record, a recipient becoming available within an acceptable window, or ongoing computation producing a result. Postponement alone supplies no new capability. Specify earliest readiness, expected completion window, latest useful time, and alternative after expiry. Use the task's timing agreement and actual variation when making commitments. A mean processing time is insufficient for an individual deadline.

Distinguish the original target time, permitted information cutoff, and actual time of producing the result. Later information might support retrospective estimation, an updated judgment, or a changed object state. On resumption, identify whether the system still answers the original question under its original cutoff or an authorized updated question with a different data version. Link the eventual return to the original request and destination. Count completion after the required output passes acceptance. Until then, return pending.

### 13.5 Deliver part of the result when it has independent value

Identify what the user can use independently and whether omissions change its meaning. Check global resource limits, joint normalization, and structural consistency. Mark complete, pending, and currently impossible objects, fields, time ranges, or verified content. For a required collection retain its total scope and missing positions.

If an initial installment must stand unchanged, verify that fixing it leaves a feasible completion for the remaining problem. If revisions are permitted, identify mutable fields or decisions, the finalization point, and how recipients consume changes. After removing unsupported generated material, verify that retained conclusions are independent of it. Removing structural elements also requires rechecking constraints.

An authorized distribution, interval, or candidate set is a formal output type under [Chapter I](../formulation/targets.md). Assess the independent value of a partial answer against downstream completion, duplication, and misuse costs. If the recipient can consume only complete artifacts, use another allowed route or propose a specific change in how it could consume partial deliveries.

### 13.6 Distinguish refusal, inability to answer, and a valid empty result

The task may allow refusal, a statement that nothing is currently deliverable, or require continued human handling. Give each its own state. A valid empty result means the specified procedure completed and established no match, no feasible solution, or another defined empty value. An unavailable result means evidence, procedure, or time was insufficient. Keep these separate so unfinished cases do not become confirmed negative examples. In search and constraint solving, distinguish proven infeasibility from a stopped search that found no solution. Retain the proof or completeness conditions in the former case, and search scope and termination in the latter.

State which input, capability, result requirement, service, or deadline failed. Supply information for an existing next step such as waiting, providing a specified record, referral, or resubmission. Information design determines what new evidence to acquire. Preserve reusable state and valid outputs on termination. Check compatibility and validity before resuming. The original request still records its no-result outcome.

### 13.7 Define when responsibility passes and who completes the work

Distinguish sending, acknowledgment, processing, result formation, and delivery. Assign each state to prevent unowned work and conflicting final results. Specify:

- The duty, materials, and deadline the recipient accepts.
- Pending, in-progress, additional-material, failed, and completed statuses.
- The request and input/model versions a result belongs to and what it replaces or supplements.
- Who verifies, selects, and returns the final artifact to the user or downstream system.
- What must stop at expiry, cancellation, or changed conditions and what state remains reusable.

On retries or recipient changes, carry forward work already performed and portions already delivered. [Chapter XVI](../interaction/history.md) owns records of actions that affect the outside world and the next action. Runtime engineering implements retry, cancellation, and service behavior.

### 13.8 Maintain alternatives against outcomes for all requests

Measure how many requests complete, yield useful partial results, remain pending, or end without a result, along with quality, waiting time, and cost. Compare with the single deployment to see what limitation the alternative addresses.

Frequent use of the same fallback warrants reconsidering the primary entry route. Persistent expert queues suggest changing referral scope, capacity, or reusable capabilities. Unusable partial outputs point to the delivery unit or interface. For frequent refusals, examine missing information, limited capability, and the task's requirements separately. Deliver an executable description of the trigger, authorized action, recipient, deadline, return, and ending when a condition expires. Section 14 compares cost. Validation establishes evidence for adoption and revision.

## 14. Decide whether additional responders justify their full costs

**Do the realized gains from routing, cascading, combination, or deferral justify additional calls, waiting, and maintenance? Which complete route is preferable under current conditions?**

### 14.1 Compare complete deployments against the same task

Compare the single reference, pre-answer routing, post-answer cascades, multi-output selection or fusion, and any recipient and alternative handling. Follow each route from actual input to an authorized final result or status. Use its intended information, computation, selection, and checks. State if one route obtains more information or requires a longer wait and judge it against project requirements. Reuse earlier designs and operating measurements.

Measure quality at its intended use, including classification, probability forecasts, ranking, numerical error, feasibility, generated content, or decision cost as appropriate. When automatic coverage changes, account for every request's final disposition.

### 14.2 Distinguish candidate potential, selection quality, and realized gain

For a fixed set of responders and a quality measure that adds or averages case-level scores, choosing the best observed answer for each case gives the quality ceiling for selection if those assignments can coexist. With shared capacity or a nonseparable objective, compute the best jointly feasible hindsight assignment under that objective. An unconstrained per-case calculation can still reveal complementary strengths. A deployed selector sees only its actual inputs and pays for its judgments. For a higher-is-better quality measure and a positive oracle gain, the fraction of available gain realized is

$$
\rho=\frac{Q_{\mathrm{deployed}}-Q_{\mathrm{ref}}}{Q_{\mathrm{oracle}}-Q_{\mathrm{ref}}}.
$$

Here the reference is one competitive deployment, the oracle evaluates the best feasible assignment under the same quality measure, and deployed quality scores the answers actually selected. With values 0.70, 0.82, and 0.76 respectively, the oracle offers 12 percentage points of potential and the router recovers half. RouteLLM's performance gap recovered uses the quality difference between the strong and weak models in the denominator ([Ong et al., 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5503a7c69d48a2f86fc00b3dc09de686-Abstract-Conference.html)). State which question the denominator answers. This ratio describes quality and requires a separate cost comparison.

Fusion and synthesis may create an answer outside the fixed set. Score the new output directly. The best existing answer is a reference for that comparison. Diagnose whether another responder produced useful results, whether the selector or combiner exploited them, and whether the new stages finished on time at acceptable cost. Large potential with little realized gain points to signals, alignment, or use of outputs. Little complementarity points to candidate choice.

### 14.3 Account separately for routing, cascading, and parallel combinations

Pre-answer routing pays to obtain signals, run the router, execute the selected capability, and finish delivery. Include supplementary input, retrieval, and verification. For a two-stage cascade,

$$
\mathbb E[C_{\mathrm{cascade}}]=\mathbb E\!\left[
C_{\mathrm{first}}+C_{\mathrm{gate}}
+\mathbf1_E(C_{\mathrm{next}}+C_{\mathrm{resolve}})
+C_{\mathrm{finish}}\right].
$$

Event $E$ denotes escalation. The terms cover the first answer and inputs, escalation check and decision, next responder, comparison or reconciliation after escalation, and final checking and delivery. Count shared work once. Each term can depend on the request and branch. Use costs conditional on actual escalated requests, including their lengths and required checks. The escalation frequency times an unconditional mean from a different population can misprice the branch. Failed, late, and ultimately unused additional calls still incur costs.

For relative costs of 1 for the first call, 0.2 for the gate, and 0.1 for final checking, suppose the second model costs 10 on average when called directly and 12 on longer escalated cases. At 30% escalation with reconciliation cost 0.5, expected cost is $1+0.2+0.3(12+0.5)+0.1=5.05$, about half the direct route's 10.1. With these costs held fixed, break-even is about 70% escalation. With 0.8 seconds for the first call, 0.2 for gating, and 4 for the second call, the escalated branch takes about 5 seconds and is slower than direct use. In this two-duration example, once more than 5% escalate, that branch determines the 95th percentile of latency.

A parallel combination pays for all members actually run, the selector or combiner, checks, and delivery. Parallelism can reduce elapsed time while increasing peak demand. Measure latency along actual dependencies under resource contention. Expert referrals also incur intake, review, communication, rework, and waiting. [Chapter XIII](../inference/reuse.md) specifies runtime control and budgets.

### 14.4 Consider quality, completion scope, and deadlines together

| Finding | Consequence | Further check |
|---|---|---|
| Routing saves money and critical cases still qualify | Deploy over the supported scope | Routing cost, concentrated misrouting, and version or input changes |
| A cascade improves quality but frequently misses the deadline | Revise order or escalation | Actual tail latency, possible preselection, and authorized alternatives |
| Fusion improves the mean but impairs a mandatory property | Recompare fusion under the constraint | Output semantics, constraints, critical requests, and final decisions |
| Automatic answers improve but many more requests remain incomplete or refused | Include coverage and handling of remaining cases | Outcomes and costs for all requests |
| Experts improve quality but lack capacity | Limit referral to actual receiving capacity | Priority, current eligibility, deadlines, and permitted delays |
| A member has a unique contribution on few requests | Compare limited routing or on-demand calls | Recognizability and whether the benefit covers upkeep |

Compare quality–cost tradeoffs where the project allows exchange. Enforce independent hard constraints first. Mean performance, tail latency, critical-scope quality, and availability answer different requirements. Specify which findings would change the choice.

### 14.5 Control ensemble size by member contribution

Compare keeping, removing, calling only on selected cases, or assigning a member to checking or repair. Consider both standalone performance and incremental contribution in the current design. Record its inputs, cases served, downstream consumer, failure behavior, and relationship to recheck after updates.

Routers and combiners also introduce expense and errors. More flexible mechanisms need enough feedback and a measurable difference at delivery. Stop with a simple aggregate, limited rules, or a single deployment when it meets the objective.

### 14.6 Compare runtime combinations with a single deployed capability

Models and high-budget procedures can supply training-time teacher outputs. Knowledge distillation can transfer their behavior to one less expensive student ([Hinton et al., 2015](https://arxiv.org/abs/1503.02531)). [Chapter VII, §9.3](../data/transfer.md#93-choose-hard-outputs-soft-references-and-coverage-of-plausible-solutions), covers temperature and loss. Compare the student's measured quality, required inputs, retraining expense, and any ongoing need for teachers.

Weight merging is another option for compatible models. Model soups average fine-tuned versions of one pretrained model. TIES-Merging addresses interference between parameter changes ([Wortsman et al., 2022](https://proceedings.mlr.press/v162/wortsman22a.html); [Yadav et al., 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1644c9af28ab7916874f6fd6228a9bcf-Abstract-Conference.html)). [Chapter IX, §13.4](../models/adapt.md#134-resolve-conflicts-during-merging-and-check-retained-capabilities), describes the three steps. Confirm architecture, parameter correspondence, and method assumptions. Each merge creates a new single model whose scope and quality need independent confirmation.

Runtime fusion allows separate calls and updates. Distillation or merging can reduce per-case dependencies while changing the way capabilities are maintained and updated. [Chapter XIII](../inference/reuse.md) compares training, updates, and operation across the deployment lifetime. Chapters VIII, IX, and XI handle models, reuse, and learning. Include actual dependencies added by model upkeep, routing thresholds, fusion interfaces, changing services, and recipient relationships, along with work required at update time ([Sculley et al., 2015](https://proceedings.neurips.cc/paper_files/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf)).

### 14.7 Name a conditional first choice and alternatives

Specify request scope, responders, decision timing, calls actually made, and how the final result is produced. Give evidence on quality and expense relative to the single reference and the conditions under which each added mechanism earns its place.

Link alternatives to concrete changes in request mix, service availability, price, deadlines, critical quality, or recipient capacity. Define the entry condition and authorized return. Close the choice when evidence suffices. For a consequential gap, state the comparison, evidence source, and findings that would retain or change the first choice.

## 15. Revise the design in response to specific findings

**When performance falls short, where does the first consequential difference arise, and which design decision should change?**

### 15.1 Locate the first divergence along the complete path

Inspect inputs and delivery conditions, eligible responders, actual assignments, outputs, comparison or fusion, and final return. Distinguish unsuitable capability, misrouting, missed escalation, failed selection, invalid fusion, and incomplete reception. A pool that never contains a valid result and a selector that ignores one need different repairs. Failure to accept a referral and poor expert judgment after acceptance likewise differ. Use existing records and specialist findings first and collect evidence for the causes still unresolved.

### 15.2 Match findings to checks and candidate revisions

| Finding | First check | Revision to compare |
|---|---|---|
| Single deployment meets requirements and extra calls add little | Unique information and whether the system uses it | Retain one deployment, narrow the set, or remove duplicates |
| Specialist wins locally but routing worsens overall quality | Scope of actual arrivals and location of wrong assignments | Adjust routing, retain a general fallback, or change visible signals |
| Router requires outputs of all candidates | Earliest availability and cost of its features | Treat it as post-answer selection or learn from pre-answer inputs |
| Cascade degrades a correct first answer | Conditional advantage, influence of the first answer, and final selection | Change trigger or handoff, retain the original, or improve comparison |
| Difficult requests stay with the first model | False acceptance, thresholds, and feedback coverage | Improve detection, change referral scope, or collect targeted feedback |
| Many escalations approach the cost of using the expensive model for all | First-stage and gating costs, escalated lengths, and pre-answer recognizability | Compare direct later-model use, pre-answer routing, or a shorter cascade |
| A good answer is present but frequently missed | Score semantics, position and presentation biases, and check coverage | Change selector, align outputs, or add direct checks |
| Fused probabilities or numbers change meaning | Event, units, scale, target, and definition of combination | Revise fusion, recheck calibration, or retain original predictions |
| Parts of a structure improve but the whole becomes infeasible | Matching, joint constraints, and final processing | Add coordination, solve again, or verify the whole result |
| Agents generate more text but little added quality | New evidence and corrections from each role and cost of coordination | Reduce roles, clarify duties, use independent candidates, or add effective review |
| Responders agree on persistent errors | Shared training, materials, first answers, and evaluator biases | Introduce independent evidence or checks and revise use of consensus |
| Automatic accuracy rises while overall completion quality falls | Actual outcomes of rejected, postponed, and referred cases | Change coverage or receiving procedure |
| Frequent expert referrals yield little improvement | Conditional strengths, presentation, and available evidence | Change referred cases, handoff materials, or recipient choice |
| Referred cases accumulate | Acknowledgments, capacity, queue, and latest delivery time | Narrow referral scope or use an authorized alternative |
| The combination stops working when a member is missing | Dependence on complete inputs and validity of the fallback | Use a validated subset, single responder, or agreed status |
| An upgrade invalidates routing or fusion | Relative quality, score meanings, formats, and costs | Update affected interfaces and reconfirm relevant relationships |

A known cause with sufficient adoption evidence can justify a local repair. Where several explanations remain plausible, obtain evidence that distinguishes them.

### 15.3 Retain information visible at the decision and complete outcomes

Record actual eligible set, availability, decision time, signals, calls, and output versions. Link post-answer decisions to the first output, checks, later outputs, and result actually used. Account for direct answers, escalations, fusions, referrals, delays, partial results, refusals, and failures. Successful answers alone omit the scope and disposition of the remainder.

Describe observation limits for delayed or branch-specific feedback. Chapters V, VI, and XI cover supplementing feedback and constructing learning inputs for routers and combiners. Keep enough correspondence to explain the deployed choice.

### 15.4 Link responder versions to routers, combiners, and recipients

Models, prompts, tools, records, and output definitions form the configuration being compared. Bind routers, confidence thresholds, combiners, and expert handling to the configurations that supplied their evidence.

A format change may require an interface change. Score changes may invalidate gating or fusion. Capability improvements can change preferred assignments. A new expert interface can change relative advantage. Reuse stable interfaces and recheck affected relationships. Follow documented subset and return paths for additions, removals, and temporary unavailability.

### 15.5 Hand each remaining decision to its owner

| Decision to change | Primary chapter | Information to hand over |
|---|---|---|
| Model for a particular learning responsibility | [VIII](../models/families.md) | Target, inputs, quality scope, and operating requirements |
| New component responsibility or dependencies | [X](../system/interfaces.md) | New duty, interfaces, continuation, and acceptance |
| How to learn a router, combiner, or deferral rule | [XI](../system/learning.md) | Objective, visible signals, fixed members, and feedback interface |
| Facts, records, or tool observations to obtain | [XII](../inference/retrieval.md) | Missing information and required form |
| Additional computation per case and stopping | [XIII](../inference/reuse.md) | Available responders, costs, valid outputs, and possible next calls |
| What to share and how to form or adapt specialists | [XV](sharing.md) | Conditional strengths, object or task differences, and update needs |
| What to observe or do next | [XVI](../interaction/history.md) | Remaining gap, available results, permitted capabilities, and budget |

[Chapter XI](../system/learning.md) determines how to train a stacking model, which base models remain fixed, and how to construct second-stage inputs. This chapter chooses the reason to combine, the members, and the use of their outputs. Internal expert layers belong to model and compute design. Choosing among independently callable responders belongs here. Model and adaptation design handle training and parameter sharing.

## 16. Deliver the assignment, result-use, and alternative-handling design

**How can the project implement, verify, and update the decision about who answers, when to call again, how to use several results, and what happens when they fall short?**

### 16.1 Identify the reference and each additional responder's contribution

Describe a competitive single deployment, its scope, and the gap each new responder would address. Relate roles, inputs, outputs, versions, and availability to the existing solution procedure.

For routing, give the information visible before assignment. For cascading, give the first answer, trigger, next responder, and final selection. For fusion or collaboration, list outputs, alignment, and the owner of the final artifact. A short description suffices for a local choice. A multistage system can extend the component diagram in [Chapter X](../system/interfaces.md) with assignment, result use, and receiving branches.

### 16.2 Provide the fields needed for each decision

| Field | Question to answer |
|---|---|
| Task and case unit | Is the assignment a whole request, a jointly handled group, or one defined duty? |
| Single reference | Which competitive complete deployment is available, and what gap remains? |
| Candidate responders | Who qualifies and what inputs, permissions, time, and resources does each need? |
| Responsibilities and outputs | Who answers, predicts, compares, verifies, repairs, or accepts referrals? |
| Decision time | Before an answer, after the first, after several outputs, or upon failure to qualify? |
| Selection signals | What is then visible and what does obtaining it cost? |
| Calls | One responder, successive escalation, parallel calls, or conditional referral? |
| Output alignment | How do identities, times, labels, units, probabilities, structures, and versions correspond? |
| Use of results | What exactly is selected, voted on, averaged, learned, synthesized, or coordinated? |
| Quality evidence | What is checked per request, estimated statistically, or judged by the recipient? |
| Cost and deadlines | How are calls, decisions, checks, communication, waiting, and maintenance counted? |
| Inadequate results | What triggers a branch, who receives it, when does it finish, and what returns? |
| Learning handoff | What supervision do routing, fusion, and deferral need, and which models remain fixed? |
| Adoption evidence | How much does the design improve on the reference, over what scope, and with which dependencies? |
| Alternatives and revision | What changes when members are missing or versions, costs, or requests change? |

Match detail to the complexity of the design. Each consequential choice should correspond to an actual interface and outcome.

### 16.3 Assign a recipient and return to each inadequate or exceptional state

Cover no available responder, failure of the chosen capability, inadequate first answer, conflicting results, missing members, referral awaiting acceptance, timeout after acceptance, and exhaustion without a qualifying result. Specify the trigger, existing artifact, recipient, necessary records, latest processing time, and final return.

For permitted partial delivery or delay, define immediate use and later completion. For all-or-nothing tasks, use the agreed no-result or alternative status when a complete result is unavailable. Use existing authorization for normal assignment and fallback. Describe a specific change and technical reason if a route needs a new delivery type, external recipient, or permission.

### 16.4 Record the adopted scope and reasons to redesign

Link versions of the baseline, candidate set, routing and escalation conditions, result use, and receiving process. Identify changes that can affect relative capability, output meaning, costs, capacity, or delivery. For changes to membership, prompts, tools, expert handling, request scope, or visible information, name the relationship affected.

Make local interface or threshold changes where sufficient. Compare assignments and combinations again when relative strength or full benefit changes. Continue to use supported configurations and identify additional evidence when a new finding could change the decision.

### 16.5 Close with complete responsibility for delivery

The design identifies who handles each case, what is known at selection, when an initial answer leads to further work, how several results form a deliverable, and who takes responsibility for shortcomings. Each branch has inputs, timing, quality evidence, and a return status.

Relate a single deployment, limited routing, cascade, fusion, or expert deferral to a real gap and available capability. State the realized gain over the reference together with complete expense and maintenance conditions, so implementation and validation have a specific design to assess.

## References

- Aggarwal, P., Madaan, A., Anand, A., Potharaju, S. P., Mishra, S., Zhou, P., Gupta, A., Rajagopal, D., Kappaganthu, K., Yang, Y., Upadhyay, S., Faruqui, M., & Mausam (2024). [AutoMix: Automatically Mixing Language Models](https://proceedings.neurips.cc/paper_files/paper/2024/hash/ecda225cb187b40ea8edc1f46b03ffda-Abstract-Conference.html). NeurIPS 2024.
- Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., & Schuster, T. (2024). [Conformal Risk Control](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f3549ef9b5ff520a7e41ff3cc306ab2b-Abstract-Conference.html). ICLR 2024.
- Bates, S., Angelopoulos, A. N., Lei, L., Malik, J., & Jordan, M. I. (2021). [Distribution-Free, Risk-Controlling Prediction Sets](https://doi.org/10.1145/3478535). Journal of the ACM 68(6), Article 43.
- Buçinca, Z., Malaya, M. B., & Gajos, K. Z. (2021). [To Trust or to Think: Cognitive Forcing Functions Can Reduce Overreliance on AI in AI-assisted Decision-making](https://www.eecs.harvard.edu/~kgajos/papers/2021/bucinca2021trust.shtml). Proceedings of the ACM on Human-Computer Interaction 5(CSCW1), Article 188. DOI 10.1145/3449287.
- Caruana, R., Niculescu-Mizil, A., Crew, G., & Ksikes, A. (2004). [Ensemble Selection from Libraries of Models](https://doi.org/10.1145/1015330.1015432). ICML 2004.
- Chen, L., Zaharia, M., & Zou, J. (2024a). [FrugalGPT: How to Use Large Language Models While Reducing Cost and Improving Performance](https://openreview.net/forum?id=cSimKw5p6R). Transactions on Machine Learning Research, December 2024.
- Chen, S., Jiang, W., Lin, B., Kwok, J. T., & Zhang, Y. (2024b). [RouterDC: Query-Based Router by Dual Contrastive Learning for Assembling Large Language Models](https://proceedings.neurips.cc/paper_files/paper/2024/hash/7a641b8ec86162fc875fb9f6456a542f-Abstract-Conference.html). NeurIPS 2024.
- Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). [Reciprocal rank fusion outperforms Condorcet and individual rank learning methods](https://doi.org/10.1145/1571941.1572114). SIGIR 2009, 758–759.
- Dekoninck, J., Baader, M., & Vechev, M. (2025). [A Unified Approach to Routing and Cascading for LLMs](https://proceedings.mlr.press/v267/dekoninck25a.html). ICML 2025, PMLR 267:12987–13010.
- Ding, D., Mallick, A., Wang, C., Sim, R., Mukherjee, S., Rühle, V., Lakshmanan, L. V. S., & Awadallah, A. H. (2024). [Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing](https://proceedings.iclr.cc/paper_files/paper/2024/hash/b47d93c99fa22ac0b377578af0a1f63a-Abstract-Conference.html). ICLR 2024.
- Du, Y., Li, S., Torralba, A., Tenenbaum, J. B., & Mordatch, I. (2024). [Improving Factuality and Reasoning in Language Models through Multiagent Debate](https://proceedings.mlr.press/v235/du24e.html). ICML 2024, PMLR 235:11733–11763.
- Farquhar, S., Kossen, J., Kuhn, L., & Gal, Y. (2024). [Detecting Hallucinations in Large Language Models Using Semantic Entropy](https://www.nature.com/articles/s41586-024-07421-0). Nature 630:625–630. DOI 10.1038/s41586-024-07421-0.
- Fedus, W., Zoph, B., & Shazeer, N. (2022). [Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity](https://www.jmlr.org/beta/papers/v23/21-0998.html). Journal of Machine Learning Research, 23(120):1–39.
- Freitag, M., Grangier, D., Tan, Q., & Liang, B. (2022). [High Quality Rather than High Model Probability: Minimum Bayes Risk Decoding with Neural Metrics](https://aclanthology.org/2022.tacl-1.47/). Transactions of the Association for Computational Linguistics, 10, 811–825.
- Geifman, Y., & El-Yaniv, R. (2017). [Selective Classification for Deep Neural Networks](https://proceedings.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html). NeurIPS 2017, Advances in Neural Information Processing Systems 30.
- Geifman, Y., & El-Yaniv, R. (2019). [SelectiveNet: A Deep Neural Network with an Integrated Reject Option](https://proceedings.mlr.press/v97/geifman19a.html). ICML 2019, PMLR 97:2151–2159.
- Gneiting, T., & Ranjan, R. (2013). [Combining Predictive Distributions](https://doi.org/10.1214/13-EJS823). Electronic Journal of Statistics, 7, 1747–1782.
- Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html). ICML 2017, PMLR 70:1321–1330.
- Heskes, T. (1997). [Selecting Weighting Factors in Logarithmic Opinion Pools](https://papers.nips.cc/paper_files/paper/1997/hash/59f51fd6937412b7e56ded1ea2470c25-Abstract.html). Advances in Neural Information Processing Systems 10 (NIPS 1997), 266–272.
- Hinton, G., Vinyals, O., & Dean, J. (2015). [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531). NIPS 2014 Deep Learning Workshop. arXiv:1503.02531, 2015.
- Hu, Q. J., Bieker, J., Li, X., Jiang, N., Keigwin, B., Ranganath, G., Keutzer, K., & Upadhyay, S. K. (2024). [RouterBench: A Benchmark for Multi-LLM Routing System](https://arxiv.org/abs/2403.12031). arXiv:2403.12031.
- Jiang, D., Ren, X., & Lin, B. Y. (2023). [LLM-Blender: Ensembling Large Language Models with Pairwise Ranking and Generative Fusion](https://aclanthology.org/2023.acl-long.792/). ACL 2023, Long Papers, 14165–14178.
- Kamath, A., Jia, R., & Liang, P. (2020). [Selective Question Answering under Domain Shift](https://aclanthology.org/2020.acl-main.503/). ACL 2020:5684–5696.
- Krogh, A., & Vedelsby, J. (1994). [Neural Network Ensembles, Cross Validation, and Active Learning](https://proceedings.neurips.cc/paper/1994/hash/b8c37e33defde51cf91e1e03e51657da-Abstract.html). Advances in Neural Information Processing Systems 7 (NIPS 1994), 231–238.
- Lakkaraju, H., Kleinberg, J., Leskovec, J., Ludwig, J., & Mullainathan, S. (2017). [The Selective Labels Problem: Evaluating Algorithmic Predictions in the Presence of Unobservables](https://www.kdd.org/kdd2017/papers/view/the-selective-labels-problem-evaluating-algorithmic-predictions-in-the-pres). KDD 2017:275–284. DOI 10.1145/3097983.3098066.
- Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). [Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles](https://proceedings.neurips.cc/paper_files/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html). NeurIPS 30.
- Lichtendahl, K. C., Jr., Grushka-Cockayne, Y., & Winkler, R. L. (2013). [Is It Better to Average Probabilities or Quantiles?](https://doi.org/10.1287/mnsc.1120.1667). Management Science, 59(7), 1594–1611.
- Montreuil, Y., Dang, H. D., Meyer, M., Ng, L. X., Carlier, A., & Ooi, W. T. (2026). [Online Learning-to-Defer with Varying Experts](https://proceedings.mlr.press/v300/montreuil26b.html). AISTATS 2026, PMLR 300:2701–2709.
- Mozannar, H., & Sontag, D. (2020). [Consistent Estimators for Learning to Defer to an Expert](https://proceedings.mlr.press/v119/mozannar20b.html). ICML 2020, PMLR 119:7076–7087.
- Narasimhan, H., Jitkrittum, W., Menon, A. K., Rawat, A., & Kumar, S. (2022). [Post-hoc Estimators for Learning to Defer to an Expert](https://proceedings.neurips.cc/paper_files/paper/2022/hash/bc8f76d9caadd48f77025b1c889d2e2d-Abstract-Conference.html). NeurIPS 2022, Advances in Neural Information Processing Systems 35.
- Ong, I., Almahairi, A., Wu, V., Chiang, W.-L., Wu, T., Gonzalez, J. E., Kadous, M. W., & Stoica, I. (2025). [RouteLLM: Learning to Route LLMs from Preference Data](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5503a7c69d48a2f86fc00b3dc09de686-Abstract-Conference.html). ICLR 2025.
- Ovadia, Y., Fertig, E., Ren, J., Nado, Z., Sculley, D., Nowozin, S., Dillon, J., Lakshminarayanan, B., & Snoek, J. (2019). [Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty under Dataset Shift](https://proceedings.neurips.cc/paper_files/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html). NeurIPS 32.
- Panickssery, A., Bowman, S. R., & Feng, S. (2024). [LLM Evaluators Recognize and Favor Their Own Generations](https://proceedings.neurips.cc/paper_files/paper/2024/hash/7f1f0218e45f5414c79c0679633e47bc-Abstract.html). NeurIPS 37.
- Sculley, D., Holt, G., Golovin, D., Davydov, E., Phillips, T., Ebner, D., Chaudhary, V., Young, M., Crespo, J.-F., & Dennison, D. (2015). [Hidden Technical Debt in Machine Learning Systems](https://proceedings.neurips.cc/paper_files/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf). Advances in Neural Information Processing Systems 28, 2503–2511.
- Smit, A. P., Grinsztajn, N., Duckworth, P., Barrett, T. D., & Pretorius, A. (2024). [Should we be going MAD? A Look at Multi-Agent Debate Strategies for LLMs](https://proceedings.mlr.press/v235/smit24a.html). ICML 2024, PMLR 235:45883–45905.
- Solovyev, R., Wang, W., & Gabruseva, T. (2021). [Weighted boxes fusion: Ensembling boxes from different object detection models](https://doi.org/10.1016/j.imavis.2021.104117). Image and Vision Computing, 107, 104117.
- Swaminathan, A., & Joachims, T. (2015). [Counterfactual Risk Minimization: Learning from Logged Bandit Feedback](https://proceedings.mlr.press/v37/swaminathan15.html). ICML 2015, PMLR 37:814–823.
- Tian, K., Mitchell, E., Zhou, A., Sharma, A., Rafailov, R., Yao, H., Finn, C., & Manning, C. (2023). [Just Ask for Calibration: Strategies for Eliciting Calibrated Confidence Scores from Language Models Fine-Tuned with Human Feedback](https://aclanthology.org/2023.emnlp-main.330/). EMNLP 2023:5433–5442.
- Verma, R., Barrejón, D., & Nalisnick, E. (2023). [Learning to Defer to Multiple Experts: Consistent Surrogate Losses, Confidence Calibration, and Conformal Ensembles](https://proceedings.mlr.press/v206/verma23a.html). AISTATS 2023, PMLR 206:11415–11434.
- Wang, J., Wang, J., Athiwaratkun, B., Zhang, C., & Zou, J. Y. (2025). [Mixture-of-Agents Enhances Large Language Model Capabilities](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5434be94e82c54327bb9dcaf7fca52b6-Abstract-Conference.html). ICLR 2025.
- Wilder, B., Horvitz, E., & Kamar, E. (2020). [Learning to Complement Humans](https://ijcai.org/proceedings/2020/212). IJCAI 2020:1526–1533. DOI 10.24963/ijcai.2020/212.
- Wolpert, D. H. (1992). [Stacked generalization](https://doi.org/10.1016/S0893-6080%2805%2980023-1). Neural Networks, 5(2), 241–259.
- Wortsman, M., Ilharco, G., Gadre, S. Y., Roelofs, R., Gontijo-Lopes, R., Morcos, A. S., Namkoong, H., Farhadi, A., Carmon, Y., Kornblith, S., & Schmidt, L. (2022). [Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time](https://proceedings.mlr.press/v162/wortsman22a.html). ICML 2022, PMLR 162:23965–23998.
- Yadav, P., Tam, D., Choshen, L., Raffel, C. A., & Bansal, M. (2023). [TIES-Merging: Resolving Interference When Merging Models](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1644c9af28ab7916874f6fd6228a9bcf-Abstract-Conference.html). Advances in Neural Information Processing Systems 36.
- Yao, Y., Vehtari, A., Simpson, D., & Gelman, A. (2018). [Using Stacking to Average Bayesian Predictive Distributions (with Discussion)](https://doi.org/10.1214/17-BA1091). Bayesian Analysis, 13(3).
- Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., & Stoica, I. (2023). [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://papers.nips.cc/paper_files/paper/2023/file/91f18a1287b398d378ef22505bf41832-Paper-Datasets_and_Benchmarks.pdf). NeurIPS 2023 Datasets and Benchmarks.
