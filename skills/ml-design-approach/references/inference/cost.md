# Operating limits and total cost

Chapter XIII · [§§1–5](reuse.md) · [§§6–8](refine.md) · [§§9–11](stopping.md) · §§12–16

## 12. Translate the design into actual operating conditions

**How much time and expense does the chosen amount of work require on the available devices, under concurrency, memory, and service constraints? Which execution arrangements meet the delivery requirements?**

### 12.1 Map algorithmic work to operating cost

Define what a work unit contains. A model call can include processing a long input, multiple output steps, and tools. A search expansion may cost a cheap bound check or a full model or solver call. Map budgeted steps, candidates, or tokens to actual work.

Record model and interface versions, input and output sizes, precision, devices, parallel execution, and normal concurrency. Reuse applicable measurements and remeasure affected costs when a key condition changes.

Stable work units can support initial comparisons. Implementation and operating measurements then map units to wall-clock time, peak resources, and expense. Identical work can finish at different times on different systems. Set work limits and delivery deadlines separately.

### 12.2 Trace the dependencies that determine request latency

From [Chapter X](../system/interfaces.md)'s execution dependencies, identify sequential work, parallel branches, and checks or aggregation that wait for several branches. To shorten the full request, improve work on the path that determines its completion time.

Independent candidates, reads, and checks can run in parallel. Compare the additional resources with the reduction in waiting. Branches compete for devices, memory, and service quotas. Keep a branch after the step whose output it needs.

Measure the actual path, including query, scoring, verification, formatting, and transfer alongside model time. If completion waits for every branch, assess the slowest branch. If an early return is allowed, specify which completed branches justify delivery.

### 12.3 Make concurrency and batching compatible with case deadlines

Batching can increase device utilization and throughput. Waiting for a batch, mixing long and short requests, and contention also affect individual completion times. Batch jobs and interactive requests may tolerate different waits.

Orca schedules autoregressive generation by iteration so requests can enter or leave batches at iteration boundaries. Sarathi-Serve divides long prefills into chunks and coordinates them with ongoing decoding. The same inference work can perform differently under different schedules. Establish the benefit for the actual model, hardware, and request distribution. [Yu et al. (2022)](https://www.usenix.org/conference/osdi22/presentation/yu) [Agrawal et al. (2024)](https://www.usenix.org/conference/osdi24/presentation/agrawal)

Specify which requests may wait, which work can be chunked, which operations require uninterrupted resources, and how the shared budget bounds individual continuation. Engineering sets batch sizes and scheduler parameters and checks deadlines at actual service loads.

### 12.4 Include peak state and data movement in feasibility

Parallel candidates, search trees, long contexts, solver states, and caches occupy memory or storage. A route within its cumulative work budget can still exceed peak capacity.

Reduce active branches, compare in batches, share common state, offload unused content, or recompute on demand. Each changes waiting, transfers, and recovery cost. Sections 3–4 cover exact sharing. Describe the quality and compatibility effects of compression or low-precision state.

For transfers across devices, processes, or services, specify the object, size, and whether the recipient can continue computation. A stored intermediate may also need the original model, rules, input versions, and environment state for recovery.

### 12.5 Separate execution acceleration from a change in approximation

| Change | Candidate mechanism | Conditions to establish |
|---|---|---|
| Repeated identical subcomputation | Reuse common expressions, verified results, common prefixes, or compatible state | Inputs and dependencies match, with correct product identity and version |
| Execution of the same work | Parallelize, chunk, vectorize, compile, or replace the implementation | Preserve required numerical behavior and result semantics and measure at current load |
| Serial autoregressive generation | Draft multiple tokens and verify with the target model | Proposal, verification, target distribution, sampling, and numerics meet the method's requirements |
| Precision, state size, or model computation | Lower precision, compress state, reduce layers or updates | Consumer supports the representation, and quality and stability are checked |
| Granularity of approximate solution | Fewer candidates, coarser discretization, looser tolerance, or lower fidelity | Approximation fits the final use and required constraints and acceptance still hold |

Exact speculative decoding preserves the target model's sampling distribution under the algorithm's acceptance and correction rules. If the proposal changes, use the acceptance probabilities and residual correction for that proposal. For direct draft acceptance or another rule, specify the resulting distribution or permitted approximation. Count drafting, target verification, correction after rejection, and subsequent work. Under the paper's simplifying assumption of independent, identically distributed per-position acceptance probabilities with mean $\alpha$, drafting $\gamma$ tokens yields an expected $\frac{1-\alpha^{\gamma+1}}{1-\alpha}$ output tokens per target verification round for $\alpha<1$. With $\gamma=4$, this is about 3.4 at $\alpha=0.8$ and 1.9 at $\alpha=0.5$. Drafting expense can consume much of the gain. [Leviathan et al. (2023)](https://proceedings.mlr.press/v202/leviathan23a.html)

Drafts may come from a smaller model or additional prediction heads on the target. Medusa studies multiple heads, tree-based verification, and different acceptance schemes. Check whether training is required, whether it changes the target model, and what the acceptance rule preserves. Measured acceleration depends on acceptance, draft expense, parallel use of the verification pass, and load. [Cai et al. (2024)](https://proceedings.mlr.press/v235/cai24b.html)

Select a mechanism and permitted approximation against the established result requirement. Identify the operational evidence needed for adoption.

### 12.6 Handle timeout, cancellation, and resumption through the actual interface

A client may stop waiting before a service receives cancellation or execution reaches a safe stopping point. Establish the timing to determine post-cancellation resource use, access to existing results, and further charges.

For an interruptible solver, specify when a valid solution and runtime state become readable and what finishing work follows termination. For a model or tool returning only on completion, allow enough time for the call. If an external service imposes a hard cap, choose a call that can form a complete product within it.

Resumption requires checking the state against inputs and versions. Resending a request can restart from scratch. When an actual checkpoint exists, verify integrity and applicability. Record retry and resumption budgets separately from normal execution.

### 12.7 Confirm the budget under full operating conditions

| Operating condition | Consequence for allocation |
|---|---|
| Distribution of input, output, and problem sizes | Range of expense for the same step count and need for distinct tiers |
| Concurrency and shared resources | Whether extra work displaces another promised delivery |
| Cold cache, hits, and invalidation | Normal cost, first-request cost, and update-time path |
| Dependencies and parallel operations | Which increments add waiting and which can overlap |
| Peak memory and state size | Branches, context, and recovery state that fit simultaneously |
| Stopping, cancellation, and finishing | Latest start for an increment and actual delivery time |
| Controls exposed by the model and service | Actions and tiers a controller can execute |

Measure the relevant latency range and resource constraints for the proposed deployment. A design demonstrated only for an isolated request can remain a candidate. Adoption under service conditions requires evidence under those conditions.

## 13. Compare preparation and per-case solution on full cost and delivered quality

**Over the actual period of use, when do precomputation, reuse, learned approximation, or additional online work justify their cost? Which route is preferable under comparable quality and resource conditions?**

### 13.1 Define the period and costs in scope

Choose a period consistent with model, data, and rule updates. Include construction, learning, refresh, storage, per-case execution, and recovery. Count reuse toward a version's upfront cost only within its applicable lifetime.

Record expense, time, and peak resources separately, combining them only under task-approved conversions. Hard deadlines and capacity limits remain constraints. A cheaper route may still miss the first-request deadline. Low mean latency does not make an oversized required input fit.

When an index, model, or product already exists, compare the extra cost of using it. Include rebuilding and modification when needed. Distinguish past expenditure from future incremental expense, including maintenance and later updates.

### 13.2 Use valid reuse to estimate break-even volume

For the same period, delivery requirement, and cost unit, compare

$$
C_{\mathrm{direct}}=N c_{\mathrm{run}},\qquad
C_{\mathrm{reuse}}=C_{\mathrm{build}}+C_{\mathrm{refresh}}+C_{\mathrm{store}}
+N\bigl[c_{\mathrm{lookup}}+h c_{\mathrm{hit}}+(1-h)c_{\mathrm{miss}}\bigr].
$$

Here $N$ is the number of requests and $h$ the fraction satisfying every condition for a valid hit. The cost $c_{\mathrm{hit}}$ includes reading, applicability checks, and remaining work after a valid match. The cost $c_{\mathrm{miss}}$ includes reading, checking, or adapting an unsuccessful candidate, then solving, recovering, and writing back where necessary. Each is the mean for its branch and excludes the separately charged lookup. Construction, refresh, and storage are the incremental amounts incurred in the period.

If direct execution costs more per case than the average reuse route, the break-even number of requests for this hit rate and cost structure is

$$
N^*=\frac{C_{\mathrm{build}}+C_{\mathrm{refresh}}+C_{\mathrm{store}}}{c_{\mathrm{run}}-\bigl[c_{\mathrm{lookup}}+h c_{\mathrm{hit}}+(1-h)c_{\mathrm{miss}}\bigr]}.
$$

Suppose upfront cost is 1,000 units, direct execution costs 1.0 per request, lookup 0.05, subsequent work on a valid hit 0.1, and the miss branch 1.1. At $h=0.6$, average reuse cost is 0.55 and break-even is roughly 2,200 requests (2,223 whole requests to recover the full investment). At $h=0.3$, cost rises to 0.85 and break-even is about 6,700 requests (6,667 whole requests). Halving the valid hit fraction triples the required volume here. Heavy remaining processing or frequent full solves after invalidation raise the threshold.

If cost, hit rate, or update frequency varies across objects or time, sum over the relevant groups or periods. Count a similar match as valid only after its required checks. Evaluate quality loss from erroneous reuse separately. Populate the calculation from actual records and operational measurements.

### 13.3 Charge a learned approximation for training, use, and correction

Upfront costs include supervision, teacher or solver data generation, learning, and necessary validation. Operating costs include input construction, model execution, constraint checks, and the share of cases requiring optimization, correction, or a full solve.

Compare the complete prediction path if the approximation is deliverable. If it supplies only a candidate or starting point, compare from input to accepted final result. A faster model can initiate longer correction paths. Adoption depends on the total.

Update frequency determines the time available for amortization. A stable family, sufficient call volume, and broad coverage favor upfront learning. With changing objectives, constraints, or input distributions, compare learning only the stable part with an exact continuation or reusing simpler common structure.

For supervision from a solver or high-budget procedure, specify what the approximation must inherit and which quality properties runtime computation will establish. Changes to the training budget, learning objective, and teacher source involve Chapters VII and XI and the relevant modeling method.

### 13.4 Compare deliverable quality against cost

Among candidates satisfying hard requirements, compare complete results across budgets, reuse scopes, and approximation levels. Measure quality of what was delivered. Include selection, checking, control, and expenses of unsuccessful attempts.

Match by expense, deadline, or unit of work and state which comparison it is. A token, call, or node can differ in cost and information content across models and execution arrangements. For cross-route comparisons, map units to actual resources.

Retain alternatives with different domains of advantage. A tight deadline may favor an earlier valid result, a larger budget may support continuing objective improvement, and frequent repeats may justify more preparation. State the preferred route for current conditions and entry conditions for alternatives.

Inspect statistical quality and per-case guarantees separately. Better mean results can accompany lower quality on critical requests, worse tail latency, or changed handling of failures. Judge each against the task requirements. Validation designs the stratification, comparisons, and uncertainty analysis.

### 13.5 Explain incremental gains through the limiting stage

Connect cost and quality gaps to candidate construction, scoring, solution, checking, output, or information acquisition. Prioritize investments that can change the stage limiting delivery.

Use logs, intermediate products, budget tiers, and reference solves under explicit conditions. Record any extra outcome information, time, or resources the reference received. This distinguishes a deployable change from diagnostic evidence of possible quality.

The bottleneck can move after a speedup. Check whether the entire path improved and whether added dependencies change update, availability, or maintenance costs. When the local improvement suffices, redirect further work toward the remaining constraint.

### 13.6 Recheck key relationships after request and version changes

Object scale, request mix, rules, models, and source updates can change reuse, approximation error, solution difficulty, and continuation value. Determine which changes require only a refresh and which alter a budget predictor, threshold, or route.

Rebuilding an index after data additions may preserve a proven approach. A new encoder or target rule can affect caches, learned approximations, and budget relationships separately. Infrequent requests with high individual quality requirements can also change the balance between upfront learning and direct solution.

Deliver the full cost definition, useful lifetime, preferred route, source of its advantage, and changes that would justify reconsideration. Use established update rates and costs directly. Turn consequential unknown parameters into specific measurement questions.

## 14. Change the allocation in response to specific findings

**When quality, latency, or resource use falls short, which computational choice could change it, and where should the evidence for revision come from?**

### 14.1 Locate the kind of insufficiency first

Distinguish missing information, inadequate model capability or output space, missing search coverage, mistaken comparison or acceptance, inadequate numerical solution, and incomplete execution or allocation. Each calls for different work.

Use available inputs, candidates, states, checks, and resource records to locate the earliest failure. If a stage stopped early, identify the usable result at that point and the stopping reason.

Form a targeted change from the finding. Input quality, scope of reuse, coverage, solution precision, or acceptance may be the relevant decision. Increasing the total budget indiscriminately need not address any of them.

### 14.2 Connect the finding to a check, proposed change, and evidence

| Finding | Check first | Change to consider |
|---|---|---|
| Many requests repeat stable work | Shared inputs, versions, useful lifetime, and subsequent uses | Precompute, build lazily, or save a common product |
| High cache hit rate with poorer delivery quality | Match on object, time, rules, sampling requirements, and dependencies | Tighten reuse, recompute invalid parts, and retain necessary checks |
| Expensive products expire quickly | Update rate, use frequency, and refresh scope | Narrow preparation, build on demand, or reuse only stable parts |
| Fast approximation followed by slow repair | Initial error location, feasibility, and whether solver uses its start | Learn a more useful initialization, retain structural solving, or revise supervision |
| Correct candidate produced and missed at delivery | Comparison, acceptance, normalization, and selection evidence | Improve scoring or checks and redistribute generation and selection budgets |
| Added candidates mostly duplicate old ones | Sampling dependence, diversity, and actual coverage | Change construction or search branches, or reduce ineffective repetition |
| Deeper search raises scores and lowers true quality | Evaluator domain, repeated selection, and candidate distribution | Revise acceptance, limit ineffective expansion, or change evaluator training |
| Solver value changes little while constraints fail | Constraint residuals, scale, tolerance, numerical state, and problem feasibility | Change precision, restore feasibility, or revise the formulation |
| Good feasible solution lacks required optimality evidence | Valid bounds, gap definition, and whether delivery requires proof | Invest in tighter bounds, return feasibility if already permitted, or refer a specific requirement change to the task owner |
| High budgets still give little benefit on some cases | Information, model coverage, and suitability of the increment | Change information or solver capability, or take another permitted route |
| Controller costs exceed savings | Control calls, signal acquisition, and decision frequency | Use fewer tiers, larger blocks, existing signals, or a fixed budget |
| Mean budget is acceptable but individual cases often time out | Tail sizes, queueing, indivisible calls, and finishing cost | Set or tighten case caps, reserve delivery time, or change continuation units |
| Quality losses concentrate after early stops | Signal target, distribution, threshold, and completed product | Reassess the threshold, change signals, or retain necessary work blocks |
| More parallel branches increase waiting | Peak memory, contention, synchronization, and transfer | Limit concurrency, batch work, share state, or reorder dependencies |
| Result still arrives late after a time limit | Safe stops, cancellation semantics, acceptance, and output cost | End optional work earlier, save a valid result, or change the call interface |
| Version update makes a budget rule inaccurate | Changed costs, output distribution, reuse compatibility, and stopping signals | Refresh products, remeasure cost, or recalibrate the allocation |

Adopt a targeted change directly when cause and benefit are established. If several explanations remain, identify the discriminating evidence and the specialist who can obtain it.

### 14.3 Design comparisons around the unresolved choice

For precomputation, compare valid reuse and full cost. For learned approximation, compare delivered quality and remaining solve work. For expanded search, compare coverage and actual selection. For early stopping, compare savings with improvements forgone.

Compare deployable procedures with their inputs, budgets, acceptance conditions, and returns. A faster stage or stronger proxy supports a specific mechanism. Adoption requires evidence for the complete delivery. Specify which technical hypotheses need distinguishing and which observation would change the preference.

### 14.4 Conclude with a conditional preference and alternatives

For the preferred route, give the applicable requests, reusable products, current work, budget, stopping conditions, and evidence on full benefit. Attach alternatives to concrete changes such as declining valid hits, shorter deadlines, larger inputs, or more expensive checks.

Known differences in conditions may justify multiple configurations within a project. Each should serve a recognizable difference worth its maintenance. If selection itself is learned, retain its inputs, cost, and consequences of misclassification.

Complete the choice once evidence suffices. Continue routine operation under the established configuration until a finding changes availability, validity, quality, or full cost enough to warrant redesign.

### 14.5 Keep records that can explain a later change

Record products and versions used, actual resources, reasons for continuation and stopping, retained deliverable, and required acceptance or solver attributes. Choose sufficient detail to explain how the run ended.

To compare budgets, associate each with its completed products. To analyze reuse, record whether a hit was valid and why it expired or failed checks. To inspect a controller, record signals actually available when it decided. Engineering implements logging. Follow project data-retention requirements and reuse existing specialist findings where they suffice.

## 15. Keep computation aligned with information, solution, and learning decisions

**Which adjacent decisions need rechecking after a computational change, and which questions belong to another chapter or specialist?**

### 15.1 Align with existing capabilities and solver structure

[Chapter IX](../models/reuse.md) chooses the existing capabilities to reuse. [Chapter VIII](../models/families.md) selects the model for what must be learned. Decide here how to use those capabilities computationally, including advance generation, starting from an approximation, and runtime investment.

Adding a solver, moving to retrieval followed by ranking, or adding a repair component changes [Chapter X](../system/interfaces.md)'s responsibilities and dependencies. State the computational reason, state requirements, and budget. [Chapter X](../system/interfaces.md) confirms the revised interfaces.

Complete local allocation changes directly within existing capabilities and structure. If the interface lacks early exit, continuation, state preservation, or staged acceptance, give the modeling specialist the concrete requirement. Refer model or structural changes to their respective design decisions.

### 15.2 Ensure training supports the intended runtime budgets

Few-step approximators, dynamic-depth models, process evaluators, and budget predictors can require specific training evidence. Before changing depth, candidate count, revision rounds, or stopping, check the supported operating range.

If a component trained on one intermediate state or fixed budget will encounter new ones, first establish its range. Where adaptation is required, Chapters VI, VII, and XI and model development specify data, auxiliary objectives, and feedback. Identify the newly introduced states and targets.

When a costly teacher trains a lower-budget capability, state the teacher's inputs, computation, and verification. Retain the necessary deployment inputs. Keep section 5 and the learning interface consistent about which regularities the student learns and what computation or checking remains per instance.

### 15.3 Align with information provenance, versions, and visibility at decision time

[Chapter XII](retrieval.md) establishes the information available for use. Prepared products inherit object identity, time, source, and version conditions. Reproducing a past decision requires constructing or selecting products from inputs then available.

Caches, summaries, representations, indexes, and learned approximations have different version dependencies. After a partial update, check the meaning of the combined state. Changed query results may trigger recomputation. Encoder, rule, or objective changes can affect representations, initial states, and budget relationships.

If a decision needs a new observation, give the gap and remaining budget to Chapters XII and XVI. If the information is already present but inadequately read or processed, address that limitation through the current interface and budget.

### 15.4 Hand off responder selection, adaptation, and subsequent action

| Decision | Primary responsibility | Contribution of this chapter |
|---|---|---|
| Work to do early, stage allocations, and when to stop | This chapter | Computation, resource constraints, progress, and valid products |
| Which model or expert handles a case and how to use multiple answers | [Chapter XIV](../deployment/routing.md) | Actual cost, required budget, completed results, and triggers |
| Which objects or tasks share capabilities and how new information updates them | [Chapter XV](../deployment/sharing.md) | Scope of reuse, update cost, invalidation, and recomputation conditions |
| What to query, measure, or do next from current results | [Chapter XVI](../interaction/history.md) | Current gap, permitted computational operations, remaining budget, and observations obtained |

A mechanism can involve several decisions. Multibranch generation consumes the current budget. Choice of generator and aggregation across responders belong to their respective design decisions. An internal early exit changes computation. Transfer to another responder also requires [Chapter XIV](../deployment/routing.md)'s selection evidence.

An action simulated in a search may change only computational state. When real execution changes the environment, [Chapter XVI](../interaction/history.md) handles authorization, consequences, and subsequent observations. Record computational budget and real action expense separately, then judge them against the project objective.

## 16. Deliver an executable computation plan and conditions for revision

**How should the design specify preparation, per-case operations, budgets, and termination so implementation and verification can establish what the system delivers under the agreed conditions?**

### 16.1 Map prepared products to the per-case paths they support

For each product, specify construction dependencies, scope of reuse, valid versions, refresh conditions, and the per-case work eliminated. Give the path for first use, valid hit, invalidation, and miss.

For current computation, specify inputs, initial state, dependencies, possible increments, and outputs. If an approximation is used, identify its direct role and the exact computation, checks, or corrections still required.

Reuse [Chapter X](../system/interfaces.md)'s component diagram and annotate early and per-case responsibilities, budgets, and state. A short description can suffice for a local choice. A multistage procedure needs explicit dependencies and runtime interfaces.

### 16.2 Specify the conditions each stage must implement

| Handoff field | Question it answers |
|---|---|
| Result and limitation addressed | What should computation improve, and which properties must hold? |
| Computation unit | Does the budget apply to an object, group, stage, or complete request? |
| Inputs and dependencies | What is known early, and what awaits the case or preceding result? |
| Prepared products | What is stored, where can it be used, which versions matter, and when is refresh needed? |
| Current operation | Does it run prediction, retrieval and matching, search, solution, comparison, verification, or repair? |
| Controllable investment | Which depths, candidate counts, iterations, precisions, time limits, or spending caps can change? |
| Operating resources | Which devices, input sizes, concurrency, and interfaces support execution? |
| Initial and retained results | How is the first valid product obtained, and which product and state are retained? |
| Progress evidence | Which observable signals support continuation, branch selection, or termination? |
| Continuation rule | What triggers the next block, what does it cost, and what could it improve? |
| Stopping and finishing | Which conditions end computation, and what resources are reserved for acceptance, output, and transfer? |
| Return at termination | What is delivered on normal completion, meeting the target, exhaustion, cancellation, failure, or absence of a valid result? |
| Adoption evidence | Which interfaces and costs are established, and which quality or benefit claims need comparison? |
| Alternatives and revision | What triggers a rebuild, budget change, different approximation, or solver redesign? |

Scale the detail to the problem. The description must let someone implement the same route and determine whether its conditions hold.

### 16.3 Define the return at budget exhaustion

State first whether a complete product satisfies delivery requirements. Give the selection rule, acceptance already completed, and outstanding quality or optimality information. Preserve the distinct meanings of valid solution, current candidate, partial result, and execution failure.

Return a confirmed valid result under the specified objective or selection rule. For an unchecked candidate, complete necessary acceptance or report its actual state. If the task permits a fallback, follow the established path and include its time.

Distinguish time-limited termination, proof that a target was reached, no solution found, and proven infeasibility. When predictive quality rests on statistical evidence, carry forward the applicable validation result.

### 16.4 Retain deployment versions and triggers for redesign

Record the version relationships among prepared products, learned capabilities, scorers, checkers, budgets, and stopping rules. After an update, check the products and control evidence that depend on the changed component.

Triggers include shifts in request size or distribution, faster updates, lower valid reuse, a replacement model or solver, different resources, and revised requirements for quality, deadlines, or feasibility. Carry out routine refreshes under the established plan. Recompare routes when a change affects complete benefit, validity, or delivery guarantees. Name the evidence needed for the particular trigger.

### 16.5 Close the decision with a complete path to delivery

Identify the work done early, per-case computation, budget allocation, evidence for each increment, and the result returned at termination. Include states and subsequent handling for invalidated products, observed progress, and exhausted resources.

The choice can cover one component or a complete solver. Connect each operation to a limitation it can improve, an available interface, and the quality and expense of the final deliverable. These are the conditions implementation and validation must check.

## References

- Aggarwal, P., Madaan, A., Yang, Y., & Mausam (2023). [Let’s Sample Step by Step: Adaptive-Consistency for Efficient Reasoning and Coding with LLMs](https://aclanthology.org/2023.emnlp-main.761/). EMNLP 2023, pp. 12375–12396.
- Agrawal, A., Kedia, N., Panwar, A., Mohan, J., Kwatra, N., Gulavani, B., Tumanov, A., & Ramjee, R. (2024). [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal). USENIX OSDI 2024, pp. 117–134.
- Amos, B. (2023). [Tutorial on Amortized Optimization](https://arxiv.org/abs/2202.00665). Foundations and Trends in Machine Learning 16(5):592–732. DOI 10.1561/2200000102.
- Andrychowicz, M., Denil, M., Gómez, S., Hoffman, M. W., Pfau, D., Schaul, T., Shillingford, B., & de Freitas, N. (2016). [Learning to learn by gradient descent by gradient descent](https://proceedings.neurips.cc/paper/2016/hash/fb87582825f9d28a8d42c5e5e5e8b23d-Abstract.html). NeurIPS 2016, Advances in Neural Information Processing Systems 29.
- Bai, S., Kolter, J. Z., & Koltun, V. (2019). [Deep Equilibrium Models](https://papers.nips.cc/paper/2019/hash/01386bd6d8e091c2ab4c7c7de644d37b-Abstract.html). Advances in Neural Information Processing Systems 32 (NeurIPS 2019).
- Bang, F. (2023). [GPTCache: An Open-Source Semantic Cache for LLM Applications Enabling Faster Answers and Cost Savings](https://aclanthology.org/2023.nlposs-1.24/). NLP-OSS 2023, pp. 212–218. DOI 10.18653/v1/2023.nlposs-1.24.
- Cai, T., Li, Y., Geng, Z., Peng, H., Lee, J. D., Chen, D., & Dao, T. (2024). [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://proceedings.mlr.press/v235/cai24b.html). Proceedings of the 41st International Conference on Machine Learning, PMLR 235:5209–5235.
- Damani, M., Shenfeld, I., Peng, A., Bobu, A., & Andreas, J. (2025). [Learning How Hard to Think: Input-Adaptive Allocation of LM Computation](https://proceedings.iclr.cc/paper_files/paper/2025/hash/ff414825df833edb8b1839e3d5d495e9-Abstract-Conference.html). ICLR 2025.
- Douze, M., Guzhva, A., Deng, C., Johnson, J., Szilvasy, G., Mazaré, P.-E., Lomeli, M., Hosseini, L., & Jégou, H. (2026). [The Faiss Library](https://ieeexplore.ieee.org/document/11202651/). IEEE Transactions on Big Data 12(2):346–361. Published online 2025-10-13. DOI 10.1109/TBDATA.2025.3618474. Author manuscript arXiv:2401.08281.
- Fu, Y., Wang, X., Zhang, H., Tian, Y., & Zhao, J. (2026). [Deep Think with Confidence](https://proceedings.iclr.cc/paper_files/paper/2026/hash/98257285340854262185500e59bc0f28-Abstract-Conference.html). ICLR 2026.
- Gao, L., Schulman, J., & Hilton, J. (2023). [Scaling Laws for Reward Model Overoptimization](https://proceedings.mlr.press/v202/gao23h.html). Proceedings of the 40th International Conference on Machine Learning, PMLR 202:10835–10866.
- Gasse, M., Chételat, D., Ferroni, N., Charlin, L., & Lodi, A. (2019). [Exact Combinatorial Optimization with Graph Convolutional Neural Networks](https://papers.neurips.cc/paper_files/paper/2019/hash/d14c2267d848abeb81fd590f371d39bd-Abstract.html). NeurIPS 2019, Advances in Neural Information Processing Systems 32.
- Geiping, J., McLeish, S., Jain, N., Kirchenbauer, J., Singh, S., Bartoldson, B. R., Kailkhura, B., Bhatele, A., & Goldstein, T. (2025). [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3b01972cf31e6fa0fe29e4b8b5c2a0a1-Abstract-Conference.html). Advances in Neural Information Processing Systems 38 (NeurIPS 2025).
- Gregor, K., & LeCun, Y. (2010). [Learning Fast Approximations of Sparse Coding](https://icml.cc/2010/papers/449.pdf). ICML 2010.
- Gurobi Optimization (2026a). [Gurobi Optimizer Reference Manual: Optimization Status Codes](https://docs.gurobi.com/projects/optimizer/en/current/reference/numericcodes/statuscodes.html). Gurobi official reference documentation, accessed 2026-12-03.
- Gurobi Optimization (2026b). [Gurobi Optimizer Reference Manual: Parameter Reference](https://docs.gurobi.com/projects/optimizer/en/current/reference/parameters.html). Gurobi official reference documentation, accessed 2026-12-03.
- Gurobi Optimization (2026c). [Gurobi Optimizer Reference Manual: Model Attributes](https://docs.gurobi.com/projects/optimizer/en/current/reference/attributes/model.html). Gurobi official reference documentation, accessed 2026-12-03.
- Gurobi Optimization (2026d). [Gurobi Optimizer Reference Manual: Quality Attributes](https://docs.gurobi.com/projects/optimizer/en/current/reference/attributes/quality.html). Gurobi official reference documentation, accessed 2026-12-03.
- Hay, N., Russell, S., Tolpin, D., & Shimony, S. E. (2012). [Selecting Computations: Theory and Applications](https://proceedings.mlr.press/r10/hay12a.html). UAI 2012, PMLR R10, pp. 344–353. Author manuscript arXiv:1207.5879.
- Hinton, G., Vinyals, O., & Dean, J. (2015). [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531). NIPS 2014 Deep Learning Workshop. arXiv:1503.02531, 2015.
- Huang, J., Chen, X., Mishra, S., Zheng, H. S., Yu, A., Song, X., & Zhou, D. (2024). [Large Language Models Cannot Self-Correct Reasoning Yet](https://proceedings.iclr.cc/paper_files/paper/2024/hash/8b4add8b0aa8749d80a34ca5d941c355-Abstract-Conference.html). International Conference on Learning Representations (ICLR 2024).
- Kumar, A., Zhuang, V., Agarwal, R., Su, Y., Co-Reyes, J. D., Singh, A., Baumli, K., Iqbal, S., Bishop, C., Roelofs, R., Zhang, L., McKinney, K., Shrivastava, D., Paduraru, C., Tucker, G., Precup, D., Behbahani, F., & Faust, A. (2025). [Training Language Models to Self-Correct via Reinforcement Learning](https://proceedings.iclr.cc/paper_files/paper/2025/hash/871ac99fdc5282d0301934d23945ebaa-Abstract-Conference.html). International Conference on Learning Representations (ICLR 2025).
- Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., & Stoica, I. (2023). [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://doi.org/10.1145/3600006.3613165). SOSP 2023, pp. 611–626.
- Leviathan, Y., Kalman, M., & Matias, Y. (2023). [Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html). Proceedings of the 40th International Conference on Machine Learning, PMLR 202:19274–19286.
- Li, Z., Kovachki, N., Azizzadenesheli, K., Liu, B., Bhattacharya, K., Stuart, A., & Anandkumar, A. (2021). [Fourier Neural Operator for Parametric Partial Differential Equations](https://openreview.net/forum?id=c8P9NQVtmnO). ICLR 2021.
- Lightman, H., Kosaraju, V., Burda, Y., Edwards, H., Baker, B., Lee, T., Leike, J., Schulman, J., Sutskever, I., & Cobbe, K. (2024). [Let's Verify Step by Step](https://proceedings.iclr.cc/paper_files/paper/2024/hash/aca97732e30bcf1303bc22ac3924fd16-Abstract-Conference.html). International Conference on Learning Representations (ICLR 2024).
- Lu, C., Zhou, Y., Bao, F., Chen, J., Li, C., & Zhu, J. (2022). [DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling in Around 10 Steps](https://proceedings.neurips.cc/paper_files/paper/2022/hash/260a14acce2a89dad36adc8eefe7c59e-Abstract-Conference.html). Advances in Neural Information Processing Systems 35 (NeurIPS 2022).
- Muennighoff, N., Yang, Z., Shi, W., Li, X. L., Fei-Fei, L., Hajishirzi, H., Zettlemoyer, L., Liang, P., Candès, E., & Hashimoto, T. (2025). [s1: Simple test-time scaling](https://aclanthology.org/2025.emnlp-main.1025/). EMNLP 2025, pp. 20275–20321.
- PostgreSQL Global Development Group (2026). [PostgreSQL 18 Documentation: 39.3 Materialized Views](https://www.postgresql.org/docs/18/rules-materializedviews.html). PostgreSQL 18 official documentation, accessed 2026-12-03.
- Sambharya, R., Hall, G., Amos, B., & Stellato, B. (2024). [Learning to Warm-Start Fixed-Point Optimization Algorithms](https://jmlr.org/papers/v25/23-1174.html). Journal of Machine Learning Research 25(166):1–46.
- Schuster, T., Fisch, A., Gupta, J., Dehghani, M., Bahri, D., Tran, V. Q., Tay, Y., & Metzler, D. (2022). [Confident Adaptive Language Modeling](https://papers.nips.cc/paper_files/paper/2022/hash/6fac9e316a4ae75ea244ddcef1982c71-Abstract-Conference.html). Advances in Neural Information Processing Systems 35 (NeurIPS 2022).
- Silver, D., Hubert, T., Schrittwieser, J., Antonoglou, I., Lai, M., Guez, A., Lanctot, M., Sifre, L., Kumaran, D., Graepel, T., Lillicrap, T., Simonyan, K., & Hassabis, D. (2018). [A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play](https://doi.org/10.1126/science.aar6404). Science 362(6419):1140–1144.
- Snell, C., Lee, J., Xu, K., & Kumar, A. (2025). [Scaling LLM Test-Time Compute Optimally Can be More Effective than Scaling Parameters for Reasoning](https://proceedings.iclr.cc/paper_files/paper/2025/hash/1b623663fd9b874366f3ce019fdfdd44-Abstract-Conference.html). ICLR 2025.
- Song, Y., Dhariwal, P., Chen, M., & Sutskever, I. (2023). [Consistency Models](https://proceedings.mlr.press/v202/song23a.html). ICML 2023, PMLR 202:32211–32252.
- Stan Development Team (2026). [Posterior Analysis — Stan Reference Manual](https://mc-stan.org/docs/reference-manual/analysis.html). Stan Reference Manual 2.40, accessed 2026-12-03.
- Stellato, B., Banjac, G., Goulart, P., Bemporad, A., & Boyd, S. (2020). [OSQP: an operator splitting solver for quadratic programs](https://web.stanford.edu/~boyd/papers/osqp.html). Mathematical Programming Computation 12(4):637–672. DOI 10.1007/s12532-020-00179-2.
- vLLM Developers (2026). [Automatic Prefix Caching](https://docs.vllm.ai/en/latest/design/prefix_caching/). vLLM official design documentation, accessed 2026-12-03.
- Wang, X., Wei, J., Schuurmans, D., Le, Q., Chi, E., Narang, S., Chowdhery, A., & Zhou, D. (2023). [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171). International Conference on Learning Representations (ICLR 2023). [OpenReview record](https://openreview.net/forum?id=1PL1NIMMrw).
- Yao, S., Yu, D., Zhao, J., Shafran, I., Griffiths, T. L., Cao, Y., & Narasimhan, K. (2023). [Tree of Thoughts: Deliberate Problem Solving with Large Language Models](https://proceedings.nips.cc/paper_files/paper/2023/hash/271db9922b8d1f4dd7aaef84ed5ac703-Abstract-Conference.html). Advances in Neural Information Processing Systems 36 (NeurIPS 2023).
- Yu, G.-I., Jeong, J. S., Kim, G.-W., Kim, S., & Chun, B.-G. (2022). [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu). USENIX OSDI 2022, pp. 521–538.
- Yu, P., Xu, J., Weston, J., & Kulikov, I. (2024). [Distilling System 2 into System 1](https://arxiv.org/abs/2407.06023). arXiv:2407.06023.
- Zheng, L., Yin, L., Xie, Z., Sun, C., Huang, J., Yu, C. H., Cao, S., Kozyrakis, C., Stoica, I., Gonzalez, J. E., Barrett, C., & Sheng, Y. (2024). [SGLang: Efficient Execution of Structured Language Model Programs](https://proceedings.neurips.cc/paper_files/paper/2024/hash/724be4472168f31ba1c9ac630f15dec8-Abstract-Conference.html). NeurIPS 2024. DOI 10.52202/079017-2000.
- Zilberstein, S. (1995). [Optimizing Decision Quality with Contract Algorithms](https://ijcai.org/proceedings/1995/0203.pdf). IJCAI 1995, pp. 1576–1582.
