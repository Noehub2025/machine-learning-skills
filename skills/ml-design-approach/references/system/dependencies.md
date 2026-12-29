# Information loss, timing and system revision

Chapter X · [§§1–4](interfaces.md) · [§§5–8](pipelines.md) · [§§9–12](coordination.md) · §§13–16

## 13. Handle interface compression, unresolved choices, and error propagation

**Where can the system discard information or commit to a result? Which details and alternatives must survive, and where should the system return when an error occurs?**

### 13.1 Identify every transformation that reduces available information

Trace hard filters, candidate cutoffs, single-label outputs, pooling, summaries, fixed variables, scenario reduction, and state compression along the complete path. For each, record what survives, what later work needs, and whether original content or alternatives remain accessible.

All of these operations can reduce subsequent computation. Their value depends on the omitted information's role in the final task. A hard filter removes choices, a summary changes readable content, a point prediction collapses plausible outcomes, and a fixed variable restricts later search. State the basis for each choice and how to recover from it.

Structured Prediction Cascades study progressively filtering possibilities before more complex inference, including the tradeoff between filtering errors and efficiency ([Weiss and Taskar, 2010](https://proceedings.mlr.press/v9/weiss10a.html)). Specify what each stage must retain for the next. Specialist work can choose the filtering method and its settings.

### 13.2 Decide when to retain several interpretations from their later use

If several interpretations remain plausible and later evidence could distinguish them, pass a candidate set, a structured graph of alternatives, scores, probabilities, or samples. The consumer can select using fuller context or compute across interpretations. Choose the number, representation, and cost according to the intended use.

Retain compatibility among local candidates. Combining independently chosen top-ranked items arbitrarily can produce a complete structure the upstream stage never supported. Joint scenarios, constraints linking choices, or complete candidates can preserve compatibility.

Probabilistic inference can connect learning and computation. DeepProbLog incorporates neural predicates in probabilistic logic programs, allowing uncertain estimates to participate in subsequent reasoning. Specify probability meanings, rules, dependence assumptions, and conditions on the resulting inference ([Manhaeve et al., 2018](https://proceedings.neurips.cc/paper_files/paper/2018/hash/dc5d637ed5e62c36ecb73b654b05ba2a-Abstract.html)).

If the consumer can use only one result, select at that boundary and explain how discarded alternatives affect final risk. The quality of intermediate scores and the timing of the commitment jointly determine the value of the design.

### 13.3 Compare a compact interface, direct access to originals, and reacquisition

A small set of stable statistics can reduce computation and coupling if that is all the consumer needs. If details sometimes matter, pass references to originals, local representations, or a separate detailed input. If only a few instances need full information, consider lookup or renewed retrieval on demand.

Sending all content every time increases reading and computation. A compact representation can erase needed distinctions. Reacquisition adds round trips and state management. Compare content size, frequency of missing details, lookup cost, and deadline across the complete alternatives.

For a direct path around an intermediate representation, specify what information it adds and what work the intermediate result still performs. If the consumer routinely reconstructs everything from originals, consider merging the components.

### 13.4 Assess shared failures and conditional errors on actual paths

Components may read the same records, reuse a model, or inherit the same erroneous intermediate result. Their failures can have a common origin. Interpret separately measured local averages in light of the inputs each receives during actual execution.

Retain records of branches entered, upstream outputs, the consumer's response to those outputs, and affected deliverables. Evaluate a component that processes only surviving cases conditional on reaching it. For parallel sources, examine common misses and useful differences.

These observations help distinguish improving one model, changing screening, adding independent information, and changing the connection itself.

### 13.5 Set precision according to downstream sensitivity

Intermediate errors of equal magnitude can have different consequences. Near a decision boundary, a constraint boundary, or a numerically unstable region, a small change can alter the result. Elsewhere, a large increase in intermediate precision may make little difference.

Identify how the consumer uses predictions, scores, and constraint parameters. Examine sensitivity to direction, scale, and joint variation. Depending on the findings, retain several close candidates, transmit uncertainty, change the numerical representation, or move a sensitive calculation to a more reliable method.

The relation between intermediate precision and final cost informs [Chapter XI](learning.md). First decide whether the interface suffices, which additional quantities it needs, and what mechanism can reliably produce the result.

### 13.6 Reconsider responsibilities when the boundary itself limits performance

If adjacent components repeatedly need the same raw information, the interface cannot carry essential conditions, or an upstream stage must commit without the context needed for a good choice, compare joint reading, joint inference, or one component with a wider responsibility.

Conversely, a reusable rule, tool, or independently useful result may warrant separation when it needs different inputs, updates, or constraint handling. Merging reduces conversions and premature commitments. Splitting can make reuse, independent checking, and local replacement practical.

Base adoption on complete results and cost. If an intermediate value also has an independent consumer, preserve its required meaning and quality and include them in the comparison.

### 13.7 Return feedback to a stage that can change the outcome

A format error can go back to expression construction. Missing candidates require changes to generation. A constraint conflict may require repairing a candidate, checking predicted inputs and revising them on new evidence, or reorganizing the solve. Insufficient support calls for observations or a more qualified conclusion. Change a quantity with independent real-world meaning through a new observation, corrected binding, or justified re-estimation. A quantity defined specifically for a learned decision can be adjusted within its agreed meaning, with learning relationships addressed in [Chapter XI](learning.md). Record an authorized constraint concession as a new problem and cost under [Section 9.3](coordination.md#93-design-completion-repair-under-original-constraints-and-relaxation-separately). Route feedback according to its cause and permitted changes.

For each update, identify the outputs requiring recomputation. Changing one field can alter a ranking, solution, explanation, and check result. Preserve still-valid outputs and rerun affected work along actual dependencies.

Feedback is valuable when it can change information, candidates, constraint expression, or computational state. If a loop mostly repeats the same content, end that path and return the unresolved need to the relevant design or information-gathering work.

## 14. Include deadlines, state, and update dependencies in the choice

**What can the complete system deliver by the deadline? Which work can it reuse, and which dependents must change when a component changes?**

### 14.1 Calculate cost on the complete computation graph

Include preparation of inputs, computation, calls, waiting, data transfer, and processing of returns. Sequential dependencies determine the critical path. Parallel branches add startup, contention, and joining costs. Feedback loops repeat some work each round. Suppose retrieval takes 80 milliseconds, three simultaneous scoring branches take 120, 150, and 200 milliseconds, joining takes 20 milliseconds, and generation takes 900 milliseconds. With all three results required and no additional overhead, latency is $80+200+20+900=1200$ milliseconds. Speeding up the 120-millisecond branch alone does not change this total. Shortening generation or the slowest branch helps, the latter until another branch becomes critical. Total scoring work includes all three branches.

Distinguish latency per request, throughput, total work, and peak resource use. Parallelism can reduce waiting while increasing total computation and simultaneously resident data. Filtering candidates can save downstream work and change coverage. Compare complete quality and cost.

Cost evidence may come from existing runs, measurements on representative inputs, framework specifications, or estimates. Label the source and conditions. Near a hard limit, obtain the measurements that could change adoption. Subsequent computation design determines adaptive per-instance allocation.

### 14.2 Use dependencies to identify what can be precomputed

Candidate encodings, indexes, stable features, templates, and fixed rules can be prepared before a request. Matching against current conditions, instance-specific constraints, checks, and revisions must wait for the relevant inputs. Identify inputs to every precomputation and conditions that invalidate it.

Cache validity depends on content, parameter, and rule versions. When a source changes, identify the affected vectors, summaries, graphs, scores, and subsequent results. Reliable dependency records make selective recomputation possible.

Compare precomputation as part of a complete approach. Fixed features plus a small task model, online re-encoding, and incremental updates have different initial, storage, and per-request costs.

### 14.3 Keep a deliverable result during iteration and early stopping

Keep the last candidate approved for delivery and its supporting checks separate from the revision currently under evaluation. Record both versions, pending candidates, unfinished checks, and any bounds or proofs still outstanding. Link each result to the inputs and conditions under which it remains valid. If the procedure must continue from the point of interruption, also retain the execution state it needs, such as the remaining budget and the search frontier or solver checkpoint.

Use [Chapter XIII, §11.3](../inference/stopping.md#113-define-independent-retention-and-replacement-of-finished-products) when the procedure needs a rule for replacing an approved result as work continues. If iteration stops early, the receiving component can release the approved version when the task permits early delivery. If no version qualifies, follow [Chapter II, §12.4](../formulation/coverage.md#124-specify-what-the-system-returns-for-each-stopping-condition) and pass the search status described in [§10.8](coordination.md#108-define-conditions-for-stopping-restarting-or-returning-upstream). When work resumes, use [§14.5](#145-recover-interrupted-work-from-actual-execution-state) to check the actual execution state. If the state needed to continue is unavailable or no longer valid, restart from the last result that still holds, or recompute from valid inputs.

### 14.4 Expose downstream components to real upstream outputs

A consumer receives retrieved candidates, estimated values, generated expressions, or tool statuses. When developing it, inspect the real output distribution, noise, missing values, and failure patterns as well as the ideal intermediate specification.

After an upstream replacement, check the incoming range, score meanings, and error patterns. Continue reusing the consumer if its interface assumptions and evidence still apply. Update the parts whose prerequisites have changed.

### 14.5 Recover interrupted work from actual execution state

For success, partial completion, timeout, and failure, record which outputs exist and remain valid. Repeat a pure calculation on the same inputs when appropriate. For an authorized operation that changes external state, establish what it actually did before continuing or retrying.

Recovery can resume at the last valid state or reacquire inputs and solve again. Check that retained outputs still refer to the current objects, times, and versions. Combining incompatible rounds cannot yield a coherent complete solution.

Specify state and recovery interfaces required by the method. Engineering work supplies execution facilities, retry implementation, and operational support.

### 14.6 Compare net benefit over the full lifetime of the system

A split may save per-request computation while adding index construction, model synchronization, source reading, interface maintenance, and joint validation. Estimate construction, repeated use, and update costs separately, then relate them to request volume and the period during which artifacts remain valid.

Independent components can benefit from separate improvements. In a tightly coupled system, one replacement may trigger several rebuilds. Include these dependencies when deciding which boundaries justify their maintenance.

Research on technical debt identifies data dependencies and undeclared consumers as costs outside the model itself. Express the relevant relationships in terms of inputs, state, and versions that the project can identify and maintain ([Sculley et al., 2015](https://proceedings.neurips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html)).

## 15. Use findings to merge, replace, expand, or end a decomposition

**Which observations about the complete solution call for a component improvement, a different interface, or a different structure?**

### 15.1 Specify the difference each complete alternative will test

For a direct and a decomposed approach, identify whether the difference comes from external information, computation, candidate coverage, constraint enforcement, or execution. For two decompositions, identify differences in commitment timing, information exchanged, or coordination.

Give each approach suitable components and inputs for its responsibilities and assess them under common delivery requirements. Specialist modeling should remedy a known implementation or configuration weakness. The structural question concerns differences that require changing the approach itself.

State distinguishable technical hypotheses and the choices their results would affect.

### 15.2 Locate the bottleneck with a targeted substitution

Under clear comparison conditions, replace one component, expand a candidate set, retain more detailed input, or supply a high-quality reference intermediate result to test the consumer. Record which information, computation, or assumption changed and how the complete result responded.

Label reference intermediates as a diagnostic condition. Retain the result obtained with actual upstream outputs as well. The former reveals what the consumer can do with better inputs. The latter supports judgments about a deployable method. Interpret the two together.

In a feedback loop or branched graph, a substitution may change subsequent paths and call counts. Record these effects so the comparison accounts for full quality and cost.

### 15.3 Distinguish component improvements from structural redesign

If the chosen retriever, predictor, solver, or verifier needs better data access, configuration, or implementation, specialist work can proceed within the existing structure. Revisit this chapter if the intermediate quantity's meaning, candidate scope, visible information, or point of constraint enforcement must change.

When an interface can express the needed output but quality is inadequate, target modeling and diagnosis. When the interface cannot express required information, revise the deliverable or move the component boundary.

Preserve unrelated decisions that still hold. A local replacement, direct input path, or return to an upstream component can address a local problem without rebuilding the entire system.

### 15.4 Identify the preferred design and the conditions for an alternative

For the preferred approach, explain why current information, capability, and resources support pursuing it first. For an alternative, identify the gap it addresses and additional inputs, components, computation, or maintenance it needs. Explain how each generates the complete result.

Retain an alternative for comparison when a consequential finding emerges. A new method or longer process warrants renewed investment if it supplies a capability relevant to the remaining gap.

Adopt a design when evidence about quality, properties, and cost meets delivery requirements. Where a comparison remains necessary, specify the difference, source of evidence, and condition that would change the choice. This can complete the present design decision.

## 16. Deliver the complete design and its interfaces for specialist work

**Can a reader implement, compare, and maintain the approach and locate the decision to revisit when new evidence appears?**

### 16.1 Describe the complete approach through its dependencies

List inputs, components, important intermediate results, and the final output in their actual order. Identify joins, responsibility for joint constraints, conditions for returning upstream, and statuses to return at the deadline.

A local decision needs only the relevant boundaries. A complete design needs an owner for each necessary operation. What an interface retains should match the final use. Give the reason for each added component and its cost.

If several complete alternatives merit comparison, document their respective dependencies. A model name or a local score alone cannot describe the comparison.

### 16.2 Give each component an adequate interface specification

| Interface field | What to specify |
|---|---|
| Responsibility | The transformation performed and how it contributes to the deliverable |
| Inputs | Objects, content, sources, resolution, units, timing, and visibility |
| Outputs | Meaning of candidates, parameters, distributions, representations, programs, solutions, reports, or statuses |
| Information retained | Candidates, relationships, scenarios, original content, and alternative interpretations still available |
| Use | Which component reads the output and whether it filters, ranks, solves, executes, or checks acceptance |
| Properties and evidence | The problem and completion status to which a rule, feasibility result, probability, or proof applies |
| Failure and recovery | Returns for no result, partial results, timeout, and error, and where recovery can resume |
| Versions and state | Correspondence and update dependencies among models, sources, indexes, rules, tools, and existing outputs |
| Resources | Construction, per-request computation, storage, repeated work, maintenance, and critical-path cost |
| Evidence for learning | What existing capabilities, supervision, and feedback support and what is still missing |
| Adoption status | Established facts, reasons for priority, measured conclusions, and consequential open questions |

Use the fields relevant to the responsibility. A deterministic calculation needs no extraneous probability information, and a local interface need not repeat the project's background. A consumer should be able to tell what it will receive, what operation that enables, and what else it needs.

### 16.3 Pass structural decisions to learning and runtime design

The design establishes which components produce which values, how they connect, and which properties computation and checking enforce. [Chapter XI](learning.md) can determine how final cost affects learning. Runtime design can determine what to precompute, how much extra work a request receives, and how to choose subsequent information or action within the allowed conditions.

These choices affect cost and quality and may expose an additional interface need. Record the finding that triggered a change and revise the affected boundary.

### 16.4 State what this design decision has established

For an approach ready for adoption, provide evidence of complete quality, required properties, and resource use. For a proposed first trial, state its conditions and the decisive comparison. For a blocked choice, identify the missing fact and which path it could change.

**Which learned and computational steps jointly produce the result? What information and evidence does each return, which decisions can still be revisited, where are constraints enforced, and what finding would make a different decomposition preferable?**

## References

- Amos, B., & Kolter, J. Z. (2017). [OptNet: Differentiable Optimization as a Layer in Neural Networks](https://proceedings.mlr.press/v70/amos17a.html). ICML 2017. PMLR 70:136–145.
- Andreas, J., Rohrbach, M., Darrell, T., & Klein, D. (2016). [Neural Module Networks](https://openaccess.thecvf.com/content_cvpr_2016/html/Andreas_Neural_Module_Networks_CVPR_2016_paper.html). CVPR 2016:39–48. Original author preprint first posted 2015.
- Asai, A., Wu, Z., Wang, Y., Sil, A., & Hajishirzi, H. (2024). [Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://proceedings.iclr.cc/paper_files/paper/2024/hash/25f7be9694d7b32d5cc670927b8091e1-Abstract-Conference.html). ICLR 2024.
- Beirami, A., Agarwal, A., Berant, J., D’Amour, A., Eisenstein, J., Nagpal, C., & Suresh, A. T. (2025). [Theoretical Guarantees on the Best-of-n Alignment Policy](https://proceedings.mlr.press/v267/beirami25a.html). ICML 2025, PMLR 267:3580–3602.
- Bertsimas, D., & Kallus, N. (2020). [From Predictive to Prescriptive Analytics](https://arxiv.org/abs/1402.5481). Management Science 66(3):1025–1044, 2020. Author manuscript v4 (2018).
- Boyd, S., Parikh, N., Chu, E., Peleato, B., & Eckstein, J. (2011). [Distributed Optimization and Statistical Learning via the Alternating Direction Method of Multipliers](https://stanford.edu/~boyd/papers/admm_distr_stats.html). Foundations and Trends in Machine Learning 3(1):1–122, 2011.
- Carbonell, J., & Goldstein, J. (1998). [The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries](https://www.cs.cmu.edu/afs/cs/Web/People/jgc/publication/MMR_DiversityBased_Reranking_SIGIR_1998.pdf). SIGIR 1998, pp. 335–336.
- Chen, B., Zhang, F., Nguyen, A., Zan, D., Lin, Z., Lou, J.-G., & Chen, W. (2023). [CodeT: Code Generation with Generated Tests](https://arxiv.org/abs/2207.10397). ICLR 2023. Author preprint arXiv v2, 2022-11-23.
- Chua, K., Calandra, R., McAllister, R., & Levine, S. (2018). [Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models](https://proceedings.neurips.cc/paper_files/paper/2018/hash/3de568f8597b94bda53149c7d7f5958c-Abstract.html). NeurIPS 31, 2018.
- Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009). [Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf). SIGIR 2009, pp. 758–759.
- Donti, P., Amos, B., & Kolter, J. Z. (2017). [Task-based End-to-end Model Learning in Stochastic Optimization](https://proceedings.neurips.cc/paper_files/paper/2017/hash/3fc2c60b5782f641f76bcefc39fb2392-Abstract.html). NeurIPS 30, 2017.
- Donti, P. L., Rolnick, D., & Kolter, J. Z. (2021). [DC3: A Learning Method for Optimization with Hard Constraints](https://arxiv.org/abs/2104.12225). ICLR 2021. Author manuscript arXiv:2104.12225.
- Edge, D., Trinh, H., Cheng, N., Bradley, J., Chao, A., Mody, A., Truitt, S., Metropolitansky, D., Ness, R. O., & Larson, J. (2024). [From Local to Global: A Graph RAG Approach to Query-Focused Summarization](https://arxiv.org/abs/2404.16130). Author manuscript arXiv:2404.16130.
- Elmachtoub, A. N., & Grigas, P. (2022). [Smart “Predict, then Optimize”](https://arxiv.org/abs/1710.08005). Management Science 68(1):9–26, 2022. Author manuscript v5 (2020).
- Gao, L., Ma, X., Lin, J., & Callan, J. (2023a). [Precise Zero-Shot Dense Retrieval without Relevance Labels](https://aclanthology.org/2023.acl-long.99/). ACL 2023, pp. 1762–1777.
- Gao, L., Madaan, A., Zhou, S., Alon, U., Liu, P., Yang, Y., Callan, J., & Neubig, G. (2023b). [PAL: Program-aided Language Models](https://proceedings.mlr.press/v202/gao23f.html). ICML 2023, PMLR 202:10764–10799.
- Gao, L., Schulman, J., & Hilton, J. (2023c). [Scaling Laws for Reward Model Overoptimization](https://proceedings.mlr.press/v202/gao23h.html). ICML 2023, PMLR 202:10835–10866.
- Garrett, C. R., Lozano-Pérez, T., & Kaelbling, L. P. (2020). [PDDLStream: Integrating Symbolic Planners and Blackbox Samplers via Optimistic Adaptive Planning](https://cdn.aaai.org/ojs/6739/6739-40-9968-1-10-20200522.pdf). ICAPS 2020, 30(1):440–448.
- Gasse, M., Chételat, D., Ferroni, N., Charlin, L., & Lodi, A. (2019). [Exact Combinatorial Optimization with Graph Convolutional Neural Networks](https://papers.nips.cc/paper/2019/hash/d14c2267d848abeb81fd590f371d39bd-Abstract.html). NeurIPS 32, 2019.
- Gou, Z., Shao, Z., Gong, Y., Shen, Y., Yang, Y., Duan, N., & Chen, W. (2024). [CRITIC: Large Language Models Can Self-Correct with Tool-Interactive Critiquing](https://proceedings.iclr.cc/paper_files/paper/2024/hash/fef126561bbf9d4467dbb8d27334b8fe-Abstract-Conference.html). ICLR 2024.
- Gupta, T., & Kembhavi, A. (2023). [Visual Programming: Compositional Visual Reasoning Without Training](https://openaccess.thecvf.com/content/CVPR2023/papers/Gupta_Visual_Programming_Compositional_Visual_Reasoning_Without_Training_CVPR_2023_paper.pdf). CVPR 2023:14953–14962.
- Gurobi Optimization (2026a). [Optimization Status Codes](https://docs.gurobi.com/projects/optimizer/en/current/reference/numericcodes/statuscodes.html). Gurobi Optimizer 14.0 official documentation. Accessed 2026-12-01.
- Gurobi Optimization (Elisabeth Rodríguez Heck, 2026b). [What are the differences between MIP Starts and Variable Hints?](https://support.gurobi.com/hc/en-us/articles/20410834783377-What-are-the-differences-between-MIP-Starts-and-Variable-Hints). Gurobi official Help Center. Updated 2026-05-13. Accessed 2026-12-01.
- Gurobi Optimization (2026c). [Model Attributes: Objective Bounds, Optimality Gap, and Solution Count](https://docs.gurobi.com/projects/optimizer/en/current/reference/attributes/model.html). Gurobi Optimizer 14.0 official documentation. Accessed 2026-12-01.
- Gurobi Optimization (2026d). [Infeasibility Analysis](https://docs.gurobi.com/projects/optimizer/en/current/features/infeasibility.html). Gurobi Optimizer 14.0 official documentation. Updated 2026-11-25. Accessed 2026-12-01.
- Huang, J., Chen, X., Mishra, S., Zheng, H. S., Yu, A., Song, X., & Zhou, D. (2024). [Large Language Models Cannot Self-Correct Reasoning Yet](https://proceedings.iclr.cc/paper_files/paper/2024/hash/8b4add8b0aa8749d80a34ca5d941c355-Abstract-Conference.html). ICLR 2024.
- Izacard, G., & Grave, E. (2021). [Leveraging Passage Retrieval with Generative Models for Open Domain Question Answering](https://aclanthology.org/2021.eacl-main.74/). EACL 2021, pp. 874–880.
- Karpukhin, V., Oguz, B., Min, S., Lewis, P., Wu, L., Edunov, S., Chen, D., & Yih, W.-t. (2020). [Dense Passage Retrieval for Open-Domain Question Answering](https://aclanthology.org/2020.emnlp-main.550/). EMNLP 2020, pp. 6769–6781.
- Khot, T., Trivedi, H., Finlayson, M., Fu, Y., Richardson, K., Clark, P., & Sabharwal, A. (2023). [Decomposed Prompting: A Modular Approach for Solving Complex Tasks](https://arxiv.org/abs/2210.02406). ICLR 2023. Author preprint arXiv v2, 2023-04-11.
- Kim, S., Moon, S., Tabrizi, R., Lee, N., Mahoney, M. W., Keutzer, K., & Gholami, A. (2024). [An LLM Compiler for Parallel Function Calling](https://proceedings.mlr.press/v235/kim24y.html). ICML 2024, PMLR 235:24370–24391.
- Kim, Y., Gu, K., Park, C., et al. (2026). [Towards a Science of Scaling Agent Systems](https://arxiv.org/abs/2512.08296). Author research report, arXiv:2512.08296v3, 2026-04-08. first posted 2025-12-09.
- Kumar, A., et al. (2025). [Training Language Models to Self-Correct via Reinforcement Learning](https://proceedings.iclr.cc/paper_files/paper/2025/hash/871ac99fdc5282d0301934d23945ebaa-Abstract-Conference.html). ICLR 2025.
- Lean Developers (2026). [Validating a Lean Proof](https://lean-lang.org/doc/reference/latest/ValidatingProofs/). The Lean Language Reference, official documentation. Accessed 2026-12-01.
- Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W.-t., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://proceedings.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html). NeurIPS 2020.
- Lightman, H., et al. (2024). [Let's Verify Step by Step](https://proceedings.iclr.cc/paper_files/paper/2024/hash/aca97732e30bcf1303bc22ac3924fd16-Abstract-Conference.html). ICLR 2024.
- Ma, X., Gong, Y., He, P., Zhao, H., & Duan, N. (2023). [Query Rewriting in Retrieval-Augmented Large Language Models](https://aclanthology.org/2023.emnlp-main.322/). EMNLP 2023, pp. 5303–5315.
- Madaan, A., et al. (2023). [Self-Refine: Iterative Refinement with Self-Feedback](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91edff07232fb1b55a505a9e9f6c0ff3-Abstract-Conference.html). NeurIPS 36, 2023.
- Manhaeve, R., Dumancic, S., Kimmig, A., Demeester, T., & De Raedt, L. (2018). [DeepProbLog: Neural Probabilistic Logic Programming](https://proceedings.neurips.cc/paper_files/paper/2018/hash/dc5d637ed5e62c36ecb73b654b05ba2a-Abstract.html). NeurIPS 31, 2018.
- Nair, V., Bartunov, S., Gimeno, F., et al. (2020). [Solving Mixed Integer Programs Using Neural Networks](https://arxiv.org/abs/2012.13349). Author manuscript arXiv:2012.13349. First published 2020, revised v3 in 2021.
- Ni, A., Iyer, S., Radev, D., Stoyanov, V., Yih, W.-T., Wang, S., & Lin, X. V. (2023). [LEVER: Learning to Verify Language-to-Code Generation with Execution](https://proceedings.mlr.press/v202/ni23b.html). ICML 2023, PMLR 202:26106–26128.
- Novikov, A., Vũ, N., Eisenberger, M., et al. (2025). [AlphaEvolve: A coding agent for scientific and algorithmic discovery](https://arxiv.org/abs/2506.13131). Author technical report, arXiv:2506.13131v1, 2025-06-16.
- Rush, A. M., Sontag, D., Collins, M., & Jaakkola, T. (2010). [On Dual Decomposition and Linear Programming Relaxations for Natural Language Processing](https://aclanthology.org/D10-1001/). EMNLP 2010:1–11.
- Santhanam, K., Khattab, O., Saad-Falcon, J., Potts, C., & Zaharia, M. (2022). [ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction](https://aclanthology.org/2022.naacl-main.272/). NAACL 2022, pp. 3715–3734.
- Scholak, T., Schucher, N., & Bahdanau, D. (2021). [PICARD: Parsing Incrementally for Constrained Auto-Regressive Decoding from Language Models](https://aclanthology.org/2021.emnlp-main.779/). EMNLP 2021:9895–9901.
- Schrittwieser, J., Antonoglou, I., Hubert, T., et al. (2020). [Mastering Atari, Go, chess and shogi by planning with a learned model](https://arxiv.org/abs/1911.08265). Nature 588:604–609, 2020. Author manuscript v2 (2020). DOI 10.1038/s41586-020-03051-4.
- Sculley, D., Holt, G., Golovin, D., Davydov, E., Phillips, T., Ebner, D., Chaudhary, V., Young, M., Crespo, J.-F., & Dennison, D. (2015). [Hidden Technical Debt in Machine Learning Systems](https://proceedings.neurips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html). NeurIPS 28, 2015:2503–2511.
- Sonnerat, N., Wang, P., Ktena, I., Bartunov, S., & Nair, V. (2021). [Learning a Large Neighborhood Search Algorithm for Mixed Integer Programs](https://arxiv.org/abs/2107.10201). Author manuscript arXiv:2107.10201. First published 2021, revised v3 in 2022.
- Surís, D., Menon, S., & Vondrick, C. (2023). [ViperGPT: Visual Inference via Python Execution for Reasoning](https://openaccess.thecvf.com/content/ICCV2023/html/Suris_ViperGPT_Visual_Inference_via_Python_Execution_for_Reasoning_ICCV_2023_paper.html). ICCV 2023:11888–11898.
- Trinh, T. H., Wu, Y., Le, Q. V., He, H., & Luong, T. (2024). [Solving olympiad geometry without human demonstrations](https://www.nature.com/articles/s41586-023-06747-5). Nature 625:476–482, 2024.
- Trivedi, H., Balasubramanian, N., Khot, T., & Sabharwal, A. (2023). [Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step Questions](https://aclanthology.org/2023.acl-long.557/). ACL 2023, pp. 10014–10037.
- Wang, L., Lin, J., & Metzler, D. (2011). [A Cascade Ranking Model for Efficient Ranked Retrieval](https://cs.uwaterloo.ca/~jimmylin/workspace/Ivory/docs/publications/Wang_etal_SIGIR2011.pdf). SIGIR 2011, pp. 105–114.
- Weiss, D., & Taskar, B. (2010). [Structured Prediction Cascades](https://proceedings.mlr.press/v9/weiss10a.html). AISTATS 2010, PMLR 9:916–923.
- Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023a). [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629). ICLR 2023. arXiv v3 camera-ready.
- Yao, S., Yu, D., Zhao, J., Shafran, I., Griffiths, T. L., Cao, Y., & Narasimhan, K. (2023b). [Tree of Thoughts: Deliberate Problem Solving with Large Language Models](https://proceedings.neurips.cc/paper_files/paper/2023/hash/271db9922b8d1f4dd7aaef84ed5ac703-Abstract-Conference.html). NeurIPS 36, 2023.
