# Candidate sources, coverage and cost

Chapter II · [§§1–6](candidates.md) · [§§7–10](solve.md) · §§11–14

## 11. Combine candidate sources and design for reuse and updates

Which mechanisms are worth using together? What information should pass between them, and under what conditions can the system reuse work it has already done?

### 11.1 Choose a combination for the capability it adds

| Combination | When to consider it | Potential benefit | Costs and conditions |
|---|---|---|---|
| Obtain candidates in parallel, then use a common selection method. | Different sources return complementary results, and concurrent execution is possible. | Broader candidate coverage and fewer misses from relying on one source. | Count the cost of calling each source, removing duplicates, and evaluating candidates together. Identify the useful candidates the combination adds. |
| Start with an inexpensive method and escalate when needed. | The inexpensive method can handle some requests reliably. | More resources remain for requests that need them. | The system must be able to detect the need for escalation at inference time. Count the initial work and the delay before the next stage can start. |
| Choose a source or solution method for each request. | Observable request characteristics predict which method will work well. | Each request uses only the methods it needs. | Establish a reliable basis for routing and decide how to handle a poor choice. |
| Retrieve evidence, a template, or an existing solution, then generate or edit. | Existing content reduces how much the system must construct. | Reuses knowledge and structure while concentrating work on the differences. | An error in the source affects later work. Preserve a way to retrieve again or use another starting point. |
| Generate a partial structure and complete it with rules or a solver. | A model can propose useful structure, and a reliable procedure can handle the remaining conditions. | Combines learned proposals with explicit computation. | The representation passed to the solver must preserve feasible completions. Specify how to revise the proposal and retry if solving fails. |
| Keep several intermediate results and allow a later stage to revisit earlier work or reopen branches. | Early decisions rely on incomplete information, and later evidence can reveal an omission. | Reduces the risk of permanently losing a candidate at an early cutoff. | Storing alternatives and state, coordinating recovery, and repeating work add memory, latency, and complexity. |

Identify what the combination contributes. It may make new answers reachable, improve selection, reduce wasted computation or update costs, or provide a checkable way to enforce a requirement. Assess the final result of the combined procedure even when the components each perform well on their own.

### 11.2 Distinguish complementary coverage from the ability to route requests

Two sources with similar average quality may cover different requests. Two with different averages may complement each other on a small set of important requests. Compare the acceptable candidates each source obtains, the requests both fail to solve, and what their union delivers under the same total budget.

Identifying the best source for each request in hindsight reveals potential for a combination. Routing before execution also requires information that can identify a suitable method in time. This might come from the current input, checks already completed, or inexpensive observations. Include the cost of routing, the consequences of misrouting, and the opportunity to escalate afterward.

If the system struggles to predict which source will work, compare calling sources in parallel, trying them in sequence, or retaining several sources for selection. If sources return largely the same candidates, compare reducing calls, broadening the search within one source, or improving the common evaluation.

### 11.3 Pass the information needed for later decisions and recovery

Design each interface for its intended use. When a later stage must select, verify, or revise a candidate, relevant information may include the following.

- Candidate content, stable identity, and whether the candidate is a complete answer or a partial result.
- Source, acquisition method, version, and conditions of use.
- Original scores and their meaning, checks already performed, and properties still unconfirmed.
- Supporting input positions, records, source material, or observations returned by the environment.
- Parts already modified, better versions retained from earlier attempts, and useful alternatives.
- Computation already spent, remaining budget, and the state needed to resume work.

An interface that returns a fixed label can be small. An interface for looking up evidence, expanding a candidate, or repairing a structure should retain the information that operation requires. [Chapter I, Section 4](targets.md#4-approach-3-learn-intermediate-results-for-a-subsequent-solver) discusses the meaning of intermediate quantities, their supervision, and whether they carry enough information.

### 11.4 Decide what to precompute, cache, or obtain per request

Work that is independent of any one request and useful across requests can be done in advance. Examples include computing entry representations, constructing valid structures, processing shared source material, building indexes, solving recurring subproblems, and running reusable checks. Reserve per-request computation for work that depends on the current input, the currently eligible candidates, or the live state.

Specify when a stored result is valid. A cache key or validity check should account for any input, context, constraint, source version, model version, or environmental state that could change the result. Before reusing a result from a similar request, establish whether the similarity is sufficient for the current delivery requirements.

When entries or rules change frequently, compare updating affected entries, recomputing results, switching an entire batch to a new version, and filling gaps at query time. Record the update delay and how long the old result remains valid. Include any substantial preparation required before deployment when judging the feasibility of the preferred design.

### 11.5 Track changes in the candidates that reach later stages

Adding a source, updating a generator, expanding the search, or changing the repair procedure can alter what the evaluator and checker receive. Keep the newly obtained candidates, the final selections, and failure states. These records help determine where the downstream components remain reliable.

If new errors cluster around a particular source, output length, structure, or high-scoring region, consider obtaining evidence for those cases, changing when the source is used, adjusting a cutoff, or strengthening verification. [Chapter I](targets.md) and the relevant data methods cover how to obtain and allocate evidence for learning. The question here is how those findings should change the solution procedure.

## 12. Allocate computation within the full budget

Given the deadline and available resources, which work should be done in advance, how much should be done for the current request, and where would additional computation help most?

### 12.1 Compare approaches using their full costs

| Where costs arise | Work to include | Factors that may change the choice |
|---|---|---|
| Preparation and updates | Obtain and organize source material, produce supervision, adapt models, encode entries, build indexes, precompute results, and check updates. | Request volume, useful life, frequency of change, and whether preparation can finish on time. |
| Obtaining candidates | Construct queries, read source material, encode, retrieve, generate, expand a search, or solve the current instance. | Number, length, and sources of candidates, required precision, and complexity of the constraints. |
| Selection and verification | Rerank candidates, compare pairs, run model evaluations, check records, execute candidates, run tests, and verify proofs. | Whether evaluation costs more than generation, which checks must run in sequence, and whether candidates can be eliminated early. |
| Repair and retry | Locate errors, revise candidates, repeat execution or search, and restore or reset the environment. | New information gained each round, frequency of successful repairs and regressions, and how much previous work can be reused. |
| Routing and control | Estimate difficulty, route requests, decide when to stop, check caches, and combine results. | Cost and accuracy of the control decisions and whether they lengthen the sequence of operations that determines completion time. |

Equal candidate counts, model-call counts, or output lengths can conceal different total costs. Compare approaches on the resource that actually limits the project. Also record quantities that affect deployment, including total computation, peak memory, external call fees, throughput, serial latency, and completion time for slower requests.

Sampling in parallel can reduce waiting time while consuming more resources at once. Successive revisions, tool calls, and search steps that depend on earlier results often have to run in sequence. Use the actual execution dependencies to estimate whether each approach can meet the deadline.

### 12.2 Direct additional computation to the current limitation

| Observation | Investment to compare | Gain to look for |
|---|---|---|
| Acceptable answers rarely enter the pool, but different trials find complementary candidates. | Broaden the sources, draw more samples, use more starting points, or restart. | More distinct acceptable candidates, with little of the extra work spent on duplicates. |
| Promising paths frequently remain unfinished. | Search more deeply, allow more iterations, or improve how intermediate states are expanded. | More complete, acceptable results available by the deadline. |
| The pool contains acceptable answers, but selection often misses them. | Evaluate more thoroughly, rerank candidates together, or make targeted comparisons. | A smaller gap between the quality available in the pool and the quality delivered. |
| High-scoring candidates frequently violate checkable conditions. | Check earlier, expand verification coverage, or retain reliable certificates. | Fewer false acceptances while retaining enough valid results. |
| Errors concentrate in parts of an existing result that feedback can locate. | Repair locally or solve the affected parts again. | Greater net benefit than obtaining fresh candidates at the same cost. |
| Many requests are easy, while a few require much more computation. | Allocate resources per request using information available at inference time. | Savings exceed the cost of routing and assessment, while the system maintains the required quality. |

When an investment starts to yield smaller gains, identify the stage that now limits delivery. Generation, evaluation, verification, and repair can support one another, but they draw on the same budget. Compare the marginal improvement each would make to the final result.

### 12.3 Base adaptive budgets on signals available at inference time

Candidate score gaps, failed checks, solver bounds, disagreement between sources, remaining uncertainties, and evidence about previous success rates can help decide whether to generate more candidates, broaden search, strengthen verification, or stop. Identify which signals are available while answering the request and how well they predict the benefit of additional computation.

[Snell et al. (2025)](https://proceedings.iclr.cc/paper_files/paper/2025/hash/1b623663fd9b874366f3ce019fdfdd44-Abstract-Conference.html) studied test-time computation across requests of different difficulty. They compared search with changes to the model's response distribution and found that the most effective allocation varied with difficulty in the settings studied. For a design that adapts its budget per request, include how it estimates difficulty and what that estimate costs.

Offline analysis with known correct answers can reveal which requests benefit from more computation. A deployed system needs a way to make that decision with the information it can actually obtain. If estimating difficulty requires more samples, include their cost and record whether they also enter the candidate pool. If the choice is whether to spend more on a particular request, [Chapter XIII, §10.3](../inference/stopping.md#103-estimate-conditional-benefit-for-the-delivered-result) compares the expected improvement in the delivered result with the cost of the next operation.

### 12.4 Specify what the system returns for each stopping condition

A procedure may stop when any of the following conditions holds.

- A result meets the task requirements and has passed the required checks.
- The system has obtained the required proof of optimality, feasibility, or infeasibility.
- Available bounds or a reliable judgment indicate little benefit from continuing.
- The procedure has exhausted the agreed search region. Report its boundaries and what the search found there.
- Repeated attempts yield little new information and few new candidates.
- The system reaches a limit on time, spending, calls, or computation.

Specify what the system delivers in each case. A task that requires any acceptable answer can stop once one is available. A task that values a better answer can continue while retaining the best result so far and any known bounds. If several results are required, check coverage and the requirements for the set as a whole.

At the budget limit, return the best available result that satisfies the requirements. If none qualifies, follow the option the task permits, such as reporting no match or an incomplete result, retrying, requesting information, or handing off. When further computation competes with a delivery deadline, use [Chapter XIII, §11.6](../inference/stopping.md#116-end-optional-computation-before-the-delivery-deadline) to reserve time for checks and delivery before setting the search cutoff. If another component must return an early result or resume unfinished work, use [Chapter X, §14.3](../system/dependencies.md#143-keep-a-deliverable-result-during-iteration-and-early-stopping) to determine which candidate and checks it must retain.

### 12.5 Compare quality across practical budgets

At several budgets that matter in practice, measure the quality of the delivered results, the proportion of requests completed, latency for slower requests, and update costs. These comparisons show where it pays to expand the candidate pool, improve evaluation, use a solver, or train a model in advance to approximate a costly procedure.

Precomputation, caching, and learning can spread the cost of recurring work across requests. Estimate how many requests can reuse the work, how long it remains valid, and what it will cost to adapt when the task changes. If the purpose is to replace some runtime search with a trained model, use [Chapter VII, §9.6](../data/transfer.md#96-select-which-parts-of-offline-solving-or-search-to-learn-in-advance) to choose which decisions or evaluations the student should learn.

## 13. Use observed candidates to identify what to change

Trace the results obtained for actual requests to determine where a change would help. Candidate sources, generation, search, selection, verification, and repair address different failure modes.

### 13.1 Assess candidate quality and selection quality separately

[Chapter I, §5.5](targets.md#55-establish-which-candidates-the-assessment-covers) distinguishes the best outcome available among the candidates from the outcome the system actually selects. When acceptable results rarely enter the candidate set, examine the sources, the generator, and the coverage of the search. When good candidates are available but regularly passed over, examine evaluation and selection. Generating several answers and using a learned verifier to select one illustrates how the two stages can work together ([Cobbe et al., 2021](https://arxiv.org/abs/2110.14168)). Section 13.2 defines a measure for each stage. Section 13.3 explains which of the two is estimated by pass@k.

### 13.2 Define candidate coverage using the task's acceptance criteria

For a request $x$, let $G(x)$ denote all results that satisfy the task's complete delivery requirements, and let $C_B(x)$ denote the set of complete candidates obtained within budget $B$. Two quantities characterize a system that seeks at least one acceptable result:

$$
R_B=\Pr\!\left(C_B(X)\cap G(X)\ne\varnothing\right),
\qquad
A_B=\Pr\!\left(\hat y_B(X)\in G(X)\right).
$$

Here $\hat y_B(x)$ denotes the final result delivered within the budget. Candidate coverage $R_B$ is the probability of obtaining at least one acceptable candidate. The acceptance rate $A_B$ is the probability of delivering an acceptable result. **When the delivered result must come from that candidate set, $A_B\le R_B$.** The difference is the fraction of requests for which an acceptable result was available but was not delivered. It bounds the improvement achievable by changing only selection, checking, or stopping while holding the candidates fixed.

Both probabilities account for the target distribution of requests and any randomness in the inference procedure. Use all target requests as the denominator and record non-delivery, incomplete results, and handoffs separately. If reporting a rate conditional on answering, state its denominator and what question it answers.

- Include all results that meet the task's acceptance criteria, including valid alternatives to a reference answer.
- For a set, a list, or a joint decision, define each candidate and its acceptability at the level of the complete deliverable.
- If repair, combination, or a further solve produces a new result, include it in the expanded candidate set and charge the cost of producing it.
- For continuous quality measures, compare the quality attainable among the candidates with the quality delivered. Assess any mandatory constraints separately.
- Use independent judgments to assess candidate quality. Keep unresolved cases identifiable and report how they affect the range of possible estimates.

A retrospective assessment with stronger evidence can establish what the candidate set made possible. The design must still specify how a deployed selector could reach that judgment and at what cost.

### 13.3 Interpret pass@k in relation to deployment

In program generation, pass@k measures the probability that at least one of $k$ candidates passes the specified tests. [M. Chen et al. (2021)](https://arxiv.org/abs/2107.03374) give an estimator based on $n\ge k$ generated samples per request. If $c$ of them pass, the estimate is

$$
\widehat{\operatorname{pass@}k}
=1-\frac{\binom{n-c}{k}}{\binom{n}{k}}.
$$

Take the numerator to be zero when $n-c<k$. For the observed pool, the expression is the fraction of size-$k$ subsets containing at least one passing candidate when subsets are drawn uniformly without replacement. For independent, identically distributed samples from a fixed generator, it estimates the corresponding coverage over $k$ draws. Compute the estimate separately for each request and then aggregate according to the evaluation protocol. Where feasible, use substantially more than $k$ samples per request. At $n=k$, each request yields only a zero or a one, which can make the estimate noisy. M. Chen et al. generated a larger pool per problem to estimate coverage at smaller values of $k$.

In the notation of §13.2, pass@k measures a quantity of the form $R_B$ when the tests express the acceptance criteria and the budget corresponds to $k$ draws. To realize that coverage as a delivery rate, the system must also identify and return a passing candidate whenever one is present. A deployment that can run the same checks on its candidates can select accordingly.

Establish which delivery requirements the tests cover, what evidence is available to the deployed selector, and the total cost of generation, selection, verification, and repair. Determine whether extra candidates come from independent draws, search paths with a shared prefix, or adaptive edits. For dependent search or revision procedures, measure coverage and delivery directly under the actual budget. Use the sampling estimator only when its assumptions describe how the candidates were obtained.

### 13.4 Match the observed limitation to a design change

| Observed limitation | Change to compare first | Evidence to examine |
|---|---|---|
| Acceptable answers fall outside the classes, collection, representation, or construction primitives | Extend the classes or sources, change the representation, or add a way to construct the missing answers | Task requirements, recorded answers, the catalog, and the range the representation can express |
| The original input contains the answer, but the input reaching the model omits it | Change the visible span, segmentation, localization, or candidate proposal | The source input aligned with the input presented at each stage |
| An eligible entry ranks poorly even when the current matching score is computed exactly | Improve the query, source material, representation, or matching objective | Exact scores on the same eligible collection and inspection of relevant and irrelevant entries |
| Exact search retrieves an item that the approximate index often misses | Change the index, the portion searched, compression, or reranking | Exact and approximate results with the representation, metric, and eligible collection held fixed |
| A source returns a candidate that is subsequently lost during filtering, fusion, or truncation | Adjust the filters, source quotas, fusion, or number of candidates retained | Candidate identities, selection conditions, and truncation records at each stage |
| More samples mainly produce duplicates or repeat the same failures | Change the conditioning information, sources, or proposal method to increase diversity along task-relevant dimensions | Candidate equivalence, coverage of acceptable results, and types of error |
| Promising paths are often pruned before completion or run out of time | Improve partial-solution evaluation, retain alternative branches, or rebalance search breadth and depth | Search traces, reasons for pruning, completion status, and budget |
| An acceptable candidate is present, but the delivered result is often inferior | Improve the scoring objective, use of scores, reranking, verification, or stopping rule | Independent quality judgments and selection outcomes on a fixed candidate pool |
| Higher proxy scores coincide with flat or declining independent quality | Inspect high-scoring failures, evaluator coverage, search intensity, and the checks applied | Independent assessments of the results actually selected |
| A check accepts incorrect results or rejects usable ones | Extend check coverage, revise the decision rule, or change how unresolved cases are handled | Independent review of accepted, rejected, and unresolved cases |
| Repair corrects some answers and damages others, with little net benefit | Change the repair trigger, feedback, scope of the edit, or rollback rule | Paired before-and-after results for the same requests and cumulative cost |
| Results score well inside the model but often fail on execution | Improve the evidence used to model the environment, narrow the conditions of use, or add checks against real outcomes | Predicted consequences, observed responses, and discrepancies in state or conditions |
| Obsolete results persist after new entries or rules take effect | Review updates, version switching, cache validity, and which source the system actually reads | Effective dates and versions of the collection, index, model, and cache |
| Individual stages deliver adequate quality, but the system frequently misses its deadline | Remove serial dependencies, precompute work, or change budget allocation or escalation criteria | End-to-end request traces and cumulative latency across stages |

Identify the principal limitation that could change the current design. Existing evidence may already support a targeted change. When several explanations remain plausible, seek evidence that would lead to a different choice between them.

## 14. Record the design decision

A decision may cover the full inference procedure or a single stage. Record the preferred approach, its strongest alternative, the expected source of benefit, and the conditions that would change the choice.

### 14.1 Match the record to the scope of the decision

| Design decision | What to record |
|---|---|
| Role of the candidate | A complete answer, partial solution, piece of evidence, program, action, or initial estimate. Use the task's acceptance criteria. |
| Candidate sources | A fixed set, the current input, an updatable collection, rule-based construction, generation, or a combination. Specify current coverage and how updates are made. |
| How candidates are obtained | Conditioning, queries, proposals, search, solvers, filtering, and truncation. Identify answers these steps could omit. |
| How a result is delivered | Scoring, selection, combination, verification, and repair. State the evidence each uses and how unresolved cases are handled. |
| Resource use | Preparation and updates, computation per request, parallel work and serial dependencies, stopping, the best result available at the deadline, and the fallback if none is available. |
| Grounds for the preferred approach | The capability it adds for the current limitation, the supporting evidence, and its principal benefits and costs. |
| Grounds for reconsideration | Conditions of applicability, open questions, and observations that would warrant comparing an alternative. |

For a decision to add a retrieval source, record its incremental coverage, how its results will be combined, how it will be updated, and what it will cost. For a decision to repair results after verification, record the available feedback, permissible changes, net benefit, and stopping rule. Refer to existing project decisions wherever they already settle a question.

### 14.2 Retain alternatives that change a consequential trade-off

Useful comparisons include fixed classes versus retrieval from an updatable collection, direct generation versus retrieval followed by editing, additional samples versus a stronger evaluator, a directly learned solution versus solving each instance, and local repair versus starting again. Use the same delivery requirements for both approaches and identify what changes in their data, information, computation, and maintenance needs.

Once an approach meets the delivery requirements within the constraints, the current decision is sufficiently specified. Revisit the relevant stage if later evidence reveals missing answers, limited candidate coverage, poor selection, or unsuitable costs. A usable decision explains which answers fall within reach, how the system obtains candidates for a request, what evidence supports selection and acceptance, and what finding would justify changing the design.

## References

- Brown, B. et al. (2024). [Large Language Monkeys: Scaling Inference Compute with Repeated Sampling](https://arxiv.org/abs/2407.21787). arXiv.
- Chen, M. et al. (2021). [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374). arXiv.
- Chen, X. et al. (2024). [Teaching Large Language Models to Self-Debug](https://proceedings.iclr.cc/paper_files/paper/2024/hash/2460396f2d0d421885997dd1612ac56b-Abstract-Conference.html). ICLR.
- Chua, K., Calandra, R., McAllister, R., & Levine, S. (2018). [Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models](https://proceedings.neurips.cc/paper_files/paper/2018/hash/3de568f8597b94bda53149c7d7f5958c-Abstract.html) (PETS). NeurIPS.
- Cobbe, K. et al. (2021). [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168). arXiv.
- Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). [Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf). SIGIR.
- De Cao, N., Izacard, G., Riedel, S., & Petroni, F. (2021). [Autoregressive Entity Retrieval](https://arxiv.org/abs/2010.00904) (GENRE). ICLR.
- Elastic documentation. [Knn query](https://www.elastic.co/docs/reference/query-languages/query-dsl/query-dsl-knn-query). Official documentation, consulted November 26, 2026.
- Faiss documentation. [Guidelines to choose an index](https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index) and [Special operations on indexes](https://github.com/facebookresearch/faiss/wiki/Special-operations-on-indexes). Official documentation, consulted November 26, 2026.
- Fang, X. et al. (2024). [DiMSam: Diffusion Models as Samplers for Task and Motion Planning under Partial Observability](https://arxiv.org/abs/2306.13196). IROS.
- Formal, T., Piwowarski, B., & Clinchant, S. (2021). [SPLADE: Sparse Lexical and Expansion Model for First Stage Ranking](https://arxiv.org/abs/2107.05720). SIGIR.
- Gao, Leo, Schulman, J., & Hilton, J. (2023). [Scaling Laws for Reward Model Overoptimization](https://proceedings.mlr.press/v202/gao23h.html). ICML.
- Gasse, M. et al. (2019). [Exact Combinatorial Optimization with Graph Convolutional Neural Networks](https://proceedings.neurips.cc/paper/2019/hash/d14c2267d848abeb81fd590f371d39bd-Abstract.html). NeurIPS.
- Ghazvininejad, M., Levy, O., Liu, Y., & Zettlemoyer, L. (2019). [Mask-Predict: Parallel Decoding of Conditional Masked Language Models](https://aclanthology.org/D19-1633/). EMNLP-IJCNLP.
- Google OR-Tools documentation. [CP-SAT Solver](https://developers.google.com/optimization/cp/cp_solver/). Official documentation, consulted November 26, 2026.
- Hashimoto, T. B., Guu, K., Oren, Y., & Liang, P. (2018). [A Retrieve-and-Edit Framework for Predicting Structured Outputs](https://proceedings.neurips.cc/paper/2018/hash/cd17d3ce3b64f227987cd92cd701cc58-Abstract.html). NeurIPS.
- Holtzman, A. et al. (2020). [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751). ICLR.
- Huang, J. et al. (2024). [Large Language Models Cannot Self-Correct Reasoning Yet](https://proceedings.iclr.cc/paper_files/paper/2024/hash/8b4add8b0aa8749d80a34ca5d941c355-Abstract-Conference.html). ICLR.
- Karpukhin, V. et al. (2020). [Dense Passage Retrieval for Open-Domain Question Answering](https://aclanthology.org/2020.emnlp-main.550/). EMNLP.
- Khattab, O., & Zaharia, M. (2020). [ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT](https://arxiv.org/abs/2004.12832). SIGIR.
- Lample, G. et al. (2022). [HyperTree Proof Search for Neural Theorem Proving](https://proceedings.neurips.cc/paper_files/paper/2022/hash/a8901c5e85fb8e1823bbf0f755053672-Abstract-Conference.html). NeurIPS.
- Lewis, P. et al. (2020). [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://papers.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html). NeurIPS.
- Li, X. L. et al. (2022). [Diffusion-LM Improves Controllable Text Generation](https://proceedings.neurips.cc/paper_files/paper/2022/hash/1be5bc25d50895ee656b8c2d9eb89d6a-Abstract.html). NeurIPS.
- Lightman, H. et al. (2024). [Let's Verify Step by Step](https://proceedings.iclr.cc/paper_files/paper/2024/hash/aca97732e30bcf1303bc22ac3924fd16-Abstract-Conference.html). ICLR.
- Lipman, Y. et al. (2023). [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747). ICLR.
- Madaan, A. et al. (2023). [Self-Refine: Iterative Refinement with Self-Feedback](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91edff07232fb1b55a505a9e9f6c0ff3-Abstract-Conference.html). NeurIPS.
- Nie, S. et al. (2025). [Large Language Diffusion Models](https://proceedings.neurips.cc/paper_files/paper/2025/hash/48b383b24230e0e6e649d9c98dae4d8c-Abstract-Conference.html) (LLaDA). NeurIPS.
- Orseau, L., & Lelis, L. H. S. (2021). [Policy-Guided Heuristic Search with Guarantees](https://cdn.aaai.org/ojs/17469/17469-13-20963-1-2-20210518.pdf). AAAI.
- Radford, A. et al. (2021). [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html) (CLIP). ICML.
- Rajpurkar, P., Jia, R., & Liang, P. (2018). [Know What You Don’t Know: Unanswerable Questions for SQuAD](https://aclanthology.org/P18-2124/). ACL.
- Robertson, S., & Zaragoza, H. (2009). [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019). *Foundations and Trends in Information Retrieval*.
- Scholak, T., Schucher, N., & Bahdanau, D. (2021). [PICARD: Parsing Incrementally for Constrained Auto-Regressive Decoding from Language Models](https://aclanthology.org/2021.emnlp-main.779/). EMNLP.
- Schrittwieser, J. et al. (2020). [Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model](https://arxiv.org/abs/1911.08265) (MuZero). *Nature*.
- See, A., Liu, P. J., & Manning, C. D. (2017). [Get To The Point: Summarization with Pointer-Generator Networks](https://aclanthology.org/P17-1099/). ACL.
- Shinn, N. et al. (2023). [Reflexion: Language Agents with Verbal Reinforcement Learning](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1b44b878bb782e6954cd888628510e90-Abstract-Conference.html). NeurIPS.
- Snell, C., Lee, J., Xu, K., & Kumar, A. (2025). [Scaling LLM Test-Time Compute Optimally Can be More Effective than Scaling Parameters for Reasoning](https://proceedings.iclr.cc/paper_files/paper/2025/hash/1b623663fd9b874366f3ce019fdfdd44-Abstract-Conference.html). ICLR.
- Snoek, J., Larochelle, H., & Adams, R. P. (2012). [Practical Bayesian Optimization of Machine Learning Algorithms](https://arxiv.org/abs/1206.2944). NeurIPS.
- Suzgun, M., Melas-Kyriazi, L., & Jurafsky, D. (2023). [Follow the Wisdom of the Crowd: Effective Text Generation via Minimum Bayes Risk Decoding](https://aclanthology.org/2023.findings-acl.262/). Findings of ACL. (The preprint [arXiv:2211.07634](https://arxiv.org/abs/2211.07634) calls the method *crowd sampling*)
- Tay, Y. et al. (2022). [Transformer Memory as a Differentiable Search Index](https://arxiv.org/abs/2202.06991) (DSI). NeurIPS.
- Vinyals, O., Fortunato, M., & Jaitly, N. (2015). [Pointer Networks](https://proceedings.neurips.cc/paper/2015/hash/29921001f2f04bd3baee84a12e98098f-Abstract.html). NeurIPS.
- Wang, L., Yang, N., & Wei, F. (2023a). [Query2doc: Query Expansion with Large Language Models](https://aclanthology.org/2023.emnlp-main.585/). EMNLP.
- Wang, X. et al. (2023b). [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171). ICLR.
