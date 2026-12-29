# When to expand or stop collection and training

Chapter VI · [§§1–7](allocation.md) · [§§8–13](sampling.md) · §§14–16

## 14. Schedule rounds, waiting, budgets, and stopping

**Should allocation take place once or change as feedback arrives? How much should each round commit, which results should it await, and when should investment continue, move elsewhere, or stop?**

### 14.1 Choose rounds according to new information and fixed costs

A single allocation or large batch suits a well-established rule, high execution capacity, or expensive model updates and scheduling. Multiple rounds suit settings where new feedback materially changes later selections and updates can be completed in time.

A first batch can establish coverage and evidence of quality before later rounds target task-specific signals. Fixed quotas can also run alongside a small adaptive component. An established allocation can proceed using the evidence it already has.

A round includes requesting, receiving, confirming, processing, learning, rescoring, and any necessary comparison. Place the boundary where the results can change the next selection and count the costs of each step.

### 14.2 Include outstanding requests and expected arrival times

Record quantities and costs separately for planned, requested, returned, confirmed usable, and actually used results. Outstanding requests commit resources. The information they might supply affects whether another similar request is worthwhile.

Feedback can be delayed because an outcome has yet to occur, reporting lags, human work is queued, or execution is incomplete. [Chapter V](supervision.md) determines how to interpret these states as evidence. Decide here whether to wait, undertake complementary work in parallel, or fund a more timely source.

[Joulani et al. (2013)](https://proceedings.mlr.press/v28/joulani13.html) studied online learning with delayed feedback, with distinct results under stochastic and adversarial assumptions. Account for missing responses when selecting and updating. Retain actual delay, the policy version, and the opportunities still usable before the deadline.

### 14.3 Balance throughput, timely adaptation, and mature evidence

Waiting for a critical result can avoid redundancy and improve the next selection. Parallel work can sustain throughput and shorten elapsed time. Estimate how much the outstanding result could change a decision and what useful work can proceed while waiting.

Early weak feedback can rank candidates. Mature, direct outcomes can calibrate the target. [Chapter V](supervision.md) establishes their respective uses in learning. Allocate additional opportunities by timeliness, quality, and full cost.

Near the deadline, prioritize operations that can deliver useful gains in time while retaining necessary evidence for longer-term decisions. Distinguish committed resources from resources that can still be canceled or reassigned to avoid spending the same apparent balance twice.

### 14.4 Revise the budget using the full marginal cost

Separate current setup costs, per-operation costs, model updates, and ongoing maintenance. An additional batch may require more expert capacity, another tool, or more training. Fewer annotations can still mean harder cases and longer waits.

For each round compare usable additions, correctable errors, changes in coverage, and final gains. Established minimum requirements can retain a base allocation. Adjust the flexible share for marginal returns, forgone alternatives, and unresolved information.

A new source, a new tool capability, or a cheaper acquisition route may warrant a small trial. Size it to establish whether the existing allocation should change. Expand or stop according to observed acquisition and learning results.

### 14.5 Budget for scoring, proxy experiments, and choosing the quotas

Complex selection requires inference. Choosing mixtures may require proxy training, choosing experiments may require simulation, and data valuation may require repeated fits. All compete with actually acquiring or using data.

Compare inexpensive screening, scoring stratified samples, caching, local refresh, and expensive comparisons limited to candidates that could change the choice. Smaller models, shorter training, and smaller datasets can reduce trial costs. Check where their rankings apply to the intended solution.

When a small comparison cannot distinguish candidates, determine which additional resource might resolve it. Stop searching when the ranking is stable enough for actual use. The relevant specialist methods design configuration trials and statistical comparisons. This chapter determines whether the selection work merits its cost.

### 14.6 Match stopping conditions to the purpose of the investment

| Reason to stop or change direction | Possible decision | What to confirm |
|---|---|---|
| **The result meets its requirement** | Stop expansion and retain necessary maintenance and monitoring for change | Target population, critical conditions, and evidence for adoption |
| **Evidence resolves a decisive uncertainty** | Stop exploring and adopt the supported approach or quota | Whether the evidence actually distinguishes the alternatives |
| **The next unit of budget has a better feasible use** | Reduce the current allocation and fund another operation or condition | Full costs and marginal benefits under a common objective |
| **Remaining candidates largely repeat existing information** | Change scope, source, or operation, or end acquisition | Whether remaining cases are duplicates or represent genuine gaps |
| **Current spending cannot address the main limitation** | Change inputs, supervision, the learning target, or the solver | Cause of stalled progress and feasible alternatives |
| **A resource, time, or execution limit is reached** | End the affected operation and deliver within the supported scope | Committed resources, outstanding results, and work that can still be completed |

Stopping can apply to one source, region, query type, curriculum stage, or round. Other parts can continue where their own value warrants it.

### 14.7 Interpret stability and confidence in relation to a stated objective

Stable predictions, declining disagreement, or lower scores for new candidates can suggest an end to active collection. [Bloodgood and Vijay-Shanker (2009)](https://aclanthology.org/W09-1107/) used prediction stability in a stopping method adjustable to the tradeoff between annotation and predictive performance. Also examine target coverage, quality references, and remaining opportunities.

When the goal is to identify the best action in a finite set, sampling and stopping can be designed together. [Garivier and Kaufmann (2016)](https://proceedings.mlr.press/v49/garivier16a.html) studied fixed-confidence best-arm identification for a class of one-parameter bandit models. Cumulative reward during learning, reliability of a final choice, and performance under a fixed budget are distinct allocation objectives.

When sources or training plans are the competing alternatives, establish whether their returns vary with the data, model, or training stage before choosing a scheduling or stopping rule. Validation supplies the specific confidence analysis.

### 14.8 Specify when to reopen the allocation

New objects or environments, revised targets or costs, changes in source quality, updates to teachers or tools, and declining capability can each trigger a local reallocation.

Retain the conditions behind the original decision, the reason for stopping, and uncovered regions. On reopening, reuse strata, records, and quality findings that still apply. Update the affected scores, quotas, or acquisition methods.

## 15. Use evidence to adopt or revise an allocation

**Which findings justify an allocation, how should a gain be interpreted, and which part should change when a problem emerges?**

### 15.1 Assess acquisition, learning, and final benefits separately

Fewer requests can require more verification. More accurate labels may still miss the critical conditions. Local learning can improve while another component limits the final result. Distinguish four outcomes.

1. **Actual opportunities and returns.** What was selected and completed, when was it usable, and where did cost and failure occur?
2. **Usable evidence and coverage.** Which task distinctions, reliable judgments, objects, and states were added? Did they complement one another?
3. **Training use and capability.** How were the data used, which required capabilities changed, and did the changes fit the expected mechanism?
4. **Final task and resource benefits.** Did quality, cost, delivery time, or ongoing expense improve for the complete solution?

Reuse existing records when they settle the decision. Where a consequential uncertainty remains, choose a reference or comparison capable of resolving it at the relevant level.

### 15.2 Set common comparison conditions using the actual constraint

When annotation is limiting, compare the full labeling and review workload. When compute is limiting, include candidate scoring, proxy trials, and retraining. When calendar time is limiting, compare the time until results become usable and the model meets its requirement.

Report quality against usable evidence, total expense, and elapsed time where relevant. Compare elaborate selection with random or stratified selection, simple quotas, or full-data training using reasonable learning procedures for each. Specify whether the comparison isolates a mechanism or evaluates complete solutions.

For curricula, distinguish order, repetitions, and eligible examples. For subsets, report training budget and selection cost. For interaction, report environment steps, judgments, and takeover time. Validation designs the comparison around the decision at hand.

### 15.3 Preserve the selection mechanism and independent evidence for adoption

Actively collected data describe the conditions covered by the actual selection process. Population frequencies, probabilities, or risks require an appropriate representative reference or adjustments for selection, with adequate support and attention to variance.

The conditional probability of a request in a given round, the probability of selecting an object or a combination in one batch, the probability of eventual inclusion in the set, and the probability of drawing a record during training concern different events. Record known probabilities under the actual mechanism. Preserve model confidence, ranking scores, and retrospective probability estimates as distinct quantities.

A reference used to adjust quotas, learn teacher weights, or select a subset has influenced the decision. Retain independent support for final adoption. Repeated optimization of a selection criterion on a finite reference can overfit the criterion itself ([Cawley and Talbot, 2010](https://www.jmlr.org/papers/v11/cawley10a.html)).

### 15.4 Check transfer from proxy scores and small experiments

Scoring models, reference data, small training runs, and simulations can lower selection costs. Check whether they preserve the relationships that matter for the final task, differences between sources, and responses to learning.

For a few candidates that could change the decision, compare rankings under the proxy and final conditions. Revisit the conclusions affected by a change in model scale, amount of data, training time, source capacity, or target.

If transfer is weak, compare refreshing the reference, changing the proxy scale, narrowing selection, or using a simpler rule. Weigh the cost of another selection experiment against the investment its result could change.

### 15.5 Connect specific findings to changes in allocation

| Established finding | Changes to compare first | Evidence needed for the decision |
|---|---|---|
| **Many new records add little variation in actual objects or conditions** | Group acquisition by object, source, or condition and seek distinct variation | Duplicate relationships, target coverage, and use of existing data |
| **Critical conditions have data but little supervision or training** | Add judgments, raise quotas, or change the stage | Label status, actual sampling, and learnability |
| **High-uncertainty or high-loss cases remain hard to correct** | Review supervision, add inputs, change the operation, or reduce repetition | Distinguish noise, random outcomes, missing information, and capability limits |
| **Individual rankings help but batches return redundant information** | Use conditional marginal gains, diversity, or group quotas | Within-batch dependencies, meaning of the representation, and concurrency cost |
| **Relabeling corrects critical errors while new objects yield little** | Move some budget to independent verification or adjudication | Correctable scope, source dependence, and full cost |
| **Teacher calls are cheap but revision and waiting are expensive** | Change teachers, assign directly, escalate selectively, or change supervision granularity | Proportion usable, quality, and gains for the learner |
| **Elaborate scoring saves labels but uses more compute and time** | Try cheap screening, local refresh, larger batches, or a simple baseline | Actual bottleneck, scoring expense, and task gain |
| **Highly valued records form a weak set** | Examine complementarity, redundancy, the target reference, and feasible fixed-budget combinations | Definition of the score, learning conditions, and set coverage |
| **Proxy priorities transfer unreliably to the final model** | Revise proxy and reference, narrow the scope, or simplify quotas | Rankings across model scales, amounts of training, and target conditions |
| **A high-quota source repeats quickly while other capabilities remain weak** | Reduce repetition, expand source capacity, revise the mixture, or add coverage | Distinct objects, repetitions, and effects across tasks |
| **A curriculum progresses quickly early but delays required hard cases** | Change stage criteria, expand eligibility, or add interleaved revisits | Prerequisites, resources before the deadline, and uncovered requirements |
| **Recent capability improves while required old capabilities decline** | Adjust the buffer, old-to-new ratio, or revisits, or compare periodic retraining | Validity of old evidence, forgetting, and representativeness |
| **The current system reaches states rarely covered by demonstrations** | Add current-policy feedback, recovery segments, or comparable runs | Actual visits, whether experts can judge them, and feasible execution |
| **Requests are infrequent but monitoring and takeover remain burdensome** | Change query mode, batch review, intervention criteria, or segment length | Monitoring, switching, response time, and time actually in control |
| **More candidates add similar outputs and repeat the same failures** | Change inputs, branches, candidates per input, or the subset compared | Meaningful differences, failure mechanisms, and generation and verification costs |
| **Scenarios have high failure rates with little learning over time** | Check feasibility, prerequisites, and feedback, then adjust difficulty | Learnable distinctions, correspondence to the target, and direct references |
| **Priorities change quickly while many similar results are outstanding** | Change concurrency, batch size, and refresh intervals, or wait for decisive results | Delay, versions, committed resources, and complementarity |
| **Marginal gains decline before requirements are met** | Change the operation, inputs, supervision, or solver | Location of the limiting factor and full value of feasible alternatives |

Changes can be local. Selecting objects and opportunities belongs here. Changes in source capabilities, supervision, learning targets, or auxiliary tasks belong in the corresponding chapters, using existing findings where they apply.

### 15.6 Make an actionable adoption decision

Adopt a fixed rule and quotas or an iterative arrangement with update and stopping conditions. Basic coverage, targeted investment, and exploration may serve different purposes within the same allocation. A decision may also change only one source or operation.

Explain the choice, scope, budget, timing, and findings that would change subsequent investment. If a consequential uncertainty remains, identify the smallest useful reference and which alternatives it would distinguish. If existing evidence suffices, settle the current decision.

## 16. Specify the allocation and its connections to other work

**What must the people carrying out the allocation know about who receives opportunities, why, when to adjust them, and which conditions to preserve?**

### 16.1 Match the specification to the decision

| Item | What to specify |
|---|---|
| **Target and priorities** | Population, capabilities, critical conditions, error costs, and established minimum requirements |
| **Unit of opportunity** | Object, segment, group, candidate pair, trajectory, state, scenario, or one training exposure |
| **Scope of choice** | Pool, sources, actions, states, inclusion conditions, and opportunities beyond current reach |
| **Available operations** | Collection, additional measurement, new labels, relabeling, verification, execution, retention, repetition, replay, and their products |
| **Provider and fidelity** | Applicable conditions, cost, and capacity for people, teachers, large language models (LLMs) or agents, tools, or environments |
| **Basis for selection** | Strata, scores, quality and coverage criteria, model, reference, and assumptions on which they depend |
| **Allocation** | Quotas, frequencies, source mixture, batch composition, order, and stages, each with an explicit unit |
| **Resources and timing** | Fixed and ongoing costs, compute, human effort, waiting, deadlines, and outstanding commitments |
| **Feedback and updates** | Which returns or learning changes trigger rescoring, expansion, revisits, a new operation, or reduced investment |
| **Stopping and reopening** | Decisions triggered by objectives, marginal value, constraints, deadlines, and changed conditions |
| **Evidence for adoption** | Competing options, comparisons already available, unresolved consequential questions, and evidence needed |
| **Records and versions** | Links among sources, candidate pools, requests, actions, returns, policies, teachers, scores, and actual use |

For a local question, specify only what changes or what someone needs to carry it out. Refer to existing decisions for other conditions. A full design brings these choices together into an executable allocation.

### 16.2 Retain records that explain the actual allocation

Record why an object or operation was eligible, the choices available at the time, the rule and version used, and what was planned, requested, returned, and used. Update the budget using incurred costs and committed resources.

When probabilities matter, identify the events distinguished in [Section 15.3](#153-preserve-the-selection-mechanism-and-independent-evidence-for-adoption). Describe stratification, sampling without replacement, repeated draws, and screening as implemented. Mark unknown probabilities as unknown and state what uses the records still support.

Interaction records should preserve original suggestions, actual actions, the controller, query and takeover times, recovery, and termination. For scenario revisits, record environment and policy versions. For generative feedback, preserve prompts and the relationships among generation, filtering, and comparisons. [Chapter V](supervision.md) supplies the interpretation of supervision.

Data preparation and modeling implement the necessary logging, storage, linkage, and sampling. Retain the information needed to explain this allocation and its subsequent use.

### 16.3 Document decisions that are complete and the conditions that could change them

Existing task requirements, sources, supervision, and evidence of gains may directly settle a quota, selection rule, or stage schedule. A local decision can be completed on that basis.

Reassess affected choices when requirements, data composition, model capability, source costs, teacher quality, feedback delays, or feasible operations change. Reuse records, references, and decisions that continue to apply.

A reader should be able to tell what new information or learning opportunity each resource buys, why that use is worthwhile now, how to check that it worked, and when the opportunity should move elsewhere.

## References

- Ash, J. T., Zhang, C., Krishnamurthy, A., Langford, J., & Agarwal, A. (2020). [Deep Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds](https://arxiv.org/abs/1906.03671). ICLR 2020. Preprint first posted in 2019.
- Baldridge, J., & Osborne, M. (2004). [Active Learning and the Total Cost of Annotation](https://aclanthology.org/W04-3202/). EMNLP 2004:9–16.
- Beygelzimer, A., Dasgupta, S., & Langford, J. (2009). [Importance Weighted Active Learning](https://icml.cc/Conferences/2009/papers/392.pdf). ICML 2009.
- Bickford Smith, F., Kirsch, A., Farquhar, S., Gal, Y., Foster, A., & Rainforth, T. (2023). [Prediction-Oriented Bayesian Active Learning](https://proceedings.mlr.press/v206/bickfordsmith23a.html). AISTATS, PMLR 206:7331–7348.
- Bloodgood, M., & Vijay-Shanker, K. (2009). [A Method for Stopping Active Learning Based on Stabilizing Predictions and the Need for User-Adjustable Stopping](https://aclanthology.org/W09-1107/). CoNLL:39–47.
- Buzzega, P., Boschini, M., Porrello, A., Abati, D., & Calderara, S. (2020). [Dark Experience for General Continual Learning: a Strong, Simple Baseline](https://proceedings.neurips.cc/paper_files/paper/2020/hash/b704ea2c39778f07c617f6b7ce480e9e-Abstract.html). NeurIPS 33.
- Cawley, G. C., & Talbot, N. L. C. (2010). [On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation](https://www.jmlr.org/papers/v11/cawley10a.html). Journal of Machine Learning Research, 11(70):2079–2107.
- Cazenavette, G., Wang, T., Torralba, A., Efros, A. A., & Zhu, J.-Y. (2022). [Dataset Distillation by Matching Training Trajectories](https://openaccess.thecvf.com/content/CVPR2022/html/Cazenavette_Dataset_Distillation_by_Matching_Training_Trajectories_CVPR_2022_paper.html). CVPR:10718–10727.
- Cohn, D. A., Ghahramani, Z., & Jordan, M. I. (1996). [Active Learning with Statistical Models](https://www.cs.cmu.edu/afs/cs/project/jair/pub/volume4/cohn96a-html/statmodels.html). Journal of Artificial Intelligence Research, 4:129–145. DOI:10.1613/jair.295.
- Conneau, A., Khandelwal, K., Goyal, N., Chaudhary, V., Wenzek, G., Guzmán, F., Grave, E., Ott, M., Zettlemoyer, L., & Stoyanov, V. (2020). [Unsupervised Cross-lingual Representation Learning at Scale](https://aclanthology.org/2020.acl-main.747/). ACL 2020:8440–8451. DOI:10.18653/v1/2020.acl-main.747.
- Dennis, M., Jaques, N., Vinitsky, E., Bayen, A., Russell, S. J., Critch, A., & Levine, S. (2020). [Emergent Complexity and Zero-shot Transfer via Unsupervised Environment Design](https://proceedings.neurips.cc/paper/2020/hash/985e9a46e10005356bbaf194249f6856-Abstract.html). NeurIPS 33.
- Fan, S., Pagliardini, M., & Jaggi, M. (2024). [DOGE: Domain Reweighting with Generalization Estimation](https://proceedings.mlr.press/v235/fan24e.html). ICML, PMLR 235:12895–12915.
- Farquhar, S., Gal, Y., & Rainforth, T. (2021). [On Statistical Bias In Active Learning: How and When to Fix It](https://oatml.cs.ox.ac.uk/publications/202101_Farquhar2021On.html). ICLR 2021. [Authors' manuscript](https://arxiv.org/abs/2101.11665).
- Florensa, C., Held, D., Geng, X., & Abbeel, P. (2018). [Automatic Goal Generation for Reinforcement Learning Agents](https://proceedings.mlr.press/v80/florensa18a.html). ICML, PMLR 80:1515–1528.
- Foster, A., Ivanova, D. R., Malik, I., & Rainforth, T. (2021). [Deep Adaptive Design: Amortizing Sequential Bayesian Experimental Design](https://proceedings.mlr.press/v139/foster21a.html). ICML, PMLR 139:3384–3395.
- Gal, Y., Islam, R., & Ghahramani, Z. (2017). [Deep Bayesian Active Learning with Image Data](https://proceedings.mlr.press/v70/gal17a.html). ICML, PMLR 70:1183–1192.
- Garivier, A., & Kaufmann, E. (2016). [Optimal Best Arm Identification with Fixed Confidence](https://proceedings.mlr.press/v49/garivier16a.html). COLT, PMLR 49:998–1027.
- Ghorbani, A., & Zou, J. (2019). [Data Shapley: Equitable Valuation of Data for Machine Learning](https://proceedings.mlr.press/v97/ghorbani19c.html). ICML, PMLR 97:2242–2251.
- Gupta, T., Madhavan, R., Zhang, X., Bansal, C., & Rajmohan, S. (2025). [AMPO: Active Multi Preference Optimization for Self-play Preference Selection](https://proceedings.mlr.press/v267/gupta25c.html). ICML, PMLR 267:21342–21368.
- Hong, Z.-W., et al. (2024). [Curiosity-driven Red-teaming for Large Language Models](https://proceedings.iclr.cc/paper_files/paper/2024/hash/56ed2bd15b66f709cd81cb1aaa0496b9-Abstract-Conference.html). ICLR 2024.
- Hoque, R., Balakrishna, A., Novoseller, E., Wilcox, A., Brown, D. S., & Goldberg, K. (2022). [ThriftyDAgger: Budget-Aware Novelty and Risk Gating for Interactive Imitation Learning](https://proceedings.mlr.press/v164/hoque22a.html). Proceedings of the 5th Conference on Robot Learning, PMLR 164:598–608. The conference took place in 2021. The proceedings appeared in 2022.
- Houlsby, N., Huszár, F., Ghahramani, Z., & Lengyel, M. (2011). [Bayesian Active Learning for Classification and Preference Learning](https://arxiv.org/abs/1112.5745). arXiv:1112.5745.
- Jiang, M., Grefenstette, E., & Rocktäschel, T. (2021). [Prioritized Level Replay](https://proceedings.mlr.press/v139/jiang21b.html). ICML, PMLR 139:4940–4950.
- Joulani, P., György, A., & Szepesvári, C. (2013). [Online Learning under Delayed Feedback](https://proceedings.mlr.press/v28/joulani13.html). ICML, PMLR 28(3):1453–1461.
- Katharopoulos, A., & Fleuret, F. (2018). [Not All Samples Are Created Equal: Deep Learning with Importance Sampling](https://proceedings.mlr.press/v80/katharopoulos18a.html). ICML, PMLR 80:2525–2534.
- Kazerouni, A., Ghavamzadeh, M., Abbasi-Yadkori, Y., & Van Roy, B. (2017). [Conservative Contextual Linear Bandits](https://proceedings.neurips.cc/paper/2017/hash/bdc4626aa1d1df8e14d80d345b2a442d-Abstract.html). NeurIPS 30.
- Kelly, M., Sidrane, C., Driggs-Campbell, K., & Kochenderfer, M. J. (2019). [HG-DAgger: Interactive Imitation Learning with Human Experts](https://ieeexplore.ieee.org/abstract/document/8793698). ICRA 2019. DOI:10.1109/ICRA.2019.8793698. [Authors' open manuscript](https://arxiv.org/abs/1810.02890).
- Killamsetty, K., Sivasubramanian, D., Ramakrishnan, G., De, A., & Iyer, R. (2021). [GRAD-MATCH: Gradient Matching based Data Subset Selection for Efficient Deep Model Training](https://proceedings.mlr.press/v139/killamsetty21a.html). ICML, PMLR 139:5464–5474.
- Kirsch, A., van Amersfoort, J., & Gal, Y. (2019). [BatchBALD: Efficient and Diverse Batch Acquisition for Deep Bayesian Active Learning](https://proceedings.neurips.cc/paper/2019/hash/95323660ed2124450caaac2c46b5ed90-Abstract.html). NeurIPS 32.
- Kumar, M. P., Packer, B., & Koller, D. (2010). [Self-Paced Learning for Latent Variable Models](https://proceedings.neurips.cc/paper_files/paper/2010/hash/e57c6b956a6521b28495f2886ca0977a-Abstract.html). NIPS 23.
- Lee, K., Smith, L. M., & Abbeel, P. (2021). [PEBBLE: Feedback-Efficient Interactive Reinforcement Learning via Relabeling Experience and Unsupervised Pre-training](https://proceedings.mlr.press/v139/lee21i.html). ICML, PMLR 139:6152–6163.
- Liu, Q., Zheng, X., Muennighoff, N., Zeng, G., Dou, L., Pang, T., Jiang, J., & Lin, M. (2025). [RegMix: Data Mixture as Regression for Language Model Pre-training](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5f67d864aae6115374fed7beddd119e0-Abstract-Conference.html). ICLR 2025. [Authors' conference manuscript](https://arxiv.org/abs/2407.01492v2).
- Mirzasoleiman, B., Bilmes, J., & Leskovec, J. (2020). [Coresets for Data-efficient Training of Machine Learning Models](https://proceedings.mlr.press/v119/mirzasoleiman20a.html). ICML, PMLR 119:6950–6960.
- Muennighoff, N., et al. (2023). [Scaling Data-Constrained Language Models](https://proceedings.neurips.cc/paper_files/paper/2023/hash/9d89448b63ce1e2e8dc7af72c984c196-Abstract-Conference.html). NeurIPS 36.
- Osband, I., Blundell, C., Pritzel, A., & Van Roy, B. (2016). [Deep Exploration via Bootstrapped DQN](https://proceedings.neurips.cc/paper/2016/hash/8d8818c8e140c64c743113f563cf750f-Abstract.html). NeurIPS 29.
- Paul, M., Ganguli, S., & Dziugaite, G. K. (2021). [Deep Learning on a Data Diet: Finding Important Examples Early in Training](https://proceedings.neurips.cc/paper_files/paper/2021/hash/ac56f8fe9eea3e4a365f29f0f1957c55-Abstract.html). NeurIPS 34.
- Ross, S., Gordon, G., & Bagnell, D. (2011). [A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning](https://proceedings.mlr.press/v15/ross11a.html). AISTATS, PMLR 15:627–635.
- Sagawa, S., Koh, P. W., Hashimoto, T. B., & Liang, P. (2020). [Distributionally Robust Neural Networks for Group Shifts: On the Importance of Regularization for Worst-Case Generalization](https://arxiv.org/abs/1911.08731v2). ICLR 2020. Authors' manuscript first posted in 2019.
- Schaul, T., Quan, J., Antonoglou, I., & Silver, D. (2016). [Prioritized Experience Replay](https://arxiv.org/abs/1511.05952v4). ICLR 2016. Preprint first posted in 2015. The cited version is v4, the 2016 conference manuscript.
- Sener, O., & Savarese, S. (2018). [Active Learning for Convolutional Neural Networks: A Core-Set Approach](https://arxiv.org/abs/1708.00489). ICLR 2018. Preprint first posted in 2017. Version 4 was released in 2018.
- Settles, B., & Craven, M. (2008). [An Analysis of Active Learning Strategies for Sequence Labeling Tasks](https://aclanthology.org/D08-1112/). EMNLP 2008:1070–1079.
- Sheng, V. S., Provost, F., & Ipeirotis, P. G. (2008). [Get Another Label? Improving Data Quality and Data Mining Using Multiple, Noisy Labelers](https://archive.nyu.edu/handle/2451/27818). KDD 2008:614–622. DOI:10.1145/1401890.1401965.
- Shrivastava, A., Gupta, A., & Girshick, R. (2016). [Training Region-Based Object Detectors With Online Hard Example Mining](https://openaccess.thecvf.com/content_cvpr_2016/html/Shrivastava_Training_Region-Based_Object_CVPR_2016_paper.html). CVPR:761–769.
- Su, H., et al. (2023). [Selective Annotation Makes Language Models Better Few-Shot Learners](https://arxiv.org/abs/2209.01975). ICLR 2023. Preprint first posted in 2022.
- Vinyals, O., et al. (2019). [Grandmaster level in StarCraft II using multi-agent reinforcement learning](https://www.nature.com/articles/s41586-019-1724-z). Nature, 575:350–354. DOI:10.1038/s41586-019-1724-z.
- Vitter, J. S. (1985). [Random Sampling with a Reservoir](https://doi.org/10.1145/3147.3165). ACM Transactions on Mathematical Software, 11(1):37–57.
- Wang, J. T., Yang, T., Zou, J., Kwon, Y., & Jia, R. (2024). [Rethinking Data Shapley for Data Selection Tasks: Misleads and Merits](https://proceedings.mlr.press/v235/wang24cg.html). ICML, PMLR 235:52033–52063.
- Wu, X., Dyer, E., & Neyshabur, B. (2021). [When Do Curricula Work?](https://research.google/pubs/when-do-curricula-work/). ICLR 2021. [Authors' preprint](https://arxiv.org/abs/2012.03107).
- Wu, Y., et al. (2025). [Self-Play Preference Optimization for Language Model Alignment](https://proceedings.iclr.cc/paper_files/paper/2025/hash/e48fa1c4f08fd1ae35d5df8352c3106d-Abstract-Conference.html). ICLR 2025. [Authors' open manuscript, v5](https://arxiv.org/html/2405.00675v5). Preprint first posted in 2024.
- Xia, M., Malladi, S., Gururangan, S., Arora, S., & Chen, D. (2024). [LESS: Selecting Influential Data for Targeted Instruction Tuning](https://proceedings.mlr.press/v235/xia24c.html). ICML, PMLR 235:54104–54132.
- Xie, S. M., et al. (2023). [DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining](https://proceedings.neurips.cc/paper_files/paper/2023/hash/dcba6be91359358c2355cd920da3fcbd-Abstract-Conference.html). NeurIPS 36.
- Yan, Y., Rosales, R., Fung, G., & Dy, J. G. (2011). [Active Learning from Crowds](https://icml.cc/2011/papers/596_icmlpaper.pdf). ICML 2011:1161–1168.
- Yoo, D., & Kweon, I. S. (2019). [Learning Loss for Active Learning](https://openaccess.thecvf.com/content_CVPR_2019/html/Yoo_Learning_Loss_for_Active_Learning_CVPR_2019_paper.html). CVPR 2019:93–102.
- Zhang, R., Li, Y., Ma, Y., Zhou, M., & Zou, L. (2023). [LLMaAA: Making Large Language Models as Active Annotators](https://aclanthology.org/2023.findings-emnlp.872/). Findings of EMNLP 2023:13088–13103. DOI:10.18653/v1/2023.findings-emnlp.872.
