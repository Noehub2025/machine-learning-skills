# How to combine, compare and acquire data

Chapter IV · [§§1–6](observations.md) · [§§7–11](sources.md) · §§12–15

## 12. Combine sources and measurement qualities into an acquisition plan

**What does each source contribute, and what evidence of correspondence or calibration is needed to use the sources together?**

### 12.1 Define the role of each source before combining records

A source may add examples, cover target conditions, supply an input or a high-quality reference, or support an auxiliary training task. Sources can contribute at different stages. Some require record linkage. Others can be used separately during learning, input acquisition, or construction of the final result.

| Combination | When it is useful | What the choice entails |
|---|---|---|
| Broad-coverage source and target-environment reference | The original source is rich, but differences in the target setting remain uncertain. | Retain the benefit of scale while allowing for the cost of target references, compatibility checks, and adaptation. |
| Inexpensive coarse measurements and a few high-quality measurements | Both measure the same quantity and precise measurements are expensive. | Extend coverage and calibrate the coarse measurements. Obtain paired data and check whether the discrepancy remains stable. |
| Routine collection and targeted collection | Routine records cover ordinary conditions, and important gaps can be addressed deliberately. | Cover both common and difficult conditions. Preserve the distinction between collection frequency and frequency in the target population. |
| Real observations and simulated or generated material | Construction can add relevant variation and real references are available. | Reduce acquisition cost while assessing differences in mechanism and the range of conditions to which results transfer. |
| Deployment inputs and additional training information | The additional information is difficult to acquire for every prediction but can be linked to deployment inputs during training. | Enrich the evidence available for learning. Assess the resulting capability with the inputs actually available at deployment. |
| A stable core of observations and optional follow-up measurements | Additional information has concentrated value and can be returned in time on request. | Control average cost. Specify how to request the measurement and how to deliver a result if it is missing. |

Compare the additional work a combination can accomplish with the cost of connecting and maintaining its sources. Sources that share an upstream input or a systematic error may contribute less independent evidence than their number suggests.

### 12.2 Obtain overlap for the comparison the project needs

To estimate differences in scale, bias, delay, or dependence on operating conditions, obtain measurements of the same objects, at comparable times, or under shared conditions. Define the overlap by the discrepancy the comparison must resolve. Pairs drawn only from easy-to-measure objects support conclusions about those objects. Comparisons across devices, stages, or intensities require overlap across the relevant variation.

Sources can contribute independently to training or supply background information without record-level correspondence. If the proposed use requires a fine-grained mapping, correction, or cross-modal alignment, establish whether pairs are available. Where they are unavailable, state which assumptions and evidence could support the mapping.

### 12.3 Align meanings and retain differences that affect use

Establish common definitions of objects, variables, time, outcome windows, and quality indicators. Data preparation can reconcile convertible units and definitions. Retain source and environment identifiers where conditions genuinely differ.

Within the same field, distinguish measured values, proxies, imputations, simulations, and teacher estimates. Distinguish high-quality references from low-cost approximations as well. A source indicator available during training may be unavailable for a new object. Specify how the deployed system constructs its input with the information available then.

### 12.4 Match fallback arrangements to source availability

A source with limited coverage, slow updates, or intermittent availability can supplement the primary source where it is available. Consistently valuable information that can be obtained reliably may warrant routine collection. If quality depends on a single source, compare the cost of maintaining it with the cost of establishing a substitute.

A fallback must preserve distinctions essential to the task or support delivery at a quality level the task permits. A matching field name alone gives little evidence that the replacement measures the same quantity or serves the same purpose.

Start with a sustainable combination. [Chapter VI](allocation.md) addresses allocation across sources. Runtime design addresses requests for individual cases. Evaluate the benefit of combining sources in the complete solution.

### 12.5 Use each acquisition stage to resolve a specific uncertainty

A trial connection can establish meaning, interface behavior, and availability. Paired measurements can establish quality and incremental information. A target-environment pilot can test transfer. Continued collection can establish how quickly observations become stale and what maintenance they require. Reuse existing findings and choose the next stage according to the uncertainty most likely to change the decision. Before expanding collection, identify the finding that supports continuation, modification, or stopping.

## 13. Compare cost and availability over the period of use

**Does the task benefit justify the work of establishing, using, and maintaining the new observations?**

### 13.1 Express cost per usable observation

A nominal record contributes only if the project can access it, reconcile its meaning, link it to the right object and time, and obtain sufficient quality. Estimate the usable fraction for the intended purpose using the successive conditional rates in [§7.11](sources.md#711-compare-usable-yield-after-retrieval-extraction-and-linkage). Check where losses concentrate. Keep generation yield, measurement success, linkage rate, and outcome maturity visible individually. A large source may yield few usable observations in the target conditions.

Choose a cost unit that answers the design question. It may be one usable object, one reliable measurement, a complete process history, coverage of one required condition, or the total cost of achieving a specified quality of delivery.

### 13.2 Include acquisition, use, and maintenance

| Stage | Work to include |
|---|---|
| Establishing the source | Interfaces, instruments, scenario assets, simulator development, data access, and operational setup |
| Continued acquisition | Measurements, execution, tool calls, generation compute, external requests, and time spent waiting for outcomes |
| Making observations usable | Checking definitions, linkage, synchronization, calibration, verification, retries, and rework |
| Learning and deployment | Data access, model use and updates, per-request latency, communication, and energy |
| Maintenance | Version management, upstream changes, quality drift, update frequency, fallback sources, and interface changes |

When sources already include labels or evaluations, verify their meaning and acquisition cost. Bring any cost of reconstructing supervision from [Chapter V](supervision.md) into the comparison. Data dependencies, upstream changes, and feedback loops can create continuing maintenance costs after initial integration ([Sculley et al., 2015](https://research.google/pubs/hidden-technical-debt-in-machine-learning-systems/)).

### 13.3 Balance freshness, waiting time, and update frequency

A stable attribute may be acquired early and cached. A rapidly changing state needs timely observation. An outcome may require time to mature. Match source updates to how long a value remains useful, when the model is updated, and when an answer is due. More frequent updates improve freshness only to the extent that new observations become available, and add collection, calibration, processing, and usage costs.

Keep observation age, source version, and late-arrival information. Historical records can remain useful for stable relationships, recurring patterns, and rare conditions even when too old to describe the current state.

### 13.4 Establish availability under actual operating conditions

A laboratory measurement, a final archived record, an occasional successful response, and a production source that consistently meets a deadline support different uses. Check availability for the actual population, request volume, deadline, and access conditions. Specify how required devices, staff, external interfaces, or system connections will be available within project permissions and resources.

If a new observation requires changing an agreed constraint, identify the added capability and its expected benefit. Retain a deliverable alternative under the current constraints so that the proposed change can be evaluated.

### 13.5 Decide on further investment from its marginal benefit

A source may fill important gaps at first and subsequently add mostly similar observations. Compare the expected contribution of the next stage at the current scale with the incremental cost of learning and maintenance. If marginal benefit has declined, consider better coverage, better measurements, better use of existing information, or another source. When quality already meets the delivery requirement, record what future change would justify reopening the decision.

## 14. Use evidence to select, expand, or change an acquisition approach

**Which findings support a choice, which uncertainties warrant further work, and how would the findings change acquisition?**

### 14.1 Match the evidence to the proposed improvement

For each candidate, identify how it could improve the result and which conditions that explanation requires.

- **Information discovery.** Establish what the search found, which previously inaccessible content becomes usable, and whether the acquisition method improves coverage or cost.
- **More examples.** Check whether additional usable observations still improve performance under the conditions of interest.
- **Broader coverage.** Verify that the condition occurs in the target population and that the source covers it. Assess how performance changes under that condition.
- **Additional information.** Estimate the contribution beyond existing observations and check deployment availability.
- **Better measurement.** Identify the original error, determine what the new measurement corrects, and assess the effect on delivery.
- **Designed experiments.** Identify the comparisons the design makes possible, verify which actions were executed, and establish what feedback became observable.
- **Simulation and generation.** Assess added variation, applicability to real conditions, and the benefit to the complete system.

### 14.2 Resolve the uncertainty most likely to change the choice

The decisive evidence might be confirmation that a field is available, a few paired observations to assess incremental information, target-environment data to assess transfer, or actual execution to establish feedback and latency.

Early exploration can ask narrower questions. Where can the information be found? Can one complete record be acquired? Which relevant details survive model-assisted extraction? Can an agent complete the required queries and joins? A modest search or trial can identify candidates. A specific proposed use then determines which uncertainty deserves further work.

Weigh the opportunities an investigation could uncover, the explanations it could distinguish, the investment it could change, and its own cost. Searching for a source, testing an interface, examining model-assisted extractions, checking an original record, obtaining a few high-quality measurements, or reanalyzing an existing result may suffice. [Section 2.6](observations.md#26-establish-conditions-of-use-through-exploration-and-trial-acquisition) describes these options. Here the decision concerns the evidence required. Allocation and validation design determine how many observations to obtain, which objects to select first, and how to compare results.

### 14.3 Preserve common conditions and operational constraints in comparisons

When testing a new field, check changes in sample composition, complete-case selection, and measurement time. When comparing source sizes, identify changes in model or compute. Compare simulated and real sources under conditions relevant to delivery. In multimodal comparisons, use models capable of exploiting the inputs each proposal supplies.

Alongside quality, assess acquisition success, latency, failure conditions, and ongoing cost. Choose controls and strata that distinguish the competing explanations. Give validation designers the identities of original events, shared upstream sources, generators, and source overlaps used in data construction. These dependencies affect splitting and interpretation.

### 14.4 Use richer observations to estimate what might be achievable

More complete or precise observations on a subset can reveal information the present inputs omit. Compare the deployable baseline, a reference system that receives the richer observations, and the system that receives the proposed practical measurements.

The reference result shows what was achieved for its inputs, model, and sample. Deployment requires a timely, reliable acquisition method with sufficient coverage. Where richer measurements will serve only training, calibration, or verification, assess their pairing requirements, cost, and effect on the deployed result.

If the richer reference helps substantially but the practical measurement helps little, examine precision, synchronization, availability, and the interface through which the model uses it. If several plausible models gain little, use coverage and measurement evidence to decide whether to invest further, improve how the model uses the observations, or revise the learning objective.

### 14.5 Translate findings into changes the project can compare

| Finding | Change to consider | Evidence to obtain or reuse |
|---|---|---|
| Newly discovered material contains relevant attributes, histories, or context. | Connect the original records, extract the required content, or use it first as a reference for information value. | Sample records, object and time correspondence, target coverage, and intended use |
| A large language model converts previously difficult material into usable records or descriptions. | Extend the source coverage. Compare fixed parsers, specialized models, general models, and combinations. | Correspondence to the original material, retention of essential content, review cost, and incremental task value |
| An agent extends acquisition coverage but adds requests and waiting time. | Automate recurring steps deterministically, prefetch offline, or reserve adaptive acquisition for selected cases. | End-to-end yield, acquisition paths and failures, measured latency, and full cost |
| New records mainly repeat existing objects and conditions. | Broaden the objects, settings, or sources sampled. Compare that option with the value of repeats for precision, random variation, or process dynamics. | Record lineage, condition coverage, and task-specific learning curves |
| Most errors occur in states the available fields cannot distinguish. | Add a relevant variable, history, or measurement, or compare finer observations. | Original records, paired references, and time of availability |
| A new modality adds little. | Improve pairing, quality, coverage, or model use. Compare routine combination with use under particular conditions. | Comparisons on the same objects, missingness mechanism, model capability, and full cost |
| An external source benefits only the few objects that are easy to match. | Improve linkage evidence, broaden target coverage, replace the source, or change the unit at which its information is used. | Unmatched objects, reference measurements of quality, and source inclusion rules |
| Recent outcomes are incomplete, but a long wait leaves data behind a changing environment. | Backfill as outcomes arrive, add outcome sources, or improve process records. | Delays and reasons observation ended, target horizon, and rate of environmental change |
| Historical logs omit important actions or subsequent states. | Record how actions were selected and add permitted interactions or controlled comparisons. | Actions represented, selection mechanism, and feedback window |
| Repeated measurements retain a common bias. | Calibrate, change the method, or acquire an independent reference. | Stable reference quantities, shared errors, devices, and batch conditions |
| Simulation consistently departs from reality under important conditions. | Change the observation interface, parameters, mechanism, or range of use. | Matched real observations, location of discrepancy, and task consequences |
| Generation yields many outputs but little additional coverage. | Change seeds, generation conditions, or construction method, or add a real source. | Lineage, rejection reasons, combinations of conditions, and target performance |
| A new source has clear value but unreliable deployment availability. | Change routine and on-demand acquisition, add a fallback, or restrict the source to training. | Actual availability, deadlines, failure conditions, and corresponding cost |
| A different use of existing data already meets the requirement. | Retain current observations and proceed with the corresponding modeling or data-organization design. | Existing comparisons sufficient to support adoption |

A finding can justify a local change. Recheck the conditions affected by a change in measurement, source, timing, or acquisition mechanism.

### 14.6 Calibrate the decision to the evidence

The evidence may support adopting a source, adopting it under specified conditions, or acquiring a reference that can distinguish the options. Record a proposed mechanism without direct empirical support as a hypothesis and state which outcome would favor continuing, changing, or stopping. For decisions already supported, state what to adopt. Acquisition design can conclude once the observation and source choices are ready to implement, compare, or hand over to learning and validation design.

## 15. Specify the observations and hand off the decisions that follow

### 15.1 Prepare an observation specification that someone can act on

| Item | Decision to record |
|---|---|
| Task contribution | Capability, loss, or operating condition the change should improve |
| Observation | Object, variable, state, process, outcome, granularity, and required correspondence |
| Sources and acquisition | How existing records, web material, model knowledge, tool responses, new measurements, experiments, simulation, or generation contribute and how each will be obtained |
| Use and timing | What is available as a deployment input, provides outcome evidence, supports training or reference measurements, or explains the observation process |
| Coverage | Objects, environments, actions, and times served, and where evidence remains limited |
| Reliability | Evidence for the quality of reading, extraction, estimation, measurement, linkage, simulation, or generation, and how to preserve original sources, missingness, failures, and versions |
| Acquisition and use costs | Resources for setup, collection, processing, learning, deployment, and maintenance |
| Choice and alternatives | Why to adopt the current approach and which alternatives or combinations remain worth considering |
| Decision status | What has been decided, what unknown could change the choice, and where to obtain the relevant evidence |

Match the detail to the scope of the decision. For newly discovered options, retain actual sample records or responses, the proposed use, and the next uncertainty that could change adoption. State the acquisition arrangements for adopted sources and the reason to continue searching, piloting, or comparing the remaining candidates.

### 15.2 Hand off evidence, acquisition opportunities, and training resources separately

**[Chapter V](supervision.md) needs the observations and their meaning.** Carry forward the correspondence between objects and outcomes, time windows, sources of judgment, action selection, partial feedback, measurement limits, delay, and generation process. Distinguish outcomes reported on the web, observed tool returns, and answers or evaluations supplied by a model or agent. That provenance determines how they can support supervision, preferences, rewards, or other feedback.

**[Chapter VI](allocation.md) needs the available acquisition opportunities, costs, and purposes.** Identify sources, observable conditions, measurement operations, search and query options, model or agent calls, and experimental or generative capabilities. Include quality, latency, and the distinctions that currently matter most. [Chapter VI](allocation.md) uses this information to set quotas and priorities, choose the order of acquisition, and decide which cases or states should receive feedback.

**[Chapter VII](pretext.md) needs the material for additional learning and its correspondence with the primary task.** Include unlabeled records, related tasks, paired observations, training-only measurements, expert or solver information, and the inputs retained at deployment. These determine how auxiliary learning could develop a capability the primary task requires.

Compatible examples that already meet the primary task definition can go directly into modeling. If information must be acquired at request time, pass on the source interface, content available, timing, cost, and failure conditions. When returning a retrieved object would answer the request, use [Chapter II, §4](../formulation/candidates.md#4-retrieve-candidates-from-an-updatable-collection) to design candidate retrieval. When the object supplies evidence for a subsequent extraction, calculation, or synthesis, use [Chapter X, §6.1](../system/pipelines.md#61-identify-the-role-of-retrieved-material) to specify what the next component receives. If individual claims must be traceable to that evidence, [Chapter X, §6.6](../system/pipelines.md#66-preserve-support-for-claims-through-generation-and-integration) specifies how to preserve their support.

### 15.3 Record what would reopen the choice

A source may cease to operate or change its definitions. The deployment population, measurement policy, outcome delay, available interfaces, or capabilities of a model or tool may change. The marginal benefit of an existing source may also decline. Record the facts on which the present choice depends and the alternatives to compare if those facts change.

## References

- Ben-David, S., Blitzer, J., Crammer, K., Kulesza, A., Pereira, F., & Vaughan, J. W. (2010). [A Theory of Learning from Different Domains](https://link.springer.com/article/10.1007/s10994-009-5152-4). *Machine Learning*, 79, 151–175.
- Brinkmann, A., Shraga, R., & Bizer, C. (2025). [ExtractGPT: Exploring the Potential of Large Language Models for Product Attribute Value Extraction](https://link.springer.com/chapter/10.1007/978-3-031-78090-5_4). *Information Integration and Web Intelligence*, iiWAS 2024, LNCS 15342, 38–52. [Authors’ manuscript, version 5](https://arxiv.org/abs/2310.12537v5). The proceedings list 2025 as the publication year. The chapter first appeared online in 2024.
- Bruce, J. et al. (2024). [Genie: Generative Interactive Environments](https://proceedings.mlr.press/v235/bruce24a.html). ICML.
- Brynjarsdóttir, J., & O’Hagan, A. (2014). [Learning about Physical Parameters: The Importance of Model Discrepancy](https://www.tonyohagan.co.uk/academic/pdf/simmach.pdf). *Inverse Problems*, 30, 114007.
- Cafarella, M. J., Halevy, A., Wang, D. Z., Wu, E., & Zhang, Y. (2008). [WebTables: Exploring the Power of Tables on the Web](https://turing.cs.washington.edu/papers/webtables_vldb08.pdf). *Proceedings of the VLDB Endowment*, 1(1), 538–549.
- Chapelle, O. (2014). [Modeling Delayed Feedback in Display Advertising](https://doi.org/10.1145/2623330.2623634). KDD. [Full text](https://wnzhang.net/share/rtb-papers/delayed-feedback.pdf).
- Che, Z., Purushotham, S., Cho, K., Sontag, D., & Liu, Y. (2018). [Recurrent Neural Networks for Multivariate Time Series with Missing Values](https://www.nature.com/articles/s41598-018-24271-9). *Scientific Reports*, 8, 6085. [Authors’ preprint](https://arxiv.org/abs/1606.01865).
- Chebotar, Y. et al. (2019). [Closing the Sim-to-Real Loop: Adapting Simulation Randomization with Real World Experience](https://arxiv.org/abs/1810.05687). ICRA. The preprint first appeared in 2018.
- Chen, S., Dobriban, E., & Lee, J. (2020). [A Group-Theoretic Framework for Data Augmentation](https://proceedings.neurips.cc/paper_files/paper/2020/hash/f4573fc71c731d5c362f0d7860945b88-Abstract.html). NeurIPS.
- Fellegi, I. P., & Sunter, A. B. (1969). [A Theory for Record Linkage](https://doi.org/10.1080/01621459.1969.10501049). *Journal of the American Statistical Association*, 64(328), 1183–1210. [Reprint](https://nhis.ipums.org/nhis/resources/Fellegi69.pdf).
- Gadre, S. Y. et al. (2023). [DataComp: In Search of the Next Generation of Multimodal Datasets](https://proceedings.neurips.cc/paper_files/paper/2023/hash/56332d41d55ad7ad8024aac625881be7-Abstract-Datasets_and_Benchmarks.html). NeurIPS Datasets and Benchmarks.
- Greff, K. et al. (2022). [Kubric: A Scalable Dataset Generator](https://openaccess.thecvf.com/content/CVPR2022/html/Greff_Kubric_A_Scalable_Dataset_Generator_CVPR_2022_paper.html). CVPR.
- Harron, K. L. et al. (2017). [A Guide to Evaluating Linkage Quality for the Analysis of Linked Data](https://doi.org/10.1093/ije/dyx177). *International Journal of Epidemiology*, 46(5), 1699–1710. [Full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC5837697/).
- Hernán, M. A., & Robins, J. M. (2016). [Using Big Data to Emulate a Target Trial When a Randomized Trial Is Not Available](https://doi.org/10.1093/aje/kwv254). *American Journal of Epidemiology*, 183(8), 758–764. [Full text](https://dfcm.utoronto.ca/sites/default/files/inline-files/emulating_randomized_trials.pdf).
- Hestness, J. et al. (2017). [Deep Learning Scaling Is Predictable, Empirically](https://arxiv.org/abs/1712.00409). arXiv:1712.00409.
- Hoffmann, J. et al. (2022). [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556). arXiv:2203.15556. NeurIPS 2022. The title follows the authors’ preprint and conference paper.
- Janisch, J., Pevný, T., & Lisý, V. (2019). [Classification with Costly Features Using Deep Reinforcement Learning](https://ojs.aaai.org/index.php/AAAI/article/view/4287). AAAI. [Full text](https://cdn.aaai.org/ojs/4287/4287-13-7341-1-10-20190706.pdf).
- Joint Committee for Guides in Metrology (JCGM) (2008). [Evaluation of Measurement Data — Guide to the Expression of Uncertainty in Measurement](https://www.bipm.org/en/doi/10.59161/jcgm100-2008e). JCGM 100:2008. [Official full text](https://www.bipm.org/documents/20126/2071204/JCGM_100_2008_E.pdf).
- Koh, P. W. et al. (2021). [WILDS: A Benchmark of in-the-Wild Distribution Shifts](https://proceedings.mlr.press/v139/koh21a.html). ICML.
- Lakkaraju, H., Kleinberg, J., Leskovec, J., Ludwig, J., & Mullainathan, S. (2017). [The Selective Labels Problem: Evaluating Algorithmic Predictions in the Presence of Unobservables](https://doi.org/10.1145/3097983.3098066). KDD. [Authors’ full text](https://cs.stanford.edu/~jure/pubs/contraction-kdd17.pdf).
- Lee, K. et al. (2022). [Deduplicating Training Data Makes Language Models Better](https://aclanthology.org/2022.acl-long.577/). ACL.
- Li, L., Chu, W., Langford, J., & Wang, X. (2011). [Unbiased Offline Evaluation of Contextual-bandit-based News Article Recommendation Algorithms](https://arxiv.org/abs/1003.5956). WSDM. The preprint first appeared in 2010.
- Liang, P. P. et al. (2023). [Quantifying & Modeling Multimodal Interactions: An Information Decomposition Framework](https://arxiv.org/abs/2302.12247). NeurIPS.
- Ma, C., Tschiatschek, S., Palla, K., Hernández-Lobato, J. M., Nowozin, S., & Zhang, C. (2019). [EDDI: Efficient Dynamic Discovery of High-Value Information with Partial VAE](https://proceedings.mlr.press/v97/ma19c.html). ICML.
- McMahan, H. B., Moore, E., Ramage, D., Hampson, S., & Agüera y Arcas, B. (2017). [Communication-Efficient Learning of Deep Networks from Decentralized Data](https://proceedings.mlr.press/v54/mcmahan17a.html). AISTATS.
- Mitra, A. et al. (2024). [AgentInstruct: Toward Generative Teaching with Agentic Flows](https://arxiv.org/abs/2407.03502). arXiv:2407.03502.
- Muennighoff, N. et al. (2023). [Scaling Data-Constrained Language Models](https://papers.neurips.cc/paper_files/paper/2023/hash/9d89448b63ce1e2e8dc7af72c984c196-Abstract-Conference.html). NeurIPS.
- Narayan, A., Chami, I., Orr, L., & Ré, C. (2022). [Can Foundation Models Wrangle Your Data?](https://www.vldb.org/pvldb/vol16/p738-narayan.pdf). *Proceedings of the VLDB Endowment*, 16(4), 738–746.
- Peherstorfer, B., Willcox, K., & Gunzburger, M. (2016). [Optimal Model Management for Multifidelity Monte Carlo Estimation](https://doi.org/10.1137/15M1046472). *SIAM Journal on Scientific Computing*, 38(5), A3163–A3194.
- Petroni, F. et al. (2019). [Language Models as Knowledge Bases?](https://aclanthology.org/D19-1250/). EMNLP-IJCNLP, 2463–2473.
- Rubin, D. B. (1976). [Inference and Missing Data](https://doi.org/10.1093/biomet/63.3.581). *Biometrika*, 63(3), 581–592.
- Sculley, D. et al. (2015). [Hidden Technical Debt in Machine Learning Systems](https://research.google/pubs/hidden-technical-debt-in-machine-learning-systems/). NeurIPS.
- Shannon, C. E. (1949). [Communication in the Presence of Noise](https://doi.org/10.1109/JRPROC.1949.232969). *Proceedings of the IRE*, 37(1), 10–21. [Full text](https://fab.cba.mit.edu/classes/S62.12/docs/Shannon_noise.pdf).
- Shumailov, I., Shumaylov, Z., Zhao, Y., Papernot, N., Anderson, R., & Gal, Y. (2024). [AI Models Collapse When Trained on Recursively Generated Data](https://www.nature.com/articles/s41586-024-07566-y). *Nature*, 631, 755–759.
- Sugiyama, M., Krauledat, M., & Müller, K.-R. (2007). [Covariate Shift Adaptation by Importance Weighted Cross Validation](https://www.jmlr.org/papers/v8/sugiyama07a.html). *Journal of Machine Learning Research*, 8, 985–1005.
- Swaminathan, A., & Joachims, T. (2015). [Counterfactual Risk Minimization: Learning from Logged Bandit Feedback](https://proceedings.mlr.press/v37/swaminathan15.html). ICML.
- Tobin, J., Fong, R., Ray, A., Schneider, J., Zaremba, W., & Abbeel, P. (2017). [Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World](https://arxiv.org/abs/1703.06907). IROS.
- Trabucco, B., Doherty, K., Gurinas, M., & Salakhutdinov, R. (2024). [Effective Data Augmentation With Diffusion Models](https://openreview.net/forum?id=ZWzUA9zeAg). ICLR. [Authors’ full text](https://arxiv.org/html/2302.07944v3).
- Vapnik, V., & Izmailov, R. (2015). [Learning Using Privileged Information: Similarity Control and Knowledge Transfer](https://www.jmlr.org/papers/v16/vapnik15b.html). *Journal of Machine Learning Research*, 16, 2023–2049.
- Wang, W., Tran, D., & Feiszli, M. (2020). [What Makes Training Multi-Modal Classification Networks Hard?](https://openaccess.thecvf.com/content_CVPR_2020/html/Wang_What_Makes_Training_Multi-Modal_Classification_Networks_Hard_CVPR_2020_paper.html). CVPR. [Authors’ preprint](https://arxiv.org/abs/1905.12681).
- Wang, Y. et al. (2023). [Self-Instruct: Aligning Language Models with Self-Generated Instructions](https://aclanthology.org/2023.acl-long.754/). ACL.
- Xu, Y. et al. (2025). [AgentTrek: Agent Trajectory Synthesis via Guiding Replay with Web Tutorials](https://arxiv.org/abs/2412.09605). ICLR. The preprint first appeared in 2024.
- Yao, S. et al. (2023). [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629). ICLR. The preprint first appeared in 2022. Version 3 is the conference version.
