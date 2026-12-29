# How to assess and revise adaptation

Chapter XV · [§§1–6](sharing.md) · [§§7–9](cold-start.md) · [§§10–13](adaptation.md) · §§14–16

## 14. Choose by first-use performance, adaptation gains, and full cost

**At which stages and for which entities and tasks do gains repay development, use, and maintenance? What scope does the evidence support?**

### 14.1 Compare first use, limited information, and continued use separately

Distinguish first prediction without target history, prediction with a small amount of support, and prediction after substantial feedback. One design can improve one stage while requiring extra time, data, or preparation in another. Compare the stages consequential to the current choice.

At first use distinguish a new request from a familiar entity, a new entity in a familiar source, a familiar entity in a new source, and a new task or combination. Different state and common capabilities apply. Define visibility at the first deadline. Include support labels, full unlabeled batches, or offline statistics only when available. Charge for waiting. Outcomes available only after delivery affect later stages.

### 14.2 Retain strong references with explicit information conditions

Choose a deployable shared or conditioned model, frozen features with a suitable head, established specialist, or ordinary task adaptation under the same requirements. [Chapter VIII](../models/families.md) selects concrete models. Compare recent evidence and existing implementations directly where sufficient.

Compare the added mechanism with a relevant alternative, such as context versus local fitting on the same evidence, simple adaptation of a pretrained model versus meta-learning, or periodic rebuilding and fixed or windowed state versus continual updating. Record target data, support counts, constraints, and deadlines. DomainBed emphasizes model-selection information and a strong empirical risk minimization reference ([Gulrajani & Lopez-Paz, 2021](https://arxiv.org/abs/2007.01434)). Validation design handles splits, tuning, and statistical comparison.

A deployment may legitimately obtain more measurements, support, or preparation time. Attribute its overall gain to that complete investment. To isolate the effect of the mechanism, also compare candidates with matched information.

### 14.3 Examine the adaptation curve and the time at which gains arrive

Track zero-support quality, gain from a little support, changes with accumulation, and effective feedback needed to qualify. Record reuse of the same observations separately from new evidence. Feedback arriving after an entity's service lifetime can still help other entities or a recurring task, but cannot improve that entity's completed requests.

Measure fluctuations, time to recovery, and behavior after failed updates. A fully adapted result alone omits setup and intermediate degradation. A first-step result alone can miss reusable long-term gains. Weight stages by actual service and feedback frequency.

### 14.4 Weight entities and tasks according to the delivery objective

Averages per request, entity, source, and task serve different objectives. Frequent entities can dominate request averages while important small sources may need individual thresholds. Use established project weights and constraints. Show which groups gain or lose from sharing, especially sparse tasks, new entities, and unseen combinations. For specialists, check whether local gains cost other tasks access to required capabilities.

Interpret aggregate and conditional results alongside independent group counts, repeated records within one source, and coverage of any new task family. Variation among a few entities has a different evidential basis from consistent performance across many.

### 14.5 Identify which old capabilities must survive adaptation

Distinguish old tasks still used, currently absent conditions likely to return, and targets superseded by new rules. Retain capabilities matching current responsibility. Compare current gains, changes to other valid tasks, and the cost of restoration when old conditions recur.

A common backbone, private module, replay, update constraint, or restorable version serves different retention goals. Identify whether each goal requires raw records, local parameters, statistics, shared capability, or material sufficient to rebuild. More state increases storage and compatibility work. Use the lifecycle in [Section 13](adaptation.md#13-define-the-scope-reuse-and-reset-of-adaptation-state).

### 14.6 Count complete development and operating costs

| Cost category | Work to include | Conditions affecting the choice |
|---|---|---|
| Common capability | Aligning data, joint or meta-training, task grouping, and comparison | Number of users or tasks and reuse of existing artifacts |
| New entity or task setup | Acquiring, organizing, encoding support, fitting, and initialization | First deadline, support arrival, and advance preparation |
| Each prediction | Inputs from history or demonstrations, state loading, inference, and updates | Context size, ordering, concurrency, and latency |
| Holding state | Local parameters, prototypes, statistics, memory, optimizer, and versions | Active entity count, use frequency, residency, and loading |
| Continuing updates | Linking feedback, repeated fitting, retention, and restoration | Feedback rate, drift rate, and recurrence |
| Version changes | Checking adapters, re-encoding, rebuilding state, and revalidation | Frequency of base or interface updates and compatibility |
| Operational failures | Incomplete updates, inaccessible state, delays, and fallback | Backup capability, recovery deadline, and deliverable output |

Few trainable parameters can reduce parameter and optimizer storage, yet gradients may pass through much of the network and require intermediate activations. Measure compute, memory, and latency for the implementation. Fixed-parameter support also incurs retrieval, encoding, and context processing.

Count actual residency and loading. For a roughly seven-billion-parameter model with 32 layers, hidden dimension 4,096, and rank-16 low-rank adaptation (LoRA) on two square attention projections in every layer, one entity requires $32\times2\times16\times(4096+4096)=8{,}388{,}608$ parameters, or 16 mebibytes (MiB) at 16 bits each. Ten thousand such adapters require about 156 gibibytes (GiB), more than ten times the approximately 13 GiB of 16-bit base weights. These figures cover weights alone. Residency, paging, loading on demand, or sharing group modules can dominate cost. [Chapter XIII, Section 13.2](../inference/cost.md#132-use-valid-reuse-to-estimate-break-even-volume) accounts for reuse and invalidation.

### 14.7 Limit adoption to the evidence

State gain, information conditions, supported entities, support count, deadline, and state rules. Adopt for a supported source, task family, or evidence range and retain an effective shared or established route elsewhere. Apply required quality, acceptable degradations, and resource limits. Address uncertainty about support quality, feedback mechanisms, or compatibility before expanding scope.

If the reference meets requirements and the extra gain does not repay the investment, close the choice. Otherwise identify the relationship most worth changing, such as sharing depth, specialized component, support input, update scope, or persistence.

## 15. Revise sharing and adaptation in response to findings

**What limitation explains the observed result, what finding would change the route, and which evidence or specialist work can establish it?**

### 15.1 Locate the source of differences under sharing

| Finding | Next check | Revision to compare |
|---|---|---|
| Overall improvement but sustained losses for some tasks | Conflicting targets, comparable data, capacity, and weights | Reallocate data or capacity, adjust objectives, condition, specialize, or regroup |
| Good known-entity performance and weak newcomers | Dependence on identity memory, transferable attributes, and available fields | Shared cold start, attributes, support as input, or local adaptation after feedback |
| Same input pattern has different outcomes by source | Labels, units, permissions, and underlying mechanism | Align definitions, condition on source, use local mappings, or separate models |
| Source discriminability falls but target quality declines | Removed target information, changed classes or conditional relationships | Retain useful variation, narrow alignment, condition, or partially share |
| Known conditions work separately but a new combination fails | Coverage, composition interface, modules, and interactions | Extend combination evidence, change sharing, or model necessary interactions |

Use error analysis and data audit to distinguish inputs, target, coverage, and sharing. Correct faulty identity joins or inconsistent fields before adding specialization. For negative transfer, compare the specific conflicting capabilities and the changes made by shared features, private outputs, grouping, loss adjustments, or separate models. [Chapter XI](../system/learning.md) handles objectives and modeling specialists implement fitting.

### 15.2 Inspect support and its consumer when demonstrations yield little gain

| Finding | Next check | Revision to compare |
|---|---|---|
| First-answer route needs labels that have not arrived | Label availability, initial attributes, and current capability | Establish an independent first-answer route and delay labeled adaptation until possible |
| Large variation after adding examples | Label mapping, representativeness, misleading near neighbors, order, and context limits | Reorganize support, align format, or change the consumer |
| Support supplies useful evidence but known errors persist | Consumer can interpret the interface and express the needed output | Revise representation or task interface, adapt head, module, or necessary parameters |
| A few examples help but more history harms | Staleness and mixed sources or targets | Retain time and conditions, use a window, reweight, or separate state |
| Meta-learning helps historical tasks but little on new tasks | Task families, support size, label semantics, and adaptation steps | Change episodes, narrow scope, or combine a stronger existing model with adaptation |

[Chapter XII](../inference/retrieval.md) handles example retrieval and organization, [Chapter V](../data/supervision.md) the meaning of labels and teacher outputs, and Chapters [IV](../data/observations.md) and [VI](../data/allocation.md) additional acquisition and allocation. This chapter chooses input conditioning, local state, or parameter updates to consume support.

### 15.3 Check what an update changed when the proxy improves but delivery does not

| Finding | Next check | Revision to compare |
|---|---|---|
| Proxy improves but true quality holds steady or deteriorates | Proxy relationship, error reinforcement, direction and scope of update | Change supervision, narrow updates, retain source capability, or stop adaptation |
| Batch adaptation works but streaming deployment declines | Batch visibility, statistical estimates, class mix, and order | Match streaming conditions, retain stable statistics, or use authorized batches |
| Support fit is good but later within-task quality unstable | Effective sample, noise, adjustable parameters, support–query distribution | Rebuild support, strengthen sharing, reduce flexibility, or condition on inputs |
| Target inputs change but labels remain unknown | Supported invariances and identifiable changes | Apply a supported update or collect outcomes to distinguish changes |
| Quality improves but first-use or per-call cost exceeds limits | Advance preparation, reusable state, and avoidable computation | Adapt earlier, retain state, narrow updated parts, or transfer to cheaper capability |

Implement updates that fit the operating conditions. Refer adaptation effort and reuse to [Chapter XIII](../inference/reuse.md) and authorized returns for still-inadequate requests to [Chapter XIV](routing.md).

### 15.4 Diagnose continuing-use problems through state and feedback

| Finding | Next check | Revision to compare |
|---|---|---|
| An entity update unintentionally affects others | Shared weights or statistics, or wrong local owner | Isolate changes, justify the common update, or correct ownership |
| Recent cases improve while returning conditions deteriorate | Validity, identifiability, and recurrence of older conditions | Retain or restore modules, replay, constrain updates, or restore a qualified start |
| Feedback arrives but cannot be used correctly | Links among request, entity, version, action, and label | Repair the feedback interface, use identifiable cases, or change update stage |
| Selective feedback drives adaptation off course | Observable outcomes and effect of existing policy | Rebuild supervision for the observation mechanism or expand authorized coverage |
| Old state behaves erratically after a base upgrade | Feature, adapter, normalization, and output compatibility | Re-encode, refit, migrate justified state, or restore a valid start |
| Frequent resets and long persistence both perform poorly | Level of change and differing lifetimes across state types | Define separate expiry and reset rules for temporary and persistent state |

Inspect what state contains, when updates take effect, and whether feedback matches historical predictions. Correct record linkage or state implementation before changing the continual-learning method.

### 15.5 Target each revision to an identified limitation

Several distinct candidates can be compared, each aimed at a specific bottleneck. Preserve an informative condition, share input representations where interpretation transfers, choose a support consumer for new examples, or adjust state and learning constraints to retain old abilities.

Changes to goals, permitted information, feedback collection, or authorized action belong with task definition. [Chapter XVI](../interaction/history.md) designs interaction for seeking support, requesting labels, or taking actions that affect outcomes. Deliver supported local decisions and interfaces now. For unresolved choices, specify the missing observation, its provider, and the alternatives it would distinguish.

## 16. Deliver the sharing boundary, adaptation procedure, and state agreement

**What specification will let model builders, input preparation, and validation implement each first-use and subsequent delivery condition?**

### 16.1 Specify who shares what and who retains what

| Deliverable | Information required |
|---|---|
| Coverage unit | Entities, sources, tasks, relationships, and recognition of known and new units |
| Output meaning | Target, labels, prediction time, permitted inputs, and constraints |
| Common capability | Shared representation, parameters, head, initialization, prior, adaptation rule, or other artifact |
| Specialized parts | Conditions, local parameters, output interfaces, statistics, support sets, or memory |
| Grounds for sharing | Transferable information or mechanism and differences to preserve |
| Unknown conditions | Start for missing identity, new entities, sources, tasks, and combinations |
| Independent scope | Separate targets or mechanisms and reusable assets retained |
| Data organization | Centralized or distributed data, permitted exchanges, and shared versus local learning |

The specification may cover the whole system or a single component. For a local change, describe only the affected component and its dependencies. Identify how its inputs, outputs, and state connect to the whole procedure.

### 16.2 Specify adaptation in actual temporal order

| Stage | Decision to record |
|---|---|
| Before a task arrives | How shared capability, specialist modules, and precomputation are obtained |
| Before the first answer | Which attributes, history, unlabeled inputs, and labeled support have arrived |
| At prediction start | Version and state, and whether the start is shared or previously local |
| Within the request | Whether information enters as input or updates designated parts first, required time, and usable result |
| After the answer | Which changes now take effect and which later predictions they affect |
| On feedback arrival | Link to the original event and outcome, what updates, and which common capabilities remain fixed |
| At task completion or change | What is retained, rebuilt, transferred, reset, or retired |

Specify visibility and order separately for batch, individual, and streaming modes. Use labels and state only after the time from which they may affect the computation.

### 16.3 Give a first choice, conditional alternatives, and adoption evidence

State conditions, sharing structure, adaptation mechanism, first-use evidence, source of gains, supported task or entity family, support, deadline, and state rules. Link alternatives to material conditions. Use an established route for late support, open a specialist for stable differences and sufficient feedback, compare advance adaptation for frequent tasks with expensive contexts, or narrow sharing for conflicting tasks.

A proposal needs a plausible mechanism, executable conditions, and an unresolved comparison. Adoption needs actual quality, retention, and full cost under the intended conditions. Modeling, training, and validation specialists develop the selected route.

### 16.4 List implementation interfaces and dependencies

Define identity, conditions, descriptions, support, label maps, timestamps, and availability in the input interface. Define event linkage, outcome, arrival, and action history where responses depend on past decisions in the feedback interface. Define owner, version, initialization, read/write scope, and invalidation in the state interface.

Record provenance, target interface, and compatibility for reused models, representations, or modules. When a teacher, language model, or agent organizes support, interprets feedback, or creates tasks, identify the evidence it supplies and the outputs that have been verified. Chapters [V](../data/supervision.md) and [VII](../data/pretext.md) handle construction. Specify valid behavior when adaptation is unfinished, state unavailable, or quality inadequate, such as direct prediction, a valid base version, accepted local state, or authorized referral under Chapters [XIII](../inference/reuse.md)–[XIV](routing.md).

### 16.5 Close the decision with questions whose answers can change it

Identify the entity, time, and consequence of each remaining question. Does the source identify itself before the first prediction? When do support labels arrive? Does a frozen representation retain the required distinction? Does local adaptation harm still-required tasks? Which states survive a backbone upgrade? State the existing evidence, how additional evidence can be obtained, and how different findings change the design. Settle supported parts and concentrate remaining work on consequential gaps.

The completed design identifies whom common capabilities serve, where necessary differences are represented, what supports the first answer, how new information changes later results, which predictions each state may affect, when to retain or reset it, and what quality and cost evidence warrants adoption.

## References

### 1. Shared capabilities, sharing boundaries, and differences across sources

- Ben-David, S., Blitzer, J., Crammer, K., Kulesza, A., Pereira, F., & Vaughan, J. W. (2010). [A theory of learning from different domains](https://link.springer.com/article/10.1007/s10994-009-5152-4). Machine Learning 79:151–175.
- Caruana, R. (1997). [Multitask Learning](https://doi.org/10.1023/A:1007379606734). Machine Learning, 28, 41–75.
- Evgeniou, T., & Pontil, M. (2004). [Regularized multi-task learning](https://doi.org/10.1145/1014052.1014067). KDD 2004, 109–117.
- Ganin, Y., Ustinova, E., Ajakan, H., Germain, P., Larochelle, H., Laviolette, F., Marchand, M., & Lempitsky, V. (2016). [Domain-Adversarial Training of Neural Networks](https://jmlr.org/papers/v17/15-239.html). Journal of Machine Learning Research 17(59):1–35.
- Gelman, A. (2006). [Multilevel (Hierarchical) Modeling: What It Can and Cannot Do](https://www.tandfonline.com/doi/abs/10.1198/004017005000000661). Technometrics, 48(3), 432–435.
- Gulrajani, I., & Lopez-Paz, D. (2021). [In Search of Lost Domain Generalization](https://arxiv.org/abs/2007.01434). ICLR 2021.
- Koh, P. W., Sagawa, S., Marklund, H., Xie, S. M., Zhang, M., Balsubramani, A., Hu, W., Yasunaga, M., Phillips, R. L., Gao, I., Lee, T., David, E., Stavness, I., Guo, W., Earnshaw, B., Haque, I., Beery, S. M., Leskovec, J., Kundaje, A., Pierson, E., Levine, S., Finn, C., & Liang, P. (2021). [WILDS: A Benchmark of in-the-Wild Distribution Shifts](https://proceedings.mlr.press/v139/koh21a.html). ICML 2021, PMLR 139:5637–5664.
- Sagawa, S., Koh, P. W., Hashimoto, T. B., & Liang, P. (2020). [Distributionally Robust Neural Networks for Group Shifts: On the Importance of Regularization for Worst-Case Generalization](https://arxiv.org/abs/1911.08731). ICLR 2020.
- Zhao, H., Tachet des Combes, R., Zhang, K., & Gordon, G. J. (2019). [On Learning Invariant Representations for Domain Adaptation](https://proceedings.mlr.press/v97/zhao19a.html). ICML 2019, PMLR 97:7523–7532.

### 2. Conditioning, partial sharing, and collaboration on distributed records

- Bousmalis, K., Trigeorgis, G., Silberman, N., Krishnan, D., & Erhan, D. (2016). [Domain Separation Networks](https://proceedings.neurips.cc/paper/2016/hash/45fbc6d3e05ebd93369ce542e8f2322d-Abstract.html). Advances in Neural Information Processing Systems 29.
- Collins, L., Hassani, H., Mokhtari, A., & Shakkottai, S. (2021). [Exploiting Shared Representations for Personalized Federated Learning](https://proceedings.mlr.press/v139/collins21a.html). ICML 2021, PMLR 139:2089–2099.
- Houlsby, N., Giurgiu, A., Jastrzebski, S., Morrone, B., de Laroussilhe, Q., Gesmundo, A., Attariyan, M., & Gelly, S. (2019). [Parameter-Efficient Transfer Learning for NLP](https://proceedings.mlr.press/v97/houlsby19a.html). ICML 2019, PMLR 97:2790–2799.
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). [LoRA: Low-Rank Adaptation of Large Language Models](https://www.microsoft.com/en-us/research/publication/lora-low-rank-adaptation-of-large-language-models/). ICLR 2022.
- Ma, J., Zhao, Z., Yi, X., Chen, J., Hong, L., & Chi, E. H. (2018). [Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts](https://research.google/pubs/modeling-task-relationships-in-multi-task-learning-with-multi-gate-mixture-of-experts/). KDD 2018.
- McMahan, B., Moore, E., Ramage, D., Hampson, S., & Agüera y Arcas, B. (2017). [Communication-Efficient Learning of Deep Networks from Decentralized Data](https://proceedings.mlr.press/v54/mcmahan17a.html). AISTATS 2017, PMLR 54:1273–1282.
- Misra, I., Shrivastava, A., Gupta, A., & Hebert, M. (2016). [Cross-stitch Networks for Multi-task Learning](https://arxiv.org/abs/1604.03539). CVPR 2016. DOI 10.1109/CVPR.2016.433.
- Perez, E., Strub, F., de Vries, H., Dumoulin, V., & Courville, A. (2018). [FiLM: Visual Reasoning with a General Conditioning Layer](https://aaai.org/papers/11671-film-visual-reasoning-with-a-general-conditioning-layer/). AAAI 2018, 3942–3951.
- Pfeiffer, J., Vulić, I., Gurevych, I., & Ruder, S. (2020). [MAD-X: An Adapter-Based Framework for Multi-Task Cross-Lingual Transfer](https://aclanthology.org/2020.emnlp-main.617/). EMNLP 2020, 7654–7673.
- Standley, T., Zamir, A., Chen, D., Guibas, L., Malik, J., & Savarese, S. (2020). [Which Tasks Should Be Learned Together in Multi-task Learning?](https://proceedings.mlr.press/v119/standley20a.html). ICML 2020, PMLR 119:9120–9132.

### 3. Existing capabilities, in-context learning, and history-based personalization

- Agarwal, R., Singh, A., Zhang, L., Bohnet, B., Rosias, L., Chan, S., Zhang, B., Anand, A., Abbas, Z., Nova, A., Co-Reyes, J. D., Chu, E., Behbahani, F., Faust, A., & Larochelle, H. (2024). [Many-Shot In-Context Learning](https://proceedings.neurips.cc/paper_files/paper/2024/hash/8cb564df771e9eacbfe9d72bd46a24a9-Abstract-Conference.html). Advances in Neural Information Processing Systems 37.
- Brown, T. B., Mann, B., Ryder, N., Subbiah, M., Kaplan, J., Dhariwal, P., Neelakantan, A., Shyam, P., Sastry, G., Askell, A., Agarwal, S., Herbert-Voss, A., Krueger, G., Henighan, T., Child, R., Ramesh, A., Ziegler, D. M., Wu, J., Winter, C., Hesse, C., Chen, M., Sigler, E., Litwin, M., Gray, S., Chess, B., Clark, J., Berner, C., McCandlish, S., Radford, A., Sutskever, I., & Amodei, D. (2020). [Language Models are Few-Shot Learners](https://proceedings.nips.cc/paper/2020/hash/1457c0d6bfcb4967418bfb8ac142f64a-Abstract.html). Advances in Neural Information Processing Systems 33.
- Lu, Y., Bartolo, M., Moore, A., Riedel, S., & Stenetorp, P. (2022). [Fantastically Ordered Prompts and Where to Find Them: Overcoming Few-Shot Prompt Order Sensitivity](https://aclanthology.org/2022.acl-long.556/). ACL 2022, Long Papers:8086–8098.
- Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., & Sutskever, I. (2021). [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html). ICML 2021, PMLR 139:8748–8763.
- Salemi, A., Mysore, S., Bendersky, M., & Zamani, H. (2024). [LaMP: When Large Language Models Meet Personalization](https://aclanthology.org/2024.acl-long.399/). ACL 2024, Long Papers:7370–7392.
- Wei, J., Bosma, M., Zhao, V., Guu, K., Yu, A. W., Lester, B., Du, N., Dai, A. M., & Le, Q. V. (2022). [Finetuned Language Models are Zero-Shot Learners](https://research.google/pubs/finetuned-language-models-are-zero-shot-learners/). ICLR 2022.

### 4. Support-set prediction and meta-learning

- Chen, Y., Liu, Z., Xu, H., Darrell, T., & Wang, X. (2021). [Meta-Baseline: Exploring Simple Meta-Learning for Few-Shot Learning](https://openaccess.thecvf.com/content/ICCV2021/html/Chen_Meta-Baseline_Exploring_Simple_Meta-Learning_for_Few-Shot_Learning_ICCV_2021_paper.html). ICCV 2021:9062–9071.
- Finn, C., Abbeel, P., & Levine, S. (2017). [Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks](https://proceedings.mlr.press/v70/finn17a.html). ICML 2017, PMLR 70:1126–1135.
- Garnelo, M., Rosenbaum, D., Maddison, C. J., Ramalho, T., Saxton, D., Shanahan, M., Teh, Y. W., Rezende, D. J., & Eslami, S. M. A. (2018). [Conditional Neural Processes](https://proceedings.mlr.press/v80/garnelo18a.html). ICML 2018, PMLR 80:1704–1713.
- Hollmann, N., Müller, S., Purucker, L., Krishnakumar, A., Körfer, M., Hoo, S. B., Schirrmeister, R. T., & Hutter, F. (2025). [Accurate predictions on small data with a tabular foundation model](https://www.nature.com/articles/s41586-024-08328-6). Nature 637:319–326.
- Lee, K., Maji, S., Ravichandran, A., & Soatto, S. (2019). [Meta-Learning with Differentiable Convex Optimization](https://openaccess.thecvf.com/content_CVPR_2019/html/Lee_Meta-Learning_With_Differentiable_Convex_Optimization_CVPR_2019_paper.html). CVPR 2019.
- Min, S., Lewis, M., Zettlemoyer, L., & Hajishirzi, H. (2022). [MetaICL: Learning to Learn In Context](https://aclanthology.org/2022.naacl-main.201/). NAACL 2022:2791–2809.
- Raghu, A., Raghu, M., Bengio, S., & Vinyals, O. (2020). [Rapid Learning or Feature Reuse? Towards Understanding the Effectiveness of MAML](https://iclr.cc/virtual_2020/poster_rkgMkCEtPB.html). ICLR 2020.
- Snell, J., Swersky, K., & Zemel, R. (2017). [Prototypical Networks for Few-shot Learning](https://papers.nips.cc/paper/2017/hash/cb8da6767461f2812ae4290eac7cbc42-Abstract.html). Advances in Neural Information Processing Systems 30.
- Triantafillou, E., Zhu, T., Dumoulin, V., Lamblin, P., Evci, U., Xu, K., Goroshin, R., Gelada, C., Swersky, K., Manzagol, P.-A., & Larochelle, H. (2020). [Meta-Dataset: A Dataset of Datasets for Learning to Learn from Few Examples](https://openreview.net/forum?id=rkgAGAVKPr). ICLR 2020.

### 5. Target-data updates and test-time adaptation

- Akyürek, E., Damani, M., Zweiger, A., Qiu, L., Guo, H., Pari, J., Kim, Y., & Andreas, J. (2025). [The Surprising Effectiveness of Test-Time Training for Few-Shot Learning](https://proceedings.mlr.press/v267/akyurek25a.html). ICML 2025, PMLR 267:942–963.
- Gururangan, S., Marasović, A., Swayamdipta, S., Lo, K., Beltagy, I., Downey, D., & Smith, N. A. (2020). [Don’t Stop Pretraining: Adapt Language Models to Domains and Tasks](https://aclanthology.org/2020.acl-main.740/). ACL 2020:8342–8360.
- Hu, J., Zhang, Z., Chen, G., Wen, X., Shuai, C., Luo, W., Xiao, B., Li, Y., & Tan, M. (2025). [Test-Time Learning for Large Language Models](https://proceedings.mlr.press/v267/hu25z.html). ICML 2025, PMLR 267:24823–24849.
- Liang, J., Hu, D., & Feng, J. (2020). [Do We Really Need to Access the Source Data? Source Hypothesis Transfer for Unsupervised Domain Adaptation](https://proceedings.mlr.press/v119/liang20a.html). ICML 2020, PMLR 119:6028–6039.
- Lipton, Z., Wang, Y.-X., & Smola, A. (2018). [Detecting and Correcting for Label Shift with Black Box Predictors](https://proceedings.mlr.press/v80/lipton18a.html). ICML 2018, PMLR 80:3122–3130.
- Niu, S., Wu, J., Zhang, Y., Chen, Y., Zheng, S., Zhao, P., & Tan, M. (2022). [Efficient Test-Time Model Adaptation without Forgetting](https://proceedings.mlr.press/v162/niu22a.html). ICML 2022, PMLR 162:16888–16905.
- Sun, Y., Wang, X., Liu, Z., Miller, J., Efros, A. A., & Hardt, M. (2020). [Test-Time Training with Self-Supervision for Generalization under Distribution Shifts](https://proceedings.mlr.press/v119/sun20b.html). ICML 2020, PMLR 119:9229–9248.
- Wang, D., Shelhamer, E., Liu, S., Olshausen, B., & Darrell, T. (2021). [Tent: Fully Test-Time Adaptation by Entropy Minimization](https://openreview.net/forum?id=uXl3bZLkr3c). ICLR 2021.
- Wang, Q., Fink, O., Van Gool, L., & Dai, D. (2022). [Continual Test-Time Domain Adaptation](https://openaccess.thecvf.com/content/CVPR2022/html/Wang_Continual_Test-Time_Domain_Adaptation_CVPR_2022_paper.html). CVPR 2022:7201–7211.
- Zhang, M., Levine, S., & Finn, C. (2022). [MEMO: Test Time Robustness via Adaptation and Augmentation](https://proceedings.neurips.cc/paper_files/paper/2022/hash/fc28053a08f59fccb48b11f2e31e81c7-Abstract-Conference.html). Advances in Neural Information Processing Systems 35.
- Zhao, H., Liu, Y., Alahi, A., & Lin, T. (2023). [On Pitfalls of Test-Time Adaptation](https://proceedings.mlr.press/v202/zhao23d.html). ICML 2023, PMLR 202:42058–42080.

### 6. Delayed feedback, continual learning, and retention

- Bifet, A., & Gavaldà, R. (2007). [Learning from Time-Changing Data with Adaptive Windowing](https://doi.org/10.1137/1.9781611972771.42). Proceedings of the 2007 SIAM International Conference on Data Mining:443–448.
- Buzzega, P., Boschini, M., Porrello, A., Abati, D., & Calderara, S. (2020). [Dark Experience for General Continual Learning: a Strong, Simple Baseline](https://proceedings.neurips.cc/paper_files/paper/2020/hash/b704ea2c39778f07c617f6b7ce480e9e-Abstract.html). Advances in Neural Information Processing Systems 33.
- Joulani, P., György, A., & Szepesvári, C. (2013). [Online Learning under Delayed Feedback](https://proceedings.mlr.press/v28/joulani13.html). ICML 2013, PMLR 28(3):1453–1461.
- Kirkpatrick, J., Pascanu, R., Rabinowitz, N., Veness, J., Desjardins, G., Rusu, A. A., Milan, K., Quan, J., Ramalho, T., Grabska-Barwinska, A., Hassabis, D., Clopath, C., Kumaran, D., & Hadsell, R. (2017). [Overcoming catastrophic forgetting in neural networks](https://doi.org/10.1073/pnas.1611835114). Proceedings of the National Academy of Sciences 114(13):3521–3526.
- Mallya, A., & Lazebnik, S. (2018). [PackNet: Adding Multiple Tasks to a Single Network by Iterative Pruning](https://openaccess.thecvf.com/content_cvpr_2018/html/Mallya_PackNet_Adding_Multiple_CVPR_2018_paper.html). CVPR 2018:7765–7773.
