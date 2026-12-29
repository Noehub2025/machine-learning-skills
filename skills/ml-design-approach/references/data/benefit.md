# When transfer helps the primary task

Chapter VII · [§§1–6](pretext.md) · [§§7–12](transfer.md) · §§13–16

## 13. Match the auxiliary source to target conditions

**What can transfer across domains, tasks, languages, modalities, or time? What needs adaptation, and which target conditions must the design retain?**

### 13.1 Locate the difference between source and target

| Difference | Effect on auxiliary learning | Changes to compare |
|---|---|---|
| **Input expression or measurement differs** | The same useful regularity can take a different observable form | Adapt to the content, learn correspondence, condition explicitly, or share only part of the model |
| **Object coverage or class proportions differ** | Training emphasizes different regions, and predictive references can change in applicability | Retain target evidence and change where the objective applies. [Chapter VI](allocation.md) sets quotas |
| **Outcomes differ conditional on the same input** | Existing predictive relationships may require revision | Target supervision, conditioning, restricted sharing, or redesign of the task |
| **Output meanings, resolution, or tasks differ** | What can transfer and how the final judgment is made both change | Related-task transfer, coarse and fine objectives together, or a new primary-task readout |
| **Training and deployment information differ** | A teacher or auxiliary branch sees information the deployed actor lacks | Choose what can transfer and its training role using [Section 10](transfer.md#10-use-additional-information-during-training-to-help-the-deployed-model) |
| **Time, tool, or environment version differs** | Facts, interfaces, or action consequences can change | Update sources, reestablish correspondence, or retain runtime queries |

A shared domain name or similar language may suggest a candidate. Determine the actual meanings of variables, relationships between tasks, and reusable capabilities. When data facts are unclear, check those that could change the route first.

### 13.2 Compare domain-adaptive pretraining, task-adaptive pretraining, and related supervision

A generally capable model may encounter unfamiliar vocabulary, content, local structure, or measurement regularities in target records. Continued self-supervised learning on relevant data can precede primary-task adaptation.

Domain-adaptive pretraining uses data from the relevant domain. Task-adaptive pretraining uses unlabeled data associated with the task. They expose the model to different scopes of input conditions ([Gururangan et al., 2020](https://aclanthology.org/2020.acl-main.740/)). A labeled intermediate task offers another route, described in [Section 7](transfer.md#7-learn-shared-regularities-from-related-labels-and-tasks).

Continued learning may capture missing target regularities while altering existing capabilities and increasing adaptation cost. Compare direct primary-task adaptation, a fixed representation, and additional primary supervision. What to change first depends on whether the gap concerns understanding the input, judging the task, or obtaining information absent from the input.

### 13.3 Decide which domain conditions to retain and which to suppress

If domains differ only in measurement or presentation irrelevant to delivery, encourage the representation to depend less on those differences. Domain-adversarial training introduces a predictor trained to identify the domain, while the representation learns in the opposing direction to reduce domain discriminability and also learns the task objective ([Ganin et al., 2016](https://www.jmlr.org/papers/v17/15-239.html)).

Specify the domain information to suppress and how the model can retain task information. If the domain also affects outcomes, observation reliability, or output interpretation, retain a condition input, use domain-specific components, or align only part of the representation.

Making the domain difficult to classify and improving task predictions are separate objectives. Domain-classifier performance diagnoses alignment. Delivery under target conditions determines adoption.

### 13.4 Use target evidence to distinguish helpful alignment from information loss

Aligning marginal input or feature distributions can damage task information when class proportions or conditional relationships differ. [Zhao et al. (2019)](https://proceedings.mlr.press/v97/zhao19a.html) analyzed theoretical and empirical conflicts between invariant representations and target error under such shifts.

Check that a relationship means the same thing on each side and that corresponding objects play the same task role. A few reliable target labels, pairs, structural relationships, or mechanisms can help identify what to align and what variation to preserve explicitly.

When target evidence is scarce, record the transfer assumption and its scope. Compare limited sharing, conditional alignment, independent adaptation, or acquiring important target references. Source volume and distributional similarity can inform the comparison. Use relevant evidence to justify the method itself.

### 13.5 Decide when target data can be used

Target data may be available before modeling, after a batch of requests arrives, or progressively during operation. Identify which primary labels are available, which objects have already been used for auxiliary learning, and which updates are permissible before each answer.

Test-time training constructs a self-supervised task from test inputs and updates the model before prediction ([Sun et al., 2020](https://proceedings.mlr.press/v119/sun20b.html)). Training first establishes a shared path between auxiliary and primary tasks. At inference, update only permitted components. This requires permission to update, a meaningful objective, an adequate runtime budget, and a clear policy for retaining or restoring model state and limiting the scope of updates.

Decide here whether the auxiliary task offers a sound basis for adaptation. Runtime adaptation and deployment design determine update timing, state management, and validation of the operating procedure. Compare a fixed model, advance access to a target batch, and online updates under their actual conditions.

### 13.6 Evaluate the actual transfer interface

A linear predictor on fixed features, a more expressive predictor on those features, and updating some or all parameters from a transferred initialization can access different information at different costs. Evaluate the intended path. If needed, compare readouts to distinguish missing information from a limitation of the current interface.

For wide reuse, examine capabilities across the intended tasks. For one task, establish that its required distinctions are available. Compare using the labels, adaptation, and runtime budget actually allowed.

If the source task performs well but target use is weak, locate differences in task relationship, domain conditions, target resolution, or transfer interface. Change the part that could explain the result before deciding on more data or computation.

### 13.7 Limit maintenance to the scope of change

When a language, device, object type, tool version, or behavioral condition changes, identify which regularities still hold and which targets or correspondences require revision. Update a mapping, reference, or auxiliary target locally, or adapt the primary task again if needed.

Trace maintenance to the affected decision. A source change calls for checking supervision. A target change calls for checking shared information. A deployment input change calls for checking what can be learned. Continue using the capabilities that still apply.

## 14. Connect the capability to the primary task and handle conflict

**How will the primary task receive the learned capability, which parts should be shared or independent, and does conflict call for a new objective, transfer route, or training arrangement?**

### 14.1 Compare distinct transfer routes

| Transfer route | When to consider it | Main benefit | Costs and conditions |
|---|---|---|---|
| **Learn a representation, then freeze it for the primary task** | The representation preserves what matters and adaptation resources are limited | Independent choice of downstream model and easy reuse | Missing information requires revising pretraining or allowing updates |
| **Learn a related capability, then initialize the primary model with it** | A suitable starting point is needed and the target can guide adaptation | Broad scope for adjustment, with only the target model needed at deployment | Count adaptation, forgetting, and what limited labels can teach |
| **Use a related task as an intermediate stage** | A specific capability separates general pretraining from the target task | Develops the capability before switching to the primary task | The intermediate stage can alter other abilities. Compare the actual incremental gain |
| **Continue joint learning** | Several objectives keep supplying complementary constraints | Primary and auxiliary information shape shared components together | Assess capacity, objective relationships, and the costs of joint updates |
| **Share partially, group tasks, or freeze one side** | Some regularities are common or an existing component is worth preserving | Controls the balance of common and independent representations | Adds interfaces and components. Establish what each contributes |
| **Guide an independent student with a teacher** | A more capable solution can provide references the student can use | Converts higher training investment into a capability suited to deployment | Reference quality, input differences, and learnability determine the gain |
| **Use extra information for a training-time evaluator** | Extra state helps evaluate behavior while the actor uses less information | Improves the training signal using additional information | The evaluator must match the actor's policy and conditions, with extra training dependencies |
| **Supply a learned prediction explicitly at inference** | The prediction has a clear meaning that a downstream model or solver can use | Provides a clear connection reusable across model families | Adds inference, error propagation, and update dependencies. Design a required prediction as an intermediate quantity |

These routes can be combined. Explain why the connection is needed, then let the modeling method select the network, shared parameters, and training implementation.

### 14.2 Share the information that both tasks can use

A component shared across tasks or constrained by several objectives should preserve the distinctions the primary task needs and the useful regularities other objectives teach. Limit sharing when tasks share low-level measurement structure but differ in higher-level meaning, or when only some objects or conditions are compatible.

If an auxiliary objective compresses variation essential to the primary task, revise the objective or its resolution, or retain a separate component. If the information is compatible but capacity limits joint expression, compare the cost of more independently usable capacity, fewer tasks, or task groups.

Where one side already works reliably, freeze it and learn the correspondence or readout. Reopen the relevant component or change the route when its fixed interface omits a necessary distinction. Base changes on specific information or resource requirements.

For a teacher and an independent student, choose the reference and student interfaces separately. Their parameters can remain independent while outputs, features, or relationships provide the transfer connection.

### 14.3 Select task combinations using directional evidence

Task semantics can suggest what to share. Transfer experiments test whether an initialization helps. Joint training results show whether sharing pays off under the current conditions. Local updates can reveal help or interference at a particular point in training.

Task Affinity Grouping (TAG) accumulates evidence about how updating one task affects the losses of other tasks to select groups ([Fifty et al., 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/e77910ebb93b511588557806310f78f1-Abstract.html)). This direction matters, and the relationship can vary with model state, data, and stage. Confirm the grouping using primary-task outcomes and resources.

For many tasks, narrow the candidates using task relationships and local evidence, then compare the best-supported groups. The modeling method implements grouping. Specify what the combination should learn and which primary task it serves.

### 14.4 Give the primary task its intended priority

When several outputs are required deliverables, use the user's priorities to resolve tradeoffs. When extra objectives serve one primary task, use that task to decide sharing and adoption. Mean auxiliary scores, total loss, and changes across all tasks provide different diagnostic information.

Scale, noise, and density of auxiliary targets affect joint training. These describe how the objective is expressed and how updates behave. Delivery requirements determine task importance. State which capabilities take priority, where auxiliary learning may act, and which conditions require checks.

Explain why the primary task needs this priority and what result would justify changing it. [Chapter VI, Section 9.1](sampling.md#91-distinguish-target-weights-from-sampling-probabilities) distinguishes the intended contribution of each task from how often its examples are sampled for updates. The modeling method implements the loss weights, normalization, and optimizer settings.

### 14.5 Match the remedy to the source of conflict

| Conflict | Check first | Possible change |
|---|---|---|
| **The auxiliary objective rewards making objects alike when the primary task must distinguish them** | Target resolution, relationships, and compression | Revise the objective, preserve local or task-specific information, or restrict sharing |
| **References contradict each other or apply under different conditions** | Label meanings, time, source, and teacher conditions | Correct the evidence, make conditions explicit, or use references separately |
| **Useful information is compatible but the common representation is insufficient** | Capacity and the shared interface | Share partially, group tasks, change the interface, or compare greater capacity |
| **Joint updates interfere at the current stage** | Local update directions, scales, and noise | Coordinate updates, change the stage, or end auxiliary training that has served its purpose |
| **The source distribution interferes with target regularities** | Target conditions, label proportions, and assumptions behind sharing | Adapt to the target, condition explicitly, or restrict the source and scope |
| **Auxiliary training consumes resources without sufficient gain** | Full costs of building, training, adaptation, and maintenance | Reduce the auxiliary task, reuse existing capabilities, or invest more directly in the primary task |

Projecting Conflicting Gradients (PCGrad) coordinates conflicting multitask updates. Gradient-similarity methods that prioritize the primary task decide which auxiliary updates to use ([Yu et al., 2020](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html); [Du et al., 2018](https://arxiv.org/abs/1812.02224v2)). When the angle between two task gradients exceeds 90 degrees, PCGrad removes from $g_i$ the component opposing $g_j$ by projecting onto the plane perpendicular to $g_j$: $g_i\leftarrow g_i-\dfrac{g_i^{\top}g_j}{\lVert g_j\rVert^{2}}g_j$. For shared parameters, the binary rule in [Du et al. (2018)](https://arxiv.org/abs/1812.02224v2) includes an auxiliary gradient when its cosine similarity with the primary gradient is nonnegative. Their weighted rule uses the positive part of that similarity. These choices address local optimization. Conflicting semantics, loss of information, and deployment dependencies require remedies for their respective causes.

### 14.6 Decide when each objective or teacher has served its purpose

Some objectives provide an initial representation, some maintain a property throughout primary training, and others support later adaptation. A teacher can also have a stage-specific purpose. Explain why each stage still needs its objective or guidance before continuing it.

If early help becomes a later constraint, retain the capability and end the objective or teacher guidance, or narrow it to a local constraint. If primary-task adaptation repeatedly damages a required shared capability, compare retaining its objective, freezing a reliable component, and separating components.

The role of a stage belongs to transfer design. [Chapter VI](allocation.md) sets task order, mixture, use counts, and refresh intervals. A training-time evaluator, a teacher, and fixed features each connect differently and can retain their own designs.

### 14.7 Calculate benefit using the final interface

List the representations, parameters, intermediate predictions, tool outputs, or search evaluations the primary task ultimately uses, and name the component that produces each. Identify which training heads, teachers, extra modalities, and evaluators remain.

For a retained representation, include feature extraction and the downstream model. For an independent student, account for its actual operation. If an auxiliary process remains, count end-to-end latency, input dependencies, failure handling, and updates.

One objective or reference can have different value through different interfaces. Retain useful objectives, guidance, and acquired capabilities, remove unused branches, and record the specific changes that would warrant reconsideration.

## 15. Adopt, revise, or stop according to primary-task benefit

**Which objective, guidance, and transfer route does current evidence support? Which results call for a change, and when should resources move to a more valuable use?**

### 15.1 Distinguish evidence for the objective, objective performance, capability, and delivery

| Level | Question | Decision it informs |
|---|---|---|
| **Evidence for learning** | Do the labels, pairs, teachers, transformations, and mechanisms mean what the design claims? | Establishes the validity and scope of the objective |
| **Objective performance** | Can the system reconstruct, match, predict, fit the teacher, or satisfy the specified constraint? | Shows whether the objective is learnable and implemented successfully |
| **Capability diagnosis** | Does the representation, student, or transfer interface retain needed information in a form the primary task can access? | Locates problems in the representation, sharing, transfer, or downstream connection |
| **Delivery benefit** | What improves on the actual deployed path under required conditions and resources? | Supports adoption, restricted use, revision, or withdrawal |

If the training objective improves while delivery gains little, trace the evidence across these levels. A poor reference, reliance on irrelevant cues, an interface that fails to carry a capability, and a downstream model that cannot use available information each require a different change.

Select diagnostics for the question. A simple readout on a frozen representation can show whether specific information is easy to retrieve. Full adaptation tests usefulness when updates are allowed. Final evidence should reflect the interface intended for use. Validation determines the comparison and strength of its conclusions.

### 15.2 Make each comparison answer a question about the route

Retain at least one competitive primary-task solution as a reference. Depending on the decision, compare reusing an existing capability, adding an objective or guidance, changing the transfer route, or directly obtaining better primary supervision.

Compare complete designs to decide where to invest. Compare mechanisms to establish where a gain comes from. If additional data, teacher quality, capacity, training computation, and the objective all change, first decide whether the complete design merits investment. Investigate individual factors that could change subsequent choices.

Use the actual limiting resource, whether primary labels, teacher queries, pretraining computation, adaptation deadline, runtime latency, or maintenance cost. If an auxiliary route can use extra resources, identify the additional investment and benefit. Under a fixed project budget, compare feasible complete designs.

### 15.3 Keep evidence for adoption representative of real use

Account for dependencies among views of the same object, segments of a process, teacher-generated variants, and related task records in the comparison. Record which data selected an objective or teacher, constructed references, and tuned the configuration.

Use evaluation evidence that can expose errors shared by teacher and student. Agreement with the teacher measures transfer. Suitable real outcomes, independent judgments, execution checks, or confirmed mechanisms establish quality on the primary task. Use [Chapter V](supervision.md) to interpret these references and validation to design the comparison.

When future outcomes supply training labels, preserve correct timing of student inputs. Compare advance access to a target batch, test-time updating, continual learning, and fixed deployment using the information and sequence of operations actually permitted in each. The measured gain then corresponds to the intended mode of delivery.

### 15.4 Weigh capability gains against total cost

Acquisition, cleaning, pairing, generation, and verification before training can be substantial. Other major costs include additional forward passes, target computation, primary-task adaptation, and updates to models or teachers. An easily obtained auxiliary label still costs resources to process and learn from.

At inference, account for feature extraction, intermediate predictions, multistep procedures, tools, search, and the handling of failures. A teacher or branch removed before deployment can still incur initial construction and recurring maintenance costs. Assess reuse over the tasks and period it can credibly serve.

Primary-task benefit can mean higher quality, fewer labels, cheaper operation, faster adaptation, or a more reliable required property. Either lower resource use at the same quality or higher quality with fixed resources can justify adoption, depending on the project's objective.

### 15.5 Translate findings into specific design changes

| Finding | First change or comparison | Evidence that can resolve the choice |
|---|---|---|
| **The auxiliary task is solved quickly, but the required capability does not develop** | Check copying, templates, and construction artifacts. Change the context, target resolution, or information restriction | Data inspection, representation diagnostics, and primary-task comparison |
| **Reconstruction improves while the deployed representation remains weak** | Check the decoder and bypass paths. Change the retained interface, reconstruction target, or readout | Model connection diagnostics and validation of the actual downstream use |
| **Contrastive or consistency performance improves while essential detail declines** | Revise positive relations, transformations, and compression. Preserve local or view-specific information | Required distinctions, evidence for pairs, and errors by condition |
| **Representations become alike, or variation is confined to a few directions** | Examine objective collapse, variation in the data, and representational constraints before revising learning | Representation diagnostics, the objective mechanism, and its implementation |
| **Pairing works within the source but fails under changed conditions** | Check identity markers, time alignment, semantic resolution, and shared noise | Correspondence checks in the data audit and comparisons on target conditions |
| **Coarse auxiliary classification improves while fine-grained primary performance falls** | Preserve within-class differences and change sharing or auxiliary-label resolution | Label relationships, separability in the representation, and primary-task results |
| **A task helps as initialization but harms joint training** | Switch to stages or fixed features. Check capacity and persistent objective conflict | Separate transfer and joint-training results with their complete budgets |
| **Local update coordination improves without an eventual primary-task gain** | Revisit the objective's contribution, generalization, and resource consumption | Actual delivery references and learning-process diagnostics |
| **A stronger teacher produces a smaller student gain** | Compare learnability, reference resolution, student inputs, states, and capacity | Reference quality on target objects and independent student results using deployment inputs |
| **The student fits the teacher closely but delivers poor quality** | Examine primary-task value, bias, and shared errors. Change the teacher or what it supplies | True primary outcomes, independent judgments, or evidence of execution |
| **The model works with an extra modality or full state but poorly on deployment inputs** | Distinguish missing information from difficult extraction. Change the transfer content, retain uncertainty, or add a permitted input | Information by stage, conditional comparisons, and data audit |
| **Explanations and process outputs improve while direct answers do not** | Inspect explanation content and shared paths. Compare local supervision, direct labels, and retaining the process | Separate performance of the independent answer path and complete process |
| **The gain requires continued tool use or search** | Cost the complete system and compare targets an independent model can absorb | Runtime dependencies, quality, and latency records |
| **The model predicts the recorded future well but chooses actions poorly** | Check action conditioning, observable scope, and evidence about consequences. Predict decision-relevant quantities or obtain feedback | Trajectory and action-mechanism audit, plus decision outcomes |
| **Domains become harder to distinguish while target performance falls** | Retain relevant domain conditions, change what is aligned, or obtain target anchors | Relationships between labels and conditions, target comparisons, and transfer assumptions |
| **The mechanism residual is small but essential delivery requirements fail** | Check where the residual applies, boundary behavior, the mechanism's scope, and enforcement of hard constraints | Mechanism checks, solver diagnostics, and actual constraint checks |
| **Auxiliary learning helps early but later restricts the primary task** | Retain the acquired capability, end or narrow the objective, or change its role by stage | Primary-task response at each stage and cumulative resource records |
| **Mean benefit is positive while critical conditions consistently worsen** | Locate conflict between objectives, source differences, and the scope of sharing before adjusting coverage or quotas | Established task priorities and comparisons by condition |
| **The gain appears to come mainly from more data or computation** | Compare equivalent investments in primary supervision, existing models, and auxiliary objectives | Cost records and comparisons that distinguish the contributions of different investments |
| **Auxiliary gains persist but maintenance costs exceed their value** | Reduce the objective set, freeze an existing capability, or end ongoing auxiliary training | Actual frequency of use, update times, and maintenance effort |

These findings identify subsequent design decisions. When available evidence explains a local problem, make the adjustment. If an important unknown remains, direct it to the work that can obtain the necessary evidence.

### 15.6 Define the scope of adoption

Possible decisions include retaining a whole learning and transfer route, selected objectives or stages of guidance, a fixed representation, or an independent student. A decision can restrict eligible conditions or continue with primary supervision and existing capabilities.

Record the quality and resource benefits already supported, the input and task scope, and assumptions that remain. An interim conclusion can settle a local decision while identifying important evidence still missing.

Revisit the affected route when sources, primary-task meaning, deployment inputs, capacity budget, or tool conditions change. Assess a stronger teacher, more data, or a new method by its ability to improve the current deliverable.

## 16. Deliver the learning and transfer design to the people who will use it

**How can the design communicate what to learn, why to learn it, what to retain, and which result would change the choice of objective, guidance, or transfer route?**

### 16.1 Match the design record to the decision

| Item | What to record |
|---|---|
| **Primary task and capability gap** | Deliverable, target conditions, capability to improve, and resource limits |
| **Competing routes** | Feasible candidates using direct supervision, existing capabilities, additional objectives, or teacher guidance |
| **Objectives and role of guidance** | The specific purpose of direct guidance, a pretext task, auxiliary task, or constraint, and the distinctions, relationships, procedures, or training direction it should preserve |
| **Learning evidence and scope** | Meaning, source, and validity conditions of labels, content, pairs, teachers, mechanisms, or trajectories |
| **Training-time information** | What the primary model, teacher, auxiliary branch, and evaluator can each read, and when |
| **Transfer route** | How representations, initialization, training stages, sharing, distillation, or evaluation during training contribute to the primary task |
| **Shared and independent components** | Which regularities are common, which differences remain independently expressible, and how the primary and auxiliary tasks rank in importance |
| **Deployment path** | Retained components and inputs, training branches removed, and permitted runtime operations |
| **Unobserved information and uncertainty** | What the deployment inputs can support and any necessary new observations or conditional assumptions |
| **Resources and maintenance** | Construction, teacher, training, adaptation, operation, and update costs, together with the scope of reuse |
| **Adoption and revision** | Current evidence, unknowns to distinguish, conditions for retention or withdrawal, and corresponding follow-up work |
| **Versions and linked records** | Corresponding versions of data, task, teacher, tool, model, and adoption decision |

A local decision can reuse an existing record and add changed items and conditions needed for execution. A complete route connects all twelve items to the same primary task and operating configuration.

### 16.2 Keep records that explain the objective and what transfers

Record raw observations, constructed targets, teacher products, and the supervision actually used separately. Identify which guide the primary task, define another task, constrain learning, or participate in runtime inference. Definitions of corruption, masks, views, pairs, and relations allow a later reader to reconstruct what the model was trained to learn.

For a teacher, record source and version, accessible inputs, output space, actual answers or distributions obtained, generation conditions, and evidence of execution or verification. For a tool or process, link each step's visible history, response, state, and result.

For a representation or transfer, identify the extraction point, eligible inputs, retained components, and primary-task interface. The modeling design records implementation details. Retain enough here to explain and reconsider the choice.

### 16.3 Record completed local decisions and grounds for revision

A focused question can conclude with a selected objective or kind of guidance, a rejected route, a changed transfer interface, or a narrower scope of sharing. Record the input conditions, evidence, result, and remaining work for that decision.

Trace later feedback to the relevant choice. If the objective does not help, revise it. If information fails to reach the primary task, revise the connection. If costs outweigh gains, narrow what is retained. If the evidence changes, recheck the conditions under which it applies. Continue using the other supported parts.

The handoff should let the implementer answer four questions. **What else should the model learn, or whose guidance should it use? Why is that investment worthwhile? Where does the capability contribute to the result? What evidence would justify continuing or stopping?**

## References

- Agarwal, R., Vieillard, N., Zhou, Y., Stanczyk, P., Ramos, S., Geist, M., & Bachem, O. (2024). [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649v3). ICLR 2024. The link points to version 3 of the authors' conference paper.
- Andrew, G., Arora, R., Bilmes, J., & Livescu, K. (2013). [Deep Canonical Correlation Analysis](https://proceedings.mlr.press/v28/andrew13.html). ICML 2013, PMLR 28(3), 1247–1255.
- Anthony, T., Tian, Z., & Barber, D. (2017). [Thinking Fast and Slow with Deep Learning and Tree Search](https://papers.neurips.cc/paper_files/paper/2017/hash/d8e1344e27a5b08cdfd5d027d9b8d6de-Abstract.html). NIPS 30.
- Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., Rabbat, M., LeCun, Y., & Ballas, N. (2023). [Self-Supervised Learning From Images With a Joint-Embedding Predictive Architecture](https://openaccess.thecvf.com/content/CVPR2023/html/Assran_Self-Supervised_Learning_From_Images_With_a_Joint-Embedding_Predictive_Architecture_CVPR_2023_paper.html). CVPR 2023:15619–15629.
- Assran, M., et al. (2025). [V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/abs/2506.09985). arXiv:2506.09985, 2025.
- Baevski, A., Hsu, W.-N., Xu, Q., Babu, A., Gu, J., & Auli, M. (2022). [data2vec: A General Framework for Self-supervised Learning in Speech, Vision and Language](https://proceedings.mlr.press/v162/baevski22a.html). ICML, PMLR 162:1298–1312.
- Baisero, A., & Amato, C. (2022). [Unbiased Asymmetric Reinforcement Learning under Partial Observability](https://www.ifaamas.org/Proceedings/aamas2022/pdfs/p44.pdf). AAMAS:44–52.
- Bardes, A., Ponce, J., & LeCun, Y. (2022). [VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning](https://arxiv.org/abs/2105.04906v3). ICLR 2022.
- Caron, M., Misra, I., Mairal, J., Goyal, P., Bojanowski, P., & Joulin, A. (2020). [Unsupervised Learning of Visual Features by Contrasting Cluster Assignments](https://proceedings.neurips.cc/paper/2020/hash/70feb62b69f16e0238f741fab228fec2-Abstract.html). NeurIPS 33, 2020.
- Caruana, R. (1997). [Multitask Learning](https://doi.org/10.1023/A:1007379606734). Machine Learning, 28, 41–75.
- Chen, T., Kornblith, S., Norouzi, M., & Hinton, G. (2020). [A Simple Framework for Contrastive Learning of Visual Representations](https://proceedings.mlr.press/v119/chen20j.html). ICML, PMLR 119:1597–1607.
- Cho, J. H., & Hariharan, B. (2019). [On the Efficacy of Knowledge Distillation](https://openaccess.thecvf.com/content_ICCV_2019/html/Cho_On_the_Efficacy_of_Knowledge_Distillation_ICCV_2019_paper.html). ICCV 2019:4794–4802.
- Chuang, C.-Y., Robinson, J. W., Lin, Y.-C., Torralba, A., & Jegelka, S. (2020). [Debiased Contrastive Learning](https://proceedings.neurips.cc/paper/2020/hash/63c3ddcc7b23daa1e42dc41f9a44a873-Abstract.html). NeurIPS 33, 2020.
- Clark, K., Luong, M.-T., Le, Q. V., & Manning, C. D. (2020). [ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators](https://arxiv.org/abs/2003.10555). ICLR 2020.
- Conneau, A., & Lample, G. (2019). [Cross-lingual Language Model Pretraining](https://proceedings.neurips.cc/paper_files/paper/2019/hash/c04c19c2c2474dbf5f7ac4372c5b9af1-Abstract.html). NeurIPS 32, 2019.
- Du, Y., Czarnecki, W. M., Jayakumar, S. M., Farajtabar, M., Pascanu, R., & Lakshminarayanan, B. (2018). [Adapting Auxiliary Losses Using Gradient Similarity](https://arxiv.org/abs/1812.02224v2). arXiv:1812.02224. First released in 2018. The link points to the 2020 revision (version 2).
- Ericsson, L., Gouk, H., & Hospedales, T. M. (2022). [Why Do Self-Supervised Models Transfer? On the Impact of Invariance on Downstream Tasks](https://arxiv.org/abs/2111.11398). BMVC 2022, paper 509. The arXiv abstract page retains an earlier title containing “Investigating the Impact.” The authors' PDF uses the conference title.
- Fifty, C., Amid, E., Zhao, Z., Yu, T., Anil, R., & Finn, C. (2021). [Efficiently Identifying Task Groupings for Multi-Task Learning](https://proceedings.neurips.cc/paper_files/paper/2021/hash/e77910ebb93b511588557806310f78f1-Abstract.html). NeurIPS 34, 2021.
- Furlanello, T., Lipton, Z., Tschannen, M., Itti, L., & Anandkumar, A. (2018). [Born Again Neural Networks](https://proceedings.mlr.press/v80/furlanello18a.html). ICML, PMLR 80:1607–1616.
- Ganin, Y., Ustinova, E., Ajakan, H., Germain, P., Larochelle, H., Laviolette, F., Marchand, M., & Lempitsky, V. (2016). [Domain-Adversarial Training of Neural Networks](https://www.jmlr.org/papers/v17/15-239.html). JMLR 17(59), 1–35, 2016.
- Gelada, C., Kumar, S., Buckman, J., Nachum, O., & Bellemare, M. G. (2019). [DeepMDP: Learning Continuous Latent Space Models for Representation Learning](https://proceedings.mlr.press/v97/gelada19a.html). ICML, PMLR 97:2170–2179.
- Gidaris, S., Singh, P., & Komodakis, N. (2018). [Unsupervised Representation Learning by Predicting Image Rotations](https://arxiv.org/abs/1803.07728). ICLR 2018.
- Grill, J.-B., et al. (2020). [Bootstrap Your Own Latent - A New Approach to Self-Supervised Learning](https://proceedings.neurips.cc/paper/2020/hash/f3ada80d5c4ee70142b17b8192b2958e-Abstract.html). NeurIPS 33, 2020.
- Gupta, S., Hoffman, J., & Malik, J. (2016). [Cross Modal Distillation for Supervision Transfer](https://openaccess.thecvf.com/content_cvpr_2016/html/Gupta_Cross_Modal_Distillation_CVPR_2016_paper.html). CVPR 2016:2827–2836.
- Gururangan, S., Marasović, A., Swayamdipta, S., Lo, K., Beltagy, I., Downey, D., & Smith, N. A. (2020). [Don’t Stop Pretraining: Adapt Language Models to Domains and Tasks](https://aclanthology.org/2020.acl-main.740/). ACL 2020, 8342–8360.
- He, K., Chen, X., Xie, S., Li, Y., Dollár, P., & Girshick, R. (2022). [Masked Autoencoders Are Scalable Vision Learners](https://openaccess.thecvf.com/content/CVPR2022/html/He_Masked_Autoencoders_Are_Scalable_Vision_Learners_CVPR_2022_paper.html). CVPR 2022:16000–16009.
- He, K., Fan, H., Wu, Y., Xie, S., & Girshick, R. (2020). [Momentum Contrast for Unsupervised Visual Representation Learning](https://openaccess.thecvf.com/content_CVPR_2020/html/He_Momentum_Contrast_for_Unsupervised_Visual_Representation_Learning_CVPR_2020_paper.html). CVPR 2020:9729–9738.
- Hinton, G., Vinyals, O., & Dean, J. (2015). [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531). NIPS 2014 Deep Learning Workshop. Preprint released in 2015.
- Hsieh, C.-Y., Li, C.-L., Yeh, C.-K., Nakhost, H., Fujii, Y., Ratner, A., Krishna, R., Lee, C.-Y., & Pfister, T. (2023). [Distilling Step-by-Step! Outperforming Larger Language Models with Less Training Data and Smaller Model Sizes](https://aclanthology.org/2023.findings-acl.507/). Findings of ACL:8003–8017.
- Jaderberg, M., Mnih, V., Czarnecki, W. M., Schaul, T., Leibo, J. Z., Silver, D., & Kavukcuoglu, K. (2017). [Reinforcement Learning with Unsupervised Auxiliary Tasks](https://openreview.net/forum?id=SJ6yPD5xg). ICLR 2017. The [authors' preprint](https://arxiv.org/abs/1611.05397) first appeared in 2016.
- Khosla, P., Teterwak, P., Wang, C., Sarna, A., Tian, Y., Isola, P., Maschinot, A., Liu, C., & Krishnan, D. (2020). [Supervised Contrastive Learning](https://proceedings.neurips.cc/paper_files/paper/2020/hash/d89a66c7c80a29b1bdbab0f2a1a94af8-Abstract.html). NeurIPS 33, 2020.
- Krishnapriyan, A., Gholami, A., Zhe, S., Kirby, R., & Mahoney, M. W. (2021). [Characterizing possible failure modes in physics-informed neural networks](https://proceedings.neurips.cc/paper/2021/hash/df438e5206f31600e6ae4af72f2725f1-Abstract.html). NeurIPS 34.
- Locatello, F., Bauer, S., Lucic, M., Raetsch, G., Gelly, S., Schölkopf, B., & Bachem, O. (2019). [Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations](https://proceedings.mlr.press/v97/locatello19a.html). ICML, PMLR 97:4114–4124.
- Lopez-Paz, D., Bottou, L., Schölkopf, B., & Vapnik, V. (2016). [Unifying Distillation and Privileged Information](https://leon.bottou.org/publications/pdf/iclr-2016.pdf). ICLR 2016.
- Lowe, R., Wu, Y., Tamar, A., Harb, J., Abbeel, P., & Mordatch, I. (2017). [Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments](https://proceedings.neurips.cc/paper/2017/hash/68a9750337a418a86fe06c1991a1d64c-Abstract.html). NIPS 30.
- Moriakov, N., Adler, J., & Teuwen, J. (2020). [Kernel of CycleGAN as a principal homogeneous space](https://iclr.cc/virtual_2020/poster_B1eWOJHKvB.html). ICLR 2020.
- Ngiam, J., Khosla, A., Kim, M., Nam, J., Lee, H., & Ng, A. Y. (2011). [Multimodal Deep Learning](https://people.csail.mit.edu/khosla/papers/icml2011_ngiam.pdf). ICML 2011.
- Oliver, A., Odena, A., Raffel, C. A., Cubuk, E. D., & Goodfellow, I. (2018). [Realistic Evaluation of Deep Semi-Supervised Learning Algorithms](https://proceedings.neurips.cc/paper_files/paper/2018/hash/c1fea270c48e8079d8ddf7d06d26ab52-Abstract.html). NeurIPS 31.
- Oquab, M., et al. (2024). [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193v2). Transactions on Machine Learning Research, January 2024. The preprint first appeared in 2023.
- Park, W., Kim, D., Lu, Y., & Cho, M. (2019). [Relational Knowledge Distillation](https://openaccess.thecvf.com/content_CVPR_2019/html/Park_Relational_Knowledge_Distillation_CVPR_2019_paper.html). CVPR 2019:3967–3976.
- Pathak, D., Agrawal, P., Efros, A. A., & Darrell, T. (2017). [Curiosity-driven Exploration by Self-supervised Prediction](https://proceedings.mlr.press/v70/pathak17a.html). ICML, PMLR 70:2778–2787.
- Phang, J., Févry, T., & Bowman, S. R. (2018). [Sentence Encoders on STILTs: Supplementary Training on Intermediate Labeled-data Tasks](https://arxiv.org/abs/1811.01088). arXiv:1811.01088, 2018.
- Pinto, L., Andrychowicz, M., Welinder, P., Zaremba, W., & Abbeel, P. (2018). [Asymmetric Actor Critic for Image-Based Robot Learning](https://www.roboticsproceedings.org/rss14/p08.html). Robotics: Science and Systems XIV. DOI:10.15607/RSS.2018.XIV.008.
- Radford, A., Kim, J. W., et al. (2021). [Learning Transferable Visual Models From Natural Language Supervision](https://proceedings.mlr.press/v139/radford21a.html). ICML 2021, PMLR 139, 8748–8763.
- Raffel, C., Shazeer, N., Roberts, A., Lee, K., Narang, S., Matena, M., Zhou, Y., Li, W., & Liu, P. J. (2020). [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://www.jmlr.org/papers/v21/20-074.html). JMLR 21(140):1–67.
- Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). [Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations](https://doi.org/10.1016/j.jcp.2018.10.045). Journal of Computational Physics, 378:686–707.
- Robinson, J. W., Sun, L., Yu, K., Batmanghelich, K., Jegelka, S., & Sra, S. (2021). [Can contrastive learning avoid shortcut solutions?](https://proceedings.neurips.cc/paper/2021/hash/27934a1f19d678a1377c257b9a780e80-Abstract.html). NeurIPS 34, 2021.
- Romero, A., Ballas, N., Ebrahimi Kahou, S., Chassang, A., Gatta, C., & Bengio, Y. (2015). [FitNets: Hints for Thin Deep Nets](https://arxiv.org/abs/1412.6550v4). ICLR 2015. The link points to version 4 of the authors' conference paper.
- Rusu, A. A., et al. (2016). [Policy Distillation](https://arxiv.org/abs/1511.06295v2). ICLR 2016. The link points to version 2 of the preprint.
- Schick, T., et al. (2023). [Toolformer: Language Models Can Teach Themselves to Use Tools](https://proceedings.neurips.cc/paper/2023/hash/d842425e4bf79ba039352da0f658a906-Abstract-Conference.html). NeurIPS 36.
- Sohn, K., Berthelot, D., Carlini, N., Zhang, Z., Zhang, H., Raffel, C. A., Cubuk, E. D., Kurakin, A., & Li, C.-L. (2020). [FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence](https://proceedings.neurips.cc/paper/2020/hash/06964dce9addb1c5cb5d6e3d9838f733-Abstract.html). NeurIPS 33.
- Standley, T., Zamir, A., Chen, D., Guibas, L., Malik, J., & Savarese, S. (2020). [Which Tasks Should Be Learned Together in Multi-task Learning?](https://proceedings.mlr.press/v119/standley20a.html). ICML 2020, PMLR 119, 9120–9132.
- Sun, Y., Wang, X., Liu, Z., Miller, J., Efros, A. A., & Hardt, M. (2020). [Test-Time Training with Self-Supervision for Generalization under Distribution Shifts](https://proceedings.mlr.press/v119/sun20b.html). ICML, PMLR 119:9229–9248.
- Tang, L., Jia, M., Wang, Q., Phoo, C. P., & Hariharan, B. (2023). [Emergent Correspondence from Image Diffusion](https://proceedings.neurips.cc/paper_files/paper/2023/hash/0503f5dce343a1d06d16ba103dd52db1-Abstract-Conference.html). NeurIPS 36, 2023:1363–1389.
- Tian, Y., Sun, C., Poole, B., Krishnan, D., Schmid, C., & Isola, P. (2020). [What Makes for Good Views for Contrastive Learning?](https://proceedings.neurips.cc/paper/2020/hash/4c2e5eaae9152079b9e95845750bb9ab-Abstract.html). NeurIPS 33, 2020.
- Tschannen, M., Gritsenko, A., Wang, X., Naeem, M. F., Alabdulmohsin, I., Parthasarathy, N., Evans, T., Beyer, L., Xia, Y., Mustafa, B., Hénaff, O., Harmsen, J., Steiner, A., & Zhai, X. (2025). [SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features](https://arxiv.org/abs/2502.14786v1). arXiv:2502.14786v1, 2025.
- van den Oord, A., Li, Y., & Vinyals, O. (2018). [Representation Learning with Contrastive Predictive Coding](https://arxiv.org/abs/1807.03748). arXiv:1807.03748, 2018.
- Vincent, P., Larochelle, H., Lajoie, I., Bengio, Y., & Manzagol, P.-A. (2010). [Stacked Denoising Autoencoders: Learning Useful Representations in a Deep Network with a Local Denoising Criterion](https://www.jmlr.org/papers/v11/vincent10a.html). JMLR 11(110):3371–3408.
- Wei, J., Bosma, M., Zhao, V. Y., Guu, K., Yu, A. W., Lester, B., Du, N., Dai, A. M., & Le, Q. V. (2022). [Finetuned Language Models Are Zero-Shot Learners](https://arxiv.org/abs/2109.01652v5). ICLR 2022.
- Yu, T., Kumar, S., Gupta, A., Levine, S., Hausman, K., & Finn, C. (2020). [Gradient Surgery for Multi-Task Learning](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html). NeurIPS 33, 2020.
- Zamir, A. R., Sax, A., Shen, W., Guibas, L. J., Malik, J., & Savarese, S. (2018). [Taskonomy: Disentangling Task Transfer Learning](https://openaccess.thecvf.com/content_cvpr_2018/html/Zamir_Taskonomy_Disentangling_Task_CVPR_2018_paper.html). CVPR 2018, 3712–3722.
- Zeng, A., Liu, M., Lu, R., Wang, B., Liu, X., Dong, Y., & Tang, J. (2024). [AgentTuning: Enabling Generalized Agent Abilities for LLMs](https://aclanthology.org/2024.findings-acl.181/). Findings of ACL:3053–3077.
- Zhai, X., Mustafa, B., Kolesnikov, A., & Beyer, L. (2023). [Sigmoid Loss for Language Image Pre-Training](https://openaccess.thecvf.com/content/ICCV2023/html/Zhai_Sigmoid_Loss_for_Language_Image_Pre-Training_ICCV_2023_paper.html). ICCV 2023, 11975–11986.
- Zhai, X., Wang, X., Mustafa, B., Steiner, A., Keysers, D., Kolesnikov, A., & Beyer, L. (2022). [LiT: Zero-Shot Transfer With Locked-Image Text Tuning](https://openaccess.thecvf.com/content/CVPR2022/html/Zhai_LiT_Zero-Shot_Transfer_With_Locked-Image_Text_Tuning_CVPR_2022_paper.html). CVPR 2022, 18123–18133.
- Zhao, H., Tachet des Combes, R., Zhang, K., & Gordon, G. J. (2019). [On Learning Invariant Representations for Domain Adaptation](https://proceedings.mlr.press/v97/zhao19a.html). ICML 2019, PMLR 97, 7523–7532.
