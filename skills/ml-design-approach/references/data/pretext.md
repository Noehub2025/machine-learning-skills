# What auxiliary tasks can teach

Chapter VII · §§1–6 · [§§7–12](transfer.md) · [§§13–16](benefit.md)

**Given the primary task, available data, and constraints on training and deployment, should the system learn an additional objective or receive guidance during training? What capability would it gain, how would the primary task use it, and what results would justify keeping, revising, or ending the arrangement?**

Supervision on the primary task can directly develop the capability the user needs. Unlabeled records, related tasks, paired measurements, expert explanations, teacher models, and offline solvers offer other opportunities. For each, identify what the system could learn, how the primary task could use it, and whether the gain would justify the cost.

This chapter examines additional learning objectives and the routes by which their benefits can transfer. It also considers using a teacher to supervise the primary task directly. Pretext tasks, auxiliary tasks, and additional constraints can shape representations, initialize parameters, teach relationships and responses to change, or develop reusable skills for carrying out a process. Teacher guidance and knowledge distillation can transfer an existing capability or help the deployed model learn from information that is more complete during training. The same records can support different objectives, and one objective can serve the primary task in several ways.

| Related work | Decision | How it contributes here |
|---|---|---|
| [Chapter I](../formulation/targets.md), [Chapter II](../formulation/candidates.md), and [Chapter III](../formulation/joint.md) | What the system learns, where candidates come from, and how it organizes objects and relationships | Establish the capability to improve, the inputs, outputs, structure, and their role in the final solution |
| [Chapter IV. Observation design and data](observations.md) | Which records, measurements, tool results, and interactions can be obtained | Establishes available observations and what can be known during training and deployment |
| [Chapter V. Supervision design and feedback modeling](supervision.md) | How records become labels, relationships, preferences, constraints, and feedback | Establishes what the supervision means, its quality, and what it can identify for the chosen objective or teacher |
| [Chapter VI. Data selection and learning resource allocation](allocation.md) | Which examples to use, how much to invest, and in what order and frequency to use them | Allocates data, computation, training stages, and feedback once the task and transfer route are clear |
| **Chapter VII. Additional objectives and transfer** | What else to learn, whose guidance to use, why it might help, and how the final system acquires the capability | Specifies the objective or guidance, the transfer relationship, the training and deployment paths, and the conditions for adoption |

The decision may cover a complete learning and transfer design, one additional task, a choice between objectives, or the use of a single source of training-time information. The relevant modeling method determines the network, loss implementation, optimizer, and training configuration. Validation designs credible comparisons and assesses the evidence for adoption.

## 1. Identify the capability that additional learning or guidance should develop

**What distinctions or behaviors does the primary task require, where does the current system fall short, and how could another objective or a teacher address that gap?**

### 1.1 Establish the deliverable and conditions of use

Carry forward the prediction target, required result, costs of task errors, permitted inputs, prediction time, and inference procedure. The primary task may require a single output, multiple outputs, a sequence of decisions, or a set of mutually consistent results.

Describe the difficulty precisely. The model may struggle to extract local detail, distinguish similar objects, respond consistently across conditions, or represent the consequences of an action. Supervision may be sparse, or an existing solver may exceed the deployment budget. Each difficulty points to different objectives or kinds of guidance.

If the final solution contains several learned components, identify which component needs the capability and how it affects delivery. An additional objective can serve just that component.

### 1.2 Distinguish the purpose of a task, its objective, and its transfer route

A **pretext task** is a training problem designed to produce a useful representation for a target task. Specify what content, relationships, or transformations the learner must use to solve it and how the target task will use the representation. [He et al. (2020)](https://openaccess.thecvf.com/content_CVPR_2020/html/He_Momentum_Contrast_for_Unsupervised_Visual_Representation_Learning_CVPR_2020_paper.html) emphasize this representational purpose in their discussion of Momentum Contrast (MoCo).

An **auxiliary task** is another task that a system learns to help it perform the current primary task. Its supervision can come from human labels, self-supervision, or other credible sources. Its value depends on the benefit to the primary task ([Du et al., 2018](https://arxiv.org/abs/1812.02224v2)). Decide separately whether deployment requires its output.

An **additional objective or constraint** may define a separate task, or it may act on existing predictions or representations by encouraging consistency, preserving structure, or reducing a residual from a known governing relation. State what the objective asks the model to do and why that would help.

**Teacher guidance and knowledge distillation** describe how a reference guides a student and how a capability passes between them. A teacher can guide the primary task, a pretext or auxiliary task, or an additional constraint. Identify what the student should learn before choosing what to transfer or how to adapt it.

Specify the source of supervision and the organization of training separately. Self-supervision describes how observations, data structure, or a known transformation supplies a target. Pretraining, joint learning, and updates at inference describe when or how learning occurs. A task may serve both a pretext and an auxiliary purpose. [Sun et al. (2020)](https://proceedings.mlr.press/v119/sun20b.html) explicitly use rotation prediction as a self-supervised auxiliary task in test-time training (TTT). During training it shares a representation with the primary task, and at inference it updates that representation.

A task, a loss function, and a training mechanism are also separate choices. [He et al. (2020)](https://openaccess.thecvf.com/content_CVPR_2020/html/He_Momentum_Contrast_for_Unsupervised_Visual_Representation_Learning_CVPR_2020_paper.html) distinguish the pretext task from its loss and describe a dynamic dictionary mechanism that can support different pretext tasks.

| Level | Question | Example in MoCo |
|---|---|---|
| **Training task** | What must the model learn to recognize? | Instance discrimination by matching two views of the same image |
| **Loss function** | How is performance on the task quantified? | InfoNCE, a loss based on noise-contrastive estimation |
| **Training mechanism** | How does training organize and maintain the reference examples? | A dynamic dictionary implemented with a queue and a momentum encoder |

This chapter selects the purpose, relationships, and transfer route. The relevant modeling method implements the loss and mechanism. [Chapter V](supervision.md) uses *proxy feedback* for a signal whose meaning depends on its connection to a real outcome. Here, *pretext task* identifies a task designed to learn a representation.

If inference always uses an intermediate prediction, its meaning, accuracy, and runtime dependencies belong to the complete task design. If the user requires several outputs, all of them form the primary task. An additional objective, additional supervision, or a teacher can still serve those components.

### 1.3 Specify the intended effect

| Desired capability | Possible contribution of another objective or teacher | Connection to establish |
|---|---|---|
| **A more useful input representation** | Preserve local, semantic, relational, temporal, or structural information | Which information the primary task needs and how the downstream model can access and use it |
| **A better starting point** | Learn regularities from richer records and use the resulting parameters for initialization | What the new task should retain or update and whether its adaptation budget is sufficient |
| **An appropriate response to change** | Learn which changes to ignore and which should alter the output | Whether the transformations preserve task meaning and the representation retains essential distinctions |
| **Direction when supervision is sparse** | Obtain relevant feedback at more positions, on more objects, or during a process | What the two tasks share and how to detect conflict |
| **A transferable part of a more capable solution** | Transfer distributions, relationships, judgments, procedures, or policies | How the teacher and student compare in information, capacity, and operating conditions |
| **Regularities difficult to observe at deployment** | Guide training with extra measurements, state information, or offline computation | What deployment inputs can support and which branches the final system retains or removes |

These effects can coexist or compete. Choose objectives for preserving detail, suppressing irrelevant variation, and encouraging agreement across objects according to the primary task's requirements.

### 1.4 Distinguish valid supervision from transferable information

A correct label, relationship, or teacher reference supports its own learning requirement. The primary task benefits only if the chosen route brings the relevant information, procedure, or training signal into the delivered system. Semantic similarity, common provenance, or a high correlation can suggest a candidate. Trace how that candidate would help.

Match records by object, time, condition, and modality. Identify which carry primary labels, which have only auxiliary labels, which can be paired, and which serve only to construct a teacher or a training-time evaluator. Preserve unknown entries as described in [Chapter V](supervision.md).

Online material, large language models (LLMs), agents, tool execution, simulations, and experts are all possible sources. Chapters IV and V establish what a source produces and how to interpret its output. Decide here which objective or form of guidance the source can support.

### 1.5 Map information at training and deployment

List what the primary model, auxiliary branches, and teacher can read, what is available when constructing supervision, and what the system can actually obtain at deployment. A label can come from a later outcome. An input to a prediction or action must be available at the time of that decision.

The system can deploy a learned representation, a model trained from a transferred initialization, or a student that received guidance. It can also retain another predictor. If every solution uses that prediction, describe it as an intermediate quantity and include the cost of inference, error propagation, input dependencies, and updates.

Training can use multiple modalities or full state information even when deployment uses only a subset. Specify how the capability passes to the deployed model and assess it with the inputs that model actually receives.

### 1.6 Match the change to the gap

Some gaps call for an auxiliary label, others for redesigning pretraining or reusing an existing representation. When prior supervision, representations, and comparisons already establish much of the design, change the part for which there is evidence.

Identify limitations that originate elsewhere. Decisive input information may be missing, the candidate set may exclude the answer, the supervision may mean the wrong thing, or the solver may impose the wrong structure. Additional learning can accompany a correction or remain an option for later. Return the immediate design decision to the relevant chapter.

A workable proposal identifies the capability to add, the component that will use it, and the result that would show its value.

## 2. Develop learning and transfer routes that can be compared

**Which additional objectives or kinds of guidance merit a trial, how might they change primary-task performance, and what evidence would support retaining, revising, or dropping them?**

### 2.1 Start from the distinctions the task needs

| Current gap | Routes worth comparing | Establish first |
|---|---|---|
| **Few primary labels and abundant raw records** | Reconstruction, masked prediction, context prediction, relational learning, or an existing representation | Which relevant regularities occur in the unlabeled data and whether its coverage matches the target |
| **Sensitivity to change or loss of necessary detail** | Multiview, consistency, equivariance, or local prediction objectives | Which transformations preserve meaning and which differences the model must retain |
| **Related labels describe factors the primary task needs** | Related-task pretraining, joint training, sharing within groups of tasks, or auxiliary features | Whether label relationships, resolution, and objects correspond, and how the primary task would use them |
| **Different measurements, modalities, or languages describe the same object** | Alignment, cross-view prediction, learning shared and view-specific information, or cross-modal transfer | What each pair establishes and which information is common or visible on one side only |
| **Many trajectories and sparse final feedback** | Predict future representations, changes in state, rewards, controllability, or parts of a process | Whether histories and actions are complete and how auxiliary learning relates to the final decision |
| **A capable but expensive solver exists** | Distill outputs, features, relationships, processes, or policies | What the student's inputs and budget can support and which runtime dependencies must remain |
| **Extra information is available only during training** | Privileged-information guidance, auxiliary prediction, cross-modal distillation, or a training-time evaluator | The correspondence, what the student can learn, and its final inputs |
| **Knowledge or a mechanism supplies additional relationships** | Consistency, structural, conservation, or mechanism-residual constraints | Where the relationship holds and how violations relate to primary-task outcomes |

Several routes may address the same gap. Compare their primary-task benefit, scope, and total cost. Available material establishes only part of their feasibility.

### 2.2 Trace the route into the primary task

Explain what evidence the records supply, what the objective or teacher asks the system to learn, which representations, parameters, relations, or behaviors should change, where the primary task uses them, and what should improve at deployment.

A pretext or auxiliary task can produce features for a tree model, a linear model, or another predictor. A model can learn first and adapt later, share part of its computation during joint training, or learn its primary task as an independent student of a stronger system. The relevant modeling work selects the model family. Keep these transfer routes open for comparison.

Treat a learned prediction needed on every call as an intermediate quantity, as in Sections 1.2 and 1.5. For a training-only task, constraint, or teacher, identify the surviving components and how training benefits them.

### 2.3 Describe each route

Specify at least seven elements.

1. **Primary-task gap.** Identify the objects, capability, errors, or resource limit to address.
2. **Objective and role of guidance.** State what to learn, whether guidance directly serves the primary task, introduces another task, or constrains predictions or representations, and how to judge that objective.
3. **Available evidence.** Explain how to obtain and match inputs, labels, pairs, teacher outputs, rules, or trajectories.
4. **Expected contribution.** Identify shared information, regularities, directions for learning, or procedural skills.
5. **Transfer route.** Explain how the primary task uses a representation, initialization, shared computation, distillation, auxiliary feature, or training-time evaluation.
6. **Resources and dependencies.** Record training costs, data volume, additional information, deployed components, and update times.
7. **Adoption and adjustment.** Identify the primary-task evidence needed and what findings would change the objective, transfer route, or investment.

A local decision can reference earlier work and specify only what changes. Once the objective and route are clear, [Chapter VI](allocation.md) sets example selection, frequency, quotas, and curriculum.

### 2.4 Evaluate validity, learning effects, and final benefit separately

The objective or guidance must accurately express what the evidence supports. It must then change a representation, parameter, behavior, or evaluation in a useful way. Ultimately, the deployed solution must improve the primary task under the intended conditions. Each question can require a different reference.

Better reconstruction establishes progress on reconstruction. A readout that predicts an attribute establishes that this particular readout can recover information about the attribute. An improved final solution under specified conditions directly supports an adoption decision for those conditions.

A small primary-task comparison, representation diagnostic, or observation of the model's response to training can narrow the candidates before the important routes enter the full task. Validation designs the comparison. State which explanations each comparison should distinguish.

### 2.5 Compare alternative uses of the same resources

Count data preparation, pairing, teacher generation, target construction, pretraining, shared computation, primary-task adaptation, and maintenance. Removing a training branch at deployment can reduce inference cost while leaving substantial up-front costs.

The same budget could fund more primary supervision, better use of an existing model, an additional input, or a better solver. Compare additional learning or guidance with feasible investments of this kind.

For a capability shared across tasks, the build cost can be spread over supported uses. For one task, judge the investment against its own benefits and deadline. Include anticipated reuse only when there is evidence for the number and scope of future uses.

### 2.6 Narrow the options with facts that could change the choice

First check conditions that could invalidate an option or materially change its value. Verify the pairs, the effect of transformations on the target, the teacher's ability on important inputs, the student's access to necessary information, the distinctions shared with a related task, and the deployment cost of retained components.

If several options remain credible, compare a small number with distinct routes to improvement. Separate the effect of the objective from changes in data volume, computation, and model before expanding any route.

### 2.7 Select the relevant method

| Question | Section | Decision to bring back |
|---|---|---|
| Is another objective or teacher worthwhile? | [Section 3](#3-choose-among-primary-supervision-existing-capabilities-and-additional-learning) | Choice among primary supervision, existing capabilities, and additional learning or guidance |
| What can the model learn from raw content? | [Section 4](#4-learn-representations-by-reconstructing-and-predicting-content) | Prediction target, context, resolution, and intended use of the representation |
| How should relationships, views, and transformations constrain representations? | [Section 5](#5-learn-from-relationships-views-and-transformations) | Positive and negative relations, invariance or equivariance, information to preserve, and protection against collapse |
| What can time and action records teach? | [Section 6](#6-learn-from-temporal-action-and-process-prediction) | Horizon, state, action conditions, auxiliary consequences, and primary-task use |
| How can related labels help? | [Section 7](transfer.md#7-learn-shared-regularities-from-related-labels-and-tasks) | Task relationships, shared content, missing supervision, and conditions for negative transfer |
| How should paired, multimodal, or multilingual material be used? | [Section 8](transfer.md#8-use-paired-multiview-and-multimodal-observations) | Resolution of correspondence, alignment and complementarity, single-sided use, and gaps in pairing |
| What should a teacher or offline solver transfer? | [Section 9](transfer.md#9-transfer-capabilities-from-teachers-and-more-capable-solvers) | Teacher output, adaptation to the student, and transfer route |
| How can additional information available during training help the deployed model? | [Section 10](transfer.md#10-use-additional-information-during-training-to-help-the-deployed-model) | What can be learned, the role in training, and final input dependencies |
| How can explanations, processes, and tool tasks help? | [Section 11](transfer.md#11-use-explanations-process-supervision-and-tool-tasks) | Procedural capability, point of supervision, evidence of execution, and what remains at inference |
| How can consistency and mechanisms add constraints? | [Section 12](transfer.md#12-use-consistency-domain-knowledge-and-governing-relations-as-constraints) | Validity of the relation, primary-task evidence to anchor it, and the role of soft constraints |
| How can a capability transfer when source and target conditions differ? | [Section 13](benefit.md#13-match-the-auxiliary-source-to-target-conditions) | Correspondence between tasks, domains, information, and adaptation conditions |
| How should multiple objectives contribute to the primary task? | [Section 14](benefit.md#14-connect-the-capability-to-the-primary-task-and-handle-conflict) | Transfer route, scope of sharing, relative priorities, and treatment of conflict |

Sections 15 and 16 turn results into decisions about adoption, adjustments, and delivery. A question that a specialist method already resolves can conclude there.

## 3. Choose among primary supervision, existing capabilities, and additional learning

**How far can direct supervision or an existing capability take the primary task? What evidence would justify adding an objective or guidance during training?**

### 3.1 Give direct supervision a competitive implementation

When primary labels express the distinctions that matter, the data adequately cover target conditions, and the model and compute budget can use those labels, direct supervision is a credible choice. The training signal corresponds directly to delivery, and the data and runtime dependencies are relatively straightforward to explain.

Include appropriate data processing, structural choices, training, and error analysis in this candidate. Establish what direct supervision can reasonably achieve before assigning a remaining problem to another objective or teacher.

[Oliver et al. (2018)](https://proceedings.neurips.cc/paper_files/paper/2018/hash/c1fea270c48e8079d8ddf7d06d26ab52-Abstract.html) examined supervised baselines, the amount of unlabeled data, and changes in its source in a study of semi-supervised learning. Those conditions materially affected results. Keep direct supervision competitive and compare alternatives under realistic budgets.

### 3.2 Decide whether to reuse an existing capability or learn more

An available model may already encode useful input features, cross-modal correspondences, linguistic structure, or procedural skills. Use its outputs or features directly, or adapt it to the primary task, then determine what further learning is needed.

Reuse saves the cost of relearning general capabilities. Check the source conditions, suitability of the representation, runtime cost, and scope for updates. If the information exists but is difficult to extract, compare ways to connect the model to the primary task. If essential distinctions have been compressed away or the source conditions differ substantially, compare continued pretraining and other auxiliary learning.

Specify what additional guidance the student needs and how it will use it. If the open choice is which representation to expose and which predictor can read it, use [Chapter VIII, §6](../models/representation.md#6-choose-among-established-fields-frozen-features-and-joint-representation-learning). If the choice concerns a particular source and what to retain, correct, adapt, or replace, use [Chapter IX, §2.2](../models/reuse.md#22-match-alternatives-to-the-source-of-the-shortfall). When these choices depend on each other, compare each source with its proposed representation, predictor, and adjustable components. Once a candidate is selected, the relevant modeling method can configure it.

### 3.3 Identify what the extra objective or guidance adds

Additional learning may introduce new variation across objects, new label relationships, denser feedback on a process, privileged training information, or a way to transfer an existing capability to a model suited to deployment. It can also change how a learner uses information already present in the same records.

Account separately for additional information and computation. Designs with different data and budgets can be compared as complete solutions. If a decision depends on why they differ, include a comparison that separates the proposed mechanisms.

When label errors, a missing input, or inadequate primary-task coverage dominate, compare investments that address those problems directly. Include additional learning where its contribution can be traced.

### 3.4 Use limited primary-task evidence to direct additional learning

A few primary labels, reliable relations, task requirements, and known errors can help select a pretraining objective, responses to transformations, or the scope of sharing. Spend scarce primary-task evidence on questions that distinguish candidates.

The constraints an objective places on a representation must correspond to the meaning the task needs to retain. For the generative models they studied, [Locatello et al. (2019)](https://proceedings.mlr.press/v97/locatello19a.html) showed that identifying specific disentangled factors requires assumptions about the data or model. State those assumptions and how the primary task uses them.

An objective that covers several types of content and relationships may support broad reuse. A small amount of target-task evidence may focus learning on a specific capability. Choose according to how clearly the task is defined, the adaptation budget, and the expected range of reuse.

### 3.5 Expand, retain, or simplify according to net benefit

Expand an additional objective or guidance when it consistently improves a necessary capability and covers its costs of construction, training, adaptation, and maintenance. If it helps only under certain conditions, restrict the task, objects, training stage, or scope of sharing.

A pretext task, auxiliary task, or teacher can stop once it has served its purpose in a stage. Retain the acquired capability. If continued joint learning or guidance still helps, specify what it maintains. [Chapter VI](allocation.md) sets training opportunities and the timing of withdrawal.

If the existing design meets the delivery requirement, the incremental benefit is small, or a more direct investment achieves it, conclude the decision and record what would justify reconsideration.

## 4. Learn representations by reconstructing and predicting content

**What should the model predict, from which context, and what must it retain to do so? How will the primary task use that capability?**

### 4.1 Identify the evidence already present in unlabeled records

A record is unlabeled relative to a task. It may lack a human primary-task label while preserving content, timing, object correspondence, actions, or relationships between measurements. These can supply targets for reconstruction, prediction, and discrimination.

Mask part of an input, apply a known corruption, retain a prefix, or define a context to form a training problem. Identify which regularities solving that problem requires and whether the primary task needs them.

These problems serve as pretext tasks when the aim is a transferable representation. They can also serve as auxiliary tasks trained alongside the primary task. Describe how the record supplies the supervision, the purpose of the task, and when training occurs.

Computable labels save the corresponding annotation work. Count training cost, source coverage, construction errors, and adaptation to the primary task.

### 4.2 Choose what to predict according to the distinctions to learn

| Objective | When to consider it | Contribution and cost |
|---|---|---|
| **Reconstruct the whole input** | The primary task needs rich content and an effective restriction on information flow is possible | Teaches recoverable structure, but irrelevant detail may consume representation capacity |
| **Recover clean content from corrupted input** | Context, redundancy, or stable structure should help | Supplies many training targets. The corruption determines the difficulty and regularities learned |
| **Predict noise or the direction of denoising** | Several perturbation scales might reveal the content distribution and reusable features | Supplies multiscale targets. Choose noise conditions, the layer to extract, and an affordable extraction method |
| **Predict masked regions or segments** | Context is informative about local content | Allows control over local, global, and structural resolution. The unmasked context must remain informative |
| **Predict a continuation from a prefix** | The task needs sequence regularities, conditional generation, or interpretation from observed history | Provides explicit order and targets. Assess long-sequence costs, local shortcuts, and the factorization of the sequence |
| **Detect replacements or other constructed changes** | The applied changes are known and detecting them requires useful content relations | Can provide dense discriminative supervision. Replacement quality and construction artifacts affect transfer |
| **Predict representations or discrete codes** | Abstract regularities matter more than fine input detail | The target encoder or code determines the emphasis. Check which information it preserves |

Denoising autoencoders reconstruct cleaner inputs from corrupted observations, illustrating how reconstruction can teach representations ([Vincent et al., 2010](https://www.jmlr.org/papers/v11/vincent10a.html)). Consider the input restriction, the target content, and the eventual readout together.

### 4.3 Use masking and corruption to control which regularities matter

Mask individual elements, contiguous spans, regions, fields, or structural components. The fraction masked, spatial or temporal extent, grouping, and remaining context determine whether reconstruction relies on local repetition, distant relations, or global structure.

Light corruption preserves a learnable signal but may permit copying or reliance on neighbors. Strong corruption can require broader relationships while removing information essential to prediction. Choose the severity according to the target resolution and predictability.

Masked autoencoders (MAEs) reconstruct missing image regions from visible patches ([He et al., 2022](https://openaccess.thecvf.com/content/CVPR2022/html/He_Masked_Autoencoders_Are_Scalable_Vision_Learners_CVPR_2022_paper.html)). The authors used about 75% masking on images, where nearby patches are often redundant and light masking permits interpolation. In text, [Raffel et al. (2020)](https://www.jmlr.org/papers/v21/20-074.html) compared corruption rates from 10% to 50% for the Text-to-Text Transfer Transformer (T5), used 15% by default, and observed poorer performance at 50%. These settings reflect different content and experiments. Identify the intended capability first, then select masking parameters for the modality and model.

### 4.4 Choose among observed content, distributions, and representations

Reconstruction preserves an explicit measurement scale and is attractive when detail matters to the primary task. If several outcomes are plausible, consider predicting a distribution, multiple candidates, or a more abstract target. A pointwise error captures only one aspect of quality.

Representation prediction emphasizes what the target encoder retains. From masked inputs, data2vec predicts contextual representations computed from a more complete input. The image joint-embedding predictive architecture (I-JEPA) predicts representations of unseen image regions from context ([Baevski et al., 2022](https://proceedings.mlr.press/v162/baevski22a.html); [Assran et al., 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Assran_Self-Supervised_Learning_From_Images_With_a_Joint-Embedding_Predictive_Architecture_CVPR_2023_paper.html)).

Identify who produces the target representation, which inputs it uses, how it updates, and whether it retains the distinctions required by the primary task. The data2vec work applies a common learning principle separately in different modalities. Shared meaning across modalities requires correspondences of the kind discussed in [Section 8](transfer.md#8-use-paired-multiview-and-multimodal-observations).

### 4.5 Choose the direction of context and the form of the output

Prefix prediction uses preceding content. Masked or denoising objectives can use context on both sides. These choices teach different conditional relationships. [Raffel et al. (2020)](https://www.jmlr.org/papers/v21/20-074.html) compared language-modeling and denoising objectives in T5, illustrating the need to design the target unit, visible context, and output format together.

Offline pretraining can use complete records to construct supervision. The representation or predictor used at deployment must respect actual timing and permitted information. For online processing, identify which capabilities the observed history can support.

Long sequences, dense outputs, and repeated reconstruction add computation. If the primary task uses only a local representation, compare local objectives. If it needs global dependencies, retain enough context and a sufficiently long span of supervision to learn them.

### 4.6 Use constructed changes for discriminative supervision

When the goal is a discriminative representation, compare generating content with detecting the change actually applied. The method called Efficiently Learning an Encoder that Classifies Token Replacements Accurately (ELECTRA) pretrains a text encoder to detect tokens replaced by a generator ([Clark et al., 2020](https://arxiv.org/abs/2003.10555)).

The change must define a worthwhile distinction. Obvious replacements may reveal artifacts of the generator, while near-indistinguishable replacements may leave too little evidence. The label refers to the actual token. A plausible substitute that differs from the original counts as replaced. If the generator samples the original token, it counts as unchanged.

For another input structure, identify detectable changes, the context needed, and the connection to the primary capability. [Chapter VI](allocation.md) sets the number and difficulty of constructed examples. The modeling method implements the discriminator.

### 4.7 Check that useful information passes through the interface the primary task uses

A reconstruction system can use the encoder, decoder, skip connections, and raw input. If the primary task will receive a particular representation, establish how much pretext performance depends on it and how much depends on computation that will be discarded.

A rich representation lets the downstream task select useful content. A restrictive objective or bottleneck can concentrate capacity on necessary distinctions. Strong compression calls for a clear account of what is lost and retained. A broad representation can increase readout and deployment costs.

Generative pretraining can also supply intermediate features. [Tang et al. (2023)](https://proceedings.neurips.cc/paper_files/paper/2023/hash/0503f5dce343a1d06d16ba103dd52db1-Abstract-Conference.html) extracted diffusion features (DIFT) for correspondence and studied the noise timestep, extraction layer, and averaging over perturbations. Compare the actual feature interface and its cost. Reusing the features and retaining a full generative sampling procedure are separate choices.

The modeling method implements connections, bottlenecks, and branches. Specify the capability, its point of use, and the acceptable cost. Reconstruction loss alone cannot establish the intended use.

### 4.8 Adjust the objective using reconstruction and primary-task results

When the pretext task improves but the primary task gains little, inspect target resolution, context shortcuts, irrelevant detail, source differences, and the readout. Change the mask or target, add a task-relevant relationship, or retain the representation and change its connection to the primary task.

When unpredictable variation makes recovery difficult, compare shorter spans, a different target scale, distributional prediction, or a representation target. When recovery is too easy, require broader context or a more meaningful structure.

Use the primary task and its resource constraints to decide the scope of adoption. Once a representation is sufficiently developed, reconstruction can stop and primary-task adaptation can begin.

## 5. Learn from relationships, views, and transformations

**Which objects or views should be close, which differences must survive, and which objectives can establish these relationships while preserving primary-task information?**

### 5.1 Establish how a change should affect the representation and output

A transformation that preserves the required result suggests invariance. A transformation that should move a position, rotate a direction, change an order, or otherwise transform the output in a known way suggests equivariance. [Chapter III](../formulation/joint.md) establishes the task property. Here the choice is how to learn it through a task or relational constraint.

One transformation can have different meanings for different tasks. [Ericsson et al. (2022)](https://arxiv.org/abs/2111.11398) examined how learned invariances transfer, supporting a task-specific choice of variation to retain or suppress.

The applied change can itself become an auxiliary prediction target, as in predicting image rotation ([Gidaris et al., 2018](https://arxiv.org/abs/1803.07728)). Decide whether the learner should recognize the transformation, retain stable content across it, or do both. Check for artifacts that reveal an artificial transformation.

### 5.2 Define positive, negative, and unknown relationships

Different views of one object, reliable pairing, shared meaning, and known structural links can define positive pairs. Each relation confirms a particular connection. Detail beyond that connection may still matter.

Separate records may describe the same object or carry the same meaning. [Chuang et al. (2020)](https://proceedings.neurips.cc/paper/2020/hash/63c3ddcc7b23daa1e42dc41f9a44a873-Abstract.html) studied such semantic collisions among sampled negatives. Examine what a negative means and under which sampling distribution that interpretation holds.

Depending on the evidence, allow multiple positives, hierarchical relations, local correspondence, or unknown relationships. Incorporate primary labels where they establish a relation. Where labels are missing, record the approximation and check whether the objective pushes similar objects apart inappropriately.

### 5.3 Compare contrastive, clustering, and noncontrastive approaches

Define the correspondence, grouping, or transformation first. Then compare objectives and reference mechanisms capable of expressing it. Each route can support different pretext or auxiliary tasks. Identify the task, learning requirement, and source of references separately.

| Route | How it guides learning | What to compare |
|---|---|---|
| **Instance or relational contrast** | Makes defined positive pairs more compatible than negatives | Positive and negative meanings, semantic collisions, batch or queue costs, and local versus global uses |
| **Prototype or cluster assignment** | Asks one view to predict a compatible group or code assigned to another | Group resolution, code stability, class imbalance, and constraints on assignments |
| **Bootstrapping or self-distillation** | Trains one branch to predict the target output or representation of another view | Target updates, asymmetry between branches, view semantics, and retention of task information |
| **Consistency with distributional constraints** | Encourages agreement across views while maintaining variation and reducing redundancy | Collapse, use of dimensions, computation, and the information required |

For instance discrimination, the InfoNCE loss for anchor $z_i$ is commonly written as

$$
\ell_i=-\log\frac{\exp\!\big(s(z_i,z_i^{+})/\tau\big)}{\sum_{k=1}^{N}\exp\!\big(s(z_i,z_k)/\tau\big)},
$$

where the denominator includes the positive $z_i^{+}$ and $N-1$ other candidates, $s$ is often cosine similarity, and $\tau$ is the temperature. Under the sampling assumptions of contrastive predictive coding (CPC), including negatives drawn independently from the marginal distribution, the expected loss $\mathcal{L}$ gives a mutual information lower bound $I\ge\log N-\mathcal{L}$ ([van den Oord et al., 2018](https://arxiv.org/abs/1807.03748)). At $N=4096$, the bound can certify at most $\log N\approx8.3$ nats. Increasing the number of candidates raises this ceiling on the bound. The underlying mutual information can exceed it. Larger batches improved results in the Simple Framework for Contrastive Learning of Visual Representations (SimCLR) experiments of [T. Chen et al. (2020)](https://proceedings.mlr.press/v119/chen20j.html). MoCo decoupled the dictionary size from the minibatch, using a queue of 65,536 negative keys ([He et al., 2020](https://openaccess.thecvf.com/content_CVPR_2020/html/He_Momentum_Contrast_for_Unsupervised_Visual_Representation_Learning_CVPR_2020_paper.html)). A lower temperature gives the most similar negatives greater relative weight in the gradient. If they share the anchor's meaning, this exacerbates the collision discussed in [Section 5.2](#52-define-positive-negative-and-unknown-relationships).

SimCLR learns from augmented views and comparisons across instances. Swapping Assignments between Views (SwAV) uses cluster assignments across views ([T. Chen et al., 2020](https://proceedings.mlr.press/v119/chen20j.html); [Caron et al., 2020](https://proceedings.neurips.cc/paper/2020/hash/70feb62b69f16e0238f741fab228fec2-Abstract.html)). They differ in the relations learned, computation, and information retained. Prototypes and cluster codes reflect their training objective. Use data and task references to establish their relationship to primary-task classes.

### 5.4 Choose views that share the information the primary task needs

Natural measurements can provide views, as can cropping, perturbation, deletion, or another justified transformation. Determine whether each side still contains the necessary task content and how much common information the representation should retain.

The InfoMin principle studies reducing irrelevant shared information while preserving task information under specified conditions ([Tian et al., 2020](https://proceedings.neurips.cc/paper/2020/hash/4c2e5eaae9152079b9e95845750bb9ab-Abstract.html)). Examine transformation strength, remaining context, and essential distinctions removed by the transformation.

Fine-grained position or attributes may call for local relations, shared and view-specific representations, or separate objectives for stability and detail. [Chapter VI](allocation.md) sets batches, the number of views, and frequency of use.

### 5.5 Sustain learning without explicit negatives

Bootstrap Your Own Latent (BYOL) uses an online branch to predict a slowly updated target representation of another view, without explicit negatives ([Grill et al., 2020](https://proceedings.neurips.cc/paper/2020/hash/f3ada80d5c4ee70142b17b8192b2958e-Abstract.html)). Historical parameters of the same learning process form the teacher. The target parameters follow the online parameters $\theta$ through $\xi\leftarrow m\,\xi+(1-m)\,\theta$. The authors increased $m$ from 0.996 to 1 on a cosine schedule. An extremely slow target can delay learning. With an immediate update, the original setup collapsed, but the authors also avoided collapse without a lag when they trained the predictor sufficiently well. Records, views, and the objective still determine the content of the target.

Variance-Invariance-Covariance Regularization (VICReg) combines the mean squared difference between views, a per-dimension variance term, and a covariance penalty ([Bardes et al., 2022](https://arxiv.org/abs/2105.04906v3)). The variance term applies the hinge $\max(0,\gamma-\sqrt{\mathrm{Var}(z_j)+\epsilon})$ when the standard deviation is below $\gamma$, set to 1 in the paper. The covariance term penalizes the squared off-diagonal covariance entries. The reported weights for agreement, variance, and covariance were 25, 25, and 1. Agreement aligns views, the variance term opposes constant embeddings, and the covariance term discourages linear redundancy across dimensions. Decorrelation is a statistical property. Check separately whether the representation retains task-relevant differences.

Specify how the method maintains differences between examples, how targets update, and which branches remain at deployment. The modeling method implements the architecture and optimization. Primary-task response and total cost determine adoption.

### 5.6 Combine objectives for global and local uses

Global similarity, local correspondence, element-level prediction, and relational structure can require different representations. Whole-object consistency may supply too little local supervision, while excessively local targets may neglect whole-object judgments.

The self-supervised visual model DINOv2 combines image-level cross-view self-distillation with a masked local objective ([Oquab et al., 2024](https://arxiv.org/abs/2304.07193v2)). Its full results depend on the data, objectives, scale, and implementation together.

If the primary task needs one capability, compare simpler objectives and interfaces. If it needs several resolutions, explain what each objective teaches and how the downstream task receives them.

### 5.7 Distinguish collapse, shortcuts, and missing task information

In representation collapse, the entire representation or some dimensions lose useful variation. In shortcut learning, the model satisfies the objective using an easy cue that differs from the intended one. A representation can also vary substantially while omitting a distinction the final task needs. Each failure calls for a different remedy.

[Robinson et al. (2021)](https://proceedings.neurips.cc/paper/2021/hash/27934a1f19d678a1377c257b9a780e80-Abstract.html) examined easy features and suppression of other features in contrastive learning. Check pretext success and retention of needed information separately. Even a varied representation with a good auxiliary score requires an account of what drives its variation.

Possible changes include revising views and negatives, altering local objectives, adding primary-task references, preserving another information path, or switching transfer routes. Diagnose the cause, then select the change by primary-task benefit.

## 6. Learn from temporal, action, and process prediction

**Which predictions from trajectories and sequences can teach temporal relationships, state, or action dynamics? What evidence about history and consequences do they require?**

### 6.1 Select targets from the recorded times, actions, and feedback

Determine whether the data contain continuous processes or separate snapshots, whether time intervals are known, whether actions were proposed or executed, which history each outcome follows, and where observation stops. [Chapter V](supervision.md) establishes how to interpret this feedback.

Temporal correspondence can support ordering or prediction of future content or representations. Records of executed actions and subsequent observations can also support action-conditioned objectives. Rewards or outcomes can supply targets for predicting consequences relevant to the task.

Several objectives may use the same trajectories. For each, identify the required history, state information, actions represented in the data, and horizon. Chapters IV and VI address additional collection and query budgets.

### 6.2 Predict subsequent information from context

The model can predict later content, local representations, events, order, or relationships across time. Short horizons can supply stable signals dominated by local repetition. Longer horizons can expose process structure while increasing random variation and the effect of incomplete history.

CPC uses context to identify a subsequent representation among candidates, learning temporal structure through contrastive prediction ([van den Oord et al., 2018](https://arxiv.org/abs/1807.03748)). Its score serves that representation objective. Comparing the consequences of alternative actions requires action data and evidence sufficient to identify the comparison.

Distinguish the encoding of a local observation from a representation of its history when choosing the downstream interface. Retain history when memory matters. For an immediate local decision, weigh the extra capability of a longer history against its cost at deployment.

### 6.3 Compare forward, inverse, and action-related objectives

A forward objective predicts subsequent changes from prior history and an action, encouraging retention of information needed to predict consequences. An inverse objective infers which action occurred from the preceding and following observations. It emphasizes factors that distinguish actions. Where the same observations are compatible with several actions, keep the executed-action record and consider a distribution or a coarser relation that the input can support.

[Pathak et al. (2017)](https://proceedings.mlr.press/v70/pathak17a.html) used an inverse dynamics objective to shape a representation and forward prediction in that feature space. The primary task may also depend on external changes or factors the agent cannot readily control. Check that the representation retains them.

Using an auxiliary representation, converting prediction error to intrinsic feedback, and changing the distribution of states visited are separate choices. Decide the representational role here. [Chapter V](supervision.md) interprets feedback, and [Chapter VI](allocation.md) allocates exploration opportunities and cost.

### 6.4 Preserve decision-relevant distinctions in latent state predictions

When actions and their consequences matter, a representation can predict rewards, subsequent state distributions, or task outcomes, reducing reliance on irrelevant observation detail. Specify the consequence and the time horizon.

DeepMDP combines reward prediction with prediction of the distribution of the next latent state. [Gelada et al. (2019)](https://proceedings.mlr.press/v97/gelada19a.html) relate the learned representation to behavioral value under assumptions about a Markov decision process, prediction errors, and smoothness. Check whether history adequately describes state, which actions the data cover, and whether the modeled outcome matches the task.

If the model only supplies a representation, evaluate the downstream capability that transfers. If deployment uses it for planning, the complete inference design must also address multistep error, comparisons between actions, and runtime cost.

### 6.5 Use reward prediction and auxiliary control to shape capabilities

Sparse outcome feedback can be supplemented by predicting short-term rewards, important consequences, or controllable changes along the same trajectory. An auxiliary task can help the shared representation learn distinctions needed for later decisions.

The Unsupervised Reinforcement and Auxiliary Learning (UNREAL) agent uses auxiliary control and short-term reward prediction to obtain more learning signals from interactions ([Jaderberg et al., 2017](https://openreview.net/forum?id=SJ6yPD5xg)). Distinguish the auxiliary pseudo-reward, the actual task return, and the allocation of training opportunities.

If the primary task directly invokes an auxiliary policy or skill, include its preconditions, action interface, termination, and errors in the inference design. If auxiliary tasks serve only representation learning, deployment may keep the primary policy and remove their outputs.

### 6.6 Connect learning from observations to action-conditioned learning

Broad video or process records can teach observable structure. A smaller dataset with corresponding actions can then teach how observations change under particular actions. Establish data, objectives, and coverage separately for each stage.

The video joint-embedding predictive architecture V-JEPA 2 distinguishes action-free representation pretraining from later action-conditioned latent prediction. In the latter stage, robot video and end-effector metadata supply action-related information, with actions derived from changes between adjacent states ([Assran et al., 2025](https://arxiv.org/abs/2506.09985)). Here, “unlabeled” means that the authors did not use task, success, or reward annotations. The state measurements still supply action information.

Check separately whether the observational representation transfers, whether the action records support the intended prediction, and whether deployment retains planning. More observations expand pretraining coverage. Evidence for particular actions still comes from corresponding records or permissible collection.

### 6.7 Adjust for horizon, observability, and task benefit

Future outcomes or completed processes can supply training targets once observed. At the decision time, the input is the history then available. Partial observability may call for history, a belief about the state, or other necessary context. When multiple futures are possible, compare distributions and abstract representations for the intended use.

If one-step prediction is accurate but delivery gains little, check the consequences included, the horizon, information lost in the representation, and whether deployment reaches states outside the training coverage. Change the objective, add history, change the transfer route, or obtain corresponding data.

Longer sequences, multistep rollouts, and multiple auxiliary consequences increase training cost. Select the horizon using primary-task gain and the complete budget. The relevant modeling method determines the model and training procedure.
