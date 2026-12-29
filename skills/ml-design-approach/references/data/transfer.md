# Knowledge transfer and auxiliary signals

Chapter VII · [§§1–6](pretext.md) · §§7–12 · [§§13–16](benefit.md)

## 7. Learn shared regularities from related labels and tasks

**Which existing labels should support auxiliary objectives, what can the tasks share, and should they learn in stages, jointly, or largely independently?**

### 7.1 Judge relatedness by the useful distinctions two tasks share

A related task may supply attributes, local structure, relations, conditional judgments, process states, or denser feedback. Explain what information in the input its labels require and why the primary task also needs it.

[Caruana (1997)](https://doi.org/10.1023/A:1007379606734) describes how shared representations and inductive bias can help a target task, including approaches beyond neural networks. Several ways of sharing a capability therefore deserve consideration.

Common domain, similar names, and high correlation can suggest candidates. Selection depends on complementarity, resolution, conflict, and the interface through which the primary task could use the capability.

### 7.2 Assign a role to the auxiliary labels

| Role of auxiliary labels | Contribution | What to establish |
|---|---|---|
| **Describe a necessary factor or attribute** | Encourage a representation to retain distinctions used by the primary task | Whether the input identifies the factor, whether it contains enough information, and whether the constraint is too restrictive |
| **Provide local or structural supervision** | Guide location, composition, and relations beyond the final label | Whether resolution, object correspondence, and primary-task structure agree |
| **Supply a coarser or finer related target** | Learn regularities shared across resolutions | Whether the coarse groupings and fine distinctions suit the primary task |
| **Define similarity and difference** | Shape representations for retrieval, comparison, or a later judgment | Relation semantics, multiple positives, unknown relations, and preservation of detail |
| **Train a prerequisite judgment or procedural skill** | Make a later representation or behavior easier to obtain | Whether the primary task uses it, how it connects, and how errors propagate |
| **Cover different task conditions** | Learn to select behavior or output from the task description | Instructions, label meanings, coverage, and priorities |

Auxiliary labels can supervise another output, define relationships, guide features, or train an initialization. If every solution uses the auxiliary prediction, specify its accuracy requirements and runtime cost. If labels only shape a representation, deployment can remove that output.

### 7.3 Preserve necessary detail when labels define representational relationships

Class or relation labels can specify which objects should lie closer and allow several positives for one object. [Khosla et al. (2020)](https://proceedings.neurips.cc/paper_files/paper/2020/hash/d89a66c7c80a29b1bdbab0f2a1a94af8-Abstract.html) organize contrastive representation learning with class labels, extending the use of labels beyond a classification output.

A coarse auxiliary class may contain differences essential to the primary task. Preserve local or task-specific features, use hierarchical relations, or constrain only part of the representation with that objective.

When labels come from another population or use different definitions, [Chapter V](supervision.md) establishes what they confirm. Retain the scope of each relation, unknown entries, and conflicts with the data. [Chapter VI](allocation.md) determines how to sample them.

### 7.4 Distinguish transfer, joint training, and individual updates

A useful pretrained initialization supports a particular staged transfer. Two tasks that benefit from joint training support a particular sharing arrangement. An update that helps another task provides evidence about that point in training.

Taskonomy measures directional relationships through transfer experiments. Standley et al. examine joint task learning as a function of model capacity, data, and computation ([Zamir et al., 2018](https://openaccess.thecvf.com/content_cvpr_2018/html/Zamir_Taskonomy_Disentangling_Task_CVPR_2018_paper.html); [Standley et al., 2020](https://proceedings.mlr.press/v119/standley20a.html)). Seek evidence that matches the proposed route.

Use task knowledge or inexpensive estimates of relatedness to narrow the field, then compare a few materially different combinations. Revisit earlier relationships if the model, data volume, sharing, or training stage changes.

### 7.5 Handle partial labels, different objects, and different scales

An object can lack some task labels. Record known positions, eligible objects, the source of each label, and the conditions of observation. Preserve missing judgments as unknown. Tasks can also use disjoint object sets if the shared regularity has a reason to apply to both.

Sample count, label density, output length, and numerical scale affect a task's actual contribution to learning. An auxiliary task with many records may provide valuable direction or consume most of the computation and shared capacity.

Specify which tasks to train jointly, what to share, and what priority the primary task has. [Chapter VI](allocation.md) allocates records and repetitions. The modeling method handles objective scales, computation with missing labels, and optimization. Validation assesses the complete combination on the primary task.

### 7.6 Compare intermediate-task training and task-conditioned learning

A related supervised task can bridge general pretraining and the primary task. Supplementary Training on Intermediate Labeled-data Tasks (STILTs) uses this route ([Phang et al., 2018](https://arxiv.org/abs/1811.01088)). Identify which capability the intermediate stage should develop and whether it displaces something already useful.

Several tasks can also share an input–output format with instructions specifying the requested behavior. [Wei et al. (2022)](https://arxiv.org/abs/2109.01652v5) studied transfer from instruction-based multitask training to unseen tasks with the Finetuned Language Net (FLAN), treating the ability to follow task descriptions as learnable.

For a defined primary task, select related tasks for the required capability. For several future tasks, specify their intended range and adaptation conditions. Common formatting, consistent label meanings, sufficient knowledge, and successful generalization each require evidence.

### 7.7 Adjust sharing in response to help and conflict

When the auxiliary task improves and the primary task declines, inspect label meaning, resolution, sources, capacity, update directions, and stage. Options include reducing sharing, pretraining before adaptation, revising the auxiliary task, and using outputs from more independent models.

Group tasks when some combinations help. Restrict a task to a particular stage if its value is temporary. [Section 14](benefit.md#14-connect-the-capability-to-the-primary-task-and-handle-conflict) organizes transfer once the scope of sharing and the purpose of each objective are clear.

If related labels can directly provide the required output, revisit Chapters I and V to compare direct construction. If they teach a supporting capability, retain their auxiliary role and judge them by primary-task benefit.

## 8. Use paired, multiview, and multimodal observations

**What does the correspondence between observations establish? Should the model learn common information, complementary information, or cross-view prediction, and which inputs will the final system use?**

### 8.1 Establish the unit and meaning of a pair

A pair may identify the same object, time interval, event, content, or a known relationship. Correspondence can be one-to-one, one-to-many, local, or weak and noisy.

Global pairing establishes an overall association. Local capability depends on the objective, object structure, and learning setup. Determine which local links the evidence supports, adding local anchors if needed. A description may cover only part of an observation, and synchronized records can contain variations from different sources. Record the scope of alignment, omissions, and uncertainty at the resolution the task needs.

Online image–text pairs, descriptions, captions, document structure, and other links can supply auxiliary data at scale. Contrastive Language–Image Pre-training (CLIP) learns matching and transferable representations from naturally paired images and text ([Radford et al., 2021](https://proceedings.mlr.press/v139/radford21a.html)). [Chapter IV](observations.md) establishes how to acquire the pairs and assess their source quality. Data preparation handles cleaning. [Chapter V](supervision.md) determines what supervision each pair supports.

### 8.2 Select objectives for shared and complementary information

| Route | When to consider it | Benefits and costs |
|---|---|---|
| **Matching or contrast between relations** | Pairs establish common content and comparable representations are needed | Learns correspondence directly. Handle the meaning of unpaired records, local detail, and pairing costs |
| **Correlation and common variation** | The views share factors relevant to the primary task | Forms a common representation. Distinguish shared noise and useful factors confined to one view |
| **Cross-view reconstruction or prediction** | One view carries task-relevant clues about the other | Supplies rich supervision. Unpredictable information unique to the target view can impose needless work |
| **Preserve shared and view-specific information** | The task needs common meaning and detail specific to each view | Expands usable information while increasing interface, capacity, and combination requirements |
| **Fix a reliable representation on one side and learn the correspondence** | One existing representation works well and the other side lacks a connection | Limits changes to the existing capability. Information absent from the fixed representation limits transfer |
| **Transfer to the deployed modality** | Training can use pairs while deployment uses a subset of modalities | Reduces potential input requirements. Establish which distinctions the student modality supports |

Deep canonical correlation analysis learns transformations of paired views that maximize correlation, offering an alternative to classifying matches ([Andrew et al., 2013](https://proceedings.mlr.press/v28/andrew13.html)). Correlation captures shared variation. Its task value depends on what varies and how the primary task uses it.

### 8.3 Preserve the meaning of pairs and negatives during alignment

One observation may have several valid descriptions, viewpoints, or time slices. Where the records support them, use multiple positives, local correspondence, set relations, or soft matching. Specify whether a negative means a different instance, failure of an exact correspondence, or a semantic mismatch.

Pairwise classification and relative comparison within a batch organize learning differently. Sigmoid Loss for Language–Image Pre-training (SigLIP) treats each image–text pair in a batch as a binary example ([Zhai et al., 2023](https://openaccess.thecvf.com/content/ICCV2023/html/Zhai_Sigmoid_Loss_for_Language_Image_Pre-Training_ICCV_2023_paper.html)). For normalized image and text embeddings $x_i$ and $y_j$, the individual loss is $-\log\sigma\big(z_{ij}(t\,x_i^{\top}y_j+b)\big)$, where $z_{ij}=1$ for a designated match and $z_{ij}=-1$ otherwise. The model learns the logit scale (inverse temperature) $t$ and bias $b$. Unlike CLIP's batch softmax, the sigmoid term for fixed embeddings and parameters needs no normalization over other records. Its interpretation still depends on positive and negative definitions, unknown relations, and the sampling process.

If pairs are wrong, repeat a meaning, or describe only part of the content, compare filtering, local objectives, leaving some relations unknown, and obtaining other references. Before adding harder negatives, verify that they express a distinction the task needs.

### 8.4 Decide what to align and which view-specific details to preserve

A common space facilitates comparisons of shared meaning. When the primary task also needs detail confined to one view, preserve view-specific representations, a raw-input path, or objectives at several resolutions. Specify what can be discarded before compressing all information into a common representation.

If an existing representation is reliable, it can remain fixed while the other side learns to align. Locked-image text tuning (LiT) fixes an image model and trains the text side ([Zhai et al., 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Zhai_LiT_Zero-Shot_Transfer_With_Locked-Image_Text_Tuning_CVPR_2022_paper.html)). Assess the distinctions preserved by the fixed side and compare updating, replacing, or supplementing it if necessary information is missing.

In cross-view prediction, distinguish shared predictable variation from variation unique to the other side. Predict a relevant subset, represent uncertainty, or use the additional modality for training guidance while deploying the original inputs.

### 8.5 Learn across languages from parallel content and different expressions

Parallel content provides correspondence across expressions while potentially differing in resolution, style, terminology, and omissions. Identify what meaning survives on both sides and what depends on language or context.

Cross-lingual language-model pretraining can combine parallel text in masked prediction so that context in one language helps predict the other ([Conneau and Lample, 2019](https://proceedings.neurips.cc/paper_files/paper/2019/hash/c04c19c2c2474dbf5f7ac4372c5b9af1-Abstract.html)).

Translation, alignment across languages, and task execution in different languages are distinct objectives. If the primary task requires precise terminology, local structure, or a language-specific condition, retain corresponding supervision and evidence from use. [Chapter VI](allocation.md) allocates data and training once the task and language scope are set.

### 8.6 Specify inputs separately for representation learning, primary training, and deployment

Paired records may serve only representation learning, with one side available in primary-task training and deployment. All three stages can also use multiple inputs. Construct primary labels from evidence permitted under [Chapter V](supervision.md). [Ngiam et al. (2011)](https://people.csail.mit.edu/khosla/papers/icml2011_ngiam.pdf) studied such differences in stage inputs and passed the resulting representations to downstream predictors.

When deployment retains multiple modalities, account for missing values, timing differences, acquisition cost, and fusion. When it retains one side, check which capabilities that side can support. Sections 9 and 10 examine cross-modal teachers and privileged information.

Design for the missingness encountered in practice. Dropping a modality artificially during training creates a learning opportunity. Use data to establish whether real missingness depends on the object, input quality, or outcome.

### 8.7 Establish correspondence when pairs are scarce or absent

Some observed pairs can serve as anchors. Shared structure, distributional relationships, known labels, or a reliable teacher may help use the remaining unpaired records. Identify the meanings and conditions covered by the anchors and which correspondences remain uncertain.

Unpaired distribution matching and cycle consistency can supply candidate constraints. [Moriakov et al. (2020)](https://iclr.cc/virtual_2020/poster_B1eWOJHKvB.html) analyzed multiple mappings satisfying the CycleGAN objective under their assumptions. If a particular semantic mapping is required, additional anchors, structure, or task references may be necessary.

When pairing is insufficient, narrow transfer, preserve view-specific information, acquire key correspondences, or first learn each view independently. Choose by the support for the correspondence the task needs and the cost of obtaining more.

### 8.8 Use multiple objectives for capabilities at different resolutions

Cross-modal matching, text generation, localization, masked representation prediction, and self-distillation can serve different primary-task capabilities. Assign each objective a role before deciding what computation and representations to share.

SigLIP 2 combines several objectives and data choices to develop global semantics, localization, and dense features ([Tschannen et al., 2025](https://arxiv.org/abs/2502.14786v1)). Distinguish those resolutions when designing a system, and interpret reported gains in the context of the version and complete recipe.

Strong global matching with weak local performance may call for finer correspondence and targets. When local supervision is expensive and only global comparison matters, a simpler combination may suffice. Select objectives here and allocate data and training opportunities in [Chapter VI](allocation.md).

## 9. Transfer capabilities from teachers and more capable solvers

**Which existing capability should supply a learning reference, what should pass to the student, and how should the design balance reference quality, what the student can learn, and operating cost?**

### 9.1 Define the roles of teacher and student

A teacher supplies a reference that the student must learn to use with the inputs and resources available at deployment. The reference can come from an expert, model, ensemble, rule, solver, search procedure, language model, or tool-using agent. Teacher and student may differ in size, share an architecture, or represent successive training stages or different points in one model's parameter history.

Several teachers may specialize by object or capability. Decide whether to combine their references or give them separate objectives. Before combining them, establish that their events, scales, and conditioning information correspond and account for dependence among sources ([Chapter V, §14](conflict.md#14-combine-sources-and-handle-errors-and-conflict)). If a reference will serve as a primary label, use [Chapter V, §7.2](supervision.md#72-choose-teacher-outputs-for-the-distinction-the-student-must-learn) to establish what it supports. For transfer, choose the part of the reference the student can use and the resolution at which to match it. [Section 1.2](pretext.md#12-distinguish-the-purpose-of-a-task-its-objective-and-its-transfer-route) distinguishes primary supervision, which may stand alone or accompany observed outcomes, from an auxiliary task chosen for its benefit to the primary task.

### 9.2 Choose what to transfer from the capability gap

| Teacher product | Use | Conditions and cost |
|---|---|---|
| **Final answer, action, or solution** | Supervise the same deliverable and compress existing computation | Often accessible. Check how much one result captures about alternatives and uncertainty |
| **Distributions, scores, or rankings** | Teach relative judgments among candidates | Requires access to the values, corresponding output spaces, and clearly defined outcomes and conditioning contexts |
| **Intermediate features or local hints** | Transfer representational structure beyond final labels | Requires correspondence between layers, positions, or dimensions, with added computation and storage |
| **Relationships among objects** | Preserve similarity, distance, order, or adjacency | Allows different internal coordinates. Specify relational scope, resolution, and the cost of forming combinations |
| **Explanations, steps, and evidence for repairs** | Teach decomposition, use of evidence, local judgments, or correction | Distinguish generated descriptions from executed steps, and retain the quality and timing of step evidence |
| **Search evaluations, heuristics, or policies** | Learn reusable parts of an expensive solver in advance | Match task, constraints, search budget, and the range of states |

One teacher can produce several references. The student can learn just the portions suited to its inputs, capacity, and role at deployment.

### 9.3 Choose hard outputs, soft references, and coverage of plausible solutions

A black-box system can often supply hard outputs for direct supervision of the same target. Soft distributions and scores retain the teacher's judgments about other options, as in classical knowledge distillation ([Hinton et al., 2015](https://arxiv.org/abs/1503.02531)). A common objective combines cross-entropy (CE) on observed labels with the Kullback–Leibler (KL) divergence between the softened teacher and student distributions:

$$
\mathcal{L}=(1-\lambda)\,\mathrm{CE}\big(y,\,p_s\big)+\lambda\,\tau^{2}\,\mathrm{KL}\big(p_t^{(\tau)}\,\big\|\,p_s^{(\tau)}\big),\qquad p^{(\tau)}=\mathrm{softmax}(z/\tau).
$$

Here $y$ is the label, $p_s$ the ordinary student prediction, $p_t^{(\tau)}$ and $p_s^{(\tau)}$ the softened teacher and student distributions, $z$ the respective logits, and $\lambda$ the mixing weight. A temperature $\tau>1$ flattens the distribution and reveals relative preferences among less likely classes. In the high-temperature approximation, the soft-target gradients scale roughly as $1/\tau^{2}$. Multiplication by $\tau^2$ helps keep the relative magnitude of the two terms comparable as temperature changes. This form needs the teacher's logits or a complete distribution from which the softened probabilities can be obtained. With an answer-only interface, use hard outputs or estimate the response distribution from repeated samples when sampling is available.

Check numerical access, correspondence between classes, tokens, actions, or candidates, and equivalence of conditioning contexts. Interpret transformed scores for their learning purpose. Probability meaning and calibration require evidence appropriate to the task.

When several outputs are valid, compare distributions, sets, rankings, or multiple procedures. Policy distillation transfers action selection to another model ([Rusu et al., 2016](https://arxiv.org/abs/1511.06295v2)). The primary task and resources determine the number of solutions, candidate range, and choice of references.

### 9.4 Choose between feature matching and relational transfer

Intermediate features can guide a student toward local evidence or information at a particular level. FitNets uses hints from teacher hidden layers and a mapping for the student, providing a transfer point beyond the output ([Romero et al., 2015](https://arxiv.org/abs/1412.6550v4)).

If internal features differ but useful relative structure is shared, transfer relations among examples or local objects. [Park et al. (2019)](https://openaccess.thecvf.com/content_CVPR_2019/html/Park_Relational_Knowledge_Distillation_CVPR_2019_paper.html) use distances and angles in relational knowledge distillation, allowing transfer without coordinate-by-coordinate agreement.

Fine matching can constrain a student more strongly than its capacity or task warrants. Compare local hints, relationships, temporary guidance, and a more independent student. Select the resolution by primary-task benefit and leave the mapping implementation to the modeling method.

### 9.5 Evaluate teacher quality and student learnability separately

A teacher may use richer inputs, greater capacity, a complex process, or states that the student rarely visits. Assess both the quality of the references and how much the student can absorb.

[Cho and Hariharan (2019)](https://openaccess.thecvf.com/content_ICCV_2019/html/Cho_On_the_Efficacy_of_Knowledge_Distillation_ICCV_2019_paper.html) examined teacher performance, student capacity, and distillation outcomes under their experimental conditions. Compare a more suitable teacher, a different resolution of supervision, training stages, combinations of references, or a different student interface.

Judge the student on the primary task under target conditions. [Furlanello et al. (2018)](https://proceedings.mlr.press/v80/furlanello18a.html) observed students outperforming teachers of the same architecture on the tasks studied. Evaluate the reference source and the attainable student performance independently. Primary supervision, specialization, data coverage, and the training procedure can all contribute.

### 9.6 Select which parts of offline solving or search to learn in advance

An offline solver can provide final solutions, candidate evaluations, feasibility relations, local improvements, values, policies, or search heuristics. Decide whether deployment should return a result directly or use learned guidance to reduce per-instance search.

Expert Iteration connects learning with search. Search supplies an improved policy reference, and the learned policy then assists later search ([Anthony et al., 2017](https://papers.neurips.cc/paper_files/paper/2017/hash/d8e1344e27a5b08cdfd5d027d9b8d6de-Abstract.html)). Evaluate the independent student, the deployed combination with search, and the quality of references produced with each iteration's budget.

When a solver already returns the required optimum, learning may reduce deployment cost or increase the number of tractable instances. When solution quality can improve, compare better references and joint systems. Use [Chapter V](supervision.md) to distinguish an exact optimum, a finite-budget result, and a heuristic output.

### 9.7 Cover states the student actually reaches

Teacher demonstrations and student-generated outputs can lead to different prefixes, states, and combinations of errors. If the teacher can judge a state the student reaches, its guidance there can teach the student how to continue.

[Agarwal et al. (2024)](https://arxiv.org/abs/2306.13649v3) study on-policy distillation using teacher token distributions at student-generated prefixes. Check the teacher's ability on those states, access to its distributions, correspondence of output spaces, the student's initial performance, and the cost of querying the teacher.

Specify why the route is needed and what to transfer. [Chapter VI](allocation.md) determines which states to query, how many queries to make, when to refresh them, and how to maintain necessary coverage.

### 9.8 Decide what to retain by comparing the student and the complete solution

Deployment may retain the student alone or continue to use a teacher, tool, explanation, or search. Compare latency, cost, update dependencies, and delivered quality for each route.

If better teachers produce little student benefit, examine differences in inputs, reference difficulty, capacity, state coverage, and the resolution of transfer. If the student closely matches the teacher but the primary task gains little, check whether the reference actually improves the capability in question.

Retain useful local guidance, reduce unnecessary matching, use the teacher in selected stages, or end the route. Judge each change on the deployed path and total investment.

## 10. Use additional information during training to help the deployed model

**What role should additional information play during training, which regularities can a student learn from its deployment inputs, and which dependencies must the final system retain?**

### 10.1 Identify what the extra information provides

Additional information available during training can include extra measurements, synchronized modalities, expert descriptions, later outcomes, complete states, observations of other participants, or results of a more thorough solver. Specify whether each helps confirm outcomes, identify factors, construct representations, judge difficulty, or estimate value.

These sources differ in timing and correspondence. A later outcome can supervise training, a complete state can inform evaluation during training, and a paired modality can reveal shared structure. Explain the contribution of each role separately.

When the additional information can also arrive before prediction, compare using it directly with using it only to train the model. Use [Chapter XII, §2](../inference/retrieval.md#2-choose-a-source-and-an-input-form-for-the-specific-gap) to choose the deployment source and input form. If obtaining it requires a decision based on an earlier observation, use [Chapter XVI, §5](../interaction/information.md#5-decide-whether-one-additional-observation-is-worthwhile) to weigh the benefit of another request against its cost. The alternatives below specify what the model can learn from that information during training.

### 10.2 Compare five uses of extra information

| Use | How the information contributes | Conditions and tradeoffs |
|---|---|---|
| **Improve the teacher reference** | A teacher reads the extra information, and a student learns outputs, relations, or representations from deployment inputs | The reference must be useful and the student's inputs must support transferable regularities. Building and querying the teacher costs resources |
| **Provide another prediction target** | The student predicts a relevant part of the information or its representation | The input must support the selected content, and learning it must develop a primary-task capability |
| **Guide cross-modal correspondence** | Paired records transfer features of an established modality | The correspondence must hold and the deployed modality must support the distinction. Handle local discrepancies |
| **Support evaluation or quality judgments in training** | Extra information helps estimate value, difficulty, or feedback quality | Evaluation must match the policy, objective, and conditions. The deployed model need not predict all the extra information |
| **Remain in the deployed solver** | Include the source among the real inputs or retain an auxiliary component | Timing, cost, and permissions must allow its use. Assess the benefit with all runtime dependencies |

Generalized distillation connects distillation with privileged information. A teacher can use an extra representation to form a reference from which a student learns using its own inputs ([Lopez-Paz et al., 2016](https://leon.bottou.org/publications/pdf/iclr-2016.pdf)). This separates construction of a good reference from selection of what to transfer.

Identify the role in the actual system. The extra information can guide the primary task directly, define another prediction task, constrain existing features, support evaluation during training, or participate in deployment.

### 10.3 Determine what the deployment inputs can support

Additional information may reveal a regularity in the student's inputs or resolve an instance-specific difference visible only in the additional measurement. The first can guide learning. For the second, retain uncertainty conditional on what the student sees, or obtain a permitted new observation.

Consider a fixed numerical teacher output $T(X,Z)$ with finite second moment. Suppose training and evaluation use the same distribution, squared error measures the match, and the student function class can express the population optimum. The best fit using only the deployment input $X$ is

$$
f^*(X)=\mathbb{E}[T(X,Z)\mid X].
$$

This conditional mean describes the student's optimum for matching the teacher. Primary-task benefit also depends on the relationship between the teacher and the true target. Discrete actions, structured outputs, and representation transfer require analysis under their own objectives. A distribution, relationships, a predictable subset, or a training-time evaluator may use the extra information more effectively.

### 10.4 Choose cross-modal guidance or prediction of extra content

With paired observations and a reliable capability in another modality, guide the deployed modality with that capability's representations or relations. [Gupta et al. (2016)](https://openaccess.thecvf.com/content_cvpr_2016/html/Gupta_Cross_Modal_Distillation_CVPR_2016_paper.html) studied transfer from a modality with supervision to another modality through cross-modal distillation.

Directly predicting the extra measurement supplies a concrete target. It can also demand details irrelevant to the primary task or difficult to infer from the student's input. Compare predicting relevant attributes, coarse structure, or teacher features, then evaluate primary-task results.

If a crucial distinction is absent from the target modality, compare adding a permitted input, representing uncertainty, or revising the deliverable. If the distinction is present but difficult to extract, an auxiliary objective can focus learning. Chapters IV and V establish correspondence, quality, and coverage.

### 10.5 Use additional state in a training-time evaluator

Extra information can help evaluate an action, policy, or output. The evaluator guides a model that acts from deployment inputs, without requiring that model to predict everything the evaluator sees.

An asymmetric actor–critic can give the critic richer state information in training while the acting policy uses deployment observations. Centralized training with decentralized execution can similarly give a multi-agent critic broader joint information ([Pinto et al., 2018](https://www.roboticsproceedings.org/rss14/p08.html); [Lowe et al., 2017](https://proceedings.neurips.cc/paper/2017/hash/68a9750337a418a86fe06c1991a1d64c-Abstract.html)).

Specify what the evaluator estimates, which policy and future process it assumes, and what each actor actually knows at deployment. Match joint states, actions, timestamps, and versions. The modeling method handles estimation and training.

### 10.6 Match evaluator information to the conditions of the policy

A richer state can help evaluation, yet value depends on how the actor uses its history. Under partial observability, different histories can lead to the same underlying state and to different subsequent decisions.

[Baisero and Amato (2022)](https://www.ifaamas.org/Proceedings/aamas2022/pdfs/p44.pdf) analyze difficulties with a state-only value in this setting and examine conditioning a critic on both history and state. Retain the history, policy, and objective information required to determine future behavior.

Establish the contribution of the extra state, correctness of the value estimate, and eventual policy benefit separately. The modeling method examines bias, variance, and implementation conditions. Evaluate the actor using what it can read at deployment.

### 10.7 Test training-time guidance on the actual deployed path

A complete process, a future outcome, or more thorough offline computation can produce supervision. At each prediction time, restrict student inputs to information available then. Record separately what the reference used and what the student read.

Remove training-only branches and evaluate the primary task with its retained components and real inputs. Include a teacher, extra measurement, or tool in the deployed system's cost if it must still be called. When state comes from a simulator, check which regularities correspond to real operating conditions.

If only the additional branch performs well, change the transfer target, location of sharing, training stage, or available deployment information. If the deployed student shows sustained benefit, define the scope according to cost and maintenance needs.

## 11. Use explanations, process supervision, and tool tasks

**Which explanations, steps, or tool skills are worth learning beyond the final result, how will they help the primary task, and must the model still execute the process at deployment?**

### 11.1 Choose the point of process supervision from the capability gap

Possible targets include finding evidence, identifying factors, decomposing tasks, setting subgoals, making local judgments, selecting tools, specifying arguments, interpreting results, locating errors, and making repairs. Link each proposed target to the primary-task step it should improve.

Experts, existing records, large language models (LLMs), agents, rules, and offline executions can supply these products. [Chapter V](supervision.md) defines what they represent and how to verify them. Compare their value as auxiliary tasks, training constraints, teacher guidance, or intermediate results used at deployment. If delivery depends on producing an intermediate result for each request, carry that requirement into [Chapter I, Section 4](../formulation/targets.md#4-approach-3-learn-intermediate-results-for-a-subsequent-solver).

Supervising a whole process provides structure but increases the costs of acquisition, correspondence, execution, and checking. If the gap is local, compare focused supervision with learning a complete trajectory.

### 11.2 Distinguish four uses of explanations

| Use | Learning and deployment | What to compare |
|---|---|---|
| **Teacher input during training** | The teacher reads the explanation to construct a reference. The student learns from its own inputs | Additional regularities, teacher quality, and what the student can learn |
| **Separate auxiliary output** | Predict the result and explanation in training. Deployment can call the result path alone | Shared capabilities, conditions for independent calls, and direct prediction quality |
| **Intermediate process at inference** | Generate an explanation or steps on each call before producing a result | Latency, propagation of errors, and quality of the whole process |
| **Evidence for checking and correction** | Use evidence or steps in an explanation to evaluate and repair a result | Basis for the judgment, coverage, and availability of feedback |

Specify whether an explanation should teach evidence, constraints, decomposition, or repair. Preserve the provenance and quality of generated explanations, expert rationales, and records of actual execution.

### 11.3 Improve direct predictions through auxiliary explanation

An explanation can supply information beyond a label while sharing a representation with direct prediction. For this route, the result path must be able to run independently under intended deployment conditions.

[Hsieh et al. (2023)](https://aclanthology.org/2023.findings-acl.507/) elicit rationales from an LLM and use separate task prefixes for label prediction and rationale generation. The label path reads the original input and can be used on its own at deployment. Auxiliary explanation training and explanation generation on each prediction can therefore be considered separately.

Check whether the explanations express factors relevant to the primary task and whether the deployment inputs support them. Longer or more fluent explanations and lower auxiliary loss describe the explanation task. Retention depends on the performance and full cost of the chosen result path.

### 11.4 Learn reusable procedural skills from trajectories

A trajectory can contain requests, observations, actions, tool responses, checks, repairs, and termination. Learn the whole process or derive local targets for planning, interpreting observations, or recovering from an error.

AgentTuning filters interaction records using task-specific criteria and combines them with general instruction training ([Zeng et al., 2024](https://aclanthology.org/2024.findings-acl.181/)). Preserve the generation, execution, and filtering conditions for each type of trajectory.

A useful individual step, successful process completion, and a correct final result are distinct judgments. Retaining good local steps, learning recovery after failure, and using complete demonstrations all need appropriate supervision. [Chapter VI](allocation.md) selects the states and segments.

### 11.5 Decide whether to learn tool use or absorb tool outputs

A tool can provide facts, computation, retrieved content, checks, or solver references in training. The student may learn reusable regularities from those outputs or learn when to call a tool, how to specify arguments, and how to interpret a response.

Toolformer builds training data by proposing, executing, and filtering application programming interface (API) calls. Requested tools still execute at inference ([Schick et al., 2023](https://proceedings.neurips.cc/paper/2023/hash/d842425e4bf79ba039352da0f658a906-Abstract-Conference.html)). Include both the learned ability to call tools and the external tool dependencies in deployment.

For an independent student, specify which tool products can become learnable targets. Dynamic facts, current external state, and required operations still need sources or mechanisms available at deployment.

### 11.6 Preserve timing, environment, and general capabilities

Each procedural target must correspond to what the actor knew at the time. An offline teacher can inspect the complete process to evaluate it. When imitating a particular action, give the actor the history available at that step and exclude later observations.

Tool and environment versions can change valid actions, return formats, and success conditions. Limit the interpretation of training data accordingly. For transfer across environments, compare shared skills, interfaces requiring updates, and adaptation cost.

Specialized process learning may change general answering, stopping, and calling behavior. Specify which existing capabilities the primary task must retain. Compare retaining related tasks, restricting sharing, and staged transfer. [Chapter VI](allocation.md) sets their budgets.

### 11.7 Revise the objective using the path that delivers the result

If explanation quality improves while direct result quality stays flat, inspect the explanations, shared components, and connection to the main output. If the gain requires a long process or a live tool, assess the full operating configuration.

If local operations succeed but completion is poor, examine transitions between states, preconditions, recovery, and termination. Add a corresponding auxiliary task, obtain feedback on the current state, or revise decomposition. Earlier chapters govern the structure of inference itself.

Once an auxiliary process has developed a stable capability, retain the useful part. Recheck its objectives and guidance when the records or runtime interfaces change.

## 12. Use consistency, domain knowledge, and governing relations as constraints

**What additional learning requirements follow from known relationships and mechanisms, where should they apply, and how can the design keep them consistent with observations and operating requirements?**

### 12.1 Build an objective from a relationship that can hold

An extra objective can ask a model to predict additional content or require existing outputs to satisfy a relationship across conditions. A relational constraint and a predictive objective can act on the same output or representation.

Compatible views may require consistent results. A known transformation may imply a specified output change. Local and global predictions may need to agree, labels at different levels may need to be compatible, and order, monotonicity, or a governing relation may need to hold. Identify the objects, variables, times, and scope involved.

Chapters I–III establish required task properties. [Chapter V](supervision.md) explains how rules and observations support constraints. Decide here whether to use a relation as an extra objective and which capability it should develop. General weight regularization and settings for numerical stability belong to the modeling method.

### 12.2 Choose between consistency and self-training, or combine them

A consistency objective requires compatible predictions for a particular object under specified changes. Self-training uses model predictions as references for further learning. Either can operate alone, or they can work together. [Chapter V](supervision.md) establishes what a primary-task pseudo-label means. Specify here which transformation property learning should preserve.

FixMatch uses a confident prediction under weak augmentation as a pseudo-label for the strongly augmented input ([Sohn et al., 2020](https://proceedings.neurips.cc/paper/2020/hash/06964dce9addb1c5cb5d6e3d9838f733-Abstract.html)). For an unlabeled record $u$, compute $q=p(y\mid\alpha(u))$ under weak augmentation. If $\max q\ge\tau$, use $\arg\max q$ as the target in the cross-entropy loss on the strongly augmented $\mathcal{A}(u)$. The paper used $\tau=0.95$. Lowering the threshold admits more examples, including less confident predictions, and can admit more erroneous labels. Confident mistakes can already pass a high threshold and be reinforced. Check which information each augmentation preserves and whether the selected predictions are valid references under both conditions.

A few labels may establish the direction of learning, with unlabeled records extending its reach. Address confident errors, changes in class composition, out-of-scope records, and answer-changing transformations separately. Change the reference source or transformation range, retain unknown relationships, or restrict consistency to supported cases. [Chapter VI](allocation.md) sets selection counts and training frequency.

### 12.3 Anchor consistency in primary-task evidence

Identical predictions satisfy agreement, yet labels, reliable anchors, structure, or a mechanism must establish what both predictions should express. Repeated use of a wrong reference can make the error more consistent.

Specify which irrelevant differences should disappear and which differences should affect the result. Uncertain relations may warrant weaker, local, or distributional constraints. Where a transformation changes the answer in a known way, use equivariance or conditional prediction.

To extend primary supervision, compare consistency with reconstruction, cross-view prediction, and related tasks. Consistency inherits existing task judgments more directly. Other objectives can extract different information from raw records. Label quality, input structure, and the capability gap guide the choice.

### 12.4 Turn domain knowledge into testable learning requirements

Knowledge can specify class hierarchies, composition, order, bounds, logical compatibility, conservation, or other mechanisms. Identify exact relations, conditional relations, approximations, and measurement error.

Use that knowledge to construct an auxiliary prediction, constrain several outputs, specify which variation a representation should retain, or measure deviation from a mechanism. Use a reliable local relation within its scope and retain the conditions and exceptions of a wider rule.

If the user requires every result to satisfy a hard constraint, enforce it in the structure, solver, or checking procedure. Auxiliary learning may reduce violations, improve approximate solutions, or lower correction costs. Evaluate the complete solver to determine its contribution.

### 12.5 Compare fitting observations and reducing a mechanism residual

When known equations, boundary conditions, and initial conditions describe the task, observations and residuals of those equations can jointly supervise learning. Physics-informed neural networks (PINNs) combine these sources of constraint ([Raissi et al., 2019](https://doi.org/10.1016/j.jcp.2018.10.045)).

Specify known quantities, unknowns, parameters, measurement errors, and the valid range of the equation. Incorrect parameters, an omitted process, or changing conditions can place the mechanism in conflict with observed outcomes. Depending on the cause, acquire more observations, estimate the unknown quantity, or revise the mechanism.

A small residual at finitely many points supports a fit at those points under those conditions. Quality across the domain, boundary behavior, and feasibility of every delivered result each require appropriate solver and validation evidence. If solving the equation is itself the deliverable, return the complete task design to [Chapter I](../formulation/targets.md). [Chapter III, Section 11.5](../formulation/properties.md#115-enforce-physical-relationships-at-the-level-where-they-hold) discusses how physical relationships enter the solver. Here the mechanism supplies an additional objective for an established primary task.

### 12.6 Distinguish a flawed mechanism, a learning difficulty, and an objective tradeoff

If observations and the mechanism are difficult to fit together, check that they describe the same conditions, units, variables, and noise. When the relationship is sound but hard to learn, inspect objective scale, expressive capacity, numerical conditions, and training.

[Krishnapriyan et al. (2021)](https://proceedings.neurips.cc/paper/2021/hash/df438e5206f31600e6ae4af72f2725f1-Abstract.html) identified optimization difficulties from soft constraints for the equations they studied. The validity of the mechanism and the feasibility of learning the combined objective are separate questions. The modeling method handles the numerical diagnosis and remedies.

Compare selected constraints, conditional use, learning in stages, explicit unknown parameters, or a more appropriate solver. If a relation is easy to satisfy but brings little benefit, check whether it constrains the missing capability.

### 12.7 Retain a constraint where it benefits the primary task

A useful constraint may stabilize a required property, reduce violations within its applicable range, improve generalization, or lower correction costs. Choose evidence relevant to delivery and count the extra training and maintenance costs.

If it rewards trivial agreement, erases critical distinctions, or reinforces bad references, revise the relation or anchors, or narrow its scope. When the rule no longer contributes to learning, retain necessary runtime checks and end the auxiliary objective.
