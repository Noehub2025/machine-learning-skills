# First predictions and few examples

Chapter XV · [§§1–6](sharing.md) · §§7–9 · [§§10–13](adaptation.md) · [§§14–16](revision.md)

## 7. Make first predictions and handle cold start with existing capabilities

**What can an already trained capability deliver when a new entity, source, or task first needs an answer? Which differences must wait for support or later feedback?**

### 7.1 Specify what is new at the first answer

Cold start describes an information condition. A result is due before some entity- or task-specific history, labels, statistics, or parameters have been established. Identify what is missing and what common capabilities remain. Distinguish a new identity for an existing task, a new source for known inputs and targets, new categories or objects, and a change of target, decision rule, or output meaning. The first two require checking transfer. The latter two also require an interface that expresses the result.

A new identity may have recognizable attributes. An entity involving unfamiliar concepts can require descriptions, support, or another capability. Inventory the first input, readable attributes, source description, class descriptions, authorized history, and available support labels. Labels arriving later belong to subsequent adaptation.

### 7.2 Use shared capabilities and readable attributes for the first answer

With an unchanged target and a supported input interface, compare the existing model with fixed parameters using current observations, attributes, source conditions, and learned common relationships. An identifier can retrieve records when they exist. A new one needs attributes, a learned group relationship, or predefined shared state. Models relying on entity embeddings, history statistics, or individual calibration need valid missing-input behavior. Distinguish absent history, an observed count of zero, and an unobserved outcome.

A common route limits first-use dependencies and maintenance. Its reach depends on what the attributes and existing knowledge express. If a difference can only be identified from the entity's own feedback, state what future evidence will support that personalization.

### 7.3 Use task descriptions and semantic interfaces for new requirements

Existing models may interpret task instructions, field definitions, class names, or natural-language constraints. Instruction tuning studies descriptions for transfer to unseen tasks. Joint image–text representations support zero-shot comparisons between images and textual class descriptions ([Wei et al., 2022](https://research.google/pubs/finetuned-language-models-are-zero-shot-learners/); [Radford et al., 2021](https://proceedings.mlr.press/v139/radford21a.html)).

Check whether the interface conveys the object, class distinctions, output granularity, units, permitted answers, and constraints. Add definitions or boundary descriptions where labels alone are insufficient. Verify capability for fine localization, joint constraints, or a required probability interpretation. Listed class names support comparisons among those classes. Open-set tasks need handling for an unlisted correct answer. Preserve the distinction between similarity and conditional generation scores and verify calibration for the specified event and candidate set when decisions need probabilities.

Define what is counted as zero-shot. A target task without labeled support can still use pretrained knowledge and current authorized descriptions. This can save target data and updating when capability, semantics, and conditions match. Rules identifiable only from labeled examples belong in Section 8 or 10.

### 7.4 Reuse stable representations with established readouts

Direct prediction can use a frozen representation and an already trained or explicitly computed readout. Keep versions, preprocessing, and target meaning compatible. Building a small head on a frozen model is a development alternative to broader fine-tuning. Direct deployment requires the head to exist. New classes, units, or targets can require new mappings. Fitting a readout from current examples is within-task adaptation and incurs work.

Preserve granularity and visibility. Whole-object, local, and temporal representations support different targets. Early pooling may discard necessary variation. Compare earlier features or additional original fields under actual first-use inputs. Check what the representation retains, how well a simple readout performs, and what changing the representation adds. [Chapter VIII](../models/families.md) specifies the readout model and [Section 10](adaptation.md#10-update-parameters-or-statistical-state-from-authorized-target-data) covers parameter updates.

### 7.5 Define behavior when specialized information is missing

Specify inputs for missing source identifiers, unknown classes, absent or short history, and unseen combinations. A common branch, parent condition, explicit missingness, attribute description, or authorized default needs to be supported by the model. When a source identifies measurement or task conditions, provide an alternative that uses actually visible information if its identity is absent.

For partial records, define the first-use fields and what changes when more arrive. Check the unknown-identity entry under real cold-start conditions. Removing history from a model that relied heavily on it in training may change the task materially. Compare a separate first-answer branch, training a shared model with actual visibility, or an existing model that accepts the available input.

### 7.6 Design initial performance and post-feedback gains separately

Choose the first answer from evidence already available. Identify when later outcomes, human judgments, or tool returns may enter history, support, or updates. [Chapter V](../data/supervision.md) defines the meaning of delayed, selective, or action-dependent feedback. Retaining the model's prediction, treating it as a candidate for checking, and learning from a verified outcome are distinct. Preserve that distinction in records.

A one-off request cannot benefit from later feedback on its own answer. Repeated entities can benefit on subsequent requests. Compare preparation costs with uses remaining in a short-lived task. If the first answer lacks a necessary fact, specify the authorized route for additional observations, another capable responder, referral, delay, or partial delivery. Chapters [XIV](routing.md) and [XVI](../interaction/history.md) choose recipients and active acquisition.

### 7.7 Assess direct reuse under actual first-use conditions

Evaluate the exact information available for a new identity, limited history, new source, or new label interface. Quality after extensive history describes another stage. Localize failure. Improvement from a task description suggests better semantics. A good representation with an unusable head suggests a new mapping. A missing observation calls for more evidence.

Cost the complete first answer, including model and head loading, encoding, instruction processing, tools, and checks. A route with no parameter updates can still need a large base or long context. Retain a qualifying deployment as the reference. Resolve a missing visible condition, then consider support for entity-specific evidence or parameter updates for stable representational or mapping limits.

### 7.8 Choose the next adaptation mechanism from the remaining gap

| Remaining gap | Candidate route | Conditions to establish |
|---|---|---|
| Shared capability suffices but task or entity condition is missing | Add attributes, instructions, or conditions to the fixed capability | Timely availability and correct interpretation |
| Existing history or support explains the difference | Read it or construct support sets, prototypes, or task representations | Visibility before prediction, target semantics, and scope |
| Target observations support a local mapping or correction | Update a readout, adapter, statistic, or allowed parameter | Evidence, owner, preparation cost, and acceptance |
| Many related tasks face similar limited data | Learn in advance how to use that evidence | Representative historical tasks and a gap after strong transfer baselines |
| Essential evidence arrives only after first use | Retain the initial route and adapt after feedback | Feedback timing, future uses, and persistence scope |

Deliver the first-use input, existing capability, behavior without specialized information, and the arrival conditions that activate later adaptation.

## 8. Use history, support records, and task demonstrations as inputs

**How should already available task or entity information change a prediction? Which information becomes task state, and can input-based adaptation meet the requirement?**

### 8.1 Identify what each type of information should change

Entity history can supply state, preferences, and past outcomes. Labeled support establishes input–target pairs. Demonstrations can convey format, class meaning, or a local rule. Instructions identify the task. Specify which part of prediction each should change.

*Support* means authorized information available before the query prediction. It can include labeled pairs, unlabeled inputs, attributes, or a description. Its count, meaning, and timing determine what it establishes. Unlabeled observations can reveal structure or distribution, while label mappings require labels, rules, semantics, or equivalent reliable evidence. Use a whole batch only when jointly available and permitted. For a stream use records available by that instant.

[Chapter XII](../inference/retrieval.md) obtains and organizes information. Here choose how the prediction mechanism uses it through inputs, a support set, or a task representation. Weights can remain fixed while predictions depend on new information.

### 8.2 Choose the mechanism that consumes support

| Mechanism | Use of current evidence | Conditions and costs |
|---|---|---|
| Instruction- and example-conditioned prediction | Provide instructions, demonstrations, and query for generation or scoring | Model can interpret the interface. Repeated reading costs context, and organization affects quality. |
| Support matching, distances, or prototypes | Encode support and query in a common space and compare neighbors or class representatives | Target distinctions and labels align. Representation, metric, and sparse-support errors matter. |
| Observation set to task representation | Encode support into state and combine it with each query | Related tasks, supported observations, and enough capacity to retain required information |
| History-based personalization | Condition on relevant entity records, preferences, and state | Reliable linkage, current relevance, freshness, and state upkeep |

In-context learning uses instructions or examples as input, often with fixed deployment weights ([Brown et al., 2020](https://proceedings.nips.cc/paper/2020/hash/1457c0d6bfcb4967418bfb8ac142f64a-Abstract.html)). Prototypical Networks construct class representatives. Conditional Neural Processes encode and aggregate a set of observations for conditional prediction ([Snell et al., 2017](https://papers.nips.cc/paper/2017/hash/cb8da6767461f2812ae4290eac7cbc42-Abstract.html); [Garnelo et al., 2018](https://proceedings.mlr.press/v80/garnelo18a.html)). For class $k$, the prototype is $c_k=|S_k|^{-1}\sum_{(x_i,y_i)\in S_k}f(x_i)$, and query scores give $p(y=k\mid x)\propto\exp[-d(f(x),c_k)]$. Adding a class with labeled support requires a new mean in the existing space and no weight update.

These interfaces need not be linguistic. Match support content, modality, and consumer before deciding whether to train a dedicated encoder, matching function, or history model.

### 8.3 Select support for its task use

Identify what remains unknown about the task or entity when the first query arrives. A new class may need a label definition and a mapping to the output. A local decision boundary may need labeled examples on either side. A preference or formatting rule may be clear from an instruction. Specify which distinctions the support must establish and which predictions can use it.

Choose support that the mechanism in §8.2 can use. If a class contains several distinct modes, compare a single prototype with several representatives or local matching. Check class coverage, imbalance, outliers, and conflicting labels. If examples will enter a prompt, use [Chapter XII, §8.4](../inference/context.md#84-select-examples-by-task-relationship-and-benefit-to-the-consumer) to select them from the records available for that request. Examples that work for distance-based matching may work poorly as prompt text. Recheck their usefulness after a change to the model, label definitions, or compression.

### 8.4 Preserve support targets, sources, and availability times

Align fields, label meanings, units, and output spaces. Identical numeric labels or names can refer to different targets across tasks. Preserve task-local maps, class descriptions, and decision criteria. For historical records distinguish event time, outcome formation, and actual access. Use the last to determine availability. A new outcome can enter support for later predictions.

A language model or agent can extract relevant history, formulate instructions, generate demonstrations, and organize feedback. An agent with access to task records can also retrieve related tasks. Document teacher source and reliability under [Chapter V](../data/supervision.md) and retain program, tool, or rule verification where applicable. Define treatment of conflict and claims needing stronger evidence. A teacher may use richer records if its derived artifact is authorized and available before prediction. Cost occasional preparation separately from per-request teacher calls. Direct answers from a teacher also involve [Chapter XIV](routing.md)'s multi-responder choice.

### 8.5 Organize context around what the model can use

Choose support count, order, grouping, format, and compression. Delimit instructions, demonstration inputs and outputs, and query. Preserve consistent label mappings and formats, desired order invariance for sets, and sequence and gaps for temporal histories.

Example order affected tested language-model classification tasks ([Lu et al., 2022](https://aclanthology.org/2022.acl-long.556/)). Many-shot experiments examine the conditions in which large numbers of examples help in long contexts ([Agarwal et al., 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/8cb564df771e9eacbfe9d72bd46a24a9-Abstract-Conference.html)). Compare whether additional records supply information or coverage, or increase cost and interference. Before compression identify rare consequential conditions, local class maps, changes over time, and source conflicts. Compare summaries, prototypes, and task representations on actual prediction quality, update cost, and latency. [Chapter XII](../inference/retrieval.md) handles context organization and [Chapter XIII](../inference/reuse.md) caching.

Complete examples demonstrate mappings. Verified intermediate explanations can convey rules, while templates may convey mainly format. Choose by the intended gap and use independent checks to identify what explanations or further examples improve.

### 8.6 Personalize from relevant history and current requirements

Define the intended distinction, such as preference, expression, knowledge, behavior, or measurement baseline. State which historical content should influence which output and how the current explicit request constrains it. Retrieve relevant records, condition on structured attributes and preferences, or maintain an entity representation. LaMP investigates profile retrieval for language-model personalization, including lexical, semantic, and recency-based choices ([Salemi et al., 2024](https://aclanthology.org/2024.acl-long.399/)).

With little history, retain shared capability and use limited local corrections. Recompare specialized conditioning as records accumulate. Define when new information supersedes old preferences or environments and which attributes persist. Historical behavior can reflect offered choices and past decisions. Use [Chapter V](../data/supervision.md)'s feedback interpretation when treating it as supervision.

### 8.7 Distinguish fixed parameters from changing task state

Demonstration context, entity history, support sets, prototypes, compressed task state, and reusable encodings can change without a parameter update. Give each a scope and lifetime. Release one-off support after a request, update support or its representation within an ongoing task, or reuse filtered history for a returning entity. Check compatibility of prototypes and encodings after a representation or base-model update.

Input-based adaptation can use new information without fitting weights, at the cost of reading, selecting, encoding, maintaining state, and propagating erroneous records. [Section 13](adaptation.md#13-define-the-scope-reuse-and-reset-of-adaptation-state) gives ownership, versions, reuse, reset, and recovery. Identify the state each mechanism requires now.

### 8.8 Compare the gain from support with the cost of repeated use

Consider support as input for quickly changing evidence, short tasks, restricted parameter updates, or capable few-shot models. It keeps records close to their use and makes replacement straightforward. Repeated reading, limited context, weak matching, and bounded state capacity can constrain it.

For a frequently repeated task with stable support, compare fitting a readout or adapter. At 32 examples of about 150 tokens each, each call reads about 4,800 extra tokens. A one-time adaptation costing the equivalent of 20 million input tokens breaks even after roughly 4,200 calls if it removes all that reading and other costs are equal. [Chapter XIII, Section 13.2](../inference/cost.md#132-use-valid-reuse-to-estimate-break-even-volume) gives the general comparison. Include refitting for changing support. If representations lack required distinctions, compare parameter updates. Section 9 examines learning a repeated support-use procedure across tasks.

Hold the query fixed and assess what support changes. Check contributions of accurate labels, instructions, relevant history, and class coverage, including whether outputs follow a changed task rule. Distinguish genuine conditioning from success based on prior knowledge. Compare initial and recurring costs. If available evidence goes unused, inspect the consumer and task mapping. If evidence is missing, revisit observation or supervision. Deliver support type, selection, interface, state scope, and triggers for another mechanism.

## 9. Learn in advance how to use limited new information

**When related tasks repeatedly arrive with little support, is adaptation itself worth learning? Should the project learn a representation, a support-to-prediction mapping, an initialization, or a within-task solver?**

### 9.1 Consider meta-learning for recurring adaptation needs

*Meta-learning* learns how to adapt across tasks. Consider it when related tasks share capabilities but each newcomer offers limited records and has a restricted first-answer or adaptation budget. Few-shot describes the evidence, not how the capability was trained. Compare existing pretrained models, stable representations, instructions, simple readouts, and ordinary local fitting as competitive few-shot alternatives.

Define the goal, such as first prediction, quality after a fixed support count, performance after limited updates, or total delivery cost across tasks. Few unrelated historical tasks or ample future target data weaken the case for expensive meta-training. A suitable already meta-trained model may only need a support interface. A stronger pretrained base can also close the original gap. Reassess the development needed against the actual options.

### 9.2 Define an executable adaptation episode for each task

Specify task inputs and outputs, initial evidence, support set, allowed updates, and queries used to assess adapted performance. Support plays the role available in deployment. Query outcomes teach or evaluate the procedure. Model-agnostic meta-learning (MAML) optimizes initialization for query outcomes after support updates. MetaICL instead places same-task demonstrations in the input and trains on subsequent examples ([Finn et al., 2017](https://proceedings.mlr.press/v70/finn17a.html); [Min et al., 2022](https://aclanthology.org/2022.naacl-main.201/)). In a one-step MAML episode, $\theta_i'=\theta-\alpha\nabla_\theta\mathcal L_i^{\mathrm{supp}}(\theta)$ and the meta-objective is $\min_\theta\sum_i\mathcal L_i^{\mathrm{query}}(\theta_i')$. Support determines the inner update and separate query records assess it.

Preserve dependencies, remove duplicate observations of query events and leaked query answers, respect arrival order, and admit feedback only when observed. Define which entities, sources, classes, and task definitions can overlap and which are genuinely new. Repeated splits add variation without expanding historical task coverage by themselves. Weight episodes by the deployment unit. Summing over records and comparing equally weighted task-level gains can prefer different capabilities. [Chapter XI](../system/learning.md) handles objective weights.

### 9.3 Learn representations that support matching or local readouts

For new categories or local decision boundaries, organize training into tasks where limited support predicts separate queries through distance, prototypes, or readouts. At deployment reuse the representation and construct only the local representative or head. Prototypical Networks exemplify inexpensive within-task class prototypes ([Snell et al., 2017](https://papers.nips.cc/paper/2017/hash/cb8da6767461f2812ae4290eac7cbc42-Abstract.html)). Their usefulness depends on class structure in the representation, coverage of target variation, and the information retained locally.

Compare the identical support mechanism on a strong pretrained representation. Meta-Baseline links a pretrained classification representation with subsequent episodic training ([Chen et al., 2021](https://openaccess.thecvf.com/content/ICCV2021/html/Chen_Meta-Baseline_Exploring_Simple_Meta-Learning_for_Few-Shot_Learning_ICCV_2021_paper.html)). Measure what the task-level objective contributes beyond the existing representation. Retain the simpler baseline when it suffices.

### 9.4 Learn the mapping from support to predictions directly

Train over many tasks to read a support set, descriptions, or history, construct task state, and predict the query. At deployment change support while keeping weights fixed. Conditional Neural Processes use an encoded set of observations, while MetaICL trains language models to use same-task examples in a textual sequence ([Garnelo et al., 2018](https://proceedings.mlr.press/v80/garnelo18a.html); [Min et al., 2022](https://aclanthology.org/2022.naacl-main.201/)). Choose by input structure, target, and support type. [Chapter VIII](../models/families.md) selects the architecture.

Replacing iterative optimization with conditional computation can suit frequent switches and short tasks. Future variation must fit the support encoder and task interface. Context length and state capacity limit evidence. Recheck when training covered only a small support count, a fixed class interface, or one source. Compression to a fixed state can reduce repeated reading, while full or query-selected support preserves local details. Where sparse support must produce meaningful uncertainty, specify and verify the required probability or distribution.

### 9.5 Learn an initialization or within-task solution interface

| Route | What meta-training learns | Work on the new task | Conditions |
|---|---|---|---|
| Adaptable initialization | Starting parameters useful after the allowed update budget | Update permitted parameters on support, then predict | Informative support and differences expressible in few updates |
| Shared representation with limited adjustable parts | Features suitable for reuse and partial local adaptation | Update the head or another small component | Most knowledge shared, variation concentrated in a local mapping |
| Shared representation with explicit within-task solver | Features for which the support-fitted solution predicts queries well | Solve for a local readout and use it | Computable inner objective, acceptable solve cost and first-use interface |

MAML illustrates the first route. Almost No Inner Loop (ANIL) adapts the head within a task while meta-training can still learn the backbone. MetaOptNet trains representations with a convex within-task readout solver ([Finn et al., 2017](https://proceedings.mlr.press/v70/finn17a.html); [Raghu et al., 2020](https://iclr.cc/virtual_2020/poster_rkgMkCEtPB.html); [Lee et al., 2019](https://openaccess.thecvf.com/content_CVPR_2019/html/Lee_Meta-Learning_With_Differentiable_Convex_Optimization_CVPR_2019_paper.html)). Compare ordinary pretraining followed by the same updates. Count support processing, optimization or solving, checks, and initial latency. Differentiable solving and meta-optimization are development mechanisms under [Chapter XI](../system/learning.md) and modeling methods.

Use readout adaptation for a changing output boundary when features suffice. Compare deeper adaptation for missing input distinctions with adequate support and time. Parameter count alone cannot establish the right scope.

### 9.6 Cover the variations future tasks will actually exhibit

Specify changes in entities, sources, classes, number and balance of examples per class, modalities, objectives, and input range. Meta-Dataset constructs few-shot episodes across datasets with varying numbers of classes and examples ([Triantafillou et al., 2020](https://openreview.net/forum?id=rkgAGAVKPr)). New classes can use local labels. A new objective may need another readout or task meaning. A new source can change inputs and target relationships. Preserve local semantics for repeated numeric labels, units, candidate spaces, and available fields.

Narrow historical coverage can justify limiting the scope or using more suitable pretraining. Expansion needs data and comparisons supporting transfer. Record task count, observations per task, source diversity, and adaptation difficulty separately. Balanced, fixed-size episodes do not cover zero support, missing classes, gradual labels, or very large support. Give each a working route, such as shared first prediction, limited-support inference, or ordinary target fitting.

### 9.7 Construct adaptation tasks from history, simulation, or teachers

Use existing records, authorized experiments, credible simulations, rules, or teachers. History preserves real relationships. Simulation can control variation and supply known targets. A language model or agent can organize instructions, rewrite inputs, and construct demonstrations and support sets. An agent with an appropriate tool can run checks. Identify what was observed, calculated, or judged.

Define the variation before constructing support and queries. Teacher tasks can broaden phrasing, rule composition, and target conditions. Executable checks can establish some outcomes. Distinguish generated content from observed consequences concerning real entities or future events and apply [Chapter V](../data/supervision.md)'s supervision standards. Task count alone is weak evidence of coverage.

The Tabular Prior-Data Fitted Network (TabPFN) illustrates learning a prediction procedure across synthetic tabular tasks and then using labeled target rows as context ([Hollmann et al., 2025](https://www.nature.com/articles/s41586-024-08328-6)). [Chapter VIII, Section 5.5](../models/families.md#55-consider-a-tabular-foundation-model-when-a-cross-task-prior-may-help) compares tabular foundation models, and [Chapter IX, Section 4.4](../models/reuse.md#44-consider-multimodal-tabular-and-time-series-models) addresses direct reuse. Check the version's limits on samples, fields, targets, prior, and resources. Compare an established gradient-boosted decision tree baseline. Existing meta-trained capabilities can enter the comparison without new meta-training.

### 9.8 Decide from the full gain on the target adaptation process

Keep first-use information, support size, outputs, and operating constraints comparable. Compare direct prediction, a strong representation with support, ordinary local adaptation, and the meta-trained procedure on the identified gap. Use existing evidence where sufficient.

Count historical task preparation, meta-training, support encoding, local updates and solves, state storage, and maintenance. Repeated tasks can repay development. Changed tasks can make an old adaptation rule expensive to maintain. For tight first-answer deadlines, measure the actual path from receipt of support to readiness. Specify why adaptation warrants learning, which task relationships support it, what a newcomer can initially use, what changes locally, and the gain over simpler references. Sections 10–12 address updates and [Section 13](adaptation.md#13-define-the-scope-reuse-and-reset-of-adaptation-state) their persistence.
