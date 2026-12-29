# Choose a learning procedure

**Contents**

[2.1 Identify what can provide a useful learning signal](#21-identify-what-can-provide-a-useful-learning-signal) · [2.2 Propose complete procedures that serve the final task](#22-propose-complete-procedures-that-serve-the-final-task) · [2.3 Work out enough detail to judge each candidate](#23-work-out-enough-detail-to-judge-each-candidate) · [2.4 Rank the candidates by evidence, purpose, and cost](#24-rank-the-candidates-by-evidence-purpose-and-cost) · [2.5 Specify what passes to method configuration and implementation](#25-specify-what-passes-to-method-configuration-and-implementation)

## Starting point

Start from the ability needed at prediction and the evidence available to teach it. Specify what produces each target, what information the learner sees, what it could exploit to solve the training task cheaply, and which components survive at prediction. Rank feasible procedures by how their signals teach the needed distinction. Carry required readouts or training-only branches back to the model design.

## Scope and notation

What should the network practice during training to learn what it will need at prediction time? A learning design should answer three questions.

1. What do you want the network to learn?
2. What exactly will you ask it to do during training, and why should that develop the required ability?
3. How will the final predictor use the learned parameters, features, or predictive ability?

Use the answers to specify the training inputs, targets, losses, parameter updates, and what passes from one stage to the next.

Start with the task, input and output interfaces, and model already defined. If learning requires a projection head, reconstruction decoder, or other training module, take that requirement to the relevant architecture chapter. [Chapter 7](../training/training-configuration.md#starting-point), on training configuration, covers the optimizer, learning rate, batch size, and run budget. [Chapter 8](../diagnosis/diagnose-updates.md#starting-point), on diagnosing learning, investigates failures observed during training.

A procedure can combine several sources of supervision. An autoregressive predictor can learn from labels, a teacher or preferences. A masked target can be an observed value or another network’s representation. For each objective, say what it asks the model to learn and how the final predictor will use it.

## 1. Identify candidate learning procedures from the available evidence

Consider the available data, supervision, existing models, and deployment requirements. What problem must training solve? The same training task can serve different purposes.

A **representation** consists of the features a network extracts from an input. A **proxy task** is a training problem designed to develop a useful ability and can differ from the final task. A **downstream task** is the practical task that uses the results of training.

| Known condition | Learning problem | Procedure to consider |
| --- | --- | --- |
| Inputs have labels that directly describe the required predictions. | Predict the task outcome from the input. | Start with **direct task supervision**. Consider other training tasks when extra data or requirements justify them. |
| Task labels cover few cases or are costly, but substantial unlabeled data cover the relevant objects, environments, and observation conditions. | Use the additional observations to improve final predictions. | Consider **representation learning, pseudo-labeling, and consistency training**. Choose according to the supervision the data can support. |
| An existing model has the required ability but exceeds limits on latency or memory, or cannot run in the deployment environment. | Transfer that ability to a model that meets the requirements. | Consider **knowledge distillation** alongside any ground-truth task labels. |
| A label describes a whole image, recording, or group, but predictions must be finer grained. | Use a known fact about the whole to constrain local or individual predictions. | Consider **group-level, aggregate, or other weak supervision**. Identify what the available labels leave undetermined. |
| Target content is known, but targets are unordered or lack a one-to-one correspondence with input positions or times. | Learn the content despite unknown correspondence. | Consider **supervision after matching or alignment**, or model the allowed correspondences. |
| The quantity of interest is hard to label, but its measurements and the measurement process are known. | Use observations to constrain an otherwise unsupervised prediction. | Consider **supervision through the known process**. If several predictions explain the same observation, seek other information or constraints. |
| The output is a complete new artifact or plan. The same conditions admit multiple valid results, and users need that variety. | Generate complete results that satisfy the conditions. | Consider **generative training** and specify both the objective and the generation procedure. |
| The model's actions affect subsequent observations and outcomes. Feedback or rewards are available, but a correct action at every step is unknown. | Learn to choose actions from their consequences. | Consider [learning a policy from rewards](reward-learning.md#46-learn-decisions-from-the-consequences-of-actions). Reliable expert demonstrations also support imitation, alone or in combination with reward-based training. |
| The system serves different tasks, devices, or individuals. Each new case supplies few examples, with limited time or parameter updates for adaptation. | Use the few available examples to perform the task for that case. | Compare **direct conditioning, ordinary pretraining followed by adaptation, and training specifically for rapid adaptation**. |

These conditions suggest candidates that can be combined. A teacher can supply representation targets or task labels for unlabeled samples. Contrastive training can directly train a retrieval model or pretrain an encoder for classification.

### What supervision can unlabeled data provide?

The presence of unlabeled data leaves several options open. Examine the relationships in the data and what an existing model can tell you.

| Question | What the condition supports | Procedure to consider |
| --- | --- | --- |
| Can you identify observations of the same object, content, or position, and does that correspondence matter for the final use? | Train the network to recognize related content through known correspondences. | Consider contrastive or other correspondence-based representation learning. Decide which differences to preserve. |
| Can one part of an observation help predict another? | Use the data themselves as targets to learn internal dependencies. | Consider masked prediction, denoising, or another content prediction task. Check how the dependencies serve the final use. |
| Is there evidence that the task model predicts reliably on some unlabeled samples? | Use selected predictions as additional supervision for the same task. | Consider pseudo-labeling. Decide which predictions to accept and how to handle uncertain examples. |
| After an input transformation, is there still evidence for the answer, and do you know how the answer should change or stay the same? | Use the relationship between the two predictions as supervision. | Consider [consistency training](semi-supervision.md#36-extend-supervision-for-the-same-task-to-unlabeled-examples) to improve agreement. If the rule must hold for every valid input, [check that the computation from input to output enforces it](../backbone/backbone-connections.md#5-add-the-computational-mechanisms-the-family-needs). |

These questions help distinguish procedures. Record any unconfirmed premise as a design assumption. For example:

- **Momentum Contrast (MoCo)** trains representations on a contrastive task and transfers them to downstream tasks. Identify what information the proxy task encourages the model to use and why it could help the final prediction. [He et al., 2020][he-et-al-2020]
- **FixMatch** produces a high-confidence pseudo-label from a weakly augmented unlabeled sample and asks a strongly augmented version to predict that label. This extends supervision for the same task. Its value depends on pseudo-label quality and whether the stronger augmentation preserves the label. [Sohn et al., 2020][sohn-et-al-2020]

Carry forward earlier conclusions about available pretrained models, established recipes, and engineering constraints. If the method is already settled, go directly to its guidance in the method entries under Learning targets in the skill navigation.

## 2. Design a learning procedure for the task and conditions

[Section 1](#1-identify-candidate-learning-procedures-from-the-available-evidence) identifies possible methods. Now decide how to use the available data, supervision, existing models, and other knowledge to train a model for the task.

Design a complete procedure. It might train directly on the final task, add other tasks, combine several objectives, or link successive stages. Representation learning, distillation, and semi-supervised learning are possible components.

Move between method selection and design. Often, a method's value becomes clear only after you construct the training task, establish what justifies it, and identify how the result will be used.

> **Terminology.** In this section a *candidate* is an entire proposed learning procedure. In [Section 3.2](contrastive-learning.md#32-contrastive-metric-and-relation-based-learning), a *candidate example* is one of the examples from which a query must identify a match.

### 2.1 Identify what can provide a useful learning signal

Use the task, data, input and output meanings, available models, and limits already established. Existing training or evaluation results can inform the design. A first design can also proceed from the known conditions without waiting for a failed training run.

> What learning signals do the available resources support? Which of these signals could help the model perform the task?

Consider what each piece of information can contribute.

| Available information | Question to resolve | Design decision |
| --- | --- | --- |
| Labels for final outcomes | Which outputs, examples, and situations are labeled? Which requirements can the labels express directly? | Identify the direct task supervision. |
| Additional observations, unlabeled data, or relationships between examples | What defensible prediction, matching, or discrimination task could they support? What would it teach? | Decide whether to add a training task. |
| A suitable existing model | Can continued training, supervision from its outputs, or another mechanism transfer what it learned? | Decide how to reuse the ability. |
| Coarse labels, measurement relationships, or other domain knowledge | Which outcomes do these facts constrain? What remains unknown? | Determine what indirect supervision is possible. |
| Action feedback or examples from a new task | What process produces this information? How may the deployed system use it? | Define the behavior or adaptation process training must cover. |
| Training and deployment limits | What is available during training? Which computations must be removed from prediction? | Identify feasible procedures. |

For each source of information, identify **what you can ask the model to do** and **why that could help the final task**. A large additional dataset provides observations. An additional training stage earns its place only if those observations support a suitable task with a plausible downstream use.

Apply the same reasoning to existing models. Before choosing distillation, state what ability the available model provides and how the task could use it.

### 2.2 Propose complete procedures that serve the final task

Use that evidence to propose a small number of distinct, justified candidates. For each, describe the full path:

> Which information supports which training task? Which networks learn what ability? How do they become the model that performs the final task?

A candidate can use existing task supervision directly or exploit extra data, models, or constraints. Explain what each addition contributes. For example, it might:

- Draw a training signal from more relevant samples.
- Transfer a useful ability from an existing model to the deployed one.
- Train shared computations on relationships the task labels omit.
- Use coarse or indirect information to constrain predictions.
- Train for a requirement that arises during generation, action, or adaptation.

Base each change on the task and available evidence. For an intermediate task, explain how doing it helps the final model.

| Proposed arrangement | Connection to establish |
| --- | --- |
| Train on another task before the final one. | Which parameters or abilities survive the first stage, and how will the next stage use them? |
| Add an auxiliary objective during final-task training. | Which shared computations does it affect, and why should that help the main task? |
| Use an existing model to supply targets. | Which teacher behaviors merit transfer? Can the student use those targets? |
| Use indirect observations or known relationships. | How does satisfying them constrain the desired prediction? |
| Train on outcomes after action or adaptation. | How does the current update improve performance over the complete use procedure? |

A pretrained encoder may be an intermediate product. Subsequent task supervision can still optimize the whole model end to end.

Retain candidates with substantive, explainable differences. They may draw on different evidence, pose different training tasks, or connect their results to the final task in different ways.

### 2.3 Work out enough detail to judge each candidate

Constructing the training problem is part of selecting the method. If a crucial requirement does not hold, revise the proposed task or drop that candidate. Consult the method entries under Learning targets in the skill navigation as the candidate takes shape.

#### Step 1. Turn the available information into an explicit training task

> Which part of the network receives what information? What must it predict, identify, or do? Which fact, rule, or process supplies the target or feedback?

| Available evidence | Specify |
| --- | --- |
| Valid labels for the final task | How predictions correspond to targets, and which positions or labels receive supervision. |
| Correspondence or association between observations | The unit, conditions, and extent of correspondence, and the differences to preserve. |
| Targets derived from existing content | What the network sees, what it must predict, and at what granularity. |
| Outputs or representations from an existing model | Which behavior to transfer, for which samples and under what conditions. |
| Coarse conclusions or measurement relationships | The level at which supervision applies and which results agree with the evidence. |
| Action feedback or post-adaptation outcomes | The processes that produce feedback and how the outcomes define a learning requirement. |

The construction of the task matters. In relation-based representation learning, decide whether a relationship holds globally or locally, what counts as the same or different, and what distinctions the candidate examples demand. Default crops or masks cannot settle those decisions.

#### Step 2. Judge whether the requirement can teach the intended ability

**Does the permitted information support the task?** For a prediction, determine what evidence the input contains. When the target is uncertain, the network can learn a distribution or statistic without recovering each individual outcome uniquely. For action feedback or adaptation, examine how feedback constrains behavior and how training measures performance after the model receives new information. A unique target for each current input is unnecessary.

**Could the network meet the training objective while ignoring information the final prediction needs?** Identify the distinction or relationship you want the network to learn. Check whether it could solve the training task by copying an input, reading a pairing marker, recognizing the background, or matching only the easiest examples.

If such a shortcut works, a lower training loss alone gives little evidence that the model learned the required distinction. Reconsider how training examples are paired, what the model must predict, or which features receive supervision. If you keep the objective, check whether the features used downstream distinguish the cases that matter.

#### Step 3. Investigate the questions specific to the candidate

| Question raised by the procedure | Details to work out |
| --- | --- |
| Will an additional task train a representation for later use? | Which distinctions must survive, which changes can be ignored, and which representation will the final computation read? |
| Should two inputs yield consistent results? | Does the answer still hold, is the necessary evidence still visible, and where should consistency be imposed? |
| Will training use teacher targets or pseudo-labels? | When are the targets applicable, how will uncertainty be handled, and what information can the learner use? |
| Is supervision coarse or indirect? | What does the evidence determine, and what else depends on assumptions? |
| Does final use involve generation, action, or adaptation? | How does the training problem connect to that procedure, and what does the network output mean within it? |

Use the questions pertinent to the candidate to refine it and judge its merits.

#### Step 4. Decide whether to train in stages and how the final model learns

Once the tasks are concrete, decide how to organize them.

| Condition | Arrangement to consider | Purpose |
| --- | --- | --- |
| Several requirements can train the final model together, with compatible updates. | Joint training | Use several sources of evidence in one process. |
| One task can exploit additional data and produce a useful starting point. | Train first on that task, then on the final task. | Learn parameters or abilities that can be refined with task supervision. |
| Later training depends on an earlier model or targets. | Separate stages according to that dependency. | Give the later stage a defined source of targets. |
| Final use includes a prescribed generation, action, or adaptation procedure. | Pair training with that procedure. | Make the learned ability usable in practice. |

Two-stage, joint, and direct training are organizational choices. Base the decision on target sources, learning purpose, and computational dependencies. Specify which parameters must learn. A signal meant to train an encoder needs a path to its parameters. Training only the head learns a prediction on top of the existing representation. Choose the gradients, parameter averaging, or other updates with the full method.

### 2.4 Rank the candidates by evidence, purpose, and cost

Once each proposal has a concrete training requirement and a path to final use, compare the candidates.

| Criterion | Question | Consequence |
| --- | --- | --- |
| **Basis for the signal** | Do the targets, relationships, or feedback have a known source and scope? | Revise the task if a crucial premise fails. |
| **Fit to the final task** | How does the learned ability enter the final model? Is there an evident mismatch? | Change the training requirement or keep another candidate if the connection is weak. |
| **Added value** | What previously unused information or additional requirement does the change cover? | Add training complexity only for a stated purpose. |
| **Assumptions** | Which conclusions have evidence, and which are expectations? | Use the key uncertainty to decide if more evidence is needed. |
| **Cost** | Does it require extra networks, candidate storage, stages, or computation at prediction time? | Adapt or deprioritize the candidate according to the limits. |
| **Existing results** | Do available models, established recipes, or experiments already favor one procedure? | Reuse the evidence and focus on what changed. |

A proxy loss, teacher size, or method's novelty alone tells you little about its final value. Judge what the whole procedure uses, what it trains, and how its results help the task. If its value depends on an unverified assumption, name the assumption. If more evidence is needed, design a comparison around it.

### 2.5 Specify what passes to method configuration and implementation

Record the justified candidates and recommended starting point. Distinguish settled choices from details still to resolve.

| Item | What to record |
| --- | --- |
| Final task and conditions of use | Previously established requirements that still apply. |
| Basis for the procedure | The data, supervision, existing models, or known relationships it uses. |
| Training task | What the network must do and how targets or feedback are generated. |
| Expected benefit | Why these requirements could help the final task. |
| Scope and assumptions | Where supervision is valid and which relationships or expected abilities still need evidence. |
| Training organization | How to arrange direct, joint, or staged training. |
| Parameter updates | Which computations must learn and how each receives updates. |
| Result | Which networks, parameters, and representations to retain, and what further procedure is required. |
| Method configuration | Losses, candidate construction, target updates, or differentiation rules still to specify. |

[he-et-al-2020]: https://arxiv.org/abs/1911.05722
[sohn-et-al-2020]: https://arxiv.org/abs/2001.07685
