# Construct the objective and stages

**Contents**

[5.1 Assemble the data needed for one objective calculation](#51-assemble-the-data-needed-for-one-objective-calculation) · [5.2 Write each loss as a calculation and an update rule](#52-write-each-loss-as-a-calculation-and-an-update-rule) · [5.3 Aggregate losses according to the unit of supervision](#53-aggregate-losses-according-to-the-unit-of-supervision) · [5.4 Preserve the purpose of each objective when combining them](#54-preserve-the-purpose-of-each-objective-when-combining-them) · [5.5 Define stages by what must be learned and what later stages depend on](#55-define-stages-by-what-must-be-learned-and-what-later-stages-depend-on)

## Starting point

Specify the unit of supervision, its target, the comparator or matching rule and the parameters that receive gradients. Trace the actual denominator through masking, weighting, accumulation and distributed training. If branch coverage differs, equal averaging by batch can silently change task weights. Give each stage a learning purpose and say which state or weights carry forward.

## 5. Specify a learning procedure that can be implemented

Translate the design into concrete rules for organizing data, computing losses, updating parameters, and transferring results between stages.

### 5.1 Assemble the data needed for one objective calculation

First establish which data must appear together to compute an objective. Then decide how to batch them in practice. For each objective specify:

- What the trainable network receives.
- What is used only to produce targets or feedback.
- What defines pairs, groups, matches, or valid positions.
- Which model produces the targets, at which stage, and whether and when to refresh them.
- Which relationships are known facts and which depend on the method's assumptions.

For example, a product identifier can establish a positive image–text pair while staying outside the encoder. A full image can supply masked targets while the predictor sees only the prescribed visible content.

| Dependency | What implementation must preserve | Purpose |
| --- | --- | --- |
| Query and candidates jointly define a contrastive objective. | The candidate set, correct matches, and normalization. | Preserve the intended matching problem. |
| Several examples contribute to a representation constraint. | The examples included in each statistic and how it is computed. | Preserve the intended cross-example learning signal. |
| A group of objects shares one target. | Group boundaries and group labels. | Maintain the unit of supervision. |
| A sequence or trajectory supplies targets. | The conditioning information, valid positions, and span to which feedback applies. | Keep targets aligned with the process. |
| Examples from a new task serve adaptation. | Task membership and the designated use of each subset. | Preserve the adaptation procedure. |

Explain how caching, recomputation, and gathering across devices implement the objective. For example, when the gather used for contrastive candidates does not propagate gradients to remote representations, state which features receive gradients. This choice affects the method.

### 5.2 Write each loss as a calculation and an update rule

Describe each loss in one concrete sentence. It might bring a predicted value closer to an observation, increase a target class probability, rank a correct image–text match above competing candidates, match specified image features to a target, or make an estimate explain a measurement.

Then specify:

1. Which network outputs the loss reads.
2. Where the targets or feedback come from.
3. The formula.
4. Which examples, positions, or relationships are valid.
5. How terms are aggregated and weighted.
6. Which parameters the loss updates.

Squared error on pixels and squared error on visual features impose different requirements. A fixed feature loss, for example, compares features extracted with a pretrained network. [Johnson et al., 2016][johnson-et-al-2016]

| Training use | Calculation and updates | Purpose |
| --- | --- | --- |
| A fixed teacher produces student targets. | Compute the teacher targets and update the student from them. | Preserve the source capability and train the deployed student. |
| A fixed feature extractor or known process acts on a prediction. | Fix its parameters but preserve the derivative of the loss with respect to its input. | Pass the constraint back to the predictor. |
| A target network is updated by parameter averaging. | Average the corresponding parameters according to the method. | Preserve how targets are generated. |
| Several networks have different learning tasks. | Specify each objective, which parameters it updates, and the update order. | Prevent accidentally minimizing all losses with all networks. |

Freezing parameters and blocking a derivative path are separate decisions. In PyTorch, setting a fixed network's parameters to `requires_grad=False` or excluding them from the optimizer leaves a path for gradients to its input, provided the computation is recorded. The predictor can therefore learn through the fixed network. Running it under `torch.no_grad()` or passing it a prediction after `.detach()` severs that path. Use a detached target branch when generating fixed-teacher or exponential moving average (EMA) targets.

### 5.3 Aggregate losses according to the unit of supervision

Preserve each method's internal objective before combining objectives. For terms that aggregate weighted losses over well-defined supervision units, one update can take the form

$$
L = \sum_{j=1}^{J} \lambda_j \frac{ \sum_{i\in\mathcal V_j}w_{ji}\ell_{ji} }{ D_j }.
$$

- $L$ is the objective for this parameter group and update.
- $J$ is the number of loss terms in the update.
- $\mathcal V_j$ is the set of valid supervision units for term $j$.
- $\ell_{ji}$ is the loss for its $i$-th unit.
- $w_{ji}$ is that unit's weight.
- $D_j$ is the normalization denominator for the term.
- $\lambda_j$ weights the term relative to other terms.

A unit can be a sample, position, object, label, query, or pair. A single query loss can already include normalization over a whole candidate set. Preserve it. Likewise, compute batch statistics, sequence objectives, and post-adaptation objectives according to their own methods before aggregation.

| Requirement | Choice | Purpose |
| --- | --- | --- |
| Each valid position should contribute equally. | Aggregate across all valid positions. | Give examples with more valid positions correspondingly more supervision. |
| Each sample should have roughly equal overall weight. | Aggregate within each sample, then across samples. | Prevent long samples from receiving more weight solely because of their length. |
| Targets have different units or scales. | Establish a meaningful error scale before choosing weights. | Keep numerical units from determining task importance. |
| Label coverage or pseudo-label acceptance varies. | Choose a denominator such as valid count, weight sum, or all candidates. | Decide whether the term's total contribution depends on coverage. |
| Both resampling and sample weights are used. | Account for occurrence frequency and per-occurrence contribution together. | Avoid unintentionally emphasizing the same data twice. |
| A term has no valid supervision in an update. | Specify whether to skip the term or the relevant update. | Avoid undefined division and preserve the role of other objectives. |

FixMatch divides the pseudo-label term by the full unlabeled batch size and assigns zero loss to rejected examples. As acceptance rises, the term receives more total weight. Dividing by the accepted count instead keeps the term on roughly the same scale across acceptance rates, assuming comparable accepted losses and a nonzero count. State which behavior you intend. [Sohn et al., 2020][sohn-et-al-2020]

Objective coefficients need not imply exactly proportional gradient effects. Preserve the intended weights in execution. If microbatches have different numbers of valid positions, equally accumulating separate means need not give the overall position mean. For the latter, sum the losses over microbatches and divide by the total valid position count. Distributed training likewise needs counts consistent with the aggregation unit.

Define separate objectives for separate update steps. Adversarial training, for example, cannot generally be expressed as one $L$ jointly minimized over all parameters.

### 5.4 Preserve the purpose of each objective when combining them

If every delivered prediction must satisfy a relationship, choose an [output parameterization or decoding rule that enforces it](../model-design/output-specification.md#2-derive-the-required-values-and-their-constraints). A training penalty alone can still leave violations at prediction time.

| Reason to combine objectives | Arrangement | What to specify |
| --- | --- | --- |
| Final use requires several task abilities. | Combine their task supervision. | Requirements, label coverage, and effects on shared parameters for each task. |
| An intermediate stage needs a particular ability. | Add an auxiliary prediction or relation objective. | Whether the requirement matches the information available at that stage. |
| A student should inherit teacher behavior and respect ground truth. | Combine teacher targets with direct supervision. | Which behaviors transfer and what the labels constrain. |
| Unlabeled examples can provide more information. | Combine task supervision with a suitable additional objective. | How the extra signal helps the final use. |
| Departures from a relationship are allowed but should be discouraged. | Add a penalty for the deviations that matter. | How much deviation is acceptable and how to weigh it against prediction error. |

An auxiliary objective changes what the network is asked to do and can affect what shared features retain. Weights should reflect each objective's purpose. If there is evidence of ineffective joint learning or interference, use [Chapter 8](../diagnosis/diagnose-updates.md#starting-point) to investigate before changing objectives, shared computation, or training organization.

### 5.5 Define stages by what must be learned and what later stages depend on

Common reasons for separate stages include:

- Learning representations before training the final predictor on task labels.
- Generating a set of targets and then training against them.
- Changing the relative roles of teacher targets and ground truth.
- Introducing another source of supervision.
- Changing which parts of the network need to learn.
- Using a model or other result produced by an earlier stage.

For each stage, specify the inputs and targets, which parameters receive which updates, which targets or caches are regenerated, which parameters, representations, or necessary state pass to the next stage, and how the next stage and final predictor use them.

Objectives that apply simultaneously can train together. Choose pretraining followed by fine-tuning when a dependency or learning purpose calls for it.

Once the learning procedure is defined, take any new projection head, local prediction head, or other training module to the relevant architecture chapter. Use [Chapter 7](../training/training-configuration.md#starting-point) to implement training and set step counts, learning rates, early stopping, and checkpoint policy. If the expected ability fails to emerge, use [Chapter 8](../diagnosis/diagnose-updates.md#starting-point) to investigate target construction, information use, representation learning, and parameter updates.

[sohn-et-al-2020]: https://arxiv.org/abs/2001.07685
[johnson-et-al-2016]: https://arxiv.org/abs/1603.08155
