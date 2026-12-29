# Trace information to one prediction

**Contents**

[0. Three checks at four levels](#0-three-checks-at-four-levels) · [1. Choose where to start](#1-choose-where-to-start) · [2. State what each kind of output requires](#2-state-what-each-kind-of-output-requires) · [3. Check 1. Does the encoding erase a necessary distinction?](#3-check-1-does-the-encoding-erase-a-necessary-distinction) · [4. Check 2, part one. Can the information reach the output?](#4-check-2-part-one-can-the-information-reach-the-output) · [5. Check 2, part two. Can the network compute the relationship?](#5-check-2-part-two-can-the-network-compute-the-relationship) · [6. Check 3. Can disallowed information reach the current output?](#6-check-3-can-disallowed-information-reach-the-current-output) · [7. Check findings and state how far the evidence goes](#7-check-findings-and-state-how-far-the-evidence-goes) · [8. Specify the change](#8-specify-the-change)

## Starting point

Identify two inputs the target must distinguish. Identical encodings establish a loss before the backbone. For distinct encodings, trace the actual path back from the output, then check whether the operations on that path can express the required interaction. For forbidden information, trace every earlier mixing operation, including statistics and padding, before relying on a later mask. A legal path establishes access. If statistics mix future inputs into an earlier prediction, revise [the normalization axes](../blocks/normalization.md#23-normalization-introduces-information-dependencies). If access is permitted but the model ignores useful information, [check the learned features](../diagnosis/diagnose-learned-features.md#54-distinguish-access-to-information-from-actual-use).

## Scope and notation

For each kind of output, ask three questions. Can the model still distinguish cases that require different predictions? Can it compute the relationships the output needs? Has information the output must exclude entered its computation?

## 0. Three checks at four levels

| Check | Question | Sections | What to return when a check fails |
| --- | --- | --- | --- |
| **1. Preserve necessary distinctions** | Can the complete encoded input still distinguish cases the task must be able to treat differently? | 3 | Information to retain or add, or an encoding to revise. |
| **2. Compute the required relationships** | Can the information reach the output through the comparison, matching, aggregation, or conditioning the task needs? | 4 (reach), 5 (computation) | Specific computations and the extent of information exchange the backbone must support. |
| **3. Exclude disallowed information** | Can the output depend directly or indirectly on information the task does not provide? | 6 | Specific paths to restrict or block. |

[Section 1](#1-choose-where-to-start) identifies where to start. [Section 2](#2-state-what-each-kind-of-output-requires) defines the requirements for each output. [Section 7](#7-check-findings-and-state-how-far-the-evidence-goes) explains how to check a finding, and [Section 8](#8-specify-the-change) shows how to report it.

| Level | Meaning | Main evidence |
| --- | --- | --- |
| **Present** | The complete encoded input preserves a necessary distinction. | Analysis of the encoding ([Section 3](#3-check-1-does-the-encoding-erase-a-necessary-distinction)). |
| **Reachable** | A forward path can carry the information to the output. | Tracing the computation ([Section 4](#4-check-2-part-one-can-the-information-reach-the-output)). |
| **Computable** | The operations on the path can express the required relationship. | Analysis of those operations ([Section 5](#5-check-2-part-two-can-the-network-compute-the-relationship)). |
| **Used** | With the current parameters, the model actually uses the information on the samples examined. | Behavioral checks ([Section 7](#7-check-findings-and-state-how-far-the-evidence-goes)). |

The first three levels concern the structure and are this chapter's main subject. The fourth checks whether the implementation behaves as expected. If no structural limitation explains poor performance, leave the remaining question to later chapters.

- **Required information.** Presence, reachability, and the ability to compute the relationship are necessary conditions. Learning to use the information is a separate question.
- **Disallowed information.** A forward path capable of conveying it already violates the requirement, even if the current model shows no dependence. Further training, different data, or a different random seed could make the model use it.

## 1. Choose where to start

### 1.1 Three starting points

| Starting point | Available material | What to do |
| --- | --- | --- |
| **New design** | Output definition, readout needs, input organization, and encoding. The backbone may be undecided. | Determine what survives encoding. Specify the relationships and computational constraints for each output. |
| **Existing model** | Actual preprocessing, implementation, readout, and runtime configuration. | Trace what each output can use through the real computation. |
| **Specific question** | One output, a question, and the relevant implementation. | Trace the relevant paths and state a local conclusion with evidence ([Section 1.2](#12-start-from-a-specific-question)). |

Even before choosing a backbone, specify what the encoding preserves and which pieces of information must interact, in what way, for each output. These become requirements for backbone design.

For an existing model, check whether its actual connections, indices, masks, statistics, state, and readout meet those requirements.

### 1.2 Start from a specific question

A local question can be checked without redesigning the model.

| Question | First check | Section |
| --- | --- | --- |
| Can the encoding distinguish two fields, two orders, or two local structures? | Check 1. Determine which distinctions survive. | 3 |
| Why might an output have only local information when the input covers a wide region? | Check 2. Trace which information reaches the output. | 4 |
| Both inputs are present. Can the condition change how the prediction is made? | Check 2. Examine the joint computation. | 5 |
| How could disallowed information reach an output that uses a mask? | Check 3. Inspect mixing before the mask, statistics, and state. | 6.2, 6.3 |
| The result is unchanged when an input changes. Does that show the model cannot use it? | Determine the strength of the evidence. | 7.2 |

For a local check, establish at least the following.

1. What the chosen output means and which object or position it describes.
2. What the relevant input axes mean, how they are encoded, and what additional information accompanies them.
3. Which computations connect those inputs to the output, including the readout.
4. What the output is allowed to use and the actual operating conditions. Include training or evaluation mode, batch composition, packed requests, and cached state.

## 2. State what each kind of output requires

Begin with the output. Group outputs when they share information rules and computation paths. For example, several logits from one classification head can often be checked together. Different positions, tasks, or conditions may need separate checks. Consider boundary positions and branches with missing inputs separately as well.

### 2.1 Identify the information each output needs

| Item | What to record | Examples |
| --- | --- | --- |
| Output entity | Object, region, position, or relationship described by the result | Image class, node label, value of a particular field. |
| Necessary distinctions | Cases that must be able to produce different outputs and therefore must remain distinguishable | Swapping income and expenses, changing object count, exchanging subject and object in a sentence. |
| Invariance and correspondence | Changes that should leave the output unchanged or transform it in a corresponding way | Reordering a set preserves its class. Renumbering nodes reorders their labels. |
| Required features | Values, attributes, or context supporting the output | Local texture, surrounding objects, given conditions, known neighborhood attributes. |
| Required relationships | How those features must be used together | Comparison, matching, counting, conditional selection, propagation along relations. |
| Allowed scope | Content the current output can use | Whole object, visible region, support examples, available prefix. |
| Output correspondence | Which input units must remain aligned with the result | Image coordinates, source text spans, member identities, node indices. |

Necessary distinctions identify cases that must remain separate. Invariance and correspondence identify cases to treat alike or transform together. These requirements determine whether a symmetry in [Section 3.2](#32-symmetries-can-also-make-cases-indistinguishable) is desirable.

### 2.2 Distinguish established requirements from design hypotheses

| Basis | How to record it |
| --- | --- |
| Direct consequence of the output definition | Mark it as required. For example, a per-point output must retain point correspondence. |
| Known mechanism or explicit domain constraint | State the basis, for example that a given condition determines which object to select. |
| Specific failure in an existing model | Record the failing case and relevant path. |
| Unconfirmed empirical conjecture | Mark it as a hypothesis to test. It does not yet establish a need for more structure. |

Carry this distinction into [Section 8](#8-specify-the-change). A demonstrated violation of a requirement calls for a change. A concern based on a hypothesis calls for verification.

## 3. Check 1. Does the encoding erase a necessary distinction?

### 3.1 Criterion

If the task must allow different outputs for two cases, but both yield **exactly the same complete input** to the rest of the network, downstream computation cannot distinguish them.

Include all information the network can actually use, such as primary features, positions, identities, relations, observation flags, bypass features, and any state it may inherit. A distinction erased from the primary features can still survive in position encodings or another branch.

### 3.2 Symmetries can also make cases indistinguishable

Encoded tensors can differ while a symmetry of downstream computation forces the same output. Examples include the following.

- **Self-attention without position information** is permutation equivariant when its other inputs and attention pattern do not distinguish positions. Permuting positions permutes their representations. A symmetric readout such as a sum or mean then gives identical outputs for sequences differing only in order. Storage order alone cannot supply order to this computation. Position encodings, relative position biases, and causal masks are ways to make order available.
- **Message-passing graph networks** are equivariant to consistent node renumbering. Standard neighborhood message passing is at most as discriminating as the one-dimensional Weisfeiler–Leman (1-WL) graph isomorphism test. Some nonisomorphic graphs can therefore have identical graph representations. [Xu et al., *How Powerful are Graph Neural Networks?*][xu-et-al-how-powerful-are-graph-neural-networks]
- **Sum and mean pooling** are invariant to member order.

A symmetry is a defect when it merges cases the output must distinguish. The same symmetry is useful when the output requires it ([Section 2.1](#21-identify-the-information-each-output-needs)).

### 3.3 Common ways to lose a distinction

| Encoding or aggregation | Distinction it can erase | When this matters | Requirement to return |
| --- | --- | --- | --- |
| Encode all numeric fields with a shared map, then aggregate without distinguishing fields | Which value belongs to which field | Field roles affect the output | Preserve field–value pairs or process their roles jointly before aggregation. |
| Keep only the member mean | Count and some differences in the distribution | The output needs count, total, or another lost statistic | Supply the count or required statistic, or retain member representations. |
| Keep only word counts or the set of words | Word order, roles, and some combinations | Syntax or subject–object distinctions matter | Preserve order, roles, or the required structure. |
| Keep only the mean of each region | Texture, arrangement, and local shape | The output needs these details | Change the local encoding to distinguish the required structures. |
| Remove overall level or scale independently per sample | Absolute magnitude | Overall brightness, level, or size matters | Retain the corresponding statistic or change the transformation. |
| Use the same representation for missing and observed values | Whether an observation occurred | Missingness changes interpretation | Supply an observation flag. |
| Drop member correspondence during sampling or pooling | Which original object a local representation describes | The output must align with points, regions, or members | Retain identities, positions, or a mapping. |
| Keep node attributes and omit necessary edges | Different connection patterns | The output depends on graph relations | Supply connections, directions, or relationship attributes as needed. |

The limitation depends on the task. For example, mean pooling gives the multisets $\{a,b\}$ and $\{a,a,b,b\}$ the same result. This loses the difference in count. It can be appropriate when proportions or average properties are what matter.

### 3.4 Examine what patching and dimension reduction actually preserve

Nonoverlapping image patches that cover the image can be flattened, then linearly projected. Forming the patches is a rearrangement. Which distinctions survive depends on the projection and subsequent operations. Check the following questions separately.

- Does the input still represent the original local arrangement in its feature dimensions?
- Does the projection merge cases the task must distinguish?
- Does another path retain the details?
- Does the output need those details?

The encoding need only preserve task-relevant distinctions. Even when it retains information mathematically, the subsequent structure may have difficulty using it. [Section 5](#5-check-2-part-two-can-the-network-compute-the-relationship) examines the required computation.

## 4. Check 2, part one. Can the information reach the output?

Information present at the input can still be inaccessible to a particular output.

### 4.1 Trace backward from the readout

1. **What does the output read directly?** One position, all positions, a summary vector, or a state?
2. **Which inputs produce those representations?** Include the encoder, main computation, and bypass paths.
3. **Which axes, positions, or objects does each operation mix?**
4. **What original information do all branches and states cover together?**

For a new design, specify the paths to establish. For an existing model, trace the implementation.

### 4.2 Follow the actual operation

In `[B, L, d]`, $B$ denotes batch size, $L$ counts positions, and $d$ is the width per position.

| Operation or structure | What to trace | Common mistake |
| --- | --- | --- |
| Positionwise map or linear layer on the last dimension | Which features mix and whether the operation spans positions | Assuming that independently processing positions connects them. |
| Reshape, transpose, flatten | How semantic axes are reorganized and which axis the next operation acts on | Accepting the right shape while mixing the wrong entities. |
| Position encoding, indexing, gather/scatter | Which tensor carries position or identity and whether indices align with outputs | Assuming later operations automatically use storage order. |
| Local convolution or windowed computation | Window, stride, dilation, boundaries, and coverage after stacking layers | Confusing a large input with large coverage at one output. |
| Graph aggregation | Edges, directions, propagation paths, and the maximum hop count from the layers | Assuming that supplying a subgraph makes every node available to the target. |
| Attention | Sources of queries, keys, and values, permitted visibility, normalization range, and position information. If a valid query can have no permitted key, [check the fallback](input-encoding.md#453-missing-input-groups-and-training-coverage). | Assuming all inputs interact. Ignoring permutation equivariance without position information or the inability of a normalized weighted mean alone to distinguish uniform duplication. |
| Pooling or other summaries | Which positions are included and which identities and statistics survive | Global coverage can coexist with lost local correspondence. |
| Normalization | Axes and entities contributing to statistics | Overlooking the dependency introduced by computing the statistics ([Section 6.3](#63-statistics-create-information-paths)). |
| Residual connections, concatenation, or bypasses | Information from every branch | Tracing only the main branch. |
| Recurrent state or memory | Prior computations that produced the state | Looking only at current explicit inputs. |
| Final readout | Features actually connected to this output | Assuming that information in any intermediate feature reaches this readout. |

For example, `Linear(d, m)` applied to `[B, L, d]` acts only on the final dimension. That operation introduces no interaction between the $L$ positions. PyTorch specifies input shape `(*, H_in)` for this layer. [PyTorch 2.9, Linear][pytorch-2-9-linear]

This describes the dependencies the operation itself adds. Its input may already include information from other positions, so trace the full path.

## 5. Check 2, part two. Can the network compute the relationship?

Tasks differ in how they need to use information jointly.

### 5.1 Express each relationship as a computational requirement

| Required relationship | What to check | Requirement for the backbone |
| --- | --- | --- |
| Local shape or combination | Can relevant positions and their relative arrangement be processed together? | Form a joint representation across the required local extent. |
| Local result depends on global context | Can the detail and relevant context meet? | Give the corresponding local output a context path while retaining the required detail. |
| Selection of an object or passage by content | Can the query or condition change the selection? | Match content to the condition. |
| One field changes how another field acts | Are fields processed independently and added with no subsequent joint nonlinearity? | Supply the required conditional dependence or joint nonlinear computation. |
| Correspondence between modalities or views | Are known matches used? Can unknown matches be established? | Provide suitable alignment or matching. |
| Set cardinality, distribution, or member relationships | Does pooling preserve the needed statistics? A mean or softmax-weighted average alone cannot reliably convey count. | Supply counts, other statistics, or interactions as required. |
| Combine information along graph relations | Are edges, directions, and relation attributes used? Are there enough propagation steps? | Pass and combine information along the required relations. |
| Order or continual updates | Can order, intervals, and prior state affect the current computation? | Retain and update the information the target needs. |

### 5.2 When can you conclude that the computation is impossible?

Three types of evidence commonly justify that conclusion.

1. **Algebraic limitation.** If the entire output is a linear sum of independently processed fields, it cannot express a multiplicative interaction between those fields. Account for any subsequent nonlinear readout before drawing this conclusion.
2. **Symmetry that makes required cases indistinguishable.** See [Section 3.2](#32-symmetries-can-also-make-cases-indistinguishable).
3. **Insufficient coverage or propagation steps.** For example, an output needs a three-hop relationship but the graph has only two one-hop propagation layers and no alternative path. A stacked convolution can likewise have insufficient receptive field.

A structure may be capable of representing a relationship yet hard to train. Record this as a hypothesis under [Section 2.2](#22-distinguish-established-requirements-from-design-hypotheses) until the evidence supports a stronger conclusion.

### 5.3 Determine the output's required behavior under permutation

| Task | Expected response to reordering |
| --- | --- |
| Predict a class or statistic for an unordered set | Reordering members alone should usually leave the result unchanged. |
| Predict a label per set member | Reordering the inputs should reorder the outputs correspondingly. |
| Process text or observations with meaningful order | Changing the order can change the meaning. The output must be free to change. |
| Renumber graph nodes | When nodes, edges, and output correspondence change consistently, node outputs should reorder and graph outputs should stay the same. |

The first two properties are permutation **invariance** and permutation **equivariance**, respectively. The level at which the output is defined determines which applies. [Zaheer et al., *Deep Sets*][zaheer-et-al-deep-sets]

Use permutations consistent with the input interface. In a fixed-field vector, swapping values between two semantically distinct columns changes the record itself.

## 6. Check 3. Can disallowed information reach the current output?

### 6.1 State what the output is allowed to use

| Task protocol | Allowed information | What to check |
| --- | --- | --- |
| Classify a complete object or process a complete document | All content of the supplied object | Did content from other objects or an extra answer enter? |
| Complete a masked region or missing field | Visible content, locations of unknowns, and given conditions | Did hidden ground truth enter a representation the output can still read? |
| Predict a query using support examples or retrieved records | The query input and the reference inputs and labels available at prediction time | Can the model see the query's answer in its inputs or through reference selection? |
| Predict with an optional modality absent | Modalities actually supplied and their missing status | Did the missing modality already participate in earlier fusion? |
| Predict a node or relation in a graph | Nodes, edges, attributes, and known labels given by the task | Has the label or relationship to be predicted already entered the input? |
| Batch or pack independent requests | Each request's own context and permitted resources | Do statistics, attention, convolution, state, or routing cross request boundaries? |
| Autoregressive or stepwise generation | Given conditions and the prefix allowed at this step | Can later unknown content enter through another path? |
| Online or positionwise prediction | Content already available for this output and permitted state | Does a window, statistic, or local encoding cross the allowed boundary? |
| Predict with an existing state | State formed from the current object and allowed context | Does it retain other objects or excluded content? |

Apply the project's evaluation exclusions to the records behind every reference library, support set or cache the predictor uses. When evaluating a new observation, exclude it and its copies before selecting its references. Apply the same rule when building candidate lists for training a downstream model on held-out queries. Keep independent observations of the same object when the deployment protocol allows them.

Reading across a complete image or document can be correct. A whole-set prediction may likewise require interactions across members.

Graph tasks also need an explicit protocol. The original graph convolutional network (GCN) paper used a transductive setting with features for all nodes and supervised labels for only some of them. Under that protocol, unlabeled evaluation-node features were available. [Kipf and Welling, *Semi-Supervised Classification with Graph Convolutional Networks*][kipf-and-welling-semi-supervised-classification-with-graph-convolutional-networks]

### 6.2 A later mask cannot undo earlier mixing

Ask whether disallowed information entered a representation the current output still reads. Examples include the following.

- Convolution or attention mixes hidden and visible regions before the hidden positions are masked.
- An input unit spans the visibility boundary. An image patch can include visible and hidden pixels, or tokenization can merge the end of an allowed prefix with later characters.
- Statistics are computed on complete content before only some positions are retained.
- All modalities are fused before one is marked absent at the end.

Each can leave an indirect dependency. The order “encode, then mask” alone does not establish one. Encoding may act entirely within independent units whose excluded representations never enter the retained path. In the masked autoencoder (MAE), for example, the encoder processes only visible patches. Locate the operation where mixing actually occurs. [He et al., *Masked Autoencoders Are Scalable Vision Learners*][he-et-al-masked-autoencoders-are-scalable-vision-learners]

For packed inputs, the relevant operations must use request boundaries. Resetting position indices alone cannot isolate requests in arbitrary attention, convolution, or state updates.

### 6.3 Statistics create information paths

For a prediction at every time step, a whole-sequence mean or variance changes earlier normalized inputs when the suffix changes. A causal attention mask applied afterward cannot remove this dependence. Determine which statistics the forward pass actually uses in training and in prediction. If standardizing each feature is necessary, use permitted fixed training statistics or compute them from the accessible prefix. Normalizing across features at one time is another option when the task tolerates that change of scale. To check the suspected path, hold the prefix, parameters, state and random draws fixed, change only the suffix, and recompute from raw input. Compare both the earlier normalized values and outputs. Equality on a single example leaves the general guarantee open.

| Operation | Scope of its statistics or dependence | What to check |
| --- | --- | --- |
| `LayerNorm(d)` | Representation dimensions within each position | Usually adds no cross-position dependence. |
| `LayerNorm([L, d])` | All positions and representation dimensions in a sample | In causal or online use, earlier positions can depend on later ones. |
| Batch normalization in training mode | Samples in the batch, and any additional axes the implementation reduces | Creates dependence across examples. Check evaluation configuration separately. |
| Mean or sum pooling, or normalization using statistics | Every position included in the calculation | Are padding positions included? |
| Dataset-level statistics, such as standardization parameters, target encodings, or a vocabulary | All data used to fit them | Did fitting use observations or labels outside the allowed data? |
| Capacity-limited mixture-of-experts (MoE) routing | Tokens in the same routing group | Other tokens can affect whether an expert processes this token. |

Layer normalization computes statistics across the trailing axes specified by its configuration. [PyTorch 2.9, LayerNorm][pytorch-2-9-layernorm]

By default, batch normalization uses current-batch statistics in training and running statistics in evaluation. With `track_running_stats=False`, it also uses current-batch statistics in evaluation. [PyTorch 2.9, BatchNorm1d][pytorch-2-9-batchnorm1d]

### 6.4 Distinguish forward inputs from the training mechanism

A training label used to compute the loss need not enter the prediction input. When a teacher or auxiliary branch has extra information, trace whether it enters the prediction path under review.

Autoregressive training can use the true prefix when inputs and outputs are aligned and the current prediction cannot see subsequent unknown content. The original Transformer achieved this by shifting the target sequence one position and masking attention appropriately. [Vaswani et al., *Attention Is All You Need*][vaswani-et-al-attention-is-all-you-need]

- A loss mask selects which outputs receive supervision.
- Stopping a gradient controls backpropagation.
- Neither operation by itself hides information in the forward input.

## 7. Check findings and state how far the evidence goes

Start with the computation path. Small, targeted checks can show whether the implementation behaves as the analysis predicts.

### 7.1 Choose a check that answers the question

| Question | Check | What the result can show |
| --- | --- | --- |
| Does the encoding merge a necessary distinction? | Construct two inputs differing only in that distinction. Compare all relevant encoded inputs. Derive the result algebraically where possible. | Whether the distinction has disappeared. |
| Can information reach an output? | Trace the actual operations, indices, masks, statistics, state, and readout backward. | Whether the implementation has a path. |
| Does this model depend on a particular input? | Hold other conditions fixed, change that input, and inspect intermediate representations and output. | Observed dependence for these parameters and samples. |
| Can disallowed information reach an output in this structure? | Fix allowed inputs, change excluded content, and rerun all processing that could mix them. Repeat with several random initializations, or analyze whether the output gradient with respect to excluded inputs is structurally zero. | A reproducible effect can reveal a path across the boundary. Interpret a zero gradient using [Section 7.2](#72-match-the-conclusion-to-the-evidence). |
| Does the permutation behavior meet the task? | Consistently permute members, identities, relation indices, and corresponding output order. | Whether the implementation behaves as specified on the cases checked. |
| Does the representation preserve count or scale? | Where the task allows, change member count, overall level, or scale. | Whether the representation distinguishes those changes. |

Keep the meaning of constructed inputs clear and vary only the factor under examination. If a change produces unrealistic inputs, narrow the interpretation accordingly.

### 7.2 Match the conclusion to the evidence

| Evidence | Supported judgment | What it does not establish |
| --- | --- | --- |
| Two cases that must remain distinct have identical complete encoded inputs | Downstream computation cannot distinguish those cases. | That every compression is unsuitable. |
| A downstream symmetry forces identical outputs for two cases the task must distinguish | The current structure cannot distinguish those cases. | That the symmetric structure must be abandoned. Position or identity information may suffice. |
| The complete graph has no relevant forward path | This output cannot obtain that information in this implementation. | That a larger input alone would fix it. |
| Changing a specified input changes the output | This computation depends on the input under the conditions checked. | Appropriate use or generalization. |
| Changing the input leaves the output unchanged | No effect was observed under these conditions. | Structural inability to use that information. |
| Changing excluded content with trained weights leaves the output unchanged | No effect across the boundary was observed with those weights. | Absence of a structural leakage path. |
| An input's gradient is zero | The examined derivative shows no local gradient. | Forward independence from the input. |

Fix the operating mode, randomness, and state. Use a suitable numerical tolerance. When testing hidden content, rerun all input processing that could mix it with visible content.

For behavior, keep the trained weights fixed. To investigate a structural path, also consider other parameter settings. A trained model may ignore an available path, or an activation may be saturated. Several random initializations can help expose the path. Failure to observe an effect still has the limits in the table.

### 7.3 Turn evidence into a conclusion

- Algebra establishes that necessary cases merge, or path analysis locates necessary information the output cannot reach. **Specify a required change.**
- A forward path capable of carrying disallowed information reaches the output. **Specify a required change**, regardless of the current behavioral result.
- Structural analysis finds no clear limitation in presence, reachability, or computation, yet the model performs poorly. **Record the training or performance question for later chapters.**

## 8. Specify the change

For each finding, give at least the following.

1. **Affected output.**
2. **Check and level.** Identify check 1, 2, or 3 and whether it concerns presence, reachability, computation, or observed use.
3. **Task requirement.** Give the distinction, relationship, invariance, or information boundary. Identify the basis as an established requirement or a hypothesis ([Section 2.2](#22-distinguish-established-requirements-from-design-hypotheses)).
4. **Current behavior of the encoding or computation.**
5. **Evidence and strength.** Distinguish algebra, path tracing, and a behavioral check ([Section 7.2](#72-match-the-conclusion-to-the-evidence)).
6. **Change.** Identify a required modification or a proposal to verify.

[xu-et-al-how-powerful-are-graph-neural-networks]: https://arxiv.org/abs/1810.00826
[pytorch-2-9-linear]: https://docs.pytorch.org/docs/2.9/generated/torch.nn.Linear.html
[zaheer-et-al-deep-sets]: https://arxiv.org/abs/1703.06114
[kipf-and-welling-semi-supervised-classification-with-graph-convolutional-networks]: https://arxiv.org/abs/1609.02907
[he-et-al-masked-autoencoders-are-scalable-vision-learners]: https://arxiv.org/abs/2111.06377
[pytorch-2-9-layernorm]: https://docs.pytorch.org/docs/2.9/generated/torch.nn.LayerNorm.html
[pytorch-2-9-batchnorm1d]: https://docs.pytorch.org/docs/2.9/generated/torch.nn.BatchNorm1d.html
[vaswani-et-al-attention-is-all-you-need]: https://arxiv.org/abs/1706.03762
