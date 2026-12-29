# Choose a feasible backbone

## Starting point

Work back from the output features to the relationships the computation must preserve or learn. Identify the axes, direction, required range and available context or state. Start with a feasible family whose operations express those requirements. Specify enough of its depth, width, connectivity, readout and execution to test reach and resource use. Keep an alternative when its different assumptions could change task performance.

## Scope and notation

Use the specified inputs, the features the output head needs, and the required relationships to choose and configure candidate backbones. Describe each candidate well enough to judge feasibility. Explain how information moves, what extent each computation covers, which features reach the output head, how prediction runs, and where the principal costs arise.

If the family is already known, its entry in the [comparison table](#21-start-with-the-computation-the-task-needs) leads directly to its design guidance. Later chapters address systematic depth and width adjustments, network block configuration, and training configuration.

## 1. Establish the starting conditions and deliverables

### 1.1 Results to use

| Existing result | What to read | Consequence for backbone choice |
| --- | --- | --- |
| **Output-head design** | Does the head need features at each position, a global feature, multiple resolutions, or features it can query? | Preserve the required information and expose a suitable feature interface. |
| **Model input design** | Tensor axes, input units, encoding width, position and identity information, known relations, context, and resolution | Determines what the backbone receives and which computations its shapes and size permit. |
| **Information and relationship checks** | Required relationships and distinctions, allowed information, and identified gaps | Determines the connections, reach, and access restrictions needed. |
| **Starting direction and design constraints** | Credible structural assumptions, effective data size, available pretrained models, operating conditions, and resource limits | Determines candidate priority and which designs can be ruled out early. |

### 1.2 Results to deliver

- Backbone candidates specified with the table in [Section 3](#3-specify-each-candidate-in-enough-detail-to-judge-it), each detailed enough to estimate coverage and resource use.
- At least one simple reference when there is no reliable hypothesis about the relationships, so later evaluation can check whether added complexity produces a consistent gain.
- The structural claims about each candidate that still require evaluation.

Distinguish two judgments throughout.

- **Structural access to information** follows from connections, receptive fields, state updates, or the extent of attention.
- **Effective use of that information after training** requires evaluation.

## 2. Turn relationship requirements into backbone candidates

### 2.1 Start with the computation the task needs

A task can require several relationships and combine several families. Use the table to identify feasible candidates. Open a family's guidance when choosing its computation or starting dimensions.

| Relationship requirement | Structures to consider | What to check |
| --- | --- | --- |
| Input coordinates are fixed, or a specified axis must be mixed | [Vector multilayer perceptron (MLP), axial or token-mixing MLP](dense-mixing.md) | Coordinate meaning, parameter sharing, and length and shape compatibility. |
| A local pattern recurs at nearby positions | [Spatial convolution or local connections](spatial-convolution.md) | Meaning of the convolution axes, coverage, and resolution. |
| Local patterns recur in an ordered input and the required context is fairly well defined | [Temporal convolution or temporal convolutional network (TCN)](temporal-convolution.md) | Coverage, direction, position alignment, and incremental cache. |
| The history representation must update as inputs arrive | [Recurrent neural network (RNN), gated recurrent unit (GRU), or long short-term memory (LSTM) network](recurrent-updates.md) | State capacity, initialization, reset, update cost, and retained history. |
| Structured state updates must handle a long ordered input | [State space sequence model (SSM)](state-space.md) | State organization, dependence of updates on input, scan direction, and execution. |
| Positions need to interact dynamically according to content | [Attention or Transformer](attention.md) | Interaction range, actual unit count, and execution cost. |
| Element order is arbitrary or the input has point-set geometry | [Set network or point-cloud network](sets.md) | Permutation behavior, element interactions, neighborhood scale, and count information. |
| Edges, relation types, or adjacency define relationships | [Graph message-passing network](message-passing.md) | Message direction, edge information, propagation extent, and actual computation graph. |
| Inputs and outputs represent functions or fields | [Neural operator](neural-operators.md) | Operator implementation, discretization, frequencies, or arrangement of query branches. |

For tasks that need both local detail and broad context, one option is to process neighborhoods first, then let fewer units interact. Another is to retain branches at multiple resolutions.

Give each computation a purpose. For example,

- local convolution extracts reusable patterns,
- global interaction establishes long-distance relationships, and
- multiscale connections let broader context affect higher-resolution features.

### 2.2 Retain the established candidate priorities

| Existing condition | Selection principle |
| --- | --- |
| **Limited effective supervision and credible structural assumptions** | Give priority to candidates consistent with those assumptions, such as local reuse, known graph relations, or a specific symmetry. |
| **A suitable pretrained model exists** | Check whether its inputs, available features, and execution meet the task before redesigning it. |
| **Content primarily determines relationships** | Give dynamic interaction higher priority and assess whether every layer needs global interaction. |
| **Frequent incremental predictions** | Examine recurrent state or cacheable computation first. Specify update cost and persistent state. |
| **No reliable relationship hypothesis** | Retain a simple reference and test whether more complex computation gives a stable gain. |
| **Substantial operating constraints** | Judge feasibility using actual lengths, resolutions, batch sizes, and hardware. |

For a pretrained candidate, record what the existing weights fix or constrain.

- Input feature width and shapes between layers.
- Position representation and supported input shapes and lengths.
- Feature layers available for extraction.
- Adaptations required by the existing inputs and outputs.

For a feasibility decision, establish whether the required observations can enter, the head can read the features it needs, and the model fits the execution budget. For reused weights, [choose what to train](../transfer/adaptation-scope.md#starting-point) if that choice is open. If the groups are known, [decide which ones need more protection](../transfer/adaptation-scope.md#54-set-relative-update-strengths-for-inherited-and-new-parameters) or go directly to [calculating their learning rates](../training/training-configuration.md#describe-each-groups-rate-as-a-multiple-of-a-base-rate).

## 3. Specify each candidate in enough detail to judge it

For each serious candidate, complete the following specification using the guidance for the selected family.

| Item | Required detail |
| --- | --- |
| **Input interface** | Tensor shapes, axis meanings, valid positions, and supplied position, identity, and relationship information. |
| **Feature outputs** | Which features the backbone exposes, their shapes, position correspondence, and scales. |
| **Main computation** | Which axes mix, which positions interact, and where parameters are shared. |
| **Connections** | Serial, residual, concatenated, and long skip connections, and fusion between stages ([Section 6](backbone-connections.md#6-connect-the-backbone-modules)). |
| **Reach** | Receptive field, number of graph hops, attention range, or the updates a state passes through. |
| **Provisional size** | Enough stages, layers, widths, and state dimensions to calculate coverage and cost. |
| **Prediction procedure** | Whole input, chunks, or incremental updates, and whether state persists across calls. |
| **State and caches** | Stored contents and shapes, initialization, reset, and conditions for reuse. |
| **Conditions and multiple feature streams** | Where they meet and whether they concatenate, interact, modulate, gate, or generate parameters. |
| **Principal costs** | Resources for parameters, activations, interactions, neighborhood computations, and persistent state. |
| **Structural claims to evaluate** | Abilities that the connections alone cannot establish. |

Provisional depth and width make feasibility assessable. For example, a TCN needs an explicit convolution configuration to calculate coverage. Later chapters address final sizing and adjustments.
