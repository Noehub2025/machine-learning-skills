# Connect or revise a backbone

**Contents**

[5. Add the computational mechanisms the family needs](#5-add-the-computational-mechanisms-the-family-needs) · [6. Connect the backbone modules](#6-connect-the-backbone-modules) · [7. Design a new structure](#7-design-a-new-structure)

## Starting point

Trace what each component produces and which later component needs it. Identify a specific missing path, interaction, symmetry or scale before adding a mechanism. Check axes, masks, source identity and readout at each join. Compare the revised computation with the project baseline on the capability that motivated the change.

## 5. Add the computational mechanisms the family needs

These mechanisms apply across families. Specify how each changes the computation and the configuration needed to judge feasibility.

| Mechanism | What to specify | Structural conditions to check |
| --- | --- | --- |
| **Branching and fusion of feature streams** | Where encoded features interact through concatenation, cross-attention, or staged fusion | Alignment, timing of interaction, and where compression occurs. |
| **Conditional routing and mixture of experts (MoE)** | Routing unit, active experts, shared paths, capacity, and overflow behavior | Computation actually activated, total weight storage, allocation, and communication. |
| **Dynamic parameter generation** | Which parameters are generated per sample, position, or task, and how they are reused | Generation granularity, extra computation, and parameter storage. |
| **Equivariant computation** | Feature types and operations for the specified transformation | Do the intermediate operations preserve the required transformation law? |
| **A finite number of shared updates** | How update modules connect, whether parameters are shared, and how many times to execute them | State interface, reach, and execution cost. |

Expert capacity and overflow handling affect which computations run. In Switch Transformer, for example, units that exceed an expert's capacity bypass expert computation and pass to the next layer through the residual path. For dynamic parameter generation, count the work of both the generator and the computation that uses the generated weights. HyperNetworks illustrate this design. [Shazeer et al., sparsely gated MoE][shazeer-et-al-sparsely-gated-moe] · [Fedus et al., Switch Transformer][fedus-et-al-switch-transformer] · [Ha et al., HyperNetworks][ha-et-al-hypernetworks]

For an equivariant computation, use the transformation requirements already established. Specify the following.

- The intermediate feature types, such as scalars, vectors, or more general group representations.
- The operations that preserve the transformation law. Linear layers, nonlinearities, normalization, downsampling, and position representations can all break it. Group-equivariant convolution illustrates a way to preserve the property layer by layer. [Cohen and Welling, *Group Equivariant Convolutional Networks*][cohen-and-welling-group-equivariant-convolutional-networks]
- Whether the head requires equivariance or invariance. A final symmetric aggregation is a common way to obtain invariance.

Leave scale adjustments, network blocks, and specialized training settings to their respective chapters.

## 6. Connect the backbone modules

The connections between modules determine how the backbone updates representations, carries information, and reuses features. The same convolution, attention, or multilayer perceptron (MLP) can behave differently with different connections.

| Structural need | Connection to consider | What to specify |
| --- | --- | --- |
| **Process the current representation layer by layer** | Serial connection | Inputs and outputs per stage, and where dimensions or resolution decrease. |
| **Combine an existing representation with a learned update** | Residual addition | Start and end of the shortcut, modules it spans, and merge point. |
| **Retain a bypass as shapes change** | Adapted shortcut | Transformations of resolution, channels, and position correspondence. |
| **Explicitly reuse features from several layers** | Concatenation or dense cross-layer connections | Features retained and growth in channel count and storage. |
| **Carry early detail to a later stage** | Long encoder–decoder skip or lateral connection | Corresponding scales, crop and sampling alignment, and fusion. |
| **Combine functions or scales that complement each other** | Multiple branches with fusion | Branch responsibilities, when they interact, and the merged interface. |

### 6.1 Basic residual connection

$$
y=S(x)+F(x),
$$

where

- $x$ is the feature entering the connection,
- $F$ is the main branch transformation,
- $S$ is the shortcut, and
- $y$ is the merged feature.

For compatible interfaces, choose $S(x)=x$, giving

$$
y=x+F(x).
$$

The transformed branch learns an update relative to the input, and the shortcut carries the input directly into the sum. This changes the parameterization of the representation and the signal paths between layers. It is the basic residual construction in a residual network (ResNet). [He et al., *Deep Residual Learning for Image Recognition*][he-et-al-deep-residual-learning-for-image-recognition]

Specify adaptation when branch shapes differ. Addition requires compatible dimensions and correct correspondence between spatial positions, sequence positions, or objects.

### 6.2 Residual connections, concatenation, and long skips

| Organization | Form | What to check |
| --- | --- | --- |
| **ResNet residual connection** | Add the input, or its adaptation, to the transformed result | The sum merges both into one representation and requires aligned interfaces. |
| **Densely connected network (DenseNet)** | Concatenate earlier features for use by later layers | Distinct feature channels are explicitly reused. Track channel and storage growth. |
| **U-Net long skip** | Carry encoder features to the corresponding decoder stage | Check spatial correspondence, detail transfer, and fusion location. |

DenseNet explicitly reuses earlier features by concatenation. The original U-Net combines contracting-path features with expanding-path features. Its unpadded convolutions leave the contracting-path feature maps larger at the skip connection, requiring a crop before concatenation. This is an example of the alignment specification in [Section 4.B](spatial-convolution.md#4b-spatial-convolution-and-multiscale-structures). [Huang et al., DenseNet][huang-et-al-densenet] · [Ronneberger et al., U-Net][ronneberger-et-al-u-net]

An identity shortcut at the same position changes the path between layers without adding reads from distant positions in time or space. Combine the dependencies of all branches. How closely the full residual block approximates an identity map, and how forward and backward signals propagate, also depend on the shortcut and operations after addition. [He et al., *Identity Mappings in Deep Residual Networks*][he-et-al-identity-mappings-in-deep-residual-networks]

### 6.3 Specify the connections in the candidate

For the connections entry in [Section 3](backbone-selection.md#3-specify-each-candidate-in-enough-detail-to-judge-it), record at least the following.

- Each shortcut's or skip connection's start, end, and intervening modules.
- Adaptation where shapes change, including changes in resolution, channels, and position correspondence.
- Fusion method, such as addition, concatenation, or gating, and the resulting interface.
- Padding, cropping, and sampling alignment for cross-scale connections.
- Channel count and storage growth from concatenated or dense connections.

When connections change reach, recalculate the reach entry in [Section 3](backbone-selection.md#3-specify-each-candidate-in-enough-detail-to-judge-it) across the combined branches.

## 7. Design a new structure

Starting every design by picking a convolutional neural network (CNN), recurrent neural network (RNN), graph neural network (GNN), or Transformer and tuning it confines the search to existing answers. Use Section 4 to understand and implement mechanisms. You can reuse a family, change its assumptions, redistribute its computational responsibilities, or propose a candidate without an established family name.

### 7.1 Identify what limits the current computation

Identify the specific limitation. Can information reach its destination? Is it lost on the way? Do the interactions fit the relationship? Is a computation that meets the requirement too expensive? Use structural analysis and existing evaluation results where available. A fresh, full diagnosis is unnecessary when the limitation is already clear.

| Limitation | Specific question | Possible design change |
| --- | --- | --- |
| **Required information cannot reach the target position** | Which positions lack a path? Where does the current reach end? | Add connections, cross-scale paths, distant interactions, or intermediate representations. |
| **Reach requires too many sequential dependencies** | Must the relationship pass along a long chain? | Shorten paths, change the hierarchy, or separate work that can run in parallel. |
| **Compression erases a required distinction** | Which inputs become indistinguishable after the current aggregation? | Delay compression, retain a fine-grained branch, or change aggregation or readout. |
| **Interactions do not reflect how the relationship varies** | Does the relationship depend on fixed positions, content, state, or a condition? | Change how weights are produced or shared, how conditioning works, or how connections form. |
| **Structural assumptions do not fit the task** | What does the present sharing, locality, symmetry, or state organization rule out? | Revise the faulty assumption and retain credible constraints. |
| **The relationship can be computed only at unacceptable cost** | Does cost arise from pairwise interactions, sequential dependency, representation count, or persistent state? | Factor the computation, execute selectively, introduce a hierarchy, compress, or reuse work. |

Some limits follow directly from the computation graph. Others remain hypotheses. For example,

- without another path across positions, a local convolution cannot access positions outside its receptive field,
- whether a fixed-width state is insufficient for a particular historical detail usually requires task evidence, and
- adding dynamic interactions does not by itself prove that the relationship becomes easier to learn.

Start a proposal from a specific capability or execution requirement. It can follow from an existing model's weakness or directly from a new task. Work can begin before every established model has been tried.

### 7.2 Separate the responsibilities before replacing a module

One module often does several jobs. Replacing it wholesale can fix one limit while removing another capability. Identify those responsibilities first.

| Responsibility | Question |
| --- | --- |
| **Store information** | Does the model retain features at each position, a fixed state, a few summaries, or hierarchical representations? |
| **Decide what is relevant** | Does relevance depend on position, known relationships, input content, or external conditions? |
| **Move information** | Along which connections does information reach the positions that need it? |
| **Process local features** | Once the information has been read, how is a new representation formed? |
| **Distinguish identities and relationships** | How does the computation identify positions, fields, objects, or edges? |
| **Order execution** | Which steps genuinely depend on their predecessors? Which can run in parallel or be reused? |

This matters especially for a substantial structural change. A unidirectional recurrent module, for example, can simultaneously

- accumulate information in order,
- compress prior history,
- restrict access to future inputs, and
- support incremental updates with a fixed-size state.

If recurrence is removed to enable parallel execution, explain how the candidate will store history, represent order, preserve the information boundary, and execute incremental prediction. Each responsibility that the task still needs must have an identified implementation.

### 7.3 Choose which computational rule to change

Adding a module is only one option. Ask which rule could make the required relationship easier to express or less expensive to compute.

| Design dimension | What can change? | Potential value | What to check |
| --- | --- | --- | --- |
| **Connections** | Local, global, hierarchical, cross-scale, or content-selected connections | Alters reach and information paths. | Pair count, reach of required relationships, and cost of forming connections. |
| **Interaction weights** | Fixed parameters, relative-position functions, content-dependent or condition-dependent weights | Allows interactions to follow changes in the relationship. | How dynamic weights are computed and whether data supports the extra flexibility. |
| **Information storage** | Fixed state, features per position, multiple summaries, or hierarchical memory | Changes compression and access. | Which details remain individually accessible, and state and storage cost. |
| **Division of computation** | Separate relevance from content transfer, or position mixing from channel processing | Different computations can serve different requirements. | Are the interfaces sufficient? Has any responsibility been lost? |
| **Parameter sharing** | Share by position, relation type, scale, or condition | Imposes a more suitable assumption or removes inappropriate sharing. | Parameter count, identity distinctions, and scope of generalization. |
| **Intermediate representations and compression** | Where to merge units and which branches keep detail | Adjusts the balance between cost and information retention. | Which required distinctions survive compression? |
| **Execution dependencies** | Serial, parallel, chunked, cached, or selective execution | Can reduce unnecessary waiting or repetition. | Were dependencies actually removed? Does the implementation gain from the change? |

For example, a temporal convolutional network (TCN)'s fixed temporal neighborhoods, parameter sharing across time, and hierarchical composition are all assumptions one can revisit. A redesign must still handle direction, output alignment, and an implementable cache.

### 7.4 State the mechanism the proposal is intended to test

| Proposal item | What to specify |
| --- | --- |
| **Task requirement** | Which relationship, information retention, or execution condition is needed? |
| **Current mechanism and limitation** | How is the requirement addressed now, and where is the limit? |
| **Proposed change** | Which connections, weights, sharing, state, compression, or execution dependencies change? |
| **Expected effect** | Why could the change improve the intended capability or cost? |
| **Properties to preserve** | Input and output interfaces, position correspondence, information boundary, symmetries, and other known constraints. |
| **Added cost** | Parameters, interactions, activations, persistent state, and possible learning difficulty. |
| **Executable configuration** | Computation graph, shapes, necessary size, sharing, and actual execution method. |
| **Claim to test** | Which results would support or weaken the proposed explanation? |

The expected effect often matters most. For example, the target relationship depends on content, but distant information currently passes through a single shared summary. The candidate retains local features and lets different positions read several intermediate representations according to content. It should help distinct queries retrieve different information, at the cost of dynamic reads and subject to the intermediate representations' capacity. This specifies what a later evaluation must test more precisely than saying that attention increases expressiveness. The full experiment belongs to that later evaluation.

[shazeer-et-al-sparsely-gated-moe]: https://arxiv.org/abs/1701.06538
[fedus-et-al-switch-transformer]: https://arxiv.org/abs/2101.03961
[ha-et-al-hypernetworks]: https://arxiv.org/abs/1609.09106
[cohen-and-welling-group-equivariant-convolutional-networks]: https://arxiv.org/abs/1602.07576
[he-et-al-deep-residual-learning-for-image-recognition]: https://arxiv.org/abs/1512.03385
[huang-et-al-densenet]: https://arxiv.org/abs/1608.06993
[ronneberger-et-al-u-net]: https://arxiv.org/abs/1505.04597
[he-et-al-identity-mappings-in-deep-residual-networks]: https://arxiv.org/abs/1603.05027
