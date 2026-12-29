# Choose depth and width

**Contents**

[1. Specify what size means](#1-specify-what-size-means) · [2. Establish a starting configuration](#2-establish-a-starting-configuration) · [3. Choose depth and allocate blocks to stages](#3-choose-depth-and-allocate-blocks-to-stages) · [4. Choose widths and identify what must change together](#4-choose-widths-and-identify-what-must-change-together)

## Starting point

Start with the selected family and its feasible configuration. Depth can extend propagation, change the number of transformations, or change resolution at stage boundaries. Choose which of those properties to change. For width, distinguish the shared representation, branch width, expansion, heads and state. Match connected projections and residual paths when varying shared width.

## Scope and notation

Choose how many layers, blocks, or stages the backbone needs and how wide each part should be. Compare prediction quality, measured runtime, and peak memory. Earlier chapters established how the network organizes inputs, which features the output needs, which inputs must interact, and how the backbone connects them. Here those decisions become concrete choices.

- Should a Transformer have 4 blocks or 8?
- How many stages should a convolutional neural network (CNN) have? How many blocks and channels does each stage need?
- How many rounds of message passing should a graph neural network (GNN) perform, and how wide should the node representations be?
- Should the input encoder and backbone share a width of 128, 256, or another value?
- Which changes belong to the backbone width, the expansion inside a block, or the state dimension?

Keep additional computation and representation capacity when the prediction gain justifies their cost on the intended workload.

## 1. Specify what size means

### 1.1 Count layers, blocks, and stages consistently

| Unit | Meaning | What to record |
| --- | --- | --- |
| Layer | One transformation, such as a linear layer or a convolution. | For a multilayer perceptron (MLP), count hidden layers and record the final task projection separately. |
| Block | A group of operations repeated as a unit. It may contain several layers. | Count complete Transformer blocks. For a temporal convolutional network (TCN), also record convolutions per block. |
| Stage | A sequence of operations at one resolution, with one kind of representation or organization of computation. | For CNNs and hierarchical point networks, record stages, blocks per stage, and stage widths. |
| Message-passing round | One exchange and update of information between nodes. | Count layers inside each round's MLP separately. |
| Stacked recurrent layers | Recurrent transformations stacked at the same time step. | Record this depth separately from sequence length and the number of steps unrolled through time. |
| Repeated invocations | The number of times a module runs. | Identify which calls share parameters. |

Four TCN blocks with two convolutions each execute eight convolutions. Four blocks with one convolution each execute four. Calling both designs “four layers” hides this difference.

One block called eight times and eight independent blocks can do similar amounts of work. The independent blocks have approximately eight times as many block parameters. Record parameter sharing separately.

### 1.2 Distinguish the different widths

Width generally counts feature coordinates per position, node, state, or sample. A network can have several such widths.

| Width | What it controls | Example |
| --- | --- | --- |
| Backbone representation | Features passed between layers. | A Transformer's `d_model` or a GNN's node dimension. |
| Stage | Features at each resolution or level. | CNN channels $32\to64\to128\to256$. |
| Internal expansion | Intermediate dimension inside one block. | Hidden width in a feed-forward network (FFN) or channels inside a convolutional bottleneck. |
| State dimension | Internal state retained across updates. | The hidden state of a recurrent neural network (RNN) or the internal state of a state space model (SSM). |
| Shared latent dimension | Features used to combine the outputs of different modules. | The common output dimension of the branch and trunk networks in a deep operator network (DeepONet). |
| Local bottleneck | Features that can pass through one interface. | A projection after fusion or a bottleneck between stages. |

MLP-Mixer reports the channel width, the channel-mixing MLP hidden width, and the token-mixing MLP hidden width separately. One `hidden_dim` cannot describe all three. Likewise, a long short-term memory network (LSTM) with a projection can have a narrower output hidden state than its cell state. Record both. [MLP-Mixer][r1]

### 1.3 Decide which widths belong here

| Situation | Decision |
| --- | --- |
| The input encoder and backbone share an adjustable width. | Choose its starting value and alternatives here. Specify which parts change together. |
| A pretrained backbone requires a fixed input width. | Inherit the interface. For another width, choose a compatible model size or explicitly redesign the structure. |
| The input encoder has a local width and projects to a fixed backbone interface. | [The input interface](../model-design/input-interface.md#72-the-local-encoding-width-can-vary-independently) determines that local width. If it becomes a bottleneck, identify where to return. |
| The output head has internal dimensions and a final prediction dimension. | Keep the [Chapter 1](../model-design/output-specification.md#starting-point) decisions. Widening the backbone changes only the necessary head input interface. |
| The design specifies input length, patch size, sampling density, or node count. | Keep the [Chapter 2](../model-design/input-organization.md#starting-point) input design. These affect the cost of a given width. Treat changes to them as separate decisions. |

Changing a backbone from 128 to 256 features changes what the head receives. The final projection for a six-class task still has six outputs.

## 2. Establish a starting configuration

### 2.1 Choose a reference

| Available evidence | Where to start | Check first |
| --- | --- | --- |
| Suitable pretrained model | Start with a compatible size and compare available variants. | Input interface, available weights, target input size, deployment budget. |
| Credible baseline on a similar task | Reuse its depth, allocation across stages, and widths as the center of the comparison. | Similarity of input length, resolution, and required range of interactions. |
| Backbone family but no credible size reference | Build a small model that satisfies the structural requirements and leaves room for repeated experiments. | Minimum coverage, information bottlenecks, actual execution cost. |
| Existing model that needs to cost less | Start from the current model and remove or narrow parts that contribute little. | Which stages, blocks, or dimensions account for the resource pressure? |
| Existing model that needs better predictions | Test depth, width, or a different allocation in response to a specific shortcoming. | Is there evidence that scale limits quality? |

If the larger model starts from the smaller model's weights and should initially reproduce its predictions, [verify the first forward pass](../diagnosis/diagnose-learned-features.md#71-check-whether-the-new-model-can-preserve-an-existing-capability) before comparing training runs.

The introduction's priorities still apply. With limited data, give weight to structural assumptions that fit the task and to available pretrained models.

### 2.2 Engineering starting points when a reliable reference is unavailable

The family-specific starting configurations give **trial settings** for conventional architectures trained from scratch. Use them to build a model that runs and can be scaled in either direction. For large language models, high-resolution video, large graphs, or three-dimensional physical fields, prefer credible references for that domain.

For the configuration and nearby alternatives, read **Starting dimensions** in the selected family reference. Choose the applicable family under **Backbone families** in the skill entry.

Use these values to create meaningfully different candidates. A full grid or a run of every candidate is unnecessary. **Structural requirements take precedence.** A task that needs at least five rounds of local propagation still needs those connections even when a family trial starts at two.

## 3. Choose depth and allocate blocks to stages

### 3.1 Ask what an additional layer provides

| Structure and requirement | What depth may add | What to verify |
| --- | --- | --- |
| Local convolutions do not cover the necessary region. | A wider reach and further combinations of local features. | Does the path cover the region? Is output resolution adequate? |
| A TCN cannot reach far enough into history. | A longer history under the specified convolution design. | Required history, additional state, and compute cost. |
| A local GNN needs more distant neighbors. | A longer message-passing path. | Do those paths exist in the actual computation graph? Do useful distinctions survive propagation? |
| Global self-attention already connects every allowed position. | Further transformations, repeated interactions, and integration of information. | Does additional processing improve quality? Greater reach alone cannot explain the gain. |
| An elementwise MLP already receives all features of one element. | More nonlinear combinations within that element. | Does the element need more compositional depth? This operation adds no links between elements. |
| An RNN or SSM already updates state over the entire input. | More processing per time step and possibly levels of state. | Does state become more useful, and is the latency per update acceptable? |
| Existing blocks largely repeat the same work. | Possibly only additional cost. | Does removing some blocks preserve quality? |

Ask two questions. **Can the required information reach the output?** Structural analysis can rule out candidates that plainly lack the necessary paths. **Once it arrives, does the network process it effectively?** This usually requires comparing trained models. For example, the original Transformer encoder lets one position directly use information from every allowed position. Additional blocks can transform that information further.

Coverage constrains depth without determining the optimum. Suppose each TCN block has two convolutions with the same dilation, kernel width $k=3$, and stride 1. With four blocks of dilation $d_b=1,2,4,8$, the receptive field spans

$$
R=1+2(k-1)\sum_b d_b=1+2\times(3-1)\times(1+2+4+8)=61.
$$

Here $R$ counts positions on the input grid of this path. If the task requires at least 100 consecutive positions, revise the design. Even 128 channels still cover only 61 positions. Once the path reaches far enough, compare prediction quality to determine what further depth adds.

### 3.2 Choose stage count and within-stage depth separately

An extra block at the current resolution and a new stage with downsampling have different effects.

| Change | Main effect | Hypothesis |
| --- | --- | --- |
| Add blocks to an existing stage. | More processing at the same resolution. | Features at this scale need more combinations. |
| Add a coarser stage. | Changes the hierarchy, resolution, and organization of subsequent work. | A coarser representation will help. |
| Move some blocks earlier. | More work at finer resolution. | Details need more processing before compression. |
| Move some blocks later. | More work at coarser resolution. | The task depends on broader or more abstract combinations. |
| Remove stages while retaining some blocks. | Fewer resolution changes and a new allocation of depth. | The current hierarchy compresses too much or adds unnecessary cost. |

Record both sequences

$$
(L_1,L_2,\ldots,L_S)
$$

and

$$
(C_1,C_2,\ldots,C_S),
$$

where $S$ is the number of stages, $L_s$ the number of blocks in stage $s$, and $C_s$ its channel count. For example,

$$
(L_1,L_2,L_3,L_4)=(2,2,4,2)
$$

tells an engineer more than “10 blocks.” Choose stage count here while respecting the earlier resolution, information-path, and readout requirements. Revisit [Chapter 4](backbone-selection.md#starting-point) if a new stage introduces downsampling or fusion. When expanding from a few blocks to many, check whether [Chapter 6](../blocks/network-blocks.md#starting-point)'s residual paths, normalization, and initialization still suit the depth.

## 4. Choose widths and identify what must change together

### 4.1 Identify the capacity to increase

| Limitation or hypothesis | Width to test | Scope of the change |
| --- | --- | --- |
| Representations passed between layers may be too narrow. | Widen the shared backbone representation. | Input position count is a separate decision. |
| The interface is adequate, but computation inside a block may be limited. | Widen the FFN or internal expansion. | Other backbone channels can stay fixed. |
| One stage carries a heavier load. | Widen that stage. | A uniform multiplier is optional. |
| Too little state survives across updates. | Increase the relevant state dimension. | Stacked depth measures something else. |
| A fusion or compression step forms a bottleneck. | Adjust that point and its adjacent interfaces. | Widening all later layers may have little effect. |
| Branches perform different amounts of work. | Adjust their widths separately. | Structural symmetry alone does not justify equal width. |

A narrow representation can preserve everything the task needs. Test suspected bottlenecks. If two inputs that require different predictions already have identical encodings, a deterministic downstream network cannot recover the distinction by widening. Return to [input organization](../model-design/input-organization.md#starting-point) and [information and relationships](../model-design/information-and-relationships.md#starting-point) to locate the loss.

### 4.2 Adjust a shared input width across the network

Let the encoder output be

$$
Z\in\mathbb{R}^{B\times N\times d},
$$

where $B$ is batch size, $N$ is the number of units per sample (tokens, parts, or graph nodes), and $d$ is each unit's width. If the encoder and blocks share $d$, choose it once. Different input and backbone widths require an explicit conversion.

For a change from $d=128$ to $d=256$, check each interface.

| Part | Required adjustment |
| --- | --- |
| Input projection | Output the new $d$. |
| Added position, identity, or condition encoding | Match the new shape where addition is used. |
| Backbone blocks | Update maps that receive or produce the representation. |
| Residual paths and stage transitions | Keep additions and projections compatible. |
| Internal expansion | Decide whether to preserve the absolute hidden width or the expansion ratio. |
| Normalization parameters and group constraints | Match the new dimensions using the design from [Chapter 6](../blocks/normalization.md#starting-point). |
| Head input | Update the receiving dimension while preserving the prediction's meaning and final size. |

A pretrained backbone with input width 768 requires an adapter whose output fits that interface.

### 4.3 Distinguish Transformer width, FFN width, and head count

Specify three quantities,

$$
d,\qquad d_{\mathrm{ff}},\qquad h,
$$

the representation width shared between layers, the FFN intermediate width, and the number of attention heads, respectively. Ordinary equal-width multi-head attention uses

$$
d_h=\frac{d}{h}.
$$

State which quantity remains fixed when a width changes.

| Rule | Example | What changes |
| --- | --- | --- |
| Fix head count, change total width. | $d:128\to256,\ h=4$ | Head width rises from 32 to 64. |
| Fix head width, change total width. | $d:128\to256,\ d_h=32$ | Head count rises from 4 to 8. |
| Fix total width, change head count. | $d=128,\ h:4\to8$ | Head width falls from 32 to 16. |
| Fix backbone width, widen the FFN. | $d=128,\ d_{\mathrm{ff}}:256\to512$ | More transformation capacity at each position. |

Each comparison answers a different question. For a standard two-layer FFN, try $d_{\mathrm{ff}}/d=4$ and compare a nearby ratio such as 2. A gated FFN with three projections, such as a Swish-gated linear unit (SwiGLU), needs a different calculation. A common choice is $d_{\mathrm{ff}}\approx\tfrac23\times4d$, giving approximately the parameter count of an ordinary FFN with expansion 4.

### 4.4 Vary width by stage

A single multiplier is convenient for a first comparison. For a starting sequence of

$$
32\to64\to128\to256,
$$

compare halving or doubling all widths. If later comparisons show that most of the benefit comes from the last two stages, try

$$
32\to64\to192\to384.
$$

- Early stages generally process more positions, so widening them can be expensive in activation memory.
- Later stages can have large channel matrices with many parameters despite processing fewer positions.
- Concatenation increases the next layer's input width. Use the actual concatenated dimension.
- Encoders and decoders, or branches for different modalities, can have different sizes.

[r1]: https://arxiv.org/pdf/2105.01601
