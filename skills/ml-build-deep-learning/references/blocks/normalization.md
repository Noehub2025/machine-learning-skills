# Choose normalization statistics

**Contents**

[2.1 Identify the elements that supply the statistics](#21-identify-the-elements-that-supply-the-statistics) · [2.2 Specify the statistics axes and affine parameter axes](#22-specify-the-statistics-axes-and-affine-parameter-axes) · [2.3 Normalization introduces information dependencies](#23-normalization-introduces-information-dependencies) · [2.4 A padding mask does not automatically fix normalization](#24-a-padding-mask-does-not-automatically-fix-normalization) · [2.5 Distinguish training statistics, prediction statistics, and freezing](#25-distinguish-training-statistics-prediction-statistics-and-freezing) · [2.6 Check whether normalization removes information the task needs](#26-check-whether-normalization-removes-information-the-task-needs) · [3.1 Match the statistical conditions and the representation](#31-match-the-statistical-conditions-and-the-representation) · [3.2 Small batches require more than a sample count](#32-small-batches-require-more-than-a-sample-count) · [3.3 Choose the group count and the statistical set size](#33-choose-the-group-count-and-the-statistical-set-size) · [3.4 Specify the stabilizer, affine parameters, and precision](#34-specify-the-stabilizer-affine-parameters-and-precision) · [3.5 Optional attention settings for query/key normalization and score scale](#35-optional-attention-settings-for-querykey-normalization-and-score-scale)

## Starting point

Name the axes used to estimate each mean or scale and the information available at prediction. A sequence model can leak future values through statistics computed across time before a causal mask. With small or changing batches check which statistics are used during evaluation. Confirm that centering or scaling preserves distinctions such as absolute magnitude when the task needs them.

## Scope and notation

Turn the chosen backbone computation into blocks that can be implemented. Choose normalization, residual connections, activations, stochastic perturbations, and initialization together. Specify conditional modulation or block sharing where needed, and define how each component behaves during training and prediction. Start with the computation each block must perform, the meaning of its input and output tensors, and its approximate depth and width.

| Earlier decision | What the block inherits |
| --- | --- |
| Input design ([Chapter 2](../model-design/input-organization.md#starting-point)) | Tensor layout, valid positions, padding, conditions, and their shapes. |
| Information and relationships ([Chapter 3](../model-design/information-and-relationships.md#starting-point)) | Which inputs may influence one another and which must stay isolated. |
| Backbone ([Chapter 4](../backbone/backbone-selection.md#starting-point)) | Convolution, attention, state update, message passing, or other computation, and the connections between blocks. |
| Depth and width ([Chapter 5](../backbone/network-size.md#starting-point)) | Block count, input and output widths, expansion width, and stage transitions. |
| Output head ([Chapter 1](../model-design/output-specification.md#starting-point)) | What the upstream features must preserve and which representation the head receives. |
| Pretrained or established reference structure | Normalization placement, activation, special initialization, and runtime state. |

For example, write a residual block as

$$
y=\psi_{\mathrm{out}}\!\left(S(x)+\alpha\odot F(x)\right).
$$

Here $x$ is the block input. The residual branch $F$ may include normalization, linear maps, convolution, attention, activations, and random perturbations. The shortcut $S$ can be the identity or include projection or sampling. The branch scale $\alpha$ can be fixed, learned, or generated from a condition. The symbol $\odot$ means elementwise multiplication. Specify how dimensions broadcast. After addition, $\psi_{\mathrm{out}}$ can be the identity, an activation, or a normalization. The result is $y$. Specify every operation in this expression.

## 2. Normalization

Ask six questions before choosing a normalization method.

1. Which tensor is normalized?
2. Which elements contribute to the statistics?
3. May a prediction use those elements together?
4. Do training and prediction use the same source of statistics?
5. Which offsets or amplitudes does normalization remove?
6. What affine parameters, groups, numerical stabilizer, and precision will it use?

### 2.1 Identify the elements that supply the statistics

For normalization that subtracts a mean and divides by a standard deviation, write

$$
\mu_i=\frac{1}{|\mathcal S_i|}\sum_{j\in\mathcal S_i}x_j,
$$

$$
v_i=\frac{1}{|\mathcal S_i|}\sum_{j\in\mathcal S_i}(x_j-\mu_i)^2,
$$

$$
y_i=\gamma_i\frac{x_i-\mu_i}{\sqrt{v_i+\epsilon}}+\beta_i.
$$

Here $i$ identifies an output element. Its statistical set $\mathcal S_i$ has mean $\mu_i$ and variance $v_i$. The learned scale $\gamma_i$ and offset $\beta_i$ can be shared across positions. The term $\epsilon$ stabilizes the denominator. Batch normalization (BN), layer normalization (LN), group normalization (GN), and instance normalization (IN) define $\mathcal S_i$ differently.

Root mean square layer normalization (RMSNorm) uses the mean square without subtracting the mean.

$$
y_i=\gamma_i\frac{x_i}{\sqrt{\dfrac{1}{|\mathcal S_i|}\sum_{j\in\mathcal S_i}x_j^2+\epsilon}}.
$$

Common implementations learn a scale and omit the offset. Check the implementation. RMSNorm still changes amplitude.

### 2.2 Specify the statistics axes and affine parameter axes

Let $B$ be batch size, $C$ channels, $H,W$ spatial dimensions, $T$ sequence length or position count, $D$ feature width per position, and $G$ the number of GN groups.

| Configuration | Layout | Elements in one statistical set | Usual affine parameters | Source of prediction statistics |
| --- | --- | --- | --- | --- |
| BN on vectors | $[B,D]$ | One feature across $B$. | Scale and offset per feature. | Running statistics from training by default. |
| BN on sequences | $[B,C,T]$ | One channel across $B,T$. | One pair per channel. | Running statistics by default. |
| BN on images | $[B,C,H,W]$ | One channel across $B,H,W$. | One pair per channel. | Running statistics by default. |
| `LayerNorm(D)` | $[B,T,D]$ | One sample and position across $D$. | Shape $[D]$, shared across samples and positions. | Current input. |
| `LayerNorm((C,H,W))` | $[B,C,H,W]$ | One sample across $C,H,W$. | Shape $[C,H,W]$ by default. | Current input. |
| `GroupNorm(G,C)` | $[B,C,H,W]$ | One sample and group, across channels in the group and $H,W$. | One pair per channel. | Current input. |
| InstanceNorm | $[B,C,H,W]$ | One sample and channel across $H,W$. | One pair per channel if affine parameters are enabled. | Current input by default. Some implementations allow running statistics. |
| `RMSNorm(D)` | $[B,T,D]$ | One sample and position, taking the mean square over $D$. | Usually a scale of shape $[D]$. | Current input. |

These are specific configurations. PyTorch's LayerNorm and RMSNorm use the trailing dimensions in `normalized_shape`. GroupNorm uses channels within a group and the spatial positions for its statistics and gives each channel its own affine parameters. [PyTorch LayerNorm][r1] · [PyTorch RMSNorm][r4] · [PyTorch GroupNorm](https://docs.pytorch.org/docs/2.15/generated/torch.nn.GroupNorm.html)

**Statistics and affine parameters can use different axes.** GN computes statistics over a group and all spatial positions while learning a separate scale and offset per channel.

**Matching the statistical set does not establish equivalence.** `GroupNorm(1,C)` and `LayerNorm((C,H,W))` use the same set but have different default affine shapes and degrees of freedom. `GroupNorm(C,C)` and channelwise InstanceNorm use the same set, but their affine, $\epsilon$, and running-statistic settings must also agree.

**Match the interface to the layout.** Applied to $[B,C,H,W]$, `LayerNorm(C)` expects the *last* dimension to have size $C$. If $W=C$, the call can succeed while normalizing the wrong axis. To normalize channels independently at each location, rearrange to $[B,H,W,C]$ or use an implementation that explicitly supports channels first.

**Affine parameters can tie the model to a resolution.** Ordinary `LayerNorm((C,H,W))` includes $H,W$ in its parameter shape. Check whether this fits a model that must accept different spatial sizes. The specified normalized shape must also match the trailing input dimensions.

### 2.3 Normalization introduces information dependencies

When two elements contribute to the same statistics, one can influence the other's normalized output.

| Situation | Check | Possible choice |
| --- | --- | --- |
| A position may access only itself and earlier inputs. | Do statistics span later positions? | Normalize per position or use statistics that respect the permitted history. |
| One prediction uses a complete observed window. | May it use the whole window? | Statistics may span the window. Match window construction in training and serving. |
| Batched graphs or point sets | Do different graphs or samples share statistics? | Specify whether statistics span nodes, a graph, a sample, or the batch. |
| Training on full images and predicting on crops | Do current-input statistics change with crop extent? | Check the actual crop sizes and prediction behavior. |
| Multiple views | Are views mixed that will be unavailable together at prediction? | Match the statistical set to the actual inputs. |
| Independent samples predicted in batches | May a sample's output depend on the other samples? | Select statistics compatible with the prediction interface. |
| Padded sequences, graphs, or images | Do invalid positions affect mean or variance? | Avoid those axes or define masked statistics. |

For example, local convolution followed by GN across the whole feature map lets distant locations influence a local output through the statistics. This dependence is part of the forward function.

Using the entire observed history to normalize one prediction can be legitimate. For strictly causal predictions at every position, normalization over the full sequence can expose earlier outputs to later inputs.

### 2.4 A padding mask does not automatically fix normalization

An attention mask controls interactions. A loss mask controls which outputs receive supervision. Neither ordinarily removes padding from a normalization statistic. Per-token LN or RMSNorm keeps other padded tokens out of a valid token's statistics. An offset or later operation can make the padded token itself nonzero, so later interactions still need masking. BN over $T$ includes padded values directly unless the statistics explicitly exclude them.

### 2.5 Distinguish training statistics, prediction statistics, and freezing

| Configuration | Training | Prediction |
| --- | --- | --- |
| Ordinary BN tracking running statistics | Use current-batch statistics and update the running estimates. | Use running estimates. |
| BN with running-statistic tracking disabled | Use current-batch statistics. | Use current-batch statistics. |
| LN, GN, RMSNorm | Use current-input statistics. | Use current-input statistics. |
| Default InstanceNorm | Use current-sample statistics. | Use current-sample statistics. |
| InstanceNorm tracking running statistics | Use current-sample statistics and update running estimates. | Use running estimates. |

For BN, `track_running_stats=False` retains current-batch dependence in evaluation mode. Check InstanceNorm's configuration as well. [PyTorch BatchNorm1d][r2] · [PyTorch InstanceNorm2d](https://docs.pytorch.org/docs/2.15/generated/torch.nn.InstanceNorm2d.html)

| Setting to record separately | What it controls |
| --- | --- |
| Parameters requiring gradients | Which parameters can receive training gradients and updates. |
| Training or evaluation mode | Whether dropout operates and which BN statistics are used. |
| Updates to running state | Whether running mean, running variance, and similar buffers change. |

### 2.6 Check whether normalization removes information the task needs

With current-set centering, adding the same offset $a$ to every element of a statistical set gives the same centered values for $x$ and $x+a$. Fixed learned $\gamma,\beta$ cannot recover the sample's removed offset. Inspect uses of overall brightness or baseline, total amount, energy and amplitude, absolute levels per sample or channel, and predictive differences in scale between samples.

Ignoring $\epsilon$, several normalizations also eliminate positive rescaling within the set. With $\epsilon$, exact scale invariance need not hold at every amplitude. Trace the full path. Does an unnormalized path retain the quantity? Does normalization operate only on a branch while the shortcut carries the original features? Could a final normalization remove information the stack had preserved? Should the input design or information check explicitly retain a quantity? RMSNorm omits centering but still changes absolute amplitude.

## 3. Select the normalization and its parameters

### 3.1 Match the statistical conditions and the representation

| Condition | Starting candidate | What to verify |
| --- | --- | --- |
| Established convolutional neural network (CNN) recipe with reproducible training statistics | Keep BN. | Running statistics, actual prediction sizes, and distribution changes. |
| A small microbatch limits convolutional training. | GN, or synchronized BN (SyncBN) or frozen existing BN when applicable. | Statistical scope, amplitude information, and communication cost. |
| Each token or vector needs internal normalization. | LN, or RMSNorm with a suitable recipe. | Whether centering is needed and the axes are correct. |
| Per-sample, per-channel spatial mean and contrast should matter less. | IN. | Whether the discarded information predicts the target. |
| Small multilayer perceptron (MLP), scaled inputs, stable training | Consider omitting normalization. | Activation and gradient magnitudes. |
| Amplitude or offset has task meaning. | Choose axes carefully and preserve another path if necessary. | Can the information reach the output? |
| An established normalization-free residual design exists. | Adopt its scaling and initialization together. | Signals and gradients at greater depth. |
| Features have equivariance or other algebraic constraints. | Use normalization suited to their representation. | Does the transformation law still hold? |

GN keeps different samples out of each other's statistics, which makes it a candidate when batch dependence is undesirable.

### 3.2 Small batches require more than a sample count

The number of elements per BN channel can be

$$
BHW \quad\text{or}\quad BT.
$$

A batch of one can still provide spatial statistics, although adjacent positions can be highly correlated. The number of positions alone does not measure statistical quality. Distinguish three operations.

- Gradient accumulation combines gradients from several forward passes. It does not pool their BN statistics automatically.
- SyncBN synchronizes statistics for one training forward pass across a configured process group. Communication cost depends on the group.
- Frozen BN uses existing running statistics without updating them from current data.

### 3.3 Choose the group count and the statistical set size

For $[B,C,H,W]$, each GN group contains

$$
M=\frac{C}{G}HW
$$

elements, with $G$ dividing $C$.

| Decision | Check |
| --- | --- |
| Group count $G$ | Enforce divisibility. Consider which channels share a group and how many elements supply its estimate. |
| Channels per group $C/G$ | More groups put fewer channels in the same statistical set. |
| Spatial extent | Smaller maps make the statistics depend more on the channels in each group. |
| Stage settings | Recheck grouping when channels and resolution change. |
| Very small statistical set | Check for degeneracy or rejection by the implementation. |

Without a closer reference, compare a few legal $G\in\{4,8,16,32\}$. The original GN paper used 32 by default. This set narrows a search. At $G=1$, all channels and spatial positions contribute. At $G=C$, each channel uses its own spatial statistics. At $G=C$ and $H=W=1$, only one element remains per group. [Group Normalization][r3]

With $M=1$, centering gives zero, leaving only the affine offset. Some implementations reject the shape. A larger $\epsilon$ cannot recover the information removed by centering.

### 3.4 Specify the stabilizer, affine parameters, and precision

| Parameter | Starting choice | Check |
| --- | --- | --- |
| $\epsilon$ | Inherit the reference. For ordinary LN or GN without a specific recipe, $10^{-5}$ is a starting value. | Excessive amplification at low variance and any material change to the function. |
| Affine scale | Usually initialize to 1. | Special residual initialization or conditional modulation. |
| Affine offset | Usually initialize to 0. | Required semantics or pretrained values. |
| Statistical precision | Specify how means, variances, and sums of squares accumulate. | Overflow, precision loss, or abnormal amplification at low precision. |
| Output precision | Match downstream computation. | Expected casts. |

Record whether the denominator is

$$
\sqrt{v+\epsilon}
$$

or

$$
\sqrt{v}+\epsilon.
$$

These are different functions. Specify the actual RMSNorm $\epsilon$, as defaults can vary by version. In PyTorch 2.15, the default is the machine epsilon of the computation type. Half-precision, bfloat16, and float32 inputs use float32 epsilon, and float64 inputs use float64 epsilon. [PyTorch RMSNorm][r4]

### 3.5 Optional attention settings for query/key normalization and score scale

Normalizing the attention input does not fix the length of the projected query and key,

$$
q=W_Q\,\mathcal N(x),\qquad k=W_K\,\mathcal N(x).
$$

The projection weights $W_Q,W_K$ can change their amplitudes.

| Component | Specify |
| --- | --- |
| Attention sublayer input | Whether to normalize before the sublayer, and over which axes. |
| Projected queries and keys (Q/K) | Whether to normalize them again, and how. |
| Attention scores | Actual scaling formula. |
| Learned scale | Initial value, range, and sharing across heads or layers. |

For Q/K of shape

$$
[B,H_a,T,d_h],
$$

$H_a$ counts heads and $d_h$ is head width. Per-head normalization commonly operates along $d_h$. Euclidean (L2) normalization sets vector length to one. Root mean square (RMS) normalization gives length $\sqrt{d_h}$ when $\epsilon$ and the affine are omitted. LN also subtracts the mean. A learned affine changes these properties.

The dot product between L2 unit vectors lies in $[-1,1]$. Dividing again by $\sqrt{d_h}$ shrinks the scores further. Check that this is intended. QKNorm uses per-head L2 normalization and a learned scale in place of square-root scaling. The 22-billion-parameter Vision Transformer (ViT-22B) applies LayerNorm to queries and keys to stabilize its training. These are specific designs. [QKNorm][r5] · [ViT-22B][r6]

[r1]: https://docs.pytorch.org/docs/2.15/generated/torch.nn.LayerNorm.html
[r2]: https://docs.pytorch.org/docs/2.15/generated/torch.nn.BatchNorm1d.html
[r3]: https://arxiv.org/abs/1803.08494
[r4]: https://docs.pytorch.org/docs/2.15/generated/torch.nn.RMSNorm.html
[r5]: https://arxiv.org/abs/2010.04245
[r6]: https://arxiv.org/abs/2302.05442
