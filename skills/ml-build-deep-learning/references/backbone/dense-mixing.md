# Vector, axial, token-mixing, and conditional multilayer perceptrons

## Starting point

Choose a dense vector map for fixed fields or a mixer when a named axis has consistent positions and cross-position mixing is useful. Check separately which computation mixes features and which mixes positions.

## 4.A Vector, axial, token-mixing, and conditional MLPs

For an multilayer perceptron (MLP), establish which coordinates each mapping connects and where that mapping shares parameters.

| Decision | Possible structures | What to check |
| --- | --- | --- |
| **Coordinates to mix** | Fully connected fixed vector, per-token channel MLP, mixing along a specified axis | Do the required relationships lie along that axis? |
| **Parameter sharing** | Coordinate-specific weights, shared elementwise map, grouped or axial sharing | Are coordinate meanings fixed? Does the sharing assumption fit? |
| **Exchange between tokens** | Dense token mixing, shared local mixing, or blockwise mixing | A per-token channel MLP alone does not exchange information across tokens. |
| **Combine position and channel computation** | Alternating mixing as in MLP-Mixer, or spatial projection and gating as in the gated MLP (gMLP) | Axes, matrix shapes, and information paths of both operations. |
| **Variable lengths** | Fixed-length structure, shared local structure, or a specific adaptation | Standard dense token mixing usually depends on token count and positions. |
| **Role of a condition** | Nonlinear processing after concatenation, modulation, gating, or a conditional branch | Does the condition add information or change the effect of other features? |

MLP-Mixer alternates MLP mixing across tokens and across channels. gMLP uses a linear projection along the token axis to generate a gate. Their dense token-mixing matrices are tied to the number of tokens. [Tolstikhin et al., MLP-Mixer][tolstikhin-et-al-mlp-mixer] · [Liu et al., gMLP][liu-et-al-gmlp]

Match the use of a condition to its role. For example, if the operating mode of a machine changes how strongly a sensor value affects the prediction, the two must be able to interact. Concatenation followed by a single linear layer gives

$$
W[x;c]=W_x x+W_c c.
$$

The condition contributes its own term but cannot change the coefficient of $x$. Use nonlinear processing after concatenation, modulation, gating, or a conditional branch when this interaction is required. Feature-wise linear modulation (FiLM), for example, generates channelwise scales and offsets from a condition. [Perez et al., FiLM][perez-et-al-film]

**Record** the mixed axes, parameter sharing, supported shapes, paths between tokens, where the condition enters, and provisional dimensions for cost estimation.

[tolstikhin-et-al-mlp-mixer]: https://arxiv.org/abs/2105.01601
[liu-et-al-gmlp]: https://arxiv.org/abs/2105.08050
[perez-et-al-film]: https://arxiv.org/abs/1709.07871

## Starting dimensions

Use these engineering trials for training from scratch when a closer compatible baseline is unavailable. Set task-dependent coverage and confirm runtime and peak memory on the target workload.

| Architecture | Starting configuration | Nearby candidates |
| --- | --- | --- |
| Vector MLP | Two hidden layers of width 128, followed by a task output layer. | Width 64, 128, or 256. One or two hidden layers. |
| Token MLP-Mixer | 4 blocks, 128 channels, channel MLP hidden width 512, token MLP hidden width 64. | Channels 64, 128, or 256 with $4\times$ channel expansion. Token hidden width 64, 128, or 256. Blocks 2, 4, or 8. |
| Axial mixer with fully connected MLPs along each axis | 4 rounds, 128 channels, channel MLP hidden width 512. For an axis of length $n$, use an $n\to n\to n$ residual branch. | Axis hidden width about $n/2$, $n$, or $2n$. Compare channel width and round count separately. |

**Vector MLP.** Use this trial for a fixed-length vector when there is no closer reference. Two nonlinear transformations test feature combinations at the cost of just one more $128\times128$ weight matrix than a single hidden layer of the same width. If training is stable and the fit remains poor, choose the next comparison according to whether the features may be too narrow or may need another composition step. With very wide inputs, test the first layer's width separately.

**Token MLP-Mixer.** This assumes a fixed token count, order, and meaning. The original S, B, L, and H variants used a channel MLP expanded fourfold and a token MLP hidden width half the channel width. Four blocks and 128 channels are an engineering adaptation. Mixer-S used eight blocks and 512 channels. The token MLP maps $N\to D_S\to N$ across the token axis. A hidden width of 64 may be restrictive if there are far more than 64 tokens. One token-mixing layer already connects all positions. Additional blocks test successive nonlinear interactions. [MLP-Mixer](https://arxiv.org/pdf/2105.01601)

**Axial mixer.** Identify the operation along each axis. This trial uses a fully connected MLP along each axis in turn in every round. It assumes fixed axis lengths, stable meanings for the axes, and affordable computation. With other operations, such as the local shifts in Axial Shifted MLP (AS-MLP) or gates, use that implementation's reference configuration. Its internal width has a different interpretation.
