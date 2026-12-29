# Neural operators

## Starting point

To learn a mapping between functions, identify how each input function is sampled and where the output must be queried. Compare a grid-based spectral construction, a sensor branch and query trunk, or learned aggregation according to those interfaces.

## 4.I Neural operators

Specify how the model maps one function representation to another and which discretizations and query conditions the computation supports.

| Approach | Computation to specify | What to check |
| --- | --- | --- |
| **Spectral mixing, as in a Fourier neural operator (FNO)** | Transform axes, retained frequencies, spectral channel mixing, and local branch | Grid, physical scale, boundary, and resolution changes. |
| **Integral kernel or neighborhood operator** | Kernel inputs, support, discrete weights, and aggregation | Does sampling density alter the meaning? Are required relations covered? |
| **Two branches, as in a deep operator network (DeepONet)** | Input-function branch, query-location branch, and how their features match | Is the sensor interface supported? Does the common feature dimension suit the readout? |
| **Attention-based operator** | Aggregation from original points into interaction units, interactions, and writing back | Intermediate unit count, compression, geometry, and sampling. |

### FNO frequency configuration and grid conditions

The original FNO parameterizes an operator in Fourier space. Its usual fast Fourier transform (FFT) implementation assumes uniform discretization. Specify transformed axes, retained frequency range per axis, boundary handling, and how physical domains and frequency indices correspond after a resolution change. [Li et al., *Fourier Neural Operator for Parametric Partial Differential Equations*][li-et-al-fourier-neural-operator-for-parametric-partial-differential-equations]

Evaluate three issues separately.

- Can the same parameters execute at the other resolution?
- Do the inputs and outputs still describe a consistent physical domain and scale?
- Is prediction error acceptable?

Parameter reuse alone cannot establish generalization to arbitrary geometries or resolutions. Truncating frequencies in one spectral layer also does not limit the final output of an entire nonlinear network to those frequencies.

### DeepONet input sampling and output queries

In the original DeepONet, the branch network receives input-function values at a fixed number of fixed sensor locations. The trunk network allows queries at different output locations. [Lu et al., DeepONet][lu-et-al-deeponet]

Variable output locations do not grant arbitrary input sensor layouts. Specify how branch and trunk features must match here. The scale chapter handles shared-width adjustments, and the output-head design specifies their final combination.

### Aggregation and writing back in attention-based operators

Transolver softly assigns discretization points to fewer *slice* representations, applies attention between those representations, then returns information to the points. The slices are learned representations without a requirement for labeled physical partitions. [Wu et al., Transolver][wu-et-al-transolver]

[Section 4.F](attention.md#4f-attention-and-transformers) applies to attention. Specify the number of aggregated units and how the operator writes their information back to the original points.

**Record** the operator approach, frequency, kernel, or branch configuration, supported grids and sampling, feature dimension matching, and features supplied to the output head.

[li-et-al-fourier-neural-operator-for-parametric-partial-differential-equations]: https://arxiv.org/abs/2010.08895
[lu-et-al-deeponet]: https://arxiv.org/abs/1910.03193
[wu-et-al-transolver]: https://proceedings.mlr.press/v235/wu24r.html

## Starting dimensions

Use these engineering trials for training from scratch when a closer compatible baseline is unavailable. Set task-dependent coverage and confirm runtime and peak memory on the target workload.

| Architecture | Starting configuration | Nearby candidates |
| --- | --- | --- |
| Conventional Fourier neural operator (FNO) | 4 Fourier layers. For two dimensions, 32 channels and `modes=12` in the original code. For one dimension, 64 channels and `modes=16`. | In two dimensions, 16, 32, or 64 channels. In one dimension, 32, 64, or 128. Compare 3, 4, or 6 layers. |
| Conventional DeepONet | Branch `[m,128,128,p]` and trunk `[d,128,128,p]` with $p=128$. | Branch hidden width, trunk hidden width, and $p$ each 64, 128, or 256. |

**Conventional FNO.** The paper used 32 channels and `modes=12` for two-dimensional tasks such as Darcy flow, and 64 channels and `modes=16` for the one-dimensional Burgers equation. Implementations count retained frequencies differently. Some include positive and negative frequencies together. Inspect the retained coefficient indices. For errors in fine detail, distinguish grid, boundary, and frequency truncation effects before comparing mode counts. Compare channel width for representation capacity and layer count for successive nonlinear processing. [FNO paper](https://arxiv.org/pdf/2010.08895) · [Pinned neuraloperator implementation](https://github.com/neuraloperator/neuraloperator/blob/a6648eeeb60fe0837f2d7d021517a945a159a0c8/neuralop/layers/spectral_convolution.py)

**Conventional DeepONet.** This trial uses a standard inner product, a moderately sized sensor vector, and low-dimensional query coordinates. Two hidden transformations and a limited number of basis functions keep the comparison manageable. The original paper did not establish this configuration as a general setting. Early author scripts also used smaller networks. Count the final representation layer of width $p$ separately. If input functions are hard to distinguish, inspect sensor placement. If output detail is poor, inspect the coordinate representation and trunk. If too few patterns of output variation are available, inspect $p$ and whether the branch's last hidden layer limits it. [DeepONet paper](https://doi.org/10.1038/s42256-021-00302-5) · [Authors' script](https://github.com/lululxvi/deeponet/blob/8d62345afd39e1df9c2c8c8d0e7c41882b06a9bf/src/deeponet_pde.py)
