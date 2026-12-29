# Spatial convolution and multiscale structures

## Starting point

Choose convolution when a local spatial rule can be shared across locations. Work back from detail and field of view to stage strides and channels. Retain a high-resolution path when the output must localize a small structure.

## 4.B Spatial convolution and multiscale structures

Consider convolution when adjacency is meaningful and the same local pattern can recur at different positions. Specify the local computation, its coverage, and changes in resolution together.

| Decision | Possible choices | What to check |
| --- | --- | --- |
| **Convolution axes** | One, two, or three dimensions, possibly with different kernels by axis | Do adjacency and physical scale make sense? |
| **Channel mixing** | Standard convolution, grouped convolution, or depthwise convolution with channel mixing | Is there a path for the required channel interactions? |
| **Extend coverage** | Stack layers, enlarge kernels, use dilation, downsample, or add multiscale paths | Is coverage sufficient? Are there gaps between sampled positions? |
| **Where to reduce resolution** | Downsample in stages or keep a high-resolution branch | Is important detail compressed before the required interactions occur? |
| **Exchange information between scales** | Encoder–decoder, lateral connections, or feature pyramid | How does broad context affect high-resolution features? |
| **Position correspondence** | Explicit padding, cropping, upsampling, downsampling, and alignment | Do feature positions match those required by the head? |

For a local convolutional backbone, establish the extent that each output feature must cover and how densely the features must retain positions. Use receptive field span $r$ for coverage and cumulative stride $j$ for spacing. Record both when comparing downsampling, dilation, larger kernels, and multiscale paths. Check retained detail and execution cost. For fusion across branches, also check padding, cropping, and alignment.

For each spatial axis of a serial convolution path, compute the receptive field span and cumulative stride together.

$$
r_\ell=r_{\ell-1}+(k_\ell-1)\,\delta_\ell\,j_{\ell-1},
\qquad j_\ell=j_{\ell-1}\,s_\ell,
\qquad r_0=j_0=1.
$$

- $r_\ell$ is the theoretical receptive field span at one position in layer $\ell$, measured in input positions of this path.
- $j_\ell$ is the cumulative stride, the distance in input coordinates between adjacent layer positions.
- $k_\ell$ is kernel size.
- $\delta_\ell$ is dilation.
- $s_\ell$ is stride.

Include pooling windows and strides in the same recurrence. Transposed convolution and upsampling reduce spacing when they increase resolution. Derive their effects from the sampling geometry rather than applying this recurrence directly.

This gives the span along the specified path. Combine dependencies across branches and other operations that mix positions to obtain the full dependency range. Subsequent block choices must also respect the information boundary.

The theoretical span establishes structural coverage. After training, influence often concentrates around its center, giving a substantially smaller effective receptive field. When the theoretical span only just meets the requirement, record effective use of the edge positions as a claim to test. [Luo et al., *Understanding the Effective Receptive Field in Deep Convolutional Neural Networks*][luo-et-al-understanding-the-effective-receptive-field-in-deep-convolutional-neural-networks]

**Record** each stage's resolution, kernels, strides, dilations, channel mixing, padding and cropping, connections between stages, and feature layers supplied to the output head.

[luo-et-al-understanding-the-effective-receptive-field-in-deep-convolutional-neural-networks]: https://arxiv.org/abs/1701.04128

## Starting dimensions

Use these engineering trials for training from scratch when a closer compatible baseline is unavailable. Set task-dependent coverage and confirm runtime and peak memory on the target workload.

| Architecture | Starting configuration | Nearby candidates |
| --- | --- | --- |
| Four-stage convolutional neural network (CNN) | Two basic residual blocks per stage with 32, 64, 128, and 256 channels. | Channel multiplier 0.5, 1, or 2. Use one block per stage as a lower-cost comparison. |

**Multistage CNN.** This trial halves the stage widths of ResNet-18 from 64, 128, 256, and 512 to 32, 64, 128, and 256. It keeps the stages and repeated local processing at a lower cost. Each basic block contains two convolutions. The task must justify four stages, and the input stem and downsampling must suit the resolution. If detail disappears, inspect downsampling. If spatial coverage is insufficient, check the connections. Once coverage and training are satisfactory, compare wider channels or more blocks in the relevant stage. Either comparison can come first.
