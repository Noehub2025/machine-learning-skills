# Temporal convolutional networks

## Starting point

For a bounded history and shared temporal filters, choose causal or bidirectional access from the prediction rule. Count every convolution, its dilation and stride. Check the actual covered lags, target alignment and cache required for streaming.

## 4.C Temporal convolution and TCNs

| Decision | Possible choices | What to check |
| --- | --- | --- |
| **Access direction** | Bidirectional context or causal convolution | Information boundary and alignment of inputs with targets. |
| **Context coverage** | Kernel sizes, sequence of dilations, convolutions per block | Calculate using the actual convolution layers. |
| **Coverage density** | Contiguous kernels, different dilations, or local and long-range branches | Does each relevant position have a path? |
| **Positions and channels** | Preserve positions or downsample. Mix channels jointly or in groups. | Short events, relationships between variables, and output alignment. |
| **Layer connections** | Serial, residual blocks, or cross-scale connections | Interfaces, shortcut adaptation, and dependencies across all paths. |
| **Incremental execution** | Recompute a window or cache layer inputs | State size, initial padding, and agreement between execution modes. |

Causal convolution usually includes the current input. If the target can use only earlier positions, shift inputs and targets into the correct alignment.

With unit stride at every layer,

$$
R=1+\sum_{\ell=1}^{L}(k_\ell-1)\,\delta_\ell,
$$

where $L$ is the number of actual convolution layers and $R$ includes the current position.

The original temporal convolutional network (TCN) baseline used two dilated causal convolutions of the same dilation per residual block. Dilation increased across blocks as $1,2,4,\ldots$. Recalculate coverage when block structure changes. For example, four such blocks with $k=3$ and dilations $1,2,4,8$ contain eight convolution layers. [Bai et al., *An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling*][bai-et-al-an-empirical-evaluation-of-generic-convolutional-and-recurrent-networks-for-sequence-modeling]

$$
R=1+2\times(3-1)\times(1+2+4+8)=61.
$$

For regularly sampled inputs at interval $\Delta t$, the elapsed time from first to last position in the span is $(R-1)\Delta t$.

One direct cache for unit-stride causal dilated convolution retains the most recent $(k_\ell-1)\delta_\ell$ input positions per layer. In this example the counts are $2,2,4,4,8,8,16,16$. With batch size $b$ and $C_{\ell-1}$ input channels at layer $\ell$, the history cache contains approximately

$$
b\sum_{\ell=1}^{L}(k_\ell-1)\,\delta_\ell\,C_{\ell-1}
$$

values. Additional workspace is separate.

**Record** the actual convolution layers, direction, span, connections, output alignment, channel relationships, and cache per layer.

[bai-et-al-an-empirical-evaluation-of-generic-convolutional-and-recurrent-networks-for-sequence-modeling]: https://arxiv.org/abs/1803.01271

## Starting dimensions

Use these engineering trials for training from scratch when a closer compatible baseline is unavailable. Set task-dependent coverage and confirm runtime and peak memory on the target workload.

| Architecture | Starting configuration | Nearby candidates |
| --- | --- | --- |
| TCN | 64 channels, kernel width 3, two causal convolutions per block, dilation doubling from block to block. Derive depth from the required history. | Channels 32, 64, or 128. Kernel 3, 5, or 7. Recalculate coverage each time. |

**TCN.** Use two causal convolutions per block and double the dilation from block to block. Derive the block count from the required history as in [Section 3.1](network-size.md#31-ask-what-an-additional-layer-provides). The width of 64 and kernel size of 3 are small trials. The authors' constructor actually defaults to a kernel size of 2. The paper selected coverage for each task and adjusted channels to match parameter budgets. Once coverage is sufficient, testing kernel width or extra blocks can still be worthwhile. Changing the kernel at fixed depth also changes history coverage, which limits attribution of any gain to local processing. [TCN paper](https://arxiv.org/pdf/1803.01271) · [Authors' implementation](https://github.com/locuslab/TCN/blob/8845f88f31def1e7ffccb8811ea966e9f58d9695/TCN/tcn.py)
