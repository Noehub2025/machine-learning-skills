# State space sequence models

## Starting point

For streaming or long sequences, specify the state update and which input history can survive in its state. Compare the full-sequence and incremental forms, including every cache and the implementation available on the target device.

## 4.E State space sequence models

This section covers sequence models that execute state space dynamics through discrete updates, convolution, or parallel scans.

A simple linear time-invariant update is

$$
s_t=A s_{t-1}+B u_t,\qquad z_t=C s_t+D u_t.
$$

- $u_t$ is the input feature at the current position.
- $s_t$ is the updated internal state.
- $z_t$ is the feature passed to the next module.
- $A,B,C,D$ are the matrices for the state update and readout.

This describes the state space computation. The complete network can also contain nonlinear operations. A structured state space model (SSM) needs an implementation that exploits its structure.

| Decision | Possible choices | What to check |
| --- | --- | --- |
| **Dependence on current input** | Linear time-invariant update or input-dependent selective update | Does the task need a fixed response or content-dependent retention and forgetting? |
| **State organization** | State dimension, state per channel, internal channel expansion | Which effects come from state dimension and which from channel width? |
| **Scan axis and direction** | One-way, bidirectional, multidirectional, or grouped scans | Does scan order fit the required relationships? |
| **Local and channel computation** | Local convolution, projection, gates, and channel mixing | Which path handles each relationship? |
| **State retained incrementally** | Core state and auxiliary state such as local convolution history | Total state, initialization, reset, and entity correspondence. |
| **Execution** | Suitable convolution, parallel scan, blockwise matrix computation, or stepwise recurrence | Runtime at the actual length, batch size, and hardware. |

A linear time-invariant update can correspond to a fixed convolution kernel, as in the convolutional implementation of the structured state space sequence model S4. An input-dependent selective update generally lacks a single fixed kernel. Mamba uses a hardware-aware parallel scan. Mamba-2 uses structured state space duality to organize computation into blockwise matrix operations. [Gu et al., S4][gu-et-al-s4] · [Gu and Dao, Mamba][gu-and-dao-mamba] · [Dao and Gu, Mamba-2][dao-and-gu-mamba-2]

1. Distinguish state dimension from representation width.
2. A fixed-size state compresses history.
3. Full-sequence parallel execution and incremental updates have different costs.
4. A fixed persistent state during incremental execution does not imply training memory independent of sequence length.

Include auxiliary modules in the state budget. For example, the authors' Mamba implementation saves both local convolution state and SSM state during incremental execution. [Mamba implementation, inference cache][mamba-implementation-inference-cache]

**Record** the state update type, state and channel dimensions, scan axes and directions, local computation, complete cache, and actual implementation.

[gu-et-al-s4]: https://arxiv.org/abs/2111.00396
[gu-and-dao-mamba]: https://arxiv.org/abs/2312.00752
[dao-and-gu-mamba-2]: https://arxiv.org/abs/2405.21060
[mamba-implementation-inference-cache]: https://github.com/state-spaces/mamba/blob/main/mamba_ssm/modules/mamba_simple.py

## Starting dimensions

Use these engineering trials for training from scratch when a closer compatible baseline is unavailable. Set task-dependent coverage and confirm runtime and peak memory on the target workload.

| Architecture | Starting configuration | Nearby candidates |
| --- | --- | --- |
| Conventional SSM, using a structured state space sequence model (S4) implementation | 4 blocks, backbone width 128, state dimension 64. | Width 64, 128, or 256. Blocks 2, 4, or 8. State dimension 32, 64, or 128. |
| Selective SSM, Mamba-1 | 4 blocks, backbone width 128, expansion factor 2, state dimension 16, local convolution kernel 4. Automatic time-step rank is 8. | Width 64, 128, or 256. Blocks 2, 4, or 8. State dimension 8, 16, or 32. |
| Selective SSM, Mamba-2 | 4 blocks, backbone width 128, expansion factor 2, state dimension 128, head width 64, 1 group, local convolution kernel 4. The inner width is 256, giving 4 heads. | Width 64, 128, or 256 (2, 4, or 8 heads). Blocks 2, 4, or 8. State dimension 64, 128, or 256. |

**Conventional SSM using S4.** This trial applies to a chosen S4-style implementation, including its discretization, initialization, and block structure. State dimension 64 has support in the original experiments. Four blocks with a backbone width of 128 are a smaller combination to try. The paper used different depths and channel counts across tasks. Distinguish a mismatch in time scales, insufficient visible history, and insufficient state capacity. The state dimension counts coordinates rather than historical positions. For complex states, verify whether the implementation counts only half of each set of conjugate pairs. [S4, Appendix D.2](https://arxiv.org/pdf/2111.00396v3)

**Mamba-1.** The authors' implementation defaults to expansion 2, state dimension 16, local kernel 4, and automatic time-step rank $\lceil d_{\text{model}}/16\rceil$. Four blocks at backbone width 128 are an engineering trial. Inheriting the complete reference block preserves the intended state update, gates, and initialization. Width 64 or 256 changes the automatic time-step rank to 4 or 16, respectively. Record state capacity, local kernel width, and time-step rank separately. Check state resets and training sequence length before attributing a limitation to these settings. [Mamba-1 implementation](https://github.com/state-spaces/mamba/blob/219f03c840d5a44e7d42e4e728134834fddccf45/mamba_ssm/modules/mamba_simple.py)

**Mamba-2.** The inner settings are implementation defaults. The overall scale is a trial. With expansion 2 and backbone width 128, the inner width is 256. At head width 64 this gives 4 heads. The implementation requires the SSM width to be divisible by head width. Preserve that relationship when scaling. For equal inner widths assigned to the SSM, the default state dimension of 128 requires about eight times as many recurrent SSM state elements per layer as Mamba-1's default of 16. Account separately for other retained state such as the local convolution buffer. Record version-specific defaults and check state memory. [Mamba-2 implementation](https://github.com/state-spaces/mamba/blob/219f03c840d5a44e7d42e4e728134834fddccf45/mamba_ssm/modules/mamba2.py) · [Mamba-1 implementation](https://github.com/state-spaces/mamba/blob/219f03c840d5a44e7d42e4e728134834fddccf45/mamba_ssm/modules/mamba_simple.py)
