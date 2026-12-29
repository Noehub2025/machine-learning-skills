# Attention and Transformers

## Starting point

Use attention when content should determine which accessible units to read. Specify query sources, permitted keys, masks, dimensions and output alignment. Full access in one layer does not settle the depth or memory budget.

## 4.F Attention and Transformers

Specify which representations read which others, which pairs can interact, and the scale at which the implementation computes those interactions.

| Decision | Possible choices | What to check |
| --- | --- | --- |
| **Representations to update** | Self-attention, cross-attention, or both | Which feature interface supplies queries, keys, and values? |
| **Permitted interactions** | Bidirectional, causal, blockwise, prefix-visible, or isolated by object | After all masks apply, can each valid query read only permitted keys? If a query can lose its last key, [define the empty-row behavior](../model-design/input-encoding.md#453-missing-input-groups-and-training-coverage). |
| **Interaction extent** | Global, local window, shifted window, axial, or combined local and global | Do required relations have a path across regions? |
| **Interaction through fewer units** | Aggregate into latent units, then interact or write back | Unit count, compression, and read and write paths. |
| **Position and relation information** | Supplied identities, relative positions, or relation biases | Do required distinctions participate in the computation? |
| **Incremental execution** | Full recomputation, causal cache, or reuse of keys and values for fixed context | Do cached representations remain valid? |

Self-attention exchanges information within one set of representations. Cross-attention lets one set read another. Use the feature interfaces to identify each source. Perceiver illustrates interaction through a small set of latent units. Swin Transformer illustrates shifted windows. [Jaegle et al., Perceiver][jaegle-et-al-perceiver] · [Liu et al., Swin Transformer][liu-et-al-swin-transformer]

Derive the mask from the information boundary. A historical window already available in full at prediction can be encoded bidirectionally. If each position must predict using only the information available up to that position, restrict the corresponding flow.

Distinguish two kinds of local window.

- **Fixed, disjoint windows.** Stacking layers with identical windows still leaves the windows disconnected. Shift or overlap them, connect across them, or add a global path if cross-window communication is needed.
- **Sliding windows centered on or anchored to each position.** Each layer extends the reach. Calculate how many layers are needed for the actual span.

Distinguish connectivity from execution cost. Let

- $N$ count interacting input units,
- $d$ denote total feature width,
- $w$ count the neighbors each unit reads,
- $M$ count queries, and
- $r$ count intermediate latent units.

Omitting batch size and constant factors,

| Computation | Principal interaction cost |
| --- | ---: |
| Global self-attention | $O(N^2d)$ |
| Compute only the $w$ neighbors per position | $O(Nwd)$ |
| $M$ queries read $N$ inputs | $O(MNd)$ |
| Aggregate inputs into $r$ latent units, then let latent units interact | Common arrangements include $O(Nrd+r^2d)$, depending on the number of reads and writes. |

Include projections and positionwise transformations as well, for example $O(Nd^2)$.

Local attention saves arithmetic only when the implementation skips excluded pairs. Applying a local mask to a fully computed dense matrix usually incurs dense cost. For example, a kernel that supports sliding windows can skip fully masked blocks. FlashAttention reduces intermediate storage and memory traffic while retaining the pair interactions of exact dense global attention. [Dao et al., *FlashAttention*][dao-et-al-flashattention]

Direct cache reuse requires the following.

- Model parameters and prediction procedure are consistent.
- Position representations, masks, and context definitions are consistent.
- Later inputs leave cached representations valid.

Earlier representations in a causal model usually meet these conditions. Appending input to a bidirectional encoder may change them. New queries reading a fixed context provide another reuse case.

With the same configuration at every layer, a key–value (KV) cache holds approximately $2bLNn_{\mathrm{kv}}d_h$ values. Here $b$ is batch size, $L$ the layer count, $N$ the retained positions, $n_{\mathrm{kv}}$ the number of key–value heads, and $d_h$ their width. Multiply the value count by bytes per value for storage. Multi-query and grouped-query attention can use fewer key–value heads than query heads, directly reducing cache size. [Ainslie et al., grouped-query attention][ainslie-et-al-grouped-query-attention]

**Record** which units interact, connectivity, masks, representation and key–value dimensions, required layers, the execution implementation, and cache shapes and reuse conditions.

[jaegle-et-al-perceiver]: https://arxiv.org/abs/2103.03206
[liu-et-al-swin-transformer]: https://arxiv.org/abs/2103.14030
[dao-et-al-flashattention]: https://arxiv.org/abs/2205.14135
[ainslie-et-al-grouped-query-attention]: https://arxiv.org/abs/2305.13245

## Starting dimensions

Use these engineering trials for training from scratch when a closer compatible baseline is unavailable. Set task-dependent coverage and confirm runtime and peak memory on the target workload.

| Architecture | Starting configuration | Nearby candidates |
| --- | --- | --- |
| Transformer encoder | 2 blocks, `d_model=128`, 4 heads, standard two-layer feedforward network (FFN) with hidden width 512. | Width 64, 128, or 256, holding 4 heads and $4\times$ FFN expansion. Blocks 2, 4, or 8. |

**Transformer encoder.** Two blocks, width 128, four heads, and FFN width 512 match Tensor2Tensor's `transformer_tiny`. Taking its encoder for a new task is an adaptation. Four blocks are a nearby candidate. Specify position encoding, masks, normalization, and readout. With four heads and a fourfold FFN expansion, widths of 64, 128, and 256 give head widths of 16, 32, and 64. One standard global attention layer already connects every allowed position. Additional blocks test successive interactions and processing. [Tensor2Tensor configuration](https://github.com/tensorflow/tensor2tensor/blob/bafdc1b67730430d38d6ab802cbd51f9d053ba2e/tensor2tensor/models/transformer.py)
