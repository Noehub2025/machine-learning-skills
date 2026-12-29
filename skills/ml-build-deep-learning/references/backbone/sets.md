# Sets and point sets

## Starting point

Choose the behavior under reordering first. A shared element mapping and symmetric reduction can serve a set-level output. Keep element outputs aligned for member predictions. Include coordinates or neighborhoods when local geometry matters, and check whether a normalized reduction erases counts.

## 4.G Sets and point sets

Use the established permutation and geometry requirements to choose the feature computation.

| Decision | Possible choices | What to check |
| --- | --- | --- |
| **Direct element interaction** | Shared elementwise network, set attention, or local neighborhoods | Is independent processing followed by a summary sufficient? |
| **Aggregation within the backbone** | Sum, mean, maximum, or learned weighted aggregation | Must count, duplicates, or non-extreme values survive? |
| **Return global information to elements** | Broadcast a summary, let elements read a global representation, or use within-set attention | Can each element incorporate the required context? |
| **Point neighborhoods** | Physical radius, nearest-neighbor count, or multiscale neighborhoods | How does sampling density affect coverage? |
| **Local-to-global organization** | Hierarchical grouping, combined local and global features, or multiscale features | Is detail lost too early? Do features align with outputs? |

Deep Sets and PointNet illustrate shared element processing and symmetric aggregation. PointNet++ adds hierarchical grouping and multiscale neighborhoods. Each design explicitly handles permutation behavior. [Zaheer et al., Deep Sets][zaheer-et-al-deep-sets] · [Qi et al., PointNet][qi-et-al-pointnet] · [Qi et al., PointNet++][qi-et-al-pointnet-2]

The aggregation determines which information remains available.

- A mean alone does not preserve element count.
- A maximum loses multiplicity and does not retain all non-extreme values.
- A sum can change scale with element count but need not distinguish every pair of sets. With a finite representation, the functions expressible by a sum decomposition also depend on representation width and set size. [Wagstaff et al., *On the Limitations of Representing Functions on Sets*][wagstaff-et-al-on-the-limitations-of-representing-functions-on-sets]

If count matters, preserve it explicitly, for example by passing the count or by summing features that include a constant component.

A fixed physical radius constrains spatial extent but admits varying neighbor counts. A fixed nearest-neighbor count constrains count but covers an extent that varies with density. If neighborhoods are recomputed as features change, include that computation in the cost.

**Record** permutation behavior, element interactions, aggregation, neighborhoods, hierarchy, required count information, and correspondence of output features.

[zaheer-et-al-deep-sets]: https://arxiv.org/abs/1703.06114
[qi-et-al-pointnet]: https://arxiv.org/abs/1612.00593
[qi-et-al-pointnet-2]: https://arxiv.org/abs/1706.02413
[wagstaff-et-al-on-the-limitations-of-representing-functions-on-sets]: https://arxiv.org/abs/1901.09006

## Starting dimensions

Use these engineering trials for training from scratch when a closer compatible baseline is unavailable. Set task-dependent coverage and confirm runtime and peak memory on the target workload.

| Architecture | Starting configuration | Nearby candidates |
| --- | --- | --- |
| Simple set network | Element encoder $\text{input}\to128\to128\to p$, with $p=128$. After pooling, $p\to128\to\text{output}$. | Element hidden width and summary width $p$ each 64, 128, or 256. Zero, one, or two hidden layers after pooling. |
| Three-stage hierarchical point network | Local MLPs `[32,32,64]`, `[64,64,128]`, and `[128,128,256]`. Output channels $64\to128\to256$. | Channel multiplier 0.5, 1, or 2. Record local multilayer perceptron (MLP) depth separately. |

**Simple set network.** Specify the element transformation (two hidden layers and a representation layer), the pooled set summary (width $p$), and the transformation after pooling. This trial predicts a property of an unordered set. The sizes are trial values. Deep Sets used several configurations. An approximately additive target may need only a linear readout after pooling. Consider sum pooling if totals or multiplicity matter. With mean pooling, supply the element count separately when needed. When widening $p$, check whether the preceding hidden layer limits the number of independent directions its output can vary in. [Deep Sets](https://arxiv.org/pdf/1703.06114v3)

**Hierarchical point network.** The three local stages come from the first three stages of the PointNet++ scene-segmentation encoder. The full model also has a fourth stage and feature propagation layers. Taking three stages is an adaptation, which still needs an appropriate readout or decoder. It assumes the task calls for three levels of local sampling. Increasing channels can retain richer local features as the number of sampled points falls. If the model misses small structures, sparse regions, or changes in density, first check sample counts, coordinate units, neighborhood radii, and neighbor limits. Adding a sampling level and adding local MLP layers change different things. [PointNet++, Appendix B.1](https://arxiv.org/pdf/1706.02413)
