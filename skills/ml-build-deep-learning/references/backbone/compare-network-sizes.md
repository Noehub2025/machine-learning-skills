# Compare and adjust network size

**Contents**

[5. Estimate the costs that change before comparing trained models](#5-estimate-the-costs-that-change-before-comparing-trained-models) · [6. Compare a small set of sizes](#6-compare-a-small-set-of-sizes) · [7. Use results to choose the next adjustment](#7-use-results-to-choose-the-next-adjustment)

## Starting point

Decide whether the comparison selects a complete configuration or isolates a width or depth change. Keep the data, evaluation and relevant training opportunity comparable. State which coupled settings change, including the learning rate if it is retuned. Measure task performance, elapsed time and peak memory on the intended workload. Training difficulty in a larger model warrants an update check before a capacity conclusion.

## 5. Estimate the costs that change before comparing trained models

Use estimates to exclude infeasible candidates and locate the most promising places to shrink or expand.

### 5.1 Depth and width scale differently

| Change | Typical change in parameters and work | Memory consideration |
| --- | --- | --- |
| Add identical blocks with independent parameters. | Both grow approximately linearly with block count. | Saved training activations usually increase. Persistent inference state depends on the architecture. |
| Widen both sides of a dense map by $q$. | The map's main parameters and work grow by about $q^2$. | A single feature tensor typically grows by $q$. |
| Widen one side of a map by $q$. | This map typically grows by $q$. | A quadratic estimate for the entire model is inappropriate. |
| Add a block at higher resolution. | At the same channel count, more positions require more work. | Feature maps and saved activations tend to be larger. |
| Call a shared block more times. | Parameter count is nearly constant. Computation increases. | The training path and intermediate states can still grow. |

Inference can release activations between layers. The growth in saved training activations does not determine the growth in peak inference memory.

### 5.2 Convolution cost depends on channels and positions

Excluding biases, a two-dimensional grouped convolution has

$$
P=k_h k_w \frac{C_{\mathrm{in}}C_{\mathrm{out}}}{g}
$$

parameters. One batch forward pass uses approximately

$$
\mathrm{MACs}\approx B\,H_{\mathrm{out}}W_{\mathrm{out}}\,P
$$

multiply–accumulate operations (MACs). Here $k_h,k_w$ are kernel dimensions, $C_{\mathrm{in}},C_{\mathrm{out}}$ are channel counts, $g$ is the group count, $H_{\mathrm{out}},W_{\mathrm{out}}$ are output map dimensions, and $B$ is batch size. Both channel counts must be divisible by $g$. The estimate follows from the weight shape and the connectivity. [PyTorch Conv2d][r15]

For a standard two-dimensional convolution within a stage, halving height and width while doubling input and output channels leaves the dominant operation count about the same. The position count falls to one quarter and the channel product quadruples. Parameters increase about fourfold, a comparable feature map has about half as many elements, and measured time may change. Depthwise convolutions and one- or three-dimensional problems need their own calculation.

### 5.3 Transformer components scale differently with width

Consider standard self-attention whose query, key, value, and output projections each use total width $d$, followed by an ordinary two-layer feedforward network (FFN) with hidden width $d_{\mathrm{ff}}$. Ignoring biases, normalization, and other modules gives

$$
P_{\mathrm{block}}\approx4d^2+2d\,d_{\mathrm{ff}}.
$$

For $d_{\mathrm{ff}}=4d$, this becomes

$$
P_{\mathrm{block}}\approx12d^2.
$$

With $L$ blocks, $N$ tokens per sample, and batch $B$, the leading forward computation has order

$$
O\!\left(BL\left[N^2d+Nd^2+Nd\,d_{\mathrm{ff}}\right]\right).
$$

The terms come from attention interactions, dense projections, and the FFN, respectively. [Transformer paper][r16]

Doubling width at a fixed FFN expansion multiplies the dominant projection and FFN parameters and work by about four, and the $N^2d$ attention work by about two. Intermediate features, caches, and actual peak memory depend on the implementation. At fixed total width, adding ordinary attention heads alone does not increase those dense projection parameter counts.

Explicitly saving all scores can create a $B\times h\times N\times N$ tensor. FlashAttention uses tiling and recomputation to avoid storing entire matrices of this size. Peak memory therefore depends on the attention kernel. [FlashAttention][r17]

### 5.4 Estimate parameters, activations, and persistent state separately

Peak training memory can include parameters, gradients, optimizer state, saved activations, and temporaries. Some optimizers first allocate their state at the first update, after the forward pass. For inference, account for weights, live activations, workspaces, and state retained between calls.

For example, standard autoregressive attention with identical layers caches approximately

$$
2\,BLN\,n_{\mathrm{kv}}\,d_h
$$

key and value elements. Here $N$ counts cached positions, $n_{\mathrm{kv}}$ counts key/value heads, and $d_h$ is head width. Multiply by bytes per element to obtain bytes. Count per-layer state separately in recurrent neural networks (RNNs), state space models (SSMs), and streaming convolutions as well.

## 6. Compare a small set of sizes

### 6.1 Give each candidate a purpose

Let $L_0$ be the starting block count and $d_0$ the shared width.

| Candidate | Question |
| --- | --- |
| Starting point $(L_0,d_0)$ | What are the reference quality and cost? |
| Same depth, narrower | Can the representations be narrower? |
| Same depth, wider | Would more representation capacity help? |
| Same width, shallower | Can some processing steps be removed? |
| Same width, deeper | Would more successive processing help? |

When choosing which sizes to try next on a limited budget, start with the reference and the two best-motivated directions. Once a trend emerges, compare deeper and narrower with shallower and wider, or redistribute capacity between stages.

### 6.2 State the question the comparison answers

| Question | Comparison |
| --- | --- |
| What size works best in fixed training time? | Give each candidate the same time. The number of completed steps may differ. |
| Which configuration reaches a given quality most cheaply? | Compare training cost to reach the target and deployment cost. |
| Which gives the best quality within the inference budget? | Enforce latency and memory limits, then compare quality. |
| What does width or depth itself contribute? | Specify controls and necessary coupled changes. Isolate the structural change of interest. |
| Which complete configuration should be used? | Allow reasonable training and implementation adaptations. Record all conditions for each candidate. |

Different sizes may need different learning rates. A fixed training setup supports a comparison under those conditions. To choose between complete configurations, give each a reasonable opportunity for tuning. Google Research uses a hidden-layer comparison to illustrate a *nuisance hyperparameter*, a setting such as learning rate that must be tuned for each candidate although it is not the focus of the comparison. [Google Research tuning playbook][r18]

### 6.3 Measure the target workload

| Record | Include |
| --- | --- |
| Input scale | Length, resolution, nodes, or other unit counts. Include common inputs and larger allowed inputs. |
| Execution mode | Training, batched or single-sample inference, full-sequence processing, or incremental updates. |
| Runtime conditions | Hardware, precision, batch size, actual kernels, compilation, and recomputation settings. |
| Prediction quality | Validation metric, checkpoint used, and actual training budget. |
| Time | Identify training step time, total training time, inference latency, or throughput. |
| Peak memory | Separate training from inference. Specify what the measure includes. |
| Full size configuration | Block count, stage allocation, widths, and all coupled changes. |

1. **Check feasibility first.** Run a forward pass on representative inputs. For a training candidate, also run backward and an optimizer update to check memory.
2. **Measure steady operation.** Warm up as necessary, repeat measurements, and handle asynchronous graphics processing unit (GPU) execution. [PyTorch benchmark utilities][r19]
3. **Distinguish memory measures.** Tensor allocation, memory reserved by the allocator, and total process memory measure different things. PyTorch reports allocated and reserved memory separately. [PyTorch CUDA semantics][r20]
4. **Match deployment.** Single-sample latency and large-batch throughput can favor different choices. For autoregressive prediction, distinguish context processing from subsequent generation.
5. **Train long enough to judge quality.** Short runs can exclude infeasible or clearly abnormal candidates. Early rankings can change with further training.

## 7. Use results to choose the next adjustment

Training and validation curves suggest hypotheses. They rarely locate a limitation on their own.

| Observation | Next step | Conclusion to avoid |
| --- | --- | --- |
| Required coverage is missing. | Add the necessary depth or revisit propagation in [Chapter 4](backbone-selection.md#starting-point). | Width alone can supply missing connections. |
| Training is normal and wider candidates consistently improve validation quality. | Try neighboring widths and compare the gain with the cost. | Width always matters more than depth. |
| More depth helps and extra width adds little. | Test further processing or redistribute stage depth. | The task has a proven fixed number of reasoning steps. |
| Training error falls without better validation quality. | The extra scale has yet to give the desired generalization gain. Consider the smaller model's cost. | Excess model size is the only possible cause. |
| Training loss stalls or training becomes unstable. | Diagnose learning in [Chapter 8](../diagnosis/diagnose-updates.md#starting-point) and inspect the block settings in [Chapter 6](../blocks/network-blocks.md#starting-point). | Add parameters first. |
| Neither depth nor width helps. | Check available input information, compression, interaction mechanisms, and whether training progressed far enough. | Capacity has been proven sufficient. |
| A smaller model retains quality at lower cost. | Favor the smaller candidate and check that the comparison is reliable. | Every part removed was useless. |
| Equally parameterized models run at different speeds. | Use measured latency and throughput. Inspect stage placement and operator shapes. | Equal parameter counts imply equal cost. |
| All feasible sizes fall short. | Revisit the specific input, relationship, or computation at issue. | Simply adding layers will solve the problem. |

If memory exceeds the budget, identify the main contributor first.

| Memory pressure | Check first |
| --- | --- |
| Parameters, gradients, and optimizer state | Dense widths, block count, and the locations of large matrices. |
| High-resolution activations | Early-stage blocks and channels, and features kept for long skip connections. |
| Attention intermediates | Actual attention implementation. Return to the relevant earlier chapter for input count or interaction changes. |
| Per-layer caches or recurrent state | Layer count, actual cache width, and internal state dimensions. |
| Temporary workspace | The particular operator and its implementation. Parameter count alone cannot identify this cost. |

Drop a candidate that gives no reliable quality gain, runs slower, and consumes more peak memory. Where candidates have different strengths, state the actual tradeoff, such as a small quality gain at higher latency, or similar quality at lower inference memory. Choose according to the task constraints.

[r15]: https://docs.pytorch.org/docs/2.15/generated/torch.nn.Conv2d.html
[r16]: https://arxiv.org/pdf/1706.03762
[r17]: https://arxiv.org/pdf/2205.14135
[r18]: https://github.com/google-research/tuning_playbook
[r19]: https://docs.pytorch.org/docs/2.15/benchmark_utils.html
[r20]: https://docs.pytorch.org/docs/2.15/notes/cuda.html
