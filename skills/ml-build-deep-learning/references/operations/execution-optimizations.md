# Choose an execution change

**Contents**

[3. Choose an intervention that addresses the bottleneck](#3-choose-an-intervention-that-addresses-the-bottleneck) · [4. Optimize training execution while preserving the learning procedure](#4-optimize-training-execution-while-preserving-the-learning-procedure) · [5. Optimize inference for the required batching, concurrency, and state](#5-optimize-inference-for-the-required-batching-concurrency-and-state)

## Starting point

Match the intervention to the measured bottleneck. Recomputing activations can reduce training memory at the cost of additional work. Caching can reduce repeated inference work while increasing memory per concurrent request. Specify what must remain equivalent, including gradients, state or the prediction distribution. A change to the context or learned function needs a model-design comparison.

## 3. Choose an intervention that addresses the bottleneck

### 3.1 Improve data supply and device transfers

| Measured bottleneck | Starting intervention | Purpose and tradeoff |
|---|---|---|
| Decoding, conversion, or augmentation takes substantial host processing time. | Adjust workers, batch processing, and prefetching. | Increase parallel supply while checking host compute and memory limits. |
| Many small files or high-latency reads dominate. | Reorganize reads, combine requests, or use a suitable local cache. | Reduce fixed read costs. More workers alone may have little effect. |
| Transfers stall the host or device. | On a supported backend, compare pinned host memory and nonblocking copies. | Reduce host waits and test whether transfer can overlap computation. |
| Processes and thread pools contend. | Tune data workers, operator threads, and model instances together. | Avoid assigning the entire host to each component. |
| Deterministic preprocessing repeats. | Cache reusable results. | Save repeated computation while preserving input meaning. |
| The host limits preprocessing while the accelerator has spare capacity. | Compare moving suitable operations to the accelerator. | Reduce host waits and measure the added device compute and memory. |

Tune worker and prefetch counts using measured throughput. Increasing them can duplicate data, consume host memory, increase storage contention, and induce context switching.

Caching deterministic decoding and caching stochastic augmentations have different training effects. The second can remove variation the learner was supposed to see. Cache only the work that can be reused under the intended learning procedure.

An asynchronous host call alone does not establish overlap on the device. Actual overlap depends on hardware, memory type, streams, and dependencies. Copies from pageable host memory may require staging and may block or serialize work.

Keep the source and destination alive and safe from conflicting access until an asynchronous transfer finishes. Before reading a nonblocking device-to-host copy on the host, wait for its completion. Use a timeline to confirm that waits decreased.

### 3.2 Reduce wasted computation, transfers, and synchronization

| Evidence | Candidate | Required behavior to preserve |
|---|---|---|
| Much of the computation processes padding. | Bucket by shape or length, or use supported variable-length execution. | Valid positions, masks, and output alignment. |
| Python loops perform many small operations separately. | Batch or vectorize them. | Original computation and broadcasting rules. |
| The path repeatedly copies tensors or changes layout. | Keep compatible layouts across the operation sequence. | Avoid conversions that erase a local gain. |
| Each update reads many device scalars synchronously. | Aggregate necessary records and read them less frequently. | Information needed for training control. |
| The same fixed computation recurs under identical conditions. | Cache or precompute it. | Match model version, input conditions, and intended randomness. |

Synchronization can be implicit. In PyTorch, `loss.item()`, a synchronous `tensor.cpu()`, a Python conditional on a device scalar, or printing a device tensor may require the host to wait for the relevant queued work. Accumulating logging values on device and reading them periodically can remove many such waits.

When packing sequences, preserve sample boundaries. Independent examples sharing one tensor may need separate attention, positions, causal boundaries, targets, and valid loss positions.

Length bucketing can reduce padding and improve compilation reuse. Very fine buckets can reduce online batching opportunities. Choose them for the actual length distribution and use case.

### 3.3 Consider compilation, fusion, graph execution, and layout

These interventions can reduce host dispatch, small kernel launches, and repeated intermediate reads and writes, or allow the backend to organize a region more efficiently.

| Condition | Starting intervention | When to adjust |
|---|---|---|
| Stable computation contains many small operations or high dispatch overhead. | Compare compilation, fusion, or supported graph execution. | Inspect the actual path if kernel count, gaps, or intermediate traffic do not decrease. |
| Shapes repeat. | Use backend specialization and caching. | Include first-use preparation cost. |
| Shapes change frequently. | Compare dynamic shapes, a few buckets, or compiling selected regions. | Revisit if recompilation, extra padding, or graph caches become expensive. |
| The target backend lacks some operators. | Inspect fallback regions and cross-device transfers. | Narrow the compiled region or choose a different path if fragmented execution offsets the gain. |
| Operators such as convolution are layout sensitive. | Compare compatible layouts over the whole chain. | Check conversion time if the local kernel improves. |
| Inference contains transformations that can be folded. | Use supported constant folding or parameter fusion. | Retain the original computation if input-dependent statistics or dynamic branching invalidate the transformation. |

For example, batch normalization with fixed inference statistics can be folded into a preceding convolution under suitable conditions. Training that still updates batch statistics computes a different transformation.

PyTorch `torch.compile` modes target different overheads. Where supported, `reduce-overhead` can use CUDA Graphs to reduce Python dispatch for small batches. Caching workspaces can use more memory, and only some graphs qualify. Compare it when host dispatch is limiting. If a large matrix multiplication dominates, reducing host overhead has less room to help. [torch.compile][torch-compile]

Even after compilation succeeds, graph breaks, changes to input assumptions, and recompilation can limit gains. Inspect them when the measurement falls short. [PyTorch compilation troubleshooting][pytorch-compilation-troubleshooting]

#### Include preparation cost

If the extra preparation cost is $C$ and the time for one comparable unit falls from $t_0$ to $t_1$, with $t_1<t_0$, the approximate break-even workload is

$$
N>\frac{C}{t_0-t_1}
$$

executions to deliver a net saving. Here $N$ counts executions after preparation.

For example, 90 extra seconds of compilation and a reduction from 0.30 to 0.24 seconds per step break even at 1,500 steps. A net gain requires more than 1,500 uses of that compiled shape. Long training runs may easily recover the cost. Short jobs, frequent service restarts, or changing shapes may never do so. Measure the actual mix of shapes and recompilations.

### 3.4 Use mixed precision or quantization where it changes the limiting cost

Identify whether the target is arithmetic, weight traffic, activations, or running state before selecting a precision scheme.

| Condition | Candidate | What to verify |
|---|---|---|
| Much of the computation can use an efficient low-precision path. | Use a supported mixed-precision configuration. | Actual throughput, numerical behavior, and peak memory. |
| Weight capacity or weight reads limit inference. | Compare supported weight-only quantization. | Kernel actually used, conversion cost, and dequantization overhead. |
| Activation computation and traffic must also decrease. | Compare supported weight-and-activation quantization. | Calibration, scales, and operator coverage become more important. |
| Optimizer history consumes substantial training memory. | Compare supported lower-precision state. | Check training behavior because the update history changes numerical representation. |
| Some operations become unstable. | Keep the sensitive region at higher precision. | Localize the fix while retaining gains elsewhere. |
| Existing quantization cannot reach the quality required at the target bit width. | Consider training to support the quantized model. | Return the change in learning procedure to the relevant learning and training chapters. |

Mixed precision uses different precisions for different operations. Reducing forward precision need not reduce optimizer history, master weights, or workspaces.

Sixteen-bit floating point (FP16) has a narrower exponent range than 32-bit floating point (FP32). Small gradients can underflow to zero, so FP16 training often uses loss scaling. The 16-bit bfloat16 format (BF16) has the same exponent width as FP32, with fewer fraction bits, and usually needs no loss scaling. Check efficient hardware support for the chosen format. [Micikevicius et al., *Mixed Precision Training*][micikevicius-et-al-mixed-precision-training]

A smaller quantized file need not run faster. Conversions, scale calculation, dequantization, or backend fallback can offset reduced arithmetic or traffic. From [Section 2.2](locate-performance-limits.md#22-use-the-timeline-to-select-an-intervention), weight-only quantization is most promising when weight reads limit performance, as in some small-batch decoding steps. In a compute-bound phase at a large batch or long input, dequantization can make it slower. Use calibration inputs that cover the actual range and important scenarios.

### 3.5 Select efficient attention when attention is limiting

Investigate this option when attention computation, intermediate storage, or memory traffic accounts for a substantial measured cost.

FlashAttention tiles exact attention to reduce memory traffic and avoid materializing large intermediate matrices. [Dao et al., *FlashAttention*][dao-et-al-flashattention]

Verify support for the actual computation:

- Device, precision, head width, and input shapes.
- Causal and other mask semantics.
- Dropout, positions, tensor layout, and required outputs.
- The required backward pass during training.
- Whether another part of the model still builds a large mask or full attention matrix.
- The backend actually dispatched at runtime.

PyTorch `scaled_dot_product_attention` can dispatch to implementations including FlashAttention-2, memory-efficient attention, and the math implementation. Under the default selection policy the eligible choices depend on the build, device, and inputs. Two consequences follow. [Scaled dot product attention][scaled-dot-product-attention]

- **Use `is_causal=True` when its alignment represents the actual causal rule.** A separate dense mask costs memory and may disable a fused kernel. With unequal query and key lengths, verify alignment, particularly during cached decoding.
- **Verify dispatch.** The documented call returns the attention output without reporting the chosen backend. In a controlled test, `torch.nn.attention.sdpa_kernel` can restrict eligibility to one fused backend so an unsupported call fails instead of falling back to the math implementation. A profiler trace identifies which kernel ran with the production settings.

Fused attention kernels have input restrictions, and different implementations can produce acceptable floating-point differences. After enabling a candidate, inspect dispatch, outputs, gradients where needed, and actual resource use.

## 4. Optimize training execution while preserving the learning procedure

### 4.1 Change microbatch size and gradient accumulation together

When activations dominate peak memory, reduce the microbatch processed in one forward and backward pass. Increase accumulation if appropriate.

For ordinary data parallelism,

$$
B_{\mathrm{global}}=b\times N_{\mathrm{DP}}\times A
$$

where:

- $b$ is the number of examples per microbatch on one data-parallel replica.
- $N_{\mathrm{DP}}$ is the number of data-parallel replicas.
- $A$ is the accumulation count per parameter update.

Changing these factors can preserve examples per update. Also check what that update computes.

| Affected component | Action | Purpose |
|---|---|---|
| Loss normalization | Aggregate over the full update window using the original unit of supervision. | Preserve the intended weights of examples of different lengths and microbatches of different sizes. |
| Optimizer and schedule | Retain the agreed update count and progress unit. | Keep update-based state from advancing after each microbatch. |
| Clipping and dynamic scaling | Apply them at their prescribed points in the full update. | Preserve how gradients are processed. |
| Gradient synchronization | Use a supported accumulation procedure, for example DistributedDataParallel (DDP) `no_sync()` around intermediate forward and backward passes. | Avoid full communication for every microbatch and synchronize the complete gradient at the end. |
| Batch normalization, in-batch pairs, queues, or teachers | Check the batch each sees and when its state changes. | Determine whether the learning procedure is preserved. |

For a loss averaged over valid tokens, use the valid target count for the entire window. If the split changes interactions, statistics or loss denominators, [check the accumulated update](../training/training-loop.md#check-what-splitting-the-batch-changes). Account for any distributed averaging and accumulation scaling already done by the framework.

Memory savings depend on execution. Backpropagating one microbatch at a time can release its activations. Keeping multiple forward graphs for a single backward pass, or retaining features for cross-microbatch relationships, has different memory behavior.

### 4.2 Recompute activations

Activation recomputation, also called activation checkpointing, recreates selected intermediates during the backward pass so fewer need to remain resident after the forward pass. [Chapter XI](save-training-state.md#starting-point) uses checkpoints for a different purpose, recovering interrupted training.

Consider recomputation when **activations dominate the peak and additional computation is affordable**.

As a rough estimate, if backward costs twice as much as forward, an extra forward adds about one-third to the arithmetic of a training step. For a chain of $n$ layers with comparable activation sizes, classical segmented recomputation can reduce activation memory to $O(\sqrt n)$ for about one additional forward pass. Chen et al. report 7 GB for a 1,000-layer residual network on an ImageNet-scale workload, compared with a 48 GB memory requirement for the baseline. In a separate timing comparison on configurations that fit on a Titan X, the sublinear allocation plan added about 30% runtime (Figures 5 and 7). [Chen et al., *Training Deep Nets with Sublinear Memory Cost*][chen-et-al-training-deep-nets-with-sublinear-memory-cost]

| Condition | Starting scope | Evidence for adjustment |
|---|---|---|
| Some blocks save especially large activations. | Cover those blocks first. | Compare peak memory released with recomputation cost. |
| Recomputing everything slows updates substantially. | Narrow coverage and retain expensive intermediates. | Find a lower-cost way to fit the model. |
| Recomputation permits a more efficient microbatch or avoids offloading. | Compare throughput of complete updates. | Extra local arithmetic may still reduce total runtime. |
| The region contains stochastic or stateful operations. | Check reexecution semantics. | Avoid unintended second updates to statistics, teachers, queues, or other state. |

Compare relevant gradients and verify persistent state and random operations such as dropout. A recomputed forward that differs from the original can produce incorrect gradients. Training-mode batch normalization may update running statistics twice. Reproducing dropout can require saving and restoring the random generator state. [PyTorch activation checkpointing][pytorch-activation-checkpointing]

### 4.3 Consider sharding and offloading

When parameters, gradients, or optimizer state dominate memory, recomputing activations alone may be insufficient ([Section 2.3](locate-performance-limits.md#23-identify-what-occupies-memory)).

| Actual limit | Starting candidate | Main cost |
|---|---|---|
| Optimizer history is large, but other state fits. | Shard or offload optimizer state. | Management overhead, communication, or host computation. |
| The parameters themselves cannot stay resident. | Consider parameter sharding or suitable model parallelism. | Parameter gathering, distributed computation, and balancing work. |
| Device memory is inadequate, and host memory and bandwidth are available. | Offload selected parameters, state, or activations. | Host memory, transfer bandwidth, and waiting. |
| The workload fits and speed is the main objective. | Use the timeline to decide whether sharding helps. | Sharding can be slower than ordinary data parallelism. |

The Zero Redundancy Optimizer (ZeRO) progressively shards optimizer state, then gradients as well, then parameters as well. Estimate savings at each stage using the per-parameter components in [Section 2.3](locate-performance-limits.md#23-identify-what-occupies-memory) and choose the least extensive stage that addresses the limit. [Rajbhandari et al.][rajbhandari-et-al-zero]

Fully Sharded Data Parallel (FSDP) systems reduce per-device residency by sharding parameters, gradients, and optimizer state. The appropriate parameters must be gathered for computation. Gathering, releasing, and prefetching determine both memory and communication.

After offloading, report host memory and transfer time. Device-memory savings have limited value if host memory is exhausted or every update stalls on transfers.

### 4.4 Improve multidevice throughput and communication

Before adding devices, check whether there is enough useful work to distribute and how much communication it adds.

| Observed limitation | Starting intervention | Purpose |
|---|---|---|
| Each replica has very little work and communication cannot be hidden. | Adjust per-replica work or synchronization. | Improve the compute-to-communication ratio while preserving training semantics. |
| Some replicas consistently lag. | Balance batches by length, graph size, or another measure of work. | Reduce the effect of the slowest replica on the whole update. |
| Communication and computation wait on one another. | Inspect communication grouping, prefetch, and supported overlap. | Reduce communication time on the critical path. |
| The model cannot run on one device. | Compare suitable model sharding strategies. | Make it fit, then measure interconnect and scheduling costs. |
| Pipeline stages are unbalanced. | Adjust stage assignments and microbatch scheduling. | Reduce idle time while checking extra resident activations. |

A process waiting in a collective may be waiting for slow input or computation on another process. Compare the timelines across ranks to find where one first fell behind.

Compute training throughput from **global useful work**. Multiple model-parallel devices processing one example do not represent several examples.

### 4.5 Account for periodic work outside the update

When logging, validation, or saving accounts for significant time, inspect:

- Unnecessary synchronization and redundant computation ([Section 3.2](#32-reduce-wasted-computation-transfers-and-synchronization)).
- Possibilities for batched logging or supported asynchronous execution.
- Whether validation and saving still meet the selection and recovery requirements.
- Whether the reported throughput includes these periodic costs.

A new checkpoint frequency must respect the rollback allowance in [Chapter XI](save-training-state.md#starting-point). Report a change in work performed separately from an execution speedup.

## 5. Optimize inference for the required batching, concurrency, and state

### 5.1 Set the intended prediction behavior and gradient mode

Module operating mode and gradient recording control different behavior.

- Operating mode controls modules such as dropout and batch normalization, for example through `model.eval()` in PyTorch.
- Gradient mode controls what is recorded for backward, for example with `torch.no_grad()` or the more restrictive, lower-overhead `torch.inference_mode()`.

Set both as the prediction procedure requires. Changing one does not set the other.

| Prediction procedure | Execution | Purpose |
|---|---|---|
| Ordinary forward prediction without derivatives | Set prediction mode and use suitable no-gradient execution. | Avoid unnecessary recording and intermediate state. |
| Input derivatives, inner optimization, or adaptation are part of prediction. | Preserve the required gradient paths. | Execute the complete defined procedure. |
| Prediction intentionally uses stochastic dropout or another stochastic mechanism. | Retain that behavior. | Preserve the meaning of the prediction. |
| Several requests share a model and each has its own state. | Isolate state and associate it with the correct request. | Avoid cross-request contamination. |

Similarly, a module with frozen weights can still lie on the gradient path to a trainable input module. Freezing the weights does not justify disabling differentiation through that path.

### 5.2 Choose batch size, concurrency, and queueing together

| Use case | Starting point | Measure together |
|---|---|---|
| Many independent offline predictions | Compare several batch sizes. | Time for a fixed workload, throughput, and peak memory. |
| Online requests can be batched and tolerate a short wait. | Use bounded dynamic batching. | End-to-end tail latency and throughput at the target arrival rate. |
| One instance underuses the device and requests can overlap. | Compare limited concurrency or several instances. | Extra contexts, model copies, memory, and contention. |
| Host inference suffers from thread contention. | Tune model instances, operator threads, and other workers together. | Whether excessive concurrency harms both throughput and latency. |
| Input lengths vary substantially. | Compare buckets, batch composition, and maximum wait. | Padding, batching opportunity, and blocking by long requests. |
| Requests are ordered or carry shared hidden state. | Schedule by the required state dependencies. | Preserve order and state identity. |

Dynamic batching trades a bounded queueing delay for larger batches. It requires sufficient traffic and requests that can be legally combined. Stateful requests need scheduling that respects their state.

For a stable system, Little's law relates mean in-system request count to arrival rate times mean time in the system. At 200 requests per second and 0.25 seconds per request, the mean is 50 requests. Use that figure to estimate concurrency needs for instances, batches, and cached state, then check the peak and tail requirements separately.

For an online service, compare:

> How many requests can the system complete sustainably under the same request distribution, arrival process, and latency limit?

Maximum throughput at unrestricted concurrency can coexist with a growing queue. Record tail latency, completion rate, and relevant rejection and timeout rates.

On a host processor, operator threads, model instances, and other worker pools share cores. Size them jointly.

### 5.3 Cache computations that can be reused safely

| Reusable result | Precondition | What to manage |
|---|---|---|
| Deterministic preprocessing | Input and processing version match. | Cache key, version, and capacity. |
| Features of a fixed encoder | Weights, input conditions, and execution behavior are unchanged. | Feature version and invalidation rules. |
| Repeated condition or prefix | The prediction procedure permits reuse and relevant conditions match. | Condition identity, position, and request association. |
| Hidden state carried across steps | The current step corresponds to that history. | State lifetime and reset boundaries. |

Measure the benefit at the actual cache hit rate.

Include resident memory, eviction cost, invalidation frequency, and the cost of rebuilding after model or preprocessing updates.

### 5.4 Handle incremental generation and stateful prediction

One network forward pass represents only part of a complete prediction for these tasks.

In applicable autoregressive attention, a key–value (KV) cache retains past keys and values and saves repeated computation. Its memory grows with context and concurrency. Using the formula in [Chapter IV](../backbone/backbone-selection.md#starting-point), Section 4.F, a 32-layer model with 32 KV heads of width 128 and BF16 storage needs $2\times32\times32\times128\times2$ bytes per token, or 512 KiB. A 4,096-token sequence uses about 2 GiB for these cached values. Grouped-query attention with eight KV heads reduces this to about 512 MiB.

Prefill processes many input positions at once and is often compute-bound. Incremental decoding computes one new position per sequence while reading weights and cached state, and is often bandwidth-bound. Measure time to first output and the intervals between subsequent outputs separately to choose appropriate interventions.

| Bottleneck | Candidate | Measure together |
|---|---|---|
| Long-input processing and incremental generation have different costs. | Profile the two phases separately. | Time to first output, inter-output intervals, and total request time. |
| The same prefix is recomputed. | Reuse compatible cached state. | Compute saved and memory added. |
| Cache capacity limits context or concurrency. | Compare compact caches, paging, appropriate quantization, or offloading. | Capacity, transfer, numerical behavior, and actual latency. |
| Dynamic state shapes prevent compilation reuse. | Compare fixed or bucketed capacities. | Reserved memory, wasted computation, and the true length distribution. |
| Batches wait for requests of different output lengths. | Use supported active-request scheduling so completed requests leave and new requests can enter. | Throughput, waits, state capacity, and correct association with requests. |
| Each generation step is limited by memory access, leaving compute capacity idle | Test speculative decoding. A smaller draft model proposes several tokens and the original model verifies them in parallel. | Acceptance rate, draft-model overhead, and observed latency |

A fixed-capacity cache can help compilation, but it may reserve excess memory for short requests or perform work on unused slots. Paged allocation divides the cache into fixed-size blocks and allocates them on demand, reducing wasted capacity. Offloading and cache quantization also trade capacity against latency. [Kwon et al.][kwon-et-al]

The speculative sampling algorithm of Leviathan et al. preserves the original model’s output distribution. The authors reported faster decoding with identical outputs in their T5-XXL comparison. For greedy decoding, matching the original selection and tie-breaking rules preserves the token sequence. With stochastic sampling, individual sequences can differ while following the same distribution. Under these conditions the change preserves the prediction procedure. The speedup depends on how often the verifier accepts the proposed tokens. [Leviathan et al.][leviathan-et-al]

Keep the output length, stopping conditions, search procedure, and sampling rules fixed when measuring execution speed. Shortening generation, narrowing the search, or reducing the number of solver iterations changes the prediction procedure and calls for a separate design decision.

[rajbhandari-et-al-zero]: https://arxiv.org/abs/1910.02054
[torch-compile]: https://docs.pytorch.org/docs/2.15/generated/torch.compile.html
[pytorch-compilation-troubleshooting]: https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler_troubleshooting.html
[micikevicius-et-al-mixed-precision-training]: https://arxiv.org/abs/1710.03740
[dao-et-al-flashattention]: https://arxiv.org/abs/2205.14135
[scaled-dot-product-attention]: https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html
[chen-et-al-training-deep-nets-with-sublinear-memory-cost]: https://arxiv.org/abs/1604.06174
[pytorch-activation-checkpointing]: https://docs.pytorch.org/docs/2.15/checkpoint.html
[kwon-et-al]: https://arxiv.org/abs/2309.06180
[leviathan-et-al]: https://proceedings.mlr.press/v202/leviathan23a.html
