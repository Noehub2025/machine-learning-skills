# Locate the performance limit

**Contents**

[1.1 Start from a symptom or assess a specific proposal](#11-start-from-a-symptom-or-assess-a-specific-proposal) · [1.2 Choose a primary metric that matches actual use](#12-choose-a-primary-metric-that-matches-actual-use) · [1.3 Define the measurement boundary with a realistic workload](#13-define-the-measurement-boundary-with-a-realistic-workload) · [2.1 Measure local execution, full computation, and end-to-end performance separately](#21-measure-local-execution-full-computation-and-end-to-end-performance-separately) · [2.2 Use the timeline to select an intervention](#22-use-the-timeline-to-select-an-intervention) · [2.3 Identify what occupies memory](#23-identify-what-occupies-memory)

## Starting point

Define the target device and workload, including shapes, precision, batching, concurrency and required latency or throughput. Measure a steady baseline and locate the limiting operation or memory peak. Distinguish input transfer, compute, communication and stored activations. The location of that limit determines which intervention can help.

## Scope and notation

Use this chapter to reduce runtime or memory, increase throughput in the project's environment, or judge whether a proposed execution change is worth adopting.

Establish the following chain of evidence:

> Which operation limits the project's objective? What would the proposed change do to that operation? Does the installed software actually select that execution path on the target device? Does the computation still meet its requirements, and what improves on the real workload?

Use the agreed model, learning procedure, and prediction procedure. Return substantive changes to optimizer configuration, input context, network size, or learning method to the responsible design chapter ([Section 8.1](verify-performance.md#81-identify-changes-that-affect-the-design)).

Define the capability, execution conditions, and measurements to verify. Check application programming interfaces, defaults, and call order against the project's installed versions. The PyTorch implementation examples in this chapter refer to its version 2.15 documentation.

## 1. Define the performance objective and target workload

### 1.1 Start from a symptom or assess a specific proposal

| Starting situation | First action | Decision to make |
|---|---|---|
| Training is slow, inference latency is high, or memory is insufficient and the cause is unknown. | Establish a representative baseline and locate waits, computation, communication, and peak memory. | Which operation should change first? |
| Compilation, quantization, efficient attention, recomputation, or a deployment backend has been proposed. | Inspect the current path, the proposal's mechanism, and its prerequisites. | Can it affect the bottleneck? Is an equivalent implementation already active? |
| The optimization has been chosen and needs implementation. | Reuse baseline and bottleneck measurements, verify the installed environment, and implement the change. | Did the requested path run, and are correctness and resource gains acceptable? |

Reuse existing evidence where it answers the question. If a specific operator is already known to dominate runtime, the entire program need not be profiled again for each candidate.

Express a proposal as a testable hypothesis:

> Identify where time or memory goes now, which computation, transfer, stored state, or wait the intervention will reduce, and what cost it adds.

### 1.2 Choose a primary metric that matches actual use

| Need | Primary measurement | Conditions to track alongside it |
|---|---|---|
| A fixed training workload takes too long. | Time per full update, valid samples or tokens per second, and total elapsed time. | Effective batch size, budget, and learning procedure. |
| The training configuration exceeds device memory. | Peak memory over a complete training update. | Host memory, transfer cost, and time per update. |
| An offline prediction job must finish sooner. | Time to complete a fixed workload and sustained throughput. | Input distribution, batch size, startup, and peak memory. |
| An online request needs a faster response. | Distribution of time from request arrival to usable result. | Queueing, preprocessing, transfer, computation, and postprocessing. |
| The service must handle a higher request rate. | Sustainable throughput at the latency limit. | Arrival pattern, concurrency, tail latency, and failure rate. |
| Sequential generation or multistage prediction is slow. | Time by stage and time to the complete result. | Input/output lengths, cache, and stopping rules. |
| Compilation, model loading, or service startup is expensive. | Cold-start and steady-state measurements separately. | Whether the actual run lasts long enough to recover preparation cost. |

These objectives can conflict. Recomputing or offloading activations may make a model fit while slowing updates. Larger batches can increase throughput, memory, and request waiting time together.

For a goal of reaching the same predictive quality sooner, retain quality as a condition. Faster steps alone do not establish shorter time to the target.

### 1.3 Define the measurement boundary with a realistic workload

Record the conditions that materially change execution:

- Distributions of input lengths, resolutions, graph sizes, sparsity, or other important shapes.
- Typical inputs and larger inputs the system must handle.
- Batch size, concurrency, data-parallel replica count, and useful work per update.
- Training or prediction mode, precision, masks, and required outputs.
- Repeated calls, search, sampling, or iterations in the prediction procedure.
- Whether inputs and outputs are measured on the host, on the device, or at an external service boundary.
- Cold or warm caches and the expected hit rate.
- Whether loading, compilation, first allocations, validation, and saving count toward the measurement.
- Device, framework, driver, execution backend, and relevant extension versions.

For dynamic routing, data-dependent shapes, or variable iteration counts, random tensors with the right shape may exercise the wrong execution path. Use real or representative inputs that trigger the relevant behavior.

## 2. Establish a baseline and locate the limiting operation

### 2.1 Measure local execution, full computation, and end-to-end performance separately

| Measurement boundary | Question answered | What it helps decide |
|---|---|---|
| Operator or local module | Why does this operation take time or memory? | Kernel, precision, fusion, and layout. |
| Full training update or model prediction path | How much does the local change affect the actual computation? | Whether other operations or new overhead offset the gain. |
| Complete run under the target workload | Does user-visible latency, completion time, or resource use improve? | Whether the intervention solves the original problem. |

### 2.2 Use the timeline to select an intervention

| Observed evidence | Next question | Candidate intervention |
|---|---|---|
| The device often waits for the next input. | Is decoding, augmentation, reading, or transfer responsible? | Improve data supply, prefetching, batched reads, or transfer. |
| There are long gaps between kernels. | Is the cause host dispatch, Python work, synchronization, or too little work per call? | Vectorize, remove unnecessary synchronization, compile, fuse, or batch. |
| Large matrix multiplications or convolutions dominate. | Do the shape, precision, and layout select an efficient kernel? | Use proven kernels, mixed precision, or compatible layouts. |
| The device stays busy but arithmetic throughput is low. | Is memory access, materializing tensors, or data movement the limit? | Reduce intermediates, fuse operations, cache results, or use a compact representation. |
| Attention time or memory rises sharply for long inputs. | Are large intermediate tensors materialized, and which backend runs? | Efficient attention, variable-length execution, or better input organization. |
| Multiple devices wait for a few replicas. | Is communication slow or is work uneven across replicas? | Balance workloads, change synchronization, or overlap communication. |
| Memory grows from iteration to iteration. | Are references to tensors, graphs, logs, or unbounded caches retained? | Correct object lifetimes or eviction. |
| Queueing dominates online latency. | Is the service saturated, or are concurrency and batching unsuitable? | Change scheduling, capacity, or batching policy. |
| Validation, logging, or saving consumes a sizable fraction of total time. | Which operations must remain? Which repeated work or waits can be removed? | Change how periodic work is executed. |

Device utilization alone is insufficient for diagnosis. For example, the graphics processing unit (GPU) utilization reported by `nvidia-smi` measures the fraction of the sampling period during which one or more kernels execute. It does not give arithmetic throughput or occupancy. Low utilization can reflect stalls in data supply, dispatch, or synchronization. High utilization can coexist with a memory-bound workload. [NVIDIA System Management Interface][nvidia-system-management-interface]

#### Assess arithmetic and memory-bandwidth limits

**Arithmetic intensity** is the number of floating-point operations per byte read from or written to a specified level of memory. In the Roofline model, peak arithmetic throughput divided by memory bandwidth gives the crossover. Below it, bandwidth sets the lower performance ceiling. Above it, peak arithmetic throughput does. These are bounds against which to compare measurements. [Williams et al., *Roofline*][williams-et-al-roofline]

- For an elementwise addition in bfloat16 (BF16), reading two values and writing one moves six bytes per floating-point operation. The intensity is about 0.17 operations per byte, far below typical accelerator crossover values. Fusion can reduce memory traffic when adjacent operations would otherwise write and reread intermediates.
- A dense $n\times n$ matrix multiplication performs about $2n^3$ operations. Moving about $3n^2$ BF16 values gives an idealized intensity of $n/3$. For large $n$, check whether the implementation uses efficient matrix hardware. At small $n$, memory traffic or launch overhead can dominate.

The same operator can face different limits at different shapes. Measure the shapes the project actually runs.

#### Estimate the gap to the device ceiling

For Transformer training, **model FLOPs utilization (MFU)** compares the model's useful floating-point operations per second with the devices' peak rate at the precision used. Multiply processed tokens per second by training operations per token and divide by the corresponding aggregate peak rate. Ignoring the attention term, a common dense-model approximation is $6N$ operations per token for $N$ parameters, roughly $2N$ forward and $4N$ backward. Use consistent counting when comparing hardware or implementations, and also measure end-to-end time. [Chowdhery et al., *PaLM*, Appendix B][chowdhery-et-al-palm-appendix-b]

To isolate input supply, cache a representative batch temporarily and compare the real path with data already available. Measure the final gain again with real input delivery.

### 2.3 Identify what occupies memory

| Dominant use or symptom | Investigate first | Reason |
|---|---|---|
| Activations stored for backward | Microbatch size, activation recomputation, efficient operators, or supported activation offloading. | These directly affect which activations remain resident. |
| Model parameters and required copies | Parameter sharding, compact storage, or offloading. | A smaller microbatch cannot reduce the weights themselves. |
| Gradients | Gradient storage, sharding, and synchronization. | Activation changes may leave gradient memory unchanged. |
| Optimizer history or higher-precision master weights | State sharding, offloading, or supported lower-precision state. | Lower forward precision alone may leave state memory unchanged. |
| Temporary workspaces, layout conversions, or copies | Kernel selection, layout, and materialized intermediates. | The peak can come from a temporary outside the main model state. |
| Inference caches and concurrent request state | Cache size, sharing, eviction, and request scheduling. | Fitting a single request does not establish capacity at target concurrency. |
| Memory keeps growing under a constant load. | Tensor references, computation graphs, caches, and object lifetimes. | Determine whether state is being retained unnecessarily. |

Estimate the batch-independent part first. In one common mixed-precision Adam layout, each parameter requires:

- Half-precision weight and gradient: $2+2$ bytes.
- Single-precision master weight and two Adam moment estimates: $4+4+4$ bytes.

This layout uses about 16 bytes per parameter. For seven billion parameters, the state alone occupies about 112 decimal gigabytes, before activations and workspaces. A smaller microbatch cannot reduce these bytes. Consider sharding or offloading if they dominate. [Rajbhandari et al., *ZeRO*][rajbhandari-et-al-zero]

Track peaks during loading, forward, backward, the optimizer step, and any compilation, validation, or saving included in the budget.

Forward-only measurements can underestimate training memory. A reading after the update can miss an earlier peak. Optimizer state, compilation caches, and workspaces may first appear when an operation actually executes.

[nvidia-system-management-interface]: https://docs.nvidia.com/deploy/nvidia-smi/index.html
[williams-et-al-roofline]: https://doi.org/10.1145/1498765.1498785
[chowdhery-et-al-palm-appendix-b]: https://arxiv.org/abs/2204.02311
[rajbhandari-et-al-zero]: https://arxiv.org/abs/1910.02054
