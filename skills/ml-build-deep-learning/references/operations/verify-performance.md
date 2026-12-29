# Verify correctness and actual cost

**Contents**

[6. Verify support and actual execution in the project environment](#6-verify-support-and-actual-execution-in-the-project-environment) · [7. Verify correctness and measure the gain](#7-verify-correctness-and-measure-the-gain) · [8. Use execution results in model design](#8-use-execution-results-in-model-design)

## Starting point

Check software and device support in the project environment, including the execution path actually used. Compare outputs and, for training, updates or gradients within an appropriate tolerance. Time the full target workload after warm-up and record peak memory. State the speed or memory benefit and any change to task performance before recommending deployment.

## 6. Verify support and actual execution in the project environment

### 6.1 Check three levels of support

| Level | What to establish | Failure this check can catch |
|---|---|---|
| **Device capability** | Does the device provide the required precision, compute units, memory, and interconnect? | The device lacks a capability the design assumes. |
| **Installed implementation** | Does the installed framework, backend, or extension support the required operation and mode? | The documentation describes a feature absent from the project version. |
| **Actual execution** | Does the backend dispatch to the intended implementation for these inputs? | The call succeeds through a fallback or introduces extra conversions. |

Support can depend on the following conditions.

- Input shapes, data types, layout, and sparsity patterns.
- Masks, dropout, requested outputs, and dynamic control flow.
- Training, inference, and backward-pass requirements.
- The combination of distributed execution, compilation, quantization, and custom operators.
- Drivers, runtime libraries, the extension build, and the device architecture.

Device support for a particular precision establishes only the first of these conditions.

### 6.2 Verify the implementation in the installed environment

Use the project environment in the following order.

1. Inspect the project dependencies, active runtime, and device.
2. Check the official support conditions for the installed version.
3. Run a small test with representative inputs in the intended execution mode.
4. Confirm the implementation actually used through logs, diagnostics, or the execution timeline.
5. Investigate fallbacks, graph breaks, recompilation, and new conversions.
6. Restore the full computation and check correctness and resource use.

For step 4, inspect kernel names in the profiler timeline or temporarily disable fallback. For example, selecting only the fused backend in [Section 3.5](execution-optimizations.md#35-select-efficient-attention-when-attention-is-limiting) makes an unsupported attention call fail visibly.

If the current environment lacks support, use an available alternative or evaluate the required upgrade in isolation. Establish which dependency needs to change before updating the project environment.

Check the execution path again after combining optimizations. Compilation may already fuse some operations. A custom kernel can introduce a graph break, and a change in quantization or masks can alter attention dispatch.

When changes must operate together, measure them as one execution configuration. Test changes separately when the decision requires attributing a benefit to an individual change.

## 7. Verify correctness and measure the gain

### 7.1 Match verification to the effect of the change

| Change | Initial engineering check | When more evidence is needed |
|---|---|---|
| Data loading, transfers, or layout | Compare inputs, targets, masks, valid units, and their correspondence. | Processing order, augmentation, or sample coverage changes. |
| Fusion, compilation, or execution backend | Compare outputs on representative inputs. For training, also compare the relevant gradients and parameter updates. | Differences appear or branches remain untested. |
| Numerical precision or quantization | Check nonfinite values, numerical differences, and behavior of important outputs. | Differences could affect task quality. |
| Activation recomputation | Compare backward results, randomness, and persistent state. | The computation includes mutable state such as batch normalization statistics or a queue, or it uses dropout. |
| Accumulation, synchronization, clipping, or scaling | Check the normalization, parameter changes, and counters for one complete update. | The change alters the meaning of a training update. |
| Inference caching | Check cache keys, invalidation, state resets, and output consistency. | Weights, input preparation, or prediction rules change. |
| Model size, input coverage, or prediction steps | Record both the execution gain and the design change. | Retaining model capability requires task evaluation. |

Adjusting the number of data-loading workers rarely calls for comparing gradients throughout the network. A custom backward pass, fusion, or recomputation also needs checks beyond the forward loss.

Floating-point evaluation order, batching, and backends can affect numerical results. Choose tolerances for the precision, output scale, and intended use. One useful reference is the same computation in higher precision, such as 32-bit floating point (FP32). Compare both the original and optimized implementations with that reference. Errors of a similar magnitude can be consistent with ordinary floating-point variation.

With stochastic operations, the same seed need not produce elementwise equality across implementations. Isolate pure computation differences under controlled conditions, then confirm that the intended random process and state updates still hold. Measure performance using the actual training or prediction configuration.

Use the established task evaluation whenever an approximation could affect model capability.

### 7.2 Time the intended work

| Quantity | Timing principle |
|---|---|
| Local device computation | Use a device timer that covers the relevant execution streams and dependencies. |
| Complete training update or local prediction | Wait for the required work to finish at the measurement boundaries. |
| Concurrent service requests | Time from request arrival to completed response, including actual queuing and concurrency. |
| Synchronous multiprocess training | Measure completion of the whole update, including the slowest participating replica. |
| Fixed offline workload | Time all specified work, including setup and finalization within the agreed boundary. |

Device calls can return asynchronously. Host time around a single call can primarily measure submission. Synchronizing after every operator also changes the program by eliminating opportunities for overlap.

Synchronize at the beginning and end of the measurement interval and allow normal execution in between. The following PyTorch example measures average time per step on the current CUDA device.

```python
torch.cuda.synchronize()
start = time.perf_counter()
for _ in range(n_steps):
    train_step(next(batches))
torch.cuda.synchronize()
seconds_per_step = (time.perf_counter() - start) / n_steps
```

Device events time the interval on the device timeline. Transfers or waits can contribute if they fall between the events or delay work on a stream being timed. Use host or service timestamps for an interval that includes preprocessing, queuing, and the completed response. [PyTorch CUDA timing][pytorch-cuda-timing]

### 7.3 Separate cold start, steady state, and dynamic shapes

Measure the phases relevant to the intended use.

- Model loading, conversion, or inference-engine construction.
- First compilation, graph capture, and kernel selection.
- Initial allocation of state and workspaces.
- Steady execution after warm-up.
- Extra preparation when a new shape appears.
- Cache hits and invalidations under the actual workload.

Warm up the shapes and execution paths under test. Compare both configurations under the same cold-start or warm-cache conditions.

Measure long enough to capture ordinary variation and periodic work. Repeat measurements and report the median and range. When the apparent gain is comparable to run-to-run variation, check the environment and timing stability before attributing a speedup to the change.

Use a profiler to locate bottlenecks. Confirm the measured benefit with unnecessary diagnostics disabled. Recording shapes, stacks, or memory events adds overhead and can retain extra references to tensors.

### 7.4 Report memory use

Distinguish these measurements.

| Memory measure | What it covers | Example measurement in a PyTorch project | Engineering use |
|---|---|---|---|
| Memory held by live tensors | Device memory still held by computations or objects | `memory_allocated()` and its peak, `max_memory_allocated()` | Analyze parameters, activations, gradients, and training state. |
| Memory reserved by the allocator | Space the framework has acquired and manages | `memory_reserved()` and its peak, `max_memory_reserved()` | Understand caching, reuse, and fragmentation. |
| Total process or device use | A broader set of device allocations | Device tools such as `nvidia-smi` | Assess capacity and the risk of running out of memory. |
| Host memory and other storage | Prefetching, offloading, compilation, temporary storage, and related costs | Operating-system process memory statistics | Identify where memory use moved. |

PyTorch’s caching allocator retains freed blocks for reuse. They can still appear as used memory in `nvidia-smi`. The `empty_cache()` call releases unused cached blocks, while live tensors retain their allocations. A persistently high device reading alone does not establish a leak. [PyTorch CUDA memory management][pytorch-cuda-timing]

Framework statistics can miss allocations made directly by other libraries. For example, PyTorch’s allocator does not track all memory allocated by the NVIDIA Collective Communications Library (NCCL).

When reporting results, also cover the following.

- Record peak use. An end-of-operation reading can miss it. Reset the peak counters between phases, for example with `reset_peak_memory_stats()`, and read each phase separately.
- Report first-run and steady-state peaks separately.
- Include the long inputs, concurrency levels, and cache sizes the project must support.
- For distributed execution, report the largest per-device requirement as well as any useful averages.
- After offloading, report host memory and transfer costs together.
- Measure runtime memory independently of the weight file size.

If references or computation graphs keep accumulating, inspect how long the program retains them.

### 7.5 Interpret results against the original objective

| Observed result | Engineering decision |
|---|---|
| The target measure improves, correctness checks pass, and costs are acceptable. | Adopt the change for the tested environment and workload range. |
| Peak memory falls and execution slows, but the objective was to make the configuration fit. | The change may satisfy the capacity goal. Record the time cost. |
| A module runs faster with no end-to-end gain. | Check whether the original bottleneck persists or added work offsets the gain. |
| A gain appears only for fixed shapes or a high cache hit rate. | State this condition and determine how often it holds in service. |
| The environment supports the candidate, but the workload does not use it. | Change the dispatch conditions or choose an implementation the environment actually runs. |
| Evidence shows the change is unsuitable or yields no measurable gain. | Retain the baseline and record why further testing has low value. |

Amdahl’s law gives an upper bound on the end-to-end benefit of a local speedup. If the affected work accounts for fraction $p$ of baseline time and becomes $s$ times faster, the overall speedup with the remaining work fixed is $1/\big((1-p)+p/s\big)$. Making a module that consumes 30% of total time ten times faster gives about $1.37\times$ overall. This estimate can guide the decision to implement the optimization.

Once a bottleneck is removed, another part of the system may limit performance. Investigate the work that still affects the target measure.

## 8. Use execution results in model design

### 8.1 Identify changes that affect the design

| Proposed cost reduction | Design decision to revisit |
|---|---|
| Reduce resolution, shorten context, or remove some inputs | Input design and the information available to the model. |
| Reduce depth or width, or change the backbone | Network structure and scale. |
| Freeze more parameters, use low-rank adaptation (LoRA), or change adaptation methods | Pretrained-model adaptation and the scope of parameter updates. |
| Add distillation, quantization-aware training, or another learning procedure | Learning procedure and training configuration. |
| Shorten generation, narrow the search, or reduce solver iterations | Final prediction procedure and its capability requirements. |
| Change the effective batch size, sampling weights, or training budget | Learning procedure and training configuration. |

### 8.2 What to record

| Item | What the record should contain |
|---|---|
| **Optimization objective** | The runtime, throughput, latency, or peak-memory target and the constraints to preserve. |
| **Target workload** | Input distribution, batch size, concurrency, execution mode, precision, cache behavior, and timing boundaries. |
| **Observed bottleneck** | The part that limits the target measure and the measurement that identifies it. |
| **Change adopted or evaluated** | What execution changed and why that change could relieve the bottleneck. |
| **Environment and evidence of execution** | Installed software, device conditions, and the execution path actually used. |
| **Correctness** | Outputs, gradients, updates, or state checked, and the numerical variation accepted. |
| **Resource use** | Time, effective throughput, tail latency, and peak host and device memory for the specified workload. |
| **Conditions and costs** | Applicable shapes, concurrency, modes, and devices, along with setup costs and additional resources. |
| **Next action** | Adopt the change, restrict its use, retain the baseline, or refer the design change to its chapter. |

[pytorch-cuda-timing]: https://docs.pytorch.org/docs/2.15/notes/cuda.html
