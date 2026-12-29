# Prepare a recoverable training run

**Contents**

[1.1 Choose a checkpoint interval from acceptable lost progress and saving cost](#11-choose-a-checkpoint-interval-from-acceptable-lost-progress-and-saving-cost) · [1.2 Work back from the next training operation to the state it requires](#12-work-back-from-the-next-training-operation-to-the-state-it-requires) · [1.3 Choose storage that survives the expected interruption](#13-choose-storage-that-survives-the-expected-interruption) · [1.4 Manage the latest training state and the best prediction weights separately](#14-manage-the-latest-training-state-and-the-best-prediction-weights-separately) · [2.1 Save at a training boundary with a clear next operation](#21-save-at-a-training-boundary-with-a-clear-next-operation) · [2.2 Capture a consistent snapshot before source state changes](#22-capture-a-consistent-snapshot-before-source-state-changes) · [2.3 Distinguish snapshot completion, write completion, and publication](#23-distinguish-snapshot-completion-write-completion-and-publication) · [2.4 Check asynchronous save completion and resource use](#24-check-asynchronous-save-completion-and-resource-use) · [2.5 Use periodic saves for protection and an exit save when feasible](#25-use-periodic-saves-for-protection-and-an-exit-save-when-feasible)

## Starting point

Work back from the next optimizer update. Save a consistent model, optimizer, schedule, scaler, data position, randomness and method-specific state as needed. Prefer a completed update boundary. Publish a checkpoint only after all required writes have succeeded. Keep a previous complete checkpoint until the replacement can be restored. [Rehearse the next updates](resume-training.md#310-verify-continuation-and-rehearse-recovery-before-a-long-run) against uninterrupted training.

## Scope and notation

Design recovery before a long training run. Save complete, accessible states at regular intervals, protect the last usable state while its successor is being written, and resume from a state appropriate to the cause of the interruption.

A **checkpoint** may be one file or several. It represents a specific point in training and contains the state, or the information for reconstructing the state, needed to continue. This chapter calls a completed checkpoint eligible for selection by the recovery procedure a **recovery point**.

Choose the relevant entry:

- **Before a long or expensive run**, complete Sections [1](save-training-state.md#1-prepare-for-recovery-before-training) and [2](save-training-state.md#2-make-saving-reliable) and use the short recovery rehearsal in [Section 3.10](resume-training.md#310-verify-continuation-and-rehearse-recovery-before-a-long-run).
- **After an unexpected interruption**, go to [Section 3](resume-training.md#3-resume-after-an-interruption-and-verify-continuation) to identify the failure, select a recovery point, and continue. Address any gap in the saving procedure that the failure exposed.

Define what the state represents, the boundary at which it is captured, when saving is complete, and what continuation should reproduce. Verify interface names, default checkpoint contents, and call order in the installed framework. PyTorch examples in this chapter refer to version 2.15.

Retain the agreed model and learning method. Revisit [Chapter 7](../training/training-configuration.md#starting-point) for changes to learning rate, batch size, precision, or remaining budget. Use [Chapter 8](../diagnosis/diagnose-updates.md#starting-point) to investigate persistent numerical problems or recurring failures of learning.

## 1. Prepare for recovery before training

### 1.1 Choose a checkpoint interval from acceptable lost progress and saving cost

Decide how much completed training the project can afford to repeat after one unexpected interruption.

Express the allowance in time, updates, examples, or tokens, whichever best represents the cost. Measure what it takes to save one complete training checkpoint before choosing the interval.

With an estimate of the mean time between failures, a classical first-order approximation gives a starting interval. [Young][young] · [Daly][daly]

$$
\tau \approx \sqrt{2\,C\,M}
$$

Here $\tau$ is the training time between saves, $C$ the time one save pauses training, and $M$ the mean time between failures of the entire run. For $C=1$ minute and $M=24$ hours, $\tau\approx\sqrt{2\times1\times1440}\approx54$ minutes. If losing any node stops the run, adding nodes with independent failure risks reduces $M$ and favors shorter intervals. Use the estimate for an order of magnitude. It assumes random failures and does not enforce a hard rollback limit. For asynchronous saving, measure the actual pause for $C$ and account separately for progress at risk while the write is pending.

| Project conditions | Starting arrangement | Reason to choose or change it |
|---|---|---|
| Short epochs with stable duration | Save at epoch boundaries. | A simple boundary can keep rollback within the allowance. |
| An epoch can take hours. | Trigger by elapsed time or update count and save at a supported boundary. | Avoid running a whole epoch without a recent recovery point. |
| Time or data per update varies substantially. | Track wall time alongside update count. | A fixed number of steps may represent very different amounts of lost work. |
| Saving causes a substantial pause. | Measure snapshot time, write time, and extra memory before considering asynchronous saving. | Reduce the pause while retaining complete state. |
| Parameters will be unfrozen, a phase will change, or training targets will be refreshed. | Add a save at a well-defined phase boundary. | Preserve a point whose meaning and next operation are clear. |
| The platform may provide a preemption notice. | Attempt an additional save alongside periodic saving ([Section 2.5](#25-use-periodic-saves-for-protection-and-an-exit-save-when-feasible)). | Reduce the amount lost in this interruption. |

With asynchronous saving, also track training throughput, staging memory, write latency, and outstanding saves.

Measure rollback from the training position represented by the snapshot. Record at least:

- The progress training has actually completed.
- The progress represented by the most recent complete checkpoint.
- When that snapshot was taken and when its write finished.
- Whether another save is in progress.

If the system cannot produce a new recovery point inside the allowed window, revisit the saving method, storage capability, or rollback allowance.

### 1.2 Work back from the next training operation to the state it requires

Use the following criterion:

> If the next input construction, target generation, loss calculation, parameter update, or training control decision will read a value, make it loadable, reconstruct it reliably, or explicitly accept restarting it.

The usual contents of a model file are only part of that inventory.

| Training design | State to save or reconstruct | Purpose |
|---|---|---|
| Trainable parameters and running statistics | Parameters, persistent buffers, and the architecture and input/output definitions they belong to | Restore the model that actually performed the computation. |
| Frozen modules, gradual unfreezing, or different operating modes | Current stage, trainable parameter set, module modes, and parameter groups | Continue updating the intended parameters. |
| An optimizer uses historical statistics. | Per-parameter optimizer state, update counters, and group settings | Preserve the history on which the next update depends. |
| The learning rate or training stage changes with progress. | Rule, counting unit, current position, and original budget | Resume the intended schedule and stage. |
| Rate changes, early stopping, or best-model retention depend on validation. | Past metric values, patience counters, cooldown, validation position, and checkpoint references | Continue the same control logic. |
| Dynamic gradient scaling | Current scale and its update history, plus the operation phase for a mid-update save | Continue mixed-precision updates. |
| Stateful sampling, augmentation, streaming, or sequence packing | Consumed position, sampler and random states, and partially packed data | Determine the next input. |
| A teacher, averaged weights, queue, or another method-specific object | Method state that the next computation actually reads | Preserve how the targets and loss are constructed. |
| Fixed external assets | Exact versions, configuration, and an accessible source | Reconstruct a frozen base model, fixed teacher, vocabulary, or similar dependency. |

The inventory specifies the meaning of the required state. Frameworks need not use the same checkpoint fields. A queue may already be in the model state, a statistic may be in the loss object, or a custom stateful object may need to be registered for saving.

Choose how to preserve each kind of state.

| Kind of state | How to preserve it | Examples |
|---|---|---|
| History learned during training that cannot be inferred from progress | Save its current value. | Model weights, optimizer statistics, historical queue. |
| State uniquely determined by configuration and progress | Save the rule and its inputs, then reconstruct it. | A deterministic schedule or stage switch. |
| State available from a fixed external asset | Record the exact version and how to access it. | A frozen base model or a fixed tokenizer. |

Identify the basis for every reconstruction. Knowing how many updates took place, for example, generally cannot recover the first- and second-moment estimates of Adam with decoupled weight decay (AdamW). [Optimizer state dictionary][optimizer-state-dictionary]

Use a format the recovery program can load. With the default loader, PyTorch `torch.load` uses `weights_only=True` and restricts the types the unpickler can construct. Custom Python or configuration objects and NumPy random states can require special handling. Store these as supported tensors and primitive types, or explicitly allow trusted types with `torch.serialization.add_safe_globals()`. Avoid unrestricted loading of files of unknown origin. [PyTorch serialization interface][pytorch-serialization-interface]

### 1.3 Choose storage that survives the expected interruption

Choose the storage location according to the failure it must survive.

| Failure to handle | Starting choice | Recovery capability |
|---|---|---|
| The process exits but the machine and disk survive. | A location accessible to the replacement process. | Restart on the same host. |
| A container is replaced or recreated. | Storage with a lifetime independent of the container. | Recover after container replacement. |
| A node is reclaimed, disconnected, or replaced. | Durable storage accessible to a newly allocated node. | Resume on another node. |
| A local save is uploaded later for efficiency. | Record local completion and durable upload completion separately. | Identify which point survives loss of the node. |

Keep dependencies accessible too. An adapter checkpoint alone cannot reconstruct the model if the exact base weights are unavailable.

Allow capacity for:

- Older checkpoints still needed for recovery.
- The new generation being written.
- Temporary files or upload staging.
- Host or device snapshot buffers used by asynchronous saves.
- Teachers, averaged models, queues, and other extra state.

Count the peak space used during saving as well as the final retained files.

Data retention must also cover the rollback window. For streaming data, determine whether the input needed after rollback can still be read.

| Data condition | Arrangement | Meaning after recovery |
|---|---|---|
| Data can be reread reliably. | Preserve its version, order, and consumed position. | Replay the data after the saved boundary. |
| A stream supports reads from a specified offset. | Tie the offset to the checkpoint and provide sufficient retention. | The matching input remains available after model rollback. |
| A stream cannot be replayed, but training may use new arrivals. | Agree to this continuation policy in advance and record it. | Optimizer history can continue while the subsequent data path changes. |
| The stage uses pseudo-labels, clusters, or other generated targets. | Preserve the target version or enough information for reliable reconstruction. | Resume with the same supervision. |

### 1.4 Manage the latest training state and the best prediction weights separately

Keep both according to their use.

| Use | Saving policy | Reason |
|---|---|---|
| Continue after failure | Save recent complete training states periodically. | Recent recovery remains possible even when the validation metric has not improved. |
| Use the best-performing predictor | Retain weights under the agreed model selection rule. | Preserve the selection result. |
| A new checkpoint may be corrupt or unreadable. | Retain an earlier complete recovery point. | Allow fallback after a save or load failure. |
| Numerical problems may be detected late. | Keep some older versions. | Retain a chance to resume before the problem appeared. |
| A phase transition changes training responsibilities. | Retain the corresponding stage boundary. | Recover the correct phase. |

Start by retaining the latest complete recovery point and at least one earlier complete point. Adjust the history retained according to storage cost and how long faults can go undetected.

A best-model artifact may contain just the weights needed for prediction. Continuing optimization from it requires the training state corresponding to the same moment.

Keep the previous recovery point until the new one succeeds. [Section 2.3](#23-distinguish-snapshot-completion-write-completion-and-publication) specifies publication and cleanup order.

## 2. Make saving reliable

### 2.1 Save at a training boundary with a clear next operation

A recovery point should answer:

> Which operations have completed, and which operation comes next?

For ordinary training, save after an entire update and its associated operations have completed. These may include:

- Updating the gradient scaler.
- Advancing the learning-rate schedule.
- Updating a teacher, averaged model, queue, or other method state.
- Clearing gradients.
- Recording the consumed input and training progress.

Follow the order required by the learning method. Some queues or teachers update during the forward pass, so moving every such update after the optimizer step would change the method.

| Save boundary | Capability needed for continuation | If it is unavailable |
|---|---|---|
| A full update and its associated operations have finished. | Start the next prescribed operation. | Gradients already consumed normally need not be saved. |
| Parameters have changed but associated operations are pending. | Save the exact phase and finish those operations on restart. | Use an earlier recovery point with an unambiguous boundary. |
| Partway through gradient accumulation | Restore pending gradients, accumulation position and denominator, scaling state, and any method state already changed. | Prefer rolling back to a complete update boundary. |
| Failure inside an optimizer or another update operation | The implementation must explicitly support recovery from that phase. | Treat the interrupted state as incomplete. |

A microbatch is the group processed in one forward and backward pass. Suppose an update accumulates four microbatches and the process stops after two. If their accumulated gradients were lost, skipping their data and updating after the remaining two drops the first half of the contribution.

With dynamic gradient scaling, keep the same scale throughout the accumulation window. Change it only after a full update. Gradients accumulated at different scales cannot be combined as intended. [Automatic mixed precision examples][automatic-mixed-precision-examples]

If intermediate state is missing, the options are:

- Return to an earlier complete update and replay subsequent data.
- Start a new accumulation window from the available state and record how the effective data contribution changed.

Even before the weights change, a forward pass may have advanced batch-normalization statistics, random state, a teacher, or a queue. Account for these effects before replaying it.

### 2.2 Capture a consistent snapshot before source state changes

Obtaining a state dictionary does not necessarily create an independent snapshot. For example, a PyTorch module's state dictionary is a shallow copy holding references to parameters and buffers. [Module.state_dict][module-state-dict]

Passing such a dictionary to a background writer and immediately continuing training can mix values from different training positions.

| Saving method | Starting practice | Purpose |
|---|---|---|
| The pause is acceptable. | Capture and write the state synchronously at a supported boundary. | Establish a simple, reliable recovery path. |
| Asynchronous saving is needed. | Use a mechanism that captures an independent, consistent snapshot. | Let training continue without changing the data being written. |
| Custom snapshot logic | Protect all source state and metadata during copying. Finish the copy before training can mutate them, for example into independent host buffers. | Prevent the snapshot from mixing training positions. |

Protect parameters, optimizer statistics, buffers, teachers, queues, Python counters, and data cursors as applicable.

**Protect all source state being copied until staging completes.** Guarding only the next optimizer update is insufficient because the forward pass can mutate buffers or method state. With supported asynchronous staging, later source changes must no longer affect the staged copy. [PyTorch Distributed Checkpoint][pytorch-distributed-checkpoint]

Record progress at the same snapshot boundary. Labeling earlier weights with the current `step` at write completion assigns them to the wrong training position.

### 2.3 Distinguish snapshot completion, write completion, and publication

A save has three distinct milestones.

1. **The snapshot is fixed.** Further training cannot change it.
2. **All required writes have finished.** The files, shards, and metadata have reached the required storage.
3. **The checkpoint is published for recovery.** The recovery program can discover and select it.

For a custom saving procedure:

1. Assign the save a unique version and write location.
2. Write all required state, shards, and metadata.
3. Wait for all required writes and handle their results.
4. Publish the completed version using the storage backend's supported protocol.
5. Update the recovery record.
6. Remove older versions according to the retention policy.

| Possible failure | Protective measure | Result after failure |
|---|---|---|
| The process exits while overwriting the only file. | Write the new version separately and publish it when complete. | The older recovery point survives. |
| Only some shards finish writing. | Publish after every required shard and its metadata are complete. | A partial checkpoint cannot become the default recovery point. |
| `latest` is updated while an upload is pending. | Update the pointer only after the write succeeds. | It points to accessible state. |
| Old files are deleted before a new save fails. | Wait for success before cleanup. | The previous point remains usable. |
| Asynchronous requests finish out of order. | Within one run attempt, order publication by snapshot progress. | An older completion cannot replace the record of a newer point. |
| A file exists but its contents were corrupted during writing or transfer. | Record file sizes and checksums in the completion record. | Recovery can detect damage before using the state. |

Backends can publish by atomic rename, a complete manifest, or a completion marker. Orbax provides protocols for different storage semantics. Distinguish atomic visibility, success of a single object write, and durability of the whole set of shards. Use the framework's protocol for that backend. [Orbax checkpoint atomicity][orbax-checkpoint-atomicity]

Two common storage arrangements illustrate the difference.

- **POSIX file system.** Write to a temporary path on the same file system, then atomically replace the destination with `os.replace`. Where supported, flush the file with `fsync` before replacement and the containing directory afterward if the result must survive power loss. Check the file system's durability guarantees.
- **Object storage.** Directory-wide atomic rename is generally unavailable. Upload all required objects, then publish the manifest or completion marker. The reader selects only a version whose completion record is visible.

Distributed saving must follow the framework's rules for process participation and synchronization. One process finishing its part establishes only that part's completion.

### 2.4 Check asynchronous save completion and resource use

| Situation | Starting practice | Reason to adjust |
|---|---|---|
| Synchronous saving causes only a short pause. | Keep the synchronous implementation. | Avoid introducing complexity for little gain. |
| Synchronous saves materially reduce throughput. | Consider a supported asynchronous save. | Measure throughput, extra memory, and time until completion. |
| Multiple requests overlap. | Limit in-flight requests first. | Control staging memory and input/output pressure. |
| Background writes fall behind. | Improve write capacity, change the saving method, or revise the rollback allowance. | Request frequency cannot compensate for insufficient completed writes. |
| The job is ending. | Wait for the writes that must be retained and handle errors. | Completing the snapshot copy alone is insufficient. |

Asynchronous saves usually require extra host buffers or other staging resources. PyTorch's guide recommends starting with one outstanding request to limit memory pressure. [Asynchronous saving with Distributed Checkpoint][asynchronous-saving-with-distributed-checkpoint]

If saves keep failing, preserve the last complete point and follow a predefined retry or waiting budget. Pause or end the run when the unprotected progress exceeds the allowance.

### 2.5 Use periodic saves for protection and an exit save when feasible

On a preemption or stop notice, attempt an additional save if computation and communication remain healthy:

1. Record the stop or save request.
2. Check the request at a supported boundary in the main training loop.
3. Coordinate the participating processes in a distributed run.
4. Complete the save if time allows.
5. Exit through the run's normal framework.

A signal handler can set a flag that the main loop checks after each complete update. Distributed processes may receive notices at different times. At a common check, a collective maximum over the local flags can tell all processes to save after the same update.

Keep complex saving, locks, and collectives out of a signal handler that can run at an arbitrary point. Python may defer a handler during long native computations, and `SIGKILL` cannot be caught. [Python signal handling][python-signal-handling]

The time allowance must cover the current operation, coordination, snapshot, and writing. Verify the platform's actual policy:

- Amazon Web Services Spot Instances normally receive a best-effort notice about two minutes before termination or stopping. Hibernation begins immediately and provides no two-minute window. [Spot Instance interruption notices][spot-instance-interruption-notices]
- Google Cloud Spot virtual machines by default have no dedicated notice interval. The best-effort shutdown period after the signal lasts up to 30 seconds. A 120-second notice duration can be requested at creation under the documented conditions. [Google Cloud Spot VMs][google-cloud-spot-vms]
- Job schedulers may provide an advance signal before the time limit, for example through Slurm's `--signal` option. [Slurm batch options][slurm-batch-options]

Count on an exit save only if it can complete well within the available window. A lost node, power failure, or forced termination may leave only the previously completed saves.

Keep a potentially inconsistent or corrupt failure snapshot separately for diagnosis. Protect the last valid checkpoint from replacement by that snapshot.

[young]: https://doi.org/10.1145/361147.361115
[daly]: https://doi.org/10.1016/j.future.2004.11.016
[optimizer-state-dictionary]: https://docs.pytorch.org/docs/2.15/generated/torch.optim.Optimizer.state_dict.html
[pytorch-serialization-interface]: https://docs.pytorch.org/docs/2.15/generated/torch.load.html
[automatic-mixed-precision-examples]: https://docs.pytorch.org/docs/2.15/notes/amp_examples.html
[module-state-dict]: https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html#torch.nn.Module.state_dict
[pytorch-distributed-checkpoint]: https://docs.pytorch.org/docs/2.15/distributed.checkpoint.html
[orbax-checkpoint-atomicity]: https://orbax.readthedocs.io/en/latest/api_reference/checkpoint.path.atomicity.html
[asynchronous-saving-with-distributed-checkpoint]: https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html
[python-signal-handling]: https://docs.python.org/3/library/signal.html
[spot-instance-interruption-notices]: https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-instance-termination-notices.html
[google-cloud-spot-vms]: https://docs.cloud.google.com/compute/docs/instances/spot
[slurm-batch-options]: https://slurm.schedmd.com/sbatch.html#OPT_signal
