# Resume an interrupted run

**Contents**

[3.1 Determine whether training stopped and identify the cause](#31-determine-whether-training-stopped-and-identify-the-cause) · [3.2 Select the latest complete, valid, compatible state](#32-select-the-latest-complete-valid-compatible-state) · [3.3 Use the training framework's recovery path and verify its coverage](#33-use-the-training-frameworks-recovery-path-and-verify-its-coverage) · [3.4 Restore the model, parameter groups, and optimizer history](#34-restore-the-model-parameter-groups-and-optimizer-history) · [3.5 Resume scheduling, budget, and stopping decisions](#35-resume-scheduling-budget-and-stopping-decisions) · [3.6 Restore data position and random processes](#36-restore-data-position-and-random-processes) · [3.7 Restore state specific to the learning method](#37-restore-state-specific-to-the-learning-method) · [3.8 Handle changes in device count and parallel layout](#38-handle-changes-in-device-count-and-parallel-layout) · [3.9 Bound automatic retries and preserve a clear record after rollback](#39-bound-automatic-retries-and-preserve-a-clear-record-after-rollback) · [3.10 Verify continuation and rehearse recovery before a long run](#310-verify-continuation-and-rehearse-recovery-before-a-long-run)

## Starting point

Determine why the process stopped. Resolve a non-finite update or repeatable memory failure before retrying. Select the latest complete compatible checkpoint and establish the next data item and update. If device count changes, check shard restoration, effective batch, loss reduction and schedule position. Compare the next updates with a reference within the tolerance permitted by the project.

## 3. Resume after an interruption and verify continuation

### 3.1 Determine whether training stopped and identify the cause

A disconnected client, a dead process, and the loss of some distributed workers need different responses.

| Observation | Immediate action | Recovery implication |
|---|---|---|
| The terminal, web session, or monitor disconnected, but updates continue. | Reconnect monitoring. | Avoid starting a second job writing to the same directory. |
| The process exists but makes no useful progress for an unusually long time. | Look for waits in data supply, communication, computation, or saving at the current stage. | Let the run manager terminate and restart it if needed. |
| A node was reclaimed or a process exited transiently, and the training assumptions still hold. | Obtain replacement resources. | Resume the same computation from a complete checkpoint. |
| The same input repeatedly triggers an out-of-memory (OOM) failure. | Address input size, microbatch size, accumulation, or the relevant execution condition. | An unchanged restart is likely to fail again. |
| A sample cannot be decoded or read. | Separate transient access problems from deterministic data errors. | Bound retries for transient faults and repair reproducible faults first. |
| A worker disappears or communication fails. | Use the distributed runtime's coordinated recovery procedure. | Restart the processes from a consistent recovery point. |
| Nonfinite values persist or required state is corrupt. | Preserve diagnostic evidence, address the cause, and find an earlier valid state. | Repeatedly reloading the latest file will not resolve the fault. |
| Checkpoint saving failed. | Repair storage access or capacity and keep the earlier complete version. | Exclude partial files from recovery. |

Judge a suspected stall against the normal duration of the current stage. A long validation pass, long input, or save may explain a gap in logs.

A process with a communication failure may be unable to save safely. For an asynchronous failure in the NVIDIA Collective Communications Library (NCCL), PyTorch warns that subsequent device computation can use corrupt data. Abort and rebuild the run through the supported recovery path. [PyTorch distributed communication][pytorch-distributed-communication]

Distinguish OOM from numerical failure. Retrying in place after OOM is valid only if the implementation accounts for partial gradients, consumed data, method state, memory references, and the other processes' positions. Restarting from a complete checkpoint is usually easier to keep consistent otherwise.

One update skipped by dynamic gradient scaling can be normal. Distinguish an expected skip from persistent numerical failure or contamination of parameters or method state.

### 3.2 Select the latest complete, valid, compatible state

Establish eligibility for recovery before choosing the newest version.

Check the following in order.

1. **Completion.** Required files, shards, and metadata are written, and the completion record exists.
2. **Consistency.** The model, optimizer history, method state, and progress represent the same point.
3. **Integrity.** Checksums match and there is no evidence that required state is corrupt.
4. **Compatibility.** Model semantics, parameterization, format, and required dependencies are compatible with the recovery implementation.

This checks the ability to continue training. It does not require rerunning model selection.

When loading fails, distinguish the causes:

- Storage unavailable or not mounted: restore access.
- Incompatible format: use the corresponding environment or a supported conversion.
- A loader rejects serialized objects, for example under `weights_only` in [Section 1.2](save-training-state.md#12-work-back-from-the-next-training-operation-to-the-state-it-requires): verify the source and allow the appropriate trusted types.
- An incomplete latest write: select an earlier complete version.

| Available checkpoint | How to continue | Limitation to record |
|---|---|---|
| Model, optimizer, controls, and method state are complete. | Resume the saved training procedure. | Data and random processes still depend on the available replay support. |
| Core update state is complete, but data or random position is missing. | Preserve optimizer history and define a new data start or random process. | The subsequent trajectory changes. |
| Only weights and required buffers remain. | Start from those weights and reinitialize the missing history. | Original optimization history cannot be recovered. |
| Only averaged weights, an adapter, or an inference export remains. | Identify which computation and parameterization it can reconstruct. | Prediction may be recoverable while the original update path is not. |
| Required shards are missing or the state is corrupt. | Return to an earlier complete, valid version. | Replay work completed after that point. |
| Process memory is gone and no weights can be loaded. | State explicitly that the learned parameters are lost. | Loss, learning rate, and step logs cannot reconstruct them. |

### 3.3 Use the training framework's recovery path and verify its coverage

Prefer the project's supported whole-run recovery mechanism. Restore any custom state outside its coverage separately.

Check what the installed implementation supports.

| Capability | Condition to verify after recovery |
|---|---|
| Whole-run resumption | Optimizer, progress, and controls continue at the intended point. |
| Matching parameters to optimization history | State belongs to the correct parameters and groups. |
| Effects of constructing and loading objects on learning rates | Each group has the correct rate for the next update. |
| Saving and restoring custom objects | Teachers, queues, and loss statistics are present and have not been overwritten. |
| Data and random-state recovery | The next input comes from the intended position. |
| Sharding and parallel layout changes | Participating processes use one recovery point, and the state mapping is supported. |
| Detecting asynchronous completion | The reader cannot select a version still being written. |
| Format and runtime compatibility | Loading or conversion follows a supported path. |

The logical dependencies are:

1. Select the checkpoint and read its configuration, progress, and next operation.
2. Reconstruct compatible model components, fixed assets, and the saved training stage.
3. Establish the trainable parameters and their correspondence to the saved state.
4. Restore framework-managed training state through its supported mechanism.
5. Restore method and control state outside that mechanism.
6. Resume data consumption and random processes as required by the loading implementation.
7. Verify module modes, actual rates, remaining budget, and next operation.
8. Return to normal training and observe whether the intended updates resume.

Use the construction and load order supported by the implementation to satisfy these dependencies.

### 3.4 Restore the model, parameter groups, and optimizer history

#### Restore what the parameters mean and the current training stage

Equal parameter shapes do not establish equivalent meaning. Changes to class order, vocabulary, input processing, weight sharing, or adapter structure can change what the weights compute.

Verify together:

- Model parameters and persistent running statistics.
- The current set of trainable parameters.
- Freezing, unfreezing, and other stage settings.
- Training or fixed operating mode for each module.
- Actual state of task heads, connectors, and any added embeddings.

Loading weights alone does not verify these behaviors.

#### Match optimizer history to the intended parameters

Some optimizers match saved state by parameter group and within-group order without checking parameter names for semantic correspondence. The default PyTorch loader uses that convention. A successful load and matching shapes alone cannot establish the mapping. [Optimizer state dictionary][optimizer-state-dictionary]

| Condition | Action | Purpose |
|---|---|---|
| Parameter set, groups, and mapping are unchanged. | Load the optimizer history. | Continue the original updates. |
| Refactoring changed parameter traversal order. | Reproduce the old mapping or supply an explicit state mapping. | Keep moment estimates with the correct parameters. |
| Modules have different rates or decay. | Restore group membership and settings. | Preserve the intended adaptation rates. |
| Parameters were genuinely added or replaced. | Load state only where correspondence is established. | Let new parameters start their own history. |
| Optimizer state is missing. | Start new optimizer history and describe the continuation. | Weights alone cannot recreate past gradient statistics. |

Keep training progress separate from optimizer age. If weights came from update 4,500 but a new AdamW optimizer has zero moments, giving it an internal step of 4,500 would effectively disable the early bias correction precisely when its moments are starting from zero. With $\beta_1=0.9$ and $\beta_2=0.999$, the magnitude of the first adaptive update can then be roughly

$$
\frac{1-\beta_1}{\sqrt{1-\beta_2}}\approx 3.2
$$

times that of a correctly initialized fresh optimizer, assuming a nonzero gradient and negligible numerical stabilizer. Start the new optimizer's count at zero.

Preserve reliable data progress, training phase, and other intact state. Losing optimizer history need not send the rate back to its original peak. Choose the remaining schedule explicitly, for instance by returning to the current scheduled rate with a short warmup while the new moments accumulate.

### 3.5 Resume scheduling, budget, and stopping decisions

#### Restore the rule, its position, and the actual learning rate

| Available state | Recovery action |
|---|---|
| Optimizer and scheduler state are complete. | Restore both according to the original rule and read the actual rates of every group. |
| Scheduler state is missing but configuration and progress uniquely determine it. | Reconstruct its current position and next advance. |
| The schedule uses validation history. | Restore that history or reconstruct it from reliable logs through the recovery point. |
| Original history cannot be recovered. | Retain trustworthy current settings and explicitly restart the missing control history. |
| A new optimizer was initialized but a scheduler record survives. | Verify the rates the new optimizer will actually use. |

Constructing a scheduler can change optimizer rates. In PyTorch, construct the optimizer and scheduler before restoring the saved states so construction cannot overwrite the restored rates. The PyTorch 2.15 example for AdamW with SequentialLR loads the scheduler state first and the optimizer state second. Use the order documented for the components in the project. Read each `lr` from `optimizer.param_groups` after loading and verify the value the next update will use. [PyTorch AdamW state loading][pytorch-adamw-state-loading]

Retain the original progress unit. Microbatches, attempted updates, successful updates, samples, tokens, and epochs can have different counts. A filename containing `step` does not establish which one it means.

#### Resume early stopping and the best-model record

Usually restore:

- The monitored metric, direction of improvement, and threshold.
- The best value observed so far.
- Patience counters and any cooldown.
- The last completed validation position.
- The record of the best checkpoint that actually exists.

Use the original counting rule. Patience may count validation events rather than epochs.

| Missing or completed state | Continuation and consequence |
|---|---|
| Complete validation history is available. | Rebuild control state through the recovery point using the original rules. |
| Only part of the history survives. | Retain trustworthy values and explicitly restart the missing counters. The stopping time may change. |
| The best historical score survives but its weights do not. | Distinguish the historical score from the best model still available. |
| The saved point already exhausted its budget or triggered stopping. | End under the original rule. Additional training needs a defined extension. |

#### Resume dynamic gradient scaling

Restore the scale and growth history if the original run used dynamic scaling. Reinitializing missing state can change overflows, skipped updates, and subsequent scale adjustments.

Keep a run that never used dynamic scaling in its original configuration unless there is a reason to change it. Record a change of precision as an execution change with possible numerical consequences.

### 3.6 Restore data position and random processes

Recover the position actually consumed by training. A prefetch thread or worker may have read ahead of that boundary.

The number of updates times the current accumulation count may not recover the number of batches consumed. Dynamic batches, filtering, skipped updates, configuration changes, and sequence packing can break that relationship.

| Data organization and saved state | Recovery point | If information is missing |
|---|---|---|
| The loader, sampler, or dataset exposes complete state. | Follow its restoration protocol. | Verify which components it covers. |
| A fixed dataset has a reproducible order and consumed position. | Reconstruct the order and locate unprocessed data. | Augmentation randomness may still differ. |
| Only the epoch is known. | Choose whether to replay part of an epoch or begin a new pass. | Record the resulting repetitions or omissions. |
| Streaming data | Restore source partition, offset, and required worker state. | If replay is impossible, use the agreed new data trajectory. |
| Shuffling through a random buffer | Restore buffer contents, source position, and random state. | The source offset alone cannot determine the next item. |
| Packing multiple records into sequences | Restore unused record fragments and partially built sequences. | Avoid losing or duplicating content at the boundary. |

A stateful loader may provide these capabilities, subject to implementation limits. TorchData's `StatefulDataLoader` can restore state supplied by a dataset or sampler. Some recovery paths require a compatible worker configuration. [Stateful DataLoader tutorial][stateful-dataloader-tutorial]

#### Distinguish a seed from the generator's current state

Setting the original seed usually restarts the random sequence. Restoring the generator state attempts to continue from the saved position.

Account for the sources the project uses:

- Python's `random`, NumPy, and the framework's host generator.
- Generators on each compute device.
- Sampler and data-worker seeds.
- Augmentation randomness.
- Noise generators specific to the learning method.

Restore these states at the correct time. Model initialization, iterator creation, worker startup, and skipping batches can each consume random numbers. For example, constructing a PyTorch data-loader iterator can draw a base seed from the main generator or a supplied generator for worker seeding. Restoring the generator on the wrong side of that operation can change the workers' sequences. [PyTorch data loading][pytorch-data-loading]

For ordinary continuation, first preserve the meaning of the state and the training procedure. Bitwise agreement may be unavailable across devices, parallel layouts, and software versions. Add deterministic execution requirements when the task needs them. [PyTorch reproducibility][pytorch-reproducibility]

### 3.7 Restore state specific to the learning method

Determine what the next computation reads. Different uses of the same named method can require different state.

| Learning procedure | Dependency of the next computation | Consequence if missing |
|---|---|---|
| A model copy supplies teacher targets. | The gradient-updated model, teacher copy, update rule, and counter. | Reinitializing the teacher can change the next targets. |
| An exponential moving average (EMA) or stochastic weight averaging (SWA) is used solely for evaluation or selection. | Averaged weights, count, phase, and averaging rule. | The main model can continue, but the averaging history and subsequent selection change. |
| A historical feature queue is used. | Relevant encoders, stored vectors, write position, and valid range. | Clearing and refilling the queue changes the candidate set. |
| The loss maintains running statistics. | Its persistent state. | Resetting it can directly change targets or loss values. |
| Rank allocation, pruning, or curriculum stage changes dynamically. | Current structure and stage and the statistics needed for the next decision. | Weights alone cannot resume allocation. |
| Pseudo-labels or cluster targets are refreshed by round. | Current target version, scope, refresh progress, and generation inputs. | Regenerating typically starts a new supervision phase. |
| Several networks or optimizers update in alternation. | Each model, optimizer history, update count, and position within the cycle. | A global step cannot replace their separate histories. |
| A hidden state carries across batches. | The state and its corresponding data sequence. | If it is lost, restart at an agreed sequence boundary. |

Momentum Contrast stores past encodings in its queue. In self-distillation with no labels, the DINO loss maintains a running center used to construct teacher targets. Saving only the main network and optimizer can omit quantities needed for the next step. [He et al.][he-et-al] · [Caron et al.][caron-et-al]

Restore history that remains in use. Once dynamic allocation ends and a fixed architecture no longer reads old importance statistics, they may no longer be needed for continuation.

#### Restore the averaged model and the training model separately

The model updated by the optimizer and the averaged model have distinct histories. Loading averaged weights into the training model alongside its original optimizer state changes the starting point of the next update.

Reconstruct the averaging rule too. A weights file can contain the average and its count while omitting the function or external configuration that defines the average. PyTorch `AveragedModel` requires the appropriate averaging function to be supplied when reconstructed. [AveragedModel][averagedmodel]

#### Retain the training parameterization for low-rank adaptation and related methods

Restore:

- Exact base weights and configuration.
- The original adapter parameterization, placement, and weights.
- Any fully trained task heads, connecting modules, or new embeddings.
- Optimizer history for these parameters.
- The current trainable set, including adapters that would be frozen by an inference-mode load.

Adapter files usually omit the full base model. Use the matching dependency. [Parameter-Efficient Fine-Tuning checkpoint format][parameter-efficient-fine-tuning-checkpoint-format]

Merged weights cannot uniquely identify the original low-rank factors or recover their optimizer histories. With only merged weights, start a new optimization phase. If the original factorization survives, prefer its training checkpoint.

### 3.8 Handle changes in device count and parallel layout

For the same training objective, first confirm that the stop can be retried and the latest complete checkpoint contains model, optimizer, schedule, progress and any data or method state needed for the next update. A weights-only file starts a new optimization run. Check that the loader can redistribute sharded state onto the new devices. If any component is missing, identify the progress or behavior that cannot be reproduced before recommending continuation.

Use the same checkpoint version and training position on all participating processes. Redistribute state through a mechanism the runtime supports.

| Change | Recovery action | Limitation |
|---|---|---|
| Restart with the same configuration | Use the recovery path for the original save format. | Restore common state and necessary process-local state. |
| State is sharded with Fully Sharded Data Parallel (FSDP), the Zero Redundancy Optimizer (ZeRO), or a similar system. | Supply the required shards and metadata from one version. | An individual shard generally does not contain the whole training state. |
| The number of data-parallel replicas changes. | Use supported redistribution and reestablish data assignments. | Resharding parameters does not automatically map data or randomness. |
| Model-parallel layout changes. | Verify conversion support for weights, optimizer state, and other state. | Weight-only conversion cannot establish full continuation. |
| Replacement hardware lacks sufficient device memory. | Adjust supported sharding, offloading, or execution settings. | Dropping optimizer history changes the continuation. |

For ordinary data parallelism:

$$
B_{\mathrm{global}}=b\times N_{\mathrm{DP}}\times A
$$

Here $b$ is the number of examples per microbatch on one replica, $N_{\mathrm{DP}}$ is the data-parallel replica count, and $A$ is the number of microbatches accumulated per update.

For example:

- **Fewer replicas.** The original configuration uses $8\times4\times4=128$ examples per update. With half the replicas, keep the microbatch and double accumulation to obtain $8\times2\times8=128$.
- **Less memory per device.** Starting from $8\times2\times8=128$, halve the microbatch and double accumulation to obtain $4\times2\times16=128$.

Both changes preserve the number of examples per update. Local batch-normalization statistics, in-batch contrastive candidates, randomness, and state updated per microbatch may still change. For token-normalized losses, also check whether the accumulated denominator stays the same across the change. [Chapter IX, Section 5.3](../learning/training-objectives-and-stages.md#53-aggregate-losses-according-to-the-unit-of-supervision)

Before committing the remaining budget, verify the next sample or allowed stream change, successful update count, learning rate, loss and parameter movement against the last coherent state. For a full recovery rehearsal, see [verify continuation](#310-verify-continuation-and-rehearse-recovery-before-a-long-run).

### 3.9 Bound automatic retries and preserve a clear record after rollback

Relaunching processes and restoring training state are different operations. An elastic runtime can rebuild a worker group and limit retries, as with `torchrun --max-restarts`. The training program must still restore its own state. [PyTorch elastic launch][pytorch-elastic-launch]

| Behavior after restart | Response | Reason |
|---|---|---|
| New valid updates continue after resources return. | Continue and reset the consecutive-failure counter under its agreed rule. | Recognize a successful recovery. |
| The run starts but repeatedly fails at the same position. | Preserve the error and position and stop repeating the same restart. | Avoid spending resources on a reproducible fault. |
| New infrastructure failures persist. | Enforce the total retry or wait budget. | Bound the cost of failed recovery. |
| Saves continue to fail and unprotected progress grows. | Pause or end the run under the defined policy. | Limit work at risk. |
| Recovery is requested but no usable state exists. | Report what cannot be recovered. | Avoid silently starting a fresh run. |

Keep retries in a launcher or persistent run record that does not roll back with the checkpoint. Reset the budget based on new valid progress rather than a successful load alone.

Retain an interpretable history even when the training position rolls back.

Distinguish:

- The identity of the training run.
- The current execution attempt.
- The progress actually completed on the resumed attempt.

Keep logs from earlier attempts, but distinguish repeated step numbers. Track version and provenance for pseudo-labels, clusters, and other products that reenter training. Detect repeated operations that accumulate results or give their new results explicit versions.

Prevent two live jobs from publishing authoritative checkpoints for one run. Distinguish late completions from the old attempt and new saves from the resumed attempt.

### 3.10 Verify continuation and rehearse recovery before a long run

Use the first normal operations after loading to verify expected behavior.

| Check | What to establish | Problems it can expose |
|---|---|---|
| Parameters and optimizer | Correct parameters belong to each group and update under the intended rule when due. | Accidental freezing, unfreezing, or mismatched state. |
| Learning rates | Verify the values each group actually reads on the next update. | Restarted schedules, construction overwrites, double advancement. |
| Progress | Distinguish data consumed, attempted updates, and successful updates. | Skipped data or shifted budgets. |
| Method state | Teachers, queues, averaging counters, and stage advance at the intended times. | Missing or reinitialized custom state. |
| Data | The next input comes from the intended position. | Repeated or missing data and packing-boundary errors. |
| Continued protection | New complete checkpoints can still be produced. | Recovery that leaves future progress unprotected. |

Some parameters can legitimately stay unchanged on a step because they are frozen, belong to unused branches, receive zero gradient, or participate in a skipped update. The first resumed batch need not have the same loss as the last batch before interruption.

Before the first long run, and after changes to checkpoint format, custom state, data loading, or distributed execution, use a short rehearsal:

| Rehearsal | Expected result |
|---|---|
| Run several real updates, save, resume in a new process, and continue. | The model, populated optimizer history, progress, data, and method state continue correctly. |
| With the same configuration, compare $N+k$ uninterrupted steps against $N$ steps followed by a restart and $k$ more. Compare losses, rates, and sample identifiers for steps $N+1$ through $N+k$. | With matched hardware and deterministic execution, the two traces should agree step by step. Where bitwise reproduction is unnecessary, explain differences within the accepted tolerance. This comparison can expose missing state directly. |
| Terminate a test run before a new save finishes. | Recovery selects the earlier complete version, which the partial write has not overwritten. |
| In a distributed test, simulate a worker exiting. | The runtime coordinates shutdown and recovery, and all processes select the same point. |
| End a test job after an asynchronous save. | The program handles the final success or failure of each required write. |

Ordinary training need not reload and reevaluate every checkpoint. Rehearse the critical paths and monitor ongoing training progress and completed saves during the run.

[optimizer-state-dictionary]: https://docs.pytorch.org/docs/2.15/generated/torch.optim.Optimizer.state_dict.html
[pytorch-distributed-communication]: https://docs.pytorch.org/docs/2.15/distributed.html
[pytorch-adamw-state-loading]: https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html#torch.optim.AdamW.load_state_dict
[stateful-dataloader-tutorial]: https://meta-pytorch.org/data/main/stateful_dataloader_tutorial.html
[pytorch-data-loading]: https://docs.pytorch.org/docs/2.15/data.html#randomness-in-multi-process-data-loading
[pytorch-reproducibility]: https://docs.pytorch.org/docs/2.15/notes/randomness.html
[he-et-al]: https://arxiv.org/abs/1911.05722
[caron-et-al]: https://arxiv.org/abs/2104.14294
[averagedmodel]: https://docs.pytorch.org/docs/2.15/generated/torch.optim.swa_utils.AveragedModel.html
[parameter-efficient-fine-tuning-checkpoint-format]: https://huggingface.co/docs/peft/developer_guides/checkpoint
[pytorch-elastic-launch]: https://docs.pytorch.org/docs/2.15/elastic/run.html
