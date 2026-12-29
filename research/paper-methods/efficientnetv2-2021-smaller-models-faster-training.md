# EfficientNetV2: Smaller Models and Faster Training

A classifier can use more arithmetic per image and still finish a training step sooner. Tan and Le measured the time to update the model on their accelerators, searched for a mix of dense and depthwise convolutions, then spent the early part of training on smaller images with weaker regularization. The architecture and the training schedule can be used separately. For example, applying the progressive recipe to an existing EfficientNet-B4 reduced training time from 20.8 to 9.4 hours while its ImageNet top-1 accuracy rose from 82.9% to 83.1% in Table 12. Whether the architecture saves time on another device depends on its kernels, batch size and input pipeline. [Proceedings paper, §§3–6](https://proceedings.mlr.press/v139/tan21a/tan21a.pdf)

## What changed and what the experiments distinguish

EfficientNet searched for a small network using accuracy and an arithmetic budget, then scaled width, depth and resolution together. Its mobile inverted bottleneck convolution (MBConv) expands the channels, filters each expanded channel separately, then projects back to a narrow output. The training-time cost of that intermediate feature map matters even when its arithmetic cost is low. Earlier work already used a dense spatial convolution in place of the expansion and depthwise filtering. EfficientNetV2 added this fused block to the search, used measured training time in its reward and put more of the extra depth in later, lower-resolution stages. Progressive resizing also predates this paper. Its change here is to vary regularization with resolution during a single training run. The method does not need a difficulty label for each image. [EfficientNet](https://proceedings.mlr.press/v97/tan19a.html) · [Paper, §§2–4, Figure 2 and Table 4](https://proceedings.mlr.press/v139/tan21a/tan21a.pdf#page=3)

| Decision | Direct comparison | What remains open |
| --- | --- | --- |
| Fuse early stages? | Table 3 replaces blocks in EfficientNet-B4. From no fusion to the first three block stages, parameters rise from 19.3 to 20.0 million and reported operations from 4.5 to 7.5 billion. Throughput rises from 262 to 362 images/s per third-generation tensor processing unit (TPUv3) core and from 155 to 216 per V100 graphics processing unit. Top-1 rises from 82.8% to 83.1%. | Full fusion reaches 132 million parameters and 81.7%. Its 254/206 images/s are below early fusion on both devices. Relative to **no fusion**, full fusion is slower on TPU and faster on V100. Accelerator utilization is the authors' explanation. The table did not isolate memory traffic, kernel launch cost or optimization. |
| Search for a new backbone? | With the same progressive training in Table 10, V1-B7 and V2-M score 85.0% and 85.1%. Training takes 54 and 13 hours. Reported inference times are 170 and 57 ms. Figure 3 separately compares training step times at fixed training resolution per model, 32 images per TPUv3 core, without progressive learning. | This supports the combined architecture choices. It cannot assign the difference to fusion alone. Original B7 took 139 hours in Table 7, a different recipe. |
| Regularize each size differently? | Table 5 tests one sampled model, three runs per cell. At 128 pixels, RandAugment magnitude 5 scores 78.3% vs 77.7% at 15. At 300 pixels, the same settings score 82.5% and 83.2%. Table 13 holds the resizing scheme and varies regularization. Progressive resizing goes from 84.3% to 85.1%, random resizing from 83.5% to 84.2%, each averaged over three runs. | The crossover is consistent with small crops losing useful detail under strong augmentation. It does not prove an intrinsic capacity law. The model's parameter count stays constant. Figure 6 shows a faster initial rise under the adaptive recipe, but cannot separate the effects of the three regularizers. |

Table 2 also changes the feasible batch size. At 512 pixels B6 runs at 42 images/s per TPUv3 core with batch 32 and exhausts memory at 128. At 380 pixels it reaches 76 with batch 32 and 93 with batch 128. The fixed-batch and enlarged-batch comparisons answer different questions. Table 7's inference measurements use 16-bit floating point on a V100 at batch 16 in the same image-model library. Its training hours are normalized to 32 TPU cores. Table 11 measures inference throughput at batch 128. Figure 1 and Figure 5 mix models pretrained on ImageNet21k with models trained on ImageNet-1k alone and label them accordingly. [Tables 2, 3, 7, 10–13 and Figures 1, 3, 5–6](https://proceedings.mlr.press/v139/tan21a/tan21a.pdf)

## Build a classifier from the searched stages

In Figure 2, follow the lower input up the expansion, filter, gate and projection to the addition. The side arrow carries the original input. In the fused branch one dense spatial kernel performs expansion and spatial filtering together. The diagram illustrates expansion by four with a compatible shortcut and squeeze-and-excitation (SE). Table 4 determines which stages really contain a gate. The three fused stages of the small model have none.

**Block inputs.** An image batch uses channels last. A feature map has shape $[B,H,W,C]$. A block has output width $O$, integer expansion $e$, kernel side $k$, stride $s$, and optional SE ratio $q$. A stride-$s$ convolution uses TensorFlow-style SAME padding, producing $H'=\lceil H/s\rceil$, $W'=\lceil W/s\rceil$. Kernels belong to the named layer and block instance. A dense convolution mixes all input channels. A depthwise convolution applies one kernel per input channel, with multiplier one. Ordinary block convolutions have no bias. Batch normalization (BN) has separate learned scale and offset at each site. Training uses per-channel moments over batch and space and updates moving moments. Evaluation uses saved moments. The sigmoid linear unit is $a(x)=x\,\mathrm{sigmoid}(x)$. The survival probability $p$ lies in $(0,1]$.

```text
block(X, kind, O, e, k, s, q, p, training):
    C = channels(X)
    E = e * C
    Z = X
    if kind == "MB":
        if e != 1:
            Z = a(BN(expand1x1(Z, E), training))
        Z = a(BN(depthwise(Z, k, stride=s), training))
    else if e != 1:                        # fused expansion
        Z = a(BN(dense_spatial(Z, k, E, stride=s), training))

    if q > 0:
        R = max(1, floor(q * C))
        u = mean(Z, axes=[height, width], keep_axes=true)
        gate = sigmoid(affine1x1(a(affine1x1(u, R)), E))
        Z = Z * gate                        # one gate per image and channel

    if kind == "fused" and e == 1:
        Z = a(BN(dense_spatial(Z, k, O, stride=s), training))
    else:
        Z = BN(project1x1(Z, O), training)  # linear output after BN

    if s == 1 and C == O:
        if training:
            keep = Bernoulli(p, shape=[batch(X), 1, 1, 1])
            Z = Z * keep / p
        Z = Z + X
    return Z
```

**Classifier inputs.** The small model's six tuples give (kind, expansion, kernel side, output channels, first stride, number of blocks, SE ratio) in execution order. Medium and large models supply their own tuples and stem widths. The classifier has $K$ target classes. Dropout multiplies each pooled feature by an independent Bernoulli mask and divides by its keep probability during training. The default head width is 1,280. Every repeated block owns new weights. The zero-based block index counts blocks across all stages. Set base survival to 0.8 for the published ImageNet setting.

```text
small = [("fused",1,3,24,1,2,0), ("fused",4,3,48,2,4,0), ("fused",4,3,64,2,4,0),
         ("MB",4,3,128,2,6,.25), ("MB",6,3,160,1,9,.25), ("MB",6,3,256,2,15,.25)]

classifier(net, X, dropout, base_survival, training):
    Z = a(net.stem.BN(net.stem.conv3x3(X, stride=2), training))
    n = len(net.blocks)                    # one distinct layer per repeat
    index = 0
    for (kind, e, k, O, first_stride, repeats, q) in net.stages:
        for j = 0,...,repeats-1:
            s = first_stride if j == 0 else 1
            p = 1 - (1 - base_survival) * index / n
            Z = net.blocks[index].block(Z, kind, O, e, k, s, q, p, training)
            index = index + 1
    Z = a(net.neck.BN(net.neck.conv1x1(Z,1280), training))
    v = mean(Z, axes=[height,width])
    if training and dropout > 0:
        v = v * Bernoulli(1-dropout, shape=shape(v)) / (1-dropout)
    W, b = net.head.W, net.head.b
    return v @ W + b                        # [B,K] unnormalized class scores
```

Building the small network allocates the stem with 24 output channels, one independent block per repeat, and one head. The small model's blocks use kernel side three. The same classifier passes the selected kernel to every repeat if a candidate specifies side five. With a 128-pixel crop, the stem emits $64\times64\times24$. The first fused stage preserves that shape twice. The next stage starts with a stride-two dense $3\times3$ kernel producing $32\times32\times96$. Its linear projection gives 48 channels. Its other three blocks use stride one and input width 48, each expanding to 192. A stride-one block that changes channels still has no shortcut, as at the start of stage 5. The first MBConv in stage 4 receives 64 channels, expands to 256 and reduces the gate to 16, then gates all 256 channels before projecting to 128. The last map at training size 128 is $4\times4\times256$. With a 384-pixel image it is $12\times12\times256$. Both pool to the same head interface.

The convolution initializer samples a zero-mean normal with standard deviation $\sqrt{2/(k_h k_w d_{\mathrm{last}})}$. The release reads the last stored kernel dimension. It equals output width for a dense kernel and the multiplier (one here) for a depthwise kernel. Each SE affine has a bias. Its sigmoid is differentiable through the pooled map and the multiply. The final classifier samples independent uniform weights on $[-1/\sqrt K,1/\sqrt K]$ and starts its default bias at zero. BN normally starts its scale at one and offset at zero. A kept shortcut block sends a gradient through the identity as well as through the transformed branch. A dropped example still passes its identity gradient. The already-computed BN moments include its input, and shared batch statistics can couple examples during training. Neither masks nor stage settings are learned. [Author code, convolution and dense initializers, SE, the two block classes and model call](https://github.com/google/automl/blob/a6bb1ff457399e7360dcc39d7e855fc0e51f5da1/efficientnetv2/effnetv2_model.py) · [Stochastic depth and BN settings](https://github.com/google/automl/blob/a6bb1ff457399e7360dcc39d7e855fc0e51f5da1/efficientnetv2/utils.py)

**Arithmetic and storage.** For $e>1$, count one multiply-accumulate per kernel coefficient per output position. Per image, excluding the gate, normalization, nonlinearities and additions, MBConv costs $HWCE+H'W'(k^2 E+EO)$, and fused costs $H'W'(k^2 CE+EO)$. Kernel parameter counts are $CE+k^2E+EO$ and $k^2 CE+EO$. At $e=1$, the fused block has only $k^2CO$ kernel weights. The unfused path drops its expansion and retains depthwise and projection weights $k^2C+CO$. A gate adds $2ER+R+E$ weights and biases, two channel transforms per image plus spatial pooling and gating. For the first stage-2 block above, fusion takes 25,344 kernel weights versus 7,776 without SE on the unfused alternative. An unfused expansion materializes a $64\times64\times96$ map before its downsampling filter. Fused expansion emits $32\times32\times96$ immediately. Bytes during backpropagation depend on which activations the implementation saves. A full training update also runs backward kernels, gradients, BN updates, optimizer slots and weight averaging. Inference has no backward pass. Measure actual memory and synchronized wall time for both paths on the target device.

## Rank architecture candidates with training time

The paper chooses one operator, kernel size, repeat count and expansion per stage, keeps backbone channel widths during search, and omits pooling and skip operators from its search menu. A block can still have its ordinary residual addition. It samples up to 1,000 models around B4 scale and trains each about ten epochs with smaller images. A 25,000-image holdout from the training set provides the proxy accuracy. The authors also used minival for early stopping, without publishing a per-job stopping rule. The 50,000-image ImageNet validation set is separate. Our illustrative probe uses a fixed, declared budget. Its validation accuracy can differ from the accuracy at a chosen stopping checkpoint. The exponents in $A S^{-0.07}P^{-0.05}$ are empirical trade-offs. Use a common time reference and parameter unit. Any positive common divisor of $P$ leaves the ranking unchanged. [Paper, §§3.3 and 5.1](https://proceedings.mlr.press/v139/tan21a/tan21a.pdf#page=4)

**Search inputs.** Take a finite stream of stage plans from the paper's space (MB or fused, kernel side 3 or 5, expansion 1, 4 or 6, permitted repeats), common positive reference step time and parameter count, and a fixed probe training and evaluation protocol. The sampler, repeat ranges, exact probe recipe, exact timing window and tie policy are not fully specified. This pseudocode shows the ranking given those choices. Each probe measurement is an independent model trained from initialization on the probe train split. Time covers a complete synchronized optimizer step on the prescribed device, batch, precision and resolution. The chosen probe trainer performs the agreed fixed-size update and measures a positive number of synchronized steps. Its evaluation model is the explicitly chosen raw or averaged probe checkpoint under that same protocol for every plan. Its held-out score is the fraction of correct predictions on the same nonempty minival split with consistent identifiers and class names. The architecture is the output of selection. Probe weights are discarded.

```text
choose(probe_records_in_sample_order, time_reference, parameter_reference):
    best = none
    for (plan, accuracy, step_time, params) in probe_records_in_sample_order:
        if not all_finite(accuracy, step_time, params): continue
        if step_time <= 0 or params <= 0 or accuracy < 0 or accuracy > 1: continue
        S = step_time / time_reference
        P = params / parameter_reference
        reward = accuracy * S ** (-0.07) * P ** (-0.05)
        if best is none or reward > best.reward:       # first on a tie
            best = (plan, reward)
    if best is none: return no_candidate
    return best.plan
records = []
for plan in sampled_plans:                  # distinct probe weights for every draw
    probe = initialize_classifier(plan, class_order)
    run_prescribed_probe_updates(probe, probe_train_split, fixed_probe_protocol)
    # During the protocol, synchronize before/after the specified timed update window.
    step_time = elapsed_timed_seconds(probe) / number_of_timed_updates(probe)
    rows = predict_or_score(probe.evaluation_model, minival, probe_eval_side, "ordinary")
    accuracy = count(pred == minival_label[id] for id,pred in rows) / len(rows)
    records.append((plan, accuracy, step_time, count_trainable_scalars(probe)))
winner = choose(records, time_reference, parameter_reference)
if winner == no_candidate: return no_candidate
state = fresh_training_state(initialize_classifier(winner, class_order))
state = progressive(state, N, M, start, end, K, training_data, "estimator")
return predict_or_score(averaged_model(state), heldout, eval_side, "ordinary")
```

Selection does not differentiate through a plan or transfer its optimizer. A candidate scoring 80% with both normalized costs one earns 0.800. A candidate scoring 79%, taking three quarters of the step time and having 10% more parameters, earns about 0.8022 and wins. Counting operations in place of timing can reverse this decision. Neither this toy reward nor ten epochs establishes the eventual winner at 350 epochs. The authors scaled the searched small model by adding more depth in later stages and limited S/M/L evaluation images to at most 480 pixels. Medium and large released plans contain a further late stride-one stage. Their trained weights and repeats cannot be recovered by multiplying every small-stage count by one constant. [Released stage lists and size configurations](https://github.com/google/automl/blob/a6bb1ff457399e7360dcc39d7e855fc0e51f5da1/efficientnetv2/effnetv2_configs.py)

## Train one model through all image sizes

Figure 4 depicts the same task early and late. A small panda image at epoch one gives way to larger and more heavily augmented images. Algorithm 1 specifies the stage endpoints. The image, label and classifier must use the same stage's settings. A resize changes which details survive. RandAugment transforms each image, mixup combines two examples and their targets, and dropout acts on the pooled features before the classifier. These are different interventions.

| Paper model | Square training sides | RandAugment magnitude | Mixup beta shape | Head dropout | Released evaluation side |
| --- | --- | --- | --- | --- | --- |
| Small | 128 to 300 | 5 to 15 | 0 throughout | 0.1 to 0.3 | 384 |
| Medium | 128 to 380 | 5 to 20 | 0 to 0.2 | 0.1 to 0.4 | 480 |
| Large | 128 to 380 | 5 to 25 | 0 to 0.4 | 0.1 to 0.5 | 480 |

**Batch inputs.** The following is a single-label ImageNet-1k training path. Take original red-green-blue image pixels in $[0,255]$ and ground-truth class identifiers, convert the release's one-based encoded labels to zero-based class indices, then one-hot encode them. A native zero-based dataset needs no subtraction. A portable implementation supplies the RandAugment operator library with its magnitude-to-argument mappings. In the pinned release the ordinary V2 pipeline uses random distorted crop, bilinear resize, random horizontal flip, two independently selected RandAugment transforms with the shared magnitude on clipped 8-bit pixels, then normalization. The mixup-only path below adopts the authors' row pairing, sample distribution and per-example weighting. Its input arrays remain available until every output row has been formed. The pinned RandAugment lookup uses 16 operations and two draws with replacement. Rotation has a randomly chosen sign and an absolute angle of three times the supplied magnitude in degrees. Histogram equalization ignores magnitude. The magnitude is passed unchanged. No CutMix is assumed for the paper reconstruction. The scalar $\alpha$ controls the beta distribution, while the sampled weight determines an image and its target.

```text
training_batch(records, side, magnitude, alpha, K):
    for row, record in enumerate(records):
        i = decode_class_index(record.label, record.encoding)
        require 0 <= i < K
        crop = resize(random_distorted_crop(decode_RGB(record.image)), side, side)
        img = uint8(clip(random_horizontal_flip(crop), 0, 255))
        for t in [1,2]:
            op = uniform_choice(release_RandAugment_operations)
            img = op(img, magnitude_to_arguments(op, magnitude))
        X[row] = (float(img) - 128) / 128
        Y[row] = one_hot(i, K)
    if alpha == 0: return X, Y
    for row = 0,...,len(records)-1:
        other = len(records) - 1 - row
        z = Beta(alpha, alpha)
        w = max(z, 1-z)
        Xm[row] = w * X[row] + (1-w) * X[other]
        Ym[row] = w * Y[row] + (1-w) * Y[other]
    return Xm, Ym
```

**Schedule and update inputs.** Choose total successful updates $N$ and stages $1\le M\le N$, and endpoint vectors (pixel side, RandAugment magnitude, mixup alpha, dropout rate). Use a positive batch size, valid input sides, nonnegative mixup and supported magnitudes, and dropout below one. The paper gives four equal stages for divisible budgets. Here integer boundaries use floor and image sides round to nearest integer (halves up). For one stage use the final settings. Restored state has the same architecture, class order, optimizer and budget. It holds the completed update count, raw parameters, BN moments, optimizer slots and the exponential moving average (EMA). Exact stochastic replay additionally requires the input and random generator states. The root mean square propagation (RMSProp) optimizer updates parameters using a running squared-gradient estimate and momentum. Here the ImageNet implementation uses the TensorFlow v1 optimizer with decay and momentum 0.9 and epsilon 0.001. Loss is averaged over the full batch or equivalently over replicas weighted by example counts. The release excludes bias, BN scale and offset from its weight penalty. From scratch, initialize BN moving mean to zero and moving variance to one. Start its affine scale at one and offset at zero. Use freshly initialized optimizer slots. Penalized weights belong to this training model. The reconstruction uses release-style label smoothing $\epsilon=0.1$ and offers the paper's nominal EMA decay or the Estimator's update-count-adjusted one explicitly.

```text
progressive(state, N, M, start, end, K, data, ema_policy):
    for i = 0,...,M-1:
        stop = floor((i+1)*N/M)
        if state.step >= stop: continue
        f = 1 if M == 1 else i/(M-1)
        side, mag, alpha, drop = start + f*(end-start)
        side = floor(side + 0.5)
        while state.step < stop:
            X, Y = training_batch(next_full_batch(data), side, mag, alpha, K)
            targets = (1-epsilon)*Y + epsilon/K
            logits = classifier(state.net, X, drop, 0.8, training=true)
            trainable_weights = state.net.trainable   # includes class head and BN affine
            loss = -sum(targets * log_softmax(float32(logits), axis=class))/rows(X)
            loss += weight_decay * sum(squared_norm(w)/2 for w in penalized_weights)
            gradients = differentiate(loss, trainable_weights)
            # BN moving moments from this training forward are updated before the step.
            RMSProp_update(trainable_weights, state.slots, gradients, lr(state.step))
            state.step += 1
            d = nominal_decay
            if ema_policy == "estimator": d = min(d, (1+state.step)/(10+state.step))
            for v in state.net.trainable_and_BN_moving_moments:
                state.average[name(v)] = d*state.average[name(v)] + (1-d)*v
    return state
```

Initialize average shadows under stable variable names to the respective initial values, use the same optimizer slots and global learning-rate clock across stage boundaries, and save a completed update as one checkpoint for resumption. The example assumes finite successful updates. If a run fails halfway through an update, restore its last complete checkpoint before consuming further data. The source preserves weights across stages. A new architecture with a different number of trainable channels would need a different transfer procedure. [Paper, Algorithm 1 and Table 6](https://proceedings.mlr.press/v139/tan21a/tan21a.pdf#page=5) · [Estimator loss, updates, EMA and stages](https://github.com/google/automl/blob/a6bb1ff457399e7360dcc39d7e855fc0e51f5da1/efficientnetv2/main.py) · [Release mixup and label parsing](https://github.com/google/automl/blob/a6bb1ff457399e7360dcc39d7e855fc0e51f5da1/efficientnetv2/datasets.py) · [RandAugment selection and transformations](https://github.com/google/automl/blob/a6bb1ff457399e7360dcc39d7e855fc0e51f5da1/efficientnetv2/autoaugment.py#L663)

For $N=10$, $M=4$ and the medium settings, the four half-open update ranges are $[0,2)$, $[2,5)$, $[5,7)$ and $[7,10)$. The sides are 128, 212, 296 and 380. A checkpoint with five completed updates next uses side 296, magnitude 15, $\alpha=0.1333\ldots$ and dropout 0.3 on update number six. Suppose the two real classes are dog and car, the first example's draw is 0.2, and its normalized channel value is 0.5 (raw value 192) versus 0 (raw value 128) for its partner. The output is 0.4 and its target is $(0.8,0.2)$ before smoothing. With two classes and 0.1 smoothing this becomes $(0.77,0.23)$. At tied logits the gradient for that row before batch averaging is $(-0.27,0.27)$. This directs the model toward dog in proportion to its contribution. Independently redrawing the label coefficient changes that gradient without changing the image.

The paper's ImageNet-1k runs used 350 epochs, a batch of 4,096, RMSProp, weight decay $10^{-5}$, BN momentum 0.99, and EMA decay 0.9999. The learning rate warmed up from zero to 0.256 and decayed by 0.97 per 2.4 epochs. In the pinned Estimator, the base rate scales as $0.016B/256$, its five-epoch warmup uses the global step, and the staircase decay also indexes the global step. Its base BN default is 0.9. With newly initialized zero momentum, the first step at learning rate zero can update moments and optimizer slots before parameters begin changing. Keeping batch size fixed across sizes preserves the number of updates per epoch. Increasing it requires an explicit choice about update budget and learning rate. [Paper, §5.1](https://proceedings.mlr.press/v139/tan21a/tan21a.pdf#page=6) · [Training defaults](https://github.com/google/automl/blob/a6bb1ff457399e7360dcc39d7e855fc0e51f5da1/efficientnetv2/hparams.py) · [Optimizer and learning-rate code](https://github.com/google/automl/blob/a6bb1ff457399e7360dcc39d7e855fc0e51f5da1/efficientnetv2/utils.py)

**Paper and released trainer differ.** The pinned small model specifies training side 300, dropout 0.2, RandAugment 10 and mixup zero. Medium specifies 384, 0.3, 15 and 0.2. Large specifies 384, 0.4, 20 and 0.5. Both released stage loops in training mode interpolate **image size** with $(i+1)/M$ and truncate, starting above the configured base. For small at base 128 they use 171, 214, 257 and 300. Data regularization uses endpoint-inclusive lists for RandAugment, mixup and CutMix. Neither loop applies a stage-specific head dropout. With both mixing methods enabled the data pipeline splits the batch, mixes the first half by mixup and the second with CutMix. The TensorFlow 2 training-and-evaluation mode runs a fixed-size fit. For the code path that explicitly averages weights and BN moving statistics and restores them for evaluation, use the Estimator in this revision. These files describe public implementations, not a recovered log of the paper's experiments. [Estimator](https://github.com/google/automl/blob/a6bb1ff457399e7360dcc39d7e855fc0e51f5da1/efficientnetv2/main.py) · [TensorFlow 2 entry points](https://github.com/google/automl/blob/a6bb1ff457399e7360dcc39d7e855fc0e51f5da1/efficientnetv2/main_tf2.py) · [Model settings](https://github.com/google/automl/blob/a6bb1ff457399e7360dcc39d7e855fc0e51f5da1/efficientnetv2/effnetv2_configs.py)

## Predict, fine-tune and decide whether to keep the change

**Inference inputs.** Use the chosen checkpoint and its architecture, head, class order, evaluation size and preprocessing. For the Estimator path install EMA trainable variables and EMA BN moving moments together in a separate evaluation model. For a distributed pretrained artifact use its declared inference variables directly. The ordinary released S/M/L evaluation sizes (384/480/480) exceed 320, so the ordinary preprocessing directly resizes decoded images to squares before normalization. The pinned fine-tuning preprocessor instead normalizes pixels as $(x/255-0.5)/0.5$ and directly resizes. Drop masks are disabled and BN reads its stored statistics. The portable top-1 rule chooses the lowest class index on ties. One target is available per labeled ImageNet-1k evaluation image. Preserve input order or carry identifiers when forming batches.

```text
averaged_model(state):
    model = independent_copy(state.net)         # keep live training state intact
    for v in model.trainable_and_BN_moving_moments:
        v.assign(state.average[name(v)])
    return model

predict_or_score(model, records, side, preprocessing_mode):
    rows = []
    for batch in batches(records):
        X = []
        for encoded in batch.images:
            img = decode_RGB(encoded)
            if preprocessing_mode == "finetune":
                img = resize((float(img)/255 - 0.5)/0.5, side, side)
            else:
                if side < 320:
                    length = floor(side/(side+32)*min(height(img),width(img)))
                    img = center_crop_square(img,length)
                img = (resize(img, side, side) - 128)/128
            X.append(img)
        X = stack(X)
        scores = classifier(model, X, dropout=0, base_survival=0.8, training=false)
        for i in rows_of(scores):
            yhat = first_argmax(scores[i])
            append rows, (batch.ids[i], model.class_order[yhat])
    return rows

evaluation_model = averaged_model(completed_training_state)   # Estimator evaluation
predictions = predict_or_score(evaluation_model, heldout_records, eval_side, eval_preprocessing)
if ground_truth_available and len(predictions) > 0:
    top1 = count(label == ground_truth[id] for (id,label) in predictions)/len(predictions)
```

For the original small model, a final 300-pixel training crop and a 384-pixel evaluation image use identical parameter shapes. At evaluation there is no random training augmentation, example mixing or post-training layer tuning just for the larger image. A single image without a label still produces a class. Table 7 reports 83.9% for S, 85.1% for M and 85.7% for L trained on ImageNet-1k. The figure and tables use different rounded parameter counts for some variants. Keep each number with its comparison. [Paper, §5.1 and Table 7](https://proceedings.mlr.press/v139/tan21a/tan21a.pdf#page=7) · [Evaluation preprocessing](https://github.com/google/automl/blob/a6bb1ff457399e7360dcc39d7e855fc0e51f5da1/efficientnetv2/preprocessing.py) · [Prediction loop](https://github.com/google/automl/blob/a6bb1ff457399e7360dcc39d7e855fc0e51f5da1/efficientnetv2/infer.py)

**Transfer inputs.** A pretrained classifier and a labeled target image task with known ordered classes are available. To fine-tune the same architecture, reuse all backbone weights and matching BN scale, offset and moving moments. Copy from one declared inference state, including EMA moments if using an EMA checkpoint. Replace the head whenever label meaning or order differs, even if widths match. The example opens all trainable layers, uses fresh optimizer state, and reuses the paper's short downstream schedule. A uniform dense initializer with nonzero weights lets gradients reach the backbone on the first backward pass. In this portable training loop, an update at a nonzero learning rate can move any trainable parameter with a nonzero gradient.

```text
adapt(pretrained_model, target_classes, labeled_train, target_eval, target_side,
      target_dropout, target_survival):
    net = initialize_classifier(pretrained_model.plan, target_classes)
    for v in net.backbone_weights_and_BN_moments:     # stem, blocks, SE and neck
        src = pretrained_model.inference_state[name(v)]
        require same_role_layout_and_shape(v, src)
        v.assign(src)
    K = len(target_classes)
    net.head.W = uniform(-1/sqrt(K), 1/sqrt(K), shape=[1280,K])
    net.head.b = zeros(K)
    slots = fresh_RMSProp_slots(net.trainable)
    for t = 0,...,9999:
        records = next_full_batch(labeled_train, 512)
        X, Y = [], []
        for record in records:
            image = (float(decode_RGB(record.image))/255 - 0.5)/0.5
            image = random_horizontal_flip(resize(image, target_side, target_side))
            y, x = random_pixel_center(image)
            r = floor(target_side/4)
            region = intersection([y-r,y+r) x [x-r,x+r), image_bounds)
            image[region] = uniform(0,1, shape=shape(image[region]))
            X.append(image)
            Y.append(one_hot(index_of(record.label, target_classes), K))
        logits = classifier(net, stack(X), target_dropout, target_survival, training=true)
        loss = mean_cross_entropy_with_logits(stack(Y), logits)
        lr = 0.001 * (1 + cos(pi*t/10000))/2
        RMSProp_update(net.trainable, slots, differentiate(loss,net.trainable), lr)
    return predict_or_score(net, target_eval, target_side, "finetune")
```

The target dataset supplies class labels. The caller selects target dropout, survival probability and evaluation side for the checkpoint and task. The portable loop uses unsmoothed one-hot labels and evaluates the final raw fine-tuned weights with their own BN statistics. Section 5.3 specifies batch 512, 10,000 steps, initial rate 0.001 with cosine decay, simple cutout and weight decay disabled. It does not specify every target regularizer or checkpoint averaging convention. For a concrete first comparison following the released fine-tuning preset, use near-zero dropout and survival 0.8 in both trained arms. The release's preset also gives a constant post-warmup rate, one warmup epoch, weight decay $10^{-5}$, label smoothing 0.1 and EMA decay 0.9996, so these choices should be named when comparing to the paper. Check the target preprocessor against the actual checkpoint. For 100-way CIFAR-100, the head changes from $1280\times1000$ to $1280\times100$. V2-L pretrained on ImageNet-1k achieved $92.3\%\pm0.13$ on CIFAR-100 across five runs in Table 8. At conversion the backbone's pooled features agree under the **same** preprocessing and evaluation mode. For a two-class example, let the first pooled feature equal one and all others equal zero. With fresh head weights $[0.4,-0.2]$ on that first feature and zero biases, its logits are $(0.4,-0.2)$ before any target update. The backbone receives the softmax error vector projected through the new head matrix. An all-zero new head would block this task gradient until a head update. New head logits have no such correspondence. After fine-tuning even retained layers can change. [Paper, §5.3 and Tables 8–9](https://proceedings.mlr.press/v139/tan21a/tan21a.pdf#page=8) · [Release fine-tuning presets](https://github.com/google/automl/blob/a6bb1ff457399e7360dcc39d7e855fc0e51f5da1/efficientnetv2/datasets.py) · [Checkpoint restoration](https://github.com/google/automl/blob/a6bb1ff457399e7360dcc39d7e855fc0e51f5da1/efficientnetv2/utils.py)

The paper's **ImageNet21k** route changes the supervision. For a nonempty set of $m$ positive labels, place $1/m$ on each indicated class and train with softmax cross-entropy. Reject or separately handle an unlabeled image before dividing by $m$. Two positive labels produce $(0.5,0.5)$ at those positions. This expresses competition for a unit mass and does not give independent probabilities of each label's presence. The paper describes 21,841 classes, a 100,000-image random holdout, 30 or 60 epochs with cosine decay and 15 epochs of ImageNet-1k fine-tuning. L(21k) reaches 86.8% and XL(21k) 87.3% in Table 7. The release's 21k input schema has 21,843 slots. Its README also records later sigmoid-loss checkpoints. Verify vocabulary and loss against the actual artifact before transferring a head or interpreting scores. [Paper, §5.2](https://proceedings.mlr.press/v139/tan21a/tan21a.pdf#page=6) · [Released data schema](https://github.com/google/automl/blob/a6bb1ff457399e7360dcc39d7e855fc0e51f5da1/efficientnetv2/datasets.py) · [Release history](https://github.com/google/automl/blob/a6bb1ff457399e7360dcc39d7e855fc0e51f5da1/efficientnetv2/README.md)

**Multi-label training inputs.** Each record supplies a set of distinct positive class IDs and one preprocessed image. Use the class map of the actual dataset and checkpoint. The paper's 21k target is normalized per original image. This example uses unmixed images, consistent with the pinned 21k preset. It computes a loss for the trainer to differentiate. The caller can replace the 21k head with a fresh 1k head before fine-tuning against single-label images.

```text
loss21k(net, images, sets_of_ids, K, drop, survival):
    require len(images) == len(sets_of_ids) > 0
    Y = zeros(len(images), K)
    for row, ids in enumerate(sets_of_ids):
        ids = unique(ids)
        require len(ids) > 0 and every_id_in_range(ids, 0, K-1)
        for c in ids: Y[row,c] = 1/len(ids)
    logits = classifier(net, images, drop, survival, training=true)
    return -sum(Y * log_softmax(float32(logits), axis=class))/len(images)

# Within each pretraining update, after preparing the original images and labels:
loss = loss21k(net, images, positive_class_ids, num_source_classes, drop, survival)
RMSProp_update(net.trainable, slots, differentiate(loss, net.trainable), current_rate)
```

At tied logits for three classes, the target $(0.5,0,0.5)$ gives a per-example logit gradient $(-1/6,1/3,-1/6)$. This loss updates the backbone as well as the 21k head. In the subsequent 1k fine-tune, transfer the backbone and use a new classifier and independent optimizer. The 15-epoch 1k schedule belongs to the 21k experiment. The 10,000-update downstream schedule above belongs to Table 8.

**Which change deserves a trial?** If large early crops dominate the budget, try the schedule on the current backbone first. Compare fixed resolution, progressive resolution with fixed regularization, then progressive resolution with matched stage regularization at the same number of updates. Score all three at one evaluation resolution and record elapsed time, memory and per-class misses. If a class depends on a tiny mark, inspect downsampled positive images alongside their labels. A crop that erases that mark cannot teach it. Raise the minimum size or retain a fixed size and repeat the comparison. For a task that returns a pixel mask, this image-level head and mixed class target discard localization. Qualifying it for segmentation requires a spatial decoder and geometrically aligned mask transforms.

If a device spends most of an update in early depthwise blocks, test the early fused plan with the same input pipeline, optimizer and batch. Measure warmed-up forward and complete update times separately and report compilation or data stalls in end-to-end training time. An existing nonlinear MBConv generally cannot be converted exactly into one fused kernel. Its intervening BN, activation and content-dependent gate can change the function. Keep an existing checkpoint when testing only the schedule. To test a new architecture, initialize the changed blocks and their moments afresh, and train matched architecture baselines from scratch or declare and match the pretrained state on each side. Same spatial shape provides no evidence of weight or function equivalence. Distinguish the immediate feature check from same-recipe training, then allow both models the same retuning budget for peak rate, warmup and duration if their optimization differs. Reject the extra complexity if target predictions or measured update time fail the task's own acceptance criteria. Search itself can consume roughly 1,000 short training runs, besides the selected model's training and evaluation. Using the released architecture avoids that search cost.

## Sources and review boundary

The supplied 11-page International Conference on Machine Learning paper is the reference for reported experiments. The pinned Google AutoML code dates from January 2023. It includes public changes after the initial May 2021 release. The exact candidate stream, proxy settings, experimental job overrides and sampling states were unavailable. The numeric traces above are analytical illustrations. No model was trained, no checkpoint was run and no timing was reproduced for this report. Source inspection
