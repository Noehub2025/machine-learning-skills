# Demystify Mamba in Vision: A Linear Attention Perspective

For an image whose full grid is available, Han et al. preserve the gated, locally filtered branch of a Mamba block, replace its sequential state update with global multi-head linear attention, and add three kinds of position information. Each site can immediately read the entire image. The resulting **Mamba-Inspired Linear Attention (MILA)** model reached 83.5% ImageNet-1K top-1 accuracy at 25 million parameters in its tiny configuration. The authors' code calls the same family Mamba-Like Linear Attention (MLLA). A causal predictor cannot use this mixer unchanged. The paper studies independent interventions on a vision baseline. Its accuracy and speed comparisons do not isolate the reason for every gain. [Conference paper, §§4–5 and Appendix A–C](https://proceedings.neurips.cc/paper_files/paper/2024/file/e618724ac897c6cf3fbfb273f8695d67-Paper-Conference.pdf) · [Author release and naming history](https://github.com/LeapLabTHU/MLLA/tree/66b6d297e5c93ef3f8821570daf41b71b6f7782f)

## What the state-space analogy buys

In single-head causal linear attention, each input writes a key–value outer product into a prefix sum. A query reads this memory and divides by its dot product with the prefix sum of keys. A selective state space model (SSM) also writes a matrix into memory. Its input-dependent decay scales each previous state entry before the write, its step size scales the new values, its read lacks the denominator, and a learned channelwise shortcut adds the current input. The shared write and read structure makes these differences visible. Conventional linear attention also allows separate memories for multiple heads. The sixth difference in the paper is outside the memory itself: Mamba filters its projected input locally and gates its output. [Han et al., Figs. 1–3, eqs. 2–4 and 8–12](https://proceedings.neurips.cc/paper_files/paper/2024/file/e618724ac897c6cf3fbfb273f8695d67-Paper-Conference.pdf) · [Katharopoulos et al., §3.2–3.3](https://proceedings.mlr.press/v119/katharopoulos20a/katharopoulos20a.pdf) · [Gu and Dao, §3.2–3.4](https://arxiv.org/html/2312.00752v2)

The following comparison acts on **one sequence at a time**. The shared row index $a$ spans the state width, $c$ indexes value channels, and $t$ indexes time. Inputs are precomputed features. Positive keys and queries give a nonzero denominator. The SSM uses learned negative rates $A$, positive steps $\Delta$, write features $B$, read features $C$ and shortcut $D$. This uses the practical input discretization in Han et al. eq. 9. Values emitted at each step become the sequence consumed by the next layer.

```text
compare_prefix(x, q, k, v, step, A, B, C, D):
    S = zeros(state_width, value_width); Z = zeros(state_width)
    H = zeros_like(S)
    for t in increasing sequence order:
        S += outer(k[t], v[t]); Z += k[t]
        attention[t] = (q[t] @ S) / dot(q[t], Z)
        for a,c:
            H[a,c] = exp(A[a,c] * step[t,c]) * H[a,c] + B[t,a] * step[t,c] * x[t,c]
        state_read[t] = C[t] @ H + D * x[t]
    return attention, state_read
```

Take scalar values 2 and 4 with all write and read features and steps equal to one, decay one half, and shortcut zero. The final prefix read is 3. The final state read is 5. Reversing the inputs keeps the final prefix read at 3 and changes the state read to 4. An image positional encoding supplies spatial distinctions but cannot reproduce arbitrary data-dependent decay. Dao and Gu's subsequent structured state-space duality derives an exact *masked* attention form under additional structure (scalar-identity transitions within a head). Its causal decay mask is materially different from MILA's global sums. [Dao and Gu, §§4–6](https://arxiv.org/html/2405.21060v1) · [Earlier project study of Mamba-2](mamba2-2024-state-space-duality.md)

## Build the classifier

Work on one image at a time in the mixer and vectorize over images. For the released tiny classifier use a 224-by-224 image. Within a stage let $H=W$, $N=HW$, $C$ be the channel count, $h$ the head count, and $d=C/h$. Released widths are divisible by four, with even head width. Flatten in row-major order. All convolutions in a block are independent, channelwise 3-by-3 cross-correlations with zero padding, stride one and learned bias. Linear layers act on the last axis. A row of a feature grid always refers to the same image site until a stride-two merge.

Two operations that are easy to swap change this model. Apply the rotations to pairs across **the full channel vector before splitting heads**. Use unrotated positive features in the denominator and rotated features in the numerator. Consequently the effective position-dependent weights need not sum to one or even be positive. The code's reciprocal uses $10^{-6}$ with a *mean* over sites. Moving the constant unchanged to a sum changes the formula. [Author implementation, RoPE and LinearAttention](https://github.com/LeapLabTHU/MLLA/blob/66b6d297e5c93ef3f8821570daf41b71b6f7782f/models/mlla.py#L64-L151)

```text
global_read(U, H, W, h):                              # U[N,C], values are U directly
    assert N == H*W and H == W and C % 4 == 0 and C % h == 0
    Q,K = split_channels(linear_qk(U), widths=[C,C])
    Q,K = elu(Q)+1, elu(K)+1
    for F,RF in [(Q,Qrot),(K,Krot)]:
        for row,col in grid(H,W):
            for p in range(C/2):              # p indexes adjacent real pairs
                b = C/4; j = p mod b
                angle = (row if p < b else col) * 10000^(-j/b)
                i = row*W+col; a,v = F[i,2*p:2*p+2]
                RF[i,2*p:2*p+2] = [a*cos(angle)-v*sin(angle), a*sin(angle)+v*cos(angle)]
    for head in range(h):
        J = channels[head*d : (head+1)*d]     # d=C/h
        M = transpose(Krot[:,J]) @ U[:,J] / N
        z = mean_rows(K[:,J])
        for i in range(N):
            result[i,J] = (Qrot[i,J] @ M) / (dot(Q[i,J],z) + 1e-6)
    return result                            # [N,C], row-major sites

mix(U,H,W,h):
    P = flatten_sites(depthwise_local(reshape_grid(U,H,W)))
    return global_read(U,H,W,h) + P

block(X,H,W,h,mode,p_drop):
    X = X + depthwise_position1(X on grid); T = layer_norm1(X)
    gate = silu(linear_gate(T))
    U = silu(depthwise_filter(linear_in(T) on grid))
    X = X + drop_path(linear_out(mix(U,H,W,h) * gate), mode, p_drop)
    X = X + depthwise_position2(X on grid)
    F = linear2(gelu(linear1(layer_norm2(X))))  # C -> 4C -> C, tiny model has zero MLP dropout
    return X + drop_path(F, mode, p_drop)
```

An explicit spot check for the denominator: on a two-by-two grid with one four-channel head, let $Q=K=(1,1,1,1)$ everywhere and give just site (1,0) a nonzero value vector. Its numerator weight at (0,0) is $2\cos(1)+2$ before division by four sites. The denominator at (0,0) is $4+10^{-6}$, independent of the rotations. Replacing it with a rotated similarity average changes the contribution passed to the gate. A nonzero local filter can pass a value even when the global read vanishes. If the output gate is zero and its output projection has zero bias, the first residual still carries the position-adjusted shortcut.

The next block gives the tiny classifier and its supervised training path. The five stem convolutions have no bias. The ImageNet head projects 512 channels to 1,000 logits. Convolutions in the stem below include batch normalization followed by ReLU unless the activation is explicitly omitted. All 3-by-3 spatial convolutions use one cell of padding. A merge uses an ordinary 1-by-1 expansion from $C$ to $8C$, a channelwise stride-two filter, and a projection to $2C$. The first two merge operations use ReLU without batch normalization, and the final projection uses batch normalization without activation. Layer normalization acts across channels per site. Drop-path independently drops each residual branch per image in training and divides survivors by the keep probability. It acts as identity in evaluation. For the tiny model, the two branches of block $j$ use the same drop probability $0.2j/17$ with independent masks, counting the eighteen blocks from zero. [Author model, Stem, PatchMerging and MLLA](https://github.com/LeapLabTHU/MLLA/blob/66b6d297e5c93ef3f8821570daf41b71b6f7782f/models/mlla.py) · [Tiny configuration](https://github.com/LeapLabTHU/MLLA/blob/66b6d297e5c93ef3f8821570daf41b71b6f7782f/cfgs/mlla_t.yaml)

```text
logits(images, model, mode):
    X = stem_conv3x3_stride2(images,32)
    X = X + stem_conv3x3_no_activation(stem_conv3x3(X,32),32)
    X = stem_conv1x1_no_activation(stem_conv3x3_stride2(X,256),64)
    j = 0
    for s in range(4):                         # separate weights for each block
        H,W,C = feature_grid_shape(X)
        for b in range([2,4,8,4][s]):
            X = block(X,H,W,[2,4,8,16][s],mode,0.2*j/17) using model.stage[s].block[b]
            j += 1
        if s < 3:
            X = merge_project(merge_depthwise_stride2(merge_expand(X)))
    return model.head(mean_over_sites(layer_norm_final(X)))

train_step(images, label_distribution, epoch, model, teacher, optimizer):
    # inputs and soft labels already share the same Mixup/CutMix pairing
    L = logits(images,model,train)
    loss = -mean_images(sum_classes(label_distribution * log_softmax(L)))
    if epoch >= floor(0.25 * total_epochs) and mesa_weight > 0:
        target = stop_gradient(softmax(logits(images,teacher,eval)))
        loss -= mesa_weight * mean_images(sum_classes(target * log_softmax(L)))
    optimizer.clear_grad(); backpropagate(loss)
    clip_global_gradient_norm(model.gradients, maximum=5.0)
    optimizer.AdamW_step(model); advance_schedule()
    decay = 0.9996^(global_batch_size/4096)
    for name in teacher.parameters_and_buffers:
        teacher[name] = cast_like(teacher[name], decay*teacher[name] + (1-decay)*model[name])
    return updated model, teacher, optimizer
predict(image, chosen_checkpoint):
    return argmax_class(logits(image,chosen_checkpoint,eval))  # lowest index on tie
```

Mean-teacher targets are optional regularization, called MESA in the release. Initialize the teacher as a copy of the student, keep evaluation-mode normalization, and disable gradient tracking on the teacher. The release sets a reference decay of 0.9996 at global batch size 4,096 and rescales it per update at other batch sizes. Tiny's MESA weight is 1. For floating state the moving average is old times decay plus current times one minus decay. The release averages every parameter and buffer, copying the result to the destination data type. Retain normalization buffers and checkpoint the teacher, optimizer, scheduler and epoch with the student. The pseudocode describes successful full-precision updates. In mixed precision the release unscales gradients before clipping. The released mixed-precision loop advances scheduler and teacher after the scaler call, including a possible skipped optimizer step. For exact restart also preserve data ordering, random-state streams and scaler if used. The release recreates its loss scaler at the start of each epoch. No recurrent image state crosses batches. For inference select a particular student or averaged checkpoint on validation data. [Pinned timm moving average](https://github.com/huggingface/pytorch-image-models/blob/v0.4.12/timm/utils/model_ema.py#L16-L80) · [Author training loop, criterion, teacher and update order](https://github.com/LeapLabTHU/MLLA/blob/66b6d297e5c93ef3f8821570daf41b71b6f7782f/main.py#L130-L285)

At the first teacher-enabled step, for a single student logit vector with probabilities $p$, label distribution $y$ and detached teacher probabilities $t$, the gradient is $p-y+\lambda(p-t)$. Averaging logits across the two models changes the student gradient. AdamW updates student projections, convolutions, normalization, and head. Rotations have fixed frequencies. The teacher only follows the student. The release initializes linear weights with a truncated normal of standard deviation 0.02, linear biases at zero, and layer normalization with scale one and shift zero. Appendix A trains from scratch for 300 epochs at total batch 4096, 20 warmup epochs, learning rate 0.004 with cosine decay and weight decay 0.05. The release scales each of its base, warmup and minimum rates by the global batch divided by 512. At a different effective batch first match optimizer steps and augmentation, then compare rates under the same validation budget. Tiny's per-device batch 128 is a configuration value. [Appendix A and Table 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/e618724ac897c6cf3fbfb273f8695d67-Paper-Conference.pdf)

## Read the comparisons and choose a transfer

Table 1 uses a common linear-attention vision backbone. The baseline reached 77.6% top-1 at reported throughput 1,152 images/s. Adding recurrence with a forget gate reached 78.4% at 743 images/s. Changing just the attention sub-block reached 80.9%, with parameters increasing from 28 to 31 million. Dropping normalization reached 72.4%, and the single-head configuration reached 73.5% with fewer parameters. Table 2's separate position choices reached 81.6% for a local value convolution and 81.7% for conditional positional encoding. These measurements leave access to future sites, capacity and the locality of the filter partly confounded. Figure 4 displays sample gate maps and layer means, which cannot establish that the gate identifies useful objects in new images. Table 7 also matters: tiny reached 83.3% without the MESA loss. Figure 6 measures latency on an RTX 3090. Wall-clock time will depend on shapes, precision and kernels. [Tables 1–3 and 7, Figs. 4–6](https://proceedings.neurips.cc/paper_files/paper/2024/file/e618724ac897c6cf3fbfb273f8695d67-Paper-Conference.pdf)

For detection, preserve spatial grids. The released detection port carries actual height and width, generates rotations for the current grid, pads odd dimensions when needed, and returns per-stage normalized feature maps before downsampling. The classifier averages its last grid and loses location. Table 4's tiny Mask R-CNN reported 46.8 box average precision and 42.1 mask average precision under the 1× schedule; the LocalVMamba-T comparator scored 46.7 and 42.2. Table 5 reports segmentation with UPerNet. These are pretrained-backbone transfers with task-specific heads. For causal video prediction, applying this mixer across future frames would leak the answer. Mixing independently inside each observed frame retains the spatial model but requires a separate temporal predictor. [Author detection port, LinearAttention, BasicLayer and MLLA.forward](https://github.com/LeapLabTHU/MLLA/blob/66b6d297e5c93ef3f8821570daf41b71b6f7782f/downstream/detection/mmdet/models/backbones/mlla.py) · [Tables 4–5](https://proceedings.neurips.cc/paper_files/paper/2024/file/e618724ac897c6cf3fbfb273f8695d67-Paper-Conference.pdf)

A narrower **proposed** test can separate the value of global communication from that of the learned local filters. Insert the global read into an already trained, shape-compatible local block whose gate multiplies the local value read. The host must already produce the same $U$, gate, and local read $P$. Copy every existing parameter and running buffer. Create independently initialized query and key projections with the release initialization, and a single zero-initialized scalar gain per block. Avoid adding new normalization or changing the stochastic path. This is a retrofit to the specified host, not a conversion of arbitrary Mamba weights.

```text
local_or_augmented_branch(U, gate, host, beta, H, W, heads):
    P = flatten_sites(host.local_value_filter(reshape_grid(U,H,W)))
    G = global_read(U,H,W,heads)          # [N,C], independent of P
    read = P + beta * G
    return host.output_projection(read * gate)
# Replace only the corresponding branch expression inside host.block.
# Keep its shortcut and other layers. The caller trains or predicts using logits and the same head.
```

At conversion, finite activations and zero gain reproduce the host; evaluate equality of logits using identical weights, mode and inputs. The direct gradient to new queries and keys is initially zero. Reading the global result directly preserves the gain derivative even if adding a small global value to a large local value would round it away. Each scalar receives the dot product of the incoming read gradient with its global branch, and may move on the first update if this is nonzero. The host still receives its original gradients. Use a zero-decay group for the new weights until the gate opens if the first update must leave them fixed. Start the gain without decay. Use identical augmentations, warmup, duration and host optimizer settings for the first comparison. Then let both the local-only and augmented models search the same rate and duration budgets; watch gain and query-gradient norms and per-size accuracy. Large first-step drift calls for a slower gain rate. A zero signal despite nonzero task loss calls for inspecting the gate, upstream sensitivity and global read before extending training.

Each global read takes order $Nh d^2$ work and $h d^2$ temporary summary entries per image, plus token projections and activations. Full training adds saved activations, backward contractions, optimizer state, optional teacher parameters and its forward pass. Inference needs only the chosen checkpoint. Match head widths, site counts and end-to-end latency across controls. A global branch with the same projections but a site-independent read controls for extra parameters; a spatially shuffled position table controls for the geometry. Compare near and distant dependence on held-out images, and measure full-task latency at deployment resolution. Reject the retrofit if matched controls recover the same gains within run variation or if the gain misses the agreed latency budget. An unexecuted retrofit establishes neither transfer accuracy nor speed.

## Sources and document review

The supplied 23-page NeurIPS version includes the architecture appendix. The exact image training run, hardware timing conditions beyond those reported, and variance across seeds were not independently reproduced.
