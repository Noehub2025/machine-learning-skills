# RigL: Learning which connections a sparse network needs

At 80% sparsity, an ImageNet ResNet-50 trained with a fixed random mask reached 70.6% top-1 accuracy. Replacing weak connections with random alternatives reached 72.9%. RigL used the current batch to choose where those connections should go and reached 74.6%. All three used the same per-layer allocation and about 0.23 times the dense baseline's estimated training and inference arithmetic. The experiment supports learning connectivity under this budget. A fixed number of active weights alone cannot guarantee a fixed memory footprint or shorter training time. [Evci et al., ICML 2020, Figure 2 and §5](https://proceedings.mlr.press/v119/evci20a/evci20a.pdf)

## The decisions that make RigL distinct

A **mask** is a set of positions where a weight may take part in prediction and learning. An active weight can currently equal zero. **Density** is the fraction of allowed positions and sparsity is one minus density. RigL fixes each layer's count before training. It alternates between updating weights on this mask and reconsidering the mask, then uses the final mask for prediction. In the image experiments, the last part of training also holds that mask fixed. The language experiment keeps rewiring through the end. Its input is a differentiable model, a training objective, batches that provide that objective, and a budget. It returns a trained sparse model. [Paper, §3 and Algorithm 1](https://proceedings.mlr.press/v119/evci20a/evci20a.pdf)

Sparse Evolutionary Training already started sparse, removed weights near zero after an epoch and normally replaced them at random. It handled the positive and negative tails separately. Dynamic Sparse Reparameterization also let capacity move between layers. Sparse Networks from Scratch used the moving average of gradients at dormant positions and could redistribute weights between layers. The Neural Network Synthesis Tool had already used gradients for growth and magnitudes for pruning in successive phases. RigL combines magnitude pruning with an occasional instantaneous gradient and an equal replacement count **in each layer**. It avoids maintaining a dense gradient history. These predecessors explain the choices without making priority claims for gradient-based growth. [Mocanu et al., Methods and Figure 1](https://arxiv.org/pdf/1707.04780) · [Mostafa and Wang, §2](https://proceedings.mlr.press/v97/mostafa19a/mostafa19a.pdf) · [Dettmers and Zettlemoyer, §2](https://arxiv.org/pdf/1907.04840) · [Dai et al., §§3.2–3.3](https://arxiv.org/html/1711.02017)

Figure 1 shows a short loop for ordinary sparse training and a second loop through drop and grow. Both return to the same network. Algorithm 1 places the optimizer update in the other branch. The authors' 2021 revision changed the name of the index set in the published pseudocode, emphasized zero initialization and corrected the pruning cost formula. The actual set operations below follow the growth restriction and the author code. The derivations, tie policy, exact budget rounding and checkpoint protocol are specified here so a reader can implement them. [Conference paper, pp. 1–4](https://proceedings.mlr.press/v119/evci20a/evci20a.pdf) · [Revision history, Appendix N](https://arxiv.org/html/1911.11134v3#A14) · [2020 mask construction](https://github.com/google-research/rigl/blob/fe852ebb2e7df193e16737bea7fe4ebc209b583b/rigl/sparse_optimizers.py#L260-L322)

## Allocate the budget before the first batch

Take each independently masked matrix or convolution kernel once. Shared parameters own one mask and collect contributions from every use. Keep biases and batch-normalization parameters dense. Reserve fixed dense layers first, including the first layer for the paper's uniform ResNet configuration. For MobileNet, reserve its first layer and depthwise convolutions. State whether a percentage applies to just the eligible layers or all weights. The authors' reported 75% MobileNet setting is 74.2% when its protected layers are included. [Paper, §§3 and 4.1](https://proceedings.mlr.press/v119/evci20a/evci20a.pdf)

Uniform allocation gives eligible layers the same expected density. Erdős–Rényi allocation gives a matrix of shape $I\times O$ a relative density $(I+O)/(IO)$. For convolutions, the original channel-only rule uses the two channel dimensions. The Erdős–Rényi–Kernel (ERK) variant includes all four dimensions. A common multiplier allocates relatively more connections to smaller layers. Saturate any layer whose proposed density exceeds one, then redistribute the outstanding budget. The following portable rounding rule makes the **integer** total exact. The release instead rounds a zero count up per layer and handles custom sparsity overrides separately. [Paper, §3](https://proceedings.mlr.press/v119/evci20a/evci20a.pdf) · [2020 allocation and mask initialization](https://github.com/google-research/rigl/blob/fe852ebb2e7df193e16737bea7fe4ebc209b583b/rigl/sparse_utils.py#L35-L205)

**Inputs and primitives.** Each eligible tensor has positive dimensions, a fixed layer identifier and a flat, row-major coordinate order. Budget $K$ is the desired integer active count across eligible tensors after subtracting protected weights from an all-weight budget if applicable. Rank ties by ascending layer identifier or flat coordinate. A seeded permutation samples without replacement. The portable initializer uses the host's declared kernel initializer on each retained coordinate. $V$ is a momentum buffer.

```text
allocate_and_initialize(shapes, K, rule, seed):
    N[l] = product(shapes[l]) for each layer l
    require 0 <= K <= sum(N)
    for l in shapes:
        if rule == uniform: r[l] = 1
        if rule == channel_ER: r[l] = 1 / input_channels[l] + 1 / output_channels[l]
        if rule == ERK: r[l] = sum(shapes[l]) / N[l]
    free = set of all layers; remaining = K
    while free is nonempty:
        e = remaining / sum(N[l] * r[l] for l in free)
        full = {l in free where e * r[l] >= 1}
        if full is empty:
            for l in free: target[l] = e * r[l] * N[l]
            break
        for l in full: target[l] = N[l]; remaining -= N[l]
        free = free minus full
    k = floor(target) elementwise
    order eligible layers with k[l] < N[l] by descending (target[l] - k[l])
    increase k[l] by one in the first K - sum(k) layers of that order
    for each layer l:
        A[l] = first k[l] positions of seeded_permutation(N[l], seed, l)
        W[l] = host-initialized values at A[l], zero elsewhere
        V[l] = zeros
    return A, W, V, k
```

For a $1\times1$ and a $4\times4$ matrix with a budget of six active weights across 17 possible positions, ERK gives relative densities 2 and 0.5. The first allocation would overfill the scalar, so it gets one active weight. The other layer gets five. The caller samples exactly five positions there and uses only those five in its first forward pass. Masking five positions chosen independently with a fixed probability would produce a variable budget.

## Compute the signal at the point where the weight enters the model

Let $U=M\odot W$ be the effective weight tensor used by the layer. With the mask fixed, ordinary differentiation gives $\partial L/\partial W=M\odot(\partial L/\partial U)$ for a loss whose dependence on $W$ goes through $U$. The candidate score needs the derivative **with respect to $U$**. That derivative asks how loss would change if the effective connection could move away from its current value, including zero. It uses the old sparse forward pass and its actual downstream error. A dense, unmasked forward pass would change both. [Paper, §3, growth criterion](https://proceedings.mlr.press/v119/evci20a/evci20a.pdf) · [Author optimizer, gradient acquisition](https://github.com/google-research/rigl/blob/fe852ebb2e7df193e16737bea7fe4ebc209b583b/rigl/sparse_optimizers.py#L546-L560)

For a linear layer $Z=XU+b$, with examples in rows, $G=X^\top E$, where $E=\partial L/\partial Z$. Convolution sums input times output error over the examples and every spatial use of a kernel coefficient. If the same parameter is used twice, sum both **signed** derivatives before taking magnitudes. For batches split over devices, sum signed unnormalized contributions across devices and divide by the total example count once. A positive common scale preserves rankings but changes a weight update. Local absolute values can make cancelling derivatives look strong. Appendix M reports the authors had to aggregate these candidate gradients explicitly. [Supplement, Appendix M](https://proceedings.mlr.press/v119/evci20a/evci20a-supp.pdf)

**Inputs and primitives.** Each layer has an old active set $A$, values $W$ and optimizer slots $V$ at its active coordinates, and a signed mean candidate gradient $G$ over all coordinates. The scheduled drop fraction $f$ is in $[0,1]$. Ranking takes exactly the requested number and breaks ties by ascending flat coordinate. New $W$ and $V$ have implicit zeros outside the next mask. A dense layer remains dense. The portable path explicitly restricts survival to the old active set.

```text
select_survivors(A, W, f, N):
    k = 0 if size(A) == N else floor(f * size(A))
    keep = first size(A) - k members of A ranked by descending abs(W)
    return keep, k

install(A, W, V, keep, grow):
    next_A = keep union grow
    for i in next_A:
        if i in A: next_W[i], next_V[i] = W[i], V[i]
        else:      next_W[i], next_V[i] = 0, 0
    return next_A, next_W, next_V

rewire(A, W, V, G, f, N):
    keep, k = select_survivors(A, W, f, N)
    candidates = all flat coordinates in [0,N) outside keep
    grow = first k candidates ranked by descending abs(G)
    return install(A, W, V, keep, grow)
```

After provisional pruning, the just-dropped positions are eligible. A position that immediately wins its place back keeps its old value and momentum in the inspected RigL implementation. A genuinely new position starts at zero with zero optimizer slots by default. An active weight that ends the event outside the mask contributes zero from now on. A compact implementation discards it and its slots. The release may retain hidden backing values, masks them in the forward pass, and resets the value and slots on genuine growth. Its survival sorter ranks **all** masked magnitudes with tiny Gaussian noise, so dormant and near-zero active positions can exchange rank in that implementation. In particular, a dormant position admitted on the survival side bypasses the growth reset. The portable rule above avoids that edge case. [Author optimizer, selection, initialization and slots](https://github.com/google-research/rigl/blob/fe852ebb2e7df193e16737bea7fe4ebc209b583b/rigl/sparse_optimizers.py#L260-L322) · [RigL scores and slot reset](https://github.com/google-research/rigl/blob/fe852ebb2e7df193e16737bea7fe4ebc209b583b/rigl/sparse_optimizers.py#L594-L633)

## Run the training and prediction callers

**Inputs and primitives.** This paper-style training clock uses batches numbered from zero. $H$ is the total batch budget, $F$ the positive integer interval, $T$ the exclusive stop and $\alpha$ the initial fraction. Require $0<T\le H$ and $0\le\alpha\le1$, with integer batch counts. Sparse parameters use initialized or restored $A,W,V$. The other trainable parameters $P$ have momentum slots $V_P$. The host forward pass uses the effective weights at the supplied coordinates. Its training mode stages its usual running statistics $R$ and random state. Its evaluation mode uses stored statistics. The host loss averages task losses over all examples. The example optimizer uses classical momentum with rate $\eta(t)$, coefficient $\mu$, and an optional quadratic penalty on eligible weights. Set the penalty coefficient to zero for unregularized parameter groups. Derivatives below are of the data loss and include all uses of a shared parameter. Saved randomness covers data and model draws. A failed check returns the previous committed state with a diagnostic, discarding all work on the current batch. Start or resume only with consistent shapes, in-range unique mask coordinates, the agreed counts and finite stored parameters, statistics and optimizer state.

```text
train(state, batches, H, F, T, alpha):
    # Initially t=0, A,W,V,k=allocate_and_initialize(...), P,R from host, VP=0.
    while state.t < H:
        old = state; t = old.t
        stage independent working copies A,W,V,P,VP,R and both random streams from old
        batch, next_cursor, next_data_rng = next_batch(old.cursor, staged_data_rng)
        U[l] = W[l] on A[l], zero elsewhere for all sparse layers
        logits, Rnext, next_model_rng = HostForward(batch.inputs, U, P, R, staged_model_rng, mode=train)
        L = mean_over_examples(task_loss(logits, batch.targets))
        if t < T and t mod F == 0:
            f = alpha * (1 + cos(pi * t / T)) / 2
            obtain all signed derivatives dL/dU from this one forward graph
            require finite loss and candidate derivatives before ranking, else roll back
            for each distinct layer l:
                A[l], W[l], V[l] = rewire(old.A[l], old.W[l], old.V[l],
                                           (dL/dU)[l], f, N[l])
            # P, VP and retained active values are untouched by the optimizer.
        else:
            compute every required data derivative from the same old forward before any writes
            for scalar a in the union of active weights and dense trainable entries:
                # v[a] names the corresponding entry of V or VP.
                g = its data-loss derivative + lambda[a] * a
                v[a] = mu * v[a] + g
                a = a - eta(t) * v[a]
        reject entire staged batch if loss, required derivatives, parameters,
            statistics or optimizer buffers are nonfinite, or any layer count differs from k[l]
        commit all staged tensors, Rnext, next_data_rng, next_model_rng, next_cursor and t+1 together
    return final state

predict(fitted, inputs):
    U[l] = fitted.W[l] on fitted.A[l], zero elsewhere
    logits = HostForward(inputs, U, fitted.P, fitted.R, mode=evaluation).logits
    return rowwise_argmax(logits)  # classifier, deterministic lowest class on ties
```

Here the ordinary branch visits the union of active kernel scalars and dense trainable scalars once. It can compute weight gradients just at active positions. A mask event uses its batch and can update batch-normalization running statistics, even though it skips all optimizer updates. Stage the old graph's derivatives before replacing any mask, or stream them against an immutable snapshot. Save the layout, masks, counts, values, optimizer groups and slots, normalization state, schedule and both random streams together with the next batch position. Restore the last committed snapshot following failure. For exact replay, keep the same reduction order and tie rule. For example, if a draw advances sampler state from 8 to 9 and an invalid score rejects the event, retry starts at 8 on the same batch. A successful commit stores 9 and the advanced cursor; the next batch starts at 9. Evaluation uses the learned mask including active zeros, uses no labels and has no rewiring or optimizer state to update. [Author ImageNet training and prediction callers](https://github.com/google-research/rigl/blob/fe852ebb2e7df193e16737bea7fe4ebc209b583b/rigl/imagenet_resnet/imagenet_train_eval.py#L345-L422) · [Prediction path](https://github.com/google-research/rigl/blob/fe852ebb2e7df193e16737bea7fe4ebc209b583b/rigl/imagenet_resnet/imagenet_train_eval.py#L535-L562)

For example, suppose the active positions are 0 and 1 with values 2 and 0.1, and $f=0.5$. Position 0 survives. If the candidate magnitudes at 1, 2 and 3 are 9, 3 and 4, position 1 returns with value 0.1 and its old momentum. If they are 3, 9 and 4, position 2 enters with zero value and slot, and position 1 disappears. For a following input that reads just position 1, its contribution falls from 0.1 to zero only in the second case. If the next ordinary batch gives position 2 derivative 3, a rate of 0.1 and zero prior momentum move it to $-0.3$. Taking the gradient of the backing parameter in place of the effective weight would have given position 2 a zero candidate score on the earlier batch.

The **2020 TensorFlow release** implements another clock. With a supplied global optimizer step, the mask branch writes the last mask-update step but does not increment the optimizer step. The next batch at that same step takes the ordinary branch. Eligibility begins at the configured start, includes the configured end, and requires at least F optimizer increments since the previous event. With a start of zero, $F=2$ and an end step of two, the first four calls are mask at 0, optimizer at 0, optimizer at 1 and mask at 2. With cosine decay, the last event has zero drop fraction but can still consume a batch. Checkpoint the last mask-update step as well as the optimizer step for this convention. The batch clock above follows Algorithm 1's exclusive end and counts every batch. The ImageNet release also used Nesterov momentum whereas the explicit scalar example uses classical momentum. [Mask clock](https://github.com/google-research/rigl/blob/fe852ebb2e7df193e16737bea7fe4ebc209b583b/rigl/sparse_optimizers.py#L143-L243) · [Conditional optimizer call](https://github.com/google-research/rigl/blob/fe852ebb2e7df193e16737bea7fe4ebc209b583b/rigl/sparse_optimizers.py#L562-L592) · [ImageNet optimizer](https://github.com/google-research/rigl/blob/fe852ebb2e7df193e16737bea7fe4ebc209b583b/rigl/imagenet_resnet/imagenet_train_eval.py#L345-L365)

## What the comparisons establish

ImageNet-2012 results below use ResNet-50. Top-1 is the percentage of images for which the top prediction equals the label. The paper gives the mean and standard deviation for its three runs. The pruning row is an externally reported result. Train and inference are floating-point operation (FLOP) estimates relative to standard dense training ($3.2\times10^{18}$) and one dense forward pass ($8.2\times10^9$), respectively. [Paper, Figure 2](https://proceedings.mlr.press/v119/evci20a/evci20a.pdf)

| Allocation and method | Sparsity | Top-1 (%) | Train / dense | Inference / dense |
| --- | ---: | ---: | ---: | ---: |
| Dense baseline | 0% | 76.8 ± 0.09 | 1.00 | 1.00 |
| Uniform, fixed mask | 80% | 70.6 ± 0.06 | 0.23 | 0.23 |
| Uniform, random growth | 80% | 72.9 ± 0.39 | 0.23 | 0.23 |
| Uniform, RigL | 80% | 74.6 ± 0.06 | 0.23 | 0.23 |
| Uniform, RigL at five times the training length | 80% | 76.6 ± 0.06 | 1.14 | 0.23 |
| ERK, RigL at five times the training length | 80% | 77.1 ± 0.06 | 2.09 | 0.42 |
| Uniform, RigL at five times the training length | 90% | 75.7 ± 0.06 | 0.52 | 0.10 |
| Extended magnitude pruning | 90% | 75.2 | 0.76 | 0.10 |

The gradient-growth and random-growth rows use the same allocation and nominal training schedule. In the inspected release, random growth follows an ordinary optimizer step while RigL uses a separate mask branch. A controlled test of the score alone would also match the branch order, batch stream, active counts and tie policy. [Implementation of the random-growth optimizer](https://github.com/google-research/rigl/blob/fe852ebb2e7df193e16737bea7fe4ebc209b583b/rigl/sparse_optimizers.py#L111-L137)

Figure 2's other panels vary duration or sparsity. At 80%, allocating by shape and training longer can exceed dense accuracy, but costs more training arithmetic than the dense baseline. At 90%, the last two rows compare at the same rounded inference cost and favor the extended RigL run. The contemporaneous checkpoint README lists different normalized costs for 90% uniform RigL (0.66/0.13 for extended training). The table above uses the conference figure consistently. The sources inspected did not establish the reason for this discrepancy. [Paper, Figure 2](https://proceedings.mlr.press/v119/evci20a/evci20a.pdf) · [Pinned checkpoint table](https://github.com/google-research/rigl/blob/fe852ebb2e7df193e16737bea7fe4ebc209b583b/README.md#L19-L44)

Other tasks narrow the interpretation. Figure 3 protects MobileNet's first and depthwise layers. Its wider 75%-sparse MobileNet-v1 reached 76.4% versus 72.1% dense, at estimated 0.98 versus 1.0 times dense inference FLOPs, after extended sparse training. Width and training length changed, so this comparison cannot isolate the effect of rewiring. Figure 4 compares prediction of the next character on WikiText-103 by validation bits per character: pruning still attained lower loss than RigL. Its CIFAR-10 panel compares test accuracy across sparsities on a wide residual network. Figure 5 shows shape-based allocation keeps more accuracy at high sparsity but can roughly double inference work relative to uniform allocation. Updating every 100 steps with initial drop fractions 0.3 or 0.5 worked well on the reported sweep. At long intervals the optimizer has fewer chances to revise an unhelpful mask. [Paper, Figures 3–5](https://proceedings.mlr.press/v119/evci20a/evci20a.pdf)

An independent reproduction on CIFAR-10 and CIFAR-100 found that uniform allocation could outperform ERK under a fixed arithmetic budget even when ERK led at the same parameter count. It simulated unstructured sparsity using Boolean masks. This supports comparing the budget that actually constrains the task. [Sundar and Dwaraknath, §6.1](https://openreview.net/pdf?id=riCIeP6LzEE)

Figure 6 starts two continuations from the same static sparse solution. The RigL continuation reaches 76% accuracy versus 73% when the topology stays fixed. A loss barrier on one straight interpolation and lower barriers along selected curved paths describe those paths only. A small weight can still be important on high-activation examples, and the largest gradient on one minibatch can disappear on the next. The experiment does not identify the global minimum or separate all effects of exploration and regularization. Appendix E tests reusing a discovered mask and initial weights under its particular schedule. It does not establish that every initialization succeeds. [Paper, Figure 6 and §4.4](https://proceedings.mlr.press/v119/evci20a/evci20a.pdf) · [Supplement, Appendices A and E](https://proceedings.mlr.press/v119/evci20a/evci20a-supp.pdf)

## Cost and training choices

Let $f_s$ and $f_d$ be estimated sparse and dense forward work per example. Under Appendix H's counting convention, an ordinary batch costs about $3f_s$ per example. An event uses a sparse forward, sparse error propagation and dense weight-gradient evaluation, about $2f_s+f_d$. With $F$ ordinary batches per event, their average is $(3Ff_s+2f_s+f_d)/(F+1)$. If events instead replace one in every $F$ batches of the paper-style clock, the mean over a full interval is $(3(F-1)f_s+2f_s+f_d)/F$. For the finite caller, count $n=\lceil T/F\rceil$ events at multiples of $F$ below $T$. For equal batch size $B$, define $Q=(H-n)3f_s+n(2f_s+f_d)$. The whole run, including its fixed-mask tail, costs an estimated $BQ$ FLOPs. It processes $BH$ example presentations, so the mean cost per presentation is $Q/H$. For example, with $H=4$, $T=2$, $F=2$, $B=3$, $f_s=1$ and $f_d=5$, there is one event, $Q=16$, the run costs 48 FLOPs and the mean is four FLOPs per example presentation. This estimate omits sorting, normalization, cross-entropy and communication. Validation and deployment each add a sparse forward per example, plus host costs. A packed layer can store active coordinates, values and momentum. Masks, indices, dense backing buffers, activation storage, gradient materialization, replica reduction, sorting and kernel support all affect actual peak memory and throughput. [Supplement, Appendix H](https://proceedings.mlr.press/v119/evci20a/evci20a-supp.pdf) · [Original discussion of sparse hardware, §5](https://proceedings.mlr.press/v119/evci20a/evci20a.pdf)

For the paper's ImageNet setup, 32,000 steps at batch size 4,096 used momentum 0.9, quadratic regularization coefficient 0.0001 and label smoothing 0.1. The learning rate warmed up to 1.6 by epoch 5, then fell tenfold at epochs 30, 70 and 90. The mask schedule normally used $F=100$, initial fraction 0.3 and stop 25,000. Longer runs scaled learning-rate milestones and the mask stop with duration. These numbers describe a particular batch size and optimizer. In a new task, use an established sparse or dense host recipe for the first comparison. Reduce churn if loss jumps just after events and new connections are repeatedly removed before learning. If masks freeze early, inspect the integer swap count and overlap before changing the learning rate. Compare schedules both at equal training examples and at the measured budget of interest. [Paper, §§4–4.1 and Figure 5](https://proceedings.mlr.press/v119/evci20a/evci20a.pdf)

## Adapt a trained classifier when growth scores exceed memory

Consider a trained encoder and a labeled classification task with the same features and classes as its existing linear head. Freeze the encoder in evaluation mode, including any normalization and dropout. Adapt only the head and its bias. Converting an already sparse head with its own mask and the same count preserves its predictions exactly; recover its active zero slots from the saved mask. Converting a dense checkpoint by keeping its largest magnitudes can change outputs immediately. Record that change separately. This proposal specializes the authors' suggestion to rank gradients online: score a tile of head coordinates at a time on the same old logits and retain only the best candidates. It can reduce peak gradient memory while still testing **every** possible coordinate. [Paper, §3, growth criterion](https://proceedings.mlr.press/v119/evci20a/evci20a.pdf)

**Inputs and primitives.** A head has $D$ input features, $C$ classes and weights indexed by $(d,c)$, flattened as $dC+c$. Batch size $B$ is positive. Labels $y$ index the original classes. Input rows keep their original order. Row softmax subtracts the row maximum before exponentiation. The training block uses one worker and unregularized cross-entropy, with a fresh classical momentum optimizer for the head and bias. Ranking uses the same coordinate ties as the core algorithm. Tiling visits each coordinate exactly once in a fixed order, in tiles of at most $J$ entries, with $J\ge1$. The same $H,F,T,\alpha$ and commit/replay rules as train apply. Training and prediction both call the frozen encoder in evaluation mode, with dropout disabled and saved normalization statistics. Only the data stream draws randomness in head training. A retry restores the old cursor, sampler and entire head.

```text
convert(encoder, oldW, oldb, K, saved_mask=None):
    require 0 <= K <= number_of_entries(oldW)
    effective_oldW = oldW masked by saved_mask if supplied, else oldW
    if saved_mask exists and its size == K: A = saved_mask
    else: A = first K positions ranked by descending abs(effective_oldW)
    W = effective_oldW at A, with implicit zero elsewhere
    keep encoder in evaluation mode with frozen weights and statistics; copy b = oldb
    return encoder, A, W, V=zeros_on(A), b, Vb=zeros_like(b)

adapt_head(converted, batches):
    start from converted weights and masks or the last complete adaptive checkpoint
    while committed.t < H:
        stage a private copy of the committed state; t = committed.t
        batch, next_cursor, next_data_rng = next_batch(committed.cursor, staged_data_rng)
        X = encoder(batch.inputs, mode=evaluation)                  # [B,D]
        Z = broadcast(b, B, C)
        for (d,c) in A: Z[:,c] += X[:,d] * W[d,c]
        for row j:
            u = Z[j,:] - max(Z[j,:])
            normalizer = sum_c(exp(u[c]))
            loss[j] = log(normalizer) - u[y[j]]
            E[j,:] = exp(u) / normalizer
            E[j,y[j]] -= 1                                  # unnormalized error
        L = mean(loss)
        require finite X, Z, E and L, else discard staged state and return failure
        if t < T and t mod F == 0:
            f = alpha * (1 + cos(pi * t / T)) / 2
            keep, k = select_survivors(A, W, f, D*C)
            best = empty ranked list
            if k > 0:
                for tile in all head coordinates:
                    scores = empty list
                    for (d,c) in tile outside keep:
                        g = sum_j(X[j,d] * E[j,c]) / B
                        require finite g, else roll back this batch
                        append (abs(g), d*C+c) to scores
                    best = first k of (best + scores) by descending score, ascending id
            grow = coordinates decoded from ids in best by (id div C, id mod C)
            A,W,V = install(A,W,V,keep,grow)
        else:
            for (d,c) in A:
                g = sum_j(X[j,d] * E[j,c]) / B
                V[d,c] = mu * V[d,c] + g
                W[d,c] -= eta(t) * V[d,c]
            Vb = mu * Vb + column_sums(E) / B
            b -= eta(t) * Vb
        validate all proposed values and slots, the mask size and indices
        commit staged tensors, next_cursor, next_data_rng, unchanged model random state and t+1 together
    return encoder,A,W,b

classify_head(fitted, inputs):
    X = fitted.encoder(inputs, mode=evaluation)
    Z = broadcast(fitted.b, number_of_rows(X), C)
    for (d,c) in fitted.A: Z[:,c] += X[:,d] * fitted.W[d,c]
    return rowwise_argmax(Z)
```

For a two-feature, two-class head, start with the first weight row $[2,0.1]$, second row zero, and zero biases. Keeping two weights exactly preserves the old logits. With one example $X=[0,3]$ labeled class 1, the logits are both zero. The error is $[0.5,-0.5]$. At a half-drop event the two dormant scores are both 1.5. Flat coordinate 2 wins the tie even if the two coordinates lie in different tiles. Its zero initialization implies the logits on this example remain equal immediately after the swap. On the next ordinary example $X=[0,2]$, also class 1, rate 0.1 and zero momentum move that new coefficient to $-0.1$ and the biases to $[-0.05,0.05]$. The prediction caller now returns class 1 with logits $[-0.25,0.05]$. A zero initial weight can learn on its first ordinary update because the frozen feature and class error already supply a nonzero gradient. Training-mode dropout could remove the second feature entirely, reducing both 1.5 scores to zero and changing the tie winner. Keeping the encoder in evaluation mode prevents this, and fixing its representation means the adaptation cannot recover a discarded feature.

This conversion restarts all head momentum, including retained entries, to make the conversion and its fixed-mask control comparable. A true resume instead restores all optimizer and clock state. First compare converted logits against the original on identical held-out inputs. Train paired dense, fixed sparse, random-growth and RigL heads on the same frozen features and labels using the host head's duration, warmup, peak rate and decay. Start dense and sparse fine-tuning on the same optimizer restart. If the converted head suffers large initial loss jumps, compare smaller peak rates or longer warmup under equal tuning budgets. If the head stagnates after conversion, examine active gradients, learned feature coverage and actual swaps before extending the schedule. Keep the encoder outside all optimizer groups. Report the unchanged recipe and separately the best validation-selected result under the same search and training ceiling. Failed retuning alone does not identify whether the representation, allocation or optimizer was limiting.

In exact arithmetic the tiled and materialized rankings agree: discarded candidates already have at least k better candidates among the visited positions, under one total order. Gradient storage falls from $O(DC)$ to $O(J+k)$ beyond the frozen features, logits and active head state. Candidate arithmetic still takes up to $O(BDC)$ per event and distributed use still needs signed global scores for each tile before selection. Compare coordinate identities, values, slots and subsequent predictions on the same inputs, including ties across tiles. Use a consistent accumulation order near numerical ties. Check each gradient before ranking its tile: a nonfinite value can otherwise vanish from the retained list. Even when the integer swap count is zero, validate the old logits and loss before committing the consumed batch. Reject tiling as a resource improvement if end-to-end peak memory or wall time misses the deployment constraint, even when rankings agree. If exhaustive scoring itself is unaffordable, Top-K Always Sparse Training updates a larger backward exploration set around a smaller forward set. That changes which dormant positions can compete. It needs its own accuracy and measured-cost comparison. If a deployment kernel requires fixed groups of nonzeros, unstructured RigL cannot guarantee a usable layout. Structured RigL later imposed an equal number of inputs per surviving neuron and measured acceleration for particular sparse layers and kernels. A deployment still has to match its exact grouping and layout. [Top-KAST, §§2.1–2.3](https://proceedings.neurips.cc/paper/2020/file/ee76626ee11ada502d5dbf1fb5aae4d2-Paper.pdf) · [Structured RigL, §§3 and 4.4](https://arxiv.org/html/2305.02299)

## Sources and review

The version supplied for this study is the 11-page International Conference on Machine Learning (ICML) proceedings PDF. The conference supplement supplies the budget analysis, additional experiments and implementation corrections. The traced TensorFlow implementation is the June 18, 2020 revision. The classifier adaptation and its arithmetic examples are analytical proposals. No checkpoint, training code or hardware benchmark was run for this study. Source inspection
