# InfoBatch for skipping examples during training

## When to try it

Try InfoBatch when a model revisits a fixed training set many times, a forward and backward pass is expensive, and the loader can omit examples **before** fetching them. Keep the last loss of every example. Each epoch, randomly skip some of the examples with below-average losses. Give the remaining members of that group more weight. Finish with the whole training set. The authors call this randomized omission **soft pruning** and the return to full training **annealing**. The trained model needs no sampler or scores at prediction time.

In Qin and colleagues' [2024 International Conference on Learning Representations paper, Table 2](https://proceedings.iclr.cc/paper_files/paper/2024/file/ad1d7a4df30a9c0c46b387815a774a84-Paper-Conference.pdf#page=6), ImageNet training took 10.5 instead of 17.5 hours at similar reported accuracy. The useful claim to test is whether **time to acceptable quality** falls on your hardware. Two cautions matter immediately. The public sampler can give an example zero chance of returning in a given epoch. Even with exact sampling weights, the training loop deliberately amplifies gradients per update. Neither the paper nor the implementation guarantees unchanged predictions.

## How the selection rule developed

[Raju, Daruwalla and Lipasti](https://arxiv.org/pdf/2111.12621#page=3) periodically reselect a fixed number of examples. Their exploration rule keeps a high-scoring portion by smoothed cross-entropy and draws the rest uniformly from the remainder. Another rule adds a multiple of running variance to the smoothed score. Dynamic random selection itself was competitive in their experiments. Qin and colleagues keep the opportunity to return, replace ranking with one comparison to a moving population mean, and let the retained count vary. The training forward pass supplies the score. There is no dedicated scoring network.

[Importance sampling](https://arxiv.org/pdf/1401.2753#page=5) already corrects a single nonuniform draw of example $i$ with probability $p_i$ by weighting its gradient by $1/(Np_i)$ for a population of size $N$. InfoBatch combines related weighting with fewer updates and a final interval without pruning. A draw probability, the probability of appearing at least once in an epoch, and the expected number of appearances can all differ.

In [Figures 1–2 and Equations 3–8](https://proceedings.iclr.cc/paper_files/paper/2024/file/ad1d7a4df30a9c0c46b387815a774a84-Paper-Conference.pdf#page=3), the full low-score group $D_1$ shrinks to $D_3$. Both $D_3$ and the untouched group $D_2$ pass through the **same** model. The arrow returning to the score table branches before rescaling. Only the backward path sees the extra weight. Equations 3–4 start every score at one. In a pruning pass, the nominal omission probability $r$ applies strictly below the mean. All other examples stay. Retained examples replace their scores with their latest losses. Omitted examples keep theirs. Equation 8 uses $\delta$ for the fraction of training during which pruning is allowed. The wedges in Figure 1 illustrate the intended change of direction and spread. They provide no measured error bound.

### Which gradient is unbiased?

Freeze the scores, parameters and model state. Let $g_i$ be the gradient that row $i$ would contribute under the same conditions whether selected or omitted. This requires independent per-row computation or a fixed context. Let $I_i$ indicate inclusion, with conditional probability $\pi_i>0$. Write $G=N^{-1}\sum_i g_i$. Linearity gives

$$
\mathbb E\left[\frac{1}{N}\sum_i\frac{I_i g_i}{\pi_i}\right]=G,\qquad
\mathbb E\left[\frac{1}{M}\sum_i\frac{I_i g_i}{\pi_i}\right]=\frac{N}{M}G
\quad\text{for fixed retained count }M.
$$

No independence between inclusion indicators is needed. The first estimate recovers the population mean. The second is the scale in Equations 6–7 and Appendix B.1. It also describes a uniformly shuffled retained minibatch averaged over its actual size at the frozen point. A random retained count in the denominator breaks this simple argument. With one certain and one independently half-retained row, both gradients one, the weighted retained mean is 1 or 1.5 with equal probability. Its expectation is 1.25, whereas replacing the denominator by the expected count would give $2/1.5$.

With constant batch size, exact divisibility, constant small learning rate, plain gradient descent and little change in the gradients, roughly $M/N$ as many updates can compensate for the factor $N/M$. This is the stability assumption in Appendix B.4. Short last batches, changing parameters, momentum, clipping, adaptive optimizers, weight decay and learning-rate schedules all matter. After one batch, the next rows and current model depend on the same draw. Batch normalization also changes the gradients and running statistics as neighbors change. Inverse weights cannot reconstruct those neighbors.

Appendix B bounds the variance of a rescaled draw under a small second moment condition on the chosen group. For a gradient coordinate it assumes the group average of $g_i^2/\pi_i$ is at most the population average of $g_i^2$. Low loss alone does not imply that. For the normalized distribution of retained draws, the second moment is $\sum_i g_i^2/(M\pi_i)$. Subtract the square of $(N/M)G$ for that coordinate. This uses the expansion in Equation 12, whose opening line mistakenly squares outer products. The variance of a whole sample drawn without replacement also depends on cross-row covariances. With a common drop probability on the targeted group, Equation 18 bounds the variance of one rescaled draw by $(N/M)^2$ times the original variance. That is the variance under uniform pruning with the same retained count and rescaling. Extending it to unequal rates requires accounting for their different contributions. Equation 10 likewise needs care. Retained gradients averaging 3 and excluded gradients averaging $-1$ in equal groups give a full mean of 1. Alignment of the retained mean with the full one does not force positive alignment of the excluded mean. Appendix B.5's local curvature argument warns against multiplying an already large step. It supplies no safe universal learning rate.

## Implement a complete training pass

The following portable version uses exact fixed-count inclusion probabilities and a minimum of one draw per nonempty candidate group. These are corrections to the released rounding rule. It uses one logical batch across devices and makes the endpoint of the schedule explicit. All procedures share the same configuration. Only the ordinary host network has learned parameters.

### Choose examples before loading them

The default is the mean rule. Section 3.1 also mentions dropping 75% among the lowest 20% on the 100-class Canadian Institute for Advanced Research image dataset (CIFAR-100), ImageNet-1K and ADE20K. It does not specify every cutoff or tie rule. The linked [90-epoch ImageNet launcher](https://github.com/henryqin1997/InfoBatch-ImageNet/blob/d6a77ccebf8612c2ee2c53f17034fbafa041195d/imagenet/r50_unsup_90.sh#L2) instead selects the [single mean rule](https://github.com/henryqin1997/InfoBatch-ImageNet/blob/d6a77ccebf8612c2ee2c53f17034fbafa041195d/imagenet/prune_experiment_unsup.py#L22). A separate [author variant](https://github.com/henryqin1997/InfoBatch-ImageNet/blob/d6a77ccebf8612c2ee2c53f17034fbafa041195d/imagenet/infobatch_quantile.py#L16-L105) uses the 20th and 85th percentiles and keeps 25% and 50% of the lower two groups. Treat it as a separate option. The code below specifies its own tie rule. The random and upper-loss options test the choice of group. Their sample counts can differ. For example, scores $(1,2,3,4,5,15)$ at $r=0.5$ with no age limit retain 4 rows under the mean rule, 6 under the upper rule and 3 under the random rule. Use replay to match counts to the guided plan. Replay assigns every retained row $N/M$ while the guided plan varies the weights, so the comparison still tests selection and weighting together.

```text
# I is a stable ordered list of N > 0 unique integer training keys.
# H[i] is a detached finite difficulty. last[i] is the last completed
# visit's pass index. e counts passes from zero. No loader-side filtering.
# r in [0,1), W >= 0 full warmup passes, A a positive integer or infinity.
# rescale is boolean. replay is a separate uniform control for complete
# pass runs with A=infinity, rescale=true and guided_lengths from run below.
# Replay uses the same W, T, delta and a new sampling stream.
# Draws and shuffles use independent streams keyed by seed, pass and purpose.
# percentile is linear interpolation at fractional sorted index p*(N-1).
# All computations require valid shapes, finite data and results before use,
# and positive divisors. A violation aborts the staged update on every worker.
plan(e, H, last, active):
    w = ones indexed by I
    if not active or e < W or e == 0:
        return uniform_shuffle(I), w
    if rule == replay:
        require 1 <= guided_lengths[e] <= N
        return first guided_lengths[e] keys of uniform_shuffle(I), w*(N/guided_lengths[e])
    eligible = [i in I where e - last[i] <= A]
    h = sum(H[i] for i in I) / N
    if rule == mean:   groups = [([i in eligible where H[i] < h], 1-r)]
    if rule == upper:  groups = [([i in eligible where H[i] > h], 1-r)]
    if rule == random: groups = [(eligible, 1-r)]
    if rule == quantiles:
        a, b = percentile(H, 0.20), percentile(H, 0.85)
        groups = [([i in eligible where H[i] <= a], 0.25),
                  ([i in eligible where a < H[i] <= b], 0.50)]
    S = I minus every key in the groups
    for (pool,q) in groups:
        m = size(pool)
        if m == 0: continue
        k = max(1, floor(q*m))
        for i in first k keys of uniform_shuffle(pool):
            append i to S
            if rescale: w[i] = m/k
    require S nonempty and distinct
    return uniform_shuffle(S), w
```

For scores $(1,1,2,4)$ the mean is 2. At $r=0.5$ keep one of the first two plus both others. If the shuffled order is $(4,2,3)$ the weights follow it as $(1,2,1)$. With fresh losses $(3,0.4,2)$ and one batch, training uses $(3+0.8+2)/3$, while the next score table is $(1,0.4,2,3)$. Example 1 kept its old score and can return. Example 2 records 0.4 even though it contributed 0.8. The exact weighted sum over the full pass has total weight four. Dividing by the sum of weights **inside each batch** gives a different update. With a single retained row of weight two, that division cancels the correction entirely.

### Produce one score and one training contribution per key

Use the ordinary classification branch first. The other branches show where the information for scoring comes from when the host already implements the corresponding task. The adapters are explicit choices for the reductions that the paper leaves open. They do not reconstruct the task backbones or generation pipelines.

```text
# K contains b distinct keys in current global batch order. Fetch aligned
# examples and their ordinary training views once. Rows below are 0..b-1.
# F(theta,U,X,train,key) is the supplied host forward returning logits or
# denoiser output in row order and candidate normalization buffers V.
# U is the prior buffer state. key controls all training randomness.
# CE(z,y) = logsumexp(z)-z[y] over classes. For a soft target distribution
# use logsumexp(z)-dot(z,y). stop makes a detached independent copy.
# Classification X has b images with labels y and C classes. s in [0,1)
# is label smoothing. For mixing choose a scalar alpha in [0,1] per batch
# from a declared augmentation stream or a common nonempty CutMix rectangle.
# Spatial and token maps align to the augmented rows. lambda_aux >= 0.
# In diffusion D >= 1. Broadcast per-row coefficients over latent sites.
rows(K, theta, U, key):
    b = size(K)
    X, y, metadata = fetch_and_augment(K,key)
    if task == class:
        for j in 0..b-1:
            Y[j] = (1-s)*one_hot(y[j],C) + s/C
            p[j] = b-1-j
        if mixing == none: X2 = X; Y2 = Y
        else:
            if mixing == MixUp: X2 = alpha*X + (1-alpha)*X[p]
            if mixing == CutMix:
                X2 = copy(X)
                X2[:,rectangle] = X[p,rectangle]
                alpha = 1 - clipped_rectangle_area / image_area
            Y2 = alpha*Y + (1-alpha)*Y[p]
        Z,V = F(theta,U,X2,train,key)
        P = softmax(Z, class_axis)
        for j in 0..b-1:
            L[j] = CE(Z[j],Y2[j])
            Hnew[j] = stop(L[j]) if mixing == none else
                      stop(2 - P[j,y[j]] - P[p[j],y[j]])
    if task == segmentation:
        (Zmain,Zaux),V = F(theta,U,X,train,key)
        for j in 0..b-1:
            # Both maps are aligned to the target grid by the host.
            T = annotated pixels of j after geometry changes
            require size(T) > 0
            L[j] = sum(CE(Zmain[j,t],y[j,t]) + lambda_aux*CE(Zaux[j,t],y[j,t])
                       for t in T) / size(T)
        Hnew = stop(L)
    if task == instruction:
        # One contiguous sequence per key. X and y have b rows and Dtok columns.
        # real marks nonpadding. supervised marks desired targets, possibly
        # excluding prompt tokens. Use the host's ordinary causal forward.
        real = metadata.attention_mask
        for j in 0..b-1:
            valid[j] = [t in 1..Dtok-1 where real[j,t-1] and real[j,t]
                        and metadata.supervised[j,t]]
            require size(valid[j]) > 0
            pos[j] = max(0, cumulative_sum(real[j])-1) elementwise
        # Real queries see only real keys up to and including their position.
        # The host handles pad queries without undefined attention values.
        Z,V = F(theta,U,(X,real,pos,causal=true),train,key)
        for j in 0..b-1:
            L[j] = sum(CE(Z[j,t-1],y[j,t]) for t in valid[j]) / size(valid[j])
        Hnew = stop(L)
    if task == diffusion:
        # X is a clean latent batch. Sample one time per image uniformly from
        # 1..D and independent standard normal noise matching X. The host gives
        # cumulative retention a[t] in (0,1), fixed log variance v[t], and
        # nonnegative simple coefficient c and bound coefficient d[t].
        t, noise = draw_times_and_noise(key)
        X2 = sqrt(a[t])*X + sqrt(1-a[t])*noise
        Z,V = F(theta,U,(X2,t,metadata.condition),train,key)
        for j in 0..b-1:
            err = mean((Z[j]-noise[j])^2 over channels and spatial sites)
            L[j] = c*(err*exp(-v[t[j]]) + v[t[j]]) + d[t[j]]*err
        Hnew = stop(L)
    require L,Hnew have shape [b] and L remains differentiable
    return L,Hnew,V
```

[Appendix A.4](https://proceedings.iclr.cc/paper_files/paper/2024/file/ad1d7a4df30a9c0c46b387815a774a84-Paper-Conference.pdf#page=16) sums two probabilities for each original class. This resembles confidence. The appendix leaves its conversion to low-is-easy difficulty uncertain. Here subtract the sum from two. With reversed views predicting $(0.8,0.2)$ and $(0.3,0.7)$ for original classes 0 and 1, the scores are 0.9 and 1.1. Store them on the original keys. The weight multiplies the loss of the view anchored at that key, including the partner target. Same-class pairs get identical scores from this formula. An odd batch's middle row pairs with itself. These mixtures depend on partner selection and lack the fixed-gradient guarantee. A simpler first test disables mixing for both arms.

The segmentation branch uses a fixed nonnegative auxiliary coefficient and one valid-pixel mean per image. With main losses $(1,3)$ and auxiliary losses $(0,2)$ on two annotated pixels at coefficient 0.4, the score is 2.4. A weight of two contributes 4.8 before the batch divisor. The [released segmentor](https://github.com/henryqin1997/mmsegmentation/blob/371ce6332b191761464191db63577e92496d68ce/mmseg/models/segmentors/base.py#L139-L180) averages entire returned maps, then adds the two scores. Verify whether the loss modules have applied coefficients already. Including ignored zeros changes the divisor.

In the [instruction example](https://github.com/henryqin1997/alpaca-lora/blob/387335bfd32892c72f6ef13c44e8596f684a5a8a/overload.py#L167-L191), only positive token losses enter the score and the backward mean includes the padded rectangle. For two rows with valid losses $(2)$ and $(1,1)$ and unit weights, zero padding gives $4/4=1$. Equal sequence weight here gives $(2+1)/2=1.5$. A valid-token mean would give $4/3$. Choose the objective first. Empty positive sets can invalidate the released score. The tutorial uses a supervision mask and aborts on empty rows. The [released tokenizer](https://github.com/henryqin1997/alpaca-lora/blob/387335bfd32892c72f6ef13c44e8596f684a5a8a/finetune_infobatch.py#L121-L157) pads on the left and by default includes prompt labels. For `[pad,A,B]` count only the prediction of B from A, just as for `[A,B]`. A target-only mask could train A from a padding position. Restore the ordinary forward with the fitted adapters at export. The training override reshapes the loss and writes scores even outside its labels check, so a label-free call cannot follow that path.

For [latent diffusion](https://github.com/henryqin1997/latent-diffusion-infobatch/blob/8483f00ecc5a092eb7cbfbc3c3a80f151ced1d14/ldm/models/diffusion/ddpm_infobatch.py#L1036-L1077), the example specializes the released vector loss to noise prediction with fixed variance. If $c=1$, $v=0$, $d=0$ and residuals are $(1,2)$, store 2.5 even when the weighted contribution is 5. Variation in noise and timestep can dominate the identity of the image. Check repeated measurements before trusting this ranking.

### Make the reductions and the clock agree

A pass is one trip through a frozen plan. An update consumes one global minibatch. The tutorial supports a pass horizon or a fixed update budget such as the segmentation experiment. The latter can truncate a pass at the cutoff to switch immediately to the full pool. It promises full **eligibility** there, with complete coverage only if enough updates remain. The exact pass expectation above concerns completed plans.

```text
# T positive integer passes or updates, delta in [0,1], B positive global
# batch size, R positive worker count. The host supports every batch size
# used, including a short last batch. Otherwise reject the plan before use.
# Pure named random streams derive from seed, e, j and operation, with no
# reset on a length query. Every rank sees one identical plan and state.
# Use global mixing before sharding. F acts as one global call, with joint
# normalization statistics, their backward derivatives and a single V.
# Empty workers participate with zero contributions. Use a single worker
# instead if the host cannot implement these global semantics.
# theta contains the host's parameters. Only the declared trainable group
# J receives gradients. Other weights stay fixed. U includes all mutable
# buffers. Momentum mu in [0,1), coupled decay wd >= 0, peak > 0.
# rate uses a cosine rise and fall. Progress is the end of the current step.
# p0=0 for fresh training. For an existing host with matching momentum
# and schedule, supply its velocity and completed phase p0 in [0,1).
# T in that case counts remaining passes or updates. The plan starts anew.
# mode is new, convert or resume. New and convert take a host with theta,U.
# A boundary contains theta,U,velocity,H,last,e,u,seen,lengths plus seed,
# data version, ordered keys, model layout and all configuration including p0.
# Validate seed and training metadata on resume. Invocation mode and the
# checkpoint path may change. Write atomically to a fresh destination.
# Keep the last good copy until the new copy has been validated.
# Never fall back silently to initialization.
rate(x):
    lo = peak / 25
    end = lo / 10000
    if x <= 0.3: return lo + (peak-lo)*(1-cos(pi*x/0.3))/2
    return end + (peak-end)*(1+cos(pi*(x-0.3)/0.7))/2

fit(initial_host, seed, mode, checkpoint):
    check configuration and stable key mapping
    if mode == resume:
        read checkpoint without writing
        require integrity, finite state, matching metadata, shapes and valid counters
        restore theta,U,velocity,H,last,e,u,seen,lengths from checkpoint
    else:
        theta = copy(initial_host.theta); U = copy(initial_host.U)
        if mode == convert: velocity = copy(initial_host.velocity)
        if mode == new: require p0 == 0; velocity = zeros_like(theta[J])
        H = ones keyed by I; last = values -1 keyed by I; lengths = []
        e = 0; u = 0; seen = 0
        require valid finite state and matching parameter groups
        save atomic pass boundary
    while (e if clock == passes else u) < T:
        active = (e if clock == passes else u) < floor(delta*T)
        S,w = plan(e,H,last,active)
        append size(S) to lengths
        batches = consecutive chunks of S of at most B, including final remainder
        n = size(batches)
        for j in 0..n-1:
            if clock == updates and (u == T or (active and u == floor(delta*T))):
                break
            K = batches[j]; b = size(K)
            x = (e + (j+1)/n)/T if clock == passes else (u+1)/T
            L,h,V = rows(K,theta,U,(seed,e,j))
            for rank a in 0..R-1:
                P[a] = positions a, a+R, ... below b
                f[a] = sum(w[K[l]]*L[l] for l in P[a])
                records[a] = [(K[l],h[l]) for l in P[a]]
            # One global derivative. Use SUM, with no additional rank averaging.
            g = grad(sum(f)/b, theta[J])
            pairs = gather(records, keep_integer_keys_separate=true)
            require exactly one finite value for every key of K and no other key
            v2 = mu*velocity + g + wd*theta[J]
            theta2 = copy(theta)
            theta2[J] = theta[J] - rate(p0 + (1-p0)*x)*v2
            require all ranks report success and valid finite L,h,V,g,v2,theta2
            atomically on every rank:
                theta,U,velocity = theta2,V,v2
                for (i,value) in pairs: H[i] = value; last[i] = e
                u += 1; seen += b
        e += 1
        save atomic pass boundary
    # Bind trained weights, adapters and buffers to the original label-free
    # host evaluation forward. Remove any training-only forward override.
    return frozen_evaluation_copy(theta,U), seen, u, lengths
# On failure (including a skipped step) discard work since the last good
# boundary and halt. Retry from that boundary with identical random streams
# only after resolving the cause. A changed configuration starts a new trial.

run(initial_host, seed, mode, checkpoint, queries):
    model,seen,u,lengths = fit(initial_host, seed, mode, checkpoint)
    result = empty ordered mapping
    # queries contain unique output keys and prepared evaluation inputs.
    # No gradients, buffer writes, labels, weighting or score table.
    for (id,input) in queries in requested order:
        out = model(input)
        check finite out
        if task == class: result[id] = first_argmax(out)
        if task == segmentation: result[id] = first_argmax(out.main, class_axis)
        if task == instruction: result[id] = softmax(out[last_real_position], class_axis)
        if task == diffusion: result[id] = out  # predicted noise for given latent,time,condition
    return model, result in requested order, seen, u, lengths
```

The host supplies the initialized network, normal training transformations and evaluation inputs. For language, the result is a next-token distribution for an unpadded prompt. For diffusion it is one denoiser prediction. Sampling a complete response or image stays with the original generation pipeline. The tutorial uses ordinary momentum descent throughout to isolate the sampler. It is not an exact reproduction of the task-specific optimizers.

For the earlier batch $(4,2,3)$, two workers receive keys $(4,3)$ and $(2)$. Local weighted sums are 5 and 0.8. The correct global loss is $5.8/3$. Averaging local means gives $(2.5+0.8)/2=1.65$. If the runtime [averages worker gradients](https://docs.pytorch.org/docs/2.9/generated/torch.nn.parallel.DistributedDataParallel.html), multiply each local sum by $R/b$ before that average. With row derivatives $(1,-2,0)$ in batch order the global gradient is $-1$. Starting at parameter 1 with zero velocity, no decay and current rate 0.1 gives 1.1. If that is the first evaluation logit and the other is 1.05, the returned class is 0. An overflow on either worker prevents both the score changes and the model update from surviving recovery. For example, a failure in the second batch of pass 2 rolls back the first batch too. Resume reads the boundary at $e=2$ before writing anything and regenerates both batches.

For eight passes with $\delta=0.875$, plans 0 through 6 are eligible, pass 0 is full, and pass 7 has fresh unit weights on every row. Two batches in pass 2 give schedule positions $2.5/8$ and $3/8$. Under an eight-update clock the eighth update comes from a new full pool even if the preceding plan had two batches left. For a cutoff of $7.5$ the tutorial uses seven eligible passes. Equation 8 uses a strict comparison to the unrounded cutoff. This explicit rounding choice reserves a complete tail when $\delta<1$.

## What the public sampler actually does

The [September 2024 package](https://github.com/NUS-HPC-AI-Lab/InfoBatch/blob/8bbb012c256c9eb4de3bb209f8a5e73899de8d02/infobatch/infobatch.py) and the paper agree on the feedback loop. These differences affect a reproduction.

- **Identities.** The package initializes scores to three versus one in the paper. Equal initial scores still give a full first plan. The iterator hook stores one active index vector. `update` copies detached losses, writes scores, multiplies losses by weights in place and averages over actual rows. A second fetch before that call can overwrite the mapping. A skipped optimizer step can leave new scores behind. Under distributed execution the gather packs integers with losses, then casts back to integers. A common 32-bit floating representation cannot distinguish consecutive keys beyond $2^{24}$. Keep identities integral end to end.
- **Counts.** `prune` clamps $q=1-r$ to $[0.1,1]$, takes $k=\lfloor qm\rfloor$ of $m$ low-score rows without replacement and weights by $1/q$. Under ideal uniform draws, inclusion is $k/m$ before sharding. For three rows and $q=0.5$, each is included with probability $1/3$ and receives weight 2, so its expected multiplier is only $2/3$. The tutorial uses 3. For one row the package takes zero. The [research variant](https://github.com/NUS-HPC-AI-Lab/InfoBatch/blob/8bbb012c256c9eb4de3bb209f8a5e73899de8d02/research/infobatch.py#L27-L44) treats `ratio` as retention directly. At 0.5 this difference is invisible.
- **Repeated rows.** The [linked ImageNet loader](https://github.com/henryqin1997/InfoBatch-ImageNet/blob/d6a77ccebf8612c2ee2c53f17034fbafa041195d/imagenet/infobatch_dataloader.py#L37-L53) uses [sampling with replacement](https://numpy.org/doc/stable/reference/random/generated/numpy.random.choice.html). With $k>0$ draws, expected count is $k/m$ and probability of any visit is $1-(1-1/m)^k$. Two draws among four rows give $1/2$ and $7/16$, respectively. Keeping every occurrence calls for $m/k$ per occurrence for an unbiased sum at fixed gradients. Deduplicating first would require the inverse visit probability instead. Repeated writes to one score also need an explicit reduction. The tutorial avoids repeats.
- **Epoch boundary.** `IBSampler` resets at construction and on each iterator request. With one iterator per epoch the first consumed counter is 1. Full plans start when the counter exceeds $\delta T$, and weights reset there only on equality with $\delta T+1$. For $T=10,\delta=0.875$ the first full counter is 9. No integer equals 9.75. An earlier weight of two can persist on a full plan. The [classification example](https://github.com/NUS-HPC-AI-Lab/InfoBatch/blob/8bbb012c256c9eb4de3bb209f8a5e73899de8d02/examples/cifar_example.py#L259-L275) also rebuilds its schedule from loader length before iteration can redraw the plan. Use the actual planned length. Its timer excludes testing and it tracks best test accuracy. For new selection reserve validation data.
- **Sharding.** `DistributedIBSampler` selects positions from a common shuffled list and by default trims it to a multiple of worker count. With $M=5,R=2$, uniform order gives each selected entry a further $4/5$ chance of surviving. For a full-sum estimate that factor belongs in inclusion too. Padding instead repeats positions. Exactly one index on a worker also makes `itemgetter` return a scalar where the wrapper expects an iterable. Even the nominal full tail can miss examples after trimming. Test tiny and uneven datasets before scaling out.

The [ImageNet distributed wrapper](https://github.com/henryqin1997/InfoBatch-ImageNet/blob/d6a77ccebf8612c2ee2c53f17034fbafa041195d/imagenet/infobatch_dataloader.py#L80-L201) has another timing risk. On first lookup, `DatasetFromSampler` materializes the sampler as a list. Exhaustion calls `reset`, which can draw the next list and mutate the weight array before the current rows are fetched. If the current list kept row 2 and the next keeps row 1 instead, row 2 can be fetched with unit weight. Whether workers see the old or new weights depends on when their dataset copies were made. Freeze the key and weight together. This is a code-path risk, with no evidence assigning it to the published scores.

The probabilities above describe randomized designs. The released iterator reseeds its generator from the counter. Replaying that seed fixes a particular draw. Additional iterator creation can advance the policy even when no optimizer step has occurred.

## Read the comparisons before choosing a policy

The paper uses “lossless” for outcomes close to the full-data result, sometimes with a small drop. The reported spreads lack a uniform run-count and uncertainty definition. No equivalence margin follows from overlapping numbers. The following are paper results, with accuracy in percent unless stated otherwise. [Tables 1–5](https://proceedings.iclr.cc/paper_files/paper/2024/file/ad1d7a4df30a9c0c46b387815a774a84-Paper-Conference.pdf#page=6) · [Figure 3 and Tables 6–9](https://proceedings.iclr.cc/paper_files/paper/2024/file/ad1d7a4df30a9c0c46b387815a774a84-Paper-Conference.pdf#page=8) · [Appendices A and E](https://proceedings.iclr.cc/paper_files/paper/2024/file/ad1d7a4df30a9c0c46b387815a774a84-Paper-Conference.pdf#page=15)

| Comparison | Observation | Consequence |
|---|---|---|
| CIFAR-10 and CIFAR-100, 18-layer residual network (ResNet-18), Table 1 | At the 30% column, InfoBatch ties 95.6 and 78.2. At 50% it gives 95.1 and 78.1. At 70% it gives 94.7 and 76.5. The last two columns per dataset match forward counts by changing duration. | Figure 1 shows 78.2 at 50% for the 100-class task. Prefer the budget-qualified table. The shortened full-data result at 70% is already 76.3 there. |
| ResNet-50 on CIFAR-100, Tables 4–5 | Soft pruning alone gives 79.9, adding only rescaling 80.3, adding only the full tail 80.0, combining both $80.6\pm0.2$ versus full $80.6\pm0.1$. With both operations and 33% pruned, random selection gives $80.5\pm0.2$. Above-mean pruning gives 80.5 at only 16% removed. | Keep the two operations together for a first trial. The 79.7 random baseline in Table 4 lacks the controls of Table 5. The extra value of loss targeting remains uncertain. |
| ImageNet-1K, ResNet-50, 90 epochs, eight A100 accelerators, Table 2 | Full $76.4\pm0.2$ in 17.5 hours. InfoBatch $76.5\pm0.2$ in 10.5 hours plus 0.0028 hours reported overhead. Upper-confidence selection gives $75.8\pm0.3$ in 10.5 hours plus 0.03 hours overhead. | About seven hours saved versus full training. The difference between selectors' overhead is about 98 seconds. The printed totals 140 and 84 match device-hours before rounding overhead, despite a node-hour label. |
| Other ImageNet recipes, Table 3 | The enhanced ResNet-50 recipe goes from 78.4 to 78.3 at 20.3% pruned, Swin-Tiny from 81.5 to 81.4 at 19%. Masked autoencoder pretraining of a base vision transformer for 300 epochs followed by 100 epochs of fine-tuning gives 82.9 versus 82.8 with 24.8% reported pruning. | Table 3 lists 40.5% pruning for the plain ResNet-50, Table 6 lists 40.9% saved, and Table 2 uses 40%. Do not transfer one time ratio to the other recipes or the entire pretraining and fine-tuning pipeline. |
| Other optimizers and images, Tables 7 and 10 | CIFAR-10 ResNet-50 accuracy shifts by at most 0.1 point across the four paired optimizer results, with 41.2–41.3% reported savings. Tiny-ImageNet goes from 63.5 to 63.4 at 41.3% saved. | Appendix A calls one optimizer Adam where Table 7 names AdamW. The result supports testing several optimizers, without establishing that rescaling acts identically in each. |
| Scene segmentation and face generation, Figure 3c and Table 8 | On ADE20K the Unified Perceptual Parsing network (UPerNet) with ResNet-50 reaches 41.12% mean intersection over union in 48,000 updates versus 40.7% in 80,000. On Flickr-Faces-HQ, latent diffusion gives Fréchet Inception Distance 7.70 versus 7.83, with about 27% reported savings. | The segmentation comparison measures updates. Appendix A.2 sets $\delta=0.85$, or 40,800 updates with pruning allowed under the tutorial clock. The generative experiment halves batch size and rate relative to the referenced setup and uses $\delta=0.825$. Figure 9's nine examples cannot verify distributional parity. |
| The seven-billion-parameter LLaMA language model, Table 9 | Dataset quantization first reduces about 52,000 Alpaca instructions to about 1,000. Adding InfoBatch changes 18.0 minutes to 14.4. Both printed averages are 26.3. HumanEval rises from 8.5 to 11.6 while all three other scores fall. | This isolates a 20% incremental time reduction, or $1.25\times$ speed. The abstract's tenfold combined claim lacks a full-corpus timed comparator here. The displayed entries average 26.4 and 26.35 for baseline and combined respectively. Read the printed averages as reported only. |

Figure 5 distinguishes scaled loss values from hypothetical extra copies. An integer multiplier duplicates a term in a sum at one model state. Repeated forward passes with new views, new batch statistics or intervening updates are different. In Figures 6–7 the low-loss peak grows and the long right tail raises the mean above many rows. At constant $r$, the skipped fraction can therefore rise toward 0.48. The plots end before a full-data tail is visible. Figure 8 shows broader results for rescaling alone. Its percentile control and the near-tie with rescaled random pruning caution against crediting the mean threshold alone.

## Adapt the recipe and decide whether it pays

**Start with the existing successful host.** Preserve all weights, prediction heads, normalization state, trainable groups and frozen layers. From a mid-run conversion retain momentum and the original schedule phase, start a fresh score table and take a full scoring pass. Apply the tutorial's pass counter only to the remaining horizon and map its progress $x$ to $p_0+(1-p_0)x$ for prior progress $p_0$ on the same curve. Use the unchanged host schedule if it differs. Disabling pruning resets all weights to one. With identical views, order, batching and arithmetic, the full pass has the same gradients and first update as the host using the same row reduction. Every active parameter can move immediately through gradient, decay or stored momentum. Sampling introduces no parameters, new symmetry or weight conversion. Disabling it later cannot restore the counterfactual optimizer history or normalization buffers. At export retain only the trained model and evaluation buffers.

**Choose the schedule with the sampler.** Section 3.1 starts with $r=0.5$ and $\delta=0.875$. Figure 3a deteriorates toward $r\ge0.6$ and panel b toward later cutoffs. These are CIFAR sweeps. The controller's actual saved fraction depends on group sizes. Keep $W=1$, $A=\infty$ and rescaling on initially. With unstable early scores, try the five full scoring passes used for Swin-Tiny in Appendix A.4. Its separate ten-epoch learning-rate warmup rises from $10^{-6}$ to 0.002 before cosine decline over the rest of 350 epochs. That is a different schedule from Figure 4.

For a concrete small-image comparison, use the public example's 200 passes as a trial horizon, global batch 128, momentum 0.9 and decay 0.0005 with stochastic gradient descent. Test the same peak 0.03 in both CIFAR-100 ResNet-18 arms first. Appendix A used 0.03 for the baseline and **0.05 for InfoBatch**. Test both peaks on both arms with equal selection effort. For spikes in update norms as $M/N$ falls, lower the peak or reduce $r$ before extending training. The tutorial fixes momentum and takes the example's rate divisors and 30% rise as design choices. It does not duplicate every scheduler default. Appendix A's peaks of 5.2 for CIFAR-100 ResNet-50 at batch 256 and 6.4 on ImageNet at batch 1,024 are for layer-wise adaptive rate scaling. Do not apply them to ordinary momentum descent. [Example arguments](https://github.com/NUS-HPC-AI-Lab/InfoBatch/blob/8bbb012c256c9eb4de3bb209f8a5e73899de8d02/examples/cifar_example.py#L43-L64)

The [ImageNet script](https://github.com/henryqin1997/InfoBatch-ImageNet/blob/d6a77ccebf8612c2ee2c53f17034fbafa041195d/imagenet/prune_experiment_unsup.py#L47-L53) initially supplies momentum zero and decay $10^{-5}$, unlike the general settings in Section 3.1. Its scheduler can subsequently change momentum. The [optimizer](https://github.com/henryqin1997/InfoBatch-ImageNet/blob/d6a77ccebf8612c2ee2c53f17034fbafa041195d/imagenet/lars.py#L80-L117) scales a tensor's rate inversely with a term including the gradient norm and clips the gradient after adding decay. A larger gradient can thus trigger a smaller rate or clipping. An argument about a constant learning rate cannot by itself explain the observed accuracy.

**Limit how long scores can go stale.** If an old easy score conceals new errors, set $A=2$ as an unmeasured trial. A key last visited in pass 1 can be skipped in passes 2 and 3. At pass 4 the eligibility check removes it from the pruning pool. It returns with weight one, and its new unweighted loss decides eligibility in pass 5. This requires one integer per example and extra visits. Unlike uncertainty bonuses or full rescoring, it directly limits consecutive omissions in completed passes. Compare at equal total time against simply lowering $r$ and against random selection. Reject it if extra visits remove the speed advantage without reducing stale errors or improving held-out performance in vulnerable groups. A later [study of critical training periods](https://arxiv.org/pdf/2506.15954#page=8) also varies pruning timing and restores augmentation. That combination motivates a timing control but cannot isolate the effect of this age limit.

**Measure actual work.** The mean, comparison, draw and shuffle take linear work in $N$ per pass. Persistent scores alone take $4N$ bytes in 32-bit storage. Weights, ages, ordered keys, temporary lists and replicated copies cost more. The percentile variant may incur further selection or sorting work. Table 11 times mean, percentile and sort on 1.28 million entries at 1.2, 13.0 and 123.4 milliseconds. These are individual operations. Log true fetched rows, completed updates, padding, idle time, communication of scores and gradients, checkpointing, evaluation and end-to-end elapsed time. A completed plan of size $M$ needs $\lceil M/B\rceil$ updates. No separate scoring forward pass or additional inference work is required. Long token sequences or costly views can make saved row counts poor time estimates.

**Keep or reject.** Compare full training, a shorter full-data schedule with its decay compressed to the budget, uniform dynamic sampling with the same planned counts and correction, then loss-guided sampling. For the uniform control replay the guided plan lengths with fresh uniform subsets of that size and weight $N/M$ per retained key. Charge any pilot to development. In a timing comparison also measure replay without score gathering, since that control never consults scores. Use the same validation schedule and log the added evaluation time in every arm. Table 12 favors InfoBatch over fewer full passes by 0.4 and 1.2 points on the two CIFAR datasets. Separate the unchanged-recipe result from equal-budget retuning. A failed search can reflect a poor schedule or too little exploration as well as a weak selection rule. Compare matched seeds, validation quality at the time limit, time to the target, per-group errors and spread. Set acceptable losses in advance and evaluate the chosen recipe on untouched test data. If uniform sampling matches it at lower cost, the score table has not earned its cost. High loss can reflect bad labels. If the task requires identifying label errors, consider [trusted-set reweighting](learning-to-reweight-2018-robust-training.md). A one-pass stream of previously unseen keys supplies no prior loss to exploit.

## Scope and independent review

All worked examples are analytical. No training, distributed execution or experimental reproduction was performed here.
