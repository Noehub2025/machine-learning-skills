# VICReg: variance, invariance and covariance in a joint embedding

Adrien Bardes, Jean Ponce and Yann LeCun, ICLR 2022. The supplied version is arXiv v3, January 28, 2022. [Paper and appendices](https://arxiv.org/pdf/2105.04906v3)

## Conclusion and scope

Variance-Invariance-Covariance Regularization (VICReg) trains an encoder on pairs of observations known to describe the same object. It asks their expanded feature vectors to agree, each coordinate to vary across objects, and different coordinates within a branch to have small covariance. The variance floor gives a cost to mapping every object to the same vector. The covariance penalty makes it expensive to duplicate a useful coordinate many times. Only the agreement term needs both views at once. This lets two branches process different modalities and use distinct networks as long as their final embedding coordinates are compatible.

For single-view transfer, export the encoder before the expander. For cross-modal retrieval, preserve both maps into the common comparison space. A batch must contain varied objects, and the positive pairing must preserve what the downstream user needs. Nothing in the variance or covariance penalties distinguishes semantic variation from device identity or acquisition noise. The paper demonstrates that the objective can train competitive features without a momentum teacher, explicit negatives or a predictor. Its best image recipe still uses a large expander, hidden batch normalization and extensive training. [Paper §§2–6](https://arxiv.org/pdf/2105.04906v3)

## Construction and evidence

**What changed.** In Barlow Twins, the model standardizes each output coordinate across the batch, forms a *cross*-correlation matrix between views and drives that matrix toward the identity. VICReg retains the redundancy-reduction idea and the nonlinear expander, but makes three independently weighted choices. It aligns the raw paired coordinates by squared error, applies a one-sided lower bound to each branch's standard deviations, and penalizes off-diagonal entries of each branch's own unstandardized covariance. The hinge uses standard deviation because the derivative of variance falls proportionally with the displacement from the mean. Whitening-MSE instead transforms the features before matching. Bootstrap Your Own Latent (BYOL) and SimSiam use asymmetric prediction targets. A model can also learn useful features by contrasting different training examples directly. These alternatives differ in both the objective and how information or gradients pass between branches. [Barlow Twins](https://arxiv.org/abs/2103.03230) · [Paper §§2–4 and Appendix B](https://arxiv.org/pdf/2105.04906v3)

**Reading the figures.** In Figure 1 one image produces two augmented views. Each goes through its encoder and expander; the cross-branch arrow links corresponding final embeddings, while the variance and covariance arrows return to the same branch. The repeated boxes indicate functions that *can* share weights. Figure 2 puts the same drawing beside seven alternatives and makes the location of standardization, an extra predictor, or a stopped target visible. Figure 3 plots accuracy against pretraining duration separately for BYOL and SimSiam. The BYOL gain from adding variance decreases from about 0.9 points at 100 epochs to 0.2 at 1,000. Figure 4 shows that the pre-expander BYOL representation spread recovers sooner with the added penalty. Figure 5 uses a log scale for BYOL and linear scale for SimSiam. Its Eq. 9 averages **squared** off-diagonal correlations of standardized representations over both views. The lower late BYOL curve and nearly overlapping SimSiam curves are diagnostics. Neither proves that reducing this diagnostic causes a downstream gain. [Paper Figs. 1–5 and Eq. 9](https://arxiv.org/pdf/2105.04906v3)

| Question | Observation | Consequence |
|---|---|---|
| Does the three-term loss help? | Table 7, 100-epoch ImageNet ablation. Alignment alone and alignment plus covariance collapse in the tested settings. Alignment plus variance reaches 57.5% frozen top-1. The three-term recipe at $(25,25,1)$ reaches 68.6%. The three nonzero coefficients $(1,1,1)$ collapse. | The floor and redundancy penalty serve different purposes. The 11.1-point difference also changes coefficients and cannot be assigned entirely to covariance in isolation. |
| What does a full recipe achieve? | Table 1, ResNet-50 after 1,000 epochs. VICReg scores 73.2% frozen ImageNet top-1, equal to Barlow Twins, against BYOL's 74.3%. Fine-tuning VICReg with 1% or 10% of labels gives 54.8% or 69.5%. Three initializations varied by under 0.1 point on the linear result. The authors did not repeat every transfer or semi-supervised experiment this way. | Keep frozen, fine-tuned and low-label protocols separate. Equal aggregate accuracy does not establish identical representations. |
| Can the branches differ? | Table 5, 100 epochs. With two ResNet-50s, tied versus independent weights give 68.6/66.5% for VICReg, 68.7/64.2% for Barlow Twins. Different ResNet-50/101 branches give 68.1/65.3% for the respective methods. | Weight sharing is optional and changed performance here. Asymmetry also changes available capacity and optimization. |
| Does it transfer beyond image augmentation? | Table 3, Microsoft COCO 5K retrieval. With a ResNet-152 image encoder and word embedding plus gated recurrent unit for captions, the paper lists VICReg image-to-text/text-to-image recall at one as 33.6/45.2%, Barlow Twins as 31.4/42.9%, and VSE++ as 30.3/41.3%. ESC-50, Table 6, pairs raw waveforms with their mel spectrograms; frozen linear top-1 is 78.4% vs 75.4% for Barlow Twins on the reported 1,600/400 split. | Use the published direction labels for Table 3. The audio inputs are two representations of one recording. Matched positive identity is essential to both examples. |
| How much comes from optimization and width? | Tables 12–13, 100 epochs. Increasing the hidden **and** output widths from 256 to 8,192 moves 55.9% to 68.6%. Batch sizes 128, 512, 2,048 and 4,096 reach 67.3, 68.2, 68.6 and 67.8%, with base learning rate retuned. Garrido et al. later report that the same wide projector and tuned temperature 0.15/base rate 0.5 let SimCLR reach 68.6% at 100 epochs. Their Table S5 online linear evaluation gives 61.36% for tuned 256-dimensional VICReg, or 65.01% with a larger projector and that output width. | Match projector capacity, final width, compute, augmentations and optimization search before attributing a ranking to a particular loss. |

The paper's own BYOL and SimSiam reimplementations in Table 4 give 69.3 to 70.2 and 67.9 to 68.1% when variance regularization is added. Adding covariance as well yields 69.5 and 67.6%. Appendix C.4 uses variance weight 1 and covariance weight 0.01 in those experiments; the regularization acts on expander outputs, upstream of the predictor. This is evidence about adding penalties to those training recipes. It does not justify deleting their teacher or stop-gradient without an independently controlled experiment. Original Table 2 also tests transfer beyond ImageNet labels. Frozen iNaturalist18 top-1 is 47.0% for VICReg versus 46.5% for Barlow Twins. After COCO detector/segmenter fine-tuning, VICReg gives 39.4/36.4 average precision versus 40.0/36.7 for Barlow Twins. For localization, VICRegL later adds matching of spatial features to global alignment. Its modified supervision and evaluation are separate from the original global image recipe. [Paper §§5–6 and Appendices C–E](https://arxiv.org/pdf/2105.04906v3) · [Garrido et al., §5 and Fig. 1](https://arxiv.org/pdf/2206.02574) · [VICRegL](https://arxiv.org/abs/2210.01571)

## Implement the method

### 1. Compute branch statistics on actual objects

Inputs are a finite matrix $Z\in\mathbb R^{n\times d}$ with $n\ge2$ paired observations and $d\ge1$ features, threshold $\gamma>0$ and $0<\epsilon<\gamma^2$. Rows are examples within one branch. Columns are raw expander coordinates. All covariance sums count ordered pairs $j\ne k$; the divisor is $d$, even when $d=1$. The code below uses observed global $n$ throughout. For a literal release replay, use its configured global count in the covariance denominator only, as described below.

~~~text
BRANCH(Z, gamma, epsilon, covariance_mode):
    n,d = shape(Z)
    require n >= 2 and d >= 1
    H = Z - column_means(Z)
    e[j] = sum over i of H[i,j]^2                 # one entry per coordinate
    std[j] = sqrt(e[j]/(n-1) + epsilon)
    V = sum over j of max(0, gamma-std[j]) / d
    if covariance_mode == "feature":
        C = transpose(H) times H / (n-1)
        Cpen = sum over j,k with j != k of C[j,k]^2 / d
    else if covariance_mode == "sample":
        Cpen = SAMPLE_COVARIANCE_COST(H,e)        # block 5; same target
    else: reject unknown covariance_mode
    return V,Cpen
~~~

The active hinge derivative for a feature is $-(z_{ij}-\bar z_j)/[d(n-1)\sqrt{s_j^2+\epsilon}]$, where $s_j^2$ is its sample variance. A small nonconstant perturbation experiences an amplifying gradient relative to a plain variance penalty when its standard deviation is small. At exact constant rows the numerator is zero. For $\gamma=1,\epsilon=10^{-4}$ the branch has a positive hinge cost of 0.99 per collapsed coordinate and zero feature gradient there. If both branches produce the same constant, all three loss gradients vanish. At the hinge boundary the released rectifier takes zero derivative. Below-threshold rows can escape by already having unequal outputs; the penalty does not guarantee escape from an exactly symmetric initialization. For $d>n-1$, a centered batch has rank at most $n-1$. Every coordinate cannot have positive variance and be orthogonal to all others in that batch. Also, zero covariance alone leaves nonlinear dependencies possible. [Paper Eqs. 1–4 and Appendix A](https://arxiv.org/pdf/2105.04906v3)

### 2. Combine both views without losing a gradient

Inputs are row-aligned local $Z_a,Z_b$ from the two branches and a data-parallel group of $W$ workers with the same positive local row count. Each global object pair occupies the same rank and local position in both branches. Write $n$ for the actual total rows, $d$ for common width, and $\lambda,\mu_a,\mu_b,\nu_a,\nu_b$ for the five nonnegative loss weights. The release uses $(25,12.5,12.5,1,1)$. GATHER concatenates rank-ordered rows on **every** worker. Its backward and the framework's parameter-gradient averaging are part of the contract. All workers execute the same collectives. For single-worker training each collective is the identity.

~~~text
GATHER.forward(local_Z, rank):
    return concatenate equal-size shards from all workers in rank order

GATHER.backward(upstream_gradient_on_this_worker, rank):
    G = elementwise SUM across workers of upstream_gradient_on_this_worker
    return rows of G belonging to rank

LOSS_ON_WORKER(Za, Zb, weights, gamma, epsilon, covariance_mode):
    I_local = sum over local pairs i and features j of (Za[i,j]-Zb[i,j])^2
              / (local_rows*d)
    A = GATHER.forward(Za, rank)
    B = GATHER.forward(Zb, rank)
    Va,Ca = BRANCH(A,gamma,epsilon,covariance_mode)
    Vb,Cb = BRANCH(B,gamma,epsilon,covariance_mode)
    return lambda*I_local + mu_a*Va + mu_b*Vb + nu_a*Ca + nu_b*Cb

PARALLEL_GRADIENT():
    each worker backpropagates its own returned loss once, using GATHER.backward
    for every distinct trainable parameter:
        average its accumulated parameter gradient across W workers exactly once
    return averaged parameter gradients
~~~

Let the two rows of branch A be $(-1,-1),(1,1)$, and let B add $(1,0)$ to every row. The raw coordinate-mean alignment loss is $1/2$, while comparing centered rows would give zero. Both sample covariance matrices have diagonal and off-diagonal entries 2. Each covariance penalty is $(2^2+2^2)/2=4$ and both hinge penalties vanish. The returned loss on a full batch at release coefficients is $25/2+8=20.5$. With one row on each of two workers, the release first computes local alignment but gathers both rows before measuring variance. The duplicated global regularizer produces two copies of each row's derivative at the gather's backward sum. The final parameter-gradient average cancels this factor. A detached gather loses this update; returning only local gradient slices without the sum weakens the regularizer by $W$. The image-gradient signs from alignment go in opposite directions on the two branches. With a shared encoder its parameter gradients add by the chain rule. [Training loss and projector](https://github.com/facebookresearch/vicreg/blob/4e12602fd495af83efd1631fbe82523e6db092e0/main_vicreg.py#L184-L232) · [Gather adjoint](https://github.com/facebookresearch/vicreg/blob/4e12602fd495af83efd1631fbe82523e6db092e0/main_vicreg.py#L307-L323)

**Three source conventions.** Equation 5 averages squared vector norms over images, which gives 1 in the example. Appendix A and the released program also divide by $d$ through coordinate-mean squared error. Eq. 6 and Appendix A sum both variance penalties. The release averages them, while retaining the **sum** of the two covariance penalties. If both views have one strong coordinate and one constant coordinate, then $V_a=V_b=0.495$ at the default threshold and stabilizer. The appendix variance contribution at $\mu=25$ is 24.75; the release gives 12.375. In the release, variance uses observed sample counts but covariance divides by the configured global batch size minus one. The loader uses a distributed sampler and does not drop the final incomplete batch. In the two-row example, a configured size of four gives off-diagonal $2/3$ and a combined covariance cost $8/9$ on that step, instead of 8. To reproduce the intended global objective with the supplied pseudocode, use observed $n$, synchronized equal-length shards and skip an $n<2$ batch **before** any train-mode forward or optimizer update. In exact release comparisons use full global batches or explicitly reproduce its short-batch convention. [Paper Eqs. 5–6 and Appendix A](https://arxiv.org/pdf/2105.04906v3) · [Release data loader](https://github.com/facebookresearch/vicreg/blob/4e12602fd495af83efd1631fbe82523e6db092e0/main_vicreg.py#L92-L115) · [Release loss](https://github.com/facebookresearch/vicreg/blob/4e12602fd495af83efd1631fbe82523e6db092e0/main_vicreg.py#L194-L220)

### 3. Train the shared or independent branches and evaluate the encoder

Inputs are a stream of matched observation pairs with stable pair IDs, two encoder/expander pairs $(f_a,h_a),(f_b,h_b)$ and the block 2 settings. For image pretraining draw two independent crops for every image ID. A tied branch reuses the exact same parameter and normalization-buffer objects. Untied branches have their own parameters and buffers but emit the same width $d$ in their expanders. The optimizer is Layer-wise Adaptive Rate Scaling (LARS) for the published ImageNet recipe. Initialize momentum to zero for each distinct parameter. A finite-gradient update below uses momentum 0.9, trust coefficient 0.001 and weight decay $10^{-6}$. The schedule takes the training step, counts warmup and total scheduled steps, and returns the learning rate as specified below. The portable finite-update guard below is stricter than the released mixed-precision caller. ANY_WORKER is a shared Boolean OR. If an attempt is rejected, every worker restores the normalization buffers saved immediately before forward, clears partial gradients, discards staged updates and stops with a failed-step status. Parameters and optimizer momentum survive at their last committed values.

~~~text
TRAIN(pair_batches, fa,ha,fb,hb, settings):
    for each scheduled training step and matched local pair batch:
        verify matching pair IDs and synchronized equal shard sizes on all workers
        if global row count < 2: skip before any forward pass
        save pre-forward normalization buffers; set both branches to training mode
        Za = ha(fa(left_inputs))
        Zb = hb(fb(right_inputs))                  # second call if tied
        clear gradients of the union of trainable parameters
        L = LOSS_ON_WORKER(Za,Zb,weights,gamma,epsilon,covariance_mode)
        if ANY_WORKER(L or updated buffers nonfinite): reject attempt collectively
        gradients = PARALLEL_GRADIENT()            # differentiates L
        if ANY_WORKER(any present gradient nonfinite): reject attempt collectively
        lr = schedule(current scheduled step)
        make an empty map for candidate parameter and momentum tensors
        for each distinct trainable parameter p with gradient g:
            u = g
            if p is not one-dimensional:
                u = g + weight_decay*p
                if norm(p)>0 and norm(u)>0: u = u * (0.001*norm(p)/norm(u))
            candidate_momentum[p] = 0.9*momentum[p] + u
            candidate_value[p] = p - lr*candidate_momentum[p]
        if ANY_WORKER(any candidate tensor nonfinite): reject attempt collectively
        commit all candidate values and momenta, leaving unused parameters untouched
    return SUCCESS((fa,ha),(fb,hb), including learned normalization buffers)

FIT_AND_SCORE(f_from_successful_training, labelled_fit, heldout, mode):
    f = f_from_successful_training
    attach a new linear classifier on f's pre-expander representation
    for the prescribed supervised epochs and labelled fitting batches:
        if mode is frozen: put f in eval mode and update only the classifier
        if mode is fine-tune: train f and update f plus classifier in separate rate groups
        apply the designated optimizer to cross-entropy of classifier(f(images))
    switch f and classifier to eval mode; preprocess heldout deterministically
    return mean top-1 correctness on heldout and trained f plus classifier
~~~

With two tied branches the same map can receive nonzero gradients from both outputs on its first batch. The two calls also update shared batch-normalization running buffers in sequence. Combining the two sets of views into one normalization batch can change outputs and buffers. With independent branches, alignment sends each toward the other's current output and each branch receives its own distributional penalty. No trained anchor is detached. The first released learning-rate value is zero, so that first finite batch can change normalization and momentum state while leaving parameters unchanged. Later steps move parameters. For transfer, a 2,048-wide ResNet-50 representation gives a 2,048-input classifier even though the pretraining expander produced 8,192 coordinates. A frozen encoder keeps its normalization statistics fixed throughout probe fitting. [Image training and export](https://github.com/facebookresearch/vicreg/blob/4e12602fd495af83efd1631fbe82523e6db092e0/main_vicreg.py#L92-L181) · [LARS update](https://github.com/facebookresearch/vicreg/blob/4e12602fd495af83efd1631fbe82523e6db092e0/main_vicreg.py#L245-L300) · [Evaluation caller](https://github.com/facebookresearch/vicreg/blob/4e12602fd495af83efd1631fbe82523e6db092e0/evaluate.py#L233-L249)

The reference image model has two 8,192-unit affine/normalization/ReLU hidden layers and an 8,192-unit linear output with no bias or output normalization. The original 1,000-epoch run uses a global batch of 2,048 and peak learning rate $0.2(2048/256)=1.6$. Warm up linearly from zero for ten epochs, then use cosine decay. Section 4.2 quotes a final 0.002. The released schedule at step $s$ uses $\eta_{\max}s/S_w$ before warmup ends and $\eta_{\min}+(\eta_{\max}-\eta_{\min})(1+\cos(\pi(s-S_w)/(S-S_w)))/2$ afterward, with $\eta_{\min}=0.001\eta_{\max}$, $S_w$ warmup steps and $S$ total steps. Its endpoint limit at that batch is 0.0016. The 100-epoch ablations use base rate 0.3, with additional adjustment for smaller batches. The release uses synchronized batch normalization, mixed precision and a loss scaler. On overflow its scaler skips the parameter/momentum update; the attempted forward already updated training buffers, and the loop advances the scheduled step. Its epoch checkpoint saves model and optimizer, while a resumed run creates a fresh loss scaler. It exports backbone weights separately. [Paper §4.2 and Appendix C.4](https://arxiv.org/pdf/2105.04906v3) · [Release caller](https://github.com/facebookresearch/vicreg/blob/4e12602fd495af83efd1631fbe82523e6db092e0/main_vicreg.py#L117-L181)

Appendix C.1 describes symmetric blur/solarization probabilities 0.5/0.1 for both crops. The release applies blur at 1.0/0.1 and solarization at 0.0/0.2 respectively. Both pipelines crop and resize to 224 pixels, flip, jitter color, gray and normalize. The appendix's prose area range 0.08–1.0 conflicts with its parenthetical example ending at 0.1. The release invokes the standard random resized crop default. State which transform pair was used. For a frozen ImageNet probe Appendix C.2 uses 100 epochs of stochastic gradient descent, rate 0.02, weight decay $10^{-6}$ and batch size 256. For 1%/10% semi-supervised probes it fine-tunes 20 epochs with separate backbone/head rates of 0.03/0.08 and 0.01/0.1, respectively. [Paper Appendix C](https://arxiv.org/pdf/2105.04906v3) · [Released transformations](https://github.com/facebookresearch/vicreg/blob/4e12602fd495af83efd1631fbe82523e6db092e0/augmentations.py#L37-L89)

### 4. Train paired modalities and return ranked gallery IDs

Inputs are training records with a pair ID and two observed modalities, two independent encoders and two heads mapping into a common width, a disjoint query and gallery split with stable IDs and known positive sets, and integer $k\ge1$. This portable retrieval realization uses the squared Euclidean distance trained by the alignment term; the paper references the VSE++ setting without releasing a complete VICReg retrieval caller, scorer or branch-specific coefficient values. Fix the scoring convention before evaluation. Pair IDs identify training rows, so two captions of the same image can have different pair IDs. Query/gallery item IDs identify results. Each gallery contains one row per candidate ID. Reversing direction swaps query/gallery roles and uses the corresponding many-to-one or one-to-many positive map.

~~~text
PAIRED_RETRIEVAL(train_records, branch_a, branch_b, queries, gallery, positives, k):
    define PAIRED_BATCHES():
        for each training batch sampled as whole paired records:
            pack left and right in the same pair-ID order, preserving repeated object references
            yield this aligned batch with its IDs
    trained = TRAIN(PAIRED_BATCHES(), independent branches, selected settings)
    if trained is FAILED: return failure status and no ranked results for either direction
    (fa,ha),(fb,hb) = trained.branches
    freeze both encoders and heads in evaluation mode
    result = empty map keyed by direction
    for each direction A-to-B and B-to-A:
        choose query set, gallery, positive map and branch encoders for this direction
        if query set is empty or gallery is empty:
            result[direction] = unavailable("empty query or gallery")
            continue
        if any query has no labelled positive present in this gallery:
            result[direction] = unavailable("incomplete positive coverage")
            continue
        embed query and gallery records by the matching trained h(f(input))
        ranked = empty map; hits = empty list
        for each query ID q:
            sort unique gallery IDs by increasing squared distance from q,
                breaking exact ties by candidate ID
            ranked[q] = first min(k, gallery size) IDs in that order
            append 1 to hits if ranked[q] intersects positives[q], else append 0
        result[direction] = (ranked, mean(hits))
    return result
~~~

For one image with ID 12, suppose captions with IDs 40 and 41 are positives and both lie at squared distance 1. A distracting caption 27 at distance 1 sorts first under the stated convention: recall at one is zero, recall at two is one. In the reverse direction captions 40 and 41 independently map to image 12. Counting every returned caption as a unique correct image would change the metric. The caller reports a direction as unavailable when its gallery is empty or lacks a positive for any query. It still evaluates the other direction where possible, and it never improves recall by silently dropping queries. The published protocol uses an image ResNet-152 and a word embedding followed by a gated recurrent unit. The different input widths and branch designs are compatible after projection. Treating unpaired images and captions as corresponding rows applies a training signal that expressly removes their differences, regardless of how well marginal covariance is controlled. The paper reports separate regularization weights by branch. For a new paired corpus begin with the symmetric release weights, then compare branch-specific weights on a source validation set with identical fit budgets. A pretrained single-image classifier without a text encoder or common head cannot directly serve this retrieval operation. [Paper §5.3 and Table 3](https://arxiv.org/pdf/2105.04906v3) · [Original retrieval protocol](https://arxiv.org/abs/1707.05612)

For ESC-50 the first encoder is a one-dimensional ResNet-18 with output width 384 for the waveform. The second is a ResNet-18 with output width 512 for the normalized, one-channel mel spectrogram. Their heads must bring the two into a common space for training. The paper uses AdamW at 0.0005 for 100 epochs. A deployment receiving only spectrograms can export that encoder and fit the classifier from block 3. The pinned image release does not supply the audio heads or their exact widths. Choose and record the common width for a new trial, and compare the frozen result with a supervised spectrogram encoder and a matched-pair baseline. [Paper Appendix D.2](https://arxiv.org/pdf/2105.04906v3)

## Limits, cost and a practical modification

The regularizer only sees minibatch statistics. A batch dominated by one acquisition site can make a site-specific variation look useful. Duplicate crops counted as independent objects distort the variance estimate. A positive pair that changes the class or removes a small target makes alignment work against the downstream task. A shared encoder with ordinary hidden batch normalization also changes as view batches change. A useful deployment comparison fixes the producer of positive pairs, stratifies sampling by source, holds related recordings or images out together, and evaluates both frozen accuracy and out-of-source accuracy at fixed label budget. Monitor the fraction of below-floor coordinates, off-diagonal squared energy and a downstream probe. A model can have perfect second moments and still encode an irrelevant pairing shortcut. A locality-sensitive task can compare global VICReg with a local-matching method at the same resolution and budget. [Paper §§4–6](https://arxiv.org/pdf/2105.04906v3) · [Later local-feature extension](https://arxiv.org/abs/2210.01571)

For each branch, gathering costs $O(nd)$ local storage per worker for the full embedding. Forming full feature covariance costs $O(nd^2)$ arithmetic and $O(d^2)$ covariance storage, in addition to the encoder and expander. Its reverse pass must propagate into the gathered embeddings. At $d=8192$ a single dense float32 matrix occupies 256 MiB; live forward/backward memory can be larger. At inference a frozen classifier needs one backbone and head, and retrieval can precompute the gallery embeddings from the other branch. Appendix E reports 11 hours per 100 epochs and 11.3 GB peak per GPU for VICReg on 32 Tesla V100s, against 12 hours and 11.3 GB for Barlow Twins. Table 14 juxtaposes these timings with recipe-level accuracy; the 100-epoch VICReg ablation gives 68.6%, while 73.2% is the long-run result. The authors suggest the one-hour difference could arise from implementation. [Paper Tables 7 and 14, §§4.2 and 5.1](https://arxiv.org/pdf/2105.04906v3)

### 5. Use a smaller covariance calculation when the expander is wide

Inputs are the already centered global $H\in\mathbb R^{n\times d}$ and its column squared norms $e_j$ from BRANCH. The candidate uses $\|H^\top H\|_F^2=\|HH^\top\|_F^2$ and subtracts $\sum_j e_j^2$ to remove the feature diagonal. The sample Gram matrix $HH^\top$ includes **its own diagonal**. Garrido et al. derive the related sample/feature duality. Using it here as an implementation alternative preserves the original within-branch objective in real arithmetic. Choose a tile width $b\ge1$. The example uses float64 accumulation for the subtraction and a conservative near-cancellation fallback. Keep every operation connected to the original features when differentiating.

~~~text
SAMPLE_COVARIANCE_COST(H,e):
    n,d = shape(H)
    if d == 1: return differentiable zero
    if n < d:
        X = H converted to wide accumulator precision
        F = sum of squares of entries of (X times transpose(X))
        diag = sum over columns j of (sum over i of X[i,j]^2)^2
        delta = F - diag
        if F and delta are finite and delta > 1e-8*max(F,diag):
            return delta / (d*(n-1)^2)
    total = 0
    for each consecutive feature tile J of width at most b:
        for each consecutive feature tile K of width at most b:
            tile = transpose(H[:,J]) times H[:,K] in wide precision
            total += sum(tile[a,c]^2 for global feature IDs J[a] != K[c])
    return total / (d*(n-1)^2)

COMPARE_COVARIANCE_PATHS(frozen_batches, checkpoints, repeats):
    for each matched checkpoint and fixed complete pair batch:
        make identical copies of model, buffers and random-generator state
        evaluate LOSS_ON_WORKER with feature mode on one and sample mode on the other
        if ANY_WORKER(either loss nonfinite): reject both traces and stop before benchmarking
        backpropagate each once using PARALLEL_GRADIENT, with identical worker topology
        for each parameter, compare whether its gradient is present in each arm
        if ANY_WORKER(presence differs or any present gradient nonfinite):
            reject both traces and stop before benchmarking
        compare losses and all pairs of present gradients with finite arithmetic
        also run both BRANCH modes on a shared nonzero-covariance feature fixture,
            comparing each covariance value and its gradient with respect to the input fixture
        if ANY_WORKER(any compared value, gradient or difference nonfinite):
            reject both traces and stop before benchmarking
        if ANY_WORKER(any difference exceeds prespecified absolute/relative tolerances):
            reject substitution and stop before benchmarking
        retain the completed paired comparisons
    for both modes under identical hardware, precision and update settings:
        perform equal warmup and timed full TRAIN updates on matched data
        after each warmup or timed update:
            if ANY_WORKER(update failed):
                discard measurements for both arms and return rejection with failure reason
            if update committed and is timed: record synchronized time and peak memory
    return tolerances, discrepancies and completed paired measurements
~~~

For the centered rows $(-1,1,0),(1,-1,0)$, the sample Gram has entries $(2,-2;-2,2)$, squared sum 16. The squared feature diagonal sums to 8. The resulting covariance penalty is $8/3$, equal to the two off-diagonal feature values of $-2$ squared and divided by three. Dropping the diagonal of the *sample* Gram before the subtraction would yield zero here. With nearly orthogonal feature columns, subtracting large close sums can lose a small penalty, so the alternate path directly sums squared off-diagonal entries in feature tiles. Tile accumulation must exclude only entries having the same global feature ID. The threshold for cancellation is a proposed numerical guard. For the equivalence test, prespecify tolerances $a,r$ for the chosen precision and check every compared scalar with $|u-v|\le a+r\max(|u|,|v|)$ after checking both inputs, the difference and bound are finite. If a nonfinite input or intermediate still gives a nonfinite loss or gradient, reject that step before updating parameters and diagnose the input or precision. For a failure trace, finite float64 features with centered rows $(-10^{200},-10^{200}),(10^{200},10^{200})$ overflow when squared. A subtraction such as infinity minus infinity can yield NaN, which fails an ordinary greater-than comparison. The comparator rejects nonfinite values in either arm before testing tolerances. No timing or accepted substitution can follow that failure. The nonzero fixture above independently exercises both the covariance value and its feature gradient.

Both timing arms must use the same update protocol. Staging new parameter and momentum tensors in the portable caller adds $O(P)$ peak storage for $P$ trainable parameters, plus a copy of running buffers, independent of the selected covariance method. The sample path takes $O(n^2d)$ work plus $O(n^2)$ Gram space when $n\ll d$. The tiled fallback takes $O(nd^2)$ work; a streaming or recomputing backward is needed to keep its temporary tile storage bounded by $O(b^2)$ over a complete update. A generic automatic-differentiation loop may save intermediate tiles. The exact change requires no weight conversion, optimizer reset or new views. Keep the original peak rate, warmup and decay during equivalence tests. Adopt it only after gradient agreement and a worthwhile measured reduction in memory or step time at the intended $n,d$; otherwise the direct feature path is simpler. This report supplies an analytical example and a test design. Training, numeric tolerance validation, throughput and downstream effects remain unmeasured. [Garrido et al., §3](https://arxiv.org/pdf/2206.02574) · [Original dense implementation](https://github.com/facebookresearch/vicreg/blob/4e12602fd495af83efd1631fbe82523e6db092e0/main_vicreg.py#L200-L219)

The reviewed scope is the supplied 23-page paper, its appendices, the pinned image release and the primary comparisons above. Exact multimodal loss weights and the historical retrieval scorer remain unspecified in those VICReg artifacts. Source record
