# I-JEPA: predict contextualized patch features and export the teacher

## Conclusion and scope

The Image-based Joint-Embedding Predictive Architecture (I-JEPA) trains an image encoder without class labels by predicting several hidden regions in a learned feature space. Its useful combination is a visible-only context encoder, a narrow position-conditioned predictor, full-image targets from a moving teacher, and large overlapping target blocks removed from the student's context. Preserve these information boundaries before tuning the loss or model size. For the paper's downstream evaluations, export the **target encoder**, without the predictor, and pool its full-image patch features. [P1, Sections 3–5 and Appendix A](https://arxiv.org/abs/2301.08243v3)

This report reads the supplied 17-page revision, arXiv 2301.08243v3 dated 13 April 2023, including Appendices A–E. The publication year is 2023. It separately inspects the initial official code release of 13 June 2023, commit 52c1ae95d05f743e000e8f10a1f3a79b10cff048. The paper and release disagree on loss, schedules and some operational details. The tutorial declares its choices below; it does not claim exact reproduction of the historical scores. [C1, official release](https://github.com/facebookresearch/ijepa/tree/52c1ae95d05f743e000e8f10a1f3a79b10cff048)

Use this method when unlabeled images contain predictable spatial structure and the downstream task can benefit from its learned representation. A low prediction loss is not evidence of noncollapse, fine-detail preservation or downstream usefulness. The image samples in the paper require a separately trained diffusion decoder; I-JEPA itself does not generate pixels or a calibrated distribution of futures. No model execution or training was performed for this report.

## Method coverage

| Component | Treatment |
| --- | --- |
| Image preparation, masks, student, predictor, teacher, loss and updates | Complete construction with explicit indexing, normalization, gradients, initialization and state. |
| Batch packing, overlapping targets, accumulation and skipped updates | Explicit objective and update clock; these are not interchangeable implementation details. |
| Frozen classification and supervised adaptation | Complete teacher export, task objective, selection and final output contracts. Historical evaluation recipes are distinguished from the portable tutorial. |
| Mask count/geometry, predictor depth/width, encoder depth and image geometry | Implementable modifications with initial behavior, weight/state conversion and coupled training decisions. |
| Dense image use, video transfer and an auxiliary detail target | Concrete proposals; none is presented as a measured benefit or a new research contribution. |
| Every historical downstream benchmark and representation-conditioned diffusion visualization | Evidence and boundaries retained. Full inherited VISSL benchmark suites and the separate diffusion model are outside the reconstructed I-JEPA method. |

## Construction and development

Start from a masked autoencoder: project image patches, retain their spatial identities, process only visible patches with an expensive encoder, and let a smaller network predict missing content. I-JEPA replaces pixel reconstruction with contextualized features from a teacher and predicts each target block separately. Its spatial block construction also changes the task. The retained [MAE study](mae-2022-masked-autoencoders.md), construction and implementation sections, supplies the visible-token precedent; changing only MAE's final output width does not implement I-JEPA.

Learned full-input targets were already central to **data2vec**: a masked input predicts contextualized representations derived from the full input. I-JEPA therefore does not originate latent-target prediction or contextualized teachers. Its contribution lies in the image-specific masking, efficient encoder/predictor arrangement and demonstrated combination. [D1, abstract and method description](https://proceedings.mlr.press/v162/baevski22a.html)

**Context Autoencoder (CAE)** already predicts hidden-patch representations from visible representations and positions, with an alignment constraint, then decodes those predictions to the pretext targets. I-JEPA removes that reconstruction requirement from its main objective. The inspected CAE revision predates I-JEPA; this is an operational comparison, not a claim of exclusive priority. [A1, May 2022 revision, abstract](https://arxiv.org/abs/2202.03026v2)

The retained [BYOL study](byol-2020-bootstrap-representation-learning.md), conclusion and development sections, explains stopped teacher targets, prediction asymmetry and the limits of attributing noncollapse to weight averaging alone. The retained [DINO study](dino-2021-self-supervised-vision-transformers.md), conclusion and construction sections, distinguishes moving-teacher feature learning from class-label distillation. I-JEPA uses patch regression rather than DINO's centered categorical targets and exports the teacher rather than BYOL's usual online encoder. These distinctions affect loss normalization, state and deployment.

Later work narrows the transfer judgment. **V-JEPA** extends prediction to video using spatiotemporal tokens and masks spanning time to reduce trivial copying. Its frozen evaluation also shows substantial gains from an attentive readout over average pooling. Thus a poor pooled linear score can reflect the readout as well as the representation; this does not establish why I-JEPA's original image results improved. [V1, Sections 3.2–3.3 and 4.3](https://arxiv.org/html/2404.08471v1)

**LeJEPA** later adds an explicit distribution regularizer and removes the teacher/student heuristics in its own construction. This is an alternative objective, not proof that the original moving teacher prevents all collapse. Its linear-probe argument compares representations with the same column span and energy; geometric conditioning does not by itself establish that the representation contains the desired task information. This report does not import that later method or its performance claims into I-JEPA. [L1, Sections 3.1, 4–5](https://arxiv.org/html/2511.08544v3)

## What the diagrams establish

The figures, captions and consequential result tables were visually inspected.

| Location in supplied PDF | Reading and consequence |
| --- | --- |
| Figure 2, p. 2 | The generic predictive architecture compares representations and conditions its predictor on another variable. That diagram alone does not specify I-JEPA's masks, teacher update or stochastic generation. |
| Figure 3, p. 3 | One sparse context feeds repeated applications of the same predictor. Colored target locations are separate calls. The teacher sees the full image; target gathering follows its encoder. |
| Figure 4, p. 4 | Context is a large sampled rectangle with target regions removed, leaving scattered visible patches. It is not one small contiguous crop. Targets may overlap each other. |
| Figures 1 and 5, pp. 1 and 7 | Top-1 accuracy is plotted against GPU hours on a logarithmic horizontal axis. Backbone, resolution, epochs and evaluators vary. The plots compare complete systems, not one isolated operation. |
| Figure 6, p. 8; Figures 7–8, p. 17 | Multiple pixel samples come from a separately trained representation-conditioned diffusion model. Shared pose and variable texture are qualitative evidence mediated by that decoder, not a direct uncertainty estimate from I-JEPA. |
| Tables 6–14, pp. 8, 14–15 | Mask geometry, target count, teacher context, predictor capacity and weight decay materially affect results. These tables require their different linear/fine-tuned evaluation protocols. |

The Figure 3 loss label and p. 4 equation specify squared Euclidean error; the released training loop uses Smooth L1. Figure 3 draws three target examples while the default recipe uses four. Neither discrepancy should be resolved by silently treating the picture as executable code.

## Evidence and possible causes

I-JEPA's ViT-Huge/14 achieves 79.3% ImageNet linear top-1 after 300 pretraining epochs in Table 1, versus 77.2% for the listed MAE Huge/14 after 1,600 epochs. Table 15 instead reports full fine-tuning: 87.1% for I-JEPA Huge/16 at resolution 448 versus 87.8% for MAE Huge/14 at 448. Frozen and adapted performance answer different questions; neither comparison isolates the objective from every recipe and tokenization difference. [P1, Tables 1 and 15]

| Decision | Observation under the stated conditions | Judgment and competing explanation |
| --- | --- | --- |
| Preserve the complete mask construction? | ViT-Base/16, 300 epochs, 1% ImageNet linear probe: multi-block 54.2%, rasterized 15.5%, single block 20.2%, random 17.6%. Context ratios also differ. | The combined prediction task matters. Target coverage, repeated supervision, visible information and compute are coupled; this is not proof that rectangles alone cause the gain. [P1, Table 6] |
| Keep enough context and several targets? | In the same Base ablations, one versus four targets yields 9.0% versus 54.2%. Smaller context ranges reduce quality. Enlarging targets beyond the default also hurts. | More targets are not a free improvement: they remove more context and add predictor work. Diagnose the actual visible fraction and task difficulty. [P1, Tables 8–10] |
| Compute the teacher before gathering targets? | Huge/16, 300 epochs, 1% linear probe: output masking 67.3%, input masking 56.1%. | Full-image contextualization changes the supervision. Cropping each target before the teacher changes its information and cost. [P1, Table 11] |
| Use feature targets? | Large/16 feature prediction at 500 epochs gives 66.9%; pixel prediction at 800 gives 40.7% on the 1% linear task. | Supports the tested feature-target system, but unequal duration and changed target statistics prevent an isolated causal estimate. [P1, Table 7] |
| Increase predictor capacity? | Large/16, 500 epochs: depth six gives 64.0%, twelve gives 66.9% in linear evaluation. Width 384 versus 1,024 gives 70.7% versus 68.4% under the separate 600-epoch fine-tuning comparison. | Depth and width need not substitute for each other; prediction difficulty, bottleneck regularization and optimization are competing accounts. [P1, Tables 12, 14] |
| Choose weight decay by pretraining loss alone? | Large/16, 600 epochs: fixed 0.05 improves 1% fine-tuning from 69.4% to 70.7%, but lowers linear accuracy from 77.8% to 76.4%. | Choose against intended adaptation. Table 1's 77.5% Large linear entry differs from Table 13's 77.8%; retain both with their table identities. [P1, Table 13] |
| Infer dense geometry from low-level task scores? | Table 4 reports Clevr counting and distance classification; I-JEPA ties MAE on distance and trails it on counting. | These are pooled linear tasks, not a demonstrated per-pixel metric-depth output. The prose's broad “dense prediction” wording cannot substitute for a dense decoder evaluation. [P1, Section 6, Appendix A.2] |

The original evidence supports the complete approach under the tested image distribution. A useful causal comparison holds data, encoder, target normalization, masks and evaluation fixed while changing one component, then compares unchanged-recipe and equally budgeted retuned results. Include the original model with the same tuning allowance. Failed retuning alone cannot establish an information bottleneck. Representation variation and output sensitivity are diagnostics; downstream validation still decides usefulness.

## Implement the method

### 1. Declare the recipe and source differences

The tutorial uses the released Huge/14 dimensions and Smooth L1 objective, with explicit strict masking and transactional updates described below. Smaller encoders are valid configurations, not promised substitutes for the reported score.

| Item | Supplied paper | Pinned release | Tutorial |
| --- | --- | --- | --- |
| Error and target normalization | Squared Euclidean block sum averaged over blocks; no explicit channel normalization in the equation | Featurewise target normalization, Smooth L1 mean over all prediction elements | Release loss, defined below |
| Learning-rate warmup | 15 epochs, $10^{-4}$ to $10^{-3}$ | Huge/14 config: 40 epochs, $2\times10^{-4}$ to $10^{-3}$ | Release config |
| Weight decay | Linear increase from $0.04$ to $0.4$ | Cosine increase over training | Release schedule |
| Mask sampling | Independent image masks; no context/target overlap | Shared block dimensions per local batch; minimum-length truncation; exclusion relaxation after repeated failures | Release-like ordinary draws and truncation, but bounded rejection instead of permitting overlap |
| Initialization | Teacher initially equals student | Model constructor rescales residual projections, then helper reinitializes linear layers | Effective helper result, without the overwritten rescaling |
| Numerical failure | Unspecified | Scaler can skip optimizer; teacher and schedules still advance | Commit parameters, optimizer and teacher together only on a valid update |
| Resolution change | Separate trained configurations | Unequal-length positional interpolation assumes a class token although the model has none | Explicit grid replacement; do not use that branch |

Sources: [P1, p. 4 and Appendix A.1](https://arxiv.org/abs/2301.08243v3); [C1, training](https://github.com/facebookresearch/ijepa/blob/52c1ae95d05f743e000e8f10a1f3a79b10cff048/src/train.py), [configuration](https://github.com/facebookresearch/ijepa/blob/52c1ae95d05f743e000e8f10a1f3a79b10cff048/configs/in1k_vith14_ep300.yaml), [helper](https://github.com/facebookresearch/ijepa/blob/52c1ae95d05f743e000e8f10a1f3a79b10cff048/src/helper.py).

### 2. Images, patch identities and masks

Require nonempty finite red-green-blue (RGB) images, decoded once into $[0,1]$. For pretraining, take one random resized crop per image with area fraction $[0.3,1]$, aspect ratio sampled log-uniformly in $[3/4,4/3]$, and output $224\times224$. For an explicit portable sampler, try ten uniformly located fitting rectangles; otherwise use a centered rectangle clamped to that aspect range. Use bilinear interpolation and record its antialias convention. This fills an unpinned torchvision preprocessing dependency rather than claiming historical pixel equivalence. Do not flip, blur or color-jitter in this configuration. Normalize RGB by means $(0.485,0.456,0.406)$ and standard deviations $(0.229,0.224,0.225)$. The same transformed image supplies student and teacher. “No view augmentations” does not mean no crop/resize. [C1, transforms](https://github.com/facebookresearch/ijepa/blob/52c1ae95d05f743e000e8f10a1f3a79b10cff048/src/transforms.py)

For dimensions $H,W$ divisible by patch side $p$, define grid $h=H/p$, $w=W/p$, and $N=hw$. Patch index $j=rw+c$ identifies row $r$ and column $c$. A learned nonoverlapping patch projection maps each channel-first flattened patch of size $3p^2$ to width $D$; its kernel/stride-$p$ convolution is equivalent only with matching flatten order. Reject incompatible dimensions before constructing masks; do not silently discard an image border.

Let $T_{bi}$ be the ordered indices of target block $i$ for image $b$, and let $R_b$ be its initial context rectangle. Set $C_b=R_b\setminus\bigcup_iT_{bi}$. Sort each retained index list in row-major order. Targets may share positions; context and every target must be disjoint.

For the release-like sampler, draw one uniform number $u$ for a block shape, set area fraction and aspect ratio by linear interpolation of their configured ranges using that **same** $u$, and set requested area $a=\lfloor N s\rfloor$. Round height $\sqrt{a q}$ and width $\sqrt{a/q}$, then reduce dimensions until strictly smaller than the grid dimensions. Draw one target shape and one context shape per local forward batch; draw positions separately for every image/block. Target ranges are $s\in[0.15,0.2]$, $q\in[0.75,1.5]$, and context $s\in[0.85,1]$, $q=1$. The release samples origins with an exclusive upper bound $h-h_{\rm block}$ and $w-w_{\rm block}$, excluding the last fitting origin. Preserve that detail for release matching; an inclusive-edge sampler is a declared modification.

~~~text
sample_local_masks(images, M, retry_limit):
    draw shared target_shape and context_shape
    reject nonpositive shapes or impossible origin ranges
    for each image b:
        repeat up to retry_limit:
            draw M target rectangles T[b,i]
            draw context rectangle R[b]
            C[b] = sorted(R[b] minus union(T[b,*]))
            if every target is nonempty and size(C[b]) > 10:
                accept this image's masks; break
        if no valid draw: reject the whole local batch with a reason
    K = minimum size(C[b]) over images
    L = minimum size(T[b,i]) over images and targets
    truncate every sorted context to its first K indices
    truncate every sorted target to its first L indices
    assert C[b] intersects no T[b,i]
    return C, T, K, L
~~~

Declare a finite retry limit in the run configuration and record rejection rates; its value is a runtime bound, not a scientific hyperparameter. On a rejected batch, all ranks skip the attempted update and consume fresh draws, without changing learned state. If the recorded attempt budget is exhausted, return an incomplete run. Do not implement the release's repeated relaxation of excluded regions: that can eventually admit target patches into context despite the nonoverlap setting. The strict retry policy is an explicit repair, not a statement that a historical experiment encountered the fallback. [C1, mask collator](https://github.com/facebookresearch/ijepa/blob/52c1ae95d05f743e000e8f10a1f3a79b10cff048/src/masks/multiblock.py)

Minimum-length truncation keeps tensor shapes uniform but favors earlier row-major context positions and depends on local batch membership. Changing local batch size can therefore change the mask distribution even with an unchanged global optimizer batch. Log retained counts and spatial coverage, not only requested rectangle scales.

### 3. Construct student, teacher and predictor

For Huge/14, $N=256$, $D=1280$, encoder depth is 32, attention has 16 heads and the feed-forward hidden width is $4D$. The predictor width is $d_p=384$, depth 12 and head count 16; its feed-forward width is $4d_p$. All widths must be divisible by their head counts; fixed position widths must also be divisible by four. There is no class token. [P1, Appendix A.1; C1, model definitions]

Define fixed two-dimensional position vectors separately at encoder and predictor widths. For any width $d$ divisible by four, use frequencies $\omega_k=10000^{-k/(d/4)}$, for $k=0,\ldots,d/4-1$, and concatenate column sines, column cosines, row sines and row cosines. Positions refer to the full transformed image grid, not the compact retained-token index.

A block applies featurewise layer normalization, multihead self-attention and a residual addition, then another feature normalization, a two-affine-layer feed-forward network with Gaussian error linear unit activation, and another residual. Each attention head computes $\operatorname{softmax}(QK^\top/\sqrt{d_{\rm head}})V$, normalized across keys. All tokens in that call may interact. Attention and feed-forward projections have biases. Use normalization epsilon $10^{-6}$, learned scales and offsets, final encoder/predictor normalization, and no dropout or stochastic depth in this recipe. Normalize each token independently; there are no batch-normalization running statistics. [C1, model](https://github.com/facebookresearch/ijepa/blob/52c1ae95d05f743e000e8f10a1f3a79b10cff048/src/models/vision_transformer.py)

Initialize linear and patch-projection weights and the shared mask vector from a mean-zero normal of standard deviation $0.02$, truncated at absolute bounds $[-2,2]$ as in the release helper. These bounds are not two standard deviations. Initialize biases to zero and normalization scale/offset to one/zero. Apply this once to the student/predictor, then copy student parameters into the teacher. Do not reapply the constructor's depth rescaling after the helper initialization while claiming the effective release recipe. New architectures can justify another initialization, but must record it.

~~~text
encode(image, ids, parameters):
    z = patch_projection(image) + full_encoder_positions
    z = gather(z, ids)             # teacher ids are all N positions
    for block in encoder_blocks:
        z = pre_normalized_attention_and_feedforward(z)
    return final_feature_normalization(z)

predict(context_features, context_ids, target_ids):
    c = input_affine(context_features)
    c = c + predictor_positions[context_ids]
    m = shared_mask_vector + predictor_positions[target_ids]
    z = concatenate(c, m, along_token_axis)
    for block in predictor_blocks:
        z = pre_normalized_attention_and_feedforward(z)
    z = predictor_final_normalization(z)
    return output_affine(z[number_of_context_tokens:])
~~~

The input affine maps $D$ to $d_p$; the output affine maps $d_p$ back to $D$. The student encoder receives **no** target mask tokens. For each image, reuse its context features but invoke the predictor separately for every target block. Do not concatenate all targets into one attention sequence: that introduces cross-target interactions absent from the taught computation. A target patch occurring in two blocks can receive different predictions because each call has a different target neighborhood.

### 4. Define the objective and gradient participants

Compute full-image teacher features first, then apply a second, nonaffine feature normalization to each token with epsilon $10^{-5}$, and only then gather targets. This removes per-token mean and scale; it is not normalization across images and does not prevent constant representations across images. Stop gradients through the entire teacher path.

For prediction coordinate residual $e$, define the release's Smooth L1 penalty with transition one:

$$
\rho(e)=
\begin{cases}
e^2/2,& |e|<1,\\
|e|-1/2,& |e|\geq1.
\end{cases}
$$

With equal retained target length $L$ in a local batch of $B$ images and $M$ targets, use

$$
\mathcal L_{\rm local}
=\frac{1}{BMLD}\sum_{b=1}^{B}\sum_{i=1}^{M}
\sum_{j\in T_{bi}}\sum_{k=1}^{D}
\rho\!\left(\widehat z_{bijk}-\operatorname{stopgrad}(z_{bjk})\right).
$$

Targets overlapping across blocks are counted once **per block occurrence**. Deduplicating them or weighting by unique image area changes the objective. The paper's squared block sum has different scale and outlier behavior; do not substitute it while keeping the same learning-rate claim. The teacher is computed once per image, and its gathered representations are reused.

For multiple equal-sized ranks, average local losses conceptually and average student/predictor gradients once. The release's custom scalar reduction averages its displayed value but passes the local derivative unchanged; distributed gradient averaging supplies the actual rank average. A portable implementation can backpropagate local loss and separately reduce a detached logging scalar. Do not introduce a second differentiable averaging factor. Local target lengths may differ across ranks: this contract weights rank/image/block means equally, not every retained token globally. For unequal image counts, weight each local mean by its image count before the global example mean. [C1, training and distributed utilities](https://github.com/facebookresearch/ijepa/blob/52c1ae95d05f743e000e8f10a1f3a79b10cff048/src/utils/distributed.py)

Student, predictor, patch projection and shared mask vector receive gradients. Frozen positional arrays and teacher parameters do not. With ordinary nonzero random output weights, gradients can reach predictor internals and context features on the first update; no claim is made that every parameter has nonzero gradient on every batch. The same mask vector gets different position-conditioned contexts, so sharing does not force all targets to be equal.

### 5. Train with explicit clocks and persistent state

Fix the image manifest, training/validation separation, seed, global optimizer batch, local forward batch, total successful updates $U$ and a finite maximum number of attempted updates. Shuffle training image identifiers with a recorded generator each epoch, form complete global batches and record any dropped tail; ignore class labels during pretraining. A published starting configuration is global batch 2,048, 300 epochs, and 40 warmup epochs; local batch 128 corresponds to 16 ranks, not to an intrinsic batch size of 128. Require positive updates per epoch and $0<W<U$ warmup updates.

For attempted successful update number $t\in\{1,\ldots,U\}$, the declared release-like schedules are

$$
\eta(t)=
\begin{cases}
\eta_0+(\eta_{\max}-\eta_0)t/W,&t<W,\\
\eta_{\min}+\frac{\eta_{\max}-\eta_{\min}}{2}
\left[1+\cos\!\left(\pi\frac{t-W}{U-W}\right)\right],&t\geq W,
\end{cases}
$$

with $(\eta_0,\eta_{\max},\eta_{\min})=(2\times10^{-4},10^{-3},10^{-6})$. Weight decay is $\lambda(t)=0.4+(0.04-0.4)[1+\cos(\pi t/U)]/2$. Teacher retention is $\mu(t)=0.996+(1-0.996)(t-1)/U$, matching the release's first momentum draw before its next increment. The last applied retention is slightly below one.

Use AdamW, adaptive moment estimation with decoupled weight decay, on trainable student and predictor parameters. For parameter $\theta$ with a present gradient $g$, let $\tau$ be its proposed next parameter-owned update count. Its moments are $a_\tau=\beta_1a_{\tau-1}+(1-\beta_1)g$ and $v_\tau=\beta_2v_{\tau-1}+(1-\beta_2)g^2$. Bias correction and the proposed parameter update are

$$
\widehat a_\tau=\frac{a_\tau}{1-\beta_1^\tau},
\qquad
\widehat v_\tau=\frac{v_\tau}{1-\beta_2^\tau},
$$

$$
\theta'=(1-\eta(t)\lambda(t))\theta
-\eta(t)\frac{\widehat a_\tau}{\sqrt{\widehat v_\tau}+\epsilon}.
$$

Declare $(\beta_1,\beta_2,\epsilon)=(0.9,0.999,10^{-8})$ as the tutorial's explicit optimizer settings; the unpinned release relies on library defaults. Exclude biases and one-dimensional parameters from decay. The rank-three learned mask vector is decayed in the release grouping; fixed positional arrays are not optimized.

The moment index above equals the global successful-update count only when every parameter starts and updates together. After inserting new tensors or freezing a group, each parameter uses its own committed optimizer-step counter for moment bias correction. New parameters start with zero moments and counter zero; unchanged parameters retain their moments and counts. Frozen or absent-gradient parameters receive neither optimizer updates nor decay nor counter advances. A present zero gradient still updates that parameter's moments, decay and counter. Learning-rate and teacher schedules use the declared global schedule clock, not a new tensor's count. Resetting that schedule for recovery is a separately recorded phase transition. Propose and validate the parameter counters with their moments, committing or discarding them together.

~~~text
initialize student, predictor, teacher, optimizer state, clocks and sampler state
last_valid = initial complete state
for each attempt until U valid updates or attempt budget ends:
    clear gradient buffers; set total_loss = 0
    draw the global image batch and local masks; synchronize validity
    if invalid: log the reason; continue without advancing update clock
    t = successful_updates + 1
    for each accumulation microbatch:
        teacher_features = stop_gradient(encode(full_image, all_ids, teacher))
        targets = (teacher_features-mean(teacher_features,last_axis)) /
                  sqrt(variance_population(teacher_features,last_axis)+1e-5) # broadcast per token
        context_features = encode(full_image, context_ids, student)
        for each image b and each of its M target blocks separately:
            prediction = predict(context_features[b],context_ids[b],target_ids[b,block,:L])
            e = prediction - targets[b,target_ids[b,block,:L],:]
            if objective == release: block_loss = mean(where(abs(e)<1,e^2/2,abs(e)-.5))
            else: block_loss = sum(e^2)            # paper Eq. 1, sum within the block
            total_loss += block_loss*num_workers/(global_window_image_count*M)
            # Loop over images and block occurrences; overlapping positions count again.
    differentiate the total loss into student and predictor only
    average gradients across workers once; the image weighting is already in total_loss
    check losses, features, gradients and unscaled gradients for finiteness
    propose AdamW moments and parameters using schedules at t
    propose teacher = mu(t) * old_teacher + (1 - mu(t)) * new_student
    check all proposed parameters, moments and teacher values before commit
    if any check fails on any rank:
        discard the proposals; clear gradients; log failure; continue
    commit all proposals together; increment successful_updates
    clear gradient buffers
    checkpoint only this complete committed state
return last committed state and whether the requested budget completed
~~~

With accumulation, keep teacher parameters fixed through all microbatches, normalize by total image contributions, and update teacher once after the optimizer. This matches one larger optimizer update only if the same masks and absence of batch-coupled layers are retained; local minimum-length truncation can otherwise change the inputs. Activation recomputation must replay the same masks/randomness and must not update the teacher twice.

For mixed precision, keep master parameters, Adam moments, teacher averaging and loss reductions in full precision; explicitly unscale before finite checks. A skipped optimizer step must not advance the teacher or the successful-update schedules in this tutorial. Persist the scaler if used. No clipping is assumed; adding clipping requires a declared threshold and changes the update.

A restart checkpoint contains student, predictor, teacher, optimizer moments and per-parameter step counts, successful and attempted clocks, schedule definition, scaler, data position, mask sampler counter, random-generator states, configuration and source identity. Resume atomically or reject the checkpoint. The release restores only part of this state and advances schedules from epoch counts; its exception handler can leave partially loaded objects. Do not treat that as exact continuation. The teacher has no optimizer moments; fixed positions have no learned updates. Online and teacher LayerNorm scales/offsets are corresponding parameters and participate in teacher averaging.

### 6. Trace an error-revealing case

Consider a $4\times4$ patch grid with two toy targets $T_1=(0,1,4,5)$ and $T_2=(5,6,9,10)$, and an initial context covering all 16 positions. This is an indexing illustration, not the production sampler's scale/minimum settings. Removing the union gives $C=(2,3,7,8,11,12,13,14,15)$.

The teacher processes 16 tokens and returns 16 contextualized vectors. The student gathers nine positioned embeddings **before** its attention. Each predictor processes nine context tokens plus four target tokens, then returns four vectors. Position 5 appears twice in the loss, once for each predictor call; its teacher target is identical in both occurrences. A shape-correct array containing image B's targets for image A still computes the wrong objective.

For packed batches with two images A and B and two target blocks, use order $(T_1,A),(T_1,B),(T_2,A),(T_2,B)$ for both predictions and targets. Repeating each image consecutively instead of repeating the complete image batch swaps pairings. With extra context masks, the full order must be target, context, image, and the loss must average those context-target pairs explicitly. The tutorial defaults to one context mask. [C1, mask gathering and batch repetition](https://github.com/facebookresearch/ijepa/blob/52c1ae95d05f743e000e8f10a1f3a79b10cff048/src/utils/tensors.py)

After one valid optimizer step, compute the teacher from the **new** student and old teacher. After a failed proposal, both stay at the prior committed state. These are analytical traces; no method code was executed.

### 7. Export, evaluate and select the final artifact

At inference, remove masks and predictor, use the committed teacher in evaluation mode, and encode every patch. Mean-pool its final normalized patch vectors to obtain $f\in\mathbb R^D$. Do not apply the training-only second target normalization unless explicitly testing another readout. A representation vector is not a class prediction.

For a complete portable frozen classifier, freeze the teacher, initialize a class affine map with independent normal weights of standard deviation $0.02$ and zero bias, and minimize labeled training cross-entropy on its logits. Use the explicit AdamW recurrence above, a recorded finite update budget and candidate learning-rate/decay grid. No teacher averaging continues during probe training. Choose head and budget on a separate labeled validation split; evaluate test labels only after selection. For a concrete initial search, use head rates $\{10^{-4},10^{-3},10^{-2}\}$, weight decay $\{0,0.01\}$ and an equal recorded update budget, with five percent of that budget for linear warmup followed by cosine decay to one hundredth of the peak. Warmup starts at one hundredth of the peak as well. These are tutorial search starts, not the historical optimum. Reject budgets too short to contain both phases; expand a boundary-winning grid only within a predeclared tuning budget. Shuffle labeled training examples and evaluate on deterministic validation images; record the head's batch size because it changes update noise. Return teacher, head, preprocessing, class order and selection record. Inference returns softmax probabilities and the highest-logit class; resolve tied logits by the lowest stored class index.

Use a deterministic evaluation crop: resize the shorter image side to 256, center crop 224, then the same channel normalization. This is a declared tutorial convention. For counting or spatial-distance tasks, ensure the selected crop preserves the objects defining the label; otherwise use a full-frame resize with a newly evaluated geometry contract. Empty or nonfinite images are rejected.

The paper's historical ImageNet linear evaluator instead uses layer-wise adaptive rate scaling (LARS), batch 16,384, 50 epochs, learning-rate division by ten every 15 epochs, and a grid of reference learning rates and decay. Other transfer probes select between last-layer pooling and concatenated last-four-layer pooled features, with or without a normalization layer before the classifier. These extra choices change the evaluator. This tutorial's simpler head is not asserted to reproduce those scores. [P1, Appendix A.2]

For supervised fine-tuning, copy the selected teacher into a new trainable encoder; discard pretraining optimizer state and teacher averaging. Initialize the task head, train labeled cross-entropy, and keep separate encoder/head parameter groups. The paper's 1% Large/Huge setup uses 50 epochs, batch 512, AdamW, cosine decay, layerwise learning-rate decay 0.75, label smoothing 0.1, and no mixup, cutmix, random erasing or drop path. Treat those as task-specific starts. Full-data fine-tuning uses a different regularization recipe. For a portable unambiguous implementation, retain ordinary cross-entropy without label smoothing unless explicitly enabling that historical recipe.

Select against the actual deployment metric, using the same validation access for competing methods. For equal metric scores, prefer the earlier checkpoint, then the fixed candidate order. Reject nonfinite candidates and return “no valid selected model” if none qualify. A completed unlabeled pretraining budget can return its last valid teacher as an **unselected representation** if labels are unavailable; do not select the smallest prediction loss as the best semantic model.

On fixed held-out images, monitor per-feature variance across images, the centered feature covariance spectrum, and response to image changes at fixed positions. Per-token channel normalization can coexist with an image-independent nonconstant vector, so it does not rule out collapse. Near-zero total variation makes normalized spectral summaries undefined; report that condition directly. Position-only prediction can also lower loss without learning image content. These checks identify failure candidates, not a certificate of usefulness.

## Use and adapt the method

### A. Change mask count, target scale or batch size

These settings change available information, repeated supervision and predictor work. Keep original weights and optimizer state when only mask distribution changes; immediate predictions for unchanged masks are preserved, but the expected objective is not. Log the retained context fraction, unique target coverage, target multiplicity and target-prediction error by block size. Reducing $M$ while retaining each target's scale leaves more context and fewer predictions; it is not an isolated reduction of compute.

For different local batches, an implementable alternative is to declare one positive integer target rectangle shape $(h_*,w_*)$, with $h_*<h$ and $w_*<w$, and set $L_*=h_*w_*$. Choose its area/aspect and a fixed context count $K_*$ from the recorded baseline mask distribution; require $1\leq K_*\leq N-L_*$. For each image, place $M$ rectangles of exactly that shape, subtract their union from the sampled context rectangle, and reject a draw if fewer than $K_*$ context positions remain. Use the bounded retry policy above. Select exactly $K_*$ remaining context positions uniformly without replacement and sort them; keep every position in each target rectangle. No target truncation or padding occurs. This fixes the target geometry as well as its count. This removes batch-minimum dependence but changes the sampling distribution. Reject a setting whose rejection rate exceeds the predeclared data-throughput budget; do not silently relax exclusion. Compare against the release-like truncation with equal images, updates and compute accounting.

Changing accumulation or global batch changes gradient noise and teacher age in image units. If an old batch is $B_o$ and a new batch is $B_n$, matching an exponential retention per processed image suggests $\mu_n=\mu_o^{B_n/B_o}$ at corresponding training progress. This is a timescale calculation, not a performance guarantee. Reconsider peak learning rate and warmup jointly with that change; do not automatically multiply the learning rate. Track teacher/student distance and feature variance alongside validation. Match original recipe, direct replacement and budgeted retuning, including the original with equal tuning effort.

### B. Change predictor depth or width

The predictor is discarded at ordinary inference, so enlarging it increases pretraining cost without adding deployed encoder capacity. First decide whether target prediction is underfit or whether a stronger predictor merely reduces pressure on the encoder.

To insert a same-width pre-normalized predictor block without changing its initial function, copy all old blocks, initialize the new block's internal query/key/value and first feed-forward weights independently, and zero its attention output projection and final feed-forward projection, including their biases. Keep the global final normalization in its original position. At insertion the block is identity. Its output projections can receive gradients immediately; internal attention and first feed-forward parameters initially receive zero gradients through those zero projections and begin learning after they change. Do not zero every weight: that can preserve harmful symmetry and block useful learning. Initialize optimizer moments only for new parameters; retain old moments for unchanged tensors.

Removing blocks is not generally function-preserving. Copy surviving blocks in order, retain their positional conventions and final projection, reset the optimizer when treating this as a newly selected architecture, and measure prediction drift on fixed inputs before training. A cheaper predictor may need more recovery steps or a different learning rate, but a lower prediction loss alone is not the goal.

Changing predictor width changes its input/output projections, normalization and attention head width. Unless an exact transformation has been derived, replace the entire predictor with independently initialized weights and zero optimizer state, retaining student/teacher encoders. Choose a width divisible by the retained head count and by four, and rebuild its position vectors. Do not copy square submatrices and claim function preservation. Initially the encoder representation is preserved, but predictions are not. Optionally train only the new predictor against a fixed student/teacher first, with a finite validation-defined recovery budget; then enable student updates and resume teacher averaging with a fresh warmup. Use separate learning-rate groups and inspect encoder drift versus predictor error. The useful recovery criterion is a stable, noncollapsed representation and downstream validation, not a prescribed new-to-old learning-rate multiplier.

### C. Change encoder depth, resolution or patch size

For same-width added encoder blocks, the identity construction above applies **to both student and teacher**, using identical new parameters initially. Existing student and teacher weights remain separate; do not overwrite the old teacher with the student during conversion. New teacher parameters follow averaging only. Original masked/full outputs are preserved at insertion, provided no other path, normalization or position changes. New output projections receive first-step gradients in the student, while the teacher learns through subsequent averaging. Revisit peak rate, warmup, residual scales and total duration as depth increases; monitor blockwise activation/update norms. Inserting one block before final normalization is an implementable test, not an assertion that deeper models help.

At fixed patch size, a new image grid retains all learned projections but needs new encoder and predictor position arrays at the new integer coordinates. Rebuild fixed sine/cosine grids directly; do not treat the first patch as a class token. There is no promise of unchanged outputs because image resampling, token count and attention context change. The release's unequal-length interpolation branch incorrectly assumes a class token for this class-token-free model and cannot be the tutorial's resolution-change implementation. [C1, VisionTransformer.interpolate_pos_encoding]

Changing patch size also changes the patch projection's input dimension. A concrete conversion is to reinitialize that projection at the new shape, copy all compatible later weights, install the identical new projection in both encoders, and reset optimizer moments for changed tensors. This sacrifices initial feature preservation. Recover with a bounded lower encoder learning-rate candidate and separate new-projection group, then compare against full restart and fixed-patch resolution change. An interpolated kernel is another candidate, not an exact conversion unless its sampling and normalization equivalence is established.

Smaller patches increase detail access but also full teacher work. Recompute masks in physical/image units and in patch counts; unchanged area fractions do not preserve object coverage after crop/resolution changes. Dense tasks should retain the patch grid instead of irrevocably pooling it. Table 5's model-size comparison also changes patch size and training exposure; it cannot settle a universal depth-versus-detail tradeoff.

### D. Apply the method to other outputs and domains

For dense semantic segmentation, copy the pretrained teacher, retain its $h\times w$ token grid, and apply a learned affine classifier at every token to obtain $K_{\rm class}$ logits. Bilinearly upsample logits to the original resized image grid using pixel-center coordinates, then apply softmax across classes. Train cross-entropy averaged over valid labeled pixels only; ignore unlabeled pixels before the denominator and reject an all-ignored batch. This is a concrete simple head, not a reconstruction of a historical segmentation system. Its interpolation cannot restore boundaries the patch representation has discarded.

Initialize the dense head with small nonzero random weights and zero bias. First fit it with the encoder frozen, then optionally unfreeze the encoder with a separately tuned smaller rate and renewed warmup. Nonzero head weights allow encoder gradients at the first unfrozen step; freezing stops both parameters and any state changes. No predictor or teacher averaging is used. Select by validation mean intersection-over-union with a declared class set and policy for classes absent from both prediction and truth; exclude those undefined classes from that evaluation mean and report their count. Accumulate each class's intersections and unions over all valid pixels in the complete validation set before taking the mean of class ratios. Return preprocessing, encoder, head, class mapping and the exact metric policy. Output probabilities and a per-pixel highest-logit label map on the declared resized-image grid, breaking ties by the lowest class index. Raw-image-size output is not implicit: if needed, retain the resize/crop geometry, resize logits back before softmax/argmax, and mark cropped-out areas unavailable rather than inventing their labels.

For video, the transferable invariant is predicting unavailable content from permitted context, not a fixed two-dimensional mask ratio. A concrete proposed extension uses nonoverlapping tubelets of $q$ frames by $p\times p$ pixels, row-major spatial indices nested within temporal indices, and fixed temporal positions added to the retained spatial positions. Use channel, frame, row, column order inside each tubelet. Initialize the three-dimensional patch kernel by repeating the old image kernel across $q$ frames and dividing its weights by $q$; copy its bias once. On a static repeated clip this preserves the patch projection before temporal positions and attention. Convert the student and teacher from their own respective image weights; do not overwrite the old teacher with the student. Reuse compatible attention/predictor weights, and reset optimizer moments and counts for this new video-training phase.

Choose fixed, nontrainable temporal vectors at both encoder and predictor widths. At temporal tubelet index $a$ and even width $d$, concatenate $\sin(a\nu_k)$ then $\cos(a\nu_k)$ for $k=0,\ldots,d/2-1$, with $\nu_k=10000^{-k/(d/2)}$. Add this vector to the corresponding two-dimensional spatial vector before gathering; use encoder width $D$ for both student and teacher, and predictor width $d_p$ for context and target positions in the predictor. Gather the same full-clip coordinates for context and target tokens. Student and teacher hold identical fixed position arrays that are not averaged or optimized. Store the clip length, frame interval, tubelet size and both fixed position grids in the checkpoint. There is no learned temporal-position table or optimizer state for positions in this proposal. Whole-model outputs are not initially preserved because temporal positions and attention context change. The newly shaped kernel receives gradients immediately; its repeated temporal slices can receive different gradients when their frame inputs differ. Static clips alone do not establish learned temporal discrimination.

Choose a clip length divisible by $q$, a declared frame interval, and one crop/resize shared by all frames in that clip; apply the same RGB normalization per frame. At inference, use a fixed clip-sampling and spatial-resize policy recorded with the classifier. Remove a spatial target region through the whole clip to prevent adjacent-frame copying; retain the same teacher-before-target-gather and separate-target prediction rules. Pool full-clip teacher tokens and train the frozen affine classifier defined above, replacing image examples by labeled clips. An attentive evaluator is a separate possible comparison, not an implemented component of this proposal. This is an I-JEPA-derived proposal, not the complete V-JEPA recipe. For online forecasting, restrict student context to timestamps available at prediction time and return predicted future feature tokens; a bidirectional full-clip encoder cannot be deployed as a causal streaming model by changing its name. Recheck masks, learning rate, warmup, teacher age and cost against clip rather than image counts.

For grayscale microscopy, one viable pretrained conversion is to sum the three channel kernels into one only when grayscale values are first replicated into identical normalized channels; that equality does not hold under three different RGB normalization constants. A safer declared route uses domain-specific training-set normalization, a newly initialized one-channel patch projection copied into both encoders, and the recovery protocol above. Targets must preserve the phenotype or structure needed downstream. Random crops that remove a rare lesion or alter a count label are invalid mappings, not ordinary augmentation noise. Architecture reuse is available even when pretrained-weight reuse is unsuitable.

## Specific limits and candidate improvements

**Conditional prediction can discard useful unpredictable detail.** A deterministic squared-error predictor estimates a conditional mean in its target space; Smooth L1 has a different robust optimum but still returns one vector. A target's exact texture may be unavailable from context, and the moving representation can reduce that difficulty. This limits applications needing faithful fine structure, not just those lacking experiments. MAE and CAE already provide pixel/reconstruction alternatives; adding such a target is not a novel idea.

A concrete candidate keeps the latent objective and adds a pixel head on each predictor's final normalized hidden target token. Expose the hidden target tokens immediately before the existing output affine in the predict procedure, without changing that affine or its output. Add a second affine map from width $d_p$ to $3p^2$, and reconstruct channel-normalized target patches in the identical flatten order, and add mean squared pixel error over the same image/block/patch/channel occurrences. Use a positive coefficient $\alpha$:

$$
\mathcal L_{\rm combined}=\mathcal L_{\rm latent}
+\alpha\,\mathcal L_{\rm pixel}.
$$

Initialize the pixel head independently with small nonzero weights and zero bias. Existing latent predictions are initially unchanged; the additional loss immediately changes gradients through the predictor and student. Do not train the teacher with this auxiliary loss. Preserve teacher averaging, optimizer groups and the mean-over-occurrences denominator. Set a finite coefficient grid by comparing latent and pixel gradient norms on the shared predictor, then choose using both semantic and detail-sensitive validation tasks under equal total compute. Reject the extension if improved reconstruction merely preserves nuisance texture or harms the deployment metric. Extra output storage/work scales with target occurrences and $3p^2$; the teacher cost remains. This is an implementable proposal, not a guaranteed noncollapse remedy or a reproduction of CAE.

**Global teacher attention remains expensive.** Visible-only student computation does not eliminate full-image teacher work. With encoder depth $L_e$ and width $D$, teacher forward cost includes $O(L_e(ND^2+N^2D))$. Student forward/backward uses retained context length $K$; the predictor adds $M$ calls with length $K+L$, depth $L_p$ and width $d_p$. Include backward activations and Adam moments for student/predictor, a separate teacher parameter copy, prediction/target tensors, optimizer/teacher updates, validation and exported-model inference. Transactional validation also needs temporary proposed parameters/moments or an equivalent complete rollback copy; budget that storage explicitly rather than counting only the steady-state model. Sequential target calls can reuse context features and teacher targets but require careful gradient accumulation; detaching reused context changes the objective.

Tiling the teacher is not a pure acceleration: its targets cease to contain full-image context, precisely the choice examined by Table 11. An implementation may explore a local/hierarchical backbone, but must define its receptive fields and compare target semantics. For the existing computation, checkpoint student/predictor blocks and stream target calls with correct normalization before changing teacher context; recomputation trades compute for memory without removing the full teacher's quadratic attention.

**Collapse and shortcut solutions remain admissible.** Consider an encoder whose output is the same fixed nonconstant vector at every image and position, with a predictor returning its normalized version. The loss can be zero while image information is absent. Stop-gradient and averaging constrain training dynamics, not the set of such representable fixed points. Keep a fixed image-sensitive diagnostic and downstream validation; checkpoint by successful budget or selected downstream metric, never by self-prediction loss alone. Explicit distribution regularization is an existing alternative family, but it changes the objective and is not automatically supplied by LayerNorm.

**Spatial averaging and coarse patches impose output limits.** Mean pooling cannot identify the arrangement of an unordered multiset of token features unless arrangement is already encoded in them. The dense head above avoids the final pooling loss but cannot reconstruct arbitrary subpatch boundaries. The first concrete comparison is pooled versus token-preserving readout at fixed encoder, then smaller patches with equal tuning/compute. Distinguish a readout bottleneck from lost encoder information before retraining the whole model.

## Remaining gaps and sources

The report reconstructs a specified operational variant, not every historical experiment. Exact library versions, preprocessing rounding and complete historical probe implementations are not pinned by the inspected release. Differences between manuscript and release remain visible rather than being averaged into one recipe. Proposed modifications are implementable but untrained; their benefit and stable hyperparameter regions remain empirical questions.

- **P1:** supplied Assran et al. PDF, arXiv 2301.08243v3, 13 April 2023, 17 pages; [canonical identity](https://arxiv.org/abs/2301.08243v3).
- **C1:** official June 2023 [release](https://github.com/facebookresearch/ijepa/tree/52c1ae95d05f743e000e8f10a1f3a79b10cff048). Inspected training, model, helper, masks, transforms, configuration, tensor/distributed utilities, schedulers and README; file hashes and locations.
- **D1/A1:** [data2vec](https://proceedings.mlr.press/v162/baevski22a.html) and [CAE revision 2](https://arxiv.org/abs/2202.03026v2), inspected for the closest inherited operations.
- **V1:** [V-JEPA revision 1](https://arxiv.org/html/2404.08471v1), inspected method, masking and readout sections; transfer and attribution boundaries only.
- **L1:** [LeJEPA revision 3](https://arxiv.org/html/2511.08544v3), inspected abstract, linear-probe conditions and alternative-objective description; no universal noncollapse theorem claimed here.
- Reused maintained MAE, BYOL and DINO findings are identified beside the relevant claims. Their reports and historical reviews remain unchanged.

## Review status

Documentation review is separate from implementation success and measured model benefit.
