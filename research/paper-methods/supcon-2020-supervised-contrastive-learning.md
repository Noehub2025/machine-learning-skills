# Method study: Supervised Contrastive Learning

## Conclusion and scope

Supervised Contrastive Learning (SupCon) treats every eligible view with the same class label as a positive, averages positive log probabilities separately for each anchor, and contrasts against all other eligible views. Train an encoder and a temporary projector with that objective, then train a classifier on the encoder representation. The essential decisions are positive identity, self exclusion, positive averaging, loss scaling, gradient ownership, and the state carried into classifier training.

This report reconstructs the supplied NeurIPS 2020 paper by Khosla et al., its conference supplement, the corrected March 2021 arXiv version, and two author-maintained implementation families. The supplied PDF has 13 pages and no supplement; its page 5 Jensen inequality is reversed. The later revision corrects it. Publication year remains 2020. TensorFlow ImageNet scripts and the PyTorch CIFAR implementation are different complete recipes; neither supplies defaults for the other. [S1–S4](#sources)

Use SupCon when labels identify relationships that a transferable representation should retain and useful class-preserving views can be generated. It is a candidate for recognition and metric learning, not an automatic improvement for arbitrary transfer tasks, noisy labels, or long-tailed data. Document review does not establish execution or measured benefit. Historical scores have not been reproduced.

## Method coverage

| Procedure | Covered contract | Boundary |
|---|---|---|
| Representation construction | Shared encoder, optional encoder normalization, projector, unit vectors, two independent views | Standard backbone; stem and initialization remain recipe choices |
| Objective | Outside/inside positive average, ordering, anchors, self mask, counts, both endpoint gradients | The selected paper objective is outside-log with all views as anchors |
| Positives cap and other labels | Excluded-positive denominator policy; weighted relationships; empty rows | Separately selected controls or proposed adaptations |
| Training and transfer | Concrete CIFAR caller, ImageNet phase semantics, classifier initialization, BatchNorm, export | No unimplemented queue is presented as the released trainer |
| Diagnosis | Hand traces, phase transitions, matched comparisons | No training, timing, or model implementation was run |

## Construction and development

Earlier metric learning already used class labels to attract positives. Kamnitsas et al.'s one-step compact-clustering regularizer uses cross-entropy between a label-derived transition target and a softmax of pair similarities. With only labeled data, its target is uniform over the class. That formulation retains graph/self-transition conventions and accompanies a classifier loss; it is not exactly SupCon. Class-conditioned pair learning did not originate here. [S5](#sources)

The immediate construction follows SimCLR: independent views, shared encoder, temporary projector, normalized similarities, temperature, and representation evaluation. SupCon replaces the instance-only positive relation with the class relation and studies two multi-positive reductions. Its contribution includes the large-scale supervised recipe and reduction comparison. Reuse the [SimCLR report](simclr-2020-contrastive-visual-learning.md) for established augmentation/projector findings, not as proof for every SupCon configuration.

Let a source batch contain $B$ labeled images, with $V$ views each and $M=BV$ view instances. Use view-major index $i=vB+b$. The encoder output is $h_i=f_\theta(x_i)\in\mathbb R^D$; the projector receives either $h_i$ or $h_i/\|h_i\|_2$, depending on the recipe, and produces $u_i$. The contrasted vector is $z_i=u_i/\|u_i\|_2\in\mathbb R^d$.

$$
A(i)=\{0,\ldots,M-1\}\setminus\{i\},\quad
P(i)=\{j\in A(i):y_j=y_i\},\quad
q_{ij}=\frac{\exp(z_i^\top z_j/\tau)}
{\sum_{a\in A(i)}\exp(z_i^\top z_a/\tau)}.
$$

For a class containing $n_c$ source examples, a two-view anchor has $2n_c-1$ positives. Its other augmentation remains positive; only the identical view instance is excluded. All positives remain in the denominator. The selected objective and alternative are

$$
\ell_i^{\rm out}=-\frac1{|P(i)|}\sum_{p\in P(i)}\log q_{ip},\qquad
\ell_i^{\rm in}=-\log\left(\frac1{|P(i)|}\sum_{p\in P(i)}q_{ip}\right),\qquad
L=\frac{c(\tau)}{|I|}\sum_{i\in I}\ell_i.
$$

$I$ is the chosen anchor set. The paper prints an anchor sum; both releases average anchors. The ImageNet recipe multiplies by $c(\tau)=\tau$. PyTorch uses $c(\tau)=\tau/\tau_0$, with base temperature $\tau_0=0.07$ by default. Unscaled $c=1$ is another experiment. Changing the coefficient changes updates and their balance against weight decay. Temperature additionally changes the probability distribution; learning-rate rescaling alone does not undo it. [S1–S4](#sources)

For one anchor, treating candidates as fixed,

$$
\frac{\partial\ell_i^{\rm out}}{\partial z_i}
=\frac1\tau\left(\sum_{a\in A(i)}q_{ia}z_a
-\frac1{|P(i)|}\sum_{p\in P(i)}z_p\right).
$$

Inside-log replaces the uniform positive target with probabilities normalized only over positives. The complete batch gradient also includes a vector's candidate role in other anchors' terms. Neither path is detached. An easy positive can have a repulsive coefficient when its probability exceeds $1/|P(i)|$. The normalization Jacobian is $(I-z_i z_i^\top)/\|u_i\|_2$. This directional reweighting does not guarantee that every geometrically harder pair has a larger total gradient.

## What the diagrams establish

Rendered supplied-PDF pages 1, 2, 5, 7, and 8 were inspected. Figure 2 shows another dog moving from negative in instance discrimination to positive under the dog label; the other augmentation of the anchor remains positive. It does not specify positive averaging or self-diagonal exclusion; equations and callers provide those operations.

Figure 1 compares accuracy and model size across architecture and augmentation choices, so cannot isolate the loss. Figure 3 concerns natural image corruptions. Figure 4 shows sensitivity within tested settings. Tables 1–4 and implementations were read alongside the figures. The external supplement's schematic and plots were read as text/captions but not visually inspected: preview paths did not deliver them. All four supplied main-paper figures were viewed. No unviewed diagram resolves a core implementation choice.

## Evidence and possible causes

| Evidence | Supported decision | Competing explanation or limit |
|---|---|---|
| Table 1: outside-log 78.7 versus inside-log 67.4, ResNet-50, source batch 6,144 | Preserve reduction as a separately selectable objective | An upper bound alone does not establish generalization superiority |
| Table 3: ResNet-200 SupCon 81.4 versus authors' cross-entropy 80.9 | Strong alternative under these recipes | Abstract's 0.8-point comparison uses the separately reported 80.6 baseline; authors' own row differs by 0.5 |
| Table 4: transfer benchmarks | Evaluate intended transfer task | ResNet-50 mean 84.27 versus cross-entropy 84.67; some fine-grained tasks improve, SUN397 falls |
| Figures 3–4 | Test corruption error and configuration sensitivity | Selected sensitivity slices do not establish robustness to all recipes |
| Supplement positive cap | Separate extra positives from denominator changes | Removed same-class candidates are excluded, not relabeled negative |
| Supplement optimizer grid | Tune representation and classifier phases separately | Learning rates were optimized per optimizer, so this is a tuned-recipe comparison |

The corrected inequality is $\ell_i^{\rm in}\leq\ell_i^{\rm out}$. Two positive probabilities $0.8,0.1$ and one negative probability $0.1$ give losses about $0.799$ and $1.263$. Equality requires equal positive probabilities. The corrected arXiv version repairs the supplied page's direction; superior accuracy still does not follow from the bound alone. [S1, S2](#sources)

With one positive and one negative, the exact loss is $\log(1+\exp((s_n-s_p)/\tau))$, a softplus ranking loss. The supplement uses approximations in its triplet connection. This is not exactly hinge triplet loss and has no finite region of identically zero gradient. Instance-only positive selection recovers that contrastive loss form only when candidates, normalization, scaling, and reduction also match; it does not recover every SimCLR training choice.

Later Balanced Contrastive Learning (BCL) studies class-frequency effects on negative contributions. Its class averaging and classifier-derived prototypes are distinct interventions. In its CIFAR-100 long-tail ablation, neither component alone improves the stated baseline, while their combination does. Anchor reweighting alone does not reproduce BCL. [S6](#sources)

## Implement the method

### Primitive and state contracts

The following original pseudocode follows equations and active callers. A standard ResNet primitive returns a pooled vector and exposes gradients and BatchNorm running buffers. ENCODE selects current-batch or stored statistics independently of buffer updates. Convolution, affine layers, ReLU, autodifferentiation, and standard image transforms are primitives; method-specific operations are expanded.

LSE(a) means maximum plus log of the sum of shifted exponentials, for a nonempty finite vector. UNIT rejects non-finite entries, non-finite computed norms, and norms at or below a declared positive norm_floor before division. The floor is a recorded numerical port setting, not a reported SupCon hyperparameter. Norms, similarities, and reductions use at least float32. Shown numerical checks abort the current attempt without accepting a new checkpoint. CIFAR can explicitly resume a completed epoch; failure before the first checkpoint requires fresh initialization. The TensorFlow phase sketch and isolated adaptation step do not implement automatic checkpoint recovery. Discard their mutated in-memory state after failure rather than continuing from a partially completed update.

Stop-gradient blocks derivatives only; it does not switch BatchNorm mode or freeze buffers. SGD_UPDATE uses ordinary momentum without Nesterov or dampening. Dimensions, transforms, phase schedules, normalization and label maps belong in the saved configuration.

### 1. Pair objective and cap

Inputs are live normalized features Z[B,V,d], labels or nonnegative source-relation weights, and explicit objective choices. Two-view class labels guarantee at least one positive. The general kernel also defines one-view/custom-mask zero-positive behavior.

```text
UNIT(H, norm_floor):
    require norm_floor>0 and all entries H finite
    r = sqrt(sum(H*H, axis=last, accumulation=float32))
    require all r finite and all r>norm_floor
    return H/r[...,None]                          # live normalization gradient

PAIR_LOSS(Z, labels, source_weights, anchor_mode, tau, scale,
          reduction, empty_policy, excluded=None, anchor_ids=None):
    require finite tau>0 and finite scale>0
    require finite unit rows Z; B,V,d=shape(Z); M=B*V; require M>=2
    require exactly one of labels or source_weights is provided
    if labels provided: W[b,c]=float(labels[b]==labels[c]) for all b,c
    else: W=source_weights; require shape(W)==[B,B], finite W>=0
    F=concatenate([Z[:,v,:] for v in 0..V-1])
    require anchor_mode in {"all","first_view"}
    anchors=range(M) if anchor_mode=="all" else range(B)
    if anchor_ids is not None:
        require distinct nonempty anchor_ids, each in [0,M-1]
        anchors=anchor_ids
    require empty_policy in {"zero_over_all","mean_valid"}
    row_losses=[]; valid_rows=0
    for i in anchors:
        allowed=[j for j in range(M) if j!=i and (excluded is None or not excluded(i,j))]
        require length(allowed)>0
        positives=[j for j in allowed if W[i%B,j%B]>0]
        if length(positives)==0:
            row_losses.append(0*sum(F)); continue  # zero before any log
        q=[W[i%B,j%B] for j in positives]; q=q/sum(q)
        logits=[dot(F[i],F[j])/tau for j in allowed]; require finite logits
        log_den=LSE(logits)
        positive_logp=[dot(F[i],F[j])/tau-log_den for j in positives]
        if reduction=="outside": ell=-sum(q*positive_logp)
        else:
            require reduction=="inside"
            ell=-LSE(log(q)+positive_logp)
        row_losses.append(ell); valid_rows+=1
    require valid_rows>0
    divisor=length(anchors) if empty_policy=="zero_over_all" else valid_rows
    return scale*sum(row_losses)/divisor           # gradients through BOTH F roles

BUILD_CAP_EXCLUSIONS(labels,V,max_other_sources):
    B=length(labels)
    require V>=2 and integer max_other_sources in [0,B-1]
    for b in 0..B-1:
        same=[c for c in 0..B-1 if c!=b and labels[c]==labels[b]]
        keep[b]={b} union first max_other_sources of sorted(same)
    return predicate(i,j): labels[i%B]==labels[j%B] and j%B not in keep[i%B]

CONTRASTIVE_FORWARD(images,labels,encoder,projector,cfg):
    B=length(images); V=cfg.views
    views=[[cfg.augment(images[b]) for b in 0..B-1] for v in 0..V-1]
    H=ENCODE(concatenate(views),stats="batch",update_buffers=True)
    input_to_head=UNIT(H,cfg.norm_floor) if cfg.normalize_encoder else H
    F=UNIT(projector(input_to_head),cfg.norm_floor)
    Z[b,v,:]=F[v*B+b,:] for every b,v
    exclusions=None if cfg.cap is None else BUILD_CAP_EXCLUSIONS(labels,V,cfg.cap)
    loss=PAIR_LOSS(Z,labels,None,cfg.anchor_mode,cfg.tau,cfg.scale,
                   cfg.reduction,"zero_over_all",exclusions)
    return loss,H,Z                               # no feature detach
```

This cap counts other source examples, each contributing all views. With two views and $k$ selected other sources, at most $2k+1$ positives remain. TensorFlow's positives_cap instead counts selected extra views and requires a multiple of $V$. With binary class masks, identical source order and mapped cap $Vk$, its documented lower-index top-k tie rule selects the same first eligible sources as this reconstruction. This cap control is not instance-only contrast: instance-only contrast keeps other sources in its denominator as negatives.

PyTorch's patched zero-positive behavior uses zero loss with the original all-anchor divisor. Mean-valid changes weighting. This reconstruction rejects batches with no positive anchors and a single total candidate; it does not reject every zero-gradient batch. At tiny temperatures the source's self-inclusive row-max subtraction can underflow all allowed exponentials; allowed-candidate log-sum-exp is mathematically equivalent for nondegenerate inputs and safer numerically. Positive losses never multiply zero by a masked infinity.

### 2. Concrete CIFAR training, transfer and export

This caller fixes the PyTorch recipe family. ResNet-50 has a $3\times3$ stride-one stem, no initial max-pool, bottleneck stage counts $[3,4,6,3]$, and pooled width 2,048. Convolutions use fan-out He-normal initialization; BatchNorm has scale one, offset/mean zero and variance one. The optional zero-residual-scale flag is off. Affine layers use the release's ordinary fan-in uniform weight/bias initialization. The projector is affine $2048\to2048$, ReLU, affine $2048\to128$, receiving raw pooled features and normalizing only its output. [S4](#sources)

The documented pretraining command uses batch 1,024, learning rate 0.5, temperature 0.1, 1,000 epochs, momentum 0.9, weight decay $10^{-4}$, and cosine decay. Bare defaults use batch 256, learning rate 0.05 and temperature 0.07. The documented classifier command uses batch 512, learning rate 5, 100 epochs, momentum 0.9, no decay penalty, and learning-rate decay by 0.2 after epochs 60, 75, 90. Classifier warm-up is opt-in; representation warm-up is automatic above batch 256.

Representation augmentation independently applies random resized crop to $32\times32$, area $[0.2,1]$, horizontal flip, color jitter $(0.4,0.4,0.4,0.1)$ with probability 0.8, grayscale with probability 0.2, and dataset normalization. Classifier training uses crop/flip only; evaluation uses the original image and normalization. CIFAR-10 mean/std are $(0.4914,0.4822,0.4465)/(0.2023,0.1994,0.2010)$; CIFAR-100 uses $(0.5071,0.4867,0.4408)/(0.2675,0.2565,0.2761)$. Retain the standard random-resized-crop aspect-ratio settings in the exact transform configuration.

The helper uses one-based epochs and zero-based batches. Warm-up's last batch is slightly below its target; the next epoch follows the schedule. Epoch-boundary checkpoints contain model parameters, buffers, optimizer, phase, next epoch, selected classifier, dataset/configuration identity, sampler and augmentation random states. A separately saved classifier_init_seed determines the new head independently of these streams, including on a restart at the phase boundary. The reconstruction adds restoration and classifier export absent from the minimal evaluation script; exact replay still requires deterministic operators and data loading.

```text
PT_LR(epoch,batch_index,batches_per_epoch,schedule):
    eta=schedule.peak
    if schedule.kind=="cosine":
        low=schedule.peak*schedule.decay**3
        eta=low+(schedule.peak-low)*(1+cos(pi*epoch/schedule.epochs))/2
    else:
        require schedule.kind=="step"
        eta=schedule.peak*schedule.decay**count(epoch>m for m in schedule.milestones)
    if schedule.warm and epoch<=10:
        target=schedule.peak
        if schedule.kind=="cosine":
            target=low+(schedule.peak-low)*(1+cos(pi*10/schedule.epochs))/2
        fraction=(batch_index+(epoch-1)*batches_per_epoch)/(10*batches_per_epoch)
        eta=0.01+fraction*(target-0.01)
    return eta

SGD_UPDATE(parameters,velocity,gradients,eta,momentum,weight_decay):
    for p in parameters:
        g=gradients[p]+weight_decay*p
        velocity[p]=momentum*velocity[p]+g
        p=p-eta*velocity[p]

FIT_CIFAR(train,validation,cfg,resume=None):
    require cfg.views==2 and cfg.recipe=="pytorch_cifar"
    # cfg: raw encoder input to projector, all anchors, outside reduction,
    # temperature/base-temperature scale, chosen cap or None, norm_floor.
    if resume is None:
        initialize encoder and projector as specified; classifier=None
        velocity=zeros_like(encoder,projector); phase="representation"; next_epoch=1
        best_state=None; best_metric=-infinity
        initialize sampler and augmentation streams from cfg.seed
    else:
        require resume.cfg==cfg and resume.data_identity==identity(train,validation)
        restore encoder,projector,classifier,velocity,phase,next_epoch,best_state,best_metric
        restore sampler and augmentation random streams
    if phase=="representation":
        for epoch in next_epoch..cfg.representation_schedule.epochs:
            batches=shuffled_source_batches(train,cfg.batch_size)
            for b,(images,labels) in enumerate(batches):
                clear parameter gradients
                loss,H,Z=CONTRASTIVE_FORWARD(images,labels,encoder,projector,cfg)
                require loss finite
                gradients=differentiate(loss,encoder+projector); require finite gradients
                eta=PT_LR(epoch,b,length(batches),cfg.representation_schedule)
                SGD_UPDATE(encoder+projector,velocity,gradients,eta,0.9,1e-4)
                require parameters,velocity,and encoder buffers finite
            save completed epoch with all state and next_epoch=epoch+1
        phase="classifier"; next_epoch=1
        freeze encoder parameters and running buffers
        head_rng=new random generator(cfg.classifier_init_seed)
        classifier=new affine [D,number_of_classes] with fan-in uniform weights/bias from head_rng
        velocity=zeros_like(classifier); best_metric=-infinity; best_state=None
    for epoch in next_epoch..cfg.classifier_schedule.epochs:
        batches=shuffled_source_batches(train,cfg.classifier_batch)
        for b,(images,labels) in enumerate(batches):
            X=classifier_crop_flip_and_normalization(images)
            H=stop_gradient(ENCODE(X,stats="running",update_buffers=False))
            logits=H@classifier.W+classifier.bias
            loss=mean(LSE(logits[i,:])-logits[i,labels[i]] for i in batch)
            require loss finite; clear classifier gradients
            gradients=differentiate(loss,classifier); require finite gradients
            eta=PT_LR(epoch,b,length(batches),cfg.classifier_schedule)
            SGD_UPDATE(classifier,velocity,gradients,eta,0.9,0)
            require classifier and velocity finite
        metric=accuracy(INFER(validation.images,encoder,classifier,cfg),validation.labels)
        if metric>best_metric: best_metric=metric; best_state=copy(classifier)
        save completed epoch with phase,next_epoch=epoch+1,best_state,all remaining state
    require best_state exists; classifier=best_state
    return bundle(encoder parameters+buffers,classifier,cfg,input_normalization,class_label_map)

INFER(images,encoder,classifier,cfg):
    X=evaluation_transform(images,cfg)
    H=ENCODE(X,stats="running",update_buffers=False)
    logits=H@classifier.W+classifier.bias
    return argmax(logits,axis=class) mapped through saved class_label_map
```

The release repeatedly evaluates the benchmark test split and reports best accuracy; it does not save a fitted deployment head. The reconstruction selects on a separate validation split and exports the head, leaving test data untouched. Record this evaluation change. A transferable representation export may omit both heads and return raw $h$ with width and preprocessing specified. Retain the projector only in checkpoints needed to resume representation training.

PyTorch gathers encoder outputs through DataParallel and computes its loss over that batch. Its README says syncBN is ineffective there. A distributed port must choose BatchNorm semantics explicitly. For a global objective, an autograd-capable gather must sum candidate-role contributions in backward. With equal local batches, average local-anchor losses and average parameter gradients once. Do not detach remote candidates or average gradients twice. Global self index is $vB_{\rm global}+rB_{\rm local}+b$. Local-negative training is a separate control.

### 3. ImageNet phase behavior is a separate recipe

TensorFlow normalizes the encoder output before both heads. Its selected SupCon projector is one bias-free linear $2048\to128$ layer initialized with normal standard deviation 0.01, followed by normalization, without projector BatchNorm. The classifier has Glorot-uniform weights and zero bias. The same repository's SimCLR group selects another projector, normalization, and loss scaling. [S3](#sources)

| Setting | ResNet-50 script | ResNet-200 script |
|---|---|---|
| Source batch / representation epochs | 6,144 / 350 | 4,096 / 700 |
| Transform | AutoAugment, magnitude 1 | Stacked RandAugment |
| Representation optimizer | LARS, momentum 0.9, trust coefficient 0.001 | Same |
| Base learning rate / decay | 0.4 / cosine | 0.2 / cosine |
| Representation weight decay | $10^{-3}$ | $10^{-4}$ |
| Classifier phase | 90 epochs, TensorFlow v1 uncentered RMSProp, base rate 0.05, decay $0.97$ per 0.5 epoch | Same |
| RMSProp parameters | Decay 0.9, momentum 0.9, epsilon $0.001$ inside the square root | Same |
| Classifier decay / label smoothing | $10^{-6}$ / 0.05 | Same |
| Temperature / loss multiplier | 0.1 / $\tau$ | Same |

Base learning rates are multiplied by source batch divided by 256. Both phases warm up for 12 epochs, separately. Cosine decay covers the time after warm-up. Encoder convolutions use TensorFlow variance-scaling initialization. The last BatchNorm in each residual branch starts with scale zero, other scales start at one, offsets and running means at zero, and running variances at one; momentum is 0.9 and epsilon is $10^{-5}$. This differs from the PyTorch default residual scale. Phase two still forwards two views but classifies only the first; both affect batch statistics.

For both documented scripts, the flag entrypoint sets stage_2_rmsprop_epsilon to 0.001 and passes it through stage configuration into the optimizer constructor. It overrides the generic helper's default of 1.0. The update is divided by the square root of the squared-gradient state plus epsilon; placing epsilon outside that root is another algorithm. The squared-gradient slot still initializes to one and momentum to zero. These are TensorFlow v1 RMSProp conventions, not interchangeable Keras defaults. [S3](#sources)

The following expands phase operations. ENCODE and image augmentation are the configured standard backbone/preprocessing primitives. In this TPU recipe, every encoder BatchNorm uses GLOBAL_BN below over both views, spatial positions, and all participating replicas with equal counts. Its moment derivatives remain live. Local CPU/GPU statistics are a different source backend behavior. Distributed mean/gather become identity on one device. Loss anchors are local while candidates are globally gathered; labels follow the same gather order.

```text
COLLECTIVE_REQUIRE(condition):
    all_ok=all_reduce_boolean_and(condition)
    if not all_ok: abort this attempt on every replica

GLOBAL_UNIT(H,norm_floor):
    r=sqrt(sum(H*H,axis=last,accumulation=float32))
    COLLECTIVE_REQUIRE(norm_floor>0 and all H finite and all r finite and all r>norm_floor)
    return H/r[...,None]

GLOBAL_BN(X,bn,update_buffers):
    # Channel-wise moments; reduce local batch (both views) and spatial axes.
    local_mean=mean(X,axes=batch_and_spatial)
    local_var=mean((X-local_mean)**2,axes=batch_and_spatial)
    mu=all_reduce_mean(local_mean)
    var=all_reduce_mean(local_var+(local_mean-mu)**2)
    Y=bn.gamma*(X-mu)/sqrt(var+1e-5)+bn.beta
    if update_buffers:
        bn.running_mean=0.9*bn.running_mean+0.1*stop_gradient(mu)
        bn.running_var=0.9*bn.running_var+0.1*stop_gradient(var)
    return Y                                    # gradients through mu and var

TF_STAGE_LR(step,phase,cfg):
    s=cfg.train_count/cfg.source_batch
    start=0 if phase==1 else cfg.epochs1
    duration=cfg.epochs1 if phase==1 else cfg.epochs2
    peak=cfg.base_lr[phase]*cfg.source_batch/256
    warm_steps=int(12*s); local_step=step-int(start*s)
    if local_step<warm_steps: return peak*local_step/warm_steps
    t=step-int((start+12)*s)
    if phase==1:
        decay_steps=int((duration-12)*s); require decay_steps>0
        return peak*(1+cos(pi*min(t/decay_steps,1)))/2
    return peak*0.97**floor(t/(0.5*s))

TF_PHASE_STEP(images,labels,state,cfg):
    encoder,projector,classifier = state.encoder,state.projector,state.classifier
    B=length(images); C=cfg.number_of_classes; d=cfg.projection_width
    phase=1 if state.step<floor(cfg.epochs1*cfg.train_count/cfg.source_batch) else 2
    X=concatenate(two independent configured views of each source,view-major)
    COLLECTIVE_REQUIRE(all X finite)
    H=ENCODE(X,stats="batch",update_buffers=(phase==1),batch_norm=GLOBAL_BN)
    Hn=GLOBAL_UNIT(H,cfg.norm_floor)
    if phase==1:
        Z=reshape_view_major(GLOBAL_UNIT(Hn@projector.W,cfg.norm_floor),[B,2,d])
        global_Z=autograd_all_gather(Z,axis=source) # rank-major source axis; backward sums uses
        global_labels=all_gather(labels,axis=source)
        global_B=length(global_labels); local_ids=[v*global_B+rank*B+b for v in 0..1 for b in 0..B-1]
        objective=PAIR_LOSS(global_Z,global_labels,None,"all",0.1,0.1,"outside","zero_over_all",
                            anchor_ids=local_ids)
        gradients=differentiate(objective,encoder+projector)
        COLLECTIVE_REQUIRE(objective finite and all gradients finite)
        gradients=distributed_mean_of_parameter_gradients(gradients)
        eta=TF_STAGE_LR(state.step,1,cfg)
        for p in encoder+projector:
            g=gradients[p]
            if p is not a BatchNorm parameter: g+=cfg.wd1*p
            trust=1
            if p is not a BatchNorm parameter and norm(p)>0 and norm(g)>0:
                trust=0.001*norm(p)/norm(g)
            state.lars_velocity[p]=0.9*state.lars_velocity[p]+eta*trust*g
            p-=state.lars_velocity[p]
    else:
        Hfirst=stop_gradient(Hn[0:B])
        logits=Hfirst@classifier.W+classifier.bias
        targets=0.95*one_hot(labels,C)+0.05/C
        objective=mean(LSE(logits[i,:])-sum(targets[i,:]*logits[i,:]) for i in batch)
        objective+=cfg.wd2*sum(p*p/2 for p in classifier)
        gradients=differentiate(objective,classifier)
        COLLECTIVE_REQUIRE(objective finite and all gradients finite)
        gradients=distributed_mean_of_parameter_gradients(gradients)
        eta=TF_STAGE_LR(state.step,2,cfg)
        for p in classifier:
            g=gradients[p]
            state.rms[p]=0.9*state.rms[p]+0.1*g*g
            state.rms_velocity[p]=0.9*state.rms_velocity[p]+eta*g/sqrt(state.rms[p]+0.001)
            p-=state.rms_velocity[p]
    COLLECTIVE_REQUIRE(all parameters,optimizer slots,and BN buffers finite)
    state.step+=1
    return state

FIT_TF_PHASES(train,cfg):
    initialize encoder,projector,classifier with the selected TensorFlow recipe
    initialize LARS velocities to zero; RMSProp squared slots to one and velocities to zero
    state=record(encoder,projector,classifier,optimizer slots,step=0)
    synchronize initial parameters and BN buffers across replicas
    while state.step<floor((cfg.epochs1+cfg.epochs2)*cfg.train_count/cfg.source_batch):
        images,labels=next_shuffled_full_source_batch(train)
        state=TF_PHASE_STEP(images,labels,state,cfg)
    export encoder parameters+running buffers,classifier,preprocessing,label map
    # Inference: one view; running stats; normalize pooled feature; affine classifier; argmax.
```

This state sketch expresses single-device phase mathematics and source-specific optimizer state. It does not claim that CPU/GPU collectives reproduce the TPU implementation. For distributed exactness, construct a differentiable global Z and global labels, use local anchor indices with the global self index above, divide each local sum by its local anchor count, and perform one cross-rank gradient mean. The gather backward must sum contributions from all consuming ranks. All ranks must agree on failures before leaving collectives.

In ordinary TensorFlow phase two, disabling BatchNorm update operations freezes stored averages, while forward normalization still uses batch statistics. The default exported contrastive_eval signature uses stored statistics; contrastive_train is a separate batch-dependent signature. A warm-start run can explicitly select evaluation-mode BatchNorm during classifier training. The PyTorch caller already does so. These are independently selectable classifier protocols.

The standalone TensorFlow loss's one-input-view branch divides by positive count a second time. Its ordinary trainer always constructs two input views, so does not exercise that branch. One anchor view with two candidate views also does not exercise it. Do not carry the extra division into ordinary SupCon.

### Hand traces through callers

For $B=3,V=2$, labels $[a,a,b]$ become $[a,a,b,a,a,b]$. Anchor 0 has positives $[1,3,4]$; anchor 2 has $[5]$. With equal logits both unscaled losses are $\log5$. A global positive-count divisor would weight these anchors differently. With cap zero, anchor 0 keeps candidate 3 positive and excludes 1 and 4 entirely: candidates $[2,3,5]$ give $\log3$. Instance-only contrast keeps five candidates and gives $\log5$. The next encoder gradient differs despite one retained positive.

First-view anchors are $[0,1,2]$ but all six features remain candidates; second-view encoder paths receive gradients. In a one-view custom relation with one empty anchor and another loss $a$, zero-over-all gives $a/2$, whereas mean-valid gives $a$. The divisor reaches the SGD update.

At the CIFAR phase boundary, representation momentum is discarded, classifier momentum starts at zero, and encoder buffers stop updating. Only the new head changes. At the TensorFlow boundary, LARS state stops and RMSProp activates; batch statistics still affect first-view logits while stored buffers remain fixed. Inference switches to stored statistics and normalizes the encoder feature. Feeding raw PyTorch-style features to that head changes logits.

## Use and adapt the method

These changes are implementable proposals, not measured improvements. Compare original recipe, changed method under original settings, and changed method under a bounded retuning budget. Give the original comparable tuning effort before attributing gains to structure.

| Change | Weights and initial behavior | Coupled training and decision |
|---|---|---|
| Replace/remove projector | Keep encoder; initialize new nonzero projector; reset its slots | No general function preservation. Check feature/gradient norms; retune rate and temperature separately; compare raw versus projected transfer |
| Pretrained encoder | Reuse compatible weights/buffers; initialize heads separately | Establish frozen baseline; compare lower encoder rate with full-rate adaptation; choose BN behavior separately. A wholly zero projector breaks normalization |
| Batch size/accumulation | Keep compatible weights; retain slots only for deliberate continuation | Microbatch accumulation creates no cross-microbatch candidates. Specify candidates, source examples per update, warm-up and horizon |
| Joint classifier | Initialize affine head; detach its encoder input | Separate head schedule preserves the representation objective. Removing detach creates joint classification/contrastive training with a new loss-weight choice |
| Long-tailed labels | Reuse model; change sampler or anchor weights | Class-balanced anchor means differ from balanced candidates. Inspect per-frequency accuracy and counts; this is not the full BCL recipe |
| Multilabel/uncertain relation | Keep compatible weights; supply nonnegative relationships and exclusions | Use weighted positive averaging. Raw multi-hot vectors in TensorFlow's one-hot dot-product path can produce mask values above one and negative “negative” weights |

For a concrete multilabel hypothesis, use label-set Jaccard overlap as source weights, retain self-source weight one for two views, and exclude unknown-label cross-source pairs instead of treating them as negatives.

```text
RELATION_FROM_LABEL_SETS(label_sets,known):
    B=length(label_sets)
    for b,c in all source pairs:
        if b==c: W[b,c]=1; E[b,c]=False
        else if not known[b] or not known[c]: W[b,c]=0; E[b,c]=True
        else:
            union_size=size(label_sets[b] union label_sets[c])
            W[b,c]=0 if union_size==0 else size(intersection(label_sets[b],label_sets[c]))/union_size
            E[b,c]=False
    return W,predicate(i,j): E[i%B,j%B]

WEIGHTED_RELATION_STEP(images,label_sets,known,encoder,projector,velocity,cfg):
    B=length(images); W,exclusions=RELATION_FROM_LABEL_SETS(label_sets,known)
    views=[[cfg.augment(images[b]) for b in 0..B-1] for v in 0..1]
    H=ENCODE(concatenate(views),stats=cfg.bn_stats,update_buffers=cfg.bn_update)
    Z=reshape_view_major(UNIT(projector(H),cfg.norm_floor),[B,2,d])
    loss=PAIR_LOSS(Z,None,W,"all",cfg.tau,cfg.scale,"outside","zero_over_all",exclusions)
    require finite loss; clear gradients
    gradients=differentiate(loss,encoder+projector); require finite gradients
    SGD_UPDATE(encoder+projector,velocity,gradients,cfg.lr,cfg.momentum,cfg.wd)
    require parameters,velocity,buffers finite
    return encoder,projector,velocity
```

The adaptation fixes raw encoder input to the projector, as in CIFAR. A normalized-input checkpoint must retain that normalization or treat its removal as another change. Its output is an encoder/projector training state; export the encoder for downstream use. If every label is unknown, each anchor contrasts only with its other view: all losses and contrastive gradients are zero, although momentum, weight decay and BatchNorm buffers can still change. Unknown images in a mixed batch can also affect other features through batch statistics. The positive-count guard does not diagnose these effects. A multilabel classifier needs a separately specified per-label objective and decoder; original single-class argmax is not that decoder. No multilabel benefit is claimed.

For detached-head joint training, use one encoder forward for both losses, send contrastive gradients into encoder/projector and classification gradients only into the head, then update each group once with its own schedule. A second encoder forward changes BatchNorm updates. Removing detach requires combining weighted gradients before the encoder update and a new controlled comparison.

A detached classifier can be added to the CIFAR caller without a second encoder forward. Initialize it once with the same explicit affine initializer and independent seed as the separate-phase head. Keep its optimizer slots separate. The output is a trainable bundle; evaluation uses INFER with stored encoder statistics.

```text
DETACHED_HEAD_STEP(images,labels,encoder,projector,classifier,vel_rep,vel_head,cfg):
    loss_rep,H,Z=CONTRASTIVE_FORWARD(images,labels,encoder,projector,cfg)
    B=length(images)
    logits=stop_gradient(H[0:B])@classifier.W+classifier.bias
    loss_head=mean(LSE(logits[i,:])-logits[i,labels[i]] for i in 0..B-1)
    clear all parameter gradients
    grad_rep=differentiate(loss_rep,encoder+projector)
    grad_head=differentiate(loss_head,classifier)
    require losses and gradients finite
    SGD_UPDATE(encoder+projector,vel_rep,grad_rep,cfg.lr_rep,0.9,cfg.wd_rep)
    SGD_UPDATE(classifier,vel_head,grad_head,cfg.lr_head,0.9,cfg.wd_head)
    require parameters,optimizer slots,and buffers finite
    return encoder,projector,classifier,vel_rep,vel_head
```

The exact score-chunk adaptation below fixes two-view class labels, all anchors, no cap and outside reduction. It changes neither weights nor initialization. Keep the original schedule for the direct-equivalence comparison. It retains encoder activations and all feature vectors, but releases each chunk's similarity graph after collecting its feature derivative; it is not an activation-memory reduction claim.

```text
CHUNKED_CLASS_LOSS_UPDATE(images,labels,encoder,projector,velocity,cfg,chunk_size):
    require cfg.views==2 and cfg.cap is None and cfg.anchor_mode=="all"
    B=length(images); M=2*B; require integer chunk_size>=1
    views=[[cfg.augment(images[b]) for b in 0..B-1] for v in 0..1]
    H=ENCODE(concatenate(views),stats="batch",update_buffers=True)
    head_input=UNIT(H,cfg.norm_floor) if cfg.normalize_encoder else H
    F=UNIT(projector(head_input),cfg.norm_floor)
    Z=reshape_view_major(F,[B,2,cfg.projection_width])
    G=zeros_like(Z); loss_value=0
    for ids in consecutive_nonempty_chunks(range(M),chunk_size):
        piece=PAIR_LOSS(Z,labels,None,"all",cfg.tau,cfg.scale,"outside",
                        "zero_over_all",anchor_ids=ids)
        weighted_piece=(length(ids)/M)*piece
        G+=differentiate(weighted_piece,Z,stop_at=Z) # both anchor and candidate roles
        loss_value+=stop_gradient(weighted_piece)
        release this piece's score graph           # preserve encoder/projector graph
    require loss_value and G finite
    gradients=vector_jacobian_product(Z,encoder+projector,G)
    require gradients finite
    SGD_UPDATE(encoder+projector,velocity,gradients,cfg.lr,cfg.momentum,cfg.wd)
    require parameters,velocity,and buffers finite
    return encoder,projector,velocity,loss_value
```

For an uneven final chunk, its factor remains its anchor count divided by the total, not equal weight per chunk. Accumulating feature derivatives before the encoder backward preserves candidate gradients from every chunk and permits one parameter update.

## Specific limits and candidate improvements

1. **Coarse labels can erase useful within-class variation.** A category may combine distinct diseases, intents or parts. Replace equality by the explicit weighted relation, compare against instance-only and class-only relations, and test held-out fine distinctions without leaking test annotations.
2. **Batch composition changes the learned problem.** Positive averaging does not equalize class frequency among anchors or negatives. A class-balanced sampler changes the empirical prior. Compare it separately with per-class anchor means and the full BCL method; inspect minority transfer and calibration.
3. **Direct pair scores require $O(M^2)$ storage.** Exact row chunks can retain all live candidates, compute identical per-row log-sum-exp and positive losses, accumulate row sums with the same global divisor, and backpropagate candidate contributions before one update. Detached caches and independently averaged chunk losses change gradients. This reduces score storage, not quadratic similarity work.
4. **Temperature and initial scale interact with optimization.** Preserve unit outputs and a nonzero projector; vary temperature and multiplier separately. Measure probability concentration and anchor/candidate gradient norms. A smaller projector or new backbone needs explicit initialization and a bounded schedule comparison.

These are operational and structural limits. Unrun experiments or source discrepancies are not proposed as innovations by themselves.

## Remaining gaps and sources

Core objective, concrete CIFAR caller and ImageNet phase semantics are reconstructable. Historical ImageNet replication additionally needs pinned preprocessing/backend settings. The paper's 8,192-key memory variant is absent from the inspected TensorFlow trainer; its complete recipe is not inferred from a checkpoint. The [MoCo report](moco-2020-momentum-contrast.md) supplies scoped queue mechanics for a separately designed labeled-queue method.

No model execution, gradient tests, training or performance measurements were used; examples are arithmetic/source traces. Proposed adaptations require validation. The [alignment/uniformity report](alignment-uniformity-2020-contrastive-representations.md) is reused only to distinguish finite-batch geometry from population claims; no unconditional uniform-optimum claim is imported into SupCon.

<a id="sources"></a>

- **S1 — Supplied paper:** Khosla et al., *Supervised Contrastive Learning*, NeurIPS 2020. Supplied SHA-256: 3da9d0812b27de20e3623ea0f71933dd866f10459fdf04e1129f9f5abdc093cd. [Venue record](https://proceedings.neurips.cc/paper/2020/hash/d89a66c7c80a29b1bdbab0f2a1a94af8-Abstract.html). Main §§2–4, equations 1–5, figures 1–4, tables 1–4.
- **S2 — Revision and supplement:** [arXiv v5, March 10, 2021](https://arxiv.org/abs/2004.11362v5), [corrected text](https://arxiv.org/html/2004.11362v5), [conference supplement](https://proceedings.neurips.cc/paper/2020/file/d89a66c7c80a29b1bdbab0f2a1a94af8-Supplemental.pdf). The embedded change-log numbering/dates disagree with arXiv metadata; use the latter for identity.
- **S3 — TensorFlow:** [google-research/supcon at 222560a989700a4e247e4aa9faadcbdd70188a7b](https://github.com/google-research/google-research/tree/222560a989700a4e247e4aa9faadcbdd70188a7b/supcon). Loss, active launcher, model/heads, blocks, flags, utilities and ImageNet/config scripts. This is an inspected revision, not a claim of exact 2020 bytes.
- **S4 — PyTorch:** [HobbitLong/SupContrast at 66a8fe53880d6a1084b2e4e0db0a019024d6d41a](https://github.com/HobbitLong/SupContrast/tree/66a8fe53880d6a1084b2e4e0db0a019024d6d41a). Loss, pretraining, linear evaluation, classification loader, ResNet, utilities and README; includes the 2023 zero-positive fix.
- **S5 — Antecedent:** [Kamnitsas et al., ICML 2018](https://proceedings.mlr.press/v80/kamnitsas18a.html), [primary paper §§3.1–3.2, Algorithm 1](https://proceedings.mlr.press/v80/kamnitsas18a/kamnitsas18a.pdf). Scope: target-distribution antecedent and its different graph/classifier context.
- **S6 — Later imbalance analysis:** [Zhu et al., CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Zhu_Balanced_Contrastive_Learning_for_Long-Tailed_Visual_Recognition_CVPR_2022_paper.html), [manuscript §§3.2–3.3, Table 2](https://arxiv.org/html/2207.09052v3). Full joint method is not reduced to anchor reweighting.

Source checks: 2026-11-18.

## Review status

Acceptance of a document is separate from implementation execution and measured benefit.
