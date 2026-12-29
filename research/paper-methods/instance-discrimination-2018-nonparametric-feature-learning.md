# Learning image similarity by recognizing individual training images

Wu et al. give every training image its own identity. An encoder learns to recognize an augmented view by comparing it with a stored feature for the same image and features for other images. At test time the system can retrieve neighbors of a previously unseen image. With a labeled gallery, those neighbors vote on its category. On ImageNet, the paper reports 46.5% top-1 accuracy from this vote using 128-dimensional ResNet-50 features. A separate linear classifier on higher-dimensional conv5 features reaches 54.0%. The score to use depends on which representation and prediction rule one plans to deploy. [Supplied paper, §§3–4, Table 2](https://arxiv.org/html/1805.01978)

The supplied ten-page manuscript is *Unsupervised Feature Learning via Non-Parametric Instance Discrimination*, arXiv:1805.01978v1, 5 May 2018. The catalog entry uses *Instance-level Discrimination*. This study covers the complete image-identity training step, the paper's proximal penalty, the author's released implementation, gallery retrieval, weighted classification and transfer to a labeled target. Detection and intermediate-layer support vector machines serve as experimental evidence; their general-purpose solvers are outside the method. The construction and examples below are analytical.

## How the method was built

A surrogate class can be made without a human label. Exemplar-CNN applied transformations to a seed image patch and trained a convolutional network to recognize its surrogate class through a learned output matrix. Wu et al. assign an identity to each whole training image, replace the independent classifier weight for each identity with an observed feature, and normalize the image embedding. The encoder, including its projection, still has trainable parameters. “Non-parametric” describes the table of comparison vectors and the neighbor vote. An ordinary parametric surrogate classifier's intermediate representations can also transfer. [Exemplar-CNN, §2](https://proceedings.neurips.cc/paper_files/paper/2014/file/fd1b9ae90284fca85ba3fd719f3ba756-Paper.pdf) · [Wu et al., §§2–3.1](https://arxiv.org/html/1805.01978)

Online Instance Matching had already stored person-identity features in a lookup table, blended updates into visited rows and used unlabeled detections as further competitors. In Wu et al., the persistent key is an image identifier, even when the category or the depicted person's identity is unknown. One augmented forward pass supplies a query. Its positive comparison vector can have been written an epoch ago. A new encoder pass for each noise image would defeat much of the saving. Noise-contrastive estimation (NCE) further reduces scoring work by replacing a likelihood over all identities with a binary data-versus-noise task. The inherited pieces serve distinct purposes. Storage avoids rerunning the encoder, while sampling avoids even a dot product with every row. [Xiao et al., §3.2 and Figure 3](https://openaccess.thecvf.com/content_cvpr_2017/papers/Xiao_Joint_Detection_and_CVPR_2017_paper.pdf) · [Gutmann and Hyvärinen](https://jmlr.org/papers/v13/gutmann12a.html)

### What the illustrations establish

Figure 1 motivates instance recognition with one supervised classifier's responses to a leopard. Figure 2 follows one image through a backbone, 2,048 to 128 projection in the illustrated model, normalization, and comparisons indexed by image. The sphere represents angular similarity. The arrows do not specify when features change. Figure 3 shows visually smoother loss curves at the higher plotted penalty weights, 30 and 50, with unnumbered axes. It supplies neither a mapping from penalty weight to memory momentum nor an accuracy comparison. Figure 4 overlays decreasing loss and increasing neighbor accuracy across one training history on different vertical scales. Epoch and learning rate change with both quantities. Figures 5 and 6 concern different outcomes. The former selects retrieval successes and failures, while the latter measures top-5 classification after labeled fine-tuning. Its single colorization point uses a deeper residual network. Rendered-page observations and locators

## Which training objective?

Let $N$ be the number of fixed training identities, $q_i$ the current unit query for one view of image $i$, $V_j$ its comparison table's row for identity $j$, and $t>0$ the temperature. Write $s_j=q_i^\top V_j/t$. The full non-parametric loss is $\log\sum_{j=1}^{N}\exp(s_j)-s_i$. This is the exact categorical cross-entropy against identity $i$ **for this bank**. Its computable denominator is query-specific. It still uses historical features in place of running the current encoder over the dataset.

For NCE, draw $m$ noise IDs for each positive. Uniform noise has prior mass $1/N$, so the relative mass of noise is $a=m/N$. Set $u_j=\exp(s_j)/Z$, using an estimated, frozen scalar $Z$. The paper's posterior probability of a data draw is $h_j=u_j/(u_j+a)$. For designated positive identity $i$ and noise draws $j_1,\ldots,j_m$, the loss is

$$
-\log h_i-\sum_{r=1}^m\log(1-h_{j_r}).
$$

Losses are averaged over queries. There is no second division by $m+1$. Eq. 8 approximates $Z_i$ from random bank indices and the text says initial batches suffice. The inspected release initializes $Z$ on the first forward pass, averaging over the minibatch's **positive and noise slots together**, multiplies by $N$, and never differentiates through or periodically recomputes it. Its binary denominators also include $10^{-7}$. Taking a softmax over these $m+1$ slots gives a third, different objective. In particular a common offset to all scores cancels in a softmax, while it shifts the binary data-versus-noise odds for fixed $Z$. [Wu et al., Eqs. 2–8](https://arxiv.org/html/1805.01978)

There are two historical stabilization descriptions. Eqs. 9–10 add $\lambda\lVert q_i-V_i\rVert_2^2$ to the loss and §3.1 describes writing the current feature to its row. The paper specifies unit random bank rows without defining a directional distribution. INITIALIZE normalizes vectors drawn uniformly in a cube for the PAPER reconstruction. This gives a different angular distribution from drawing uniformly on the sphere and can affect the first scores and frozen normalizer. The code has **no explicit penalty**. It mixes the detached current query with the old row and normalizes their sum during backward. Its fresh row coordinates are independent uniform draws on $[-\sqrt{3/d},\sqrt{3/d}]$ for width $d$. Their expected squared norm is one, but their individual lengths can differ. The penalty changes the query gradient immediately; memory momentum changes a future comparison. There is no general conversion from $\lambda$ to the memory coefficient. [Wu et al., §§3.1, 3.3](https://arxiv.org/html/1805.01978) · [Pinned implementation](https://github.com/zhirongw/lemniscate.pytorch/blob/f7cfe298357cb2b169cd59eb540aca24bed1f9b8/lib/NCEAverage.py)

## Construct one complete training run

### 1. Preserve the identity-to-row mapping

Inputs are a nonempty manifest of $N\ge2$ distinct image record keys (collection namespace, permanent local key) mapped bijectively to rows $0,\ldots,N-1$, an embedding width $d\ge1$, a backbone with pooled width $p$, and one policy, PAPER or RELEASE. The state owns backbone parameters, projection $W\in\mathbb{R}^{d\times p}$ and bias $b$, normalization buffers, the table $V\in\mathbb{R}^{N\times d}$, an optional log normalizer, optimizer velocity, schedule and random streams. Images and downstream class labels use separate fields. Training consumes only the image and its row ID. The following uses standard residual blocks and image transforms. Reject nonfinite values and zero divisors where a unit vector is requested.

~~~text
UNIT(x):
    require finite(x) and finite(norm2(x)) and norm2(x) > 0
    return x / norm2(x)

INITIALIZE(manifest, d, policy):
    assign one permanent row per image and save both row-to-ID and ID-to-row maps
    initialize a ResNet backbone and its linear projection from scratch
    initialize optimizer velocity to zero for every trainable tensor
    for j in 0..N-1:
        sample d independent uniform coordinates in [-sqrt(3/d), sqrt(3/d)] as v
        V[j] = UNIT(v) if policy == PAPER else v
    logZ = unset
    return all state, including manifest fingerprint and train/eval preprocessing

ENCODE(image, state, training):
    if training:
        take a random resized 224 x 224 crop, area fraction in [0.2, 1]
        apply grayscale with probability 0.2, then color jitter (0.4 each
            for brightness, contrast, saturation, hue), then random horizontal flip
    else:
        resize shorter side to 256, then center-crop 224 x 224
    convert RGB to [0,1]; subtract (0.485,0.456,0.406), divide by (0.229,0.224,0.225)
    F = last convolutional feature map of the backbone, in the designated mode
    h = average F over its two spatial axes
    q = UNIT(W times h + b)
    return q, h
~~~

The ImageNet entry builds minibatches of views using standard image operations from its contemporary library. ResNet-18 pools 512 channels and ResNet-50 pools 2,048. The release uses fixed $7\times7$ average pooling for the expected ImageNet shape. Pooling the actual spatial axes gives the same result at that shape. Pin the transform library and crop/resize interpolation if a pixel-exact replay matters. The paper does not specify every sampling detail. When calling ENCODE on a minibatch, compute each training batch-normalization statistic over its actual normalization group, without re-encoding each image as a singleton. Baseline here uses one logical bank and single-process training. Author architecture and entry

### 2. Score the batch against a snapshot

Inputs are a batch of $B>0$ unit query rows $Q$, their distinct identity row numbers $I$, a read-only table $V$, temperature $t>0$, and mode FULL or NCE. RELEASE reproduces the release loss in log space. PAPER reconstructs Eqs. 7–10 with one initial calibration batch, independent uniform noise draws and a user-declared $\lambda\ge0$. Set $\lambda=0$ in FULL here to isolate Eq. 2. Define LOGSUMEXP over its listed axis, LOGADDEXP$(x,y)=\log(\exp x+\exp y)$, and STOP to detach a quantity from gradient computation. The paper allows other numbers of initial calibration batches. The sampler below describes the same uniform distribution as the release alias sampler; its random-number stream need not match the library's.

~~~text
OBJECTIVE(Q, I, V, logZ, t, mode, policy, m, lambda):
    require I has B unique, valid rows; read V as detached for this entire call
    old = copy(V[I])
    if mode == FULL:
        scores = Q times transpose(V) / t                     # B by N
        loss = mean over i of (LOGSUMEXP(scores[i,:]) - scores[i,I[i]])
        return loss, old, logZ
    require mode == NCE and integer m >= 1
    draw J[B,m+1] independently and uniformly with replacement from 0..N-1
    J[:,0] = I                                                # noise slots remain untouched
    keys = copy(V[J])                                         # B by (m+1) by d
    S[i,r] = dot(Q[i], keys[i,r]) / t for every i,r
    if logZ is unset:
        calibration = S if policy == RELEASE else S[:,1..m]
        logZ = STOP(log(N) + LOGSUMEXP(all entries in calibration)
                    - log(number of entries in calibration))
    loga = log(m) - log(N)
    eps = 1e-7 if policy == RELEASE else 0
    logden_noise = LOGADDEXP(loga,log(eps)) if eps > 0 else loga
    U = S - logZ                                              # log model mass
    D[i,r] = LOGADDEXP(U[i,r], logden_noise)
    rowloss[i] = D[i,0] - U[i,0] + sum over r=1..m of (D[i,r] - loga)
    if policy == PAPER:
        rowloss[i] += lambda * sum over coordinates of (Q[i]-old[i])^2
    return mean(rowloss), old, logZ
~~~

If $N=2$, $m=1$ and the first positive and noise raw scores are $\log 4$ and zero, the release's initial $Z$ is $2(4+1)/2=5$, whereas the paper reconstruction with only this noise draw gives $2$. For fixed $Z=2$, one equal-score positive and negative at score zero produce ideal NCE loss $2\log 2$; a two-slot contrastive softmax gives $\log 2$. If the sampled ID equals the positive ID, both terms still count. Even though the two rows coincide, their score derivatives add, and cancel only under particular odds in the ideal loss. A categorical softmax over duplicate identical keys has zero query gradient in that example at every common score. The ideal positive derivative with respect to its score is $h_i-1$ and each noise derivative is $h_{j_r}$; divide by $B$ and backpropagate through the normalized projection. For the release replace $h$ in those derivatives by $u/(u+a+\epsilon)$, retaining the positive subtraction of one.

### 3. Differentiate, refresh visited rows and advance the optimizer

Inputs are the state above, its shuffled training manifest, one successful update per minibatch, and either RELEASE with bank momentum $0\le\rho\le1$, or PAPER using the penalty in OBJECTIVE and direct writes. The state includes the current epoch's ordered permutation, its next batch cursor, and shuffle, augmentation and noise random streams. Algorithm STEP stages changes in a private transaction: implement with copies or rollback, including batch-normalization buffers, sampled randomness, and cursor. No externally visible state advances if any prerequisite, finite check, or candidate norm check fails. This recovery policy and mean reduction for the paper are tutorial choices. Standard automatic differentiation supplies parameter gradients through the encoder and projection.

~~~text
STEP(state, batch, rate, mode, policy, t, m, rho, lambda):
    begin reversible transaction on state
    require all batch rows distinct, valid, and paired with their manifest images
    Q, H = ENCODE(batch.images, state, training=true)          # one batched pass
    L, old, znext = OBJECTIVE(Q,batch.rows,V,logZ,t,mode,policy,m,lambda)
    gradients = differentiate L for all backbone and projection parameters
    # During release backward the query derivative uses saved pre-write keys.
    # Then the bank receives the pre-optimizer features; no encoder gradient enters V.
    for local position i:
        if policy == RELEASE:
            rownext[i] = UNIT(rho * old[i] + (1-rho) * STOP(Q[i]))
        else:
            rownext[i] = STOP(Q[i])
    for each trainable parameter w:
        vnext[w] = 0.9 * velocity[w] + gradients[w] + 0.0001 * w
        wnext[w] = w - rate * vnext[w]
    require finite L, Q, gradients, rownext, updated buffers, vnext, wnext
    require znext finite whenever mode == NCE
    if any requirement fails: roll back entire transaction; return failure
    commit V[batch.rows]=rownext, logZ=znext, velocities, parameters,
           normalization buffers, advanced random streams and batch cursor
    return success, L

TRAIN(fresh_or_restored_state, mode, policy, t, m, rho, lambda):
    verify ID map, data version, dimensions, modes and saved training configuration
    for each remaining epoch e in 0..199:
        take each manifest row once in shuffled order, resuming saved cursor if present
        rate = 0.03 if e < 120 else (0.003 if e < 160 else 0.0003)
        for each remaining batch of at most 256 rows, including its shorter tail:
            status = STEP(state,batch,rate,mode,policy,t,m,rho,lambda)
            if status is failure: return failure and last committed state
        checkpoint complete state and next epoch cursor
    return trained encoder with projection, trained bank, preprocessing and ID map
~~~

The release writes $Z$ in the first forward, computes the gradient with the old gathered keys in its custom backward, refreshes the visited table rows in that backward, then steps stochastic gradient descent (SGD) in the caller. Staging the same candidate values once makes the successful one-step result agree in exact arithmetic and makes an aborted step recoverable. A genuine release forward without backward can still initialize $Z$; a skipped optimizer step after backward can still change the bank. Replaying a backward with side effects can refresh twice. The tutorial commits once per accepted minibatch. A checkpoint needs trainable tensors, running normalization buffers, bank, $Z$, map, optimizer and schedule. Exact continuation also needs the sampler and random state; the released epoch checkpoint saves the model, bank object, optimizer, epoch and best validation score, but has no complete random-stream or ID-manifest record. Changing the dataset order without rebuilding the map silently assigns old features to different images.

At $\rho=1/2$, old $(1,0)$ and query $(0,1)$ produce $(1,1)/\sqrt2$ after a successful step. The query derivative in that step still uses $(1,0)$ wherever that ID was read. If the unit query is $(-1,0)$, the mixture has norm zero; this tutorial rejects the step before committing even a newly estimated $Z$. The literal code divides by that norm. An explicit penalty would already pull the current query toward the old row even at the first example; changing $\rho$ alone cannot do this.

The ImageNet start is 200 epochs, batch 256, $t=0.07$, $m=4096$, $d=128$ and the stepped rate above. The release uses SGD momentum 0.9, coupled weight decay $10^{-4}$ and bank momentum 0.5. Figure 3 does not specify a published final $\lambda$ for every reported run. Treat its 10, 30 and 50 as plotted trials. Under a different data scale, first compare at equal image exposures, then try a small held-out rate/temperature selection budget at each $m$. Lower temperature concentrates gradients; inspect loss, gradient norms and neighbor accuracy. Longer intervals between visits expose old features to more encoder drift. Compare stored versus fresh-gallery scores before raising memory momentum. The release has no warmup in the cited schedule. A different warmup or duration is an experimental change.

Setting the release's accumulation count above one divides each microbatch mean by the requested count and refreshes the bank on every backward. A later microbatch can read a row just updated by an earlier one. Unequal microbatch sizes also alter per-image weights relative to one combined mean. At an epoch tail without a complete group, the release does not step on the tail gradients; prior bank writes survive. The one-step algorithm above avoids that mode. Multiple processes would need a common snapshot, consistently weighted gradients and exactly one update per global identity to reproduce a single ordered bank. The pinned distributed branch has no explicit cross-process bank merge. Results here assume one logical bank.

## Use a trained encoder

### 4. Construct a gallery, retrieve images and predict a category

Inputs are a frozen encoder, ID-keyed reference and query manifests, and an optional reference-label mapping. Each record key is a pair (collection namespace, permanent local item key), independent of the integer bank row. The collection namespaces keep, for example, training row 0 and validation row 0 distinct. If different records represent the same image, supply an identity map from their record keys to a shared item key. Unmapped records represent distinct items unless they have the same record key. Keep the mapping fixed across all calls. DISJOINT means the study design establishes disjoint reference and query items. LEAVE_ONE_OUT removes the same item wherever the identity map places it. The reference set must contain at most one record per item. For classification supply an ordered, nonempty list of unique classes, and a reference label in that list for every gallery record. Retrieval needs neither. A STORED gallery requires finite, unit training rows after all have been visited. A FRESH gallery uses the encoder's evaluation transform.

~~~text
ITEM(record_key, identity_map):
    if record_key in identity_map: return ("shared", identity_map[record_key])
    return ("record", record_key)                     # namespaces prevent accidental equality

GALLERY(source, state, reference_manifest, identity_map, labels_or_none):
    enter evaluation mode with gradients disabled
    if source == STORED:
        require reference manifest keys equal the keys in state.row_to_ID
        for row in 0..N-1:
            key = state.row_to_ID[row]
            emit (key, ITEM(key,identity_map), copy(state.V[row]))
    else if source == FRESH:
        for batch of (key,image) in reference_manifest in any order:
            q,h = ENCODE(batch.images,state,training=false)
            for i in actual batch positions:
                key = batch.keys[i]
                emit (key, ITEM(key,identity_map), q[i])
    require every expected record key seen once, unique item keys, finite unit features
    for each emitted record g:
        g.label = NONE if labels_or_none is absent else labels_or_none[g.key]
    return records as read-only gallery separate from training state

PREDICT(queries,gallery,state,identity_map,protocol,k,tvote,task,classes,block_size):
    require unique query record keys, k >= 1, block_size >= 1, tvote > 0
    if task == classify: require nonempty unique classes and every gallery label in classes
    if protocol == DISJOINT: require query and gallery item-key sets have empty intersection
    answers = empty mapping
    enter evaluation mode with gradients disabled; keep gallery and state read-only
    for batch of queries:
        Q,H = ENCODE(batch.images,state,training=false)
        for each position i in this batch:
            key = batch.keys[i]; item = ITEM(key,identity_map); best = empty list
            for block of up to block_size gallery records:
                candidates = [(dot(Q[i],g.feature),g.key,g.label) for g in block
                              if protocol == DISJOINT or g.item != item]
                combined = sort best + candidates by descending score then ascending record key
                best = first min(k,length(combined)) records of combined
            if best empty: answers[key] = NO_NEIGHBORS; continue
            if task == retrieval:
                answers[key] = ranked list of (record key,score) from best; continue
            votes[c] = 0 for every c in classes; smax = best[0].score
            for score,neighbor_key,c in best: votes[c] += exp((score-smax)/tvote)
            ranking = classes sorted by descending votes, ties by supplied class order
            answers[key] = (first class in ranking, ranking, ranked neighbor record keys)
    return answers

EVALUATE(state,reference_manifest,reference_labels,queries,classes,identity_map,protocol):
    G = GALLERY(FRESH,state,reference_manifest,identity_map,reference_labels)
    answers = PREDICT(queries,G,state,identity_map,protocol,200,0.07,classify,classes,4096)
    require each query has a true label in classes and an entry in answers
    missing = count of answers equal to NO_NEIGHBORS
    correct = count of query keys with a predicted first class equal to their true label
    accuracy = correct / number of queries if nonempty else NO_ASSESSMENT
    return answers, accuracy, missing

RETRIEVE(state,reference_manifest,queries,identity_map,protocol,k):
    G = GALLERY(FRESH,state,reference_manifest,identity_map,NONE)
    return PREDICT(queries,G,state,identity_map,protocol,k,0.07,retrieval,NONE,4096)
~~~

Consider a DISJOINT evaluation with one reference image at local row 0, class A, and a different validation image also at local row 0, true class A. Their record keys are (train, 0) and (val, 0). With an empty identity map the query retains the reference, predicts A and counts as correct. If instead both records point to the same photo, map **both** keys to one shared item key and select LEAVE_ONE_OUT. The same reference is now excluded and the query returns NO_NEIGHBORS, counted as unclassified in all-query accuracy. Under DISJOINT an identified overlap is a protocol error. The author release compares its disjoint splits directly without a self-mask.

The blockwise selection is exact: after each block, all discarded records rank behind the first $k$ seen under the same total order. They cannot enter the global first $k$ by adding further competitors. Keeping IDs with scores is essential when blocks arrive out of order or a short final batch is encoded. The vote subtracts the same maximum for every neighbor of a query, multiplying all class totals by the same positive factor before rounding. For a unit query and three neighbors with scores $1,0.9,0.9$ and labels A, B, B, the winner at $t_\mathrm{vote}=1$ is B even though the nearest image belongs to A. At $0.07$ it is A. Block size one gives the same vote if $k=3$. Removing an exact self-match before selecting neighbors can change both the eligible count and the winner. Queries without a neighbor count as unclassified in the all-query accuracy above.

The paper uses 200 neighbors and temperature 0.07. Its release monitors top-1 using just one neighbor after each epoch and runs the 200-neighbor vote for final evaluation. The default same-domain reference uses the stored bank and its labels. For Places, the representation is trained on ImageNet, then the target training set supplies the labeled references in the target category system. ImageNet categories could not vote for the 205 scene classes. The FRESH evaluation above also measures whether stale training features hurt a same-domain result. Keep the bank for an exact restart; use a separate fresh gallery for this comparison. The release's optional gallery recomputation writes through a transpose view and can misplace a short last batch. [Paper, §§3.4 and 4.2](https://arxiv.org/html/1805.01978) · [Author recognition code](https://github.com/zhirongw/lemniscate.pytorch/blob/f7cfe298357cb2b169cd59eb540aca24bed1f9b8/test.py)

### 5. Transfer with scarce target labels

Inputs are a trained backbone, its source preprocessing, disjoint target training, validation and assessment sets with integer labels $0,\ldots,C-1$ for $C\ge2$, a positive target batch size, and declared train and evaluation image transforms appropriate for the target. The default evaluation transform is the source evaluation resize, crop and normalization. A training transform must produce the expected backbone input shape and apply compatible normalization. This reconstruction fixes the 70-epoch schedule shown below. This portable **classification adaptation** discards the old 128-dimensional projection and uses pooled backbone feature $h$. Start the new linear classifier at zero to expose its first update. The paper does not identify that initialization. FROZEN keeps the entire backbone including normalization statistics fixed; TUNE starts from the same backbone but trains its weights and normalization in training mode. A standard supervised cross-entropy probe here is distinct from the paper's intermediate-layer linear support vector machine.

~~~text
FIT_CLASSIFIER(source, training, validation, assessment, mode, classes,
               target_batch_size, train_transform, eval_transform):
    require nonempty training, validation and assessment, disjoint at the entity of interest
    require target_batch_size >= 1 and all target labels in classes = [0,..,C-1]
    copy source backbone parameters and normalization buffers
    discard source projection, its optimizer state, instance bank and logZ
    A = zeros(C, pooled_width); bclass = zeros(C)
    choose trainable = (A,bclass) plus backbone parameters only if mode == TUNE
    start fresh SGD velocities at zero; best = none
    for e in 0..69:
        rate = 0.01 * 0.1^floor(e/30)
        shuffle target training rows once and split into batches of target_batch_size
        for target batch x,y including the final shorter batch:
            x = train_transform(x)
            h = spatial mean of backbone(x), with backbone in train mode only for TUNE
            logits = h times transpose(A) + bclass
            L = mean_i(LOGSUMEXP(logits[i,:])-logits[i,y[i]])
            compute gradients for the declared trainable parameters
            for each such parameter w: stage vnew = 0.9*velocity[w] + gradient[w],
                                       wnew = w - rate*vnew  # no weight decay
            validate finite loss, gradients, parameters, buffers and velocities
            on failure discard candidate and return failure
            commit valid update
        with backbone in evaluation mode and fixed buffers, for each validation image x:
            h = spatial mean of backbone(eval_transform(x))
            predict its class by argmax of A*h+bclass, ties by smaller class
        if first epoch or higher validation top-1: save a copy of this classifier and backbone
    restore best, including buffers, and enter evaluation mode
    for each assessment ID and image x:
        h = spatial mean of restored_backbone(eval_transform(x))
        ranking[ID] = class IDs sorted by decreasing (A*h+bclass), ties by smaller class
    return best predictor, rankings, top-1 and top-min(5,C) fractions using aligned true labels
~~~

With $C=2$, one target example $h=(1,0)$ and label 0, initial logits are both zero. The rows of the classifier-weight gradient are $(-1/2,0)$ and $(1/2,0)$; the backbone's classification gradient is zero because $A=0$. The head therefore breaks the class symmetry after one ordinary update. A balanced symmetric batch can cancel that first gradient. In TUNE mode running statistics may change on this first forward even with zero weight gradient. FROZEN preserves source backbone features throughout, and the assessment uses the best saved target head. A freshly initialized supervised head does not retain the original neighbor predictions. Preserve the source encoder separately if these are still needed.

The 70 epochs and tenfold drops after 30 and 60 follow §4.3. Zero-initialized head, momentum and the no-decay choice for transfer are declared starts, as is validation-based checkpoint selection. Compare frozen and tuned backbones at equal labeled data and training effort. If full fine-tuning destroys useful neighborhoods while improving training accuracy, try a smaller backbone rate than the head's, and select by validation. Scratch initialization, supervised pretraining and source-instance weights answer different questions. Reusing just a ResNet architecture transfers none of the learned features.

## What was measured, and what the comparisons decide

| Comparison | Reported observations and conditions | Decision supported |
| --- | --- | --- |
| Classifier and noise count, Table 1 | CIFAR-10, ResNet-18, 50,000 image identities and width 128. Parametric versus full non-parametric top-1 is 60.3 versus 75.4 with a linear support vector machine, 63.0 versus 80.8 with neighbors. At $m=1,10,512,4096$, NCE neighbor scores are 42.5, 63.4, 78.4 and 80.4. At 4,096 the linear score is 70.2 versus full 75.4. | A larger sampled set approached the full-bank neighbor result in this experiment. It did not recover every evaluation score. Similar test accuracy does not imply equality of losses or gradients. |
| ImageNet and Places, Tables 2–3 | ImageNet 128-dimensional neighbors give 31.3, 33.9, 41.0, 46.5 top-1 for AlexNet, VGG16, ResNet-18 and ResNet-50; ResNet-50 conv5 linear gives 54.0. On Places, frozen ImageNet ResNet-50 gives 41.6 with neighbors and 45.5 with conv5 linear. Places AlexNet's best reported linear layer is conv4 at 34.5; its conv5 is 33.6 despite the prose associating 34.5 with conv5. | Preserve feature layer and evaluation rule. Deeper architectures change capacity, optimization and cost together. |
| Width and data volume, Tables 4–5 | ImageNet ResNet-18 at widths 32, 64, 128, 256 gives 34.0, 38.8, 41.0, 40.1 top-1. Pretraining on 0.1%, 1%, 10%, 30%, 100% gives 3.9, 10.7, 23.1, 31.7, 41.0; evaluation uses the full labeled reference set. | 128 is a defensible trial at this scale. The data sweep does not isolate unique-image diversity from total training exposure or number of identity classes. |
| Labeled adaptation, Figure 6 | ImageNet, 1–20% labeled, reported validation **top-5**. The paper describes a roughly ten-point improvement at 1%; the plotted curves depend on architecture and comparator. The residual scratch and pretrained curves approach each other near 20%. | Test the low-label regime of the intended target directly. The plot has no across-seed spread and provides no significance test. |
| Detection, Table 6 | PASCAL VOC 2007 test mean average precision after transfer is 48.1 for AlexNet and 60.5 for VGG16 with Fast R-CNN, and 65.4 for ResNet-50 with Faster R-CNN. Corresponding supervised pretraining yields 56.8, 67.3 and 76.2. Alternative unsupervised VGG transitivity gives 63.2. | Detection uses spatial features and box supervision, not neighbor voting. The ranking varies by backbone and competitor. |

For Fast R-CNN the authors freeze conv1 in AlexNet and VGG16 and reduce an initial rate of 0.001 tenfold every 50,000 iterations. For Faster R-CNN they freeze layers below the third residual block type and freeze batch normalization. The prose calls trainval both training and testing data; the table specifies VOC 2007 test. Report the table's test metric and do not infer an exact split replay from that sentence. [Paper, §§4.1–4.4](https://arxiv.org/html/1805.01978)

A plausible explanation for useful neighbors is that the same image must remain recognizable across transformations, and finite encoder capacity forces similar images to share features. The objective still rewards distinguishing a different item of the same semantic category. Shared backgrounds, texture, crop framing or repeated captures can discriminate IDs just as well. The chosen examples in Figure 5 illustrate this ambiguity. To test it, hold backbone, view count, negative count and update budget constant, stratify retrieval by shared foreground class versus shared background, and test a changed augmentation on held-out entities. For the penalty versus row momentum, use a factorial comparison with identical initialization, samples, $Z$ calibration and schedules, recording early query gradients, row ages, fresh/stored neighbor accuracy and terminal results. Retune both alternatives with the same budget before claiming one performs better. A smoother loss alone cannot choose the mechanism.

## Costs, limits and changes worth trying

A bank of $N$ length-$d$ float32 vectors occupies $4Nd$ bytes before IDs, labels, model, optimizer and allocator costs. For $1.28$ million images and $d=128$ this is 655.36 million bytes, or 625 MiB. The reported approximately 600 MB and Titan X exhaustive search of about 20 ms per image are historical measurements with limited timing detail. The release's materialized gathered keys at $B=256$, $m=4096$, $d=128$ occupy about 512 MiB on their own. Each batch also requires encoder forward and backward, $O(B(m+1)d)$ score and query-gradient work, $O(Bd)$ table refresh, and optimizer state/update for all trained weights. Full-bank scoring instead costs $O(BNd)$ with $BN$ logits; the bank still has no gradients or optimizer slots. A fresh evaluation gallery requires one encoder pass per reference. Exact retrieval costs $O(N_gd)$ per query for $N_g$ eligible references, plus selection and voting. Blockwise evaluation trades repeated merges for bounded score storage. The training bank and its normalizer can be discarded for deployment if embeddings or a separate gallery suffice. [Paper, §4.2](https://arxiv.org/html/1805.01978)

1. **If retrieval memory is the bottleneck, preserve the metric first.** PREDICT already implements the exact blockwise alternative to constructing a full query-by-gallery matrix. It retains at most $k$ winners and one score block per query. Its simple per-block sort costs up to $O((k+J)\log(k+J))$ for block width $J$. Compare against a full stable sort using tied scores and final partial blocks, with the same filters and labels. Measure latency at serving batch size. If scoring all references is still too slow, an approximate nearest-neighbor index changes candidate recall. Reject it when held-out neighbor recall or downstream vote accuracy falls below the application's tolerance even if feature extraction time is identical.
2. **If old features appear to harm a fixed, indexed dataset, isolate their age.** Build the FRESH gallery with the *same* frozen encoder, image IDs and evaluation preprocessing for every item; compare with STORED on the same queries. Stored rows mix training augmentation, visit time and momentum. A gap motivates a controlled refresh, but does not identify which of these caused it. To separate age from augmentation, freeze a checkpoint, encode identical recorded views with historical and current weights, then compare current-weight recorded views and current-weight evaluation crops. Rebuilding an evaluation gallery costs $N$ encodes and a separate $Nd$ table. The training state survives the comparison.
3. **For a stream with no revisit-able identities, change the positive construction.** A fixed per-ID bank cannot look up the last view of an unseen item. A later tested alternative, Momentum Contrast, creates two views on arrival, encodes the positive through a slowly moving second network and saves recent detached keys in a fixed queue. It changes the positive, storage lifetime and score normalization. Its separate memory-bank comparator also uses a contrastive softmax. The author repository's later 65,536-negative model uses that kind of softmax and reports 58.5% *linear* ImageNet accuracy. It cannot be compared as a single-variable change to the 2018 neighbor score. The queue's added second forward pass and age distribution matter when deciding which recipe to test. [He et al., §§3–4](https://arxiv.org/pdf/1911.05722v3) · [Author release README](https://github.com/zhirongw/lemniscate.pytorch/blob/f7cfe298357cb2b169cd59eb540aca24bed1f9b8/README.md) · [Complete queue procedure](moco-2020-momentum-contrast.md)

A labeled reference gallery can serve a new taxonomy with fixed encoder weights. A photo archive without any labels can return similar images and IDs. It cannot name an unseen category using the voting rule. In microscopy, for example, color jitter or random crops could remove the subtle signal of interest; choose transformations using the acquisition process, split by the specimen rather than its repeated images, and compare true-class and same-specimen retrieval separately when labels exist. This is a proposed transfer, with no measured benefit in Wu et al. Avoid training separate identities for repeated measurements while simultaneously treating them as known positives without first defining which physical object should be recognized.

## Sources, remaining uncertainty and review

The exact historical run that produced each reported number is unidentified. In particular, the paper and released code implement different stabilization operations, the paper does not supply a final penalty weight for each row of results, and the release README quotes 46.8% for its old ResNet-50 checkpoint where the supplied Table 2 gives 46.5%. Both numbers keep their original attribution. No training, checkpoint loading, timing or benchmark reproduction was performed for this study.
