# V-JEPA learns video features by predicting hidden regions

Adrien Bardes and colleagues, *Revisiting Feature Prediction for Learning Visual Representations from Video*, 2024. This study reconstructs the supplied 23-page version and the original public code. [Supplied version](https://arxiv.org/html/2404.08471v1) · [Release](https://github.com/facebookresearch/jepa/tree/0f772c5a1ace97e4899220bc8c99dbf212d557ca)

## What to take from the paper

A Video Joint-Embedding Predictive Architecture (V-JEPA) learns from unlabeled video. One encoder sees a few visible regions. It must give a predictor enough information to estimate the features of the hidden regions. A slowly updated copy of the encoder sees the **whole clip** to make the targets. For downstream classification, keep that copy, remove the predictor, and train a small attention-based classifier on labeled examples. This is a practical way to reuse one encoder across tasks with different labels. A model trained to fill spatial holes with access to later frames does not thereby forecast an unseen future or predict the effects of actions. [Sections 3–5 and Appendices B–D](https://arxiv.org/html/2404.08471v1)

The strongest controlled comparison is narrower than the headline scores. At matched clip count, model size and masking recipe, feature prediction improved frozen single-view Kinetics-400 accuracy from 68.6% to 73.7%. The changes on Something-Something v2 and on fully fine-tuned Kinetics were each 0.2 points. For a motion-sensitive application, the masked regions, the downstream head and the amount of video it sees all deserve their own controls. [Tables 1, 3, 4 and 14](https://arxiv.org/html/2404.08471v1)

## How the design developed

The Image-based Joint-Embedding Predictive Architecture (I-JEPA) uses a single image context and predicts features of several target blocks. Its teacher contextualizes each target using the whole image. V-JEPA retains the asymmetric information, stop-gradient and moving teacher. It changes the units to two-frame video patches, hides a union of rectangles for the whole duration, runs the same student once for each of two masks on a clip, and uses absolute error. The I-JEPA paper describes squared error and its original code uses smooth absolute error. The models share a design and require different tokenizers, positions, masks and weights. [I-JEPA study](ijepa-2023-joint-embedding-prediction.md) · [Bardes et al., Sections 2–3](https://arxiv.org/html/2404.08471v1)

Video Masked Autoencoders (VideoMAE) already sampled tubes and used high masking ratios to counter redundancy between adjacent frames. They learned to reconstruct pixels. V-JEPA predicts a learned target whose feature at a hidden patch can depend on the rest of the clip. The visible encoder, positional placeholders and smaller predictor are inherited building blocks. The contribution is their particular combination with video feature prediction and its evaluation. Changing target space also changes target construction, gradient flow and error function. With an optimal predictor and a fixed target distribution, absolute error favors a conditional median per coordinate. This argument does not guarantee that a moving teacher avoids constant outputs. Monitor variation between examples and frozen-task performance as well as training loss. [VideoMAE, Sections 3–4](https://arxiv.org/html/2203.12602v3) · [V-JEPA, Equation 1](https://arxiv.org/html/2404.08471v1)

## What the experiments distinguish

| Decision | Reported comparison and limits |
| --- | --- |
| Choose a feature or pixel target | Table 1 uses the same large Vision Transformer (ViT-L/16), 90,000 updates, batch 3,072, VideoMix2M and multi-block masks. The authors sweep learning rate and decay for both. Single-view frozen Kinetics-400 (K400), Something-Something v2 (SSv2) and ImageNet-1K change from 68.6/66.0/73.3 to 73.7/66.2/74.8, and five-clip, three-crop K400 fine-tuning from 85.4 to 85.6. Pixel target and squared error change together. Table 1 gives no uncertainty for the small differences. |
| Choose what to hide | Table 4, ViT-L/16 on K710 plus SSv2, single-view attentive probe. SSv2 top-1 is 46.4 for random 90% tubes, 49.8 when context is confined to the first 6 frames, 63.6 for the first 12, and 67.4 for full-duration multi-block. Limiting future access changes both the available evidence and the difficulty. Figure 8 uses a different base model and a linear probe. Its two-mask result also incurs a second student and predictor pass. |
| Choose data and readout | Table 2 holds updates fixed. Adding SSv2 to K710 improves SSv2 from 63.2 to 67.4 but reduces K400 from 75.8 to 72.9. Dataset size, content and sampling change together. Table 3 holds the backbone fixed and changes pooling: K400 56.7 to 73.7 and SSv2 50.1 to 66.2. The first difference is 17.0 points from the entries (caption says 17.3). Table 14 changes K400 coverage from one to eight clips: V-JEPA 73.7 to 80.9 and VideoMAE 69.4 to 77.8. A more capable probe and additional footage can improve competing models too. |
| Compare headline numbers | Table 6, frozen Huge/16 at 384 pixels, yields 81.9 K400 with 8 clips × 3 crops and 72.2 SSv2 with 2 × 3. The one-layer ImageNet probe scores 77.4. Section 5.2 attributes 77.9 to two layers. Different architectures, resolutions, data and readouts confound the cross-model comparison. Table 7 gives 54.0 ± 0.2 on SSv2 with a 5% labeled probe set, mean and standard deviation over three splits. Tables 5 and 15 separately report end-to-end fine-tuning. |

VideoMix2M combines public HowTo100M, Kinetics and SSv2 videos after removing overlap with the cited validation sets. Those checks establish the authors' reported split boundary. Neither a count of clips seen nor Figure 5's extrapolation from one graphics processor at batch ten measures the complete distributed training cost. Figure 6 uses a separately trained diffusion decoder on predicted features. Its different samples illustrate what a decoder can recover, with its own learned priors. They are insufficient to identify the distribution of real futures. [Tables 1–7, 12–16 and Figures 1, 4–6, 8](https://arxiv.org/html/2404.08471v1)

## From frames to the two training masks

The following algorithms reconstruct the Large/16, 224-pixel path. All indexes start at zero. For each video carry its identifier, the original decoded-frame indexes, and the crop identity. Within a clip, patch ID $i=(t h+r)w+c$ denotes temporal tubelet $t$, row $r$, column $c$. At 16 frames and 224 pixels, $(d,h,w)=(8,14,14)$ and $L=1568$. At 384 pixels there are 4,608 tokens. The first kind of index identifies a frame in the source video. The second identifies a position in the sampled, resized clip. Pretraining samples hidden patch IDs. Frozen evaluation samples frame indexes and crops and encodes **every** patch. [Figure 7 and Appendix B](https://arxiv.org/html/2404.08471v1) · [Video reader](https://github.com/facebookresearch/jepa/blob/51c59d518fc63c08464af6de585f78ac0c7ed4d5/src/datasets/video_dataset.py#L199-L269)

**Input convention.** The reference sampler below uses 16 frames, nominal stride four, no duration override. A linear grid includes its two endpoints, returns its start for a single entry and returns an empty vector at count zero. Clamp takes inclusive bounds. Pretraining uses one segment, forbids overlap, shares its resized crop and random flip over all 16 frames and both mask families, and normalizes red, green and blue channels by means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225) on a 0–1 scale. For a shared training crop the helper draws area fraction uniformly in 0.3–1.0 and width/height ratio log-uniformly in 0.75–1.35. For area $a$ and ratio $q$, it rounds width $\sqrt{a q}$ and height $\sqrt{a/q}$ and draws a fitting origin uniformly. It makes up to ten attempts, then takes the centered full-height or full-width crop nearest the aspect limits (the entire frame if already in range). It resizes bilinearly. The pretraining flip probability is one half. The probe uses overlap between temporal segments. The release can sample temporal windows randomly even for validation. Reuse the exact validation frame indexes across models for a paired comparison. [Training transformations](https://github.com/facebookresearch/jepa/blob/51c59d518fc63c08464af6de585f78ac0c7ed4d5/app/vjepa/transforms.py) · [Data manager defaults](https://github.com/facebookresearch/jepa/blob/51c59d518fc63c08464af6de585f78ac0c7ed4d5/src/datasets/data_manager.py#L15-L47)

~~~text
frame_ids(F, S, overlap, random_window):
    require F >= 2, S >= 1                    # supported tutorial input
    p = floor(F/S)
    ids = []
    for s in 0..S-1:
        if p > 64:
            e = uniform_integer(64, p-1) if random_window else 64
            a = e - 64
            j = floor(clamp(linear_grid(a,e,16), a,e-1)) + s*p
        else if overlap:
            n = min(64,F)-1
            m = floor(n/4)
            u = concatenate(linear_grid(0,n,m), repeat(n,16-m))
            step = floor((F-64)/(S-1)) if F > 64 else 0
            j = floor(clamp(u,0,n-1)) + s*step
        else:
            require p >= 1
            m = floor(p/4)
            u = concatenate(linear_grid(0,p,m), repeat(p,16-m))
            j = floor(clamp(u,0,p-1)) + s*p
        ids.append(j)
    return ids                               # caller decodes decoded[ids[s]], by segment s
~~~

For 80 frames, one segment and a chosen end of 64, the long-partition rule selects frame 0 first and 63 last. An arithmetic step of four would end at 60. Evaluation with 8 segments on a 64-frame video can repeat the same window across segments. Keep that fact when interpreting gains from wider coverage. For an undecodable video or a one-frame input to this video path, record a missing prediction under its own ID. The released dataset can substitute a random index for a failed read; the tutorial keeps evaluation denominators explicit. [Sampler and read retries](https://github.com/facebookresearch/jepa/blob/51c59d518fc63c08464af6de585f78ac0c7ed4d5/src/datasets/video_dataset.py)

**Mask inputs.** Operate on a local batch of $B>0$ actual clips with the same grid. Each family owns a synchronized counter initially −1 for the block shape. Use the worker's separate random stream for placements. All blocks in a family share one sampled shape across the local batch. When the counters advance together their shape generators have the same seed and hence the same aspect draw, despite different areas. The two lists below should be stored with the sample and family that produced them. [Mask collator](https://github.com/facebookresearch/jepa/blob/0f772c5a1ace97e4899220bc8c99dbf212d557ca/src/masks/multiblock3d.py#L98-L208)

~~~text
training_masks(d,h,w,B):
    pairs = []
    for family,(k,s) in enumerate([(8,0.15), (2,0.70)]):
        g = seeded_generator(atomic_increment(counter[family]))
        consume_two_uniform_draws(g)                 # fixed time and spatial scale
        a = 0.75 + 0.75*uniform01(g)
        area = floor(h*w*s)
        H = min(h,round_to_nearest_even(sqrt(area*a)))
        W = min(w,round_to_nearest_even(sqrt(area/a)))
        require 1 <= H <= h and 1 <= W <= w and H*W < h*w
        for b in 0..B-1:
            repeat:
                blocked = empty set
                repeat k times:
                    r0 = uniform_integer(0,h-H)
                    c0 = uniform_integer(0,w-W)
                    draw_integer(0,0)                # temporal origin; full duration
                    add (t*h+r)*w+c to blocked for all t and
                        r in [r0,r0+H), c in [c0,c0+W)
                C[b] = ascending IDs in [0,d*h*w) outside blocked
                Y[b] = ascending IDs in blocked
            until length(C[b]) > 0
        n = min_b length(C[b])
        m = min_b length(Y[b])
        pairs.append((copy(C[:,0:n]), copy(Y[:,0:m])))
    return pairs
~~~

Two items can have four and six raw targets out of ten, leaving six and four visible tokens. The collator trims the two sides **within each family** independently. In this example that family returns four target and four context IDs per item. Two positions per item participate in neither list. Reconstructing the target list as the complement after trimming misaligns the loss. The ascending prefix can lose late tubelets: this is a batching choice, distinct from the spatial union in the diagram. The full-coverage guard also prevents an infinite placement retry for a degenerate grid. The paper reports an approximate effective ratio of 90%. The sampler accepts different union sizes per item. [Sections 3.2 and B](https://arxiv.org/html/2404.08471v1) · [Release mask assembly](https://github.com/facebookresearch/jepa/blob/0f772c5a1ace97e4899220bc8c99dbf212d557ca/src/masks/multiblock3d.py#L152-L208)

## Learn the features

The large encoder has 24 transformer blocks of width 1,024 with 16 heads. The huge version has 32 blocks of width 1,280 with 16 heads. Each encoder has its own non-overlapping convolution kernel and bias for a $2\times16\times16$ tubelet. The predictor has 12 blocks of width 384, using 16 heads here. It has its own positional table in that width. Both tables are fixed. At width $D$, use $m=\lceil D/6\rceil$. For each coordinate in time, row, column order, concatenate its $m$ sines and $m$ cosines with arguments $x/10000^{k/m}$ for $k=0,\ldots,m-1$. Concatenate the three results and retain the first $D$ channels. The learned placeholder has a separate vector for each family. All target positions in one family share that vector. [Large configuration](https://github.com/facebookresearch/jepa/blob/0f772c5a1ace97e4899220bc8c99dbf212d557ca/configs/pretrain/vitl16.yaml) · [Position tables](https://github.com/facebookresearch/jepa/blob/0f772c5a1ace97e4899220bc8c99dbf212d557ca/src/models/utils/pos_embs.py)

Initialize the two placeholder vectors to zero. The training constructor initializes the linear weights from a truncated normal with standard deviation 0.02, zeroes their biases and initializes layer normalization with scale one and offset zero. The helper reinitializes linear layers after the constructor's residual rescaling. The tokenizer's convolution keeps its constructor initialization (truncated normal, zero bias). Copy the complete initialized student into the teacher, then disable teacher gradients. A transformer below applies full multihead self-attention to layer-normalized rows, adds its residual, then adds a two-layer Gaussian error linear unit feed-forward network of hidden width $4D$ on a second normalization. It returns one vector per input row; there is no class token. The final encoder and predictor layer normalizations have learned affine parameters and epsilon $10^{-6}$. [Model initialization](https://github.com/facebookresearch/jepa/blob/0f772c5a1ace97e4899220bc8c99dbf212d557ca/app/vjepa/utils.py#L76-L160) · [Encoder](https://github.com/facebookresearch/jepa/blob/0f772c5a1ace97e4899220bc8c99dbf212d557ca/src/models/vision_transformer.py) · [Blocks](https://github.com/facebookresearch/jepa/blob/0f772c5a1ace97e4899220bc8c99dbf212d557ca/src/models/utils/modules.py#L45-L121)

~~~text
encode(net,X,ids):                                  # X[B,3,16,H,W]
    Z = conv3d(X,net.kernel,net.bias,stride=(2,16,16),padding=0)
    Z = reshape_time_row_column_to_rows(Z) + net.position     # [B,L,D]
    if ids supplied: Z[b] = Z[b,ids[b],:] for each b
    for block in net.blocks: Z = transformer(block,Z)
    return learned_layer_norm(net.final_norm,Z)

pretrain_forward(X,pairs,student,teacher,predictor):
    U = stop_gradient(encode(teacher,X,all rows))              # once per clip
    U = (U - mean(U,channels)) / sqrt(var_population(U,channels) + 1e-5)
    loss = 0
    for f,(C,Y) in enumerate(pairs):                          # ordered 1:1 pairs
        n,m = columns(C),columns(Y)
        require n > 0 and m >= 2                              # release variance diagnostic
        Z = encode(student,X,C)
        for b in 0..B-1:
            V[b] = predictor.input_linear(Z[b]) + predictor.position[C[b]]
            M[b] = predictor.placeholder[f] + predictor.position[Y[b]]
            H[b] = concatenate_rows(V[b],M[b])
        for block in predictor.blocks: H = transformer(block,H)
        P = predictor.output_linear(learned_layer_norm(predictor.norm,H)[:,n:n+m])
        for b in 0..B-1: T[b] = U[b,Y[b],:]
        loss += sum(abs(P-T))/(B*m*D*length(pairs))
    return loss
~~~

The original predictor keeps context rows first and target rows last; it neither sorts by spatial ID nor restores rows to a dense grid. There is no causal attention mask. Although the code passes teacher features to the predictor interface, the configured placeholder branch reads only IDs and its learned vector. A separate optional noisy-target branch is outside this recipe. Feature normalization here is an extra parameter-free transformation of the teacher rows, after the encoder's learned normalization. The predictor output has no matching parameter-free normalization. The released variance diagnostic still runs with coefficient zero. Its sample variance needs more than one target per item; zero times a nonfinite diagnostic can contaminate a run. [Predictor](https://github.com/facebookresearch/jepa/blob/0f772c5a1ace97e4899220bc8c99dbf212d557ca/src/models/predictor.py#L203-L276) · [Wrappers](https://github.com/facebookresearch/jepa/blob/0f772c5a1ace97e4899220bc8c99dbf212d557ca/src/models/utils/multimask.py) · [Teacher and loss](https://github.com/facebookresearch/jepa/blob/0f772c5a1ace97e4899220bc8c99dbf212d557ca/app/vjepa/train.py#L414-L474)

For context IDs [1,4] and targets [0,3,5], predictor row 3 (zero-based) is the prediction for original patch 3, and row 2 predicts patch 0. They regress to the corresponding whole-clip teacher rows. Take two families on one clip with respectively two targets of average absolute error 3 and four targets of average error 0. The loss is 1.5. Pooling all six targets would give 1.0 and downweight the first family's gradients. Distributed data-parallel training averages local gradients; varying target counts across ranks does not make the release a global element-weighted loss. Equation 2 averages patchwise vector norms, whereas the implementation also divides by channel count. [Appendix B, Equation 2](https://arxiv.org/html/2404.08471v1) · [Released trainer](https://github.com/facebookresearch/jepa/blob/0f772c5a1ace97e4899220bc8c99dbf212d557ca/app/vjepa/train.py#L414-L497)

**Successful updates.** Adam with decoupled weight decay (AdamW) owns student and predictor only, with moment coefficients (0.9, 0.999) and numerical epsilon $10^{-8}$. Biases and one-dimensional scales get zero decay. For the large configuration use $K=90000$ updates, $A=12000$ warmup steps and $J=112500$ as the schedule horizon. The nominal peak is 0.000625, starting at 0.0002; the horizon endpoint is 0.000001. Let $c(u)=(1+\cos(\pi u))/2$. Count one-based learning-rate steps separately from zero-based teacher momentum steps. Appendix C describes linear weight decay; the training code uses a cosine increase from 0.04 to 0.4. These are published large-batch settings, not recommendations for a small job. [Appendix C and Table 8](https://arxiv.org/html/2404.08471v1) · [Optimizer](https://github.com/facebookresearch/jepa/blob/0f772c5a1ace97e4899220bc8c99dbf212d557ca/app/vjepa/utils.py#L163-L225) · [Schedulers](https://github.com/facebookresearch/jepa/blob/0f772c5a1ace97e4899220bc8c99dbf212d557ca/src/utils/schedulers.py)

~~~text
for j in 0..K-1:                                   # successful path, 300 steps/epoch
    X = empty list
    for each (video_id,decoded) in the next local pretraining batch:
        jframes = frame_ids(length(decoded),1,overlap=false,random_window=true)[0]
        append the shared pretraining crop of decoded[jframes] to X
    stack the B samples in X in the same order used for the masks
    pairs = training_masks(d,h,w,length(X))
    i = j+1
    lr = 0.0002+(0.000625-0.0002)*i/A if i<A else
         0.000001+(0.000625-0.000001)*c((i-A)/(J-A))
    wd = 0.4+(0.04-0.4)*c(i/J)
    loss = pretrain_forward(X,pairs,student,teacher,predictor)
    gradient = backward(scale*loss if using a loss scaler else loss)
    average gradients across workers, then unscale if using a loss scaler
    if floor(j/300)>40: clip student and predictor gradient norms separately to 10
    update student and predictor with AdamW(gradient, lr, wd, parameter groups)
    clear gradients
    mu = 0.998+0.002*j/J
    for each matched encoder parameter:
        teacher_p = mu*teacher_p+(1-mu)*updated_student_p
return teacher for export, and all training state for continuation
~~~

With old teacher 2, updated student 4 and momentum 0.998, the new teacher is 2.004. A skipped optimizer step in the public mixed-precision loop still advances the schedules and applies the moving average to the unchanged student. When teacher and student differ, this changes the teacher. A portable stricter policy stages the proposed weights, optimizer moments, teacher update and step index. Verify their shapes and finiteness before publishing any of them. On overflow discard candidates, clear gradients and reduce the loss scale. To replay the same sampled update retain the clip and IDs, or restore the input and random states from its start. The public epoch checkpoint stores student, predictor, teacher, optimizer, scaler and epoch. It advances schedules and mask counters on resume but does not save worker placement randomness or the exact data cursor. For strict resume, validate all saved objects together before replacing live state and checkpoint the sampler and worker state or retained next batches. Keep the last complete checkpoint if validation fails. [Update and checkpoint code](https://github.com/facebookresearch/jepa/blob/0f772c5a1ace97e4899220bc8c99dbf212d557ca/app/vjepa/train.py#L303-L362) · [Update order](https://github.com/facebookresearch/jepa/blob/0f772c5a1ace97e4899220bc8c99dbf212d557ca/app/vjepa/train.py#L465-L493)

## Turn frozen features into one prediction per video

Load the matching target-encoder checkpoint, including fixed positions, set it to evaluation mode and freeze it. The release can silently fall back to the student or initialize mismatched keys. For this path verify the target key, shape, architecture and every required tensor before use. The learned head has one query and uses the same head count as the backbone (16 for the large model). Appendix D.1 instead describes 12 heads of dimension 12 and mentions a final normalization. Below is the released single-layer head including its effective projections and normalization order. [Video caller](https://github.com/facebookresearch/jepa/blob/51c59d518fc63c08464af6de585f78ac0c7ed4d5/evals/video_classification_frozen/eval.py#L153-L214) · [Cross-attention block](https://github.com/facebookresearch/jepa/blob/51c59d518fc63c08464af6de585f78ac0c7ed4d5/src/models/utils/modules.py#L123-L186) · [Pooler](https://github.com/facebookresearch/jepa/blob/51c59d518fc63c08464af6de585f78ac0c7ed4d5/src/models/attentive_pooler.py)

**Input convention.** Generate and retain one set of temporal indexes per tuning or evaluation video with the overlap sampler above. Retain the spatial crop plan as well and pass the same plans to every evaluation arm. For K400 choose $S=8$ temporal segments, for SSv2 choose $S=2$ (the configurations and Appendix D text agree; Table 9 lists one for SSv2). Use one random spatial crop per clip when fitting the head. The maintained video training caller applies automatic augmentation and random erasing, disables the horizontal flip, and uses crop area 0.08–1.0. Table 9 instead lists simple crops and flips for video. Each evaluation clip uses three long-axis crops after resizing its short side to the model resolution. For long side $a$ and target side $b$, their offsets are $v\lfloor(a-b)/2\rfloor$ for $v=0,1,2$. Channels are normalized as above. Segment embeddings reset their within-clip positions. The two published video configurations enable attention across segments and leave the optional extra time-position table off. [K400 recipe](https://github.com/facebookresearch/jepa/blob/51c59d518fc63c08464af6de585f78ac0c7ed4d5/configs/evals/vitl16_k400_16x8x3.yaml) · [SSv2 recipe](https://github.com/facebookresearch/jepa/blob/51c59d518fc63c08464af6de585f78ac0c7ed4d5/configs/evals/vitl16_ssv2_16x2x3.yaml) · [Transforms and aggregation](https://github.com/facebookresearch/jepa/blob/51c59d518fc63c08464af6de585f78ac0c7ed4d5/evals/video_classification_frozen/utils.py)

~~~text
probe(head,rows,seg,S,beta):                         # beta=0 in the reference head
    X = learned_layer_norm(head.norm1,rows)
    Q = split_heads(head.query_linear(head.learned_query))
    K,V = split_heads(head.key_linear(X)), split_heads(head.value_linear(X))
    for a in heads:
        for r in rows:
            tau = 0 if S==1 else 2*seg[r]/(S-1)-1
            score[r] = dot(Q[a],K[a,r])/sqrt(head_width) + beta[a]*tau
        att = softmax_over_rows(score)
        u[a] = sum_r att[r]*V[a,r]
    q = head.learned_query + concatenate_heads(u)
    q = q + head.mlp(learned_layer_norm(head.norm2,q))
    return head.class_linear(q)                     # logits over the task classes

eval_plan(decoded,S,resolution):
    ids = frame_ids(length(decoded),S,overlap=true,random_window=true)
    for s in 0..S-1:
        resize decoded[ids[s]] bilinearly so shorter side is resolution, preserving aspect ratio
        let H,W be the resized height and width
        gap = floor((max(H,W)-resolution)/2)
        for v in 0..2:
            rect[s,v] = (v*gap,0,resolution,resolution) if H>W else (0,v*gap,resolution,resolution)   # top,left,height,width
    return ids,rect,resolution

video_result(teacher,head,video_id,decoded,S,mode,beta,label=None,plan=None):
    if mode==fit: ids = frame_ids(length(decoded),S,overlap=true,random_window=true)
    else: ids,rect,resolution = plan                         # same stored plan for all arms
    require S lists of 16 valid frame indexes in ids and S >= 1
    features = empty map keyed by (spatial view, segment)
    for s in 0..S-1:
        frames = decoded[ids[s]]
        if mode==fit:
            views = [one augmented, cropped and normalized clip under the probe recipe]
        else:
            resize frames to short side resolution as in eval_plan
            views = [channel_normalize(crop(frames,rect[s,v])) for v in 0..2]
        for v,crop in enumerate(views):
            features[v,s] = stop_gradient(encode(teacher,crop with batch dimension 1,all rows))[0]
    for v in spatial views:
        rows = concatenate_rows(features[v,0],...,features[v,S-1])           # this video only
        seg = concatenate(repeat(s,length(features[v,s])) for s in 0..S-1)
        logits[v] = probe(head,rows,seg,S,beta)
    probabilities = mean_v softmax_over_classes(logits[v])
    prediction = smallest index attaining max(probabilities)
    if mode==fit:
        loss = mean_v(-log_softmax(logits[v])[label])
        return video_id,loss,prediction
    return video_id,probabilities,prediction

initialize one learned query and all pooler linear weights from truncated normal(std=0.02)
zero pooler linear biases
set both learned norm scales to one and offsets to zero (epsilon=1e-5)
divide the feed-forward output weight and unused attention output weight by sqrt(2)
initialize class_linear weights and biases uniformly between -1/sqrt(D) and +1/sqrt(D)
start fresh AdamW moments for the head; zero beta is a constant vector with one entry per head
for epoch in 1..20:
    for labeled training batch:
        clear accumulated gradients on head
        loss = mean(video_result(teacher,head,id,video,S,fit,zero_vector,y).loss for each item)
        if mixed precision:
            backpropagate scaled loss into head only; unscale head gradients
            record whether any gradient is nonfinite before clipping
        else: backpropagate loss into head only
        clip head gradients to norm 1
        if full precision or unscaled gradients passed the finite check:
            AdamW_step(head,gradients,scheduled_rate,scheduled_decay)
        if using a loss scaler: update scale for successful step or overflow
for each unique tuning or held-out video id: retain valid eval_plan(decoded,S,resolution) as plans[id]
for each held-out video with a valid plan:
    store video_result(teacher,head,id,video,S,evaluate,zero_vector,plan=plans[id]) under its original id
verify one prediction per scored ID before reduction; report unscored IDs and count
if number_of_scored_videos == 0: return "no scored videos", unscored IDs
accuracy = 100 * correct_identified_videos / number_of_scored_videos
~~~

The classifier is created after the pooler initialization and retains the library linear-layer default. [Pooler and classifier constructor](https://github.com/facebookresearch/jepa/blob/51c59d518fc63c08464af6de585f78ac0c7ed4d5/src/models/attentive_pooler.py#L70-L156) · [Linear-layer initialization](https://github.com/pytorch/pytorch/blob/v2.1.0/torch/nn/modules/linear.py#L94-L102) · [Layer normalization](https://github.com/pytorch/pytorch/blob/v2.1.0/torch/nn/modules/normalization.py#L100-L122)

The head's two-layer feed-forward network uses Gaussian error linear units and hidden width four times the input width. The public cross-attention declares an output projection but never calls it in the inspected release. There is no extra output normalization before the classifier. The published global video-probe batch has 256 videos (64 workers × 4 in the large public recipes). Train the head for 20 epochs, starting at 0.001 and following a cosine decay to zero without warmup. Table 9 specifies fixed weight decay 0.01. The maintained caller passes only the starting decay to its optimizer builder, which defaults the final decay to $10^{-6}$ and uses a cosine schedule for eligible weights. Its precision flag enables float16 autocast in this evaluation loop despite its name. These differences matter for measuring a checkpoint against a quoted score. [Head and update](https://github.com/facebookresearch/jepa/blob/51c59d518fc63c08464af6de585f78ac0c7ed4d5/evals/video_classification_frozen/eval.py#L298-L380) · [Optimizer construction](https://github.com/facebookresearch/jepa/blob/51c59d518fc63c08464af6de585f78ac0c7ed4d5/evals/video_classification_frozen/eval.py#L522-L562)

For two segments and three crops there are six encoder calls per video (or one equivalent packed batch), three calls to the probe, then one average of three **probability** vectors. If the two-class logit differences for class 1 minus class 0 are [8,−3,−3], averaging logits predicts class 1. Averaging the class-1 probabilities gives about 0.365 and correctly implements the caller's class-0 decision. Check class accuracy by video ID. The public meter averages rank and batch percentages; a final short batch and sampler padding can weight examples differently from a count over unique videos. For a still-image classifier the published adapter duplicates one image into a 16-frame still clip. Its full features feed an image-task probe trained with the image label. No frame order or motion evidence is created by replication. [Video aggregation](https://github.com/facebookresearch/jepa/blob/51c59d518fc63c08464af6de585f78ac0c7ed4d5/evals/video_classification_frozen/utils.py#L88-L175) · [Image adapter](https://github.com/facebookresearch/jepa/blob/51c59d518fc63c08464af6de585f78ac0c7ed4d5/evals/image_classification_frozen/eval.py#L443-L459)

## Where to use or change the method

**Published transfer.** When the output is an action label for a video already observed, retain the teacher weights and train a labeled probe with the needed temporal coverage. For still-image labels the repeated-image route reuses the same weights. For AVA action localization the paper adds externally pretrained person proposals, concatenates four intermediate/final encoder features and learns region labels. The reported mean average precision depends on those proposals; a global video classifier cannot return boxes. For fine-tuning one can instead update the encoder with labels, but that changes memory use and what the reported score measures. The paper documents these transfers; this report reconstructs the video-classification path in pseudocode. [Appendices D–E](https://arxiv.org/html/2404.08471v1)

**Invalid mapping.** A process controller that must choose an intervention from a prefix needs the consequences of each possible action. The 2024 predictor receives visible video and target positions, can use future context and gets no action input or action-outcome supervision. Two distinct hypothetical actions with identical visible input and mask yield the same prediction. A separate post-training stage and decision rule are required. V-JEPA 2 introduced an action-conditioned model fitted on robot trajectories and used goal-feature distances in planning. Its experiments belong to that newer model. In a different follow-up, Garrido et al. tested short-horizon surprises on matched possible/impossible videos and compared with untrained models. They found gains on several properties and gaps on precise collisions and context-dependent events. That scoring task still has no action-choice output. [V-JEPA 2 study](vjepa2-2025-video-prediction-planning.md) · [Garrido et al., Results and Appendices B, E, F](https://arxiv.org/html/2502.11831v1)

**Proposed change for labels that depend on the order of whole clips.** The reference attention head receives all segment rows together, but has no absolute segment tag. If two independently encoded complete clips are exchanged, their rows are permuted. The softmax sum with a fixed query is permutation invariant, so every baseline logit stays the same. Each encoder still knows frame order *within* its clip. When labels distinguish “A then B” from “B then A”, change only the probe by adding the per-head signed time slope shown in `probe` above. For a single segment the feature stays unchanged at every slope. Use chronological segment slots; if sampling returns identical clips, the slope supplies no observation that separates them. A nearby alternative already exists in the release: its optional aggregation path adds a temporal embedding to feature rows before probing. That changes both keys and values and needs consistent frame-index units and table capacity. The slope needs one number per head and changes only attention weights. A transformer across all segment tokens with explicit segment positions is a heavier alternative if the label needs pairwise event relations that a fixed time preference cannot express. [Aggregation interface and optional temporal embeddings](https://github.com/facebookresearch/jepa/blob/51c59d518fc63c08464af6de585f78ac0c7ed4d5/evals/video_classification_frozen/utils.py#L88-L175)

~~~text
convert_and_fit(old_teacher,old_task_head,S,fit_set,tune_set,plans,recipe):
    require fit/tune/test IDs assigned disjointly by original recording before any fitting
    teacher,head = frozen exact copies of old_teacher and old_task_head, including normalization
    beta = zeros(number_of_heads); moments = fresh zero AdamW moments; j = 0
    for attempted batch in the finite recipe budget:
        sample labeled batch only from fit_set
        loss = mean(video_result(teacher,head,id,x,S,fit,beta,y).loss over this batch)
        g = fresh unscaled gradient(loss,beta)         # differentiate through the frozen head
        if loss or g nonfinite: discard update and continue
        clip g to norm 1
        b1,m1 = AdamW_candidate(beta,moments,j+1,g,recipe.rate(j+1),weight_decay=0)
        if all elements of b1 and both moment arrays in m1 are finite: beta,moments,j = b1,m1,j+1
    tuning = empty map
    for each tuning video with a valid plan (record unscored IDs separately):
        tuning[id] = video_result(teacher,head,id,x,S,evaluate,beta,plan=plans[id])
    return (teacher,head,beta),tuning                   # same immutable old weights in every candidate

after choosing a candidate by the tuning criterion:
    teacher,head,selected_beta = selected candidate
    out = empty map
    for (id,x) in test_set:
        if id lacks a valid plan: record id as unscored and continue
        out[id] = video_result(teacher,head,id,x,S,evaluate,selected_beta,plan=plans[id])
    return out and unscored IDs
~~~

Use a compatible *trained* head for the same classes, input width and crop/segment policy. Keep its statistics, class order, weights and bias. Replace the attention scoring expression in every training and inference call, initialize the new state at exactly zero and exclude the slopes from decay. Start the new optimizer with empty moments. At conversion every logit is identical in exact arithmetic; implementation kernels can introduce roundoff. At the first update a head's slope can change when its values covary with segment time under the attention weights and the upstream loss derivative sees that difference. The student, teacher, old query, key/value maps, classifier, and normalization parameters stay frozen. Freezing parameters must preserve the derivative through downstream operations to the slope. For one head with equal old scores, two segment values 1 and 3 and times −1 and +1, the reference sum is 2 and its slope derivative is 1. Swapping the values gives 2 with derivative −1. This breaks the symmetry as soon as supervision supplies a nonzero slope gradient. Identical values or canceling labels yield zero. Disabling the learned slopes restores all old predictions; retaining them may change even order-insensitive multi-segment predictions. This equivalence and counterexample are analytical.

**Budget the comparison.** First verify converted probabilities on the same stored frame and crop IDs, including a tied class score, reverse-order pair and a one-segment video. Then separately compare the old head and the new slope-only head at the same update count, data and evaluation protocol. A direct starting recipe borrows the probe's peak 0.001, 20 epochs, no warmup, cosine decay to zero and gradient-norm cap 1, changing only the optimized group and its decay as specified above. Give the comparison head a continued-training arm with the same labeled budget to distinguish the benefit of new parameters from extra fitting. For budgeted retuning try the slope-only peak at one quarter, one and four times the start on tuning recordings. Select by paired order-sensitive accuracy among candidates meeting a prespecified tolerable loss on ordinary clips. Use the unchanged head if no candidate qualifies; break equal tuning scores in favor of the unchanged head, then the smaller peak. If either tuning group has no scorable recordings, withhold selection and report its missing count. If early changes concentrate all attention in one segment and harm ordinary clips, lower the peak or warm it linearly over the first tenth of the updates. If attention stays flat with nonzero gradients, compare a higher peak or twice the updates against a matched longer control. Persistent zero gradients on genuinely reversed pairs warrant checking IDs, value differences and labels before spending more updates. Compare shuffled segment tags and the release's temporal-embedding alternative on the same splits and crop seeds. Reject the slope if it exploits a dataset's event-at-the-end bias or fails on balanced held-out order pairs within the agreed budget. No gain has been measured for this change.

**What it costs.** For two masks, each update includes one dense, stopped teacher forward, two visible-only student forwards and their backwards, two predictor forwards and backwards, the AdamW updates and one encoder-sized moving average. With $n_f$ visible and $m_f$ selected targets, self-attention mixes $L^2$ pairs in the teacher, $n_f^2$ in each student, and $(n_f+m_f)^2$ in each narrower predictor, per layer and head. Dense token projections and feed-forward work also grow with width and row count. Stock code repeats the dense student tokenizer per family. Store teacher and online encoder weights, predictor, optimizer moments for optimized parameters, training activations, decoded clips and IDs. No teacher activation tape is needed. Checkpointing changes memory and recomputation; it must reuse sampled IDs and must never update the teacher twice. Evaluate with $S$ encoder passes per crop; one query reads $S L$ features per head. Fitting the head keeps those features or recomputes them; caching one fixed crop does not reproduce fresh train-time augmentations. The slope adds one trainable scalar and two optimizer moments per head plus one scalar bias per attention weight. Dense multi-clip encoding, video decoding and crop count still dominate this proposed change. [Appendix B and Figure 5](https://arxiv.org/html/2404.08471v1)

This review covers the method, source discrepancies and analytical traces. Exact training data availability, the historical weight provenance for each table and the effect of the proposed adaptation remain unverified. No model, optimizer, checkpoint or benchmark was run for this study.
