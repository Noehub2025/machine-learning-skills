# V-JEPA 2: from masked video to a tabletop planning decision

V-JEPA stands for Video Joint-Embedding Predictive Architecture. A frame predictor becomes useful for planning when it can answer a specific question: *if the gripper makes this move, how close will the scene look to the goal?* Assran and colleagues first teach a video encoder to fill in hidden regions in feature space. They then freeze that encoder and train a **different predictor** on images paired with measured robot motion. At deployment, several proposed motions compete against the same goal image. The controller executes the first move of the chosen sequence and starts again from a fresh observation. [Supplied paper, §§2–4](https://arxiv.org/abs/2506.09985v1)

In two labs, the system reached its target in 100% of the reported trials and completed cup and box pick-and-place in 80% and 65%, respectively, averaged across labs. Each lab tested ten trials per condition. For pick-and-place the experimenter supplied three images and specified when to switch between them. The search looked **one action ahead** at each decision. This is evidence for closed-loop control with visual guidance on a particular arm, camera setup and family of tasks. Using a single final photograph to discover the whole sequence remains open. [Table 2, Figure 10 and Appendix B.2](https://arxiv.org/html/2506.09985v1)

## What changed, and what the comparisons establish

| Component | Construction and attribution | Consequence |
| --- | --- | --- |
| Video features | V-JEPA already trained a masked student to predict the output of a moving-average teacher on the full clip. V-JEPA 2 retains the large contiguous masks, transformer encoder, learned mask queries and absolute-error objective. | Masked prediction pretrains a representation without actions or task labels. It cannot by itself identify the effect of a selected control. [Bardes et al., §§3.1–3.3](https://arxiv.org/html/2404.08471v1) |
| Scale and position | The new recipe combines a curated 22-million-sample mixture, a larger encoder, longer training, rotary position information along three axes, and a switch to longer, higher-resolution clips during cooldown. The pretraining predictor stays at 22M parameters as the encoder grows from 300M to 1B. | Figure 3 increases average frozen-probe accuracy across six datasets from 84.2 to 88.2 in successive stages. The last comparison also changes evaluation resolution/duration. Figure 5 separately holds evaluation duration at 16 frames when varying cooldown length. These contrasts support conditional gains; neither isolates the cause of a successful grasp. [§§2.1–2.4, Figures 3–5, Tables 1, 9, 12–14](https://arxiv.org/html/2506.09985v1) |
| Learned dynamics and search | A new block-causal predictor conditions on pose and action at each frame of robot data. Earlier DINO-WM already learned transitions on frozen image patch features and optimized image-goal actions with a sampling planner. Here the frozen features come from video pretraining, and a robot-specific training stage and real-arm evaluation test the combination. | The planner needs no task reward or trained inverse policy. It does need a feature metric that ranks the consequences of actions correctly. [DINO-WM, §3 and A.4](https://arxiv.org/html/2411.04983v1) · [V-JEPA 2, §§3–4](https://arxiv.org/html/2506.09985v1) |

Figure 2 shows which weights can change on each side of the handoff. In Figure 6 the three arrows returning predicted patches to the predictor distinguish a rollout from the parallel teacher-forced path. The picture illustrates four steps, while the training text specifies two. Figure 7 compares the *last* imagined feature map with the goal. Figure 9’s energy minimum for one horizontal sweep falls near a displacement of −0.05 when the demonstrated displacement is −0.10. A useful ordering of moves can coexist with an inaccurate magnitude. The individual trajectories in Figure 8 show what repeated observations can correct. [Figures 2, 6–9](https://arxiv.org/html/2506.09985v1)

The following pseudocode describes one fixed-length batch at a time. Indices start at zero, slices exclude their endpoint, and arrays keep batch members separate. A feature map has one row per spatial patch, with channels in the last dimension. A layer normalization written as `unit(v)` subtracts the channel mean of each row, then divides by the square root of its channel variance plus a positive epsilon (0.00001 in the public functional normalization). It has no learned scale or offset. The learned transformer normalizations use epsilon 0.000001. All toy traces are analytical.

## 1. Predict features of hidden tubelets

**Inputs and primitives.** A clip has $F$ frames of height $H$ and width $W$, all divisible by the corresponding tubelet sizes 2, 16 and 16. Its grid is $(U,V,J)=(F/2,H/16,W/16)$. Encode its time, row and column as the original integer identifier $(tV+r)J+c$. A learned strided projection of each nonoverlapping tubelet makes a token. `ViT(tokens, positions, weights)` denotes standard bidirectional vision-transformer blocks with residual attention and feed-forward layers, followed by learned layer normalization. Each attention head uses the supplied coordinates for rotary position embedding: split the query/key channels into three equally sized even chunks and an unchanged remainder, rotate one chunk per time, row and column. For checkpoint compatibility, use the exact channel ordering of the released helper below. The chunk width is twice the floor of one sixth of the head width. The unassigned trailing channels retain their input values. `Ws` and `Wt` each include the tubelet projection and encoder. `Wp` includes the predictor's input/output projections, transformer and one learned mask row per mask family. For the giant model, Table 12 gives an encoder with width 1,408, 40 layers and 22 heads, and a mask predictor with width 384, 12 layers and 12 heads. The public linear initialization uses truncated-normal weights (standard deviation parameter 0.02) and zero biases. Initialize `Ws` and the predictor independently, copy `Wt = Ws` once, and initialize both mask rows to zero as in the released configuration.

```text
position_chunk(x, position):                    # one even-width query/key chunk, pinned release
    n = length(x); require n > 0 and n is even
    for j in 0..n-1:
        angle = position * 10000 ** (-2 * (j mod (n/2)) / n)
        partner = -x[j+1] if j is even else x[j-1]
        out[j] = x[j]*cos(angle) + partner*sin(angle)
    return out                                  # compute each row from the original x

masks(B, U, V, J, blocks, area, family):
    counter[family] += 1                        # persistent; initially -1 for each family
    shape_rng = generator(seed=counter[family])
    consume two uniform draws from shape_rng    # release samples even fixed temporal and spatial scales
    aspect = uniform(0.75, 1.5, shape_rng)       # one size per batch and family
    size = floor(area * V * J)
    h = min(V, round(sqrt(size * aspect)))
    w = min(J, round(sqrt(size / aspect)))
    require 1 <= h <= V and 1 <= w <= J and h*w < V*J
    for b in 0..B-1:
        repeat:
            hidden = empty set
            repeat blocks times:
                r = integer_uniform(0, V-h)     # endpoints included
                c = integer_uniform(0, J-w)
                add all ids in [:, r:r+h, c:c+w] to hidden
            visible = all grid ids minus hidden
        until visible is nonempty
        C[b] = sorted(visible)
        M[b] = sorted(hidden)
    nc = min_b length(C[b]); nm = min_b length(M[b])
    return C[:, :nc], M[:, :nm]                 # trim each side independently

pretrain_batch(X, Ws, Wp, Wt, opt, momentum):
    for b in 0..B-1:
        teacher[b] = stop_gradient(unit(ViT(tubelets(X[b], Wt), all_positions, Wt)))
        patches[b] = tubelets(X[b], Ws)
    losses = []
    for f, (blocks, area) in enumerate([(8, 0.15), (2, 0.70)]):
        C, M = masks(B, U, V, J, blocks, area, f)
        for b in 0..B-1:
            c, m = C[b], M[b]
            enc = ViT(patches[b][c], positions[c], Ws)
            ids = concatenate(c, m)
            rows = concatenate(input_project(enc, Wp), repeat(Wp.mask[f], length(m)))
            order = argsort(ids)
            rows = ViT(rows[order], positions[ids[order]], Wp)
            in_input_order = rows[inverse_permutation(order)]
            predicted[b] = output_project(in_input_order[length(c):], Wp)
            expected[b] = teacher[b][m]         # same original ids and ordering
        losses.append(mean_abs(predicted - expected))   # batch, target, channel
    loss = mean(losses)                         # equal family weight
    update Ws, Wp with AdamW on loss
    Wt = momentum * Wt + (1-momentum) * Ws      # use the updated student
    return Ws, Wp, Wt, opt, loss
```

AdamW is Adam with decoupled weight decay. The paper learns on masked positions only. In the matched release configuration, shapes are shared within each mask family and patch counts are trimmed independently across a batch. Some positions can therefore be absent from both retained lists. In a sequential worker, equal family counters give the same aspect draw; block locations use the ordinary random stream. Exact replay also depends on worker scheduling and the generator implementation. If retained rows for one sample are $c=[1,4]$ and $m=[0,3]$, the predictor processes original IDs $[0,1,3,4]$ and scores outputs for $[0,3]$, against teacher rows $[0,3]$. Taking the last two *sorted* outputs would score IDs $[3,4]$. Pooling every error across both families would also change their relative weight whenever target counts differ. In the pinned rotary helper, the vector of frequencies is repeated twice while neighbor channels are paired. A checkpoint port must preserve that ordering. Substituting the common convention that repeats each frequency on both neighboring channels can change the result. [Rotary implementation](https://github.com/facebookresearch/vjepa2/blob/8734c41df1e297a46c956a19b1841c5e2d9a2ea5/src/models/utils/modules.py#L26-L51)

The slow teacher supplies contextual targets and has no gradient or optimizer. [Released mask sampler](https://github.com/facebookresearch/vjepa2/blob/8734c41df1e297a46c956a19b1841c5e2d9a2ea5/src/masks/multiseq_multiblock3d.py) · [Predictor](https://github.com/facebookresearch/vjepa2/blob/8734c41df1e297a46c956a19b1841c5e2d9a2ea5/src/models/predictor.py) · [Pretraining update](https://github.com/facebookresearch/vjepa2/blob/8734c41df1e297a46c956a19b1841c5e2d9a2ea5/app/vjepa/train.py)

To curate YouTube video, the authors grouped scenes of at least four seconds by their middle-frame image embedding and kept clusters reached by videos in four reference training sets. A cluster’s sampling weight is the weighted sum of its within-dataset frequencies. This favors visual coverage of the reference activities and may hide rare motions. The final mixture samples Something-Something v2, Kinetics, HowTo100M, curated YouTube and ImageNet with respective probabilities 0.056, 0.188, 0.318, 0.188 and 0.250. An image contributes a repeated still clip. The main phase uses 16 frames at 4 frames/s and 256 pixels per side. Table 9 gives a 12,000-update warmup from 0.0001 to 0.000525 at global batch 3,072, constant weight decay 0.04 and teacher momentum 0.99925. The authors monitored frozen probes for a plateau, then linearly decayed to 0.000001 over 12,000 updates, using 64 frames and a selected crop size. Their public pretraining YAML lists three video sources, so launching it alone does not recreate Table 1. Compare held-out probe scores and feature-channel variance alongside training loss. Low loss can also arise if representations stop distinguishing clips. [§§2.3–2.4 and Appendix A](https://arxiv.org/html/2506.09985v1) · [Public configuration](https://github.com/facebookresearch/vjepa2/blob/8734c41df1e297a46c956a19b1841c5e2d9a2ea5/configs/train/vitg16/pretrain-256px-16f.yaml)

## 2. Learn the effect of a robot action

**Inputs and primitives.** For each of $B$ clips, take $L\geq3$ synchronized frame/pose pairs, with the same spatial crop across the clip. $s_i=(p_i,e_i,g_i)$ holds base-frame position in metres, extrinsic xyz Euler angles in radians, and gripper closedness. `R(e)` and `angles(R)` convert between those angles and a rotation matrix in that convention. The action is the observed change between the *sampled* endpoints. Let `E` be the pretrained target encoder, frozen in evaluation mode. Discard the mask predictor for this task. Initialize a fresh action-conditioned (AC) predictor, with 24 blocks, 16 heads and width 1,024 in the paper. Its independent affine input maps take 7, 7 and 1,408 channels, and its output map returns 1,408 channels. The pinned code uses truncated-normal linear weights, zero biases, unit normalization gains and depth-scaled residual output weights. The two identical frames in `encode_frame` fill one temporal tubelet. For the public non-flipped path, inputs are red/green/blue channels. Apply one chosen crop to all frames of a clip, resize bilinearly to 256 by 256, divide pixel values by 255, subtract (0.485, 0.456, 0.406) and divide by (0.229, 0.224, 0.225) channelwise. Use a deterministic crop for inference. The notebook fixes aspect ratio and area scale at one; a non-square image gets a centered square crop. All time steps use the same image-coordinate convention. No other time step may enter that encoding.

```text
center_rect(image, min_aspect, max_aspect):
    h,w = image.height,image.width
    cw = min(w, round(h*max_aspect)); ch = min(h, round(w/min_aspect))
    return rectangle(top=floor((h-ch)/2), left=floor((w-cw)/2), height=ch, width=cw)

encode_frame(image, crop=notebook_crop):
    if crop == notebook_crop: crop = center_rect(image,1,1)
    x = bilinear_resize(image[crop], 256, 256, align_corners=false)
    x = (x/255 - [0.485,0.456,0.406]) / [0.229,0.224,0.225]
    return stop_gradient(unit(E(stack_time(x, x))))    # N x D, N=16*16 at 256 px

pose_change(s, next_s):
    return concat(next_s.p - s.p, angles(R(next_s.e) @ transpose(R(s.e))), next_s.g - s.g)

advance_pose(s, a):                             # hypothetical pose for a sampled sequence
    return (s.p + a.xyz, angles(R(a.euler) @ R(s.e)), clamp(s.g + a.grip, 0, 1))

predict(Z[0:m], S[0:m], A[0:m], weights):
    require m >= 1 and (dynamic_group_mask or m <= static_mask_group_capacity)
    for i in 0..m-1:
        group[i] = concat_rows(affine_a(A[i]), affine_s(S[i]), affine_z(Z[i]))
    x = flatten_groups(group)                   # group length N+2; same order for all frames
    for layer in weights.blocks:
        v = learned_norm(x, layer.norm1)
        Q,K,V = split_heads(layer.qkv(v))
        apply position_chunk to the time chunk of Q,K at every row with that row's group index
        apply position_chunk to spatial chunks of patch Q,K with patch row or column respectively
        for query row q:
            keys = all rows with group_index(key) <= group_index(q)
            att[q] = softmax(Q[q] @ transpose(K[keys]) / sqrt(head_width)) @ V[keys]
        x = x + layer.out(join_heads(att))
        x = x + layer.mlp(learned_norm(x, layer.norm2))
    for i in 0..m-1:
        patches = x[i*(N+2)+2 : (i+1)*(N+2)]
        next_map[i] = unit(affine_out(learned_norm(patches)))
    return next_map                              # row group i predicts frame i+1

posttrain_batch(frames, poses, mode, crop_for_each_clip):
    # Choose one rectangle per clip before this call; reuse at every time index.
    Z[b,i] = encode_frame(frames[b,i], crop_for_each_clip[b]) for all b,i
    A[:,i] = pose_change(poses[:,i], poses[:,i+1]) for i in 0..L-2
    Y = predict(Z[:,:L-1], poses[:,:L-1], A, weights)    # batched, no cross-item attention
    teacher_loss = mean_abs(Y - Z[:,1:L])                  # over B, L-1, N, D
    H1 = Y[:,0]                                             # attached to gradient graph
    H2 = predict(stack_time(Z[:,0], H1), poses[:,:2], A[:,:2], weights)[:,1]
    if mode == paper_equation:
        roll_loss = mean_abs(H2 - Z[:,2])
    else if mode == corrected_public_code:
        roll_loss = (mean_abs(H1 - Z[:,1]) + mean_abs(H2 - Z[:,2])) / 2
    else: fail
    loss = teacher_loss + roll_loss
    AdamW_update(weights, loss)                             # E is frozen; both predictor calls share weights
    return weights, teacher_loss, roll_loss
```

The paper uses 16 images and 15 transitions from four seconds of DROID data. “Unlabeled” means there are no task names, rewards or success labels in this objective. Pose measurements still supply the controls. The public YAML uses **eight** frames and the loader samples array indices with stride `ceil(video_fps / requested_fps)`; verify camera and state timestamps before assigning a physical duration. Training uses measured pose prefixes even during the visual rollout. At planning time those future measurements are unavailable, so `advance_pose` propagates candidate controls. The release normalizes targets and predicted rows before loss and feedback. [§3.1, Eqs. 2–4 and Appendix B.1](https://arxiv.org/html/2506.09985v1) · [DROID loader](https://github.com/facebookresearch/vjepa2/blob/8734c41df1e297a46c956a19b1841c5e2d9a2ea5/app/vjepa_droid/droid.py) · [Predictor](https://github.com/facebookresearch/vjepa2/blob/8734c41df1e297a46c956a19b1841c5e2d9a2ea5/src/models/ac_predictor.py) · [AC configuration](https://github.com/facebookresearch/vjepa2/blob/8734c41df1e297a46c956a19b1841c5e2d9a2ea5/configs/train/vitg16/droid-256px-8f.yaml)

In the public AC configuration the nominal area scale is 1.777, greater than the entire image. Its crop helper falls back to `center_rect(image,0.75,1.35)`, followed by a resize: a 1,280-by-720 frame becomes a centered 972-by-720 crop. The notebook chooses 720 by 720 on the same image; the physical deployment transform is unverified. The paper describes random resizing and cropping. Verify the actual preprocessing before attributing variation to augmentation. [AC image transform](https://github.com/facebookresearch/vjepa2/blob/8734c41df1e297a46c956a19b1841c5e2d9a2ea5/app/vjepa_droid/transforms.py) · [Crop selection](https://github.com/facebookresearch/vjepa2/blob/8734c41df1e297a46c956a19b1841c5e2d9a2ea5/src/datasets/utils/video/transforms.py#L465-L542)

A clip with positions $0,0.02,0.05$ metres has translation actions $0.02,0.03$ along that axis. Predict frame 1 using action 0.02. Feed that *prediction* and the measured pose at time 1 into the second group with action 0.03. Its loss can update the weights that produced the first prediction. A causal mask on individual tokens would also hide later spatial rows in the same image, while a fully bidirectional mask would expose future observed images during teacher forcing. For absolute errors averaging 1 and 3 on the two rollout frames, the paper’s rollout term is 3 and the corrected code’s is 2. Both add the separate all-transitions loss. With the original June 11 release, the rollout prefix instead took the **second** teacher-forced prediction, which already had access to frame 1. A June 20 patch fixed the slice. A later reproduction reports worse DROID action inference for the public checkpoint than for retrained corrected models. The historical robot outcomes cannot establish that the corrected objective produced them. [Initial release](https://github.com/facebookresearch/vjepa2/blob/11b731c65ae7c964c256960ec6e3acf34d4eb29b/app/vjepa_droid/train.py#L417-L450) · [June 20 fix](https://github.com/facebookresearch/vjepa2/commit/93366fe723bc8980fd6e170f9eef221ec2091e70) · [Follow-up reproduction, Appendix S2](https://arxiv.org/html/2512.24497v1)

The paper filters for clips at least four seconds long and uses the left external view, leaving under 62 hours of video. Its AC optimizer warms from 0.000075 to 0.000425 over 4,500 updates, holds for 85,500, then decays to zero over 4,500, at batch 256 and weight decay 0.04. The public optimizer excludes biases and one-dimensional normalization parameters from decay. Only the new predictor's participating parameters have a gradient on its first update. The unused mask predictor, encoder, teacher averaging and old optimizer moments do not transfer. The random action and state projections give different inputs distinct directions before training. A small training loss alone cannot show that the model uses them. On held-out trajectories compare correct, shuffled and zero actions with matched starting images, inspect one- and two-step errors separately, and rank the recorded motion among candidates with similar magnitudes. Split by trajectory, and by camera or lab when testing transfer. [Appendix B.1](https://arxiv.org/html/2506.09985v1) · [Post-training optimizer](https://github.com/facebookresearch/vjepa2/blob/8734c41df1e297a46c956a19b1841c5e2d9a2ea5/app/vjepa_droid/utils.py)

For both stages the update pseudocode assumes finite losses, gradients and optimizer state. A portable recovery policy saves parameters, optimizer moments, scheduler and loss-scaler counters, and data/mask random state at a completed update; pretraining also saves the teacher. On overflow discard uncommitted changes, reduce the loss scale if applicable and retry the same batch, masks and schedule position. Check candidate parameters, moments and teacher for finiteness before committing together. Recomputed forwards must reuse the mask and must never update the teacher. This is a proposed recovery policy. The public pretraining loop advances schedules on entry and applies the teacher update after the scaler call without checking whether the scaler skipped the parameter update. [Pretraining loop](https://github.com/facebookresearch/vjepa2/blob/8734c41df1e297a46c956a19b1841c5e2d9a2ea5/app/vjepa/train.py#L409-L465)

## 3. Score whole candidate sequences, then execute one action

**Inputs and primitives.** Give the controller a current image, its synchronized pose and a goal image from the same camera. Freeze both networks and disable gradient recording. The following concrete cross-entropy method (CEM) follows the public notebook helper, with its default axis overrides and forced gripper closure disabled. It samples four coordinates per hypothetical step: three translations and a change in gripper closedness. Insert three zero angular changes to satisfy the seven-coordinate predictor interface. Supply horizon $H_p\geq1$, positive translation limit $d$, sample count $S$, elite count $2\leq K\leq S$, refinement count $I\geq1$ and four per-coordinate smoothing weights for each of the mean and standard deviation, each in $[0,1)$. `sample_std` uses denominator $K-1$. `failed` yields no command. Here `base_predict` is the AC predictor defined above. This reconstruction discards invalid candidates and resolves equal costs by sample index.

```text
choose_plan(current, pose, goal, H_p, S, K, I, d, w_mean, w_std, predict=base_predict):
    mu = zeros(H_p,4); sigma = repeat_rows([d,d,d,1], H_p)
    for refinement in 1..I:
        valid = []
        for j in 0..S-1:
            histZ = [current]; histS = [pose]; histA = []; controls = []; ok = true
            for h in 0..H_p-1:
                u = mu[h] + sigma[h] * normal_vector(4)    # independent coordinates, samples, steps
                u.xyz = clip_each(u.xyz, -d, d)
                u.grip = clip(u.grip, -0.75, 0.75)
                a = concat(u.xyz, [0,0,0], u.grip)
                append a to histA; append u to controls
                newZ = predict(histZ, histS, histA, weights)[-1]
                newS = advance_pose(histS[-1], a)
                if not all_finite(newZ,newS): ok = false; break
                append newZ to histZ; append newS to histS
            if not ok: continue
            cost = mean_abs(histZ[-1] - goal)              # N patches and D channels only
            if finite(cost) and all_finite(controls): append (cost,j,controls) to valid
        if length(valid) < K: return failed
        elite = first K after sorting valid by (cost,j)
        U = stack([record.controls for record in elite])    # K x H_p x 4; preserve complete sequences
        mu = w_mean*mu + (1-w_mean)*mean(U, axis=0)
        sigma = w_std*sigma + (1-w_std)*sample_std(U, axis=0)
        if not all_finite(mu,sigma): return failed
    for h in 0..H_p-1:
        grip = mu[h,3] if abs(mu[h,3]) >= 0.25 else 0
        plan[h] = concat(mu[h,:3], [0,0,0], grip)
    return plan

run_tabletop(goals, budgets, controller):
    for g, max_steps in paired_order(goals, budgets):
        goal = encode_frame(g)
        for decision in 1..max_steps:
            image, pose = controller.observe_after_previous_move()
            plan = choose_plan(encode_frame(image), pose, goal, planning_settings...)
            if plan == failed: return failed
            if controller.execute_and_wait(plan[0]) fails: return failed
    return controller.observe_after_previous_move()          # score task success on physical outcome
```

The pseudocode can build its frame-causal mask for the current length. The public hub model preallocates 32 groups (64 frames divided by temporal tubelet size two), while the training constructor supports 256 (512 divided by two). Require the original bound or build a mask of sufficient size before evaluating a longer prefix. For training the largest prefix has $L-1$ groups, and for planning it has $H_p$. [Hub constructor](https://github.com/facebookresearch/vjepa2/blob/8734c41df1e297a46c956a19b1841c5e2d9a2ea5/src/hub/backbones.py#L31-L67) · [Training constructor](https://github.com/facebookresearch/vjepa2/blob/8734c41df1e297a46c956a19b1841c5e2d9a2ea5/app/vjepa_droid/train.py#L192-L208)

At $H_p=2$ suppose three candidate IDs have terminal distances $0.4,0.1,0.2$, with first-step horizontal displacements $0.04,-0.02,0.01$ metres. For two elites, one refinement and zero mean smoothing, the first command’s horizontal component is $(-0.02+0.01)/2=-0.005$ metres. Both steps of candidates 1 and 2 enter the distribution update. After the first command, the real observation replaces every imagined next state. If the gripper slipped on the table, the next search starts from that observed slip. The minimum-cost sample and the elite mean need not agree. [Public CEM and pose composition](https://github.com/facebookresearch/vjepa2/blob/8734c41df1e297a46c956a19b1841c5e2d9a2ea5/notebooks/utils/mpc_utils.py) · [World-model wrapper](https://github.com/facebookresearch/vjepa2/blob/8734c41df1e297a46c956a19b1841c5e2d9a2ea5/notebooks/utils/world_model_wrapper.py)

**Published settings and discrepancies.** The paper initializes unit-variance Gaussians and describes elite population moments, a radius-0.075 “L1-ball” and roughly 13 cm of maximum displacement. A three-coordinate translation bounded by a true L1 radius of 0.075 m can travel at most 7.5 cm in Euclidean distance. Clipping *each* coordinate to 0.075 m instead permits $\sqrt{3}\times 0.075\simeq0.13$ m. The released helper implements componentwise clipping, initializes translation standard deviations to the limit, smooths elite means and sample deviations, and thresholds the final gripper delta. These are distinct feasible sets and search rules. The public CPU example uses 25 samples, 2 refinements and a 2-step horizon. The physical trials used 800 samples, 10 elites, 10 refinements and horizon 1; their pick-and-place budgets were 4, 10 and 4 observations for grasp, transport and placement. Section 4.1 describes blocking control. The precise deployed sampler and hardware command conversion are not established by the notebook. [Figure 7, §4.1, Appendix B.2](https://arxiv.org/html/2506.09985v1) · [Released demonstration](https://github.com/facebookresearch/vjepa2/blob/8734c41df1e297a46c956a19b1841c5e2d9a2ea5/notebooks/energy_landscape_example.ipynb)

## Where the method transfers

- **A second tabletop setup with compatible controls and image goals.** The paper reused the frozen encoder *and* the learned AC predictor without fitting weights in either test lab. The authors manually tried camera placements before fixing one. Pose axes, units, gripper sign, crop geometry and the time covered by an action must match the learned transition. Appendix B.4 shows that inferred planar directions changed with camera angle. A camera that hides the base can make two different command axes compatible with the same image.
- **Recognizing or anticipating human actions.** Use the video encoder across frames. The classification branch fits a supervised attentive head on frozen features and averages clip logits. The anticipation branch uses observed encoder tokens and masked predictions for a future time, with three supervised heads for noun, verb and action. The reported 77.3% Something-Something v2 top-1 accuracy and 39.7% EPIC-KITCHENS-100 mean-class action recall at five use the high-resolution variant. These tests evaluate labeled recognition and anticipation. The video question-answering results additionally require a trained language-model projector and alignment data. Those heads and language training are downstream evaluation protocols outside the planning algorithms above. [§§5–7, Tables 4–8](https://arxiv.org/html/2506.09985v1)
- **An archive of videos without synchronized robot pose or control.** The archive can supply masked pretraining examples. It supplies no target for `pose_change` and no way to fit the pictured command axes, so the same data cannot support this AC training recipe. Likewise, a language instruction alone cannot be subtracted from the predicted spatial feature map in Eq. 5. Converting instructions to image goals requires another model and separate evaluation.

**A proposed structural change for known camera placement.** If calibration accompanies every frame, test adding its orientation to the *existing state token*. The paper reports degraded results when mixing left and right views without camera conditioning. The release has an optional separately projected camera token. Appending an all-zero token still changes the softmax denominator even if its value is zero. The change below keeps the token count fixed and can exactly preserve a trained predictor at conversion. It targets the orientation ambiguity. Calibration cannot reveal a contact hidden from the camera. [Appendices B.1 and B.4](https://arxiv.org/html/2506.09985v1) · [Optional extrinsics branch](https://github.com/facebookresearch/vjepa2/blob/8734c41df1e297a46c956a19b1841c5e2d9a2ea5/src/models/ac_predictor.py#L136-L159)

**Inputs and definition.** Let `C` be a measured rotation from camera coordinates to the robot base. `C0` is the fixed reference camera rotation. Vectorize their first two columns in the same column-major order to get six features. This representation deliberately omits translation. Use matched camera/goal views, with recorded rotations available for training and planning. The original model and the new projection `Wcam` are kept in separate parameter groups.

```text
convert(existing):
    copy E, all predictor weights, position layout and normalization from existing
    Wcam = zeros(predictor_width,6); create fresh AdamW moments for Wcam only
    freeze E and existing weights, including biases and normalization parameters
    return converted predictor

state_row(s,C):
    v = first_two_columns(C).flatten_columns() - first_two_columns(C0).flatten_columns()
    return affine_s(s) + Wcam @ v

predict_camera(Z,S,A,C):
    use predict with group[i] = concat_rows(affine_a(A[i]), state_row(S[i],C[i]), affine_z(Z[i]))
    apply its same transformer, patch-row readout and unit normalization; return all next_map rows

camera_update(Z, S, A, C):                      # Z already encoded by the frozen E
    Y = predict_camera(Z[:,:-1], S[:,:-1], A, C[:,:-1])
    H1 = Y[:,0]
    H2 = predict_camera(stack_time(Z[:,0], H1), S[:,:2], A[:,:2], C[:,:2])[:,1]
    loss = mean_abs(Y - Z[:,1:]) + (mean_abs(H1 - Z[:,1]) + mean_abs(H2 - Z[:,2])) / 2
    AdamW_update(Wcam, loss); return Wcam

camera_decision(image, pose, goal_image, C, settings):
    # Bind the only changed dependency of the existing search.
    rollout_predict(Z,S,A,weights) = predict_camera(Z,S,A,repeat(C, length(S)))
    plan = choose_plan(encode_frame(image), pose, encode_frame(goal_image), settings...;
                       predict=rollout_predict)
    if plan == failed: return failed
    if controller.execute_and_wait(plan[0]) fails: return failed
    return controller.observe_after_previous_move()
```

At conversion $W_{cam}=0$, so every token and every prediction is unchanged, including for a new camera. For the reference view $v=0$, they remain unchanged while only this projection trains. On the first successful update a non-reference view can contribute the outer product of the upstream state-token gradient and $v$. Different camera rotations generate different vectors and can break the initial symmetry. Reference-only batches give zero signal. Preserve the original optimizer moments only if intentionally continuing their compatible run; keep the frozen parameters out of both updates and weight decay. Later unfreezing would end the reference-view preservation guarantee. Disabling the new branch recovers the old predictor if the original weights have stayed fixed.

Split camera positions into training, tuning and untouched final-test groups before fitting. Keep every view of the same trajectory in one split. Start with the published predictor and a small tuning set. Choose an adapter peak rate with a short equal-update search over learning rates around the AC training rate, on varied-camera sequences with matched motion directions. Ramp up until early adapter changes yield stable losses and improved held-out action ranking. Lower the peak or lengthen warmup if gradients spike or candidate order deteriorates. Stop increasing training duration when tuning-set ranking and direction errors plateau, then decay the rate. Compare under the unchanged AC schedule and under equally budgeted retuning for each variant. Keep controller budget, hand-picked views and data fixed across the comparison; assess reference-view prediction equality before deployment and report success by camera and object on the final-test views after choosing the recipe. Compare with the original predictor, an extrinsics-token variant and shuffled camera metadata. Reject the addition if gains follow camera identity or disappear on unseen angles. This adaptation is a proposal; the paper instead suggested fitting a planar rotation from observed and inferred motions and explicitly said it did not apply this calibration in its trials.

## Costs, alternative explanations and remaining gaps

At 256 pixels and 16 frames, a pretraining clip has $8\times16\times16=2{,}048$ tubelets. The teacher processes all of them in a forward pass. Each mask family adds a student and predictor forward and backward pass, followed by one optimizer step and one teacher update. A dense attention layer compares quadratically many token pairs. Moving from 16 frames at 256 pixels to 64 at 384 gives 18,432 tokens, nine times as many and 81 times as many dense pair scores; this is **not** a prediction of wall time. In Figure 5 the reported 8.4-fold compute saving for progressive training compares with a *projected* full-resolution run. Validation adds separately trained probes and multiple clip/crop evaluations. [§2.4, Figure 5, Appendices A and C](https://arxiv.org/html/2506.09985v1)

AC training still needs one frozen frame-encoder forward per image. At 16 frames, storing just one clip’s $16\times256\times1408$ feature values at two bytes each takes 11 MiB. Caching can save encoding only when crop, image processing and encoder match; it removes augmentation variation if a single crop is reused. The full teacher-forced predictor and a two-group autoregressive call require gradients, including the path through the first predicted image. One planning decision in the paper scores 8,000 one-step candidates. For an $H_p$-step rollout the plain helper issues $I S H_p$ candidate-step evaluations before batching and reruns successively longer prefixes. Batching trades memory for throughput; carry the candidate ID through every chunk and take elites across **all** chunks. A longer horizon can help when a goal requires moving away first, but compounds prediction errors and increases the search dimension. Compare horizon changes at equal decision latency. [§§3–4 and Appendix B](https://arxiv.org/html/2506.09985v1)

In Lab 2 the paper compares V-JEPA 2-AC with an action-conditioned Cosmos video generator: 16 seconds versus four minutes per decision on one RTX 4090, with 800 versus 80 samples, both at ten refinements and horizon 1. Octo achieved the same reaching score across labs, but averaged 15% for cup pick-and-place; it used a behavior-cloning objective and a different training mix. Neither comparison identifies latent prediction as the sole cause of the difference. Freeze the controller, equalize either sampling or elapsed-time budget, vary the visual encoder with matched AC training, and report object-specific physical successes alongside held-out action ranking. The two budgets answer different questions. [§4.1 and Tables 2–3](https://arxiv.org/html/2506.09985v1)

A later V-JEPA 2.1 study retrained the 24-layer AC predictor with a new encoder. Its Table 6 reports 60% to 70% cup grasp success at matched horizon 1, with both models at 80% pick-and-place. Grasp reached 80% with the newer model at horizon 8, also changing sample count, refinements and latency. Ten trials per condition and the changed recipe limit attribution to improved dense features or a longer horizon. Compare both encoders under both planners before using that result to justify a longer rollout. [V-JEPA 2.1, §3.3, Table 6](https://arxiv.org/html/2603.14482v1)

This study used the supplied June 2025 paper and static inspection of the original and corrected releases. The paper does not settle the exact settings that produced the public weights, the timing alignment of every demonstration, or the effect of the proposed camera projection. The evidence record identifies the figures, versions and reading boundaries. Source inspection
